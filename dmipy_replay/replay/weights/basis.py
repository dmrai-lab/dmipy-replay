"""The polynomial basis for the membrane-trial term.

A trial of the engine's permeable rule with unit overshoot ``u = 2 d_perp`` at permeability ``k`` weighs ``1 + k u`` in
``q_k``; a cell's log weight needs ``f_c(k) = sum over the cell's trials of log(1 + k u)`` for the target's and the
reference's ``k``. ``u`` lies in ``[0, u_max]`` (``u_max`` the deterministic bound ``2 L_max h / R`` of the step law).

**The representation.** ``log(1 + k u) = u g_k(u)`` with ``g_k(u) = int_0^k dk' / (1 + k' u)``, and with ``t = 2 u / u_max
- 1`` in ``[-1, 1]``, ``1 + k' u = a + b t`` (``a = 1 + k' u_max / 2``, ``b = k' u_max / 2``, ``a^2 - b^2 = 1 + k'
u_max``) has the Chebyshev series ``1 / (a + b t) = (a^2 - b^2)^(-1/2) [1 + 2 sum_{j >= 1} (-beta)^j T_j(t)]``, ``beta =
b / (a + sqrt(a^2 - b^2))``. Hence, exactly,

    f_c(k) = sum_{j >= 0} c_j(k) S_j,     S_j = sum over the cell's trials of u T_j(t(u)),

    c_0(k) = int_0^k (1 + k' u_max)^(-1/2) dk',   c_j(k) = 2 (-1)^j int_0^k beta(k')^j (1 + k' u_max)^(-1/2) dk'.

The cell stores the first ``M`` **modes** ``S_0 .. S_{M-1}`` (``S_0 = sum u``: the first Taylor moment). The coefficients
are kappa-only (the reader's side); the series converges for every ``k`` (``beta < 1``), at the rate ``beta(k)^j``, with
``beta(k) ~ k u_max / 4`` for small ``k u_max`` (the Taylor series' ratio is ``k u_max``).

**The truncation bound** (:func:`tail_bound`). ``log((1 + k_d u) / (1 + k_n u)) = u (g_{k_d} - g_{k_n})(u)`` and ``g_{k_d}
- g_{k_n} = int_{k_n}^{k_d} dk' / (1 + k' u)``, so the modes beyond ``M`` move a trial's log ratio by at most ``u`` times
``2 int_{k_n}^{k_d} beta(k')^M / ((1 - beta(k')) sqrt(1 + k' u_max)) dk'`` (``|T_j| <= 1``), and a cell's by ``S_0`` times that
(:func:`tail_bound`). The bound is zero where ``k_n = k_d``.

NumPy only.
"""
from __future__ import annotations

import numpy as np

#: Gauss-Legendre nodes of the coefficient integrals (the integrands are analytic in ``k'``: machine precision)
_GL_X, _GL_W = np.polynomial.legendre.leggauss(48)


def beta(k, u_max):
    """``beta(k) = b / (a + sqrt(a^2 - b^2))``, ``a = 1 + k u_max / 2``, ``b = k u_max / 2``: the Chebyshev ratio of ``1 / (1
    + k u)`` on ``[0, u_max]``."""
    k = np.asarray(k, np.float64)
    b = 0.5 * k * float(u_max)
    return b / (1.0 + b + np.sqrt(1.0 + k * float(u_max)))


def mode_increments(u, u_max, n_modes):
    """``(n, M)``: per trial ``u T_j(2 u / u_max - 1)``, ``j = 0 .. M - 1``. A trial beyond ``u_max`` is an error: the
    bound does not hold for it."""
    u = np.asarray(u, np.float64)
    if u.size and (float(u.min()) < 0.0 or float(u.max()) > float(u_max) * (1.0 + 1e-6)):
        raise ValueError(f"a trial outside [0, u_max = {u_max}]: u in [{float(u.min())}, {float(u.max())}]")
    t = np.clip(2.0 * u / float(u_max) - 1.0, -1.0, 1.0)
    T = np.empty(u.shape + (n_modes,))
    T[..., 0] = 1.0
    if n_modes > 1:
        T[..., 1] = t
    for j in range(2, n_modes):
        T[..., j] = 2.0 * t * T[..., j - 1] - T[..., j - 2]
    return T * u[..., None]


def coefficients(k, u_max, n_modes):
    """``c_j(k)``, ``j = 0 .. M - 1``: shape ``k.shape + (M,)``; ``f(k) = sum_j c_j(k) S_j``."""
    k = np.asarray(k, np.float64)
    kk = 0.5 * k[..., None] * (_GL_X + 1.0)                                  # (..., n_gl) the nodes of [0, k]
    w = 0.5 * k[..., None] * _GL_W
    be = beta(kk, u_max)
    root = 1.0 / np.sqrt(1.0 + kk * float(u_max))
    c = np.empty(k.shape + (n_modes,))
    c[..., 0] = 2.0 * (np.sqrt(1.0 + k * float(u_max)) - 1.0) / float(u_max) if u_max > 0 else k
    p = np.ones_like(be)
    for j in range(1, n_modes):
        p = p * be
        c[..., j] = 2.0 * (-1.0) ** j * np.sum(w * p * root, -1)
    return c


def coefficient_slopes(k, u_max, n_modes):
    """``c_j'(k)``: ``c_0' = (1 + k u_max)^(-1/2)``, ``c_j' = 2 (-1)^j beta(k)^j (1 + k u_max)^(-1/2)``; the compensator
    ``sum over trials of k u / (1 + k u) = k sum_j c_j'(k) S_j`` (the crossings expected given the trials)."""
    k = np.asarray(k, np.float64)
    be = beta(k, u_max)
    root = 1.0 / np.sqrt(1.0 + k * float(u_max))
    j = np.arange(n_modes)
    c = 2.0 * (-1.0) ** j * be[..., None] ** j * root[..., None]
    c[..., 0] = root
    return c


def tail_bound(k_num, k_den, u_max, n_modes):
    """Per unit ``S_0``: the bound of the modes beyond ``M`` on a cell's ``log q_num / q_den``: ``sum_{j >= M} |c_j(k_den)
    - c_j(k_num)| <= 2 |int_{k_num}^{k_den} beta(k')^M / ((1 - beta(k')) sqrt(1 + k' u_max)) dk'|`` (``|T_j| <= 1``;
    the integrand is positive and smooth, evaluated by the coefficients' Gauss-Legendre rule). Zero where ``k_num =
    k_den``."""
    k_num, k_den = np.asarray(k_num, np.float64), np.asarray(k_den, np.float64)
    lo, hi = np.minimum(k_num, k_den), np.maximum(k_num, k_den)
    kk = lo[..., None] + 0.5 * (hi - lo)[..., None] * (_GL_X + 1.0)
    be = beta(kk, u_max)
    f = be ** n_modes / ((1.0 - be) * np.sqrt(1.0 + kk * float(u_max)))
    return 2.0 * np.sum(0.5 * (hi - lo)[..., None] * _GL_W * f, -1)


def mode_steps(step1, n_modes, y, u_max):
    """The rounding steps of the modes, ``step_j = step_1 c_0(y) / |c_j(y)|``: every mode moves a log weight by at most
    ``c_0(y) step_1`` at the read box's largest permeability ``y`` (``|c_j|`` is increasing in ``k``, so
    ``|c_j(k_d) - c_j(k_n)| <= |c_j(y)|`` and the terms' signs agree)."""
    c = coefficients(np.asarray(y, np.float64), u_max, n_modes)
    return float(step1) * c[0] / np.abs(c)
