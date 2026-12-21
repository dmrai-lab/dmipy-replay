"""Orientation-distribution reads: each walker's axially averaged kernel, convolved with an orientation
distribution in spherical harmonics by Funk--Hecke.

The dispersed signal of a voxel whose fibre axes are distributed as ``p(u)`` is ``int p(u) S(n; u) du``: per
walker, ``f_w(n) = E_{u~p}[K_w(n . u)]``, where ``K_w`` is the walker's axially averaged kernel
(:func:`dmipy_replay.replay.orbit.axial_orbit` read as a function of ``t = n . u``, the cosine of the angle
between the encoding direction ``n`` and the fibre axis ``u``). Because ``K_w(n . u)`` is zonal in ``u`` about
``n``, the convolution is a Funk--Hecke inner product: with ``K_w(t) = sum_l kappa_{l,w} P_l(t)``
(:func:`kernel_coeffs`) and the ODF's coefficients ``p_lm`` in the orthonormal real basis
(:mod:`dmipy_replay.replay.fod`), the addition theorem gives

    f_w(n) = sum_l (4 pi / (2l + 1)) kappa_{l,w} sum_m p_lm Y_lm(n).

An orientation distribution over axes is antipodally symmetric, so its coefficients vanish at odd ``l`` and
only the kernel's even orders enter -- equivalently, an axis density sees the kernel's antipodal part
``(K_w(t) + K_w(-t)) / 2``. One code path therefore serves every ODF in SH form: a Watson
(:meth:`~dmipy_replay.replay.fod.FOD.watson`), a Bingham (:meth:`~dmipy_replay.replay.fod.FOD.bingham`), a
measured FOD (:meth:`~dmipy_replay.replay.fod.FOD.native`, :meth:`FOD.from_sh`), the isotropic powder
(:meth:`FOD.isotropic`). The ODF coefficients come from dmipy-analytic's own forms (``watson_sh``,
``bingham_sh``) through :mod:`dmipy_replay.replay.fod`; nothing here re-implements them.

The model the read serves, stated once here: a voxel that is a mixture of coherent parallel sub-bundles at
axes ``u ~ p`` with no exchange between sub-bundles (equivalently, isolated impermeable pores, each walker
dispersed independently within its own pore). It is not micro-dispersion inside one bundle, where the
extra-axonal geometry itself changes with ``u``. The read is the gradient term only: the phases come from
:func:`dmipy_replay.replay.orbit.phase_vectors`, the one band contraction, which refuses by name any read
carrying a susceptibility-field term (the field depends on the fibre's angle to B0, which the dispersion
changes), so no second refusal exists here.

**Adaptive ``l_max`` with a proved tail bound.** The kernel's coefficients decay only once
``l >~ |M_w|``, so a fixed truncation is wrong at high b. The read instead chooses the smallest even ``L``
whose proved truncation bound meets ``trunc_tol`` and returns the bound with the read. The bound: dropping the
orders ``l > L`` from the sum above changes walker ``w``'s read at any ``n`` by at most

    B_w(L) = sum_{l > L} sqrt(4 pi / (2l + 1)) |kappa_{l,w}| ||p_l||_2,

because ``|sum_m p_lm Y_lm(n)| <= ||p_l||_2 sqrt(sum_m Y_lm(n)^2)`` (Cauchy--Schwarz) and
``sum_m Y_lm(n)^2 = (2l + 1) / (4 pi)`` (the addition theorem at ``n . n = 1``). The sum runs over the ODF's
own band, whose coefficients are given, and the kernel's coefficients are exact closed forms, so the bound
is proved, not measured. The ensemble value ``sum_w ew_w f_w / sum_w w_w`` inherits
``sum_w |ew_w| B_w(L) / sum_w w_w`` (triangle inequality), and that is the bound ``trunc_tol`` is held to and
returned as :attr:`ODFRead.bound`; :attr:`ODFRead.walker_bound` holds the per-walker ``B_w(L)``.

**Error bars.** The ensemble value, its standard error and the optional empirical-Bernstein bound are
:func:`dmipy_replay.replay.orbit.ensemble_read`, the one helper the orbit reads share, formed from the
per-walker ``f_w`` returned as :attr:`ODFRead.per_walker`. ``|f_w| <= 1`` holds whenever the ODF's
band-limited density is non-negative (``|K_w| <= 1`` and ``p`` a density); the helper checks the
precondition and refuses by name when a band-limited density dips negative enough to break it.

Everything here is numpy alone: the spherical Bessel functions are
:func:`dmipy_replay.replay.so3.spherical_jn_all` and the Legendre polynomials
:func:`dmipy_replay.replay.so3.legendre`. Building a Watson or Bingham ODF needs scipy inside
dmipy-analytic's forms (its ``special`` extra).
"""
from dataclasses import dataclass

import numpy as np

from dmipy_analytic import harmonics

from .fod import FOD
from .orbit import ensemble_read, phase_vectors
from .so3 import legendre, spherical_jn_all

__all__ = ["kernel_coeffs", "odf_read", "ODFRead"]


def kernel_coeffs(M, axis, lmax):
    """The Legendre coefficients ``kappa_l``, ``l = 0..lmax``, of one walker's axially averaged kernel
    ``K(t) = axial_orbit(M, arccos t, axis)`` -- that is, ``K(t) = sum_l kappa_l P_l(t)`` -- as
    ``(lmax + 1,) + M.shape[:-1]`` complex.

    Closed form: averaging the plane-wave expansion ``exp(i n . M) = sum_l (2l + 1) i^l j_l(|M|) P_l(n . M/|M|)``
    over the azimuth of ``n`` about ``axis`` kills every ``m != 0`` term of the addition theorem, leaving

        kappa_l = (2 l + 1) i^l j_l(|M|) P_l(axis . M / |M|).

    At ``M = 0`` the kernel is 1: ``kappa_0 = 1`` and the rest 0. The axis has no default: it is the
    substrate's own, in the frame ``M`` is expressed in, and must have unit length.
    """
    M = np.asarray(M)
    if not np.issubdtype(M.dtype, np.floating):
        raise ValueError(f"kernel_coeffs: the phase vectors are real floating point, got {M.dtype}")
    if M.ndim < 1 or M.shape[-1] != 3:
        raise ValueError(f"kernel_coeffs: the phase vectors end in the three components (x, y, z), got shape {M.shape}")
    if not np.all(np.isfinite(M)):
        raise ValueError("kernel_coeffs: the phase vectors are not all finite, so their kernel is not a signal")
    M = M.astype(np.float64, copy=False)
    a = np.asarray(axis, np.float64)
    if a.shape != (3,) or not np.all(np.isfinite(a)) or abs(np.linalg.norm(a) - 1.0) > 1e-9:
        raise ValueError(f"kernel_coeffs: the axis is a finite unit 3-vector, got {axis!r}")
    lmax = int(lmax)
    if lmax < 0:
        raise ValueError(f"kernel_coeffs: lmax is a non-negative integer, got {lmax}")
    n = np.linalg.norm(M, axis=-1)
    cos = np.zeros_like(n)
    np.divide(M @ a, n, out=cos, where=n > 0)
    jn = spherical_jn_all(lmax, n.reshape(-1)).reshape((lmax + 1,) + n.shape)
    out = np.empty((lmax + 1,) + n.shape, np.complex128)
    for l in range(lmax + 1):
        out[l] = (2 * l + 1) * (1j ** l) * jn[l] * legendre(l, cos)
    zero = n == 0
    if zero.any():
        out[:, zero] = 0.0
        out[0, zero] = 1.0
    return out


@dataclass(frozen=True)
class ODFRead:
    """One orientation-distribution read, per b-value and encoding direction.

    ``value`` ``(n_b, n_dirs)`` complex is the ensemble mean ``sum_w ew_w f_w / sum_w w_w``; ``se`` and
    ``eb`` (None unless ``eb_conf`` was passed) are its error bars from the per-walker values;
    ``per_walker`` ``(n_w, n_b, n_dirs)`` complex holds the ``f_w`` themselves. ``l_max`` is the even order
    the contraction stopped at, chosen adaptively so the proved truncation bound meets ``trunc_tol``:
    ``walker_bound`` ``(n_w, n_b)`` is each walker's bound ``B_w(l_max)`` and ``bound`` ``(n_b,)`` the
    ensemble value's, ``sum_w |ew_w| B_w / sum_w w_w``.
    """

    value: np.ndarray
    se: np.ndarray
    eb: np.ndarray | None
    bound: np.ndarray
    walker_bound: np.ndarray
    l_max: int
    per_walker: np.ndarray


def odf_read(pack, build, bvalues, directions, fod, *, axis, trunc_tol=1e-9, eb_conf=None, **read):
    """The dispersed read of ``pack`` at the encoding ``directions`` ``(n_dirs, 3)`` (unit vectors) and
    ``bvalues``, against the orientation distribution ``fod`` (:class:`~dmipy_replay.replay.fod.FOD` -- a
    bare coefficient array is refused, since its SH convention is unnamed), about the substrate ``axis``
    (a unit 3-vector in the pack frame, no default).

    ``build(directions, bvalues)`` is as in :func:`dmipy_replay.replay.orbit.phase_vectors`, which forms the
    phase vectors once (the one band contraction) and refuses by name a read carrying a susceptibility-field
    term; ``read`` is passed through to it (``tol=``, ``K=``, ``tissue=`` ...). ``trunc_tol`` is the positive
    tolerance the adaptive ``l_max`` is held to (default 1e-9); ``eb_conf`` asks for the
    empirical-Bernstein bound at that confidence delta. Returns :class:`ODFRead`.
    """
    d = np.asarray(directions, np.float64)
    if d.ndim != 2 or d.shape[1] != 3 or not np.all(np.isfinite(d)):
        raise ValueError(f"odf_read: the encoding directions are a finite (n, 3) array, got shape {d.shape}")
    if np.any(np.abs(np.linalg.norm(d, axis=1) - 1.0) > 1e-9):
        raise ValueError("odf_read: the encoding directions are unit vectors")
    a = np.asarray(axis, np.float64)
    if a.shape != (3,) or not np.all(np.isfinite(a)) or abs(np.linalg.norm(a) - 1.0) > 1e-9:
        raise ValueError(f"odf_read: the substrate axis is a finite unit 3-vector, got {axis!r}")
    trunc_tol = float(trunc_tol)
    if not np.isfinite(trunc_tol) or trunc_tol <= 0.0:
        raise ValueError(f"odf_read: trunc_tol is a positive finite number, got {trunc_tol!r}")
    if not isinstance(fod, FOD):
        raise TypeError("odf_read: the orientation distribution is a dmipy_replay.replay.fod.FOD, not a bare "
                        "coefficient array: its spherical-harmonic convention has to be named "
                        "(FOD.from_sh(coeffs, basis=...), FOD.native, FOD.watson, FOD.bingham, FOD.isotropic)")
    c = np.asarray(fod.coeffs, np.float64).reshape(-1)
    if not np.all(np.isfinite(c)):
        raise ValueError("odf_read: the ODF's coefficients are not all finite")
    l_odf = int(fod.lmax)

    w, ew, M = phase_vectors(pack, build, bvalues, **read)
    M = np.asarray(M, np.float64)
    n_w, n_b = M.shape[0], M.shape[1]
    ew = np.asarray(ew, np.float64)
    if ew.ndim == 1:
        ew = np.broadcast_to(ew[:, None], (n_w, n_b))
    elif ew.shape != (n_w, n_b):
        raise ValueError(f"odf_read: the effective weights have shape {ew.shape}, not (n_w, n_b) = {(n_w, n_b)}")

    # the ODF's orders: their coefficient norms and their evaluations at the encoding directions
    orders = np.arange(0, l_odf + 1, 2)
    Y = harmonics.real_sh(l_odf, d)
    p_norm = np.empty(orders.size)
    p_at = np.empty((orders.size, d.shape[0]))
    for i, l in enumerate(orders):
        blk = harmonics.sh_block(int(l))
        p_norm[i] = np.linalg.norm(c[blk])
        p_at[i] = Y[:, blk] @ c[blk]

    # the kernel's coefficients at the ODF's orders, and the proved tail bound at every truncation
    kap = kernel_coeffs(M, a, l_odf)[orders]                     # (n_orders, n_w, n_b)
    tail = np.abs(kap) * (np.sqrt(4.0 * np.pi / (2.0 * orders + 1.0)) * p_norm)[:, None, None]
    cum = np.cumsum(tail[::-1], axis=0)[::-1]                     # cum[i] = sum_{j >= i} tail[j]
    after = np.concatenate([cum[1:], np.zeros((1, n_w, n_b))], axis=0)   # after[i]: keeping orders 0..i
    wsum = float(np.asarray(w, np.float64).sum())
    ens = np.einsum("wb,iwb->ib", np.abs(ew), after) / wsum       # (n_orders, n_b)
    ok = np.all(ens <= trunc_tol, axis=1)
    i_star = int(np.argmax(ok))                                   # ok[-1] always holds: the bound is 0 there
    factor = (4.0 * np.pi / (2.0 * orders + 1.0))[: i_star + 1][:, None, None]
    f = np.einsum("lwb,ld->wbd", kap[: i_star + 1] * factor, p_at[: i_star + 1])

    value, se, eb = ensemble_read(w, ew[:, :, None], f, eb_conf=eb_conf)
    return ODFRead(value, se, eb, ens[i_star], after[i_star], int(orders[i_star]), f)
