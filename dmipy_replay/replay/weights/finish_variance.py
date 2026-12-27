"""The variance factor of a weighted read from per-block statistics, in fixed shapes: each walker's
log factor per design (:class:`~dmipy_replay.replay.weights.reader.VFactor`'s ``logv``) for ALL targets of a pack, by
kernels that run in NumPy and under ``jax.jit`` alike. The reader (:func:`~dmipy_replay.replay.weights.reader.block_terms`)
is the reference; ``tests/test_weights_finish_variance.py`` holds this module to it within :func:`variance_bounds`.

**The scaled sums.** Every Poisson form of the reader divides by a mixture over the rungs, ``m(N) = sum_k f_k prod_g
Poisson(N_g; a_kg)``, which the reader forms in logs (``K L^d`` exponentials). With ``a*_g = max_k a_kg`` and ``rho_kg =
a_kg / a*_g`` in ``[0, 1]``,

    m(N) = prod_g (a*_g^{N_g} / N_g!) x D(N),      D(N) = sum_k f_k exp(-sum_g a_kg) prod_g rho_kg^{N_g},

and ``D`` lies in ``[f_k* exp(-a*), 1]``: its powers are formed by products (no exponential per count), they cannot
overflow, and a power that underflows is negligible beside the reference rung's term. ``D`` is TARGET-FREE; a target adds
``2 log Poisson(N_g; a'_g)`` per axis. The shared-node form (3) is two such sums: ``W(n)`` over the block's total loads
``Lambda_k`` (target-free) and ``sum_k f_k P_k(n) s_k^n`` over ``x_k = Lambda_k s_k`` (per target).

**Fixed shapes.** A sum is formed on one grid (:data:`L_ONE` counts for the one-group and shared-node forms, the largest of
:data:`L_JOINT` per axis for the joint form) and the READER'S OWN convergence rule is evaluated on it: for the joint form
at every grid side the reader would have tried (the nested sides of :data:`L_JOINT`), the first that passes being the
grid summed. The sum is therefore over the same counts as the reader's, by construction; a (walker, target) whose rule lies
within :data:`MARGIN` of its threshold (where round-off could let the two routes decide differently), that has not
converged on the grid, or that has a load outside the scaled sum's range (:data:`LOAD_MAX`, a group with no rung load, a
target of no load in the form (3)) is FLAGGED and summed on the host by the reader's own function. For a single target
the NumPy finish can establish the same convergence before creating the grid. It omits the remaining counts only
when their total is bounded below float64 roundoff. In the joint form, a group that is a point mass at zero at every
permeability adds only the zero slice.

**The classes** (:func:`finish_second_moments`): a design per (walker, object) is the one-group form per block. A design
per walker is one block with a group per distinct target value: where a target is injective on a walker's used objects
its groups are the walker's blocks, the same for every such target, and the walker is routed on the host by its number of
used blocks (1: one group; 2 or 3: the joint form, whose mixture is then shared by the targets; more: the shared node). A
(walker, target) where the target is NOT injective (two of the walker's objects at one target value: its groups merge)
is flagged and read by the reader's function: a tie is a property of one walker and target, cheap to read on the host,
and no reason to refuse the read.
"""
from __future__ import annotations

import numpy as np

from . import reader as rd

#: the counts of the one-group form (1) and of the shared-node form (3): the reader's first length
L_ONE = 64
#: the grid sides the joint form (2) evaluates the reader's rule at, per number of groups: nested, the reader's own
#: sequence (it goes on to 192 for two groups and 64 for three; a walker not converged at the last side here is flagged)
L_JOINT = {2: (24, 48, 96), 3: (16, 32)}
#: a rule within this of its threshold (in the log of the ratio it tests) is flagged: far above the round-off of the
#: terms (:func:`variance_bounds` returns it per walker, to be held below ``MARGIN / 2``)
MARGIN = 1e-6
#: the largest reference load of a scaled sum (``exp(-a)`` must not underflow); beyond it the walker is flagged
LOAD_MAX = 600.0
_LOG_EDGE = float(np.log(1e-12))
_LOG_LAST = float(np.log(1e-13))


def _log_fact(xp, L):
    return xp.concatenate([xp.zeros(1), xp.cumsum(xp.log(xp.arange(1, L)))])


def _log_poisson(xp, n, a, lfact):
    """``log Poisson(n; a)``, ``a`` (...,) -> (..., L): the reader's
    (:func:`~dmipy_replay.replay.weights.reader._log_poisson`); a rate of 0 is the point mass at 0."""
    a = a[..., None]
    lp = n * xp.log(xp.where(a > 0, a, 1.0)) - a - lfact
    return xp.where(a > 0, lp, xp.where(n == 0, 0.0, -np.inf))


def _powers(xp, rho, L):
    """``rho^n``, ``n < L``: ``(..., K) -> (..., K, L)`` (``rho^0 = 1``, also at ``rho = 0``). In NumPy by products (a
    relative ``n u``); under jit as ``exp(n log rho)`` (a relative ``(n |log rho| + 2) u``: a running product is slow
    there, and a card has the exponentials to spare)."""
    if xp is np:
        ones = np.ones(rho.shape + (1,))
        rep = np.broadcast_to(rho[..., None], rho.shape + (L - 1,))
        return np.cumprod(np.concatenate([ones, rep], -1), -1)
    n = xp.arange(L) * 1.0
    live = (rho > 0)[..., None]
    return xp.where(n == 0, 1.0, xp.where(live, xp.exp(n * xp.log(xp.where(rho > 0, rho, 1.0))[..., None]), 0.0))


def _sum_one(xp, term):
    """The reader's one-dimensional sum and rule on ``term`` (..., L), the logs of the terms: ``(log H, settled)``.
    ``settled``: the sum has converged by the reader's rule (the last term below ``1e-13`` of the largest, and not
    above the one before) and the rule is not within :data:`MARGIN` of deciding otherwise."""
    tmx = xp.max(term, -1)
    fin = xp.isfinite(tmx)
    safe = xp.where(fin, tmx, 0.0)
    ex = xp.exp(term - safe[..., None])
    tot = xp.exp(safe) * xp.sum(ex, -1)
    last, prev = ex[..., -1], ex[..., -2]
    ok = fin & (last < 1e-13) & (last <= prev)
    near = (xp.abs(term[..., -1] - safe - _LOG_LAST) < MARGIN) \
        | ((last > 0) & (xp.abs(term[..., -1] - term[..., -2]) < MARGIN))
    return xp.log(tot), ok & ~near & xp.isfinite(tot)


def kernel_one(xp, a_t, a_k, logf):
    """The one-group form (1) of ``R`` blocks at ``T`` targets: ``a_t`` ``(T, R)`` the target's loads, ``a_k`` ``(R, K)``
    the rungs' (target-free), ``logf`` ``(K,)``. Returns ``(log H (T, R), flag (T, R))``; a flagged entry is not the
    sum."""
    L = L_ONE
    n = xp.arange(L) * 1.0
    lfact = _log_fact(xp, L)
    top = xp.max(a_k, -1)                                                 # the reference rung's load
    bad = ~(top > 0) | ~(top < LOAD_MAX)
    ref = xp.where(top > 0, top, 1.0)
    D = xp.einsum("rk,rkl->rl", xp.exp(logf[None, :] - a_k), _powers(xp, a_k / ref[:, None], L))
    logm = n * xp.log(ref)[:, None] - lfact + xp.log(D)                   # log of the mixture, (R, L)
    lt = _log_poisson(xp, n, a_t, lfact)                                  # (T, R, L)
    term = xp.where(lt > -np.inf, 2.0 * lt - logm[None], -np.inf)
    logH, ok = _sum_one(xp, term)
    return logH, ~ok | bad[None, :]


def kernel_joint(xp, a_t, a_k, logf):
    """The joint form (2) of ``R`` blocks of ``d`` (2 or 3) groups at ``T`` targets: ``a_t`` ``(T, R, d)``, ``a_k`` ``(R, d,
    K)`` (target-free: the mixture's grid is formed once). The reader's rule (the largest term on the grid's last
    slices below ``1e-12`` of the largest) is evaluated at each side of :data:`L_JOINT`; the first side that passes is the
    grid summed. Returns ``(log H (T, R), flag (T, R))``; flagged: no side passes, a rule within :data:`MARGIN` of its
    threshold at a side up to the one taken, a sum with no finite term, or a load outside the scaled sum's range."""
    T, R, d = a_t.shape
    sides = L_JOINT[d]
    L = sides[-1]
    n = xp.arange(L) * 1.0
    lfact = _log_fact(xp, L)
    top = xp.max(a_k, -1)                                                 # (R, d)
    bad = xp.any(~(top > 0) | ~(top < LOAD_MAX), -1)
    ref = xp.where(top > 0, top, 1.0)
    P = _powers(xp, a_k / ref[..., None], L)                              # (R, d, K, L)
    w = xp.exp(logf[None, :] - xp.sum(a_k, 1))                            # (R, K)
    scale = n * xp.log(ref)[..., None] - lfact                            # (R, d, L): log a*^N / N!
    A = xp.swapaxes(w[:, :, None] * P[:, 0], 1, 2)                        # (R, L, K)
    if d == 2:
        logm = xp.log(A @ P[:, 1]) + scale[:, 0, :, None] + scale[:, 1, None, :]
    else:
        B = (xp.swapaxes(A, 1, 2)[:, :, :, None] * P[:, 1][:, :, None, :]).reshape(R, -1, L * L)       # (R, K, L L)
        logm = xp.log(xp.swapaxes(B, 1, 2) @ P[:, 2]).reshape(R, L, L, L) \
            + scale[:, 0, :, None, None] + scale[:, 1, None, :, None] + scale[:, 2, None, None, :]
    outs, flags = [], []
    for i in range(T):
        lt = 2.0 * _log_poisson(xp, n, a_t[i], lfact)                     # (R, d, L)
        num = lt[:, 0, :, None] + lt[:, 1, None, :] if d == 2 else \
            lt[:, 0, :, None, None] + lt[:, 1, None, :, None] + lt[:, 2, None, None, :]
        term = xp.where(num > -np.inf, num - logm, -np.inf)
        value = xp.zeros(R)
        taken = xp.zeros(R, bool)
        doubt = xp.zeros(R, bool)
        for s in sides:
            sub = term[:, :s, :s] if d == 2 else term[:, :s, :s, :s]
            flat = sub.reshape(R, -1)
            tmx = xp.max(flat, 1)
            fin = xp.isfinite(tmx)
            safe = xp.where(fin, tmx, 0.0)
            edge = xp.maximum(xp.max(sub[:, s - 1].reshape(R, -1), 1), xp.max(sub[:, :, s - 1].reshape(R, -1), 1))
            if d == 3:
                edge = xp.maximum(edge, xp.max(sub[:, :, :, s - 1].reshape(R, -1), 1))
            gap = edge - safe
            ok = fin & (gap < _LOG_EDGE)
            near = ~fin | (xp.abs(gap - _LOG_EDGE) < MARGIN)
            logH = safe + xp.log(xp.sum(xp.exp(flat - safe[:, None]), 1))
            doubt = doubt | (~taken & near)                               # a side tried before the one taken
            value = xp.where(~taken & ok, logH, value)
            taken = taken | ok
        outs.append(value)
        flags.append(~taken | doubt | bad | ~xp.isfinite(value))
    return xp.stack(outs), xp.stack(flags)


def kernel_shared(xp, At, Lk, Tk, miss, logf):
    """The shared-node form (3) of ``R`` blocks at ``T`` targets: ``At`` ``(T, R)`` the target's total load, ``Lk`` ``(R,
    K)`` the rungs' total loads (target-free), ``Tk`` ``(T, R, K)`` ``sum_g a'_g^2 / a_kg`` over the groups where both are
    positive, ``miss`` ``(T, R, K)`` a rung with no load on a group where the target has one (``s_k = inf``: dropped for
    ``n >= 1``). ``s_k = T_k Lambda_k / A'^2``. Returns ``(log H (T, R), flag (T, R))``; flagged: not converged at
    :data:`L_ONE` by the reader's rule or within :data:`MARGIN` of it, a target or a block of no load, a load outside the
    scaled sum's range."""
    L = L_ONE
    T = At.shape[0]
    n = xp.arange(L) * 1.0
    lfact = _log_fact(xp, L)
    top = xp.max(Lk, -1)
    bad = ~(top > 0) | ~(top < LOAD_MAX)
    ref = xp.where(top > 0, top, 1.0)
    P = _powers(xp, Lk / ref[:, None], L)                                 # (R, K, L)
    w = xp.exp(logf[None, :] - Lk)                                        # (R, K)
    first = (n == 0)[None, None, :]
    outs, flags = [], []
    for i in range(T):
        sup = ~miss[i]                                                    # (R, K)
        a = At[i]
        live = a > 0
        x = xp.where(sup, Lk * (Tk[i] * Lk / xp.where(live, a, 1.0)[:, None] ** 2), 0.0)                # Lambda_k s_k
        xtop = xp.max(x, -1)
        xref = xp.where(xtop > 0, xtop, 1.0)
        DW = xp.einsum("rk,rkl->rl", w, xp.where(sup[:, :, None] | first, P, 0.0))
        DI = xp.einsum("rk,rkl->rl", w, _powers(xp, x / xref[:, None], L))
        logW = n * xp.log(ref)[:, None] - lfact + xp.log(DW)
        loglin = n * xp.log(xref)[:, None] - lfact + xp.log(DI)
        lt = _log_poisson(xp, n, a, lfact)
        logH, ok = _sum_one(xp, 2.0 * lt - 2.0 * logW + loglin)
        outs.append(logH)
        flags.append(~ok | bad | ~live | ~(xtop > 0) | ~xp.isfinite(xtop))
    return xp.stack(outs), xp.stack(flags)


# ---------------------------------------------------------------------------------------------------------------------
# the kernels as called by the host: NumPy, or jax.jit at padded capacities
# ---------------------------------------------------------------------------------------------------------------------

def _short_one(a_t, a_k, logf):
    """Sum a one-group factor when the omitted counts are below roundoff.

    Write the term at count j as term(0) times D(0) / D(j) times q**j / j!,
    with q = a_t**2 / max(a_k) and D(j) = sum_k exp(logf_k - a_k) rho_k**j.
    The largest rung gives a lower bound on D(j). Also D(j+1)/D(j) is
    nondecreasing (Cauchy-Schwarz), so q D(0) / D(1) / (j+1) bounds the
    ratio of consecutive terms. Use both bounds to establish a negligible,
    falling tail even at the reader's shortest joint grid (16 counts).
    """
    prefix = 12
    top_index = a_k.argmax(1)
    top = a_k[np.arange(len(a_k)), top_index]
    valid = (top < LOAD_MAX) & (a_k.min(1) >= 0) & np.isfinite(logf).all()
    value = np.full(a_t.shape, np.nan)
    zero = valid & (a_t == 0)
    sealed = zero & (top == 0)
    value[sealed] = -np.log(np.exp(logf).sum())
    zero &= ~sealed
    value[zero] = -np.log(np.exp(logf - a_k[zero]).sum(1))

    lead = logf[top_index] - top
    rows = np.flatnonzero(valid & (a_t > 0) & (top > 0) & (lead > -650))
    ref = top[rows]
    rho = a_k[rows] / ref[:, None]
    powers = np.exp(logf - a_k[rows])
    initial = powers.sum(1)
    first = np.einsum("rk,rk->r", powers, rho)
    q = a_t[rows] ** 2 / ref
    ratio = q * initial / first / (prefix + 1)
    log_tail = np.log(initial) - lead[rows] + prefix * np.log(q) - _log_fact(np, prefix + 1)[-1]
    short = (ratio < 0.5) & (log_tail < np.log(2.0 ** -56))
    if short.any():
        kept = rows[short]
        factors = powers[short]
        rate, scale = q[short], rho[short]
        term = np.ones(len(rate))
        total = np.ones(len(rate)) / initial[short]
        for j in range(1, prefix):
            factors *= scale
            term *= rate / j
            total += term / factors.sum(1)
        value[kept] = np.log(total) - 2.0 * a_t[kept]
    return value, np.isfinite(value)


def _merged_single_group(w, n, a_t, a_k, tval, logf):
    """Try the short sum after grouping equal target values within walkers.

    A group with zero load at both the target and every rung contributes
    only at count zero. Up to three groups, dropping such axes leaves the
    same joint sum whenever the short kernel proves the remaining tail.
    """
    _, group = np.unique(tval, return_inverse=True)
    count = int(group.max()) + 1
    if count > rd.GROUPS_EXACT:
        return np.zeros(n), np.zeros(n, bool)
    group = group.reshape(-1)
    active = (a_t != 0) | np.any(a_k != 0, axis=1)
    walked = np.bincount(w, minlength=n) > 0
    if np.unique(group[active]).size <= 1:
        # The other groups are point masses. Keep contributions in walker
        # order and add up only the rows that can affect their factors.
        rows = np.flatnonzero(walked)
        at = np.bincount(w[active], a_t[active], n)
        ak = rd.bincount_columns(w[active], a_k[active], n)
        logh, ok = _short_one(at[rows], ak[rows], logf)
    else:
        key = w * count + group
        size = n * count
        at = np.bincount(key, a_t, size).reshape(n, count)
        ak = rd.bincount_columns(key, a_k, size).reshape(n, count, -1)
        live = (at != 0) | np.any(ak != 0, axis=-1)
        chosen = live.argmax(1)
        rows = np.flatnonzero((live.sum(1) <= 1) & walked)
        logh, ok = _short_one(at[rows, chosen[rows]], ak[rows, chosen[rows]], logf)
    out, done = np.zeros(n), np.zeros(n, bool)
    out[rows[ok]], done[rows[ok]] = logh[ok], True
    return out, done


class NumpyKernels:
    """The kernels in NumPy, in batches of rows that keep the working arrays small."""
    batch = {"one": 256, "joint": 16, "shared": 128}

    def _rows(self, name, f, per_target, shared, logf):
        R = shared[0].shape[0]
        if R == 0:
            T = per_target[0].shape[0]
            return np.zeros((T, 0)), np.zeros((T, 0), bool)
        outs = []
        with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
            for lo in range(0, R, self.batch[name]):
                sl = slice(lo, lo + self.batch[name])
                outs.append(self._call(name, f, [x[:, sl] for x in per_target], [x[sl] for x in shared], logf))
        return np.concatenate([o[0] for o in outs], 1), np.concatenate([o[1] for o in outs], 1)

    def _call(self, name, f, per_target, shared, logf):
        return f(np, *per_target, *shared, logf)

    def one(self, a_t, a_k, logf):
        return self._rows("one", kernel_one, [a_t], [a_k], logf)

    def short_one(self, a_t, a_k, logf):
        if a_t.shape[0] != 1 or a_k.shape[0] == 0:
            return self._rows("one", kernel_one, [a_t], [a_k], logf)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
            values, settled = _short_one(a_t[0], a_k, logf)
        pending = ~settled
        if pending.any():
            extra, flags = self.one(a_t[:, pending], a_k[pending], logf)
            values[pending] = extra[0]
            pending[pending] = flags[0]
        return values[None], pending[None]

    def joint(self, a_t, a_k, logf):
        return self._rows("joint", kernel_joint, [a_t], [a_k], logf)

    def shared(self, At, Lk, Tk, miss, logf):
        return self._rows("shared", lambda xp, At, Tk, miss, Lk, logf: kernel_shared(xp, At, Lk, Tk, miss, logf),
                          [At, Tk, miss], [Lk], logf)


class JaxKernels(NumpyKernels):
    """The kernels under ``jax.jit``, float64: every call is a batch padded to the kernel's fixed capacity (a padding
    row has unit loads and its results are dropped), so each kernel compiles once per (number of targets, groups).
    Float64 is enabled for a call and the setting restored."""

    def __init__(self):
        self._jit = {}

    def _call(self, name, f, per_target, shared, logf):
        import jax
        import jax.numpy as jnp
        was = bool(jax.config.read("jax_enable_x64"))
        jax.config.update("jax_enable_x64", True)
        try:
            cap, r = self.batch[name], shared[0].shape[0]

            def pad(x, axis):
                if r == cap:
                    return jnp.asarray(x)
                shape = list(x.shape)
                shape[axis] = cap - r
                fill = np.zeros(shape, bool) if x.dtype == bool else np.ones(shape)
                return jnp.asarray(np.concatenate([x, fill], axis))
            key = (name, per_target[0].shape[0], shared[0].shape[1:])
            if key not in self._jit:
                self._jit[key] = jax.jit(lambda *a: f(jnp, *a))
            out = self._jit[key](*[pad(x, 1) for x in per_target], *[pad(x, 0) for x in shared], jnp.asarray(logf))
            return np.asarray(out[0])[:, :r], np.asarray(out[1])[:, :r]
        finally:
            jax.config.update("jax_enable_x64", was)


# ---------------------------------------------------------------------------------------------------------------------
# the finish: routing on the host, the flagged entries by the reader's functions
# ---------------------------------------------------------------------------------------------------------------------

def _ties(w, value):
    """``(n_walkers-free) mask over blocks``: a block whose walker has another block at the same target ``value``."""
    order = np.lexsort((value, w))
    same = (w[order][1:] == w[order][:-1]) & (value[order][1:] == value[order][:-1])
    tied = np.zeros(len(w), bool)
    tied[order[1:][same]] = True
    tied[order[:-1][same]] = True
    return tied


def finish_second_moments(stats, tables, kernels=None):
    """``(logv, host, info)``: ``logv`` ``(D, T, H, n_walkers)`` per design of the variance factor, target and horizon,
    each walker's log factor (:class:`~dmipy_replay.replay.weights.reader.VFactor`'s ``logv``) by the fixed-shape kernels
    (``kernels``: :class:`NumpyKernels` by default, or :class:`JaxKernels`); ``host`` (same shape, bool) the entries a
    kernel flagged, which are the reader's own function's on the walker's block loads; ``info`` the counts: per class the
    (walker or block, target, horizon) factors formed and those flagged (``*_flagged``), and ``ties`` the (walker,
    target, horizon) entries read on the host because the target is not injective on the walker's used objects.

    A pack of one rung has the single-rung predictor (:func:`~dmipy_replay.replay.weights.finish.finish_second_moments`,
    additive over blocks: no Poisson sum, nothing flagged)."""
    from . import finish as fin
    k = NumpyKernels() if kernels is None else kernels
    n = stats.n_walkers
    T, H = tables.n_targets, stats.ng.shape[0]
    D = len(tables.vdesigns)
    info = {c: 0 for c in ("object", "object_flagged", "one", "one_flagged", "joint2", "joint2_flagged", "joint3",
                           "joint3_flagged", "shared", "shared_flagged", "ties")}
    host = np.zeros((D, T, H, n), bool)
    if tables.one_rung:
        return fin.finish_second_moments(stats, tables)[0], host, info
    out = np.zeros((D, T, H, n))
    nu, UV = stats.used()
    tar = np.arange(T)[:, None]
    for h in range(H):
        use = nu[h] > 0
        w, obj, U = stats.walker[use].astype(np.int64), stats.obj[use], UV[h][use]
        if not len(w):
            continue
        cls = tables.cls[obj]
        site = tables.site[:, obj]
        tval = tables.t[tar, site]                                                        # (T, B)
        a_t = tval * np.sum(tables.slopeN[tar, site] * U[None], -1)                       # (T, B)
        nb = np.bincount(w, minlength=n)
        start = np.cumsum(nb) - nb
        loads = {}
        for d, v in enumerate(tables.vdesigns):
            key = id(v.kd), id(v.slope)
            if key not in loads:
                active = (v.kd != 0).any(1)[cls] | ~np.isfinite(U).all(1)
                rates = np.zeros((len(cls), len(v.f)))
                use = cls[active]
                rates[active] = v.kd[use] * np.sum(v.slope[use] * U[active, None, :], -1)
                loads[key] = rates                                                        # (B, K), target-free
            a_k = loads[key]
            logf = np.log(v.f)
            if v.kind == "walker_object":
                one = k.short_one if kernels is None else k.one
                logH, flag = one(a_t, a_k, logf)
                info["object"] += flag.size
                info["object_flagged"] += int(flag.sum())
                for i in range(T):
                    rows = np.flatnonzero(flag[i])
                    if rows.size:
                        with np.errstate(divide="ignore"):
                            logH[i, rows] = np.log(rd.poisson_mixture_second_moment(a_t[i, rows], a_k[rows], v.f))
                        host[d, i, h, w[rows]] = True
                    np.add.at(out[d, i, h], w, logH[i])
                continue
            settled = np.zeros(n, bool)
            if T == 1 and kernels is None:
                with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
                    logh, settled = _merged_single_group(w, n, a_t[0], a_k, tval[0], logf)
                out[d, 0, h, settled] = logh[settled]
                info["one"] += int(np.count_nonzero(settled & (nb > 0)))
            redo = np.zeros((T, n), bool)                                                 # (target, walker) for the reader
            for i in range(T):
                redo[i, w[_ties(w, tval[i])]] = True
            redo[:, settled] = False
            info["ties"] += int(redo.sum())
            # one used block: the one-group form
            ws = np.flatnonzero((nb == 1) & ~settled)
            logH, flag = k.one(a_t[:, start[ws]], a_k[start[ws]], logf)
            out[d, :, h, ws] = logH.T
            redo[:, ws] |= flag
            info["one"] += flag.size
            info["one_flagged"] += int(flag.sum())
            # two or three: the joint form, its mixture shared by the targets
            for g in (2, 3):
                ws = np.flatnonzero((nb == g) & ~settled & ~redo.all(0))
                idx = start[ws][:, None] + np.arange(g)[None, :]
                logH, flag = k.joint(a_t[:, idx], a_k[idx], logf)
                out[d, :, h, ws] = logH.T
                redo[:, ws] |= flag
                info[f"joint{g}"] += flag.size
                info[f"joint{g}_flagged"] += int(flag.sum())
            # more: the shared node
            many = (nb > 3) & ~settled & ~redo.all(0)
            ws = np.flatnonzero(many)
            if ws.size:
                sel = many[w]
                seg = np.cumsum(np.r_[True, w[sel][1:] != w[sel][:-1]]) - 1               # the walker's place in ws
                ak, at = a_k[sel], a_t[:, sel]
                starts = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
                Lk = np.add.reduceat(ak, starts, axis=0)
                At = np.add.reduceat(at, starts, axis=1)
                pos = at > 0
                with np.errstate(divide="ignore", invalid="ignore"):
                    both = pos[:, :, None] & (ak > 0)[None]
                    Tk = np.add.reduceat(np.where(both, at[:, :, None] ** 2 / np.where(ak > 0, ak, 1.0)[None], 0.0),
                                         starts, axis=1)
                miss = np.add.reduceat((pos[:, :, None] & (ak == 0)[None]).astype(np.int32), starts, axis=1) > 0
                logH, flag = k.shared(At, Lk, Tk, miss, logf)
                out[d, :, h, ws] = logH.T
                redo[:, ws] |= flag
                info["shared"] += flag.size
                info["shared_flagged"] += int(flag.sum())
            # the flagged and the tied: the reader's own function on those walkers' blocks
            for i in range(T):
                ws = np.flatnonzero(redo[i])
                if not ws.size:
                    continue
                sel = redo[i][w]
                uc, cell = np.unique(obj[sel], return_inverse=True)
                place = np.cumsum(redo[i]) - 1
                lv, _ = rd.block_terms(place[w[sel]], len(ws), cell.reshape(-1), a_t[i, sel], a_k[sel],
                                       tables.t[i, tables.site[i, uc]], v.f, np.zeros(len(uc), np.int64))
                out[d, i, h, ws] = lv
                host[d, i, h, ws] = True
    return out, host, info


# ---------------------------------------------------------------------------------------------------------------------
# the derived bound of the difference to the reader
# ---------------------------------------------------------------------------------------------------------------------

def _eval_sum(a, L):
    """``S(a, L)``: the absolute values the logs of ``Poisson(N; a)``, ``N < L``, are rounded at, summed: ``3 L |log a| +
    3 a + (L + 3) log (L - 1)!`` (the last: the running sum of the logs of the factorial); 0 at ``a = 0`` or a load that
    is not finite. ``a`` and ``L`` broadcast."""
    a = np.asarray(a, np.float64)
    L = np.broadcast_to(np.asarray(L, np.float64), a.shape)
    lf = np.zeros(a.shape)
    for side in np.unique(L):
        lf = np.where(L == side, float(np.sum(np.log(np.arange(1, int(side))))), lf)
    live = np.isfinite(a) & (a > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(live, 3.0 * L * np.abs(np.log(np.where(live, a, 1.0))) + 3.0 * np.where(live, a, 0.0) + (L + 3.0) * lf, 0.0)


def variance_bounds(stats, abs_stats, tables, rows_per_walker, host):
    """``(bound, term_error)``: per design, target, horizon and walker a bound on ``|logv - logv(reader)|`` of
    :func:`finish_second_moments`, and the part of it that bounds the difference of one log TERM between the routes
    (what :data:`MARGIN` must exceed twice over for the routes to take the same rule's decision).

    The routes sum over the same counts (the reader's rule is evaluated on the kernel's grid; an entry within
    :data:`MARGIN` of a threshold or not converged is the reader's own, ``host``), so they differ by three things only,
    each bounded per block and added over the walker's blocks (``u = 2^-53``):

    1. *The loads* (as in phase 1): a load is ``k c'(k) . sum_r U_r`` here and ``sum_r k c'(k) . U_r`` in the reader, a
       relative ``eps <= 2 (rows M) u sum|x_i| / |sum x_i|``, which moves ``log Poisson(N; a)``, ``N < L``, by ``(L + a)
       eps``: ``(3 L + 2 a' + max_k a_k) eps`` per group of the forms (1) and (2), ``(11 L + 2 A' + 3 max_k Lambda_k) eps`` for
       the form (3) (``s_k`` moves by ``6 eps``, ``n`` times in the log).
    2. *The terms' evaluation.* The reader forms ``log f_k + sum_g log Poisson(N_g; a_kg)`` per rung, a log-sum-exp over
       the rungs and ``2 log P' - log m``; the kernel forms ``D(N)`` from the powers of ``rho_kg`` (by ``N_g`` products, a
       relative ``(L + 2) u`` per axis, or under jit as ``exp(N_g log rho_kg)``, a relative ``(L |log a_kg| + L |log a*_g| +
       2) u``, which ``S`` below holds), a sum of ``K`` positive terms (``(K - 1) u``) and the same logs of the target's
       Poisson. Each log of a Poisson is rounded at ``S(a, L) u`` (:func:`_eval_sum`), so one log term differs between
       the routes by at most ``E = 16 u (sum_g [S(a'_g, L) + max_k S(a_kg, L)] + max|log f| + K + d L)`` (16: both routes,
       every operation counted twice over); the form (3) adds ``S`` of the largest and smallest positive ``x_k`` (the
       ``n log s_k`` of the reader against the products of ``x_k / x*`` here).
    3. *The sum over the grid*: ``n`` non-negative terms in another order, ``2 (n - 1) u`` relative, ``n = L^d``.

    A log-sum-exp moves by at most its entries' largest change, so a block's bound is the sum of the three. An entry
    read on the host (``host``) is the reader's function on the same loads: (1) alone, with the reader's longest sum
    (:func:`~dmipy_replay.replay.weights.finish.second_moment_bounds`)."""
    from . import finish as fin
    u = 2.0 ** -53
    n = stats.n_walkers
    T, H, M = tables.n_targets, stats.ng.shape[0], tables.n_modes
    nu, UV = stats.used()
    _, aU = abs_stats.used()
    D = len(tables.vdesigns)
    out = np.zeros((D, T, H, n))
    term = np.zeros((D, T, H, n))
    if tables.one_rung:                                   # no Poisson sum: phase 1's route and its bound
        return fin.second_moment_bounds(stats, abs_stats, tables, rows_per_walker), term
    tar = np.arange(T)[:, None]
    for h in range(H):
        use = nu[h] > 0
        w, obj, U, A = stats.walker[use].astype(np.int64), stats.obj[use], UV[h][use], aU[h][use]
        if not len(w):
            continue
        cls, site = tables.cls[obj], tables.site[:, obj]
        nb = np.bincount(w, minlength=n)
        rows = 2.0 * np.maximum(np.asarray(rows_per_walker[h], np.float64) * M, 1.0) * u
        tval = tables.t[tar, site]
        a_t = np.abs(tval * np.sum(tables.slopeN[tar, site] * U[None], -1))
        s_t = tval * np.sum(np.abs(tables.slopeN[tar, site]) * A[None], -1)
        with np.errstate(divide="ignore", invalid="ignore"):
            eps_t = np.where(s_t > 0, s_t / a_t, 0.0)                                      # (T, B), before x rows
        for d, v in enumerate(tables.vdesigns):
            K = len(v.f)
            lfmax = float(np.abs(np.log(v.f)).max())
            a_k = np.abs(v.kd[cls] * np.sum(v.slope[cls] * U[:, None, :], -1))
            s_k = v.kd[cls] * np.sum(np.abs(v.slope[cls]) * A[:, None, :], -1)
            with np.errstate(divide="ignore", invalid="ignore"):
                eps = np.maximum(np.where(s_k > 0, s_k / a_k, 0.0).max(1)[None, :], eps_t) * rows[w][None, :]   # (T, B)
            akmax = a_k.max(1)
            akmin = np.where(a_k > 0, a_k, np.inf).min(1)
            per_object = v.kind == "walker_object"
            # the grid of each block's walker: its length per axis and its number of axes
            if per_object:
                Lb = np.full(len(w), L_ONE)
            else:
                g = nb[w]
                Lb = np.where(g == 2, L_JOINT[2][-1], np.where(g == 3, L_JOINT[3][-1], L_ONE))
            S_k = np.maximum(_eval_sum(akmax, Lb), _eval_sum(akmin, Lb))
            for i in range(T):
                S_t = _eval_sum(a_t[i], Lb)
                E_blk = 16.0 * u * (S_t + S_k)                                                # per group
                load = (3.0 * Lb + 2.0 * a_t[i] + akmax) * eps[i]
                if per_object:
                    E = E_blk + 16.0 * u * (lfmax + K + L_ONE)
                    out[d, i, h] = np.bincount(w, E + load + 2.0 * (L_ONE - 1) * u, n)
                    term[d, i, h] = _worst(E + load, w, n)
                    continue
                Ew = np.bincount(w, E_blk, n) + 16.0 * u * (lfmax + K + 3 * L_JOINT[2][-1])
                loadw = np.bincount(w, load, n)
                cells = np.where(nb == 2, L_JOINT[2][-1] ** 2, np.where(nb == 3, L_JOINT[3][-1] ** 3, L_ONE))
                # the shared node (more than 3 groups): the totals' loads and x_k = Lambda_k s_k
                many = nb > 3
                At = np.bincount(w, a_t[i], n)
                Lam = fin._NumpyOps.segsum(a_k, w, n)
                with np.errstate(divide="ignore", invalid="ignore"):
                    Tk = fin._NumpyOps.segsum(np.where(a_k > 0, a_t[i][:, None] ** 2 / a_k, 0.0), w, n)
                    x = np.where(At[:, None] > 0, Lam * Tk * Lam / At[:, None] ** 2, 0.0)
                xmax = x.max(1)
                xmin = np.where(x > 0, x, np.inf).min(1)
                Lmax, Lmin = Lam.max(1), np.where(Lam > 0, Lam, np.inf).min(1)
                E3 = 16.0 * u * (_eval_sum(At, L_ONE) + np.maximum(_eval_sum(Lmax, L_ONE), _eval_sum(Lmin, L_ONE))
                                 + np.maximum(_eval_sum(xmax, L_ONE), _eval_sum(xmin, L_ONE)) + lfmax + K + L_ONE)
                load3 = (11.0 * L_ONE + 2.0 * At + 3.0 * Lmax) * _worst(eps[i], w, n) * np.maximum(nb, 1)
                tw = np.where(many, E3 + load3, Ew + loadw)
                term[d, i, h] = tw
                out[d, i, h] = np.where(nb > 0, tw + 2.0 * (cells - 1.0) * u, 0.0)
    first = fin.second_moment_bounds(stats, abs_stats, tables, rows_per_walker)
    return np.where(host, first, out), term


def _worst(x, idx, n):
    m = np.zeros(n)
    np.maximum.at(m, idx, x)
    return m
