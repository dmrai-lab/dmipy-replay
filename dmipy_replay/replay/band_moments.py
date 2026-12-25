"""D(t) and K(t) at stated times from the stored position bands.

A pack stores each walker's two exact endpoints and the lowest ``K`` sine bands of the path between them
(:func:`dmipy_replay.replay.compression.bridge_at`). The position read from them at an interior time lacks the bands
above ``K``, so ``<dx^2>`` is too low: by a few per cent at 1 ms and by a fifth at 0.2 ms in pores of 5 to 20 um, and
by about a quarter in a 2 um cylinder. The variance of stored band ``k`` is ``L_k 2 D T^2 / (k pi)^2``; free water has
``L = 1`` and a wall lowers ``L`` by a term that falls as ``1 / sqrt(k)``:

    L_k = 1 - a / sqrt(k)

``a`` is read two ways. **From the pack**: the stored bands ``K/2 .. K`` of the walkers read, less the rounding of
the stored numbers (``s^2 / 12`` for a step ``s``), fitted for ``a``. **From the wall**, where the pack's spec declares it:
at high frequency the diffusivity across a wall is lowered by ``(S / n V) sqrt(D / 2 w)`` with ``w = k pi / T``, so
``a = (S / n V) sqrt(D T / 2 pi)`` for a direction in ``n`` dimensions of restriction (a cylinder across: ``S / V = 2 / R``,
``n = 2``; a sphere: ``3 / R``, ``n = 3``; a slab of width ``d`` between two planes: ``2 / d``, ``n = 1``). Where the spec
declares the wall, ``a`` is the wall's and the fit is the check; the gap between the two is in the result. The variance
of the bands above ``K`` is then added to the difference of the two positions, as an independent Gaussian term of
variance ``v``: ``<dx^2>`` gains ``v`` and ``<dx^4>`` gains ``6 <dx^2> v + 3 v^2``.

That term adds nothing to the fourth cumulant. Near a wall the missing bands are neither Gaussian nor independent, so K
with the term is too weak and K of the stored part alone is too strong. K is the middle of the two and ``K_model_error``
half their distance; ``K_se`` is the scatter of the walkers alone.

The law holds when ``a / sqrt(K)`` is small. Above :data:`A_OVER_SQRT_K_LIMIT` (by the wall's ``a`` or the fitted one) the
read is refused by name (``band_moments_wall_near``): neither value is then trustworthy. An exact position, a pack that
stores the asked instants in its column, is read as it is and adds no term (:mod:`dmipy_replay.replay.position_integrals`).
"""

import numpy as np

import dmipy_replay.replay.compression as _compression
import dmipy_replay.replay.position_integrals as _integrals
from dmipy_replay.replay.position_integrals import _text, _time, summarise_moments

#: The largest ``a / sqrt(K)`` at which the law is served: by the measured cylinders it costs up to 1.3 % of ``<dx^2>`` from
#: 1 ms at 0.3, and at 0.54 the read is up to 3 % low from 1 ms on and up to 10 % off before.
A_OVER_SQRT_K_LIMIT = 0.3
#: The largest share of ``<dx^2>`` that the added term may be where K(t) is served: ``K_model_error`` is then about 0.06 of
#: ``K``. Above the limit the read is refused by name (``band_moments_kurtosis_term``) unless ``kurtosis=False``.
KURTOSIS_SHARE_LIMIT = 0.06
#: The fit is over the stored bands ``K/2 .. K``.
FIT_FROM = 0.5
#: The fewest stored bands a fit is made over.
MIN_BANDS = 8
#: The bands summed one by one above ``K``; the rest is summed in closed form (their sine products average out).
TAIL_BANDS = 1 << 20


def _refuse(code, message):
    raise ValueError(f"{code}: {message}")


def level_fit(second_moment, rounding, K, T, D):
    """``(a, a_se, L)``: the level ``L_k`` of every stored band from ``second_moment`` (``(K,)``, the mean square of each band
    over the walkers read) less the mean ``rounding`` variance of its stored numbers, and ``a`` fitted in ``L_k = 1 - a /
    sqrt(k)`` over the bands ``K/2 .. K`` (least squares through the origin on ``1 / sqrt(k)``), with its standard error
    from the scatter of the fit."""
    k = np.arange(1, int(K) + 1, dtype=np.float64)
    L = (np.asarray(second_moment, np.float64) - np.asarray(rounding, np.float64)) / (2.0 * D * T ** 2 / (np.pi * k) ** 2)
    use = k >= FIT_FROM * K
    x = 1.0 / np.sqrt(k[use])
    y = 1.0 - L[use]
    a = float(np.sum(x * y) / np.sum(x * x))
    resid = y - a * x
    a_se = float(np.sqrt(np.sum(resid ** 2) / max(int(use.sum()) - 1, 1) / np.sum(x * x)))
    return a, a_se, L


def missing_variance(a, K, T, D, t1, t2):
    """The variance, in m^2, that the bands above ``K`` add to the displacement between ``t1`` and ``t2`` (s from the
    window's start): ``sum_{k > K} (1 - a / sqrt(k)) (2 D T^2 / (k pi)^2) (2 / T) (sin(k pi t2 / T) - sin(k pi t1 / T))^2``. The
    first :data:`TAIL_BANDS` bands are summed one by one; beyond them the squared difference averages to ``(s1 + s2) / 2``
    (``s = 0`` at a window's end, 1 inside it) and the sum is closed. It vanishes at ``t = 0`` and ``t = T`` for a single
    time, where the position is exact."""
    k = np.arange(int(K) + 1, TAIL_BANDS + 1, dtype=np.float64)
    c = 4.0 * D * T / np.pi ** 2
    diff = np.sin(np.pi * k * (t2 / T)) - np.sin(np.pi * k * (t1 / T))
    head = float(np.sum((1.0 - a / np.sqrt(k)) * diff ** 2 / k ** 2))
    inside = sum(1.0 for t in (t1, t2) if 0.0 < t < T)
    n = TAIL_BANDS + 0.5
    tail = 0.5 * inside * (1.0 / n - a * (2.0 / 3.0) / n ** 1.5)
    return c * (head + tail)


def wall_a(spec, pool, direction, D, T):
    """``(a, kind, reason)`` of the wall the spec declares around ``pool``, for a unit ``direction`` in the pack's frame:
    ``a = (S / n V) sqrt(D T / 2 pi)`` summed over the pool's walls and weighted by the share of the wall normal along the
    direction. ``a`` is ``None`` with the ``reason`` where the declaration does not give it: no spec, no wall around the
    pool, a pool that is the outside of its wall, several instances, a wall that lets water through, or a kind not served."""
    if spec is None:
        return None, None, "the pack embeds no substrate spec"
    walls = [w for w in spec.walls if w.inside_pool == pool or w.outside_pool == pool]
    if not walls:
        return None, None, f"no wall of the spec bounds pool {pool}"
    if any(w.outside_pool == pool for w in walls):
        return None, None, f"pool {pool} lies outside a wall: its surface per volume is not declared"
    if len(walls) > 1:
        return None, None, f"pool {pool} lies inside several walls"
    if any(w.surface.instances for w in walls):
        return None, None, "a wall with several instances states no one surface per volume"
    for w in walls:
        perm = w.permeability
        if w.permeability_table is not None or perm.in_to_out != 0.0 or perm.out_to_in != 0.0:
            return None, None, f"wall {w.name!r} lets water through"
    root = float(np.sqrt(D * T / (2.0 * np.pi)))
    wall = walls[0]
    s = wall.surface
    u = np.asarray(direction, np.float64)
    if s.kind == "cylinder":
        axis = np.asarray(s.axis, np.float64)
        axis = axis / np.linalg.norm(axis)
        across = float(u @ u - (u @ axis) ** 2)        # the share of the direction across the axis
        return across / float(s.radius) * root, "cylinder", None
    if s.kind == "sphere":
        return root / float(s.radius), "sphere", None
    if s.kind == "plane":
        return None, None, "a plane states no side: the spec does not say which side of it the pool lies on"
    return None, None, f"a wall of kind {s.kind!r} is not served"


def _bands_stored(arrays):
    return _compression.position_container(arrays) is not None


def stores_bands(pack):
    """Whether the pack stores position endpoints and bands."""
    return _bands_stored(pack.arrays)


def _rounding_variance(arrays, n_w, direction, container):
    """``(n_w, K)``: the rounding variance of each walker's stored band numbers along ``direction``, ``sum_i u_i^2 s_i^2 / 12``
    for the step ``s_i`` of axis ``i``; zero in the float container, which rounds nothing it states."""
    K = _compression.position_shape(arrays)[1] - 2
    if container == "float":
        return np.zeros((n_w, K))
    steps = _compression.band_scales(arrays, "pos_band_scale", n_w)           # (n_w, n_axes, K)
    if steps.ndim == 2:
        steps = steps[:, None, :]
    weights = np.asarray(direction, np.float64) ** 2
    return np.einsum("i,wik->wk", weights, np.asarray(steps, np.float64) ** 2) / 12.0


def band_moments(pack, t1, t2, *, direction=None, compartment=None, max_a_over_sqrt_k=A_OVER_SQRT_K_LIMIT, kurtosis=True):
    """MSD, D(t) and K(t) between two instants of a pack's stored bands, with a standard error for each, the term the
    bands above ``K`` add, and where it came from.

    Same result as :func:`dmipy_replay.replay.position_integrals.displacement_moments` (``source`` is ``"bands"``), with
    ``msd_stored`` and ``added_msd`` (the variance added to ``<dx^2>``, in m^2, averaged over the directions read) and
    ``added_share`` (``added_msd / msd``), ``K_model_error`` (half the distance between K with and without the term;
    K is their middle), ``added_msd_se`` (from the fit of ``a``; zero where ``a`` is the wall's),
    and ``a``, ``a_fit``, ``a_fit_se``, ``a_wall`` (``None`` where the spec does not declare the wall), ``a_gap`` (relative
    gap between the fit and the wall), ``a_over_sqrt_k`` and ``a_source`` per direction read (a list). ``direction``
    is a unit vector of the pack's frame; none reads the three axes and averages their moments. ``compartment`` is a pool
    id or name, or a boolean mask over the walkers, and must pick one pool. The times are exact text or numbers in seconds from
    the start of the window. Refused by name where ``a / sqrt(K)`` is above ``max_a_over_sqrt_k``
    (``band_moments_wall_near``), and for a pack of several windows, of too few bands, or of a compartment that mixes pools."""
    arrays = pack.arrays
    if not _bands_stored(arrays):
        _refuse("position_integrals_missing", "displacement moments read the stored instants or the stored position bands; "
                "this pack has neither")
    container = _compression.position_container(arrays)
    n_w, n_c, n_axes = _compression.position_shape(arrays)
    K = n_c - 2
    if n_axes != 3:
        _refuse("band_moments_axes", f"the pack stores {n_axes} position axes; the read needs all three")
    if pack.n_windows != 1 or pack.windows_present not in (None, 1):
        _refuse("band_moments_windows", f"the pack's walk is stored in {pack.n_windows} windows; the read answers one window")
    if K < MIN_BANDS:
        _refuse("band_moments_bands", f"the pack stores {K} bands; the level is fitted over the upper half and needs at "
                f"least {MIN_BANDS}")
    D_walk = pack.diffusivity
    if D_walk is None:
        _refuse("band_moments_diffusivity", "the pack states no diffusivity of the walk")
    T = float(pack.T_window)
    a_t, b_t = _time(t1, "t1"), _time(t2, "t2")
    if a_t == b_t:
        _refuse("position_integrals_moments", "the two instants must differ")
    ta, tb = float(a_t), float(b_t)
    if not (0.0 <= ta <= T * (1.0 + 1e-12) and 0.0 <= tb <= T * (1.0 + 1e-12)):
        _refuse("band_moments_time", f"times {_text(a_t)} and {_text(b_t)} s must lie in the window [0, {T:g}] s")
    ta, tb = min(ta, T), min(tb, T)

    labels = arrays["comp_static"] if "comp_static" in arrays else None
    if labels is None:
        if compartment is not None:
            _refuse("band_moments_compartment", "this pack states no static pool label per walker")
        if "comp_events_label" in arrays:
            _refuse("band_moments_compartment", "the pack's pool labels change in time; the read needs a static label")
        mask = np.ones(n_w, dtype=bool)
        pool = None
    else:
        labels = np.asarray(labels)
        if compartment is None:
            mask = np.ones(n_w, dtype=bool)
        else:
            try:
                mask = _integrals._compartment_mask(pack, {"pool_at_start": "comp_static"}, compartment)
            except ValueError as exc:
                _refuse("band_moments_compartment", str(exc))
        if not mask.any():
            _refuse("band_moments_compartment", "the requested compartment has no walkers")
        pools = np.unique(labels[mask])
        if pools.size != 1:
            _refuse("band_moments_compartment", f"the walkers read hold the pools {pools.tolist()}; name one compartment")
        pool = int(pools[0])
    spec = pack.substrate
    D = D_walk
    if spec is not None and pool is not None:
        stated = [p.D for p in spec.pools if p.id == pool]
        if stated and stated[0] is not None:
            D = float(stated[0])
    D = float(D)

    keep, weights = _integrals.counted_weights(pack, mask)                              # weight zero does not count

    def mean(x):
        return np.mean(x, axis=0) if weights is None else np.average(x, axis=0, weights=weights)

    coeffs = _compression.read_position_coeffs(arrays, dtype=np.float64)[mask][keep]   # (n, K + 2, 3)
    if direction is None:
        dirs = [np.eye(3)[i] for i in range(3)]
        u_report = None
    else:
        u_report = np.asarray(direction, dtype=np.float64)
        if u_report.shape != (3,) or not np.isfinite(u_report).all() or np.linalg.norm(u_report) == 0:
            _refuse("position_integrals", "a direction must be a finite nonzero 3-vector")
        u_report = u_report / np.linalg.norm(u_report)
        dirs = [u_report]

    n = int(keep.sum())
    S, tau = _compression.bridge_basis([ta, tb], K, T)                                   # (K, 2), (2,)
    q2, q4, stored2, stored4, per = [], [], [], [], []
    for u in dirs:
        c = coeffs @ u                                                                   # (n, K + 2)
        rounding = _rounding_variance(arrays, n_w, u, container)[mask][keep]
        a_fit, a_se, _ = level_fit(mean(c[:, 2:] ** 2), mean(rounding), K, T, D)
        a_wall, kind, reason = wall_a(spec, pool, u, D, T) if pool is not None else (None, None, "no pool label")
        a_use = a_wall if a_wall is not None else max(a_fit, 0.0)
        worst = max(a_fit, a_wall if a_wall is not None else 0.0)
        if worst / np.sqrt(K) > max_a_over_sqrt_k:
            _refuse("band_moments_wall_near", f"a / sqrt(K) = {worst / np.sqrt(K):.3f} (fitted a = {a_fit:.3f}, "
                    f"wall's a = {'none' if a_wall is None else format(a_wall, '.3f')}, K = {K}) is above the limit "
                    f"{max_a_over_sqrt_k:g}: the bands above K are not read off the stored ones; store more bands")
        v = missing_variance(a_use, K, T, D, ta, tb)
        v_se = 0.0 if a_wall is not None else abs(missing_variance(a_use + a_se, K, T, D, ta, tb) - v)
        d = (c[:, 1] * (tau[1] - tau[0])) + (c[:, 2:] @ (S[:, 1] - S[:, 0]))             # the stored part of x(t2) - x(t1)
        stored2.append(d ** 2)
        stored4.append(d ** 4)
        q2.append(d ** 2 + v)
        q4.append(d ** 4 + 6.0 * d ** 2 * v + 3.0 * v ** 2)
        per.append({"a": float(a_use), "a_fit": a_fit, "a_fit_se": a_se, "a_wall": a_wall, "wall_kind": kind,
                    "a_over_sqrt_k": float(a_use / np.sqrt(K)), "added_msd": float(v), "added_msd_se": float(v_se),
                    "stored_msd": float(mean(d ** 2)),
                    "a_gap": None if a_wall is None or a_wall == 0 else float(abs(a_fit - a_wall) / a_wall),
                    "a_source": "wall" if a_wall is not None else "fit", "wall_note": reason})
    result = summarise_moments(q2, q4, tb - ta, weights)
    added = float(np.mean([p["added_msd"] for p in per]))
    if added / result["msd"] > KURTOSIS_SHARE_LIMIT:
        if kurtosis:
            _refuse("band_moments_kurtosis_term", f"the added term is {added / result['msd']:.1%} of <dx^2>, above "
                    f"{KURTOSIS_SHARE_LIMIT:.0%}: K with and without the term lie too far apart there; ask "
                    f"kurtosis=False for D(t) alone, or read later times")
        result["K"] = result["K_se"] = result["K_model_error"] = None
    else:
        stored = summarise_moments(stored2, stored4, tb - ta, weights)
        result.update(K=(result["K"] + stored["K"]) / 2, K_se=(result["K_se"] + stored["K_se"]) / 2,
                      K_model_error=abs(stored["K"] - result["K"]) / 2)
    result.update({
        "n_walkers": n, "t1_s": _text(a_t), "t2_s": _text(b_t),
        "direction": None if u_report is None else [float(x) for x in u_report], "source": "bands",
        "msd_stored": float(np.mean([p["stored_msd"] for p in per])), "added_msd": added,
        "added_msd_se": float(np.mean([p["added_msd_se"] for p in per])), "added_share": added / result["msd"],
        "bands": int(K), "a_over_sqrt_k_limit": float(max_a_over_sqrt_k), "per_direction": per,
        "pool": pool, "weighted": weights is not None,
    })
    return result


def displacement_moments(pack, t1, t2, *, direction=None, compartment=None, max_a_over_sqrt_k=A_OVER_SQRT_K_LIMIT,
                         kurtosis=True):
    """MSD, D(t) and K(t) between two instants, with a standard error for each: the one read of the pack's displacement
    moments. Where the pack stores both instants in its column of exact positions they are read as they are and add no term
    (``source`` is ``"column"``, :func:`dmipy_replay.replay.position_integrals.displacement_moments`). Otherwise the
    stored bands answer (``source`` is ``"bands"``, :func:`band_moments`), with the term the bands above ``K`` add; a pack
    with neither is refused by name (``position_integrals_missing``)."""
    column = _integrals.FEATURE in pack.meta.get("requires", [])
    if column:
        try:
            return _integrals.displacement_moments(pack, t1, t2, direction=direction, compartment=compartment)
        except ValueError as exc:
            if not (str(exc).startswith("position_integrals_instant_missing") and stores_bands(pack)):
                raise
            try:
                return band_moments(pack, t1, t2, direction=direction, compartment=compartment,
                                    max_a_over_sqrt_k=max_a_over_sqrt_k, kurtosis=kurtosis)
            except ValueError as bands_exc:
                if str(bands_exc).startswith("band_moments_time"):
                    raise exc from None          # beyond the window: the column's refusal names the nearest stored instant
                raise
    return band_moments(pack, t1, t2, direction=direction, compartment=compartment,
                        max_a_over_sqrt_k=max_a_over_sqrt_k, kurtosis=kurtosis)
