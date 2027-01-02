"""Reversible binding on a stored free walk."""

from dataclasses import dataclass
from functools import partial

import numpy as np

from .events import EventList


@dataclass(frozen=True)
class _Coverage:
    geometry: str
    starts: tuple[str, ...]
    observable: str
    strength: float
    measurement: str


_FREE = ("free",)
_STARTS = ("free", "bound", "equilibrium")
_PLANES = "reflecting planes"
_CYLINDER = "one sealed cylinder"
_SPHERE = "one sealed sphere"
_ANNULUS = "water between concentric reflecting cylinders"
_CYLINDERS_IN = "packed sealed cylinders, interior water"
_CYLINDERS_OUT = "packed sealed cylinders, exterior water"
_SPHERES_IN = "packed sealed spheres, interior water"
_SPHERES_OUT = "packed sealed spheres, exterior water"
_TWO_RADII = "sealed cylinders of different radii"
_SHARE = "bound share"
_PULSES = "pulse-train M_z"

# Strength is kappa R / D, R the largest of several radii, and in a sheath the inner one, as it was measured. The error of a shared measurement is recorded as such.
_BINDING_COVERAGE = (
    _Coverage(_PLANES, _STARTS, _SHARE, 1, "SE at most 0.003"),
    _Coverage(_CYLINDER, _STARTS, _SHARE, 1, "within 3 SE (0.0015)"),
    _Coverage(_SPHERE, _FREE, _SHARE, 1, "SE at most 0.003"),
    _Coverage(_ANNULUS, _FREE, _SHARE, 1, "worst -0.0048 +/- 0.0013"),
    _Coverage(_CYLINDERS_IN, _FREE, _SHARE, 1, "SE at most 0.003"),
    _Coverage(_CYLINDERS_OUT, _FREE, _SHARE, 1, "SE at most 0.003"),
    _Coverage(_SPHERES_IN, _FREE, _SHARE, 1, "SE at most 0.004"),
    _Coverage(_SPHERES_OUT, _FREE, _SHARE, 1, "SE at most 0.004"),
    _Coverage(_TWO_RADII, _FREE, _SHARE, 1, "SE up to 0.006 for the smaller cylinder"),
    _Coverage(_PLANES, _FREE, _SHARE, 5, "shared worst +0.0066 +/- 0.0039"),
    _Coverage(_CYLINDER, _FREE, _SHARE, 5, "shared worst +0.0066 +/- 0.0039"),
    _Coverage(_SPHERE, _FREE, _SHARE, 5, "shared worst +0.0066 +/- 0.0039"),
    _Coverage(_ANNULUS, _FREE, _SHARE, 5, "shared worst +0.0066 +/- 0.0039"),
    _Coverage(_CYLINDERS_IN, _FREE, _SHARE, 5, "shared worst +0.0066 +/- 0.0039"),
    _Coverage(_CYLINDERS_OUT, _FREE, _SHARE, 5, "shared worst +0.0066 +/- 0.0039"),
    _Coverage(_PLANES, _STARTS, _PULSES, 1,
              "uneven timing at kappa R/D = 0.2, free +0.00235 +/- 0.00109, "
              "bound -0.00105 +/- 0.00131, equilibrium +0.00158 +/- 0.00098"),
    _Coverage(_CYLINDER, ("free",), _PULSES, 1, "uneven timing +0.0007 +/- 0.0007; whole cycles -0.0025 +/- 0.0010"),
    _Coverage(_CYLINDER, ("bound",), _PULSES, 1, "uneven timing 0.0004 +/- 0.0005; whole cycles -0.0040 +/- 0.0014"),
    _Coverage(_CYLINDER, ("equilibrium",), _PULSES, 1, "uneven timing 0.0004 +/- 0.0005; whole cycles -0.0019 +/- 0.0012"),
    _Coverage(_PLANES, _STARTS, _PULSES, 5, "thirty pulses, total before each: kappa R/D = 3.1 at most 0.0047 +/- 0.0033, 5 at most 0.0098 +/- 0.0038"),
    _Coverage(_CYLINDERS_IN, _STARTS, _PULSES, 1, "pores that share no water: the measurements of one sealed cylinder"),
    _Coverage(_ANNULUS, _STARTS, _PULSES, 1, "five uneven pulses, total before each: at most 0.0010 +/- 0.0005; thirty at kappa R/D = 1.5e-4 at most 0.0089 +/- 0.0034"),
    # between many cylinders a train was measured at binding so weak that a molecule's total contact alone counts, whatever the radii
    _Coverage(_CYLINDERS_OUT, _STARTS, _PULSES, 4.17e-4, "as between cylinders of different radii"),
    _Coverage(_TWO_RADII, _STARTS, _PULSES, 4.17e-4, "thirty pulses in five packings of up to 0.7 and 1 or 1.4 and 2 um, total before and after each: at most 0.0061 +/- 0.0025"),
)


def _unproven(detail, nearest):
    raise ValueError(f"binding_geometry_unproven: {detail}; nearest served case: {nearest}")


def _water_between_walls(faces):
    """The served name, smallest and largest radius of the water that touches ``faces``, ``[(wall, its side)]`` of several sealed cylinders; None for another picture."""
    if any(w.surface.kind != "cylinder" or w.surface.length is not None or w.surface.instances is None for w, _ in faces):
        return None
    sides = {side: [np.asarray(w.surface.instances.get(key), float) for w, at in faces if at == side for key in ("radii", "centers")]
             for side in ("inside", "outside")}
    inner, outer = sides["outside"], sides["inside"]             # the water lies outside its inner walls and inside its outer ones
    if inner and outer:
        a, b = (np.column_stack([np.concatenate(v[1::2]), np.concatenate(v[0::2])]) for v in (inner, outer))
        a, b = (v[np.lexsort(v.T[:-1])] for v in (a, b))
        if a.shape == b.shape and np.allclose(a[:, :-1], b[:, :-1], rtol=0, atol=1e-6 * b[:, -1].min()) and np.all(b[:, -1] > a[:, -1]):
            return _ANNULUS, float(a[:, -1].min()), float(a[:, -1].max())
        return None
    radii = np.concatenate((inner or outer)[0::2])
    one = np.all(radii == radii[0])
    if radii.size == 1:
        return (_CYLINDER, float(radii[0]), float(radii[0])) if outer else None
    return (_CYLINDERS_OUT if inner else _CYLINDERS_IN) if one else _TWO_RADII, float(radii.min()), float(radii.max())


def _binding_geometry(spec, water=None):
    """Recognise the reflecting cell of the seeded water, or of the pool ``water`` of a tissue whose waters do not mix."""
    if spec is None:
        _unproven("the substrate geometry is missing", _CYLINDER)
    walls = spec.walls
    if water is not None:
        faces = [(w, side) for w in walls for side, pool in (("inside", w.inside_pool), ("outside", w.outside_pool)) if pool == water]
        walls = [w for w, _ in faces]
    if any(wall.permeability_table is not None or wall.permeability.in_to_out or wall.permeability.out_to_in
           for wall in walls):
        _unproven("permeable walls", _PLANES if any(w.surface.kind == "plane" for w in walls) else _CYLINDER)
    if any(wall.surface.kind in ("mesh", "label_volume") for wall in walls):
        _unproven("mesh or segmented walls", _SPHERE)
    if spec.seeding.rule != "uniform_by_volume":
        _unproven(f"seeding rule {spec.seeding.rule!r}", "uniform volume in " + _CYLINDER)
    seeded = set(spec.seeding.pools)
    if water is not None:
        if water not in seeded:
            _unproven(f"no water was started in pool {water!r}", _CYLINDER)
        seeded = {water}
    wet = {p.id for p in spec.pools if p.water_fraction is not None and p.water_fraction > 0}
    if not seeded or not seeded <= wet or any(p.on_surface is not None for p in spec.pools):
        _unproven("the seeded pools are not volume water", _CYLINDER)
    domain = spec.domain
    boundary = tuple(domain.boundary)
    if not walls and len(seeded) == 1 and boundary.count("reflect") == 1:
        axis = boundary.index("reflect")
        half = (domain.box_max[axis] - domain.box_min[axis]) / 2
        return _PLANES, half, half

    if len(walls) == 1:
        wall = walls[0]
        surface = wall.surface
        kind = surface.kind
        if kind in ("cylinder", "sphere") and surface.length is None:
            inside = seeded == {wall.inside_pool}
            outside = wall.outside_pool is not None and seeded == {wall.outside_pool}
            if surface.instances is None:
                radii = [surface.radius] if surface.radius is not None else []
            else:
                radii = surface.instances.get("radii") or []
            if len(radii) == 1 and inside and "reflect" not in boundary:
                return (_CYLINDER if kind == "cylinder" else _SPHERE), float(radii[0]), float(radii[0])
            if len(radii) > 1 and (inside or outside) and "reflect" not in boundary:
                if kind == "sphere" and len(set(radii)) == 1:
                    return (_SPHERES_IN if inside else _SPHERES_OUT), float(min(radii)), float(max(radii))
                if kind == "cylinder":
                    if len(set(radii)) == 1:
                        return (_CYLINDERS_IN if inside else _CYLINDERS_OUT), float(min(radii)), float(max(radii))
                    return _TWO_RADII, float(min(radii)), float(max(radii))

    if len(walls) == 2 and "reflect" not in boundary and all(
        w.surface.kind == "cylinder" and w.surface.instances is None and w.surface.length is None
        and w.surface.radius is not None and w.surface.center is not None and w.surface.axis is not None
        for w in walls
    ):
        inner, outer = sorted(walls, key=lambda w: float(w.surface.radius))
        a, b = inner.surface, outer.surface
        if (seeded == {outer.inside_pool} == {inner.outside_pool} and b.radius > a.radius
                and not np.any(np.cross(a.axis, b.axis))
                and not np.any(np.cross(np.subtract(a.center, b.center), a.axis))):
            return _ANNULUS, float(a.radius), float(a.radius)

    if water is not None and "reflect" not in boundary and faces:
        found = _water_between_walls(faces)
        if found is not None:
            return found
    kinds = ", ".join(sorted({wall.surface.kind for wall in walls}))
    _unproven(kinds if kinds else "domain boundaries", _PLANES if not walls or kinds == "plane" else _CYLINDER)


def binding_coverage(spec, diffusivity, kappa, start, observable, water=None):
    """Require a measured cell and return its evidence and diffusion time."""
    geometry, radius, largest_radius = _binding_geometry(spec, water)
    if not np.isfinite(radius) or radius <= 0:
        _unproven("missing positive radius or half-width", geometry)
    if diffusivity is None or not np.isfinite(diffusivity) or diffusivity <= 0:
        raise ValueError("binding_diffusivity_missing: binding needs a positive stored diffusivity")
    strength = kappa * largest_radius / diffusivity
    rows = [row for row in _BINDING_COVERAGE if row.geometry == geometry]
    matching = [row for row in rows if row.observable == observable and start in row.starts]
    for row in matching:
        if strength <= row.strength:
            return row, radius ** 2 / diffusivity
    if matching:
        largest = max(row.strength for row in matching)
        _unproven(f"kappa R/D = {strength:g} exceeds {largest:g} for {geometry}, {start} start, {observable}",
                  f"{geometry}, {start} start, {observable}, kappa R/D <= {largest:g}")
    nearest = f"{geometry}, free start, bound share" if rows else f"{_CYLINDER}, free start, {observable}"
    _unproven(f"{geometry}, {start} start, {observable}", nearest)


@dataclass(frozen=True)
class ContactBandOffset:
    """Reference contact-band bias in total M_z and the reference cell's dimensionless settings."""

    band_s_over_diffusion_s: float
    mz_offset: float | None
    se: float | None
    measurement: str


def contact_band_offset(ratio):
    if ratio > 0.113:
        return ContactBandOffset(ratio, None, None, "not measured at this band")
    return ContactBandOffset(
        ratio, -0.0034, 0.0006,
        "Largest offset measured in total M_z at kappa R/D = 1, dwell = 0.3 R^2/D, T/K = 0.11 R^2/D: one pulse of "
        "60 ms and 100 Hz, 1030 Hz off resonance. One walk read with bands of T/K = 0.22, 0.11, 0.054 and 0.027 R^2/D "
        "gave -0.0075, -0.0032, -0.0021 and -0.0018: the bands' part falls with the square of T/K and is about half of it "
        "at 0.11. In pulse trains the offset was -0.0012 +/- 0.0002, and at kappa R/D = 0.2 with dwell = 1.5 R^2/D it was "
        "within SE in both.",
    )


def binding_parameters(kappa, tau):
    """Validate the scalar reactivity and dwell before any contact is read."""
    from collections.abc import Mapping

    if isinstance(kappa, Mapping) or np.ndim(kappa) != 0:
        raise ValueError("binding_strength_table_unsupported: kappa must be one scalar on reflecting walls")
    if isinstance(tau, Mapping) or np.ndim(tau) != 0:
        raise ValueError("binding_dwell_invalid: tau must be one scalar")
    try:
        kappa, tau = float(kappa), float(tau)
    except (TypeError, ValueError, OverflowError) as err:
        raise ValueError("binding_parameters_invalid: kappa and tau must be real scalars") from err
    if not np.isfinite(kappa) or kappa < 0:
        raise ValueError("binding_kappa_invalid: kappa must be finite and non-negative")
    if kappa > 0 and tau == np.inf:
        raise ValueError("binding_endless_dwell: tau must be finite for positive kappa")
    if np.isnan(tau) or tau < 0 or (kappa > 0 and tau == 0):
        raise ValueError("binding_dwell_nonpositive: tau must be positive for positive kappa")
    return kappa, tau


def _mix_counter(counter):
    """Mix unsigned counters for reproducible per-walker encounter draws."""
    counter = (counter ^ (counter >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    counter = (counter ^ (counter >> 27)) * np.uint64(0x94D049BB133111EB)
    return counter ^ (counter >> 31)


def _uniforms(seed, walker, ordinal):
    keys = np.random.SeedSequence(seed).generate_state(3, dtype=np.uint64)
    counter = _mix_counter(ordinal.astype(np.uint64)) ^ walker.astype(np.uint64)
    bits = _mix_counter(counter[:, None] ^ keys)
    # Use the midpoints of the 52-bit bins so every draw is strictly inside (0, 1).
    return ((bits >> 12).astype(np.float64) + 0.5) * 2.0**-52


def _physical_events(n_walkers, walker, starts, releases, end):
    times = np.stack((starts, releases), axis=1)
    event_mask = (times <= end) & (releases > starts)[:, None]
    adjacent = (walker[:-1] == walker[1:]) & (releases[:-1] == starts[1:])
    joins = adjacent & event_mask[:-1, 1] & event_mask[1:, 0]
    event_mask[:-1, 1] &= ~joins
    event_mask[1:, 0] &= ~joins
    event_counts = np.bincount(walker, weights=event_mask.sum(axis=1), minlength=n_walkers)
    return EventList(np.r_[0, np.cumsum(event_counts, dtype=np.int64)], times[event_mask],
                     np.broadcast_to(np.array([1, 0], np.uint8), times.shape)[event_mask])


@dataclass(frozen=True)
class BindingSignal:
    """The ensemble vector, componentwise SE, and effective walker counts at each sample.

    Low effective samples are indices into the read's times. A zero component
    has no effective walkers. A sample is flagged when any contributing
    component is below the limit, or the entire signal has zero support.
    """

    signal: np.ndarray
    se: np.ndarray
    effective_walkers: np.ndarray
    low_effective_samples: tuple[int, ...]


@dataclass(frozen=True)
class BindingRead:
    """Pool-resolved acquisition and its binding settings.

    The RF offset and its SE are sampled in M_z units. The error estimate
    scales the largest absolute signed train offset across both pools.
    """

    times: np.ndarray
    free: BindingSignal
    bound: BindingSignal
    total: BindingSignal
    bound_share: np.ndarray
    seed: int
    kappa: float
    tau: float
    bound_share_se: np.ndarray
    start: str
    window: float | None
    variance_factor: float | None
    window_local_time: float | None
    window_normalization: str | None

    resolved: tuple[bool | None, ...]
    cohort_error: np.ndarray
    rf_step_s: float | None
    rf_mz_offset: np.ndarray
    rf_mz_offset_se: np.ndarray
    rf_mz_error_estimate: float
    effective_walkers_limit: int
    contact_band_offset: ContactBandOffset
    coverage_measurement: str


# In the well-mixed off-resonance train with 1,024 walkers, 696 of 758
# intervals covered the frozen longitudinal value at effective counts from
# 400 to 800, and 216 of 220 did at counts of 800 or more. This diagnostic
# identifies low support and does not establish coverage for other trains.
BINDING_EFFECTIVE_WALKERS_LIMIT = 800


def contact_resolution(times, rf, *, band_s, diffusion_s, early_error=True):
    """Apply the measured cohort resolution only within its tested band range."""
    ratio = band_s / diffusion_s
    error = next((error for upper, error in ((0.38, 0.020), (1.0, 0.027), (7.2, 0.055))
                  if ratio <= upper), None)
    if error is None:
        return (None,) * len(times), np.full(len(times), np.nan)
    windows = [pulse.window for pulse in rf]
    ends = np.sort([0.0, *(end for _, end in windows)])
    preceding = ends[np.searchsorted(ends, times, side="right") - 1]
    needed = 3 * band_s
    resolved = times >= np.nextafter(preceding + needed, -np.inf)
    # A sample at a pulse's first instant is still the state before that pulse; the margin absorbs the rounding of
    # the start (centre minus half the duration), far below any band's time.
    margin = 1e-9 * band_s
    for start, end in windows:
        resolved &= ~((times > start + margin) & (times < end))
    return tuple(bool(v) for v in resolved), np.where(resolved | (not early_error), np.nan, error)


def binding_signal(values, weights):
    """Estimate the ratio and its paired, per-walker standard error."""
    n = weights.size
    scale = weights.mean()
    signal = values.mean(axis=0) / scale
    residual = values - weights.reshape((n,) + (1,) * (values.ndim - 1)) * signal
    se = (residual.std(axis=0, ddof=1) / (np.sqrt(n) * scale)
          if n > 1 else np.full(values.shape[1:], np.nan))
    absolute = np.abs(values)
    square_sum = np.sum(absolute ** 2, axis=0)
    effective = np.divide(absolute.sum(axis=0) ** 2, square_sum,
                          out=np.zeros_like(square_sum, dtype=float), where=square_sum > 0)
    low = effective < BINDING_EFFECTIVE_WALKERS_LIMIT
    if low.ndim > 1:
        low = np.any(low & (square_sum > 0), axis=-1) | np.all(square_sum == 0, axis=-1)
    return BindingSignal(signal, se, effective, tuple(np.flatnonzero(low).tolist()))


def _binding_relaxation(T1_free, T2_free, T1_bound, T2_bound):
    for name, value in (("T1_free", T1_free), ("T2_free", T2_free),
                        ("T1_bound", T1_bound), ("T2_bound", T2_bound)):
        if not value > 0:
            raise ValueError(f"binding_relaxation_invalid: {name} must be positive")


def _homogeneous_rf(rf, times, dt, step, initial_mz, relaxation, longitudinal):
    """Sample the train's longitudinal trajectory in each homogeneous pool."""
    T1_free, T2_free, T1_bound, T2_bound = relaxation
    pools = EventList([0, 0, 1], [0], [1])
    vectors, _ = read_binding_bloch(
        pools, times, rf, dt, T1_free=T1_free, T2_free=T2_free, T1_bound=T1_bound,
        T2_bound=T2_bound, initial_mz=initial_mz, longitudinal=longitudinal,
        rf_step_s=step, walker_block_size=2,
    )
    return vectors[:, :, 2].T


# Allow room for exchange during a pulse and for departures from second-order convergence.
_RF_OFFSET_SAFETY = 2.0


def binding_rf_accuracy(rf, times, dt, *, relaxation, initial_mz, longitudinal, rf_step_s, rf_step_error):
    """Estimate train-wide RF discretization using half steps in both homogeneous pools."""
    _binding_relaxation(*relaxation)
    if not np.isfinite(rf_step_error) or rf_step_error < np.finfo(float).eps:
        raise ValueError("binding_rf_error_invalid: rf_step_error must be finite and at least machine epsilon")
    if rf_step_s is not None and (not np.isfinite(rf_step_s) or rf_step_s <= 0):
        raise ValueError("binding_rf_step_invalid: rf_step_s must be positive and finite")
    pulses = [pulse for pulse in rf if not pulse.is_hard]
    if not pulses:
        # A hard rotation has no RF raster error.
        return None, np.zeros((times.size, 2)), 0.0

    def train_outputs(step):
        return _homogeneous_rf(rf, times, dt, step, initial_mz, relaxation, longitudinal)

    step = min(dt, 25e-6 if rf_step_s is None else rf_step_s)
    coarse = train_outputs(step)
    while True:
        fine = train_outputs(step / 2)
        offsets = (4 / 3) * (coarse - fine)
        estimate = _RF_OFFSET_SAFETY * float(np.max(np.abs(offsets)))
        if rf_step_s is not None or estimate <= rf_step_error:
            return step, offsets, estimate
        step /= 2
        coarse = fine
        if max(p.duration_s for p in pulses) / step > 1 << 18:
            raise ValueError("binding_rf_error_unresolved: the pulse error requires a finer raster")


#: walkers taken through the pulses together: every step of a pulse is one call for all of them, whatever their number. Where pulses overlap each walker has a
#: line of time of its own, which costs memory
_WALKERS_TOGETHER, _WALKERS_OVERLAPPING = 4096, 128


def read_binding_bloch(events, times, rf, dt, *, T1_free, T2_free, T1_bound, T2_bound,
                       initial_mz, longitudinal, rf_step_s, walker_block_size):
    """Share the two homogeneous pulse maps and split the raster only at exchange events."""
    _binding_relaxation(T1_free, T2_free, T1_bound, T2_bound)
    n_walkers = events.n_walkers
    if n_walkers == 0:
        raise ValueError("binding_record_invalid: the pack has no walkers")
    if walker_block_size is not None and (not isinstance(walker_block_size, (int, np.integer)) or walker_block_size <= 0):
        raise ValueError("binding_block_size_invalid: walker_block_size must be a positive integer")
    from ..acquisition.rf import RFSchedule, _LONGITUDINAL_PREPARATIONS
    rf = RFSchedule(rf)
    end = max(dt, np.ceil(times[-1] / dt) * dt)
    if end < times[-1]:
        end += dt
    if longitudinal not in ("decay", "recover"):
        raise ValueError(f'longitudinal must be "decay" or "recover", got {longitudinal!r}')
    for pulse in rf:
        start, _ = pulse.window
        if not pulse.is_hard and start < -1e-9 * dt:
            raise ValueError(f"rf_pulse_starts_before_sequence: centre {pulse.label!r} at "
                             f"{pulse.duration_s / 2:g} s or later")
        if pulse.t_s < -1e-9 * dt or start > end + 1e-9 * dt:
            raise ValueError(f"RF event lies outside the walk [0, {end:.6g}] s")
    if longitudinal == "decay" and (np.isfinite(T1_free) or np.isfinite(T1_bound)):
        next_starts = [pulse.window[0] for pulse in rf[1:]] + [end]
        for pulse, following in zip(rf, next_starts):
            if (pulse.label in _LONGITUDINAL_PREPARATIONS
                    and min(following, end) - max(pulse.window[1], 0) > 1e-6 * dt):
                raise ValueError(f"bloch_longitudinal_recovery: {pulse.label!r} with finite T1 requires "
                                 'longitudinal="recover"')
    windows = sorted(pulse.window for pulse in rf if not pulse.is_hard)
    overlap = any(a[1] > b[0] for a, b in zip(windows, windows[1:]))
    overlap |= any(lo < p.t_s < hi for lo, hi in windows for p in rf if p.is_hard)
    step = 10e-6 if rf_step_s is None else rf_step_s
    rates = 1 / np.array([[T1_free, T2_free], [T1_bound, T2_bound]])
    recover = longitudinal == "recover"
    if overlap:
        propagate = partial(_binding_overlapping_block, times=times, rf=rf, dt=dt, step=step,
                            rates=rates, recover=recover, initial_mz=initial_mz)
        return _binding_blocks(events, times, walker_block_size or _WALKERS_OVERLAPPING, propagate)
    hard: dict[float, list[tuple[float, float]]] = {}
    pulses: dict[tuple[float, float], tuple] = {}
    boundaries = set(times)
    for pulse in rf:
        lo, hi = pulse.window
        if pulse.is_hard:
            t = max(0.0, lo)
            if t <= times[-1]:
                hard.setdefault(t, []).append((np.deg2rad(pulse.flip_deg), np.deg2rad(pulse.axis_deg)))
                boundaries.add(t)
        elif (right := min(hi, times[-1])) > (left := max(lo, 0.0)):
            cuts = np.r_[left, times[(times > left) & (times < right)], right]
            boundaries.update(cuts)
            pulses.update(_binding_pulse_segments(pulse, cuts, dt, step, rates, recover))

    propagate = partial(_binding_block, times=times, intervals=sorted(boundaries), pulses=pulses,
                        hard=hard, rates=rates, recover=recover, initial_mz=initial_mz)
    return _binding_blocks(events, times, walker_block_size or _WALKERS_TOGETHER, propagate)


def _binding_blocks(events, times, block_size, propagate):
    n = events.n_walkers
    vectors = np.empty((n, times.size, 3))
    mask = np.empty((n, times.size), bool)
    for first in range(0, n, block_size):
        stop = min(first + block_size, n)
        a, b = events.offsets[[first, stop]]
        block = EventList(events.offsets[first:stop + 1] - a, events.t[a:b], events.label[a:b])
        vectors[first:stop], mask[first:stop] = propagate(block)
    return vectors, mask


def _binding_decay(vectors, length, rates, recover):
    """Relax one uninterrupted residence."""
    exponent = -np.asarray(length)[..., None] * rates
    e1, e2 = np.moveaxis(np.exp(exponent), -1, 0)
    x, y, z = vectors.T
    source = -np.expm1(exponent[..., 0]) if recover else 0.0
    return np.stack((e2 * x, e2 * y, e1 * z + source), axis=-1)


def _exponentials(generators):
    """``exp`` of a batch of small matrices ``(n, 4, 4)`` by scaling, a Taylor sum and squaring."""
    norm = np.abs(generators).sum(axis=-1).max(axis=-1)
    halvings = np.ceil(np.log2(np.maximum(norm, 0.25) / 0.25)).astype(int)            # each matrix its own, so no answer depends on its company
    scaled = generators / (2.0 ** halvings)[:, None, None]
    total = term = np.broadcast_to(np.eye(generators.shape[-1]), generators.shape)
    for order in range(1, 11):                                # 0.25^11 / 11! is below 1e-14
        term = term @ scaled / order
        total = total + term
    for done in range(halvings.max(initial=0)):
        more = halvings > done
        total[more] = total[more] @ total[more]
    return total


def _binding_rotation(vectors, length, nutation, axis, rates, recover, begin, carrier):
    """Play a constant pulse amplitude for ``length`` from ``begin``, relaxation and carrier offset at the same time, exactly.

    In the frame that turns with the carrier the Bloch equation has constant coefficients; the water frame is entered and left by the
    carrier's phase at the two ends."""
    start, offset_hz = carrier
    n = len(vectors)
    length, nutation, axis = (np.broadcast_to(v, n) for v in (length, nutation, axis))
    rates = np.broadcast_to(rates, (n, 2))
    generator = np.zeros((n, 4, 4))
    ux, uy = nutation * np.cos(axis), nutation * np.sin(axis)
    turn = 2 * np.pi * offset_hz
    generator[:, 0, 0] = generator[:, 1, 1] = -rates[:, 1]
    generator[:, 2, 2] = -rates[:, 0]
    generator[:, 0, 1], generator[:, 1, 0] = turn, -turn
    generator[:, 0, 2], generator[:, 2, 0] = uy, -uy
    generator[:, 1, 2], generator[:, 2, 1] = -ux, ux
    if recover:
        generator[:, 2, 3] = rates[:, 0]

    def turned(v, at, sign):
        if offset_hz == 0.0:
            return v
        phase = sign * turn * (at - start)
        c, s = np.cos(phase), np.sin(phase)
        return np.stack((c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]), axis=-1)

    state = np.c_[turned(vectors, begin, -1.0), np.ones(n)]
    after = np.einsum("wij,wj->wi", _exponentials(generator * length[:, None, None]), state)
    return turned(after[:, :3], begin + length, 1.0)


def _pulse_cells(event, h):
    """Return the common raster, integrated flip and axis of each RF cell."""
    lo, hi = event.window
    nsub = max(1, int(np.ceil(event.duration_s / h - 1e-9)))
    cells = np.linspace(lo, hi, nsub + 1)
    flips, axes = event.flip_split(nsub)
    # A sampled envelope with a single cell still has a signed/complex RF axis.
    if nsub == 1 and event.envelope is not None:
        axes += np.angle(np.sum(event.envelope.b1))
    return cells, flips, axes


def _binding_pulse_segments(pulse, boundaries, dt, step, rates, recover):
    """Build the common cells and two affine operators between each pair of samples."""

    constant = pulse.envelope is None or bool(np.all(pulse.envelope.b1 == pulse.envelope.b1[0]))
    cells, flips, axes = _pulse_cells(pulse, pulse.duration_s if constant else min(dt, step))   # a constant amplitude is one exact cell
    carrier = (pulse.window[0], pulse.offset_hz)
    affine_basis = np.vstack((np.eye(3), np.zeros(3)))
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        edges = np.unique(np.r_[left, cells[(cells > left) & (cells < right)], right])
        lengths = np.diff(edges)
        mids = (edges[:-1] + edges[1:]) / 2
        cell = np.clip(np.searchsorted(cells, mids, side="right") - 1, 0, flips.size - 1)
        nutation = (flips / np.diff(cells))[cell]
        axis = axes[cell]
        operators = np.zeros((lengths.size, 2, 4, 4))
        for pool in (0, 1):
            # One batched calculation of the affine columns for every raster cell.
            basis = np.broadcast_to(affine_basis[:, None, :], (4, lengths.size, 3))
            mapped = np.stack([
                _binding_rotation(v, lengths, nutation, axis, rates[pool], recover, edges[:-1], carrier) for v in basis
            ], axis=-1)
            operators[:, pool, :3, :3] = mapped[:, :, :3] - mapped[:, :, 3:]
            operators[:, pool, :3, 3] = mapped[:, :, 3]
            operators[:, pool, 3, 3] = 1
        combined = operators[0]
        for op in operators[1:]:
            combined = op @ combined
        yield (left, right), (edges, nutation, axis, carrier, operators, combined)


def _binding_advance(state, pos, pool, next_event, event_time, event_pool, rows, left, right, rates,
                     recover, pulse=None):
    """Advance rows in parallel, consuming one event per active walker in each round."""
    begin = np.broadcast_to(left, rows.shape).copy()
    keep = rows
    while keep.size:
        active = event_time[pos[keep]] < right
        split = keep[active]
        length = np.minimum(event_time[pos[keep]], right) - begin
        args = state[keep, :3], length
        if pulse is None:
            state[keep, :3] = _binding_decay(*args, rates[pool[keep]], recover)
        else:
            nutation, axis, carrier = pulse
            state[keep, :3] = _binding_rotation(*args, nutation, axis, rates[pool[keep]], recover, begin, carrier)
        begin = event_time[pos[split]]
        pool[split] = event_pool[pos[split]]
        pos[split] = next_event[pos[split]]
        keep = split


def _binding_apply(state, rows, pool, operator):
    state[rows] = np.einsum("wij,wj->wi", operator[pool[rows]], state[rows])


def _binding_block(events, times, intervals, pulses, hard, rates, recover, initial_mz):
    from .bloch import _rf_increment
    from .events import events_at_instants

    n = events.n_walkers
    end = events.n_events
    event_time = np.r_[events.t, np.inf]
    event_pool = np.r_[events.label, 0]
    next_event = np.arange(1, end + 1)
    next_event[events.offsets[1:][events.counts > 0] - 1] = end
    pos = np.where(events.counts > 0, events.offsets[:-1], end)
    state = np.zeros((n, 4))
    state[:, 2] = initial_mz
    state[:, 3] = 1
    pool = np.zeros(n, int)
    rows = np.arange(n)
    out = np.empty((n, times.size, 3))
    slots = {t: i for i, t in enumerate(times)}

    for j, left in enumerate(intervals):
        for flip, axis in hard.get(left, ()):
            state[:, :3] = _rf_increment(state[:, :3].T, flip, axis).T
        if left in slots:
            out[:, slots[left]] = state[:, :3]
        if j + 1 == len(intervals):
            break
        right = intervals[j + 1]
        at_start = rows[event_time[pos] == left]
        pool[at_start] = event_pool[pos[at_start]]
        pos[at_start] = next_event[pos[at_start]]
        pulse = pulses.get((left, right))
        if pulse is None:
            _binding_advance(state, pos, pool, next_event, event_time, event_pool, rows, left, right, rates, recover)
            continue
        edges, nutation, axes, carrier, operators, combined = pulse
        crosses = event_time[pos] < right
        _binding_apply(state, rows[~crosses], pool, combined)
        changing = rows[crosses]
        if not changing.size:
            continue
        for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            split = event_time[pos[changing]] < b
            _binding_apply(state, changing[~split], pool, operators[i])
            if split.any():
                _binding_advance(state, pos, pool, next_event, event_time, event_pool,
                                 changing[split], a, b, rates, recover, (nutation[i], axes[i], carrier))
    return out, events_at_instants(events, np.zeros(n, bool), times)


def _binding_overlapping_rotations(rf, times, dt, step, cuts):
    """Build per-walker midpoint rotations in schedule order before sorting by time."""
    from ..acquisition.rf import rf_carrier_phase

    n = cuts.shape[0]
    end = times[-1]
    atol = 1e-9 * dt
    instants, flips, axes = [], [], []
    for pulse in rf:
        start, stop = pulse.window
        left, right = max(0.0, start), min(end, stop)
        if pulse.is_hard:
            if start <= end:
                instants.append(np.full((n, 1), left))
                flips.append(np.full((n, 1), np.deg2rad(pulse.flip_deg)))
                axes.append(np.full((n, 1), np.deg2rad(pulse.axis_deg)))
        elif right > left:
            cells, flip, axis = _pulse_cells(pulse, min(dt, step))
            walk = np.arange(np.ceil(left / dt), np.floor(right / dt) + 1) * dt
            common = np.r_[walk, cells, times]
            # Include the closing edge even for a row with no padded event there.
            common = np.r_[left, common[(common > left) & (common < right)], right, right]
            own = np.where((cuts > left) & (cuts < right), cuts, right)
            edges = np.sort(np.column_stack((np.broadcast_to(common, (n, common.size)), own)), axis=1)
            midpoints = (edges[:, 1:] + edges[:, :-1]) / 2
            cell = np.clip(np.searchsorted(cells, midpoints, side="right") - 1, 0, flip.size - 1)
            ax = axis[cell]
            if pulse.offset_hz != 0.0:
                ax = ax - rf_carrier_phase(pulse.offset_hz, start, stop, start, midpoints, atol=atol)
            instants.append(midpoints)
            flips.append((flip / np.diff(cells))[cell] * np.diff(edges, axis=1))
            axes.append(ax)
    if not instants:
        empty = np.empty((n, 0))
        return empty, empty, empty
    return np.concatenate(instants, axis=1), np.concatenate(flips, axis=1), np.concatenate(axes, axis=1)


def _binding_overlapping_block(events, times, rf, dt, step, rates, recover, initial_mz):
    from .bloch import _rf_increment

    n = events.n_walkers
    end = times[-1]
    counts = events.counts
    rows = np.repeat(np.arange(n), counts)
    cols = np.arange(events.n_events) - events.offsets[rows]
    cut_times = np.full((n, int(counts.max(initial=0))), end)
    labels = np.full(cut_times.shape, -1, dtype=int)
    keep = events.t <= end
    cut_times[rows[keep], cols[keep]] = events.t[keep]
    labels[rows[keep], cols[keep]] = events.label[keep]

    turns, flips, axes = _binding_overlapping_rotations(rf, times, dt, step, cut_times)
    samples = np.broadcast_to(times, (n, times.size))
    timeline = np.column_stack((turns, cut_times, samples))
    order = np.argsort(timeline, axis=1, kind="stable")
    timeline = np.take_along_axis(timeline, order, axis=1)
    state = np.zeros((n, 3))
    state[:, 2] = initial_mz
    pool = np.zeros(n, dtype=int)
    vectors = np.empty((n, times.size, 3))
    mask = np.empty((n, times.size), bool)
    previous = np.zeros(n)
    for t, slot in zip(timeline.T, order.T):
        state = _binding_decay(state, t - previous, rates[pool], recover)
        rotation = np.flatnonzero(slot < turns.shape[1])
        turn_slot = slot[rotation]
        state[rotation] = _rf_increment(state[rotation].T, flips[rotation, turn_slot], axes[rotation, turn_slot]).T
        is_event = (slot >= turns.shape[1]) & (slot < turns.shape[1] + cut_times.shape[1])
        event = np.flatnonzero(is_event)
        label = labels[event, slot[event] - turns.shape[1]]
        valid = label >= 0
        pool[event[valid]] = label[valid]
        sample_slot = slot - turns.shape[1] - cut_times.shape[1]
        read = np.flatnonzero(sample_slot >= 0)
        vectors[read, sample_slot[read]] = state[read]
        mask[read, sample_slot[read]] = pool[read]
        previous = t
    return vectors, mask
