"""Closed-form symmetry-orbit averages of a walker's phase read.

A walker's phase read is ``exp(i n . M)``: ``n`` the unit encoding direction (the gradient's, times the amplitude the
phase vector ``M`` was formed at), ``M`` the walker's accumulated phase vector ``(M_x, M_y, M_z)``, which is
``gamma`` times the integral of the waveform's time profile against the walker's position (linear in ``n``, so the
phase of a gradient along ``n`` is ``n . M``). When the substrate is symmetric the expectation of that read over the
symmetry orbit of ``n`` has a closed form per walker:

* axial symmetry about the unit axis ``a`` (a cylinder), ``n`` at polar angle ``theta`` from ``a`` and averaged over
  its azimuth ``alpha``:  ``E_alpha[exp(i n_alpha . M)] = exp(i cos(theta) M_a) J0(sin(theta) |M_perp|)``, with
  ``M_a = M . a`` and ``M_perp = M - M_a a`` (:func:`axial_orbit`);
* full rotation (a sphere), ``n`` averaged over the whole sphere:  ``E[exp(i n . M)] = sin|M| / |M|``
  (:func:`full_orbit`).

Averaging each walker over its orbit BEFORE averaging over walkers keeps the expectation of the replayed signal
exactly (the walker ensemble is symmetric, so the orbit average of the ensemble mean is the ensemble mean of the
orbit average) and lowers the variance of the estimate, because the orbit variance of each walker's read is
integrated out instead of sampled.

Where this plugs in. The phases come from the ONE band contraction (``replay._band_phase``) through
:meth:`~dmipy_replay.replay.replay.ReplayPack.walker_phases`: :func:`phase_vectors` calls it once with the three
coordinate directions at the same time profile and amplitude, which is ``M`` by linearity, and the averages here take
the place of the exponential ``replay._signal_factor`` forms from ``n . M`` (the per-walker routes' ``E``). Weights,
relaxation and the surface terms are the pack's ``ew`` as they are for :meth:`~ReplayPack.walker_signals`; the
ensemble mean is ``(ew[:, None] * E).sum(0) / w.sum()`` exactly as :meth:`~ReplayPack.replay` forms it.

The sinc is :func:`dmipy_replay.replay.dither._sinc` (``sin(x) / x``, 1 at 0); ``sin(x) / x`` is correct to roundoff
down to the smallest ``x`` (``sin(x)`` returns ``x`` itself once ``x**2 / 6`` is below half an ulp), so no series is
needed. J0 is scipy's (the ``pose`` extra, :func:`dmipy_replay._extras.need`: refused naming the extra where scipy is
absent), accurate to roundoff at every argument.
"""
from typing import NamedTuple

import numpy as np

from dmipy_analytic.constants import GAMMA

from .._extras import need
from .dither import _sinc

__all__ = ["axial_diffusion", "axial_orbit", "full_orbit", "phase_vectors", "walker_estimate"]


class WalkerEstimate(NamedTuple):
    value: np.ndarray
    se: np.ndarray
    bound: np.ndarray | None


def walker_estimate(w, ew, factors, *, alpha=None):
    """Complex mean and standard error from the same walker factors, one result per measurement.

    The numerator is ``sum(ew * factors)`` and the denominator is ``sum(w)``. The
    standard error uses the residual of that ratio on each walker. With a single
    walker the standard error is undefined (NaN). Set ``alpha`` for a pointwise
    empirical-Bernstein radius at confidence ``1 - alpha``. It requires equal
    positive sampling weights and effective factors of modulus at most one.
    """
    w, ew = np.asarray(w, float), np.asarray(ew, float)
    factors = np.asarray(factors)
    if w.ndim != 1 or ew.shape != w.shape or factors.shape[:1] != w.shape:
        raise ValueError("walker_estimate: weights and factors must share a walker axis")
    total = w.sum()
    if not np.isfinite(total) or total <= 0 or np.any(w < 0):
        raise ValueError("walker_estimate: statistical weights must be nonnegative with finite positive sum")
    keep = w > 0
    if np.any(ew[~keep] != 0):
        raise ValueError("walker_estimate: zero statistical weights require zero effective weights")
    if not np.all(keep):
        w, ew, factors = w[keep], ew[keep], factors[keep]
    shape = (w.size,) + (1,) * (factors.ndim - 1)
    numerator = ew.reshape(shape) * factors
    value = numerator.sum(axis=0) / total
    residual = numerator - w.reshape(shape) * value
    n = w.size
    variance = (np.abs(residual)**2).sum(axis=0)
    se = np.full(value.shape, np.nan) if n == 1 else np.sqrt(variance * (n / (n - 1))) / total
    bound = None
    if alpha is not None:
        if not (n > 1 and 0 < alpha < 1 and np.all(w == w[0]) and np.all(np.abs(numerator) <= w[0] * (1 + 1e-14))):
            raise ValueError("walker_estimate: the Bernstein bound needs two or more equal-weight walkers, "
                             "0 < alpha < 1 and |factor| <= 1")
        # Two one-sided bounds for each of the two coordinates, with range 2.
        log = np.log(8) - np.log(alpha)
        bound = np.sqrt(2 * log) * se + np.sqrt(2) * 14 * log / (3 * (n - 1))
    return WalkerEstimate(value, se, bound)


def axial_diffusion(pack, waveform, *, alpha=None, **read):
    """Read the straight-fibre signal and its Monte Carlo error.

    This integrates out only the Gaussian axial increments. The transverse
    gradient phase, susceptibility phase and relaxation remain on each walker.
    Read options are those of :meth:`ReplayPack.walker_signals`.
    """
    w, ew, factors = pack.walker_signals(waveform, axial_diffusion=True, **read)
    return walker_estimate(w, ew, factors, alpha=alpha)


def _axial_step(meta):
    """Validate the geometry and the producer's axial increment declaration."""
    spec = meta["substrate"]
    walls = spec["walls"]
    if not walls or any(
        s["kind"] != "cylinder" or s.get("length") is not None
        or not np.array_equal(np.abs(np.asarray(s.get("axis"), float)), [0, 0, 1])
        for s in (wall["surface"] for wall in walls)
    ) or spec["domain"]["boundary"][2] != "open":
        raise ValueError("axial_diffusion: the pack must declare straight, infinite cylinders parallel to open z")
    provenance = meta.get("provenance") or {}
    record = provenance.get("axial_diffusion") or {}
    if record.get("increment_law") != "independent_gaussian":
        raise ValueError("axial_diffusion: provenance.axial_diffusion must declare independent Gaussian axial increments")
    step = record.get("step_s")
    if step is None or not np.isfinite(step) or step <= 0:
        raise ValueError("axial_diffusion: provenance.axial_diffusion.step_s must state the positive physics step")
    if provenance.get("diffusivity_scaled") is not None:
        raise ValueError("axial_diffusion: read the walk at its recorded diffusivities and physics step")
    return float(step)


def _axial_step_cost(G, dt, edges):
    """Cumulative sum of gamma² F_z² step on the physics grid.

    The increment of a path linear through the step edges carries the
    step-average of F_z. It equals the midpoint value where F_z is linear.
    Integrate the held waveform exactly even when its knots fall inside a step.
    """
    from ._replay_kernel import _cumulative_at

    q, qt = _cumulative_at(G, dt, edges)
    primitive = edges * q[:, :, 0] - qt[:, :, 0]
    widths = np.diff(edges)
    area = np.diff(primitive, axis=1)
    return np.column_stack([np.zeros(G.shape[0]), np.cumsum(GAMMA**2 * area**2 / widths, axis=1)])


def _axial_run_cost(arrays, column, D, cost, step, *, event_clock_offset: float):
    from .compression import _occupancy_runs

    runs = _occupancy_runs(arrays, column)
    if column["kind"] == "static":
        if np.any((runs < 0) | (runs >= len(D))):
            raise ValueError("axial_diffusion: a compartment label has no declared diffusivity D")
        return D[runs, None] * cost[:, -1]

    offsets, times, labels, _ = runs
    if np.any((labels < 0) | (labels >= len(D))):
        raise ValueError("axial_diffusion: a compartment label has no declared diffusivity D")
    index = (times - event_clock_offset) / step
    start = np.rint(index).astype(np.int64)
    if (np.any(np.diff(offsets) < 1) or np.any(start < 0) or np.any(start >= cost.shape[1])
            or np.any(np.abs(index - start) > 1e-7) or np.any(start[offsets[:-1]] != 0)):
        raise ValueError("axial_diffusion: compartment events must lie on the walk's physics step grid")
    stop = np.r_[start[1:], 0]
    stop[offsets[1:] - 1] = cost.shape[1] - 1
    if np.any(stop < start):
        raise ValueError("axial_diffusion: compartment events are out of order")
    contributions = D[labels, None] * (cost[:, stop] - cost[:, start]).T
    return np.add.reduceat(contributions, offsets[:-1], axis=0)


def _axial_factor(meta, P, waveform, *, field_active):
    step = _axial_step(meta)
    channels = P["ch"]
    grid = channels.get("susceptibility_grid") or {}
    source = grid.get("source") or {}
    if field_active and source.get("kind") != "hollow_cylinder":
        raise ValueError("axial_diffusion: the active susceptibility-field term needs a transverse-only hollow-cylinder source")
    columns = (channels.get("compartment") or {}).get("columns") or []
    column = next((c for c in columns if c["name"] == "comp"), None)
    if column is None or column["kind"] not in ("static", "events") or any(c["name"] == "bound" for c in columns):
        raise ValueError("axial_diffusion: exact C1 compartment history without binding is required")
    spec = meta["substrate"]
    if column["kind"] == "static" and any(any(wall["permeability"].values()) for wall in spec["walls"]):
        raise ValueError("axial_diffusion: permeable cylinders need C1 compartment events")
    D = _axial_diffusivities(meta)
    dt = P["dt_wf"]
    _, last_start, last_duration = P["windows"][-1]
    duration = last_start + last_duration
    echo = waveform.echo_idx
    gradient = P["G_eff_full"]
    if echo * dt > duration * (1 + 1e-12):
        raise ValueError("axial_diffusion: the retained walk must reach the readout")
    if np.any(gradient[:, echo:]):
        raise ValueError("axial_diffusion: the scalar read requires zero gradient at and after the readout")
    G = gradient[:, :echo, 2:3]
    if not np.any(G):
        return np.ones((P["n_w"], gradient.shape[0]))
    m = np.sum(G, axis=1)
    if np.any(np.abs(m) > 1e-12 * np.sum(np.abs(G), axis=1)):
        raise ValueError("axial_diffusion: the axial gradient must balance at the readout")
    exponent = np.zeros((P["n_w"], G.shape[0]))
    from .compression import window_event_t0
    for seg, t0, T in P["windows"]:
        steps = round(T / step)
        if steps < 1 or abs(T / step - steps) > 1e-7:
            raise ValueError("axial_diffusion: the physics grid must divide each storage window")
        edges = t0 + np.arange(steps + 1) * step
        cost = _axial_step_cost(G, dt, edges)
        # A standalone window resets the waveform clock and retains the parent C1 clock: one map for both readers.
        exponent += _axial_run_cost(seg.arrays, column, D, cost, step,
                                   event_clock_offset=window_event_t0(seg.meta, t0, T))
    return np.exp(-exponent)


def _axial_diffusivities(meta):
    D = []
    for pool in meta["substrate"]["pools"]:
        if "D" not in pool:
            raise ValueError(f"axial_diffusion: pool {pool['name']!r} is missing D")
        value = pool["D"] if pool["D"] is not None else meta["walk_params"].get("diffusivity")
        if value is None or not np.isfinite(value) or value < 0:
            raise ValueError(f"axial_diffusion: pool {pool['name']!r} needs a finite nonnegative walk diffusivity D")
        D.append(value)
    return np.asarray(D, float)


def _vectors(M, name):
    M = np.asarray(M)
    if not np.issubdtype(M.dtype, np.floating):
        raise ValueError(f"{name}: the phase vectors are real floating point, got {M.dtype}")
    if M.ndim < 1 or M.shape[-1] != 3:
        raise ValueError(f"{name}: the phase vectors end in the three components (x, y, z), got shape {M.shape}")
    if not np.all(np.isfinite(M)):
        raise ValueError(f"{name}: the phase vectors are not all finite, so their read is not a signal")
    return M.astype(np.float64, copy=False)


def full_orbit(M):
    """``sin|M| / |M|`` ``(...)`` for the phase vectors ``M`` ``(..., 3)``: the read of each walker averaged over every
    direction of ``n`` (1 at ``M = 0``)."""
    M = _vectors(M, "full_orbit")
    return _sinc(np.sqrt(np.einsum("...i,...i->...", M, M)))


def axial_orbit(M, polar_angle, *, axis):
    """``exp(i cos(theta) M_a) J0(sin(theta) |M_perp|)`` ``(...)`` complex for the phase vectors ``M`` ``(..., 3)``:
    the read of each walker averaged over the azimuth of ``n`` about the unit ``axis`` at the polar angle
    ``polar_angle`` (radians, from the axis) to it. ``polar_angle`` broadcasts against ``M``'s leading axes.

    The axis has no default: it is the substrate's own (a cylinder's, the pack's ``substrate.walls[].surface.axis``),
    in the frame ``M`` is expressed in; it must have unit length."""
    M = _vectors(M, "axial_orbit")
    a = np.asarray(axis, np.float64)
    if a.shape != (3,) or not np.all(np.isfinite(a)) or abs(np.linalg.norm(a) - 1.0) > 1e-9:
        raise ValueError(f"axial_orbit: the axis is a finite unit 3-vector, got {axis!r}")
    theta = np.asarray(polar_angle, np.float64)
    if not np.all(np.isfinite(theta)):
        raise ValueError("axial_orbit: the polar angle is not finite")
    M_a = M @ a
    M_perp = np.sqrt(np.maximum(np.einsum("...i,...i->...", M, M) - M_a * M_a, 0.0))
    j0 = need("scipy.special").j0
    return np.exp(1j * np.cos(theta) * M_a) * j0(np.sin(theta) * M_perp)


def phase_vectors(pack, build, bvalues, **read):
    """``(w, ew, M)``: the walkers' weights and effective weights (:meth:`ReplayPack.walker_phases`) and the phase
    vectors ``M`` ``(n_w, n_b, 3)`` of the encoding ``build`` makes at each of ``bvalues``.

    ``build(directions, bvalues)`` returns a waveform (or a sequence holding one) of one row per direction and
    b-value, e.g. ``lambda d, b: pgse(d, delta, Delta, bvalues=b)``; it is called ONCE with the x, y and z unit
    directions at every b-value (b-major rows), so the three phases of one b are the same time profile at the same
    amplitude, and ``n . M`` is the phase of any direction at that b. ``read`` is passed to ``walker_phases``
    (``tol=``, ``K=``, ``tissue=`` ...).

    Restriction: ``M`` by linearity holds for the gradient term only. A susceptibility-field term (the pack's field
    with a tissue chi and a scanner B0, on a read that does not refocus it, e.g. a gradient echo) is the same for every
    direction, so ``n . M`` would carry it ``sum(n)`` times instead of once; such a read is refused by name
    (:meth:`~dmipy_replay.replay.replay.ReplayPack.field_term_active`). A refocused read (a spin echo) has no field
    term and is served."""
    b = np.asarray(bvalues, np.float64).reshape(-1)
    if b.size == 0 or not np.all(np.isfinite(b)):
        raise ValueError("phase_vectors: the b-values are a non-empty list of finite numbers")
    dirs = np.tile(np.eye(3), (b.size, 1))
    wf = build(dirs, np.repeat(b, 3))
    if pack.field_term_active(wf, **read):
        raise ValueError(
            "phase_vectors: this read carries a susceptibility-field term (the pack's field, the tissue's chi and the "
            "scanner's B0, not refocused by the sequence). It is the same for every gradient direction, so the phase "
            "vector M assembled from the x, y, z phases would carry it sum(n) times instead of once and n . M would not be "
            "the phase of a gradient along n; read walker_phases / walker_signals per direction, or use a read that "
            "refocuses the field (a spin echo) or leaves it inactive")
    w, ew, phi = pack.walker_phases(wf, **read)
    return w, ew, np.asarray(phi, np.float64).reshape(phi.shape[0], b.size, 3)
