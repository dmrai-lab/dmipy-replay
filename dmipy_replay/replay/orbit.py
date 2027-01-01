"""Closed-form symmetry-orbit averages of a walker's phase read, and the field-scope rule that gates them.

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
exactly where the weighted JOINT ensemble of the selected walkers — their diffusion phases, their field phases and
their weights together — is invariant under the orbit, with each walker's own field phase carried along: the orbit
average of the ensemble mean is then the ensemble mean of the orbit average. It lowers the variance of the estimate,
because the orbit variance of each walker's read is integrated out instead of sampled. The diffusion phase of an
individual walker generally CHANGES around the orbit; only the ensemble is invariant, which is why the reads act on a
whole declared symmetry (:func:`symmetry`: coaxial impermeable cylinders or concentric spheres, the walkers never
reaching the domain box) and refuse an arbitrary walker mask or caller weights. The axis of an axial average is the
declared one written in the frame of the phase vectors (:func:`read_axis`): the stored frame, or the lab frame when
the read poses the specimen with ``orientation=``.

**The field-scope rule.** The orbit average replaces a walker's whole read — gradient phase plus susceptibility-field
phase — by an average of its diffusion phase alone, with the walker's own field phase carried along unchanged
(:func:`phase_split` returns the two parts separately for exactly this). That replacement keeps the expectation
only where the weighted JOINT ensemble — each walker's diffusion phase, its own field phase and its weight together —
is invariant under the orbit, with the field phase carried along; no single walker's phase is invariant. A field phase
that is the same number for every walker of the compartment factors out of the orbit average and satisfies this; one
that varies with the walker's orientation about the axis is correlated with its diffusion phase, and rotating only
the diffusion phase breaks that correlation. So the scope is declared per compartment, decided by the reader from the pack's declared field structure (:func:`field_scopes`):

* ``"off"`` — the pack declares no susceptibility field (no magnetic pool), or the read carries no field term: the
  plan the read RESOLVES to reads no field mode. A spin echo is not field-free by itself: whether a stated plan
  (``tol=0.25``, say) drops its residual depends on the read; the default read (``tol=None``) keeps every one. It dropped all 16 field modes of the committed short spin echo
  (the default, ``tol=None``, keeps a residual of 0.00633306 rad there), but kept 9 of 128 modes, peak residual 0.29 rad, for a PGSE of
  0.5 ms pulses 4 ms apart at b = 1e5 s/m^2, 3 T and chi_iso = -1e-6; a read that keeps any mode is field-active, refused
  wherever a compartment is not declared uniform. The field is absent when the plan drops every mode, the chi is zero,
  or there is no B0. The field is then absent from
  the read as it resolves, and every average is valid;
* ``"uniform"`` — the field is present but constant within the compartment: the lumen of ONE declared isolated
  hollow cylinder (its along-B0 field is the uniform Wharton–Bowtell one), established from the whole declared
  structure — never from matching radii alone, since a lattice's neighbours and images vary the field inside a
  lumen. The field phase is the same for every walker of the compartment, factors out of the orbit average, and the
  average is valid with the field on;
* ``"varying"`` — the field varies with orientation within the compartment (the sheath and the outside of a hollow
  cylinder, whose field runs as cos 2(alpha) around the fibre), or the pack's declared field structure is not one
  this reader can decide a compartment's scope from (conservative: the average is refused rather than guessed
  valid). Rotating only the diffusion phase then decouples it from each walker's own field phase and drops the
  gradient x field cross-term: the read is biased, not noisy, and :func:`check_field_scope` refuses it by name.

The axial z closed form (z-motion factorized given the compartment history) is NOT an orientation average — z-motion
is independent of the transverse path — so it is allowed under a ``"varying"`` field and is not gated here; the gate
below sits on the orientation-average reads only. The pose expansion (:mod:`dmipy_replay.replay.pose`) is not an
orientation average either: it rotates the whole physics, field included, and stays exact under any scope.

Where this plugs in. The phases come from the ONE band contraction (``replay._band_phase``) through
:meth:`~dmipy_replay.replay.replay.ReplayPack.walker_phases`: :func:`phase_vectors` calls it once with the three
coordinate directions at the same time profile and amplitude, which is ``M`` by linearity, and the averages here take
the place of the exponential ``replay._signal_factor`` forms from ``n . M`` (the per-walker routes' ``E``). Weights,
relaxation and the surface terms are the pack's ``ew`` as they are for :meth:`~ReplayPack.walker_signals`; the
ensemble mean is ``(ew[:, None] * E).sum(0) / w.sum()`` exactly as :meth:`~ReplayPack.replay` forms it, and
:func:`ensemble` forms that mean with its standard error from the same per-walker values.

The sinc is :func:`dmipy_replay.replay.dither._sinc` (``sin(x) / x``, 1 at 0); ``sin(x) / x`` is correct to roundoff
down to the smallest ``x`` (``sin(x)`` returns ``x`` itself once ``x**2 / 6`` is below half an ulp), so no series is
needed. J0 is :func:`j0`, to 1e-14 at every argument, with numpy alone.
"""
import dataclasses
import functools
import math
from typing import NamedTuple

import numpy as np

from dmipy_analytic.constants import GAMMA

from ..acquisition.scanner_sequence import balance_rtol
from .dither import _sinc
from .field import CHANNEL_NAMES

__all__ = ["FIELD_SCOPES", "OrbitResult", "axial_diffusion", "axial_orbit", "axial_read", "check_field_scope", "ensemble", "ensemble_read",
           "field_scopes", "full_orbit", "full_read", "phase_split", "phase_vectors", "read_axis", "symmetry",
           "walker_estimate"]

#: The per-compartment field scopes :func:`field_scopes` declares.
FIELD_SCOPES = ("off", "uniform", "varying")

_FIELD_TERM_KEYS = ("tissue", "scanner", "orientation", "compartment", "tol", "K", "modes", "T2_b", "T1_b",
                    "delta_omega_b")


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


def estimate_of_multiples(function, x, multiples, w, ew):
    """:func:`walker_estimate` of ``function(s x)`` for every ``s`` of ``multiples``, ``x`` ``(n_w,)`` one number of each walker, formed
    :data:`AXIAL_BLOCK` values at a time."""
    parts = np.array_split(multiples, max(1, -(-len(multiples) * len(x) // AXIAL_BLOCK)))
    read = [walker_estimate(w, ew, function(np.multiply.outer(x, part))) for part in parts if part.size]
    return WalkerEstimate(np.concatenate([e.value for e in read]), np.concatenate([e.se for e in read]), None)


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
    spec = meta.get("substrate") or {}
    walls = spec.get("walls") or []
    boundary = (spec.get("domain") or {}).get("boundary")
    if not walls or any(
        s.get("kind") != "cylinder" or s.get("length") is not None
        or not np.array_equal(np.abs(np.asarray(s.get("axis"), float)), [0, 0, 1])
        for s in (wall.get("surface") or {} for wall in walls)
    ) or boundary is None or len(boundary) != 3 or boundary[2] != "open":
        raise ValueError("axial_diffusion: the pack must declare straight, infinite cylinders parallel to open z")
    provenance = meta.get("provenance") or {}
    record = provenance.get("axial_diffusion") or {}
    if not isinstance(record, dict) or record.get("increment_law") != "independent_gaussian":
        raise ValueError("axial_diffusion: provenance.axial_diffusion must declare independent Gaussian axial increments")
    step = record.get("step_s")
    if isinstance(step, bool) or not isinstance(step, (int, float)) or not np.isfinite(step) or step <= 0:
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


def _axial_run_cost(arrays, column, D, cost, step, *, window_open_on_event_clock: float):
    from .compression import _occupancy_runs

    runs = _occupancy_runs(arrays, column)
    if column["kind"] == "static":
        if np.any((runs < 0) | (runs >= len(D))):
            raise ValueError("axial_diffusion: a compartment label has no declared diffusivity D")
        return D[runs, None] * cost[:, -1]

    offsets, times, labels, _ = runs
    if np.any((labels < 0) | (labels >= len(D))):
        raise ValueError("axial_diffusion: a compartment label has no declared diffusivity D")
    index = (times - window_open_on_event_clock) / step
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
    return np.exp(-_axial_exponent(meta, P, waveform, P["G_eff_full"][..., 2:3], step=step, field_active=field_active))


def _axial_exponent(meta, P, waveform, gradient, *, step, field_active=False):
    """The discrete Gaussian exponent of a scalar gradient profile, per walker and row."""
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
    if echo * dt > duration * (1 + 1e-12):
        raise ValueError("axial_diffusion: the retained walk must reach the readout")
    full_gradient = P["G_eff_wf"] if P["G_eff_full"] is None else P["G_eff_full"]
    if np.any(full_gradient[:, echo:]):
        raise ValueError("axial_diffusion: the scalar read requires zero gradient at and after the readout")
    G = gradient[:, :echo]
    if not np.any(G):
        return np.zeros((P["n_w"], gradient.shape[0]))
    m = np.sum(G, axis=1)
    limit = balance_rtol(np.asarray(waveform.G).dtype, G.shape[1])
    if np.any(np.abs(m) > limit * np.sum(np.abs(G), axis=1)):
        raise ValueError(f"axial_diffusion: the axial gradient must balance at the readout (a net moment above "
                         f"{limit:.2g} of the summed magnitude, the rounding a "
                         f"{np.dtype(np.asarray(waveform.G).dtype).name} waveform keeps)")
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
                                   window_open_on_event_clock=window_event_t0(seg.meta, t0, T))
    return exponent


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


_FREE = "axial_diffusion='free'"


def _free_axial_header(meta):
    """The header statements that make the free-along-fibre split exact, each refused by name.

    The split replaces the walk's own motion along the fibre by free diffusion in continuous time, which is
    exact only where the motion along the fibre is unbounded and uninterrupted: straight cylinders without an
    end, walls that are sealed (zero permeability declared, so a walker never changes pool) and bind no water
    (``mt_reactivity`` zero declared on both sides -- bound water does not move along the fibre, and how long it
    stays bound depends on the walk across it), a domain box open along the fibres, and the substrate frame's
    axis stated as the stored z. A missing value is not a declaration and is refused like a wrong one."""
    spec = meta.get("substrate") or {}
    walls = spec.get("walls") or []
    if not walls:
        raise ValueError(f"{_FREE}: the pack must declare straight, infinite cylinders parallel to open z")
    for wall in walls:
        name = wall.get("name")
        surface = wall.get("surface") or {}
        kind = surface.get("kind")
        if kind != "cylinder":
            raise ValueError(f"{_FREE}: wall {name!r} is a {kind!r} surface; the split needs straight cylinders "
                             "(a curved wall does not factor along the fibre)")
        if surface.get("length") is not None:
            raise ValueError(f"{_FREE}: wall {name!r} states a length; the split needs cylinders without an end")
        axis = surface.get("axis")
        a = np.asarray(axis, np.float64) if axis is not None else np.zeros(3)
        n = float(np.linalg.norm(a)) if a.shape == (3,) and np.all(np.isfinite(a)) else 0.0
        if n == 0.0 or abs(abs(a[2] / n) - 1.0) > 1e-9:
            raise ValueError(f"{_FREE}: wall {name!r} must lie along the stored z axis (a wall across the fibre "
                             "does not factor)")
        perm = wall.get("permeability") or {}
        table = wall.get("permeability_table")
        for direction in ("in_to_out", "out_to_in"):
            if perm.get(direction) != 0 or (table is not None
                                            and np.any(np.asarray(table.get(direction), np.float64) != 0)):
                raise ValueError(f"{_FREE}: wall {name!r} must declare zero permeability ({direction}); a permeable "
                                 "wall lets water change pool, and its diffusivity with it")
        mt = wall.get("mt_reactivity") or {}
        if any(not isinstance(mt.get(s), (int, float)) or isinstance(mt.get(s), bool) or mt.get(s) != 0
               for s in ("inside", "outside")):
            raise ValueError(f"{_FREE}: wall {name!r} must declare mt_reactivity zero on both sides; a wall that "
                             "binds water (above zero) or leaves it undeclared is refused: bound water does not "
                             "move along the fibre, and how long it stays bound depends on the walk across it")
    boundary = (spec.get("domain") or {}).get("boundary")
    if not isinstance(boundary, list) or len(boundary) != 3 or boundary[2] != "open":
        raise ValueError(f"{_FREE}: the domain box must be open along the fibres (boundary z 'open')")
    frame = (spec.get("frame") or {}).get("axis")
    if frame is None:
        raise ValueError(f"{_FREE}: the header does not state the substrate frame's axis")
    fa = np.asarray(frame, np.float64)
    fn = float(np.linalg.norm(fa)) if fa.shape == (3,) and np.all(np.isfinite(fa)) else 0.0
    if fn == 0.0 or abs(abs(fa[2] / fn) - 1.0) > 1e-9:
        raise ValueError(f"{_FREE}: the stated frame axis is not the stored z")


def _free_axial_walker_diffusivities(meta, P):
    """Each walker's diffusivity for the free read: that of the pool it STARTS in, the walls being sealed so it
    stays there. Per pool :func:`_axial_diffusivities` reads the declaration (a pool with ``D: null`` takes the
    walk's, a view its changed one); the starting pool comes from the compartment column of the first window the
    read reaches (a static column's label, an events column's first entry -- the label held from the window's
    start). A pack with no compartment column is one pool; several pools without the column are refused by name,
    since a walker's starting pool -- and its D -- would not be known."""
    D = _axial_diffusivities(meta)
    if D.size == 0:
        raise ValueError(f"{_FREE}: the pack declares no pool diffusivity D")
    columns = (P["ch"].get("compartment") or {}).get("columns") or []
    column = next((c for c in columns if c["name"] == "comp"), None)
    n_w = int(P["n_w"])
    if column is None:
        if D.size > 1:
            raise ValueError(f"{_FREE}: the pack declares several pools but no compartment column, so a walker's "
                             "starting pool -- and its D -- is not known")
        return np.full(n_w, D[0])
    from .compression import _occupancy_runs

    seg = P["windows"][0][0]
    runs = _occupancy_runs(seg.arrays, column)
    if column["kind"] == "static":
        labels = np.asarray(runs, np.int64)
    else:
        offsets, _t, labels_all, _w = runs
        if offsets.shape[0] != n_w + 1 or np.any(np.diff(offsets) < 1):
            raise ValueError(f"{_FREE}: a walker has no compartment event, so its starting pool is not known")
        labels = np.asarray(labels_all, np.int64)[offsets[:-1]]
    if labels.shape[0] != n_w or np.any((labels < 0) | (labels >= D.size)):
        raise ValueError(f"{_FREE}: a compartment label has no declared diffusivity D")
    return D[labels]


def _free_axial_exponent(meta, P, waveform, gradient):
    """The continuous-time free-diffusion exponent ``(n_w, n_rows)`` of a scalar gradient profile, per walker and row:
    the product of the two factors of :func:`_free_axial_factors`."""
    D_w, b = _free_axial_factors(meta, P, waveform, gradient)
    return D_w[:, None] * b[None, :]


def _free_axial_factors(meta, P, waveform, gradient):
    """The two factors of the continuous-time free-diffusion exponent of a scalar gradient profile: one per walker, one per row.

    ``A_w = D_w gamma^2 int q(t)^2 dt`` over the held gradient up to the readout, ``q`` the running moment
    (without gamma) and ``D_w`` the walker's starting-pool diffusivity (:func:`_free_axial_walker_diffusivities`).
    The gradient is sample-and-hold, so ``q`` is linear across each sample and the integral over it is EXACT:
    ``dt/3 (q0^2 + q0 q1 + q1^2)`` per sample. No physics step and no increment declaration is used anywhere:
    nothing of the walk's own motion along the axis enters, which is what :func:`_free_axial_header` licenses.

    ``gradient`` is ``(n_rows, n_t, 1)`` -- the z component of the effective gradient for the orbit read (its own
    b already carries the squared axial cosine), the signed scalar profile for the orientation read (the kernel
    applies the cosine itself). Refused by name: a gradient at or after the readout, and one that does not
    balance at the readout -- at the precision of the waveform's own gradient type
    (:func:`~dmipy_replay.acquisition.scanner_sequence.balance_rtol`), not a fixed limit a single-precision
    waveform cannot meet. Returns ``D_w`` ``(n_w,)`` and ``gamma^2 int q(t)^2 dt`` ``(n_rows,)``, both zero without a gradient."""
    G = np.asarray(gradient, np.float64)
    echo = int(waveform.echo_idx)
    dt = float(P["dt_wf"])
    full = P["G_eff_wf"] if P["G_eff_full"] is None else P["G_eff_full"]
    if np.any(np.asarray(full)[:, echo:]):
        raise ValueError(f"{_FREE}: the read requires zero gradient at and after the readout")
    G = G[:, :echo]
    if not np.any(G):
        return np.zeros(int(P["n_w"])), np.zeros(G.shape[0])
    m = np.sum(G, axis=1)
    scale = np.sum(np.abs(G), axis=1)
    limit = balance_rtol(np.asarray(waveform.G).dtype, G.shape[1])
    if np.any(np.abs(m) > limit * scale):
        raise ValueError(f"{_FREE}: the axial gradient must balance at the readout (a net moment above "
                         f"{limit:.2g} of the summed magnitude, the rounding a "
                         f"{np.dtype(np.asarray(waveform.G).dtype).name} waveform keeps)")
    q = np.concatenate([np.zeros_like(G[:, :1]), np.cumsum(G, axis=1) * dt], axis=1)
    q0, q1 = q[:, :-1], q[:, 1:]
    per_sample = q0 ** 2 + q0 * q1 + q1 ** 2
    b = (dt / 3.0) * per_sample.sum(axis=tuple(range(1, per_sample.ndim)))
    D_w = _free_axial_walker_diffusivities(meta, P)
    return D_w, GAMMA ** 2 * np.asarray(b).reshape(G.shape[0])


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
    return _axial_average(np.cos(theta) * M_a, np.sin(theta) * M_perp)


def _axial_average(phase, radius):
    """Average exp(i phase) over a sinusoidal phase modulation of amplitude radius."""
    return np.exp(1j * phase) * j0(radius)


#: Values per block of the averaged axial read. Its temporaries (the modulation radius, the argument, J0, the phase factor) are held for
#: one block and not for the whole pack, so the read's peak memory is its phases and its result, as the plain read's is, plus a block.
#: The block is counted in values and not in walkers: thousands of waveforms would make every temporary fresh memory of the system's.
AXIAL_BLOCK = 2 ** 18


def _axial_average_blocked(phase, cosine, sine, field, *, block=None):
    """``_axial_average(phase (+ field), hypot(cosine, sine))`` ``(n_w, n_meas)`` complex, formed ``block`` walkers at a
    time (:data:`AXIAL_BLOCK` values by default). Each element is the same operations as the whole-array form, so the result is bit for bit that one's.
    ``field`` is ``None`` or broadcasts against ``phase`` (``(n_w, 1)``). Where no phase is left the average is real, and comes back so."""
    block = max(1, AXIAL_BLOCK // max(1, phase.shape[1])) if block is None else int(block)
    if field is None and not phase.any():
        out = np.empty(phase.shape)
        for a in range(0, phase.shape[0], block):
            out[a:a + block] = j0(np.hypot(cosine[a:a + block], sine[a:a + block]))
        return out
    out = np.empty(phase.shape, np.complex128)
    for a in range(0, phase.shape[0], block):
        sl = slice(a, a + block)
        arg = phase[sl] if field is None else phase[sl] + field[sl]
        out[sl] = _axial_average(arg, np.hypot(cosine[sl], sine[sl]))
    return out


#: Below this argument J0 is read from a table, above it from its asymptotic series.
_J0_JOIN = 32.0
#: Cells of the table on ``[0, _J0_JOIN]`` and the degree of the polynomial in each.
_J0_CELLS, _J0_DEGREE = 1024, 5


@functools.cache
def _j0_table():
    """The coefficients ``(_J0_DEGREE + 1, _J0_CELLS)`` of J0 per cell, in the cell's coordinate on ``[-1, 1]``, highest degree
    last: the interpolation at the Chebyshev points of :func:`_j0_quadrature`. A cell is 1/32 wide, so the interpolation's
    remainder, ``(1/64)**6 / (6! 2**5)`` times a derivative of at most 1, is below 1e-15."""
    half = _J0_JOIN / _J0_CELLS / 2
    points = np.cos((np.arange(_J0_DEGREE + 1) + 0.5) * np.pi / (_J0_DEGREE + 1))
    values = _j0_quadrature((2 * np.arange(_J0_CELLS)[:, None] + 1 + points) * half)
    table = np.linalg.solve(np.vander(points, increasing=True), values.T)
    table[0, 0] = 1.0 + functools.reduce(lambda out, c: c - out, table[:0:-1, 0], 0.0)   # J0(0) = 1 exactly; u = -1 there
    return table


def _j0_quadrature(x):
    """J0 for ``0 <= x <= _J0_JOIN``: the periodic cosine integrated on 128 points of the circle, 32 by reflection. Its first
    alias is of order 128, whose Fourier coefficient is bounded by ``(x / 2)**128 / 128!``."""
    nodes = np.cos((np.arange(32) + 0.5) * (np.pi / 64))
    return sum(np.cos(x * node) for node in nodes) / nodes.size


def _j0_series(x):
    """J0 for ``x > _J0_JOIN``: the Hankel expansion through order 18 in ``1 / x``. At the join its first omitted term is below
    floating-point roundoff."""
    term = np.ones_like(x, dtype=np.complex128)
    series = term.copy()
    for n in range(1, 19):
        term *= (-(2 * n - 1)**2 * 1j / (8 * n)) / x
        series += term
    # Expand cos(x - pi/4) and sin(x - pi/4) to preserve argument reduction at large x.
    c, s = np.cos(x), np.sin(x)
    return ((c + s) * series.real - (s - c) * series.imag) / (np.sqrt(np.pi) * np.sqrt(x))


#: J0 is formed this many values at a time, so that its temporaries stay in the processor's cache; the values are the same.
_J0_PIECE = 16384


def j0(x):
    """The Bessel function J0 of ``|x|``, to 1e-14 absolute, with numpy alone."""
    x = np.asarray(x, np.float64)
    if x.size <= _J0_PIECE:
        return _j0_piece(x)
    flat, out = x.reshape(-1), np.empty(x.size)
    for a in range(0, x.size, _J0_PIECE):
        out[a:a + _J0_PIECE] = _j0_piece(flat[a:a + _J0_PIECE])
    return out.reshape(x.shape)


def _j0_piece(x):
    x = np.abs(x)
    low = x < _J0_JOIN
    position = np.where(low, x, 0.0) * (_J0_CELLS / _J0_JOIN)
    cell = position.astype(np.int32)
    u = 2.0 * (position - cell) - 1.0
    table = _j0_table()
    out = table[-1].take(cell)
    for coefficients in table[-2::-1]:
        out = out * u + coefficients.take(cell)
    if not low.all():
        out = np.where(low, out, 0.0)
        out[~low] = _j0_series(x[~low])
    return out


# --------------------------------------------------------------------------- the declared structure


def _pool_names(sub):
    return [p.get("name") for p in (sub or {}).get("pools") or []]


def _surface_cylinders(surface):
    """The ``(centre, radius)`` pairs of a cylinder surface (its instances or its single centre/radius); ``[]`` when
    the centres or the radii are not both declared — a missing centre is not the origin."""
    inst = surface.get("instances") or {}
    if inst.get("centers") is not None and inst.get("radii") is not None:
        if len(inst["centers"]) != len(inst["radii"]):
            return []
        return [(np.asarray(c, np.float64), float(r)) for c, r in zip(inst["centers"], inst["radii"])]
    if surface.get("center") is not None and surface.get("radius") is not None:
        return [(np.asarray(surface["center"], np.float64), float(surface["radius"]))]
    return []


def _impermeable_unbinding(wall):
    """Whether a wall is declared impermeable and non-binding (a missing value is not a declaration)."""
    perm = wall.get("permeability") or {}
    mt = wall.get("mt_reactivity") or {}
    return (perm.get("in_to_out") == 0 and perm.get("out_to_in") == 0
            and mt.get("inside") == 0 and mt.get("outside") == 0)


#: The ``summation`` the writer records for a hollow-cylinder field with NO transverse images: the cylinders alone
#: (``L`` is ``None``, ``periodic`` all false). A periodic cell records ``"lattice"`` (exact images) or
#: ``"lattice_near_far"`` (near / far read); any other value is a source this reader cannot decide as isolated.
ISOLATED_SUMMATION = "none"


def _json_real(value):
    """Whether ``value`` is EXACTLY a finite Python ``float``, the one type the writer emits for a centre or radius (it
    casts them to float64 and writes Python floats). Checked by type before any arithmetic: an ``int`` (a big one
    would overflow in ``isfinite``), a boolean, a NumPy scalar, a ``Fraction``, a ``Decimal`` or a string is not the
    writer's record and is refused."""
    return type(value) is float and math.isfinite(value)


def _one_real(value):
    """Whether ``value`` is a list of exactly one real number (not a boolean)."""
    return type(value) is list and len(value) == 1 and _json_real(value[0])


#: The STRICT schema of the writer's isolated-source record: exactly the record the writer emits for a hollow
#: cylinder field with no transverse images (``summation: "none"``). The key set EQUALS the writer's — an extra key
#: such as ``n_images``, ``lattice_rows`` or ``series_order``, and a missing key, are both refused — and every value
#: has its exact type, checked on the value itself without NumPy coercion (a boolean is not a number). ``kind`` and
#: ``summation`` are the exact strings; the one centre is exactly two real numbers, the inner and outer radii one
#: real number each; ``L`` is null; ``channels`` is the writer's own channel list in the writer's order
#: (:data:`dmipy_replay.replay.field.CHANNEL_NAMES`, which the writer imports to write its records), so a null,
#: empty, truncated or foreign list is refused; ``mean_subtracted`` is exactly the boolean ``False``; ``periodic``
#: is a list of exactly three false booleans. ``test_the_isolated_source_schema_is_the_writers_record`` asserts the
#: schema's keys equal the committed writer-made fixture record's keys, so the schema cannot drift from what the
#: writer emits.
ISOLATED_SOURCE_SCHEMA = {
    "kind": lambda v: type(v) is str and v == "hollow_cylinder",
    "centers": lambda v: type(v) is list and len(v) == 1 and type(v[0]) is list and len(v[0]) == 2
    and all(_json_real(c) for c in v[0]),
    "inner_radii": _one_real,
    "outer_radii": _one_real,
    "L": lambda v: v is None,
    "summation": lambda v: type(v) is str and v == ISOLATED_SUMMATION,
    "channels": lambda v: type(v) is list and len(v) == len(CHANNEL_NAMES) and all(type(c) is str for c in v)
    and v == list(CHANNEL_NAMES),
    "mean_subtracted": lambda v: v is False,
    "periodic": lambda v: type(v) is list and len(v) == 3 and all(type(p) is bool and not p for p in v),
}


def _isolated_source(src):
    """``((centre_x, centre_y), inner_radius, outer_radius)`` of a field source record that is EXACTLY the writer's
    record of ONE isolated hollow cylinder, else ``None``: the record must satisfy :data:`ISOLATED_SOURCE_SCHEMA`
    (the writer's key set exactly, every value its exact type) and declare one finite centre, one positive inner
    radius below one finite outer radius. A lattice (``"lattice"``, ``"lattice_near_far"``), an unknown summation, a
    positive cell side, a periodic axis, an extra or missing key, a boolean or string coordinate, a null, empty,
    truncated or foreign ``channels``, ``mean_subtracted`` other than ``False``, or a non-mapping record is a source
    this reader cannot decide as isolated: ``None`` (every pool varying). A record that passes the schema but
    describes a different cylinder (another centre) is returned — the declared walls then refuse it."""
    if not isinstance(src, dict) or set(src) != set(ISOLATED_SOURCE_SCHEMA):
        return None
    if not all(check(src[key]) for key, check in ISOLATED_SOURCE_SCHEMA.items()):
        return None
    centre = src["centers"][0]
    inner, outer = src["inner_radii"][0], src["outer_radii"][0]
    if not (all(math.isfinite(c) for c in centre) and math.isfinite(inner) and math.isfinite(outer)
            and 0.0 < inner < outer):
        return None
    return (float(centre[0]), float(centre[1])), float(inner), float(outer)


def _is_this_cylinder(wall, centre_xy, radius):
    """Whether ``wall`` is exactly one cylinder instance along z, at ``centre_xy`` with ``radius``."""
    surface = wall.get("surface") or {}
    if surface.get("kind") != "cylinder" or surface.get("axis") is None:
        return False
    axis = np.asarray(surface["axis"], np.float64)
    if axis.shape != (3,) or not np.all(np.isfinite(axis)) or abs(abs(axis[2]) - float(np.linalg.norm(axis))) > 1e-9:
        return False
    cyl = _surface_cylinders(surface)
    if len(cyl) != 1 or cyl[0][0].shape != (3,):
        return False
    c, r = cyl[0]
    return bool(math.isclose(r, radius, rel_tol=1e-9, abs_tol=0.0)
                and np.all(np.abs(c[:2] - centre_xy) <= 1e-9 * radius))


def field_scopes(pack):
    """The per-compartment field-scope declaration of ``pack``: ``{pool name: "off" | "uniform" | "varying"}``,
    decided from the pack's declared field structure — the embedded substrate spec's pools and walls and the field
    source record (``compression.channels.susceptibility_grid.source``).

    * ``"off"`` for every pool when the pack declares its susceptibility field absent (no magnetic pool): the field
      is identically zero.
    * ``"uniform"`` only for the lumen of ONE isolated hollow cylinder, established from the whole declared structure:
      the source record declares a single hollow cylinder (one centre, one inner and one outer radius, summation
      ``"none"`` as the writer records it for a field without images, no cell side, no periodic axis) — exactly the
      writer's record, key for key and type for type (:data:`ISOLATED_SOURCE_SCHEMA`); the substrate
      has exactly one wall bounding the lumen pool, a cylinder along z at that centre with that inner radius, impermeable and non-binding, whose outside pool is the
      pack's only magnetic pool; and that pool's outer wall is the cylinder at the same centre with the outer radius.
      The along-B0 field of an isolated hollow cylinder is uniform in its lumen (Wharton–Bowtell). Every other
      contribution — a neighbouring cylinder or periodic image of a lattice, a strand superposition — varies inside the
      lumen, and matching radii alone do not exclude it.
    * ``"varying"`` for every other pool of a pack that declares a field, and for every pool when any part of that
      structure is missing, unsupported or undecidable (conservative: an orientation average is refused rather than
      guessed valid).

    A read whose resolved plan carries no field term (a zero chi, no B0, or a refocused sequence whose residual the
    plan drops: it depends on the read, and a stated plan can keep modes; the default, ``tol=None``, keeps every residual, and a read
    that keeps one is field-active) is field-free whatever the pack
    declares; :func:`check_field_scope` answers that case before consulting this declaration. A pack without an
    embedded substrate spec is refused by :attr:`ReplayPack.susceptibility_field`, as every replay route refuses
    it."""
    sub = pack.meta.get("substrate") or {}
    names = _pool_names(sub)
    if pack.susceptibility_field == "absent":
        return {name: "off" for name in names}
    scopes = {name: "varying" for name in names}
    channels = (pack.meta.get("compression") or {}).get("channels") or {}
    source = _isolated_source((channels.get("susceptibility_grid") or {}).get("source") or {})
    if source is None:
        return scopes
    centre, r_in, r_out = source
    magnetic = [i for i, p in enumerate(sub.get("pools") or []) if p.get("susceptibility") is not None]
    walls = sub.get("walls") or []
    for wall in walls:
        if not _is_this_cylinder(wall, centre, r_in):
            continue
        inside, outside = wall.get("inside_pool"), wall.get("outside_pool")
        if not all(isinstance(i, int) and 0 <= i < len(names) for i in (inside, outside)) or inside == outside:
            continue
        if magnetic != [outside] or inside in magnetic or not _impermeable_unbinding(wall):
            continue
        if [w for w in walls if inside in (w.get("inside_pool"), w.get("outside_pool"))] != [wall]:
            continue
        sheath_walls = [w for w in walls if w is not wall and outside in (w.get("inside_pool"), w.get("outside_pool"))]
        if len(sheath_walls) != 1 or sheath_walls[0].get("inside_pool") != outside \
                or not _is_this_cylinder(sheath_walls[0], centre, r_out):
            continue
        scopes[names[inside]] = "uniform"
    return scopes


def _surface_centers(surface):
    """The centres of a surface: its ``instances.centers`` or its single ``center``; ``[]`` when neither is
    declared — a missing centre is not the origin, so the declaration cannot be decided and the caller refuses."""
    inst = surface.get("instances") or {}
    if inst.get("centers") is not None:
        return [np.asarray(c, np.float64) for c in inst["centers"]]
    if surface.get("center") is not None:
        return [np.asarray(surface["center"], np.float64)]
    return []


def _surface_spheres(surface):
    """The ``(centre, radius)`` pairs of a sphere surface (its instances or its single center/radius)."""
    inst = surface.get("instances") or {}
    if inst.get("centers") is not None and inst.get("radii") is not None:
        return [(np.asarray(c, np.float64), float(r)) for c, r in zip(inst["centers"], inst["radii"])]
    if surface.get("center") is not None and surface.get("radius") is not None:
        return [(np.asarray(surface["center"], np.float64), float(surface["radius"]))]
    return []


def _axis_along_box(axis):
    """The index of the box axis the unit ``axis`` is parallel to, else ``None``."""
    a = np.asarray(axis, np.float64)
    k = int(np.argmax(np.abs(a)))
    return k if abs(abs(a[k]) - 1.0) <= 1e-9 else None


def _strictly_inside(box_min, box_max, lo, hi):
    lo = np.asarray(lo, np.float64)
    hi = np.asarray(hi, np.float64)
    return bool(np.all(lo > np.asarray(box_min, np.float64)) and np.all(hi < np.asarray(box_max, np.float64)))


def symmetry(pack, compartment=None):
    """The pack's declared symmetry (for the walkers of ``compartment`` when a pool is given, else of every seeded
    pool): ``None``, ``("axial", axis)`` or ``("full",)``, decided conservatively from the
    embedded substrate spec — the declaration an orientation average needs before it may replace a walker's read.

    ``("axial", a)`` when every wall is a cylinder coaxial with the unit axis ``a`` (parallel axes, all instance
    centres on one line along ``a``), every wall is impermeable and non-binding, the seeding is
    ``uniform_by_volume``, every seeded pool of the read lies inside a wall (its walkers never reach the domain box:
    an intra-only read of a pack whose exterior is open qualifies, the all-pool read of it does not), and every
    cylinder lies strictly inside the box across its axis, with ``a`` along a box axis. A box the walkers can reach
    is NOT accepted, however square: a reflecting or periodic square has quarter-turn symmetry only, and an average
    over a continuous azimuth needs invariance at every angle. So free diffusion in a box (no walls) declares no
    symmetry. ``a`` is in the substrate's canonical frame (the frame the spec's surfaces are written in); a read
    expresses it in its own frame with :func:`read_axis`. ``("full",)`` when every wall is a sphere with one common centre, every
    seeded pool lies inside a wall (so the domain box is unreachable), all walls are impermeable and non-binding,
    the seeding is ``uniform_by_volume``, and every sphere lies strictly inside the box. Anything else — mixed or
    non-coaxial surfaces, permeable or binding walls, explicit seeding positions, an asymmetric box, no embedded
    spec — declares ``None``: no orientation average is allowed, and the reads that need one refuse by name.

    The declaration is deliberately conservative: a pack whose symmetry this reader cannot decide gets ``None``,
    so no average is ever guessed valid."""
    sub = pack.meta.get("substrate")
    if not sub:
        return None
    seeding = sub.get("seeding") or {}
    if seeding.get("rule") != "uniform_by_volume":
        return None
    seeded = [int(i) for i in (seeding.get("pools") or [])]
    if compartment is not None:
        # only the pools the read's walkers start in must keep clear of the box
        names = _pool_names(sub)
        reached = set(_reached_pools(pack, compartment))
        seeded = [i for i in seeded if 0 <= i < len(names) and names[i] in reached]
    walls = sub.get("walls") or []
    if any(not _impermeable_unbinding(w) for w in walls):
        return None
    surfs = [w.get("surface") or {} for w in walls]
    dom = sub.get("domain") or {}
    box_min, box_max = dom.get("box_min"), dom.get("box_max")
    if box_min is None or box_max is None:
        return None
    kinds = {s.get("kind") for s in surfs}
    if kinds == {"sphere"} and surfs:
        if any(not _surface_spheres(s) for s in surfs):
            return None
        spheres = [pair for s in surfs for pair in _surface_spheres(s)]
        if any(c.shape != (3,) for c, _ in spheres):
            return None
        c0 = spheres[0][0]
        if not all(np.allclose(c, c0, rtol=0.0, atol=1e-15) for c, _ in spheres):
            return None
        if not all(_strictly_inside(box_min, box_max, c - r, c + r) for c, r in spheres):
            return None
        # every seeded pool inside a wall, so the box is unreachable
        for p in seeded:
            if not any(w.get("inside_pool") == p for w in walls):
                return None
        return ("full",)
    if kinds == {"cylinder"} and surfs:
        axes = []
        for s in surfs:
            if s.get("axis") is None:
                return None
            a = np.asarray(s["axis"], np.float64)
            n = np.linalg.norm(a)
            if a.shape != (3,) or not np.all(np.isfinite(a)) or n == 0.0:
                return None
            axes.append(a / n)
        a0 = axes[0]
        if not all(abs(abs(float(a @ a0)) - 1.0) <= 1e-9 for a in axes):
            return None
        if any(not _surface_centers(s) for s in surfs):
            return None
        centres = [c for s in surfs for c in _surface_centers(s)]
        if any(c.shape != (3,) for c in centres):
            return None
        c0 = centres[0]
        scale = max(1.0, float(np.max(np.abs(np.asarray(box_max, np.float64) - np.asarray(box_min, np.float64)))))
        for c in centres:
            d = c - c0
            if np.linalg.norm(d - (d @ a0) * a0) > 1e-12 * scale:
                return None
        frame_axis = (sub.get("frame") or {}).get("axis")
        if frame_axis is None:
            return None
        if a0 @ np.asarray(frame_axis, np.float64) < 0:
            a0 = -a0
        k = _axis_along_box(a0)
        if k is None:
            return None
        # every seeded pool inside a wall, so the box is unreachable, and every cylinder clear of the box
        for p in seeded:
            if not any(w.get("inside_pool") == p for w in walls):
                return None
        cylinders = [pair for s in surfs for pair in _surface_cylinders(s)]
        if len(cylinders) != len(centres):
            return None
        lo, hi = np.asarray(box_min, np.float64), np.asarray(box_max, np.float64)
        for i in (j for j in range(3) if j != k):
            if not all(lo[i] < c[i] - r and c[i] + r < hi[i] for c, r in cylinders):
                return None
        return ("axial", tuple(float(x) for x in a0))
    return None


def _reached_pools(pack, compartment):
    """The names of the pools the read's walkers start in (``compartment`` as :meth:`ReplayPack.replay` takes it)."""
    sub = pack.meta.get("substrate") or {}
    names = _pool_names(sub)
    channels = (pack.meta.get("compression") or {}).get("channels") or {}
    col = next((d for d in (channels.get("compartment") or {}).get("columns") or [] if d.get("name") == "comp"), None)
    if compartment is not None and np.asarray(compartment).dtype == bool:
        sel = np.asarray(compartment)
        if col is None:
            return list(names)
        from .compression import occupancy_events
        ids = np.asarray(occupancy_events(pack.arrays, col)[0]).astype(int)
        return sorted({names[i] for i in np.unique(ids[sel]) if 0 <= i < len(names)})
    if compartment is not None:
        idx = int(compartment)
        return [names[idx]] if 0 <= idx < len(names) else []
    if col is None:
        return list(names)
    from .compression import occupancy_events
    ids = np.asarray(occupancy_events(pack.arrays, col)[0]).astype(int)
    return sorted({names[i] for i in np.unique(ids) if 0 <= i < len(names)})


def check_field_scope(pack, waveform, *, compartment=None, what="this read", _prepared=None, **read):
    """The ONE gate of every orientation-average read: ``None`` when the read may average, otherwise the named
    refusal.

    Served (returns ``None``) when the read carries no susceptibility-field term — :meth:`ReplayPack.field_term_active`
    is false, so the field is off for the read whatever the pack declares — or when every compartment the read's
    walkers start in is declared ``"uniform"`` by :func:`field_scopes` (returns the scopes then). Otherwise raises
    ``ValueError`` naming each reached compartment and its declared scope: the field varies with orientation within
    it, so the orbit average would rotate only the diffusion phase, decouple it from each walker's own field phase
    and drop the gradient x field cross-term — the read is biased, not noisy.

    ``what`` names the read in the message; ``read`` carries the read's knobs (only the keys
    :meth:`ReplayPack.field_term_active` accepts are passed on)."""
    if _prepared is None:
        kw = {k: read[k] for k in _FIELD_TERM_KEYS if k in read}
        active = pack.field_term_active(waveform, compartment=compartment, **kw)
    else:
        from .replay import _field_term_active
        active = _field_term_active(_prepared)
    if not active:
        return None
    scopes = field_scopes(pack)
    reached = _reached_pools(pack, compartment)
    bad = [(name, scopes.get(name)) for name in reached if scopes.get(name) != "uniform"]
    if not bad:
        return scopes
    named = ", ".join(f"{name!r} (declared {scope})" for name, scope in bad)
    raise ValueError(
        f"{what}: this read carries a susceptibility-field term and the compartment(s) {named} — the field varies "
        f"with orientation within them (the pack's declared field structure does not declare them uniform), so an "
        f"orientation average would rotate only the diffusion phase, decouple it from each walker's own field phase "
        f"and drop the gradient x field cross-term: the read is biased, not noisy. Read walker_phases per direction, "
        f"use a read whose resolved plan carries no field term (field_term_active is False for it; a spin echo "
        f"has none only when its plan drops every field mode, which a stated tol= does for some reads and not "
        f"others, and tol=None never does) or leaves the field inactive, or replay a compartment declared "
        f"uniform")


# --------------------------------------------------------------------------- the error bar


#: Roundoff admitted beyond |f| = 1 in the empirical-Bernstein domain: a value in [-1 - tol, 1 + tol] is inside the
#: documented domain and is NOT clipped; the bound is computed on the very values the mean is (rescaled by the
#: range, see :func:`ensemble`), a value beyond it is refused.
BERNSTEIN_DOMAIN_TOL = 1e-12


def _bernstein_tail(x, log):
    """The one-sided Maurer–Pontil empirical-Bernstein radius for the mean of i.i.d. ``x`` in [0, 1] (walker axis
    first): with probability >= 1 - delta, ``E mean - mean <= sqrt(2 var ln(2/delta) / n) + 7 ln(2/delta) / (3 (n-1))``
    (and the same for ``mean - E mean``), ``log`` the ``ln(2 / delta)`` of the tail (passed as a logarithm: ``2 / delta``
    overflows for a ``delta`` near the float limits), ``var`` the unbiased sample variance (Theorem 4, Maurer & Pontil, COLT
    2009; the theorem is ONE-sided, so ``delta`` is the failure budget of one tail)."""
    n = x.shape[0]
    var = x.var(axis=0, ddof=1)
    return np.sqrt(2.0 * var * log / n) + 7.0 * log / (3.0 * (n - 1))


def ensemble(w, f, *, norm=None, bernstein=None):
    """The weighted ensemble mean of per-walker values with its standard error, and optionally an empirical-
    Bernstein bound: ``(value, se, bound)``.

    ``w`` ``(n_w,)`` the walker weights, ``f`` ``(n_w, ...)`` the per-walker values (complex; the walker axis
    first), ``norm`` the normaliser (default ``w.sum()`` — pass the read's own, e.g. the selected weights' sum, when
    the weights are masked). Walkers of weight zero (an unselected pool) take no part. ``value = sum(w f) / norm``;
    ``se`` is the root of the summed weighted squared deviations ``sqrt(sum |w (f - value)|^2) / norm``, the standard
    error of the mean from the same per-walker values.

    When the selected weights are all equal and ``norm`` is their sum, ``value`` IS the plain arithmetic mean of the
    selected ``f`` and is computed as that mean (no weighted product, which could underflow or round away from it).
    The normaliser counts as the selected weights' sum when it matches it to a RELATIVE 1e-12 (no absolute
    tolerance): the same sum recomputed in a different order can differ in its last bits (2.0000000000000004
    against 2), and that roundoff must not turn the plain mean into a weighted quotient. The tolerance only selects
    the formula — where it applies, the value is computed AS the plain mean (``f.mean()``), so the empirical-
    Bernstein bound, proved for the plain mean, describes the returned value exactly and the tolerance cannot move
    it; a normaliser genuinely different from the sum (a relative difference above 1e-12) takes the weighted branch,
    where the bound is refused by name.

    ``bernstein`` gives the confidence ``delta`` (0 < delta < 1) for an empirical-Bernstein bound on the error of
    the returned ``value``, proved for the UNWEIGHTED mean of i.i.d. per-walker values whose real and imaginary parts
    lie in [-1, 1] (Maurer & Pontil, COLT 2009, Theorem 4, one-sided: each of the four tails — the real and the
    imaginary part, above and below, each scaled to [0, 1] — is taken at ``delta / 4``, so by the union bound the
    modulus of the complex error is within the sum of the two component radii with probability >= 1 - delta). The
    bound must describe the quantity returned, so it is refused by name unless ``value`` IS that plain mean of the
    selected ``f`` (the selected weights all equal and ``norm`` their sum), and unless the selected ``f`` are finite
    with ``|f| <= 1``. ``bound`` is ``None`` when ``bernstein`` is None."""
    w = np.asarray(w, np.float64)
    f = np.asarray(f)
    if not (np.issubdtype(f.dtype, np.floating) or np.issubdtype(f.dtype, np.complexfloating)):
        raise ValueError(f"ensemble: the per-walker values are floating or complex floating point, got {f.dtype} (an "
                         f"integer array overflows in abs and is not a signal)")
    if w.ndim != 1 or f.ndim < 1 or f.shape[0] != w.shape[0]:
        raise ValueError(f"ensemble: the weights are (n_w,) and the values (n_w, ...), got {w.shape} and {f.shape}")
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("ensemble: the weights are finite and non-negative")
    selected = w > 0.0
    if not selected.any():
        raise ValueError("ensemble: no walker has a positive weight, so the mean is not a signal")
    w, f = w[selected], f[selected]
    total = float(w.sum()) if norm is None else float(norm)
    if not (math.isfinite(total) and total > 0.0):
        raise ValueError("ensemble: the normaliser is not finite and positive, so the mean is not a signal")
    equal = bool(np.all(w == w[0]))
    plain = equal and math.isclose(total, float(w.sum()), rel_tol=1e-12, abs_tol=0.0)
    if plain:
        value = f.mean(axis=0)
        se = np.sqrt((np.abs(f - value) ** 2).sum(axis=0)) / w.shape[0]
    else:
        wf = w.reshape((w.shape[0],) + (1,) * (f.ndim - 1))
        value = (wf * f).sum(axis=0) / total
        se = np.sqrt((np.abs(wf * (f - value)) ** 2).sum(axis=0)) / total
    bound = None
    if bernstein is not None:
        delta = float(bernstein)
        if not 0.0 < delta < 1.0:
            raise ValueError(f"ensemble: bernstein is a confidence delta in (0, 1), got {bernstein!r}")
        if w.shape[0] < 2:
            raise ValueError("ensemble: the empirical-Bernstein bound needs at least two walkers")
        if not equal:
            raise ValueError("ensemble: the empirical-Bernstein bound is proved for the unweighted mean of i.i.d. "
                             "values; the selected weights are not all equal — pass bernstein=None")
        if not plain:
            raise ValueError(f"ensemble: the empirical-Bernstein bound describes the plain mean of the values, but the "
                             f"returned value is divided by norm={total!r}, not by the selected weights' sum "
                             f"{float(w.sum())!r}, so it is a different quantity — pass bernstein=None, or norm=None")
        if not np.all(np.isfinite(f)):
            raise ValueError("ensemble: the empirical-Bernstein bound requires finite per-walker values")
        scale = 1.0 + BERNSTEIN_DOMAIN_TOL
        # Evaluate the modulus in at least double precision from the stored components.
        domain_values = f.astype(np.result_type(f.dtype, np.float64), copy=False)
        if np.any(np.abs(domain_values) > scale):
            raise ValueError(f"ensemble: the empirical-Bernstein bound requires per-walker values with |f| <= 1 "
                             f"(roundoff of {BERNSTEIN_DOMAIN_TOL:g} admitted); a value outside is refused, not clipped")
        # Each part lies in [-scale, scale] and is mapped onto [0, 1] by its range, NOT clipped: the bound is then
        # computed on exactly the values the mean is, and the radius in f is the radius in x times the range 2 scale.
        # Each of the four tails is taken at delta / 4: ln(2 / (delta / 4)) = ln 8 - ln delta, formed from the log so a
        # delta near the float limits cannot overflow or underflow.
        log = math.log(8.0) - math.log(delta)
        re = (f.real + scale) / (2.0 * scale)
        im = (f.imag + scale) / (2.0 * scale)
        bound = 2.0 * scale * (_bernstein_tail(re, log) + _bernstein_tail(im, log))
    return value, se, bound


# --------------------------------------------------------------------------- the reads


@dataclasses.dataclass(frozen=True)
class OrbitResult:
    """The result of an orientation-average read (:func:`axial_read`, :func:`full_read`): the ensemble mean per
    b-value with its standard error, the optional empirical-Bernstein bound, and the estimator statement — which
    estimator ran and why it was allowed.

    ``value`` ``(n_b,)`` complex, ``se`` ``(n_b,)`` real, ``bound`` ``(n_b,)`` real or None (no ``bernstein`` given),
    ``estimator`` ``"axial-orbit"`` or ``"full-orbit"``, ``reason`` the declared symmetry and field scope that
    allowed the average."""

    value: np.ndarray
    se: np.ndarray
    bound: object
    estimator: str
    reason: str


def _read_norm(w, ew, compartment):
    """The normaliser of the ensemble mean: the selected weights' sum (the full sum when no compartment is given)."""
    w = np.asarray(w, np.float64)
    if compartment is None:
        norm = float(w.sum())
    else:
        norm = float(w[np.asarray(ew) != 0].sum())
    if not norm > 0.0:
        raise ValueError("the read's selected weights sum to zero, so the mean is not a signal")
    return norm


def _unit(v, what, axis):
    a = np.asarray(v, np.float64)
    n = float(np.linalg.norm(a)) if a.shape == (3,) and np.all(np.isfinite(a)) else float("nan")
    if not n > 0.0:
        raise ValueError(f"{what}: the axis is a finite non-zero 3-vector, got {axis!r}")
    return a / n


def read_axis(pack, axis, orientation=None):
    """``axis`` (a vector in the substrate's canonical frame, the frame :func:`symmetry` states its axis in) written in
    the frame the phase vectors of a read are in.

    The pack's positions are stored in its substrate frame ``F`` (``d_stored = F d_canonical``,
    :attr:`ReplayPack.substrate_frame`), and a read without ``orientation`` applies the gradient to the stored
    coordinates: its phase vectors are in the stored frame, ``F axis``. A read with ``orientation`` poses the
    specimen in the lab: its gradient is the lab's, ``G_stored = R^T G_lab`` with ``R`` =
    :meth:`ReplayPack.pose_rotation`, so its phase vectors are in the lab frame, ``R F axis``."""
    a = np.asarray(pack.substrate_frame, np.float64) @ _unit(axis, "read_axis", axis)
    if orientation is not None:
        a = np.asarray(pack.pose_rotation(orientation), np.float64) @ a
    return a


def _symmetry_axis(sym, axis, what, declared, frame_axis):
    """The axis an axial read uses, in the frame of the phase vectors, gated on the declared symmetry: ``declared`` is
    the declared axial axis written in that frame (``None`` under a full symmetry) and ``frame_axis`` the substrate
    frame's axis in it. A given axis (in that frame) must be parallel to the declared one; a missing axis takes the
    declared one (the substrate frame's axis under a full symmetry)."""
    if axis is None:
        if sym is None:
            raise ValueError(f"{what}: the pack declares no symmetry (symmetry() is None), so no orientation average "
                             "is allowed")
        if sym[0] == "axial":
            return declared
        if frame_axis is None:
            raise ValueError(f"{what}: the pack declares full rotational symmetry but no substrate frame axis, so "
                             "the average's axis is undeclared")
        return frame_axis
    a = _unit(axis, what, axis)
    if sym is None:
        raise ValueError(f"{what}: the pack declares no symmetry (symmetry() is None), so the average about "
                         f"{tuple(float(x) for x in a)} is not allowed")
    if sym[0] == "axial" and abs(abs(float(a @ declared)) - 1.0) > 1e-9:
        raise ValueError(f"{what}: the pack declares axial symmetry about {tuple(float(x) for x in declared)} in the "
                         f"read's frame, not about {tuple(float(x) for x in a)}")
    return a


def _frame_axis(pack):
    """The substrate frame's declared axis in the stored frame, unit length; ``None`` when the pack declares none or
    declares a degenerate one — a missing axis is not z, so the caller refuses by name where it needs one."""
    sub = pack.meta.get("substrate") or {}
    axis = (sub.get("frame") or {}).get("axis")
    if axis is None:
        return None
    a = np.asarray(axis, np.float64)
    n = np.linalg.norm(a)
    if a.shape != (3,) or not np.all(np.isfinite(a)) or n == 0.0:
        return None
    return np.asarray(pack.frame_axis, np.float64)


def _check_orbit_selection(compartment, read, what):
    """An orbit average replaces each walker's read by its average over the orbit, which keeps the expectation only
    where the selected walker ensemble — with its weights — is itself invariant under the orbit. A pool, selected by
    id, is (the declared symmetry makes every pool a union of orbits); an arbitrary walker mask or caller weights are
    not, and are refused by name."""
    if compartment is not None and np.asarray(compartment).dtype == bool:
        raise ValueError(f"{what}: a boolean walker mask selects an arbitrary subset of walkers, which need not be "
                         "invariant under the orbit, so the orbit average would not keep the expectation; select a "
                         "pool by id, or read walker_phases for the mask")
    if read.get("weights") is not None:
        raise ValueError(f"{what}: caller weights= make the weighted ensemble non-invariant under the orbit; read "
                         "walker_phases for them")


def _orbit_frame(pack, sym, axis, what, orientation):
    """The axis of an axial read in the phase vectors' frame, from :func:`_symmetry_axis`."""
    declared = None if sym is None or sym[0] != "axial" else read_axis(pack, sym[1], orientation)
    fa = _frame_axis(pack)
    if fa is not None and orientation is not None:
        fa = np.asarray(pack.pose_rotation(orientation), np.float64) @ fa
    return _symmetry_axis(sym, axis, what, declared, fa)


def axial_read(pack, build, bvalues, polar_angle, *, axis=None, compartment=None, bernstein=None, **read):
    """The axial orbit average as an ensemble read: per b-value the mean of the per-walker values
    ``axial_orbit(M_w, theta, axis) * exp(i Phi_w)`` — the diffusion phase averaged over the azimuth orbit about
    ``axis`` at the polar angle ``polar_angle``, each walker's own field phase carried along — with its standard
    error and optional empirical-Bernstein bound, as an :class:`OrbitResult` stating the estimator and why it ran.

    Gated twice, in order: :func:`check_field_scope` refuses a read whose reached compartments are not all declared
    ``"uniform"`` (naming them and their scopes), then the pack's declared :func:`symmetry` must allow the average —
    ``axis`` defaults to the declared axis and an explicit axis must be parallel to it, both in the frame of the phase
    vectors (the stored frame, or the lab frame under ``orientation=``: :func:`read_axis`); a pack declaring no symmetry
    is refused by name. ``build``, ``bvalues``, ``compartment`` and the read knobs are :func:`phase_split`'."""
    _check_orbit_selection(compartment, read, "axial_read")
    w, ew, M, Phi = phase_split(pack, build, bvalues, compartment=compartment, **read)
    b = np.asarray(bvalues, np.float64).reshape(-1)
    sym = symmetry(pack, compartment)
    a = _orbit_frame(pack, sym, axis, "axial_read", read.get("orientation"))
    theta = np.asarray(polar_angle, np.float64)
    if not np.all(np.isfinite(theta)):
        raise ValueError("axial_read: the polar angle is not finite")
    norm = _read_norm(w, ew, compartment)
    values, ses, bounds = [], [], []
    for k in range(b.size):
        th = theta if theta.ndim == 0 else theta.reshape(-1)[k]
        f = axial_orbit(M[:, k, :], th, axis=a)
        if Phi is not None:
            f = f * np.exp(1j * Phi[:, k])
        v, s, bd = ensemble(ew, f, norm=norm, bernstein=bernstein)
        values.append(v)
        ses.append(s)
        bounds.append(bd)
    if sym[0] == "axial":
        sym_text = f"declared axial symmetry about {sym[1]}"
    else:
        sym_text = "declared full rotational symmetry"
    scope_text = "no field term (field off for the read)" if Phi is None else "field on, every reached compartment declared uniform"
    reason = f"{sym_text}; {scope_text}"
    bound = None if bernstein is None else np.asarray(bounds, np.float64)
    return OrbitResult(np.asarray(values), np.asarray(ses, np.float64), bound, "axial-orbit", reason)


def full_read(pack, build, bvalues, *, compartment=None, bernstein=None, **read):
    """The full-rotation orbit average as an ensemble read: per b-value the mean of the per-walker values
    ``full_orbit(M_w) * exp(i Phi_w)`` — the diffusion phase averaged over the whole sphere of directions, each
    walker's own field phase carried along — with its standard error and optional empirical-Bernstein bound, as an
    :class:`OrbitResult`.

    Gated like :func:`axial_read`, but the sphere average is valid only under a declared FULL rotational symmetry:
    on an axially symmetric pack it would read the powder mean, not the signal at the row's direction, and is
    refused by name. ``build``, ``bvalues``, ``compartment`` and the read knobs are :func:`phase_split`'.
    Runs on numpy alone (the sinc needs no scipy)."""
    _check_orbit_selection(compartment, read, "full_read")
    w, ew, M, Phi = phase_split(pack, build, bvalues, compartment=compartment, **read)
    b = np.asarray(bvalues, np.float64).reshape(-1)
    sym = symmetry(pack, compartment)
    if sym is None or sym[0] != "full":
        raise ValueError("full_read: the pack declares no full rotational symmetry (symmetry() is "
                         f"{sym!r}), so the sphere average would read the powder mean, not the signal at the row's "
                         "direction")
    norm = _read_norm(w, ew, compartment)
    values, ses, bounds = [], [], []
    for k in range(b.size):
        f = full_orbit(M[:, k, :])
        if Phi is not None:
            f = f * np.exp(1j * Phi[:, k])
        v, s, bd = ensemble(ew, f, norm=norm, bernstein=bernstein)
        values.append(v)
        ses.append(s)
        bounds.append(bd)
    scope_text = "no field term (field off for the read)" if Phi is None else "field on, every reached compartment declared uniform"
    reason = f"declared full rotational symmetry; {scope_text}"
    bound = None if bernstein is None else np.asarray(bounds, np.float64)
    return OrbitResult(np.asarray(values), np.asarray(ses, np.float64), bound, "full-orbit", reason)


def phase_split(pack, build, bvalues, **read):
    """``(w, ew, M, Phi)``: the walkers' weights and effective weights (:meth:`ReplayPack.walker_phases`), the
    gradient-only phase vectors ``M`` ``(n_w, n_b, 3)`` of the encoding ``build`` makes at each of ``bvalues``, and
    the per-walker field phases ``Phi`` ``(n_w, n_b)`` — ``None`` when the read carries no field term, so that
    ``n . M + Phi`` is the phase of a gradient along ``n`` at that b in every case.

    ``build(directions, bvalues)`` returns a waveform (or a sequence holding one) of one row per direction and
    b-value, e.g. ``lambda d, b: pgse(d, delta, Delta, bvalues=b)``; it is called ONCE with the x, y and z unit
    directions at every b-value (b-major rows), so the three phases of one b are the same time profile at the same
    amplitude, and ``n . M`` is the phase of any direction at that b.

    **The field-scope gate.** A read carrying a susceptibility-field term (the pack's field, the tissue's chi and
    the scanner's B0, not refocused by the sequence) is served only where every compartment the read's walkers start
    in is declared ``"uniform"`` by :func:`field_scopes` — :func:`check_field_scope` refuses the rest by name, naming
    each compartment and its scope, because ``n . M`` assembled from the coordinate phases would carry the field
    ``sum(n)`` times instead of once and the orbit average would drop the gradient x field cross-term. Where served,
    the field phase is separated from the gradient phase by a second contraction of the same read with the tissue's
    chi zeroed (the bands the plan reads depend on the gradient alone, so the gradient part is bit for bit the same
    contraction); ``Phi`` is that difference, the same for every coordinate direction up to roundoff. A read whose
    resolved plan carries no field term (a field-free pack, a zero chi, no B0, or a refocusing sequence whose plan drops
    every field mode: a stated ``tol=`` does so for some reads, not all, and the default ``tol=None`` keeps the residual) is served as before and
    returns ``Phi = None``.

    ``read`` is passed to :meth:`ReplayPack.walker_phases` (``tol=``, ``K=``, ``tissue=``, ``compartment=`` ...);
    ``compartment`` may be given inside ``read`` or as its own keyword. A pack without an embedded substrate spec is
    refused by :attr:`ReplayPack.susceptibility_field`, as every replay route refuses it."""
    b = np.asarray(bvalues, np.float64).reshape(-1)
    if b.size == 0 or not np.all(np.isfinite(b)):
        raise ValueError("phase_split: the b-values are a non-empty list of finite numbers")
    compartment = read.pop("compartment", None)
    dirs = np.tile(np.eye(3), (b.size, 1))
    wf = build(dirs, np.repeat(b, 3))
    scopes = check_field_scope(pack, wf, compartment=compartment, what="phase_split", **read)
    w, ew, phi_on = pack.walker_phases(wf, compartment=compartment, **read)
    phi_on = np.asarray(phi_on, np.float64).reshape(phi_on.shape[0], b.size, 3)
    if scopes is None:
        return w, ew, phi_on, None
    off = dict(read)
    off["compartment"] = compartment
    tissue = off.get("tissue")
    if tissue is not None:
        from dmipy_replay.spec.tissue import Tissue
        if not isinstance(tissue, Tissue):
            raise ValueError(f"phase_split: the tissue is a Tissue record whose chi can be zeroed for the "
                             f"field-free contraction, got {tissue!r}")
        off["tissue"] = dataclasses.replace(tissue, chi_iso=None, chi_aniso=0.0)
    off.pop("modes", None)
    _w2, _ew2, phi_off = pack.walker_phases(wf, **off)
    M = np.asarray(phi_off, np.float64).reshape(phi_off.shape[0], b.size, 3)
    Phi = (phi_on - M).mean(axis=2)
    return w, ew, M, Phi

def ensemble_read(w, ew, values, *, eb_conf=None):
    """``(value, se, eb)`` of the ensemble mean of per-walker ``values`` ``(n_w, ...)``, real or complex.

    ``value = sum_w ew_w values_w / sum_w w_w`` over the walker axis (axis 0) -- the ensemble mean
    :meth:`~dmipy_replay.replay.replay.ReplayPack.replay` forms, so an orbit average and any read built on
    the same per-walker values share this one error bar. ``ew`` broadcasts against ``values`` (a per-walker
    ``(n_w,)`` serves every column; a per-measurement ``(n_w, n_b)`` needs its trailing axes added by the
    caller). ``se`` is the root of the summed weighted squared deviations,
    ``sqrt(sum_w |ew_w (values_w - value)|^2) / sum_w w_w`` -- for complex ``values`` the root of the summed
    real and imaginary parts, so an error that lives in the imaginary part is seen.

    ``eb`` is None unless ``eb_conf`` is given (a confidence delta in ``(0, 1)``), and then it is the
    empirical-Bernstein bound of Maurer and Pontil (Bernoulli 15(2), 2009) on the deviation of the
    UNWEIGHTED walker mean of ``values`` from its expectation, formed per real component and combined in
    quadrature for complex values; it binds ``value`` itself when the weights are uniform. Its
    preconditions are checked, not assumed: every ``|values_w| <= 1`` (a unit-modulus kernel read against a
    density) and at least two walkers, each refused by name otherwise.
    """
    w = np.asarray(w, np.float64).reshape(-1)
    z = np.asarray(values)
    if z.ndim < 1 or z.shape[0] != w.size:
        raise ValueError(f"ensemble_read: the per-walker values lead with the {w.size} walkers, got shape {z.shape}")
    if not np.all(np.isfinite(w)) or float(w.sum()) <= 0:
        raise ValueError("ensemble_read: the spin weights are finite and sum to a positive number")
    e = np.asarray(ew, np.float64)
    if e.ndim >= 1 and e.shape[0] == z.shape[0]:
        e = e.reshape(e.shape + (1,) * (z.ndim - e.ndim))       # per-walker weights lead, serving every column
    try:
        e = np.broadcast_to(e, z.shape)
    except ValueError:
        raise ValueError(f"ensemble_read: the effective weights of shape {np.asarray(ew).shape} do not broadcast "
                         f"against the per-walker values of shape {z.shape}") from None
    wsum = float(w.sum())
    value = (e * z).sum(axis=0) / wsum
    se = np.sqrt((np.abs(e * (z - value)) ** 2).sum(axis=0)) / wsum
    eb = None
    if eb_conf is not None:
        delta = float(eb_conf)
        if not np.isfinite(delta) or not 0.0 < delta < 1.0:
            raise ValueError(f"ensemble_read: eb_conf is a confidence delta in (0, 1), got {eb_conf!r}")
        if w.size < 2:
            raise ValueError("ensemble_read: the empirical-Bernstein bound needs at least two walkers")
        biggest = float(np.max(np.abs(z))) if z.size else 0.0
        if biggest > 1.0 + 1e-9:
            raise ValueError(f"ensemble_read: a per-walker value reaches modulus {biggest:.6g} > 1, so the "
                             "empirical-Bernstein bound (which assumes |f_w| <= 1) does not apply")
        log = np.log(2.0 / delta)

        def _mp(x):
            """The bound on one real component in [-1, 1], mapped to [0, 1] for Maurer--Pontil."""
            x = (np.asarray(x, np.float64) + 1.0) / 2.0
            return 2.0 * _bernstein_tail(x, log)

        eb = np.hypot(_mp(z.real), _mp(z.imag)) if np.iscomplexobj(z) else _mp(z.real)
    return value, se, eb


def phase_vectors(pack, build, bvalues, **read):
    """``(w, ew, M)``: the walkers' weights and effective weights (:meth:`ReplayPack.walker_phases`) and the phase
    vectors ``M`` ``(n_w, n_b, 3)`` of the encoding ``build`` makes at each of ``bvalues``.

    ``build(directions, bvalues)`` returns a waveform (or a sequence holding one) of one row per direction and
    b-value, e.g. ``lambda d, b: pgse(d, delta, Delta, bvalues=b)``; it is called ONCE with the x, y and z unit
    directions at every b-value (b-major rows), so the three phases of one b are the same time profile at the same
    amplitude, and ``n . M`` is the phase of any direction at that b. ``read`` is passed to ``walker_phases``
    (``tol=``, ``K=``, ``tissue=`` ...). ``M`` is in the frame of the read's gradient: the stored frame, or the lab
    frame when ``orientation=`` poses the specimen (:func:`read_axis`).

    Restriction: ``M`` by linearity holds for the gradient term only. A susceptibility-field term (the pack's field
    with a tissue chi and a scanner B0, on a read that does not refocus it, e.g. a gradient echo) is the same for every
    direction, so ``n . M`` would carry it ``sum(n)`` times instead of once; such a read is refused by name
    (:meth:`~dmipy_replay.replay.replay.ReplayPack.field_term_active`), whatever the pack declares. A read whose
    resolved plan has no field term (a refocusing sequence whose plan drops every field mode, a zero chi, no
    B0, no field) is served; whether the default ``tol=`` drops a spin echo's residual depends on the read (a short
    spin echo: all of it; a longer PGSE at b = 1e5 s/m^2 in 3 T: 9 of 128 modes kept), and a read that keeps a mode is
    refused. The return is the three-tuple it has always been; the
    field-active reads of a compartment declared uniform are :func:`phase_split`'s, which returns the field phase as
    a fourth item."""
    b = np.asarray(bvalues, np.float64).reshape(-1)
    if b.size == 0 or not np.all(np.isfinite(b)):
        raise ValueError("phase_vectors: the b-values are a non-empty list of finite numbers")
    dirs = np.tile(np.eye(3), (b.size, 1))
    wf = build(dirs, np.repeat(b, 3))
    kw = {k: read[k] for k in _FIELD_TERM_KEYS if k in read}
    kw.setdefault("compartment", None)
    if pack.field_term_active(wf, **kw):
        raise ValueError(
            "phase_vectors: this read carries a susceptibility-field term (the pack's field, the tissue's chi and the "
            "scanner's B0, not refocused by the sequence). It is the same for every gradient direction, so the phase "
            "vector M assembled from the x, y, z phases would carry it sum(n) times instead of once and n . M would not be "
            "the phase of a gradient along n; read walker_phases / walker_signals per direction, use a read that "
            "carries no field term (field_term_active is False for it; a spin echo has none only when its plan "
            "drops every field mode, which a stated tol= does for some reads and not others, and tol=None "
            "never does) or leaves the field inactive, or use phase_split, which separates the field "
            "phase where the compartments are declared uniform")
    w, ew, phi = pack.walker_phases(wf, **read)
    return w, ew, np.asarray(phi, np.float64).reshape(phi.shape[0], b.size, 3)
