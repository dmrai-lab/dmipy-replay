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
exactly (the walker ensemble is symmetric, so the orbit average of the ensemble mean is the ensemble mean of the
orbit average) and lowers the variance of the estimate, because the orbit variance of each walker's read is
integrated out instead of sampled.

**The field-scope rule.** The orbit average replaces a walker's whole read — gradient phase plus susceptibility-field
phase — by an average of its diffusion phase alone, with the walker's own field phase carried along unchanged
(:func:`phase_vectors` returns the two parts separately for exactly this). That replacement keeps the expectation
only where the walker's FULL phase, gradient plus field, is invariant along the orbit, which holds exactly where the
susceptibility field does not vary with orientation within the walker's compartment. The scope is therefore declared
per compartment, decided by the reader from the pack's declared field structure (:func:`field_scopes`):

* ``"off"`` — the pack declares no susceptibility field (no magnetic pool), or the read carries no field term (a
  refocused sequence, a zero chi, no B0): the field is identically zero for the read, and every average is valid;
* ``"uniform"`` — the field is present but constant within the compartment (the lumen of a declared hollow
  cylinder, whose along-B0 field is the uniform Wharton–Bowtell one): the field phase is the same for every walker
  of the compartment, factors out of the orbit average, and the average is valid with the field on;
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
needed. J0 is scipy's (the ``pose`` extra, :func:`dmipy_replay._extras.need`: refused naming the extra where scipy is
absent), accurate to roundoff at every argument.
"""
import dataclasses
import math

import numpy as np

from .._extras import need
from .dither import _sinc

__all__ = ["FIELD_SCOPES", "OrbitResult", "axial_orbit", "axial_read", "check_field_scope", "ensemble",
           "field_scopes", "full_orbit", "full_read", "phase_vectors", "symmetry"]

#: The per-compartment field scopes :func:`field_scopes` declares.
FIELD_SCOPES = ("off", "uniform", "varying")

_FIELD_TERM_KEYS = ("tissue", "scanner", "orientation", "compartment", "tol", "K", "modes", "T2_b", "T1_b",
                    "delta_omega_b")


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


# --------------------------------------------------------------------------- the declared structure


def _pool_names(sub):
    return [p.get("name") for p in (sub or {}).get("pools") or []]


def _surface_radii(surface):
    """The sorted radii of a cylinder surface (its ``instances.radii`` or its single ``radius``), else None."""
    inst = surface.get("instances") or {}
    if inst.get("radii") is not None:
        return sorted(float(r) for r in inst["radii"])
    if surface.get("radius") is not None:
        return [float(surface["radius"])]
    return None


def _same_radii(a, b):
    return a is not None and b is not None and len(a) == len(b) and all(
        math.isclose(x, y, rel_tol=1e-9, abs_tol=0.0) for x, y in zip(a, b))


def _impermeable_unbinding(wall):
    """Whether a wall is declared impermeable and non-binding (a missing value is not a declaration)."""
    perm = wall.get("permeability") or {}
    mt = wall.get("mt_reactivity") or {}
    return (perm.get("in_to_out") == 0 and perm.get("out_to_in") == 0
            and mt.get("inside") == 0 and mt.get("outside") == 0)


def field_scopes(pack):
    """The per-compartment field-scope declaration of ``pack``: ``{pool name: "off" | "uniform" | "varying"}``,
    decided from the pack's declared field structure — the embedded substrate spec's pools and walls and the field
    source record (``compression.channels.susceptibility_grid.source``).

    * ``"off"`` for every pool when the pack declares its susceptibility field absent (no magnetic pool): the field
      is identically zero.
    * ``"uniform"`` for a pool inside a wall whose cylinder surface carries the declared hollow cylinder's inner
      radii, whose outside pool is the magnetic one, and which — like every wall bounding that pool — is impermeable
      and non-binding, so the pool's walkers stay inside the lumen whose along-B0 field is uniform (the
      Wharton–Bowtell field of the declared hollow cylinder).
    * ``"varying"`` for every other pool of a pack that declares a field: the sheath and the outside of a declared
      hollow cylinder vary as cos 2(alpha) around the fibre, and a pack whose field structure is not one this reader
      decides a scope from is treated as varying everywhere — conservative, so an orientation average is refused
      rather than guessed valid.

    A read that carries no field term (a refocused sequence, a zero chi, no B0) is field-free whatever the pack
    declares; :func:`check_field_scope` answers that case before consulting this declaration. A pack without an
    embedded substrate spec is refused by :attr:`ReplayPack.susceptibility_field`, as every replay route refuses
    it."""
    sub = pack.meta.get("substrate") or {}
    names = _pool_names(sub)
    if pack.susceptibility_field == "absent":
        return {name: "off" for name in names}
    scopes = {name: "varying" for name in names}
    channels = (pack.meta.get("compression") or {}).get("channels") or {}
    src = (channels.get("susceptibility_grid") or {}).get("source") or {}
    if src.get("kind") != "hollow_cylinder" or not src.get("inner_radii"):
        return scopes
    inner = sorted(float(r) for r in src["inner_radii"])
    magnetic = {p.get("name") for p in (sub.get("pools") or []) if p.get("susceptibility") is not None}
    walls = sub.get("walls") or []
    for wall in walls:
        surface = wall.get("surface") or {}
        if surface.get("kind") != "cylinder" or not _same_radii(_surface_radii(surface), inner):
            continue
        inside, outside = wall.get("inside_pool"), wall.get("outside_pool")
        if inside is None or outside is None or not (0 <= inside < len(names)) or not (0 <= outside < len(names)):
            continue
        if names[outside] not in magnetic:
            continue
        bounding = [w for w in walls if w.get("inside_pool") == inside or w.get("outside_pool") == inside]
        if not bounding or any(not _impermeable_unbinding(w) for w in bounding):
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


def _box_invariant_about(box_min, box_max, axis, line_point):
    """Whether the domain box is invariant under rotations about the line through ``line_point`` along the unit
    ``axis``: the axis parallel to a box axis, the cross-section perpendicular to it square, and the box centred on
    the axis line."""
    lo = np.asarray(box_min, np.float64)
    hi = np.asarray(box_max, np.float64)
    a = np.asarray(axis, np.float64)
    p = np.asarray(line_point, np.float64)
    if lo.shape != (3,) or hi.shape != (3,) or a.shape != (3,) or p.shape != (3,):
        return False
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(np.isfinite(a)) and np.all(np.isfinite(p))):
        return False
    if np.any(lo >= hi):
        return False
    k = int(np.argmax(np.abs(a)))
    if abs(abs(a[k]) - 1.0) > 1e-9:
        return False
    others = [i for i in range(3) if i != k]
    centre = (lo + hi) / 2.0
    d = centre - p
    if np.linalg.norm(d - (d @ a) * a) > 1e-12 * max(1.0, float(np.abs(hi - lo).max())):
        return False
    return math.isclose(hi[others[0]] - lo[others[0]], hi[others[1]] - lo[others[1]], rel_tol=1e-9, abs_tol=0.0)


def _strictly_inside(box_min, box_max, lo, hi):
    lo = np.asarray(lo, np.float64)
    hi = np.asarray(hi, np.float64)
    return bool(np.all(lo > np.asarray(box_min, np.float64)) and np.all(hi < np.asarray(box_max, np.float64)))


def symmetry(pack):
    """The pack's declared symmetry: ``None``, ``("axial", axis)`` or ``("full",)``, decided conservatively from the
    embedded substrate spec — the declaration an orientation average needs before it may replace a walker's read.

    ``("axial", a)`` when every wall is a cylinder coaxial with the unit axis ``a`` (parallel axes, all instance
    centres on one line along ``a``), every wall is impermeable and non-binding, the seeding is
    ``uniform_by_volume``, and the domain box is invariant under rotations about that axis line (``a`` along a box
    axis, the perpendicular cross-section square, the box centred on the line); with no walls, free diffusion in a
    box invariant about the frame axis. ``("full",)`` when every wall is a sphere with one common centre, every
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
        if not _box_invariant_about(box_min, box_max, a0, c0):
            return None
        return ("axial", tuple(float(x) for x in a0))
    if not surfs:
        # no walls: free diffusion in the box — axial about a box axis with a square cross-section through the centre
        frame_axis = (sub.get("frame") or {}).get("axis")
        if frame_axis is None:
            return None
        frame = np.asarray(frame_axis, np.float64)
        n = np.linalg.norm(frame)
        if frame.shape != (3,) or not np.all(np.isfinite(frame)) or n == 0.0:
            return None
        frame = frame / n
        centre = (np.asarray(box_min, np.float64) + np.asarray(box_max, np.float64)) / 2.0
        if _box_invariant_about(box_min, box_max, frame, centre):
            return ("axial", tuple(float(x) for x in frame))
        return None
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


def check_field_scope(pack, waveform, *, compartment=None, what="this read", **read):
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
    kw = {k: read[k] for k in _FIELD_TERM_KEYS if k in read}
    kw["compartment"] = compartment
    if not pack.field_term_active(waveform, **kw):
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
        f"use a read that refocuses the field (a spin echo) or leaves it inactive, or replay a compartment declared "
        f"uniform")


# --------------------------------------------------------------------------- the error bar


def _bernstein_part(x, delta):
    """The Maurer–Pontil empirical-Bernstein bound on the mean of i.i.d. ``x`` in [0, 1] (walker axis first):
    with probability >= 1 - delta, ``|mean - E mean| <= sqrt(2 var ln(2/delta) / n) + 7 ln(2/delta) / (3 (n-1))``,
    ``var`` the unbiased sample variance (Maurer & Pontil, COLT 2009)."""
    n = x.shape[0]
    var = x.var(axis=0, ddof=1)
    log = math.log(2.0 / delta)
    return np.sqrt(2.0 * var * log / n) + 7.0 * log / (3.0 * (n - 1))


def ensemble(w, f, *, norm=None, bernstein=None):
    """The weighted ensemble mean of per-walker values with its standard error, and optionally an empirical-
    Bernstein bound: ``(value, se, bound)``.

    ``w`` ``(n_w,)`` the walker weights, ``f`` ``(n_w, ...)`` the per-walker values (complex; the walker axis
    first), ``norm`` the normaliser (default ``w.sum()`` — pass the read's own, e.g. the selected weights' sum, when
    the weights are masked). ``value = sum(w f) / norm``; ``se`` is the root of the summed weighted squared
    deviations ``sqrt(sum |w (f - value)|^2) / norm``, the standard error of the mean from the same per-walker
    values.

    ``bernstein`` gives the confidence ``delta`` (0 < delta < 1) for an empirical-Bernstein bound on the error of
    the mean, proved for i.i.d. per-walker values bounded by 1 in modulus (Maurer & Pontil, COLT 2009, applied to
    the real and imaginary parts each scaled to [0, 1] at delta/2; the bound is their sum, bounding the modulus of
    the complex error). It is refused by name when the weights are not all equal (the bound is proved for the
    unweighted mean) or any ``|f| > 1``; ``bound`` is ``None`` when ``bernstein`` is None."""
    w = np.asarray(w, np.float64)
    f = np.asarray(f)
    if w.ndim != 1 or f.ndim < 1 or f.shape[0] != w.shape[0]:
        raise ValueError(f"ensemble: the weights are (n_w,) and the values (n_w, ...), got {w.shape} and {f.shape}")
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("ensemble: the weights are finite and non-negative")
    total = float(w.sum()) if norm is None else float(norm)
    if not total > 0.0:
        raise ValueError("ensemble: the normaliser is not positive, so the mean is not a signal")
    shape = (w.shape[0],) + (1,) * (f.ndim - 1)
    wf = w.reshape(shape)
    value = (wf * f).sum(axis=0) / total
    se = np.sqrt((np.abs(wf * (f - value)) ** 2).sum(axis=0)) / total
    bound = None
    if bernstein is not None:
        delta = float(bernstein)
        if not 0.0 < delta < 1.0:
            raise ValueError(f"ensemble: bernstein is a confidence delta in (0, 1), got {bernstein!r}")
        if w.shape[0] < 2:
            raise ValueError("ensemble: the empirical-Bernstein bound needs at least two walkers")
        if not np.all(w == w[0]):
            raise ValueError("ensemble: the empirical-Bernstein bound is proved for the unweighted mean of i.i.d. "
                             "values; these weights are not all equal — pass bernstein=None")
        if np.any(np.abs(f) > 1.0 + 1e-9):
            raise ValueError("ensemble: the empirical-Bernstein bound requires per-walker values with |f| <= 1")
        half = delta / 2.0
        bound = 2.0 * (_bernstein_part((f.real + 1.0) / 2.0, half) + _bernstein_part((f.imag + 1.0) / 2.0, half))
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


def _symmetry_axis(sym, axis, what, frame_axis):
    """The axis an axial read uses, gated on the declared symmetry: a given axis must be parallel to the declared
    one; a missing axis takes the declared one (the substrate frame's axis under a full symmetry)."""
    if axis is None:
        if sym is None:
            raise ValueError(f"{what}: the pack declares no symmetry (symmetry() is None), so no orientation average "
                             "is allowed")
        if sym[0] == "axial":
            return np.asarray(sym[1], np.float64)
        if frame_axis is None:
            raise ValueError(f"{what}: the pack declares full rotational symmetry but no substrate frame axis, so "
                             "the average's axis is undeclared")
        return np.asarray(frame_axis, np.float64)
    a = np.asarray(axis, np.float64)
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ValueError(f"{what}: the axis is a finite 3-vector, got {axis!r}")
    n = np.linalg.norm(a)
    if n == 0.0:
        raise ValueError(f"{what}: the axis is not zero, got {axis!r}")
    a = a / n
    if sym is None:
        raise ValueError(f"{what}: the pack declares no symmetry (symmetry() is None), so the average about "
                         f"{tuple(float(x) for x in a)} is not allowed")
    if sym[0] == "axial" and abs(abs(float(a @ np.asarray(sym[1], np.float64))) - 1.0) > 1e-9:
        raise ValueError(f"{what}: the pack declares axial symmetry about {sym[1]}, not about "
                         f"{tuple(float(x) for x in a)}")
    return a


def _frame_axis(pack):
    """The substrate frame's declared axis, unit length; ``None`` when the pack declares none or declares a
    degenerate one — a missing axis is not z, so the caller refuses by name where it needs one."""
    sub = pack.meta.get("substrate") or {}
    axis = (sub.get("frame") or {}).get("axis")
    if axis is None:
        return None
    a = np.asarray(axis, np.float64)
    n = np.linalg.norm(a)
    if a.shape != (3,) or not np.all(np.isfinite(a)) or n == 0.0:
        return None
    return a / n


def axial_read(pack, build, bvalues, polar_angle, *, axis=None, compartment=None, bernstein=None, **read):
    """The axial orbit average as an ensemble read: per b-value the mean of the per-walker values
    ``axial_orbit(M_w, theta, axis) * exp(i Phi_w)`` — the diffusion phase averaged over the azimuth orbit about
    ``axis`` at the polar angle ``polar_angle``, each walker's own field phase carried along — with its standard
    error and optional empirical-Bernstein bound, as an :class:`OrbitResult` stating the estimator and why it ran.

    Gated twice, in order: :func:`check_field_scope` refuses a read whose reached compartments are not all declared
    ``"uniform"`` (naming them and their scopes), then the pack's declared :func:`symmetry` must allow the average —
    ``axis`` defaults to the declared axis and an explicit axis must be parallel to it; a pack declaring no symmetry
    is refused by name. ``build``, ``bvalues``, ``compartment`` and the read knobs are :func:`phase_vectors`'.
    Needs scipy (the ``pose`` extra) for J0."""
    w, ew, M, Phi = phase_vectors(pack, build, bvalues, compartment=compartment, **read)
    b = np.asarray(bvalues, np.float64).reshape(-1)
    sym = symmetry(pack)
    a = _symmetry_axis(sym, axis, "axial_read", _frame_axis(pack))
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
    refused by name. ``build``, ``bvalues``, ``compartment`` and the read knobs are :func:`phase_vectors`'.
    Runs on numpy alone (the sinc needs no scipy)."""
    w, ew, M, Phi = phase_vectors(pack, build, bvalues, compartment=compartment, **read)
    b = np.asarray(bvalues, np.float64).reshape(-1)
    sym = symmetry(pack)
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


def phase_vectors(pack, build, bvalues, **read):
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
    contraction); ``Phi`` is that difference, the same for every coordinate direction up to roundoff. A refocused
    read (a spin echo) or a field-free one has no field term, is served as before, and returns ``Phi = None``.

    ``read`` is passed to :meth:`ReplayPack.walker_phases` (``tol=``, ``K=``, ``tissue=``, ``compartment=`` ...);
    ``compartment`` may be given inside ``read`` or as its own keyword. A pack without an embedded substrate spec is
    refused by :attr:`ReplayPack.susceptibility_field`, as every replay route refuses it."""
    b = np.asarray(bvalues, np.float64).reshape(-1)
    if b.size == 0 or not np.all(np.isfinite(b)):
        raise ValueError("phase_vectors: the b-values are a non-empty list of finite numbers")
    compartment = read.pop("compartment", None)
    dirs = np.tile(np.eye(3), (b.size, 1))
    wf = build(dirs, np.repeat(b, 3))
    scopes = check_field_scope(pack, wf, compartment=compartment, what="phase_vectors", **read)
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
            raise ValueError(f"phase_vectors: the tissue is a Tissue record whose chi can be zeroed for the "
                             f"field-free contraction, got {tissue!r}")
        off["tissue"] = dataclasses.replace(tissue, chi_iso=None, chi_aniso=0.0)
    off.pop("modes", None)
    _w2, _ew2, phi_off = pack.walker_phases(wf, **off)
    M = np.asarray(phi_off, np.float64).reshape(phi_off.shape[0], b.size, 3)
    Phi = (phi_on - M).mean(axis=2)
    return w, ew, M, Phi
