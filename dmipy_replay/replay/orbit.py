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
import numpy as np

from .._extras import need
from .dither import _sinc

__all__ = ["axial_orbit", "full_orbit", "phase_vectors"]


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
