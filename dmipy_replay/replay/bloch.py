"""The vector-Bloch propagator: every walker's magnetisation carried through the actual RF and gradient of a
sequence along its path read at the walk's block ends (:meth:`~dmipy_replay.replay.replay.ReplayPack.positions`),
the route of anything the scalar gate cannot express -- a non-nominal flip (B1+), a finite or shaped pulse, a
train's coherence pathways, an MT bound pool (RPK.md 6.5, ACQUISITION.md 7.2).

**The longitudinal model.** Over each piece of the walk a walker's ``M_z`` relaxes toward 1,
``M_z <- 1 + (M_z - 1) exp(-ell / T1)`` over the piece's duration ``ell`` -- per pool, with the MT bound
pool's ``T1_bound`` likewise, the rate blended by the piece's pool occupancies exactly as the transverse decay
is. The equilibrium is 1 per walker for every pool: a pool's water weight is already counted once, by the
spin weights of the ensemble mean (or by how many walkers were seeded in it), so a tissue at rest stays at
rest. The walker starts at ``M = (0, 0, 1)``. The regrown part is added to ``M_z`` only, after the piece's
precession: it carries no phase from before, and the increment ``1 - exp(-ell / T1)`` is the same for every
walker of a pool over the same piece, whatever its position -- a later pulse tips it into the transverse read
with no phase of its own, and the gradient after that pulse leaves it in phase exactly as it leaves the
walker's own magnetisation.

With no finite T1 stated (``None`` or ``inf`` everywhere), ``E1`` is 1 and the recovery term is absent
altogether: the propagator runs the decay-only arithmetic bit for bit. The recovering propagator of a single
pulse is :func:`~dmipy_replay.acquisition.rf.bloch_simulate`.
"""

from typing import NamedTuple

import numpy as np

from dmipy_analytic.constants import GAMMA

from ..acquisition.rf import RFSchedule, rf_carrier_phase

from ._replay_kernel import piece_phase_weights


def _rf_increment(M, flip, ax, xp=np):
    """``M`` (3, N) rotated by ``flip`` rad about the in-plane B1 axis ``ax`` rad (Rodrigues, axis
    ``(cos ax, sin ax, 0)``): one partial B1 step of a finite pulse, the free precession between increments
    supplying the off-resonance tilt. ``flip`` is a scalar (uniform B1) or per-walker ``(N,)`` (B1+ transmit
    inhomogeneity); ``flip = 0`` is the identity. ``xp`` is numpy or jax.numpy: the one RF rotation of the
    package, on host arrays and on traced operands alike."""
    ux, uy = xp.cos(ax), xp.sin(ax)
    c, s = xp.cos(flip), xp.sin(flip)
    omc = 1.0 - c
    Mx, My, Mz = M[0], M[1], M[2]
    return xp.stack([(c + ux * ux * omc) * Mx + (ux * uy * omc) * My + (uy * s) * Mz,
                     (ux * uy * omc) * Mx + (c + uy * uy * omc) * My + (-ux * s) * Mz,
                     (-uy * s) * Mx + (ux * s) * My + c * Mz])

def finite_180_longitudinal_dwell(phi_pre, tau_180, phi_B1=0.0):
    r"""Per-walker longitudinal dwell during a finite 180° refocusing pulse.

    A 180° rotates M about the B1 axis.  The component ALONG B1 stays transverse the
    whole pulse; only the PERPENDICULAR component swings transverse → longitudinal →
    transverse, spending time at z where T1 (not T2 / surface / susceptibility) acts.
    For a walker arriving with transverse azimuth ``phi_pre`` (its accumulated
    gradient + susceptibility phase relative to the static-spin reference), the
    longitudinal dwell is

        tau_par = sin²(phi_pre − phi_B1) · tau_180 / 2 .

    Meiboom-Gill (``phi_B1 = 0``) keeps a coherent on-resonance spin off z
    (tau_par = 0), while a uniformly dephased ensemble (<sin²> = 1/2) gives
    tau_par → tau_180 / 4 — the per-walker, tissue-blind replacement for the scalar
    ``|cos|`` / ``cos²`` profiles.

    Parameters
    ----------
    phi_pre : array-like   per-walker accumulated transverse phase at the pulse (rad).
    tau_180 : float        refocusing pulse duration (s).
    phi_B1 : float         azimuth of the B1 axis vs the static reference (rad); 0 = MG.

    Returns
    -------
    np.ndarray   per-walker longitudinal dwell ``tau_par`` (s).  Move this much dwell
        from the T2 to the T1 channel.
    """
    return np.sin(np.asarray(phi_pre, dtype=np.float64) - phi_B1) ** 2 * (0.5 * tau_180)

_BLOCH_PHASE_TABLE_BYTES = 512 * 2 ** 20      # device budget for one batch of per-piece phase tables

class _BlochTerms(NamedTuple):
    """The operator of a vector-Bloch replay per PIECE of the walk -- the block grid cut at every RF instant -- in
    the order the propagator applies them: the RF rotations that open the piece, free precession over it,
    transverse wall attenuation, relaxation."""
    k: np.ndarray               # (n_p,) block each piece lies in
    w_lo: np.ndarray            # (n_meas, n_p, 3) precession weight on r[k] (gamma included)
    w_hi: np.ndarray            # (n_meas, n_p, 3) precession weight on r[k + 1]
    flips: np.ndarray           # (n_p, n_ev) RF rotation opening each piece, per event slot, rad (0 = none)
    axes: np.ndarray            # (n_p, n_ev) B1 phase of each slot, rad
    b1: object                  # transmit scale: float, or (n_w,) per walker
    dphi_extra: object          # (n_p, n_w) precession beyond the gradient over the piece, or None
    surf: object                # (n_p, n_w) transverse wall factor over the piece, or None
    E2: np.ndarray              # (n_p, n_w) or (n_p, 1) transverse relaxation factor over the piece
    E1: np.ndarray              # (n_p, n_w) or (n_p, 1) longitudinal relaxation factor over the piece
    R1: object                  # (n_p, n_w) or (n_p, 1) recovered fraction ``1 - E1`` over the piece, or None
    weights: object             # (n_w,) normalised ensemble weights, or None (plain mean)
    echo_pieces: object         # tuple of piece indices after which the echoes are read, or None

def _bloch_timeline(rf_events, n_t, h, t0=None, read_times=()):
    """Cut the walk at the block ends and at every RF instant -- and at each of ``read_times``, the instants (s, on
    the same clock) a signal is read at, which need not be block ends. Returns the edges (sorted, ``(n_p + 1,)``), the
    rotations opening each piece ``[(piece, flip, axis), ...]`` and the pulse windows
    ``[(pulse_start, pulse_end, offset_hz), ...]`` over which a carrier offset and slice-select off-resonance act.

    With ``t0`` the block ends are those of the WINDOW of the walk starting at ``t0`` on the schedule's clock (RPK.md
    4.3), every time on that clock: an instant belongs to the window ``(t0, t0 + T]`` (and ``t = 0`` to the first),
    its carrier window kept on the original clock; nothing is refused, since what lies outside is another window's
    (the whole schedule is checked against the whole walk once, without ``t0``).

    Without ``t0`` a finite pulse whose window begins before 0 (centre earlier than half its length) is refused by
    name, ``rf_pulse_starts_before_sequence``, with the nearest valid pulse in the message: the same pulse centred at
    half its length. Nothing is shifted or clipped.

    A finite pulse's sub-rotations each belong to the piece they open. One that would act at or after the end has not
    been played: a walk that ends inside a pulse leaves the state a longer walk has at that instant."""
    T = (int(n_t) - 1) * float(h)
    tol = 1e-9 * float(h)
    start = 0.0 if t0 is None else float(t0)
    end = start + T
    ends = start + np.arange(int(n_t)) * float(h)
    inside = (lambda t: (t > start + tol or (start == 0.0 and t >= -tol)) and t <= end + tol)
    rots, instants = [], []
    for t in read_times:                                                     # a readout cuts a piece, it does not rotate
        if inside(float(t)):
            instants.append(min(float(t), end))
    schedule = RFSchedule(rf_events)
    windows = [(*e.window, e.offset_hz) for e in schedule]
    for e, (a, b, offset_hz) in zip(schedule, windows):
        t_s, dur = e.t_s, e.duration_s
        if t0 is None and dur > 0.0 and a < -tol:
            raise ValueError(
                f"rf_pulse_starts_before_sequence: the finite pulse {e.label!r} centred at t_s = {t_s:.6g} s with "
                f"duration_s = {dur:.6g} s begins at {a:.6g} s, before the sequence starts at 0. Centre it at "
                f"t_s = {dur / 2.0:.6g} s (half its length) or later, and move what follows it by as much. "
                f"For a sequence built with SequenceTiming, state t_prep = {dur / 2.0:.6g} s or more.")
        if t0 is None and (t_s < -tol or (a if dur > 0.0 else t_s) > T + tol):
            raise ValueError(f"RF event at t = {t_s:.6g} s lies outside the walk [0, {T:.6g}] s")
        nsub = max(1, int(round(dur / float(h)))) if dur > 0.0 else 1
        ts = (np.clip(t_s - dur / 2.0 + (np.arange(nsub) + 0.5) * dur / nsub, 0.0, None) if dur > 0.0
              else np.array([t_s]))
        dflips, axes = e.flip_split(nsub)                                  # even, or by the pulse's envelope
        # Conjugate each RF increment into the water frame at its own instant.
        # This leaves readouts and the state passed between windows in that frame.
        if offset_hz != 0.0 and dur > 0.0:
            axes -= rf_carrier_phase(offset_hz, a, b, a, ts, atol=tol)
        for t, f, ax in zip(ts, dflips, axes):
            t = float(t)
            if dur == 0.0 and t0 is None:
                t = min(t, end)
            if (start - tol <= t < end - tol) if dur > 0.0 else inside(t):
                rots.append((t, float(f), float(ax)))
                instants.append(t)
    times = np.sort(np.concatenate([ends, np.asarray(instants, np.float64)]))
    edges = [times[0]]
    for t in times[1:]:
        if t - edges[-1] > tol:
            edges.append(t)
    edges = np.asarray(edges)
    if rots and any(abs(t - edges[-1]) <= tol for t, _, _ in rots):
        edges = np.append(edges, edges[-1])                                  # a rotation at T opens an empty piece
    def piece_of(t):
        i = int(np.argmin(np.abs(edges[:-1] - t)))
        return i
    rotations = [(piece_of(t), f, ax) for t, f, ax in rots]
    return edges, rotations, windows


def _bloch_replay_terms(trajectory, h, G, dt_wf, rf_events, *, T2, T1, comp_traj,
                        T2_per_comp, T1_per_comp, extra_phase_per_step,
                        dlog_boundary_unit, surface_relaxivity, D, b1_scale, slice_offsets,
                        slice_gradient, bound_frac, T2_bound, T1_bound, off_resonance_bound,
                        weights, echo_steps=None, echo_times=None, t0=None):
    """Resolve the sequence and substrate inputs of :func:`replay_bloch` into per-piece terms.

    Both Bloch replays consume this; the numpy loop and the JAX scan then differ only in how they iterate the
    identical operator, which is what makes the numpy one the reference.

    The walk is cut at the block ends and at every RF instant (:func:`_bloch_timeline`). Over each piece the gradient
    precession is exact for the piecewise-linear path (:func:`_replay_kernel.piece_phase_weights`), relaxation
    runs for the piece's duration, and the per-block-end wall contact and off-resonance are shared by duration. A
    hard pulse is one rotation at its instant; a finite pulse of ``duration_s`` is ``round(duration/dt)``
    sub-rotations spread over its window with the flip split evenly (or by its envelope); its carrier
    ``offset_hz`` advances the RF rotation axes in the water frame. The ``slice_offsets``/``slice_gradient``
    give physical precession over the window (a hard pulse has no window). The pool occupancies are the pieces' own, ``comp_traj`` ``(n_w, n_p, n_pools)``
    and ``bound_frac`` ``(n_w, n_p)``: each the average over the piece of its pool's occupancy, so the rate over a piece is
    the sum over the pools of occupancy times rate (RPK.md 5.3, 9.5.7); an MT ``bound_frac`` adds the bound pool's
    relaxation and its off-resonance precession by occupancy. Every walker recovers toward 1
    (by the fraction ``R1 = 1 - E1`` per piece), whatever its pool.
    """
    G = np.asarray(G, np.float64)
    n_w, n_t, _ = trajectory.shape
    dt = float(h)
    if echo_steps is not None and echo_times is not None:
        raise ValueError("echo_steps (save indices on the block grid) and echo_times (instants, s) are two ways to say the "
                         "readouts: give one")
    base = 0.0 if t0 is None else float(t0)
    # a readout stated as an index is at that block end; stated as an instant it is read THERE: the piece it falls in
    # is cut at it, so the signal is the state at the readout and not at the nearest end of a block
    read_at = (None if echo_steps is None and echo_times is None else
               [base + int(e) * dt for e in echo_steps] if echo_steps is not None else [float(t) for t in echo_times])
    edges, rotations, windows = _bloch_timeline(rf_events, n_t, dt, t0=t0, read_times=read_at or ())
    w_lo, w_hi, k = piece_phase_weights(G, dt_wf, edges, n_t, dt, t0=t0)       # (n_meas, n_p, 3), (n_p,)
    n_p = k.size
    start = 0.0 if t0 is None else float(t0)
    ell = np.diff(edges)                                                      # (n_p,) piece durations
    frac = ell / dt

    def occupancy(name, arr, ndim):
        a = np.asarray(arr, np.float64)
        if a.ndim != ndim or a.shape[:2] != (n_w, n_p):
            raise ValueError(f"{name} is the occupancy of every walker over each PIECE of the walk (the block grid cut at "
                             f"every RF instant): shape ({n_w}, {n_p}{', n_pools' if ndim == 3 else ''}); got {a.shape}")
        return a
    bf = None
    if bound_frac is not None:
        if T2_bound is None or T1_bound is None:
            raise ValueError("T2_bound and T1_bound are required when bound_frac is set.")
        bf = occupancy("bound_frac", bound_frac, 2).T                          # (n_p, n_w)

    def rate(per_comp, scalar, bound_T):
        """Per piece, the rate of the pool occupancies: ``sum_g f_g / T_g`` over ``comp_traj`` (the geometric pools'
        occupancies, the bound occupancy already taken out of them) plus ``f_bound / T_bound``."""
        if comp_traj is not None:
            f = occupancy("comp_traj", comp_traj, 3)
        if per_comp is not None:
            if comp_traj is None:
                raise ValueError("comp_traj is required with per-compartment relaxation.")
            r = 1.0 / np.asarray(per_comp, np.float64)
            if f.shape[2] != r.size:
                raise ValueError(f"comp_traj holds {f.shape[2]} pools and the per-compartment times {r.size}")
            out = np.tensordot(f, r, axes=([2], [0])).T                            # (n_p, n_w)
        else:
            out = np.full((n_p, 1), 0.0 if scalar is None else 1.0 / float(scalar))
            if bf is not None:
                out = (1.0 - bf) * out
        if bf is not None:
            out = out + bf * (1.0 / float(bound_T))
        return out
    invT2 = rate(T2_per_comp, T2, T2_bound)
    invT1 = rate(T1_per_comp, T1, T1_bound)

    # the occupancy and the bound fraction are the pieces' own: the average over each piece of the pool occupancies
    # (compression.occupancy_pieces); a sampled quantity (a field or the wall contact at the block ends) is read
    # through the path interpolant with the piece's unit moments (lo on block end k, hi on block end k + 1)
    k1 = np.minimum(k + 1, n_t - 1)
    a_rel, b_rel = edges[:-1] - start - k * dt, edges[1:] - start - k * dt
    u_hi = (b_rel ** 2 - a_rel ** 2) / (2.0 * dt)                            # int (t - t_k) dt / dt
    u_lo = ell - u_hi

    dphi_extra = None
    def add(term):
        nonlocal dphi_extra
        dphi_extra = term if dphi_extra is None else dphi_extra + term

    if bf is not None and float(off_resonance_bound) != 0.0:
        add(bf * (2.0 * np.pi * float(off_resonance_bound) * ell)[:, None])
    E2 = np.exp(-ell[:, None] * invT2)                                        # (n_p, n_w | 1)
    E1 = np.exp(-ell[:, None] * invT1)
    # the recovered fraction over each piece, ``1 - E1``: every walker recovers toward 1 whatever its pool (a pool's
    # water weight is counted once, in the spin weights), the rate blended by the occupancies. Its own ``expm1``, and
    # the step ``Mz + (1 - Mz) R1``: in single precision ``E1`` of a piece short against T1 rounds to near 1 and its
    # error grows with the number of pieces. Absent altogether when no finite T1 is stated anywhere -- then E1 is 1
    # and the propagators run the decay-only arithmetic bit for bit.
    stated = (T1, T1_per_comp, T1_bound if bound_frac is not None else None)
    R1 = None
    if any(v is not None and bool(np.any(np.isfinite(np.asarray(v, np.float64)))) for v in stated):
        R1 = -np.expm1(-ell[:, None] * invT1)

    if extra_phase_per_step is not None:
        x = np.asarray(extra_phase_per_step, np.float64).T / dt                  # (n_t, n_w): the sampled rate
        add(u_lo[:, None] * x[k] + u_hi[:, None] * x[k1])

    surf = None
    if (surface_relaxivity is not None and dlog_boundary_unit is not None
            and float(surface_relaxivity) != 0.0):
        if D is None:
            raise ValueError("D required when surface_relaxivity is not None.")
        surf = np.exp((float(surface_relaxivity) / float(D)) * np.asarray(dlog_boundary_unit, np.float64).T[k1]
                      * frac[:, None])

    slots = {}
    for pi, f, ax in rotations:
        slots.setdefault(pi, []).append((f, ax))
    n_ev = max([len(v) for v in slots.values()] + [1])
    flips = np.zeros((n_p, n_ev)); axes = np.zeros((n_p, n_ev))
    for pi, lst in slots.items():
        for j, (f, a) in enumerate(lst):
            flips[pi, j], axes[pi, j] = f, a
    if windows and slice_offsets is not None and float(slice_gradient) != 0.0:
        overlap = np.zeros(n_p)
        for a, b, _ in windows:
            overlap += np.clip(np.minimum(edges[1:], b) - np.maximum(edges[:-1], a), 0.0, None)
        add(overlap[:, None] * (GAMMA * float(slice_gradient) * np.asarray(slice_offsets, np.float64))[None, :])

    b1 = 1.0 if b1_scale is None else np.asarray(b1_scale, np.float64)
    wn = None
    if weights is not None:
        wn = np.asarray(weights, np.float64)
        wn = wn / wn.sum()
    echo_pieces = None
    if read_at is not None:
        ends = edges[1:]
        # The piece an echo is read after: the LAST piece ending at the echo instant, so that a pulse
        # acting exactly at the walk's end (it opens the empty terminal piece the timeline appends) has
        # acted before the read -- the state after the pulse, as the walk leaves it, not before it.
        echo_pieces = tuple(int(ends.size - 1 - np.argmin(np.abs(ends - t)[::-1])) for t in read_at)
    return _BlochTerms(k, w_lo, w_hi, flips, axes, b1, dphi_extra, surf, E2, E1, R1, wn, echo_pieces)

def _bloch_replay_output(sig_last, M_last, echo_out, echo_pieces, return_walker_signals):
    if echo_pieces is not None:                  # readouts were stated, as block indices or as instants
        return echo_out
    if return_walker_signals:
        return M_last, sig_last
    return sig_last

def replay_bloch(trajectory, h, G, dt_wf, rf_events, *,
                 T2=None, T1=None, comp_traj=None,
                 T2_per_comp=None, T1_per_comp=None, extra_phase_per_step=None,
                 dlog_boundary_unit=None, surface_relaxivity=None, D=None,
                 echo_steps=None, echo_times=None, echo_per_walker=False,
                 weights=None, return_walker_signals=False,
                 b1_scale=None, slice_offsets=None, slice_gradient=0.0,
                 bound_frac=None, T2_bound=None, T1_bound=None,
                 off_resonance_bound=0.0, t0=None, M_init=None, return_state=False):
    """Emergent per-walker vector-Bloch replay on the stored (field-independent) walk.

    Propagates each walker's magnetisation ``M = (Mx, My, Mz)`` through the ACTUAL sequence operators -- RF
    rotations from ``rf_events``, the physical gradient precession ``gamma int G(t) . r_w(t) dt``, per-comp
    T2/T1, surface relaxivity, an optional susceptibility off-resonance field, and an optional MT bound-pool
    blend -- piece by piece, the walk cut at every block end and every RF instant, so the phase accrued before a
    pulse is flipped by it exactly wherever the pulse falls (:func:`_bloch_replay_terms`). The forward-engine
    counterpart is dmipy-sim's ``engine.bloch.simulate_bloch``.

    This is the numpy REFERENCE: a Python loop over measurements and pieces written so each operator is one
    readable line.

    The magnetisation and every signal are stated in ONE frame, the one turning at the scanner's reference frequency, at
    every sample, inside a pulse too. A pulse with ``offset_hz`` turns its B1 axis in that frame: at time ``t`` it stands
    at ``axis_deg + 360 offset_hz (t - start)`` degrees.

    Coherence pathways / refocusing are EMERGENT: the 180 conjugates the accumulated phase, so the spin echo
    forms by itself. **Pass the PHYSICAL (same-sign-lobe) gradient** (``ScannerSequence.G``, on its own grid).

    The longitudinal magnetisation recovers toward 1 over each piece,
    ``M_z <- 1 + (M_z - 1) exp(-ell / T1)`` -- per pool, the rate blended by the piece's occupancies; the
    equilibrium is 1 per walker for every pool (the water weight is counted once, in the ensemble mean's
    weights); a walker starts at ``M = (0, 0, 1)``, unless ``M_init`` says otherwise. The regrown part is added to
    ``M_z`` only, after the piece's precession: it carries no phase from before, and the increment is the same
    for every walker of a pool over the same piece, whatever its position. With no finite T1 stated the recovery
    term is absent and the propagator runs the decay-only arithmetic bit for bit.

    Parameters
    ----------
    rf_events : RFSchedule or sequence of RFEvent
        The pulses (:class:`~dmipy_replay.acquisition.rf.RFEvent`, fields ``t_s``, ``flip_deg``, ``axis_deg``,
        ``duration_s``, ``offset_hz``); ``axis_deg`` is the B1 phase (0 = x, 90 = y); ``duration_s = 0`` is an
        instantaneous hard pulse at ``t_s`` (any instant, not a block end); ``offset_hz`` an off-resonance carrier
        over a finite pulse.
    T2, T1 / T2_per_comp, T1_per_comp : per-pool times (:func:`~dmipy_replay.replay.replay.ReplayPack.replay`).
    comp_traj : ``(n_w, n_p, n_pools)`` the occupancy of every geometric pool over each PIECE of the walk (the block grid
        cut at every RF instant, :func:`_bloch_timeline`): the average over the piece of ``f_g = (1 - b) [comp = g]``
        (``f_g = [comp = g]`` without a bound pool), the pool occupancies of a piece in which nothing changes being
        one-hot. :func:`~dmipy_replay.replay.compression.occupancy_pieces` forms it from a pack's columns.
    extra_phase_per_step : ``(n_w, n_t)`` the off-resonance phase each walker accrues per block end (a field read
        along the walk, a uniform offset, a crusher's winding), integrated with the path interpolant.
    bound_frac, T2_bound, T1_bound, off_resonance_bound : the MT bound pool: ``bound_frac`` ``(n_w, n_p)`` its occupancy
        ``f_bound = b`` averaged over each piece, ``T2_bound`` / ``T1_bound`` (s) its relaxation times and
        ``off_resonance_bound`` (Hz) its offset from the free pools.
    b1_scale : transmit (B1+) scale of every flip; per walker for an inhomogeneous field.
    slice_offsets, slice_gradient : slice-select off-resonance ``gamma G_slice z_w`` during finite pulses.
    weights : (n_w,) ensemble weights of the walker mean.
    echo_steps, echo_times, echo_per_walker : record ``Mxy`` at these SAVE indices (block ends), or at these INSTANTS
        (``echo_times``, s on the schedule's clock: the piece an instant falls in is cut there, so the walker is read in
        the state it has AT the readout, not at the end of the block), per walker if asked. One of the two.
    t0, M_init, return_state : ``trajectory`` as ONE WINDOW of a longer walk (RPK.md 4.3): its first block end sits
        at ``t0`` on the sequence's clock, every walker starts the window at ``M_init`` ``(n_meas, 3, n_w)`` (the
        state the previous window left it in; equilibrium when None), and with ``return_state`` the state every
        measurement leaves every walker in at the window's end, ``(n_meas, 3, n_w)``, is returned before the
        signals, for the next window to start from.

    Returns
    -------
    signals : (n_meas,) complex walker-mean ``Mx + i My`` at the end, or ``(n_meas, n_echo)`` (``(n_meas,
        n_echo, n_w)`` with ``echo_per_walker``) when ``echo_steps`` or ``echo_times`` is given, or ``(M_final, signals)`` with the
        per-walker (3, n_w) final magnetisation of the last measurement when ``return_walker_signals``; with
        ``return_state``, ``(M_all, <the above>)``.
    """
    tm = _bloch_replay_terms(trajectory, h, G, dt_wf, rf_events, T2=T2, T1=T1,
                             comp_traj=comp_traj, T2_per_comp=T2_per_comp, T1_per_comp=T1_per_comp,
                             extra_phase_per_step=extra_phase_per_step, dlog_boundary_unit=dlog_boundary_unit,
                             surface_relaxivity=surface_relaxivity, D=D, b1_scale=b1_scale,
                             slice_offsets=slice_offsets, slice_gradient=slice_gradient,
                             bound_frac=bound_frac, T2_bound=T2_bound, T1_bound=T1_bound,
                             off_resonance_bound=off_resonance_bound, weights=weights, echo_steps=echo_steps, echo_times=echo_times, t0=t0)
    traj = np.asarray(trajectory, np.float64)
    n_meas = tm.w_lo.shape[0]
    n_w = traj.shape[0]
    n_p = tm.k.size
    wmean = (lambda v: np.mean(v)) if tm.weights is None else (lambda v: (v * tm.weights).sum())
    echo_set = None if tm.echo_pieces is None else set(tm.echo_pieces)
    signals = np.empty(n_meas, np.complex128)
    echo_out = None
    M = None
    M_all = np.empty((n_meas, 3, n_w))
    for m in range(n_meas):
        if M_init is None:
            M = np.zeros((3, n_w))
            M[2] = 1.0                                          # equilibrium along +z
        else:
            M = np.array(np.asarray(M_init, np.float64)[m], copy=True)
        rec = []
        for p in range(n_p):
            for f, a in zip(tm.flips[p], tm.axes[p]):
                if f != 0.0:
                    M = _rf_increment(M, f * tm.b1, a)
            kp = tm.k[p]
            dphi = traj[:, kp, :] @ tm.w_lo[m, p] + traj[:, kp + 1, :] @ tm.w_hi[m, p]     # (n_w,)
            if tm.dphi_extra is not None:
                dphi = dphi + tm.dphi_extra[p]
            c, s_ = np.cos(dphi), np.sin(dphi)
            Mx = c * M[0] - s_ * M[1]
            My = s_ * M[0] + c * M[1]
            if tm.surf is not None:
                Mx, My = Mx * tm.surf[p], My * tm.surf[p]
            Mz = M[2] * tm.E1[p] if tm.R1 is None else M[2] + (1.0 - M[2]) * tm.R1[p]
            M = np.stack([Mx * tm.E2[p], My * tm.E2[p], Mz])
            if echo_set is not None and p in echo_set:
                mxy = M[0] + 1j * M[1]
                for _ in range(tm.echo_pieces.count(p)):
                    rec.append(mxy.copy() if echo_per_walker else wmean(mxy))
        signals[m] = wmean(M[0] + 1j * M[1])
        M_all[m] = M
        if echo_set is not None:
            if echo_out is None:
                echo_out = np.empty((n_meas, len(rec)) + ((n_w,) if echo_per_walker else ()), np.complex128)
            echo_out[m] = np.asarray(rec)
    out = _bloch_replay_output(signals, M, echo_out, tm.echo_pieces, return_walker_signals)
    return (M_all, out) if return_state else out


def _build_crusher(crusher, dt, n_t):
    """Per-step crusher phase rate (rad/step) for a per-walker u in [0,1).

    ``crusher`` = ``{'windows_s': [(t0,t1), ...], 'n_cycles': float | [float, ...]}`` or None.  Over a
    window of ``n_win`` steps the rate is ``2 pi n_cycles / n_win``, so a walker at
    macroscopic coordinate ``u`` accrues ``2 pi n_cycles u`` across the window and the
    ensemble (u ~ U[0,1)) dephases over ``n_cycles`` turns -- a DECLARED voxel-scale spoiler, for a winding the
    waveform does not play in ``G``. A spoiler that is played in ``G`` is not declared here: its winding follows
    from the waveform and the prescription (``ScannerSequence.voxel_factor``, dmipy-sim#375).

    ``n_cycles`` is stated, one number for every window or one per window, and windows ADD where they overlap:
    a spoiler and an unbalanced readout wind different amounts over the same interval and cannot share a
    figure.
    """
    rate = np.zeros(n_t, dtype=np.float64)
    if crusher is None:
        return rate, False
    windows = list(crusher.get('windows_s', []))
    if 'n_cycles' not in crusher:
        raise ValueError("a declared crusher states its winding: crusher = {'windows_s': [...], 'n_cycles': ...}. "
                         "There is no default number of turns; a spoiler played in G needs no declaration, since its "
                         "winding follows from the waveform and the prescription (dmipy-sim#375)")
    cyc = crusher['n_cycles']
    cyc = [float(cyc)] * len(windows) if np.ndim(cyc) == 0 else [float(c) for c in cyc]
    if len(cyc) != len(windows):
        raise ValueError(f"n_cycles is one number or one per window ({len(windows)}); got {len(cyc)}")
    for (t0, t1), n_cycles in zip(windows, cyc):
        i0, i1 = int(round(t0 / dt)), int(round(t1 / dt))
        i0, i1 = max(0, i0), min(n_t, i1)
        if i1 > i0:
            rate[i0:i1] += 2.0 * np.pi * n_cycles / (i1 - i0)
    return rate, True
