"""The sequence builders: one thin call per family, one mechanics behind them (:mod:`.assemble`).

The standard builders take the measurement axis -- ``gradient_directions`` and either ``bvalues`` (the exact b to
realise) or ``gradient_strengths`` (the amplitude to play) -- the family's shape parameters in the literature's
own vocabulary, an optional ``TE`` (measured from the centre of excitation; the smallest that fits when omitted),
``n_t``, the ``slew_rate`` limit and an optional timing budget, and returns a validated
:class:`~dmipy_replay.acquisition.scanner_sequence.ScannerSequence` carrying its ``Encoding`` and ``build_spec``::

    seq = pgse([[1, 0, 0]], delta=0.01, Delta=0.03, bvalues=[1e9])          # exact b
    seq = pgse([[1, 0, 0]], delta=0.01, Delta=0.03, gradient_strengths=0.08)  # the amplitude, b follows
    seq.G, seq.G_eff, seq.rf, seq.encoding.bvalues, seq.b(), seq.btensor()

:func:`dde` takes two direction inputs, block amplitudes ``G`` and an explicit sample step ``dt``; :func:`tde` takes
three, with ``G`` or ``bvalues`` per pair. :func:`pgse`, :func:`dde` and :func:`tde` are one, two and three pairs of
the same plan (:func:`_spin_echo_pairs`, played by :class:`~.assemble.SpinEchoPairs`): the ramps, the timing budget, the
TE search and the grid are the assembler's, once.

The families: :func:`pgse`, :func:`pgste` (the 3-pulse stimulated echo), :func:`fexi` (filter-exchange imaging: a
bipolar filter, the magnetisation stored over a mixing time, a bipolar detection; :func:`fexi_protocol` its standard
protocol, :func:`fexi_bvalues` the filter and detection b-values read off a built sequence), :func:`ogse` (sine,
cosine or trapezoidal trains), :func:`cpmg` (a refocusing train at constant or alternating polarity), :func:`constant_gradient` (a steady
gradient held from the 90 to the echo, with or without the 180, or an n-echo Carr-Purcell train of it), :func:`gre`,
:func:`mgre` (one excitation read at several echo times), :func:`ste` and :func:`pte` (b-tensor encodings),
:func:`dde` (two PGSE blocks along n1 and n2 with a mixing time between them), :func:`tde` (three PGSE pairs along
n1, n2 and n3 with two mixing times), :func:`mde` (N such pairs: the public constructor the last two are special cases of), and the
readers of a played gradient :func:`from_waveform`, :func:`from_btensor_waveform`, :func:`from_pgste_waveform`.
:func:`instantaneous` is a sequence's square limit, :func:`to_gradient_array` the square PGSE an analytical layer
integrates.
"""
from __future__ import annotations

import numbers
from dataclasses import replace

import numpy as np

from ..acquisition.rf import B1Pulse, RFEvent, RFSchedule, _SPOILED_EXCITATION, _SPOILED_READ, role_of
from ..acquisition.scanner_sequence import REFOCUS_ATOL, Encoding, Protocol, ScannerSequence
from ..constants import DEFAULT_SLEW_RATE, resolve_slew
from ..math.gradient_conversions import g_from_b, q_from_b
from ..acquisition.waveforms import b_from_gradient
from dmipy_analytic.constants import GAMMA
from ._helpers import _resolve_te, unify_length_reference_delta_Delta
from .assemble import (PreparedEchoTrain, EchoTrain, GradientEcho, SpinEchoPairs, StimulatedEcho, assemble, axis_pairs, _SineGrid, bipolar, cosine,
                       pair_timings, ramp_of, refocus_window, sine, trapezoid, trapezoid_train, _B_ITER, _B_RTOL, _first_step_at,
                       _state_timings, _steps_before, _peak_q)

__all__ = ["pgse", "pgste", "fexi", "fexi_protocol", "fexi_bvalues", "gre", "mgre", "bssfp", "cpmg", "constant_gradient", "ogse", "ste", "pte", "dde", "tde",
           "inversion_recovery", "saturation_recovery", "vfa_spgr", "from_waveform", "from_btensor_waveform",
           "from_pgste_waveform", "instantaneous", "to_gradient_array"]

_INT_TOL = 1e-6


def _rows(gradient_directions, *arrays, default_direction=(0.0, 0.0, 1.0), n=None):
    """The measurement axis: ``(n_m, 3)`` directions (a default axis when none are given) and the per-row
    broadcast of every array in ``arrays``."""
    if gradient_directions is None:
        if n is None:
            n = max([1] + [np.size(a) for a in arrays if a is not None])
        dirs = np.tile(np.asarray(default_direction, np.float64), (n, 1))
    else:
        dirs = np.asarray(gradient_directions, dtype=np.float64)
        if dirs.ndim == 1:
            dirs = dirs[None]
    n_m = dirs.shape[0]
    out = [None if a is None else np.broadcast_to(np.asarray(a, np.float64), (n_m,)).copy() for a in arrays]
    return dirs, n_m, out


def _need_amplitude(family, bvalues, gradient_strengths):
    if bvalues is None and gradient_strengths is None:
        raise ValueError(f"{family}: give bvalues= (the b to realise) or gradient_strengths= (the amplitude to play)")


def _whole(x, what):
    """``x`` as the integer it must be, or a refusal naming the nearest valid values."""
    n = np.rint(x)
    bad = np.abs(x - n) > _INT_TOL * np.maximum(1.0, np.abs(x))
    if np.any(bad):
        raise ValueError(f"{what} must be whole, got {np.asarray(x)[bad].tolist()}: choose the frequency or the "
                         f"duration so the block holds a whole number")
    return n.astype(int)


# ── spin echoes ──────────────────────────────────────────────────────────────────────────────────────────────────

# ── the one spin-echo pair plan ──────────────────────────────────────────────────────────────────────────────────

def _play_pairs(family, dirs, n_pairs, *, gap, span, sample, encoding, mixing=None, bvalues=None, gradient_strengths=None,
                TE=None, n_t=1000, slew_rate, timing, build_spec, grid_dt=None, pad=0.0, unrepresentable=None,
                state_pairs=False, state_q=False, state_pair=False, cuttable=True):
    """The one call that plays pairs of lobes around a spin echo's 180: a :class:`~.assemble.SpinEchoPairs` through
    :func:`~.assemble.assemble`. EVERY spin-echo builder (``pgse``, ``ogse``, ``dde``, ``tde``, ``mde``) comes here; what
    differs between them is the LOBE -- ``span(s, g)``, its ``sample(s, g, dt)`` and the ``gap(s, g)`` between a pair's two
    lobes -- which is the caller's, while the placement, the gaps' checks, the 180's window, the budget and TE are the plan's.

    ``dirs`` has one row per pair of every measurement (sub-row ``s = m * n_pairs + k``; for one pair, one per measurement),
    ``mixing(m, j)`` is the time after pair ``j`` of measurement ``m``. Several pairs state the b-tensor of their sum.
    """
    one = n_pairs == 1
    return assemble(
        SpinEchoPairs(n_pairs, gap=gap, mixing=mixing, timing=timing, pad=pad),
        gradient_directions=dirs, bvalues=bvalues, gradient_strengths=gradient_strengths, TE=TE, n_t=n_t,
        slew_rate=slew_rate, timing=timing, family=family, state_q=state_q, state_pair=state_pair, cuttable=cuttable,
        span=span, sample=sample, encoding=encoding, build_spec=build_spec, grid_dt=grid_dt, signed=not one,
        unrepresentable=unrepresentable, state_pairs=state_pairs,
        rows=None if one else np.repeat(np.arange(len(dirs) // n_pairs), n_pairs))


def _spin_echo_pairs(family, dirs, delta, Delta, mixing=None, *, bvalues, gradient_strengths, TE, n_t, slew_rate, timing,
                     build_spec, grid_dt=None, pad=0.0, unrepresentable=None, state_pairs=False):
    """Pairs of trapezoid lobes: ``pgse`` plays one, ``dde`` two, ``tde`` three, ``mde`` any number, all through
    :func:`_play_pairs`.

    ``dirs`` is ``(n_m, N, 3)`` (one direction per measurement and pair; ``(n_m, 3)`` for one pair), ``delta`` and ``Delta`` ``(n_m, N)`` seconds
    (the lobe's half-amplitude width and the onset-to-onset separation), ``mixing`` ``(n_m, N - 1)`` seconds, and
    ``bvalues`` / ``gradient_strengths`` the amplitude per pair (``(n_m, N)``; for ``N == 1`` anything
    :func:`~.assemble.assemble` broadcasts per row). Ramps (``slew_rate``), the timing budget, the TE search and the
    sample grid (``n_t``, or the fixed step ``grid_dt``) are implemented once, in the assembler. One pair states its
    own timings and amplitude (``Encoding.delta`` ...); several state the b-tensor of the sum.
    """
    n_m, n_pairs = delta.shape
    if mixing is None:
        mixing = np.zeros((n_m, n_pairs - 1))          # one pair has none
    flat = lambda a: np.asarray(a, np.float64).reshape(-1)
    delta_, Delta_ = flat(delta), flat(Delta)
    dirs_ = dirs if dirs.ndim == 2 else dirs.reshape(n_m * n_pairs, 3)   # one pair: the caller's own array
    one = n_pairs == 1
    if not one:
        bvalues = None if bvalues is None else flat(bvalues)
        gradient_strengths = None if gradient_strengths is None else flat(gradient_strengths)
    eps = lambda s, g: ramp_of(abs(g), slew_rate)
    return _play_pairs(
        family, dirs_, n_pairs, gap=lambda s, g: Delta_[s] - delta_[s] - eps(s, g), mixing=lambda m, j: mixing[m, j],
        span=lambda s, g: delta_[s] + eps(s, g), sample=lambda s, g, dt: trapezoid(delta_[s], eps(s, g), dt),
        encoding=lambda g, te, te_min: dict(delta=delta_, Delta=Delta_,
                                            ramp_time=np.array([eps(s, g[s]) for s in range(n_m * n_pairs)])),
        bvalues=bvalues, gradient_strengths=gradient_strengths, TE=TE, n_t=n_t, slew_rate=slew_rate, timing=timing,
        build_spec=build_spec, grid_dt=grid_dt, pad=pad, unrepresentable=unrepresentable, state_pairs=state_pairs,
        state_q=one, state_pair=one)


def pgse(gradient_directions, delta, Delta, *, bvalues=None, gradient_strengths=None, TE=None, n_t=1000,
         slew_rate=DEFAULT_SLEW_RATE, timing=None):
    """PGSE: two same-sign lobes with half-amplitude onsets ``Delta`` apart, the 180 midway between them.

    ``delta`` is the lobe's half-amplitude width, its ramps ``g / slew_rate`` on top (vertical at ``np.inf``, the
    square limit -- same structure). Every row's pair is centred on the one 180 at ``TE/2``, so a row with a
    shorter ``Delta`` sits inside the same echo with the pulse in its own gap; ``TE`` longer than the smallest
    that fits adds dead time symmetrically. With a ``timing`` budget the pulses are finite, the lobes keep out
    of the lead-in, the refocusing window and the readout tail, and a gap narrower than the 180 is refused.
    """
    _need_amplitude("pgse", bvalues, gradient_strengths)
    dirs, n_m, (delta_, Delta_) = _rows(gradient_directions, delta, Delta)
    return _spin_echo_pairs(
        "pgse", dirs, delta_[:, None], Delta_[:, None], bvalues=bvalues,
        gradient_strengths=gradient_strengths, TE=TE, n_t=n_t, slew_rate=slew_rate, timing=timing,
        build_spec=('pgse', dict(gradient_directions=gradient_directions, delta=delta, Delta=Delta, bvalues=bvalues,
                                 gradient_strengths=gradient_strengths, TE=TE, n_t=n_t, slew_rate=slew_rate,
                                 timing=timing)))


def ogse(gradient_directions, oscillation_frequency, gradient_duration, *, shape="trapezoid", Delta=None, bvalues=None,
         gradient_strengths=None, TE=None, n_t=1000, slew_rate=DEFAULT_SLEW_RATE, timing=None):
    """OGSE: an oscillating block of ``gradient_duration`` on each side of the 180, the same block twice (the 180
    folds the second one, so ``G_eff`` continues the oscillation and ``q(TE) = 0`` exactly).

    ``shape='trapezoid'`` is the train of alternating trapezoid lobes of Drobnjak et al. (2016) -- a lobe per
    half period, ``2 f sigma`` of them (whole; one lobe is a PGSE lobe), ramps ``g / slew_rate`` at every edge;
    ``shape='cosine'`` is the frequency-selective ``cos(2 pi f t)`` over ``f sigma`` whole periods (DC-free q),
    its own slope ``2 pi f g`` kept under the slew limit and its edges ramped into; ``shape='sine'`` is the
    sine-modulated block of Does, Parsons & Gore (2003, MRM 49:206): ``sin(2 pi f t)`` over ``f sigma`` whole
    periods (its q, ``gamma g (1 - cos 2 pi f t) / (2 pi f)``, returns to zero at the block's end on a grid
    where the block is a whole number of steps, and is refused by name on any other), starting and ending at zero so it needs no edge ramp -- its own slope ``2 pi f g`` is
    kept under the slew limit and a quarter period ``1 / (4 f)`` is declared as its rise time. The two blocks start ``Delta``
    apart (Drobnjak's block separation; the gap between them, ``Delta - gradient_duration``, must hold the
    refocusing window) or, with no ``Delta``, sit against the refocusing window (the budget's, or none); ``TE``
    beyond the minimum adds dead time symmetrically.
    """
    _need_amplitude("ogse", bvalues, gradient_strengths)
    if shape not in ("trapezoid", "cosine", "sine"):
        raise ValueError(f"ogse shape must be 'trapezoid', 'cosine' or 'sine', got {shape!r}")
    dirs, n_m, (f_, sigma_) = _rows(gradient_directions, oscillation_frequency, gradient_duration)
    # a row's block is shaped by its frequency and duration; a row without one (a b = 0 measurement given no
    # frequency) plays nothing, a b = 0 row WITH one plays its block at zero amplitude (it is that shell's b = 0)
    amp = np.broadcast_to(np.asarray(bvalues if bvalues is not None else gradient_strengths, np.float64), (n_m,))
    shaped = (f_ > 0) & (sigma_ > 0)
    if np.any((amp > 0) & ~shaped):
        raise ValueError("ogse needs a positive oscillation_frequency and gradient_duration on every weighted row")
    eps = lambda m, g: ramp_of(g, slew_rate)
    if shape == "trapezoid":
        n_lobes = np.ones(n_m, dtype=int)
        n_lobes[shaped] = _whole(2.0 * f_[shaped] * sigma_[shaped],
                                 "the number of lobes 2 f sigma of a trapezoidal OGSE block")
        lobe = np.where(shaped, sigma_ / np.maximum(n_lobes, 1), 0.0)

        def sample(m, g, dt):
            return trapezoid_train(n_lobes[m], lobe[m], eps(m, g), dt) if shaped[m] else np.zeros(1)
    else:
        n_cyc = np.ones(n_m, dtype=int)
        n_cyc[shaped] = _whole(f_[shaped] * sigma_[shaped],
                               f"the number of periods f sigma of a {shape} OGSE block")

        def sample(m, g, dt):
            if not shaped[m]:
                return np.zeros(1)
            slew = float(slew_rate)
            if np.isfinite(slew) and 2.0 * np.pi * f_[m] * g > slew * (1.0 + 1e-9):
                raise ValueError(f"a {shape} at {f_[m]:.1f} Hz and {g:.4f} T/m slews at {2*np.pi*f_[m]*g:.1f} T/m/s, "
                                 f"above the {slew:.1f} T/m/s limit: lower the amplitude or use shape='trapezoid'")
            if shape == "cosine":
                return cosine(n_cyc[m], f_[m], eps(m, g), dt)
            try:
                return sine(n_cyc[m], f_[m], dt)
            except _SineGrid as e:
                e.block_spans = np.where(shaped, n_cyc / np.where(shaped, f_, 1.0), 0.0)   # every row's sine block
                raise
    if Delta is None:
        gap_ = np.full(n_m, refocus_window(timing))
    else:
        gap_ = np.broadcast_to(np.asarray(Delta, np.float64), (n_m,)) - sigma_

    def _rise_time(g):
        if shape != "sine":
            return np.array([eps(m, g[m]) for m in range(n_m)])
        rise = np.zeros(n_m)             # lab: fallback-ok a row that plays nothing (no frequency) has no rise time
        rise[shaped] = 0.25 / f_[shaped]  # the sine's own rise: a zero crossing to the peak, a quarter period
        return rise

    return _play_pairs(
        'ogse', dirs, 1, gap=lambda m, g: gap_[m], span=lambda m, g: sigma_[m] if shaped[m] else 0.0, sample=sample,
        encoding=lambda g, te, te_min: dict(oscillation_frequency=f_, gradient_duration=sigma_,
                                            n_oscillation_cycles=np.where(shaped, f_ * sigma_, 0.0),
                                            Delta=sigma_ + gap_,  # always declared: a b = 0 row then states its siblings' built Delta
                                            gradient_rise_time=_rise_time(g)),
        bvalues=bvalues, gradient_strengths=gradient_strengths, TE=TE, n_t=n_t, slew_rate=slew_rate, timing=timing,
        state_q=True, cuttable=shape != "sine",
        build_spec=('ogse', dict(gradient_directions=gradient_directions, oscillation_frequency=oscillation_frequency,
                                 gradient_duration=gradient_duration, shape=shape, Delta=Delta, bvalues=bvalues,
                                 gradient_strengths=gradient_strengths, TE=TE, n_t=n_t, slew_rate=slew_rate,
                                 timing=timing)))


# ── the stimulated echo ──────────────────────────────────────────────────────────────────────────────────────────

def pgste(gradient_directions, delta, TM, *, bvalues=None, gradient_strengths=None, TE=None, n_t=1000,
          slew_rate=DEFAULT_SLEW_RATE, timing=None, ste_flip_angles=(90.0, 90.0, 90.0)):
    """PGSTE (stimulated echo): a dephasing lobe, longitudinal storage over ``TM``, the same lobe rephasing.

    Three pulses and no 180 -- an excitation, a store that tips the encoded magnetisation onto z (only the
    stored half returns: the idealised 0.5 the engine applies), and a recall ``TM`` later.
    ``TM`` is the longitudinal storage time. The lobes are the same sign; the recall's sign flip folds the
    second into ``G_eff``. The time transverse before the store equals the time after the recall (so the static
    field refocuses at the echo, ``TE = 2 t_store + TM``); rows with shorter ramps end their lobe at the same
    store. ``ste_flip_angles`` are the three flips (deg): the label says the role, whatever the flip.
    """
    _need_amplitude("pgste", bvalues, gradient_strengths)
    dirs, n_m, (delta_,) = _rows(gradient_directions, delta)
    TM = float(TM)
    eps = lambda m, g: ramp_of(g, slew_rate)
    return assemble(
        StimulatedEcho(TM, flips=ste_flip_angles, timing=timing),
        gradient_directions=dirs, bvalues=bvalues, gradient_strengths=gradient_strengths, TE=TE, n_t=n_t,
        slew_rate=slew_rate, timing=timing, family='pgste', state_q=True, state_pair=True,
        span=lambda m, g: delta_[m] + eps(m, g),
        sample=lambda m, g, dt: trapezoid(delta_[m], eps(m, g), dt),
        encoding=lambda g, te, te_min: dict(delta=delta_, Delta=delta_ + TM, tau_perp_SE=np.full(n_m, te - TM),
                                            ramp_time=np.array([eps(m, g[m]) for m in range(n_m)]),
                                            ste_flip_angles=tuple(float(a) for a in ste_flip_angles)),
        build_spec=('pgste', dict(gradient_directions=gradient_directions, delta=delta, TM=TM, bvalues=bvalues,
                                  gradient_strengths=gradient_strengths, TE=TE, n_t=n_t, slew_rate=slew_rate,
                                  timing=timing, ste_flip_angles=ste_flip_angles)))


# ── filter-exchange imaging ──────────────────────────────────────────────────────────────────────────────────────

def _samples(x, dt, what, *, rtol=1e-6):
    """``x`` seconds as the whole number of samples of ``dt`` it must be, or a refusal naming the nearest."""
    n = float(x) / float(dt)
    if abs(n - round(n)) > max(1e-6, rtol * abs(n)):
        raise ValueError(f"{what} = {float(x)*1e3:.6g} ms is {n:.4f} samples of {float(dt)*1e6:.4g} us: it must be a whole "
                         f"number of them ({int(np.floor(n))} or {int(np.ceil(n))} samples)")
    return int(round(n))


def fexi(gradient_directions, delta, Delta, t_m, *, b_f, bvalues, dt, slew_rate=DEFAULT_SLEW_RATE, timing=None,
         crusher_duration=1e-3, crusher_cycles=16.0, ste_flip_angles=(90.0, 90.0, 90.0)):
    """FEXI (filter-exchange imaging, Lasic et al. 2011): a diffusion filter, the magnetisation stored over the mixing
    time ``t_m``, a detection block; three pulses and no 180.

        90 -[+g_f ... -g_f]- crusher - 90 store - t_m - 90 recall - crusher -[+g_d ... -g_d]- echo
            '--- filter ---'                                                 '- detection -'

    Each block is a BIPOLAR pair (``+g`` then ``-g``, lobes of ``delta`` whose leading edges are ``Delta`` apart), so it
    refocuses on its own (``q = 0`` at the store and at the echo) and the mixing time carries no encoding: what the
    stored magnetisation does over ``t_m`` is exchange and longitudinal relaxation alone. A gap ``Delta - delta``
    between the lobes gives the block a diffusion time; a contiguous pair has too short a one to separate a restricted
    pool. The filter and the detection share ``delta`` and ``Delta``, so the time transverse before the store equals
    the time transverse after the recall and a static field refocuses at the echo (``TE = 2 tau + t_m``).

    The CRUSHERS select the stimulated echo, declared on ``crusher`` as voxel-scale windings (which a micron cell cannot
    carry geometrically): ``crusher_cycles`` whole turns over ``crusher_duration`` just before the store and the same
    just after the recall, and a spoiler of three times as many over the mixing time. The pair keeps the pathway whose
    phase the recall conjugates -- the effective gradient flips sign at the recall
    (:meth:`~dmipy_replay.acquisition.rf.RFSchedule.sign`) and is zero while stored -- at the amplitude
    :func:`dmipy_analytic.epg.ste_amplitude` of the three flips (1/2 at 90 degrees), and winds away the pathway that adds
    the two blocks' phases and the magnetisation that relaxes back along B0 during ``t_m``. The spoiler winds away what
    the store leaves transverse, which the recall would otherwise turn back with the pair (the store and the recall
    acting on it as one refocusing pulse). A pathway's winding is ``a n + b m + n`` turns (``a``, ``b`` in -1, 0, 1 the
    pre-store and mixing-time orders, ``n`` the crushers', ``m`` the spoiler's); with ``m = 3 n`` it vanishes for the
    stimulated echo alone (``a = -1``, ``b = 0``), where ``m = n`` would also keep what recovers along B0 before the store.

    ``b_f`` is the filter's b-value and ``bvalues`` the detection's (s/m^2), per row (broadcast against the directions);
    a row with ``b_f = 0`` plays no filter (the equilibrium reference at the same timing). The amplitudes are found so
    that each block realises its b, to the float32 rounding of the stored gradient (:func:`fexi_bvalues` reads them
    back); a block's ramps are
    ``g / slew_rate`` of the larger of the row's two amplitudes (vertical at ``np.inf``). ``Encoding.bvalues`` is the
    whole effective gradient's b, the filter's and the detection's added. The grid is ``dt``: ``t_m`` and
    ``crusher_duration`` are whole numbers of it. With a ``timing`` budget the three pulses last ``t_excite`` each and
    the blocks keep out of the lead-in and the readout tail. ``ste_flip_angles`` are the three flips; each pulse plays
    the role its label says whatever its flip.
    """
    dt = float(dt)
    if dt <= 0.0:
        raise ValueError(f"dt is the sampling interval, a positive time; got {dt}")
    if float(crusher_duration) <= 0.0:
        raise ValueError("a filter-exchange sequence selects its stimulated echo with crushers: crusher_duration > 0")
    n_cyc = float(crusher_cycles)
    if abs(n_cyc - round(n_cyc)) > 1e-9 or n_cyc < 1:
        raise ValueError(f"crusher_cycles is a whole number of turns (a fraction leaves a crushed pathway partly in phase "
                         f"with itself); got {crusher_cycles}")
    b_f_ = np.atleast_1d(np.asarray(b_f, np.float64))
    b_d_ = np.atleast_1d(np.asarray(bvalues, np.float64))
    n = max(b_f_.size, b_d_.size, 1 if gradient_directions is None else np.atleast_2d(gradient_directions).shape[0])
    if gradient_directions is not None and np.atleast_2d(gradient_directions).shape[0] == 1:
        gradient_directions = np.tile(np.atleast_2d(np.asarray(gradient_directions, np.float64)), (n, 1))
    dirs, n_m, (b_f_, b_d_, delta_, Delta_) = _rows(gradient_directions, b_f_ if b_f_.size > 1 else b_f_[0],
                                                     b_d_ if b_d_.size > 1 else b_d_[0], delta, Delta, n=n)
    dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    if np.any(b_f_ < 0) or np.any(b_d_ < 0):
        raise ValueError("b_f and bvalues must be non-negative")
    n_m_mix = _samples(t_m, dt, "t_m")
    n_c = _samples(crusher_duration, dt, "crusher_duration")
    if n_m_mix < 1:
        raise ValueError("t_m must hold at least one sample: the store and the recall are distinct pulses")

    # the amplitudes: each block realises its own b; a row's two blocks share the ramp of the larger amplitude
    def unit_block(m, eps):
        return bipolar(delta_[m], Delta_[m], eps, dt)

    def b_unit(blk):
        return float(b_from_gradient(blk[None, :, None] * np.array([1.0, 0.0, 0.0]), dt)[0])

    a_f, a_d, eps_ = np.zeros(n_m), np.zeros(n_m), np.zeros(n_m)
    for m in range(n_m):
        eps = 0.0
        for _ in range(_B_ITER):
            bu = b_unit(unit_block(m, eps))
            af, ad = np.sqrt(b_f_[m] / bu), np.sqrt(b_d_[m] / bu)
            eps_new = ramp_of(max(af, ad), slew_rate)
            done = abs(eps_new - eps) <= _B_RTOL * max(eps_new, dt)
            eps = eps_new
            if done:
                break
        bu = b_unit(unit_block(m, eps))
        a_f[m], a_d[m], eps_[m] = np.sqrt(b_f_[m] / bu), np.sqrt(b_d_[m] / bu), eps
    blocks = [unit_block(m, eps_[m]) for m in range(n_m)]
    n_span = max(len(blk) for blk in blocks)

    # the schedule: tau transverse on either side, the store and the recall t_m apart
    w = 0.0 if timing is None else float(timing.t_excite)
    tail = 0.0 if timing is None else float(timing.t_readout_pre_echo)
    n_w = int(np.ceil(w / 2.0 / dt - 1e-9))                  # half a pulse, in whole samples
    side = (n_span + n_c + n_w) * dt
    tau = int(np.ceil(max(w + side, side + tail) / dt - 1e-9)) * dt
    t_store = tau
    t_recall = t_store + n_m_mix * dt
    TE = t_recall + tau
    n_t = int(round(TE / dt)) + 1
    a1, a2, a3 = (float(a) for a in ste_flip_angles)
    schedule = RFSchedule([RFEvent(0.0, a1, 'Mz→Mxy', duration_s=w), RFEvent(t_store, a2, 'store', duration_s=w),
                           RFEvent(t_recall, a3, 'recall', duration_s=w)])
    f_end = t_store - (n_w + n_c) * dt                       # the filter ends where its crusher begins
    d_start = t_recall + (n_w + n_c) * dt                     # the detection starts where its crusher ends
    i_f_end, i_d0 = _steps_before(f_end, dt), _first_step_at(d_start, dt)
    G = np.zeros((n_m, n_t, 3))
    for m, blk in enumerate(blocks):
        G[m, i_f_end - len(blk):i_f_end] += a_f[m] * blk[:, None] * dirs[m]
        G[m, i_d0:i_d0 + len(blk)] += a_d[m] * blk[:, None] * dirs[m]
    crusher = {'windows_s': [(f_end, t_store - w / 2.0), (t_store + w / 2.0, t_recall - w / 2.0),
                             (t_recall + w / 2.0, d_start)],
               'n_cycles': [float(n_cyc), 3.0 * n_cyc, float(n_cyc)]}
    seq = ScannerSequence(G=G, dt=dt, rf=schedule, timing=None if timing is None else timing.relative(), crusher=crusher, family='fexi')
    # the declared b IS each block's b of the effective gradient the walk integrates
    bf_num, bd_num = fexi_bvalues(seq)
    sf = np.where((b_f_ > 0) & (bf_num > 0), np.sqrt(b_f_ / np.where(bf_num > 0, bf_num, 1.0)), 1.0)
    sd = np.where((b_d_ > 0) & (bd_num > 0), np.sqrt(b_d_ / np.where(bd_num > 0, bd_num, 1.0)), 1.0)
    i_mid = int(round(t_store / dt))
    G[:, :i_mid] *= sf[:, None, None]
    G[:, i_mid:] *= sd[:, None, None]
    TE_min = TE
    slew, square = resolve_slew(slew_rate)
    played = np.asarray(seq.with_gradient(G).G_eff, np.float64)
    width, separation = pair_timings(played, dirs, dt, square=True if square else None)
    fields = dict(delta=delta_, Delta=Delta_)
    record = _state_timings(fields, delta=width, Delta=separation)
    enc = Encoding(bvalues=b_from_gradient(played, dt),
                   gradient_directions=dirs, TE=np.full(n_m, TE),
                   delta_built=fields["delta"], Delta_built=fields["Delta"],
                   tau_perp_SE=np.full(n_m, TE - n_m_mix * dt), ramp_time=eps_, minimum_te=TE_min, te_auto=True,
                   ste_flip_angles=(a1, a2, a3), **fields)
    seq = ScannerSequence(
        G=G, dt=dt, rf=schedule, timing=None if timing is None else timing.relative(), crusher=crusher, family='fexi', encoding=enc,
        notes="bipolar filter - crusher - store - t_m (exchange) - recall - crusher - bipolar detection",
        build_record=record,
        build_spec=('fexi', dict(gradient_directions=gradient_directions, delta=delta, Delta=Delta, t_m=t_m, b_f=b_f,
                                 bvalues=bvalues, dt=dt, slew_rate=slew_rate, timing=timing,
                                 crusher_duration=crusher_duration, crusher_cycles=crusher_cycles,
                                 ste_flip_angles=ste_flip_angles)))
    if timing is not None:
        seq = timing.place(seq, whole_steps=True)
    if not square:
        seq.check_slew(slew)
    return seq.validate()


def fexi_protocol(gradient_directions, delta, Delta, t_m, *, b_f, bvalues, dt, **kwargs):
    """The standard FEXI protocol: the filter off and on, at every mixing time, at every detection b-value, along every
    direction -- one :func:`fexi` sequence per mixing time (one echo time each), its rows the filter (off, then on at
    ``b_f``) by the detection b-values by the directions, in that order. ``t_m`` lists the mixing times; ``kwargs`` are
    :func:`fexi`'s other keywords. Each row's filter and detection b-values, and the mixing time, are read back from the
    sequences (:func:`fexi_bvalues`, ``ScannerSequence.TM``)."""
    if float(b_f) <= 0.0:
        raise ValueError("b_f is the filter's b-value when it is on: positive (the protocol adds the filter-off rows)")
    dirs = np.atleast_2d(np.asarray(gradient_directions, np.float64))
    b_d = np.atleast_1d(np.asarray(bvalues, np.float64))
    filt, bd, dd = (a.reshape(-1) for a in np.meshgrid([0.0, float(b_f)], b_d, np.arange(len(dirs)), indexing="ij"))
    seqs = [fexi(dirs[dd.astype(int)], delta, Delta, tm, b_f=filt, bvalues=bd, dt=dt, **kwargs)
            for tm in np.atleast_1d(np.asarray(t_m, np.float64))]
    return Protocol(seqs)


def fexi_bvalues(seq):
    """``(b_f, b_d)``, ``(n_meas,)`` each in s/m^2: the b-values of a filter-exchange sequence's filter (the effective
    gradient before the store) and its detection (after the recall), each the package's b integral
    (:func:`~dmipy_replay.acquisition.waveforms.b_from_gradient`) of that block alone.

    Each is a b-value only because each block refocuses on its own: a sequence without a store and a recall, or
    whose gradient leaves a net moment at the store (a PGSTE, whose two lobes encode across the mixing time as one), is
    refused."""
    if not isinstance(seq, ScannerSequence):
        raise TypeError(f"fexi_bvalues reads a ScannerSequence; got {type(seq).__name__}")
    roles = {role_of(e): e for e in seq.rf if role_of(e) in ("store", "recall")}
    if set(roles) != {"store", "recall"}:
        raise ValueError("a filter-exchange sequence stores and recalls its magnetisation; this schedule has no "
                         "store / recall pair")
    i_store = int(round(roles["store"].t_s / seq.dt))
    i_recall = int(round(roles["recall"].t_s / seq.dt))
    G = np.asarray(seq.G_eff, np.float64)
    pre = np.zeros_like(G)
    pre[:, :i_store] = G[:, :i_store]
    post = np.zeros_like(G)
    post[:, i_recall:] = G[:, i_recall:]
    q_store = np.abs(np.sum(pre, axis=1) * seq.dt).max(axis=1)
    q_max = np.abs(np.cumsum(pre, axis=1) * seq.dt).max(axis=(1, 2))
    if np.any(q_store > REFOCUS_ATOL * np.maximum(q_max, 1e-300)):
        raise ValueError("the gradient before the store leaves a net moment at the store: the encoding runs across the "
                         "mixing time (a PGSTE) and has no separate filter b-value")
    return b_from_gradient(pre, seq.dt), b_from_gradient(post, seq.dt)


# ── gradient echoes ──────────────────────────────────────────────────────────────────────────────────────────────

def gre(TE, *, gradient_directions=None, bvalues=None, gradient_strengths=None, delta=None, Delta=None, n_t=1000,
        slew_rate=DEFAULT_SLEW_RATE, timing=None):
    """Gradient echo (no 180): a self-refocusing bipolar pair per measurement, or a pure FID.

    With ``bvalues`` / ``gradient_strengths`` the pair (``delta``, ``Delta``) starts once the excitation lets
    it and the rest of ``TE`` is free precession; with neither the gradient is zero. Physical and effective
    gradients coincide (nothing folds), so a static field is not refocused -- the readout is complex.
    """
    TE = float(TE)
    dirs, n_m, (delta_, Delta_) = _rows(gradient_directions, delta, Delta)
    weighted = bvalues is not None or gradient_strengths is not None
    if weighted and (delta is None or Delta is None):
        raise ValueError("gre: delta and Delta are required for a diffusion-weighted gradient echo")
    eps = lambda m, g: ramp_of(g, slew_rate)
    if weighted:
        span = lambda m, g: Delta_[m] + delta_[m] + eps(m, g)
        sample = lambda m, g, dt: bipolar(delta_[m], Delta_[m], eps(m, g), dt)
        enc = lambda g, te, te_min: dict(delta=delta_, Delta=Delta_, refocused=False,
                                         ramp_time=np.array([eps(m, g[m]) for m in range(n_m)]))
    else:
        gradient_strengths = np.zeros(n_m)
        span = lambda m, g: 0.0
        sample = lambda m, g, dt: np.zeros(1)
        enc = lambda g, te, te_min: dict(refocused=False)
    return assemble(
        GradientEcho(timing=timing), gradient_directions=dirs, bvalues=bvalues, gradient_strengths=gradient_strengths,
        TE=TE, n_t=n_t, slew_rate=slew_rate, timing=timing, family='gre', state_q=weighted, state_pair=weighted,
        span=span, sample=sample, encoding=enc,
        build_spec=('gre', dict(TE=TE, gradient_directions=gradient_directions, bvalues=bvalues,
                                gradient_strengths=gradient_strengths,
                                delta=delta, Delta=Delta, n_t=n_t, slew_rate=slew_rate, timing=timing)))


def mgre(echo_times, *, gradient_directions=None, bvalues=None, gradient_strengths=None, delta=None, Delta=None,
         n_t=1000, slew_rate=DEFAULT_SLEW_RATE, timing=None):
    """Multi-echo gradient echo: one excitation, no refocusing pulse, a readout at each of ``echo_times`` (s,
    increasing) -- :func:`gre` at the longest echo, read at every echo.

    The grid runs from t = 0 to the last echo on ``n_t`` samples and every echo must fall on a sample of it (an echo
    between samples is refused, not rounded: choose ``n_t`` so each echo time is a whole number of steps). A
    diffusion-weighted pair (``bvalues`` / ``gradient_strengths`` with ``delta`` and ``Delta``) must end by the first
    echo, so every echo reads the same encoding; with neither the gradient is zero (a multi-echo FID). One echo is
    :func:`gre` at that TE, read where it reads.
    """
    te = np.asarray(echo_times, dtype=np.float64).reshape(-1)
    if te.size < 1 or not np.all(np.isfinite(te)) or te[0] <= 0 or np.any(np.diff(te) <= 0):
        raise ValueError(f"mgre: echo_times are one or more increasing positive times (s); got {echo_times!r}")
    seq = gre(float(te[-1]), gradient_directions=gradient_directions, bvalues=bvalues,
              gradient_strengths=gradient_strengths, delta=delta, Delta=Delta, n_t=n_t, slew_rate=slew_rate,
              timing=None if timing is None else timing.relative())
    steps = te / seq.dt
    idx = np.rint(steps).astype(int)
    off = np.abs(steps - idx) > _INT_TOL
    if np.any(off):
        late = [round(float(t) * 1e3, 6) for t in te[off]]
        raise ValueError(f"mgre: the echoes at {late} ms fall between samples of the "
                         f"grid (dt = {seq.dt * 1e6:.4f} us, {int(n_t)} samples to {te[-1] * 1e3:.4f} ms); choose n_t "
                         f"so every echo is a whole number of steps")
    if np.any(seq.G[:, idx[0]:, :] != 0):
        raise ValueError(f"mgre: the encoding runs past the first echo at {te[0] * 1e3:.4f} ms; every echo must read "
                         "the same encoding")
    seq = replace(seq, readout=tuple(int(i) for i in idx), family='mgre',
                   build_spec=('mgre', dict(echo_times=tuple(float(t) for t in te),
                                            gradient_directions=gradient_directions, bvalues=bvalues,
                                            gradient_strengths=gradient_strengths, delta=delta, Delta=Delta, n_t=n_t,
                                            slew_rate=slew_rate, timing=timing)))
    return seq if timing is None else timing.place(seq, whole_steps=True).validate()


# ── T1 recovery ────────────────────────────────────────────────────────────────────────────────────────────────

def inversion_recovery(TI, *, TE, dt, pulse=None):
    """Prepare an inversion, wait ``TI``, then play a single unweighted :func:`gre` readout.

    All times are in seconds. The preparation starts at zero and ``TI`` runs from its end to the
    GRE excitation. ``TE`` runs from excitation to readout. Both intervals and the preparation
    duration must be whole steps of ``dt``.

    With no ``pulse`` the preparation is an ideal instantaneous 180°, giving
    ``Mz / M0 = 1 - 2 exp(-TI / T1)`` at excitation from equilibrium. Pass a :class:`B1Pulse`,
    such as :meth:`B1Pulse.adiabatic_hs`, to play a sampled inversion envelope instead.
    ``replay_bloch`` serves the recovery interval: its longitudinal part recovers toward equilibrium over it.
    """
    return _recovery_readout("inversion", "TI", TI, 180.0, TE=TE, dt=dt, pulse=pulse)


def saturation_recovery(TS, *, TE, dt, crusher_duration, crusher_cycles, pulse=None):
    """Prepare a spoiled saturation, wait until ``TS``, then play a single unweighted :func:`gre` readout.

    All times are in seconds. ``TS`` runs from the end of the saturation RF to GRE excitation and
    includes the crusher, which starts immediately after the RF. ``TE`` runs from excitation to
    readout. All intervals and the RF duration must be whole steps of ``dt``.

    With no ``pulse`` the RF is an ideal instantaneous 90°. Pass a :class:`B1Pulse`, such as
    :meth:`B1Pulse.hard` with a 90° flip, to play a sampled saturation envelope instead.
    ``crusher_cycles`` declares the voxel-scale phase winding over ``crusher_duration``.
    For ideal spoiled saturation, ``Mz / M0 = 1 - exp(-TS / T1)`` at excitation from equilibrium.
    ``replay_bloch`` serves the recovery interval and the crusher, the longitudinal part recovering toward
    equilibrium over it.
    """
    return _recovery_readout("saturation", "TS", TS, 90.0, TE=TE, dt=dt, pulse=pulse,
                             crusher_parameters=(crusher_duration, crusher_cycles))


def vfa_spgr(flip_angles_deg, TR, TE, *, dt, n_dummy, crusher_duration, crusher_cycles, rf_phase_increment_deg=117.0):
    """Build a spoiled GRE train per flip angle, in the order given, as a :class:`Protocol`.

    Give a nonempty one-dimensional series of flips in (0, 180] degrees. Each train uses one
    flip throughout, with ``n_dummy`` hard excitations followed by one measured excitation.
    TR is excitation-to-excitation, and TE is excitation-to-echo. A declared crusher of
    ``crusher_cycles`` voxel-scale turns begins at TE in each dummy interval and fits before the
    next excitation. All times are in seconds and TR, TE and crusher duration are whole steps of
    dt. The sequence ends at the measured echo.

    The train is spoiled twice over, as on a scanner: by the crusher, and by RF spoiling with the
    quadratic phase schedule ``phi_n = phi_(n-1) + n * Phi``, ``phi_0 = 0`` (Zur et al., Magn Reson Med 1991;
    21:251), where ``Phi = rf_phase_increment_deg`` (117 degrees by default) and pulse ``n`` is the ``n``-th
    excitation of the train, the measured one included. The phase is each event's ``axis_deg``. The crusher
    alone leaves transverse coherence that later pulses rephase; ``rf_phase_increment_deg=0`` gives that
    gradient-spoiling-only train. The steady state approaches the closed form below, not equals it: the
    residual is the imperfectly spoiled coherence. The figures below come from the static ensemble of the emitted
    train: T1 800 ms, TE 3 ms, TR 12 ms, T2 90 ms, 500 dummies and
    2 crusher turns. There the error is under 3 % up to 20 degrees and about 12 % at 40 degrees. It grows with
    T1: at T1 = 1.6 s the 20-degree error is -4.16 %, beyond that 3 %, so the 3 % bound holds only at T1 = 800 ms.

    Choose a positive ``n_dummy`` for the expected T1 and flip angles. For complete spoiling in
    steady state, signal is proportional to ``sin(alpha) * (1 - E1) / (1 - E1*cos(alpha))``
    with ``E1 = exp(-TR/T1)``. With a finite T1, ``replay_bloch`` serves the train, its longitudinal part
    recovering toward equilibrium over every interval.
    """
    family = "vfa_spgr"
    flip_error = f"{family}: flip_angles_deg must be a nonempty series of angles in (0, 180]"
    try:
        flips = np.asarray(flip_angles_deg, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(flip_error) from None
    if flips.ndim != 1 or not flips.size or not np.all((0 < flips) & (flips <= 180)):
        raise ValueError(flip_error)
    if isinstance(n_dummy, bool) or not isinstance(n_dummy, numbers.Integral) or n_dummy < 1:
        raise ValueError(f"{family}: n_dummy must be a positive integer, got {n_dummy!r}")
    n_dummy = int(n_dummy)
    phi = _finite(rf_phase_increment_deg, "rf_phase_increment_deg", family)
    dt, TR, TE = (_finite(dt, "dt", family), _finite(TR, "TR", family), _finite(TE, "TE", family))
    if dt <= 0 or TR <= 0 or not 0 < TE < TR:
        raise ValueError(f"{family}: require dt > 0 and 0 < TE < TR, got dt={dt:g}, TE={TE:g}, TR={TR:g}")
    n_tr = _samples(TR, dt, "TR", rtol=0.0)
    n_echo = _samples(TE, dt, "TE", rtol=0.0)
    if n_echo < 1 or n_echo >= n_tr:
        raise ValueError(f"{family}: TE must be at least one dt and shorter than TR")
    _, cycles, n_crusher = _crusher_steps(
        crusher_duration, crusher_cycles, dt, n_tr - n_echo, "TR - TE", family)

    readout = gre(n_echo * dt, n_t=n_echo + 1)
    windows = tuple(((k * n_tr + n_echo) * dt, (k * n_tr + n_echo + n_crusher) * dt) for k in range(n_dummy))
    offset = n_dummy * n_tr
    # Zur quadratic phase: phi_n = phi_(n-1) + n * Phi, one value per excitation, the measured one last
    # the increment is wrapped before it is accumulated, so a huge increment cannot overflow the sum
    phases = np.mod(np.cumsum(np.arange(n_dummy + 1) * np.mod(phi, 360.0)), 360.0)
    sequences = []
    for angle in flips:
        prep = tuple(RFEvent(k * n_tr * dt, angle, _SPOILED_EXCITATION, axis_deg=float(phases[k]))
                     for k in range(n_dummy))
        crusher = {"windows_s": windows, "n_cycles": cycles}
        record = dict(TR=TR, TE=TE, n_dummy=n_dummy, flip_deg=float(angle), rf_phase_increment_deg=phi)
        sequences.append(_prepend_gre(readout, prep, offset, dt, crusher, family, build_record=record,
                                      flip_deg=float(angle), axis_deg=float(phases[-1])))
    return Protocol(sequences)


def _recovery_readout(label, delay_name, delay, flip, *, TE, dt, pulse, crusher_parameters=None):
    family = f"{label}_recovery"
    dt = _finite(dt, "dt", family)
    TE = _finite(TE, "TE", family)
    delay = _finite(delay, delay_name, family)
    if dt <= 0 or TE <= 0:
        raise ValueError(f"{family}: dt and TE must be positive, got dt={dt:g}, TE={TE:g}")
    if delay < 0:
        raise ValueError(f"{family}: {delay_name} must be nonnegative, got {delay:g}")
    n_delay = _samples(delay, dt, delay_name, rtol=0.0)
    n_echo = _samples(TE, dt, "TE", rtol=0.0)
    if n_echo < 1:
        raise ValueError(f"{family}: TE must be at least one dt")

    if pulse is None:
        prep = RFEvent(0.0, flip, label)
    else:
        if not isinstance(pulse, B1Pulse):
            raise TypeError(f"{family}: pulse must be a B1Pulse")
        if not np.isfinite(pulse.duration) or pulse.duration <= 0 or not np.isfinite(pulse.b1).all():
            raise ValueError(f"{family}: pulse must have a positive finite duration and finite samples")
        prep = RFEvent(pulse.duration / 2.0, label=label, envelope=pulse)
    prep_end = prep.window[1]
    n_prep = _samples(prep_end, dt, "pulse duration", rtol=0.0)
    if pulse is not None and n_prep < 1:
        raise ValueError(f"{family}: pulse duration must be at least one dt")

    spec = {delay_name: delay, "TE": TE, "dt": dt, "pulse": pulse}
    crusher = None
    if crusher_parameters is not None:
        duration, cycles = crusher_parameters
        duration, cycles, n_crusher = _crusher_steps(duration, cycles, dt, n_delay, delay_name, family)
        crusher = {"windows_s": [(prep_end, (n_prep + n_crusher) * dt)], "n_cycles": cycles}
        spec.update(crusher_duration=duration, crusher_cycles=cycles)

    readout = gre(n_echo * dt, n_t=n_echo + 1)
    return _prepend_gre(readout, (prep,), n_prep + n_delay, dt, crusher, family, build_spec=(family, spec))


def _crusher_steps(duration, cycles, dt, available, interval, family):
    duration = _finite(duration, "crusher_duration", family)
    cycles = _finite(cycles, "crusher_cycles", family)
    n_crusher = _samples(duration, dt, "crusher_duration", rtol=0.0)
    if not 0 < n_crusher <= available:
        raise ValueError(f"{family}: crusher_duration must be at least one dt and fit inside {interval}")
    if cycles <= 0:
        raise ValueError(f"{family}: crusher_cycles must be positive, got {cycles:g}")
    return duration, cycles, n_crusher


def _prepend_gre(readout, prep, offset, dt, crusher, family, *, build_spec=None, build_record=None, flip_deg=None, axis_deg=0.0):
    start = offset * dt
    rf = readout.rf.shifted(start)
    if flip_deg is not None:
        excitation, = rf
        rf = (replace(excitation, flip_deg=flip_deg, axis_deg=axis_deg, label=_SPOILED_READ),)
    encoding = replace(readout.encoding, TE=readout.encoding.TE + start,
                       minimum_te=readout.encoding.minimum_te + start)
    return replace(readout, dt=dt, G=np.pad(readout.G, ((0, 0), (offset, 0), (0, 0))),
                   rf=RFSchedule((*prep, *rf)),
                   readout=tuple(offset + i for i in readout.readout), encoding=encoding, crusher=crusher,
                   family=family, build_spec=build_spec,
                   build_record=readout.build_record if build_record is None else build_record).validate()


# ── balanced steady state ────────────────────────────────────────────────────────────────────────────────────────

def bssfp(TR, flip_deg, *, n_dummy, phase_increment_deg=180.0, TE=None, n_t_per_TR=40):
    """Balanced steady-state free precession: ``n_dummy + 1`` pulses of ``flip_deg`` every ``TR`` (s), the last one
    read at ``TE`` after it; the grid runs from t = 0 to that readout.

    The train is the preparation (``n_dummy`` pulses that bring the magnetisation to its steady state) and the
    pulse read. ``n_dummy`` has no default: how many are enough depends on T1 and T2, which the builder does not
    know -- the approach is on a time between T2 and T1, so a few T1 (``n_dummy`` of order ``3 T1 / TR`` and more)
    is what a full steady state takes, and the signal read earlier is a transient, not the profile.

    The gradients balance over each TR: every interval winds the coherences by no order at all (net zero
    zeroth moment per TR), so the EPG of this train has the one coherence order and its steady state is the
    Freeman-Hill closed form. No encoding gradient is played (``G`` is zero), so there is no ``bvalues`` or
    ``gradient_strengths``: this is the relaxation-and-off-resonance family. ``Encoding.refocused`` is True and the
    build record states the balance.

    ``phase_increment_deg`` is the RF phase cycling: pulse ``k`` has B1 phase ``k * phase_increment_deg`` (0 is
    constant phase, whose band, the signal null, lies on resonance; 180 -- the default -- is the usual alternating
    0, pi, which puts the peak on resonance and the band at an off-resonance of ``1 / (2 TR)``). ``TE`` is ``TR / 2`` when omitted (the stated
    default; the echo of the closed form), and any ``0 < TE <= TR`` that falls on a sample of the grid
    (``n_t_per_TR`` samples a TR) is taken. Simulate it with
    :func:`dmipy_replay.acquisition.epg.bssfp_signal`.
    """
    TR, flip_deg, inc = (_finite(TR, "TR", "bssfp"), _finite(flip_deg, "flip_deg", "bssfp"),
                         _finite(phase_increment_deg, "phase_increment_deg", "bssfp"))
    if TR <= 0:
        raise ValueError(f"bssfp: TR must be positive (s), got {TR!r}")
    if not 0 < flip_deg <= 180:
        raise ValueError(f"bssfp: flip_deg must lie in (0, 180] degrees, got {flip_deg!r}")
    if isinstance(n_dummy, bool) or not isinstance(n_dummy, numbers.Real) or not float(n_dummy).is_integer():
        raise ValueError(f"bssfp: n_dummy must be a whole number of pulses, got {n_dummy!r}")
    n_dummy = int(float(n_dummy))
    if n_dummy < 0:
        raise ValueError(f"bssfp: n_dummy must be >= 0, got {n_dummy}")
    if isinstance(n_t_per_TR, bool) or int(n_t_per_TR) != n_t_per_TR or n_t_per_TR < 4:
        raise ValueError(f"bssfp: n_t_per_TR must be a whole number of at least 4 samples per TR, got {n_t_per_TR!r}")
    n_per = int(n_t_per_TR)
    te_default = TE is None
    TE = TR / 2.0 if te_default else _finite(TE, "TE", "bssfp")
    if not 0 < TE <= TR * (1 + _INT_TOL):
        raise ValueError(f"bssfp: TE must lie in (0, TR] = (0, {TR:g}] s, got {TE!r}")
    te_steps = TE / TR * n_per
    if abs(te_steps - round(te_steps)) > _INT_TOL * max(1.0, te_steps):
        raise ValueError(f"bssfp: TE = {TE:g} s falls between samples of the grid (TR / n_t_per_TR = "
                         f"{TR / n_per:g} s): choose TE a whole number of steps, or n_t_per_TR to suit")
    te_steps = int(round(te_steps))
    n_t = n_dummy * n_per + te_steps + 1
    dt = TR / n_per
    rf = RFSchedule([RFEvent(k * TR, flip_deg, 'bssfp', axis_deg=(k * inc) % 360.0) for k in range(n_dummy + 1)])
    t_read = n_dummy * TR + TE
    enc = Encoding(bvalues=np.zeros(1), gradient_directions=np.array([[0.0, 0.0, 1.0]]), TE=np.array([t_read]),
                   refocused=True)
    record = dict(TR=TR, TE=TE, TE_is_default=te_default, flip_deg=flip_deg, phase_increment_deg=inc, n_dummy=n_dummy,
                  n_pulses=n_dummy + 1, dummy_duration_s=n_dummy * TR, balanced=True,
                  net_gradient_moment_per_TR=0.0,
                  note="steady-state readout: the signal is the steady state only for a dummy count that is a few T1 "
                       "of pulses; simulate with dmipy_replay.acquisition.epg.bssfp_signal")
    spec = dict(TR=TR, flip_deg=flip_deg, n_dummy=n_dummy, phase_increment_deg=inc, TE=TE, n_t_per_TR=n_per)
    return ScannerSequence(G=np.zeros((1, n_t, 3)), dt=dt, rf=rf, readout=(n_t - 1,), encoding=enc, family='bssfp',
                           build_spec=('bssfp', spec), build_record=record).validate()


def _finite(x, name, family):
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{family}: {name} must be a number, got {x!r}") from None
    if not np.isfinite(v):
        raise ValueError(f"{family}: {name} must be finite, got {x!r}")
    return v


def ste(gradient_duration, *, bvalues=None, gradient_strengths=None, TE=None, n_t=1000, slew_rate=DEFAULT_SLEW_RATE,
        timing=None):
    """Spherical tensor encoding (``b_delta = 0``): three sequential self-refocused pairs, one per Cartesian axis,
    back to back over ``gradient_duration`` -- a gradient-echo encoding (an excitation only, nothing folds).
    Each axis's q returns to zero inside its own pair, so B is diagonal and, by symmetry, ``(b/3) I``."""
    _need_amplitude("ste", bvalues, gradient_strengths)
    n_m = max(np.size(bvalues) if bvalues is not None else 1, np.size(gradient_strengths) if gradient_strengths is not None else 1)
    dirs, n_m, (sigma_,) = _rows(None, gradient_duration, n=n_m)
    eps = lambda m, g: ramp_of(g, slew_rate)
    return assemble(
        GradientEcho(timing=timing), gradient_directions=dirs, bvalues=bvalues, gradient_strengths=gradient_strengths,
        TE=TE, n_t=n_t, slew_rate=slew_rate, timing=timing, family='ste',
        span=lambda m, g: sigma_[m],
        sample=lambda m, g, dt: axis_pairs(np.eye(3), sigma_[m], eps(m, g), dt),
        encoding=lambda g, te, te_min: dict(gradient_duration=sigma_, refocused=False,
                                            ramp_time=np.array([eps(m, g[m]) for m in range(n_m)])),
        build_spec=('ste', dict(gradient_duration=gradient_duration, bvalues=bvalues, gradient_strengths=gradient_strengths,
                                TE=TE, n_t=n_t, slew_rate=slew_rate, timing=timing)))


def pte(plane_normal, gradient_duration, *, bvalues=None, gradient_strengths=None, TE=None, n_t=1000,
        slew_rate=DEFAULT_SLEW_RATE, timing=None):
    """Planar tensor encoding (``b_delta = -0.5``): two sequential self-refocused pairs along two orthonormal axes
    of the plane normal to ``plane_normal``, back to back over ``gradient_duration`` -- a gradient-echo encoding.
    ``encoding.gradient_directions`` is the first in-plane axis."""
    _need_amplitude("pte", bvalues, gradient_strengths)
    n = np.asarray(plane_normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = ref - np.dot(ref, n) * n
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    v /= np.linalg.norm(v)
    n_m = max(np.size(bvalues) if bvalues is not None else 1, np.size(gradient_strengths) if gradient_strengths is not None else 1)
    dirs, n_m, (sigma_,) = _rows(None, gradient_duration, default_direction=u, n=n_m)
    eps = lambda m, g: ramp_of(g, slew_rate)
    return assemble(
        GradientEcho(timing=timing), gradient_directions=dirs, bvalues=bvalues, gradient_strengths=gradient_strengths,
        TE=TE, n_t=n_t, slew_rate=slew_rate, timing=timing, family='pte',
        span=lambda m, g: sigma_[m],
        sample=lambda m, g, dt: axis_pairs(np.stack([u, v]), sigma_[m], eps(m, g), dt),
        encoding=lambda g, te, te_min: dict(gradient_duration=sigma_, refocused=False,
                                            ramp_time=np.array([eps(m, g[m]) for m in range(n_m)])),
        build_spec=('pte', dict(plane_normal=plane_normal, gradient_duration=gradient_duration, bvalues=bvalues,
                                gradient_strengths=gradient_strengths, TE=TE, n_t=n_t, slew_rate=slew_rate,
                                timing=timing)))


# ── the echo train ───────────────────────────────────────────────────────────────────────────────────────────────

def cpmg(n_echoes, TE, *, beta_deg=180.0, refocus_axis_deg=90.0, gradient_directions=None, bvalues=None,
         gradient_strengths=None, polarity="constant", n_t_per_echo=100, slew_rate=DEFAULT_SLEW_RATE, timing=None):
    """CPMG: a 90 about x and ``n_echoes`` refocusing pulses of ``beta_deg`` at ``(k + 1/2) TE``, an echo read
    at every ``k TE``; the grid runs to the last echo.

    ``refocus_axis_deg`` is what makes it Meiboom-Gill: the refocusing pulses turn about y (90, the default),
    a quarter turn from the excitation, so a flip-angle error ``beta_deg != 180`` cancels every second echo
    instead of accumulating; ``refocus_axis_deg=0`` is the Carr-Purcell train, which decays with the error. The
    transverse-only engine sees only the sign the pulses impose; ``simulate_bloch`` plays the axes.

    With neither ``bvalues`` nor ``gradient_strengths`` the train carries no gradient: a relaxation (T2)
    train, the usual CPMG. A diffusion-weighted train is opt-in: the gradient is then on wherever the pulses
    and readouts leave room, ``polarity='constant'`` at one sign throughout, ``'alternate'`` flipping every
    echo interval; either way each interval's ``G_eff`` is a bipolar pair and every echo refocuses.
    ``bvalues`` is the b of the whole train (the last echo's).
    """
    n_echoes, TE_echo = int(n_echoes), float(TE)
    if n_echoes < 1:
        raise ValueError("cpmg needs at least one echo")
    dirs, n_m, () = _rows(gradient_directions, n=max(np.size(bvalues) if bvalues is not None else 1,
                                                     np.size(gradient_strengths) if gradient_strengths is not None else 1))
    if bvalues is None and gradient_strengths is None:
        gradient_strengths = np.zeros(n_m)
    eps = lambda m, g: ramp_of(g, slew_rate)
    train = EchoTrain(n_echoes, TE_echo, polarity=polarity, beta_deg=beta_deg, refocus_axis_deg=refocus_axis_deg,
                      timing=timing)
    half = np.full(n_m, TE_echo / 2.0)
    return assemble(
        train, gradient_directions=dirs, bvalues=bvalues, gradient_strengths=gradient_strengths, TE=None,
        n_t=n_t_per_echo, slew_rate=slew_rate, timing=timing, family='cpmg', state_q=True, state_pair=True,
        span=lambda m, g: 0.0, sample=None,
        fill=lambda m, g, dt, n: trapezoid(n * dt - eps(m, g), eps(m, g), dt)[:n],
        encoding=lambda g, te, te_min: dict(delta=half, Delta=half, refocused=True, cpmg_n_echoes=n_echoes,
                                            cpmg_TE=TE_echo, cpmg_beta_deg=float(beta_deg),
                                            cpmg_refocus_axis_deg=float(refocus_axis_deg),
                                            n_t_per_echo=int(n_t_per_echo),
                                            ramp_time=np.array([eps(m, g[m]) for m in range(n_m)])),
        build_spec=('cpmg', dict(n_echoes=n_echoes, TE=TE, gradient_directions=gradient_directions, bvalues=bvalues,
                                 gradient_strengths=gradient_strengths, polarity=polarity, beta_deg=beta_deg,
                                 n_t_per_echo=n_t_per_echo, slew_rate=slew_rate, timing=timing)))


def constant_gradient(G, T, *, n_echoes=1, refocus=True, allow_unrefocused=False, gradient_directions=None,
                      n_t_per_echo=100):
    """A steady gradient ``G`` (T/m) held from the 90 at t = 0 to the echo at ``T`` (s): the classic steady-gradient
    spin echo (a static field gradient, or a gradient left on throughout).

    ``G`` and ``T`` have no default. With ``refocus=True`` (the default) the 180 is at ``T / 2`` and the echo at
    ``T``; free diffusion (coefficient ``D``) attenuates it by Hahn's

        E = exp(-gamma^2 G^2 D T^3 / 12)         (b = gamma^2 G^2 T^3 / 12),

    the same number as ``exp(-(2/3) gamma^2 G^2 D tau^3)`` at ``tau = T / 2``. ``n_echoes`` (default 1) is the
    Carr-Purcell / CPMG train: ``n_echoes`` 180s at ``(k + 1/2) T / n_echoes`` (about y, the Meiboom-Gill axis, as
    :func:`cpmg`) and an echo at every ``k T / n_echoes``, ``T`` the TOTAL time to the last echo. Every echo
    refocuses the moment on its own, so the intervals add their b and the train's is ``gamma^2 G^2 T^3 / (12
    n_echoes^2)``: the exponent falls as ``1 / n_echoes^2`` at a fixed total time. ``b`` is the whole train's
    (the last echo's), as in :func:`cpmg`.

    The gradient is the idealised steady one: constant at every sample from 0 to ``T`` with no ramps (no slew
    limit applies; the 180 are instants and the gradient stays on through them, which is the steady-gradient
    case, not a gated one). ``gradient_directions`` defaults to the z axis; ``G`` is a magnitude (non-negative,
    the direction carries the sign), a scalar or one per row. The grid has ``n_t_per_echo`` samples per echo
    interval (default 100, even, so each 180 falls on a sample boundary).

    ``refocus=False`` is the free-induction decay in a steady gradient: no 180, ``b = gamma^2 G^2 T^3 / 3``. Its
    moment is never rewound, so it is refused unless ``allow_unrefocused=True`` (which turns the refusal into a
    warning, as :func:`from_waveform`), and it takes ``n_echoes=1`` only.
    """
    from warnings import warn
    G_in, T_in = G, T
    try:
        T = float(T)
    except (TypeError, ValueError):
        raise ValueError(f"constant_gradient: T must be a number (s), got {T_in!r}") from None
    if not np.isfinite(T):
        raise ValueError(f"constant_gradient: T must be finite, got {T_in!r}")
    if T <= 0:
        raise ValueError(f"constant_gradient: T must be positive (s), got {T_in!r}")
    if isinstance(n_echoes, bool) or not isinstance(n_echoes, numbers.Real) or not float(n_echoes).is_integer():
        raise ValueError(f"constant_gradient: n_echoes must be a whole number of echoes, got {n_echoes!r}")
    n_echoes = int(float(n_echoes))
    if n_echoes < 1:
        raise ValueError(f"constant_gradient: n_echoes must be at least 1, got {n_echoes}")
    whole = not isinstance(n_t_per_echo, bool) and isinstance(n_t_per_echo, numbers.Real) and float(n_t_per_echo).is_integer()
    n_per = int(float(n_t_per_echo)) if whole else 0
    if n_per < 2 or n_per % 2:
        raise ValueError(f"constant_gradient: n_t_per_echo must be an even whole number of at least 2 samples per echo "
                         f"interval (the 180 falls on a sample boundary), got {n_t_per_echo!r}")
    if not refocus and n_echoes != 1:
        raise ValueError(f"constant_gradient: n_echoes={n_echoes} needs refocus=True (a train is a train of 180s)")
    if not refocus and not allow_unrefocused:
        raise ValueError("constant_gradient: refocus=False leaves the gradient unrefocused at the readout (the free-induction "
                         "decay in a steady gradient); pass allow_unrefocused=True if intended")
    try:
        g_arr = np.asarray(G, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"constant_gradient: G must be finite and non-negative (T/m), got {G_in!r}") from None
    if not np.all(np.isfinite(g_arr)) or np.any(g_arr < 0):
        raise ValueError(f"constant_gradient: G must be finite and non-negative (T/m), got {G_in!r}")
    dirs, n_m, (g,) = _rows(gradient_directions, g_arr)
    n_t, dt = n_echoes * n_per + 1, T / (n_echoes * n_per)
    Gw = np.zeros((n_m, n_t, 3))
    Gw[:, :-1, :] = g[:, None, None] * dirs[:, None, :]                  # on over every step; the readout sample acts over nothing
    interval = T / n_echoes
    events = [RFEvent(0.0, 90, 'Mz→Mxy')]
    if refocus:
        events += [RFEvent((k + 0.5) * interval, 180, 'refocus', axis_deg=90.0) for k in range(n_echoes)]
    rf = RFSchedule(events)
    sign = rf.step_sign(np.arange(n_t) * dt)[None, :, None]
    enc = Encoding(bvalues=b_from_gradient(Gw * sign, dt), gradient_directions=dirs, TE=np.full(n_m, T),
                   qvalues=_peak_q(Gw * sign, dirs, dt), gradient_strengths=g, refocused=bool(refocus))
    record = dict(G=g.tolist(), T=T, n_echoes=n_echoes, echo_interval=interval, refocus=bool(refocus),
                  b_closed_form=(GAMMA ** 2 * g ** 2 * T ** 3 / (12.0 * n_echoes ** 2 if refocus else 3.0)).tolist(),
                  note="steady gradient, no ramps, held through the 180s; b is the last echo's")
    spec = dict(G=G, T=T, n_echoes=n_echoes, refocus=refocus, allow_unrefocused=allow_unrefocused,
                gradient_directions=gradient_directions, n_t_per_echo=n_per)
    seq = ScannerSequence(G=Gw, dt=dt, rf=rf, encoding=enc, family='constant_gradient', build_spec=('constant_gradient', spec),
                          build_record=record)
    try:
        return seq.validate()
    except ValueError as e:
        if refocus:
            raise
        warn(f"constant_gradient: {e}; the gradient is not refocused (free-induction decay), as allow_unrefocused=True asks")
        return seq


def splice(gradient_directions, delta, Delta, n_echoes, TE_echo, *, bvalues=None, gradient_strengths=None,
           TE_prep, beta_deg=180.0, refocus_axis_deg=90.0, n_t_per_echo=40, slew_rate=DEFAULT_SLEW_RATE,
           crusher_cycles=16.0, crusher_width=None, timing=None):
    """A diffusion-prepared refocusing train: the shape an ultra-low-field diffusion FSE plays.

    A 90, a PGSE pair of ``delta`` at ``Delta`` about the preparation's 180, so the preparation's echo falls
    at ``TE_prep``; then ``n_echoes`` refocusing pulses of ``beta_deg`` about ``refocus_axis_deg``, one every
    ``TE_echo``, each with a **crusher pair** straddling it. ``bvalues`` is the b the preparation delivers;
    the train carries no gradient of its own.

    The crusher is what makes a train a train. Without voxel-scale dephasing every coherence pathway stays
    degenerate and recombines, so the echoes barely depend on the refocusing flip angle -- and a real train's
    behaviour at a reduced flip IS that dependence. It is declared here as ``crusher`` on the sequence, in
    windows of ``crusher_width`` (default half a train interval) either side of every refocusing pulse,
    winding ``crusher_cycles`` turns; :meth:`~dmipy_replay.replay.ReplayPack.replay_bloch` and
    dmipy-sim's ``engine.bloch.simulate_bloch`` both read it. The window is balanced about its pulse so the pulse
    rewinds what the window wound, which is what preserves the refocused pathway while spoiling the ones that
    were stored for part of it.

    ``refocus_axis_deg`` is the Meiboom-Gill quarter turn from the excitation (90, the default), where a flip
    error self-corrects every second echo; 0 is Carr-Purcell, where it accumulates. That choice is the CPMG
    condition, and after a diffusion preparation it is violated walker by walker whatever the axis, which is
    the loss this family exists to work around.

    Every echo lands on a sample: ``n_t_per_echo`` samples fill each train interval and the preparation is a
    whole number of them, or the build is refused.
    """
    n_echoes, TE_echo, delta_, Delta_ = int(n_echoes), float(TE_echo), float(delta), float(Delta)
    if n_echoes < 1:
        raise ValueError("splice needs at least one echo after the preparation")
    _need_amplitude("splice", bvalues, gradient_strengths)
    dirs, n_m, (delta_r, Delta_r) = _rows(gradient_directions, delta_, Delta_,
                                          n=max(np.size(bvalues) if bvalues is not None else 1,
                                                np.size(gradient_strengths) if gradient_strengths is not None else 1))
    eps = lambda m, g: ramp_of(g, slew_rate)
    train = PreparedEchoTrain(n_echoes, TE_echo, float(TE_prep),
                              gap=lambda m, g: Delta_r[m] - delta_r[m] - eps(m, g),
                              beta_deg=beta_deg, refocus_axis_deg=refocus_axis_deg, timing=timing)
    TE = float(TE_prep) + n_echoes * TE_echo
    seq = assemble(
        train, gradient_directions=dirs, bvalues=bvalues, gradient_strengths=gradient_strengths, TE=TE,
        n_t=n_t_per_echo, slew_rate=slew_rate, timing=timing, family='splice', state_q=True, state_pair=True,
        span=lambda m, g: delta_r[m] + eps(m, g), sample=lambda m, g, dt: trapezoid(delta_r[m], eps(m, g), dt),
        encoding=lambda g, te, te_min: dict(delta=delta_r, Delta=Delta_r, refocused=True,
                                            splice_n_echoes=n_echoes, splice_TE_echo=TE_echo,
                                            splice_TE_prep=float(TE_prep), splice_beta_deg=float(beta_deg),
                                            splice_refocus_axis_deg=float(refocus_axis_deg),
                                            n_t_per_echo=int(n_t_per_echo),
                                            ramp_time=np.array([eps(m, g[m]) for m in range(n_m)])),
        build_spec=('splice', dict(gradient_directions=gradient_directions, delta=delta, Delta=Delta,
                                   n_echoes=n_echoes, TE_echo=TE_echo, bvalues=bvalues,
                                   gradient_strengths=gradient_strengths, TE_prep=TE_prep, beta_deg=beta_deg,
                                   refocus_axis_deg=refocus_axis_deg, n_t_per_echo=n_t_per_echo,
                                   slew_rate=slew_rate, crusher_cycles=crusher_cycles,
                                   crusher_width=crusher_width, timing=timing)))
    half = 0.5 * TE_echo if crusher_width is None else float(crusher_width)
    n_half = max(1, int(round(half / float(seq.dt))))                 # whole samples either side: a balanced pair
    windows = []
    for e in seq.rf:
        if e.label == 'refocus':
            i = int(round(float(e.t_s) / float(seq.dt)))
            windows.append(((i - n_half) * float(seq.dt), (i + n_half) * float(seq.dt)))
    return replace(seq, crusher={'windows_s': windows, 'n_cycles': float(crusher_cycles)})


def _holds_masked(value):
    """True if ``value`` is, or nests anywhere in lists, tuples or object arrays, a masked array or the masked constant."""
    if value is np.ma.masked or isinstance(value, np.ma.MaskedArray):
        return True
    if isinstance(value, (list, tuple)) or (isinstance(value, np.ndarray) and value.dtype.kind == "O"):
        return any(_holds_masked(item) for item in (value.flat if isinstance(value, np.ndarray) else value))
    return False


def _finite_in(family, name, value):
    """``value`` as a finite real float array, or a refusal naming ``family`` and ``name``."""
    message = f"{family}: {name} must contain finite real numbers"
    # Refuse BEFORE conversion: np.asarray drops a mask (the hidden value plays), reads NaT as an integer and
    # casts a complex element to its real part.
    # The walk descends into lists, tuples and object arrays: a collection of masked rows loses its masks too.
    if _holds_masked(value):
        raise ValueError(f"{family}: {name} must not be or contain masked values (a masked value is missing, not zero)")
    try:
        array = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if array.dtype.kind in "mM":
        raise ValueError(f"{family}: {name} must be real numbers, not datetime or timedelta values")
    if array.dtype.kind == "O":
        for item in array.flat:
            if item is np.ma.masked:
                raise ValueError(f"{family}: {name} must not contain masked values")
            if isinstance(item, numbers.Complex) and not isinstance(item, numbers.Real):
                raise ValueError(f"{family}: {name} must be real, got a complex value")
    if not np.iscomplexobj(array):
        try:
            array = array.astype(np.float64, copy=False)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(message) from exc
    if np.iscomplexobj(array) or not np.all(np.isfinite(array)):
        raise ValueError(message)
    return array


def _seconds(family, name, value):
    """``value`` as a finite scalar in seconds."""
    array = _finite_in(family, name, value)
    if array.ndim != 0:
        raise ValueError(f"{family}: {name} must be a scalar in seconds")
    return float(array)


def _unit_rows(family, name, n):
    """``n`` as ``(n_m, 3)`` unit directions, or a refusal naming ``family`` and ``name``."""
    n = np.atleast_2d(_finite_in(family, name, n))
    if n.ndim != 2 or n.shape[1] != 3 or len(n) == 0:
        raise ValueError(f"{family}: {name} must be (3,) or nonempty (n_m, 3), got shape {n.shape}")
    scale = np.max(np.abs(n), axis=1, keepdims=True)
    if np.any(scale == 0.0):
        raise ValueError(f"{family}: {name} has a zero direction")
    scaled = n / scale
    return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)


def _step(family, dt):
    """The sample step ``dt`` as a positive finite scalar, in seconds."""
    dt = _seconds(family, "dt", dt)
    if dt <= 0.0:
        raise ValueError(f"{family}: dt must be positive, got {dt}")
    return dt


def _count(family, dt, name, value):
    """``value`` seconds as a whole number of steps ``dt``, or a refusal."""
    steps = _seconds(family, name, value) / dt
    whole = np.rint(steps)
    if not np.isfinite(steps) or abs(steps - whole) > _INT_TOL:
        raise ValueError(f"{family}: {name} must be a whole multiple of dt, got {value}")
    return int(whole)


def _counts(family, dt, name, value, n, *, uniform, what):
    """``value`` seconds as ``n`` whole step counts ``(n,)`` (int): ``uniform`` takes a scalar for all, else a scalar or one per ``what``."""
    if uniform:
        return np.full(n, _count(family, dt, name, value), dtype=np.int64)
    arr = _finite_in(family, name, value)
    if arr.ndim == 0:
        arr = np.repeat(arr, n)
    if arr.shape != (n,):
        raise ValueError(f"{family}: {name} must be a scalar or one per {what} ({n},), got shape {arr.shape}")
    return np.array([_count(family, dt, name, t) for t in arr], dtype=np.int64)


def _grid_timings(family, dt, n_pairs, delta, Delta, mixing, *, mixing_name="mixing_time", per_pair=False, per_gap=True):
    """THE rules of ``n_pairs`` pairs on a ``dt`` grid, stated once for ``dde``, ``tde`` and ``mde``: the lobe width ``delta``
    and onset separation ``Delta`` of every pair and the mixing time of every gap as whole steps (``per_pair`` / ``per_gap``
    allow one value each, else a scalar), ``0 < delta <= Delta``, positive mixing, and the 180 on a sample: for an odd count
    the middle pair is centred on it (``Delta > delta``, ``delta + Delta`` even), for an even count it is the midpoint of the
    middle mixing time (even). Returns ``(n_d, n_D, n_mix)``: int arrays ``(n_pairs,)``, ``(n_pairs,)``, ``(n_pairs - 1,)``."""
    n_d = _counts(family, dt, "delta", delta, n_pairs, uniform=not per_pair, what="pair")
    n_D = _counts(family, dt, "Delta", Delta, n_pairs, uniform=not per_pair, what="pair")
    n_mix = _counts(family, dt, mixing_name, mixing, n_pairs - 1, uniform=not per_gap, what="gap")
    if np.any(n_d < 1):
        raise ValueError(f"{family}: delta must be at least dt, got {delta}")
    if np.any(n_mix < 1):
        raise ValueError(f"{family}: {mixing_name} must be positive, got {mixing}")
    c = (n_pairs - 1) // 2
    if n_pairs % 2 and n_D[c] <= n_d[c]:
        raise ValueError(f"{family}: Delta must exceed delta so the 180 sits between the lobes of the middle pair, "
                         f"got Delta={Delta}, delta={delta}")
    if np.any(n_D < n_d):
        raise ValueError(f"{family}: Delta must be at least delta for every pair, got Delta={Delta}, delta={delta}")
    if n_pairs % 2:
        if (n_d[c] + n_D[c]) % 2:
            raise ValueError(f"{family}: delta + Delta must be an even multiple of dt (for the middle pair) so the 180 is on "
                             f"the sample grid, got delta={delta}, Delta={Delta}")
    elif n_mix[c] % 2:
        raise ValueError(f"{family}: the middle mixing time ({mixing_name}) must be an even multiple of dt so the 180 is on "
                         f"the sample grid, got {mixing}")
    return n_d, n_D, n_mix


def _pair_inputs(family, directions, G, bvalues, *, b_to_G=None):
    """The directions ``(n_m, N, 3)`` and amplitudes ``(n_m, N)`` of the ``N = len(directions)`` pairs of ``dde`` /
    ``tde``: one of ``G`` (signed T/m) or ``bvalues`` (s/m^2, ``>= 0``); single rows broadcast, several must agree.
    ``b_to_G`` turns the b of a square pair into its amplitude. Returns ``(dirs, G, b)``, ``G`` or ``b`` ``None``."""
    n_pairs = len(directions)
    given = [name for name, value in (("G", G), ("bvalues", bvalues)) if value is not None]
    if bvalues is not None or family in ("tde", "mde"):
        if not given:
            raise ValueError(f"{family}: give G (the amplitude of each pair) or bvalues (the b of each pair)")
        if len(given) == 2:
            raise ValueError(f"{family}: give G or bvalues, not both")
    dirs = [_unit_rows(family, f"n{k + 1}", n) for k, n in enumerate(directions)]
    if G is not None:
        amp, name = _finite_in(family, "G", G), "G"
    else:
        amp, name = _finite_in(family, "bvalues", bvalues), "bvalues"
        if np.any(amp < 0.0):
            raise ValueError(f"{family}: bvalues must be non-negative")
        if amp.ndim > 2 or (amp.ndim == 2 and amp.shape[1] != n_pairs) or (amp.ndim == 1 and amp.shape != (n_pairs,)):
            raise ValueError(f"{family}: bvalues must be scalar, ({n_pairs},), or nonempty (n_m, {n_pairs}), "
                             f"got shape {amp.shape}")
        if b_to_G is not None:
            amp = b_to_G(amp)
    if amp.ndim == 0:
        amp = np.repeat(amp, n_pairs)
    amp = np.atleast_2d(amp)
    if amp.ndim != 2 or amp.shape[1] != n_pairs or len(amp) == 0:
        raise ValueError(f"{family}: {name} must be scalar, ({n_pairs},), or nonempty (n_m, {n_pairs}), got shape {amp.shape}")
    if name == "G" or b_to_G is not None:
        if not np.all(np.isfinite(amp)) or np.any(np.abs(amp) > np.finfo(np.float32).max):
            raise ValueError(f"{family}: G amplitudes must be within the finite float32 range")
    rows = [len(d) for d in dirs] + [len(amp)]
    n_m = max(rows)
    if any(n not in (1, n_m) for n in rows):
        names = [f"n{k + 1} ({r})" for k, r in enumerate(rows[:-1])] + [f"{name} ({rows[-1]})"]
        raise ValueError(f"{family}: incompatible measurement counts for {', '.join(names[:-1])}, and {names[-1]}")
    dirs = np.stack([np.broadcast_to(d, (n_m, 3)) for d in dirs], axis=1)
    amp = np.broadcast_to(amp, (n_m, n_pairs))
    return dirs, (amp if name == "G" or b_to_G is not None else None), (amp if name == "bvalues" and b_to_G is None else None)


def _grid_pairs(family, dirs, amp, b, n_d, n_D, n_mix, *, dt, slew_rate, timing, TE, unrepresentable, build_spec,
                state_pairs=False):
    """The pairs of ``dde`` / ``tde`` / ``mde`` on a ``dt`` grid, through the one pair plan: lobes of ``n_d`` steps
    (a count, or one per pair), onsets ``n_D`` steps apart (likewise), ``n_mix`` steps between pairs, one step of dead
    time after the excitation and before the echo."""
    n_m, n_pairs = amp.shape if amp is not None else b.shape
    per_pair = lambda n: np.broadcast_to(np.asarray(n, np.float64).reshape(1, -1) * dt, (n_m, n_pairs)).copy()
    seq = _spin_echo_pairs(
        family, dirs, per_pair(n_d), per_pair(n_D),
        np.tile(np.array(n_mix, np.float64) * dt, (n_m, 1)), bvalues=b, gradient_strengths=amp, TE=TE, n_t=None,
        slew_rate=slew_rate, timing=timing, build_spec=build_spec, grid_dt=dt, pad=dt, unrepresentable=unrepresentable,
        state_pairs=state_pairs)
    return seq


def _mde_grid(family, directions, G, bvalues, n_d, n_D, n_mix, *, dt, slew_rate, timing, TE, build_spec, unrepresentable,
              stated_defaults=None):
    """The grid builder behind ``tde`` and ``mde`` (``dde`` uses :func:`_grid_pairs` and states no record): the amplitude
    from ``G`` or ``bvalues`` (a ``bvalues`` pair solved for its sampled b), the pairs through :func:`_grid_pairs`, and the
    build record -- the timings, the pair starts, the 180, TE and the amplitude and b per pair as built."""
    square = resolve_slew(slew_rate)[1]

    def square_amplitude(b):
        # the amplitude whose SAMPLED b is the one asked for: b = (gamma G)^2 (delta^2 (Delta - delta/3) + delta dt^2/3)
        d, D_ = n_d * dt, n_D * dt
        with np.errstate(over="ignore"):
            return np.sqrt(b / (GAMMA ** 2 * (d * d * (D_ - d / 3.0) + d * dt * dt / 3.0)))

    dirs, amp, b = _pair_inputs(family, directions, G, bvalues, b_to_G=square_amplitude if square else None)
    seq = _grid_pairs(family, dirs, amp, b, n_d, n_D, n_mix, dt=dt, slew_rate=slew_rate, timing=timing, TE=TE,
                      unrepresentable=unrepresentable, state_pairs=True, build_spec=build_spec)
    steps = int(round(float(seq.encoding.TE[0]) / dt))
    echo_idx = steps // 2 if steps % 2 == 0 else steps / 2.0
    pad = 1                                        # the zero moment before pair 1 is sampled; the readout is one dt on
    built = seq.build_record                       # the pairs as the plan assembled them: amplitude, b and first sample
    starts = built["pair_starts_s"]
    if np.all(starts == starts[0]):                # the same placement for every measurement: one list
        starts = starts[0]                         # (a ramp that depends on the amplitude can differ per measurement: (n_m, N))
    seconds = lambda n: n * dt if np.ndim(n) == 0 else [int(x) * dt for x in n]
    record = dict(family=family, delta_s=seconds(n_d), Delta_s=seconds(n_D), mixing_times_s=[m * dt for m in n_mix],
                  pair_starts_s=starts.tolist(), t180_s=echo_idx * dt if timing is None else seq.rf.refocus_time,
                  TE_s=2.0 * echo_idx * dt, G_per_pair=built["pair_gradient_strengths"], b_per_pair=built["pair_bvalues"],
                  stated_defaults=dict(lead_in_s=pad * dt, readout_after_s=pad * dt, **stated_defaults),
                  amplitude_from='bvalues' if G is None else 'G')
    return replace(seq, build_record=record)


def dde(n1, n2, G, delta, Delta, mixing_time, *, dt, slew_rate=np.inf, timing=None, TE=None):
    """Double diffusion encoding: two PGSE blocks, directions ``n1`` then ``n2``, ``mixing_time`` apart, as a spin echo.

    Each block is a bipolar pair of lobes of width ``delta`` whose onsets are ``Delta`` apart, and its
    effective gradient is balanced; it is the same pair :func:`pgse` plays (:func:`_spin_echo_pairs`). Block 1 starts at ``dt``, block 2 starts ``mixing_time`` after block 1 ends,
    and readout follows block 2 by ``dt``. The 180 is at the midpoint of the gap and of the echo time
    ``TE = 2 (Delta + delta + dt) + mixing_time``. For positive amplitudes the first effective lobe points
    along ``+n`` in each block. The physical gradient has the opposite sign in block 2.

    The continuous b-tensor is ``B = b1 n1 n1^T + b2 n2 n2^T`` with
    ``b_k = (gamma G_k delta)^2 (Delta - delta / 3)``. Each block's moment vanishes outside that block,
    so B has no cross term or dependence on mixing time. The sampled b-tensor uses trapezoidal integration
    and adds ``(gamma G_k)^2 delta dt^2 / 3`` per block in exact arithmetic.
    For free diffusion ``E = exp(-<B, D>)``.

    ``n1`` and ``n2`` are finite nonzero directions of shape ``(3,)`` or ``(n_m, 3)``, normalised per row.
    ``G`` holds signed block amplitudes in T/m within the finite float32 range: a scalar for both blocks,
    a shared ``(2,)`` pair, or an ``(n_m, 2)`` batch. Each single row broadcasts to the batch size, and
    all inputs with multiple rows must have the same row count.

    The timings are finite scalars in seconds, with ``dt > 0`` and ``0 < delta <= Delta``. The lobe timings
    must be whole multiples of ``dt``. The mixing time must be a positive even multiple of ``dt``
    so the midpoint is on the sample grid. Returns the validated
    :class:`~dmipy_replay.acquisition.scanner_sequence.ScannerSequence` of the physical gradient.

    With the defaults the lobes are square (``slew_rate=np.inf``), there is no timing budget and TE is the smallest
    that fits. A finite ``slew_rate`` gives every lobe ramps of ``|G| / slew_rate`` on top of ``delta`` (the half-amplitude
    width stays ``delta``, so the b-tensor is the sum of the pairs' trapezoid b); ``timing`` is a
    :class:`~dmipy_replay.acquisition.timing.SequenceTiming` budget; ``TE`` a whole multiple of ``dt`` at or above
    the floor, the extra time added as dead time either side.
    """
    dt = _step("dde", dt)
    n_d, n_D, n_mix = _grid_timings("dde", dt, 2, delta, Delta, mixing_time)
    dirs, amp, _ = _pair_inputs("dde", (n1, n2), G, None)
    unrepresentable = (f"dde: the echo time or b derived from dt={dt}, delta={delta}, Delta={Delta}, "
                       f"mixing_time={mixing_time} and G is not a finite float64 number")
    return _grid_pairs("dde", dirs, amp, None, int(n_d[0]), int(n_D[0]), [int(n_mix[0])], dt=dt, slew_rate=slew_rate,
                       timing=timing, TE=TE, unrepresentable=unrepresentable,
                       build_spec=('dde', dict(n1=n1, n2=n2, G=G, delta=delta, Delta=Delta, mixing_time=mixing_time, dt=dt,
                                               slew_rate=slew_rate, timing=timing, TE=TE)))


def mde(directions, delta, Delta, mixing_times, *, G=None, bvalues=None, dt, slew_rate=np.inf, timing=None, TE=None):
    """Multiple diffusion encoding: ``N >= 2`` PGSE pairs, one direction each, with a mixing time between each two, as a
    spin echo. ``dde`` is ``N = 2`` and ``tde`` ``N = 3`` of this; ``pgse`` is the single pair (and has its own
    ``n_t`` grid).

    Nomenclature: the conventions for double diffusion encoding (DDE) are those of Shemesh et al., "Conventions and
    nomenclature for double diffusion encoding NMR and MRI", Magn Reson Med 75:82-87 (2016), doi:10.1002/mrm.25901. That
    paper's subject, as its abstract states, is DDE; "multiple diffusion encoding" (MDE) is this package's name for
    the N-pair generalisation, not a term quoted from it.

    ``directions`` is a sequence of ``N`` unit-direction arrays, each ``(3,)`` or ``(n_m, 3)`` (normalised per row;
    single rows broadcast, several must agree on ``n_m``). ``delta`` and ``Delta`` are the lobe's half-amplitude width and the
    onset-to-onset separation of each pair, seconds: a scalar (every pair) or ``(N,)``, whole multiples of ``dt`` with
    ``0 < delta <= Delta``. ``mixing_times`` is a scalar or ``(N - 1,)``, seconds, positive whole multiples of ``dt``, between the end
    of pair ``j`` and the start of pair ``j + 1``.

    The amplitudes are stated as ``G`` (signed, T/m, finite float32 range) or ``bvalues`` (s/m^2, ``>= 0``, the b of each pair
    as sampled); exactly one, each a scalar (every pair), ``(N,)`` or ``(n_m, N)``.

    The 180 sits at TE/2, where the plan puts it: for an odd ``N`` the middle pair is centred on it (so its
    ``delta + Delta`` is an even multiple of ``dt`` and ``Delta > delta``); for an even ``N`` it is the midpoint of the middle mixing time
    (an even multiple of ``dt``). When the sides differ in length the shorter carries the difference as zero gradient.
    Pair 1 starts one ``dt`` after the excitation and the readout follows the last pair by ``dt``. For positive amplitudes the
    first effective lobe of each pair points along ``+n``.

    The continuous b-tensor is ``B = sum_k b_k n_k n_k^T`` with ``b_k = (gamma G_k delta_k)^2 (Delta_k - delta_k / 3)``: each pair's
    moment vanishes outside it, so there is no cross term and no dependence on the mixing times. For free diffusion
    ``E = exp(-<B, D>)``; for restricted diffusion and mixing times long against the pore's diffusion time the encodings are
    independent and the signal is the product of the single-encoding signals.

    ``slew_rate`` (default square lobes), ``timing`` (a :class:`~dmipy_replay.acquisition.timing.SequenceTiming` budget) and ``TE``
    (a whole multiple of ``dt`` at or above the floor) are as for ``dde`` and ``tde``. Returns the validated
    ``ScannerSequence`` (family ``'mde'``); ``build_record`` states the timings, the pair starts, TE and the b per pair as built.
    The named cases keep their own families (``'pgse'``, ``'dde'``, ``'tde'``) so a consumer that routes by family is unchanged.
    """
    dt = _step("mde", dt)
    pairs = list(directions)
    n_pairs = len(pairs)
    if n_pairs < 2:
        raise ValueError(f"mde: give the directions of at least two pairs (one pair is pgse), got {n_pairs}")
    if any(np.ndim(n) not in (1, 2) for n in pairs):
        raise ValueError("mde: directions must be a sequence of (3,) or (n_m, 3) direction arrays, one per pair")
    n_d, n_D, n_mix = _grid_timings("mde", dt, n_pairs, delta, Delta, mixing_times, mixing_name="mixing_times",
                                    per_pair=True)
    unrepresentable = (f"mde: the echo time or b derived from dt={dt}, delta={delta}, Delta={Delta}, "
                       f"mixing_times={mixing_times} and the amplitudes is not a finite float64 number")
    return _mde_grid("mde", pairs, G, bvalues, n_d, n_D, list(n_mix), dt=dt, slew_rate=slew_rate, timing=timing, TE=TE,
                     unrepresentable=unrepresentable,
                     build_spec=('mde', dict(directions=directions, delta=delta, Delta=Delta, mixing_times=mixing_times,
                                             G=G, bvalues=bvalues, dt=dt, slew_rate=slew_rate, timing=timing, TE=TE)),
                     stated_defaults=dict(scalar_timings='a scalar delta, Delta or mixing_times is every pair / every gap',
                                          scalar_amplitude='a scalar G or bvalues is every pair',
                                          unequal_sides='the shorter side is padded with zero gradient so the 180 sits at TE/2'))


def tde(n1, n2, n3, G, delta, Delta, mixing_time, *, dt, bvalues=None, slew_rate=np.inf, timing=None, TE=None):
    """Triple diffusion encoding: three PGSE pairs, directions ``n1``, ``n2``, ``n3``, with a mixing time between
    each two, as a spin echo.

    Each pair is a bipolar couple of lobes of width ``delta`` whose onsets are ``Delta`` apart, balanced in
    the effective gradient. Pair 1 starts one sample (``dt``) after the excitation; pair 2 starts ``mixing_time[0]``
    after pair 1 ends; pair 3 starts ``mixing_time[1]`` after pair 2 ends; the readout follows by ``dt``. The 180 is
    at the centre of pair 2 (between its lobes, which is why ``Delta > delta``) and so at TE/2. When the two mixing
    times differ, the side with the shorter one carries the difference as zero gradient, so
    ``TE = 3 (Delta + delta) + 2 max(mixing_time) + 2 dt`` (also ``build_record['TE_s']``).
    For positive amplitudes the first effective lobe of each pair points along ``+n``; the physical gradient is the
    effective one with the sign of the 180 folded back.

    The continuous b-tensor is ``B = sum_k b_k n_k n_k^T`` with ``b_k = (gamma G_k delta)^2 (Delta - delta / 3)``.
    Each pair's moment vanishes outside that pair, so B has no cross term and no dependence on the mixing times.
    The sampled b-tensor (trapezoidal rule) adds ``(gamma G_k)^2 delta dt^2 / 3`` per pair. For free diffusion
    ``E = exp(-<B, D>)``; for restricted diffusion and mixing times long against the pore's diffusion time the three
    encodings are independent and the signal is the product of the three single-encoding signals.

    The pair amplitudes are stated as ``G`` (signed, T/m, within the float32 range) or as ``bvalues`` (s/m^2, b per
    pair, ``>= 0``, the amplitude that realises it with the sampling term included); give exactly one, and ``G=None``
    with ``bvalues``. Either is a scalar (all three pairs), a ``(3,)`` triple or an ``(n_m, 3)`` batch.
    ``n1``, ``n2``, ``n3`` are finite nonzero directions, ``(3,)`` or ``(n_m, 3)``, normalised per row. Single rows
    broadcast; inputs with several rows must agree on the count.

    ``mixing_time`` is a scalar (both) or a ``(2,)`` pair in seconds, each a positive whole multiple of ``dt``.
    ``delta``, ``Delta`` are whole multiples of ``dt`` with ``0 < delta < Delta`` and ``delta + Delta`` an even
    multiple of ``dt`` so the 180 is on the sample grid. Returns the validated ``ScannerSequence`` of the physical
    gradient (family ``'tde'``); ``build_record`` states the timings and the b per pair as built.

    Each pair is the pair :func:`pgse` plays (:func:`_spin_echo_pairs`). With the defaults the lobes are square
    (``slew_rate=np.inf``), there is no timing budget and TE is the smallest that fits. A finite ``slew_rate`` gives
    every lobe ramps of ``|G| / slew_rate`` on top of ``delta`` (a ``bvalues`` pair is then solved for its ramped
    sampled b); ``timing`` is a :class:`~dmipy_replay.acquisition.timing.SequenceTiming` budget; ``TE`` a whole
    multiple of ``dt`` at or above the floor, the extra time added as dead time either side.
    """
    dt = _step("tde", dt)
    n_d, n_D, n_mix = _grid_timings("tde", dt, 3, delta, Delta, mixing_time, per_gap=True)

    unrepresentable = (f"tde: the echo time or b derived from dt={dt}, delta={delta}, Delta={Delta}, "
                       f"mixing_time={mixing_time} and the amplitudes is not a finite float64 number")
    return _mde_grid("tde", (n1, n2, n3), G, bvalues, int(n_d[0]), int(n_D[0]), list(n_mix), dt=dt, slew_rate=slew_rate, timing=timing, TE=TE,
                     unrepresentable=unrepresentable,
                     build_spec=('tde', dict(n1=n1, n2=n2, n3=n3, G=G, delta=delta, Delta=Delta, mixing_time=mixing_time,
                                             dt=dt, bvalues=bvalues, slew_rate=slew_rate, timing=timing, TE=TE)),
                     stated_defaults=dict(mixing_time_pair='a scalar mixing_time is both mixing times',
                                          G_scalar='a scalar G is all three pairs',
                                          unequal_mixing='the shorter side is padded with zero gradient so the 180 sits at TE/2'))


# ── readers of a played gradient ─────────────────────────────────────────────────────────────────────────────────

def from_waveform(G, dt, gradient_directions, delta=None, Delta=None, TE=None, allow_unrefocused=False, *, timing=None):
    """An arbitrary gradient waveform as an acquisition; b numerically from ``G``. No pulses are declared, so
    the gradient must refocus on its own (``allow_unrefocused=True`` turns that refusal into a warning).
    A timing budget adds an excitation, and the supplied waveform starts at its centre.
    When ``delta`` or ``Delta`` is supplied, measure that timing on rows with two lobes and record any
    difference from the declaration. Two-lobe timings are undefined on other rows.
    """
    from warnings import warn
    G = np.asarray(G, dtype=np.float32)
    gradient_directions = np.asarray(gradient_directions, dtype=np.float64)
    bvalues = b_from_gradient(G, dt)
    delta_, Delta_, TE_ = unify_length_reference_delta_Delta(bvalues, delta, Delta, TE)
    qvalues = gradient_strengths = None
    if delta_ is not None and Delta_ is not None:
        gradient_strengths = g_from_b(bvalues, delta_, Delta_)
        qvalues = q_from_b(bvalues, delta_, Delta_)
    fields = dict(delta=delta_, Delta=Delta_)
    record = None
    if delta_ is not None or Delta_ is not None:
        width, separation = pair_timings(G, np.atleast_2d(gradient_directions), dt, square=None, require_pair=True)
        measured = {name: value for name, value in (("delta", width), ("Delta", separation))
                    if fields[name] is not None}
        record = _state_timings(fields, **measured)
    seq = ScannerSequence(G=G, dt=dt, family='waveform',
                          encoding=Encoding(bvalues=bvalues, gradient_directions=gradient_directions, TE=TE_,
                                            qvalues=qvalues, gradient_strengths=gradient_strengths, **fields),
                          build_record=record)
    if timing is not None:
        schedule = RFSchedule([RFEvent(0.0, 90, 'Mz→Mxy', duration_s=timing.t_excite)])
        seq = timing.place(replace(seq, rf=schedule, timing=timing.relative()))
    try:
        seq.validate()
    except ValueError as e:
        msg = (f"from_waveform: {e}; stationary spins will not rephase at TE. Ensure the waveform "
               f"refocuses, or pass allow_unrefocused=True if intentional.")
        if allow_unrefocused:
            warn(msg)
        else:
            raise ValueError(msg) from None
    return seq


def from_btensor_waveform(G, dt, *, echo_idx=None, TE=None, timing=None):
    """A precomputed b-tensor gradient waveform -- the PHYSICAL gradient, as played -- as a spin echo.

    For an externally designed b-tensor encoding (e.g. a dmipy-design ``design_waveform`` output) rather than
    the canonical pairs of :func:`ste` / :func:`pte`. The b-tensor SHAPE (spherical / planar / linear, i.e.
    b_delta) is whatever the numbers produce: it is computed from ``G_eff``, not declared, so there is no shape
    argument; ``seq.btensor()`` reads the realised shape. The 180 is declared at ``echo_idx`` (default TE/2 --
    the only position at which the static field refocuses at the echo, so a non-TE/2 ``echo_idx`` raises) and
    folds into ``G_eff`` through the schedule's sign, as for every family. With a ``timing`` budget the pulses
    are the finite 90 / 180 it implies and the sequence carries it (a designer's output built to a budget
    arrives with the budget, and ``validate()`` holds the gradient to its windows). Supply the waveform and
    pulse index on the excitation-relative grid. The timing budget places them on the sequence grid.
    """
    G = np.asarray(G, dtype=np.float32)
    if G.ndim == 2:
        G = G[None]
    n_m, n_t, _ = G.shape
    dt = float(dt)
    T_total = (n_t - 1) * dt
    gradient_directions = np.tile([0., 0., 1.], (n_m, 1))
    TE_, te_auto = _resolve_te(TE, T_total, n_m)
    te2 = int(round((float(TE_[0]) / 2.0) / dt))      # the spin-echo 180 position
    echo_asked = echo_idx
    echo_idx = int(np.clip(te2 if echo_idx is None else echo_idx, 0, n_t - 1))
    # the default 180 is AT TE/2, between two samples on an odd step count; a stated sample is where the 180 is played
    t_180 = float(TE_[0]) / 2.0 if echo_asked is None else echo_idx * dt
    if abs(echo_idx - te2) > 1:                       # beyond rounding
        raise ValueError(
            f"from_btensor_waveform: echo_idx={echo_idx} places the 180 at {echo_idx * dt * 1e3:.2f} ms, not "
            f"TE/2={te2 * dt * 1e3:.2f} ms. A spin echo refocuses the static field at 2*t_180="
            f"{2 * echo_idx * dt * 1e3:.2f} ms, not at the echo TE={float(TE_[0]) * 1e3:.2f} ms.")
    if timing is None:
        schedule = RFSchedule([RFEvent(0.0, 90, 'Mz→Mxy'), RFEvent(t_180, 180, 'refocus')])
    else:
        schedule = RFSchedule([RFEvent(0.0, 90, 'Mz→Mxy', duration_s=timing.t_excite),
                               RFEvent(t_180, 180, 'refocus', duration_s=refocus_window(timing))])
    sign = schedule.step_sign(np.arange(n_t) * dt)[None, :, None]
    bvalues_num = b_from_gradient(G * sign, dt)
    seq = ScannerSequence(
        G=G, dt=dt, rf=schedule, timing=None if timing is None else timing.relative(), family='btensor',
        encoding=Encoding(bvalues=bvalues_num, gradient_directions=gradient_directions, TE=TE_, minimum_te=T_total,
                          te_auto=te_auto),
        build_spec=('from_btensor_waveform', dict(G=G, dt=dt, echo_idx=echo_asked, TE=TE, timing=timing)))
    seq = seq if timing is None else timing.place(seq)
    try:
        return seq.validate()
    except ValueError as e:
        # the shared refusal stays the shared refusal; only the default pulse's own placement is explained here
        half_steps = float(TE_[0]) / 2.0 / dt
        if (echo_asked is None and abs(half_steps - round(half_steps)) > 1e-6
                and "the played gradient is not refocused at the echo" in str(e)):
            lo = int(half_steps)
            raise ValueError(
                f"from_btensor_waveform: {e}. The default refocusing pulse fell at TE/2 = {half_steps:g} steps, "
                f"between samples {lo} and {lo + 1}, not on a sample; pass echo_idx={te2} to play it on a sample."
            ) from None
        raise


def from_pgste_waveform(G, dt, *, store_idx, recall_idx, gradient_directions=None, ste_flip_angles=(90., 90., 90.),
                        TE=None, timing=None):
    """A precomputed PGSTE (stimulated-echo) gradient waveform -- the PHYSICAL gradient, as played -- as a
    stimulated echo.

    The stimulated-echo analogue of :func:`from_btensor_waveform`, for an externally designed PGSTE encoding
    (e.g. a dmipy-design ``design_stimulated_echo`` output) rather than the canonical lobes of :func:`pgste`.
    Three pulses (excite / store / recall) and NO 180, so the static field is refocused only when the two
    transverse encoding periods match (``tau1 = tau3``, the PGSTE analogue of a 180 at TE/2); unequal periods
    leave a residual static dephasing at the echo and are refused. The two same-sign lobes straddle a
    gradient-off mixing time ``TM`` on z.

    ``store_idx`` / ``recall_idx`` are the pulse samples on the supplied excitation-relative grid and set ``TM``.
    ``delta`` and ``Delta`` are measured from the lobes. The sequence's ``family`` is ``'waveform'``, not
    ``'pgste'``: it is built from sampled gradients, not from a gradient strength and timings, so it is not a
    PGSTE a closed form applies to (its stimulated-echo structure stays on ``stimulated_echo``, ``TM`` and
    ``encoding.ste_flip_angles``). With a ``timing`` budget the three pulses are finite
    (``t_excite`` each) and the sequence carries the budget.
    """
    G = np.asarray(G, dtype=np.float32)
    if G.ndim == 2:
        G = G[None]
    n_m, n_t, _ = G.shape
    dt = float(dt)
    store_idx = int(store_idx); recall_idx = int(recall_idx)
    if not (0 < store_idx < recall_idx < n_t):
        raise ValueError(f"from_pgste_waveform: need 0 < store_idx ({store_idx}) < recall_idx ({recall_idx}) < n_t ({n_t}).")
    T_total = (n_t - 1) * dt
    enc = np.any(np.abs(G[0]) > 1e-9, axis=1)             # (n_t,) encoded samples
    tau1 = int(np.sum(enc[:store_idx])) * dt
    tau3 = int(np.sum(enc[recall_idx:])) * dt
    if abs(tau1 - tau3) > 2.0 * dt:
        raise ValueError(
            f"from_pgste_waveform: tau1 = {tau1*1e3:.2f} ms != tau3 = {tau3*1e3:.2f} ms. A stimulated echo refocuses the "
            f"static field only when the two transverse encoding periods match; unequal periods leave a residual "
            f"static dephasing at the echo.")
    a1, a2, a3 = (float(a) for a in ste_flip_angles)
    w = 0.0 if timing is None else float(timing.t_excite)
    schedule = RFSchedule([RFEvent(0.0, a1, 'Mz→Mxy', duration_s=w),
                           RFEvent(store_idx * dt, a2, 'store', duration_s=w),
                           RFEvent(recall_idx * dt, a3, 'recall', duration_s=w)])
    sign = schedule.step_sign(np.arange(n_t) * dt)[None, :, None]
    delta = float(store_idx * dt)
    TM = float((recall_idx - store_idx) * dt)
    bvalues_num = b_from_gradient(G * sign, dt)
    gradient_directions = (np.tile([0., 0., 1.], (n_m, 1)) if gradient_directions is None
                           else np.asarray(gradient_directions, dtype=np.float64))
    TE_, te_auto = _resolve_te(TE, T_total, n_m)
    delta_ = np.full(n_m, delta)
    width, separation = pair_timings(G * sign, np.atleast_2d(gradient_directions), dt, square=None, require_pair=True)
    fields = dict(delta=delta_, Delta=delta_ + TM)
    record = _state_timings(fields, delta=width, Delta=separation)
    seq = ScannerSequence(
        G=G, dt=dt, rf=schedule, timing=None if timing is None else timing.relative(), family='waveform',
        encoding=Encoding(bvalues=bvalues_num, gradient_directions=gradient_directions, TE=TE_,
                          delta_built=fields["delta"], Delta_built=fields["Delta"], minimum_te=T_total,
                          te_auto=te_auto, ste_flip_angles=(a1, a2, a3), **fields),
        build_record=record,
        build_spec=('from_pgste_waveform', dict(G=G, dt=dt, store_idx=store_idx, recall_idx=recall_idx,
                                                gradient_directions=gradient_directions,
                                                ste_flip_angles=ste_flip_angles, TE=TE, timing=timing)))
    return (seq if timing is None else timing.place(seq)).validate()


# ── views of a built sequence ────────────────────────────────────────────────────────────────────────────────────

def instantaneous(seq):
    """The idealised instantaneous (infinite-slew / square) limit of a built sequence: the same builder with
    ``slew_rate=np.inf`` where the builder slew-limits; the others rebuild as they are. This is the idealised
    view an analytical model reads."""
    if seq.build_spec is None:
        return seq
    name, kwargs = seq.build_spec
    kwargs = dict(kwargs)
    if 'slew_rate' in kwargs:
        kwargs['slew_rate'] = np.inf
    return globals()[name](**kwargs)


def to_gradient_array(seq, n_t=1000):
    """``(G_eff, dt)`` -- the EFFECTIVE gradient -- of the square PGSE with this sequence's b-values, directions,
    and declared delta and Delta (when recorded) on an ``n_t`` grid: :func:`pgse` at infinite slew,
    as the analytical layer integrates it."""
    e = seq.encoding
    if e is None or e.delta is None or e.Delta is None or e.gradient_strengths is None:
        raise ValueError("to_gradient_array() requires an encoding with delta, Delta, and gradient_strengths.")
    declared = (seq.build_record or {}).get("declared_timings", {})
    delta = np.asarray(declared.get("delta", e.delta))
    Delta = np.asarray(declared.get("Delta", e.Delta))
    delta_tol = np.float32(1e-6)
    if (np.max(delta) - np.min(delta)) > delta_tol:
        raise ValueError("to_gradient_array() requires uniform delta.")
    if (np.max(Delta) - np.min(Delta)) > delta_tol:
        raise ValueError("to_gradient_array() requires uniform Delta.")
    sq = pgse(e.gradient_directions, float(delta[0]), float(Delta[0]), bvalues=e.bvalues, n_t=n_t, slew_rate=np.inf)
    return sq.G_eff, sq.dt
