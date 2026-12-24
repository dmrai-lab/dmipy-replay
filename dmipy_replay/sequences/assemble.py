"""Assemblers x shapes: the one mechanics behind every sequence builder.

A builder is a thin call. It names a SHAPE -- what one encoding block looks like as a function of its
amplitude (a trapezoid lobe, a train of them, a cosine, a sine, a bipolar pair, the per-axis pairs of a b-tensor
encoding) -- and an ASSEMBLER -- which RF schedule the block is played around and where the block sits
relative to the pulses -- and hands both the measurement axis. Everything a
:class:`~dmipy_replay.acquisition.scanner_sequence.ScannerSequence` needs is produced here once: the grid that
runs from t = 0 to TE, the PHYSICAL gradient, the schedule, the exact b, the ``Encoding``.

The assemblers:

* :class:`SpinEchoPairs` -- a 90, one 180 at TE/2, the echo at TE, with ``n_pairs`` lobe pairs (one is a PGSE or an
  OGSE, two a DDE, three a TDE). A pair is centred on the 180 (one pair, or the middle of an odd count): the same
  block before and after it (what a scanner plays), which the 180 folds into ``G_eff = B, -B`` so ``q(TE) = 0``
  sample for sample. A row's own gap between its blocks (``Delta - delta - ramp`` for a PGSE, the refocusing window
  for an OGSE) is kept; a TE longer than the minimum adds dead time symmetrically outside the pairs. The lobe's
  SHAPE is the caller's sampler; where the pairs go, their gaps, the 180's window, the budget and TE are this class's,
  once. (:func:`SpinEcho` is its one-pair form.)
* :class:`StimulatedEcho` -- a 90, a store, a recall; no 180. The block before the store and the same block
  after the recall, with the time transverse before the store equal to the time transverse after the recall
  (the stimulated echo's analogue of a 180 at TE/2, so the static field refocuses at the echo) and the mixing
  time ``TM`` between them; ``TE = 2 t_store + TM``.
* :class:`GradientEcho` -- a 90 and no refocusing pulse: the block must refocus itself (a bipolar pair, the
  per-axis pairs of an STE / PTE). It starts when the excitation lets it; the rest of TE is free precession.
* :class:`EchoTrain` -- a 90 and ``n_echoes`` refocusing pulses at ``(k + 1/2) TE``, an echo at every ``k TE``.
  The gradient is on wherever the pulses and readouts leave room, at one polarity or alternating per interval
  (Carr-Purcell either way in ``G_eff``); each contiguous stretch is one lobe with its own ramps.
* :class:`PreparedEchoTrain` -- a diffusion preparation whose own echo forms at ``TE_prep``, then ``n_echoes``
  refocusing pulses of ``beta_deg`` every ``TE_echo``. The encoding sits either side of the preparation's 180
  exactly as :class:`SpinEchoPairs` places a single pair; the train carries no gradient of its own, and what separates its
  coherence pathways is the crusher the builder declares. This is the shape a diffusion-weighted fast spin
  echo plays, and what :func:`~dmipy_replay.sequences.builders.splice` is built on.

Slew is a LIMIT, never a fork: a finite ``slew_rate`` gives every lobe ramps of ``g / slew`` (a cosine, whose
own slope must stay under the limit, gets ramped edges), ``np.inf`` gives vertical ones, and the structure is
the same either way. A block that cannot reach its amplitude inside its own span is refused, not clipped. A
sequence built at a finite slew plays within it: no step of its played gradient, on any axis, is steeper than
the slew (:meth:`~dmipy_replay.acquisition.scanner_sequence.ScannerSequence.check_slew`, applied before it is
returned), and each ramped lobe's area is its ideal area to within ``min(1, dt / (4 eps)) g dt``.

A builder passes either ``bvalues`` or ``gradient_strengths``. With ``bvalues`` the amplitude is found by
iteration (the ramps depend on it) and then scaled so ``bvalues == b_from_gradient(G_eff, dt)`` exactly; with
``gradient_strengths`` the b is whatever the played gradient integrates to. A timing budget
(:class:`~dmipy_replay.acquisition.timing.SequenceTiming`) makes the pulses finite and keeps the gradient out of
the lead-in, the refocusing windows and the readout tails; without one the pulses are instantaneous and
constrain nothing.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..acquisition.rf import RFEvent, RFSchedule
from ..acquisition.scanner_sequence import Encoding, ScannerSequence
from ..constants import resolve_slew
from dmipy_analytic.constants import GAMMA
from ..acquisition.waveforms import b_from_gradient

__all__ = ["trapezoid", "trapezoid_train", "cosine", "sine", "bipolar", "axis_pairs",
           "SpinEcho", "SpinEchoPairs", "StimulatedEcho", "GradientEcho", "EchoTrain", "PreparedEchoTrain",
           "assemble", "ramp_of", "pair_timings", "refocus_window"]

_B_ITER = 16          # ramp iterations of a builder that solves its own ramp (the FEXI filter block)
_B_RTOL = 1e-10       # the b-target tolerance: a build is settled when its scale to the target is within it of 1
_B_BACKSTOP = 400     # builds: a far backstop of the bracketed b-target solve, never the rule that ends it
_EPS_T = 1e-9         # seconds: placement tolerance against floating rounding
_TIMING_ATOL = 1e-9   # seconds: report timing changes larger than one nanosecond


# ── shapes: unit-amplitude blocks sampled on the sequence grid ─────────────────────────────────────────────────
#
# Sample k of a block is the value of its ideal shape at the middle of its step, (k + 1/2) dt; the engine applies
# G[k] over [k dt, (k + 1) dt). A RAMPED block (eps > 0) keeps every sample whose mid-step lies inside its span
# (:func:`_inside`), so the waveform it plays is the ideal shape sampled, zero outside it: the ideal shape changes
# by at most dt / eps (unit amplitude) between two points dt apart, hence so does the sampled block, and no step is
# steeper than the slew the ramps were built for. Lobes that follow one another are one sampled waveform (a train),
# or, where a pair must cancel sample for sample (an axis pair, a bipolar pair), the same lobe negated and placed
# no earlier than the first step at or after the first lobe's ideal end. A square block (eps = 0, the
# instantaneous limit) has ``floor(span / dt)`` samples and no slew to hold.

def ramp_of(g, slew_rate):
    """The ramp a lobe of amplitude ``g`` needs at ``slew_rate`` (0 in the instantaneous limit)."""
    slew, square = resolve_slew(slew_rate)
    return 0.0 if square or g <= 0.0 else float(g) / float(slew)


def _inside(span, dt):
    """The number of steps whose mid-step ``(k + 1/2) dt`` lies inside ``(0, span)`` (at least one)."""
    return max(1, int(math.ceil(float(span) / dt - 0.5 - _EPS_T)))


def _square_count(span, dt):
    """The number of whole steps inside ``span`` (at least one): a square block's length."""
    return max(1, int(math.floor(float(span) / dt + _EPS_T)))


def _lobe_at(t, delta, eps):
    """The ideal unit lobe at times ``t`` (its own clock, 0 at its start): a ramp 0 -> 1 over ``eps``, flat until
    ``delta``, a ramp 1 -> 0 over ``eps``, zero outside ``[0, delta + eps]``."""
    a = np.ones_like(t)
    up = t < eps
    a[up] = t[up] / eps
    dn = t >= delta
    a[dn] = np.clip((delta + eps - t[dn]) / eps, 0.0, 1.0)
    a[t < 0.0] = 0.0
    return a


def trapezoid(delta, eps, dt):
    """One unit lobe: a ramp 0 -> 1 over ``eps``, flat until ``delta``, a ramp 1 -> 0 over ``eps`` -- the
    half-amplitude width is ``delta``, the physical span ``delta + eps``; ``eps = 0`` is the square limit.
    Sample ``k`` is the value at the middle of its step, ``(k + 1/2) dt``; a ramped lobe keeps every sample whose
    mid-step lies inside its span, so no step between samples (nor from or to zero) exceeds ``dt / eps``."""
    delta, eps = float(delta), float(eps)
    if eps > delta + _EPS_T:
        raise ValueError(f"a lobe of {delta*1e3:.3f} ms (half-amplitude width) cannot ramp over {eps*1e3:.3f} ms: "
                         f"the ramp is longer than the lobe -- lower the amplitude, lengthen the lobe or raise the slew")
    if eps <= 0.0:
        return np.ones(_square_count(delta, dt))
    t = (np.arange(_inside(delta + eps, dt)) + 0.5) * dt
    return _lobe_at(t, delta, eps)


def trapezoid_train(n_lobes, lobe, eps, dt):
    """``n_lobes`` adjacent unit lobes of span ``lobe`` each, alternating in sign (+, -, +, ...): the trapezoidal
    OGSE block (Drobnjak et al. 2016); one lobe is a PGSE lobe. Each lobe ramps over ``eps`` at both ends, so two
    neighbours pass from +1 to -1 along one straight ramp of ``2 eps``. A ramped train is the one ideal waveform
    sampled at mid-step (every lobe at its own ideal time); a square train is ``n_lobes`` square lobes of
    ``floor(lobe / dt)`` samples each, back to back."""
    if eps > lobe / 2.0 + _EPS_T:
        raise ValueError(f"a lobe of {lobe*1e3:.3f} ms cannot ramp up and down over {eps*1e3:.3f} ms each at this "
                         f"amplitude and slew: lower the amplitude, the frequency, or raise the slew")
    n_lobes, lobe, eps = int(n_lobes), float(lobe), float(eps)
    if eps <= 0.0:
        one = trapezoid(lobe, 0.0, dt)
        n1 = len(one)
        out = np.empty(n_lobes * n1)
        for k in range(n_lobes):
            out[k * n1:(k + 1) * n1] = one if k % 2 == 0 else -one
        return out
    t = (np.arange(_inside(n_lobes * lobe, dt)) + 0.5) * dt
    k = np.minimum(np.floor(t / lobe).astype(int), n_lobes - 1)
    return np.where(k % 2 == 0, 1.0, -1.0) * _lobe_at(t - k * lobe, lobe - eps, eps)


def cosine(n_cycles, frequency, eps, dt):
    """``n_cycles`` whole periods of ``cos(2 pi f t)`` -- the frequency-selective OGSE block, DC-free in q -- with
    its edges ramped over ``eps`` (the cosine starts and ends at full amplitude; a scanner ramps into it). A ramped
    block keeps every sample whose mid-step lies inside its span; a square one (``eps = 0``) has
    ``floor(span / dt)`` samples."""
    sigma = float(n_cycles) / float(frequency)
    n = max(2, _inside(sigma, dt) if eps > 0.0 else _square_count(sigma, dt))
    t = (np.arange(n) + 0.5) * dt                                     # mid-step, as every shape
    a = np.cos(2.0 * np.pi * float(frequency) * t)
    if eps > 0.0:
        a = a * np.clip(t / eps, 0.0, 1.0) * np.clip((sigma - t) / eps, 0.0, 1.0)
    return a


class _SineGrid(ValueError):
    """A sine block that is not a whole number of steps on its grid. ``block_spans`` is, when the caller that
    shapes the blocks supplies it, the span of every row's sine block (0 for a row that plays none)."""

    def __init__(self, message, block_spans=None):
        super().__init__(message)
        self.block_spans = block_spans


#: How far the whole-step hint looks: up to this multiple of the starting ``n_t``, and no more than this many
#: grids above it (the last one inclusive).
_N_T_SEARCH_FACTOR = 100
_N_T_SEARCH_SPAN = 100_000


def _n_t_search_stop(start):
    """The largest ``n_t`` the whole-step hint considers when the call's ``n_t`` is ``start``."""
    return min(_N_T_SEARCH_FACTOR * start, start + _N_T_SEARCH_SPAN)


def whole_steps(sigma, dt):
    """The one whole-step predicate, shared by :func:`sine` (the build) and :func:`whole_step_n_t` (the hint), in
    floats, on the ``dt`` the build uses: the number of steps ``n`` of ``dt`` in a block of ``sigma`` seconds if that
    is at least two and ``|n_exact - n| dt <= _EPS_T`` (``n_exact = sigma / dt``), else ``None``. Returns
    ``(n, n_exact)`` so that a refusal can quote the step count."""
    n_exact = sigma / float(dt)
    n = int(round(n_exact))
    ok = n >= 2 and abs(n_exact - n) * float(dt) <= _EPS_T
    return (n if ok else None), n_exact


def whole_step_n_t(spans, te, start, steps_of, room=0):
    """The smallest ``n_t`` above ``start``, up to ``_n_t_search_stop(start)``, on whose grid every block of ``spans``
    (seconds, > 0) is at least two whole steps, or ``None``. Acceptance is :func:`whole_steps`, the predicate
    :func:`sine` applies, evaluated on the same float ``dt`` the build computes (``te / steps``); only the walk over
    candidate grids is plain integer stepping.

    ``steps_of(n_t)`` is the number of steps of the grid ``n_t`` gives (``n_t - 1``). With ``room`` extra steps
    allowed (an automatic TE stretches the echo time to ``te_k = te * s / (s - k)``, as the builder does, so that the
    grid holds ``k`` fewer whole steps) the grid qualifies if, for some ``k = 0..room``, every block is whole on
    ``dt = te_k / s``."""
    blocks = [float(sg) for sg in spans]
    te = float(te)
    for cand in range(start + 1, _n_t_search_stop(start) + 1):
        s = steps_of(cand)
        for k in range(min(room, s - 2) + 1):
            dt = (te if k == 0 else te * s / (s - k)) / s
            if all(whole_steps(sg, dt)[0] is not None for sg in blocks):
                return cand
    return None


def sine(n_cycles, frequency, dt):
    """``n_cycles`` whole periods of ``sin(2 pi f t)`` -- the sine-modulated OGSE block of Does, Parsons &
    Gore (2003, MRM 49:206) -- sampled at mid-step like every shape. A sine starts and ends at zero, so
    unlike the cosine it needs no edge ramp: its own slope ``2 pi f g`` is what the slew limit binds (the
    builder refuses it by name above the limit), and a quarter period ``1 / (4 f)`` is its rise from a zero
    crossing to the peak. Its moment ``q(t) = gamma g (1 - cos 2 pi f t) / (2 pi f)`` has a non-zero mean over
    the block and returns to zero at the block's end only if the block is a whole number of steps: the span
    ``n_cycles / frequency`` must be a whole multiple of ``dt`` (the mid-step samples then sum to exactly zero
    moment), and a grid where it is not is refused by name rather than played with a residual moment."""
    sigma = float(n_cycles) / float(frequency)
    n, n_exact = whole_steps(sigma, dt)
    if n is None:
        raise _SineGrid(f"a sine block of {sigma*1e3:.6f} ms is {n_exact:.4f} steps of dt = {dt*1e3:.6f} ms: its span "
                         f"must be a whole number of steps (at least two) so that its moment returns to zero at the "
                         f"block's end; choose TE and n_t (or the frequency) so that dt divides {sigma*1e3:.6f} ms")
    t = (np.arange(n) + 0.5) * dt                                     # mid-step, as every shape
    return np.sin(2.0 * np.pi * float(frequency) * t)


def _second_lobe_at(i1, span, eps, dt):
    """Where the negated copy of a lobe of ``span`` starts in a pair: sample ``i1``, and for a ramped lobe no earlier
    than ``ceil(span / dt)``, the first step at or after the first lobe's ideal end. The step across the junction is
    then the first lobe's last sample plus its first, at most ``dt / eps``."""
    if eps <= 0.0:
        return int(i1)
    return max(int(i1), int(math.ceil(float(span) / dt - _EPS_T)))


def bipolar(delta, Delta, eps, dt):
    """A self-refocusing pair: a unit lobe at 0 and its negative ``Delta`` later (centre to centre), sample for
    sample, so the pair's samples sum to zero exactly."""
    if float(Delta) < float(delta) + float(eps) - _EPS_T:
        raise ValueError("the two lobes of a bipolar pair overlap: Delta is shorter than the lobe with its ramp")
    lobe = trapezoid(delta, eps, dt)
    i1 = _second_lobe_at(round(float(Delta) / dt), float(delta) + float(eps), float(eps), dt)
    out = np.zeros(i1 + len(lobe))
    out[:len(lobe)] += lobe
    out[i1:] -= lobe
    return out


def axis_pairs(axes, duration, eps, dt):
    """Sequential self-refocusing pairs, one per axis in ``axes`` (rows, unit vectors), back to back over
    ``duration``: the canonical spherical (three axes) and planar (two) tensor encodings. Returns ``(n, 3)``.
    Each axis plays a lobe of span ``duration / (2 n_axes)`` and then its exact negative, sample for sample, so its
    q returns to zero inside its own pair and the off-diagonal B is exactly zero. A ramped pair's negative lobe
    starts at the first step at or after the first lobe's ideal end, so each pair is less than one step longer than
    its ideal ``2 duration / (2 n_axes)`` and pair ``i`` starts less than ``i`` steps after its ideal time."""
    axes = np.asarray(axes, dtype=np.float64)
    n_seg = 2 * len(axes)
    seg = float(duration) / n_seg
    lobe = trapezoid(seg - eps, eps, dt)
    n1 = len(lobe)
    c1 = _second_lobe_at(n1, seg, float(eps), dt)                     # the negative lobe's offset in the pair
    out = np.zeros((len(axes) * (c1 + n1), 3))
    for i, ax in enumerate(axes):
        a0 = i * (c1 + n1)
        out[a0:a0 + n1] += lobe[:, None] * ax
        out[a0 + c1:a0 + c1 + n1] -= lobe[:, None] * ax
    return out


# ── assemblers: an RF schedule and where the blocks sit around it ──────────────────────────────────────────────

def _lead(timing):
    return 0.0 if timing is None else float(timing.t_lead)


def _tail(timing):
    return 0.0 if timing is None else float(timing.t_readout_pre_echo)


def _dur(timing, which):
    return 0.0 if timing is None else float(getattr(timing, which))


def refocus_window(timing):
    """The 180's window of a timing budget, seconds (``0.0`` without one): the gap a pair needs to hold the pulse, which a
    builder whose blocks sit "against the refocusing window" (an OGSE without a ``Delta``) asks the plan for."""
    return _dur(timing, "t_refocus")


def _steps_before(t, dt):
    """How many steps ``[k dt, (k + 1) dt)`` end by time ``t``: the exclusive end index of a block that must be
    over by ``t``."""
    return int(math.floor(t / dt + _EPS_T))


def _first_step_at(t, dt):
    """The first step that starts at or after time ``t``."""
    return int(math.ceil(t / dt - _EPS_T))


def _margin_cap(dt, end1_idx, start2_idx, lead, tail_bound):
    """The largest shared length (samples) a spin echo's single block pair -- one ``end``-anchored at the
    grid index ``end1_idx`` (against the 180's gap), the other ``start``-anchored at ``start2_idx`` (against
    the same gap, on the far side) -- may have without either block's OWN far edge landing inside a budget's
    lead-in (block 1's start, against ``lead``) or readout-tail (block 2's end, against ``tail_bound``) dead
    window once discretised.

    The near edge of each block (the 180's gap) is already grid-safe (``_steps_before`` / ``_first_step_at``
    round towards it); a block's LENGTH is rounded independently by its shape, and on whichever margin binds
    with zero continuous slack (:meth:`SpinEchoPairs.te_min`'s ``2 * max(lead, tail)``) the two roundings do not
    cancel, so the discretised block can land up to about one sample past that edge (dmipy-replay#645) -- a
    genuine overlap with the dead window, not mere rounding. Both blocks are capped to the SAME length here
    (never lengthened, only shortened); :func:`assemble`'s placement loop is the one that then keeps them
    exact mirror images of each other across the 180 (the raw shape need not itself be palindromic at an
    arbitrary (span, dt), so independently slicing each block's far end from it would not leave equal
    moments -- see the loop's own note)."""
    return min(end1_idx - _first_step_at(lead, dt), _steps_before(tail_bound, dt) - start2_idx)


# A placement says where a block goes. Sample k acts over the step [k dt, (k + 1) dt) (the engine's rule), and
# the readout sample n_t - 1 acts over nothing. ("end", t, factor[, cap]): the block's last step ends by time t
# (it ends against a pulse, or at the readout); ("start", t, factor[, cap]): its first step starts at or after
# t (it follows a pulse); ("at", i0, factor, n): exactly n samples from sample i0 (a stretch handed out to
# fill). The optional ``cap`` on "start"/"end" (:func:`_margin_cap`) truncates the block -- from its front for
# "end", its back for "start", i.e. always the half FARTHER from the anchor -- to at most ``cap`` samples; a
# "start" capped the SAME as a preceding same-row "end" is instead the exact time-reverse of that "end"
# block's (already-truncated) array, not a second independent slice (`assemble()`'s loop, dmipy-replay#645).


def _about_the_180(half, gap, cap=None):
    """The placement of ONE lobe pair around the 180 at ``half``: the first lobe ends against the 180's gap, the second
    starts after it (``cap``: the margin cut of :func:`_margin_cap`). Every spin echo, a preparation's included, places a
    centred pair here and nowhere else."""
    return [("end", half - gap / 2.0, 1.0, cap), ("start", half + gap / 2.0, 1.0, cap)]


def _pair_cap(timing, gap, half, TE, dt):
    """The margin cut of a single pair centred on the 180 at ``half`` of a spin echo of echo time ``TE``: ``None`` without
    a timing budget."""
    if timing is None:
        return None
    return _margin_cap(dt, _steps_before(half - gap / 2.0, dt), _first_step_at(half + gap / 2.0, dt),
                       _lead(timing), TE - _tail(timing))


class SpinEchoPairs:
    """90 at 0, 180 at TE/2, echo at TE, with ``n_pairs`` effective-bipolar pairs and the mixing times between them.

    This is the ONE definition of "a pair" a spin echo plays: two lobes of the same shape, the second the negative of
    the first in the EFFECTIVE gradient, so the pair's moment is zero sample for sample. One pair (a PGSE) is centred
    on the 180, with the 180 between its lobes. For three, the middle pair is centred on the 180 and the others sit
    either side of it; for two, the 180 is the midpoint of the mixing time. Pairs are packed outward from the
    180, ``mixing[m][j]`` apart (the end of pair ``j`` to the start of pair ``j + 1``). When the two sides are not equally long
    the shorter one carries the difference as zero gradient, so the 180 stays at TE/2. ``pad`` seconds of dead time
    follow the excitation and precede the echo (at least the budget's lead-in and readout tail).

    The assembler works on SUB-ROWS: row ``s = m * n_pairs + k`` is pair ``k`` of measurement ``m``, with its own
    direction, lobe, gap and amplitude, so every pair has its own ramps and its own target b. ``gap(s, g)`` is the time between the
    lobes of sub-row ``s`` at amplitude ``g``; ``mixing(m, j)`` the mixing time after pair ``j`` of measurement ``m``.
    A single pair is cut to the budget's margin when its block does not fit between the windows (:func:`_pair_cap`); for
    several pairs a block that does not fit is refused rather than cut (a cut would unbalance its pair). The lobe is
    whatever shape the caller samples (a trapezoid, an OGSE's oscillating block): placement, gaps, the 180's window, the
    budget and TE are this class's, once.
    """

    def __init__(self, n_pairs, gap, mixing=None, timing=None, pad=0.0):
        self.n_pairs = int(n_pairs)
        self.gap, self.mixing, self.pad = gap, mixing, float(pad)
        self.timing = None if timing is None else timing.relative()
        self.truncates_to_margin = self.n_pairs == 1

    def _chains(self, spans, g, m):
        """``(pair lengths, mixing times)`` of measurement ``m``, in seconds."""
        n = self.n_pairs
        length = [2.0 * spans[m * n + k] + self.gap(m * n + k, g[m * n + k]) for k in range(n)]
        mix = [float(self.mixing(m, j)) for j in range(n - 1)]
        return length, mix

    def _middle(self):
        """The pair left of the 180 (the centred pair for an odd count)."""
        return (self.n_pairs - 1) // 2

    def _twice_sides(self, length, mix):
        """Twice the extent from the 180 outward to the first and to the last block: ``(left, right)``."""
        n, c = self.n_pairs, self._middle()
        if n % 2:
            left, right = length[c], length[c]
            for k in range(c):
                left += 2.0 * (mix[k] + length[k])
            for k in range(c + 1, n):
                right += 2.0 * (length[k] + mix[k - 1])
        else:
            left = right = mix[c]
            left += 2.0 * length[c]
            right += 2.0 * length[c + 1]
            for k in range(c):
                left += 2.0 * (mix[k] + length[k])
            for k in range(c + 2, n):
                right += 2.0 * (length[k] + mix[k - 1])
        return left, right

    def _central_gap(self, spans, g, m):
        n, c = self.n_pairs, self._middle()
        return self.gap(m * n + c, g[m * n + c]) if n % 2 else float(self.mixing(m, c))

    def te_min(self, spans, g):
        n = self.n_pairs
        n_m = len(spans) // n
        gaps = np.array([self.gap(s, g[s]) for s in range(len(spans))])
        if np.any(gaps < -_EPS_T):
            raise ValueError("the two encoding blocks overlap: Delta is shorter than the lobe with its ramp")
        wide, need = [], []
        for m in range(n_m):
            length, mix = self._chains(spans, g, m)
            with np.errstate(over="ignore"):               # an absurd step overflows to inf, which the caller refuses
                wide.append(max(self._twice_sides(length, mix)))
            need.append(self._central_gap(spans, g, m))
        if self.timing is not None and np.any(np.array(need) < self.timing.t_refocus - _EPS_T):
            raise ValueError(f"the gap between the blocks, {float(np.min(need))*1e3:.3f} ms, is narrower than the "
                             f"refocusing window {self.timing.t_refocus*1e3:.3f} ms: the 180 does not fit")
        return float(np.max(wide)) + 2.0 * max(_lead(self.timing), _tail(self.timing), self.pad)

    def layout(self, spans, g, TE, dt, n_t):
        schedule = (self.timing.rf_events(TE) if self.timing is not None else
                    RFSchedule([RFEvent(0.0, 90, 'Mz→Mxy'), RFEvent(TE / 2.0, 180, 'refocus')]))
        n, c, half = self.n_pairs, self._middle(), TE / 2.0
        placements: list = [None] * len(spans)
        for m in range(len(spans) // n):
            length, mix = self._chains(spans, g, m)
            base = m * n                                   # sub-row of pair k is base + k
            if n == 1:                                     # one pair: centred on the 180, cut to the budget's margin
                gap = self.gap(base, g[base])
                placements[base] = _about_the_180(half, gap, _pair_cap(self.timing, gap, half, TE, dt))
                continue
            if n % 2:                                      # the middle pair straddles the 180: same sign physically
                gap = self.gap(base + c, g[base + c])
                left_edge = half - gap / 2.0 - spans[base + c]
                right_edge = half + gap / 2.0 + spans[base + c]
                placements[base + c] = _about_the_180(half, gap)
                first_left, first_right = c - 1, c + 1
            else:                                          # the 180 is the midpoint of the mixing time after pair c
                left_edge, right_edge = half - mix[c] / 2.0, half + mix[c] / 2.0
                first_left, first_right = c, c + 1
            edge = left_edge                               # pairs before the 180: effective + then -, physically + then -
            for k in range(first_left, -1, -1):
                s = base + k
                if k < first_left or n % 2:
                    edge -= mix[k]
                end2 = edge
                end1 = end2 - spans[s] - self.gap(s, g[s])
                placements[s] = [("end", end1, 1.0, None), ("end", end2, -1.0, None)]
                edge = end1 - spans[s]
            edge = right_edge                              # pairs after it: the 180 folds the sign, physically - then +
            for k in range(first_right, n):
                s = base + k
                if k > first_right or n % 2:
                    edge += mix[k - 1]
                start1 = edge
                start2 = start1 + spans[s] + self.gap(s, g[s])
                placements[s] = [("start", start1, -1.0, None), ("start", start2, 1.0, None)]
                edge = start2 + spans[s]
        return schedule, placements


def SpinEcho(gap, timing=None):
    """The one-pair :class:`SpinEchoPairs` (kept for callers that named it): ``gap(m, g)`` seconds between the two blocks."""
    return SpinEchoPairs(1, gap, timing=timing)


class StimulatedEcho:
    """90 at 0, store, recall; the block before the store and after the recall, ``TE = 2 t_store + TM``."""

    truncates_to_margin = True

    def __init__(self, TM, flips=(90.0, 90.0, 90.0), timing=None):
        self.TM = float(TM)
        self.flips = tuple(float(a) for a in flips)
        self.timing = None if timing is None else timing.relative()

    def te_min(self, spans, g):
        w = _dur(self.timing, "t_excite")
        return 2.0 * float(np.max(spans)) + w + self.TM + 2.0 * max(_lead(self.timing), _tail(self.timing))

    def layout(self, spans, g, TE, dt, n_t):
        w = _dur(self.timing, "t_excite")
        s_max = float(np.max(spans))
        d = (TE - self.TM - 2.0 * s_max - w) / 2.0
        t_store = d + s_max + w / 2.0
        t_recall = t_store + self.TM
        a1, a2, a3 = self.flips
        schedule = RFSchedule([RFEvent(0.0, a1, 'Mz→Mxy', duration_s=w),
                               RFEvent(t_store, a2, 'store', duration_s=w),
                               RFEvent(t_recall, a3, 'recall', duration_s=w)])
        end1, start2 = t_store - w / 2.0, t_recall + w / 2.0
        cap = None
        if self.timing is not None:
            cap = _margin_cap(dt, _steps_before(end1, dt), _first_step_at(start2, dt),
                              _lead(self.timing), TE - _tail(self.timing))
        return schedule, [[("end", end1, 1.0, cap), ("start", start2, 1.0, cap)] for _ in spans]


class GradientEcho:
    """90 at 0 and no refocusing pulse; the (self-refocusing) block starts when the excitation lets it and must end
    before the budget's readout tail: a block that refocuses itself is never cut, so one longer than that room is
    refused."""

    truncates_to_margin = False

    def __init__(self, timing=None):
        self.timing = None if timing is None else timing.relative()

    def te_min(self, spans, g):
        return _lead(self.timing) + float(np.max(spans)) + _tail(self.timing)

    def layout(self, spans, g, TE, dt, n_t):
        schedule = RFSchedule([RFEvent(0.0, 90, 'Mz→Mxy',
                                       duration_s=_dur(self.timing, "t_excite"))])
        cap = None
        if self.timing is not None:
            lead = _lead(self.timing)
            cap = _steps_before(TE - _tail(self.timing), dt) - _first_step_at(lead, dt)
        return schedule, [[("start", _lead(self.timing), 1.0, cap)] for _ in spans]


class PreparedEchoTrain:
    """A diffusion preparation, then a refocusing train: what a diffusion-weighted fast spin echo plays.

    90 at 0 and the preparation's 180 at ``te_prep / 2``, with an encoding block either side of it exactly as
    :class:`SpinEchoPairs` places a single pair, so the preparation's own echo forms at ``te_prep``; then ``n_echoes``
    refocusing pulses of ``beta_deg`` about ``refocus_axis_deg``, one every ``TE_echo``, so an echo forms
    halfway between consecutive pulses. ``TE_prep`` is the preparation's own echo, as a
    :class:`StimulatedEcho`'s ``TM`` is its own mixing time, and the last echo is then
    ``TE_prep + n_echoes * TE_echo``.

    The train carries no gradient of its own. What separates its coherence pathways is the crusher the
    builder declares -- the voxel-scale spoiler, which is what a train really uses and what a micron cell
    cannot produce geometrically.

    Every echo lands on a sample by construction (:meth:`n_t_of`), because a refocusing pulse half a sample
    off centre leaves its crusher unbalanced and dephases the echo the crusher exists to keep.
    """

    def __init__(self, n_echoes, TE_echo, TE_prep, gap, prep_flip_deg=180.0, beta_deg=180.0,
                 refocus_axis_deg=90.0, timing=None):
        self.n_echoes, self.TE_echo, self.TE_prep = int(n_echoes), float(TE_echo), float(TE_prep)
        self.gap = gap                    # callable (m, g) -> seconds between the preparation's two blocks
        self.prep_flip, self.beta = float(prep_flip_deg), float(beta_deg)
        self.refocus_axis = float(refocus_axis_deg)
        self.timing = None if timing is None else timing.relative()

    def te_min(self, spans, g):
        prep = SpinEchoPairs(1, self.gap, timing=self.timing).te_min(spans, g)
        if self.TE_prep < prep - _EPS_T:
            raise ValueError(f"TE_prep = {self.TE_prep*1e3:.3f} ms is below the {prep*1e3:.3f} ms the "
                             "preparation's blocks, their gap and its pulse windows need")
        return self.TE_prep + self.n_echoes * self.TE_echo

    def n_t_of(self, n_t_per_echo):
        """``n_t_per_echo`` samples fill each train interval and the preparation is a whole number of them, so
        every echo lands on a sample. A preparation this grid cannot express is refused, not rounded."""
        dt = self.TE_echo / int(n_t_per_echo)
        n_prep = self.TE_prep / dt
        if abs(n_prep - round(n_prep)) > 1e-6:
            raise ValueError(
                f"the preparation's echo at {self.TE_prep*1e3:.4f} ms is {n_prep:.4f} samples on this grid "
                f"({dt*1e6:.3f} us, {int(n_t_per_echo)} per {self.TE_echo*1e3:.3f} ms interval), and an echo "
                "must fall on a sample. Choose n_t_per_echo so the preparation is a whole number of them.")
        return int(round(n_prep)) + self.n_echoes * int(n_t_per_echo) + 1

    def windows(self):
        return EchoTrain(self.n_echoes, self.TE_echo, beta_deg=self.beta,
                         refocus_axis_deg=self.refocus_axis, timing=self.timing).windows()

    def layout(self, spans, g, TE, dt, n_t):
        te_prep = self.TE_prep
        w = _dur(self.timing, "t_refocus")
        ev = [RFEvent(0.0, 90, 'Mz→Mxy', duration_s=_dur(self.timing, "t_excite")),
              RFEvent(te_prep / 2.0, self.prep_flip, 'refocus', axis_deg=self.refocus_axis, duration_s=w)]
        ev += [RFEvent(te_prep + (k + 0.5) * self.TE_echo, self.beta, 'refocus', axis_deg=self.refocus_axis,
                       duration_s=w) for k in range(self.n_echoes)]
        placements = []
        for m, span in enumerate(spans):
            placements.append(_about_the_180(te_prep / 2.0, self.gap(m, g[m])))
        return RFSchedule(ev), placements


class EchoTrain:
    """90 about x at 0 and ``n_echoes`` refocusing pulses of ``beta_deg`` at ``(k + 1/2) TE`` about the axis
    ``refocus_axis_deg`` -- 90 (y) is Meiboom-Gill, where a flip-angle error self-corrects every second echo;
    0 (x) is Carr-Purcell, where it accumulates. A gradient, if any, fills every stretch the pulses and readouts
    leave, at one polarity or alternating per echo interval."""

    def __init__(self, n_echoes, TE, polarity="constant", beta_deg=180.0, refocus_axis_deg=90.0, timing=None):
        if polarity not in ("constant", "alternate"):
            raise ValueError(f"polarity must be 'constant' or 'alternate', got {polarity!r}")
        self.n_echoes, self.TE_echo = int(n_echoes), float(TE)
        self.polarity, self.beta, self.refocus_axis = polarity, float(beta_deg), float(refocus_axis_deg)
        self.timing = None if timing is None else timing.relative()

    def te_min(self, spans, g):
        return self.n_echoes * self.TE_echo

    def n_t_of(self, n_t_per_echo):
        """The grid: ``n_t_per_echo`` samples per interval, every echo on a sample."""
        return self.n_echoes * int(n_t_per_echo) + 1

    def windows(self):
        """Gradient-off intervals over the train: each refocusing window, and the same dead time -- the larger of
        the lead-in and the readout tail -- on both sides of every echo, so the two halves of every interval
        carry the same gradient and every echo refocuses."""
        tm = self.timing
        if tm is None:
            return []
        d = max(tm.t_lead, tm.t_readout_pre_echo)
        w = []
        for k in range(self.n_echoes):
            c = (k + 0.5) * self.TE_echo
            w += [(k * self.TE_echo, k * self.TE_echo + d), (c - tm.t_refocus / 2.0, c + tm.t_refocus / 2.0),
                  ((k + 1) * self.TE_echo - d, (k + 1) * self.TE_echo)]
        return w

    def layout(self, spans, g, TE, dt, n_t):
        tm = self.timing
        schedule = RFSchedule([RFEvent(0.0, 90, 'Mz→Mxy', duration_s=_dur(tm, "t_excite"))] +
                              [RFEvent((k + 0.5) * self.TE_echo, self.beta, 'refocus', axis_deg=self.refocus_axis,
                                       duration_s=_dur(tm, "t_refocus"))
                               for k in range(self.n_echoes)])
        t = np.arange(n_t) * dt
        on = np.ones(n_t, bool)
        on[-1] = False                                                # the readout sample acts over nothing
        for a, b in self.windows():
            on &= ~((t >= a - _EPS_T) & (t <= b + _EPS_T))            # samples inside a window, as validate() reads it
        interval = np.minimum(np.floor(t / self.TE_echo + _EPS_T).astype(int), self.n_echoes - 1)
        pol = np.where(interval % 2 == 0, 1.0, -1.0) if self.polarity == "alternate" else np.ones(n_t)
        # one lobe per stretch, and a stretch never crosses an echo: each interval refocuses on its own
        key = np.where(on, pol * (interval + 1), 0.0)
        runs = []                                                     # (start, length, polarity) of each stretch
        i = 0
        while i < n_t:
            if key[i] == 0.0:
                i += 1
                continue
            j = i
            while j < n_t and key[j] == key[i]:
                j += 1
            runs.append(("at", i, float(np.sign(key[i])), j - i))
            i = j
        return schedule, [list(runs) for _ in spans]


# ── the driver ──────────────────────────────────────────────────────────────────────────────────────────────────

class _NoRoom(ValueError):
    """A block that does not fit whole where its layout puts it on this grid."""


class _RowBuild(ValueError):
    """Row ``row``'s block could not be built at its amplitude (its ramps longer than its lobes): the message is
    the shape's own."""

    def __init__(self, row, error):
        super().__init__(str(error))
        self.row = row


def _solve_b(build, b_target, g, slew):
    """The amplitude of each row whose build, scaled down to ``b_target``, plays within the slew: a bracketed solve.

    ``build(g)`` builds every row at the amplitudes ``g`` (the ramps made for them) and returns ``(built, b)``,
    ``b`` the numeric b of each row. A row's scale to its target is ``s = sqrt(b_target / b)``; a build with
    ``s <= 1 + _B_RTOL`` on every row may be returned scaled by ``s`` (its ramps were made for an amplitude at least
    the one it plays). Each row keeps a bracket: ``lo``, the largest amplitude seen whose b is below the target, and
    ``hi``, the smallest seen whose b reaches it (or that does not build). The step is the fixed-point update
    ``g s`` while it lies inside the bracket and at least halves ``|log s|``; otherwise the bracket is bisected (or,
    with no upper bound yet, the step is extrapolated ``g s^(2^k)`` until one is found). The solve ends when every
    row is settled (``|s - 1| < _B_RTOL``) or its bracket is narrower than ``_B_RTOL`` relative, at a build that
    scales down on every row; no iteration count decides it. A row whose bracket closes on an amplitude that does
    not build, with its b still below the target, is refused by name: that b is not playable at this timing and
    slew. Returns ``(built, g, s)``.
    """
    n_m = len(b_target)
    lo, hi = np.zeros(n_m), np.full(n_m, np.inf)
    hi_built = np.zeros(n_m, bool)                     # hi is a build that reaches the target (else: did not build)
    b_lo, why = np.zeros(n_m), [None] * n_m             # the b at lo; why hi did not build
    k = np.zeros(n_m, int)                               # extrapolation exponent of a row with no upper bound
    prev = np.full(n_m, np.inf)                          # |log s| of the row at the previous build
    good_g = None                                        # the amplitudes of the last build that built
    for _ in range(_B_BACKSTOP):
        try:
            built, b_num = build(g)
        except ValueError as e:
            row = getattr(e, "row", None)                # a row's own shape, or (TE, room) every row that rose
            if row is not None:
                blame = np.arange(n_m) == row
            else:
                blame = g > (good_g if good_g is not None else lo)
            if not np.any(blame & (g > lo)):
                raise                                    # not an amplitude the solve chose: the inputs' own error
            for m in np.flatnonzero(blame & (g < hi)):
                hi[m], hi_built[m], why[m] = g[m], False, str(e)
            g = np.where(blame, 0.5 * (lo + hi), g)
            continue
        good_g = g.copy()
        live = (b_target > 0) & (b_num > 0)
        s = np.where(live, np.sqrt(b_target / np.where(b_num > 0, b_num, 1.0)), 1.0)
        ok = s <= 1.0 + _B_RTOL
        settled = np.abs(s - 1.0) < _B_RTOL
        for m in range(n_m):                             # the brackets; the TE couples rows, so a bound may reopen
            if ok[m]:
                if g[m] <= lo[m]:
                    lo[m], b_lo[m] = 0.0, 0.0
                if g[m] <= hi[m]:
                    hi[m], hi_built[m] = g[m], True
            else:
                if hi_built[m] and g[m] >= hi[m]:
                    hi[m], hi_built[m] = np.inf, False
                if g[m] >= lo[m]:
                    lo[m], b_lo[m] = g[m], b_num[m]
        tight = np.isfinite(hi) & ((hi - lo) <= _B_RTOL * hi)
        if np.all(ok) and np.all(settled | tight):
            return built, g, s
        dead = ~ok & tight & ~hi_built                   # the target lies above every amplitude that builds
        if np.any(dead):
            m = int(np.flatnonzero(dead)[0])
            raise ValueError(f"b = {b_target[m]:.6g} s/m^2 (row {m}) cannot be played at this timing within the "
                             f"slew limit {slew:g} T/m/s: the largest amplitude that builds, {lo[m]:.6g} T/m, "
                             f"reaches b = {b_lo[m]:.6g} s/m^2, and above it {why[m]}")
        step = np.abs(np.log(s))
        nxt = g * s
        for m in range(n_m):
            if settled[m]:
                continue
            if tight[m]:
                nxt[m] = hi[m]                           # a closed bracket: play its upper end, which scales down
            elif not (lo[m] < nxt[m] < hi[m] and step[m] <= 0.5 * prev[m]):
                if np.isfinite(hi[m]):
                    nxt[m] = 0.5 * (lo[m] + hi[m])
                else:
                    k[m] += 1
                    nxt[m] = g[m] * s[m] ** (2.0 ** min(k[m], 6))
        prev = np.where(settled, prev, step)
        g = nxt
    raise ValueError(f"the amplitude for b = {b_target.tolist()} did not converge in {_B_BACKSTOP} builds "
                     f"(a backstop the bracketed solve should never reach)")


def _place(G, m, i0, block):
    n = block.shape[0]
    if i0 < 0 or i0 + n > G.shape[1] - 1:                             # the last sample is the readout: not a step
        raise _NoRoom(f"an encoding block of {n} samples at sample {i0} runs off the {G.shape[1]}-sample grid")
    G[m, i0:i0 + n] += block


def _peak_q(G_eff, dirs, dt):
    """``(n_m,)`` 1/m: each row's q, the largest ``|q(t)|`` its built effective gradient reaches along the row's unit
    direction, ``q(t) = gamma / (2 pi) * sum_{k <= t / dt} G_eff[k] . d * dt`` -- a pulsed pair's lobe area, one lobe's
    of an oscillating train, a quarter period's of a cosine, each as built."""
    q = np.zeros(G_eff.shape[0])
    for m in range(G_eff.shape[0]):
        norm = float(np.linalg.norm(dirs[m]))
        if norm == 0.0:
            continue
        run = np.cumsum(G_eff[m] @ (dirs[m] / norm)) * dt
        q[m] = float(np.abs(run).max()) * GAMMA / (2.0 * np.pi)
    return q


#: The most whole steps an automatic ``TE`` adds to the floor the blocks set, so that every block fits whole.
_ROOM_STEPS = 8


def _lobes_along(g):
    """The lobes of one row's gradient along its direction, ``g`` ``(n_t,)``: the maximal runs of non-zero samples of
    one sign, as ``[(i0, i1), ...]`` sample indices (``g[i0:i1]``)."""
    s = np.sign(g)
    out, i, n = [], 0, len(g)
    while i < n:
        if s[i] == 0:
            i += 1; continue
        j = i + 1
        while j < n and s[j] == s[i]:
            j += 1
        out.append((i, j)); i = j
    return out


def _half_amplitude_edges(g, i0, i1, dt, square):
    if square:
        return i0 * dt, i1 * dt
    sign = np.sign(g[i0])
    run = sign * g[i0:i1]
    h = 0.5 * run.max()
    above = np.flatnonzero(run >= h)
    up, dn = i0 + above[0], i0 + above[-1]
    before = sign * g[up - 1] if up > 0 else 0.0
    after = sign * g[dn + 1] if dn + 1 < len(g) else 0.0
    return ((up - 1 + (h - before) / (sign * g[up] - before)) * dt,
            (dn + (sign * g[dn] - h) / (sign * g[dn] - after)) * dt)


def pair_timings(G_eff, dirs, dt, *, square=False, require_pair=False):
    """Measure the first two lobes along each row's direction. Return the first lobe's half-amplitude
    width and the half-amplitude onset separation, in seconds. Square lobes use the edges of the held
    steps. With ``square=None``, detect square pairs by their constant within-lobe amplitudes.
    Ramped lobes use linear interpolation of signed samples through each half-peak crossing.
    Rows with no pair have NaN timings. With ``require_pair``, rows with additional lobes also have NaN timings.
    (:func:`assemble` then states such a row's DECLARED timing, never NaN; see ``_state_timings``.)
    """
    G_eff = np.asarray(G_eff, np.float64)
    n_m = G_eff.shape[0]
    width, sep = np.full(n_m, np.nan), np.full(n_m, np.nan)
    for m in range(n_m):
        norm = float(np.linalg.norm(dirs[m]))
        if norm == 0.0:
            continue
        g = G_eff[m] @ (np.asarray(dirs[m], np.float64) / norm)
        lobes = _lobes_along(g)
        if len(lobes) < 2 or (require_pair and len(lobes) != 2):
            continue
        first, second = lobes[:2]
        is_square = all(np.ptp(g[i0:i1]) == 0.0 for i0, i1 in (first, second)) if square is None else square
        u1, d1 = _half_amplitude_edges(g, *first, dt, is_square)
        u2, _ = _half_amplitude_edges(g, *second, dt, is_square)
        width[m] = (first[1] - first[0]) * dt if is_square else d1 - u1
        sep[m] = u2 - u1
    return width, sep


def _state_timings(fields, **built_timings):
    """Replace declared timings in the encoding with the BUILT ones and record differences in seconds, by field and row.

    A row with no built pair (b = 0, no lobes) states the built timing of the rows that share its DECLARED pulse (the same
    declared value of every timing given), so each declared pulse states one consistent value and a consumer that groups
    rows by their stated timings (the shell table) groups them as the declaration did. Among those siblings the value
    nearest their median is taken (an actual built value; ties to the lower row) and its row is recorded. Only when no
    row of that declaration was built is the declared value stated, by name. A stated scalar is never NaN."""
    declarations, adjustments = {}, []
    declared = {name: (None if fields.get(name) is None else
                       np.broadcast_to(np.asarray(fields[name], np.float64), np.shape(built)).copy())
                for name, built in built_timings.items()}
    given = [name for name in built_timings if declared[name] is not None]
    n = len(next(iter(built_timings.values()))) if built_timings else 0
    pulse = [tuple(float(declared[name][row]) for name in given) for row in range(n)]
    for name, built in built_timings.items():
        built = np.asarray(built, np.float64)
        stated = built.copy()
        fields[name] = stated
        if declared[name] is None:
            if not np.all(np.isfinite(built)):
                rows = np.flatnonzero(~np.isfinite(built)).tolist()
                raise ValueError(f"built timing {name!r} is not finite on rows {rows[:8]} and has no declaration to "
                                 f"state there: a builder must declare {name!r} for every row it builds it on")
            continue
        declarations[name] = declared[name].tolist()
        for row in range(n):
            requested, played = float(declared[name][row]), float(built[row])
            if not np.isfinite(played):
                siblings = [r for r in range(n) if r != row and pulse[r] == pulse[row] and np.isfinite(built[r])]
                if siblings:
                    vals = np.array([built[r] for r in siblings])
                    med = float(np.median(vals))
                    pick = min(siblings, key=lambda r: (abs(built[r] - med), r))
                    stated[row] = built[pick]
                    adjustments.append(dict(name=name, row=row, declared=requested, built=None, difference=None,
                                            stated=float(built[pick]), from_row=int(pick),
                                            note="no built pair: the built timing of a row of the same declared pulse stated"))
                else:
                    stated[row] = requested
                    adjustments.append(dict(name=name, row=row, declared=requested, built=None, difference=None,
                                            stated=requested,
                                            note="no built pair and no built row of this declared pulse: declared timing stated"))
                continue
            difference = played - requested
            if abs(difference) > _TIMING_ATOL:
                adjustments.append(dict(name=name, row=row, declared=requested, built=played, difference=float(difference)))
    return dict(timing_tolerance_s=_TIMING_ATOL, declared_timings=declarations, timing_adjustments=adjustments)


def _block_onset_separation(G, dirs, dt, bounds, square):
    sep = np.full(len(dirs), np.nan)
    for m, blocks in enumerate(bounds):
        onsets = []
        for start, stop in blocks:
            trace = G[m, start:stop] @ dirs[m]
            lobes = _lobes_along(trace)
            if lobes:
                onset, _ = _half_amplitude_edges(trace, *lobes[0], dt, square)
                onsets.append(start * dt + onset)
        if len(onsets) == 2:
            sep[m] = onsets[1] - onsets[0]
    return sep


def _pair_sum_sequence(G, rows, sign, dt, schedule, te, te_min, te_auto, *, family, build_spec, timing, slew, unrepresentable,
                       amplitudes=None, bounds=None):
    """The sequence of the sum of each group's rows (the pairs of one measurement), as a b-tensor encoding states it:
    the b of the played sum, the echo time (the floor, when TE was asked for), the unit z direction of a b-tensor waveform.

    With ``amplitudes`` (and the placement ``bounds`` of every row's blocks) the build record states each pair AS ASSEMBLED,
    each ``(n_measurements, n_pairs)``: the amplitude it was played at, the b of the samples it plays, and the time of its
    first sample (the start of the first block the plan placed for it, ramps and budget included)."""
    rows = np.asarray(rows, int)
    n_g = int(rows.max()) + 1
    total = np.zeros((n_g,) + G.shape[1:])
    for s, m in enumerate(rows):
        total[m] += G[s]
    played = np.asarray(total, np.float32)
    record: Any = None
    if amplitudes is not None:
        shape = (n_g, len(rows) // n_g)
        first = np.array([min(start for start, _ in blocks) for blocks in bounds], np.float64)
        record = dict(pair_gradient_strengths=np.asarray(amplitudes, np.float64).reshape(shape),
                      pair_bvalues=b_from_gradient(np.asarray(G, np.float32) * sign, dt).reshape(shape),
                      pair_starts_s=(first * dt).reshape(shape))
    try:
        with np.errstate(over="raise", invalid="raise"):
            b_out = b_from_gradient(played * sign, dt)
            enc = Encoding(bvalues=b_out, gradient_directions=np.tile([0., 0., 1.], (n_g, 1)), TE=np.full(n_g, te),
                           minimum_te=te if te_auto else te_min, te_auto=te_auto)
            seq = ScannerSequence(G=played, dt=dt, rf=schedule, timing=timing, family=family, encoding=enc,
                                  build_spec=build_spec, build_record=record)
            btensor = seq.btensor()
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError(unrepresentable) from exc
    if unrepresentable is not None and not (np.all(np.isfinite(btensor)) and np.all(np.isfinite(b_out))
                                            and np.isfinite(te)):
        raise ValueError(unrepresentable)
    if slew is not None:
        seq.check_slew(slew)
    return seq.validate()


def assemble(assembler, *, gradient_directions, span, bvalues=None, gradient_strengths=None, sample=None,
             fill=None, TE=None, n_t=1000, slew_rate=np.inf, family, build_spec, encoding=None, state_q=False,
             state_pair=False, timing=None, cuttable=True, grid_dt=None, rows=None, signed=False,
             unrepresentable=None, state_pairs=False):
    """Build a validated :class:`ScannerSequence` from an assembler and a shape.

    ``span(m, g)`` is row ``m``'s block duration at amplitude ``g``; ``sample(m, g, dt)`` its unit block, ``(n,)``
    along the row's direction or ``(n, 3)``; ``fill(m, g, dt, n)`` a unit block of ``n`` samples for an assembler
    that hands out stretches to fill (the echo train). Exactly one of ``bvalues`` / ``gradient_strengths`` sets
    the amplitude; ``encoding(g, TE, te_min)`` returns the family's extra ``Encoding`` fields, ``g`` the amplitude the ramps were
    built for; ``state_q`` states
    ``Encoding.qvalues``, the largest ``|q(t)|`` each row's built effective gradient reaches along its direction;
    ``cuttable=False`` declares a block that must be played whole: an explicit TE whose margin would cut it is
    refused by name (a sine is anti-palindromic, so cutting one end and mirroring the other breaks the pair);
    ``state_pair`` measures the built pair with :func:`pair_timings` and states it in
    ``Encoding.delta`` and ``Encoding.Delta`` as well as their built aliases.

    ``slew_rate`` is the limit the shapes' ramps were built for. When it is finite the returned sequence is
    checked against it (:meth:`ScannerSequence.check_slew`), and an automatic ``TE`` (``TE=None``, on an assembler
    whose grid is not fixed by its echoes) is the floor the blocks set extended by the fewest whole steps of the
    grid, ``TE = te_min (n_t - 1) / (n_t - 1 - k)``, at which every block is placed whole (a ramped block keeps
    every sample inside its span, so it can be one step longer than the floor's room); ``Encoding.minimum_te``
    is that floor.

    With ``bvalues`` the amplitude is solved by a bracketed, convergent solve (:func:`_solve_b`: until the b-scale
    is within ``_B_RTOL`` of 1, or the bracket is that narrow) and the sequence returned is a build whose final
    scale to the target b does not exceed ``1 + _B_RTOL`` on any row, scaled: its ramps were made for an amplitude
    at least the one it plays, so it holds the slew, and its b is the target. ``Encoding`` states that build's
    ramps. A b above what the timing can play within the slew is refused by name.

    ``grid_dt`` fixes the sample step instead of ``n_t``: TE is a whole number of steps (the floor the blocks set,
    rounded up, or the whole multiple of ``grid_dt`` that was asked for). ``signed`` allows negative amplitudes
    (the shape's ramps follow ``|g|``). ``rows`` (one group index per row, for :class:`SpinEchoPairs`) says that
    the rows are pairs of ONE measurement each: the sequence returned sums every group's pairs and states the
    b-tensor encoding of the sum (its b, TE and directions only: the timings and amplitude of one pair
    are not one number for several), as a precomputed b-tensor waveform is; a b or TE that is not a finite
    float64 number is refused with ``unrepresentable``; ``state_pairs`` adds each pair as assembled to ``build_record``: the
    amplitude it was played at, the b of its samples and the time of its first sample.
    """
    dirs = np.asarray(gradient_directions, dtype=np.float64)
    if dirs.ndim == 1:
        dirs = dirs[None]
    n_m = dirs.shape[0]
    if bvalues is not None and gradient_strengths is not None:
        raise ValueError("give bvalues= or gradient_strengths=, not both")
    slew, square = resolve_slew(slew_rate)
    b_target = None if bvalues is None else np.broadcast_to(np.asarray(bvalues, np.float64), (n_m,)).copy()
    if b_target is not None and np.any(b_target < 0):
        raise ValueError("bvalues must be non-negative")
    if gradient_strengths is not None:
        g = np.broadcast_to(np.asarray(gradient_strengths, np.float64), (n_m,)).copy()
        if np.any(g < 0) and not signed:
            raise ValueError("gradient_strengths must be non-negative")
    else:
        g = np.zeros(n_m)                                             # the square unit shape seeds the iteration

    state_block = family == "ogse"

    def _lay(g, amp, te, n, whole):
        dt = te / (n - 1) if grid_dt is None else grid_dt
        schedule, placements = assembler.layout(spans_of(g), g, te, dt, n)
        G = np.zeros((n_m, n, 3), dtype=np.float64)
        bounds = [[] for _ in range(n_m)]
        for m in range(n_m):
            truncated_end = None  # (cap, capped block) from a same-row "end" placement that a following
                                   # "start" at the SAME cap mirrors, rather than slicing independently
                                   # (dmipy-replay#645 -- see the note below)
            for kind, where, factor, *rest in placements[m]:
                try:
                    blk = fill(m, g[m], dt, rest[0]) if kind == "at" else sample(m, g[m], dt)
                except _RowBuild:
                    raise
                except _SineGrid as e:
                    raise _RowBuild(m, f"{e}{_whole_step_advice(e, g, te, n)}") from e
                except ValueError as e:
                    raise _RowBuild(m, e) from e
                blk = np.asarray(blk, dtype=np.float64)
                if blk.ndim == 1:
                    blk = blk[:, None] * dirs[m]
                cap = rest[0] if kind != "at" and rest else None            # dmipy-replay#645: margin-safe length
                if cap is not None and cap < blk.shape[0]:
                    if not cuttable and not whole and assembler.truncates_to_margin:
                        raise ValueError(f"row {m}: a block of {blk.shape[0]} samples that must be played whole has "
                                         f"room for only {cap} between the budget's lead-in and readout tail, and "
                                         f"cutting it would break the pair's zero moment and sign reversal: give a TE "
                                         f"that leaves room for the whole block, or no timing budget")
                    if whole or not assembler.truncates_to_margin:
                        raise _NoRoom(f"row {m}: an encoding block of {blk.shape[0]} samples has room for {cap} "
                                      f"between the budget's lead-in and readout tail")
                    if cap < 1:
                        raise ValueError(f"row {m}: the budget's lead-in / readout-tail margin leaves no room "
                                         f"on the grid (dt = {dt*1e3:.4f} ms) for this encoding block")
                    if kind == "end":
                        blk = blk[-cap:]                                    # drop the half farther from the 180
                        truncated_end = (cap, blk)
                    elif truncated_end is not None and truncated_end[0] == cap:
                        # The SAME shape, independently sampled, would be sliced from its OTHER end here
                        # (`blk[:cap]`) -- correct for which half stays nearest the 180, but the raw shape need
                        # not be palindromic at this (span, dt), so that independent slice's sum need not equal
                        # the paired "end" block's, breaking q(TE) = 0 by exactly this kind of margin
                        # truncation. The exact time-reverse of the paired block has the identical sum (and
                        # values) by construction, so mirroring it instead keeps the cancellation exact.
                        blk = truncated_end[1][::-1]
                    else:
                        blk = blk[:cap]
                elif kind == "end":
                    truncated_end = None
                if kind == "at":
                    i0 = int(where)
                elif kind == "start":
                    i0 = _first_step_at(where, dt)
                else:
                    i0 = _steps_before(where, dt) - blk.shape[0]
                _place(G, m, i0, factor * amp[m] * blk)
                bounds[m].append((i0, i0 + len(blk)))
        sign = schedule.step_sign(np.arange(n) * dt)[None, :, None]
        return G, dt, schedule, sign, bounds

    def spans_of(g):
        return np.array([float(span(m, g[m])) for m in range(n_m)])

    def _whole_step_advice(refused, g, te, n):
        """The tail of a refused sine's message: the whole-step condition it failed and the smallest larger ``n_t`` that
        meets it for every row, by arithmetic alone (see :func:`whole_step_n_t`). It checks nothing else: slew, the
        b-value and the block's placement are tested when the call is made with that ``n_t``."""
        spans = refused.block_spans
        if spans is None or not all(math.isfinite(x) for x in (te, *spans)):
            return ""
        spans = [x for x in spans if x > 0]
        start = int(n_t)
        fixed = TE is not None or square or hasattr(assembler, "n_t_of")
        condition = ("; the condition: every sine block must be a whole number (at least two) of steps of "
                     "dt = TE / (n_t - 1)")
        if fixed:
            steps_of = (lambda c: int(assembler.n_t_of(c)) - 1) if hasattr(assembler, "n_t_of") else (lambda c: c - 1)
            found = whole_step_n_t(spans, te, start, steps_of)
            where = f"at this TE (TE = {te*1e3:.6f} ms)"
        else:
            te_min = assembler.te_min(spans_of(g), g)
            found = whole_step_n_t(spans, te_min, start, lambda c: c - 1, room=_ROOM_STEPS)
            where = f"at TE = {te_min*1e3:.6f} ms, or up to {_ROOM_STEPS} steps' dead time above it"
        stop = _n_t_search_stop(start)
        if found is None:
            return (f"{condition}. No n_t from {start + 1} to {stop} makes every sine block whole {where}: give a TE "
                    f"for which the blocks are whole numbers of steps")
        return (f"{condition}. n_t={found} makes every sine block whole {where}; other limits (slew, b-value, "
                f"placement) are checked when you build")

    def _build(g, amp):
        te_min = assembler.te_min(spans_of(g), g)
        if unrepresentable is not None and not math.isfinite(te_min):
            raise ValueError(unrepresentable)
        te = te_min if TE is None else float(TE)
        if te < te_min - _EPS_T:
            raise ValueError(f"TE = {te*1e3:.3f} ms is below the {te_min*1e3:.3f} ms this encoding needs "
                             f"(its blocks, their gap and the pulse / readout windows)")
        if grid_dt is not None:
            steps = _first_step_at(te, grid_dt)
            if TE is not None and abs(te / grid_dt - round(te / grid_dt)) > _EPS_T * max(1.0, steps):
                raise ValueError(f"TE = {te*1e3:.6f} ms must be a whole multiple of dt = {grid_dt*1e3:.6f} ms")
            return (*_lay(g, amp, steps * grid_dt, steps + 1, whole=False), steps * grid_dt, te_min)
        n = int(n_t) if not hasattr(assembler, "n_t_of") else assembler.n_t_of(n_t)
        if TE is not None or square or hasattr(assembler, "n_t_of"):
            return (*_lay(g, amp, te, n, whole=False), te, te_min)
        for k in range(min(_ROOM_STEPS, n - 3) + 1):
            te_k = te_min if k == 0 else te_min * (n - 1) / (n - 1 - k)
            try:
                return (*_lay(g, amp, te_k, n, whole=True), te_k, te_min)
            except _NoRoom as e:
                last = e
        raise ValueError(f"the encoding blocks do not fit whole on the {n}-sample grid within {_ROOM_STEPS} steps "
                         f"of TE = {te_min*1e3:.4f} ms ({last}): give TE, or a finer grid (n_t)")

    if b_target is None:
        G, dt, schedule, sign, bounds, te, te_min = _build(g, g)
        g_ramp = g
    else:
        G, dt, schedule, sign, bounds, te, te_min = _build(np.zeros(n_m), np.ones(n_m))   # square unit blocks seed the amplitude
        b_unit = b_from_gradient(G * sign, dt)
        g = np.where((b_target > 0) & (b_unit > 0), np.sqrt(b_target / np.where(b_unit > 0, b_unit, 1.0)), 0.0)
        # The ramps follow the amplitude. The declared b IS the numeric b of the effective gradient the walk
        # integrates, so the sequence returned is a build scaled to the target b, one whose scale does not raise
        # any row above the amplitude its ramps were made for (a ramp of g / slew played at a higher amplitude
        # would step faster than the slew). Where the solve settles it is the settled build; where a block's
        # sample count or the automatic TE jumps between two amplitudes it is the upper end of the closed
        # bracket, which scales down (:func:`_solve_b`).
        def _build_b(g):
            built = _build(g, g)
            return built, b_from_gradient(built[0] * built[3], built[1])

        kept = _solve_b(_build_b, b_target, g, slew)
        (G, dt, schedule, sign, bounds, te, te_min), g_ramp, scale = kept
        G = G * scale[:, None, None]
        g = g_ramp * scale
    if rows is not None:
        seq = _pair_sum_sequence(G, rows, sign, dt, schedule, te, te_min, TE is None, family=family, build_spec=build_spec,
                                  timing=assembler.timing, slew=None if square else slew, unrepresentable=unrepresentable,
                                  amplitudes=g if state_pairs else None, bounds=bounds)
        return (seq if timing is None else timing.place(seq, whole_steps=True)).validate()
    b_out = b_from_gradient(G * sign, dt) if b_target is None else b_target
    extra = {} if encoding is None else dict(encoding(g_ramp, te, te_min))     # the ramps as played: g_ramp / slew
    q = _peak_q(G * sign, dirs, dt) if state_q else None
    record = None
    if state_pair:
        stored = np.asarray(G, np.float32).astype(np.float64)           # the samples the sequence holds (float32)
        width, separation = pair_timings(stored * sign, dirs, dt, square=True if square else None)
        record = _state_timings(extra, delta=width, Delta=separation)
        extra.update(delta_built=extra["delta"], Delta_built=extra["Delta"])
    elif state_block:
        separation = _block_onset_separation(G.astype(np.float32), dirs, dt, bounds, square)
        record = _state_timings(extra, Delta=separation)
    enc = Encoding(bvalues=b_out, gradient_directions=dirs, TE=np.full(n_m, te), qvalues=q, gradient_strengths=g,
                   minimum_te=te_min, te_auto=TE is None, **extra)
    seq = ScannerSequence(G=G, dt=dt, rf=schedule, timing=None if timing is None else timing.relative(), family=family, encoding=enc,
                          build_spec=build_spec, build_record=record)
    if timing is not None:
        seq = timing.place(seq, whole_steps=grid_dt is not None or hasattr(assembler, "n_t_of"))
    if not square:
        seq.check_slew(slew)
    return seq.validate()
