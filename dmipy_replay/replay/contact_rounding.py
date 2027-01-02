"""What the storage of wall contact does to a read, foretold from the file, and the part of it that can be taken out.

A walker's contact is stored as two exact ends and ``K`` sine bands in few bits. A read weighs the walker by ``exp(c . beta)``, ``beta`` its
bands and ``c_k`` the gate's share of band ``k`` times ``rho / D``. Rounding moves ``beta_k`` by an unknown amount of known size, and the mean of an
exponential of such a shift is too bright: by the factor ``exp(s / 2)``, ``s`` the sum of ``c_k^2`` times the mean square of the shift.

* a stored number is off by up to half a step, ``step^2 / 12`` in the mean square;
* a stored ZERO is off by the whole band. Its mean square is what is left when everything stored is taken from what the band holds;
* a band beyond the stored ones is missing whole. What a band holds follows from the surface: a walker at a smooth wall is back there a time
  ``tau`` later with the density ``1 / sqrt(pi D tau)``, so ``<beta_k^2> = (S / V) D^(3/2) sqrt(2) omega_k^(-5/2)``, and ``(S / V) D`` is the mean
  contact in the file over its time.

The first two are taken out. What is left is stated: half of the plain amount (every number off by ``step^2 / 12``), three times the noise of the
shifts, the missing bands, and the walk's own step at the wall. The half was fixed on walks between plates, in tubes, balls, rings and outside packed
cylinders at 3 to 9 bits, and then held on 1,800 reads of new ones."""
import json
from typing import NamedTuple

import numpy as np

#: the share of the plain amount that is stated as left over after the taking out
LEFT_SHARE = 0.5
#: how many standard deviations of the shifts' noise are stated
NOISE = 3.0
#: what a walk of step dt leaves at walls that take signal: see :func:`left_by_the_step`
STEP_SHARES = 1.6, 0.75
#: our walks take steps of two lengths: the mean cube of the length, over the cube of its root mean square
STEP_CUBED = 1.2161
#: the variance of the squared length of a step, over the square of its mean
STEP_SPREAD = 2.0 / 3.0
#: how far the two sums of a header may stand apart beside their own noise; and, below so many steps a block, how far their number may be from a whole one
SUMS_AGREE, FEW_STEPS, NEAR_WHOLE = 0.03, 5, 0.1
#: said of a read whose file does not settle the step of its walk
LONGEST_STEP = "the walk's step is taken to be a whole block, the longest it can be: the sums in the header do not settle it"
#: a signal is never said to be closer than this
FLOOR = 1e-5
#: the missing bands are added up one by one to this many times the stored ones, and by their mean beyond
_TAIL = 8


def left_by_the_step(rho_over_D, rate, seconds, signal, step_s, D):
    """How much too bright a wall is read for the walk's step ``dt``, at most: of the signal ``S`` that the walls left after ``t`` of contact,

        rho (S / V) dt S |ln S| (1.6 + 0.75 / ((S / V) sqrt(D t))),

    ``(S / V) D`` the mean contact over its time (``rate``, m/s). A contact counted step by step spreads less than the true one. Held at every moment between plates,
    in a tube and in a ball, ``rho a / D`` from 0.1 to 10 and steps of 0.15 to 0.6 of ``a``, against the exact signal; the error was at most 0.95 of this."""
    if not (step_s > 0 and seconds > 0 and 0 < signal < 1):
        return 0.0
    of_the_loss, at_first = STEP_SHARES
    return float(abs(rho_over_D) * step_s * -signal * np.log(signal) * (of_the_loss * max(rate, 0.0) + at_first * D / np.sqrt(D * seconds)))


class ContactError(NamedTuple):
    """Of a read: ``exponent`` ``(n_w,)``, to be taken from the log-weight (zero where nothing is taken out), the signal ``taken_out`` with it, and the
    ``error`` stated for the signal of any gradient."""
    exponent: np.ndarray
    taken_out: float
    error: float


def _gate_edges(gate, dt, T, t0):
    """``(times, falls)``: where the gate changes inside the window, in seconds from its start, and by how much it falls there."""
    from .compression import _window_pieces

    held, lo, hi, _ = _window_pieces(np.asarray(gate, np.float64).reshape(1, -1, 1)[:, :-1], dt, T, float(t0))
    held = held[0, :, 0]
    times, falls = np.concatenate([lo, hi]), np.concatenate([-held, held])
    times, where = np.unique(times, return_inverse=True)
    falls = np.bincount(where.ravel(), falls)
    keep = np.abs(falls) > 1e-12
    return times[keep], falls[keep]


def _shares(edges, T, k):
    """The gate's share of the sine bands ``k``: ``int chi d(s_k)``."""
    times, falls = edges
    return np.sqrt(2.0 / T) * (falls @ np.sin(np.multiply.outer(times, np.pi * k / T)))


def _mean_squares(arrays, chan, holds):
    """Per walker and band ``(the mean square of a rounding step, that of the error of the value as stored)``: a stored zero is no rounded value, and what it may hold follows
    from what the band ``holds`` in the mean."""
    from .compression import band_scales, bridge_bands
    bands = bridge_bands(arrays, chan)
    step, zero = band_scales(arrays, "blt_band_scale", len(bands)) ** 2 / 12.0, bands == 0.0
    mean_square = step.copy()
    block = np.asarray(arrays["band_block"]) if "band_block" in arrays else np.zeros(len(bands), np.int64)
    for which in np.unique(block):
        rows = block == which
        zeros = zero[rows].sum(axis=0)
        stored = (bands[rows] ** 2 + np.where(zero[rows], 0.0, step[rows])).sum(axis=0)
        left = (rows.sum() * holds - stored) / np.maximum(zeros, 1)
        mean_square[rows] = np.where(zero[rows], np.clip(left, 0.0, step[rows]), step[rows])
    return step, mean_square


class ContactRounding:
    """The storage error of the contact of one acquisition, kept so that any pair of relaxivities is read from it: the walkers' mean squares of the
    shifts for the transverse gate, the stored periods' gate and their product."""

    def __init__(self, n_w, D, step_s):
        self.D, self.step_s, self.step_note = float(D), step_s, None
        self.taken, self.plain = np.zeros((3, n_w)), np.zeros((3, n_w))
        self.missing = np.zeros(3)
        self.met, self.span, self.open = 0.0, 0.0, np.zeros(2)

    def add_window(self, arrays, chan, T, t0, gates, dt_gate):
        """Add a stored window: ``gates`` the transverse gate and that of the stored periods, samples held on ``dt_gate``."""
        from .compression import _decoded_once, c2_bands_K

        edges = [_gate_edges(gate, dt_gate, T, t0) for gate in gates]
        K = c2_bands_K(arrays, chan)
        contact = float((np.asarray(arrays["blt_start"], np.float64) - np.asarray(arrays["blt_endpoint"], np.float64)).mean())
        rate = contact / T
        self.met, self.span = self.met + contact, self.span + T
        self.open += [float(times @ falls) for times, falls in edges]                 # a gate that rises by 1 at t1 falls by -1 there: open t2 - t1
        k = np.arange(1, _TAIL * K + 1)
        holds = max(rate, 0.0) * np.sqrt(self.D) * np.sqrt(2.0) * (np.pi * k / T) ** -2.5
        a, b = (_shares(e, T, k) for e in edges)
        beyond = max(rate, 0.0) * np.sqrt(2.0 * self.D) * (np.pi / T) ** -2.5 * (k[-1] + 0.5) ** -1.5 / 1.5 / T
        for i, (x, y, both) in enumerate(((a, a, (edges[0][1] ** 2).sum()), (b, b, (edges[1][1] ** 2).sum()), (a, b, _shared(*edges)))):
            self.missing[i] += float((holds[K:] * x[K:] * y[K:]).sum()) + beyond * both
        if "blt_bridge_dst" in arrays:
            return                                                    # stored as floats: no step
        # the gate has no part in them, so they are found once for all the echo times of a pack
        step, mean_square = _decoded_once(arrays, "contact_rounding", (json.dumps(chan, sort_keys=True, default=str), float(T), self.D), ("blt",),
                                          lambda: _mean_squares(arrays, chan, holds[:K]))
        for i, share in enumerate((a[:K] ** 2, b[:K] ** 2, a[:K] * b[:K])):
            if share.any():                                           # no period is stored in an echo or a free decay
                self.plain[i] += step @ share
                self.taken[i] += mean_square @ share

    def read(self, rho2_over_D, rho1_over_D, w, logw):
        """The :class:`ContactError` of a read at two relaxivities, of walkers of weight ``w`` and log-weight ``logw`` as read from the file."""
        found, as_it_is = self._both(rho2_over_D, rho1_over_D, w, logw)
        if not found.error < found.taken_out:
            found = ContactError(np.zeros(w.size), 0.0, as_it_is)
        if found.error >= 1.0:
            raise ValueError(f"contact_rounding_too_coarse: at rho / D = {max(abs(rho2_over_D), abs(rho1_over_D)):.4g} 1/m the rounding of the stored "
                             f"contact may cost the signal {found.error:.3g}, more than there is: this pack's contact is stored too coarsely for such a wall")
        return found

    def as_it_is(self, rho2_over_D, w, logw):
        """The error stated for a read with nothing taken out."""
        return self._both(rho2_over_D, 0.0, w, logw)[1]

    def _both(self, rho2_over_D, rho1_over_D, w, logw):
        """``(the ContactError with the rounding taken out, the error stated without)``."""
        form = np.array([rho2_over_D ** 2, rho1_over_D ** 2, 2.0 * rho2_over_D * rho1_over_D])
        taken, plain, missing = (np.maximum(form @ x, 0.0) for x in (self.taken, self.plain, self.missing))
        total = w.sum()
        if not total > 0:
            return ContactError(np.zeros(w.size), 0.0, float("nan")), float("nan")
        weight = np.exp(logw)
        out = weight * np.exp(-taken / 2.0)
        as_read, without = float(w @ weight / total), float(w @ out / total)
        plainly = as_read - float(w @ (weight * np.exp(-plain / 2.0)) / total)
        step = left_by_the_step(max(abs(rho2_over_D), abs(rho1_over_D)), self.met / self.span,
                                float(self.open @ (np.abs([rho2_over_D, rho1_over_D]) > 0)), without, self.step_s, self.D)
        others = float(NOISE * (np.sqrt(w @ plain / total) + np.sqrt(missing)) * np.sqrt(w ** 2 @ out ** 2) / total + missing / 2.0 * without
                       + step + FLOOR)
        return ContactError(taken / 2.0, as_read - without, LEFT_SHARE * plainly + others), plainly + others


def _shared(first, second):
    """The sum over the edges two gates have in common of the product of their falls."""
    at = dict(zip(np.round(first[0], 15).tolist(), first[1].tolist()))
    return sum(at[t] * fall for t, fall in zip(np.round(second[0], 15).tolist(), second[1].tolist()) if t in at)


def walk_step(walk_params, rate, D):
    """``(step, note)``: the step (s) a walk's contact was counted at, 0 where it was counted exactly between steps, None where the header states no block of
    steps; ``note`` is :data:`LONGEST_STEP` where the file does not settle it and a whole block is taken, and no step is longer than that.

    No header names the step, but it states two sums over all steps (``walk_params.qv``). A step of length ``h`` from an even start leaves ``2 (u - z)`` of contact
    where it would go ``u - z`` through the wall, so the mean squared contact over the mean contact is :data:`STEP_CUBED` ``h``, at any wall. ``rate``: the mean
    contact over its time (m/s). And a wall that only reflects takes half of that squared contact from the sum of squared displacements, all three axes together
    (``STEP_CUBED / 4 h S / V`` of free water's sum along ONE axis, ``2 D t``, is taken across it). The step is believed where the two sums agree, which they do
    not at walls that leak or hold water; and, where a block holds only a few steps, where their number is whole."""
    block = walk_params.get("block") or {}
    if walk_params.get("contact") == "exact":
        return 0.0, None
    if "h" not in block:
        return None, None
    whole, sums, duration = float(block["h"]), walk_params.get("qv") or {}, walk_params.get("T_max")
    squared, moved = sums.get("local_time"), sums.get("positions")
    if squared and moved and duration and rate > 0:
        squared, duration = float(squared), float(duration)
        free = 6.0 * D * duration
        step = (squared / (STEP_CUBED * rate * duration)) ** 2 / (6.0 * D)
        walkers = walk_params.get("n_walkers")
        noise = free * np.sqrt(STEP_SPREAD * step / duration / walkers) if walkers else 0.0
        if abs(squared / 2.0 - (free - float(np.sum(moved)))) <= SUMS_AGREE * squared / 2.0 + NOISE * noise:
            step = whole_steps(whole, step)
            if step is not None:
                return step, None
    return whole, LONGEST_STEP


def whole_steps(block, step):
    """``step`` where a block holds :data:`FEW_STEPS` of it or more; the nearest whole share of the block where it holds fewer, None where none is near."""
    count = block / step
    if count >= FEW_STEPS:
        return step
    nearest = max(round(count), 1)
    return block / nearest if abs(count - nearest) <= NEAR_WHOLE else None


def of_acquisition(windows, chan, gate_wf, n_w, D, walk_params):
    """The :class:`ContactRounding` of an acquisition, or None where the contact is not stored as sine bands or the walk states no step."""
    from . import contact_sum

    if contact_sum.is_contact_sum(chan) or D is None or walk_step(walk_params, 0.0, D)[0] is None:
        return None
    chi, active, dt = gate_wf
    found = ContactRounding(n_w, D, 0.0)
    for seg, t0, T in windows:
        found.add_window(seg.arrays, chan, T, t0, (chi, np.clip(active - chi, 0.0, None)), dt)
    found.step_s, found.step_note = walk_step(walk_params, found.met / found.span, D)
    return found


#: walls looked at for every doubling, and how far below the first one tried
_TO_A_DOUBLING, _DOUBLINGS_BELOW = 12, 10


def stated_over_walks(pack, *, moments=24):
    """``error(rho_over_D)``: the largest error stated for reads from the start of the walk to any of ``moments`` ends, with nothing taken out; or None where the
    contact is not stored as sine bands. Half of the ends are spread evenly over the walk and half towards its start."""
    from . import contact_sum
    from .replay import _gated_contact

    chan = ((pack.meta.get("compression") or {}).get("channels") or {}).get("boundary_local_time")
    if chan is None or contact_sum.is_contact_sum(chan) or not pack.has_surface:
        return None
    windows, w = list(pack._windows()), np.asarray(pack.spin_weights, np.float64)
    duration, D = windows[-1][1] + windows[-1][2], pack.diffusivity
    if D is None:
        raise ValueError("the largest wall is stated as rho / D, and this pack records no diffusivity of its walk")
    half = moments // 2
    reads = []
    for end in np.unique(np.concatenate([duration * np.arange(1, half + 1) / half, duration * np.geomspace(1e-3, 1, half)])):
        gate_wf = (np.array([1.0, 0.0]), np.array([1.0, 0.0]), float(end))
        reached = [x for x in windows if x[1] < end * (1 - 1e-12)]
        stored = of_acquisition(reached, chan, gate_wf, len(w), D, pack.meta["walk_params"])
        if stored is None:
            return None
        reads.append((stored, sum(_gated_contact(reached, gate_wf, j, 1.0, chan) for j in range(len(reached)))))
    return lambda rate: max(stored.as_it_is(rate, w, rate * contact) for stored, contact in reads)


def largest_wall(pack, error, *, moments=24):
    """The largest ``rho / D`` (1/m) up to which EVERY wall is read within ``error`` of the signal WITH NOTHING TAKEN OUT (:func:`stated_over_walks`): the number a
    header states for readers that do not take it out. ``None`` where the contact is not stored as sine bands, 0 where no wall is.

    The error is one of the signal, so at any moment it rises with the wall and falls again when little signal is left. So every wall is looked at on an
    even grid in the logarithm, :data:`_TO_A_DOUBLING` to a doubling, and the FIRST that fails ends the search."""
    from .features import refuse_unkept_contact

    try:
        refuse_unkept_contact(pack.meta)
    except ValueError:
        return 0.0                                                    # the file says itself that it kept no wall's contact whole
    stated = stated_over_walks(pack, moments=moments)
    if stated is None:
        return None
    met = sum(float(np.average(np.asarray(seg.arrays["blt_start"], np.float64) - np.asarray(seg.arrays["blt_endpoint"], np.float64),
                               weights=pack.spin_weights)) for seg, _, _ in pack._windows())
    return _first_failure(stated, error, 2.0 ** -_DOUBLINGS_BELOW / met)


def _first_failure(stated, error, start):
    """The largest value below the first at which ``stated`` is above ``error``, on a grid from ``start`` up; 0 where it is there already."""
    low = 0.0
    for i in range(_TO_A_DOUBLING * (_DOUBLINGS_BELOW + 40)):
        high = start * 2.0 ** (i / _TO_A_DOUBLING)
        if not stated(high) <= error:
            break
        low = high
    else:
        return low
    if low == 0.0:
        return 0.0
    for _ in range(20):
        middle = (low + high) / 2
        low, high = (middle, high) if stated(middle) <= error else (low, middle)
    return low
