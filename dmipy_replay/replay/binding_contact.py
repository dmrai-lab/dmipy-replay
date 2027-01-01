"""Reversible binding driven by first crossings of the stored contact bridge."""

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from .binding import _physical_events, _uniforms
from .compression import bridge_bands
from .events import EventList


# Resolve the projected contact curve on 192 intervals per stored sine band.
_SAMPLES_PER_BAND = 192
#: walkers drawn together, and the values of curves held at once
_WALKERS_A_BLOCK, _CURVE_VALUES = 128, 1 << 18


@dataclass(frozen=True)
class _ContactBridge:
    origin: float
    duration: float
    base: np.ndarray
    slope: np.ndarray
    bands: np.ndarray

    @cached_property
    def grid(self):
        return np.linspace(0, 1, _SAMPLES_PER_BAND * max(1, self.bands.shape[1]) + 1)

    def monotone(self, rows):
        """The nearest growing curve, half way between the largest value so far and the smallest to come, at most the window's own
        end. It may begin a little below the window's start: the stored bands waver by their rounding, up as often as down,
        and cutting the dips there would leave the rises as contact of water that has met no wall yet."""
        intervals, K = self.grid.size - 1, self.bands.shape[1]
        out = np.empty((rows.size, self.grid.size))
        spectrum, whole, highest = np.zeros(K + 1, np.complex128), np.empty(2 * intervals), np.empty(self.grid.size)   # kept from walker to walker: fresh memory would cost more than the transform
        for curve, row in zip(out, rows):
            # The imaginary half-spectrum yields the sine series on the grid.
            spectrum[1:].imag = -0.5 * self.bands[row]
            sampled = np.fft.irfft(spectrum, n=2 * intervals, norm="forward", out=whole)[:self.grid.size]
            np.multiply(self.slope[row], self.grid, out=curve)
            curve += self.base[row]
            sampled += curve
            sampled[0], sampled[-1] = self.base[row], self.end[row]
            np.maximum.accumulate(sampled, out=highest)
            np.minimum.accumulate(sampled[::-1], out=sampled[::-1])
            np.add(highest, sampled, out=curve)
            curve *= 0.5
            np.minimum(curve, self.end[row], out=curve)
        return out

    @cached_property
    def end(self):
        """Each walker's contact at the window's end, where the curve is exact."""
        return self.base + self.slope

    def first_crossings(self, contact, rows, level, start, stop):
        """Invert the monotone, piecewise-linear contact from the last stored instant."""
        grid = self.grid
        hits = np.full(rows.size, np.inf)
        for i in np.flatnonzero(level <= contact[rows, -1]):
            curve = contact[rows[i]]
            right = np.searchsorted(curve, level[i])
            if right == 0:
                hits[i] = self.origin
                continue
            left = right - 1
            fraction = (level[i] - curve[left]) / (curve[right] - curve[left])
            hits[i] = self.origin + self.duration * (grid[left] + fraction * (grid[right] - grid[left]))
        hits = np.maximum(hits, start)
        return np.where(hits <= stop, hits, np.inf)


def contact_bridges(windows, n_walkers, acquisition_end):
    """Stitch window-local C2 contact increments into positive cumulative local time."""
    base = np.zeros(n_walkers)
    bridges = []
    for pack, origin, duration in windows:
        if origin >= acquisition_end:
            break
        ch = (pack.meta.get("compression") or {}).get("channels") or {}
        if not pack.has_surface:
            raise ValueError("binding_contact_absent: binding needs the boundary local time channel")
        meta = ch.get("boundary_local_time") or {}
        slope = (np.asarray(pack.arrays["blt_start"], np.float64)
                 - np.asarray(pack.arrays["blt_endpoint"], np.float64))
        bands = -bridge_bands(pack.arrays, meta) * np.sqrt(2 / duration)
        if np.any(~np.isfinite(slope) | (slope < 0)) or not np.all(np.isfinite(bands)):
            raise ValueError("binding_contact_invalid: non-finite contact bridge or decreasing window endpoints")
        bridges.append(_ContactBridge(origin, duration, base, slope, bands))
        base = base + slope
    return bridges


def of_walkers(bridges, rows):
    """The same contact, of the walkers ``rows`` only."""
    return [replace(b, base=b.base[rows], slope=b.slope[rows], bands=b.bands[rows]) for b in bridges]


def _walker_blocks(bridges, n_walkers, block_size=None):
    """The walkers in blocks: as many as are held at once in every other array of the draw."""
    size = _WALKERS_A_BLOCK if block_size is None else block_size
    for begin in range(0, n_walkers, size):
        yield np.arange(begin, min(begin + size, n_walkers))


def _curves(bridge, walkers):
    """``(places in walkers, their curves)``, as many at once as fit the budget. A curve costs a transform over the whole window:
    ask only for walkers whose level is crossed in it, which the exact ends of the window tell."""
    size = max(1, _CURVE_VALUES // bridge.grid.size)
    for begin in range(0, walkers.size, size):
        part = np.arange(begin, min(begin + size, walkers.size))
        yield part, bridge.monotone(walkers[part])


def _not_before(bridges, walkers, level):
    """Whether the level is above every end of the windows before."""
    return np.all([level > bridge.end[walkers] for bridge in bridges], axis=0) if bridges else np.ones(walkers.size, bool)


def bound_start(bridges, n_walkers, window, *, D, K, seed, places=None):
    """Draw starting points with respect to the local-time measure of [0, window]. ``places`` as in :func:`binding_events`."""
    places = np.arange(n_walkers) if places is None else places
    if D is None or not np.isfinite(D) or D <= 0:
        raise ValueError("binding_diffusivity_missing: binding needs a positive stored diffusivity")
    relevant = [bridge for bridge in bridges if bridge.origin < window]
    last = relevant[-1]
    fraction = (window - last.origin) / last.duration
    x = fraction * (last.grid.size - 1)
    left = min(int(x), last.grid.size - 2)
    increment = np.empty(n_walkers)
    levels = np.empty(n_walkers)
    origins = np.empty(n_walkers)
    for walkers in _walker_blocks(relevant, n_walkers):
        draw, _, _ = _uniforms(seed, places[walkers], np.full(walkers.size, np.iinfo(np.uint32).max)).T
        sample = np.full(walkers.size, np.inf)
        for part, contact in _curves(last, walkers):
            share = np.maximum(contact[:, left] + (x - left) * (contact[:, left + 1] - contact[:, left]), 0)
            increment[walkers[part]] = share
            levels[walkers[part]] = level = share * draw[part]
            here = np.flatnonzero((share > 0) & _not_before(relevant[:-1], walkers[part], level))
            sample[part[here]] = last.first_crossings(contact, here, level[here], np.zeros(here.size), np.full(here.size, window))
        sample[increment[walkers] == 0] = 0
        for bridge in relevant[:-1]:
            open_ = np.flatnonzero(np.isinf(sample) & (levels[walkers] <= bridge.end[walkers]))
            for part, contact in _curves(bridge, walkers[open_]):
                rows = open_[part]
                sample[rows] = bridge.first_crossings(contact, np.arange(rows.size), levels[walkers[rows]], np.zeros(rows.size), np.full(rows.size, window))
        origins[walkers] = sample
    if not np.any(increment > 0):
        raise ValueError("binding_window_no_contact: the bound start requires positive local time")
    mean = float(np.mean(increment))
    return origins, levels, K * increment / (D * window), 1 + float(np.var(increment)) / mean ** 2, mean


def binding_events(bridges, n_walkers, *, kappa, tau, D, seed, acquisition_end,
                   bound_origins=None, bound_levels=None, walker_block_size=None, places=None):
    """Draw exponential level increments and dwells, resuming at the crossed stored instant. ``places``: each walker's place in
    the pack where the bridges hold a part of it. The draws go by that place, so two parts read with one seed share none."""
    places = np.arange(n_walkers) if places is None else places
    if not np.isfinite(kappa) or kappa < 0:
        raise ValueError("binding_kappa_invalid: kappa must be finite and non-negative")
    if bound_origins is None and (kappa == 0 or acquisition_end == 0):
        empty = np.empty(0)
        return _physical_events(n_walkers, np.empty(0, np.int64), empty, empty, acquisition_end)
    if kappa > 0 and not tau > 0:
        raise ValueError("binding_dwell_nonpositive: binding requires tau > 0 when kappa > 0")
    if D is None or not np.isfinite(D) or D <= 0:
        raise ValueError("binding_diffusivity_missing: binding needs a positive stored diffusivity")

    blocks = []
    for walkers in _walker_blocks(bridges, n_walkers, walker_block_size):
        origins = None if bound_origins is None else bound_origins[walkers]
        levels = None if bound_levels is None else bound_levels[walkers]
        blocks.append(_contact_block(bridges, walkers, places[walkers], kappa=kappa, tau=tau, D=D, seed=seed,
                                     acquisition_end=acquisition_end, bound_origins=origins, bound_levels=levels))
    if not blocks:
        offsets = np.zeros(1, np.int64)
        empty = np.empty(0)
        return EventList(offsets, empty, empty)
    return blocks[0] if len(blocks) == 1 else EventList.concatenate(blocks)


def _contact_block(bridges, walkers, places, *, kappa, tau, D, seed, acquisition_end, bound_origins, bound_levels):
    n_walkers = walkers.size
    rows = np.arange(n_walkers)
    level = np.zeros(n_walkers)
    stored = np.zeros(n_walkers)
    delay = np.zeros(n_walkers)
    walker_batches, start_batches, dwell_batches = [], [], []
    origin = np.zeros(n_walkers) if bound_origins is None else bound_origins
    if bound_origins is not None:
        stored[:] = origin
        level[:] = bound_levels
        _, _, dwells = _uniforms(seed, places, np.full(rows.size, np.iinfo(np.uint32).max)).T
        delay[:] = -np.log(dwells) * tau
        walker_batches.append(rows)
        start_batches.append(np.zeros(n_walkers))
        dwell_batches.append(delay.copy())
        rows = rows[delay < acquisition_end]

    ordinal = np.zeros(n_walkers, np.int64)
    dwells = np.empty(n_walkers)

    def draw(rows):
        """The next level of these walkers, and the dwell that follows if it is reached in time."""
        increments, _, dwells[rows] = _uniforms(seed, places[rows], ordinal[rows]).T
        level[rows] += -np.log(increments) * D / kappa
        ordinal[rows] += 1

    alive = np.zeros(n_walkers, bool)
    alive[rows] = kappa > 0
    if kappa > 0 and rows.size:
        draw(rows)
    for bridge in bridges if kappa > 0 else ():
        # contact only grows and is exact at a window's end: the level is crossed in the first window whose end reaches it
        rows = np.flatnonzero(alive & (level <= bridge.end[walkers]) & (stored <= bridge.origin + bridge.duration)
                              & (acquisition_end - delay + origin >= bridge.origin))
        for part, contact in _curves(bridge, walkers[rows]):
            held, at = rows[part], np.arange(part.size)
            while held.size:
                stop = acquisition_end - delay[held] + origin[held]
                hits = bridge.first_crossings(contact, at, level[held], stored[held], stop)
                hit = np.isfinite(hits)
                alive[held[~hit]] = False
                held, at = held[hit], at[hit]
                stored[held] = hits[hit]
                starts = stored[held] - origin[held] + delay[held]
                dwell = -np.log(dwells[held]) * tau
                walker_batches.append(held)
                start_batches.append(starts)
                dwell_batches.append(dwell)
                delay[held] += dwell
                more = starts + dwell < acquisition_end
                alive[held[~more]] = False
                held, at = held[more], at[more]
                draw(held)
                here = level[held] <= bridge.end[walkers[held]]
                held, at = held[here], at[here]

    if not walker_batches:
        empty = np.empty(0)
        return _physical_events(n_walkers, np.empty(0, np.int64), empty, empty, acquisition_end)
    order = np.argsort(np.concatenate(walker_batches), kind="stable")
    walker, starts, dwell = (np.concatenate(items)[order] for items in (walker_batches, start_batches, dwell_batches))
    return _physical_events(n_walkers, walker, starts, starts + dwell, acquisition_end)
