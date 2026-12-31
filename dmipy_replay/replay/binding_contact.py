"""Reversible binding driven by first crossings of the stored contact bridge."""

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from .binding import _physical_events, _uniforms
from .compression import bridge_bands
from .events import EventList


# Resolve the projected contact curve on 192 intervals per stored sine band.
_SAMPLES_PER_BAND = 192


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
        grid = self.grid
        base = self.base[rows, None]
        end = base + self.slope[rows, None]
        # The imaginary half-spectrum yields the sine series on the original grid.
        intervals = grid.size - 1
        spectrum = np.zeros((rows.size, grid.size), np.complex128)
        spectrum[:, 1:self.bands.shape[1] + 1].imag = -0.5 * self.bands[rows]
        sampled = np.fft.irfft(spectrum, n=2 * intervals, axis=1, norm="forward")[:, :grid.size]
        sampled += base + self.slope[rows, None] * grid
        sampled[:, :1], sampled[:, -1:] = base, end
        lower = np.maximum.accumulate(sampled, axis=1)
        np.minimum.accumulate(sampled[:, ::-1], axis=1, out=sampled[:, ::-1])
        lower += sampled
        lower *= 0.5
        return np.minimum(lower, end, out=lower)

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
    columns = sum(bridge.grid.size for bridge in bridges)
    budget = max(1, (1 << 20) // max(1, columns))
    size = budget if block_size is None else min(block_size, budget)
    for begin in range(0, n_walkers, size):
        yield np.arange(begin, min(begin + size, n_walkers))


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
        contacts = [bridge.monotone(walkers) for bridge in relevant]
        contact = contacts[-1]
        share = np.maximum(contact[:, left] + (x - left) * (contact[:, left + 1] - contact[:, left]), 0)
        increment[walkers] = share
        draw, _, _ = _uniforms(seed, places[walkers], np.full(walkers.size, np.iinfo(np.uint32).max)).T
        level = share * draw
        levels[walkers] = level
        sample = np.where(share > 0, np.inf, 0)
        for bridge, contact in zip(relevant, contacts):
            eligible = np.flatnonzero(np.isinf(sample))
            sample[eligible] = bridge.first_crossings(contact, eligible, level[eligible], np.zeros(eligible.size),
                                                      np.full(eligible.size, window))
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

    contacts = [bridge.monotone(walkers) for bridge in bridges] if kappa > 0 and rows.size else []
    ordinal = 0
    while kappa > 0 and rows.size:
        increments, _, dwells = _uniforms(seed, places[rows], np.full(rows.size, ordinal)).T
        level[rows] += -np.log(increments) * D / kappa
        stop = acquisition_end - delay[rows] + origin[rows]
        hits = np.full(rows.size, np.inf)
        for bridge, contact in zip(bridges, contacts):
            eligible = np.flatnonzero((stored[rows] <= bridge.origin + bridge.duration)
                                       & (stop >= bridge.origin) & np.isinf(hits))
            active = rows[eligible]
            hits[eligible] = bridge.first_crossings(contact, active, level[active], stored[active], stop[eligible])
        hit = np.isfinite(hits) & (hits <= stop)
        rows = rows[hit]
        stored[rows] = hits[hit]
        starts = stored[rows] - origin[rows] + delay[rows]
        dwell = -np.log(dwells[hit]) * tau
        walker_batches.append(rows)
        start_batches.append(starts)
        dwell_batches.append(dwell)
        delay[rows] += dwell
        rows = rows[starts + dwell < acquisition_end]
        ordinal += 1

    if not walker_batches:
        empty = np.empty(0)
        return _physical_events(n_walkers, np.empty(0, np.int64), empty, empty, acquisition_end)
    order = np.argsort(np.concatenate(walker_batches), kind="stable")
    walker, starts, dwell = (np.concatenate(items)[order] for items in (walker_batches, start_batches, dwell_batches))
    return _physical_events(n_walkers, walker, starts, starts + dwell, acquisition_end)
