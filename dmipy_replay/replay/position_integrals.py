"""Idealised pulses read from a stored column of instants and stretches.

An idealised pulse is stored as a few numbers per walker, never as a fine path. One column
holds both kinds of entry in the substrate frame, unwrapped, and **both kinds share one
reference — the walker's position at a named anchor time**. The anchor is an instant entry
in the list whose row is zero (``zero`` true, no stream) and costs no bytes per walker; the
start position is stored once, as ``start_position`` names.

- an **instant** entry stores the displacement from the anchor at one time, in metres;
- a **stretch** entry stores the integral of that displacement over the time between two
  edges, in metre seconds, summed along the path as walked.

Each entry's numbers are whole numbers of its stated ``number_step`` at its ``bits`` depth,
stochastically rounded in the walk and losslessly coded per entry (``stream`` and
``chunks``, the bitshuffle-zlib codec the record's ``codec`` names); the descriptor records the
largest rounding and the phase error at the largest q or G, the walk's step, the water's
label column, and the largest q and G it holds for. Times are exact (rational or decimal
text) and compared exactly: an instant or edge that is not stored is refused, naming the
nearest stored one — never interpolated, never read from bands.

A sequence whose moments sum to zero reads the displacements directly. An unbalanced
sequence also needs the absolute anchor position, so it requires the start instant (time
zero) among the entries and the stored start position; without either it is refused by
name. A magnetic field is refused by name, and a wall that takes signal is read where the pack
stores its contact as a running sum at the same instants (:func:`wall_weight`); the record's
``reserved`` list names the columns kept for them. Everything read this way carries the
record's ``notice``: not playable on a scanner. A pack that declares water outside packed
objects (``exterior_pools``) states the exterior's step error in its fidelity block, and
every read containing that water carries the statement in its result.

A pack may store the ordinary position bands **beside** the column — the record's ``band_hz``
and ``bands_per_window`` name them, and the pack carries its ordinary window table and band
tensors. The column is the default; the bands are stored when asked for. An idealised
sequence is still read from the column, never from the bands; a finite gradient — a
scanner's sequence — is read from the bands exactly as in the same pack without the column,
with the ordinary route's own limits, and the result's plan names the source that answered
(``position_source``: ``"position_integrals"`` for the column, ``"bands"`` for the stored
bands). The start position is the array ``start_position`` names; when that name stores no
array and the pack carries bands, it is the first band window's start — the position
coefficients' first exact endpoint, read with no band decoded.

The views carry the column with the stored streams byte-identical: ``at_length_scale``
scales each entry's ``number_step`` (and the q limit down), ``at_diffusivity`` moves every
time to ``t D / D'`` stated exactly (a time outside the moved set is refused with the
nearest moved one) and scales a stretch's ``number_step`` by the clock, ``prefix`` drops
the entries past its end, and a walker prefix re-codes the sliced rows.
"""
import copy
from fractions import Fraction
from math import isclose, ulp

import numpy as np

from dmipy_analytic.constants import GAMMA

import dmipy_replay.replay.codec as _codec
import dmipy_replay.replay.compression as _compression


FEATURE = "position_integrals/2"
SOURCE = "position_integrals"
NOTICE = "Idealised pulses, not playable on a scanner"

_KINDS = ("instant", "stretch")
_RECORD_KEYS = ("anchor_s", "duration_s", "step_s", "codec", "chunk_walkers", "notice", "frame",
                "unwrapped", "band_hz", "bands_per_window", "q_rad_per_m_max", "gradient_t_per_m_max",
                "rounding_budget", "rounding_rule", "rounding_max_m", "rounding_max_m_s",
                "rounding_signal_bound", "pool_at_start", "pool_at_instants", "reserved", "entries")
_ENTRY_KEYS = ("kind", "units", "anchor_s", "rounding_max", "number_step", "rounding_phase_max",
               "zero", "bits", "stream", "chunks")


def _time(value, name):
    """Parse decimal or rational seconds without a binary floating-point clock."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Fraction)):
        raise ValueError(f"position_integrals.{name}: state finite decimal or rational seconds, got {value!r}")
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError(f"position_integrals.{name}: state finite seconds, got {value!r}")
    try:
        return value if isinstance(value, Fraction) else Fraction(str(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"position_integrals.{name}: state finite decimal or rational seconds") from exc


def _waveform_time(value, name, strict=False):
    """Float times use the picosecond grid if within two ulps of a tick."""
    exact = _time(float(value) if isinstance(value, np.floating) else value, name)
    if isinstance(value, (float, np.floating)):
        ticks = 10**12
        snapped = Fraction(round(exact * ticks), ticks)
        if abs(exact - snapped) <= 2 * ulp(float(value)) and (snapped != 0 or value == 0):
            return snapped
        if strict:
            raise ValueError(f"position_integral_time_grid: {name} = {value!r} s is off the picosecond grid. "
                             "State exact decimal or rational seconds.")
    return exact


def _text(fr):
    """The exact text of a time, as the writer states it."""
    return str(Fraction(fr))


def _nearest(times, t):
    """The stored time nearest to ``t`` (exact comparison; the earlier one on a tie)."""
    return min(times, key=lambda x: (abs(x - t), x))


def _entries(record):
    """The record's entries with exact times: ``[{kind, left, right, index, ...raw}]``."""
    raw = record.get("entries")
    if not isinstance(raw, list) or not raw:
        raise ValueError("position_integrals.entries: state the list of entries, among them the anchor instant")
    out = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict) or item.get("kind") not in _KINDS:
            raise ValueError(f"position_integrals.entries[{i}]: kind must be one of {_KINDS}")
        for key in _ENTRY_KEYS:
            if key not in item:
                raise ValueError(f"position_integrals.entries[{i}]: the entry states no {key}")
        if item["kind"] == "instant":
            if item["units"] != "m":
                raise ValueError(f"position_integrals.entries[{i}]: an instant states units 'm'")
            left = right = _time(item.get("time_s"), f"entries[{i}].time_s")
        else:
            if item["units"] != "m s":
                raise ValueError(f"position_integrals.entries[{i}]: a stretch states units 'm s'")
            left = _time(item.get("from_s"), f"entries[{i}].from_s")
            right = _time(item.get("to_s"), f"entries[{i}].to_s")
            if right <= left:
                raise ValueError(f"position_integrals.entries[{i}]: stretch edges must increase")
        out.append({"kind": item["kind"], "left": left, "right": right, "index": i, "raw": item})
    seen = set()
    for e in out:
        signature = (e["kind"], e["left"], e["right"])
        if signature in seen:
            raise ValueError("position_integrals.entries: entries must be distinct")
        seen.add(signature)
    return out


def _anchor_index(record, entries):
    anchor = _time(record.get("anchor_s"), "anchor_s")
    hits = [e["index"] for e in entries if e["kind"] == "instant" and e["left"] == anchor]
    if len(hits) != 1:
        raise ValueError("position_integrals.anchor_s: exactly one instant entry is the anchor (the zero row)")
    return hits[0], anchor


def check(meta, arrays):
    """Check the payload against the walk clock and declared capabilities before replay."""
    declared = FEATURE in meta.get("requires", [])
    record = (meta.get("walk_params") or {}).get(SOURCE)
    streams = [k for k in arrays if k.split("/")[-1].startswith(SOURCE + "_")]
    if not declared and record is None and not streams:
        return
    if not declared or not isinstance(record, dict):
        raise ValueError("position_integrals: feature, header and payload must agree")
    wp = meta["walk_params"]
    for key in _RECORD_KEYS:
        if key not in record:
            raise ValueError(f"position_integrals: the descriptor states no {key}")
    n_w = int(wp["n_walkers"])
    for key in ("pool_at_start", "pool_at_instants"):
        column = arrays.get(record[key])
        if column is None or column.shape != (n_w,):
            raise ValueError(f"position_integrals: the label column {record[key]!r} must hold {n_w} rows")
    if record["frame"] != "substrate" or record["unwrapped"] is not True:
        raise ValueError("position_integrals: the column is substrate-frame and unwrapped")
    band_hz, per_window = record["band_hz"], record["bands_per_window"]
    if (band_hz is None) != (per_window in (0, None)):
        raise ValueError("position_integrals: band_hz and bands_per_window must agree: the record declares the bands "
                         "stored beside the column only when both name them (band_hz a positive frequency, "
                         "bands_per_window a positive count), and neither for the column alone (band_hz null, "
                         "bands_per_window 0)")
    if band_hz is not None:
        if (isinstance(band_hz, bool) or not isinstance(band_hz, (int, float))
                or not np.isfinite(band_hz) or band_hz <= 0):
            raise ValueError("position_integrals.band_hz: a positive finite frequency or null")
        if isinstance(per_window, bool) or not isinstance(per_window, int) or per_window < 1:
            raise ValueError("position_integrals.bands_per_window: a positive count beside a named band_hz")
        if not isinstance(wp.get("windows"), dict):
            raise ValueError("position_integrals: the record declares bands beside the column, but the pack states "
                             "no walk_params.windows table for them")
        if _compression.position_container(arrays) is None:
            raise ValueError("position_integrals: the record declares bands beside the column, but the pack stores "
                             "no position bands (no pos_x ... tensor)")
    if not isinstance(record["notice"], str) or not record["notice"]:
        raise ValueError("position_integrals.notice: state the notice every read carries")
    if not isinstance(record["reserved"], list) or not all(isinstance(r, str) for r in record["reserved"]):
        raise ValueError("position_integrals.reserved: a list of column names")
    cw = record["chunk_walkers"]
    if not isinstance(cw, int) or cw < 1 or cw & (cw - 1):
        raise ValueError("position_integrals.chunk_walkers: a positive power of two")
    if not isinstance(record["codec"], str) or not record["codec"]:
        raise ValueError("position_integrals.codec: name the stream codec")
    for key in ("rounding_budget", "rounding_max_m", "rounding_max_m_s", "rounding_signal_bound"):
        if not np.isfinite(record[key]) or record[key] < 0 or (key == "rounding_budget" and record[key] <= 0):
            raise ValueError(f"position_integrals.{key}: invalid rounding bound")
    if not isinstance(record["rounding_rule"], str) or not record["rounding_rule"]:
        raise ValueError("position_integrals.rounding_rule: state the rule")
    for key in ("q_rad_per_m_max", "gradient_t_per_m_max"):
        value = record[key]
        if value is not None and (not np.isfinite(value) or value <= 0):
            raise ValueError(f"position_integrals.{key}: a positive finite limit or null")
    duration = _time(record["duration_s"], "duration_s")
    entries = _entries(record)
    anchor_index, anchor = _anchor_index(record, entries)
    start_name = record.get("start_position")
    if start_name is not None:
        start = arrays.get(start_name)
        if start is not None and start.shape != (n_w, 3):
            raise ValueError(f"position_integrals.start_position: the array {start_name!r} must hold ({n_w}, 3)")
        if start is None and _compression.position_container(arrays) is None:
            raise ValueError(f"position_integrals.start_position: no array {start_name!r} is stored and the pack "
                             "carries no position bands whose first window's start could hold the start position")
    pools = record.get("exterior_pools")
    if pools is not None:
        # water outside packed objects: declared pools, and the exterior's step error stated in
        # fidelity (the example file's place for a step record), a number or "unmeasured"
        if (not isinstance(pools, list) or not pools
                or any(not isinstance(p, int) or isinstance(p, bool) for p in pools)):
            raise ValueError("position_integrals.exterior_pools: a nonempty list of pool ids")
        known = {p.get("id") for p in (meta.get("substrate") or {}).get("pools") or [] if isinstance(p, dict)}
        if any(p not in known for p in pools):
            raise ValueError("position_integrals.exterior_pools: every id names a substrate pool")
        value = (meta.get("fidelity") or {}).get("exterior_step_error")
        if value is None:
            raise ValueError("position_integrals_exterior_step_error: a pack with water outside packed "
                             "objects states the exterior's step error, a number or 'unmeasured'")
        if not (value == "unmeasured"
                or (isinstance(value, (int, float)) and not isinstance(value, bool)
                    and np.isfinite(value) and value >= 0)):
            raise ValueError("position_integrals_exterior_step_error: a nonnegative number or 'unmeasured'")
    n_chunks = -(-n_w // cw)
    for e in entries:
        item = e["raw"]
        if e["left"] < 0 or e["right"] > duration:
            raise ValueError(f"position_integrals.entries[{e['index']}]: times must lie within 0 to {duration} s")
        if _time(item["anchor_s"], "anchor_s") != anchor:
            raise ValueError(f"position_integrals.entries[{e['index']}]: anchor_s must name the anchor time")
        if not np.isfinite(item["rounding_max"]) or item["rounding_max"] < 0:
            raise ValueError(f"position_integrals.entries[{e['index']}]: invalid rounding_max")
        if not np.isfinite(item["rounding_phase_max"]) or item["rounding_phase_max"] < 0:
            raise ValueError(f"position_integrals.entries[{e['index']}]: invalid rounding_phase_max")
        if e["index"] == anchor_index:
            if (item["zero"] is not True or item["stream"] is not None or item["chunks"] is not None
                    or item["bits"] != 0 or item["number_step"] is not None):
                raise ValueError("position_integrals.entries: the anchor instant is the zero row (no stream)")
            continue
        if item["zero"] is not False:
            raise ValueError(f"position_integrals.entries[{e['index']}]: only the anchor row is zero")
        bits = item["bits"]
        if not isinstance(bits, int) or not 1 <= bits <= _codec.MAX_BITS:
            raise ValueError(f"position_integrals.entries[{e['index']}]: bits must lie in 1..{_codec.MAX_BITS}")
        step = item["number_step"]
        if step is None or not np.isfinite(step) or step <= 0:
            raise ValueError(f"position_integrals.entries[{e['index']}]: a positive number_step")
        stream, chunks = arrays.get(item["stream"]), arrays.get(item["chunks"])
        if stream is None or chunks is None:
            raise ValueError(f"position_integrals.entries[{e['index']}]: the coded stream and chunks must be stored")
        if stream.dtype != np.uint8 or stream.ndim != 1:
            raise ValueError(f"position_integrals.entries[{e['index']}]: the stream is a uint8 vector")
        if chunks.dtype != np.int64 or chunks.shape != (n_chunks + 1,) or chunks[0] != 0:
            raise ValueError(f"position_integrals.entries[{e['index']}]: the chunk table must hold {n_chunks + 1} offsets")
        if chunks[-1] > stream.shape[0]:
            raise ValueError(f"position_integrals.entries[{e['index']}]: the chunks reach past the stream")


def only(meta):
    """Whether this pack's reads are all idealised: the column is declared and no band plays."""
    record = (meta.get("walk_params") or {}).get(SOURCE)
    return record is not None and record["band_hz"] is None


def _record_of(pack):
    return pack.meta["walk_params"][SOURCE]


def _start_position(pack, record):
    """The stored start position, ``(n_w, 3)`` float64, or None when the pack stores none.

    The record's ``start_position`` names the array that holds it. A name no stored array answers means the start
    is held in the first band window's start — the position coefficients' first exact endpoint per axis, read with
    no band decoded — when the pack carries position axes, and that the pack stores no start position otherwise."""
    name = record.get("start_position")
    if name is not None and name in pack.arrays:
        return np.asarray(pack.arrays[name], np.float64)
    if _compression.position_container(pack.arrays) is not None:
        start = _compression.position_starts(pack.arrays)
        if start.shape == (int(pack.meta["walk_params"]["n_walkers"]), 3):
            return start
    return None


def start_positions(pack):
    """``(n_w, 3)``: where every walker of a pack without bands started, or a refusal by name when it stores no starts."""
    start = _start_position(pack, _record_of(pack))
    if start is None:
        raise ValueError("position_integrals_start_missing: this pack stores no start position, so its walkers cannot be "
                         "placed in voxels")
    return start


def _compartment_mask(pack, record, compartment):
    """The walker mask of one water, selected by pool id or name, or a boolean mask."""
    labels = np.asarray(pack.arrays[record["pool_at_start"]])
    if isinstance(compartment, np.ndarray) and compartment.dtype == bool:
        if compartment.shape != labels.shape:
            raise ValueError("position_integrals: a compartment mask must hold one bool per walker")
        return compartment
    substrate = pack.meta.get("substrate") or {}
    pools = substrate.get("pools")
    if pools is None:
        # Older packs without a pool table can still select the ids in their label column.
        pools = [{"id": int(label)} for label in np.unique(labels)]
    if np.isscalar(compartment):
        for pool in pools:
            if compartment == pool["id"] or compartment == pool.get("name"):
                return labels == pool["id"]
    available = ", ".join(f"{p['name']!r} ({p['id']})" if "name" in p else str(p["id"]) for p in pools)
    raise ValueError(f"position_integrals: unknown compartment {compartment!r}; available pools: [{available}]")


def exterior_step_error(pack, compartment):
    """The exterior's stated step error when this read contains water outside packed objects.

    A pack declares such water in the record's ``exterior_pools`` and states the exterior's step
    error in ``fidelity.exterior_step_error`` — a number or ``"unmeasured"``, in the fidelity
    block where the example file states its step record; ``check`` refuses the pack without the
    statement. Every read whose walkers include the declared water carries the value in its
    result; a read of the inside alone carries nothing. A pack that declares no exterior water
    (every pack written so far) carries nothing either.
    """
    record = _record_of(pack)
    pools = record.get("exterior_pools")
    if not pools:
        return None
    exterior = np.isin(np.asarray(pack.arrays[record["pool_at_start"]]), pools)
    if compartment is None:
        contained = bool(exterior.any())
    else:
        contained = bool((_compartment_mask(pack, record, compartment) & exterior).any())
    if not contained:
        return None
    return pack.meta["fidelity"]["exterior_step_error"]


def _decode(pack, record, entry, start=0, stop=None):
    """One entry's displacements, ``(rows, 3)`` float64 in metres (metre seconds for a stretch)."""
    n_w = int(pack.meta["walk_params"]["n_walkers"])
    stop = n_w if stop is None else min(int(stop), n_w)
    start = max(int(start), 0)
    item = entry["raw"]
    if item["zero"]:
        return np.zeros((max(stop - start, 0), 3))
    q = _codec.decode_chunks(pack.arrays[item["stream"]], pack.arrays[item["chunks"]], item["bits"],
                             record["chunk_walkers"], n_w, (3,), start=start, stop=stop,
                             codec=record["codec"])
    return np.asarray(q, np.float64) * float(item["number_step"])


def _instant_entry(entries, anchor_index, t):
    """The instant entry at ``t`` (the anchor included), or a refusal naming the nearest."""
    for e in entries:
        if e["kind"] == "instant" and e["left"] == t:
            return e
    times = [e["left"] for e in entries if e["kind"] == "instant"]
    near = _nearest(times, t)
    raise ValueError(f"position_integrals_instant_missing: {_text(t)} s is not a stored instant; "
                     f"nearest stored instant {_text(near)} s")


def _span_entries(entries, a, b):
    """The stretch entries covering ``[a, b]`` exactly, or a refusal naming the nearest edge."""
    stretches = sorted((e for e in entries if e["kind"] == "stretch"), key=lambda e: e["left"])
    rows, cur = [], a
    for e in stretches:
        if e["left"] == cur:
            rows.append(e)
            cur = e["right"]
            if cur == b:
                return rows
    edges = sorted({e["left"] for e in stretches} | {e["right"] for e in stretches})
    near = _nearest(edges, b)
    raise ValueError(f"position_integrals_edge_missing: the interval {_text(a)}..{_text(b)} s is not covered by "
                     f"stored stretches; nearest stored edge {_text(near)} s")


def _waveform_end(waveform, strict=False):
    shape = waveform.get("pulse_shape")
    if shape not in ("ideal", "square"):
        raise ValueError("position_integral_lobe_shape: allowed shapes are 'ideal' (pulses without width) "
                         "and 'square' (finite lobes)")
    return _waveform_time(waveform.get("echo_s"), "echo_s", strict)


def _waveform_pulses(waveform, end, strict=False):
    if waveform["pulse_shape"] != "ideal" and "pulses" not in waveform:
        return []
    pulses = waveform.get("pulses")
    if not isinstance(pulses, list) or not pulses:
        raise ValueError("position_integrals: an idealised sequence states its pulses")
    result = []
    for i, pulse in enumerate(pulses):
        if not isinstance(pulse, dict) or "time_s" not in pulse or "moment_rad_per_m" not in pulse:
            raise ValueError(f"position_integrals: pulse {i} states time_s and moment_rad_per_m")
        t = _waveform_time(pulse["time_s"], f"pulses[{i}].time_s", strict)
        q = np.asarray(pulse["moment_rad_per_m"], dtype=np.float64)
        if q.shape != (3,) or not np.isfinite(q).all():
            raise ValueError(f"position_integrals: pulse {i}'s moment must be a finite 3-vector")
        if t < 0 or (t > end if strict else float(t) > float(end) * (1 + 1e-12)):
            raise ValueError(f"position_integrals: pulse {i} at {_text(t)} s is outside the echo window {end} s")
        result.append((t, q))
    return result


def _waveform_lobes(waveform, end, strict=False):
    if waveform["pulse_shape"] != "square" and "intervals_s" not in waveform:
        return [], np.empty((0, 3))
    intervals = np.asarray(waveform.get("intervals_s"), dtype=object)
    gradients = np.asarray(waveform.get("gradients_t_per_m"), dtype=np.float64)
    message = "position_integrals: state finite nonoverlapping intervals and one gradient vector for each"
    if (intervals.ndim != 2 or intervals.shape[1] != 2 or len(intervals) == 0
            or gradients.shape != (len(intervals), 3) or not np.isfinite(gradients).all()):
        raise ValueError(message)
    edges = [tuple(_waveform_time(t, f"intervals_s[{i}][{j}]", strict) for j, t in enumerate(pair))
             for i, pair in enumerate(intervals)]
    if (edges[0][0] < 0 or any(b <= a for a, b in edges)
            or any(left[1] > right[0] for left, right in zip(edges, edges[1:]))
            or (edges[-1][1] > end if strict else float(edges[-1][1]) > float(end))):
        raise ValueError(message)
    return edges, gradients


def wall_weight(pack, waveform, rho):
    """``exp(-sum_e rho l_e / D_e)`` ``(n_w,)``: what walls of relaxivity ``rho`` (m/s) leave of each walker from the walk's start
    to the echo. The pack stores the contact as a running sum (``contact_sum``) at listed instants, and the echo must be one of them:
    neither the places nor the contact of an idealised read are ever interpolated."""
    from . import contact_sum

    chan = _stored_contact(pack)
    if chan is None:
        raise ValueError("position_integrals: a wall that takes signal needs the contact stored as a running sum "
                         "(contact_sum) at the instants of the places; this pack stores none (the column "
                         "local_time_instants is reserved and not used)")
    windows = pack.meta["walk_params"].get("windows")
    if windows is not None and int(windows["n"]) > 1:
        raise ValueError("position_integral_contact_instant: the contact is stored window by window, each on its own clock; an idealised "
                         "read takes one running sum from the walk's start")
    if pack.diffusivity is not None:
        pack._check_rho2(float(rho) / float(pack.diffusivity))
    grid, echo = contact_sum.parse(chan).grid, float(_waveform_end(waveform))
    nearest = float(grid[np.abs(grid - echo).argmin()])
    if not isclose(nearest, echo, rel_tol=1e-9, abs_tol=0.0):
        raise ValueError(f"position_integral_contact_instant: the echo at {echo:g} s is not an instant of the stored contact; the "
                         f"nearest is {nearest:g} s")
    return np.exp(contact_sum.local_time_at(pack.arrays, chan, [nearest], rho=rho)[:, 0])


def _stored_contact(pack):
    """The metadata of a contact stored as a running sum beside the column, or None."""
    from . import contact_sum

    chan = ((pack.meta.get("compression") or {}).get("channels") or {}).get("boundary_local_time")
    return chan if contact_sum.is_contact_sum(chan) else None


def walker_signals(pack, waveform, *, orientation, compartment, rho2=None):
    """``(w, ew, E)`` for an idealised waveform dict: pulses without width and/or finite lobes.

    The dict states ``pulse_shape`` (``"ideal"`` with ``pulses``, ``"square"`` with
    ``intervals_s`` and ``gradients_t_per_m``; an ``"ideal"`` dict may carry lobes too), the
    record's ``notice``, and ``echo_s``. A pulse is ``{time_s, moment_rad_per_m}``. A sequence
    whose moments sum to zero reads the displacements from the anchor; an unbalanced one
    also needs the start instant (time zero) among the entries and the stored start
    position, and is refused by name without them. ``rho2`` (m/s) is the relaxivity of the
    walls from the start to the echo (:func:`wall_weight`). Everything else (scanner, T1 and
    T2, field, bands) is refused by name.
    """
    if FEATURE not in pack.meta.get("requires", []):
        raise ValueError("position_integrals_missing: an idealised sequence reads the stored instants and "
                         "stretches; this pack has only bands")
    record = _record_of(pack)
    entries = _entries(record)
    anchor_index, anchor = _anchor_index(record, entries)
    if waveform.get("notice") != record["notice"]:
        raise ValueError(f"position_integrals_notice: the waveform must carry the pack's notice "
                         f"{record['notice']!r}")
    end = _waveform_end(waveform)
    echo = float(end)
    limit_t = float(pack.meta["walk_params"]["T_max"])
    if not np.isfinite(echo) or not 0 < echo <= limit_t:
        raise ValueError(f"position_integral_window: echo_s {echo:g} s exceeds the walk limit {limit_t:g} s")
    n_w = int(pack.meta["walk_params"]["n_walkers"])
    phase = np.zeros(n_w, dtype=np.float64)
    if orientation is not None and pack._as_distribution(orientation) is not None:
        raise ValueError("position_integral_orientation: an idealised sequence is read at one pose; read a distribution of "
                         "orientations pose by pose and average the signals")
    turn = np.eye(3) if orientation is None else np.asarray(pack.pose_rotation(orientation), dtype=np.float64)
    moment = np.zeros(3)                       # the sequence's total moment in the substrate frame, rad/m
    scale = 0.0                                # the sum of the moments' magnitudes, rad/m
    pulses = _waveform_pulses(waveform, end)
    if pulses:
        q_max = record["q_rad_per_m_max"]
        if q_max is None:
            raise ValueError("position_integrals_moment_limit: the pack certifies no largest q "
                             "(q_rad_per_m_max is null)")
        for t, q in pulses:
            norm = float(np.linalg.norm(q))
            if norm > float(q_max) and not isclose(norm, float(q_max), rel_tol=1e-12):
                raise ValueError(f"position_integrals_moment_limit: |q| = {norm:g} rad/m exceeds "
                                 f"the certified {float(q_max):g} rad/m")
            entry = _instant_entry(entries, anchor_index, t)
            q = q @ turn                       # into the substrate frame, as the lobes' gradients below
            phase += _decode(pack, record, entry) @ q
            moment += q
            scale += norm
    edges, gradients = _waveform_lobes(waveform, end)
    if edges:
        g_max = record["gradient_t_per_m_max"]
        if g_max is None:
            raise ValueError("position_integral_gradient_limit: the pack certifies no largest gradient "
                             "(gradient_t_per_m_max is null)")
        maximum = float(np.linalg.norm(gradients, axis=1).max())
        if maximum > float(g_max) and not isclose(maximum, float(g_max), rel_tol=1e-12):
            raise ValueError(f"position_integral_gradient_limit: {maximum:g} T/m exceeds the certified "
                             f"{float(g_max):g} T/m")
        gradients = gradients @ turn
        for (a, b), gradient in zip(edges, gradients, strict=True):
            span = _span_entries(entries, a, b)
            integral = sum((_decode(pack, record, e) for e in span), start=np.zeros((n_w, 3)))
            phase += GAMMA * (integral @ gradient)
            moment += GAMMA * gradient * float(b - a)
            scale += GAMMA * float(np.linalg.norm(gradient)) * float(b - a)
    if scale > 0 and float(np.linalg.norm(moment)) > 1e-12 * scale:
        # an unbalanced sequence also reads the absolute anchor position
        zero_entry = next((e for e in entries if e["kind"] == "instant" and e["left"] == 0), None)
        start = _start_position(pack, record)
        if zero_entry is None or start is None:
            missing = []
            if zero_entry is None:
                missing.append("the start instant (time 0) among the entries")
            if start is None:
                missing.append("the stored start position")
            raise ValueError("position_integrals_unbalanced: an unbalanced sequence needs "
                             + " and ".join(missing) + " to recover the absolute anchor position")
        x_anchor = start - _decode(pack, record, zero_entry)
        phase += x_anchor @ moment
    w = np.asarray(pack.spin_weights, dtype=np.float64)
    if compartment is not None:
        w = np.where(_compartment_mask(pack, record, compartment), w, 0.0)
    return w, w if not rho2 else w * wall_weight(pack, waveform, rho2), np.exp(1j * phase[:, None])


def phase_rounding(pack, waveform):
    """The largest phase error, in radians, that the stored rounding can give one walker in this read: the sum over the
    entries the sequence uses of the entry's own rounding times ``|q|``, or times ``gamma |G|`` for a lobe. It belongs to
    the read, not to the header: two pulses at one time use one entry twice."""
    record = _record_of(pack)
    entries = _entries(record)
    anchor_index, _ = _anchor_index(record, entries)
    total, moment = 0.0, np.zeros(3)

    def add(entry, strength, vector):
        nonlocal total, moment
        total += float(entry["raw"]["rounding_max"]) * float(np.linalg.norm(strength))
        moment = moment + vector

    for pulse in waveform.get("pulses", ()):
        q = np.asarray(pulse["moment_rad_per_m"], dtype=np.float64)
        add(_instant_entry(entries, anchor_index, _waveform_time(pulse["time_s"], "time_s")), q, q)
    for edges, gradient in zip(waveform.get("intervals_s", ()), waveform.get("gradients_t_per_m", ()), strict=True):
        a, b = (_waveform_time(t, "interval edge") for t in edges)
        strength = GAMMA * np.asarray(gradient, dtype=np.float64)
        for entry in _span_entries(entries, a, b):
            add(entry, strength, strength * float(entry["right"] - entry["left"]))
    zero = next((e for e in entries if e["kind"] == "instant" and e["left"] == 0), None)
    if zero is not None and np.linalg.norm(moment) > 0:
        total += float(zero["raw"]["rounding_max"]) * float(np.linalg.norm(moment))
    return total


def stored_times(pack):
    """``(instants, stretches)`` of the column as text: every instant, and every stretch as its two edges, in seconds from the
    start of the walk. The text is exact and is what a sequence or :func:`displacement_moments` states: on a view at
    another diffusivity the times are fractions that a product of floats often misses by its last digit."""
    if FEATURE not in pack.meta.get("requires", []):
        raise ValueError("position_integrals_missing: this pack stores no instants or stretches")
    entries = _entries(_record_of(pack))
    return (tuple(_text(e["left"]) for e in entries if e["kind"] == "instant"),
            tuple((_text(e["left"]), _text(e["right"])) for e in entries if e["kind"] == "stretch"))


def counted_weights(pack, mask=None):
    """``(keep, w)``: which of the selected walkers count and their weights. ``mask`` (bool, one per walker) selects the
    water read; ``keep`` is then over the selected walkers and drops those of weight zero, which do not count. ``w`` is
    ``None`` where the counted walkers weigh alike (the plain means and counts, as before) and their ``spin_weights``
    where they do not. A negative or non-finite weight is refused by name."""
    w = np.asarray(pack.spin_weights, dtype=np.float64)
    if mask is not None:
        w = w[mask]
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("position_integrals_weights: the pack's spin weights must be finite and not negative")
    keep = w > 0
    if not keep.any():
        raise ValueError("position_integrals_weights: no walker of the read has a positive weight")
    w = w[keep]
    return keep, (None if bool(np.all(w == w[0])) else w)


def summarise_moments(q2, q4, dt, weights=None):
    """The moments dictionary of :func:`displacement_moments` from each direction's per-walker squared and fourth-power
    displacements (``q2``, ``q4``: lists over the directions of ``(n,)`` arrays) and the separation ``dt`` in seconds:
    the mean squared displacement and D(t) with their errors, K and its error by the delta method on the ratio of
    means (the influence value of each walker, averaged over the directions). ``K_model_error`` is zero: the
    displacements are taken as given. ``weights`` (``(n,)``, positive) makes every
    mean a weighted mean and every error the weighted walker estimate of :func:`dmipy_replay.replay.orbit.walker_estimate`
    (the residual of the ratio on each walker); ``None`` counts every walker once."""
    if weights is not None:
        return _summarise_weighted(q2, q4, dt, np.asarray(weights, dtype=np.float64))
    n = q2[0].shape[0]
    m2 = np.array([np.mean(x) for x in q2])
    m4 = np.array([np.mean(x) for x in q4])
    if np.any(m2 <= 0):
        raise ValueError("position_integrals_moments_degenerate: the mean squared displacement is zero, "
                         "so D(t) and K(t) are undefined")
    msd = float(m2.mean())
    kurt = float((m4 / m2 ** 2 - 3.0).mean())
    if n >= 2:
        msd_infl = np.mean(q2, axis=0) - msd
        msd_se = float(np.std(msd_infl, ddof=1) / np.sqrt(n))
        k_infl = np.mean([(q4[i] - m4[i]) / m2[i] ** 2 - 2 * m4[i] * (q2[i] - m2[i]) / m2[i] ** 3
                          for i in range(len(q2))], axis=0)
        k_se = float(np.std(k_infl, ddof=1) / np.sqrt(n))
    else:
        msd_se = k_se = float("nan")
    dt = float(dt)
    return {"msd": msd, "msd_se": msd_se, "D": msd / (2.0 * abs(dt)), "D_se": msd_se / (2.0 * abs(dt)),
            "K": kurt, "K_se": k_se, "K_model_error": 0.0, "dt_s": dt}


def _summarise_weighted(q2, q4, dt, w):
    from .orbit import walker_estimate
    mean = lambda x: float(walker_estimate(w, w, x).value)          # noqa: E731
    m2 = np.array([mean(x) for x in q2])
    m4 = np.array([mean(x) for x in q4])
    if np.any(m2 <= 0):
        raise ValueError("position_integrals_moments_degenerate: the mean squared displacement is zero, "
                         "so D(t) and K(t) are undefined")
    msd = float(m2.mean())
    kurt = float((m4 / m2 ** 2 - 3.0).mean())
    msd_se = float(walker_estimate(w, w, np.mean(q2, axis=0) - msd).se)
    k_infl = np.mean([(q4[i] - m4[i]) / m2[i] ** 2 - 2 * m4[i] * (q2[i] - m2[i]) / m2[i] ** 3
                      for i in range(len(q2))], axis=0)
    k_se = float(walker_estimate(w, w, k_infl).se)
    dt = float(dt)
    return {"msd": msd, "msd_se": msd_se, "D": msd / (2.0 * abs(dt)), "D_se": msd_se / (2.0 * abs(dt)),
            "K": kurt, "K_se": k_se, "K_model_error": 0.0, "dt_s": dt}


def displacements(pack, t1, t2, *, compartment=None):
    """Every walker's displacement from the stored instant ``t1`` to ``t2``: ``(n, 3)`` float64 metres, in the pack's own frame.

    One row per walker in the pack's order, or per walker of ``compartment`` (one water by pool id or name, or a
    boolean walker mask). The rows are not weighted: a histogram of them counts each walker by ``pack.spin_weights``
    (the same mask applied) where a pack weighs its walkers unequally. :func:`displacement_moments` averages these rows.

    The array carries :attr:`plan`: ``t1_s`` and ``t2_s`` as exact text, ``dt_s`` and ``n_walkers``, and
    ``exterior_step_error``, the pack's stated step error of the water outside packed objects, where the read contains it.
    """
    from .planning import Planned

    if FEATURE not in pack.meta.get("requires", []):
        raise ValueError("position_integrals_missing: displacements read the stored instants; this pack has no such column")
    record = _record_of(pack)
    entries = _entries(record)
    anchor_index, _ = _anchor_index(record, entries)
    a = _time(t1, "t1")
    b = _time(t2, "t2")
    if a == b:
        raise ValueError("position_integrals_moments: the two instants must differ")
    ea = _instant_entry(entries, anchor_index, a)
    eb = _instant_entry(entries, anchor_index, b)
    d_a = _decode(pack, record, ea)
    d_b = _decode(pack, record, eb)
    delta = d_b - d_a
    if compartment is not None:
        mask = _compartment_mask(pack, record, compartment)
        if not mask.any():
            raise ValueError("position_integrals: the requested compartment has no walkers")
        delta = delta[mask]
    result = delta.view(Planned)
    result.plan = {"t1_s": _text(a), "t2_s": _text(b), "dt_s": float(b - a), "n_walkers": int(delta.shape[0])}
    carried = exterior_step_error(pack, compartment)
    if carried is not None:
        result.plan["exterior_step_error"] = carried
    return result


def displacement_moments(pack, t1, t2, *, direction=None, compartment=None):
    """MSD, D(t) and K(t) between two stored instants, with a standard error for each.

    The difference is formed **per walker, before averaging**, so each standard error counts
    each walker once. ``direction`` projects the per-walker difference onto a unit vector of the pack's own frame;
    with no direction the three axes are read as three directions and their moments
    averaged. ``compartment`` selects one water by pool id or name, or takes a boolean walker mask.

    K is a ratio, ``<d^4> / <d^2>^2 - 3``; its standard error is formed by the delta method
    on the ratio of means, from each walker's influence value
    ``(d^4 - <d^4>)/<d^2>^2 - 2 <d^4> (d^2 - <d^2>)/<d^2>^3`` (averaged over the axes when
    no direction is given), so the walkers at the two times are never treated as
    independent. The errors are undefined (NaN) for fewer than two walkers. When the read
    contains water outside packed objects (the record's ``exterior_pools``), the result also
    carries the pack's stated ``exterior_step_error``; a read of the inside alone does not.

    A pack that stores unequal walker weights (``spin_weights``) is read with them: the means are weighted means, the errors
    the weighted walker estimate, and a walker of weight zero does not count (``n_walkers`` counts the others). Walkers
    that weigh alike read exactly as the plain means and counts.
    """
    read = displacements(pack, t1, t2, compartment=compartment)
    delta, plan = np.asarray(read), read.plan
    keep, weights = counted_weights(pack, None if compartment is None else _compartment_mask(pack, _record_of(pack), compartment))
    delta = delta[keep]
    n = delta.shape[0]
    u = None
    if direction is not None:
        u = np.asarray(direction, dtype=np.float64)
        if u.shape != (3,) or not np.isfinite(u).all() or np.linalg.norm(u) == 0:
            raise ValueError("position_integrals: a direction must be a finite nonzero 3-vector")
        u = u / np.linalg.norm(u)
        axes = [delta @ u]
    else:
        axes = [delta[:, i] for i in range(3)]
    result = summarise_moments([x ** 2 for x in axes], [x ** 4 for x in axes], plan["dt_s"], weights)
    result.update({"n_walkers": int(n), "t1_s": plan["t1_s"], "t2_s": plan["t2_s"],
                   "direction": None if u is None else [float(x) for x in u], "source": "column"})
    if "exterior_step_error" in plan:
        result["exterior_step_error"] = plan["exterior_step_error"]
    return result


def scale_record(record, *, length, clock):
    """The record of the same streams read at ``length`` times the size and ``clock`` times
    the clock: times move to ``t * clock`` stated exactly, an instant's ``number_step``
    scales by ``length`` and a stretch's by ``length * clock`` (the moved walk's durations),
    the q limit divides by ``length`` and the gradient limit by ``length * clock``, and a
    declared band (``band_hz``) divides by the clock, its count per window invariant. Phase
    errors, depths and streams are invariant."""
    clock_exact = _time(clock, "clock")
    result = dict(record)
    entries = []
    for item in record["entries"]:
        moved = dict(item)
        if item["kind"] == "instant":
            moved["time_s"] = _text(_time(item["time_s"], "time_s") * clock_exact)
            if not item["zero"]:
                moved["number_step"] = float(item["number_step"]) * length
                moved["rounding_max"] = float(item["rounding_max"]) * length
        else:
            moved["from_s"] = _text(_time(item["from_s"], "from_s") * clock_exact)
            moved["to_s"] = _text(_time(item["to_s"], "to_s") * clock_exact)
            moved["number_step"] = float(item["number_step"]) * length * clock
            moved["rounding_max"] = float(item["rounding_max"]) * length * clock
        moved["anchor_s"] = _text(_time(item["anchor_s"], "anchor_s") * clock_exact)
        entries.append(moved)
    result["entries"] = entries
    result["anchor_s"] = _text(_time(record["anchor_s"], "anchor_s") * clock_exact)
    for key in ("duration_s", "step_s", "shortest_interval_s"):
        if key in record and record[key] is not None:
            result[key] = _text(_time(record[key], key) * clock_exact)
    if record["q_rad_per_m_max"] is not None:
        result["q_rad_per_m_max"] = float(record["q_rad_per_m_max"]) / length
    if record["gradient_t_per_m_max"] is not None:
        result["gradient_t_per_m_max"] = float(record["gradient_t_per_m_max"]) / (length * clock)
    if record["band_hz"] is not None:
        # a frequency on the moved clock, as the ordinary header's temporal_bandwidth_hz moves
        result["band_hz"] = float(record["band_hz"]) / float(clock_exact)
    result["rounding_max_m"] = float(record["rounding_max_m"]) * length
    result["rounding_max_m_s"] = float(record["rounding_max_m_s"]) * length * clock
    return result


def scaled_record_view(pack, *, length, clock):
    """The pack with its column's record moved by :func:`scale_record`, the ordinary half of the
    pack having already been moved by the caller's own view (:meth:`ReplayPack.at_diffusivity`,
    :meth:`ReplayPack.at_length_scale`): the stored streams shared byte-identical, and a start
    array the record names scaled by ``length`` when one is stored."""
    record = scale_record(_record_of(pack), length=length, clock=clock)
    meta = dict(pack.meta)
    meta["walk_params"] = dict(pack.meta["walk_params"], **{SOURCE: record})
    meta["compression"] = {**pack.meta["compression"],
                           "channels": {**pack.meta["compression"]["channels"], SOURCE: record}}
    arrays = dict(pack.arrays)
    start = record.get("start_position")
    if start is not None and start in arrays and length != 1:
        arrays[start] = np.asarray(arrays[start], np.float64) * length
    out = type(pack)(arrays, meta, source=pack.source)
    out.certificate_limit = pack.certificate_limit
    return out


def scaled_view(pack, *, length, clock, diffusivity):
    """The pack read as the walk at ``length`` times the size and ``clock`` times the clock.

    Every pool's diffusivity scales by the same ratio (the similarity scales all of them
    together); ``substrate.scaled`` has already applied the ``length`` squared factor. The walls'
    permeabilities scale by the same ratio, and a stated exchange-time range divides by it.
    The stored streams stay byte-identical.
    """
    wp = pack.meta["walk_params"]
    block = {**wp["block"], "h": wp["block"]["h"] * clock}
    new_wp = {**wp, "T_max": wp["T_max"] * clock, "diffusivity": diffusivity, "block": block}
    spec = pack.substrate.scaled(length) if length != 1 else pack.substrate
    walked = float(wp["diffusivity"])
    ratio = float(diffusivity) / (walked * length * length)
    if ratio != 1.0:
        spec = spec.replace(D={pool.name: None if pool.D is None else float(pool.D) * ratio
                               for pool in spec.pools})
    substrate = spec.to_dict()
    if ratio != 1.0:
        from ..spec.substrate import _scale_permeability_for_diffusivity
        _scale_permeability_for_diffusivity(substrate, ratio)
    record = scale_record(wp[SOURCE], length=length, clock=clock)
    new_wp = dict(new_wp, **{SOURCE: record})
    meta = {**pack.meta, "walk_params": new_wp, "substrate": substrate,
            "compression": {**pack.meta["compression"],
                            "channels": {**pack.meta["compression"]["channels"], SOURCE: record}}}
    contact, arrays = _stored_contact(pack), pack.arrays
    if contact is not None:
        from . import contact_sum
        # the two laws of the form: the clock of this view is length^2 over the ratio of the diffusivities
        meta["compression"]["channels"]["boundary_local_time"] = contact_sum.scale_header(
            copy.deepcopy(contact), length=length, diffusivity=length * length / clock)
        arrays = contact_sum.scale_starts(dict(arrays), length)
        envelope = copy.deepcopy(pack.meta.get("replay_envelope") or {})
        if (envelope.get("tissue") or {}).get("rho2_over_D_max") is not None:
            envelope["tissue"]["rho2_over_D_max"] = float(envelope["tissue"]["rho2_over_D_max"]) / length
            meta["replay_envelope"] = envelope
    return type(pack)(arrays, meta, source=pack.source)


def prefix_view(pack, t):
    """The pack cut at time ``t``: the entries past ``t`` are dropped with their streams.

    The anchor (the zero row) is kept whatever its time; an entry that would cross ``t`` is
    dropped whole, never cut. A read at a dropped instant or edge is refused, naming the
    nearest stored one inside the prefix. A pack that stores bands beside the column is
    refused by name when the cut would shorten the walk: the reader never cuts or re-describes
    stored bands, and a shorter duration is read from the pack as it is, with an echo within
    the walk."""
    if FEATURE not in pack.meta.get("requires", []):
        raise ValueError("position_integrals_missing: a prefix read cuts the stored instants and stretches; "
                         "this pack has no such column")
    cut = _time(t, "prefix time")
    record = _record_of(pack)
    entries = _entries(record)
    anchor_index, anchor = _anchor_index(record, entries)
    if cut < anchor:
        raise ValueError(f"position_integrals_prefix: the cut at {_text(cut)} s lies before the anchor "
                         f"{_text(anchor)} s, the column's reference")
    walk_t = float(pack.meta["walk_params"]["T_max"])
    if float(cut) > walk_t * (1 + 1e-12):
        raise ValueError(f"position_integrals_prefix: {float(cut):g} s lies past the walk's {walk_t:g} s")
    if not only(pack.meta) and float(cut) < walk_t * (1 - 1e-12):
        raise ValueError(f"position_integrals_prefix: a pack that stores bands beside the column cannot be cut "
                         f"to a shorter walk ({float(cut):g} s of {walk_t:g} s): the reader never cuts or "
                         "re-describes stored bands — a prefix of the bands is the writer's re-encode "
                         "(truncate_pack on whole windows, prefix_pack within a window, each with its own "
                         "certificate) — and a shorter duration is read from this pack as it is, with an echo "
                         "within the walk")
    if _stored_contact(pack) is not None and float(cut) < walk_t * (1 - 1e-12):
        raise ValueError("position_integrals_prefix: the contact beside the column is one running sum to the end of the walk and is not "
                         "cut; read a shorter duration from this pack as it is, with an echo within the walk")
    keep = [e for e in entries if e["index"] == anchor_index or e["right"] <= cut]
    if len(keep) < 2:
        raise ValueError(f"position_integrals_prefix: the cut at {float(cut):g} s leaves no stored entry beside "
                         "the anchor")
    drop = [e for e in entries if e not in keep]
    arrays = {k: v for k, v in pack.arrays.items()
              if k not in {e["raw"]["stream"] for e in drop} | {e["raw"]["chunks"] for e in drop}}
    kept_raw = [dict(e["raw"]) for e in keep]
    times = sorted({e["left"] for e in keep} | {e["right"] for e in keep})
    gaps = [b - a for a, b in zip(times, times[1:]) if b > a]
    record_new = dict(record, entries=kept_raw,
                      duration_s=_text(min(_time(record["duration_s"], "duration_s"), cut)))
    if gaps:
        record_new["shortest_interval_s"] = _text(min(gaps))
    meta = dict(pack.meta)
    meta["walk_params"] = dict(pack.meta["walk_params"])
    meta["walk_params"]["T_max"] = min(walk_t, float(cut))
    meta["walk_params"][SOURCE] = record_new
    meta["compression"] = {**pack.meta["compression"],
                           "channels": {**pack.meta["compression"]["channels"], SOURCE: record_new}}
    return type(pack)(arrays, meta, source=pack.source)


def walker_prefix(pack, start, stop):
    """Walkers ``start:stop`` as a pack of their own: each entry's rows decoded and re-coded
    on the same lattice, the label and start columns sliced. A pack that stores bands beside
    the column slices its ordinary tensors by the ordinary rule (every walker-leading tensor
    cut to the rows, the tables whole) and re-codes the column's rows on the same slice."""
    record = _record_of(pack)
    entries = _entries(record)
    n_w = int(pack.meta["walk_params"]["n_walkers"])
    start, stop = max(0, int(start)), min(n_w, int(stop))
    coded = {name for e in entries for name in (e["raw"]["stream"], e["raw"]["chunks"]) if name is not None}
    if only(pack.meta):
        arrays = {}
        columns = {record["pool_at_start"], record["pool_at_instants"], record.get("start_position"), "spin_weights"}
        for name, value in pack.arrays.items():
            if name.split("/")[-1] in columns or name.split("/")[-1].startswith(("blt_growth_e", "blt_start_e")):
                arrays[name] = np.asarray(value)[start:stop]
    else:
        from .weighted_field import is_weighted_tensor
        rest = {k: v for k, v in pack.arrays.items() if k not in coded}
        weighted = sorted(k for k in rest if is_weighted_tensor(k))
        if weighted:
            raise ValueError("position_integrals: a walker prefix of a pack that stores bands beside the column "
                             f"and a weighted field ({weighted[0]}, ...) is refused: no writer makes such a pack")
        arrays = _compression.walker_rows(rest, start, stop, n_walkers=n_w)
    record_new = dict(record)
    kept = []
    for e in entries:
        item = dict(e["raw"])
        if not item["zero"]:
            values = _decode(pack, record, e, start=start, stop=stop)
            q = np.rint(values / float(item["number_step"])).astype(np.int64)
            stream, chunks = _codec.encode_chunks(q, item["bits"], record["chunk_walkers"],
                                                  codec=record["codec"])
            arrays[item["stream"]], arrays[item["chunks"]] = stream, chunks
        kept.append(item)
    record_new["entries"] = kept
    meta = dict(pack.meta)
    meta["walk_params"] = dict(pack.meta["walk_params"], n_walkers=stop - start)
    meta["walk_params"][SOURCE] = record_new
    meta["compression"] = {**pack.meta["compression"],
                           "channels": {**pack.meta["compression"]["channels"], SOURCE: record_new}}
    return type(pack)(arrays, meta, source=pack.source)
