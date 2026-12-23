"""Idealised pulses read from one stored column: instants and stretches, one reference.

The format (second version) stores an idealised pulse as a few numbers per walker, never
as a fine path. One column holds both kinds of entry, three numbers per entry and walker,
substrate frame, unwrapped, and **both kinds have one reference: the walker's position at
a named anchor time**. The anchor is an entry in the list — the zero row — and costs no
bytes per walker; the start position is stored once, as today.

- ``instant``: the displacement from the anchor. A pulse without width reads the instants
  at its times; a sequence of pulses whose moments sum to zero has phase
  ``sum_i q_i . (x(t_i) - x(anchor))``.
- ``stretch``: the integral of the displacement from the same anchor over the time between
  two edges, summed during the walk along the path as walked. A finite lobe reads the
  stretches its interval covers.

Entries are whole numbers of a stated step at the depth they need; the descriptor records
the step, the depth, the largest rounding (metres for instants, metre seconds for
stretches), the walk's step, the water's label column, and the largest q and G it holds
for. A channel whose stored values are not whole numbers of its stated step is refused by
name. Times are exact (rational or decimal text) and compared exactly: an instant or edge
that is not stored is refused, naming the nearest stored one — never interpolated, never
read from bands.

The first spelling of this column (declared edges, stretches only, anchor at the walker
start, float32) remains readable bit for bit; it is the anchor-at-start case of the same
one meaning. The views carry the column: ``at_length_scale`` scales the displacements,
``at_diffusivity`` moves every edge and instant to ``t D / D'`` (the moved times are stated
exactly and the old time is refused with the nearest new one), ``prefix`` drops the entries
past its end, and a walker prefix slices the column's rows.
"""
from fractions import Fraction
from math import isclose

import numpy as np

from dmipy_analytic.constants import GAMMA


FEATURE = "position_integrals/1"
SOURCE = "position_integrals"
NOTICE = "square lobes, not playable on a scanner"
IDEAL_NOTICE = "idealised pulses, not playable on a scanner"
#: reserved column names for what this version refuses beside surface relaxation and field
SURFACE_COLUMN = "local_time_instants"
FIELD_COLUMN = "field_instants"

_KINDS = ("anchor", "instant", "stretch")


def _frac(value, what):
    """``value`` as an exact :class:`Fraction` (a float is read through its decimal text)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Fraction)):
        raise ValueError(f"position_integrals: {what} must be a number or exact text, got {value!r}")
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError(f"position_integrals: {what} must be finite, got {value!r}")
    try:
        return value if isinstance(value, Fraction) else Fraction(str(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"position_integrals: {what} is not exact text: {value!r}") from exc


def _text(fr):
    """The exact text of a time: decimal when it has one, rational otherwise."""
    fr = Fraction(fr)
    den = fr.denominator
    twos = 0
    while den % 2 == 0:
        den //= 2
        twos += 1
    fives = 0
    while den % 5 == 0:
        den //= 5
        fives += 1
    if den == 1:
        digits = max(twos, fives)
        scaled = fr * 10 ** digits
        sign = "-" if scaled < 0 else ""
        body = str(abs(scaled.numerator)).rjust(digits + 1, "0")
        return f"{sign}{body[:-digits]}.{body[-digits:]}" if digits else f"{sign}{body}"
    return str(fr)


def _nearest(times, t):
    """The stored time nearest to ``t`` (exact comparison; the earlier one on a tie)."""
    return min(times, key=lambda x: (abs(x - t), x))


def _canonical(record):
    """The record normalised: ``(entries, anchor, length_scale, clock_scale, spelling)``.

    Each entry is ``{kind, t0, t1, row}`` with exact :class:`Fraction` times and ``row`` the
    index into the stored array (``None`` for the anchor, the zero row). The first spelling
    (declared ``edges_s``, stretches only, anchor at the walker start) normalises to a
    virtual anchor entry at time zero.
    """
    if "edges_s" in record:
        edges = [_frac(e, "edges_s") for e in record["edges_s"]]
        entries = [{"kind": "anchor", "t0": edges[0], "t1": edges[0], "row": None}]
        entries += [{"kind": "stretch", "t0": a, "t1": b, "row": i}
                    for i, (a, b) in enumerate(zip(edges, edges[1:]))]
        scale = float(record["view_scale"]) if "view_scale" in record else 1.0
        return entries, 0, scale, 1.0, "edges"
    raw = record.get("entries")
    if not isinstance(raw, list) or not raw:
        raise ValueError("position_integrals.entries: state the list of entries, one of them the anchor")
    entries = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict) or item.get("kind") not in _KINDS:
            raise ValueError(f"position_integrals.entries[{i}]: kind must be one of {_KINDS}")
        kind = item["kind"]
        if kind == "stretch":
            if item.get("units") != "m s":
                raise ValueError(f"position_integrals.entries[{i}]: a stretch states units 'm s'")
            t0 = _frac(item.get("from_s"), f"entries[{i}].from_s")
            t1 = _frac(item.get("to_s"), f"entries[{i}].to_s")
        else:
            t0 = t1 = _frac(item.get("time_s"), f"entries[{i}].time_s")
        entries.append({"kind": kind, "t0": t0, "t1": t1, "row": None})
    anchors = [i for i, e in enumerate(entries) if e["kind"] == "anchor"]
    if len(anchors) != 1:
        raise ValueError("position_integrals.entries: exactly one entry is the anchor (the zero row)")
    anchor = anchors[0]
    if _frac(record.get("anchor_s"), "anchor_s") != entries[anchor]["t0"]:
        raise ValueError("position_integrals.anchor_s: must name the anchor entry's time exactly")
    row = 0
    for i, e in enumerate(entries):
        if i != anchor:
            e["row"] = row
            row += 1
    ordered = [e for i, e in enumerate(entries) if i != anchor]
    for e in ordered:
        if e["kind"] == "stretch" and e["t1"] <= e["t0"]:
            raise ValueError("position_integrals.entries: a stretch needs a positive extent")
    for prev, nxt in zip(ordered, ordered[1:]):
        if prev["t1"] > nxt["t0"]:
            raise ValueError("position_integrals.entries: entries must be ordered and non-overlapping")
    if any(e["t0"] == entries[anchor]["t0"] for e in ordered):
        raise ValueError("position_integrals.entries: no entry repeats the anchor's time (the anchor is the zero row)")
    length_scale = float(record["view_length_scale"])
    clock_scale = float(record["view_clock_scale"])
    if not (np.isfinite(length_scale) and length_scale > 0 and np.isfinite(clock_scale) and clock_scale > 0):
        raise ValueError("position_integrals: the view scales must be finite and positive")
    return entries, anchor, length_scale, clock_scale, "entries"


def check(meta, arrays):
    """Check the payload against the walk clock and declared capabilities before replay."""
    declared = FEATURE in meta.get("requires", [])
    record = (meta.get("walk_params") or {}).get(SOURCE)
    if not declared and record is None and SOURCE not in arrays:
        return
    if not declared or not isinstance(record, dict) or SOURCE not in arrays or "comp_static" not in arrays:
        raise ValueError("position_integrals: feature, header and payload must agree")
    values = arrays[SOURCE]
    labels = arrays["comp_static"]
    if "edges_s" in record:
        _check_edges_spelling(meta, record, values, labels)
    else:
        _check_entries_spelling(meta, record, values, labels)


def _check_edges_spelling(meta, record, values, labels):
    """The first spelling: declared edges, stretches only, anchor at the walker start."""
    wp = meta["walk_params"]
    edges = np.asarray(record["edges_s"], dtype=np.float64)
    step = float(record["step_s"])
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all() or step <= 0
            or edges[0] != 0 or np.any(np.diff(edges) <= 0) or edges[-1] > wp["T_max"]
            or not np.allclose(edges / step, np.rint(edges / step), atol=1e-8, rtol=0)):
        raise ValueError("position_integrals.edges_s: invalid edges for the stored walk clock")
    if (values.dtype != np.float32 or values.shape != (wp["n_walkers"], len(edges) - 1, 3)
            or not np.isfinite(values).all() or labels.shape != (wp["n_walkers"],)):
        raise ValueError("position_integrals: inconsistent float32 vectors or compartment labels")
    if (record["kind"] != "stretch" or record["units"] != "m s" or record["array"] != SOURCE
            or record["frame"] != "substrate" or record["anchor"] != "walker start position"
            or record["integral_storage"] != "stretches" or record["sequence_notice"] != NOTICE
            or record["pulse_shapes"] != (["square"] if record["band_hz"] is None else ["square", "trapezoid"])
            or record["field"] != "unavailable" or record["relaxation"] != "unavailable"):
        raise ValueError("position_integrals: unsupported kind, units, frame, anchor or acquisition support")
    band = record["band_hz"]
    if band is not None and (not np.isfinite(band) or band <= 0 or meta["compression"].get("K") != record["bands_per_window"]):
        raise ValueError("position_integrals.band_hz: the plan and the stored bands disagree")
    expected = [dict(kind="stretch", from_s=a, to_s=b, units="m s")
                for a, b in zip(record["edges_s"], record["edges_s"][1:])]
    if record["entries"] != expected:
        raise ValueError("position_integrals.entries: rows must match the declared stretches")
    limit = record["gradient_t_per_m_max"]
    if not np.isfinite(limit) or limit < 0:
        raise ValueError("position_integrals.gradient_t_per_m_max: invalid limit")


def _check_entries_spelling(meta, record, values, labels):
    """The second spelling: a list of entries, one anchor, whole numbers of a stated step."""
    wp = meta["walk_params"]
    for key in ("entries", "kinds", "array", "frame", "sequence_notice", "field", "relaxation", "band_hz", "anchor_s",
                "walk_step_s", "q_max_rad_per_m", "gradient_t_per_m_max", "depth_bits",
                "view_length_scale", "view_clock_scale", "labels"):
        if key not in record:
            raise ValueError(f"position_integrals: the descriptor states no {key}")
    entries, anchor, _, _, _ = _canonical(record)
    if sorted(record["kinds"]) != sorted({e["kind"] for e in entries}):
        raise ValueError("position_integrals.kinds: must list the entry kinds the list holds")
    n_stored = len(entries) - 1
    if (values.shape != (wp["n_walkers"], n_stored, 3) or not np.isfinite(values).all()
            or labels.shape != (wp["n_walkers"],)):
        raise ValueError("position_integrals: inconsistent vectors or compartment labels "
                         f"(expected ({wp['n_walkers']}, {n_stored}, 3))")
    if (record["array"] != SOURCE or record["frame"] != "substrate"
            or record["field"] != "unavailable" or record["relaxation"] != "unavailable"):
        raise ValueError("position_integrals: unsupported array, frame or acquisition support")
    if not isinstance(record["sequence_notice"], str) or not record["sequence_notice"]:
        raise ValueError("position_integrals.sequence_notice: state the notice every read carries")
    band = record["band_hz"]
    if band is not None and (not np.isfinite(band) or band <= 0):
        raise ValueError("position_integrals.band_hz: invalid band")
    for key in ("walk_step_s", "q_max_rad_per_m"):
        if not np.isfinite(record[key]) or record[key] <= 0:
            raise ValueError(f"position_integrals.{key}: must be finite and positive")
    if not np.isfinite(record["gradient_t_per_m_max"]) or record["gradient_t_per_m_max"] < 0:
        raise ValueError("position_integrals.gradient_t_per_m_max: invalid limit")
    if not isinstance(record["depth_bits"], int) or record["depth_bits"] <= 0:
        raise ValueError("position_integrals.depth_bits: a positive integer")
    if not isinstance(record["labels"], dict) or record["labels"].get("column") != "comp_static":
        raise ValueError("position_integrals.labels: name the water's label column (comp_static)")
    kinds = {e["kind"] for e in entries}
    for kind, step_key, round_key, unit in (("instant", "step_m", "rounding_max_m", "m"),
                                            ("stretch", "step_m_s", "rounding_max_m_s", "m s")):
        if kind not in kinds:
            continue
        for key in (step_key, round_key):
            if key not in record:
                raise ValueError(f"position_integrals: the descriptor states no {key} for its {kind} entries")
        step = float(record[step_key])
        rounding = float(record[round_key])
        if not np.isfinite(step) or step <= 0:
            raise ValueError(f"position_integrals.{step_key}: must be finite and positive")
        if not np.isfinite(rounding) or rounding < 0 or rounding > step / 2 * (1 + 1e-9):
            raise ValueError(f"position_integrals.{round_key}: the largest rounding exceeds half the step")
        rows = [e["row"] for e in entries if e["kind"] == kind]
        r = np.asarray(values[:, rows, :], np.float64) / step
        if np.any(np.abs(r - np.rint(r)) > 1e-6 * np.maximum(1.0, np.abs(r))):
            raise ValueError(f"position_integrals_whole_numbers: the stored {kind} values are not whole "
                             f"numbers of the stated step ({step:g} {unit})")
    if float(max(e["t1"] for e in entries)) > float(wp["T_max"]) * (1 + 1e-12):
        raise ValueError("position_integrals.entries: an entry lies past the walk's T_max")


def only(meta):
    """Whether this pack's reads are all idealised: the column is declared and no band plays."""
    record = (meta.get("walk_params") or {}).get(SOURCE)
    return record is not None and record["band_hz"] is None


def _matches(stored, t, exact):
    return stored == t if exact else isclose(float(stored), float(t), rel_tol=1e-12, abs_tol=1e-15)


def _instant_row(entries, anchor, t, *, exact):
    """The stored row of the instant at ``t`` (``None`` for the anchor, the zero row)."""
    for e in entries:
        if e["kind"] == "instant" and _matches(e["t0"], t, exact):
            return e["row"]
    if _matches(entries[anchor]["t0"], t, exact):
        return None
    times = [e["t0"] for e in entries if e["kind"] == "instant"] + [entries[anchor]["t0"]]
    near = _nearest(times, t)
    raise ValueError(f"position_integrals_instant_missing: {_text(t)} s is not a stored instant; "
                     f"nearest stored instant {_text(near)} s")


def _edge_index(edges, time):
    """The first spelling's edge lookup: exact up to float noise, else the nearest edges named."""
    right = int(np.searchsorted(edges, time))
    nearest = edges[max(0, right - 1): min(len(edges), right + 1)]
    for edge in nearest:
        if isclose(time, float(edge), rel_tol=1e-12, abs_tol=1e-15):
            return int(np.searchsorted(edges, edge))
    raise ValueError(f"position_integral_edge_missing: {time:g} s; nearest stored edges {nearest.tolist()} s")


def _span_rows(entries, a, b):
    """The second spelling's lobe cover: the stored stretch rows from ``a`` to ``b`` exactly."""
    rows = []
    cur = a
    for e in entries:
        if e["kind"] == "stretch" and e["t0"] == cur:
            rows.append(e["row"])
            cur = e["t1"]
            if cur == b:
                return rows
    edges = sorted({e["t0"] for e in entries if e["kind"] == "stretch"}
                   | {e["t1"] for e in entries if e["kind"] == "stretch"})
    near = _nearest(edges, cur)
    raise ValueError(f"position_integrals_edge_missing: the interval {_text(a)}..{_text(b)} s is not covered by "
                     f"stored stretches; nearest stored edge {_text(near)} s")


def _record_of(pack):
    return pack.meta["walk_params"][SOURCE]


def walker_signals(pack, waveform, *, orientation, compartment):
    """``(w, ew, E)`` for an idealised waveform dict: pulses without width and/or finite lobes.

    The dict states ``pulse_shape`` (``"ideal"`` with ``pulses``, ``"square"`` with
    ``intervals_s`` and ``gradients_t_per_m``; an ``"ideal"`` dict may carry lobes too), the
    ``sequence_notice`` the pack declares, and ``echo_s``. A pulse is
    ``{time_s, moment_rad_per_m}``; the moments must sum to zero. Everything else (scanner,
    relaxation, field, bands) is refused by name.
    """
    if FEATURE not in pack.meta.get("requires", []):
        raise ValueError("position_integrals_missing: an idealised sequence reads the stored instants and "
                         "stretches; this pack has only bands")
    record = _record_of(pack)
    entries, anchor, length_scale, clock_scale, spelling = _canonical(record)
    exact = spelling == "entries"
    if waveform.get("sequence_notice") != record["sequence_notice"]:
        raise ValueError(f"position_integrals_notice: the waveform must carry the pack's notice "
                         f"{record['sequence_notice']!r}")
    shape = waveform.get("pulse_shape")
    if shape not in ("ideal", "square"):
        raise ValueError("position_integral_lobe_shape: allowed shapes are 'ideal' (pulses without width) "
                         "and 'square' (finite lobes)")
    if spelling == "edges" and (shape == "ideal" or "pulses" in waveform):
        raise ValueError("position_integral_lobe_shape: this pack stores stretches only; allowed shape is square")
    echo = float(waveform["echo_s"])
    limit_t = float(pack.meta["walk_params"]["T_max"])
    if not np.isfinite(echo) or not 0 < echo <= limit_t:
        raise ValueError(f"position_integral_window: echo_s {echo:g} s exceeds the walk limit {limit_t:g} s")
    rows = np.asarray(pack.arrays[SOURCE], np.float64)
    n_w = rows.shape[0]
    phase = np.zeros(n_w, dtype=np.float64)
    if shape == "ideal" or "pulses" in waveform:
        pulses = waveform.get("pulses")
        if not isinstance(pulses, list) or not pulses:
            raise ValueError("position_integrals: an idealised sequence states its pulses")
        moments = []
        for i, pulse in enumerate(pulses):
            if not isinstance(pulse, dict) or "time_s" not in pulse or "moment_rad_per_m" not in pulse:
                raise ValueError(f"position_integrals: pulse {i} states time_s and moment_rad_per_m")
            t = _frac(pulse["time_s"], f"pulses[{i}].time_s")
            q = np.asarray(pulse["moment_rad_per_m"], dtype=np.float64)
            if q.shape != (3,) or not np.isfinite(q).all():
                raise ValueError(f"position_integrals: pulse {i}'s moment must be a finite 3-vector")
            if float(t) > echo * (1 + 1e-12):
                raise ValueError(f"position_integrals: pulse {i} at {_text(t)} s lies past the echo {echo:g} s")
            q_max = float(record["q_max_rad_per_m"])
            norm = float(np.linalg.norm(q))
            if norm > q_max and not isclose(norm, q_max, rel_tol=1e-12):
                raise ValueError(f"position_integrals_moment_limit: |q| = {norm:g} rad/m exceeds "
                                 f"the certified {q_max:g} rad/m")
            row = _instant_row(entries, anchor, t, exact=exact)
            d = np.zeros((n_w, 3)) if row is None else rows[:, row, :]
            moments.append((q, d))
        net = np.sum([q for q, _ in moments], axis=0)
        scale = float(np.sum([np.linalg.norm(q) for q, _ in moments]))
        if np.linalg.norm(net) > 1e-12 * max(scale, 1e-300):
            raise ValueError(f"position_integrals_balance: the pulse moments must sum to zero; their sum is "
                             f"{net.tolist()} rad/m")
        if orientation is not None:
            rotation = pack.pose_rotation(orientation)
            moments = [(q @ rotation, d) for q, d in moments]
        for q, d in moments:
            phase += length_scale * (d @ q)
    if shape == "square" or "intervals_s" in waveform:
        intervals = np.asarray(waveform["intervals_s"], dtype=np.float64)
        gradients = np.asarray(waveform["gradients_t_per_m"], dtype=np.float64)
        if (intervals.ndim != 2 or intervals.shape[1] != 2 or len(intervals) == 0
                or gradients.shape != (len(intervals), 3) or not np.isfinite(gradients).all()
                or not np.isfinite(intervals).all() or np.any(intervals[:, 1] <= intervals[:, 0])
                or np.any(intervals[1:, 0] < intervals[:-1, 1]) or intervals[-1, 1] > echo):
            raise ValueError("position_integrals: state finite nonoverlapping intervals and one gradient vector for each")
        maximum = float(np.linalg.norm(gradients, axis=1).max())
        certified = float(record["gradient_t_per_m_max"])
        if maximum > certified and not isclose(maximum, certified, rel_tol=1e-12):
            raise ValueError(f"position_integral_gradient_limit: {maximum:g} T/m exceeds the certified {certified:g} T/m")
        if orientation is not None:
            gradients = gradients @ pack.pose_rotation(orientation)
        if spelling == "edges":
            edges = np.asarray(record["edges_s"], dtype=np.float64)
            spans = [(_edge_index(edges, start), _edge_index(edges, stop)) for start, stop in intervals]
            widths = np.array([edges[stop] - edges[start] for start, stop in spans])
            net = widths @ gradients
            if np.linalg.norm(net) > 1e-12 * float(widths @ np.linalg.norm(gradients, axis=1)):
                raise ValueError("position_integral_balance: the gradient time integral must be zero at the echo")
            for (start, stop), gradient in zip(spans, gradients, strict=True):
                phase += GAMMA * length_scale * clock_scale * (rows[:, start:stop, :].sum(axis=1) @ gradient)
        else:
            widths = intervals[:, 1] - intervals[:, 0]
            net = widths @ gradients
            if np.linalg.norm(net) > 1e-12 * float(widths @ np.linalg.norm(gradients, axis=1)):
                raise ValueError("position_integral_balance: the gradient time integral must be zero at the echo")
            for (start, stop), gradient in zip(intervals, gradients, strict=True):
                span = _span_rows(entries, _frac(start, "interval start"), _frac(stop, "interval stop"))
                phase += GAMMA * length_scale * clock_scale * (rows[:, span, :].sum(axis=1) @ gradient)
    w = np.ones(n_w, dtype=np.float64)
    if compartment is not None:
        w *= pack.arrays["comp_static"] == compartment
    return w, w, np.exp(1j * phase[:, None])


def displacement_moments(pack, t1, t2, *, direction=None, compartment=None):
    """MSD, D(t) and K(t) between two stored instants, with a standard error for each.

    The difference is formed **per walker, before averaging**, so each standard error counts
    each walker once. ``direction`` projects the per-walker difference onto a unit vector;
    with no direction the three stored axes are read as three directions and their moments
    averaged. ``compartment`` restricts the read to one water (the stored label column).

    K is a ratio, ``<d^4> / <d^2>^2 - 3``; its standard error is formed by the delta method
    on the ratio of means, from each walker's influence value
    ``(d^4 - <d^4>)/<d^2>^2 - 2 <d^4> (d^2 - <d^2>)/<d^2>^3`` (averaged over the axes when
    no direction is given), so the walkers at the two times are never treated as
    independent. The errors are undefined (NaN) for fewer than two walkers.
    """
    if FEATURE not in pack.meta.get("requires", []):
        raise ValueError("position_integrals_missing: displacement moments read the stored instants; "
                         "this pack has no such column")
    record = _record_of(pack)
    entries, anchor, length_scale, _, spelling = _canonical(record)
    exact = spelling == "entries"
    a = _frac(t1, "t1")
    b = _frac(t2, "t2")
    if a == b:
        raise ValueError("position_integrals_moments: the two instants must differ")
    row_a = _instant_row(entries, anchor, a, exact=exact)
    row_b = _instant_row(entries, anchor, b, exact=exact)
    rows = np.asarray(pack.arrays[SOURCE], np.float64)
    d_a = np.zeros((rows.shape[0], 3)) if row_a is None else rows[:, row_a, :]
    d_b = np.zeros((rows.shape[0], 3)) if row_b is None else rows[:, row_b, :]
    delta = length_scale * (d_b - d_a)
    if compartment is not None:
        mask = np.asarray(pack.arrays["comp_static"]) == compartment
        if not mask.any():
            raise ValueError("position_integrals: the requested compartment has no walkers")
        delta = delta[mask]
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
    m2 = np.array([np.mean(x ** 2) for x in axes])
    m4 = np.array([np.mean(x ** 4) for x in axes])
    if np.any(m2 <= 0):
        raise ValueError("position_integrals_moments_degenerate: the mean squared displacement is zero, "
                         "so D(t) and K(t) are undefined")
    msd = float(m2.mean())
    dt = float(b - a)
    kurt = float((m4 / m2 ** 2 - 3.0).mean())
    if n >= 2:
        msd_infl = np.mean([x ** 2 for x in axes], axis=0) - msd
        msd_se = float(np.std(msd_infl, ddof=1) / np.sqrt(n))
        k_infl = np.mean([(x ** 4 - m4[i]) / m2[i] ** 2 - 2 * m4[i] * (x ** 2 - m2[i]) / m2[i] ** 3
                          for i, x in enumerate(axes)], axis=0)
        k_se = float(np.std(k_infl, ddof=1) / np.sqrt(n))
    else:
        msd_se = k_se = float("nan")
    return {
        "msd": msd, "msd_se": msd_se,
        "D": msd / (2.0 * abs(dt)), "D_se": msd_se / (2.0 * abs(dt)),
        "K": kurt, "K_se": k_se,
        "dt_s": dt, "n_walkers": int(n),
        "t1_s": _text(a), "t2_s": _text(b),
        "direction": None if u is None else [float(x) for x in u],
    }


def scale_record(meta, record, *, length, clock):
    """Carry the column through a similarity view, keeping the stored rows byte-identical.

    The similarity is applied in float64 when forming a phase or a moment: the displacements
    scale by ``length``, a stretch's integral additionally by ``clock`` (the moved walk's
    durations), and every edge and instant moves to ``t * clock``, stated exactly. The
    gradient limit divides by ``length * clock`` and the largest q by ``length``.
    """
    if "edges_s" in record:
        edges = [t * clock for t in record["edges_s"]]
        result = {**record, "edges_s": edges,
                  "entries": [dict(kind="stretch", from_s=a, to_s=b, units="m s") for a, b in zip(edges, edges[1:])],
                  "step_s": record["step_s"] * clock, "block_s": record["block_s"] * clock,
                  "gradient_t_per_m_max": record["gradient_t_per_m_max"] / (length * clock)}
        if record["band_hz"] is not None:
            result["band_hz"] = record["band_hz"] / clock
        for key in ("ordered_edges_s", "extra_edges_s"):
            if key in record:
                result[key] = [t * clock for t in record[key]]
        native_scale = record["view_scale"] if "view_scale" in record else 1.0
        result["view_scale"] = native_scale * length * clock
    else:
        entries, anchor, _, _, _ = _canonical(record)
        clock_exact = _frac(clock, "clock")
        moved = []
        for e in entries:
            item = {"kind": e["kind"]}
            if e["kind"] == "stretch":
                item.update(from_s=_text(e["t0"] * clock_exact), to_s=_text(e["t1"] * clock_exact), units="m s")
            else:
                item["time_s"] = _text(e["t0"] * clock_exact)
            moved.append(item)
        result = {**record, "entries": moved, "anchor_s": _text(entries[anchor]["t0"] * clock_exact),
                  "view_length_scale": float(record["view_length_scale"]) * length,
                  "view_clock_scale": float(record["view_clock_scale"]) * clock,
                  "gradient_t_per_m_max": record["gradient_t_per_m_max"] / (length * clock),
                  "q_max_rad_per_m": record["q_max_rad_per_m"] / length,
                  "walk_step_s": record["walk_step_s"] * clock}
        if record["band_hz"] is not None:
            result["band_hz"] = record["band_hz"] / clock
    meta["walk_params"][SOURCE] = result
    meta["compression"]["channels"][SOURCE] = result


def scaled_view(pack, *, length, clock, diffusivity):
    """The pack read as the walk at ``length`` times the size and ``clock`` times the clock.

    Every pool's diffusivity scales by the same ratio (the similarity scales all of them
    together); ``substrate.scaled`` has already applied the ``length`` squared factor.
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
    meta = {**pack.meta, "walk_params": new_wp, "substrate": spec.to_dict(),
            "compression": {**pack.meta["compression"], "channels": dict(pack.meta["compression"]["channels"])}}
    scale_record(meta, wp[SOURCE], length=length, clock=clock)
    return type(pack)(pack.arrays, meta, source=pack.source)


def prefix_view(pack, t):
    """The pack cut at time ``t``: the column's entries past ``t`` are dropped.

    The anchor (the zero row) is kept whatever its time; an entry that would cross ``t`` is
    dropped whole, never cut. A read at a dropped instant or edge is refused, naming the
    nearest stored one that remains.
    """
    if FEATURE not in pack.meta.get("requires", []):
        raise ValueError("position_integrals_missing: a prefix read cuts the stored instants and stretches; "
                         "this pack has no such column")
    cut = _frac(t, "prefix time")
    record = _record_of(pack)
    entries, anchor, _, _, spelling = _canonical(record)
    walk_t = float(pack.meta["walk_params"]["T_max"])
    if float(cut) > walk_t * (1 + 1e-12):
        raise ValueError(f"position_integrals_prefix: {float(cut):g} s lies past the walk's {walk_t:g} s")
    keep = [i for i, e in enumerate(entries) if i == anchor or e["t1"] <= cut]
    if len(keep) < 2:
        raise ValueError(f"position_integrals_prefix: the cut at {float(cut):g} s leaves no stored entry beside "
                         "the anchor")
    rows = [e["row"] for i, e in enumerate(entries) if i in keep and e["row"] is not None]
    arrays = dict(pack.arrays)
    arrays[SOURCE] = np.asarray(pack.arrays[SOURCE])[:, rows, :]
    meta = dict(pack.meta)
    meta["walk_params"] = dict(pack.meta["walk_params"])
    meta["walk_params"]["T_max"] = min(walk_t, float(cut))
    if spelling == "edges":
        kept = [e for i, e in enumerate(entries) if i in keep and e["kind"] == "stretch"]
        edges = [float(entries[anchor]["t0"])] + [float(e["t1"]) for e in kept]
        new_record = dict(record, edges_s=edges,
                          entries=[dict(kind="stretch", from_s=a, to_s=b, units="m s")
                                   for a, b in zip(edges, edges[1:])])
    else:
        new_record = dict(record)
        new_record["entries"] = [dict(record["entries"][i]) for i in keep]
        new_record["prefix_s"] = _text(cut)
    meta["walk_params"][SOURCE] = new_record
    meta["compression"] = {**pack.meta["compression"], "channels": dict(pack.meta["compression"]["channels"])}
    meta["compression"]["channels"][SOURCE] = new_record
    return type(pack)(arrays, meta, source=pack.source)
