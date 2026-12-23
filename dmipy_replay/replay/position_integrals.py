"""Exact integrals of the walked displacement on finite clock stretches."""
from math import isclose

import numpy as np

from dmipy_analytic.constants import GAMMA


FEATURE = "position_integrals/1"
SOURCE = "position_integrals"
NOTICE = "square lobes, not playable on a scanner"


def check(meta, arrays):
    """Check the payload against the walk clock and declared capabilities before replay."""
    declared = FEATURE in meta.get("requires", [])
    record = (meta.get("walk_params") or {}).get(SOURCE)
    if not declared and record is None and SOURCE not in arrays:
        return
    if not declared or not isinstance(record, dict) or SOURCE not in arrays or "comp_static" not in arrays:
        raise ValueError("position_integrals: feature, header and payload must agree")
    wp = meta["walk_params"]
    edges = np.asarray(record["edges_s"], dtype=np.float64)
    values = arrays[SOURCE]
    labels = arrays["comp_static"]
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
                for a, b in zip(edges, edges[1:])]
    if record["entries"] != expected:
        raise ValueError("position_integrals.entries: rows must match the declared stretches")
    limit = record["gradient_t_per_m_max"]
    if not np.isfinite(limit) or limit < 0:
        raise ValueError("position_integrals.gradient_t_per_m_max: invalid limit")


def _edge_index(edges, time):
    right = int(np.searchsorted(edges, time))
    nearest = edges[max(0, right - 1): min(len(edges), right + 1)]
    for edge in nearest:
        if isclose(time, float(edge), rel_tol=1e-12, abs_tol=1e-15):
            return int(np.searchsorted(edges, edge))
    raise ValueError(f"position_integral_edge_missing: {time:g} s; nearest stored edges {nearest.tolist()} s")


def walker_signals(pack, waveform, *, orientation, compartment):
    if FEATURE not in pack.meta.get("requires", []):
        raise ValueError("position_integrals_missing: square lobes require stored position integrals")
    record = pack.meta["walk_params"][SOURCE]
    if waveform["pulse_shape"] != "square" or waveform["sequence_notice"] != NOTICE:
        raise ValueError("position_integral_lobe_shape: allowed shape is square")
    intervals = np.asarray(waveform["intervals_s"], dtype=np.float64)
    gradients = np.asarray(waveform["gradients_t_per_m"], dtype=np.float64)
    echo = float(waveform["echo_s"])
    limit = pack.meta["walk_params"]["T_max"]
    if not np.isfinite(echo) or not 0 < echo <= limit:
        raise ValueError(f"position_integral_window: echo_s {echo:g} s exceeds the walk limit {limit:g} s")
    if (intervals.ndim != 2 or intervals.shape[1] != 2 or len(intervals) == 0
            or gradients.shape != (len(intervals), 3) or not np.isfinite(gradients).all()
            or not np.isfinite(intervals).all() or np.any(intervals[:, 1] <= intervals[:, 0])
            or np.any(intervals[1:, 0] < intervals[:-1, 1]) or intervals[-1, 1] > echo):
        raise ValueError("position_integrals: state finite nonoverlapping intervals and one gradient vector for each")
    maximum = float(np.linalg.norm(gradients, axis=1).max())
    certified = record["gradient_t_per_m_max"]
    if maximum > certified and not isclose(maximum, certified, rel_tol=1e-12):
        raise ValueError(f"position_integral_gradient_limit: {maximum:g} T/m exceeds the certified {certified:g} T/m")
    edges = np.asarray(record["edges_s"])
    spans = [(_edge_index(edges, start), _edge_index(edges, stop)) for start, stop in intervals]
    widths = np.array([edges[stop] - edges[start] for start, stop in spans])
    net = widths @ gradients
    if np.linalg.norm(net) > 1e-12 * float(widths @ np.linalg.norm(gradients, axis=1)):
        raise ValueError("position_integral_balance: the gradient time integral must be zero at the echo")
    if orientation is not None:
        gradients = gradients @ pack.pose_rotation(orientation)
    phase = np.zeros(pack.n_walkers, dtype=np.float64)
    rows = pack.arrays[SOURCE]
    for (start, stop), gradient in zip(spans, gradients, strict=True):
        phase += rows[:, start:stop, :].sum(axis=1, dtype=np.float64) @ gradient
    w = np.ones(pack.n_walkers, dtype=np.float64)
    if compartment is not None:
        w *= pack.arrays["comp_static"] == compartment
    return w, w, np.exp(1j * GAMMA * (record["view_scale"] if "view_scale" in record else 1.0) * phase[:, None])


def only(meta):
    record = (meta.get("walk_params") or {}).get(SOURCE)
    return record is not None and record["band_hz"] is None


def scale_record(meta, record, *, length, clock):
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
    # Keep stored float32 rows byte-identical. Apply the similarity in float64 when forming the phase.
    native_scale = record["view_scale"] if "view_scale" in record else 1.0
    result["view_scale"] = native_scale * length * clock
    meta["walk_params"][SOURCE] = result
    meta["compression"]["channels"][SOURCE] = result


def scaled_view(pack, *, length, clock, diffusivity):
    wp = pack.meta["walk_params"]
    block = {**wp["block"], "h": wp["block"]["h"] * clock}
    new_wp = {**wp, "T_max": wp["T_max"] * clock, "diffusivity": diffusivity, "block": block}
    spec = pack.substrate.scaled(length) if length != 1 else pack.substrate
    spec = spec.replace(D={pool.name: diffusivity for pool in spec.pools})
    meta = {**pack.meta, "walk_params": new_wp, "substrate": spec.to_dict(),
            "compression": {**pack.meta["compression"], "channels": dict(pack.meta["compression"]["channels"])}}
    scale_record(meta, wp[SOURCE], length=length, clock=clock)
    return type(pack)(pack.arrays, meta, source=pack.source)
