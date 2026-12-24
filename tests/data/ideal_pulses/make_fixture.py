"""Regenerate the idealised-pulse fixtures in the writer's form (feature position_integrals/2).

Two packs, written with the reader's own container writer and the lab's stream codec, so the
reader's tests open real files in the form `docs/ideal-pulses.md` describes:

- ``free.rpk`` — free diffusion, two waters (labels 0 and 1, D = 2.3 and 1.0 µm²/ms), 512
  walkers on a 5e-5 s grid to 0.1 s. Entries: instants at 0, 0.01, 0.02 (the anchor, the zero
  row), 0.03, 0.05, 0.07 s and stretches over [0.03, 0.05] and [0.05, 0.07] s (equal durations,
  so a balanced lobe pair reads them). The path is
  exact in distribution at every grid time (Gaussian increments), so the instants carry no
  step error; the stretches are trapezoid sums on the 5e-5 s grid.
- ``sphere.rpk`` — diffusion in a reflecting sphere of radius 5 µm, D = 2.3 µm²/ms, 512
  walkers on a 5e-6 s grid to 0.1 s, mirror reflection at the wall, uniform start. Entries:
  instants at 0, 0.05, 0.06 (the anchor), 0.07, 0.09 s — all past 4 R²/D except the start,
  where positions are independent uniforms in the sphere to within e^-18, so the exact
  long-time limits apply (MSD per axis 2R²/5, K = -3/7, pair signal |F(q)|²).

Both follow the writer's conventions: times as exact rational text, the anchor instant
declared as the zero row (no stream), the start instant at time 0 declared, each entry's
whole numbers stochastically rounded on its ``number_step`` lattice (derived from the
rounding budget and the largest q or G, as the writer derives them), depth in signed bits,
and each entry coded with the lab's codec into its own stream and chunk table.
``ideal-position-example.rpk`` beside them is the writer's own example pack, brought in as
it is with its sha256.

Run this script to refresh the two packs and ``SHA256SUMS``; the tests check the sha256 of
every file they open. ``build_free`` / ``build_sphere`` also serve the repetition tests with
fresh seeds.
"""
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from dmipy_analytic.constants import GAMMA

from dmipy_replay.replay.codec import CODEC, MAX_BITS, encode_chunks
from dmipy_replay.replay.container import write_safetensors

ROOT = Path(__file__).parent
NOTICE = "Idealised pulses, not playable on a scanner"
Q_MAX = 1e6                  # rad/m, the largest q the packs certify
G_MAX = 1.2                  # T/m, the largest gradient they certify
BUDGET = 3 ** 0.5 * 1e-3     # rad, the rounding budget (phase), as the writer's example
CHUNK = 512                  # walkers per coded chunk (a power of two)


def _text(fr):
    return str(Fraction(fr))


def _frac(x):
    """A float as the exact rational of its decimal text, as the writer states times."""
    return Fraction(str(x))


def _precision(kind):
    """The writer's lattice: number_step = budget / (sqrt(3) * sensitivity)."""
    sensitivity = Q_MAX if kind == "instant" else GAMMA * G_MAX
    return BUDGET / (np.sqrt(3) * sensitivity), sensitivity


def _round_row(values, number_step, entry, seed):
    """Stochastic rounding on the declared lattice, keyed by the entry, as the writer does."""
    identity = f"{entry['kind']}:{entry.get('time_s', entry.get('from_s'))}".encode("ascii")
    counter = np.random.PCG64(np.random.SeedSequence([seed, *identity]))
    scaled = np.asarray(values, np.float64) / number_step
    lower = np.floor(scaled)
    rounded = lower + (np.random.Generator(counter).random(scaled.shape) < scaled - lower)
    rounded = rounded.astype(np.int64)
    error = np.linalg.norm(rounded * number_step - values, axis=1)
    return rounded, float(error.max())


def _entry_meta(entry, values, anchor_text, seed):
    """One entry's descriptor row and coded arrays, in the writer's form."""
    item = {k: v for k, v in entry.items() if k != "index"}
    item["anchor_s"] = anchor_text
    if values is None:                                   # the anchor: the zero row
        item.update(rounding_max=0.0, number_step=None, rounding_phase_max=0.0,
                    zero=True, bits=0, stream=None, chunks=None)
        return item, {}
    number_step, sensitivity = _precision(entry["kind"])
    rounded, rounding_max = _round_row(values, number_step, entry, seed)
    magnitude = max(int(rounded.max()), -1 - int(rounded.min()))
    bits = 1 + max(0, magnitude).bit_length()
    if bits > MAX_BITS:
        raise ValueError(f"entry requires {bits} bits; the codec holds at most {MAX_BITS}")
    stream = f"position_integrals_{entry['index']}"
    chunks = f"position_integrals_{entry['index']}_chunks"
    stream_arr, chunks_arr = encode_chunks(rounded, bits, CHUNK, codec=CODEC)
    arrays = {stream: stream_arr, chunks: chunks_arr}
    item.update(rounding_max=rounding_max, number_step=number_step,
                rounding_phase_max=sensitivity * rounding_max, zero=False, bits=bits,
                stream=stream, chunks=chunks)
    return item, arrays


def _declare(spec):
    """Entry declarations in the writer's form: instants and stretches on the exact clock."""
    entries = []
    for kind, left, right in spec:
        if kind == "instant":
            entries.append({"kind": "instant", "time_s": _text(left), "units": "m"})
        else:
            entries.append({"kind": "stretch", "from_s": _text(left), "to_s": _text(right),
                            "units": "m s"})
    for i, e in enumerate(entries):
        e["index"] = i                                   # maker-internal; not written
    return entries


def _entry_times(entries):
    times = set()
    for e in entries:
        if e["kind"] == "instant":
            times.add(Fraction(e["time_s"]))
        else:
            times.add(Fraction(e["from_s"]))
            times.add(Fraction(e["to_s"]))
    return sorted(times)


def _record(entries_meta, anchor, duration, step, steps, diffusivity, entries):
    roundoff = float(sum(e["rounding_phase_max"] for e in entries_meta))
    instant_max = [e["rounding_max"] for e in entries_meta if e["kind"] == "instant"]
    stretch_max = [e["rounding_max"] for e in entries_meta if e["kind"] == "stretch"]
    times = _entry_times(entries)
    shortest = min(b - a for a, b in zip(times, times[1:]))
    record = {
        "anchor_s": _text(anchor),
        "duration_s": _text(duration),
        "step_s": _text(step),
        "steps": steps,
        "diffusivity_m2_per_s": _text(diffusivity),
        "clock": "seconds from walk start",
        "shortest_interval_s": _text(shortest),
        "step_rule_substeps": {"step law": 1, "regime": 1, "collision lookup": 1, "declared times": 1},
        "frame": "substrate",
        "unwrapped": True,
        "notice": NOTICE,
        "bands_per_window": 0,
        "band_hz": None,
        "q_rad_per_m_max": Q_MAX,
        "gradient_t_per_m_max": G_MAX,
        "rounding_budget": BUDGET,
        "codec": CODEC,
        "chunk_walkers": CHUNK,
        "rounding_rule": "stochastic rounding",
        "pool_at_start": "comp_static",
        "pool_at_instants": "comp_static",
        "permeability": "sealed",
        "reserved": ["local_time_instants", "field_instants"],
        "rounding_signal_bound": roundoff,
        "rounding_max_m": max(instant_max),
        "rounding_max_m_s": max(stretch_max) if stretch_max else 0.0,
        # lab: fallback-ok a pack without stretches has no stretch rounding, so the bound is 0
        "start_position": "position_start",
        "entries": entries_meta,
    }
    return record, roundoff


def _meta(name, substrate, walk_params, record, roundoff, counts, step_error):
    floor = float(1 / np.sqrt(min(counts.values())))
    return {
        "id": name,
        "license": "CC0-1.0",
        "citation": "",
        "requires": ["position_integrals/2"],
        "substrate": substrate,
        "walk_params": walk_params,
        # the mirror is an independent copy, as a file round-trip leaves it
        "compression": {"K": 0, "channels": {"position_integrals": json.loads(json.dumps(record))}},
        "fidelity": {
            "certified": "rounding and variance bound",
            "continuum_step_error": step_error,
            "err_max": roundoff,
            "floor_max": floor,
            "per_voxel": {
                "floor_median": floor,
                "grid": {
                    "shape": [1, 1, 1],
                    "voxel_size_m": [2e-4, 2e-4, 2e-4],
                    "origin_m": [0.0, 0.0, 0.0],
                    "isocenter_m": [0.0, 0.0, 0.0],
                    "frame": "RAS",
                    "attach": "substrate",
                },
            },
            "pool_floors": {str(p): float(1 / np.sqrt(c)) for p, c in counts.items()},
        },
        "provenance": {},
    }


def _substrate(pools, box, description):
    return {
        "id": "analytic/freediffusion",
        "domain": {"box_min": [-box, -box, -box], "box_max": [box, box, box],
                   "boundary": ["open", "open", "open"], "surface_relaxivity": 0.0},
        "pools": pools,
        "walls": [],
        "seeding": {"pools": [p["id"] for p in pools], "rule": "uniform_by_volume",
                    "weights": "water_fraction", "positions": None},
        "validity": {"smallest_feature": 2 * box, "tiers": ["gradient"], "min_gap": None,
                     "mesh_edge_feature_ratio": None, "thinnest_shell": None},
        "frame": {"axis": [0.0, 0.0, 1.0], "in_plane": None, "source": None},
        "description": description,
        "nominal_field_T": None,
        "request": None,
        "realisation": None,
        "provenance": {"source": "analytic", "constructor": "fixture maker",
                       "transformations": []},
        "substrate_spec_version": "0.1",
    }


def _pools(spec):
    return [{"id": p, "name": name, "D": d, "water_fraction": w, "T2": None, "T1": None,
             "susceptibility": None} for p, name, d, w in spec]


def build_free(seed=20231):
    """Free diffusion, two waters, anchor at 0.02 s; ``(meta, arrays)`` in the writer's form."""
    rng = np.random.default_rng(seed)
    n_per, h, T = 256, 5e-5, 0.1
    steps = int(round(T / h))
    d_of = {0: 2.3e-9, 1: 1.0e-9}
    labels = np.repeat([0, 1], n_per).astype(np.int8)
    n = 2 * n_per
    box = 5e-5
    starts = rng.uniform(-box, box, size=(n, 3))
    x = starts.copy()
    path = np.empty((steps + 1, n, 3))
    path[0] = x
    for k in range(1, steps + 1):
        sigma = np.where(labels == 0, np.sqrt(2 * d_of[0] * h), np.sqrt(2 * d_of[1] * h))
        x = x + rng.normal(size=(n, 3)) * sigma[:, None]
        path[k] = x
    F = Fraction
    anchor = F(1, 50)                                     # 0.02 s
    declared = _declare([
        ("instant", F(0), None),
        ("instant", F(1, 100), None),                     # 0.01
        ("instant", anchor, None),                         # the anchor, the zero row
        ("instant", F(3, 100), None),                     # 0.03
        ("stretch", F(3, 100), F(1, 20)),                 # 0.03 - 0.05
        ("instant", F(1, 20), None),                      # 0.05
        ("stretch", F(1, 20), F(7, 100)),                 # 0.05 - 0.07
        ("instant", F(7, 100), None),                     # 0.07
    ])
    xa = path[int(round(float(anchor) / h))]
    entries_meta, arrays = [], {"comp_static": labels, "position_start": starts.astype(np.float32)}
    for e in declared:
        if e["kind"] == "instant":
            t = F(e["time_s"])
            values = None if t == anchor else path[int(round(float(t) / h))] - xa
        else:
            ka = int(round(float(F(e["from_s"])) / h))
            kb = int(round(float(F(e["to_s"])) / h))
            total = np.zeros((n, 3))
            for k in range(ka, kb):
                total += (0.5 * (path[k] + path[k + 1]) - xa) * h
            values = total
        item, coded = _entry_meta(e, values, _text(anchor), seed)
        entries_meta.append(item)
        arrays.update(coded)
    record, roundoff = _record(entries_meta, anchor, F(1, 10), _frac(h), steps, _frac(d_of[0]),
                               declared)
    pools = _pools([(0, "extra", d_of[0], 0.5), (1, "intra", d_of[1], 0.5)])
    walk_params = {"T_max": T, "diffusivity": d_of[0], "seed": seed, "first_walker": 0,
                   "n_walkers": n, "block": {"h": h, "n_blocks": steps},
                   "position_integrals": record}
    meta = _meta("free", _substrate(pools, box, "free diffusion, two waters (fixture)"),
                 walk_params, record, roundoff, {0: n_per, 1: n_per},
                 "instants exact in distribution (Gaussian increments); stretches trapezoid "
                 "sums on the 5e-5 s grid")
    return meta, arrays


def build_sphere(seed=20232):
    """Reflecting sphere, anchor at 0.06 s; ``(meta, arrays)`` in the writer's form."""
    rng = np.random.default_rng(seed)
    n, h, T, R, D = 512, 5e-6, 0.1, 5e-6, 2.3e-9
    steps = int(round(T / h))
    F = Fraction
    anchor = F(3, 50)                                     # 0.06 s
    declared = _declare([
        ("instant", F(0), None),
        ("instant", F(1, 20), None),                      # 0.05
        ("instant", anchor, None),                        # the anchor, the zero row
        ("instant", F(7, 100), None),                     # 0.07
        ("instant", F(9, 100), None),                     # 0.09
    ])
    starts = rng.normal(size=(n, 3))
    starts /= np.linalg.norm(starts, axis=1, keepdims=True)
    starts *= (R * rng.random(n) ** (1.0 / 3.0))[:, None]
    x = starts.copy()
    want = {int(round(float(F(e["time_s"])) / h)) for e in declared}
    saved = {0: x.copy()}
    sigma = np.sqrt(2 * D * h)
    for k in range(1, steps + 1):
        x = x + rng.normal(size=(n, 3)) * sigma
        r = np.linalg.norm(x, axis=1)
        out = r > R
        if out.any():
            x[out] -= 2 * (r[out] - R)[:, None] * x[out] / r[out][:, None]
        if k in want:
            saved[k] = x.copy()
    xa = saved[int(round(float(anchor) / h))]
    entries_meta, arrays = [], {"comp_static": np.zeros(n, dtype=np.int8),
                                "position_start": starts.astype(np.float32)}
    for e in declared:
        t = F(e["time_s"])
        values = None if t == anchor else saved[int(round(float(t) / h))] - xa
        item, coded = _entry_meta(e, values, _text(anchor), seed)
        entries_meta.append(item)
        arrays.update(coded)
    record, roundoff = _record(entries_meta, anchor, F(1, 10), _frac(h), steps, _frac(D), declared)
    pools = _pools([(0, "intra", D, 1.0)])
    walk_params = {"T_max": T, "diffusivity": D, "seed": seed, "first_walker": 0,
                   "n_walkers": n, "block": {"h": h, "n_blocks": steps},
                   "position_integrals": record}
    meta = _meta("sphere", _substrate(pools, R, "diffusion in a reflecting sphere of radius 5 um (fixture)"),
                 walk_params, record, roundoff, {0: n},
                 "mirror reflection at the wall on the 5e-6 s grid; instants past 4 R^2/D "
                 "carry the exact long-time limits")
    return meta, arrays


def main():
    checks = []
    for name, builder in (("free", build_free), ("sphere", build_sphere)):
        meta, arrays = builder()
        file = ROOT / f"{name}.rpk"
        write_safetensors(file, arrays, {"rpk": json.dumps(meta)})
        checks.append(f"{hashlib.sha256(file.read_bytes()).hexdigest()}  {file.name}")
    example = ROOT / "ideal-position-example.rpk"
    if example.exists():
        checks.append(f"{hashlib.sha256(example.read_bytes()).hexdigest()}  {example.name}")
    both = ROOT / "column-and-bands.rpk"
    if both.exists():
        checks.append(f"{hashlib.sha256(both.read_bytes()).hexdigest()}  {both.name}")
    (ROOT / "SHA256SUMS").write_text("\n".join(checks) + "\n")
    print("\n".join(checks))


if __name__ == "__main__":
    main()
