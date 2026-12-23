"""Regenerate the idealised-pulse fixtures: small packs in the second-version form.

Two packs, both written with the reader's own container writer (safetensors, the meta JSON
in ``__metadata__["rpk"]``), so the reader's tests open real files:

- ``free.rpk``: free diffusion, two waters (labels 0 and 1, D = 2.3 and 1.0 um^2/ms), 512
  walkers on a 5e-5 s step grid to 0.1 s. The anchor is at 0.02 s; instants at 0.01, 0.03,
  0.05, 0.08 s; stretches over [0.03, 0.05] and [0.05, 0.08] s, summed by each step's
  midpoint displacement from the anchor times the step (the writer's own rule). The path is
  exact in distribution at every grid time (Gaussian increments), so the instants carry no
  step error; the stretches carry the midpoint rule's integration error on the 5e-5 s grid.
- ``sphere.rpk``: diffusion in a reflecting sphere of radius 5 um, D = 2.3 um^2/ms, 512
  walkers on a 5e-6 s grid to 0.1 s, mirror reflection at the wall, uniform start. The
  anchor is at 0.06 s; instants at 0.05, 0.07, 0.09 s — all past 4 R^2/D, where positions
  are independent uniforms in the sphere to within e^-18, so the exact long-time oracles
  apply (MSD per axis 2R^2/5 between two instants, K = -3/7, pair signal |F(q)|^2 with the
  sphere form factor F). The walk's own step error (5e-6 s grid, mirror reflection) is
  stated here and covered by the tests' Monte Carlo tolerances.

Both columns store whole numbers of a stated step (2^-33 m, and 2^-33 m s for the free
pack's stretches), rounded to nearest, losslessly in float32 (the step is a power of two
and every multiple fits the mantissa — the maker asserts it). Run this script to refresh
the packs and their checksums; the tests check the sha256 of every file they open.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from dmipy_replay.replay.container import write_safetensors

ROOT = Path(__file__).parent
STEP_M = 2.0 ** -33          # the stated step of the stored whole numbers (m; m s for stretches)
NOTICE = "idealised pulses, not playable on a scanner"
Q_MAX = 1e6                  # rad/m (1 rad/um)
G_MAX = 1.2                  # T/m


def _quantize(values, step):
    """Whole numbers of ``step``, rounded to nearest, stored losslessly in float32."""
    k = np.rint(np.asarray(values, np.float64) / step)
    assert np.abs(k).max() < 2 ** 24, "the multiples must fit the float32 mantissa"
    out = (k * step).astype(np.float32)
    assert np.all(np.asarray(out, np.float64) == k * step), "float32 must hold the multiples exactly"
    return out, float(np.abs(np.asarray(values, np.float64) - k * step).max()), int(np.abs(k).max()).bit_length() + 1


def _record(entries, anchor_s, step_m, rounding_m, depth, walk_step, with_stretches,
            rounding_m_s=None, depth_s=None):
    record = {
        "kinds": sorted({e["kind"] for e in entries}),
        "entries": entries,
        "anchor_s": anchor_s,
        "array": "position_integrals",
        "frame": "substrate",
        "sequence_notice": NOTICE,
        "field": "unavailable",
        "relaxation": "unavailable",
        "band_hz": None,
        "step_m": step_m,
        "depth_bits": depth,
        "rounding_max_m": rounding_m,
        "walk_step_s": walk_step,
        "q_max_rad_per_m": Q_MAX,
        "gradient_t_per_m_max": G_MAX,
        "view_length_scale": 1.0,
        "view_clock_scale": 1.0,
        "labels": {"column": "comp_static", "at": "the start and every instant"},
        "storage": "float32 whole numbers of the stated step, rounded to nearest",
        "clock": "seconds from walk start",
    }
    if with_stretches:
        record["step_m_s"] = STEP_M
        record["rounding_max_m_s"] = rounding_m_s
        record["depth_bits_s"] = depth_s
    return record


def _meta(name, substrate, walk_params, record, n_walkers, err_max, floor):
    return {
        "id": name,
        "license": "CC0-1.0",
        "citation": "",
        "requires": ["position_integrals/1"],
        "substrate": substrate,
        "walk_params": walk_params,
        "compression": {"channels": {"position_integrals": record}},
        "fidelity": {
            "certified": "rounding bound and Monte Carlo floor of this fixture",
            "continuum_step_error": "stated in the fixture README",
            "err_max": err_max,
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
            "pool_floors": {"0": floor},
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


def build_free(seed=20231):
    """Free diffusion, two waters, anchor at 0.02 s, instants and stretches; ``(meta, arrays)``."""
    rng = np.random.default_rng(seed)
    n_per, h, T = 256, 5e-5, 0.1
    steps = int(round(T / h))
    d_of = {0: 2.3e-9, 1: 1.0e-9}
    labels = np.repeat([0, 1], n_per).astype(np.int16)
    n = 2 * n_per
    anchor_step = int(round(0.02 / h))
    instant_steps = {0.01: int(round(0.01 / h)), 0.03: int(round(0.03 / h)),
                     0.05: int(round(0.05 / h)), 0.08: int(round(0.08 / h))}
    stretch_spans = [(0.03, 0.05), (0.05, 0.08)]
    box = 5e-5
    x = rng.uniform(-box, box, size=(n, 3))
    path = np.empty((steps + 1, n, 3))
    path[0] = x
    for k in range(1, steps + 1):
        sigma = np.where(labels == 0, np.sqrt(2 * d_of[0] * h), np.sqrt(2 * d_of[1] * h))
        x = x + rng.normal(size=(n, 3)) * sigma[:, None]
        path[k] = x
    xa = path[anchor_step]
    rows = []
    for t, k in instant_steps.items():
        rows.append(path[k] - xa)
    for a, b in stretch_spans:
        ka, kb = int(round(a / h)), int(round(b / h))
        total = np.zeros((n, 3))
        for k in range(ka, kb):
            mid = 0.5 * (path[k] + path[k + 1]) - xa
            total += mid * h
        rows.append(total)
    # entry order: instant 0.01, anchor 0.02, instant 0.03, stretch 0.03-0.05,
    #              instant 0.05, stretch 0.05-0.08, instant 0.08
    entries = [
        {"kind": "instant", "time_s": "0.01"},
        {"kind": "anchor", "time_s": "0.02"},
        {"kind": "instant", "time_s": "0.03"},
        {"kind": "stretch", "from_s": "0.03", "to_s": "0.05", "units": "m s"},
        {"kind": "instant", "time_s": "0.05"},
        {"kind": "stretch", "from_s": "0.05", "to_s": "0.08", "units": "m s"},
        {"kind": "instant", "time_s": "0.08"},
    ]
    # rows holds the four instants (0.01, 0.03, 0.05, 0.08) then the two stretches
    instant_rows = rows[:4]
    stretch_rows = rows[4:]
    q_inst, r_inst, depth = _quantize(np.stack(instant_rows, axis=1), STEP_M)
    q_str, r_str, depth_s = _quantize(np.stack(stretch_rows, axis=1), STEP_M)
    # stored row order matches the entries' non-anchor order:
    # instant 0.01, instant 0.03, stretch 0.03-0.05, instant 0.05, stretch 0.05-0.08, instant 0.08
    stored = np.stack([q_inst[:, 0], q_inst[:, 1], q_str[:, 0], q_inst[:, 2], q_str[:, 1], q_inst[:, 3]], axis=1)
    record = _record(entries, "0.02", STEP_M, r_inst, depth, h, True,
                     rounding_m_s=r_str, depth_s=depth_s)
    pools = [
        {"id": 0, "name": "extra", "D": d_of[0], "water_fraction": 0.5, "T2": None, "T1": None,
         "susceptibility": None},
        {"id": 1, "name": "intra", "D": d_of[1], "water_fraction": 0.5, "T2": None, "T1": None,
         "susceptibility": None},
    ]
    substrate = _substrate(pools, box, "free diffusion, two waters (fixture)")
    walk_params = {"T_max": T, "diffusivity": d_of[0], "seed": seed, "first_walker": 0,
                   "n_walkers": n, "block": {"h": h, "n_blocks": steps},
                   "position_integrals": record}
    err_max = Q_MAX * r_inst + 2 * np.pi * G_MAX * r_str
    meta = _meta("free", substrate, walk_params, record, n, err_max, 1.0 / np.sqrt(n))
    return meta, {"position_integrals": stored, "comp_static": labels}


def build_sphere(seed=20232):
    """Reflecting sphere, anchor at 0.06 s, instants at 0.05, 0.07, 0.09 s; ``(meta, arrays)``."""
    rng = np.random.default_rng(seed)
    n, h, T, R, D = 512, 5e-6, 0.1, 5e-6, 2.3e-9
    steps = int(round(T / h))
    anchor_step = int(round(0.06 / h))
    instant_steps = [int(round(t / h)) for t in (0.05, 0.07, 0.09)]
    want = sorted(set(instant_steps + [anchor_step]))
    x = rng.normal(size=(n, 3))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    x *= (R * rng.random(n) ** (1.0 / 3.0))[:, None]
    saved = {}
    sigma = np.sqrt(2 * D * h)
    for k in range(1, steps + 1):
        x = x + rng.normal(size=(n, 3)) * sigma
        r = np.linalg.norm(x, axis=1)
        out = r > R
        if out.any():
            x[out] -= 2 * (r[out] - R)[:, None] * x[out] / r[out][:, None]
        if k in want:
            saved[k] = x.copy()
    xa = saved[anchor_step]
    rows = [saved[k] - xa for k in instant_steps]
    entries = [
        {"kind": "instant", "time_s": "0.05"},
        {"kind": "anchor", "time_s": "0.06"},
        {"kind": "instant", "time_s": "0.07"},
        {"kind": "instant", "time_s": "0.09"},
    ]
    q_inst, r_inst, depth = _quantize(np.stack(rows, axis=1), STEP_M)
    record = _record(entries, "0.06", STEP_M, r_inst, depth, h, False)
    pools = [{"id": 0, "name": "intra", "D": D, "water_fraction": 1.0, "T2": None, "T1": None,
              "susceptibility": None}]
    substrate = _substrate(pools, R, "diffusion in a reflecting sphere of radius 5 um (fixture)")
    walk_params = {"T_max": T, "diffusivity": D, "seed": seed, "first_walker": 0,
                   "n_walkers": n, "block": {"h": h, "n_blocks": steps},
                   "position_integrals": record}
    meta = _meta("sphere", substrate, walk_params, record, n, Q_MAX * r_inst, 1.0 / np.sqrt(n))
    labels = np.zeros(n, dtype=np.int16)
    return meta, {"position_integrals": q_inst, "comp_static": labels}


def main():
    checks = []
    for name, maker in (("free", build_free), ("sphere", build_sphere)):
        meta, arrays = maker()
        file = ROOT / f"{name}.rpk"
        write_safetensors(file, arrays, {"rpk": json.dumps(meta)})
        checks.append(f"{hashlib.sha256(file.read_bytes()).hexdigest()}  {file.name}")
    (ROOT / "SHA256SUMS").write_text("\n".join(checks) + "\n")
    print("\n".join(checks))


if __name__ == "__main__":
    main()
