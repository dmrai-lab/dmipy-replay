"""Make ``two_windows.rpk``: three molecules at rest between two closed plates, their wall contact given by hand in two windows.

    python make_two_windows.py OUT.rpk

Each window lasts 0.5 ms and has the instants 0.125, 0.25 and 0.5 ms. ``SUMS`` are the whole units counted at them, for the face of the
membrane (2 um from the reflecting end of the box) and for that end. Stored by ``tests/contact_sum_encoder.py``.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from contact_sum_encoder import assemble, encode_entry                       # noqa: E402
from dmipy_replay.replay.container import write_safetensors                   # noqa: E402

UNIT, D, INSTANTS = 2.0 ** -27, 2e-9, (1.25e-4, 2.5e-4, 5e-4)
FACES, BITS = ("membrane.inside", "box.low"), (6, 5)
#: window, face, molecule, instant
SUMS = np.array([[[[0, 16, 16, 32], [0, 4, 4, 12], [0, 0, 0, 0]], [[0, 8, 24, 32], [0, 0, 0, 0], [0, 0, 0, 0]]],
                 [[[0, 0, 32, 32], [0, 0, 0, 16], [0, 0, 0, 0]], [[0, 0, 0, 0], [0, 0, 0, 8], [0, 0, 0, 0]]]])
HEADER = {
    "rpk_schema_version": "0.7", "id": "two-windows-of-contact",
    "compression": {"method": "bridge_dst", "K": 1, "walker_preserving": True, "container": [{"bands": [0, 1], "bits": 8}],
                    "temporal_bandwidth_hz": 1000, "channels": {"compartment": {"channel": "compartment", "columns": [{"name": "comp", "kind": "static"}]}}},
    "walk_params": {"n_walkers": 3, "T_max": 1e-3, "diffusivity": D, "seed": 0, "block": {"h": 1.25e-4, "n_blocks": 8},
                    "qv": {"positions": [0, 0, 0], "local_time": 0}, "windows": {"n": 2, "T": 5e-4, "walks": [{"first": 0, "last": 1, "seed": 0}]}},
    "replay_envelope": {"gradient": True, "bulk_relaxation": True, "surface_relaxivity": True, "field": False, "magnetization_transfer": False,
                        "diffusivity_fixed": True, "tissue": {"rho2_over_D_max": 1e-3 / D},
                        "acquisition": {"bound": "envelope", "name": "test", "band_hz": 1e6, "G_max": 10.0, "B0_list": [], "b_max": 3e9}},
    "provenance": {}, "license": "CC0-1.0", "citation": "Wall contact given by hand",
    "substrate": {
        "id": "two-closed-plates", "substrate_spec_version": "0.1", "description": "water between a membrane and the reflecting end of the box",
        "domain": {"box_min": [0, -2e-5, -2e-5], "box_max": [5e-6, 2e-5, 2e-5], "boundary": ["reflect", "open", "open"], "surface_relaxivity": 0},
        "pools": [{"id": i, "name": name, "D": D, "water_fraction": 1, "T2": None, "T1": None, "susceptibility": None} for i, name in enumerate(("extra", "intra"))],
        "walls": [{"name": "membrane", "surface": {"kind": "plane", "point": [2e-6, 0, 0], "normal": [1, 0, 0]}, "inside_pool": 1, "outside_pool": 0,
                   "permeability": {"in_to_out": 0.0, "out_to_in": 0.0}, "surface_relaxivity": {"inside": 0, "outside": 0}, "mt_reactivity": {"inside": 0, "outside": 0}}],
        "seeding": {"pools": [1], "rule": "uniform_by_volume", "weights": "water_fraction", "positions": None},
        "validity": {"smallest_feature": 2e-6, "tiers": ["gradient", "relaxation", "surface"], "min_gap": None, "mesh_edge_feature_ratio": None, "thinnest_shell": None},
        "frame": {"axis": [0, 0, 1], "in_plane": None, "source": None}, "nominal_field_T": None, "request": None, "realisation": None, "provenance": None}}


def main(out):
    arrays = {"comp_static": np.ones(3, np.int8)}
    for w, prefix in enumerate(("", "s1/")):
        before = SUMS[:w, ..., -1].sum(axis=0) * UNIT
        encoded = [encode_entry(SUMS[w, e] * UNIT, UNIT, bits=BITS[e], faces=(FACES[e],), D=D, rho_max=3e-5, start=before[e] if w else None) for e in range(2)]
        for e, (_, entry) in enumerate(encoded):
            entry["largest_growth"] = int(np.diff(SUMS[:, e], axis=-1).max())
        contact, chan = assemble(encoded, n_intervals=3, instants_s=INSTANTS, prefix=prefix)
        arrays |= contact
        arrays[prefix + "pos_band_scale"] = np.zeros((1, 3, 1), np.float32)
        for axis in "xyz":
            arrays[f"{prefix}pos_{axis}_b0"], arrays[f"{prefix}pos_{axis}_ends"] = np.zeros((3, 1), np.int8), np.zeros((3, 2), np.float32)
    header = json.loads(json.dumps(HEADER))
    header["compression"]["channels"]["boundary_local_time"] = chan
    write_safetensors(out, arrays, {"rpk": json.dumps(header, separators=(",", ":"))})


if __name__ == "__main__":
    main(sys.argv[1])
