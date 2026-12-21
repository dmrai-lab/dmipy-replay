"""Make ``writer_field_modes.json``: the writer's own field-source records for all three ``summation`` modes
(``none``, ``lattice``, ``lattice_near_far``) of the committed ``isolated_lumen.rpk`` cylinder, emitted by the
writer's ``HollowCylinderField.meta`` — the real records the strict isolated-source schema
(``dmipy_replay.replay.orbit.ISOLATED_SOURCE_SCHEMA``) and the probe-mutation test are checked against.

The ``none`` record is asserted equal to the record inside the committed ``isolated_lumen.rpk``; the two lattice
records are the same cylinders in a periodic cell (side 60 µm), read exactly and near / far.

Writer: dmipy-sim at commit 63d903c682025e3634154d63212e0ea5cbd5a3ac (public). Run with that checkout importable
(and its jax), the reader's checkout on the path:

    JAX_PLATFORMS=cpu PYTHONPATH=<dmipy-sim checkout>:<this checkout> python tests/data/make_writer_field_modes.py OUT

writes ``OUT/writer_field_modes.json`` and prints its sha256. Nothing here runs at test time. The reader's tests
open the committed file and check the sha256.
"""
import json
import sys
from hashlib import sha256
from pathlib import Path

CELL_SIDE = 60e-6              # m, the periodic cell the two lattice records are emitted in


def make(out_path):
    import jax
    if not hasattr(jax, "enable_x64"):          # the older jax of some environments: the alias the writer needs
        jax.enable_x64 = jax.experimental.enable_x64
    import dmipy_replay as dr
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField

    here = Path(__file__).parent
    pack = dr.read_rpk(here / "isolated_lumen.rpk", allow_uncertified=True)
    committed = pack.meta["compression"]["channels"]["susceptibility_grid"]["source"]
    modes = {
        "none": {},
        "lattice": {"L": CELL_SIDE, "read": "exact"},
        "lattice_near_far": {"L": CELL_SIDE, "read": "near_far"},
    }
    records = {
        mode: HollowCylinderField(committed["centers"], committed["inner_radii"], committed["outer_radii"],
                                 **options).meta
        for mode, options in modes.items()
    }
    assert records["none"] == committed
    assert all(record["summation"] == mode for mode, record in records.items())
    out_path.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    target = out / "writer_field_modes.json"
    make(target)
    print(sha256(target.read_bytes()).hexdigest(), "writer_field_modes.json")
