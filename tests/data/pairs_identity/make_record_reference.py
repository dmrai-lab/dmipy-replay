"""Record ``tde_record_reference.json``: for every tde case of the identity sweep, the sha256 of the build record WITHOUT
``b_per_pair`` and the ``b_per_pair`` values themselves, made on main's code (commit ``8acfafe``), where ``b_per_pair`` was
the closed-form square b of each pair. The record now states the b of the samples the plan assembled (float32 ``G``), which
agrees to within 1e-7 relative; every other field of the record must be byte-identical.

``PYTHONPATH=<tree of 8acfafe> python make_record_reference.py <tree> 8acfafe``. Never re-record to make a failing test pass.
"""
import json
import sys
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import pairs_identity_cases as pic  # noqa: E402
import dmipy_replay  # noqa: E402

tree, commit = Path(sys.argv[1]).resolve(), sys.argv[2]
assert Path(dmipy_replay.__file__).resolve().is_relative_to(tree), f"imported {dmipy_replay.__file__}, not {tree}"
out = {}
for name, make in pic.cases().items():
    if not name.startswith("tde/"):
        continue
    record = dict(make().build_record)
    b = record.pop("b_per_pair")
    out[name] = dict(rest=sha256(pic.canon(record)).hexdigest(), b_per_pair=b.tolist())
(HERE / "tde_record_reference.json").write_text(json.dumps(dict(made_from_commit=commit, records=out), indent=1, sort_keys=True) + "\n")
print(len(out), "cases; commit", commit)
