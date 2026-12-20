"""Record ``ogse_reference.json``: the fingerprints of the OGSE sweep (tests/pairs_identity_cases.py, ``_ogse_cases``).

Run ONCE, on the code BEFORE OGSE was made a pair of the one spin-echo plan (main, commit ``8acfafe``): extract that commit
(``git archive 8acfafe | tar -x -C <empty dir>``), then run this file with that tree's package first on ``PYTHONPATH``:
``PYTHONPATH=<tree> python make_ogse_reference.py <tree> 8acfafe``. A case that refuses records its message; the file states the
commit it was made from. Never re-record to make a failing test pass.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import pairs_identity_cases as pic  # noqa: E402
import dmipy_replay  # noqa: E402

tree, commit = Path(sys.argv[1]).resolve(), sys.argv[2]
assert Path(dmipy_replay.__file__).resolve().is_relative_to(tree), f"imported {dmipy_replay.__file__}, not {tree}"
prints = pic.fingerprints(("ogse",))
(HERE / "ogse_reference.json").write_text(json.dumps(dict(made_from_commit=commit, fingerprints=prints), indent=1, sort_keys=True) + "\n")
print(len(prints), "cases,", sum("error" in v for v in prints.values()), "refused; commit", commit)
