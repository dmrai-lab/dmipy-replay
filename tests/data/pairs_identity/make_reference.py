"""Record ``reference.json``: the fingerprints of the pgse / dde / tde sweep (tests/pairs_identity_cases.py).

Run ONCE, on the code BEFORE the pair builders were unified (``git checkout <base> && python make_reference.py``);
the file records the commit it was made from. Never re-record to make a failing test pass.
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import pairs_identity_cases as pic  # noqa: E402

commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE, check=True).stdout.strip()
prints = pic.fingerprints()
(HERE / "reference.json").write_text(json.dumps(dict(made_from_commit=commit, fingerprints=prints), indent=1, sort_keys=True) + "\n")
print(len(prints), "cases,", sum("error" in v for v in prints.values()), "refused; commit", commit)
