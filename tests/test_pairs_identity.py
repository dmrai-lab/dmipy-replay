"""The pair builders (pgse, dde, tde) are byte-identical to the code that recorded the reference.

``tests/data/pairs_identity/reference.json`` holds, per call of the sweep in ``pairs_identity_cases``, the sha256 of
every stored field of the built sequence (G, dt, rf, timing, encoding, build_record, build_spec, family), made by
``make_reference.py`` on the code before the three builders shared one pair plan. Never re-record to pass.
"""
import json
from pathlib import Path

import pytest

import pairs_identity_cases as pic

REFERENCE = json.loads((Path(__file__).parent / "data" / "pairs_identity" / "reference.json").read_text())["fingerprints"]
CASES = pic.cases()


def test_reference_covers_the_sweep():
    assert sorted(REFERENCE) == sorted(CASES)
    counts = {family: sum(name.startswith(family + "/") for name in CASES) for family in ("pgse", "dde", "tde")}
    assert counts["pgse"] >= 40 and counts["dde"] >= 12 and counts["tde"] >= 20, counts


@pytest.mark.parametrize("name", sorted(CASES))
def test_byte_identical_to_reference(name):
    got = pic.fingerprint(CASES[name]())
    want = REFERENCE[name]
    assert "error" not in want
    assert {k: v for k, v in got.items() if v != want[k]} == {}, "fields that differ from the reference"
