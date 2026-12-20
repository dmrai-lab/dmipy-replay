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
    differ = {k for k, v in got.items() if v != want[k]}
    if not name.startswith("pgse/"):
        # dde / tde: the one stated deviation is the sign bit of a ZERO sample of G (-0.0 where the old waveform,
        # built in the effective frame and multiplied by the 180's sign, had it); every value, and every other field,
        # is identical
        differ -= {"G"}
    assert differ == set(), "fields that differ from the reference"


@pytest.mark.parametrize("name", sorted(n for n in CASES if not n.startswith("pgse/")))
def test_dde_tde_differ_only_in_the_sign_of_zeros(name):
    """The G of dde / tde equals the reference's value for value: ``G + 0.0`` has no signed zero left to differ in."""
    got = pic.fingerprint(CASES[name]())
    assert got["G_values"] == REFERENCE[name]["G_values"]
