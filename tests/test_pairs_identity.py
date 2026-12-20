"""The spin-echo builders (pgse, ogse, dde, tde) are byte-identical to the code that recorded the reference.

``tests/data/pairs_identity/reference.json`` holds, per call of the sweep in ``pairs_identity_cases``, the sha256 of
every stored field of the built sequence (G, dt, rf, timing, encoding, build_record, build_spec, family), made by
``make_reference.py`` on the code before the three builders shared one pair plan. ``ogse_reference.json`` is the same for
every shape of OGSE (trapezoid, cosine, sine; refusals recorded by message), made by ``make_ogse_reference.py`` on main's
code before OGSE played through that plan too. Never re-record to pass.
"""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

import pairs_identity_cases as pic

DATA = Path(__file__).parent / "data" / "pairs_identity"
REFERENCE = json.loads((DATA / "reference.json").read_text())["fingerprints"]
OGSE_REFERENCE = json.loads((DATA / "ogse_reference.json").read_text())["fingerprints"]
CASES = pic.cases()
OGSE_CASES = pic.cases(("ogse",))
TDE_RECORDS = json.loads((DATA / "tde_record_reference.json").read_text())["records"]
# the one stated change of the dde / tde build spec: it now also carries the options the builders gained
SPEC_ADDED = {"dde": ("slew_rate", "timing", "TE"), "tde": ("slew_rate", "timing", "TE")}


def test_reference_covers_the_sweep():
    assert sorted(REFERENCE) == sorted(CASES)
    counts = {family: sum(name.startswith(family + "/") for name in CASES) for family in ("pgse", "dde", "tde")}
    assert counts["pgse"] >= 40 and counts["dde"] >= 12 and counts["tde"] >= 20, counts


def test_ogse_reference_covers_the_sweep():
    assert sorted(OGSE_REFERENCE) == sorted(OGSE_CASES)
    for shape in ("trapezoid", "cosine", "sine"):
        built = [n for n in OGSE_CASES if shape in n and "error" not in OGSE_REFERENCE[n]]
        assert len(built) >= 40, (shape, len(built))
    assert sum("error" in v for v in OGSE_REFERENCE.values()) >= 20       # the refusals are part of the contract


def _spec_without_the_added_options(seq, family):
    """The sha256 of the build spec without the options dde / tde gained; those must state the call's own (default) values."""
    name, kwargs = seq.build_spec
    assert set(SPEC_ADDED[family]) <= set(kwargs), "the spec must state slew_rate, timing and TE"
    assert kwargs["slew_rate"] == float("inf") and kwargs["timing"] is None and kwargs["TE"] is None
    return sha256(pic.canon((name, {k: v for k, v in kwargs.items() if k not in SPEC_ADDED[family]}))).hexdigest()


@pytest.mark.parametrize("name", sorted(OGSE_CASES))
def test_ogse_identical_to_main(name):
    want = OGSE_REFERENCE[name]
    if "error" in want:
        with pytest.raises(ValueError) as err:
            OGSE_CASES[name]()
        assert str(err.value) == want["error"]
        return
    assert pic.fingerprint(OGSE_CASES[name]()) == want


@pytest.mark.parametrize("name", sorted(CASES))
def test_byte_identical_to_reference(name):
    got = pic.fingerprint(CASES[name]())
    want = REFERENCE[name]
    assert "error" not in want
    differ = {k for k, v in got.items() if v != want[k]}
    if not name.startswith("pgse/"):
        # dde / tde: the stated deviations are the sign bit of a ZERO sample of G (-0.0 where the old waveform,
        # built in the effective frame and multiplied by the 180's sign, had it), and the options the build spec now
        # also carries (compared here without them); every value, and every other field, is identical
        differ -= {"G", "build_spec"}
        seq = CASES[name]()
        assert _spec_without_the_added_options(seq, name.split("/")[0]) == want["build_spec"]
        if name.startswith("tde/"):
            # and the record's b per pair: the b of the samples the plan assembled, not the closed-form square b
            differ -= {"build_record"}
            record = dict(seq.build_record)
            b = record.pop("b_per_pair")
            assert sha256(pic.canon(record)).hexdigest() == TDE_RECORDS[name]["rest"]
            np.testing.assert_allclose(b, TDE_RECORDS[name]["b_per_pair"], rtol=1e-6, atol=0)
    assert differ == set(), "fields that differ from the reference"


@pytest.mark.parametrize("name", sorted(n for n in CASES if not n.startswith("pgse/")))
def test_dde_tde_differ_only_in_the_sign_of_zeros(name):
    """The G of dde / tde equals the reference's value for value: ``G + 0.0`` has no signed zero left to differ in."""
    got = pic.fingerprint(CASES[name]())
    assert got["G_values"] == REFERENCE[name]["G_values"]
