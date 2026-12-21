"""The parity harness's comparison of two records: exact pins, and a float change stated as a tolerance against the base
recorded on the same machine (tests/parity/parity.py, ``compare``)."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent / "parity"))
import parity  # noqa: E402

GROUP = "g_test"


def write(d, arrays):
    """A record of one group: every value an array entry, as the harness writes it."""
    d.mkdir(parents=True, exist_ok=True)
    entries, store = {}, {}
    for i, (k, v) in enumerate(sorted(arrays.items())):
        v = np.ascontiguousarray(v)
        entries[k] = {"dtype": v.dtype.str, "kind": "array", "npz": f"a{i}", "shape": list(v.shape),
                      "sha256": hashlib.sha256(v.tobytes()).hexdigest()}
        store[f"a{i}"] = v
    (d / f"{GROUP}.json").write_text(json.dumps({"status": "ok", "entries": entries}))
    np.savez(d / f"{GROUP}.npz", **store)
    return entries


BASE = {"f": np.array([0.0, -1.5, 3.0e-3]), "u": np.array([1.0, 2.0]), "q": np.array([1, 2, 3], np.int16)}


@pytest.fixture
def records(tmp_path, monkeypatch):
    def make(head, changes):
        write(tmp_path / "base", BASE)
        write(tmp_path / "head", head)
        monkeypatch.setattr(parity, "CHANGES", changes)
        return parity.compare(tmp_path / "base", tmp_path / "head", GROUP)
    return make


def rtol_pin(key="f", rtol=1e-12):
    return {"group": GROUP, "key": key, "rtol": rtol, "version": "t", "reason": "a reduction order"}


def test_a_float_change_within_its_rtol_of_the_base_is_intended(records):
    status, notes = records({**BASE, "f": BASE["f"] * (1 + 4e-16)}, [rtol_pin()])
    assert status == "intended" and "within rtol 1e-12 of the base on this machine" in notes[0]


def test_a_float_change_beyond_its_rtol_is_different(records):
    # the plant: an offset of 1e-9 relative is not 'the last bits'
    status, notes = records({**BASE, "f": BASE["f"] * (1 + 1e-9)}, [rtol_pin()])
    assert status == "DIFFERENT" and "allows a float array within rtol 1e-12 only" in notes[0]


def test_a_change_of_shape_is_different_even_within_rtol(records):
    status, _ = records({**BASE, "f": BASE["f"][:2]}, [rtol_pin()])
    assert status == "DIFFERENT"


def test_a_tolerance_never_covers_an_integer_array(records):
    status, _ = records({**BASE, "q": BASE["q"] + 1}, [rtol_pin("q", rtol=1.0)])
    assert status == "DIFFERENT"


def test_an_entry_no_change_names_must_stay_identical_to_the_bit(records):
    status, notes = records({**BASE, "f": BASE["f"] * (1 + 4e-16), "u": np.nextafter(BASE["u"], 3.0)}, [rtol_pin()])
    assert status == "DIFFERENT" and any(n.startswith("u:") for n in notes)


def test_an_exact_pin_still_passes_only_at_its_value(records, tmp_path):
    head = {**BASE, "q": np.array([1, 2, 4], np.int16)}
    entry = write(tmp_path / "pinned", head)["q"]
    assert records(head, [{"group": GROUP, "key": "q", "entry": entry, "version": "t", "reason": "r"}])[0] == "intended"
    other = {**BASE, "q": np.array([1, 2, 5], np.int16)}
    assert records(other, [{"group": GROUP, "key": "q", "entry": entry, "version": "t", "reason": "r"}])[0] == "DIFFERENT"


def test_the_committed_float_image_pins_are_tolerances_and_the_quantized_ones_exact():
    changes = json.loads((Path(__file__).parent / "parity" / "changes.json").read_text())["changes"]
    mine = [c for c in changes if c["version"] == "0.3.1"]
    assert {c["key"] for c in mine if "rtol" in c} == {c["key"] for c in mine if c["key"].startswith("columnar_float/")}
    assert all("entry" in c for c in mine if c["key"].startswith("columnar_quant/"))
    assert all(c["rtol"] <= 1e-12 for c in mine if "rtol" in c)


def test_axis_projection_allows_absolute_roundoff_at_zero(records):
    pin = {"group": GROUP, "key": "f", "atol": 1e-12, "version": "unreleased", "reason": "exact axis lift"}
    new = {**BASE, "f": BASE["f"] + 3e-15}
    status, notes = records(new, [pin])
    assert status == "intended"
    assert "within atol 1e-12" in notes[0]
    status, _ = records({**BASE, "f": BASE["f"] + 1e-9}, [pin])
    assert status == "DIFFERENT"
