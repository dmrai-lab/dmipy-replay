"""Interoperability and admission for the column-backed metadata layout."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from dmipy_replay import ReplayPack
from dmipy_replay.replay import hub
from dmipy_replay.replay.container import read_safetensors, write_safetensors
from dmipy_replay.replay.header_columns import resolve
from dmipy_replay.replay.remote import RemotePack

DATA = Path(__file__).parent / "data" / "header_columns"
COLUMN = "rpk_meta:substrate:walls:0:surface:instances:radii"


def fixture(name):
    sums = {file: digest for digest, file in (line.split() for line in (DATA / "SHA256SUMS").read_text().splitlines())}
    path = DATA / name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sums[name]
    return path


def instances(meta):
    return meta["substrate"]["walls"][0]["surface"]["instances"]


def test_writer_layouts_restore_the_same_metadata_key_by_key():
    old = ReplayPack.load(fixture("inline.rpk"))
    new = ReplayPack.load(fixture("columns.rpk"))
    assert old.meta["rpk_schema_version"] == "0.7"
    assert new.meta["rpk_schema_version"] == "0.8"
    assert old.meta.keys() == new.meta.keys()
    for key in old.meta:
        if key != "rpk_schema_version":
            # JSON equality preserves array order, numeric types and signed zero.
            assert json.dumps(old.meta[key], sort_keys=True) == json.dumps(new.meta[key], sort_keys=True), key
    assert old.arrays.keys() == new.arrays.keys()
    for key in old.arrays:
        assert old.arrays[key].tobytes() == new.arrays[key].tobytes(), key


@pytest.mark.parametrize(("damage", "refusal"), [
    ("digest", "header_column_sha256_mismatch"),
    ("payload", "header_column_sha256_mismatch"),
    ("drop", "header_column_missing"),
    ("shape", "header_column_descriptor"),
    ("dtype", "header_column_descriptor"),
    ("old-version", "header_column_wrong_version"),
    ("inline", "header_column_inline"),
], ids=["digest", "payload", "drop", "shape", "dtype", "old-version", "inline"])
def test_invalid_metadata_column_is_refused_by_name(tmp_path, damage, refusal):
    arrays, header = read_safetensors(fixture("columns.rpk"))
    meta = json.loads(header["rpk"])
    if damage == "digest":
        instances(meta)["radii"]["sha256"] = "0" * 64
    elif damage == "payload":
        arrays[COLUMN][0] = np.nextafter(arrays[COLUMN][0], np.inf)
    elif damage == "drop":
        del arrays[COLUMN]
    elif damage == "shape":
        instances(meta)["radii"]["shape"] = [128]
    elif damage == "dtype":
        instances(meta)["radii"]["dtype"] = "I64"
    elif damage == "old-version":
        meta["rpk_schema_version"] = "0.7"
    elif damage == "inline":
        instances(meta)["radii"] = arrays.pop(COLUMN).tolist()
    path = tmp_path / "damaged.rpk"
    write_safetensors(path, arrays, {"rpk": json.dumps(meta)})
    name = COLUMN.replace("radii", "centers") if damage == "old-version" else COLUMN
    with pytest.raises(ValueError, match=rf"^{refusal}: .*{name}"):
        ReplayPack.load(path)


def test_unreferenced_metadata_column_is_refused_by_name(tmp_path):
    arrays, header = read_safetensors(fixture("columns.rpk"))
    name = "rpk_meta:unreferenced"
    arrays[name] = arrays[COLUMN]
    path = tmp_path / "unreferenced.rpk"
    write_safetensors(path, arrays, header)

    with pytest.raises(ValueError, match=rf"^header_column_unreferenced: {name}$"):
        ReplayPack.load(path)


@pytest.mark.parametrize(("field", "value"), [
    pytest.param("dtype", "I64", id="dtype"),
    pytest.param("shape", [1, 2], id="shape"),
])
def test_resolve_refuses_descriptor_mismatch(field, value):
    arrays, header = read_safetensors(fixture("columns.rpk"))
    reference = instances(json.loads(header["rpk"]))["radii"]
    reference[field] = value

    with pytest.raises(ValueError, match=rf"^header_column_descriptor: {COLUMN}$"):
        resolve(arrays[COLUMN], reference)


def u8_reference(tensor):
    return {
        "tensor": COLUMN,
        "dtype": "U8",
        "shape": list(tensor.shape),
        "sha256": hashlib.sha256(tensor.tobytes()).hexdigest(),
    }


def test_resolve_refuses_multidimensional_u8():
    arrays, _ = read_safetensors(fixture("columns.rpk"))
    payload = json.dumps(arrays[COLUMN].tolist()).encode("utf-8")
    tensor = np.frombuffer(payload, dtype=np.uint8).reshape(1, -1)
    reference = u8_reference(tensor)

    with pytest.raises(ValueError, match=rf"^header_column_descriptor: {COLUMN}$"):
        resolve(tensor, reference)


@pytest.mark.parametrize("payload", [
    pytest.param(b'["\xff"]', id="invalid-utf8"),
    pytest.param(b'{"radii": []}', id="non-array-json"),
])
def test_resolve_refuses_invalid_u8_payload(payload):
    tensor = np.frombuffer(payload, dtype=np.uint8)
    reference = u8_reference(tensor)

    with pytest.raises(ValueError, match=rf"^header_column_payload: {COLUMN}(?: |$)"):
        resolve(tensor, reference)


def test_remote_and_window_reads_restore_the_columns(tmp_path, monkeypatch):
    file = fixture("columns.rpk").read_bytes()

    def get(_url, *, byte_range, where=None):
        first, last = byte_range
        return file[first:last + 1]

    monkeypatch.setattr(hub, "_get", get)
    remote = RemotePack("hf://example/fixture/cylinders.rpk", url="https://example.test/fixture")
    full = ReplayPack.load(fixture("columns.rpk"))
    assert remote.meta == full.meta
    window = tmp_path / "window.rpk"
    hub.fetch_windows_from("https://example.test/fixture", 1, window, revision="fixture")
    prefix = ReplayPack.load(window)
    assert instances(prefix.meta) == instances(full.meta)
    assert COLUMN not in prefix.arrays
