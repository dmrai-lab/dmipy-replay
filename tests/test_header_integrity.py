"""Pack-header integrity: a header that repeats a key is refused by name at open, whatever the order of the pair.

``json.loads`` keeps the last of two equal keys, so a repeated key declares one thing to a reader that keeps the last
and another to one that keeps the first. :func:`dmipy_replay.replay.container.loads_header` is the one parse function
of every pack header and metadata; these tests open a real pack whose metadata is edited to repeat a key."""
import hashlib
import json
import struct
from pathlib import Path

import pytest

import dmipy_replay as dr
from dmipy_replay.replay.container import loads_header, parse_header

DATA = Path(__file__).parent / "data"
PACK = DATA / "isolated_lumen.rpk"
PACK_SHA256 = "e6a1b0874fb154ed34f78b1cadc4cfd28dd41ff384c770b7910cecedcbd63e59"
SOURCE = "compression.channels.susceptibility_grid.source"


def _with_edited_meta(tmp_path, edit):
    """A copy of the isolated-lumen pack whose ``rpk`` metadata text went through ``edit`` (text -> text)."""
    raw = PACK.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PACK_SHA256
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    header["__metadata__"]["rpk"] = edit(header["__metadata__"]["rpk"])
    blob = json.dumps(header).encode()
    path = tmp_path / "edited.rpk"
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + raw[8 + n:])
    return path


def _duplicate_in_source(key, other):
    """Edit: put ``"key": other`` BEFORE the source record's own ``"key"`` (the order that used to win silently)."""
    def edit(text):
        start = text.index('"source": {')
        at = text.index(f'"{key}": ', start)
        return text[:at] + f'"{key}": {other}, ' + text[at:]
    return edit


def test_the_unedited_pack_opens(tmp_path):
    path = _with_edited_meta(tmp_path, lambda text: text)
    assert dr.read_rpk(path, allow_uncertified=True).meta["id"] == "isolated-lumen-fixture"


@pytest.mark.parametrize("key, other", [
    ("summation", '"lattice"'), ("L", "6e-05"), ("periodic", "[true, false, false]"), ("channels", "[]"),
    ("mean_subtracted", "true"), ("centers", "[[0.0, 0.0], [1e-06, 0.0]]")])
def test_a_duplicate_source_key_is_refused_at_open(tmp_path, key, other):
    path = _with_edited_meta(tmp_path, _duplicate_in_source(key, other))
    with pytest.raises(ValueError, match=f"header_duplicate_key: {SOURCE}.{key}$"):
        dr.read_rpk(path, allow_uncertified=True)


def test_an_escaped_spelling_of_a_key_is_the_same_key(tmp_path):
    def edit(text):
        start = text.index('"source": {')
        at = text.index('"summation": ', start)
        return text[:at] + '"summ\\u0061tion": "lattice", ' + text[at:]
    path = _with_edited_meta(tmp_path, edit)
    with pytest.raises(ValueError, match=f"header_duplicate_key: {SOURCE}.summation$"):
        dr.read_rpk(path, allow_uncertified=True)


def test_a_duplicate_key_in_the_safetensors_header_is_refused():
    body = b'{"a": {"dtype": "F32"}, "a": {"dtype": "F64"}}'
    with pytest.raises(ValueError, match="header_duplicate_key: a$"):
        parse_header(struct.pack("<Q", len(body)) + body)


@pytest.mark.parametrize("text, path", [
    ('{"x": 1, "x": 2}', "x"),
    ('{"x": 1, "y": 2, "x": 2}', "x"),
    ('{"a": {"b": {"c": 1, "c": 1}}}', "a.b.c"),
    ('{"a": [1, {"b": 1, "b": 2}]}', "a[1].b"),
    ('{"a": [[{"z": 0, "\\u007a": 1}]]}', "a[0][0].z"),
])
def test_loads_header_names_the_duplicate_path(text, path):
    with pytest.raises(ValueError, match=f"^header_duplicate_key: {path.replace('[', chr(92) + '[')}$"):
        loads_header(text)


def test_loads_header_is_json_loads_for_unique_keys():
    text = '{"b": [1, 2.5, null, {"y": "s", "x": true}], "a": {"k": -1}}'
    assert loads_header(text) == json.loads(text)
    assert loads_header(text.encode()) == json.loads(text)
    assert list(loads_header('{"b": 1, "a": 2}')) == ["b", "a"]


def test_no_pack_metadata_is_parsed_without_the_one_function():
    """Every ``json.load(s)`` of a pack header or metadata in the reader goes through ``loads_header``: the files
    that read them name it (a source scan, so a new plain ``json.loads`` of a header is caught here)."""
    root = Path(dr.__file__).parent / "replay"
    for name, needle in [("header_columns.py", 'loads_header(header.get("rpk")'), ("remote.py", 'loads_header((header.pop'),
                         ("hub.py", 'loads_header(hdr.get("rpk")'), ("hub.py", 'loads_header((header.get("__metadata__")'),
                         ("phantom.py", 'loads_header(hdr["rph"])'), ("columnar.py", "loads_header(manifest)"),
                         ("surface_read.py", "loads_header(Path(meta_path)"), ("container.py", "loads_header(bytes(blob"),
                         ("weights/columnar.py", 'loads_header(src.text("manifest.json"))')]:
        assert needle in (root / name).read_text(), (name, needle)
