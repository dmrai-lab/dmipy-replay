"""Pack-header integrity: a header that repeats a key is refused by name at open, whatever the order of the pair.

``json.loads`` keeps the last of two equal keys, so a repeated key declares one thing to a reader that keeps the last
and another to one that keeps the first. :func:`dmipy_replay.replay.container.loads_header` is the one parse function
of every pack header and metadata; these tests open a real pack whose metadata is edited to repeat a key."""
import ast
import hashlib
import json
import re
import struct
from collections import Counter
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


# Every raw parser outside loads_header must be a reviewed non-pack input.
NON_METADATA_JSON = {            # file::function: how many raw parsers it holds, and what they read
    "acquisition/scanner_constants.py::<module>": (1, "bundled scanner constants"),
    "acquisition/scanner_constants.py::conformance_problems": (1, "bundled scanner schema"),
    "replay/hub.py::_digests": (2, "Hub API response listing a revision's file digests, that table as kept in the cache"),
    "replay/hub.py::revision_of": (1, "Hub API response resolving a dataset revision"),
    "replay/weights/finish.py::_load_stored_tables": (2, "finish-table cache key, finish-table cache scalars"),
    "replay/weights/finish.py::_StoredHorizon.__init__": (1, "finish checkpoint inputs and statistics"),
    "sequences/pulseq.py::_decode_rf_events": (1, "Pulseq RF schedule"),
    "sequences/pulseq.py::from_pulseq": (3, "Pulseq timing, Pulseq acquisition prescription, Pulseq readout window"),
    "spec/substrate.py::SubstrateSpec.from_json": (1, "standalone substrate specification"),
}


def _scoped(node, scope=""):
    """Every node below ``node`` with the dotted name of the function or class that holds it."""
    for child in ast.iter_child_nodes(node):
        named = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        inner = f"{scope}.{child.name}".lstrip(".") if named else scope
        yield inner, child
        yield from _scoped(child, inner)


def test_no_pack_metadata_is_parsed_without_the_one_function():
    root = Path(dr.__file__).parent
    parsers = {"load", "loads"}
    found = Counter()
    for path in root.rglob("*.py"):
        rel = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text())
        if rel == "replay/container.py":
            tree.body = [node for node in tree.body
                         if not isinstance(node, ast.FunctionDef) or node.name != "loads_header"]
        modules = {alias.asname or alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                   for alias in node.names if alias.name == "json"}
        for scope, node in _scoped(tree):
            if ((isinstance(node, ast.Attribute) and node.attr in parsers
                 and isinstance(node.value, ast.Name) and node.value.id in modules)
                    or (isinstance(node, ast.ImportFrom) and node.module == "json"
                        and any(alias.name in parsers | {"*"} for alias in node.names))):
                found[f"{rel}::{scope or '<module>'}"] += 1
    listed = {place: count for place, (count, _) in NON_METADATA_JSON.items()}
    assert dict(found) == listed, "Use loads_header for pack metadata. (place, found, listed): " + str(
        [(place, found.get(place, 0), listed.get(place, 0)) for place in sorted(found.keys() | listed.keys())
         if found.get(place, 0) != listed.get(place, 0)])


LAYOUT_HEADERS = {
    "time_segments/manifest.json": "f991040069347ddedb205d9238d56f513d7b47d0d180c14e0a219a2b27e6aae4",
    "columnar_float/manifest.json": "aa372834c1b365420652a5344c3decf3a24cde6e96b5ef7ea6eb8826a2759708",
    "columnar_float/index.json": "26f488ec656ae88aad548e2ac2bf0eef359bc7821211007013c841c6954b93a5",
    "weights_columnar/layout/manifest.json": "a88bfa988a3a57125b9a28900a962b2b7ebc6328c36978305dfa30483e7db432",
    "weights_columnar/layout/index.json": "fca46c432e4fcd901f086bf24d21502eccf3c172d98db2e51503941202126f94",
    "weights_columnar/layout/weights.json": "d44ca99532bc9640f378d66ee41a0ce9c2579b9ac9d375ccc838a6fa9f41d1f3",
    "weights_columnar/layout/certificate.json": "bcf9b3ffeafaf856b70a3dab82071c1ff011f9119c64297467c70b3015b09748",
}


def _copy_layout_headers(tmp_path, layout, filename, key, escaped):
    for rel, digest in LAYOUT_HEADERS.items():
        source = Path(rel)
        if source.parent.as_posix() != layout:
            continue
        data = (DATA / source).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest
        target = tmp_path / source
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.name == filename:
            doc = json.loads(data)
            if filename == "certificate.json":
                manifest = (DATA / layout / "manifest.json").read_bytes()
                doc["object_manifest_sha256"] = hashlib.sha256(manifest).hexdigest()
                doc["figures"] = {"sd_limit": 0.01}
            *parents, field = key.split(".")
            obj = doc
            for parent in parents:
                obj = obj[parent]
            obj["duplicate_placeholder"] = obj[field]
            data = json.dumps(doc).replace("duplicate_placeholder", escaped).encode()
        target.write_bytes(data)
    return tmp_path / layout


@pytest.mark.parametrize("route", ["local", "hub"])
def test_time_segment_manifest_refuses_an_escaped_duplicate(tmp_path, monkeypatch, route):
    from dmipy_replay.replay import hub
    from dmipy_replay.replay.time_segments import TimeSegmentLayout

    layout = _copy_layout_headers(tmp_path, "time_segments", "manifest.json", "n_rows", r"n_\u0072ows")
    uri = str(layout)
    if route == "hub":
        uri = "hf://example/packs/time_segments"
        monkeypatch.setattr(hub, "revision_of", lambda repo, revision: "a" * 40)

        def fetch_manifest(repo, paths, **kwargs):
            assert paths == ["time_segments/manifest.json"]
            return str(tmp_path)

        monkeypatch.setattr(hub, "fetch_tree", fetch_manifest)
    with pytest.raises(ValueError, match=r"^header_duplicate_key: n_rows$"):
        TimeSegmentLayout.open(uri)


@pytest.mark.parametrize("route, filename, key, escaped, duplicate", [
    ("columnar", "index.json", "n_rows", r"n_\u0072ows", "n_rows"),
    ("weighted", "index.json", "n_rows", r"n_\u0072ows", "n_rows"),
    ("weighted", "weights.json", "header.n_walkers", r"n_\u0077alkers", "header.n_walkers"),
    ("weighted-layout", "certificate.json", "figures.sd_limit", r"sd_\u006cimit", "figures.sd_limit"),
], ids=["columnar-index", "weighted-index", "weighted-header", "weighted-certificate"])
def test_columnar_metadata_refuses_an_escaped_duplicate(tmp_path, route, filename, key, escaped, duplicate):
    from dmipy_replay.replay.columnar import ColumnarPack, ColumnSource
    from dmipy_replay.replay.weights.columnar import ColumnarWeights

    layout = "columnar_float" if route == "columnar" else "weights_columnar/layout"
    path = _copy_layout_headers(tmp_path, layout, filename, key, escaped)
    with pytest.raises(ValueError, match=f"^header_duplicate_key: {re.escape(duplicate)}$"):
        if route == "weighted":
            ColumnarWeights(ColumnSource(str(path)))
        else:
            ColumnarPack(str(path))
