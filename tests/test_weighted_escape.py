"""The weighted field's escape list, decoded exactly (``replay.weighted_field.decode_group``).

An entry whose code is 0 (the raw code, before the offset-binary subtraction) is stored exactly in the escape list beside
its code tensor. The writer-made pack covers interoperability. The remaining tests re-pack codes on the frozen
``g_read`` pack to exercise individual rules and named refusals.
"""

import copy
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from dmipy_replay import read_rpk
from dmipy_replay.replay import weighted_field
from dmipy_replay.replay.compression import unpack_bits
from dmipy_replay.replay.features import WEIGHTED_FIELD_ESCAPE_CONTRACT, WEIGHTED_FIELD_ESCAPES
from dmipy_replay.replay.replay import ReplayPack
from dmipy_replay.replay.weighted_field import (WeightedFieldRefused, _code_ranges, _extract_codes, decode_group,
                                                descriptor)

DATA = Path(__file__).parent / "data" / "g_read"
EXACT = [123456.789, -2.0 ** -40 / 3.0, 1e300]          # beyond any step's reach, tiny, huge: stored as float64 bytes


@pytest.fixture(scope="module")
def pack():
    return read_rpk(DATA / "g_read.rpk")


def _raw(pack, group):
    """The raw (offset-binary) codes of group ``group`` as ``(n, C_g, 2, K)`` integers."""
    channel = descriptor(pack.meta)
    Cg = len(channel["groups"][group]["columns"])
    K = int(channel["windows"][0]["K"])
    payload = np.asarray(pack.arrays[f"weighted_field_g{group}_codes"])
    out = np.empty((len(payload), Cg, 2, K), np.int64)
    for modes, depth, offset in _code_ranges(channel["bits"], Cg):
        count = 2 * Cg * (modes.stop - modes.start)
        packed = _extract_codes(payload, offset, (count * depth + 7) // 8)
        out[..., modes] = unpack_bits(packed, depth, count).reshape(-1, Cg, 2, modes.stop - modes.start)
    return out


def _repack(pack, group, raw):
    """Inverse of the decode's unpacking: the code tensor holding ``raw`` (MSB first, mode range after mode range)."""
    channel = descriptor(pack.meta)
    Cg = raw.shape[1]
    parts = []
    for modes, depth, _ in _code_ranges(channel["bits"], Cg):
        block = raw[..., modes].reshape(len(raw), -1)
        parts.append(((block[:, :, None] >> np.arange(depth - 1, -1, -1)) & 1).astype(np.uint8).reshape(len(raw), -1))
    return np.packbits(np.concatenate(parts, axis=1), axis=1)


def _escaped(pack, group, entries, *, listed=None, count=None, zero=None):
    """``pack`` with the entries ``{key: exact value}`` coded 0 and listed (in the order given, or ``listed``'s keys).
    ``zero``: keys to code 0 (default: the entries'); ``count``: the stated ``escapes`` (default: the list's length)."""
    raw = _raw(pack, group)
    for key in (zero if zero is not None else entries):
        raw[key] = 0
    listed = list(entries) if listed is None else listed
    meta = copy.deepcopy(pack.meta)
    arrays = dict(pack.arrays)
    arrays[f"weighted_field_g{group}_codes"] = _repack(pack, group, raw)
    base = f"weighted_field_g{group}_codes"
    arrays[base + "_escape_index"] = np.array(listed, np.int64).reshape(-1, 4)
    arrays[base + "_escape_value"] = np.array([entries[k] for k in listed], np.float64)
    record = descriptor(meta)["windows"][0]["groups"][group]
    record["escapes"] = len(listed) if count is None else count
    return ReplayPack(arrays, meta)


def test_the_repack_helper_is_the_inverse_of_the_decode(pack):
    for group in (0, 1):
        np.testing.assert_array_equal(_repack(pack, group, _raw(pack, group)),
                                      pack.arrays[f"weighted_field_g{group}_codes"])


@pytest.mark.parametrize("group, keys", [
    (0, [(0, 0, 0, 0), (5, 0, 1, 7)]),
    (1, [(2, 0, 0, 1), (3, 5, 1, 4), (35, 11, 1, 7)]),         # the 10-bit and the 16-bit mode ranges
])
def test_an_escaped_entry_decodes_exactly_and_every_other_entry_as_before(pack, group, keys):
    entries = dict(zip(sorted(keys), EXACT))
    base_rows, base = decode_group(pack.arrays, pack.meta, group)
    escaped = _escaped(pack, group, entries)
    rows, modes = decode_group(escaped.arrays, escaped.meta, group)
    np.testing.assert_array_equal(rows, base_rows)
    for key, value in entries.items():
        assert modes[key].tobytes() == np.float64(value).tobytes()
    keep = np.ones(base.shape, bool)
    for key in entries:
        keep[key] = False
    assert modes[keep].tobytes() == base[keep].tobytes()


def test_shards_without_escapes_decode_as_they_did(pack):
    """No ``escapes`` key and no tensors (every existing shard), and ``escapes: 0`` with the empty tensors."""
    for group in (0, 1):
        assert "escapes" not in descriptor(pack.meta)["windows"][0]["groups"][group]
        _, base = decode_group(pack.arrays, pack.meta, group)
        meta = copy.deepcopy(pack.meta)
        descriptor(meta)["windows"][0]["groups"][group]["escapes"] = 0
        arrays = dict(pack.arrays)
        name = f"weighted_field_g{group}_codes"
        arrays[name + "_escape_index"] = np.empty((0, 4), np.int64)
        arrays[name + "_escape_value"] = np.empty(0, np.float64)
        _, empty = decode_group(arrays, meta, group)
        assert empty.tobytes() == base.tobytes()


def test_an_escape_list_does_not_touch_the_other_group(pack):
    _, other = decode_group(pack.arrays, pack.meta, 0)
    escaped = _escaped(pack, 1, {(1, 1, 0, 3): 7.5})
    _, again = decode_group(escaped.arrays, escaped.meta, 0)
    assert again.tobytes() == other.tobytes()


A, B = (2, 0, 1, 3), (4, 7, 0, 6)

# name -> (edit of the two-escape pack's arguments, the group's pack); each is a break of exactly one rule
REFUSALS = {
    "weighted_field_escape_missing": dict(entries={A: 1.5}, zero=[A, B]),                # B is 0, B is not listed
    "weighted_field_escape_unused": dict(entries={A: 1.5, B: 2.5}, zero=[A]),            # B is listed, its code is not 0
    "weighted_field_escape_count_mismatch": dict(entries={A: 1.5, B: 2.5}, count=3),
    "weighted_field_escape_order": dict(entries={B: 2.5, A: 1.5}),                       # B sorts after A
}


@pytest.mark.parametrize("name", sorted(REFUSALS))
def test_each_escape_refusal_fires_by_name(pack, name):
    edited = _escaped(pack, 1, **REFUSALS[name])
    with pytest.raises(WeightedFieldRefused, match=f"^{name}: ") as err:
        decode_group(edited.arrays, edited.meta, 1)
    assert err.value.name == name


def test_a_repeated_key_is_an_order_refusal(pack):
    edited = _escaped(pack, 1, {A: 1.5}, listed=[A, A], count=2)
    with pytest.raises(WeightedFieldRefused, match="^weighted_field_escape_order: "):
        decode_group(edited.arrays, edited.meta, 1)


def test_the_keys_are_ordered_lexicographically_by_row_column_component_mode(pack):
    """(2, 0, 1, 3) < (2, 1, 0, 0): the earlier column first whatever the later fields; listed so, it decodes."""
    first, second = (2, 0, 1, 3), (2, 1, 0, 0)
    entries = {first: 1.5, second: 2.5}
    ok = _escaped(pack, 1, entries)
    assert decode_group(ok.arrays, ok.meta, 1)[1][second] == 2.5
    bad = _escaped(pack, 1, {second: 2.5, first: 1.5})
    with pytest.raises(WeightedFieldRefused, match="^weighted_field_escape_order: "):
        decode_group(bad.arrays, bad.meta, 1)


def test_escapes_stated_without_tensors_are_a_count_mismatch(pack):
    meta = copy.deepcopy(pack.meta)
    descriptor(meta)["windows"][0]["groups"][1]["escapes"] = 2
    with pytest.raises(WeightedFieldRefused, match="^weighted_field_escape_count_mismatch: "):
        decode_group(pack.arrays, meta, 1)


def test_tensors_without_a_stated_count_are_a_count_mismatch(pack):
    edited = _escaped(pack, 1, {A: 1.5})
    del descriptor(edited.meta)["windows"][0]["groups"][1]["escapes"]
    with pytest.raises(WeightedFieldRefused, match="^weighted_field_escape_count_mismatch: "):
        decode_group(edited.arrays, edited.meta, 1)


def test_a_key_outside_the_code_tensor_is_refused_by_name(pack):
    edited = _escaped(pack, 1, {A: 1.5})
    edited.arrays["weighted_field_g1_codes_escape_index"] = np.array([[2, 0, 1, 8]], np.int64)
    with pytest.raises(WeightedFieldRefused, match="^weighted_field_tensors: "):
        decode_group(edited.arrays, edited.meta, 1)


def test_the_escape_tensors_belong_to_the_weighted_field_channel(pack):
    assert weighted_field.is_weighted_tensor("s1/weighted_field_g1_codes_escape_index")
    assert weighted_field.is_weighted_tensor("weighted_field_g1_codes_escape_value")

INTEROP = DATA.with_name("weighted_escape_interop")


@pytest.fixture(scope="module")
def writer_escape_paths():
    checksums = {name: digest for digest, name in
                 (line.split() for line in (INTEROP / "SHA256SUMS").read_text().splitlines())}
    assert checksums.keys() == {"writer-escape-fixture.rpk", "legacy-writer-escape-fixture.rpk", "writer-escape-decoded.npz"}
    for name, digest in checksums.items():
        assert sha256((INTEROP / name).read_bytes()).hexdigest() == digest, name
    return INTEROP


@pytest.mark.parametrize("filename", ["writer-escape-fixture.rpk", "legacy-writer-escape-fixture.rpk"])
def test_writer_escape_pack_matches_the_simulator_bytes(writer_escape_paths, filename):
    pack = read_rpk(writer_escape_paths / filename)
    if filename.startswith("legacy-"):
        assert WEIGHTED_FIELD_ESCAPE_CONTRACT not in pack.meta
        assert WEIGHTED_FIELD_ESCAPES not in pack.meta.get("requires", [])
    else:
        assert pack.meta[WEIGHTED_FIELD_ESCAPE_CONTRACT] is True
        assert WEIGHTED_FIELD_ESCAPES in pack.meta["requires"]
    escaped = 0
    with np.load(writer_escape_paths / "writer-escape-decoded.npz", allow_pickle=False) as expected:
        for window in range(2):
            prefix = f"s{window}/" if window else ""
            for group in range(2):
                _, decoded = decode_group(pack.arrays, pack.meta, group, window=window)
                assert decoded.dtype == np.float64
                assert decoded.astype("<f8").tobytes() == expected[f"w{window}_g{group}"].tobytes()
                escaped += len(pack.arrays[f"{prefix}weighted_field_g{group}_codes_escape_value"])
    assert escaped == 33


@pytest.mark.parametrize("fault, refusal", [
    ("missing_declaration", "weighted_field_escape_requirement_missing"),
    ("missing_tensors", "weighted_field_escape_tensors_missing"),
    ("empty_tensors", "weighted_field_escape_tensors_missing"),
])
def test_escape_contract_refuses_malformed_pack_at_open(writer_escape_paths, tmp_path, fault, refusal):
    from dmipy_replay.replay.container import read_safetensors, write_safetensors

    arrays, header = read_safetensors(writer_escape_paths / "writer-escape-fixture.rpk")
    arrays = dict(arrays)
    meta = json.loads(header["rpk"])
    if fault == "missing_declaration":
        meta["requires"].remove(WEIGHTED_FIELD_ESCAPES)
    else:
        for name in list(arrays):
            if name.endswith(("_escape_index", "_escape_value")):
                if fault == "missing_tensors":
                    del arrays[name]
                else:
                    arrays[name] = arrays[name][:0]
    target = tmp_path / "edited.rpk"
    write_safetensors(target, arrays, dict(header, rpk=json.dumps(meta)))
    with pytest.raises(WeightedFieldRefused, match=f"^{refusal}: "):
        read_rpk(target)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_writer_escapes_are_refused_by_name(writer_escape_paths, value):
    pack = read_rpk(writer_escape_paths / "writer-escape-fixture.rpk")
    arrays = dict(pack.arrays)
    name = "weighted_field_g1_codes_escape_value"
    arrays[name] = arrays[name].copy()
    arrays[name][0] = value
    with pytest.raises(WeightedFieldRefused, match="^weighted_field_escape_nonfinite: "):
        decode_group(arrays, pack.meta, 1)


def test_columnar_route_refuses_the_exact_value_feature(tmp_path):
    from dmipy_replay.replay.columnar import open_columnar
    from dmipy_replay.replay.features import FeatureRefusal

    (tmp_path / "manifest.json").write_text(json.dumps({"format": "shard_set/1",
                                                       "meta": {"requires": [WEIGHTED_FIELD_ESCAPES]}}))
    with pytest.raises(FeatureRefusal, match=f"feature_not_supported: .*{WEIGHTED_FIELD_ESCAPES}"):
        open_columnar(str(tmp_path), allow_uncertified=True)



def test_a_reader_without_the_exact_value_feature_refuses_the_writer_pack(writer_escape_paths, monkeypatch):
    from dmipy_replay.replay import features

    monkeypatch.setattr(features, "SUPPORTED_FEATURES", features.SUPPORTED_FEATURES - {WEIGHTED_FIELD_ESCAPES})
    with pytest.raises(features.FeatureRefusal, match=f"feature_not_supported: .*{WEIGHTED_FIELD_ESCAPES}") as caught:
        read_rpk(writer_escape_paths / "writer-escape-fixture.rpk")
    assert caught.value.features == (WEIGHTED_FIELD_ESCAPES,)



def test_reference_reader_refuses_legacy_escape_sidecars(writer_escape_paths, monkeypatch):
    from dmipy_replay.replay.features import FeatureRefusal
    from dmipy_replay.replay.remote import RemotePack

    data = (writer_escape_paths / "legacy-writer-escape-fixture.rpk").read_bytes()
    header_end = 8 + int.from_bytes(data[:8], "little")

    def header_range(self, start, end):
        assert end < header_end
        return data[start:end + 1]

    monkeypatch.setattr(RemotePack, "_range", header_range)
    with pytest.raises(FeatureRefusal, match=f"feature_not_supported: .*{WEIGHTED_FIELD_ESCAPES}"):
        RemotePack("hf://test/fixture/pack.rpk", url="https://invalid.example/pack.rpk")
