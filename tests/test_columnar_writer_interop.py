"""Read the same writer-produced shards in fixed-width and coded columnar objects."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
import zstandard

import dmipy_replay as dr
from dmipy_replay.replay import codec
from dmipy_replay.replay.columnar import open_columnar


DATA = Path(__file__).parent / "data" / "columnar_writer"
FIELD = "susc_path_dct_b0u3"
POSITIONS = [f"pos_{axis}_b0u3" for axis in "xyz"]


@pytest.fixture
def objects(monkeypatch):
    # Exercise padded descriptors independently of which bitshuffle backend imports.
    monkeypatch.setattr(codec, "_bitshuffle_lib", lambda: None)
    return [open_columnar(str(DATA / name), workers=2, allow_uncertified=True)
            for name in ("fixed", "coded")]


def assert_same_arrays(fixed, coded):
    assert fixed.keys() == coded.keys()
    for name, a in fixed.items():
        b = coded[name]
        assert a.shape == b.shape and a.dtype == b.dtype, name
        assert a.tobytes() == b.tobytes(), name


def test_voxel_and_row_range_views(objects):
    fixed, coded = objects
    assert len(fixed.index["rows"]) == 4
    for row in fixed.index["rows"]:
        options = dict(voxels=[row["ijk"]], contact=True, modes=fixed.path_groups[-1])
        a, b = fixed.view(**options), coded.view(**options)
        assert a.n_walkers == b.n_walkers == row["end"] - row["start"]
        assert_same_arrays(a.arrays, b.arrays)

    ranges = [(row["start"] + 1, row["end"] - 1) for row in fixed.index["rows"][1::2]]
    options = dict(ranges=ranges, contact=True, modes=fixed.path_groups[-1])
    assert_same_arrays(fixed.view(**options).arrays, coded.view(**options).arrays)


def test_subset_and_positions_only(objects):
    fixed, coded = objects
    ranges = [(0, fixed.n_rows)]
    mixed = [POSITIONS[0], FIELD, "blt_b0u3", "start_pool", "row_source"]
    assert_same_arrays(fixed.columns_over(mixed, ranges), coded.columns_over(mixed, ranges))
    positions = POSITIONS + [f"pos_{axis}_ends" for axis in "xyz"] + ["pos_band_scale", "band_block"]
    for selection in (ranges, fixed.rows_of([fixed.index["rows"][1]["ijk"]])):
        assert_same_arrays(fixed.columns_over(positions, selection), coded.columns_over(positions, selection))


def test_gradient_only_view_and_full_image(objects):
    fixed, coded = objects
    a, b = fixed.view(modes=0), coded.view(modes=0)
    assert FIELD not in a.arrays
    assert_same_arrays(a.arrays, b.arrays)

    seq = dr.pgse([[1, 0, 0], [0, 1, 0]], 20e-6, 60e-6, gradient_strengths=0.1,
                  n_t=51, slew_rate=np.inf, TE=100e-6)
    floor = 1.0 / np.sqrt(min(r["end"] - r["start"] for r in fixed.index["rows"]))
    for pack in objects:
        with pytest.raises(ValueError, match="^read_needs_permeability:"):
            pack.image(seq, floor=floor)

    opts = dict(tissue=dr.Tissue(kappa_target=8.5e-6), v_budget=10.0, weights_tol=0.25)
    first, second = [pack.replay_weighted(seq, **opts) for pack in objects]
    assert np.isfinite(first.signal).all()
    np.testing.assert_array_equal(first.signal, second.signal)
    np.testing.assert_array_equal(first.n_walkers, second.n_walkers)
    assert first.n_walkers.sum() == fixed.n_rows
    for a_plans, b_plans in zip(first.plans, second.plans):
        assert a_plans == b_plans


def test_single_voxel_fetches_only_its_coded_blocks(objects, monkeypatch):
    fixed, coded = objects
    voxel = fixed.index["rows"][1]["ijk"]
    expected, files = [], set()
    for column in coded.columns.values():
        if "codec" not in column:
            continue
        stream, table = column["file"], column["chunks_file"]
        files.update((stream, table))
        block, = [b for b in column["blocks"] if b["voxel"] == voxel]
        expected.extend([(stream, block["offset"], block["length"]),
                         (table, 8 * block["chunks_offset"], 8 * block["chunks_length"])])
    assert len(expected) == 10

    actual = []
    read = coded.src.read

    def record(path, start, length):
        if path in files:
            actual.append((path, start, length))
        return read(path, start, length)

    monkeypatch.setattr(coded.src, "read", record)
    options = dict(voxels=[voxel], contact=True, modes=fixed.path_groups[-1])
    assert_same_arrays(fixed.view(**options).arrays, coded.view(**options).arrays)
    assert Counter(actual) == Counter(expected)


def test_verify_writer_members_and_decoded_shard_band_digests(objects):
    fixed, coded = objects
    assert fixed.shards == coded.shards
    names = [name for name, col in coded.columns.items() if "codec" in col]
    assert set(names) == {*POSITIONS, FIELD, "blt_b0u3"}

    for obj in objects:
        root = Path(obj.uri)
        members = json.loads((root / "members.json").read_text())
        assert members["object_manifest_sha256"] == hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
        assert {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} == {
            member["path"] for member in members["files"]
        }
        for member in members["files"]:
            if member["path"] == "members.json":
                continue
            data = (root / member["path"]).read_bytes()
            assert len(data) == member["bytes"], member["path"]
            assert hashlib.sha256(data).hexdigest() == member["sha256"], member["path"]

        bands = obj.columns_over(names + ["row_source"], [(0, obj.n_rows)])
        source = bands.pop("row_source")
        for shard in obj.shards:
            rows = np.flatnonzero(source[:, 0] == shard["place"])
            order = rows[np.argsort(source[rows, 1])]
            np.testing.assert_array_equal(source[order, 1], np.arange(shard["n_walkers"]))
            for name, values in bands.items():
                assert hashlib.sha256(values[order].tobytes()).hexdigest() == shard["tensors"][name], name


@pytest.mark.parametrize("bands", [None, 0, True, 3, 5, 6])
def test_invalid_band_count_in_a_padded_column_is_refused(tmp_path, bands):
    dest = shutil.copytree(DATA / "coded", tmp_path / "coded")
    path = dest / "manifest.json"
    manifest = json.loads(path.read_text())
    # Five three-bit bands fit in the same two bytes as the four real bands.
    manifest["columns"][POSITIONS[0]]["bands"] = bands
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=r"^columnar_bands_mismatch: .*pos_x_b0u3.*bands"):
        open_columnar(str(dest), workers=2, allow_uncertified=True)


@pytest.mark.parametrize("in_row", [True, False], ids=["band-lane", "chunk-tail"])
def test_nonzero_padding_in_a_writer_chunk_is_refused(tmp_path, in_row):
    dest = shutil.copytree(DATA / "coded", tmp_path / "coded")
    manifest_path = dest / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    name = POSITIONS[0]
    col = manifest["columns"][name]
    block = col["blocks"][-1]
    start, stop = block["rows"]
    stream_path = dest / col["file"]
    stream = stream_path.read_bytes()
    offset = block["offset"]
    assert block["chunks_length"] == 2 and offset + block["length"] == len(stream)
    planes = bytearray(zstandard.ZstdDecompressor().decompress(stream[offset:]))
    # Packed row bytes are reconstructed from logical lanes. Flip a bit
    # above the value of the last band of the first row, or in the first
    # lane after the last row. Both bits are discarded by unchecked decode.
    lane = col["bands"] - 1 if in_row else (stop - start) * col["bands"]
    plane = col["bits"] + 1 if in_row else 0
    assert lane < codec.BLOCK
    byte, bit = divmod(lane, 8)
    byte += plane * codec.PLANE_BYTES
    assert not planes[byte] & (1 << bit)
    planes[byte] |= 1 << bit
    raw = zstandard.ZstdCompressor(level=3).compress(planes)
    q = codec.decode_chunks(raw, [0, len(raw)], col["bits"], col["chunk_walkers"], stop - start,
                            (col["bands"],), stop=1, codec=col["codec"])
    fixed = open_columnar(str(DATA / "fixed"), workers=2, allow_uncertified=True)
    np.testing.assert_array_equal(codec.pack_fixed(q, col["bits"]), fixed.columns_over([name], [(start, start + 1)])[name])
    block.update(length=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    stream_path.write_bytes(stream[:offset] + raw)
    table_path = dest / col["chunks_file"]
    table = np.frombuffer(table_path.read_bytes(), "<i8").copy()
    table[block["chunks_offset"] + 1] = len(raw)
    table_path.write_bytes(table.tobytes())
    manifest_path.write_text(json.dumps(manifest))

    members_path = dest / "members.json"
    members = json.loads(members_path.read_bytes())
    for member in members["files"]:
        if member["path"] in (col["file"], col["chunks_file"], "manifest.json"):
            data = (dest / member["path"]).read_bytes()
            member.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    members["object_manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    members_path.write_text(json.dumps(members))

    opened = open_columnar(str(dest), workers=2, allow_uncertified=True)
    opened.columns_over([name], [(0, 1)])
    with pytest.raises(ValueError, match=r"^columnar_padding_nonzero: .*pos_x_b0u3.*chunk 0"):
        opened.columns_over([name], [(start, start + 1)])


def test_padded_column_can_take_its_count_from_range_metadata(objects, tmp_path):
    fixed, coded = objects
    dest = shutil.copytree(DATA / "coded", tmp_path / "coded")
    path = dest / "manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["columns"][POSITIONS[0]]["bands"]
    path.write_text(json.dumps(manifest))
    fallback = open_columnar(str(dest), workers=2, allow_uncertified=True)
    ranges = [(0, coded.n_rows)]
    assert_same_arrays(fixed.columns_over(POSITIONS, ranges), fallback.columns_over(POSITIONS, ranges))


@pytest.mark.parametrize("as_buffer", [bytes, bytearray, memoryview, pytest.param(
    lambda data: memoryview(data).cast("I"), id="multibyte-memoryview")])
def test_bitshuffle_backends_match_on_writer_frames(monkeypatch, as_buffer):
    bitshuffle = pytest.importorskip("bitshuffle", reason="optional bitshuffle C extension is unavailable")
    root = DATA / "coded"
    manifest = json.loads((root / "manifest.json").read_text())
    for col in manifest["columns"].values():
        if "codec" not in col:
            continue
        stream = (root / col["file"]).read_bytes()
        table = np.frombuffer((root / col["chunks_file"]).read_bytes(), "<i8")
        width = codec.lane_bits(col["bits"])
        for block in col["blocks"]:
            start = block["chunks_offset"]
            edges = block["offset"] + table[start:start + block["chunks_length"]]
            for a, b in zip(edges, edges[1:]):
                planes = as_buffer(zstandard.ZstdDecompressor().decompress(stream[a:b]))
                monkeypatch.setattr(codec, "_bitshuffle_lib", lambda: None)
                expected = codec._untranspose(planes, width)
                monkeypatch.setattr(codec, "_bitshuffle_lib", lambda: bitshuffle)
                actual = codec._untranspose(planes, width)
                assert actual.dtype == expected.dtype and actual.shape == expected.shape
                assert actual.tobytes() == expected.tobytes()
