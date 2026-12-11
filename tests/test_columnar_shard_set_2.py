"""The columnar reader on a ``shard_set/2`` layout (built here from the ``data/shard_set`` ``shard_set/1`` fixture by
encoding its band columns -- positions and boundary local time -- with the ``bitshuffle-zstd-3/1`` codec, one block per
voxel, chunks counted from each voxel's first row): every read of ``/2`` equals ``/1`` value for value -- whole voxel,
sub-voxel range, column subset, gradient-only and positions-only -- a compressed block whose sha256 differs from the
index is refused by name, a planted bit flip in a stream is refused by name, a one-voxel read requests exactly that
voxel's block byte ranges, a decode that ignores ``blocks`` and chunks from the object's row 0 fails, unknown codec and
layout values are refused by name, and the weight column (the certificate route, read by range from a directory or the
Hub) works on ``/2`` as on ``/1``."""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from dmipy_replay.replay import codec, compression as cx
from dmipy_replay.replay.columnar import open_columnar
from dmipy_replay.replay.weights import columnar as wcol

from test_weights_columnar import pinned_hub  # noqa: F401  (the fixture: a Hub double serving a directory by range)

DATA = Path(__file__).parent / "data" / "shard_set" / "layout"
WEIGHTS = Path(__file__).parent / "data" / "weights_columnar" / "layout"
BAND = re.compile(r"^(pos_[xyz]|blt|susc_path_dct)_b\d+(u\d+)?$")
CHUNK_WALKERS = 4096


def _bits_of(name, c):
    m = BAND.match(name)
    return int(m.group(2)[1:]) if m.group(2) else 8 * np.dtype(c["dtype"]).itemsize


def _band_integers(name, c, arr):
    """The fixed-width band column's integers ``q`` (the values the codec holds), walker-leading."""
    bits = _bits_of(name, c)
    if np.dtype(c["dtype"]) == np.dtype("uint8"):
        width = c["shape"][-1] * 8 // bits
        if len(c["shape"]) == 3:
            return np.stack([cx._load_range(arr[..., a], bits, width) for a in range(arr.shape[1])], axis=1)
        return cx._load_range(arr, bits, width)
    if len(c["shape"]) == 3:
        return np.stack([cx._load_range(arr[..., a], bits, c["shape"][2]) for a in range(arr.shape[1])], axis=1)
    return cx._load_range(arr, bits, c["shape"][1])


def build_shard_set_2(src, dest, *, chunk_walkers=CHUNK_WALKERS):
    """A copy of the ``shard_set/1`` layout ``src`` at ``dest`` as ``shard_set/2``: each band column (positions, field,
    contact) replaced by per-voxel coded blocks under ``codec.ZSTD_CODEC`` -- ``columns/<name>.z.bin`` holding each
    voxel's chunk stream back to back, ``columns/<name>.z.chunks.bin`` its chunk table (int64, from 0), and the
    manifest's ``blocks`` index (offset, length and sha256 of the compressed block, the voxel and row range it covers)
    -- every other column and the shards' tensor digests unchanged."""
    shutil.copytree(src, dest)
    manifest = json.loads((dest / "manifest.json").read_text())
    manifest["format"] = "shard_set/2"
    index = json.loads((dest / "index.json").read_text())
    plain = open_columnar(str(src), allow_uncertified=True)
    n_rows = int(index["n_rows"])
    for name, c in manifest["columns"].items():
        if not BAND.match(name):
            continue
        arr = plain.columns_over([name], [(0, n_rows)])[name]
        q = _band_integers(name, c, arr)
        bits = _bits_of(name, c)
        blocks, off, coff = [], 0, 0
        with (dest / f"columns/{name}.z.bin").open("wb") as fs, (dest / f"columns/{name}.z.chunks.bin").open("wb") as fc:
            for r in index["rows"]:
                a, e = int(r["start"]), int(r["end"])
                if e <= a:
                    continue
                stream, chunks = codec.encode_chunks(q[a:e], bits, chunk_walkers, codec=codec.ZSTD_CODEC)
                blocks.append(dict(voxel=[int(x) for x in r["ijk"]], rows=[a, e], offset=off, length=len(stream),
                                   sha256=hashlib.sha256(stream.tobytes()).hexdigest(), chunks_offset=coff,
                                   chunks_length=len(chunks)))
                fs.write(stream.tobytes())
                fc.write(chunks.astype("<i8").tobytes())
                off += len(stream)
                coff += len(chunks)
        manifest["columns"][name] = dict(dtype=c["dtype"], shape=c["shape"], per_row=True, codec=codec.ZSTD_CODEC,
                                         chunk_walkers=chunk_walkers, layout="voxel_blocks", bits=bits,
                                         file=f"columns/{name}.z.bin", chunks_file=f"columns/{name}.z.chunks.bin",
                                         blocks=blocks)
    (dest / "manifest.json").write_text(json.dumps(manifest))
    return dest


@pytest.fixture(scope="module")
def lay2(tmp_path_factory):
    root = tmp_path_factory.mktemp("shard_set_2")
    return open_columnar(str(build_shard_set_2(DATA, root / "layout")), allow_uncertified=True)


@pytest.fixture(scope="module")
def lay1():
    return open_columnar(str(DATA), allow_uncertified=True)


def _assert_views_equal(a, b):
    assert sorted(a.arrays) == sorted(b.arrays)
    for k in a.arrays:
        x, y = np.asarray(a.arrays[k]), np.asarray(b.arrays[k])
        assert x.dtype == y.dtype and x.tobytes() == y.tobytes(), k


# ------------------------------------------------------------------------------------------- /2 equals /1, value for value
def test_every_whole_voxel_read_of_2_equals_1(lay1, lay2):
    for r in lay1.index["rows"]:
        ijk = tuple(r["ijk"])
        assert lay2.view(voxels=[ijk]).n_walkers == r["end"] - r["start"]
        _assert_views_equal(lay1.view(voxels=[ijk]), lay2.view(voxels=[ijk]))


def test_a_sub_voxel_range_read_of_2_equals_1(lay1, lay2):
    r = lay1.index["rows"][1]
    s, e = r["sub"][1] + 1, r["sub"][3] - 1                                    # inside two sub-cells, off the edges
    ranges = [(s, e), (lay1.index["rows"][3]["start"] + 2, lay1.index["rows"][3]["end"])]
    _assert_views_equal(lay1.view(ranges=ranges), lay2.view(ranges=ranges))


def test_a_column_subset_read_of_2_equals_1(lay1, lay2):
    names = ["pos_x_b0u11", "pos_y_b0u11", "pos_z_b0u11", "blt_b0u3", "pos_x_ends", "comp_static", "row_source"]
    ranges = [(0, lay1.n_rows)]
    a = lay1.columns_over(names, ranges)
    b = lay2.columns_over(names, ranges)
    for k in names:
        assert a[k].dtype == b[k].dtype and a[k].tobytes() == b[k].tobytes(), k


def test_a_gradient_only_read_of_2_equals_1(lay1, lay2):
    """``modes=0``: the field tier left out -- the view is the gradient-only read, its arrays equal to /1's."""
    for r in lay1.index["rows"]:
        ijk = tuple(r["ijk"])
        _assert_views_equal(lay1.view(voxels=[ijk], modes=0), lay2.view(voxels=[ijk], modes=0))


def test_a_positions_only_read_of_2_equals_1(lay1, lay2):
    """The positions columns alone, over every voxel's rows and over one voxel's: equal to /1's."""
    names = [f"pos_{a}_b0u11" for a in "xyz"] + [f"pos_{a}_ends" for a in "xyz"] + ["pos_band_scale", "band_block"]
    a = lay1.columns_over(names, [(0, lay1.n_rows)])
    b = lay2.columns_over(names, [(0, lay2.n_rows)])
    for k in names:
        assert a[k].dtype == b[k].dtype and a[k].tobytes() == b[k].tobytes(), k
    ijk = tuple(lay1.index["rows"][2]["ijk"])
    ranges = lay1.rows_of([ijk])
    a = lay1.columns_over([f"pos_{x}_b0u11" for x in "xyz"], ranges)
    b = lay2.columns_over([f"pos_{x}_b0u11" for x in "xyz"], ranges)
    for k in a:
        assert a[k].tobytes() == b[k].tobytes(), k


def test_the_whole_view_and_the_image_read_of_2_equal_1(lay1, lay2):
    _assert_views_equal(lay1.view(), lay2.view())
    import dmipy_replay as dr
    seq = dr.set_b(dr.pgse([[1, 0, 0]], 0.3e-3, 0.9e-3, gradient_strengths=0.2, n_t=161, slew_rate=np.inf, TE=1.9e-3), [1e9])
    floor = 1.0 / np.sqrt(min(r["end"] - r["start"] for r in lay1.index["rows"]))
    S1, f1, p1 = lay1.image(seq, floor=floor)
    S2, f2, p2 = lay2.image(seq, floor=floor)
    assert S1.tobytes() == S2.tobytes() and f1.tobytes() == f2.tobytes()
    assert p1["rows"] == p2["rows"] == lay1.n_rows
    # the coded columns are read as their blocks' whole byte ranges: the plan's bytes are what moved
    coded = sum(lay2._coded_bytes(n, [(0, lay2.n_rows)]) for n in p2["columns"] if "codec" in lay2.columns[n])
    tables = sum(c["parts"][0]["nbytes"] for n, c in lay2.columns.items()
                 if not c["per_row"] and "count" not in c and not n.startswith("blt_") and n != "susc_path_scale")
    fixed = sum(lay2._rowbytes(n) for n in p2["columns"] if lay2.columns[n]["per_row"] and "codec" not in lay2.columns[n]) * p2["rows"]
    assert p2["bytes"] == fixed + coded + (p2.get("events_bytes") or 0)
    assert p2["bytes_read"] == p2["bytes"] + tables


# ---------------------------------------------------------------------------------------------------------------- the plants
def _plant(tmp_path, name):
    dest = tmp_path / name
    build_shard_set_2(DATA, dest)
    return dest


def test_a_compressed_block_whose_sha256_differs_from_the_index_is_refused_by_name(tmp_path):
    dest = _plant(tmp_path, "sha")
    manifest = json.loads((dest / "manifest.json").read_text())
    col = manifest["columns"]["pos_x_b0u11"]
    block = col["blocks"][1]
    block["sha256"] = "0" * 64
    (dest / "manifest.json").write_text(json.dumps(manifest))
    lay = open_columnar(str(dest), allow_uncertified=True)
    with pytest.raises(ValueError, match="^columnar_block_digest_mismatch: .*pos_x_b0u11"):
        lay.view(voxels=[tuple(block["voxel"])])


def test_a_planted_bit_flip_in_a_stream_is_refused_by_name(tmp_path):
    dest = _plant(tmp_path, "flip")
    manifest = json.loads((dest / "manifest.json").read_text())
    col = manifest["columns"]["blt_b0u3"]
    block = col["blocks"][0]
    path = dest / col["file"]
    data = bytearray(path.read_bytes())
    data[block["offset"]] ^= 0x01
    path.write_bytes(bytes(data))
    lay = open_columnar(str(dest), allow_uncertified=True)
    with pytest.raises(ValueError, match="^columnar_block_digest_mismatch: .*blt_b0u3"):
        lay.view(voxels=[tuple(block["voxel"])], contact=True)


def test_a_one_voxel_read_requests_exactly_that_voxels_block_byte_ranges(lay2):
    ijk = (1, 1, 0)
    want = []
    lay2c = lay2.columns
    for name, c in lay2c.items():
        if "codec" not in c:
            continue
        for b in c["blocks"]:
            if tuple(b["voxel"]) == ijk:
                want.append((c["file"], b["offset"], b["length"]))
                want.append((c["chunks_file"], 8 * b["chunks_offset"], 8 * b["chunks_length"]))
    seen = []
    original = lay2.src.read

    def record(rel, start, length):
        seen.append((rel, start, length))
        return original(rel, start, length)

    lay2.src.read = record
    try:
        lay2.view(voxels=[ijk], contact=True)
    finally:
        lay2.src.read = original
    got = [r for r in seen if r[0].endswith(".z.bin") or r[0].endswith(".z.chunks.bin")]
    assert got == want and len(got) == 2 * len([1 for n, c in lay2c.items() if "codec" in c])


def test_a_plant_that_ignores_blocks_and_decodes_from_the_objects_row_0_fails(lay1, lay2):
    """The same file decoded as one stream chunked from the object's row 0 -- what a reader that ignores ``blocks``
    does -- does not give ``/1``'s column: it refuses (the voxels' streams are not one frame) or decodes to other bytes."""
    name = "pos_x_b0u11"
    c = lay2.columns[name]
    raw = (Path(lay2.uri) / c["file"]).read_bytes()
    ref = lay1.columns_over([name], [(0, lay1.n_rows)])[name]
    try:
        q = codec.decode_chunks(raw, [0, len(raw)], c["bits"], c["chunk_walkers"], lay1.n_rows,
                                (c["shape"][-1] * 8 // c["bits"],), codec=c["codec"])
        fixed = codec.pack_fixed(q, c["bits"])
        assert fixed.tobytes() != ref.tobytes()          # the plant's decode is not the column's
    except ValueError:
        pass                                                # or it refuses outright: either way the plant fails
    # and the reader itself, which honours ``blocks``, reads the column value for value:
    assert lay2.columns_over([name], [(0, lay2.n_rows)])[name].tobytes() == ref.tobytes()


@pytest.mark.parametrize("key,value,match", [
    ("codec", "bitshuffle-zstd-9/1", "^columnar_column_codec_unsupported: .*blt_b0u3.*bitshuffle-zstd-9/1"),
    ("layout", "object_blocks", "^columnar_column_layout_unsupported: .*blt_b0u3.*object_blocks"),
])
def test_an_unknown_codec_or_layout_of_a_coded_column_is_refused_by_name(tmp_path, key, value, match):
    dest = _plant(tmp_path, f"plant_{key}")
    manifest = json.loads((dest / "manifest.json").read_text())
    manifest["columns"]["blt_b0u3"][key] = value
    (dest / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=match):
        open_columnar(str(dest), allow_uncertified=True)


@pytest.mark.parametrize("change", ["missing:offset", "missing:length", "missing:chunks_offset", "missing:chunks_length",
                                    "negative:offset", "bool:length"])
def test_a_block_record_with_a_missing_or_invalid_integer_is_refused(tmp_path, change):
    """Every stated integer of a block record must be present and non-negative: a missing key is refused, never
    filled in with a stand-in value (a `.get(key, -1)` stand-in once let a block without `offset` through)."""
    kind, key = change.split(":")
    dest = _plant(tmp_path, f"plant_{kind}_{key}")
    manifest = json.loads((dest / "manifest.json").read_text())
    block = manifest["columns"]["blt_b0u3"]["blocks"][0]
    if kind == "missing":
        del block[key]
    elif kind == "negative":
        block[key] = -1
    else:
        block[key] = True
    (dest / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="^columnar_column_codec_unsupported: .*blt_b0u3.*invalid block record"):
        open_columnar(str(dest), allow_uncertified=True)


# ------------------------------------------------------------------------------------------- one zstd path, imported lazily
def test_a_1_read_with_zstandard_unimportable_succeeds(lay1, monkeypatch):
    """``zstandard`` is the codec's ONE zstd path, imported lazily at the first coded-block decode: with the package
    made unimportable, a ``shard_set/1`` read succeeds and touches no zstd path at all."""
    before = {tuple(r["ijk"]): lay1.view(voxels=[tuple(r["ijk"])]) for r in lay1.index["rows"]}
    monkeypatch.setitem(sys.modules, "zstandard", None)          # import zstandard now raises ImportError
    assert codec._zstd_module() is None
    for ijk, v in before.items():
        _assert_views_equal(lay1.view(voxels=[ijk]), v)
    names = [n for n, c in lay1.columns.items() if c["per_row"]]
    a = lay1.columns_over(names, [(0, lay1.n_rows)])
    assert all(np.asarray(x).size for x in a.values())


def test_a_2_read_with_zstandard_unimportable_refuses_by_name(tmp_path, monkeypatch):
    """The same unimportability at the first coded-block decode of a ``shard_set/2`` read: refused by exactly
    ``codec_unavailable: bitshuffle-zstd-3/1 needs zstandard`` -- never decoded another way."""
    dest = build_shard_set_2(DATA, tmp_path / "no_zstd")
    monkeypatch.setitem(sys.modules, "zstandard", None)
    assert codec._zstd_module() is None
    lay = open_columnar(str(dest), allow_uncertified=True)         # opening reads no coded block
    ijk = tuple(lay.index["rows"][0]["ijk"])
    with pytest.raises(ValueError, match="^codec_unavailable: bitshuffle-zstd-3/1 needs zstandard$"):
        lay.view(voxels=[ijk])
    with pytest.raises(ValueError, match="^codec_unavailable: bitshuffle-zstd-3/1 needs zstandard$"):
        lay.columns_over(["pos_x_b0u11"], [(0, lay.n_rows)])


# ------------------------------------------------------------------------------------------- the certificate route on /2
def test_the_weight_column_of_a_2_layout_reads_as_on_1(tmp_path):
    """``open_weights`` on a ``shard_set/2`` layout (the certificate route, which reads the object by range): the weight
    column itself is unchanged, its blocks read, and the object's columns -- coded ones included -- read through the
    layout it opens over the same source."""
    dest = tmp_path / "w2"
    build_shard_set_2(WEIGHTS, dest)
    w1 = wcol.open_weights(str(WEIGHTS))
    w2 = wcol.open_weights(str(dest))
    assert w2.doc == w1.doc and w2.stored == w1.stored and w2.voxel_start.tolist() == w1.voxel_start.tolist()
    ijk = tuple(w1._ijk[1])
    b1, b2 = w1.weights_block(ijk), w2.weights_block(ijk)
    assert b1.rows == b2.rows and b1.tensors.keys() == b2.tensors.keys()
    for k in b1.tensors:
        assert np.asarray(b1.tensors[k]).tobytes() == np.asarray(b2.tensors[k]).tobytes(), k
    lay1 = open_columnar(str(WEIGHTS))
    lay2 = open_columnar(str(dest))
    src1 = lay1.columns_over(["row_source"], [(0, lay1.n_rows)])["row_source"]
    src2 = lay2.columns_over(["row_source"], [(0, lay2.n_rows)])["row_source"]
    assert src1.tobytes() == src2.tobytes()
    _assert_views_equal(lay1.view(voxels=[ijk]), lay2.view(voxels=[ijk]))


def test_the_certificate_route_reads_a_2_layout_by_range_from_the_hub(tmp_path, monkeypatch, pinned_hub):
    """The same object served by HTTP byte range (``hf://`` at one pinned revision): ``open_weights`` and its layout
    read the coded columns by range -- the manifest's ``blocks`` index naming exactly the byte ranges asked for."""
    dest = tmp_path / "hub"
    build_shard_set_2(WEIGHTS, dest)
    log = pinned_hub(tmp_path)
    w = wcol.open_weights("hf://fixture/local/hub")
    blk = w.weights_block([1, 0, 0])
    assert blk.n_walkers == blk.rows[1] - blk.rows[0]
    lay = open_columnar("hf://fixture/local/hub")
    v = lay.view(voxels=[(1, 0, 0)])
    assert v.n_walkers == blk.n_walkers
    coded_gets = [(p, r) for p, r, _ in log if p.endswith(".z.bin") or p.endswith(".z.chunks.bin")]
    assert coded_gets and all(r is not None for _, r in coded_gets)          # every coded read was a range request
    manifest = json.loads((dest / "manifest.json").read_text())
    for name, c in manifest["columns"].items():
        if "codec" not in c:
            continue
        for b in c["blocks"]:
            if tuple(b["voxel"]) == [1, 0, 0]:
                assert any(p.endswith(c["file"]) and r == f"bytes={b['offset']}-{b['offset'] + b['length'] - 1}"
                           for p, r in coded_gets), (name, b)
