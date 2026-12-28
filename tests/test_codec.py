"""The ``bitshuffle-zlib`` codec of a band range (:mod:`dmipy_replay.replay.codec`): the round trip, the decoded integers of
every range of the test packs against the fixed-width container's, the replay bit for bit, a walker prefix from the chunks
that hold it (locally and by byte ranges from a server), and the refusal of a codec the reader does not implement."""
import contextlib
import http.server
import json
import re
import threading
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay import codec, compression as cx, container
from dmipy_replay.replay.remote import RemotePack


DATA = Path(__file__).parent / "data"
PACKS = ("cylinder", "field", "permeable")


class _Ranges(http.server.BaseHTTPRequestHandler):
    """A GET that honours ``Range`` over one in-memory payload."""
    data = b""

    def do_GET(self):
        body = type(self).data
        start_s, _, end_s = self.headers.get("Range").split("=", 1)[1].partition("-")
        start, end = int(start_s), min(int(end_s), len(body) - 1)
        chunk = body[start:end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(body)}")
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        self.wfile.write(chunk)

    def log_message(self, *a):
        pass


@contextlib.contextmanager
def _serve(data):
    httpd = http.server.HTTPServer(("127.0.0.1", 0), type("H", (_Ranges,), {"data": data}))
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}/pack.rpk", httpd
    finally:
        httpd.shutdown()
        t.join()


def _pgse():
    return dr.pgse([[1, 0, 0], [0, 0, 1]], 0.006, 0.02, bvalues=[1e9, 3e9])


def _coded_file(tmp_path, name, chunk_walkers):
    arrays, hdr = container.read_safetensors(DATA / f"{name}.rpk")
    meta = json.loads(hdr["rpk"])
    carr, cmeta = codec.encode_ranges(dict(arrays), meta, codec=codec.CODEC, chunk_walkers=chunk_walkers)
    path = tmp_path / f"{name}.coded.rpk"
    container.write_safetensors(path, carr, {"rpk": json.dumps(cmeta)})
    return path


def _ranges(arrays):
    return {k: v for k, v in arrays.items() if re.match(r"^(pos_[xyz]|blt|susc_path_dct)_b\d+(u\d+)?$", k)}


def _integers(k, t, width):
    """The integers of a fixed-width range tensor ``t`` holding ``width`` bands (``(n_w, [n_ch,] width)``)."""
    m = re.match(r"^(?:pos_[xyz]|blt|susc_path_dct)_b\d+(?:u(\d+))?$", k)
    bits = int(m.group(1)) if m.group(1) else 8 * np.asarray(t).dtype.itemsize
    t = np.asarray(t)
    if k.startswith("susc_path_dct"):
        return np.swapaxes(np.asarray(cx._load_range(np.swapaxes(t, 1, 2), bits, width)), 1, 2)
    return np.asarray(cx._load_range(t, bits, width))


@pytest.mark.parametrize("bits", [3, 5, 8, 9, 12, 16])
@pytest.mark.parametrize("shape", [(1, 5), (7, 3, 4), (5000, 9), (4096, 2, 8)])
def test_chunks_round_trip(bits, shape):
    rng = np.random.default_rng(bits * 7 + shape[0])
    lim = min(2 ** (bits - 1) - 1, 2 ** (codec.lane_bits(bits) - 1) - 1)
    q = rng.integers(-lim, lim + 1, shape)
    q.flat[0] = -(2 ** (codec.lane_bits(bits) - 1)) if bits in (8, 16) else -lim
    stream, chunks = codec.encode_chunks(q, bits, 1024)
    assert chunks.dtype == np.int64 and chunks[0] == 0 and chunks[-1] == len(stream) and len(chunks) == -(-shape[0] // 1024) + 1
    got = codec.decode_chunks(stream, chunks, bits, 1024, shape[0], shape[1:])
    assert got.dtype == codec.lane_dtype(bits) and np.array_equal(got, q)


def test_the_bit_layout_is_the_bitshuffle_blocks():
    """Plane ``p`` of a block holds bit ``p`` of its 4096 elements, element ``8 j + i`` at bit ``i`` of byte ``j``."""
    u = np.zeros(codec.BLOCK, np.uint16)
    u[0], u[9], u[4095] = 0b1, 0b100000000000010, 0xFFFF
    planes = np.frombuffer(codec._transpose(u).tobytes(), np.uint8).reshape(16, 512)
    assert planes[0, 0] == 0b1 and planes[1, 1] == 0b10 and planes[14, 1] == 0b10
    assert planes[:, 511].tolist() == [0b10000000] * 16
    assert np.array_equal(codec._untranspose(planes.tobytes(), 16), u)


def test_zigzag_order():
    assert codec.zigzag(np.array([0, -1, 1, -2, 2]), 6).tolist() == [0, 1, 2, 3, 4]
    assert codec.unzigzag(np.array([0, 1, 2, 3, 4]), 6).tolist() == [0, -1, 1, -2, 2]
    assert codec.zigzag(np.array([-128]), 8).tolist() == [255] and codec.zigzag(np.array([-32768]), 16).tolist() == [65535]


def test_a_value_outside_the_lane_is_refused():
    with pytest.raises(ValueError, match="lane"):
        codec.encode_chunks(np.array([[200]]), 8, 4096)


def test_the_deepest_range_uses_a_32_bit_lane():
    q = np.array([[-(1 << 23), (1 << 23) - 1]], dtype=np.int32)
    stream, chunks = codec.encode_chunks(q, 24, 1)
    got = codec.decode_chunks(stream, chunks, 24, 1, 1, (2,))
    assert got.dtype == np.int32
    np.testing.assert_array_equal(got, q)
    with pytest.raises(ValueError, match="at most 24 bits"):
        codec.decode_chunks(stream, chunks, 25, 1, 1, (2,))


@pytest.mark.parametrize("name", PACKS)
def test_every_range_decodes_to_the_fixed_width_integers(tmp_path, name):
    fixed = dr.read_rpk(DATA / f"{name}.rpk", allow_uncertified=True)
    coded = dr.read_rpk(_coded_file(tmp_path, name, 512), allow_uncertified=True)
    want = _ranges(fixed.arrays)
    assert want and set(_ranges(coded.arrays)) == set(want)
    assert not [k for k in coded.arrays if codec.is_stored_range(k)]
    for k, t in want.items():
        got = coded.arrays[k]
        assert isinstance(got, codec.CodecRange) and got.shape[0] == t.shape[0]
        assert np.array_equal(_integers(k, t, got.shape[-1]), np.asarray(got)), k
        assert np.array_equal(got.fixed_width(), np.asarray(t)), k          # re-packed, the container's own bytes


@pytest.mark.parametrize("name", PACKS)
def test_the_replay_is_bit_identical(tmp_path, name):
    fixed = dr.read_rpk(DATA / f"{name}.rpk", allow_uncertified=True)
    coded = dr.read_rpk(_coded_file(tmp_path, name, 512), allow_uncertified=True)
    kw = dict(tissue=dr.Tissue(chi_iso=-1e-7), scanner=7.0) if name == "field" else {}
    seq = dr.gre(0.006) if name == "field" else _pgse()
    assert np.array_equal(np.asarray(coded.replay(seq, **kw)), np.asarray(fixed.replay(seq, **kw)))
    assert coded.plan(seq, **kw).bytes_stored > 0 and coded.plan(seq, **kw).K == fixed.plan(seq, **kw).K
    a, b = cx.read_position_coeffs(fixed.arrays), cx.read_position_coeffs(coded.arrays)
    assert np.array_equal(a, b)


def test_a_walker_prefix_is_read_from_the_chunks_that_hold_it(tmp_path):
    fixed = dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)
    coded = dr.read_rpk(_coded_file(tmp_path, "cylinder", 256), allow_uncertified=True)
    from dmipy_replay.replay.compression import walker_rows
    rows = walker_rows(coded.arrays, 300, 900)
    want = walker_rows(fixed.arrays, 300, 900)
    for k, t in _ranges(want).items():
        assert np.array_equal(_integers(k, t, rows[k].shape[-1]), np.asarray(rows[k])), k
    r = next(v for k, v in coded.arrays.items() if isinstance(v, codec.CodecRange))
    p = r.prefix(300)
    assert np.array_equal(np.asarray(p), np.asarray(r)[:300]) and p.stored_nbytes == int(r.chunks[2])
    # only the chunks that cover walkers 300:900 inflate: a stream cut after chunk 3 serves them
    cut = codec.CodecRange(r.stream[:int(r.chunks[4])], r.chunks, bits=r.bits, chunk_walkers=256, n_walkers=r.n_total,
                           tail=r.tail, n_held=2000)
    assert np.array_equal(cut.rows(300, 900), np.asarray(r)[300:900])
    with pytest.raises(ValueError, match="ends at byte"):
        cut.rows(1100, 1200)


def test_a_remote_coded_pack_with_field_modes_replays_as_the_whole_file(tmp_path):
    path = _coded_file(tmp_path, "field", 64)
    whole = dr.read_rpk(DATA / "field.rpk", allow_uncertified=True)
    tissue, seq = dr.Tissue(chi_iso=-1e-7), dr.gre(0.006)
    with _serve(path.read_bytes()) as (url, handler):
        remote = RemotePack("hf://owner/coded/field.rpk", url=url, revision="rev0", allow_uncertified=True)
        np.testing.assert_array_equal(np.asarray(remote.replay(seq, tissue=tissue, scanner=7.0)),
                                      np.asarray(whole.replay(seq, tissue=tissue, scanner=7.0)))
        assert any(n.startswith("susc_path_dct") for n in remote._coded)


def test_a_remote_coded_pack_replays_bit_for_bit_and_reads_a_prefix_by_chunks(tmp_path):
    path = _coded_file(tmp_path, "cylinder", 256)
    fixed = dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)
    seq = _pgse()
    with _serve(path.read_bytes()) as (url, handler):
        remote = RemotePack("hf://owner/coded/cylinder.rpk", url=url, revision="rev0", allow_uncertified=True)
        assert remote.plan(seq).K == fixed.plan(seq).K
        S = remote.replay(seq)
        np.testing.assert_array_equal(np.asarray(S), np.asarray(fixed.replay(seq)))
        name = next(n for n in remote._coded if n.startswith("pos_x"))
        c = remote._coded[name]
        before = remote.bytes_fetched
        held_chunks = remote._held[c["chunks"]]
        r = remote._coded_range(name, 300)                   # walkers 0:300 -> chunks 0 and 1
        assert r.n_held == 300 and remote.bytes_fetched - before == int(held_chunks[2])
        assert np.array_equal(np.asarray(r), np.asarray(remote._held[name])[:300])


def test_a_codec_the_reader_does_not_implement_is_refused_by_name(tmp_path):
    arrays, hdr = container.read_safetensors(_coded_file(tmp_path, "field", 256))
    meta = json.loads(hdr["rpk"])
    meta["compression"]["container"][0]["codec"] = "zstd-bitshuffle"
    path = tmp_path / "unknown.rpk"
    container.write_safetensors(path, dict(arrays), {"rpk": json.dumps(meta)})
    with pytest.raises(ValueError, match="zstd-bitshuffle"):
        dr.read_rpk(path, allow_uncertified=True)
    with _serve(path.read_bytes()) as (url, _):
        with pytest.raises(ValueError, match="zstd-bitshuffle"):
            RemotePack("hf://owner/coded/field.rpk", url=url, revision="rev0", allow_uncertified=True)


def test_a_coded_tensor_the_metadata_does_not_declare_is_refused(tmp_path):
    arrays, hdr = container.read_safetensors(_coded_file(tmp_path, "field", 256))
    meta = json.loads(hdr["rpk"])
    for r in meta["compression"]["container"]:
        r.pop("codec"), r.pop("chunk_walkers")
    path = tmp_path / "undeclared.rpk"
    container.write_safetensors(path, dict(arrays), {"rpk": json.dumps(meta)})
    with pytest.raises(ValueError, match="not the bitshuffle-zlib range"):
        dr.read_rpk(path, allow_uncertified=True)


def test_chunk_walkers_must_be_a_power_of_two_and_belongs_to_a_codec():
    meta = {"compression": {"container": [{"bands": [0, 4], "bits": 6, "codec": "bitshuffle-zlib", "chunk_walkers": 1000}]}}
    with pytest.raises(ValueError, match="power of two"):
        codec.refuse_unknown(meta)
    meta = {"compression": {"container": [{"bands": [0, 4], "bits": 6, "chunk_walkers": 1024}]}}
    with pytest.raises(ValueError, match="without a codec"):
        codec.refuse_unknown(meta)
    with pytest.raises(ValueError, match="power of two"):
        codec.encode_chunks(np.zeros((4, 4), int), 6, 1000)


# ----------------------------------------------------------------------------------------- the zstd codec and the free fix
def _zstd_ok():
    return codec._zstd_module() is not None


@pytest.mark.skipif(not _zstd_ok(), reason="the declared zstandard>=0.25 package is not installed: the codec's one zstd path is absent")
@pytest.mark.parametrize("bits", [3, 8, 11, 16, 24])
@pytest.mark.parametrize("shape", [(1, 5), (7, 3, 4), (5000, 9), (4096, 2, 8)])
def test_zstd_chunks_round_trip(bits, shape):
    """``bitshuffle-zstd-3/1``: zstd level 3 over the same bit-shuffled planes; every chunk decodes bit for bit, and a
    walker prefix decodes from the chunks that hold it alone."""
    rng = np.random.default_rng(bits * 13 + shape[0])
    lim = min(2 ** (bits - 1) - 1, 2 ** (codec.lane_bits(bits) - 1) - 1)
    q = rng.integers(-lim, lim + 1, shape)
    stream, chunks = codec.encode_chunks(q, bits, 1024, codec=codec.ZSTD_CODEC)
    assert codec.ZSTD_CODEC == "bitshuffle-zstd-3/1" and codec.ZSTD_LEVEL == 3
    got = codec.decode_chunks(stream, chunks, bits, 1024, shape[0], shape[1:], codec=codec.ZSTD_CODEC)
    assert got.dtype == codec.lane_dtype(bits) and np.array_equal(got, q)
    part = codec.decode_chunks(stream, chunks, bits, 1024, shape[0], shape[1:], 300, 900, codec=codec.ZSTD_CODEC)
    assert np.array_equal(part, q[300:900])
    r = codec.CodecRange(stream, chunks, bits=bits, chunk_walkers=1024, n_walkers=shape[0], tail=shape[1:],
                         codec=codec.ZSTD_CODEC)
    assert np.array_equal(np.asarray(r), q) and np.array_equal(r.fixed_width(), codec.pack_fixed(q, bits))


@pytest.mark.skipif(not _zstd_ok(), reason="the declared zstandard>=0.25 package is not installed: the codec's one zstd path is absent")
def test_the_zstd_frame_is_zstd_level_3():
    """The stored chunk is a zstd frame at level 3: the system ``zstd`` CLI decompresses it to the same bit-shuffled
    planes NumPy writes, and recompressing those planes at level 3 gives the same frame back (the id states the level;
    another level would be another codec id)."""
    import subprocess
    rng = np.random.default_rng(7)
    q = rng.integers(-2000, 2000, (300, 8))
    stream, _ = codec.encode_chunks(q, 11, 4096, codec=codec.ZSTD_CODEC)     # one chunk: one frame
    frame = stream.tobytes()
    assert frame[:4] == b"\x28\xb5\x2f\xfd"                                  # the zstd magic
    u = codec.zigzag(q.reshape(-1), 11)
    u = np.pad(u, (0, (-len(u)) % codec.BLOCK)).astype(np.uint16)
    b = np.unpackbits(u.view(np.uint8).reshape(-1, codec.BLOCK, 2), axis=2, bitorder="little")
    planes = np.packbits(b.transpose(0, 2, 1), axis=2, bitorder="little").reshape(-1).tobytes()   # NumPy's planes
    out = subprocess.run(["zstd", "-d", "-c"], input=frame, capture_output=True, check=True).stdout
    assert out == planes                                                 # an independent zstd reads the same planes
    again = subprocess.run(["zstd", "-3", "-c"], input=out, capture_output=True, check=True).stdout
    assert subprocess.run(["zstd", "-d", "-c"], input=again, capture_output=True, check=True).stdout == planes
    assert codec._zstd_compress(out, codec.ZSTD_LEVEL) == frame            # the writer's frame at the id's level 3


@pytest.mark.skipif(not _zstd_ok(), reason="the declared zstandard>=0.25 package is not installed: the codec's one zstd path is absent")
def test_a_sparse_group_column_codes_bit_exact_with_its_key_index_and_digest_beside_the_values():
    """A sparse group column, at the codec level: the rows present only for a subset of walkers -- here the 15 group
    channels on the subset rows -- coded in their own voxel-aligned blocks under ``bitshuffle-zstd-3/1`` (chunks
    counted from the subset's first row, never from the column's row 0), their key (each row's place in the whole
    column) and index (its place within the subset) kept beside the values and bound with them by a digest. The decode
    is bit-exact and scatters back onto the whole column value for value; a plant that shifts the key by one row must
    fail."""
    import hashlib
    rng = np.random.default_rng(21)
    n_walkers, n_ch, bits = 9000, 15, 11
    subset = np.flatnonzero(np.arange(n_walkers) % 4 != 0)          # the subset: rows present only for it
    q = rng.integers(-(2 ** (bits - 1)), 2 ** (bits - 1), (len(subset), n_ch)).astype(codec.lane_dtype(bits))
    key = subset.astype(np.int64)                                    # each row's key: its row in the whole column
    index = np.arange(len(subset), dtype=np.int64)                   # its index within the subset
    digest = hashlib.sha256(key.tobytes() + index.tobytes() + q.tobytes()).hexdigest()

    def scatter(key, index, values):
        """The whole column from the subset rows: validate the key/index kept beside the values, then place them."""
        if not (len(key) == len(index) == len(values)):
            raise ValueError("the sparse rows' key, index and values disagree in length")
        if not np.array_equal(np.asarray(index), np.arange(len(key))):
            raise ValueError("the sparse rows' index is not the subset's own row order")
        if len(key) and (key[0] < 0 or key[-1] >= n_walkers or np.any(np.diff(key) <= 0)):
            raise ValueError("the sparse rows' key is not strictly increasing rows of the whole column")
        whole = np.full((n_walkers, values.shape[1]), values.min() - 1, values.dtype)
        whole[key] = values
        return whole

    stream, chunks = codec.encode_chunks(q, bits, 4096, codec=codec.ZSTD_CODEC)   # the subset's own block
    assert len(chunks) == -(-len(subset) // 4096) + 1
    back = codec.decode_chunks(stream, chunks, bits, 4096, len(subset), (n_ch,), codec=codec.ZSTD_CODEC)
    assert back.dtype == codec.lane_dtype(bits) and back.tobytes() == q.tobytes()  # bit-exact
    part = codec.decode_chunks(stream, chunks, bits, 4096, len(subset), (n_ch,), 5000, 7000, codec=codec.ZSTD_CODEC)
    assert part.tobytes() == q[5000:7000].tobytes()                                # a row slice, its chunks alone
    assert hashlib.sha256(key.tobytes() + index.tobytes() + back.tobytes()).hexdigest() == digest
    want = np.full((n_walkers, n_ch), q.min() - 1, q.dtype)
    want[subset] = q
    assert np.array_equal(scatter(key, index, back), want)                        # scattered back, value for value
    # the plant: the key (or the index) shifted by one row must fail -- the checks and the digest all catch it
    bad_key = np.roll(key, 1)
    with pytest.raises(ValueError, match="key"):
        scatter(bad_key, index, back)
    with pytest.raises(ValueError, match="index"):
        scatter(key, np.roll(index, 1), back)
    assert hashlib.sha256(bad_key.tobytes() + index.tobytes() + back.tobytes()).hexdigest() != digest


def test_unzigzag_is_done_in_the_lanes_own_dtype_and_is_identical():
    """The free fix: ``unzigzag`` undoes the zigzag in the lane's own unsigned dtype instead of widening to int64; the
    values are the int64 route's, bit for bit, at every lane."""
    rng = np.random.default_rng(3)
    for bits in (3, 5, 8, 9, 12, 16, 24):
        w = codec.lane_bits(bits)
        u = rng.integers(0, 2 ** w, 4096).astype(codec._lane_unsigned(w))
        ref = ((u.astype(np.int64) >> 1) ^ -(u.astype(np.int64) & 1)).astype(codec.lane_dtype(bits))
        got = codec.unzigzag(u, bits)
        assert got.dtype == codec.lane_dtype(bits) and np.array_equal(got, ref)
        assert codec.unzigzag(codec.zigzag(got, bits), bits).tobytes() == got.tobytes()


def test_the_existing_zlib_outputs_are_unchanged_by_the_lane_dtype_fix(tmp_path):
    """``bitshuffle-zlib`` decodes to the same bytes as before the ``unzigzag`` fix: a coded pack's replay and its
    re-packed fixed-width container are bit for bit the plain pack's."""
    fixed = dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)
    coded = dr.read_rpk(_coded_file(tmp_path, "cylinder", 256), allow_uncertified=True)
    for k, t in _ranges(fixed.arrays).items():
        got = coded.arrays[k]
        assert np.array_equal(_integers(k, t, got.shape[-1]), np.asarray(got)), k
        assert got.fixed_width().tobytes() == np.asarray(t).tobytes(), k


def test_the_bitshuffle_c_path_is_bit_identical_to_numpy():
    """The optional ``bitshuffle`` C library, where it imports, writes byte-identical planes to NumPy's transpose: the
    same transposed bytes and the same untransposed lane array, at every lane width."""
    pytest.importorskip("bitshuffle", reason="the bitshuffle C library is not installed: the NumPy path is the one that "
                                             "must always work, and it is what runs here")
    rng = np.random.default_rng(11)
    for w in (8, 16, 32):
        u = rng.integers(0, 2 ** w, 3 * codec.BLOCK + 17).astype(codec._lane_unsigned(w))
        u = np.pad(u, (0, (-len(u)) % codec.BLOCK))
        b = np.unpackbits(u.astype(u.dtype.newbyteorder("<")).view(np.uint8).reshape(-1, codec.BLOCK, w // 8), axis=2,
                          bitorder="little")
        np_planes = np.packbits(b.transpose(0, 2, 1), axis=2, bitorder="little").reshape(-1)
        c_planes = codec._transpose(u)                       # takes the C path: the library imports
        assert c_planes.dtype == np.uint8 and c_planes.tobytes() == np_planes.tobytes()
        assert codec._untranspose(c_planes, w).tobytes() == u.tobytes()


def test_an_embedded_coded_pack_carries_the_fixed_width_container(tmp_path):
    from dmipy_replay.replay.phantom import embed_pack
    coded = dr.read_rpk(_coded_file(tmp_path, "field", 256), allow_uncertified=True)
    fixed = dr.read_rpk(DATA / "field.rpk", allow_uncertified=True)
    tensors, subs = {}, [{}]
    embed_pack(subs, tensors, 0, coded)
    for k, t in fixed.arrays.items():
        assert np.array_equal(tensors[f"substrate0/{k}"], np.asarray(t)), k
    assert not any("codec" in r for r in subs[0]["pack_meta"]["compression"]["container"])


@pytest.mark.parametrize("channel", ["position", "local_time"])
def test_window_interior_requires_smoothed_bridge(channel):
    T = 2.0
    if channel == "position":
        read = cx.positions_at
        arrays = {f"pos_{axis}": np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 0.5]]) for axis in "xyz"}
        expected = np.array([[[1.0] * 3, [3.0] * 3]])
        middle = np.array([[[2.5] * 3]])
    else:
        read = cx.local_time_at
        arrays = {"blt_start": np.array([0.0, -1.0]), "blt_endpoint": np.array([-1.0, -3.0]),
                  "blt_bridge_dst": np.array([[0.0], [0.5]])}
        expected = np.array([[-1.0, -3.0]])
        middle = np.array([[-1.5]])
    meta = {"T": T}
    walkers = slice(1, 2)
    np.testing.assert_array_equal(read(arrays, meta, [0.0, T], walkers), expected)
    with pytest.raises(ValueError, match=rf"{read.__name__}: an interior instant requires smoothed=True"):
        read(arrays, meta, [0.0, T / 2, T], walkers)
    result = read(arrays, meta, [T, T / 2, 0.0], walkers, smoothed=True)
    np.testing.assert_array_equal(result[:, [2, 0]], expected)
    np.testing.assert_array_equal(result[:, 1:2], middle)
