"""The dither-aware position read (host_dither.decode_position_coeffs) of writer-made host-dithered shards.

The raw read (compression.read_position_coeffs) keeps refusing a dithered pack outside a route by name. A caller that
undoes the dither (a certificate's statements, from walker slices of each shard) reads through
``decode_position_coeffs``: the same decode as the pack's read, so its coefficients are that read's bit for bit.
"""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay import compression as rc
from dmipy_replay.replay import host_dither as hd
from dmipy_replay.replay.columnar import open_columnar
from dmipy_replay.replay.container import read_safetensors

ORIGIN_DATA = Path(__file__).parent / "data" / "origin_runs"


def _checksums():
    return dict(line.split()[::-1] for line in (ORIGIN_DATA / "SHA256SUMS").read_text().splitlines())


@pytest.fixture(scope="module")
def shards():
    """The two host-dithered shards the writer made for the origin-runs layout, each checked against its sha256."""
    checksums = _checksums()
    out = []
    for i in range(2):
        path = ORIGIN_DATA / f"shard-{i}.rpk"
        assert sha256(path.read_bytes()).hexdigest() == checksums[path.name]
        out.append(dr.read_rpk(str(path), allow_uncertified=True))
    assert all(shard.meta["compression"]["dither"] is not None for shard in out)
    return out


def _without_keys(arrays):
    return {k: v for k, v in arrays.items() if k.split("/")[-1] != hd.POSITION_KEY}


def _subtracted_by_hand(arrays, record, window, a, b):
    """The statements' former decode of rows ``a:b``: the plain ``q step`` less ``u step``, ``u`` regenerated here from
    the record's runs, at each row's block (the endpoints carry none)."""
    n_w, n_c, n_ax = rc.position_shape(arrays)
    C = np.array(rc.read_position_coeffs(rc.walker_rows(_without_keys(arrays), a, b), cached=False), np.float64)
    keys = hd.row_keys(record, n_w, window, "test")[a:b]
    u = hd.stream(keys, n_ax, n_c - 2)                                                       # (n, n_axes, K)
    table = np.asarray(arrays["pos_band_scale"], np.float64)                             # (n_blocks, n_axes, K)
    if "band_block" in arrays:
        step = table[np.asarray(arrays["band_block"], np.int64)[a:b]]
    else:                                                                                # one block for every row
        assert table.shape[0] == 1
        step = np.broadcast_to(table[0], (b - a, *table.shape[1:]))
    C[:, 2:, :] -= np.transpose(u * step, (0, 2, 1))
    return C


def test_the_raw_read_of_a_dithered_shard_is_refused_by_name(shards):
    for shard in shards:
        for window in range(shard.n_windows):
            arrays = shard.window(window).arrays
            with pytest.raises(hd.HostCodingRefusal) as caught:
                rc.read_position_coeffs(rc.walker_rows(arrays, 3, 17), dtype=np.float64)
            assert caught.value.name == "host_dither_route"


def test_the_dithered_read_is_the_rpk_read_bit_for_bit(shards):
    """Every window and walker slice of each shard: the dither-aware read equals the pack's own decoded read (which
    subtracts the dither) and the statements' former subtraction by hand, bit for bit; it is not the plain decode."""
    for shard in shards:
        record = shard.meta["compression"]["dither"]
        for window in range(shard.n_windows):
            pk = shard.window(window)
            n = pk.n_walkers
            whole = hd.decode_position_coeffs(pk.arrays)
            assert whole.dtype == np.float64
            np.testing.assert_array_equal(whole, hd.decode_positions(pk))
            np.testing.assert_array_equal(whole, _subtracted_by_hand(pk.arrays, record, window, 0, n))
            plain = rc.read_position_coeffs(_without_keys(pk.arrays), cached=False)
            np.testing.assert_array_equal(whole[:, :2], plain[:, :2])
            assert np.all(np.any(whole[:, 2:] != plain[:, 2:], axis=(1, 2)))     # every walker's dither subtracted
            for a, b in ((0, n), (0, 1), (3, 17), (n - 5, n)):
                got = hd.decode_position_coeffs(pk.arrays, record, window=window, rows=(a, b))
                np.testing.assert_array_equal(got, whole[a:b])
                np.testing.assert_array_equal(got, _subtracted_by_hand(pk.arrays, record, window, a, b))
                # the keys from the record alone, where the arrays carry none
                bare = hd.decode_position_coeffs(_without_keys(pk.arrays), record, window=window, rows=(a, b))
                np.testing.assert_array_equal(bare, whole[a:b])


def test_the_columnar_origin_runs_read_is_the_rpk_read_bit_for_bit():
    """A host-dithered origin-runs layout (its rows' keys and counter stride from each source shard): the dither-aware
    read of each window equals the pack's decoded read, and its raw read is refused by name."""
    coded = open_columnar(str(ORIGIN_DATA / "coded"), allow_uncertified=True)
    pack = coded.view(ranges=[(2, 12), (31, 48)]).walkers(1, 26)
    for window in range(pack.n_windows):
        pk = pack.window(window)
        assert hd.POSITION_KEY in pk.arrays
        np.testing.assert_array_equal(hd.decode_position_coeffs(pk.arrays), hd.decode_positions(pk))
        with pytest.raises(hd.HostCodingRefusal) as caught:
            rc.read_position_coeffs(pk.arrays)
        assert caught.value.name == "host_dither_route"


def test_an_undithered_read_is_the_plain_read_byte_for_byte():
    plain = open_columnar(str(ORIGIN_DATA / "float"), allow_uncertified=True)
    pack = plain.view(ranges=[(2, 12), (31, 48)]).walkers(1, 26)
    for window in range(pack.n_windows):
        arrays = pack.window(window).arrays
        assert hd.POSITION_KEY not in arrays
        want = rc.read_position_coeffs(arrays, cached=False)
        got = hd.decode_position_coeffs(arrays)
        assert got.dtype == want.dtype and got.shape == want.shape and got.tobytes() == want.tobytes()


def test_the_record_gives_the_keys_over_a_files_stale_keys(shards):
    """A pack made from a file's tensors as stored (not by ``read_rpk``) keeps the writer's later-window keys from before
    its windows were joined: window 1's are window 0's. Given the record, the read takes the record's keys for the
    window and is the ``read_rpk`` read bit for bit; read with the stale keys, it would not be."""
    for i, shard in enumerate(shards):
        arrays, header = read_safetensors(str(ORIGIN_DATA / f"shard-{i}.rpk"))
        meta = json.loads(header["rpk"])
        record = meta["compression"]["dither"]
        raw = dr.ReplayPack(arrays, meta)
        for window in range(shard.n_windows):
            own = raw._window_arrays(window)
            n = rc.position_shape(own)[0]
            stale = not np.array_equal(np.asarray(own[hd.POSITION_KEY], np.uint64), hd.row_keys(record, n, window, "t"))
            assert stale == (window > 0)
            want = hd.decode_positions(shard.window(window))
            np.testing.assert_array_equal(hd.decode_position_coeffs(own, record, window=window), want)
            np.testing.assert_array_equal(hd.decode_position_coeffs(own, record, window=window, rows=(3, 17)), want[3:17])
            if stale:
                assert not np.array_equal(hd.decode_position_coeffs(own), want)


def test_a_record_that_cannot_give_the_rows_keys_is_refused_by_name(shards):
    shard = shards[0]
    record = shard.meta["compression"]["dither"]
    arrays = shard.window(0).arrays
    with pytest.raises(hd.HostCodingRefusal) as caught:
        hd.decode_position_coeffs(rc.walker_rows(arrays, 0, 7), record)          # the runs cover 32 rows, not 7
    assert caught.value.name == "host_dither_runs_invalid"
    with pytest.raises(hd.HostCodingRefusal) as caught:
        hd.decode_position_coeffs(arrays, {**record, "label": "host_field"})
    assert caught.value.name == "host_dither_record_unknown"
