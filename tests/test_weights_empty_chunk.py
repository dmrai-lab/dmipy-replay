"""Walkers with no rows retain their weights and moments across chunk boundaries."""
from inspect import signature
from pathlib import Path

import numpy as np

from dmipy_replay.replay import codec
from dmipy_replay.replay.weights import column as wc
from dmipy_replay.replay.weights import reader as wr
from dmipy_replay.replay.weights.read import WeightsColumn


def _column(chunk_walkers):
    # Keep one object row from the per-(walker, object) fixture, on walker 1.
    fixture = wc.load(Path(__file__).parent / "data" / "weights" / "mix_po.npz")
    header = dict(wc.prefix_header(fixture.header, 2), chunk_walkers=chunk_walkers)
    bands = header["bands_per_segment"]
    header["band_edges"] = header["band_edges"][:bands + 1]
    header["n_segments"] = 1
    header["levels"] = {level: header["levels"][level] for level in ("walker", "object")}
    keys = [key for key in fixture.streams if key[:2] == ("object", 0)]
    counts = wc.unpack_chunk(fixture.streams["object", 0, "count"], 0, fixture.header["chunk_walkers"])
    streams = {}
    for key in keys:
        stream = fixture.streams[key]
        lane = stream[0]
        if key[2] == "count":
            chunks = [[0], [1]] if chunk_walkers == 1 else [[0, 1]]
        else:
            row = wc.unpack_chunk(stream, 0, counts.sum())[:1]
            chunks = [[], row] if chunk_walkers == 1 else [row]
        streams[key] = _pack(chunks, lane)
        if key[2] not in ("count", "obj"):
            walker_chunks = [[0], row] if chunk_walkers == 1 else [[0, row[0]]]
            streams["walker", 0, key[2]] = _pack(walker_chunks, lane)
    return wc.Encoded(header, streams)


def _pack(chunks, lane):
    data, offsets = bytearray(), [0]
    for values in chunks:
        if len(values):
            width = 1 << (len(values) - 1).bit_length()
            packed, _ = codec.encode_chunks(np.asarray(values).reshape(-1, 1), min(lane, codec.MAX_BITS), width)
            data.extend(packed.tobytes())
        offsets.append(len(data))
    return lane, bytes(data), np.asarray(offsets, dtype=np.int64)


def test_empty_chunk_matches_merged_chunk_and_uncached_read(monkeypatch):
    encoded = _column(1)
    assert wc.decode_chunk(encoded, "object", (0,), 0, 1).walker.size == 0
    assert wc.decode_chunk(encoded, "object", (0,), 1, 1).walker.tolist() == [0]
    targets = np.linspace(0.1, 0.5, encoded.header["n_objects"])
    table = np.tile(targets, (encoded.header["bands_per_segment"], 1))
    durations = [encoded.header["band_edges"][-1] * encoded.header["step_s"]]

    column = WeightsColumn(encoded)
    if "chunk_walkers" in signature(column.read_horizons).parameters:
        def read(size):
            return column.read_horizons(table, durations, chunk_walkers=size, walker_moments=True)
    else:
        # The release pin uses the encoded chunk size for its calculation.
        def read(size):
            return WeightsColumn(encoded if size == 1 else _column(size)).read_horizons(table, durations)

    basis_cache = getattr(wr, "_BASIS_CACHE", None)
    if basis_cache is not None:
        basis_cache = {}
        monkeypatch.setattr(wr, "_BASIS_CACHE", basis_cache)
    split = read(1)
    merged = read(2)
    if basis_cache is not None:
        assert len(basis_cache) == 1
        prepare_basis = wr.ReferenceTerms._prepare_basis

        def uncached_basis(self, layout, targets):
            return prepare_basis(self, layout, targets, cache=False)

        monkeypatch.setattr(wr.ReferenceTerms, "_prepare_basis", uncached_basis)
    uncached = read(2)

    fields = ["log_w", "bound", "qexp", "delta", "v_raw"]
    if getattr(split, "v_walkers", None) is not None:
        assert split.v_walkers[0, 0] == 1.0
        fields.append("v_walkers")
    assert split.log_w[0, 0] == 0.0
    assert np.isfinite(split.log_w[0, 1]) and split.log_w[0, 1] != 0.0
    for field in fields:
        want = getattr(merged, field)
        for result in (split, uncached):
            got = getattr(result, field)
            assert (got.dtype, got.shape, got.tobytes()) == (want.dtype, want.shape, want.tobytes()), field
