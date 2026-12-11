"""The weight column is read by walker chunk: the rows of one chunk at a time, the numbers of the whole decoded column, a
working memory bounded by the chunk's rows, and a prefix read refused unless the pack declares its walkers shuffled.

Every comparison checks exact equality against the same functions applied to the whole column decoded at once.
The stored reference values are checked in ``test_weights_parity.py`` and ``test_weights_mixtures.py``."""
import hashlib
import json
import tracemalloc
import weakref
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay.container import read_safetensors, write_safetensors
from dmipy_replay.replay.weights import basis as wb
from dmipy_replay.replay.weights import column as wc
from dmipy_replay.replay.weights import reader as wr
from dmipy_replay.replay.weights.read import WeightsColumn


DATA = Path(__file__).parent / "data" / "weights"
REF = dict(np.load(DATA / "mixture_targets.npz", allow_pickle=False))
SEGS = {"one": [0, 1], "pw": [0, 1], "po": [0, 1], "pooled": [0, 1]}
COLUMNS = {t: wc.load(DATA / f"mix_{t}.npz") for t in SEGS}
LEVELS = ("walker", "object", "band", "cell")
CASES = [(t, tg, lv) for t in SEGS for tg in ("seg", "obj", "sched") for lv in LEVELS]


@pytest.mark.parametrize("name,level", [
    ("one", "walker"), ("pw", "band"), ("po", "object"), ("pooled", "cell"),
    ("one", "cell"), ("pw", "walker"), ("po", "band"), ("pooled", "object"),
])
def test_a_chunks_rows_are_the_rows_of_its_walkers_in_the_whole_decode(name, level):
    enc = COLUMNS[name]
    whole = wc.decode(enc, level, SEGS[name])
    edges = wc.walker_chunks(enc.header["n_walkers"], enc.header["chunk_walkers"])
    assert len(edges) - 1 == 4
    for c in range(len(edges) - 1):
        lo, hi = int(edges[c]), int(edges[c + 1])
        part = wc.decode_chunk(enc, level, SEGS[name], c, hi - lo)
        sel = (whole.walker >= lo) & (whole.walker < hi)
        assert part.n_walkers == hi - lo
        assert np.array_equal(part.walker + lo, whole.walker[sel]) and np.array_equal(part.seg, whole.seg[sel])
        assert np.array_equal(part.ng, whole.ng[sel]) and np.array_equal(part.U, whole.U[sel])
        for f in ("obj", "band"):
            assert (getattr(part, f) is None) == (getattr(whole, f) is None)
            if getattr(part, f) is not None:
                assert np.array_equal(getattr(part, f), getattr(whole, f)[sel])
    cut = wc.decode_chunk(enc, level, SEGS[name], 1, 10)                      # a prefix ends inside a chunk
    keep = (wc.decode(enc, level, SEGS[name]).walker >= edges[1]) & (whole.walker < edges[1] + 10)
    assert cut.n_walkers == 10 and np.array_equal(cut.walker + edges[1], whole.walker[keep])


def _chosen(col_name, target):
    """The level the column's read takes for the target: the coarsest whose rows resolve it, judged from the header alone
    before anything is decoded (``WeightsColumn``'s own rule)."""
    return WeightsColumn(COLUMNS[col_name])._level(REF[f"tab|{col_name}|{target}"], (0, 1))


def _resolves(col_name, target, level):
    """Whether ``level``'s rows resolve the target and the header's reference, judged on the rows' layout alone (the
    reader's :func:`check_resolves` on a column of no values), before anything is decoded."""
    try:
        wr.check_resolves(WeightsColumn(COLUMNS[col_name])._probe(level, (0, 1)), COLUMNS[col_name].header,
                          REF[f"tab|{col_name}|{target}"])
    except wc.CodecRefusal:
        return False
    return True


#: every (column, target, level) by what its layout says, before anything is decoded: the level the read takes, another level
#: that also resolves the target (the read takes a coarser one), and a level that does not resolve the target or the
#: header's reference
CHOSEN = [c for c in CASES if _chosen(c[0], c[1]) == c[2]]
FINER = [c for c in CASES if _chosen(c[0], c[1]) != c[2] and _resolves(*c)]
COARSER = [c for c in CASES if not _resolves(*c)]


def test_the_cases_are_split_exactly():
    assert len(CHOSEN) + len(FINER) + len(COARSER) == len(CASES) == 48
    assert (len(CHOSEN), len(FINER), len(COARSER)) == (12, 14, 22)


@pytest.mark.parametrize("col_name,target,level", [
    ("one", "seg", "walker"), ("one", "obj", "object"), ("pw", "sched", "band"),
    ("po", "seg", "object"), ("po", "sched", "cell"), ("pooled", "obj", "object"),
    ("pooled", "sched", "cell"),
])
def test_the_chunked_read_is_bit_for_bit_the_read_of_the_whole_decoded_column(col_name, target, level):
    """``WeightsColumn.read_horizons`` (one walker chunk at a time) against ``log_weight_column`` and
    ``predicted_v_column`` of the whole column decoded at once, at the level the read takes."""
    enc = COLUMNS[col_name]
    tab = REF[f"tab|{col_name}|{target}"]
    whole = wc.decode(enc, level, SEGS[col_name])
    want = wr.log_weight_column(whole, enc.header, tab)
    v = wr.predicted_v_column(whole, enc.header, tab)
    w = WeightsColumn(wc.Encoded(enc.header, {k: s for k, s in enc.streams.items() if k[0] == level}))
    got = w.read_horizons(tab, [(enc.header["band_edges"][-1]) * w.step_s])
    assert got.needs[0].level == level
    assert all(np.array_equal(g[0], x) for g, x in zip((got.log_w, got.bound, got.qexp), want)) and got.v_raw[0] == v


@pytest.mark.parametrize("col_name,target,level", [
    ("one", "seg", "band"), ("one", "seg", "object"), ("pw", "seg", "cell"),
    ("po", "seg", "cell"), ("pooled", "obj", "cell"),
])
def test_a_finer_level_also_serves_and_the_coarser_one_is_taken(col_name, target, level):
    """The whole column decoded at a finer level reads the target (finite weights, no refusal), and the read takes the
    coarser level that already resolves it."""
    enc = COLUMNS[col_name]
    tab = REF[f"tab|{col_name}|{target}"]
    lw, b, q = wr.log_weight_column(wc.decode(enc, level, SEGS[col_name]), enc.header, tab)
    assert lw.shape == (enc.header["n_walkers"],) and np.all(np.isfinite(b)) and np.all(np.isfinite(q))
    got = WeightsColumn(enc).read_horizons(tab, [(enc.header["band_edges"][-1]) * wc.check_header(enc.header)["step_s"]])
    assert got.needs[0].level == _chosen(col_name, target) and LEVELS.index(got.needs[0].level) < LEVELS.index(level)


@pytest.mark.parametrize("col_name,target,level", [
    ("one", "obj", "walker"), ("one", "obj", "band"), ("pw", "sched", "object"),
    ("po", "seg", "walker"), ("po", "seg", "band"), ("pooled", "obj", "walker"),
    ("pooled", "sched", "object"),
])
def test_a_level_coarser_than_the_target_and_the_reference_resolve_is_refused_by_name(col_name, target, level):
    enc = COLUMNS[col_name]
    tab = REF[f"tab|{col_name}|{target}"]
    whole = wc.decode(enc, level, SEGS[col_name])
    with pytest.raises(wc.CodecRefusal, match="^weights_level_too_coarse"):
        wr.log_weight_column(whole, enc.header, tab)
    with pytest.raises(wc.CodecRefusal, match="^weights_level_too_coarse"):
        wr.predicted_v_column(whole, enc.header, tab)


def test_shared_node_blocks_read_in_chunks_equal_the_whole_column():
    """A rung per walker read at a target that differs between objects has blocks of more than ``GROUPS_EXACT`` groups,
    read by the shared-node form; a walker's factor is its own rows' alone, so a ``VFactor`` fed the column in two chunks
    gives the whole column's per-walker second moments and ``v_raw`` bit for bit."""
    enc = COLUMNS["pw"]
    col = wc.decode(enc, "object", [0, 1])
    tab = REF["tab|pw|obj"]
    kt = wc.cell_kappa(col, tab, enc.header["band_edges"])
    nb = len(enc.header["band_edges"]) - 1
    uc, ci = np.unique(col.obj * (nb + 2) + nb + col.seg, return_inverse=True)
    ci = ci.reshape(-1)
    kt_c = np.zeros(len(uc))
    kt_c[ci] = kt
    d = enc.header["reference"]["designs"][0]
    rungs = np.asarray(d["rungs"], np.float64)[:, 0]
    used = col.U[:, 0] > 0
    args = (col.U[used], kt_c, rungs, d["fractions"], np.zeros(len(uc), np.int64), enc.header["u_max"])
    m, info = wr.predicted_second_moment_blocks(col.walker[used], col.n_walkers, ci[used], *args)
    assert info["shared_node"] > 0
    whole = wr.VFactor(enc.header, tab, 1, col.n_walkers)
    whole.add(0, col, [len(col.walker)])
    parts = wr.VFactor(enc.header, tab, 1, col.n_walkers)
    for lo, hi in ((0, 200), (200, 400)):
        sel = (col.walker >= lo) & (col.walker < hi)
        part = wc.Column(col.level, hi - lo, col.walker[sel] - lo, col.seg[sel], col.obj[sel], None, col.ng[sel],
                         col.U[sel], col.steps, col.u_max, col.bands_per_segment)
        parts.add(lo, part, [len(part.walker)])
    assert np.array_equal(parts.values(), whole.values()) and np.array_equal(parts.logv, whole.logv)
    with np.errstate(over="ignore"):
        assert np.array_equal(np.exp(whole.logv[0, 0]), m)


def test_the_working_memory_of_a_read_is_bounded_by_its_chunks_rows(monkeypatch):
    """Bound the incremental peak of a warmed read, and check that decoded rows are released as storage advances."""
    path = DATA / "sparse_trials.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "98fd433bc5648530dafb4990b844253b57dea604d162e119b5a9c3ffb3ecf5c1"
    enc = wc.load(path)
    w = WeightsColumn(enc)
    tab = np.full((len(enc.header["band_edges"]) - 1, 1), 0.3)
    dur = float(enc.header["band_edges"][-1]) * w.step_s
    level = w.needs(tab, dur).level
    edges = wc.walker_chunks(w.n_walkers, enc.header["chunk_walkers"])
    rows = max(len(wc.decode_chunk(enc, level, (0,), c, int(edges[c + 1] - edges[c])).walker) for c in range(len(edges) - 1))
    w.read(tab, dur)                                                          # warm
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        # A caller may already be tracing. Discard its earlier peaks and exclude the live heap at read entry.
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        w.read(tab, dur)
        peak = tracemalloc.get_traced_memory()[1] - baseline
    finally:
        if not tracing:
            tracemalloc.stop()
    assert len(edges) - 1 == 6 and peak <= wr.ROW_BYTES * rows + wr.WALKER_BYTES * w.n_walkers + 1e6, (peak, rows)

    # The byte budget also covers decoder scratch. Check decoded storage lifetimes independently of that slack.
    decoded_modes = []
    decode = wc.chunk_column

    def track_chunk(*args):
        # Assigning the newly decoded chunk can briefly overlap with the immediately preceding chunk.
        assert all(modes() is None for modes in decoded_modes[:-1]), "a completed storage chunk is still held"
        chunk = decode(*args)
        decoded_modes.append(weakref.ref(chunk.U))
        return chunk

    monkeypatch.setattr(wc, "chunk_column", track_chunk)
    w.read(tab, dur)
    assert len(decoded_modes) == len(edges) - 1
    assert all(modes() is None for modes in decoded_modes)


def test_the_cell_terms_of_distinct_values_are_those_of_every_row():
    """``cell_terms`` evaluates the basis once per distinct permeability (pair); each row has the number the per-row
    formula gives, bit for bit."""
    rng = np.random.default_rng(2)
    n, M, um = 500, 4, 0.2
    ng = rng.integers(0, 3, n)
    U = rng.uniform(0, 1, (n, M))
    kn = rng.choice([0.0, 0.1, 0.3, 0.7], n)
    kd = rng.choice([0.1, 0.25, 0.5], n)
    st = rng.uniform(0.001, 0.02, M)
    lr, rem, qe = wr.cell_terms(ng, U, kn, kd, um, st)
    a = wb.coefficients(kd, um, M) - wb.coefficients(kn, um, M)
    with np.errstate(divide="ignore", invalid="ignore"):
        lead = np.where(ng > 0, ng * np.log(kn / kd), 0.0)
    assert np.array_equal(lr, lead + np.sum(a * U, -1))
    assert np.array_equal(rem, (U[..., 0] + st[0]) * wb.tail_bound(kn, kd, um, M))
    assert np.array_equal(qe, np.sum(a * a * st * st, -1) / 8.0)


# --------------------------------------------------------------------------------------------- the prefix is declared
PACK = DATA / "permeable_weights.rpk"


def _declared(tmp_path, value):
    arrays, md = read_safetensors(str(PACK))
    meta = json.loads(md["rpk"])
    if value is None:
        del meta["compression"]["precision_tiers"]["walkers_shuffled"]
    else:
        meta["compression"]["precision_tiers"]["walkers_shuffled"] = value
    path = tmp_path / f"declared_{value}.rpk"
    write_safetensors(str(path), arrays, dict(md, rpk=json.dumps(meta)))
    return dr.read_rpk(str(path), allow_uncertified=True)


@pytest.mark.parametrize("value", [True, False, None])
def test_a_prefix_read_is_refused_by_name_unless_the_pack_declares_its_walkers_shuffled(tmp_path, value):
    p = _declared(tmp_path, value)
    assert p.weights.n_walkers == 2000                                        # every walker is no prefix
    if value is True:
        assert p.walkers(0, 512).weights.n_walkers == 512
        assert p.weights.prefix(512).n_walkers == 512
    else:
        with pytest.raises(wc.CodecRefusal, match="weights_prefix_not_fair"):
            p.walkers(0, 512).weights
        with pytest.raises(wc.CodecRefusal, match="weights_prefix_not_fair"):
            p.weights.prefix(512)


def test_a_column_held_without_a_pack_declares_nothing_and_has_no_prefix():
    enc = COLUMNS["pw"]
    assert WeightsColumn(enc).n_walkers == 400
    with pytest.raises(wc.CodecRefusal, match="weights_prefix_not_fair"):
        WeightsColumn(enc).prefix(100)
    with pytest.raises(wc.CodecRefusal, match="weights_prefix_not_fair"):
        WeightsColumn(enc, n_held=100, walkers_shuffled=False)
    assert WeightsColumn(enc, walkers_shuffled=True).prefix(100).n_walkers == 100


def test_a_q1_stream_in_the_32_bit_lane_is_read_and_an_unknown_lane_is_refused_by_name():
    # a long segment at a fine step gives q1 beyond 16 bits: the writer states the 32-bit lane
    import numpy as np
    import pytest
    from dmipy_replay.replay import codec
    from dmipy_replay.replay.weights import column as col
    q = np.array([0, 1, -1, 32767, -32768, 40000, -9_000_000, 2**31 - 1, -(2**31 - 1)], np.int64)
    width = 1 << (q.size - 1).bit_length()
    stream, chunks = codec.encode_chunks(q.astype(np.int32).reshape(-1, 1), codec.MAX_BITS, width)
    assert int(chunks.size) == 2
    rec = (32, np.asarray(stream, np.uint8).tobytes(), np.asarray(chunks, np.int64))
    assert np.array_equal(col.unpack_chunk(rec, 0, q.size), q)
    with pytest.raises(col.CodecRefusal) as e:
        col.unpack_chunk((24, rec[1], rec[2]), 0, q.size)
    assert e.value.name == "weights_codec_stream_mismatch"
