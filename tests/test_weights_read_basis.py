"""Same-process comparison with the chunk-local basis evaluation."""
from pathlib import Path

import numpy as np
import pytest

from dmipy_replay.replay.weights import column as wc
from dmipy_replay.replay.weights import reader as wr
from dmipy_replay.replay.weights.read import WeightsColumn, WeightsHorizons


def _read_with_chunk_local_basis(column, table, durations, *, groups, n_groups):
    """The pre-hoist read loop, using unprepared ReferenceTerms as before."""
    durations = np.asarray(durations, np.float64)
    level = column._level(table, column._reach(durations[-1])[1])
    needs = tuple(column._needs(level, d) for d in durations)
    n = column.n_walkers
    whole = wc.check_header(column.encoded.header)
    edges = wc.walker_chunks(whole["n_walkers"], whole["chunk_walkers"])
    terms = wr.ReferenceTerms(column.header)
    v = wr.VFactor(column.header, table, len(durations), n)
    lw, bound, qe, dl = (np.empty((len(durations), n)) for _ in range(4))
    for c, first in enumerate(edges[:-1]):
        if first >= n:
            break
        last = min(edges[c + 1], n)
        chunk = wc.chunk_column(whole, column.encoded.streams, level, needs[-1].segments, c, last - first)
        ends = [int(np.searchsorted(chunk.seg, nd.segments[-1], side="right")) for nd in needs]
        kt = wc.table_at(chunk, table)
        lw[:, first:last], bound[:, first:last], qe[:, first:last], dl[:, first:last] = \
            terms.log_weight_horizons(chunk, kt, ends)
        for i, end in enumerate(ends):
            v.add_rows(i, first, wc.head(chunk, end), kt[:end])
    return WeightsHorizons(needs, durations, lw, bound, qe, dl, v.values(), column.n_modes,
                           v.values_by_group(groups, n_groups))


def _capture(call, monkeypatch):
    """Compare the public result and the VFactor arrays before they are combined."""
    factors = []
    vfactor = wr.VFactor

    def record(*args):
        v = vfactor(*args)
        factors.append(v)
        return v

    with monkeypatch.context() as mp:
        mp.setattr(wr, "VFactor", record)
        try:
            result = call()
        except (wc.CodecRefusal, wr.WeightsRefusal) as ex:
            return {"refusal": (type(ex), str(ex))}
    v, = factors
    return vars(result) | ({"second_moment": v.second_moment} if v.one_rung else {"logv": v.logv})


def _assert_bit_equal(want, got):
    assert want.keys() == got.keys()
    for name, x in want.items():
        y = got[name]
        if isinstance(x, (np.ndarray, float)):
            x, y = np.asarray(x), np.asarray(y)
            assert (x.shape, x.dtype) == (y.shape, y.dtype), name
            assert x.tobytes() == y.tobytes(), name
        else:
            assert x == y, name


DATA = Path(__file__).parent / "data" / "weights"
#: Independent target inputs for the same-process comparisons.
TABLES = DATA / "mixture_targets.npz"


@pytest.mark.parametrize("name,target,dtype", [
    ("one", "seg", np.float64),
    ("one", "sched", np.float32),
    ("pw", "seg", np.float32),
    ("pw", "sched", np.float64),
    ("po", "obj", np.float32),
    ("po", "sched", np.float64),
    ("pooled", "obj", np.float64),
    ("pooled", "sched", np.float32),
])
def test_weighted_reads_reuse_the_same_basis_terms(name, target, dtype, monkeypatch):
    column = WeightsColumn(wc.load(DATA / f"mix_{name}.npz"))
    with np.load(TABLES) as ref:
        table = ref[f"tab|{name}|{target}"].astype(dtype)
    durations = [i * column.step_s for i in column.band_edges[1:]]
    groups = dict(groups=np.arange(column.n_walkers) % 7, n_groups=7)
    want = _capture(lambda: _read_with_chunk_local_basis(column, table, durations, **groups), monkeypatch)
    got = _capture(lambda: column.read_horizons(table, durations, **groups), monkeypatch)
    _assert_bit_equal(want, got)
    want = _capture(lambda: _read_with_chunk_local_basis(column, table, durations[-1:], **groups).at(0), monkeypatch)
    got = _capture(lambda: column.read(table, durations[-1], **groups), monkeypatch)
    _assert_bit_equal(want, got)


def test_a_negative_target_is_refused_only_when_its_rows_are_read(monkeypatch):
    column = WeightsColumn(wc.load(DATA / "mix_pw.npz"))
    with np.load(TABLES) as ref:
        table = ref["tab|pw|seg"]
    durations = [i * column.step_s for i in column.band_edges[1:]]
    table[-1] = -1.0
    groups = dict(groups=np.zeros(column.n_walkers, dtype=int), n_groups=1)
    want = _capture(lambda: _read_with_chunk_local_basis(column, table, durations[:1], **groups).at(0), monkeypatch)
    got = _capture(lambda: column.read(table, durations[0], **groups), monkeypatch)
    _assert_bit_equal(want, got)
    with pytest.raises(ValueError, match="^a negative permeability$"):
        column.read(table, durations[-1])


@pytest.mark.parametrize("dtype,method,size", [
    (np.float64, "read", 1),
    (np.float32, "read", 137),
    (np.float64, "read", 1000),
    (np.float32, "read", "all"),
    (np.float32, "read_horizons", 1),
    (np.float64, "read_horizons", 137),
    (np.float32, "read_horizons", 1000),
    (np.float64, "read_horizons", "all"),
])
def test_weighted_reads_are_bit_equal_at_different_batch_boundaries(dtype, method, size, monkeypatch):
    column = WeightsColumn(wc.load(DATA / "mix_pooled.npz"))
    with np.load(TABLES) as ref:
        table = ref["tab|pooled|obj"].astype(dtype)
    durations = [i * column.step_s for i in column.band_edges[1:]]
    groups = dict(groups=np.arange(column.n_walkers) % 7, n_groups=8)
    read = getattr(column, method)
    time = durations[-1] if method == "read" else durations
    size = column.n_walkers if size == "all" else size
    want = _capture(lambda: read(table, time, chunk_walkers=128, **groups), monkeypatch)
    got = _capture(lambda: read(table, time, chunk_walkers=size, **groups), monkeypatch)
    _assert_bit_equal(want, got)


def test_weight_components_accumulate_left_to_right():
    # Pairwise summation can preserve extra small terms in the contiguous case.
    terms = np.full((201, 2), np.finfo(np.float64).eps / 2)
    terms[0] = 1
    terms[1, 1] = 2
    want = np.array([1.0, 3.0])
    assert wr._sum_weight_components(terms.copy()).tobytes() == want.tobytes()
    for i, expected in enumerate(want):
        assert wr._sum_weight_components(terms[:, i:i + 1].copy()).tobytes() == expected.tobytes()


def test_empty_horizon_has_unit_second_moment_for_each_walker(monkeypatch):
    encoded = wc.load(DATA / "mix_po.npz")
    empty = wc.load(DATA / "mix_short_full.npz")
    streams = dict(encoded.streams)
    for level, seg, field in encoded.streams:
        if level == "object" and seg == 0:
            streams[level, seg, field] = empty.streams[level, 2, field]
    column = WeightsColumn(wc.Encoded(encoded.header, streams), n_held=2, walkers_shuffled=True)
    table = np.full(len(column.band_edges) - 1, 0.3)
    durations = np.array([100, 200]) * column.step_s
    groups = dict(groups=np.arange(column.n_walkers), n_groups=column.n_walkers)
    one = _capture(lambda: column.read_horizons(table, durations, chunk_walkers=1, **groups), monkeypatch)
    both = _capture(lambda: column.read_horizons(table, durations, chunk_walkers=2, **groups), monkeypatch)
    _assert_bit_equal(one, both)
    assert one["needs"][0].segments == (0,)
    for name in ("log_w", "bound", "qexp", "delta"):
        assert np.all(one[name][0] == 0.0)
    assert np.all(one["logv"][:, 0] == 0.0)
    assert np.any(one["logv"][:, 1] != 0.0)
    assert one["v_raw"][0] == 1.0
    assert np.all(one["v_raw_groups"][0] == 1.0)
