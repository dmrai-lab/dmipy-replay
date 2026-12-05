"""The finish on per-block statistics () against the reader, on the repository's small columns: every output
within the bound derived for it (:func:`~dmipy_replay.replay.weights.finish.reorder_bounds`,
:func:`~dmipy_replay.replay.weights.finish.second_moment_bounds`), never a tolerance picked here."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from dmipy_replay.replay.weights import column as wc
from dmipy_replay.replay.weights import finish as fin
from dmipy_replay.replay.weights import reader as wr
from dmipy_replay.replay.weights.read import WeightsColumn
from test_weights_read_basis import TABLES

DATA = Path(__file__).parent / "data" / "weights"
NAMES = ["one", "pw", "po", "pooled"]


def _column(name):
    return WeightsColumn(wc.load(DATA / f"mix_{name}.npz"))


def _targets(column, name):
    """Targets constant in time: per object distinct, uniform, and one with two objects alike and one sealed (0)."""
    with np.load(TABLES) as ref:
        per_object = ref[f"tab|{name}|obj"][0].astype(np.float64)
    nb = column.n_bands
    tied = per_object.copy()
    tied[1] = tied[0]
    tied[-1] = 0.0
    return [np.tile(per_object, (nb, 1)), np.full((nb, 1), float(per_object[2])), np.tile(tied, (nb, 1))]


def _durations(column):
    e = column.band_edges
    return [float(e[len(e) // 2] * column.step_s), float(e[-1] * column.step_s)]


def _chunks(column, level, durations):
    """``(first walker, decoded chunk, ends)`` of every walker chunk, as the reader's loop forms them."""
    needs = tuple(column._needs(level, x) for x in durations)
    whole = wc.check_header(column.encoded.header)
    edges = wc.walker_chunks(whole["n_walkers"], whole["chunk_walkers"])
    for c in range(len(edges) - 1):
        chunk = wc.chunk_column(whole, column.encoded.streams, level, needs[-1].segments, c, int(edges[c + 1] - edges[c]))
        yield int(edges[c]), chunk, [int(np.searchsorted(chunk.seg, nd.segments[-1], side="right")) for nd in needs]


def _within(got, want, bound):
    """``got`` equals ``want`` where either is not finite and differs by at most ``bound`` elsewhere."""
    fin_ = np.isfinite(want)
    assert np.array_equal(fin_, np.isfinite(got))
    assert np.array_equal(got[~fin_], want[~fin_])
    assert np.all(np.abs(got[fin_] - want[fin_]) <= bound[fin_])


def _reader(column, table, durations):
    """The reader's read, or its refusal."""
    n = column.n_walkers
    try:
        return column.read_horizons(table, durations, groups=np.arange(n), n_groups=n)
    except (wr.WeightsRefusal, wc.CodecRefusal) as e:
        return e


@pytest.mark.parametrize("name", NAMES)
def test_the_finish_is_the_readers_read_within_the_derived_bounds(name):
    column = _column(name)
    durations = _durations(column)
    targets = _targets(column, name)
    refs = [_reader(column, t, durations) for t in targets]
    keep = [i for i, r in enumerate(refs) if not isinstance(r, Exception)]
    assert keep, "every target refused by the reader: the fixture tests nothing"
    by_level = {}
    for i in keep:
        by_level.setdefault(refs[i].needs[-1].level, []).append(i)
    for level, idx in by_level.items():                            # the targets of one level are finished in one pass
        got = fin.read_horizons(column, [targets[i] for i in idx], durations, variance="reader")
        assert got.level == level
        tables = fin.build_tables(column.header, level, [targets[i] for i in idx], column._reach(durations[-1])[0])
        n = column.n_walkers
        lwb = np.zeros((len(idx), len(durations), n))
        vb = np.zeros((len(tables.vdesigns),) + lwb.shape)
        rel = np.zeros((len(durations), n))
        for first, chunk, ends in _chunks(column, level, durations):
            st = fin.reduce_rows(chunk, ends, column.n_objects)
            ab = fin.absolute_statistics(chunk, ends, column.n_objects)
            rows = np.stack([np.bincount(chunk.walker[:e], minlength=chunk.n_walkers) for e in ends])
            sl = slice(first, first + chunk.n_walkers)
            lwb[:, :, sl], rel[:, sl] = fin.reorder_bounds(st, ab, tables, rows)
            vb[:, :, :, sl] = fin.second_moment_bounds(st, ab, tables, rows)
        for j, i in enumerate(idx):
            ref = refs[i]
            _within(got.log_w[j], ref.log_w, lwb[j])
            for mine, theirs in ((got.bound[j], ref.bound), (got.qexp[j], ref.qexp), (got.delta[j], ref.delta)):
                _within(mine, theirs, rel * np.abs(np.where(np.isfinite(theirs), theirs, 0.0)))
            want = np.asarray(ref.v_raw_groups).reshape(len(durations), n)
            vbound = np.expm1(vb[:, j].max(0)) * np.where(np.isfinite(want), want, 0.0)
            _within(got.v_w[j], want, vbound)


@pytest.mark.parametrize("name", ["po", "pooled"])
def test_the_block_statistics_are_the_rows_sums(name):
    column = _column(name)
    durations = _durations(column)
    first, chunk, ends = next(_chunks(column, "object", durations))
    st = fin.reduce_rows(chunk, ends, column.n_objects)
    assert np.all(np.diff(st.walker.astype(np.int64) * column.n_objects + st.obj) > 0)
    for h, end in enumerate(ends):
        for b in range(0, len(st.walker), 7):
            rows = np.flatnonzero((chunk.walker[:end] == st.walker[b]) & (chunk.obj[:end] == st.obj[b]))
            assert st.n_rows[h, b] == len(rows)
            assert st.ng[h, b] == chunk.ng[rows].sum()
            want = np.zeros(chunk.U.shape[1])
            for r in rows:                                                    # in row order, as the reduction adds
                want = want + chunk.U[r]
            assert np.array_equal(st.U[h, b], want)
    # a row without a trial is kept apart for the variance factor
    U = chunk.U.copy()
    U[::5, 0] = 0.0
    cut = fin.reduce_rows(replace(chunk, U=U), ends, column.n_objects)
    nu, UV = cut.used()
    live = U[:ends[-1], 0] > 0
    key = chunk.walker[:ends[-1]].astype(np.int64) * column.n_objects + chunk.obj[:ends[-1]]
    blocks = st.walker.astype(np.int64) * column.n_objects + st.obj
    assert np.array_equal(nu[-1], np.bincount(np.searchsorted(blocks, key[live]), minlength=len(blocks)))
    assert np.array_equal(cut.n_rows[-1], st.n_rows[-1]) and UV is not cut.U


def test_a_target_that_changes_in_time_is_refused_by_name():
    column = _column("pooled")
    with np.load(TABLES) as ref:
        table = ref["tab|pooled|sched"].astype(np.float64)
    assert np.any(table != table[0])
    with pytest.raises(fin.FinishRefusal, match="^finish_target_changes_in_block"):
        fin.read_horizons(column, [table], _durations(column))
    # within the bands of a shorter read the same table may be constant: only the bands read are held
    bands = column._reach(_durations(column)[0])[0]
    if np.all(table[list(bands)] == table[0]):
        fin.read_horizons(column, [table], _durations(column)[:1], variance=False)


def test_targets_of_different_levels_are_not_finished_together():
    column = _column("pw")
    uniform, per_object, _ = _targets(column, "pw")
    with pytest.raises(fin.FinishRefusal, match="^finish_targets_at_different_levels"):
        fin.read_horizons(column, [uniform, per_object], _durations(column))


def test_a_path_impossible_under_every_design_is_the_readers_refusal():
    column = _column("po")
    durations = _durations(column)
    target = _targets(column, "po")[0]
    first, chunk, ends = next(_chunks(column, "object", durations))
    h = dict(column.header)
    d = dict(h["reference"]["designs"][0])
    rungs = np.asarray(d["rungs"], np.float64).copy()
    crossed = int(chunk.obj[np.argmax(chunk.ng > 0)])
    rungs[:, crossed] = 0.0                                      # every rung sealed at an object a walker crossed
    h["reference"] = dict(h["reference"], designs=[dict(d, rungs=rungs)])
    with pytest.raises(wr.WeightsRefusal, match="^weights_reference_path_impossible"):
        wr.ReferenceTerms(h).log_weight_horizons(chunk, wc.table_at(chunk, target), ends)
    tables = fin.build_tables(h, "object", [target], column._reach(durations[-1])[0])
    out = fin.finish_log_weights(fin.reduce_rows(chunk, ends, column.n_objects), tables)
    assert out[4].any()
    with pytest.raises(wr.WeightsRefusal, match="^weights_reference_path_impossible"):
        fin.check_possible(out[4])


@pytest.mark.parametrize("name", ["po", "pooled"])
def test_the_jitted_finish_is_the_numpy_finish(name):
    pytest.importorskip("jax")
    column = _column(name)
    durations = _durations(column)
    targets = _targets(column, name)[:1] + _targets(column, name)[2:]
    tables = fin.build_tables(column.header, "object", targets, column._reach(durations[-1])[0])
    first, chunk, ends = next(_chunks(column, "object", durations))
    st = fin.reduce_rows(chunk, ends, column.n_objects)
    ab = fin.absolute_statistics(chunk, ends, column.n_objects)
    rows = np.stack([np.bincount(chunk.walker[:e], minlength=chunk.n_walkers) for e in ends])
    lwb, rel = fin.reorder_bounds(st, ab, tables, rows)
    want = fin.finish_log_weights(st, tables)
    f = fin.jax_finish(tables, st.n_walkers)
    capacity = 64 * (len(st.walker) // 64 + 1)
    for h in range(len(ends)):
        got = f(*fin.pad_statistics(st, tables, h, capacity))
        _within(got[0], want[0][:, h], lwb[:, h])
        for j in (1, 2, 3):
            _within(got[j], want[j][:, h], rel[h] * np.abs(np.where(np.isfinite(want[j][:, h]), want[j][:, h], 0.0)))
        assert np.array_equal(got[4], want[4][h])
