"""Compare cached and uncached weights in one process and validate persistent tables across processes."""
import copy
from dataclasses import field, fields, make_dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay.hub import sha256_of
from dmipy_replay.replay.weights import column as wc
from dmipy_replay.replay.weights import finish as fin
from dmipy_replay.replay.weights import pack as wpack
from dmipy_replay.replay.weights import reader as wr
from dmipy_replay.replay.weights.read import WeightsColumn
from dmipy_replay.spec.tissue import Tissue
from test_weights_read_basis import TABLES

DATA = Path(__file__).parent / "data" / "weights"
PACK = DATA / "permeable_weights.rpk"
D = 2e-9
LENGTH = 1e-6
KREF = 0.025
KAPPA_REF = KREF * D / LENGTH


def _bits(x):
    x = np.asarray(x)
    return (x.shape, x.dtype.str, x.tobytes())


def _column(name):
    return WeightsColumn(wc.load(DATA / f"mix_{name}.npz"))


def _object_target(column, name):
    """A per-object target constant in time (the finish's block form), as test_weights_finish.py builds it."""
    with np.load(TABLES) as ref:
        per_object = ref[f"tab|{name}|obj"][0].astype(np.float64)
    return np.tile(per_object, (column.n_bands, 1))


def _durations(column):
    return [float(e * column.step_s) for e in column.band_edges[1:]]


def _stats_and_tables(column, target):
    """One chunk's reduced statistics and the finish's tables for ``target``, as ``fin.read_horizons`` builds them."""
    d = np.asarray(_durations(column), np.float64)
    bands, segs = column._reach(d[-1])
    level = fin._target_level(column, [target], segs, None)
    needs = tuple(column._needs(level, x) for x in d)
    tables = fin.build_tables(column._read_reference(None), level, [target], bands)
    whole = wc.check_header(column.encoded.header)
    edges = wc.walker_chunks(whole["n_walkers"], whole["chunk_walkers"])
    chunk = wc.chunk_column(whole, column.encoded.streams, level, needs[-1].segments, 0, int(edges[1] - edges[0]))
    ends = [int(np.searchsorted(chunk.seg, nd.segments[-1], side="right")) for nd in needs]
    return fin.reduce_rows(chunk, ends, whole["n_objects"]), tables


class _Stats:
    """A statistics object with one horizon's ``ng`` replaceable (the finish's cache key reads exactly these)."""

    def __init__(self, st, ng=None):
        self.n_walkers, self.walker, self.obj = st.n_walkers, st.walker, st.obj
        self.ng = st.ng if ng is None else ng
        self.n_rows, self.U = st.n_rows, st.U


# ---------------------------------------------------------------------------------------------------------------------
# (a) on, off (cache=False) and warm: bit for bit
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["one", "pooled"])
def test_finish_target_free_cache_on_off_warm_is_bit_for_bit(name, monkeypatch):
    column = _column(name)
    target = _object_target(column, name)
    durations = _durations(column)
    calls = []
    real = fin._finish_target_free

    def count(*args, **kw):
        calls.append(1)
        return real(*args, **kw)

    monkeypatch.setattr(fin, "_finish_target_free", count)
    off = fin.read_horizons(column, [target], durations, variance=False, bounds=True, cache=False)
    n_off = len(calls)
    assert n_off > 0
    cache = {}
    cold = fin.read_horizons(column, [target], durations, variance=False, bounds=True, cache=cache)
    n_cold = len(calls) - n_off
    assert 0 < n_cold <= n_off and len(cache) > 0
    warm = fin.read_horizons(column, [target], durations, variance=False, bounds=True, cache=cache)
    assert len(calls) - n_off - n_cold == 0, "a warm read recomputed the target-free part"
    for field in ("log_w", "bound", "qexp", "delta"):
        assert _bits(getattr(off, field)) == _bits(getattr(cold, field)) == _bits(getattr(warm, field)), field


def test_rung_basis_cache_on_off_warm_is_bit_for_bit(monkeypatch):
    column = _column("one")
    with np.load(TABLES) as ref:
        table = ref["tab|one|seg"].astype(np.float64)
    durations = _durations(column)
    built = []
    real_basis = wr._ReadRungBasis

    def count(*a, **k):
        built.append(1)
        return real_basis(*a, **k)

    monkeypatch.setattr(wr, "_ReadRungBasis", count)
    monkeypatch.setattr(wr, "_BASIS_CACHE", {})
    cold = column.read_horizons(table, durations)
    n_cold = len(built)
    assert n_cold == 1
    warm = column.read_horizons(table, durations)
    assert len(built) == n_cold, "a warm read rebuilt the rung basis"
    orig = wr.ReferenceTerms._prepare_basis
    monkeypatch.setattr(wr.ReferenceTerms, "_prepare_basis",
                        lambda self, layout, targets, cache=None: orig(self, layout, targets, cache=False))
    off = column.read_horizons(table, durations)
    assert len(built) == n_cold + 1, "cache=False still hit the cache"
    assert _bits(cold.log_w) == _bits(warm.log_w) == _bits(off.log_w)


def test_a_full_weighted_read_repeated_is_bit_for_bit():
    """The small shipped pack read twice in one process: ``log_w``, the walker phases and the signal bit for bit."""
    pack = dr.read_rpk(str(PACK), allow_uncertified=True)
    seq = dr.pgse([[1, 0, 0], [0, 0, 1]], 0.006, 0.02, bvalues=[1e9, 3e9])
    kw = dict(tissue=Tissue(kappa_target=KAPPA_REF), v_budget=8.0, weights_tol=0.25)
    first = pack.replay_weighted(seq, **kw)
    second = pack.replay_weighted(seq, **kw)
    assert _bits(first.signal) == _bits(second.signal)
    assert _bits(first.weights.log_w) == _bits(second.weights.log_w)
    _, _, phi1 = pack.walker_phases(seq)
    _, _, phi2 = pack.walker_phases(seq)
    assert _bits(phi1) == _bits(phi2)


# ---------------------------------------------------------------------------------------------------------------------
# (b) a changed input is a different key: the cache is not hit, and the result equals the uncached result
# ---------------------------------------------------------------------------------------------------------------------

def test_a_changed_statistic_misses_the_finish_cache():
    column = _column("one")
    target = _object_target(column, "one")
    st, tables = _stats_and_tables(column, target)
    arrays = fin._table_arrays(tables)
    tdig = fin._tables_digest(tables)
    key0 = fin._horizon_key(tdig, st, 0)
    cache = {}
    fin.finish_log_weights(st, tables, arrays, bounds=True, cache=cache)
    keys_before = set(cache)
    assert keys_before
    ng = st.ng.copy()
    ng[0][0] += 1.0                                          # ONE statistic value changes
    st2 = _Stats(st, ng)
    key1 = fin._horizon_key(tdig, st2, 0)
    assert key0 != key1, "one changed statistic did not change the cache key"
    assert key1 not in keys_before, "the changed statistic's key is already cached"
    changed = fin.finish_log_weights(st2, tables, arrays, bounds=True, cache=cache)
    assert key1 in cache, "the changed statistic was served from the cache"
    uncached = fin.finish_log_weights(st2, tables, arrays, bounds=True, cache=False)
    for got, want in zip(changed, uncached):
        assert _bits(got) == _bits(want)


def test_a_changed_rung_table_value_misses_the_basis_cache():
    column = _column("one")
    target = _object_target(column, "one")
    d = np.asarray(_durations(column), np.float64)
    layout, targets = column._resolved_layout(target, column._reach(d[-1])[1], None)
    terms = wr.ReferenceTerms(column.header)
    cache = {}
    terms._prepare_basis(layout, targets, cache=cache)
    terms._prepare_basis(layout, targets, cache=cache)
    assert len(cache) == 1
    terms.tables[0].vals[0] += 1e-9                          # ONE rung-table value changes
    terms._prepare_basis(layout, targets, cache=cache)
    assert len(cache) == 2, "the changed rung table hit the cache"
    cached = terms._basis
    terms._basis = None
    terms._prepare_basis(layout, targets, cache=False)      # uncached, same changed tables
    uncached = terms._basis
    for name, x in vars(cached).items():
        y = vars(uncached)[name]
        if isinstance(x, np.ndarray):
            assert _bits(x) == _bits(y), name
        else:
            assert x == y, name


# ---------------------------------------------------------------------------------------------------------------------
# (c) the bound: past it the oldest entry is dropped and a re-read recomputes correctly
# ---------------------------------------------------------------------------------------------------------------------

def test_the_target_free_cache_bound_drops_the_oldest():
    column = _column("one")
    target = _object_target(column, "one")
    st, tables = _stats_and_tables(column, target)
    arrays = fin._table_arrays(tables)
    cache = {}
    first_key = None
    stats = []
    for i in range(fin._TARGET_FREE_CACHE_MAX + 8):
        ng = st.ng.copy()
        ng[0][0] += 1.0 + i                                  # every call a distinct key
        s = _Stats(st, ng)
        stats.append(s)
        key = fin._horizon_key(fin._tables_digest(tables), s, 0)
        if i == 0:
            first_key = key
        fin.finish_log_weights(s, tables, arrays, bounds=True, cache=cache)
    assert len(cache) == fin._TARGET_FREE_CACHE_MAX, "the cache grew past its bound"
    assert first_key not in cache, "the oldest entry was not dropped"
    again = fin.finish_log_weights(stats[0], tables, arrays, bounds=True, cache=cache)
    assert first_key in cache, "the evicted entry did not come back on its re-read"
    assert len(cache) == fin._TARGET_FREE_CACHE_MAX
    uncached = fin.finish_log_weights(stats[0], tables, arrays, bounds=True, cache=False)
    for got, want in zip(again, uncached):
        assert _bits(got) == _bits(want)


@pytest.fixture
def finish_calls(monkeypatch):
    calls = []
    real = fin._finish_target_free

    def count(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(fin, "_finish_target_free", count)
    return calls


def _read_pack_for_store():
    column = dr.read_rpk(str(PACK), allow_uncertified=True).weights
    target = np.full((column.n_bands, column.n_objects), 1.15 * KREF)
    return column, target, _durations(column)[column.bands_per_segment - 1::column.bands_per_segment]


def _read_mix_for_store():
    column = _column("one")
    target = _object_target(column, "one")
    return column, target, _durations(column)[column.bands_per_segment - 1::column.bands_per_segment]


_STORE_CHILD = """
import sys
import numpy as np
from test_weights_caches import PACK, fin, sha256_of, _read_pack_for_store
column, target, durations = _read_pack_for_store()
original = fin._finish_target_free
calls = []
def count(*args, **kwargs):
    calls.append(1)
    return original(*args, **kwargs)
fin._finish_target_free = count
if sys.argv[3] != "-":
    from pathlib import Path
    import time
    ready = Path(sys.argv[3])
    replace = fin.os.replace
    def await_other_writer(src, dest):
        ready.touch()
        start = ready.with_name("start")
        while not start.exists():
            time.sleep(0.01)
        replace(src, dest)
    fin.os.replace = await_other_writer
got = fin.read_horizons(column, [target], durations, variance=False, bounds=False, cache=False,
                        store=sys.argv[1], shard_sha256=sha256_of(PACK))
np.save(sys.argv[2], got.log_w)
print(len(calls))
"""


def _child_args(store, dest, ready="-"):
    return [sys.executable, "-c", _STORE_CHILD, str(store), str(dest), str(ready)]


def _child_env():
    paths = (str(Path(__file__).parent.resolve()), str(Path(fin.__file__).resolve().parents[3]))
    return dict(os.environ, PYTHONPATH=os.pathsep.join((*paths, os.environ.get("PYTHONPATH", ""))))


def test_disk_store_fresh_process_and_bypass(tmp_path, finish_calls):
    column, target, durations = _read_pack_for_store()
    opts = dict(variance=False, bounds=False, cache=False)
    off = fin.read_horizons(column, [target], durations, store=None, **opts)
    assert not list(tmp_path.iterdir())
    for bad in (None, "z" * 64, "f" * 63):
        with pytest.raises(ValueError, match="weights_store_needs_shard_sha256"):
            fin.read_horizons(column, [target], durations, store=tmp_path, shard_sha256=bad, **opts)
    finish_calls.clear()
    cold = fin.read_horizons(column, [target], durations, store=tmp_path, shard_sha256=sha256_of(PACK), **opts)
    assert len(durations) > 1
    assert len(list(tmp_path.glob("*.npz"))) == cold.info["store_misses"] == len(durations)
    assert finish_calls
    dest = tmp_path / "warm.npy"
    child = subprocess.run(_child_args(tmp_path, dest), env=_child_env(), capture_output=True, text=True,
                           check=True, timeout=30)
    assert child.stdout.strip() == "0"
    assert _bits(np.load(dest)) == _bits(cold.log_w) == _bits(off.log_w)
    assert _bits(off.log_w[:, 0]) != _bits(off.log_w[:, 1])


@pytest.mark.parametrize("fault", ["shard_sha256", "L", "truncated", "code_sha256"])
def test_disk_store_rejects_bad_record_or_payload(tmp_path, caplog, finish_calls, fault):
    column, target, _ = _read_mix_for_store()
    stats, tables = _stats_and_tables(column, target)
    stats = fin.BlockStatistics(stats.n_walkers, stats.walker, stats.obj, stats.ng[-1:], stats.n_rows[-1:], stats.U[-1:])
    opts = dict(bounds=False, cache=False)
    store = dict(store=tmp_path, shard_sha256="a" * 64)
    off = fin.finish_log_weights(stats, tables, **opts)
    fin.finish_log_weights(stats, tables, **opts, **store)
    (path,) = tmp_path.glob("*.npz")
    with np.load(path) as archive:
        arrays = dict(archive)
    if fault == "truncated":
        path.write_bytes(path.read_bytes()[:path.stat().st_size // 2])
    else:
        record = json.loads(arrays["record"].item())
        if fault == "L":
            arrays["L"][0] = np.nextafter(arrays["L"][0], np.inf)
            assert fin._array_digest(arrays["L"]) != record["array_sha256"]["L"]
        else:
            record["inputs"][fault] = "b" * 64
            arrays["record"] = np.array(fin._json_bytes(record))
        np.savez(path, **arrays)
    finish_calls.clear()
    recovered = fin.finish_log_weights(stats, tables, **opts, **store)
    assert len(finish_calls) == 1
    assert "weights_cache_stale" in caplog.text and path.name in caplog.text
    if fault != "truncated":
        assert f": {fault}" in caplog.text
    assert [_bits(x) for x in recovered] == [_bits(x) for x in off]
    with np.load(path) as archive:
        record = json.loads(archive["record"].item())
        for name, digest in record["array_sha256"].items():
            assert fin._array_digest(archive[name]) == digest
    fin.finish_log_weights(stats, tables, **opts, **store)
    assert len(finish_calls) == 1


def test_disk_store_table_inputs_and_chunk_edges(tmp_path, finish_calls):
    column, target, durations = _read_mix_for_store()
    opts = dict(bounds=False, variance=False, cache=False, store=tmp_path, shard_sha256=sha256_of(DATA / "mix_one.npz"))
    original = fin.read_horizons(column, [target], durations[:1], **opts)
    n_calls = len(finish_calls)
    assert original.info["store_misses"] == 1 and n_calls > 1
    other_target = fin.read_horizons(column, [target * 1.01], durations[:1], **opts)
    assert other_target.info["store_hits"] == 1 and len(finish_calls) == n_calls
    assert _bits(original.log_w) != _bits(other_target.log_w)
    longer = fin.read_horizons(column, [target], durations, **opts)
    assert longer.info["store_hits"] == longer.info["store_misses"] == 1
    assert len(finish_calls) == 2 * n_calls
    assert _bits(longer.log_w[:, :1]) == _bits(original.log_w)
    changed_shard = fin.read_horizons(column, [target], durations[:1], **dict(opts, shard_sha256="f" * 64))
    assert changed_shard.info["store_misses"] == 1

    # A direct read holds the very same statistics, isolating the table inputs from the statistics guard.
    st, _ = _stats_and_tables(column, target)
    st = fin.BlockStatistics(st.n_walkers, st.walker, st.obj, st.ng[-1:], st.n_rows[-1:], st.U[-1:])
    level = original.level
    bands = tuple(range(column.n_bands))
    direct = {k: v for k, v in opts.items() if k != "variance"}

    def read(header):
        tables = fin.build_tables(header, level, [target], bands, cache=False)
        return fin.finish_log_weights(st, tables, **direct)

    read(column.header)
    count = len(finish_calls)
    for change in ("u_max", "steps", "rungs"):
        header = copy.deepcopy(column.header)
        if change == "u_max":
            header["u_max"] *= 1.01
        elif change == "steps":
            header["levels"][level]["steps"][0] *= 1.01
        else:
            header["reference"]["designs"][0]["rungs"][0][0] *= 1.01
        count += 1
        read(header)
        assert len(finish_calls) == count, change

    # Extend the same saved statistics by one empty walker, changing the single chunk's right edge.
    tables = fin.build_tables(column.header, level, [target], bands)
    larger = fin.BlockStatistics(st.n_walkers + 1, st.walker, st.obj, st.ng, st.n_rows, st.U)
    before = set(tmp_path.glob("*.npz"))
    fin.finish_log_weights(larger, tables, **direct)
    assert len(set(tmp_path.glob("*.npz")) - before) == 1


@pytest.mark.parametrize("name", ["ng", "n_rows"])
def test_disk_store_checks_chunk_statistics(tmp_path, monkeypatch, caplog, finish_calls, name):
    column, target, durations = _read_mix_for_store()
    opts = dict(bounds=False, variance=False, cache=False)
    store = dict(store=tmp_path, shard_sha256=sha256_of(DATA / "mix_one.npz"))
    fin.read_horizons(column, [target], durations, **opts, **store)
    real = fin.reduce_rows

    def change(*args):
        stats = real(*args)
        line = getattr(stats, name)[-1]
        line[np.flatnonzero(stats.n_rows[-1] > 0)[0]] += 1
        return stats

    monkeypatch.setattr(fin, "reduce_rows", change)
    off = fin.read_horizons(column, [target], durations, **opts)
    finish_calls.clear()
    changed = fin.read_horizons(column, [target], durations, **opts, **store)
    assert changed.info["store_hits"] == changed.info["store_misses"] == 1
    assert "statistics_sha256" in caplog.text and len(finish_calls) == 4
    assert _bits(changed.log_w) == _bits(off.log_w)


def _table_bits(tables):
    return [_bits(value) for group in (tables, *tables.densities, *tables.vdesigns)
            for value in vars(group).values() if isinstance(value, np.ndarray)]


def test_build_tables_keys_validation_immutability_and_fifo(monkeypatch):
    monkeypatch.setattr(fin, "_FINISH_TABLES_CACHE", {})
    column, target, durations = _read_mix_for_store()
    bands, segments = column._reach(durations[-1])
    level = fin._target_level(column, [target], segments, None)
    header = column.header
    off = fin.build_tables(header, level, [target], bands, cache=False)
    cold = fin.build_tables(header, level, [target], bands)
    other_shard = copy.deepcopy(header)
    other_shard["stochastic_rounding"]["seed"] += 1
    other_shard["levels"][level]["rho"][0] += 0.001
    shared = fin.build_tables(other_shard, level, [target], bands)
    assert shared is not cold and shared._table_inputs != cold._table_inputs
    assert shared.cN is cold.cN and shared.densities is cold.densities
    assert _table_bits(fin.build_tables(other_shard, level, [target], bands, cache=False)) == _table_bits(shared)
    assert fin.build_tables(header, level, [target], bands, cache=False) is not cold
    assert _table_bits(off) == _table_bits(cold)
    for group in (cold, *cold.densities, *cold.vdesigns):
        for value in vars(group).values():
            if isinstance(value, np.ndarray):
                with pytest.raises(ValueError, match="read-only"):
                    value.flat[0] = value.flat[0]
    opts = dict(variance=False, bounds=False)
    uncached = fin.read_horizons(column, [target], durations, cache=False, **opts)
    assert _bits(fin.read_horizons(column, [target], durations, **opts).log_w) == _bits(uncached.log_w)

    for key in ("u_max", "steps"):
        changed = copy.deepcopy(header)
        if key == "u_max":
            changed[key] *= 1.01
        else:
            changed["levels"][level]["steps"][0] *= 1.01
        assert fin.build_tables(changed, level, [target], bands) is not cold
    invalid = copy.deepcopy(header)
    invalid["stochastic_rounding"]["seed"] = -1
    with pytest.raises(wc.CodecRefusal, match="stochastic_rounding.seed"):
        fin.build_tables(invalid, level, [target], bands)

    for i in range(1, 14):
        changed = [target * (1 + i / 100)]
        got = fin.build_tables(header, level, changed, bands)
        assert got is not cold and _table_bits(got) != _table_bits(cold)
        assert _table_bits(got) == _table_bits(fin.build_tables(header, level, changed, bands, cache=False))
    assert len(fin._FINISH_TABLES_CACHE) == 16
    assert fin.build_tables(header, level, [target], bands) is not cold


@pytest.fixture
def table_builds(monkeypatch):
    builds = []
    real = fin._build_tables

    def count(*args):
        builds.append(1)
        return real(*args)

    monkeypatch.setattr(fin, "_FINISH_TABLES_CACHE", {})
    monkeypatch.setattr(fin, "_build_tables", count)
    return builds


def _finished_bits(read):
    return [_bits(getattr(read, name)) for name in ("log_w", "bound", "qexp", "delta", "v_w")]


@pytest.mark.parametrize("name", ["one", "pooled"])
def test_finish_tables_store_off_cold_and_warm(name, tmp_path, monkeypatch, table_builds):
    column = _column(name)
    # Every band end within a segment finishes the same rows. Keep both distinct horizons.
    durations = _durations(column)[column.bands_per_segment - 1::column.bands_per_segment]
    args = (column, [_object_target(column, name)], durations)
    monkeypatch.setattr(fin, "_TARGET_FREE_CACHE", {})
    off = fin.read_horizons(*args, cache=False)
    assert off.info["tables_key"] is None and off.info["tables_source"] == "built"
    assert not list(tmp_path.iterdir())
    cold = fin.read_horizons(*args, tables_store=tmp_path)
    assert cold.info["tables_source"] == "built"
    assert len(table_builds) == 2
    (entry,) = tmp_path.iterdir()
    assert cold.info["tables_key"] == entry.name

    fin._FINISH_TABLES_CACHE.clear()
    fin._TARGET_FREE_CACHE.clear()
    table_builds.clear()
    warm = fin.read_horizons(*args, tables_store=tmp_path)
    assert warm.info["tables_source"] == "disk"
    assert warm.info["tables_key"] == entry.name
    assert not table_builds
    assert _finished_bits(off) == _finished_bits(cold) == _finished_bits(warm)

    # A full-key RAM hit takes precedence even if the disk entry is now malformed.
    (entry / "inputs.json").write_text("{}")
    memory = fin.read_horizons(*args, tables_store=tmp_path)
    assert memory.info["tables_source"] == "memory"
    assert memory.info["tables_key"] == entry.name
    assert not table_builds
    assert _finished_bits(memory) == _finished_bits(off)


def _table_args(column, target, durations):
    bands, segments = column._reach(durations[-1])
    return column.header, fin._target_level(column, [target], segments, None), [target], bands


_TABLES_DISPATCH_CHILD = """
import json
import sys
from test_weights_caches import fin, _read_mix_for_store

column, target, durations = _read_mix_for_store()
read = fin.read_horizons(column, [target], durations[:1], cache=False, bounds=False, variance=False,
                        tables_store=sys.argv[1])
print(json.dumps([read.info["tables_source"], read.info["tables_key"]]))
"""


@pytest.mark.parametrize("writer_pinned", [True, False], ids=["pinned-to-default", "default-to-pinned"])
def test_finish_tables_store_misses_across_numpy_dispatch(tmp_path, writer_pinned):
    def read_tables(pinned):
        # NumPy applies this setting at import, so both calls need fresh interpreters.
        env = _child_env()
        if pinned:
            env["NPY_DISABLE_CPU_FEATURES"] = "X86_V4 AVX512_ICL AVX512_SPR AVX512_SKX AVX512F"
        else:
            env.pop("NPY_DISABLE_CPU_FEATURES", None)
        child = subprocess.run([sys.executable, "-c", _TABLES_DISPATCH_CHILD, str(tmp_path)],
                               env=env, capture_output=True, text=True, timeout=30)
        assert child.returncode == 0, child.stderr
        return json.loads(child.stdout)

    writer_source, writer_key = read_tables(writer_pinned)
    assert writer_source == "built"
    assert (tmp_path / writer_key / "inputs.json").is_file()

    reader_source, reader_key = read_tables(not writer_pinned)
    assert reader_source == "built"
    assert reader_key != writer_key


def test_finish_tables_store_key_sharing_and_caller_inputs(tmp_path, monkeypatch, table_builds):
    column, target, durations = _read_mix_for_store()
    header, level, targets, bands = _table_args(column, target, durations)
    directory = tmp_path / "tables"
    opts = dict(tables_store=directory)
    original = fin.build_tables(header, level, targets, bands, **opts)
    (entry,) = directory.iterdir()
    assert len(table_builds) == 1
    key_json = (entry / "inputs.json").read_bytes()
    assert entry.name == hashlib.sha256(key_json).hexdigest()
    sources = sorted(Path(fin.__file__).parent.glob("*.py"))
    assert json.loads(key_json)["code_weights"] == hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()

    # Leave RAM populated for the misses to verify it also respects dependency changes.
    different = fin.build_tables(header, level, [target * 1.01], bands, **opts)
    assert _table_bits(different) != _table_bits(original)
    assert len(table_builds) == 2 and len(list(directory.iterdir())) == 2
    with monkeypatch.context() as patch:
        patch.setattr(fin, "_weights_source_digest", lambda: "0" * 64)
        fin.build_tables(header, level, targets, bands, **opts)
    assert len(table_builds) == 3 and len(list(directory.iterdir())) == 3
    with monkeypatch.context() as patch:
        numerics = dict(fin._tables_numerics(), OPENBLAS_CORETYPE="other-dispatch")
        patch.setattr(fin, "_tables_numerics", lambda: numerics)
        fin.build_tables(header, level, targets, bands, **opts)
    assert len(table_builds) == 4 and len(list(directory.iterdir())) == 4

    other = copy.deepcopy(header)
    other["stochastic_rounding"]["seed"] += 1
    for data in other["levels"].values():
        data["rho"][0] += 0.001
    shared = fin.build_tables(other, level, targets, bands, **opts)
    assert isinstance(shared.cN, np.memmap) and Path(shared.cN.filename).parent == entry
    assert _table_bits(shared) == _table_bits(original)
    assert shared._table_inputs == fin._table_inputs(other, level, bands)
    assert shared._table_inputs != original._table_inputs

    # Override only the reference seed here, so both calls decode the same shard and statistics.
    reference = dict(header, stochastic_rounding=other["stochastic_rounding"])
    opts.update(cache=False, store=tmp_path / "horizons", shard_sha256="a" * 64)
    before = fin.read_horizons(column, targets, durations, **opts)
    after = fin.read_horizons(column, targets, durations, reference=reference, **opts)
    assert before.info["tables_key"] == after.info["tables_key"] == entry.name
    assert before.info["tables_source"] == after.info["tables_source"] == "disk"
    assert before.info["store_misses"] == after.info["store_misses"] == len(durations)
    assert fin.read_horizons(column, targets, durations, reference=reference, **opts).info["store_hits"] == len(durations)
    assert len(table_builds) == 4 and len(list(directory.iterdir())) == 4
    assert _finished_bits(before) == _finished_bits(after)


@pytest.mark.parametrize("fault", ["inputs", "absent", "unreadable", "shape"])
def test_finish_tables_store_refuses_malformed_entry(fault, tmp_path, table_builds):
    args = _table_args(*_read_mix_for_store())
    opts = dict(tables_store=tmp_path, cache=False)
    fin.build_tables(*args, **opts)
    (entry,) = tmp_path.iterdir()
    file = entry / "cN.npy"
    refusal = "finish_tables_store_malformed"
    if fault == "inputs":
        file = entry / "inputs.json"
        file.write_text("{}")
        refusal = "finish_tables_store_mismatch"
    elif fault == "absent":
        file.unlink()
    elif fault == "unreadable":
        file.write_bytes(b"broken")
    else:
        np.save(file, np.load(file).reshape(-1), allow_pickle=False)
    malformed = file.read_bytes() if file.exists() else None
    with pytest.raises(ValueError, match=f"{refusal}: {entry}"):
        fin.build_tables(*args, **opts)
    assert len(table_builds) == 1
    assert (file.read_bytes() if file.exists() else None) == malformed


def test_finish_tables_store_loads_by_keyword_into_read_only_mmaps(tmp_path, monkeypatch, table_builds):
    args = _table_args(*_read_mix_for_store())
    opts = dict(tables_store=tmp_path, cache=False)
    original = fin.build_tables(*args, **opts)
    for name in ("FinishTables", "_Density", "_VDesign"):
        cls = getattr(fin, name)
        declarations = [(f.name, f.type, field(default=f.default)) for f in reversed(fields(cls))]
        monkeypatch.setattr(fin, name, make_dataclass(name, declarations, kw_only=True))
    loaded = fin.build_tables(*args, **opts)
    assert len(table_builds) == 1
    for expect, got in zip((original, *original.densities, *original.vdesigns),
                           (loaded, *loaded.densities, *loaded.vdesigns), strict=True):
        assert vars(expect).keys() == vars(got).keys()
        for name, value in vars(expect).items():
            if name in ("densities", "vdesigns"):
                assert len(getattr(got, name)) == len(value)
                continue
            actual = getattr(got, name)
            if isinstance(value, np.ndarray):
                assert isinstance(actual, np.memmap)
                assert actual.flags.writeable is False
            if name == "_table_inputs":
                actual, value = fin._json_bytes(actual), fin._json_bytes(value)
            assert _bits(actual) == _bits(value), name


def test_finish_tables_store_publication_collision_loads_winner(tmp_path, monkeypatch, table_builds):
    column, target, durations = _read_mix_for_store()
    args = _table_args(column, target, durations)
    winner = fin.build_tables(*args, tables_store=tmp_path / "winner", cache=False)
    (winner_entry,) = (tmp_path / "winner").iterdir()
    store = tmp_path / "store"
    rename = os.rename
    attempts = []

    def collide(src, dest):
        attempts.append((src, dest))
        assert src.parent == dest.parent and src.name.startswith(f"{dest.name}.tmp-")
        assert src.is_dir() and not dest.exists()
        rename(winner_entry, dest)
        raise FileExistsError(dest)

    monkeypatch.setattr(os, "rename", collide)
    read = fin.read_horizons(column, [target], durations, tables_store=store)
    ((staging, entry),) = attempts
    assert read.info["tables_source"] == "disk" and read.info["tables_key"] == entry.name
    assert not staging.exists() and list(store.iterdir()) == [entry]
    loaded = fin.build_tables(*args, tables_store=store)
    assert isinstance(loaded.cN, np.memmap) and Path(loaded.cN.filename).parent == entry
    assert _table_bits(loaded) == _table_bits(winner)
    assert len(table_builds) == 2


def test_trial_counts_include_a_partly_reached_segment():
    tensors = {
        "wcol_walker_s000_trials": np.array([1, 2, 0, 4], np.uint32),
        "wcol_walker_s001_trials": np.array([5, 0, 7, 8], np.uint32),
        "wcol_walker_s002_trials": np.array([9, 10, 11, 12], np.uint32),
    }
    edges = [0, 10, 20, 30, 40, 50, 60]
    want = np.array([[1, 2, 0, 4], [6, 2, 7, 12], [15, 12, 18, 24]], np.int64)
    assert _bits(wpack.trial_counts(tensors, edges, 2, [20, 30, 60], 4)) == _bits(want)
    with pytest.raises(ValueError, match=r"25 is not a band edge.*\[0, 10, 20, 30, 40, 50, 60\]"):
        wpack.trial_counts(tensors, edges, 2, [25], 4)
    del tensors["wcol_walker_s001_trials"]
    with pytest.raises(ValueError, match="weights_trials_absent: wcol_walker_s001_trials"):
        wpack.trial_counts(tensors, edges, 2, [30], 4)
    tensors["wcol_walker_s001_trials"] = np.zeros(5, np.uint32)
    with pytest.raises(ValueError, match="weights_trials_shape: wcol_walker_s001_trials"):
        wpack.trial_counts(tensors, edges, 2, [30], 4)


def test_two_processes_can_write_the_same_store(tmp_path):
    import time

    store = tmp_path / "store"
    processes = []
    try:
        for i in range(2):
            processes.append(subprocess.Popen(_child_args(store, tmp_path / f"{i}.npy", tmp_path / f"ready{i}"),
                                              env=_child_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
        deadline = time.monotonic() + 30
        while not all((tmp_path / f"ready{i}").exists() for i in range(2)):
            assert time.monotonic() < deadline and all(p.poll() is None for p in processes)
            time.sleep(0.01)
        (tmp_path / "start").touch()
        for p in processes:
            stdout, stderr = p.communicate(timeout=30)
            assert p.returncode == 0, stderr
            assert int(stdout) > 0
    finally:
        for p in processes:
            if p.poll() is None:
                p.kill()
                p.communicate()
    assert all(path.suffix == ".npz" for path in store.iterdir())
    dest = tmp_path / "warm.npy"
    child = subprocess.run(_child_args(store, dest), env=_child_env(), capture_output=True, text=True, check=True, timeout=30)
    assert child.stdout.strip() == "0"
    assert _bits(np.load(dest)) == _bits(np.load(tmp_path / "0.npy")) == _bits(np.load(tmp_path / "1.npy"))
