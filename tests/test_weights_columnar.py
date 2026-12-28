"""Read a weight column by byte range and compare results with the shard-file reader.

The fixture uses three shards with synthetic membrane trials. The four voxels have different walker counts
and contain rows from multiple shards. Both routes run in the same process."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay.columnar import ColumnarPack, ColumnSource
from dmipy_replay.replay.container import read_safetensors
from dmipy_replay.replay.weights import columnar as wcol
from dmipy_replay.replay.weights import finish
from dmipy_replay.replay.weights import pack as wpack
from dmipy_replay.replay.weights.column import CodecRefusal
from dmipy_replay.replay.weights.read import target_table
from dmipy_replay.replay.weights.reader import WeightsRefusal
from dmipy_replay.spec.tissue import Tissue

from conftest import _Range

ROOT = Path(__file__).parent / "data" / "weights_columnar"
LAYOUT = ROOT / "layout"
DURATIONS = [1.0e-3, 2.0e-3]                  #: the first band's end and the column's end: one segment, then both
#: the targets (column units): uniform, per object and per (band, object)
TARGETS = [0.0, 0.005, 0.01, 0.03, 0.05, [0.02, 0.01, 0.0], [0.04, 0.0, 0.0], [[0.01, 0.02, 0.0], [0.03, 0.0, 0.0]]]
FIELDS = ("log_w", "bound", "qexp", "delta", "v_walkers")


@pytest.fixture(scope="module")
def layout():
    return ColumnarPack(str(LAYOUT))


@pytest.fixture(scope="module")
def weights():
    return wcol.ColumnarWeights(ColumnSource(str(LAYOUT)))


@pytest.fixture(scope="module")
def shards():
    return [dr.read_rpk(str(ROOT / "shards" / f"shard-{i}.rpk"), allow_uncertified=True) for i in range(3)]


@pytest.fixture(scope="module")
def row_source(layout):
    return layout.columns_over(["row_source"], [(0, layout.n_rows)])["row_source"].astype(np.int64)


@pytest.fixture(scope="module")
def shard_columns(weights, shards):
    """Each shard's own column, read whole (the shard route), its rung table the layout's reference table file."""
    files = wcol._TableFiles(weights.src, weights.files)
    by_digest = {dig: files.rungs(wpack.rungs_name(i)) for i, (dig, _) in enumerate(wpack.stored_tables(weights.stored))}
    out = []
    for i, p in enumerate(shards):
        st, _ = read_safetensors(ROOT / "shards" / f"shard-{i}.rpk")
        t = {k: v for k, v in dict(st).items() if wpack.is_column_tensor(k)}
        blk = p.meta["compression"]["channels"][wpack.CHANNEL]           # the shard's own table order, by digest
        t.update({wpack.rungs_name(j): by_digest[dig] for j, (dig, _) in enumerate(wpack.stored_tables(blk["header"]))})
        out.append(wpack.pack_column(p.meta, wpack.ArraySource(t)))
    return out


def voxels(layout):
    return [(tuple(r["ijk"]), r["start"], r["end"]) for r in layout.index["rows"]]


def gather(reads, src, name):
    """The shard route's ``name`` (H, n) of the source walkers ``src`` ((n, 2): shard place, index), in that order."""
    return np.stack([getattr(reads[pl], name)[:, i] for pl, i in src], 1)


def test_the_fixture_has_voxels_and_shards_off_a_multiple_of_4(layout, shards):
    sizes = [e - s for _, s, e in voxels(layout)]
    assert sizes == [28, 24, 27, 31] and [p.n_walkers for p in shards] == [42, 38, 30]


@pytest.mark.parametrize("marker, factor", [("diffusivity_scaled", "a"), ("length_scaled", "s")])
def test_columnar_weighted_read_refuses_a_prescaled_object(tmp_path, marker, factor):
    path = tmp_path / "layout"
    shutil.copytree(LAYOUT, path)
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["meta"].setdefault("provenance", {})[marker] = {factor: 2}
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(WeightsRefusal, match="^weights_similarity_view_not_read:"):
        wcol.open_weights(str(path))


def test_columnar_weighted_signal_helper_refuses_a_similarity_request(layout):
    pack = layout.view(voxels=[voxels(layout)[0][0]])
    seq = dr.pgse([[1, 0, 0]], 0.3e-3, 0.9e-3, gradient_strengths=0.2, n_t=161, slew_rate=np.inf, TE=1.9e-3)
    with pytest.raises(WeightsRefusal, match="^weights_similarity_view_not_read:"):
        wcol.walker_signals(pack, seq, tissue=Tissue(D=2 * pack.diffusivity), tol=None)


@pytest.mark.parametrize("target", TARGETS, ids=[f"t{i}" for i in range(len(TARGETS))])
def test_each_voxels_weights_are_its_walkers_in_the_shard_route_bit_for_bit(layout, weights, shard_columns, row_source, target):
    """for every voxel, at both durations, each walker's ``log_w``, ``bound``, ``qexp``, ``delta`` and predicted
    second moment read from the voxel's blocks (by byte range, under the layout's header as the reference) are the numbers the
    walker has in its shard's column, bit for bit; the voxel's ``v_raw`` (the mean in layout order) is the shard route's mean
    over the same walkers to the reordering of a float sum of ``n`` terms."""
    col = shard_columns[0]
    table = target_table(target, col.n_bands, col.n_objects)
    reads = [c.read_horizons(table, DURATIONS, walker_moments=True) for c in shard_columns]
    level = weights.needs(table, DURATIONS)[0]
    assert level == reads[0].needs[-1].level                     # the level the shards' own columns take
    for ijk, a, b in voxels(layout):
        got = weights.read_horizons(ijk, table, DURATIONS)
        src = row_source[a:b]
        for name in FIELDS:
            want = gather(reads, src, name)
            assert getattr(got, name).shape == want.shape and np.array_equal(getattr(got, name), want), (ijk, name)
        want_v = gather(reads, src, "v_walkers")[:, np.lexsort((src[:, 1], src[:, 0]))].mean(1)   # shard order
        bound = (b - a) * np.finfo(float).eps * np.abs(want_v)
        assert np.all(np.abs(got.v_raw_groups[:, 0] - want_v) <= bound) and np.array_equal(got.v_raw, got.v_raw_groups[:, 0])
        assert got.needs[-1].level == level


def test_the_layouts_reference_is_what_gives_each_walker_its_shard_numbers(layout, weights, shard_columns, row_source):
    """The layout states two distinct reference densities at shares 1/2 (each shard's two designs, merged); a block decoded
    alone states one nominal design: read under its own header (no ``reference=``) its walkers' weights are another
    number, and only under the layout's header are they the shard route's."""
    from dmipy_replay.replay.weights.reader import distinct_designs
    H = weights.header
    assert [d.share for d in distinct_designs(H)] == [0.5, 0.5]
    col = shard_columns[0]
    table = target_table(0.01, col.n_bands, col.n_objects)
    level, segs, _ = weights.needs(table, DURATIONS)
    reads = [c.read_horizons(table, DURATIONS, walker_moments=True) for c in shard_columns]
    for ijk, a, b in voxels(layout):
        blk = weights.weights_block(ijk, levels=[level], segments=segs)
        own = blk.column(H).read_horizons(table, DURATIONS, walker_moments=True)
        ref = blk.column(H).read_horizons(table, DURATIONS, walker_moments=True, reference=H)
        want = gather(reads, row_source[a:b], "log_w")
        assert np.array_equal(ref.log_w, want) and not np.array_equal(own.log_w, want), ijk


def test_several_voxels_read_together_are_each_voxels_read(layout, weights, shard_columns):
    col = shard_columns[0]
    table = target_table([0.02, 0.01, 0.0], col.n_bands, col.n_objects)
    ijks = [v[0] for v in voxels(layout)]
    every = weights.read_horizons(ijks, table, DURATIONS)
    one = [weights.read_horizons(ijk, table, DURATIONS) for ijk in ijks]
    for name in ("log_w", "bound", "qexp", "delta", "v_walkers"):
        assert np.array_equal(getattr(every, name), np.concatenate([getattr(r, name) for r in one], 1))
    assert np.array_equal(every.v_raw_groups, np.concatenate([r.v_raw_groups for r in one], 1))


def test_columnar_finish_matches_shard_finish_bit_for_bit(layout, weights, shard_columns, row_source):
    col = shard_columns[0]
    targets = [target_table(t, col.n_bands, col.n_objects) for t in TARGETS[5:7]]
    reads = [finish.read_horizons(c, targets, DURATIONS) for c in shard_columns]
    ijks = [ijk for ijk, _, _ in voxels(layout)]
    got = weights.finish_horizons(ijks, targets, DURATIONS)
    for name in ("log_w", "bound", "qexp", "delta", "v_w"):
        want = np.stack([getattr(reads[shard], name)[..., i] for shard, i in row_source], axis=-1)
        np.testing.assert_array_equal(getattr(got, name).view(np.uint64), want.view(np.uint64), err_msg=name)

    tensors = [read_safetensors(ROOT / "shards" / f"shard-{i}.rpk")[0] for i in range(len(shard_columns))]
    trials = [np.stack([np.asarray(t[wpack.trials_name(s)], np.int64) for s in range(len(DURATIONS))]).cumsum(axis=0)
              for t in tensors]
    want = np.stack([trials[shard][:, i] for shard, i in row_source], axis=-1)
    np.testing.assert_array_equal(got.n_tr, want)


def test_a_voxels_block_is_its_byte_ranges_and_nothing_of_another_voxel(layout, weights, row_source, shards):
    """A voxel's read pulls its blocks' stream and chunk-table ranges and its rows' trial counts, nothing else; the trial
    counts are the walkers' own in their shards."""
    src = ColumnSource(str(LAYOUT))
    w = wcol.ColumnarWeights(src)
    H = w.header
    before = src.bytes_read
    ijk, a, b = voxels(layout)[2]
    v = w.voxel_of(ijk)
    blk = w.weights_block(ijk, levels=["walker"], segments=[0, 1])
    want = 0
    for s in (0, 1):
        rec = w.blocks["walker"][s]
        want += (rec["bytes"][v + 1] - rec["bytes"][v]) + 8 * (rec["chunks"][v + 1] - rec["chunks"][v]) + 4 * (b - a)
    assert src.bytes_read - before == want == blk.bytes_read and blk.n_walkers == b - a == 27
    trials = blk.trial_counts(H, [1000, 2000])
    st = [read_safetensors(ROOT / "shards" / f"shard-{i}.rpk")[0] for i in range(3)]
    for k, s in ((0, [0]), (1, [0, 1])):
        own = sum(np.stack([np.asarray(st[pl][wpack.trials_name(g)], np.int64)[i] for pl, i in row_source[a:b]]) for g in s)
        assert np.array_equal(trials[k], own)


def test_a_voxels_signals_padded_to_4_walkers_are_its_walkers_in_their_shards_bit_for_bit(layout, shards, row_source):
    """Padding both batches gives every walker an identical signal at 12 measurements."""
    r = np.random.default_rng(3)
    dirs = r.standard_normal((12, 3))
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    seq = dr.set_b(dr.pgse(dirs.tolist(), 0.3e-3, 0.9e-3, gradient_strengths=0.2, n_t=161, slew_rate=np.inf, TE=1.9e-3),
                   list(np.linspace(5e8, 3e9, 12)))
    padded = [wcol.walker_signals(p, seq, tol=None) for p in shards]
    for ijk, a, b in voxels(layout):
        view = layout.view(voxels=[ijk])
        pv, n = wcol.padded(view)
        assert n == b - a and pv.n_walkers % 4 == 0 and (pv is view) == (n % 4 == 0)
        w, ew, E = wcol.walker_signals(view, seq, tol=None)
        src = row_source[a:b]
        assert np.array_equal(np.asarray(E), np.stack([np.asarray(padded[pl][2])[i] for pl, i in src])), ijk
        assert np.array_equal(ew, np.stack([np.asarray(padded[pl][1])[i] for pl, i in src])), ijk


def test_a_padded_pack_carries_its_walkers_and_copies_of_its_last(shards):
    p = shards[2]                                                # 30 walkers: two copies of walker 29
    q, n = wcol.padded(p)
    assert n == 30 and q.n_walkers == 32
    for k, v in p.arrays.items():
        if np.shape(v)[:1] == (30,):
            a = np.asarray(q.arrays[k])
            assert np.array_equal(a[:30], np.asarray(v)) and all(np.array_equal(a[j], np.asarray(v)[29]) for j in (30, 31)), k
    assert wcol.padded(shards[0], multiple=1)[0] is shards[0]


def test_what_a_columnar_weights_read_refuses_by_name(tmp_path, layout, weights, shard_columns):
    col = shard_columns[0]
    table = target_table(0.01, col.n_bands, col.n_objects)
    with pytest.raises(wcol.ColumnarWeightsRefusal, match="^columnar_weights_voxel_unknown: "):
        weights.weights_block((5, 5, 0))
    level = weights.needs(table, DURATIONS)[0]
    other_level = next(L for L in weights.levels if L != level)
    blk = weights.weights_block(voxels(layout)[0][0], levels=[other_level])
    with pytest.raises(wcol.ColumnarWeightsRefusal, match=f"^columnar_weights_not_read: .*wcol_{level}_s000"):
        blk.column(weights.header).read_horizons(table, DURATIONS, reference=weights.header)
    blk = weights.weights_block(voxels(layout)[0][0], levels=[level], segments=[0])
    blk.column(weights.header).read_horizons(table, DURATIONS[:1], reference=weights.header)     # the first segment: read
    with pytest.raises(wcol.ColumnarWeightsRefusal, match=f"^columnar_weights_not_read: .*wcol_{level}_s001"):
        blk.column(weights.header).read_horizons(table, DURATIONS, reference=weights.header)
    other = dict(weights.header, u_max=weights.header["u_max"] * 2)
    with pytest.raises(CodecRefusal, match="^weights_header_field_invalid: .*u_max"):
        blk.column(weights.header).read_horizons(table, DURATIONS[:1], reference=other)
    bare = tmp_path / "bare"
    shutil.copytree(LAYOUT, bare)
    (bare / "weights.json").unlink()
    with pytest.raises(wcol.ColumnarWeightsRefusal, match="^weights_column_inconsistent: "):
        wcol.open_weights(str(bare))
    doc = json.loads((LAYOUT / "weights.json").read_text())
    doc["voxel_start"][1] += 1
    (bare / "weights.json").write_text(json.dumps(doc))
    with pytest.raises(wcol.ColumnarWeightsRefusal, match="^columnar_weights_not_this_layout: "):
        wcol.open_weights(str(bare))
    doc = json.loads((LAYOUT / "weights.json").read_text())
    doc["files"][wpack.rungs_name(0)]["sha256"] = "0" * 64
    (bare / "weights.json").write_text(json.dumps(doc))
    with pytest.raises(CodecRefusal, match="^weights_rung_table_mismatch: "):
        wcol.open_weights(str(bare)).header


# ------------------------------------------------------------------------------------------------------------- source order
# ``ColumnarWeights.finish_source_order`` -- the FINISH weights of the walkers of the voxels asked for, per walker
# in SOURCE (shard place, index in shard) order -- against the FILE route (each shard's own column read by
# ``finish.read_horizons``) at the walkers the START-VOXEL rule puts in those voxels (``phantom.partition.start_voxels`` on the
# shards' starts under the layout's grid), so neither the walkers nor their order is taken from the code under test.
SOURCE_TARGETS = TARGETS[5:7]                    #: two targets of one level (``finish_targets_at_different_levels`` else)
SUBSET = (1, 3)                                  #: index rows of the subset read


def _ijk(layout, v):
    return tuple(layout.index["rows"][v]["ijk"])


@pytest.fixture(scope="module")
def start_voxel(layout, shards):
    """``[(n_walkers,) index row of each walker]`` per shard place: the start-voxel rule, independent of ``row_source``."""
    from dmipy_replay.phantom.partition import start_voxels
    row_of = {int(np.ravel_multi_index(tuple(r["ijk"]), layout.grid.shape)): v for v, r in enumerate(layout.index["rows"])}
    out = []
    for p in shards:
        flat = start_voxels(np.asarray(p.r0, np.float64), p.meta["substrate"]["domain"], layout.grid)
        out.append(np.array([row_of[int(f)] for f in flat], np.int64))
    return out


@pytest.fixture(scope="module")
def file_route(shard_columns):
    """The file route at :data:`SOURCE_TARGETS` and both read ends: each shard's ``finish.read_horizons`` (variance on) and
    its trial counts up to each read end, from its own tensors."""
    col = shard_columns[0]
    targets = [target_table(t, col.n_bands, col.n_objects) for t in SOURCE_TARGETS]
    reads = [finish.read_horizons(c, targets, DURATIONS) for c in shard_columns]
    trials = []
    for i in range(len(shard_columns)):
        st = read_safetensors(ROOT / "shards" / f"shard-{i}.rpk")[0]
        trials.append(np.stack([np.asarray(st[wpack.trials_name(s)], np.int64) for s in range(len(DURATIONS))]).cumsum(0))
    return targets, reads, trials


def _expected(start_voxel, rows):
    """The walkers the start-voxel rule puts in index rows ``rows``, in (place, index) order, and their rows."""
    src = np.array([(pl, i) for pl, vox in enumerate(start_voxel) for i in np.flatnonzero(np.isin(vox, rows))], np.int64)
    return src, np.array([start_voxel[pl][i] for pl, i in src], np.int64)


def _assert_file_route(got, file_route, src, vox):
    _, reads, trials = file_route
    assert np.array_equal(got.source, src) and got.source.dtype == np.int64
    assert np.array_equal(got.voxel, vox) and got.voxel.dtype == np.int64
    for name in ("log_w", "bound", "qexp", "delta", "v_w"):
        want = np.stack([getattr(reads[pl], name)[..., i] for pl, i in src], axis=-1)
        a = getattr(got, name)
        assert a.shape == want.shape == (2, 2, len(src)), name
        np.testing.assert_array_equal(a.view(np.uint64), want.view(np.uint64), err_msg=name)
    np.testing.assert_array_equal(got.n_tr, np.stack([trials[pl][:, i] for pl, i in src], axis=-1))


@pytest.mark.parametrize("rows", [None, SUBSET], ids=["whole", "rows-1-3"])
def test_source_order_read_is_the_file_route_at_the_start_voxel_walkers_bit_for_bit(layout, weights, row_source, start_voxel,
                                                                                   file_route, rows):
    """the whole layout and index rows 1 and 3, at both read ends, variance on: ``log_w``, ``bound``, ``qexp``,
    ``delta``, ``v_w`` and ``n_tr`` are the file route's bit for bit at the walkers the start-voxel rule puts in the voxels
    read, in (shard, index) order; ``source`` and ``voxel`` are that set and those labels exactly. The fixture's layout order
    is NOT its source order (each voxel holds walkers of all three shards), so arrays returned in layout order, or permuted
    by the index first, fail."""
    targets = file_route[0]
    sel = None if rows is None else [_ijk(layout, v) for v in rows]
    got = weights.finish_source_order(targets, DURATIONS, voxels=sel, variance=True)
    src, vox = _expected(start_voxel, range(4) if rows is None else rows)
    picked = [(r["start"], r["end"]) for v, r in enumerate(layout.index["rows"]) if rows is None or v in rows]
    in_layout = np.concatenate([row_source[a:b] for a, b in picked])
    assert len(in_layout) == len(src) and not np.array_equal(in_layout, src)        # layout order differs from source order
    assert all(len(np.unique(row_source[a:b, 0])) > 1 for a, b in picked)          # every voxel read spans shards
    _assert_file_route(got, file_route, src, vox)


def test_source_order_does_not_depend_on_the_order_the_voxels_are_asked_in(layout, weights, file_route):
    """the subset asked as [row 3, row 1] is the subset asked as [row 1, row 3], array for array."""
    targets = file_route[0]
    a = weights.finish_source_order(targets, DURATIONS, voxels=[_ijk(layout, 1), _ijk(layout, 3)])
    b = weights.finish_source_order(targets, DURATIONS, voxels=[_ijk(layout, 3), _ijk(layout, 1)])
    assert a.v_w is None and b.v_w is None
    for name in ("log_w", "bound", "qexp", "delta", "n_tr", "source", "voxel"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name


class _Pinned(_Range):
    """The Hub test double: ``conftest._Range`` serving ``directory`` ONLY under ``/pinned/`` (any other revision, or a file
    that is absent, is a 404), and recording every GET as ``(path, Range header or None, bytes sent)`` in ``log``."""
    log = None

    def do_HEAD(self):
        path = self.path
        f = Path(self.translate_path(path[len("/pinned"):])) if path.startswith("/pinned/") else None
        self.send_response(200 if f is not None and f.is_file() else 404)
        self.end_headers()

    def do_GET(self):
        rng = self.headers.get("Range")
        path = self.path
        f = Path(self.translate_path(path[len("/pinned"):])) if path.startswith("/pinned/") else None
        if f is None or not f.is_file():
            self.log.append((path, rng, 0))
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        data = f.read_bytes()
        if rng:
            a, b = (int(x) for x in rng.split("=")[1].split("-"))
            body, code = data[a:b + 1], 206
        else:
            body, code = data, 200
        self.log.append((path, rng, len(body)))
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def pinned_hub(monkeypatch):
    """``serve(directory) -> (uri prefix, log)``: ``hf://fixture/local/<path under directory>`` served by :class:`_Pinned`,
    the revision resolved to ``"pinned"``, the URL ``{server}/{revision}/{path}``, no token read."""
    import functools
    import http.server
    import threading
    from dmipy_replay.replay import hub
    servers = []

    def serve(directory):
        log = []
        handler = type("_Logged", (_Pinned,), {"log": log})
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(handler, directory=str(directory)))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        monkeypatch.setattr(hub, "revision_of", lambda repo, revision="main": "pinned")
        monkeypatch.setattr(hub, "_resolve_url", lambda repo, path, revision: f"{url}/{revision}/{path}")
        monkeypatch.setattr(hub, "_token", lambda: None)
        return log
    yield serve
    for s in servers:
        s.shutdown()


def _allowed_ranges(weights, layout, rows):
    """``{relative path: [(start, end), ...]}``: the byte ranges a read of index rows ``rows`` may fetch, from
    ``weights.json``'s offsets and ``index.json``'s rows -- each voxel's block, chunk table and trial counts of EVERY level and
    segment, each reference table whole, and the voxels' ``row_source`` rows in their parts."""
    out = {}
    doc = weights.doc
    for v in rows:
        a, b = int(weights.voxel_start[v]), int(weights.voxel_start[v + 1])
        for L, recs in doc["blocks"].items():
            for s, rec in enumerate(recs):
                sn, tn = wpack.stream_name(L, s), wpack.table_name(L, s)
                out.setdefault(doc["files"][sn]["file"], []).append((rec["bytes"][v], rec["bytes"][v + 1]))
                out.setdefault(doc["files"][tn]["file"], []).append((8 * rec["chunks"][v], 8 * rec["chunks"][v + 1]))
                if L == "walker":
                    out.setdefault(doc["files"][wpack.trials_name(s)]["file"], []).append((4 * a, 4 * b))
        for p in layout.columns["row_source"]["parts"]:
            lo, hi = max(a, p["rows"][0]), min(b, p["rows"][1])
            if lo < hi:
                out.setdefault(p["file"], []).append((p["data_offset"] + 8 * (lo - p["rows"][0]),
                                                      p["data_offset"] + 8 * (hi - p["rows"][0])))
    for k, f in doc["files"].items():
        if k.startswith("wref_rungs_"):
            out[f["file"]] = [(0, int(f["nbytes"]))]
    return out


@pytest.mark.parametrize("rows", [None, SUBSET], ids=["whole", "rows-1-3"])
def test_the_hub_route_reads_at_one_revision_by_range_only_the_selected_voxels(layout, weights, file_route, pinned_hub,
                                                                               rows):
    """the layout served by the Hub test double at ONE pinned revision. Every GET is recorded: (a) every GET
    is under ``/pinned/``; (b) the only GETs without a Range are the four JSON files (the certificate read at open for
    its ``figures.sd_limit``); (c) every ranged GET lies inside a
    range a read of the selected voxels may fetch (:func:`_allowed_ranges`: no byte of another voxel's block, no whole
    ``wcol`` file), each reference table read whole; (d) the ranged bytes served are the source's ``bytes_read``; (e) the
    arrays are the local directory's bit for bit."""
    log = pinned_hub(DATA_ROOT)
    targets = file_route[0]
    sel = None if rows is None else [_ijk(layout, v) for v in rows]
    w = wcol.open_weights("hf://fixture/local/weights_columnar/layout", revision="main", workers=4)
    got = w.finish_source_order(targets, DURATIONS, voxels=sel)
    want = weights.finish_source_order(targets, DURATIONS, voxels=sel)
    prefix = "/pinned/weights_columnar/layout/"
    assert log and all(p.startswith(prefix) for p, _, _ in log)                                       # (a)
    whole = sorted({p[len(prefix):] for p, r, _ in log if r is None})
    assert whole == ["certificate.json", "index.json", "manifest.json", "weights.json"]                 # (b)
    allowed = _allowed_ranges(w, layout, range(w.n_voxels) if rows is None else rows)
    tables = set()
    for p, r, n in log:
        if r is None:
            continue
        rel = p[len(prefix):]
        a, b = (int(x) for x in r.split("=")[1].split("-"))
        assert any(lo <= a and b + 1 <= hi for lo, hi in allowed.get(rel, [])), (rel, a, b + 1)        # (c)
        assert n == b + 1 - a
        if "wref_rungs_" in rel:
            tables.add(rel)
    assert tables == {f["file"] for k, f in w.files.items() if k.startswith("wref_rungs_")}
    assert sum(n for _, r, n in log if r is not None) == w.bytes_read > 0                              # (d)
    for name in ("log_w", "bound", "qexp", "delta", "n_tr", "source", "voxel"):                       # (e)
        assert np.array_equal(getattr(got, name).view(np.uint8), getattr(want, name).view(np.uint8)), name


DATA_ROOT = ROOT.parent


def _copy(tmp_path):
    root = tmp_path / "weights_columnar"
    shutil.copytree(LAYOUT, root / "layout")
    return root / "layout"


def _set_pair(lay, row, pair):
    """Write ``pair`` (place, index) as row ``row`` of the copy's ``row_source`` column, in its part."""
    m = json.loads((lay / "manifest.json").read_text())
    for p in m["columns"]["row_source"]["parts"]:
        if p["rows"][0] <= row < p["rows"][1]:
            with open(lay / p["file"], "r+b") as fh:
                fh.seek(p["data_offset"] + 8 * (row - p["rows"][0]))
                fh.write(np.asarray(pair, "<u4").tobytes())
            return
    raise AssertionError(row)


def _edit(lay, name, fn):
    doc = json.loads((lay / name).read_text())
    fn(doc)
    (lay / name).write_text(json.dumps(doc))


def test_what_a_source_order_read_refuses_by_name(tmp_path, layout, row_source, file_route):
    """each on a copy of the fixture: an empty selection, a voxel named twice, no ``row_source`` column, a
    repeated pair (the count of pairs unchanged: a check of counts alone passes it), a place beyond the shards, an index at
    its shard's ``n_walkers``, a header without fidelity, a ``weights.json`` of another format."""
    targets = file_route[0]
    read = lambda lay, **kw: wcol.open_weights(str(lay)).finish_source_order(targets, DURATIONS, **kw)   # noqa: E731
    with pytest.raises(wcol.ColumnarWeightsRefusal, match="^columnar_weights_voxels_empty: "):
        read(LAYOUT, voxels=[])
    with pytest.raises(wcol.ColumnarWeightsRefusal, match=r"^columnar_weights_voxel_repeated: .*\[0, 1, 0\]"):
        read(LAYOUT, voxels=[_ijk(layout, 1), _ijk(layout, 0), _ijk(layout, 1)])
    with pytest.raises(wcol.ColumnarWeightsRefusal, match="^columnar_weights_voxel_unknown: "):
        read(LAYOUT, voxels=[(5, 5, 0)])
    lay = _copy(tmp_path / "absent")
    _edit(lay, "manifest.json", lambda m: m["columns"].pop("row_source"))
    with pytest.raises(wcol.ColumnarWeightsRefusal, match="^columnar_row_source_absent: "):
        read(lay)
    nw = [int(s["n_walkers"]) for s in json.loads((LAYOUT / "weights.json").read_text())["shards"]]
    for case, pair in (("repeated", row_source[0]), ("place", (3, 0)), ("index", (row_source[1][0], nw[row_source[1][0]]))):
        lay = _copy(tmp_path / case)
        _set_pair(lay, 1, pair)
        for sel in (None, [_ijk(layout, 0)]):                               # row 1 is voxel 0's: the whole read and its own
            with pytest.raises(wcol.ColumnarWeightsRefusal, match="^columnar_row_source_not_a_permutation: "):
                read(lay, voxels=sel)
    lay = _copy(tmp_path / "fidelity")
    _edit(lay, "manifest.json", lambda m: m["meta"].pop("fidelity"))
    with pytest.raises(ValueError, match="^columnar_fidelity_absent: "):
        read(lay)
    lay = _copy(tmp_path / "format")
    _edit(lay, "weights.json", lambda d: d.update(format="dmrai/columnar-weights/2"))
    with pytest.raises(wcol.ColumnarWeightsRefusal, match="^columnar_weights_not_this_layout: "):
        read(lay)


MISSING = ("columns/row_source.p000.safetensors", "weights/wcol_walker_s000.bin", "weights/wcol_object_s000.bin")


@pytest.mark.parametrize("rel", MISSING)
def test_a_stated_file_that_is_absent_is_refused_by_name_locally_and_on_the_hub(tmp_path, monkeypatch, pinned_hub,
                                                                                 file_route, rel):
    """a file the manifest or ``weights.json`` states, deleted: ``columnar_file_missing: <relative path>`` from
    the directory and from the Hub test double (a 404 on every one of the source's attempts), never a bare
    ``FileNotFoundError`` or ``HTTPError``, and no number returned."""
    from dmipy_replay.replay import columnar
    targets = file_route[0]
    lay = _copy(tmp_path)
    (lay / rel).unlink()
    with pytest.raises(columnar.ColumnFileMissing, match=f"^columnar_file_missing: {rel}: "):
        wcol.open_weights(str(lay)).finish_source_order(targets, DURATIONS)
    log = pinned_hub(tmp_path)
    monkeypatch.setattr(columnar, "RETRIES", 2)
    monkeypatch.setattr(columnar.time, "sleep", lambda s: None)
    w = wcol.open_weights("hf://fixture/local/weights_columnar/layout")
    with pytest.raises(columnar.ColumnFileMissing, match=f"^columnar_file_missing: {rel}: .*404 on each of 2 attempts at revision pinned"):
        w.finish_source_order(targets, DURATIONS)
    assert [n for p, _, n in log if p.endswith(rel)] == [0, 0]


@pytest.mark.parametrize("tensor, level, raises", [("wcol_object_s000", None, True), ("wcol_walker_s000", None, False),
                                                   ("wcol_walker_s000", "walker", True)],
                         ids=["object-stream", "walker-stream", "walker-stream-at-walker-level"])
def test_the_file_route_without_the_matching_tensor(weights, shards, file_route, tensor, level, raises):
    """The FILE-route oracle of the absent cases (): shard 0's column without ``tensor``, read at the fixture's
    targets (their level: ``object``) or at ``level``. Without its object stream it raises: neither route returns a number.
    Without its walker stream it reads at the object level -- it never reads that stream -- while the columnar route, which
    pulls the walker level's blocks for the trial counts, refuses ``columnar_file_missing``; read at the walker level it
    raises too. Recorded, not changed: the tabled outcomes of the PR."""
    targets = file_route[0]
    files = wcol._TableFiles(weights.src, weights.files)
    by_digest = {dig: files.rungs(wpack.rungs_name(i)) for i, (dig, _) in enumerate(wpack.stored_tables(weights.stored))}
    st, _ = read_safetensors(ROOT / "shards" / "shard-0.rpk")
    t = {k: v for k, v in dict(st).items() if wpack.is_column_tensor(k) and k != tensor}
    blk = shards[0].meta["compression"]["channels"][wpack.CHANNEL]
    t.update({wpack.rungs_name(j): by_digest[dig] for j, (dig, _) in enumerate(wpack.stored_tables(blk["header"]))})
    col = wpack.pack_column(shards[0].meta, wpack.ArraySource(t))

    def file_read():
        if level is None:
            return finish.read_horizons(col, targets, DURATIONS)
        bands, _ = col._reach(DURATIONS[-1])
        needs = tuple(col._needs(level, d) for d in DURATIONS)
        return finish._read_with_tables(col, needs, finish.build_tables(col._read_reference(None), level, targets, bands))
    if raises:
        with pytest.raises(KeyError, match=tensor):
            file_read()
    else:
        assert file_read().level == "object"


def test_a_voxels_blocks_are_released_before_the_next_voxel(monkeypatch, file_route):
    """a weak reference to each voxel's :class:`WeightsBlock` (taken from the blocks the read pulls) is dead,
    after ``gc.collect()``, when the next voxel's ``on_voxel`` runs -- and already at its own: only the returned arrays are
    kept across voxels."""
    import gc
    import weakref
    targets = file_route[0]
    w = wcol.open_weights(str(LAYOUT))
    pulled, seen = [], []
    real = w.weights_block

    def spy(*a, **kw):
        got = real(*a, **kw)
        pulled.extend(weakref.ref(b) for b in (got if isinstance(got, list) else [got]))
        return got
    monkeypatch.setattr(w, "weights_block", spy)

    def on_voxel(k, ijk, rows):
        gc.collect()
        seen.append((k, ijk, rows, len(pulled), [r() is None for r in pulled]))
    got = w.finish_source_order(targets, DURATIONS, on_voxel=on_voxel)
    assert [s[0] for s in seen] == [0, 1, 2, 3] and [s[3] for s in seen] == [1, 2, 3, 4]
    assert [s[2] for s in seen] == [(0, 28), (28, 52), (52, 79), (79, 110)] and got.source.shape == (110, 2)
    assert all(all(dead) for *_, dead in seen), seen


# ---- the floor limit of a certified columnar object: its certificate.json figures.sd_limit (the lead's ruling, mail 1583)
def certified_layout(tmp_path, sd_limit, *, own=True):
    """A copy of the fixture layout (certified: its header states a per-voxel floor and grid) whose ``certificate.json``
    is this object's (``object_manifest_sha256`` the manifest's; ``own=False``: another object's) and states
    ``sd_limit`` as ``figures.sd_limit`` (None: states none)."""
    import hashlib
    path = tmp_path / "layout"
    shutil.copytree(LAYOUT, path)
    certificate = json.loads((path / "certificate.json").read_text())
    certificate["object_manifest_sha256"] = (hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest()
                                             if own else "0" * 64)
    certificate["figures"] = {} if sd_limit is None else {"sd_limit": sd_limit}
    (path / "certificate.json").write_text(json.dumps(certificate))
    return str(path)


LIMIT_SEQ = dr.pgse([[1, 0, 0]], 0.3e-3, 0.9e-3, gradient_strengths=0.2, n_t=161, slew_rate=np.inf, TE=1.9e-3)


def test_plain_layout_reads_and_views_refuse_the_walked_mix(layout):
    from dmipy_replay.replay.study import Study

    view = layout.view()
    for read in (
        lambda: view.replay(LIMIT_SEQ),
        lambda: layout.plan(LIMIT_SEQ),
        lambda: layout.image(LIMIT_SEQ),
        lambda: layout.image(LIMIT_SEQ, backend="jax"),
        lambda: layout.image_study(Study([LIMIT_SEQ])),
        lambda: layout.image_study(Study([LIMIT_SEQ]), backend="jax"),
    ):
        with pytest.raises(ValueError, match=r"^read_needs_permeability: .*from .* to .* m/s.*replay_weighted"):
            read()


def composed_voxel_read(uri, floor_max=None, target=0.005, voxel=0):
    """A weighted read of the layout's voxel ``voxel`` at ``target`` (column units; 0.005 is served in every voxel),
    composed as a user composes one on a columnar layout (``open_weights`` + ``walker_signals`` + ``voxel_plans``), its
    floor held to the layout's
    :meth:`~dmipy_replay.replay.columnar.ColumnarPack.floor_max_for`: the (real, imaginary) plans."""
    from dmipy_replay.replay.replay import _duration
    from dmipy_replay.replay.weights.read import voxel_plans
    cp = ColumnarPack(uri)
    limit, source = cp.floor_max_for(floor_max)                   # before anything is read: refused here by name
    cw = wcol.open_weights(uri)
    ijk = voxels(cp)[voxel][0]
    w, ew, E = wcol.walker_signals(cp.view(voxels=[ijk]), LIMIT_SEQ)
    x = (np.asarray(ew)[:, None] * np.asarray(E))[:, 0]
    probe = cw._probe()
    wh = cw.read_horizons([ijk], target_table(target, probe.n_bands, probe.n_objects), [_duration(LIMIT_SEQ)])
    vox = np.zeros(len(x), np.int64)
    return tuple(voxel_plans(xp, np.asarray(w, np.float64), wh.log_w[0], wh.bound[0], wh.qexp[0], wh.v_raw_groups[0],
                             vox, 1, v_budget=10.0, tol=0.25, n_modes=wh.n_modes, floor_max=limit,
                             floor_max_source=source)[0] for xp in (x.real, x.imag))


def test_a_certified_columnar_objects_limit_is_its_certificates_sd_limit_read_at_open(tmp_path):
    """The layout reads its certificate's ``figures.sd_limit`` when it is opened (as its floor), and its views carry it.
    A composed voxel read held to it: served at the read's own largest floor (bit for bit the read held to a limit far
    above it), refused ``weights_floor_exceeds_maximum`` just below it, naming the certificate's field; the caller may
    tighten it (refused below the floor) and never loosen it (``weights_floor_max_above_certificate``)."""
    from dmipy_replay.replay.weights import reader as wr
    loose = certified_layout(tmp_path / "loose", 1.0)
    cp = ColumnarPack(loose)
    assert cp.certified and cp.certificate_limit.value == 1.0
    assert cp.certificate_limit.where.endswith("certificate.json figures.sd_limit")
    assert cp.view(voxels=[voxels(cp)[0][0]]).certificate_limit == cp.certificate_limit
    free = composed_voxel_read(loose)
    assert all(p.served and p.floor_max == 1.0 for p in free)
    top = max(p.floor for p in free)
    at = certified_layout(tmp_path / "at", top)
    held = composed_voxel_read(at)
    assert all(p.served and p.floor_max == top and p.floor_max_source.startswith("the certificate's figures.sd_limit")
               for p in held)
    assert [p.value for p in held] == [p.value for p in free] and [p.floor for p in held] == [p.floor for p in free]
    below = composed_voxel_read(certified_layout(tmp_path / "below", 0.99 * top))
    assert any(p.refusals == ("weights_floor_exceeds_maximum",) for p in below)
    with pytest.raises(WeightsRefusal, match=r"^weights_floor_exceeds_maximum: .*the certificate's figures\.sd_limit"):
        next(p for p in below if not p.served).check()
    tight = composed_voxel_read(at, floor_max=0.99 * top)
    assert any(not p.served for p in tight) and tight[0].floor_max_source.startswith("floor_max= (the caller's)")
    with pytest.raises(WeightsRefusal, match="^weights_floor_max_above_certificate:") as e:
        composed_voxel_read(at, floor_max=2.0 * top)
    assert e.value.name == "weights_floor_max_above_certificate" and wr.REFUSALS[e.value.name]


def test_a_weighted_read_of_many_walkers_says_so_before_it_starts(tmp_path, monkeypatch):
    pack = ColumnarPack(certified_layout(tmp_path, 1.0))
    ijks = [v[0] for v in voxels(pack)]
    sizes = np.diff(pack._columnar_weights.voxel_start)
    kw = dict(tissue=Tissue(kappa_target=1e-5), v_budget=10.0, weights_tol=0.25)
    assert len(ijks) > 1 and sizes.min() > 0
    one = pack.replay_weighted(LIMIT_SEQ, voxels=ijks[0], max_walkers=int(sizes[0]), **kw).signal
    every = pack.replay_weighted(LIMIT_SEQ, max_walkers=int(sizes.sum()), **kw).signal
    np.testing.assert_array_equal(every[0], one[0])
    np.testing.assert_array_equal(every, pack.replay_weighted(LIMIT_SEQ, max_walkers=None, **kw).signal)

    def nothing_is_read(*_, **__):
        raise AssertionError("a row was read")
    monkeypatch.setattr(type(pack), "view", nothing_is_read)
    monkeypatch.setattr(type(pack._columnar_weights), "_replay_weights", nothing_is_read)
    with pytest.raises(ValueError, match=rf"^weighted_read_large: {len(ijks)} voxels hold {sizes.sum():,} walkers.*voxels="):
        pack.replay_weighted(LIMIT_SEQ, max_walkers=int(sizes.sum()) - 1, **kw)
    import inspect
    assert inspect.signature(ColumnarPack.replay_weighted).parameters["max_walkers"].default == 500_000


@pytest.mark.parametrize("sd_limit, own, why", [(None, True, "not stated"), (-0.01, True, "invalid"),
                                                ("0.01", True, "invalid"), (0.01, False, "not this object's")])
def test_a_certified_columnar_object_whose_certificate_states_no_sd_limit_is_refused_by_name(tmp_path, sd_limit, own, why):
    """A certified columnar object whose certificate states no ``figures.sd_limit`` (absent, invalid, or the certificate
    of another manifest) opens and serves every other read as before, and its weighted reads are refused by name,
    ``weights_certificate_limit_absent``, through the layout's resolver and through a view's own weighted read alike,
    before any weight is read, including when a caller supplies ``floor_max`` or opts into an out-of-range target."""
    uri = certified_layout(tmp_path, sd_limit, own=own)
    cp = ColumnarPack(uri)
    assert cp.certified and cp.certificate_limit.value is None and why in cp.certificate_limit.where
    for floor_max in (None, 1e-3):
        with pytest.raises(WeightsRefusal, match=f"^weights_certificate_limit_absent: .*{why}") as e:
            composed_voxel_read(uri, floor_max=floor_max)
        assert e.value.name == "weights_certificate_limit_absent"
    view = cp.view(voxels=[voxels(cp)[0][0]])
    for allow_uncertified in (False, True):
        opts = dict(tissue=Tissue(kappa_target=0.0), v_budget=10.0, weights_tol=0.25,
                    allow_uncertified=allow_uncertified)
        with pytest.raises(WeightsRefusal, match=f"^weights_certificate_limit_absent: .*{why}"):
            view.replay_weighted(LIMIT_SEQ, **opts)
        voxel = np.zeros(view.n_walkers, dtype=int)
        with pytest.raises(WeightsRefusal, match=f"^weights_certificate_limit_absent: .*{why}"):
            view.replay_weighted_voxels(LIMIT_SEQ, voxel, n_voxels=1, floor_max=1e-3, **opts)


def test_an_uncertified_columnar_object_has_no_certificate_limit(tmp_path):
    """An uncertified layout (``allow_uncertified``) reads no certificate limit: its weighted reads are held to the
    caller's ``floor_max`` alone, none by default."""
    path = tmp_path / "layout"
    shutil.copytree(LAYOUT, path)
    manifest = json.loads((path / "manifest.json").read_text())
    del manifest["meta"]["fidelity"]["per_voxel"]["floor_median"]
    manifest["meta"]["fidelity"].setdefault("absent", []).append({"key": "per_voxel.floor_median", "reason": "test"})
    (path / "manifest.json").write_text(json.dumps(manifest))
    cp = ColumnarPack(str(path), allow_uncertified=True)
    assert not cp.certified and cp.certificate_limit is None
    assert cp.floor_max_for() == (None, None) and cp.floor_max_for(0.5) == (0.5, "floor_max= (the caller's)")


def _whole_file_voxel(tmp_path, layout, weights, v):
    """Serialize a voxel's full paths and streams with the layout's two reference densities."""
    from dmipy_replay.replay.container import write_safetensors

    ijk, a, b = voxels(layout)[v]
    block = weights.weights_block(ijk)
    view = layout.view(voxels=[ijk], contact=True)
    header = dict(weights.stored, n_walkers=b - a)
    designs = weights.stored["reference"]["designs"][:2]
    assert len({d["rungs_sha256"] for d in designs}) == 2
    assert (b - a) % 2 == 0
    half = (b - a) // 2
    header["reference"] = dict(designs=[dict(d, walkers=[i * half, (i + 1) * half]) for i, d in enumerate(designs)])
    tensors = dict(view.arrays, **block.tensors)
    for i, _ in enumerate(wpack.stored_tables(header)):
        name = wpack.rungs_name(i)
        tensors[name] = wcol._TableFiles(weights.src, weights.files).rungs(name)
    view.meta["walk_params"]["n_walkers"] = b - a
    view.meta["compression"]["channels"][wpack.CHANNEL] = dict(
        method=wpack.METHOD, codec=wpack.CODEC, header=header, fields=block.fields,
        bits={level: list(segments.values()) for level, segments in block.bits.items()},
        bytes={level: list(segments.values()) for level, segments in block.bytes.items()},
    )
    path = tmp_path / f"voxel-{v}.rpk"
    write_safetensors(path, tensors, {"rpk": json.dumps(view.meta)})
    return dr.read_rpk(path, allow_uncertified=True)


def test_weighted_layout_signal_and_error_match_whole_files(tmp_path, layout, weights):
    import hashlib

    digest = hashlib.sha256()
    for path in sorted(ROOT.rglob("*")):
        if path.is_file():
            digest.update(path.read_bytes())
    assert digest.hexdigest() == "9e6b5f04695d11956d86cbf5f12ace6ec93421f6cdbfd81db47d0ac8c685429b"
    pack = ColumnarPack(certified_layout(tmp_path, 0.9))
    ijks = [voxels(layout)[v][0] for v in (0, 1)]
    kw = dict(tissue=Tissue(kappa_target=1e-5), v_budget=10.0, weights_tol=0.25, complex_signal=True)
    got = pack.replay_weighted(LIMIT_SEQ, voxels=ijks[::-1], **kw)
    assert got.voxels == tuple(ijks[::-1])                          # the order asked, not the layout's
    np.testing.assert_array_equal(got.n_walkers, [24, 28])
    laid = pack.replay_weighted(LIMIT_SEQ, **kw)
    assert laid.voxels[:2] == tuple(ijks)
    for asked, place in ((0, 1), (1, 0)):
        for name in ("signal", "n_walkers", "ess_floor", "weight_sum"):
            np.testing.assert_array_equal(getattr(got, name)[asked], getattr(laid, name)[place], err_msg=name)
        assert got.plans[asked][0][0].v_raw == laid.plans[place][0][0].v_raw
        assert got.weights.v_raw_groups[asked] == laid.weights.v_raw_groups[place]
    with pytest.raises(ValueError, match="are not the 2 of this read"):
        got.in_order_of(ijks[:1])
    got = got.in_order_of(ijks)
    for v, ijk in enumerate(ijks):
        whole = _whole_file_voxel(tmp_path, layout, weights, v)
        want = whole.replay_weighted(LIMIT_SEQ, **kw)
        single = pack.replay_weighted(LIMIT_SEQ, voxels=ijk, **kw)
        assert want.leaking_objects == 2 and want.closed_objects == 1
        np.testing.assert_allclose(got.signal[v], want.signal, rtol=0, atol=2 * np.finfo(float).eps)
        np.testing.assert_array_equal(single.signal[0], got.signal[v])
        for plan, ref in zip(got.plans[v][0], want.plans[0]):
            assert plan.statistical.value == pytest.approx(ref.statistical.value, rel=0, abs=2 * np.finfo(float).eps)
            assert plan.counts == pytest.approx(ref.counts, rel=0, abs=1e-12)
        schedule = [[1e-5, 1e-5, 0.0], [1.000000000001e-5, 1.000000000001e-5, 0.0]]
        scheduled = dict(kw, tissue=Tissue(kappa_target=schedule))
        want = whole.replay_weighted(LIMIT_SEQ, **scheduled)
        single = pack.replay_weighted(LIMIT_SEQ, voxels=ijk, **scheduled)
        np.testing.assert_allclose(single.signal[0], want.signal, rtol=0, atol=2 * np.finfo(float).eps)
    with pytest.raises(WeightsRefusal, match=r"^weights_target_outside_declared_range: .*\(0, 1, 0\)"):
        pack.replay_weighted(LIMIT_SEQ, voxels=ijks, **dict(kw, tissue=Tissue(kappa_target=1e-3)))

    opening_sealed = dict(kw, tissue=Tissue(kappa_target=[1e-5, 1e-5, 1e-5]), allow_uncertified=True)
    with pytest.raises(WeightsRefusal, match="^weights_target_outside_declared_range: .*sealed object"):
        pack.replay_weighted(LIMIT_SEQ, voxels=ijks[0], **opening_sealed)


def a_declared_field(monkeypatch, pack, errors):
    """The layout here holds no field: declare one of four modes in two groups, the error of keeping ``j`` of them ``errors[j]``."""
    from dmipy_replay.replay import replay as core

    pack.meta["columnar"]["path_mode_variance"] = [[1.0] * 4] * 12
    monkeypatch.setattr(core, "field_term", lambda *_: core.FieldTerm(B0=3.0, chi_iso=1e-7))
    monkeypatch.setattr(ColumnarPack, "susceptibility_field", "present")
    monkeypatch.setattr(pack, "path_groups", (2, 4), raising=False)
    monkeypatch.setattr(pack, "_mode_errors", lambda *_: np.array(errors))


@pytest.mark.parametrize("asked, tol, stored, how", [(None, None, 2, "planned"), (None, 0.01, 4, "planned"),
                                                    (3, None, 3, "explicit"), (0, None, 0, "explicit")])
def test_a_field_is_planned_first_and_reaches_the_one_call(tmp_path, monkeypatch, asked, tol, stored, how):
    """Only the modes the plan needs are asked of the view, the read takes them all, and the answer says what was left out."""
    pack = ColumnarPack(certified_layout(tmp_path, 0.9))
    ijk = voxels(pack)[0][0]
    real = wcol.walker_signals(pack.view(voxels=[ijk]), LIMIT_SEQ)
    errors = [share * pack.floor for share in (0.5, 0.3, 0.2, 0.1, 0.0)]
    a_declared_field(monkeypatch, pack, errors)
    seen = {}

    class View:
        def _plan_for_read(self, *_, **kw):
            seen["planned"] = kw["modes"]

    def view(**kw):
        seen["held"] = kw["modes"]
        return View()

    def signals(*_, **kw):
        seen["read"] = kw["modes"]
        return real
    monkeypatch.setattr(pack, "view", view)
    monkeypatch.setattr(wcol, "walker_signals", signals)
    got = pack.replay_weighted(LIMIT_SEQ, voxels=ijk, tissue=Tissue(kappa_target=1e-5), v_budget=10.0, weights_tol=0.25,
                               modes=asked, tol=tol)
    assert seen == dict(held=max(stored, 1), planned=stored, read=stored)
    plan = got.read_plan
    assert (plan.modes, plan.modes_stored, plan.mode_error, plan.modes_chosen) == (stored, 4, errors[stored], how)
    assert "path_mode_variance" in plan.mode_variance
    assert asked is not None or (plan.mode_error <= plan.limit == (tol or 0.25) * pack.floor and "per_voxel" in plan.floor_source)


def test_the_modes_are_planned_at_the_whole_susceptibility_and_field(tmp_path, monkeypatch):
    """The error of what is left out grows as the square of field times susceptibility: held to the planner's own rule at the
    stated numbers, and to what the call hands on."""
    from dmipy_replay.replay.planning import mode_tail

    pack = ColumnarPack(certified_layout(tmp_path, 0.9))
    pack.meta["columnar"]["path_mode_variance"] = [[4.0, 2.0, 1.0, 0.5]] * 12
    monkeypatch.setattr(ColumnarPack, "susceptibility_field", "present")
    monkeypatch.setattr(pack, "path_groups", (2, 4), raising=False)
    tissue = Tissue(kappa_target=1e-5, chi_iso=-1e-7, chi_aniso=1.5e-7)
    gate = np.array(LIMIT_SEQ.effective_gate if LIMIT_SEQ.gate is None else LIMIT_SEQ.gate, float)
    assert LIMIT_SEQ.echo_idx == len(gate) - 1                     # nothing after the echo to leave out
    want = mode_tail(gate, LIMIT_SEQ.dt, pack._planning_windows(), 4, np.array([48.0, 24.0, 12.0, 6.0]), 3.0, 2.5e-7)
    got = pack._mode_errors(LIMIT_SEQ, 3.0, tissue)
    assert want[0] > 0
    np.testing.assert_allclose(got, want, rtol=1e-12)
    np.testing.assert_allclose(pack._mode_errors(LIMIT_SEQ, 1.5, tissue), want / 4, rtol=1e-12)

    class Asked(Exception):
        pass

    def asked(waveform, scanner, plain):
        assert (scanner, plain.chi_iso, plain.chi_aniso) == (3.0, -1e-7, 1.5e-7)
        raise Asked
    monkeypatch.setattr(pack, "_mode_errors", asked)
    with pytest.raises(Asked):
        pack.replay_weighted(LIMIT_SEQ, voxels=voxels(pack)[0][0], tissue=tissue, scanner=3.0, v_budget=10.0, weights_tol=0.25,
                             allow_uncertified=True)


def test_several_poses_at_once_read_every_mode(tmp_path, monkeypatch):
    from dmipy_replay.replay.so3 import Distribution

    pack = ColumnarPack(certified_layout(tmp_path, 0.9))
    a_declared_field(monkeypatch, pack, [1.0, 0.0, 0.0, 0.0, 0.0])
    seen = {}

    class Held(Exception):
        pass

    def view(**kw):
        seen.update(kw)
        raise Held
    monkeypatch.setattr(pack, "view", view)
    with pytest.raises(Held):
        pack.replay_weighted(LIMIT_SEQ, voxels=voxels(pack)[0][0], tissue=Tissue(kappa_target=1e-5), v_budget=10.0,
                             weights_tol=0.25, orientation=object.__new__(Distribution), K=1)
    assert seen["modes"] == 4 and seen["K"] is None


def test_many_field_modes_are_refused_by_their_bytes_before_a_row_is_read(tmp_path, monkeypatch):
    import dmipy_replay.replay.columnar as columnar

    pack = ColumnarPack(certified_layout(tmp_path, 0.9))
    n = int(np.diff(pack._columnar_weights.voxel_start)[0])
    kw = dict(voxels=voxels(pack)[0][0], tissue=Tissue(kappa_target=1e-5), v_budget=10.0, weights_tol=0.25, modes=3)
    a_declared_field(monkeypatch, pack, [0.0] * 5)

    class ARowWasRead(Exception):
        pass

    def view(**_):
        raise ARowWasRead
    monkeypatch.setattr(pack, "view", view)
    monkeypatch.setattr(columnar, "WEIGHTED_FIELD_BYTES", n * 3 * 12 * 8)
    with pytest.raises(ARowWasRead):
        pack.replay_weighted(LIMIT_SEQ, **kw)
    monkeypatch.setattr(columnar, "WEIGHTED_FIELD_BYTES", n * 3 * 12 * 8 - 1)
    with pytest.raises(ValueError, match=rf"^weighted_read_large: {n} walkers x 3 field modes x 12 channels x 8 bytes"):
        pack.replay_weighted(LIMIT_SEQ, **kw)
    with pytest.raises(ARowWasRead):
        pack.replay_weighted(LIMIT_SEQ, max_walkers=None, **kw)


@pytest.mark.parametrize("line", ["500000", 0, -3, 2.5, float("nan"), float("inf")])
def test_a_line_that_is_no_number_of_walkers_is_refused_in_a_sentence(tmp_path, line):
    pack = ColumnarPack(certified_layout(tmp_path, 0.9))
    with pytest.raises(ValueError, match="^max_walkers = .*a whole number of walkers, or None"):
        pack.replay_weighted(LIMIT_SEQ, tissue=Tissue(kappa_target=1e-5), v_budget=10.0, weights_tol=0.25, max_walkers=line)


def test_weighted_layout_rejects_empty_voxel_and_missing_column(tmp_path):
    import hashlib

    path = Path(certified_layout(tmp_path, 0.9))
    index_path = path / "index.json"
    weights_path = path / "weights.json"
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["meta"]["fidelity"]["per_voxel"]["grid"]["shape"][1] = 3
    manifest_path.write_text(json.dumps(manifest))
    certificate_path = path / "certificate.json"
    certificate = json.loads(certificate_path.read_text())
    certificate["object_manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    certificate_path.write_text(json.dumps(certificate))

    empty = (0, 2, 0)
    kw = dict(tissue=Tissue(kappa_target=1e-5), v_budget=10.0, weights_tol=0.25)
    with pytest.raises(WeightsRefusal, match=r"^weights_voxel_without_walkers: .*\(0, 2, 0\)"):
        ColumnarPack(str(path)).replay_weighted(LIMIT_SEQ, voxels=empty, **kw)

    index, weights = (json.loads(p.read_text()) for p in (index_path, weights_path))
    end = index["n_rows"]
    index["rows"].append(dict(ijk=list(empty), start=end, end=end))
    weights["voxel_start"].append(end)
    for blocks in weights["blocks"].values():
        for block in blocks:
            for field in ("bytes", "chunks", "bits"):
                block[field].append(block[field][-1])
    index_path.write_text(json.dumps(index))
    weights_path.write_text(json.dumps(weights))
    with pytest.raises(WeightsRefusal, match=r"^weights_voxel_without_walkers: .*\(0, 2, 0\)"):
        ColumnarPack(str(path)).replay_weighted(LIMIT_SEQ, voxels=empty, **kw)

    weights_path.unlink()
    del manifest["meta"]["replay_envelope"][wpack.FLAG]
    manifest_path.write_text(json.dumps(manifest))
    bare = ColumnarPack(str(path))
    with pytest.raises(CodecRefusal, match="^weights_column_absent:"):
        bare.replay_weighted(LIMIT_SEQ, **kw)


def test_a_weighted_layout_authenticates_the_second_distinct_table(tmp_path):
    path = Path(certified_layout(tmp_path, 0.9))
    table = path / "weights" / f"{wpack.rungs_name(1)}.bin"
    data = table.read_bytes()
    table.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    pack = ColumnarPack(str(path))
    with pytest.raises(CodecRefusal, match=r"^weights_rung_table_mismatch: .*wref_rungs_d1: sha256"):
        pack.replay_weighted(LIMIT_SEQ, tissue=Tissue(kappa_target=1e-5), v_budget=10.0, weights_tol=0.25)


def test_permeability_refusal_points_to_a_working_call(tmp_path, layout, weights):
    pack = ColumnarPack(certified_layout(tmp_path, 0.9))
    ijk = voxels(pack)[0][0]
    whole = _whole_file_voxel(tmp_path, layout, weights, 0)
    view = pack.view(voxels=[ijk])
    kw = dict(tissue=Tissue(kappa_target=1e-5), v_budget=10.0, weights_tol=0.25)
    with pytest.raises(CodecRefusal, match=r"^weights_column_absent: .*pack\.replay_weighted"):
        view.replay_weighted(LIMIT_SEQ, **kw)
    for obj, plain in ((whole, whole.replay), (pack, pack.image), (view, view.replay)):
        with pytest.raises(ValueError, match="^read_needs_permeability:") as error:
            plain(LIMIT_SEQ)
        message = str(error.value)
        call = message.split("State one with ")[1].split("(")[0]
        if obj is view:
            assert "This view does not hold weights." in message
            owner, method = call.split(".")
            assert owner == "pack" and "voxels=..." in message
            assert np.isfinite(getattr(pack, method)(LIMIT_SEQ, voxels=ijk, **kw).signal).all()
        else:
            assert np.isfinite(getattr(obj, call)(LIMIT_SEQ, **kw).signal).all()
