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
    is under ``/pinned/``; (b) the only GETs without a Range are the three JSON files; (c) every ranged GET lies inside a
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
    assert whole == ["index.json", "manifest.json", "weights.json"]                                     # (b)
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
