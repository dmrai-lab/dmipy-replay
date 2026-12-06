"""The columnar reader on a shard-set layout (``data/shard_set``, written by dmipy-sim's ``consolidate_shard_set`` with
``tools/make_shard_set_fixture.py`` and frozen): three shards of one walk with an events stream (``bound_events_*``,
the MT binding), sorted by voxel and sub-cell, the default fidelity (no per-voxel floor, named under ``fidelity.absent``)
and index rows that state no pool. A voxel's view carries that voxel's events and no other's, record for record the
shards' own, with their offsets from 0; it reads that voxel's rows and records and the scale tables, no more; a range
that starts between the index's edges is read from the counts; ``pools=`` keeps a pool's rows of a voxel the index
does not split by pool; the absent floor is None and named, planning is refused by name
(``plan_needs_voxel_floor``) unless the caller states a floor, recorded as the caller's, and a view that plans
nothing still reads."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay import read_rpk
from dmipy_replay.phantom.partition import start_voxels
from dmipy_replay.replay.columnar import open_columnar
from dmipy_replay.replay.compression import occupancy_events
from dmipy_replay.replay.container import read_safetensors
from dmipy_replay.replay.study import Acquisition, Study, StudyProtocol

DATA = Path(__file__).parent / "data" / "shard_set"
LAYOUT = DATA / "layout"
STREAM = "bound"
RECORDS = (f"{STREAM}_events_t", f"{STREAM}_events_label")


def _voxel_floor(lay):
    """A caller's per-voxel floor for this layout, which states none: ``1 / sqrt(n)`` of its fewest-walker voxel."""
    return 1.0 / np.sqrt(min(r["end"] - r["start"] for r in lay.index["rows"]))


@pytest.fixture(scope="module")
def lay():
    return open_columnar(str(LAYOUT), allow_uncertified=True)


@pytest.fixture
def periodic_layout(tmp_path, lay):
    """Reuse the writer's shard-set fixture, storing a periodic image of the first start in each y part."""
    path = tmp_path / "layout"
    shutil.copytree(LAYOUT, path)
    domain = lay.meta["substrate"]["domain"]
    period = domain["box_max"][1] - domain["box_min"][1]
    for part in lay.columns["pos_y_ends"]["parts"]:
        file = path / part["file"]
        arrays, _ = read_safetensors(file)
        ends = arrays["pos_y_ends"]
        ends[0, 0] += 2 * period  # r(0); the second column stores r(T) - r(0)
        with file.open("r+b") as f:
            f.seek(part["data_offset"])
            f.write(ends.tobytes())
    return open_columnar(str(path), allow_uncertified=True)


@pytest.fixture(scope="module")
def shards():
    return [read_rpk(str(DATA / "shards" / f"shard-{i}.rpk"), allow_uncertified=True) for i in range(3)]


def _shard_events(shards, rs, name):
    """The records of stream ``name`` of the walkers ``rs`` ``(n, 2)`` (shard, index), from the shards, in that order."""
    out = []
    for s, i in rs:
        off = np.asarray(shards[s].arrays[f"{STREAM}_events_offsets"], np.int64)
        out.append(np.asarray(shards[s].arrays[name])[off[i]:off[i + 1]])
    return np.concatenate(out)


def _shard_counts(shards, rs):
    return np.array([int(np.diff(np.asarray(shards[s].arrays[f"{STREAM}_events_offsets"], np.int64))[i]) for s, i in rs])


def _hold_events(view, shards):
    """The view's events stream is its walkers' own records, in its row order, offsets from 0."""
    rs = view.arrays["row_source"].astype(np.int64)
    off = view.arrays[f"{STREAM}_events_offsets"]
    assert off.dtype == np.int64 and off.shape == (view.n_walkers + 1,) and off[0] == 0
    np.testing.assert_array_equal(np.diff(off), _shard_counts(shards, rs))
    for name in RECORDS:
        got = view.arrays[name]
        assert got.dtype == np.asarray(shards[0].arrays[name]).dtype and len(got) == off[-1]
        assert got.tobytes() == _shard_events(shards, rs, name).tobytes(), name
    assert f"{STREAM}_events_count" not in view.arrays


def test_a_voxels_view_carries_only_its_events_with_their_offsets(lay, shards):
    index = json.loads((LAYOUT / "index.json").read_text())
    assert all("pool" not in r for r in index["rows"]) and all(STREAM in r["events"] for r in index["rows"])
    total = 0
    for r in index["rows"]:
        v = lay.view(voxels=[tuple(r["ijk"])])
        assert v.n_walkers == r["end"] - r["start"]
        _hold_events(v, shards)
        assert len(v.arrays[RECORDS[0]]) == r["events"][STREAM][-1] - r["events"][STREAM][0]   # the index's own count
        start, ev = occupancy_events(v.arrays, {"name": STREAM, "kind": "events"})              # a pack reads it as its own
        assert len(start) == v.n_walkers
        total += len(v.arrays[RECORDS[0]])
    assert total == lay.columns[RECORDS[0]]["shape"][0]


def test_a_voxels_view_reads_its_rows_records_and_the_tables_only(lay):
    """The bytes a view reads are its plan's -- per-row columns over its rows, its records from the index's offsets --
    and the scale tables every view reads whole; the other voxels' records are not read."""
    seq = dr.set_b(dr.pgse([[1, 0, 0]], 0.3e-3, 0.9e-3, gradient_strengths=0.2, n_t=161, slew_rate=np.inf, TE=1.9e-3), [1e9])
    tables = sum(c["parts"][0]["nbytes"] for n, c in lay.columns.items()                 # the contact tier's: not asked for
                 if not c["per_row"] and "count" not in c and n != "blt_band_scale")
    rec_bytes = sum(np.dtype(lay.columns[n]["dtype"]).itemsize for n in RECORDS)
    for r in lay.index["rows"]:
        ijk = tuple(r["ijk"])
        plan = lay.plan(seq, voxels=[ijk], floor=_voxel_floor(lay))
        assert plan["events_bytes"] == (r["events"][STREAM][-1] - r["events"][STREAM][0]) * rec_bytes
        assert plan["events_bytes_source"] == "index.rows[*].events"
        lay.src.bytes_read = lay.src.requests = 0
        lay.view(K=plan["K"], voxels=[ijk])
        assert lay.src.bytes_read == plan["bytes"] + tables
        assert lay.src.bytes_read < sum(p["nbytes"] for c in lay.columns.values() for p in c["parts"])


def test_a_range_between_the_index_edges_reads_its_records_from_the_counts(lay, shards):
    r = lay.index["rows"][1]
    s, e = r["sub"][1] + 1, r["sub"][3] - 1                                   # inside the second and the fourth sub-cells
    assert s not in r["sub"] and e not in r["sub"]
    v = lay.view(ranges=[(s, e), (lay.index["rows"][3]["start"] + 2, lay.index["rows"][3]["end"])])
    assert v.n_walkers == (e - s) + lay.index["rows"][3]["end"] - lay.index["rows"][3]["start"] - 2
    _hold_events(v, shards)


def test_pools_keep_their_rows_where_the_index_states_no_pool(lay, shards):
    seen = 0
    for r in lay.index["rows"]:
        ijk = tuple(r["ijk"])
        whole = lay.view(voxels=[ijk])
        pools = np.asarray(whole.arrays["comp_static"]).astype(np.int64)
        for p in np.unique(pools):
            v = lay.view(voxels=[ijk], pools=[int(p)])
            assert v.n_walkers == int((pools == p).sum()) and (np.asarray(v.arrays["comp_static"]) == p).all()
            np.testing.assert_array_equal(v.arrays["row_source"], whole.arrays["row_source"][pools == p])
            _hold_events(v, shards)
            seen += v.n_walkers
    assert seen == lay.n_rows
    assert lay.rows_of(pools=[0]) == [(0, lay.n_rows)]                       # a pool-less row is its voxel's whole range


def _seq():
    return dr.set_b(dr.pgse([[1, 0, 0]], 0.3e-3, 0.9e-3, gradient_strengths=0.2, n_t=161, slew_rate=np.inf, TE=1.9e-3), [1e9])


def test_the_absent_per_voxel_floor_is_none_and_named(lay):
    fid = lay.meta["fidelity"]
    assert "floor_median" not in fid["per_voxel"] and fid["floor_max"] > 0
    assert lay.floor is None and lay.floor_absent["key"] == "per_voxel.floor_median" and lay.floor_absent["reason"]


def test_planning_without_a_per_voxel_floor_is_refused_by_name(lay):
    seq = _seq()
    for call in (lambda: lay.plan(seq), lambda: lay.bands_for(seq), lambda: lay.planning_floor(),
                 lambda: lay.truncation_budget, lambda: lay.image(seq)):
        with pytest.raises(ValueError, match="plan_needs_voxel_floor"):
            call()



def test_envelope_planning_requires_and_labels_a_caller_floor(lay):
    from dataclasses import replace

    envelope = replace(dr.Envelope.from_header(lay.meta), band_hz=1)
    with pytest.raises(ValueError, match="^plan_needs_voxel_floor:"):
        lay.plan_for_envelope(envelope)
    with pytest.raises(ValueError, match="positive, finite"):
        lay.plan_for_envelope(envelope, floor=0)
    floor = _voxel_floor(lay)
    plan = lay.plan_for_envelope(envelope, floor=floor)
    assert plan["floor"] == floor
    assert plan["floor_source"] == "floor= (the caller's)"
    assert plan["uncertified"] == "uncertified pack"


def test_planning_with_a_caller_stated_floor_records_it_as_the_callers(lay):
    seq, fid = _seq(), lay.meta["fidelity"]
    stated = _voxel_floor(lay)
    assert stated > fid["floor_max"]                                      # a voxel's floor is larger than a shard's
    plan = lay.plan(seq, floor=stated)
    assert plan["floor"] == stated and plan["floor_source"] == "floor= (the caller's)"
    assert plan["K"] in lay.band_groups and plan["band_error"] <= 0.25 * stated
    b = lay.truncation_budget_for(stated)
    assert b["budget"] == stated and b["cap_source"] == "floor= (the caller's)"
    S, vol, iplan = lay.image(seq, floor=stated)
    assert np.isfinite(S).all() and np.isnan(vol).all()                   # no voxel's floor is stated: none is zero
    assert iplan["floor"] == stated and iplan["floor_source"] == "floor= (the caller's)"
    with pytest.raises(ValueError, match="positive, finite"):
        lay.plan(seq, floor=0.0)


@pytest.mark.parametrize("kind", ["image", "study", "subset"])
def test_periodic_image_uses_the_index_for_every_row(periodic_layout, monkeypatch, kind):
    layout = periodic_layout
    seq, floor = _seq(), _voxel_floor(layout)
    voxels = [tuple(row["ijk"]) for row in layout.index["rows"]]
    selected = voxels[::3] if kind == "subset" else voxels
    plan = layout.plan(seq, floor=floor)
    reference = np.full(layout.grid.shape + (seq.G_eff.shape[0],), np.nan)
    expected_rows = []
    outside = 0
    for voxel in selected:
        pk = layout.view(voxels=[voxel], K=plan["K"], modes=plan["modes"], contact=plan["contact"])
        expected_rows.extend(pk.arrays["row_source"])
        outside += np.count_nonzero(~layout.grid.bin(pk.r0)[1])
        wrapped = start_voxels(pk.r0, pk.meta["substrate"]["domain"], layout.grid)
        np.testing.assert_array_equal(wrapped, np.ravel_multi_index(voxel, layout.grid.shape))
        w, ew, phase = pk.walker_phases(seq, tol=None)
        terms = np.exp(1j * np.asarray(phase, np.float64)) * np.asarray(ew, np.float64)[:, None]
        pools = pk.arrays["comp_static"]
        num = np.zeros(terms.shape[1], dtype=complex)
        den = 0.0
        for pool in sorted(set(pools)):
            keep = pools == pool
            num += np.add.reduceat(terms[keep], [0], axis=0)[0]
            den += np.add.reduceat(w[keep], [0])[0]
        reference[voxel] = np.abs(num / den)
    assert outside > 0

    read_rows = []
    original_view = layout.view

    def track_view(**kwargs):
        pk = original_view(**kwargs)
        read_rows.extend(pk.arrays["row_source"])
        return pk

    monkeypatch.setattr(layout, "view", track_view)
    if kind == "study":
        study = Study(StudyProtocol([Acquisition(seq)]))
        actual, split_floor, plan = layout.image_study(study, floor=floor, chunk_rows=48)
        # Study uses two separate sums per voxel for the split-half floor.
        np.testing.assert_allclose(actual[0], reference, rtol=0, atol=1e-15)
        assert np.isfinite(split_floor).all()
    else:
        actual, _, plan = layout.image(seq, floor=floor, voxels=selected, chunk_rows=48)
        assert actual.tobytes() == reference.tobytes()
    np.testing.assert_array_equal(read_rows, expected_rows)
    assert plan["rows"] == len(expected_rows) == len(set(map(tuple, read_rows)))
    if kind != "subset":
        assert plan["rows"] == layout.n_rows


def test_a_view_with_no_planning_opens_and_reads_without_a_floor(lay, shards):
    v = lay.view()                                                        # every stored band, no field modes stored
    assert lay.path_groups == [] and v.n_walkers == lay.n_rows and int(v.meta["compression"]["K"]) == lay.band_groups[-1]
    _hold_events(v, shards)
    for r in lay.index["rows"]:
        assert lay.view(voxels=[tuple(r["ijk"])]).n_walkers == r["end"] - r["start"]


def test_a_floor_neither_stated_nor_named_absent_is_refused(tmp_path):
    shutil.copytree(LAYOUT, tmp_path / "layout")
    m = json.loads((tmp_path / "layout" / "manifest.json").read_text())
    m["meta"]["fidelity"].pop("absent")
    (tmp_path / "layout" / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="floor_median and does not list it under fidelity.absent"):
        open_columnar(str(tmp_path / "layout"), allow_uncertified=True)
