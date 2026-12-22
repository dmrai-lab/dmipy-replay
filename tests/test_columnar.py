"""The columnar reader against dmipy-sim's on the same layouts (``data/columnar_reference.json``, recorded at dmipy-sim ``8d7b97f`` and frozen): the plan names
the same bands and bytes, the image is sim's to float64 rounding, a voxel subset reads only its rows, a scanner
class plans its band, and the remote route reads the layout by byte range and refuses a server that ignores it."""
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay import hub
from dmipy_replay.replay.columnar import open_columnar
from columnar_scenarios import seqs, tissue_of

DATA = Path(__file__).parent / "data"
REF = np.load(DATA / "columnar_reference.npz")
INFO = json.loads((DATA / "columnar_reference.json").read_text())
LAYOUTS = sorted(INFO["layouts"])
SEQS = seqs(dr)


@pytest.mark.parametrize("name", LAYOUTS)
def test_the_plan_is_sims(name):
    lay = open_columnar(str(DATA / name))
    assert lay.band_groups == INFO["layouts"][name]["band_groups"]
    for key, seq in SEQS.items():
        for tol in (0.25, 1e-12):
            p = lay.plan(seq, tol=tol)
            assert {k: p[k] for k in ("K", "modes", "rows", "bytes")} == INFO["layouts"][name][f"{key}/plan/{tol:g}"]


def test_a_low_band_acquisition_reads_fewer_bytes():
    lay = open_columnar(str(DATA / "columnar_quant"))
    lean, whole = lay.plan(SEQS["pgse_short"]), lay.plan(SEQS["pgse_short"], tol=1e-12)
    assert lean["K"] < whole["K"] == lay.K and lean["bytes"] < whole["bytes"]


def test_a_plan_on_the_layouts_own_floor_states_no_floor_or_events_keys():
    """A layout that states its per-voxel floor and stores no events stream is planned as it states: the plan carries
    no ``floor``/``floor_source`` (only a caller's ``floor=`` is recorded) and no ``events_*`` keys."""
    lay = open_columnar(str(DATA / "columnar_quant"))
    p = lay.plan(SEQS["pgse_short"])
    assert not {"floor", "floor_source", "events_bytes", "events_bytes_source"} & set(p)
    q = lay.plan(SEQS["pgse_short"], floor=lay.floor)
    assert q["floor"] == lay.floor and q["floor_source"] == "floor= (the caller's)"
    assert {k: q[k] for k in p} == p


@pytest.mark.parametrize("name", LAYOUTS)
@pytest.mark.parametrize("key", sorted(SEQS))
def test_the_image_is_sims(name, key):
    lay = open_columnar(str(DATA / name))
    S, floor, plan = lay.image(SEQS[key], tol=1e-12)
    np.testing.assert_allclose(S, REF[f"{name}/{key}/S"], rtol=1e-12, atol=1e-15)
    np.testing.assert_array_equal(floor, REF[f"{name}/{key}/floor"])
    S2, _, _ = lay.image(SEQS[key], settings=[(None, None), (tissue_of(dr, lay.meta), 3.0)], tol=1e-12)
    np.testing.assert_allclose(S2, REF[f"{name}/{key}/settings"], rtol=1e-12, atol=1e-15)


def test_a_voxel_subset_reads_only_its_rows():
    lay = open_columnar(str(DATA / "columnar_quant"))
    seq = SEQS["pgse_short"]
    whole, _, _ = lay.image(seq, tol=1e-12)
    part, _, plan = lay.image(seq, voxels=[(0, 0, 0)], tol=1e-12)
    assert plan["rows"] == sum(e - s for s, e in lay.rows_of([(0, 0, 0)])) < lay.n_rows
    np.testing.assert_allclose(part[0, 0, 0], whole[0, 0, 0], rtol=1e-12)
    assert np.isnan(part[1, 0, 0]).all()


@pytest.fixture
def stated_error_layout():
    root = DATA / "columnar_quant"
    assert hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest() == (
        "a3c1ec181fd73c8770daa910e9ccf2df93f2f9d8f8e72c8d0b929f5d971d2c69"
    )
    return open_columnar(str(root))


def test_stated_error_is_compared_to_this_reads_noise(stated_error_layout):
    layout = stated_error_layout
    layout.fidelity.update(err_max=0.045, sequence={"family": "PGSE", "settings": {"pulse duration": "0.6 ms"}})
    cell = layout.view()
    voxel = layout.view(voxels=[(0, 0, 0)])
    result = cell.replay(SEQS["pgse_short"], estimator="naive")
    one_voxel = voxel.replay(SEQS["pgse_short"], estimator="naive")
    assert result.se.max() < result.stated_error == one_voxel.stated_error < one_voxel.se.min()
    assert cell.stated_floor == layout.stated_floor == 0.148182
    assert "stated systematic error=0.045" in str(layout)
    assert "stated floor=0.148182" in repr(cell)
    assert "is larger than the statistical error of 3 of 3 values" in str(result)
    assert "is larger than this value's statistical error" in repr(result[:1])
    assert "Other sequences may do better or worse." in str(result)
    assert "is larger" not in str(one_voxel)


def test_stated_error_sentence_quotes_the_error_not_the_floor(stated_error_layout):
    layout = stated_error_layout
    layout.fidelity.update(err_max=0.045, sequence={"family": "PGSE", "settings": {"pulse duration": "0.6 ms"}})
    result = layout.view().replay(SEQS["pgse_short"], estimator="naive")
    expected = ("The systematic error stated for this pack (4.5e-2, measured at PGSE (pulse duration = 0.6 ms)) "
                "is larger than the statistical error of 3 of 3 values (smallest: 3.39e-2).")
    assert expected in str(result)
    assert expected in repr(pickle.loads(pickle.dumps(result)))


def test_image_reports_the_voxel_count_using_each_voxels_se(stated_error_layout):
    layout = stated_error_layout
    layout.fidelity["err_max"] = 0.066
    seq = SEQS["pgse_short"]
    signal, floor, _ = layout.image(seq)
    for voxel in np.ndindex(layout.grid.shape):
        separate = layout.view(voxels=[voxel]).replay(seq, estimator="naive", tol=None, K=signal.plan["K"])
        np.testing.assert_allclose(signal.se[voxel], separate.se)
    assert signal.stated_error == 0.066
    assert signal.stated_error < floor.min()
    assert "sequence not stated" in str(signal)
    assert "statistical error in 1 of 4 voxels" in str(signal)
    subset, _, _ = layout.image(seq, voxels=[(0, 0, 0)])
    assert np.isnan(subset.se[1, 1, 0]).all()
    assert "is larger" not in str(subset)


def test_an_envelope_plans_its_band():
    lay = open_columnar(str(DATA / "columnar_quant"))
    for scanner in ("prisma", "connectome_2"):
        env = dr.envelope_of(scanner)
        need = env.mode_count(lay.T_window)
        if need > lay.K:
            with pytest.raises(ValueError, match="narrower band"):
                lay.plan_for_envelope(env)
        else:
            p = lay.plan_for_envelope(env)
            assert p["K"] == min(g for g in lay.band_groups if g >= need)
    with pytest.raises(TypeError, match="takes an Envelope"):
        lay.plan_for_envelope("prisma")


@pytest.fixture
def remote(server, monkeypatch):
    """``hf://fixture/local/<layout>`` served by byte range from ``tests/data``."""
    monkeypatch.setattr(hub, "revision_of", lambda repo, revision="main": "pinned")
    monkeypatch.setattr(hub, "_resolve_url", lambda repo, path, revision: f"{server}/{path}")
    return "hf://fixture/local/columnar_quant"


def test_the_remote_layout_reads_by_range(remote):
    lay = open_columnar(remote)
    seq = SEQS["pgse_short"]
    S, _, plan = lay.image(seq, tol=1e-12)
    np.testing.assert_allclose(S, REF["columnar_quant/pgse_short/S"], rtol=1e-12, atol=1e-15)
    assert plan["bytes_read"] > 0 and lay.src.revision == "pinned"


def test_a_server_that_ignores_the_range_is_refused(monkeypatch):
    """A 200 with the whole file to a range request is retried and then refused, never sliced."""
    import functools
    import http.server
    import threading
    from conftest import _Range
    from dmipy_replay.replay import columnar

    class Whole(_Range):
        def do_GET(self):
            if self.headers.get("Range") and not self.path.endswith(".json"):
                del self.headers["Range"]
            super().do_GET()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Whole, directory=str(DATA)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        monkeypatch.setattr(hub, "revision_of", lambda repo, revision="main": "pinned")
        monkeypatch.setattr(hub, "_resolve_url", lambda repo, path, revision: f"{url}/{path}")
        monkeypatch.setattr(columnar, "RETRIES", 2)
        monkeypatch.setattr(columnar.time, "sleep", lambda s: None)
        lay = open_columnar("hf://fixture/local/columnar_quant")
        with pytest.raises(IOError, match="status 200 to a range request"):
            lay.view(K=4)
    finally:
        srv.shutdown()


@pytest.mark.parametrize("name", LAYOUTS)
@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("study", [False, True], ids=["sequence", "study"])
def test_image_chunk_rows_preserve_signal_and_floor_bytes(name, backend, study):
    if backend == "jax":
        pytest.importorskip("jax")
    lay = open_columnar(str(DATA / name))
    tissue = tissue_of(dr, lay.meta)
    if study:
        seq = dr.Study(dr.StudyProtocol([dr.Acquisition(seq) for seq in SEQS.values()]),
                       tissues=(None, tissue), scanners=(None,))
        kw = {}
    else:
        seq = list(SEQS.values())
        kw = {"settings": [(None, None), (tissue, 3.0)]}
    signal, floor, _ = lay.image(seq, chunk_rows=2_000_000, backend=backend, **kw)
    if study:
        np.testing.assert_array_equal(signal.se.max(axis=-1), floor)
    for chunk_rows in (1, 7, 500_000):
        progress = []
        actual, actual_floor, _ = lay.image(seq, chunk_rows=chunk_rows, backend=backend,
                                            progress=lambda rows, *_: progress.append(rows), **kw)
        assert len(progress) == (len(lay.index["rows"]) if chunk_rows <= 7 else 1)
        assert actual.tobytes() == signal.tobytes(), chunk_rows
        assert actual_floor.tobytes() == floor.tobytes(), chunk_rows


def test_image_memory_budget_limits_traced_peak(tmp_path, monkeypatch):
    from hashlib import sha256
    import tracemalloc

    from dmipy_replay.replay.replay import ReplayPack

    source = DATA / "columnar_float"
    manifest = json.loads((source / "manifest.json").read_text())
    index = json.loads((source / "index.json").read_text())
    repeats = 12
    index["n_rows"] *= repeats
    for row in index["rows"]:
        row["start"] *= repeats
        row["end"] *= repeats
    (tmp_path / "index.json").write_text(json.dumps(index))

    for name, col in manifest["columns"].items():
        part, = col["parts"]
        raw = (source / part["file"]).read_bytes()
        if col["per_row"]:
            rows = col["shape"][0]
            values = np.frombuffer(raw, dtype=np.dtype(col["dtype"]), offset=part["data_offset"])
            raw = np.repeat(values.reshape(col["shape"]), repeats, axis=0).tobytes()
            col["shape"][0] *= repeats
            part.update(rows=[0, rows * repeats], data_offset=0, nbytes=len(raw))
        part["file"] = name + ".bin"
        (tmp_path / part["file"]).write_bytes(raw)
    # This extra row-leading tensor isolates the cost of fetching wide rows.
    width = 8192
    nbytes = index["n_rows"] * width
    with (tmp_path / "wide.bin").open("wb") as file:
        file.truncate(nbytes)
    manifest["columns"]["wide"] = dict(dtype="uint8", shape=[index["n_rows"], width], per_row=True,
                                       file="wide.bin", data_offset=0, nbytes=nbytes)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))

    pack = open_columnar(str(tmp_path))
    seq = SEQS["pgse_short"]
    weight_digests = []
    walker_phases = ReplayPack.walker_phases

    def track_weights(self, *args, **kwargs):
        w, ew, phi = walker_phases(self, *args, **kwargs)
        weight_digests.append((sha256(w.tobytes()).digest(), sha256(ew.tobytes()).digest()))
        return w, ew, phi

    monkeypatch.setattr(ReplayPack, "walker_phases", track_weights)

    def image(**kwargs):
        groups = []
        weight_digests.clear()
        tracemalloc.start()
        try:
            signal, floor, plan = pack.image(seq, progress=lambda rows, *_: groups.append(rows), **kwargs)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        # The observed I/O and timing describe this run's fetches.
        planned = {k: v for k, v in plan.items() if k not in ("bytes_read", "requests", "seconds")}
        return peak, groups, (signal.tobytes(), floor.tobytes(), tuple(weight_digests), planned)

    budget = 64_000_000
    small, many_groups, expected = image(memory_budget_bytes=budget)
    large, one_group, actual = image(memory_budget_bytes=640_000_000)
    assert small < budget, (small, budget)
    assert large > small, (small, large)
    assert len(many_groups) > len(one_group) == 1
    assert actual == expected
    _, override_groups, override = image(memory_budget_bytes=budget, chunk_rows=2_000_000)
    assert override_groups == one_group
    assert override == expected


def test_study_image_uses_the_budget():
    pack = open_columnar(str(DATA / "columnar_float"))
    study = dr.Study(dr.StudyProtocol([dr.Acquisition(SEQS["pgse_short"])]))
    groups = []
    signal, floor, _ = pack.image(study, memory_budget_bytes=1, progress=lambda rows, *_: groups.append(rows))
    assert len(groups) == len(pack.index["rows"])
    want_signal, want_floor, _ = pack.image_study(study, chunk_rows=2_000_000)
    assert signal.tobytes() == want_signal.tobytes()
    assert floor.tobytes() == want_floor.tobytes()
