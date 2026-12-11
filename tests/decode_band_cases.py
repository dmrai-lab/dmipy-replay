"""Decode every certified column and weighted read the fixtures allow, and save each array (a helper of
``test_decode_cross_setting_band.py``; run in a fresh process per environment setting by ``decode_band_matrix.py``).

    python tests/decode_band_cases.py OUT.npz SCRATCH_DIR

Every saved key is ``<route>/<case>/<array>``. The array is one of ``log_w``, ``bound``, ``qexp``, ``delta``,
``v_walkers``, ``v_raw``, ``v_w``, or ``served/...`` (a value the reader hands the user: an image ``S``, a weighted
signal, a plan's value, floor or terms). A read the reader refuses is saved as ``.../refused`` (the refusal's bytes),
so a refusal that appears or disappears under a setting shows as a difference. ``_meta/env`` holds what the process
actually ran with: numpy's enabled dispatch targets and each BLAS pool's core and thread count. Nothing is written to
the fixtures; only OUT and a certified copy of one layout inside SCRATCH_DIR are written.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import dmipy_replay as dr                                                           # noqa: E402
from dmipy_replay.replay.columnar import ColumnarPack, ColumnSource, open_columnar  # noqa: E402
from dmipy_replay.replay.container import read_safetensors                         # noqa: E402
from dmipy_replay.replay.weights import column as wc                                # noqa: E402
from dmipy_replay.replay.weights import columnar as wcol                            # noqa: E402
from dmipy_replay.replay.weights import pack as wpack                               # noqa: E402
from dmipy_replay.replay.weights import reader as wr                                # noqa: E402
from dmipy_replay.replay.weights.read import WeightsColumn, target_table            # noqa: E402
from dmipy_replay.spec.tissue import Tissue                                         # noqa: E402

DATA = HERE / "data"
WC = DATA / "weights_columnar"
WC_DURATIONS = [1.0e-3, 2.0e-3]
WC_TARGETS = [0.0, 0.005, 0.01, 0.03, 0.05, [0.02, 0.01, 0.0], [0.04, 0.0, 0.0], [[0.01, 0.02, 0.0], [0.03, 0.0, 0.0]]]
WEIGHT_FIELDS = ("log_w", "bound", "qexp", "delta", "v_walkers", "v_raw")


def _refused(exc):
    return np.frombuffer(f"{type(exc).__name__}: {exc}"[:120].encode(), np.uint8)


def _plan_values(prefix, plans, out):
    """The served numbers of (real, imag) plan pairs: value, floor, the raw variance and every term's size."""
    flat = [p for pair in plans for p in (pair if isinstance(pair, tuple) else (pair,))]
    out[f"{prefix}/served/plan_value"] = np.array([p.value for p in flat], np.float64)
    out[f"{prefix}/served/plan_floor"] = np.array([p.floor for p in flat], np.float64)
    out[f"{prefix}/served/plan_v_raw"] = np.array([p.v_raw for p in flat], np.float64)
    out[f"{prefix}/served/plan_terms"] = np.array([t.value if t.value is not None else np.nan
                                                   for p in flat for t in (p.statistical,) + tuple(p.terms)],
                                                  np.float64)


def columnar_images(out, scratch):
    """The certified columnar images (``columnar_float``, ``columnar_quant``): S and its floor, with and without settings."""
    from columnar_scenarios import seqs, tissue_of
    for name in ("columnar_float", "columnar_quant"):
        lay = open_columnar(str(DATA / name))
        for key, seq in sorted(seqs(dr).items()):
            img, floor, _ = lay.image(seq, tol=1e-12)
            out[f"columnar_image/{name}/{key}/served/S"] = np.asarray(img)
            out[f"columnar_image/{name}/{key}/served/floor"] = np.asarray(floor, np.float64)
            img2, _, _ = lay.image(seq, settings=[(None, None), (tissue_of(dr, lay.meta), 3.0)], tol=1e-12)
            out[f"columnar_image/{name}/{key}/served/S_settings"] = np.asarray(img2)


def _shard_columns(weights):
    files = wcol._TableFiles(weights.src, weights.files)
    by_digest = {dig: files.rungs(wpack.rungs_name(i)) for i, (dig, _) in enumerate(wpack.stored_tables(weights.stored))}
    cols = []
    for i in range(3):
        path = WC / "shards" / f"shard-{i}.rpk"
        p = dr.read_rpk(str(path), allow_uncertified=True)
        st, _ = read_safetensors(path)
        t = {k: v for k, v in dict(st).items() if wpack.is_column_tensor(k)}
        blk = p.meta["compression"]["channels"][wpack.CHANNEL]
        t.update({wpack.rungs_name(j): by_digest[dig] for j, (dig, _) in enumerate(wpack.stored_tables(blk["header"]))})
        cols.append(wpack.pack_column(p.meta, wpack.ArraySource(t)))
    return cols


def _certified_copy(scratch):
    """A copy of the weights_columnar layout whose certificate states the object's manifest SHA-256 and a per-voxel
    limit, so a weighted read of a voxel's view is served (the fixture's certificate states no limit, by design)."""
    dst = Path(scratch) / "wc_certified" / "layout"
    if not (dst / "manifest.json").exists():
        shutil.copytree(WC / "layout", dst)
        sha = hashlib.sha256((dst / "manifest.json").read_bytes()).hexdigest()
        (dst / "certificate.json").write_text(json.dumps({"object_manifest_sha256": sha, "figures": {"sd_limit": 1.0}}))
    return dst


def weights_columnar(out, scratch):
    """``weights_columnar``: every voxel x target x both durations by byte range, each shard's route, the multi-target
    finish, and a composed weighted read of each voxel's view of a certified copy."""
    layout = ColumnarPack(str(WC / "layout"))
    weights = wcol.ColumnarWeights(ColumnSource(str(WC / "layout")))
    cols = _shard_columns(weights)
    col = cols[0]
    vox = [tuple(r["ijk"]) for r in layout.index["rows"]]
    for ti, target in enumerate(WC_TARGETS):
        table = target_table(target, col.n_bands, col.n_objects)
        for v, ijk in enumerate(vox):
            got = weights.read_horizons(ijk, table, WC_DURATIONS)
            for f in WEIGHT_FIELDS:
                out[f"weights_columnar/vox{v}_t{ti}/{f}"] = np.asarray(getattr(got, f))
        for s, c in enumerate(cols):
            got = c.read_horizons(table, WC_DURATIONS, walker_moments=True)
            for f in WEIGHT_FIELDS:
                out[f"weights_shard/s{s}_t{ti}/{f}"] = np.asarray(getattr(got, f))
    targets = [target_table(t, col.n_bands, col.n_objects) for t in WC_TARGETS[5:7]]
    got = weights.finish_horizons(vox, targets, WC_DURATIONS)
    for f in ("log_w", "bound", "qexp", "delta", "v_w"):
        out[f"weights_columnar_finish/all/{f}"] = np.asarray(getattr(got, f))
    _composed_voxel_reads(str(_certified_copy(scratch)), out)


def _composed_voxel_reads(uri, out):
    """``open_weights`` + ``walker_signals`` + ``voxel_plans`` per voxel and target, the floor held to ``floor_max_for``."""
    from dmipy_replay.replay.replay import _duration
    from dmipy_replay.replay.weights.read import voxel_plans
    seq = dr.pgse([[1, 0, 0]], 0.3e-3, 0.9e-3, gradient_strengths=0.2, n_t=161, slew_rate=np.inf, TE=1.9e-3)
    cp = ColumnarPack(uri)
    limit, source = cp.floor_max_for(None)
    cw = wcol.open_weights(uri)
    probe = cw._probe()
    for v, r in enumerate(cp.index["rows"]):
        ijk = tuple(r["ijk"])
        w, ew, E = wcol.walker_signals(cp.view(voxels=[ijk]), seq)
        x = (np.asarray(ew)[:, None] * np.asarray(E))[:, 0]
        for ti, target in enumerate(WC_TARGETS):
            key = f"weights_columnar_voxel_read/vox{v}_t{ti}"
            wh = cw.read_horizons([ijk], target_table(target, probe.n_bands, probe.n_objects), [_duration(seq)])
            out[f"{key}/log_w"] = np.asarray(wh.log_w[0])
            out[f"{key}/bound"] = np.asarray(wh.bound[0])
            try:
                plans = tuple(voxel_plans(xp, np.asarray(w, np.float64), wh.log_w[0], wh.bound[0], wh.qexp[0],
                                          wh.v_raw_groups[0], np.zeros(len(x), np.int64), 1, v_budget=10.0, tol=0.25,
                                          n_modes=wh.n_modes, floor_max=limit, floor_max_source=source)[0]
                              for xp in (x.real, x.imag))
            except ValueError as exc:                                       # a refusal is a result, compared too
                out[f"{key}/refused"] = _refused(exc)
                continue
            _plan_values(key, [plans], out)


KAPPA_REF = 0.025 * 2e-9 / 1e-6


def permeable_replay_weighted(out, scratch):
    """``replay_weighted`` and ``replay_weighted_voxels`` on the permeable pack's own column, at several targets."""
    from dmipy_replay.replay.weights.read import replay_weighted_voxels
    pack = dr.read_rpk(str(DATA / "weights" / "permeable_weights.rpk"), allow_uncertified=True)
    seq = dr.pgse([[1, 0, 0], [0, 0, 1]], 0.006, 0.02, bvalues=[1e9, 3e9])
    for ki, f in enumerate((1.0, 0.6, 1.5, 2.0)):
        kappa = KAPPA_REF * f
        try:
            r = pack.replay_weighted(seq, tissue=Tissue(kappa_target=kappa), v_budget=8.0, weights_tol=0.25,
                                     complex_signal=True)
        except ValueError as exc:
            out[f"replay_weighted/k{ki}/refused"] = _refused(exc)
            continue
        out[f"replay_weighted/k{ki}/served/signal"] = np.asarray(r.signal)
        for name in ("log_w", "bound", "qexp"):
            out[f"replay_weighted/k{ki}/{name}"] = np.asarray(getattr(r.weights, name))
        _plan_values(f"replay_weighted/k{ki}", r.plans, out)
        voxel = (np.arange(pack.n_walkers) * 7919) % 4
        try:
            rv = replay_weighted_voxels(pack, seq, voxel, n_voxels=4, tissue=Tissue(kappa_target=kappa), v_budget=8.0,
                                        weights_tol=0.25, complex_signal=True, tol=0.25)
        except ValueError as exc:
            out[f"replay_weighted_voxels/k{ki}/refused"] = _refused(exc)
            continue
        out[f"replay_weighted_voxels/k{ki}/served/signal"] = np.asarray(rv.signal)
        out[f"replay_weighted_voxels/k{ki}/served/weight_sum"] = np.asarray(rv.weight_sum, np.float64)
        out[f"replay_weighted_voxels/k{ki}/served/ess_floor"] = np.asarray(rv.ess_floor, np.float64)
        _plan_values(f"replay_weighted_voxels/k{ki}", [p for vp in rv.plans for p in vp], out)


def read_columns(out, scratch):
    """``read_column`` and ``log_weight_column`` on every mixture column x target, at the level the read takes."""
    ref = dict(np.load(DATA / "weights" / "mixture_targets.npz", allow_pickle=False))
    for name in ("one", "pw", "po", "pooled"):
        enc = wc.load(DATA / "weights" / f"mix_{name}.npz")
        for tg in ("seg", "obj", "sched"):
            tab = ref[f"tab|{name}|{tg}"]
            col = wc.decode(enc, WeightsColumn(enc)._level(tab, (0, 1)), [0, 1])
            F = np.cos(0.37 * np.arange(enc.header["n_walkers"])) * 0.5 + 0.5      # a fixed per-walker observable
            key = f"read_column/{name}_{tg}"
            for f, a in zip(("log_w", "bound", "qexp"), wr.log_weight_column(col, enc.header, tab)):
                out[f"{key}/{f}"] = np.asarray(a)
            out[f"{key}/v_raw"] = np.atleast_1d(np.float64(wr.predicted_v_column(col, enc.header, tab)))
            try:
                p = wr.read_column("x", "replay signal", F, col, enc.header, tab, v_budget=8.0, tol=0.25)
            except ValueError as exc:
                out[f"{key}/refused"] = _refused(exc)
                continue
            _plan_values(key, [p], out)


ROUTES = (columnar_images, weights_columnar, permeable_replay_weighted, read_columns)


def environment():
    """What this process ran with: numpy's dispatch targets (all, and those enabled) and each BLAS pool's core and
    threads. A setting is evidence only where this shows it took effect."""
    try:
        from numpy._core._multiarray_umath import __cpu_dispatch__ as dispatch, __cpu_features__ as feats
    except ImportError:                                                     # numpy < 2
        from numpy.core._multiarray_umath import __cpu_dispatch__ as dispatch, __cpu_features__ as feats
    import threadpoolctl
    pools = [{k: p.get(k) for k in ("internal_api", "version", "architecture", "num_threads")}
             for p in threadpoolctl.threadpool_info()]
    return dict(numpy=np.__version__, dispatch=list(dispatch), enabled=[t for t in dispatch if feats.get(t)],
                blas=pools)


def main(out_path, scratch):
    out = {}
    for route in ROUTES:
        route(out, scratch)
    out["_meta/env"] = np.frombuffer(json.dumps(environment()).encode(), np.uint8)
    np.savez(out_path, **out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
