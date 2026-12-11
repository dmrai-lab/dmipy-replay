"""Walk the grouped g-channel fixture of ``tests/test_g_read.py`` with dmipy-sim (CPU, about a minute) and freeze the
writer's own decode and the reference law read beside it, so the reader's tests need no dmipy-sim at run time.

The pack (``g_read.rpk``) is a periodic cell of 16 sheathed cylinders of distinct outer radii and one g-ratio, walked by
``dmipy_sim.walk`` with the released g-channel layout (``dmipy_sim.fields.salted.g_channel_layout``: column 0 = P1 of
the outer radius on every walker; columns 1..8 = the ``salted-hash/1`` sketch and 9..12 = P2..P5 on the ``g-subset/1``
walkers), seeded by voxel on a 2 x 1 x 1 grid with a different subset threshold per voxel, in one storage window, and
packed by ``build_replay_pack``. The certificate's ``g_promise`` table (format ``g-promise/1``: the promised
``"<gate> | <chi> | <law>"`` cells, the cells refused per voxel, and per law the per-source mean and variance of
``u = 1 - g^2`` the read consumes) is not written by the producer yet; it is added to the header here, by hand.

Frozen beside the pack (``reference.npz`` and ``reference.json``):

* the writer's decode of every group and window (``dmipy_sim.replay.weighted_field.decode_weighted_field``) and the
  walk's float coefficients it encoded;
* the released rule's bucket and sign of every subset walker key and source (``dmipy_sim.fields.salted.bucket_sign``);
* the reference law read: a copy of the read's reference implementation (``law_terms``) cut to this configuration (8
  salted buckets, radius moments P0..P5, the Jensen term), drawing the sketch with the RELEASED rule instead of the
  reference's own ``zz >> 33`` bucket, run per gate on per-source phases. Those phases are the least-norm per-walker
  solution whose layout projections (the source sum, P1..P5 and the 8 signed buckets) are the pack's own decoded
  columns, contracted under the gate and divided by the walked ``u = 1 - g^2``: the read depends on the per-source
  phases only through those projections, so the reference on them is the reference on the pack's data, exact to the
  solve's rounding. A bucket no source of a walker hashes into is exactly zero (its stored code decodes to the dither
  alone), and the reader reads it so.

    python tools/make_g_read_fixture.py [--out DIR]
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "g_read"

D0 = 2e-9
SPACING = 3.2e-6                         # m, centre to centre on the 4 x 4 lattice
L = 4 * SPACING                          # m, the periodic cell's side
G_RATIO = 0.7                            # one g-ratio: the walked u = 1 - g^2 is the same for every source
N_SOURCES = 16
H = 6.25e-5                              # s, the block and the field read interval
T_MAX = WINDOW_T = 4e-3                  # s: one storage window (a pack of several states no top-level per-voxel floor)
K_POSITION, K_FIELD = 3, 8
SEED = 90311
WALKERS_PER_VOXEL = 48
THRESHOLDS = (2 ** 63, 2 ** 62)          # g-subset/1 per voxel (C order): about 1/2 and 1/4 of each voxel's walkers
FIELD_CONTAINER = ((2, 10), (K_FIELD, 16))
B0 = 7.0                                 # T, along the lab z axis
TE = 4e-3
N_T = 401
CHI_LABEL = "1 chi"                      # the tissue's chi_iso is the pack's certified chi_max
LAWS = ("A", "B", "D")
CELLS = [f"{gate} | {CHI_LABEL} | {law}" for gate in ("FID 4 ms", "SE 4 ms") for law in LAWS]
REFUSED = {"1": ["SE 4 ms | 1 chi | D"]}
NOT_PROMISED = "FID 4 ms | 1 chi | C"     # a cell the certificate does not promise
GATE_KEYS = {"FID 4 ms": "fid", "SE 4 ms": "se"}   # the gates' keys in reference.npz
K_NODES = 256                            # quantile nodes per source of a law, as in the reference
G_SKETCH = 8


def outer_radii():
    """The 16 distinct outer radii (m) in source order: an even ladder from 0.8 to 1.4 um, shuffled over the lattice."""
    return np.linspace(0.8e-6, 1.4e-6, N_SOURCES)[np.random.default_rng(5).permutation(N_SOURCES)]


def spec_dict():
    """The substrate: the 4 x 4 lattice of sheathed cylinders (axolemma inside the sheath at the g-ratio), periodic in
    the plane, walkers seeded in the extra-axonal water only; the myelin pool is the field source."""
    ij = np.array([(i, j) for j in range(4) for i in range(4)], float)
    centres = [[float(x), float(y), 0.0] for x, y in (ij - 1.5) * SPACING]
    b = outer_radii()
    a = b * G_RATIO

    def wall(name, radii, inside, outside):
        return {"name": name, "surface": {"kind": "cylinder", "axis": [0.0, 0.0, 1.0],
                                          "instances": {"centers": centres, "radii": [float(r) for r in radii]}},
                "inside_pool": inside, "outside_pool": outside, "permeability": {"in_to_out": 0.0, "out_to_in": 0.0},
                "surface_relaxivity": {"inside": 0.0, "outside": 0.0}, "mt_reactivity": {"inside": 0.0, "outside": 0.0}}

    def pool(i, name, D, susceptibility=None):
        return {"id": i, "name": name, "D": D, "water_fraction": 1.0, "T2": None, "T1": None,
                "susceptibility": susceptibility}

    shell = float((b - a).min())
    gap = float(SPACING - 2 * b.max())
    return {
        "id": "analytic/g-read-fixture",
        "domain": {"box_min": [-L / 2] * 3, "box_max": [L / 2] * 3, "boundary": ["periodic", "periodic", "open"],
                   "surface_relaxivity": 0.0},
        "pools": [pool(0, "extra", D0), pool(1, "intra_sealed", D0),
                  pool(2, "myelin", 0.0, {"chi_iso": None, "chi_aniso": None, "director": "radial"})],
        "walls": [wall("axolemma", a, 1, 2), wall("sheath", b, 2, 0)],
        "seeding": {"pools": [0], "rule": "uniform_by_volume", "weights": "water_fraction", "positions": None},
        "validity": {"smallest_feature": shell, "tiers": ["gradient", "relaxation", "surface", "field"],
                     "min_gap": gap, "mesh_edge_feature_ratio": None, "thinnest_shell": shell},
        "frame": {"axis": [0.0, 0.0, 1.0], "in_plane": None, "source": None},
        "description": "periodic cell of 16 sheathed cylinders of distinct outer radii (the g-read fixture)",
        "nominal_field_T": None, "request": None,
        "realisation": {"n_objects": N_SOURCES, "packing_fraction": float(np.pi * (b ** 2).sum() / L ** 2),
                        "cell_side": L, "g_ratio": G_RATIO},
        "provenance": {"source": "analytic", "constructor": "tools/make_g_read_fixture.py"},
        "substrate_spec_version": "0.1",
    }


def law_nodes(law, b):
    """``(n, K_NODES)`` quantile nodes of ``u = 1 - g^2`` per source: the reference's ``nodes(law)`` verbatim."""
    from scipy.stats import beta as betad
    from scipy.stats import norm
    n = len(b)
    qk = (np.arange(K_NODES) + 0.5) / K_NODES
    z = norm.ppf(qk)[None]
    Rn = (b - b.mean()) / b.std()
    if law == "A":
        g = np.clip(0.70 + 0.07 * z, 0.4, 0.97).repeat(n, 0)
    elif law == "B":
        g = np.clip(0.68 + 0.05 * Rn[:, None] + 0.04 * z, 0.4, 0.97)
    elif law == "D":
        g = (0.5 + 0.5 * betad.ppf(qk, 2.5, 1.6))[None].repeat(n, 0)
    else:
        raise ValueError(law)
    return 1 - g ** 2


def law_terms_s8_5j(Ph, wkeys, U, x):
    """The reference's ``law_terms`` cut to this configuration, with the sketch drawn by the released
    ``salted-hash/1`` (``bucket_sign``: bucket ``(z >> 32) % G``, sign ``z & 1``) instead of its own ``zz >> 33``.
    ``Ph`` ``(n, sources)`` per-source phases at ``u = 1``; ``wkeys`` ``(n, 2)`` uint32 walker keys; ``U`` the law's
    nodes. Returns ``(log S per walker, the moment coefficients P0..P5, k2)``."""
    from numpy.polynomial import legendre
    from dmipy_sim.fields.salted import bucket_sign
    Bm6 = np.stack([legendre.legval(x, np.eye(6)[p]) for p in range(6)], 1)       # P0..P5
    m = U.mean(1)
    coef = np.linalg.lstsq(Bm6, m, rcond=None)[0]
    mhat = Bm6 @ coef
    cm = U.mean(1); cen = U - cm[:, None]; k2 = (cen ** 2).mean(1)
    r, i = np.nonzero(Ph); p = Ph[r, i].astype(np.float64)
    lead = Ph.astype(np.float64) @ mhat
    k2c = float(k2.mean())
    buckets, signs = bucket_sign(wkeys, np.arange(Ph.shape[1], dtype=np.uint32), G_SKETCH)
    bb = buckets[r, i].astype(np.int64)
    sg_ = signs[r, i].astype(np.float64)
    Q = np.bincount(r * G_SKETCH + bb, sg_ * p, Ph.shape[0] * G_SKETCH).reshape(Ph.shape[0], G_SKETCH)
    p2s = (Q ** 2).sum(1)
    out = 1j * lead - k2c / 2 * p2s
    out = out - (k2c / 2) ** 2 * p2s ** 2 / G_SKETCH
    return out, coef, k2c


def two_level(base, logS, sub):
    """The two-level estimate of one voxel: ``mean_all(base) + mean_subset(exp(log S) - base)``, and its standard error
    from both levels with their covariance (the subset is a hash draw of the voxel's walkers, independent of the walk):
    ``SE^2 = s_A^2 / N + s_D^2 / n + 2 c_AD / N``, population moments as the reference's."""
    A = base
    Dv = np.exp(logS) - base[sub]
    N, n = len(A), len(Dv)
    s_a = np.mean(np.abs(A - A.mean()) ** 2)
    s_d = np.mean(np.abs(Dv - Dv.mean()) ** 2)
    As = A[sub]
    c_ad = np.mean(((As - As.mean()) * np.conj(Dv - Dv.mean())).real)
    return A.mean() + Dv.mean(), float(np.sqrt(max(s_a / N + s_d / n + 2 * c_ad / N, 0.0)))


def rotation():
    """The pose: the substrate axis tilted off the bore so both in-plane field components are read."""
    k = np.array([1.0, 2.0, 0.5]); k /= np.linalg.norm(k)
    a = 1.1
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * Kx + (1 - np.cos(a)) * Kx @ Kx


def gates():
    from dmipy_replay import gre, pgse
    return {"FID 4 ms": gre(TE, n_t=N_T), "SE 4 ms": pgse([[1.0, 0.0, 0.0]], 1e-3, 2e-3, bvalues=[0.0], TE=TE, n_t=N_T)}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DATA)
    args = ap.parse_args(argv)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ["DMIPY_SIM_RUN_DIR"] = ""                 # no run record on disk: the header names no host path

    from dmipy_analytic.constants import GAMMA
    from dmipy_replay import Tissue, envelope_of
    from dmipy_replay.phantom import Grid
    from dmipy_replay.phantom.partition import start_voxels
    from dmipy_replay.replay.compression import cosine_projection
    from dmipy_replay.replay.field import contract
    from dmipy_replay.spec.substrate import SubstrateSpec
    from dmipy_sim import walk
    from dmipy_sim.engine.accumulate import spec_chi_scale
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from dmipy_sim.fields.salted import LAYOUT_SPEC_SHA256, bucket_sign, g_channel_layout
    from dmipy_sim.fields.weighted import host_components
    from dmipy_sim.replay.bank import build_replay_pack
    from dmipy_sim.replay.container import write_rpk
    from dmipy_sim.replay.weighted_field import decode_weighted_field, descriptor, plan_weighted_field
    from dmipy_sim.spec.build import geometry_from_spec
    from dmipy_sim.spec.seeding import StratifiedByVoxel

    spec = SubstrateSpec.from_dict(spec_dict())
    field = HollowCylinderField.of(geometry_from_spec(spec), read="exact")
    radii = np.asarray(field.outer_radii, np.float64)
    W, selections, sketch = g_channel_layout(radii, THRESHOLDS)
    chi_max = spec_chi_scale(spec)
    env = envelope_of("connectom", B0_list=(B0,), chi_max=chi_max, rho2_max=1e-4)
    grid = Grid(shape=(2, 1, 1), voxel_size_m=(L / 2, L, L))
    cw = walk(spec, T_max=T_MAX, block_h=H, K=K_POSITION, block_order=0, K_c3=K_FIELD, field_read_interval=H,
              events_capacity=24, envelope=env, seed=SEED, window_T=WINDOW_T,
              seeding=StratifiedByVoxel(grid, {"extra": WALKERS_PER_VOXEL}), field_source_read="exact",
              field_weights=W, field_selections=selections, field_sketch=sketch, require_gpu=False)
    if cw.work["weighted_field"]["sketch"]["spec_sha256"] != LAYOUT_SPEC_SHA256:
        raise SystemExit("the walk did not record the released layout's spec")

    host = dict(K=K_FIELD, container=[dict(modes=[0, 2], bits=10), dict(modes=[2, K_FIELD], bits=16)])
    maxima = np.zeros((1, W.shape[1], 2, K_FIELD))
    for group in cw.weighted_groups:
        maxima[:, group["columns"]] = np.abs(group["coeffs"]).max(axis=(0, 1))
    plan = plan_weighted_field(maxima, host, seed=cw.seed, headroom=2, a_max_source="pilot_max_abs_across_windows")
    built = build_replay_pack(cw, id="g-read-fixture", license="CC0-1.0", citation="dmipy-replay test fixture",
                              envelope=env, voxel_grid=grid, position_container=((K_POSITION, 12),),
                              field_container=FIELD_CONTAINER, weighted_field_plan=plan, expected_field_weights=W)

    # the certificate's promise table (g-promise/1), by hand until the writer adopts it
    U = {law: law_nodes(law, radii) for law in LAWS}
    promise = {"rule": "g-promise/1", "cells": CELLS, "refused": REFUSED,
               "laws": {law: {"u_mean": [float(v) for v in u.mean(1)],
                              "u_var": [float(v) for v in ((u - u.mean(1)[:, None]) ** 2).mean(1)]}
                        for law, u in U.items()}}
    meta = dict(built.meta, g_promise=promise)
    args.out.mkdir(parents=True, exist_ok=True)
    rpk = args.out / "g_read.rpk"
    write_rpk(str(rpk), {k: v for k, v in built.arrays.items() if v is not None}, meta)

    from dmipy_replay import read_rpk
    pack = read_rpk(rpk)
    channel = descriptor(pack.meta)
    n_win = len(channel["windows"])
    arrays = {}
    for g, group in enumerate(cw.weighted_groups):
        arrays[f"coeffs_g{g}"] = np.asarray(group["coeffs"])
        arrays[f"rows_g{g}"] = np.asarray(group["rows"])
        for j in range(n_win):
            arrays[f"decode_g{g}_w{j}"] = decode_weighted_field(pack.arrays, channel, expected_weights=W, group=g,
                                                               window=j, expected_selections=selections)
    sub_rows = np.asarray(cw.weighted_groups[1]["rows"])
    keys = np.asarray(pack.arrays["weighted_field_g1_keys"])
    buckets, signs = bucket_sign(keys, np.arange(N_SOURCES, dtype=np.uint32), G_SKETCH)
    arrays.update(keys=keys, buckets=buckets, signs=signs)

    voxel = start_voxels(pack.r0, pack.meta["substrate"]["domain"], grid)
    if not np.array_equal(voxel, np.asarray(cw.start_voxel)):
        raise SystemExit("the start voxels binned from r0 differ from the walk's seeding labels")
    arrays["voxel"] = voxel

    # the reference read, per gate and law
    R = rotation()
    b0_dir = np.asarray(pack.pose_rotation(R), float).T @ np.array([0.0, 0.0, 1.0])
    u_walk = 1 - (np.asarray(field.inner_radii) / radii) ** 2
    u0 = float(u_walk.mean())
    x = 2 * (radii - radii.min()) / (radii.max() - radii.min()) - 1
    Pm = np.polynomial.legendre.legvander(x, 5)                                      # P0..P5, (sources, 6)
    tissue = Tissue(chi_iso=chi_max)
    T_w = float(channel["windows"][0]["T"])
    reference = {"pack_sha256": sha256_file(rpk), "layout_spec_sha256": LAYOUT_SPEC_SHA256,
                 "writer": {"dmipy_sim_commit": pack.meta["provenance"]["code"]["commit"], "numpy": np.__version__},
                 "scanner_B0": B0, "chi_iso": chi_max, "rotation": R.tolist(), "TE": TE, "n_t": N_T,
                 "u_walk": u0, "n_walkers": int(pack.n_walkers), "subset_rows": sub_rows.tolist(),
                 "group_columns": {str(c): [g, bool(c == 0)] for c in range(W.shape[1])
                                   for g in (0 if c == 0 else 1,)},
                 "not_promised": NOT_PROMISED, "cells": {}}
    worst = 0.0
    for gname, seq in gates().items():
        gate = np.asarray(seq.effective_gate if seq.gate is None else seq.gate, np.float64).reshape(-1)[:-1]
        M0 = np.asarray(pack.walker_phases(seq, tissue=tissue, scanner=B0, orientation=R, tol=None)[2])[:, 0] / u0
        cols = {}
        for g in range(2):
            psi = 0.0
            for j in range(n_win):
                gk = cosine_projection(gate.reshape(1, -1, 1), float(seq.dt), T_w, K_FIELD, t0=j * T_w)[0, :, 0]
                psi = psi + GAMMA * np.einsum("k,wcik->wci", gk, host_components(arrays[f"decode_g{g}_w{j}"]))
            cols[g] = contract(psi, b0_dir, B0=B0, chi_iso=chi_max) / u0                  # (rows, columns of g)
        P1 = cols[0][:, 0]
        Q, Pk = cols[1][:, :G_SKETCH], cols[1][:, G_SKETCH:]                           # buckets 1..8, P2..P5
        # the least-norm per-source phases whose layout projections are the pack's columns
        Ph = np.zeros((pack.n_walkers, N_SOURCES))
        pos = {int(r): s for s, r in enumerate(sub_rows)}
        for w in range(pack.n_walkers):
            if w in pos:
                s = pos[w]
                S = np.zeros((G_SKETCH, N_SOURCES))
                S[buckets[s].astype(int), np.arange(N_SOURCES)] = signs[s]
                held = np.flatnonzero(np.abs(S).sum(1))          # a bucket no source hashes into is exactly 0
                A = np.vstack([Pm.T, S[held]])
                y = np.r_[M0[w], P1[w], Pk[s], Q[s, held]]
            else:
                A = Pm[:, :2].T
                y = np.r_[M0[w], P1[w]]
            Ph[w] = np.linalg.lstsq(A, y, rcond=None)[0]
            worst = max(worst, float(np.abs(A @ Ph[w] - y).max() / np.abs(y).max()))
        arrays[f"Ph_{GATE_KEYS[gname]}"] = Ph
        for law in LAWS:
            cell = f"{gname} | {CHI_LABEL} | {law}"
            logS, coef, k2 = law_terms_s8_5j(Ph[sub_rows], keys, U[law], x)
            tot, p1 = Ph.sum(1), Ph @ np.polynomial.legendre.legval(x, np.eye(6)[1])
            base = np.exp(1j * (coef[0] * tot + coef[1] * p1))
            arrays[f"logS_{CELLS.index(cell)}"] = logS
            arrays[f"base_{CELLS.index(cell)}"] = base
            per_voxel = {}
            for v in range(int(np.prod(grid.shape))):
                if cell in REFUSED.get(str(v), []):
                    continue
                members = np.flatnonzero(voxel == v)
                in_sub = np.isin(sub_rows, members)
                sub_local = np.searchsorted(members, sub_rows[in_sub])
                value, se = two_level(base[members], logS[in_sub], sub_local)
                per_voxel[str(v)] = dict(value=[value.real, value.imag], se=se, n_all=int(len(members)),
                                         n_subset=int(in_sub.sum()))
            reference["cells"][cell] = dict(index=CELLS.index(cell), gate=GATE_KEYS[gname], coef=coef.tolist(), k2=k2,
                                            voxels=per_voxel)
    if worst > 1e-13:
        raise SystemExit(f"the per-source solve reproduces the columns to {worst:.3g} relative only")
    reference["projection_residual_max"] = worst
    np.savez(args.out / "reference.npz", **arrays)
    (args.out / "reference.json").write_text(json.dumps(reference, indent=1, sort_keys=True) + "\n")
    print(f"wrote {rpk} ({rpk.stat().st_size} bytes, sha256 {reference['pack_sha256']}); "
          f"{pack.n_walkers} walkers, {len(sub_rows)} in the subset; solve residual {worst:.2g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
