"""Walk the grouped (21-column) g-channel fixture of ``tests/test_g_menu.py`` with dmipy-sim (CPU, a few minutes) and
freeze the reference menu read beside it, so the reader's tests need no dmipy-sim at run time.

The pack (``g_menu.rpk``) is a periodic cell of 36 sheathed cylinders on a 6 x 6 lattice, of outer radii from 0.8 to
1.4 um with one radius doubled so the median edge is a tie (two sources sit ON it and go to the lower group), and one
g-ratio, walked by ``dmipy_sim.walk`` with the released grouped layout (``dmipy_sim.fields.salted.g_channel_layout(...,
groups="quartile")``: column 0 = P1 of the outer radius on every walker; columns 1..16 = the ``salted-hash/2`` sketch,
4 buckets per outer-radius quartile, and 17..20 = P2..P5 on the ``g-subset/1`` walkers), seeded by voxel on a 2 x 1 x 1
grid with a different subset threshold per voxel, in one storage window, and packed by ``build_replay_pack``. The
certificate's ``g_promise`` (format ``g-promise/2``) is not written by the producer yet; it is added to the header here,
by hand, and its numbers are FIXTURE-ONLY (the real bounds come from the walk's freeze). Its levels are placed in
T x ppm x ms so the fixture's own reads (1.06 ppm at 7 T, sin^2(theta) = 0.770 in its pose) split: a 4 ms gradient echo
(22.9) at B, the 2 ms reads (11.4) at A; and a 60 ms gradient echo at 7 T with no stated angle at 0.05 ppm (21) at A,
at 0.10 ppm (42) at B.

Frozen beside the pack (``reference.npz`` and ``reference.json``):

* the requests (``requests``: per-quartile histograms, a drift, a per-cylinder table) and, per request, each source's
  equal-weight g nodes (``nodes_<request>``) and the request statistics of the menu (``stats``), computed here from the
  definitions (u = 1 - g^2; per cylinder i its nodes k):
  max_shift = max_i |sqrt(1 - mu_i) - sqrt(1 - proj_i)| (mu_i = mean_k u_ik, proj the P0..P5 least squares of mu over
  the outer radius), max_spread = sqrt(mean_i var_k g_ik), max_unevenness = sqrt(mean_i (s_i - m_q(i))^2) (s_i =
  std_k u_ik, m_q the mean of s over quartile q's cylinders), max_skew_u = max_i |mean_k (u_ik - mu_i)^3|;
* the reference read 'Q0' of the menu scoring script (Legendre P0..P5 means over the whole radius range, per-quartile
  spread k2_q, the grouped sketch's Jensen term at 4 buckets per group), drawing the sketch with the RELEASED
  ``salted-hash/2`` rule (``bucket_sign(..., rule="salted-hash/2")``) instead of the script's own ``salted-hash/1``
  domain, run per gate on per-source phases. Those phases are the least-norm per-walker solution whose layout
  projections (the source sum, P1..P5 and the 16 signed buckets) are the pack's own decoded columns, contracted under
  the gate and divided by the walked ``u = 1 - g^2``: the read depends on the per-source phases only through those
  projections, so the reference on them is the reference on the pack's data, exact to the solve's rounding. A bucket no
  source of a walker hashes into is exactly zero;
* the two-level estimate per voxel (dense P0 + P1 on every walker, the subset correction), its standard error with the
  covariance of the two levels.

A multi-echo gate is referenced echo by echo on the single-echo gates that end at each echo (a gradient echo of that TE
on the same sampling; a CPMG of fewer echoes).

    python tools/make_g_menu_fixture.py [--out DIR]
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "g_menu"

D0 = 2e-9
SPACING = 3.2e-6                         # m, centre to centre on the 6 x 6 lattice
SIDE = 6
L = SIDE * SPACING                       # m, the periodic cell's side
G_RATIO = 0.7                            # one walked g-ratio: u = 1 - g^2 is the same for every source
N_SOURCES = SIDE * SIDE
H = 6.25e-5                              # s, the block and the field read interval
T_MAX = WINDOW_T = 4e-3                  # s: one storage window
K_POSITION, K_FIELD = 3, 8
SEED = 90417
WALKERS_PER_VOXEL = 48
THRESHOLDS = (2 ** 63, 2 ** 62)          # g-subset/1 per voxel (C order): about 1/2 and 1/4 of each voxel's walkers
FIELD_CONTAINER = ((2, 10), (K_FIELD, 16))
B0 = 7.0                                 # T, along the lab z axis
N_T_MS = 100                             # samples per ms on every gate (dt = 10 us)
G_GROUP = 4
GROUPS = 4
RULE2 = "salted-hash/2"

# the hand-made promise: FIXTURE-ONLY numbers (the real bounds come from the walk's freeze)
PROMISE = {
    "rule": "g-promise/2",
    "scope": "position-free",
    "te_eff": {"gre": "TE", "spin_echo": "TE/2", "cpmg": "ESP"},
    "units": {"max_dephasing": "T x ppm x ms", "max_shift": "g", "max_spread": "g",
              "max_unevenness": "u", "max_skew_u": "u^3"},
    "levels": [
        {"name": "A", "max_dephasing": 22.0, "max_shift": 0.03, "max_spread": 0.09, "max_unevenness": None,
         "max_skew_u": None},
        {"name": "B", "max_dephasing": 70.0, "max_shift": 0.03, "max_spread": 0.04, "max_unevenness": 5e-4,
         "max_skew_u": 4e-5},
        {"name": "C", "max_dephasing": None, "max_shift": 0.01, "max_spread": 0.03, "max_unevenness": 2e-4,
         "max_skew_u": 1e-5},
    ],
    "provenance": {"fixture_only": "hand-made numbers for the reader's tests; no walk certifies them",
                   "fit_seed": 0, "test_seed": 1, "freeze_sha256": "0" * 64,
                   "miss_rule": "err + 3 se <= 3e-3 per voxel; a level serves only if no cell x pack misses > 1 %",
                   "worst_cell": "fixture-only",
                   "scope": "extra-axonal pool; the lumen and myelin water decoded per bin, next round"},
    "refused": {"1": ["B"]},
}

K_NODES = 16
QK = (np.arange(K_NODES) + 0.5) / K_NODES


def _normal_nodes(mean, s):
    from scipy.stats import norm
    return mean + s * norm.ppf(QK)


def requests_spec():
    """The requests the fixture freezes: equal-weight histograms per quartile (``bins``: per quartile its g nodes;
    ``drift``: per quartile the slope of the mean g in x about the quartile's mean x), and a per-cylinder table."""
    steps = [_normal_nodes(m, s) for m, s in ((0.62, 0.04), (0.68, 0.05), (0.72, 0.03), (0.78, 0.06))]
    skewed = []
    for m, s in ((0.64, 0.05), (0.69, 0.05), (0.73, 0.05), (0.77, 0.05)):
        e = np.exp(0.5 * np.linspace(-2.2, 2.2, K_NODES) - 0.125)
        g = 1 - (1 - m) * e
        skewed.append(m + (g - g.mean()) * s / g.std())
    b = outer_radii()
    x = 2 * (b - b.min()) / (b.max() - b.min()) - 1
    table = 0.70 + 0.06 * x + 0.03 * np.sin(7.0 * np.arange(N_SOURCES))
    return {
        "steps": {"bins": [[list(map(float, g)), [1.0 / K_NODES] * K_NODES] for g in steps], "drift": [0.0] * 4},
        "drift": {"bins": [[list(map(float, g)), [1.0 / K_NODES] * K_NODES] for g in steps],
                  "drift": [0.05, -0.04, 0.03, 0.06]},
        "skewed": {"bins": [[list(map(float, g)), [1.0 / K_NODES] * K_NODES] for g in skewed], "drift": [0.0] * 4},
        "table": {"table": [float(v) for v in table]},
    }


def outer_radii():
    """The 36 outer radii (m) in source order: an even ladder from 0.8 to 1.4 um whose two middle values are made
    equal (the median edge is then a tie), shuffled over the lattice."""
    ladder = np.linspace(0.8e-6, 1.4e-6, N_SOURCES)
    ladder[N_SOURCES // 2] = ladder[N_SOURCES // 2 - 1]
    return ladder[np.random.default_rng(7).permutation(N_SOURCES)]


def quartiles(b):
    """The reference's quartile of each source: ``np.searchsorted(edges, b)`` (left: a tie goes to the lower group)."""
    return np.searchsorted([np.quantile(b, q) for q in (0.25, 0.5, 0.75)], b)


def nodes_of(request, b):
    """Each source's list of equal-weight g nodes under ``request`` (a list per source: a table's quartile ensemble
    may hold a different count per quartile)."""
    x = 2 * (b - b.min()) / (b.max() - b.min()) - 1
    KQ = quartiles(b)
    if "table" in request:
        t = np.asarray(request["table"])
        return [t[KQ == KQ[i]] for i in range(len(b))]
    xc = [x[KQ == q].mean() for q in range(GROUPS)]
    return [np.asarray(request["bins"][KQ[i]][0]) + request["drift"][KQ[i]] * (x[i] - xc[KQ[i]])
            for i in range(len(b))]


def moments(nodes):
    """Per source ``E[u]`` and ``Var[u]`` (population) of its equal-weight nodes, ``u = 1 - g^2``."""
    U = [1 - g ** 2 for g in nodes]
    return np.array([u.mean() for u in U]), np.array([u.var() for u in U])


def statistics(nodes, b):
    """The menu's request statistics, as defined (module docstring)."""
    from numpy.polynomial import legendre
    x = 2 * (b - b.min()) / (b.max() - b.min()) - 1
    B6 = np.stack([legendre.legval(x, np.eye(6)[p]) for p in range(6)], 1)
    KQ = quartiles(b)
    U = [1 - g ** 2 for g in nodes]
    mu = np.array([u.mean() for u in U])
    proj = B6 @ np.linalg.lstsq(B6, mu, rcond=None)[0]
    s = np.array([u.std() for u in U])
    mq = np.array([s[KQ == q].mean() for q in range(GROUPS)])
    return {"max_shift": float(np.max(np.abs(np.sqrt(1 - mu) - np.sqrt(1 - proj)))),
            "max_spread": float(np.sqrt(np.mean([g.var() for g in nodes]))),
            "max_unevenness": float(np.sqrt(np.mean((s - mq[KQ]) ** 2))),
            "max_skew_u": float(max(abs(((u - u.mean()) ** 3).mean()) for u in U))}


def q0_terms(Ph, keys, mu, var, b):
    """The menu script's 'Q0' read (its lines for ``k2q``, ``Sq``) on per-source phases ``Ph`` ``(n, sources)`` at
    u = 1, with the sketch drawn by the released ``salted-hash/2`` (bucket ``(z >> 32) % 4``, sign ``z & 1``). Returns
    ``(log S per walker, coef, k2q)``."""
    from numpy.polynomial import legendre
    from dmipy_sim.fields.salted import bucket_sign
    x = 2 * (b - b.min()) / (b.max() - b.min()) - 1
    B6 = np.stack([legendre.legval(x, np.eye(6)[p]) for p in range(6)], 1)
    KQ = quartiles(b)
    coef = np.linalg.lstsq(B6, mu, rcond=None)[0]
    proj = B6 @ coef
    nw = Ph.shape[0]
    r, i = np.nonzero(Ph)
    p = Ph[r, i].astype(np.float64)
    buckets, signs = bucket_sign(keys, np.arange(Ph.shape[1], dtype=np.uint32), G_GROUP, rule=RULE2)
    bq = buckets[r, i].astype(np.int64)
    sg = signs[r, i].astype(np.float64)
    gq = KQ[i]
    Qq = np.bincount((r * 4 + gq) * 4 + bq, sg * p, nw * 16).reshape(nw, 4, 4)
    p2q = (Qq ** 2).sum(2)
    lead = np.bincount(r, proj[i] * p, nw)
    k2q = np.array([var[KQ == q].mean() for q in range(4)])
    logS = 1j * lead - (k2q[None] / 2 * p2q).sum(1) - ((k2q[None] / 2) ** 2 * p2q ** 2 / 4).sum(1)
    return logS, coef, k2q


def two_level(base, logS, sub):
    """The two-level estimate of one voxel and its standard error (population moments, the covariance of the
    levels)."""
    A = base
    Dv = np.exp(logS) - base[sub]
    N, n = len(A), len(Dv)
    s_a = np.mean(np.abs(A - A.mean()) ** 2)
    s_d = np.mean(np.abs(Dv - Dv.mean()) ** 2)
    As = A[sub]
    c_ad = np.mean(((As - As.mean()) * np.conj(Dv - Dv.mean())).real)
    return A.mean() + Dv.mean(), float(np.sqrt(max(s_a / N + s_d / n + 2 * c_ad / N, 0.0)))


def spec_dict():
    """The substrate: the 6 x 6 lattice of sheathed cylinders (axolemma inside the sheath at the g-ratio), periodic in
    the plane, walkers seeded in the extra-axonal water only; the myelin pool is the field source."""
    ij = np.array([(i, j) for j in range(SIDE) for i in range(SIDE)], float)
    centres = [[float(x), float(y), 0.0] for x, y in (ij - (SIDE - 1) / 2) * SPACING]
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
        "id": "analytic/g-menu-fixture",
        "domain": {"box_min": [-L / 2] * 3, "box_max": [L / 2] * 3, "boundary": ["periodic", "periodic", "open"],
                   "surface_relaxivity": 0.0},
        "pools": [pool(0, "extra", D0), pool(1, "intra_sealed", D0),
                  pool(2, "myelin", 0.0, {"chi_iso": None, "chi_aniso": None, "director": "radial"})],
        "walls": [wall("axolemma", a, 1, 2), wall("sheath", b, 2, 0)],
        "seeding": {"pools": [0], "rule": "uniform_by_volume", "weights": "water_fraction", "positions": None},
        "validity": {"smallest_feature": shell, "tiers": ["gradient", "relaxation", "surface", "field"],
                     "min_gap": gap, "mesh_edge_feature_ratio": None, "thinnest_shell": shell},
        "frame": {"axis": [0.0, 0.0, 1.0], "in_plane": None, "source": None},
        "description": "periodic cell of 36 sheathed cylinders of outer radii with a tie at the median (the g-menu "
                       "fixture)",
        "nominal_field_T": None, "request": None,
        "realisation": {"n_objects": N_SOURCES, "packing_fraction": float(np.pi * (b ** 2).sum() / L ** 2),
                        "cell_side": L, "g_ratio": G_RATIO},
        "provenance": {"source": "analytic", "constructor": "tools/make_g_menu_fixture.py"},
        "substrate_spec_version": "0.1",
    }


def rotation():
    """The pose: the substrate axis tilted off the bore so both in-plane field components are read."""
    k = np.array([1.0, 2.0, 0.5])
    k /= np.linalg.norm(k)
    a = 1.1
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * Kx + (1 - np.cos(a)) * Kx @ Kx


def gates():
    """The single-echo gates the reference is run on, by key: gradient echoes of 2 and 4 ms, a 4 ms spin echo, CPMG
    trains of one and two 2 ms intervals (the two-echo train's first echo is the one-echo train)."""
    from dmipy_replay import cpmg, gre, pgse
    return {"fid2": gre(2e-3, n_t=2 * N_T_MS + 1), "fid4": gre(4e-3, n_t=4 * N_T_MS + 1),
            "se4": pgse([[1.0, 0.0, 0.0]], 1e-3, 2e-3, bvalues=[0.0], TE=4e-3, n_t=4 * N_T_MS + 1),
            "cpmg1": cpmg(1, 2e-3, n_t_per_echo=2 * N_T_MS), "cpmg2": cpmg(2, 2e-3, n_t_per_echo=2 * N_T_MS)}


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
    from dmipy_sim.fields.salted import LAYOUT_SPEC_SHA256_GROUPED, bucket_sign, g_channel_layout
    from dmipy_sim.fields.weighted import host_components
    from dmipy_sim.replay.bank import build_replay_pack
    from dmipy_sim.replay.container import write_rpk
    from dmipy_sim.replay.weighted_field import decode_weighted_field, descriptor, plan_weighted_field
    from dmipy_sim.spec.build import geometry_from_spec
    from dmipy_sim.spec.seeding import StratifiedByVoxel

    spec = SubstrateSpec.from_dict(spec_dict())
    field = HollowCylinderField.of(geometry_from_spec(spec), read="exact")
    radii = np.asarray(field.outer_radii, np.float64)
    if not np.allclose(radii, outer_radii(), rtol=1e-12, atol=0):
        raise SystemExit("the field's outer radii are not the spec's, in source order")
    srt = np.sort(radii)
    if srt[N_SOURCES // 2] != srt[N_SOURCES // 2 - 1] or np.quantile(radii, 0.5) != srt[N_SOURCES // 2]:
        raise SystemExit("the median edge is not a tie of two sources")
    W, selections, sketch = g_channel_layout(radii, THRESHOLDS, groups="quartile", G_group=G_GROUP)
    chi_max = spec_chi_scale(spec)
    env = envelope_of("connectom", B0_list=(B0,), chi_max=chi_max, rho2_max=1e-4)
    grid = Grid(shape=(2, 1, 1), voxel_size_m=(L / 2, L, L))
    cw = walk(spec, T_max=T_MAX, block_h=H, K=K_POSITION, block_order=0, K_c3=K_FIELD, field_read_interval=H,
              events_capacity=24, envelope=env, seed=SEED, window_T=WINDOW_T,
              seeding=StratifiedByVoxel(grid, {"extra": WALKERS_PER_VOXEL}), field_source_read="exact",
              field_weights=W, field_selections=selections, field_sketch=sketch, require_gpu=False)
    if cw.work["weighted_field"]["sketch"]["spec_sha256"] != LAYOUT_SPEC_SHA256_GROUPED:
        raise SystemExit("the walk did not record the released grouped layout's spec")

    host = dict(K=K_FIELD, container=[dict(modes=[0, 2], bits=10), dict(modes=[2, K_FIELD], bits=16)])
    maxima = np.zeros((1, W.shape[1], 2, K_FIELD))
    for group in cw.weighted_groups:
        maxima[:, group["columns"]] = np.abs(group["coeffs"]).max(axis=(0, 1))
    plan = plan_weighted_field(maxima, host, seed=cw.seed, headroom=2, a_max_source="pilot_max_abs_across_windows")
    built = build_replay_pack(cw, id="g-menu-fixture", license="CC0-1.0", citation="dmipy-replay test fixture",
                              envelope=env, voxel_grid=grid, position_container=((K_POSITION, 12),),
                              field_container=FIELD_CONTAINER, weighted_field_plan=plan, expected_field_weights=W)
    meta = dict(built.meta, g_promise=PROMISE)
    args.out.mkdir(parents=True, exist_ok=True)
    rpk = args.out / "g_menu.rpk"
    write_rpk(str(rpk), {k: v for k, v in built.arrays.items() if v is not None}, meta)

    from dmipy_replay import read_rpk
    pack = read_rpk(rpk)
    channel = descriptor(pack.meta)
    n_win = len(channel["windows"])
    arrays = {}
    decoded = {}
    for g, group in enumerate(cw.weighted_groups):
        arrays[f"rows_g{g}"] = np.asarray(group["rows"])
        for j in range(n_win):
            decoded[g, j] = decode_weighted_field(pack.arrays, channel, expected_weights=W, group=g, window=j,
                                                  expected_selections=selections)
    sub_rows = np.asarray(cw.weighted_groups[1]["rows"])
    keys = np.asarray(pack.arrays["weighted_field_g1_keys"])
    buckets, signs = bucket_sign(keys, np.arange(N_SOURCES, dtype=np.uint32), G_GROUP, rule=RULE2)
    arrays.update(keys=keys, buckets=buckets, signs=signs)
    voxel = start_voxels(pack.r0, pack.meta["substrate"]["domain"], grid)
    if not np.array_equal(voxel, np.asarray(cw.start_voxel)):
        raise SystemExit("the start voxels binned from r0 differ from the walk's seeding labels")
    arrays["voxel"] = voxel

    KQ = quartiles(radii)
    requests = requests_spec()
    nodes = {name: nodes_of(req, radii) for name, req in requests.items()}
    for name, nd in nodes.items():
        if any(np.any((g < 0.4) | (g > 1.0)) for g in nd):
            raise SystemExit(f"request {name}: a node leaves [0.4, 1]")
    R = rotation()
    b0_dir = np.asarray(pack.pose_rotation(R), float).T @ np.array([0.0, 0.0, 1.0])
    u_walk = 1 - (np.asarray(field.inner_radii) / radii) ** 2
    u0 = float(u_walk.mean())
    x = 2 * (radii - radii.min()) / (radii.max() - radii.min()) - 1
    Pm = np.polynomial.legendre.legvander(x, 5)
    tissue = Tissue(chi_iso=chi_max)
    T_w = float(channel["windows"][0]["T"])
    reference = {"pack_sha256": sha256_file(rpk), "layout_spec_sha256": LAYOUT_SPEC_SHA256_GROUPED,
                 "writer": {"dmipy_sim_commit": pack.meta["provenance"]["code"]["commit"], "numpy": np.__version__},
                 "scanner_B0": B0, "chi_iso": chi_max, "rotation": R.tolist(), "n_t_per_ms": N_T_MS,
                 "u_walk": u0, "n_walkers": int(pack.n_walkers), "subset_rows": sub_rows.tolist(),
                 "quartile": KQ.tolist(), "edges": [float(e) for e in np.quantile(radii, [0.25, 0.5, 0.75])],
                 "requests": requests, "stats": {n: statistics(nd, radii) for n, nd in nodes.items()},
                 "moments": {n: [v.tolist() for v in moments(nd)] for n, nd in nodes.items()}, "reads": {}}
    worst = 0.0
    for gkey, seq in gates().items():
        gate = np.asarray(seq.effective_gate if seq.gate is None else seq.gate, np.float64).reshape(-1)[:-1]
        M0 = np.asarray(pack.walker_phases(seq, tissue=tissue, scanner=B0, orientation=R, tol=None)[2])[:, 0] / u0
        cols = {}
        for g in range(2):
            psi = 0.0
            for j in range(n_win):
                gk = cosine_projection(gate.reshape(1, -1, 1), float(seq.dt), T_w, K_FIELD, t0=j * T_w)[0, :, 0]
                psi = psi + GAMMA * np.einsum("k,wcik->wci", gk, host_components(decoded[g, j]))
            cols[g] = contract(psi, b0_dir, B0=B0, chi_iso=chi_max) / u0
        P1 = cols[0][:, 0]
        Q, Pk = cols[1][:, :GROUPS * G_GROUP], cols[1][:, GROUPS * G_GROUP:]
        Ph = np.zeros((pack.n_walkers, N_SOURCES))
        pos = {int(r): s for s, r in enumerate(sub_rows)}
        for w in range(pack.n_walkers):
            if w in pos:
                s = pos[w]
                S = np.zeros((GROUPS * G_GROUP, N_SOURCES))
                S[KQ * G_GROUP + buckets[s].astype(int), np.arange(N_SOURCES)] = signs[s]
                held = np.flatnonzero(np.abs(S).sum(1))          # a bucket no source hashes into is exactly 0
                A = np.vstack([Pm.T, S[held]])
                y = np.r_[M0[w], P1[w], Pk[s], Q[s, held]]
            else:
                A = Pm[:, :2].T
                y = np.r_[M0[w], P1[w]]
            Ph[w] = np.linalg.lstsq(A, y, rcond=None)[0]
            worst = max(worst, float(np.abs(A @ Ph[w] - y).max() / np.abs(y).max()))
        arrays[f"Ph_{gkey}"] = Ph
        tot, p1 = Ph.sum(1), Ph @ Pm[:, 1]
        for name, nd in nodes.items():
            mu, var = moments(nd)
            logS, coef, k2q = q0_terms(Ph[sub_rows], keys, mu, var, radii)
            base = np.exp(1j * (coef[0] * tot + coef[1] * p1))
            per_voxel = {}
            for v in range(int(np.prod(grid.shape))):
                members = np.flatnonzero(voxel == v)
                in_sub = np.isin(sub_rows, members)
                sub_local = np.searchsorted(members, sub_rows[in_sub])
                value, se = two_level(base[members], logS[in_sub], sub_local)
                per_voxel[str(v)] = dict(value=[value.real, value.imag], se=se, n_all=int(len(members)),
                                         n_subset=int(in_sub.sum()))
            reference["reads"][f"{gkey} | {name}"] = dict(coef=coef.tolist(), k2q=k2q.tolist(), voxels=per_voxel)
            arrays[f"logS_{gkey}_{name}"] = logS
    if worst > 1e-13:
        raise SystemExit(f"the per-source solve reproduces the columns to {worst:.3g} relative only")
    reference["projection_residual_max"] = worst
    np.savez(args.out / "reference.npz", **arrays)
    (args.out / "reference.json").write_text(json.dumps(reference, indent=1, sort_keys=True) + "\n")
    print(f"wrote {rpk} ({rpk.stat().st_size} bytes, sha256 {reference['pack_sha256']}); "
          f"{pack.n_walkers} walkers, {len(sub_rows)} in the subset; solve residual {worst:.2g}")
    print(json.dumps(reference["stats"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
