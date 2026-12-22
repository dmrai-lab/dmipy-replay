"""A weighted read per voxel: one walk cut by where each walker started, each voxel the weighted read of its own walkers
alone, self-normalised over them, with its own standard error, variance factor, effective-sample floor and refusal.

Fixture: ``permeable_weights.rpk`` (2,000 walkers started in one cylinder of radius 2 um centred on 0, a weight column of one
rung), the PGSE of ``test_weights_replay`` (x and z, b 1e9 and 3e9), the target 0.6 x the reference, ``v_budget`` 8,
``weights_tol`` 0.25, ``tol`` 1e-3; voxels an n x n x 1 grid over the square [-2, 2] um around the starts
(:func:`~dmipy_replay.phantom.partition.start_voxels`)."""
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.phantom.grid import Grid
from dmipy_replay.phantom.partition import start_voxels
from dmipy_replay.phantom.phantom import Phantom
from dmipy_replay.phantom.substrates import PackSubstrate
from dmipy_replay.replay.replay import _duration
from dmipy_replay.replay.weights import column as wc
from dmipy_replay.replay.weights import reader as wr
from dmipy_replay.replay.weights.read import WeightsColumn, combine_voxels, replay_weighted_voxels, voxel_plans
from dmipy_replay.spec.tissue import Tissue


DATA = Path(__file__).parent / "data" / "weights"
PACK = DATA / "permeable_weights.rpk"
D, LENGTH, KREF = 2e-9, 1e-6, 0.025
KAPPA_REF = KREF * D / LENGTH
TARGET = 0.6 * KAPPA_REF
KW = dict(v_budget=8.0, weights_tol=0.25, tol=1e-3)
#: the exact identities hold to rounding: a ratio of float sums over <= 2,000 terms of magnitude <= 1 (n u ~ 2e-13);
#: measured 5.6e-17 (2 x 2 and 3 x 3)
EXACT = 1e-12


@pytest.fixture(scope="module")
def pack():
    return dr.read_rpk(str(PACK), allow_uncertified=True)


@pytest.fixture(scope="module")
def seq():
    return dr.pgse([[1, 0, 0], [0, 0, 1]], 0.006, 0.02, bvalues=[1e9, 3e9])


def grid(n):
    step = 4e-6 / n
    return Grid(shape=(n, n, 1), voxel_size_m=(step, step, 16e-6), origin_m=(-2e-6 + step / 2, -2e-6 + step / 2, 0.0))


def tiles(pack, n):
    return start_voxels(pack.r0, pack.meta["substrate"]["domain"], grid(n))


def cell(pack, seq, **kw):
    return pack.replay_weighted(seq, tissue=Tissue(kappa_target=kw.pop("kappa", TARGET)),
                                complex_signal=kw.pop("complex_signal", True), **KW, **kw)


def voxels(pack, seq, vox, n_voxels, **kw):
    return replay_weighted_voxels(pack, seq, vox, n_voxels=n_voxels, tissue=Tissue(kappa_target=kw.pop("kappa", TARGET)), complex_signal=True,
                                  **{**KW, **kw})


def se_of(plans):
    return np.array([np.hypot(p[0].statistical.value, p[1].statistical.value) for p in plans])


def test_the_grid_holds_every_start(pack):
    for n in (2, 3):
        v = tiles(pack, n)
        assert v.min() == 0 and v.max() == n * n - 1


def test_one_voxel_holding_every_walker_is_the_cell_read_bit_for_bit(pack, seq):
    c = cell(pack, seq)
    v = voxels(pack, seq, np.zeros(pack.n_walkers, np.int64), 1)
    assert np.array_equal(v.signal[0], c.signal)
    assert v.read_plan.uncertified == "uncertified pack"
    assert v.read_plan.as_dict()["uncertified"] == "uncertified pack"
    for pair, ref in zip(v.plans[0], c.plans):
        for a, b in zip(pair, ref):
            assert dataclasses.replace(a, observable=b.observable) == b          # every field but the observable name
            assert a.uncertified == "uncertified pack"
            assert a.as_dict()["uncertified"] == "uncertified pack"
    assert v.weights.v_raw_groups[0] == c.weights.v_raw


def test_weighted_results_report_against_their_own_statistical_errors(seq, monkeypatch):
    assert hashlib.sha256(PACK.read_bytes()).hexdigest() == (
        "8a8984a1b127721510b2518d3deec01d882a40c5c4cfaad77a7daa233b713e3c"
    )
    pack = dr.read_rpk(PACK, allow_uncertified=True)
    reference = cell(pack, seq)
    stated = 1.1 * se_of(reference.plans).min()
    monkeypatch.setitem(pack.fidelity, "err_max", stated)
    result = cell(pack, seq)
    per_voxel = voxels(pack, seq, tiles(pack, 2), 4)
    assert result.stated_error == per_voxel.stated_error == stated
    np.testing.assert_array_equal(result.se, se_of(result.plans))
    np.testing.assert_array_equal(per_voxel.se, [se_of(row) for row in per_voxel.plans])
    assert "is larger than the statistical error of 1 of 2 values" in str(result)
    assert (per_voxel.se > stated).all()
    assert "is larger" not in str(per_voxel)


@pytest.fixture
def whole_cell_pack(tmp_path):
    from dmipy_replay.replay.container import read_safetensors, write_safetensors

    arrays, header = read_safetensors(PACK)
    meta = json.loads(header["rpk"])
    domain = meta["substrate"]["domain"]
    lo, hi = np.asarray(domain["box_min"]), np.asarray(domain["box_max"])
    cell_grid = Grid(shape=(1, 1, 1), voxel_size_m=hi - lo, origin_m=(hi + lo) / 2)
    meta["fidelity"]["per_voxel"] = dict(grid=cell_grid.to_meta(), floor_median=meta["fidelity"]["floor_max"])
    path = tmp_path / "whole-cell.rpk"
    write_safetensors(path, arrays, dict(header, rpk=json.dumps(meta)))
    return dr.read_rpk(path), cell_grid


@pytest.mark.parametrize("weighted", [False, True], ids=["plain", "weighted"])
def test_whole_cell_fidelity_refuses_a_finer_partition_grid(whole_cell_pack, seq, weighted):
    pk, cell_grid = whole_cell_pack
    reader = Phantom.partition(PackSubstrate(pk, m0=1.0), cell_grid)
    # A single requested voxel can still be finer than the certified voxel.
    x, y, z = cell_grid.voxel_size_m
    finer = Grid(shape=(1, 1, 1), voxel_size_m=(x / 2, y, z), origin_m=cell_grid.origin_m)
    def read(partition):
        if weighted:
            return partition.replay_weighted(seq, kappa_target=KAPPA_REF, **KW).signal
        return partition.replay(seq)

    assert np.all(np.isfinite(read(reader)))
    with pytest.raises(ValueError, match=r"^voxel_finer_than_certified:"):
        read(reader.regrid(grid=finer))


def test_whole_cell_fidelity_refuses_a_direct_weighted_voxel_split(whole_cell_pack, seq):
    pk, _ = whole_cell_pack
    whole = voxels(pk, seq, np.zeros(pk.n_walkers, dtype=int), 1, kappa=KAPPA_REF)
    np.testing.assert_array_equal(whole.signal[0], cell(pk, seq, kappa=KAPPA_REF).signal)
    with pytest.raises(ValueError, match=r"^voxel_finer_than_certified:"):
        voxels(pk, seq, tiles(pk, 2), 4, kappa=KAPPA_REF)


@pytest.mark.parametrize("n", [2, 3])
def test_the_cell_read_is_its_voxels_combined_by_their_weight_sums(pack, seq, n):
    c = cell(pack, seq)
    v = voxels(pack, seq, tiles(pack, n), n * n)
    assert np.all(np.abs(c.signal.imag) > 1e-3)             # both measurements carry a phase (-0.0105j, -0.0061j)
    combined = combine_voxels(v.signal, v.weight_sum, v.cell_norm)
    assert np.max(np.abs(combined - c.signal)) < EXACT       # the identity on the complex reads
    # the magnitude is taken AFTER the recombination: it is the cell's magnitude read
    assert np.max(np.abs(np.abs(combined) - cell(pack, seq, complex_signal=False).signal)) < EXACT
    # recombining the voxels' magnitudes is not: the voxels' phases differ (measured 1.0e-3 and 7.9e-3 at 2 x 2,
    # 3.0e-3 and 3.4e-2 at 3 x 3, above the cell's magnitude)
    of_magnitudes = combine_voxels(np.abs(v.signal), v.weight_sum, v.cell_norm)
    assert np.all(of_magnitudes - np.abs(c.signal) > 5e-4)
    # the count-weighted mean is a separate-ratio estimator: close (measured 0.002 / 0.003 se), not equal
    approx = np.tensordot(v.n_walkers / v.n_walkers.sum(), v.signal, axes=(0, 0))
    assert np.all(np.abs(approx - c.signal) < 2.0 * se_of(c.plans))
    assert np.max(np.abs(approx - c.signal)) > 1e-12


def test_with_unequal_spin_weights_the_cell_is_its_voxels_over_the_cells_own_norm(pack, seq, monkeypatch):
    w2 = 0.5 + np.random.default_rng(0).random(pack.n_walkers)              # spin weights in [0.5, 1.5), seed 0
    plain = pack.walker_signals

    def weighted(*a, **k):
        w, ew, E = plain(*a, **k)
        return w * w2, ew * w2, E
    monkeypatch.setattr(pack, "walker_signals", weighted)
    c = cell(pack, seq)
    v = voxels(pack, seq, tiles(pack, 3), 9)
    combined = combine_voxels(v.signal, v.weight_sum, v.cell_norm)
    assert np.max(np.abs(combined - c.signal)) < EXACT
    assert np.max(np.abs(np.abs(combined) - cell(pack, seq, complex_signal=False).signal)) < EXACT
    assert abs(v.weight_sum.sum() / v.cell_norm - 1) > 1e-6                 # sum_v S_v is not T here
    by_sum = combine_voxels(v.signal, v.weight_sum, v.weight_sum.sum())
    assert np.max(np.abs(by_sum - c.signal)) > 1e-9


def test_a_voxel_reads_its_own_walkers_alone(pack, seq):
    vox = tiles(pack, 2)
    got = pack.weights.read(np.full((pack.weights.n_bands, 1), TARGET * LENGTH / D), _duration(seq), groups=vox, n_groups=4)
    w, ew, E = pack.walker_signals(seq, tol=1e-3)
    F = (ew[:, None] * E)[:, 0].real
    args = dict(v_budget=8.0, tol=0.25, n_modes=got.n_modes)
    base = voxel_plans(F, w, got.log_w, got.bound, got.qexp, got.v_raw_groups, vox, 4, **args)
    lw = got.log_w.copy()
    lw[vox != 0] += np.random.default_rng(0).normal(0, 0.3, int(np.sum(vox != 0)))
    moved = voxel_plans(F, w, lw, got.bound, got.qexp, got.v_raw_groups, vox, 4, **args)
    assert moved[0] == base[0]
    assert moved[1].value != base[1].value


def test_at_the_reference_each_voxel_is_the_plain_voxel_read(pack, seq):
    vox = tiles(pack, 3)
    v = voxels(pack, seq, vox, 9, kappa=KAPPA_REF)
    w, ew, E = pack.walker_signals(seq, tol=1e-3)
    for k in range(9):
        m = vox == k
        assert np.max(np.abs(v.signal[k] - (ew[m, None] * E[m]).sum(0) / w[m].sum())) < 1e-14


def test_each_voxel_states_its_own_ess_floor_and_variance_factor(pack, seq):
    vox = tiles(pack, 3)
    v = voxels(pack, seq, vox, 9)
    W = np.exp(v.weights.log_w)
    for k in range(9):
        m = vox == k
        assert v.ess_floor[k] == pytest.approx(1 / np.sqrt(W[m].sum() ** 2 / (W[m] ** 2).sum()), rel=1e-14)
        p = v.plans[k][0][0]
        assert p.v_raw == v.weights.v_raw_groups[k] * p.counts["v_quant_factor"]
    assert len(set(v.weights.v_raw_groups.tolist())) == 9
    n = v.n_walkers
    assert np.sum(n * v.weights.v_raw_groups) / n.sum() == pytest.approx(cell(pack, seq).weights.v_raw, rel=1e-14)


@pytest.mark.parametrize("col_name", ["one", "pw", "po", "pooled"])
def test_a_group_of_every_walker_is_the_columns_variance_factor_for_every_design(col_name):
    enc = wc.load(DATA / f"mix_{col_name}.npz")
    ref = dict(np.load(DATA / "mixture_targets.npz", allow_pickle=False))
    tab = ref[f"tab|{col_name}|seg"]
    col = wc.decode(enc, "cell", [0, 1])
    v = wr.VFactor(enc.header, tab, 1, col.n_walkers)
    v.add(0, col, [len(col.walker)])
    assert v.values_by_group(np.zeros(col.n_walkers, np.int64), 1)[0, 0] == v.values()[0]


def test_every_refused_voxel_is_named_and_nothing_is_served(pack, seq):
    vox = tiles(pack, 3)
    v = voxels(pack, seq, vox, 9)
    vq = np.array([np.exp(4 * np.max(v.weights.qexp[vox == k])) for k in range(9)])
    pred = wr.V_SAFETY * v.weights.v_raw_groups * vq
    budget = float(np.median(pred))
    want = sorted(np.flatnonzero(pred > budget).tolist())
    assert want == [1, 2, 3, 7]                              # budget 2.011210136, the median
    with pytest.raises(wr.WeightsRefusal, match=r"weights_variance_exceeds_budget.*voxels " + str(want).replace("[", r"\[")
                       .replace("]", r"\]")):
        voxels(pack, seq, vox, 9, v_budget=budget)


def test_a_partition_that_leaves_a_voxel_or_a_walker_unread_is_refused_naming_them(pack, seq):
    vox = tiles(pack, 2)
    merged = np.where(vox == 3, 2, np.where(vox == 1, 0, vox))
    with pytest.raises(wr.WeightsRefusal, match=r"weights_voxel_without_walkers.*voxels \[1, 3\]"):
        voxels(pack, seq, merged, 4)
    lone = vox.copy()
    lone[np.flatnonzero(vox == 0)[0]] = 4
    with pytest.raises(wr.WeightsRefusal, match=r"weights_voxel_too_few_walkers.*voxels \[4\]"):
        voxels(pack, seq, lone, 5)
    strata = np.zeros(pack.n_walkers, np.int64)
    strata[np.flatnonzero(vox == 2)[0]] = 1
    with pytest.raises(wr.WeightsRefusal, match=r"weights_voxel_too_few_walkers.*voxels \[2\]"):
        voxels(pack, seq, vox, 4, strata=strata)
    off = vox.copy()
    off[[7, 11]] = -1
    with pytest.raises(wr.WeightsRefusal, match=r"weights_walker_off_grid.*2 walkers, the first \[7, 11\]"):
        voxels(pack, seq, off, 4)


def test_a_start_is_wrapped_into_a_periodic_cell_before_it_is_binned():
    domain = {"box_min": [-1e-6, -1e-6, -1e-6], "box_max": [1e-6, 1e-6, 1e-6], "boundary": ["periodic", "periodic", "open"]}
    g = Grid(shape=(2, 2, 1), voxel_size_m=(1e-6, 1e-6, 2e-6), origin_m=(-0.5e-6, -0.5e-6, 0.0))
    r0 = np.array([[0.2e-6, 0.2e-6, 0], [1.2e-6, 0.2e-6, 0], [-1.3e-6, -0.2e-6, 0], [0.2e-6, 0.2e-6, 1.5e-6]])
    # (0.2, 0.2) -> (1, 1); x 1.2 wraps to -0.8 -> (0, 1); x -1.3 wraps to 0.7 -> (1, 0); z 1.5 um is off an open axis
    assert start_voxels(r0, domain, g).tolist() == [3, 1, 2, -1]


def _pooled_by_walker(col, header, tab):
    """Per walker, ``1 / sum_d (s_d / H_{d,w})``: every canonical design's factor on the walker's own loads (all of the
    column's walkers, whatever design walked them; the T1 block terms) at the PACK's shares, the header's walker counts
    over the pack's. Written out here, beside the reader's :class:`~dmipy_replay.replay.weights.reader.VFactor`."""
    h = wc.check_header(header)
    edges = h["band_edges"]
    nb, span = len(edges) - 1, len(edges) - 1 + h["n_segments"]
    kt = wr.check_resolves(col, h, tab)
    uc, cell = np.unique(col.obj * span + (col.band if col.band is not None else nb + col.seg), return_inverse=True)
    cell = cell.reshape(-1)
    kt_c = np.zeros(len(uc))
    kt_c[cell] = kt
    used = col.U[:, 0] > 0
    inv = np.zeros(col.n_walkers)
    for kind, rungs, f, mask, _ in wr.canonical_designs(h):
        rk = np.zeros((len(f), len(uc)))
        for k in range(len(f)):
            rk[k, cell] = wc.cell_kappa(col, wc.rung_table(rungs[k], nb), edges)
        blk = np.zeros(len(uc), np.int64) if kind == "walker" else uc // span
        H, _ = wr.predicted_second_moment_blocks(col.walker[used], col.n_walkers, cell[used], col.U[used], kt_c, rk, f,
                                                 blk, col.u_max)
        inv += (mask.sum() / h["n_walkers"]) / H
    return 1.0 / inv


def test_groups_use_the_packs_shares():
    """Several designs (``mix_pooled``: canonical shares 0.625 and 0.375 from the header's walker counts): a group's
    ``v_raw`` is the mean over ITS walkers of the per-walker form ``1 / sum_d (s_d / H_{d,w})`` with the PACK's shares,
    every design's factor on each walker's loads. A group holding walker-design walkers alone (voxel 0: walkers 0 .. 199)
    still combines both designs at the pack's shares: its own share of the per-(walker, object) design is 0, and a
    design's mask kept in the per-walker form (that walker's factor of the absent design dropped), the designs' means
    combined, or the group's realised shares would each give another number."""
    enc = wc.load(DATA / "mix_pooled.npz")
    ref = dict(np.load(DATA / "mixture_targets.npz", allow_pickle=False))
    col = wc.decode(enc, "cell", [0, 1])
    tab = ref["tab|pooled|seg"]
    v = wr.VFactor(enc.header, tab, 1, col.n_walkers)
    v.add(0, col, [len(col.walker)])
    designs = wr.canonical_designs(enc.header)
    assert [d[4] for d in designs] == [0.625, 0.375]
    per = _pooled_by_walker(col, enc.header, tab)
    groups = np.zeros(col.n_walkers, np.int64)               # voxel 0: walkers 0 .. 199, of the walker design alone
    groups[200:] = 1                                         # voxel 1: 50 walker-design walkers and 150 of the other
    assert not np.any(designs[1][3][groups == 0])
    got = v.values_by_group(groups, 2)[0]
    want = [float(np.mean(per[groups == g])) for g in (0, 1)]
    assert np.all(np.abs(got / want - 1.0) < 1e-12), (got, want)
    assert v.values_by_group(np.zeros(col.n_walkers, np.int64), 1)[0, 0] == v.values()[0]
    # the faults the form excludes, each a different number for voxel 0
    H = np.exp(v.logv[:, 0])
    s = np.array([d[4] for d in designs])
    g0 = groups == 0
    own_mask = 1.0 / (s[0] / H[0])                           # the absent design's factor dropped: H_A / s_A
    means = 1.0 / (s[0] / np.mean(H[0][g0]) + s[1] / np.mean(H[1][g0]))
    for wrong in (float(np.mean(own_mask[g0])), means, float(np.mean(H[0][g0]))):   # ... and the group's shares (1, 0)
        assert abs(wrong / got[0] - 1.0) > 1e-6                 # the identity above holds to 1e-12


def periodic_pack():
    """The fixture pack with its cell declared periodic in x and y over [0, 4) um: the lumen (radius 2 um, centred on
    the cell's corner) crosses the cell's faces, three quarters of its starts lying outside the cell."""
    pk = dr.read_rpk(str(PACK), allow_uncertified=True)
    sub = dict(pk.meta["substrate"])
    sub["domain"] = {**sub["domain"], "box_min": [0.0, 0.0, -8e-6], "box_max": [4e-6, 4e-6, 8e-6],
                     "boundary": ["periodic", "periodic", "open"]}
    pk.meta["substrate"] = sub
    return pk


def test_the_partition_read_wraps_a_lumen_across_the_cell_edge_before_binning(pack, seq):
    pk = periodic_pack()
    cell_grid = Grid(shape=(2, 2, 1), voxel_size_m=(2e-6, 2e-6, 16e-6), origin_m=(1e-6, 1e-6, 0.0))
    assert np.mean(np.any(pk.r0[:, :2] < 0, axis=1)) > 0.7   # most starts lie outside [0, 4) um before the wrap
    part = Phantom.partition(PackSubstrate(pk, m0=1.0), cell_grid)
    got = part.replay_weighted(seq, kappa_target=TARGET, complex_signal=True, **KW)
    # x < 0 wraps to [2, 4) um: voxel (i, j) of the [-2, 2] um tiles is (1 - i, 1 - j) here, flat 3 - v
    wrapped = 3 - tiles(pack, 2)                            # binned in the fixture's own open cell
    assert got.n_walkers.tolist() == np.bincount(wrapped, minlength=4).tolist() == [514, 491, 485, 510]
    ref = voxels(pk, seq, wrapped, 4)
    assert np.array_equal(got.signal, ref.signal)
    assert all(a == b for pa, pb in zip(got.plans, ref.plans) for qa, qb in zip(pa, pb) for a, b in zip(qa, qb))


def test_the_partition_read_at_the_reference_is_the_plain_partition_read(pack, seq):
    part = Phantom.partition(PackSubstrate(pack, m0=1.0), grid(3))
    got = part.replay_weighted(seq, kappa_target=KAPPA_REF, complex_signal=True, v_budget=8.0, weights_tol=0.25)
    plain = part.replay(seq, complex_signal=True).reshape(9, -1)
    assert np.max(np.abs(got.signal - plain)) < 1e-14
    # a grid reaching beyond the walk: every voxel but the centre one is empty, and every one is named
    empty = str([k for k in range(25) if k != 12]).replace("[", r"\[").replace("]", r"\]")
    with pytest.raises(wr.WeightsRefusal, match=r"weights_voxel_without_walkers.*voxels " + empty):
        Phantom.partition(PackSubstrate(pack, m0=1.0), Grid(shape=(5, 5, 1), voxel_size_m=(4e-6, 4e-6, 16e-6),
                                                             origin_m=(-8e-6, -8e-6, 0.0))).replay_weighted(
            seq, kappa_target=TARGET, **KW)


def test_the_pack_method_is_the_voxel_read(pack, seq):
    vox = tiles(pack, 2)
    a = pack.replay_weighted_voxels(seq, vox, n_voxels=4, tissue=Tissue(kappa_target=TARGET), complex_signal=True, **KW)
    b = voxels(pack, seq, vox, 4)
    assert np.array_equal(a.signal, b.signal) and a.plans == b.plans


@pytest.mark.parametrize("view", [None, "time", "space"], ids=["request", "time", "space"])
def test_voxel_weighted_read_refuses_similarity(pack, seq, view):
    tissue = Tissue(kappa_target=TARGET)
    if view is None:
        tissue = tissue.replace(D=2 * D)
    else:
        pack = pack.at_diffusivity(2 * D) if view == "time" else pack.at_length_scale(2)
    vox = np.zeros(pack.n_walkers, dtype=int)
    with pytest.raises(wr.WeightsRefusal, match="^weights_similarity_view_not_read:"):
        pack.replay_weighted_voxels(seq, vox, n_voxels=1, tissue=tissue, **KW)


def test_partition_weighted_read_refuses_similarity(pack, seq):
    part = Phantom.partition(PackSubstrate(pack.at_length_scale(2), m0=1.0), grid(2))
    with pytest.raises(wr.WeightsRefusal, match="^weights_similarity_view_not_read:"):
        part.replay_weighted(seq, kappa_target=TARGET, **KW)


def test_a_group_holding_two_of_three_designs_combines_all_three():
    """Three canonical designs (``mix_pooled``'s per-(walker, object) design split in two halves of the same nodes, the
    second stating its masses reversed and its own rule: two distinct densities), shares 0.625, 0.1875, 0.1875. A group
    holding walkers of two of them is the mean over its walkers of the per-walker form over ALL THREE designs at the
    pack's shares: the absent design's factor on those walkers' loads enters as the others' do."""
    enc = wc.load(DATA / "mix_pooled.npz")
    ref = dict(np.load(DATA / "mixture_targets.npz", allow_pickle=False))
    col = wc.decode(enc, "cell", [0, 1])
    tab = ref["tab|pooled|seg"]
    h = json.loads(json.dumps(enc.header))
    po = [d for d in h["reference"]["designs"] if d["kind"] == "walker_object"]
    assert len(po) == 1 and po[0]["walkers"] == [250, 400] and po[0]["rule"]["index_first"] == 250
    rev = po[0]["fractions"][::-1]
    tau = [int(t) for t in np.cumsum(np.array(rev[:-1]) * 2.0 ** 53)]   # multiples of 2^-53: exact
    h["reference"] = {**h["reference"], "designs": [d for d in h["reference"]["designs"] if d["kind"] == "walker"]
                      + [{**po[0], "walkers": [250, 325]},
                         {**po[0], "walkers": [325, 400], "fractions": rev,
                          "rule": {**po[0]["rule"], "index_first": 325, "thresholds": tau}}]}
    v = wr.VFactor(h, tab, 1, col.n_walkers)
    v.add(0, col, [len(col.walker)])
    assert [d[4] for d in v.designs] == [0.625, 0.1875, 0.1875]
    design = np.repeat([0, 1, 2], [250, 75, 75])
    groups = np.zeros(col.n_walkers, np.int64)               # voxel 0: designs 0 and 1; voxel 1: designs 0 and 2
    groups[200:250] = 1
    groups[325:400] = 1
    assert [sorted(set(design[groups == g].tolist())) for g in (0, 1)] == [[0, 1], [0, 2]]
    per = _pooled_by_walker(col, h, tab)
    got = v.values_by_group(groups, 2)[0]
    want = [float(np.mean(per[groups == g])) for g in (0, 1)]
    assert np.all(np.abs(got / want - 1.0) < 1e-12), (got, want)
    H = np.exp(v.logv[:, 0])                                 # the two halves' factors differ: three designs, not two
    assert not np.array_equal(H[1], H[2])


def test_the_partition_read_at_the_reference_is_the_plain_read_only_where_no_start_is_wrapped(pack, seq):
    pk = periodic_pack()
    cell_grid = Grid(shape=(2, 2, 1), voxel_size_m=(2e-6, 2e-6, 16e-6), origin_m=(1e-6, 1e-6, 0.0))
    part = Phantom.partition(PackSubstrate(pk, m0=1.0), cell_grid)
    got = part.replay_weighted(seq, kappa_target=KAPPA_REF, complex_signal=True, v_budget=8.0, weights_tol=0.25)
    plain = part.replay(seq, complex_signal=True).reshape(4, -1)
    assert np.all(np.isfinite(got.signal))                   # the weighted read wraps: four tiles filled
    assert np.isnan(plain).any(axis=1).tolist() == [False, True, True, True]   # the plain read: three tiles empty
    assert np.max(np.abs(got.signal[0] - plain[0])) < 1e-14  # the one tile no wrapped start reaches agrees
    open_part = Phantom.partition(PackSubstrate(pack, m0=1.0), cell_grid.__class__(
        shape=(2, 2, 1), voxel_size_m=(2e-6, 2e-6, 16e-6), origin_m=(-1e-6, -1e-6, 0.0)))
    a = open_part.replay_weighted(seq, kappa_target=KAPPA_REF, complex_signal=True, v_budget=8.0, weights_tol=0.25)
    assert np.max(np.abs(a.signal - open_part.replay(seq, complex_signal=True).reshape(4, -1))) < 1e-14


def test_the_early_refusal_names_every_voxel_of_every_kind(pack, seq):
    vox = tiles(pack, 8)                                     # 8 x 8 over the starts: four empty corners, one singleton
    with pytest.raises(wr.WeightsRefusal, match=r"^weights_voxel_too_few_walkers: .*\(voxels \[15\]; "
                       r"weights_voxel_without_walkers: voxels \[0, 7, 56, 63\]\)$") as e:
        voxels(pack, seq, vox, 64)
    assert e.value.name == "weights_voxel_too_few_walkers"


def test_the_voxel_count_is_stated_never_inferred(pack, seq):
    """``n_voxels`` is required: the 8 x 8 partition's trailing empty voxel 63 (its highest label 62) is named because the
    count is stated; a read without the count is a TypeError, not a count inferred from the labels."""
    vox = tiles(pack, 8)
    assert vox.max() == 62
    with pytest.raises(wr.WeightsRefusal, match=r"weights_voxel_without_walkers: voxels \[0, 7, 56, 63\]\)$"):
        voxels(pack, seq, vox, 64)
    with pytest.raises(TypeError, match="n_voxels"):
        replay_weighted_voxels(pack, seq, vox, tissue=Tissue(kappa_target=TARGET), **KW)
    with pytest.raises(TypeError, match="n_voxels"):
        pack.replay_weighted_voxels(seq, vox, tissue=Tissue(kappa_target=TARGET), **KW)


# ---------------------------------------------------------------------------------------------------------------------
# a refusal for the tail states the tail, on the public path
# ---------------------------------------------------------------------------------------------------------------------

def _with_log_weights(monkeypatch, make):
    """The pack's column read with its log weights replaced by ``make(log_w)``: the read's tail, chosen by the test."""
    plain = WeightsColumn.read

    def read(self, *a, **k):
        r = plain(self, *a, **k)
        return dataclasses.replace(r, log_w=make(r.log_w))
    monkeypatch.setattr(WeightsColumn, "read", read)


def _heavy(n):
    """``log(1 + Lomax(1 / 1.2))`` of ``n`` walkers from ``default_rng(20261123)``: a tail of shape 1.2."""
    return np.log1p(np.random.default_rng(20261123).pareto(1.0 / 1.2, n))


def _states(e, observable, log_w):
    """The refusal ``e`` carries, and states in its message, the tail of ``observable``'s weights ``exp(log_w)``."""
    W = np.exp(log_w)
    k_raw, k, M = wr.pareto_khat_fit(W)
    want = wr.TailDiagnostic(observable, "weights_tail_too_heavy", len(W), M, k_raw, k, wr.khat_threshold(len(W)))
    assert want in e.tails and k > want.threshold
    assert str(want) in str(e)
    assert f"S = {len(W)}, M = {M}, k-hat {k!r} (raw {k_raw!r}) above the threshold" in str(want)
    return want


def test_a_cell_refused_for_its_tail_states_its_diagnostic(pack, seq, monkeypatch):
    """A whole-cell read (``pack.replay_weighted``) whose weights have a tail of shape 1.2 is refused
    ``weights_tail_too_heavy``; the raised refusal carries S = 2000, M = 134, the raw and regularised k-hat and the
    threshold min(1 - 1/log10 2000, 0.7), in its ``tails`` and its message."""
    heavy = _heavy(pack.n_walkers)
    _with_log_weights(monkeypatch, lambda lw: heavy)
    with pytest.raises(wr.WeightsRefusal) as e:
        cell(pack, seq)
    assert e.value.name == "weights_tail_too_heavy" and len(e.value.tails) == 1
    t = _states(e.value, "measurement 0 real", heavy)
    assert (t.S, t.M, t.threshold) == (2000, 134, 1.0 - 1.0 / np.log10(2000))


def test_a_cell_too_small_for_a_tail_diagnostic_states_its_size(pack, seq):
    """A whole-cell read of 9 walkers is refused ``weights_tail_sample_too_small``; the refusal carries S = 9 and no tail
    size, k-hat or threshold (None), and says so."""
    with pytest.raises(wr.WeightsRefusal) as e:
        cell(pack.walkers(0, 9), seq)
    assert e.value.name == "weights_tail_sample_too_small"
    assert e.value.tails == (wr.TailDiagnostic("measurement 0 real", "weights_tail_sample_too_small", 9, None, None,
                                               None, None),)
    assert "measurement 0 real: S = 9 weights, fewer than KHAT_MIN_SAMPLE = 10: no tail size M, no k-hat, no threshold" \
        in str(e.value)


def test_a_voxel_refused_for_its_tail_states_its_diagnostic(pack, seq, monkeypatch):
    """A 2 x 2 voxel read whose voxel 2 holds weights with a tail of shape 1.2 is refused ``weights_tail_too_heavy``,
    naming voxel 2 alone; the raised refusal carries every refused plan's tail (2 measurements x real and imaginary
    part), each with the voxel's S, M, raw and regularised k-hat and threshold, in its ``tails`` and its message. A voxel
    of 9 walkers is refused ``weights_tail_sample_too_small``, its size stated."""
    vox = tiles(pack, 2)
    heavy = _heavy(pack.n_walkers)
    _with_log_weights(monkeypatch, lambda lw: np.where(vox == 2, heavy, lw))
    with pytest.raises(wr.WeightsRefusal, match=r"voxels \[2\]") as e:
        voxels(pack, seq, vox, 4)
    assert e.value.name == "weights_tail_too_heavy" and len(e.value.tails) == 4
    obs = [f"measurement {m} {part}: voxel 2" for m in (0, 1) for part in ("real", "imag")]
    assert sorted(t.observable for t in e.value.tails) == sorted(obs)
    for o in obs:
        t = _states(e.value, o, heavy[vox == 2])
        assert t.S == int(np.sum(vox == 2))
    monkeypatch.undo()
    small = np.where(np.arange(pack.n_walkers) < 9, 0, 1)
    with pytest.raises(wr.WeightsRefusal, match=r"voxels \[0\]") as e:
        voxels(pack, seq, small, 2)
    assert e.value.name == "weights_tail_sample_too_small" and len(e.value.tails) == 4
    assert {(t.refusal, t.S, t.M, t.khat_raw, t.khat, t.threshold) for t in e.value.tails} == {
        ("weights_tail_sample_too_small", 9, None, None, None, None)}
    assert "S = 9 weights, fewer than KHAT_MIN_SAMPLE = 10" in str(e.value)


def test_a_certified_packs_voxel_read_holds_each_voxel_to_its_certificates_sd_limit(pack, seq):
    """The voxel read of an uncertified pack states every voxel's floor and has no limit. The same pack as a view of a
    certified columnar object holds each voxel's ``v_raw`` to its certificate's line ``n_v x sd_limit^2`` at the voxel's
    own walker count: an ``sd_limit`` between the voxels' line values refuses the read by name
    (``weights_variance_exceeds_budget``), naming the voxels above it; just above the largest, it is served, the uncertified
    read's signal bit for bit, every plan stating the certificate's line and limit. Certified as an ``.rpk`` (no stated
    limit): served, no limit and no line."""
    from test_weights_replay import certified, certified_rpk
    vox = tiles(pack, 2)
    free = voxels(pack, seq, vox, 4, kappa=KAPPA_REF)
    fl = np.array([[max(q.floor for q in pair) for pair in per] for per in free.plans]).max(1)    # per voxel
    sd_a = np.array([max(np.sqrt(q.v_raw / q.n_paths) for pair in per for q in pair) for per in free.plans])
    assert all(q.floor_max is None and q.v_line is None for per in free.plans for pair in per for q in pair)
    mid = float(np.median(sd_a))
    assert sd_a.min() < mid < sd_a.max() and fl.max() < sd_a.max()
    with pytest.raises(wr.WeightsRefusal, match="^weights_variance_exceeds_budget: ") as e:
        voxels(certified(mid), seq, vox, 4, kappa=KAPPA_REF)
    assert f"voxels {np.flatnonzero(sd_a > mid).tolist()}" in str(e.value)
    top = float(np.nextafter(sd_a.max(), np.inf))
    held = voxels(certified(top), seq, vox, 4, kappa=KAPPA_REF)
    assert np.array_equal(held.signal, free.signal)
    for per in held.plans:
        for pair in per:
            for q in pair:
                assert q.floor_max == top and q.v_line == q.n_paths * top ** 2 and q.v_raw <= q.v_line
    rpk = voxels(certified_rpk(), seq, vox, 4, kappa=KAPPA_REF)
    assert np.array_equal(rpk.signal, free.signal)
    assert all((q.floor_max, q.floor_max_source, q.v_line) == (None, wr.RPK_NO_LIMIT, None)
               for per in rpk.plans for pair in per for q in pair)

