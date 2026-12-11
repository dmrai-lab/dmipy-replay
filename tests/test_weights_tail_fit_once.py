"""The tail of a weight vector is fitted ONCE per read group, however many observables are read on it.

Every observable of a read group (each measurement's real and imaginary part) is read on the same weights, and the tail
fit (:func:`~dmipy_replay.replay.weights.reader.pareto_khat_fit`) depends on the weights alone. The callers build one
:class:`~dmipy_replay.replay.weights.reader.WeightsTail` per weight vector and pass it to every ``read_plan``; the plans
are the plans read without it, bit for bit. Held here with a counter on ``pareto_khat_fit``.

Fixture: ``permeable_weights.rpk`` and the PGSE of ``test_weights_replay`` (x and z, b 1e9 and 3e9), as
``test_weights_voxels``; the mixture columns of ``test_weights_chunked`` for ``read_column``."""
import json
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.phantom.grid import Grid
from dmipy_replay.phantom.partition import start_voxels
from dmipy_replay.replay.weights import column as wc
from dmipy_replay.replay.weights import reader as wr
from dmipy_replay.replay.weights.read import replay_weighted_voxels, voxel_plans, voxel_tails
from dmipy_replay.spec.tissue import Tissue

DATA = Path(__file__).parent / "data" / "weights"
PACK = DATA / "permeable_weights.rpk"
KAPPA_REF = 0.025 * 2e-9 / 1e-6
KW = dict(v_budget=8.0, weights_tol=0.25, tol=1e-3)


@pytest.fixture(scope="module")
def pack():
    return dr.read_rpk(str(PACK), allow_uncertified=True)


@pytest.fixture(scope="module")
def seq():
    return dr.pgse([[1, 0, 0], [0, 0, 1]], 0.006, 0.02, bvalues=[1e9, 3e9])


@pytest.fixture
def fits(monkeypatch):
    """Every call of ``pareto_khat_fit``, by the size of the weight vector it fits."""
    seen = []
    real = wr.pareto_khat_fit

    def counted(W):
        seen.append(len(W))
        return real(W)
    monkeypatch.setattr(wr, "pareto_khat_fit", counted)
    return seen


def dumped(plan):
    return json.dumps(plan.as_dict(), sort_keys=True, default=repr)


def test_one_fit_per_read_group_in_the_measurement_loop(pack, seq, fits):
    out = pack.replay_weighted(seq, tissue=Tissue(kappa_target=0.6 * KAPPA_REF), complex_signal=True, **KW)
    n_obs = sum(len(pair) for pair in out.plans)
    assert n_obs >= 4                                       # several observables on one weight vector ...
    assert fits == [pack.n_walkers]                         # ... and ONE fit


def test_one_fit_per_voxel_per_read_group(pack, seq, fits):
    step = 2e-6
    grid = Grid(shape=(2, 2, 1), voxel_size_m=(step, step, 16e-6), origin_m=(-1e-6, -1e-6, 0.0))
    vox = start_voxels(pack.r0, pack.meta["substrate"]["domain"], grid)
    out = replay_weighted_voxels(pack, seq, vox, n_voxels=4, tissue=Tissue(kappa_target=0.6 * KAPPA_REF),
                                 complex_signal=True, **KW)
    assert sum(len(pair) for pair in out.plans[0]) >= 4
    assert sorted(fits) == sorted(np.bincount(vox, minlength=4).tolist())     # one fit per voxel, not per observable


def heavy(S=4000, k=0.6, seed=3):
    rng = np.random.default_rng(seed)
    W = rng.pareto(1 / k, S) + 1.0
    return np.log(W / W.mean()), rng.uniform(-1, 1, (6, S))


def test_voxel_plans_with_shared_tails_are_the_plans_without_them(fits):
    log_w, F = heavy()
    vox = np.arange(log_w.size) % 3
    args = (np.ones(log_w.size), log_w, np.zeros(log_w.size), None, np.ones(3), vox, 3)
    kw = dict(v_budget=8.0, tol=0.25, n_modes=4)
    own = [voxel_plans(f, *args, **kw) for f in F]
    assert len(fits) == 3 * len(F)                          # the fallback: each call fits its voxels
    del fits[:]
    tails = voxel_tails(log_w, vox, 3)
    shared = [voxel_plans(f, *args, **kw, tails=tails) for f in F]
    assert len(fits) == 3                                   # shared: one fit per voxel for all six observables
    assert [[dumped(p) for p in ps] for ps in own] == [[dumped(p) for p in ps] for ps in shared]
    assert any("weights_tail_heavy" in p.flags for ps in shared for p in ps)
    with pytest.raises(ValueError, match="tails: one per voxel"):
        voxel_plans(F[0], *args, **kw, tails=tails[:2])


def test_a_plan_with_a_shared_tail_is_the_plan_without_it_bit_for_bit(fits):
    for S, k in ((9, 0.6), (400, 0.3), (4000, 0.6), (4000, 0.9)):
        log_w, F = heavy(S, k)
        tail = wr.WeightsTail(log_w)
        for f in F:
            kw = dict(v_budget=8.0, tol=0.25, n_modes=4, quant_exponent=None)
            assert dumped(wr.read_plan("x", "p", f, log_w, np.zeros(S), 1.0, **kw)) == \
                dumped(wr.read_plan("x", "p", f, log_w, np.zeros(S), 1.0, tail=tail, **kw))


def test_a_tail_of_other_weights_is_refused():
    log_w, F = heavy()
    other = wr.WeightsTail(log_w[::-1])
    with pytest.raises(ValueError, match="not the WeightsTail of this read's log_w"):
        wr.read_plan("x", "p", F[0], log_w, np.zeros(log_w.size), 1.0, v_budget=8.0, tol=0.25, n_modes=4,
                     quant_exponent=None, tail=other)


def test_a_failed_fit_is_raised_for_every_observable_and_attempted_once(fits):
    log_w = np.zeros(400)
    log_w[3] = np.inf                                       # a non-finite weight: the fit refuses it
    tail = wr.WeightsTail(log_w)
    for _ in range(3):
        with pytest.raises(ValueError, match="finite and non-negative"), np.errstate(all="ignore"):
            wr.read_plan("x", "p", np.linspace(0, 1, 400), log_w, np.zeros(400), 1.0, v_budget=8.0, tol=0.25,
                         n_modes=4, quant_exponent=None, tail=tail)
    assert len(fits) == 1


def test_read_column_reads_several_observables_on_one_fit(fits):
    enc = wc.load(DATA / "mix_one.npz")
    tab = dict(np.load(DATA / "mixture_targets.npz", allow_pickle=False))["tab|one|seg"]
    col = wc.decode(enc, "walker", [0, 1])
    F = np.random.default_rng(5).uniform(-1, 1, (5, enc.header["n_walkers"]))
    one = [wr.read_column(f"obs {i}", "p", f, col, enc.header, tab, v_budget=8.0, tol=0.25) for i, f in enumerate(F)]
    assert len(fits) == len(F)
    del fits[:]
    many = wr.read_column([f"obs {i}" for i in range(len(F))], "p", F, col, enc.header, tab, v_budget=8.0, tol=0.25)
    assert len(fits) == 1 and len(many) == len(F)
    assert [dumped(p) for p in one] == [dumped(p) for p in many]
    with pytest.raises(ValueError, match="one per row of F"):
        wr.read_column(["a"], "p", F, col, enc.header, tab, v_budget=8.0, tol=0.25)
