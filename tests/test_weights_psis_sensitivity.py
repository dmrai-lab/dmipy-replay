"""The PSIS sensitivity diagnostic of a heavy read: a statement beside ``heavy_tail``, never a served value.

A served read with ``KHAT_FLAG <= k-hat < KHAT_REFUSE`` states ``psis_sensitivity``: how far its value would move if its
few largest weights were Pareto-smoothed (``psis_shift``, ``psis_shift_over_se``, ``psis_sigma``). Held here: it is
absent below 0.5 (and on refused reads); the served value, the standard error and every other field are bit-equal with
and without it; the smoothing is round 1's (``tools/research/psis_validate.py``, the method note
``docs/research/psis.md``) bit for bit on synthetic Pareto weights; and it is smoothed once per weight vector."""
import importlib.util
import json
import struct
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay.weights import reader as wr
from dmipy_replay.spec.tissue import Tissue

ROOT = Path(__file__).resolve().parent.parent
PACK = ROOT / "tests" / "data" / "weights" / "permeable_weights.rpk"
KAPPA_REF = 0.025 * 2e-9 / 1e-6
KW = dict(v_budget=8.0, tol=0.25, n_modes=4, quant_exponent=None)
KEYS = {"psis_shift", "psis_shift_over_se", "psis_sigma"}


def round1():
    """Round 1's script, loaded from its file (numpy only at import)."""
    spec = importlib.util.spec_from_file_location("psis_validate_round1", ROOT / "tools" / "research" / "psis_validate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pareto(S, k, seed):
    rng = np.random.default_rng(seed)
    W = np.exp(np.log(rng.pareto(1 / k, S) + 1.0))          # the weights a read of log W forms, exactly
    return W, rng


def bits(x):
    return struct.pack("<d", x)


def without(plan):
    d = plan.as_dict()
    d.pop("psis_sensitivity", None)
    return json.dumps(d, sort_keys=True, default=repr)


def KHAT_BAND(k):
    return wr.KHAT_FLAG <= k < wr.KHAT_REFUSE


def read(F, W, **kw):
    return wr.read_plan("x", "population", F, np.log(W), np.zeros(W.size), 1.0, **KW, **kw)


def test_the_diagnostic_is_stated_exactly_where_heavy_tail_is():
    seen = {"heavy": 0, "light": 0, "refused": 0}
    for k in (0.1, 0.3, 0.45, 0.55, 0.62, 0.68, 0.8, 1.0):
        for seed in range(4):
            W, rng = pareto(5800, k, seed)
            p = read(rng.uniform(-1, 1, W.size), W)
            khat = p.counts["khat"]
            if p.heavy_tail is not None:
                seen["heavy"] += 1
                assert KHAT_BAND(khat) and p.served
                assert set(p.psis_sensitivity) == KEYS and p.as_dict()["psis_sensitivity"] == p.psis_sensitivity
            else:
                seen["light" if p.served else "refused"] += 1
                assert p.psis_sensitivity is None and "psis_sensitivity" not in p.as_dict()
                if p.served:
                    assert khat < wr.KHAT_FLAG                        # below 0.5: the fields are absent
    assert all(seen.values()), seen                                   # each kind occurs in the sweep


def test_light_reads_of_the_fixture_state_no_diagnostic():
    pack = dr.read_rpk(str(PACK), allow_uncertified=True)
    seq = dr.pgse([[1, 0, 0], [0, 0, 1]], 0.006, 0.02, bvalues=[1e9, 3e9])
    out = pack.replay_weighted(seq, tissue=Tissue(kappa_target=0.6 * KAPPA_REF), v_budget=8.0, weights_tol=0.25,
                               tol=1e-3)
    for p in (p for pair in out.plans for p in pair):
        assert p.counts["khat"] < wr.KHAT_FLAG and p.psis_sensitivity is None
        assert "psis_sensitivity" not in p.as_dict()


@pytest.mark.parametrize("k,seed", [(0.55, 0), (0.6, 1), (0.65, 2), (0.69, 3)])
def test_the_served_value_and_se_are_bit_equal_with_and_without_the_diagnostic(k, seed):
    W, rng = pareto(23000, k, seed)
    W /= W.mean()
    strata = np.arange(W.size) % 3
    n_heavy = 0
    for j in range(4):
        F = rng.uniform(-1, 1, W.size) + (j == 3) * np.log(W)           # one observable that lives in the tail
        on = read(F, W, strata=strata)
        off = read(F, W, strata=strata, psis_sensitivity=False)
        assert off.psis_sensitivity is None
        assert bits(on.value) == bits(off.value)
        assert bits(on.floor) == bits(off.floor) and bits(on.statistical.value) == bits(off.statistical.value)
        assert on.terms == off.terms and on.flags == off.flags and on.counts == off.counts
        assert without(on) == without(off)
        n_heavy += on.psis_sensitivity is not None
    assert n_heavy == 4


def test_the_smoothing_and_the_shift_are_round_1s_on_synthetic_pareto_weights():
    r1 = round1()
    compared = 0
    for k in (0.5, 0.6, 0.69):
        for S in (5800, 23000):
            W, rng = pareto(S, k, 11)
            Ws, info = wr.pareto_smooth(W)
            Ws1, info1 = r1.psis(W)
            assert np.array_equal(Ws, Ws1)                               # the smoothed weights, bit for bit
            assert (info["k"], info["k_raw"], info["sigma"], info["M"], info["u"]) == \
                (info1["k"], info1["k_raw"], info1["sigma"], info1["M"], info1["u"])
            assert info["k"] == wr.pareto_khat(W)                       # the gate's k-hat
            for c in (5.0, 50.0):
                F = (W > c).astype(np.float64)                           # round 1's synthetic observable h = 1{W > c}
                p = read(F, W)
                if p.psis_sensitivity is None:
                    assert not KHAT_BAND(p.counts["khat"])
                    continue
                est_r, _ = r1.snis(F, W)
                est_s, _ = r1.snis(F, Ws1)
                assert p.psis_sensitivity["psis_shift"] == est_s - est_r                       # bit for bit
                one = r1.read_one(F[None, :], W, 1.0)                    # the script's own path (a (1, S) matrix)
                assert p.psis_sensitivity["psis_shift"] == pytest.approx(one["est_s"][0] - one["est_r"][0],
                                                                         rel=1e-9, abs=1e-15)
                assert p.psis_sensitivity["psis_shift_over_se"] == p.psis_sensitivity["psis_shift"] / p.floor
                assert p.psis_sensitivity["psis_sigma"] == info1["sigma"]
                compared += 1
    assert compared >= 6


def test_one_smoothing_per_weight_vector(monkeypatch):
    calls = []
    real = wr.pareto_smooth
    monkeypatch.setattr(wr, "pareto_smooth", lambda W: calls.append(len(W)) or real(W))
    W, rng = pareto(5800, 0.6, 1)
    tail = wr.WeightsTail(np.log(W))
    plans = [wr.read_plan("x", "p", rng.uniform(-1, 1, W.size), np.log(W), np.zeros(W.size), 1.0, tail=tail, **KW)
             for _ in range(6)]
    assert all(p.psis_sensitivity is not None for p in plans) and calls == [W.size]


def test_pareto_smooth_refuses_what_the_fit_refuses_and_keeps_a_tail_without_spread():
    with pytest.raises(ValueError, match="finite and non-negative"):
        wr.pareto_smooth(np.array([1.0] * 20 + [np.inf]))
    Ws, info = wr.pareto_smooth(np.ones(400))
    assert np.array_equal(Ws, np.ones(400)) and info["k"] is None and info["sigma"] is None
