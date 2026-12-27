"""A pack of two reference designs -- one node per walker and one node per (walker, object) -- read by the balance
heuristic: the weight's identities by enumeration, the per-walker pooled predictor ``1 / sum_d (s_d / H_{d,w})`` at the
pack's shares, the tail diagnostics (k-hat, ESS) of a read and of a voxel, and the object-node rule of the simulator.

Everything here is decided without a walk: an exact enumeration of grant patterns, the prototype's recorded values, a
closed-form bound and the simulator's recorded nodes (``tools/object_nodes_reference.py``)."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from dmipy_replay.replay.weights import basis as wb
from dmipy_replay.replay.weights import column as wc
from dmipy_replay.replay.weights import reader as wr
from dmipy_replay.replay.weights.read import voxel_plans
from dmipy_replay.replay.weights.rung import rung_index, rung_of

DATA = Path(__file__).parent / "data" / "weights"
NODES = dict(np.load(DATA / "object_nodes_reference.npz", allow_pickle=False))


# ---------------------------------------------------------------------------------------------------------------------
# headers built in the test
# ---------------------------------------------------------------------------------------------------------------------

def thresholds(fractions):
    """The simulator's thresholds ``ceil(c_i 2^53)`` of requested fractions (``c_i`` their float64 running sums)."""
    c, out = np.float64(0.0), []
    for f in fractions[:-1]:
        c = np.float64(c + np.float64(f))
        out.append(int(np.ceil(np.ldexp(c, 53))))
    return out


def masses(tau):
    edges = [0] + list(tau) + [2 ** 53]
    return [float(np.ldexp(float(b - a), -53)) for a, b in zip(edges[:-1], edges[1:])]


def object_design(walkers, rungs, requested, seed, index_first):
    """A design per (walker, object): the rule's thresholds of ``requested`` and their realised masses."""
    tau = thresholds(requested)
    return {"walkers": list(walkers), "kind": "walker_object", "rungs": np.asarray(rungs, np.float64).tolist(),
            "fractions": masses(tau), "seed": seed,
            "rule": {"name": "object_nodes/1", "index_first": index_first, "thresholds": tau}}


def walker_design(walkers, rungs, fractions, seed=None):
    d = {"walkers": list(walkers), "kind": "walker", "rungs": np.asarray(rungs, np.float64).tolist(),
         "fractions": list(fractions)}
    if seed is not None:
        d["seed"] = seed
    return d


def header(n_walkers, n_objects, n_modes, designs, u_max=1.0):
    return {"n_walkers": n_walkers, "n_objects": n_objects, "band_edges": [0, 10], "bands_per_segment": 1,
            "n_segments": 1, "n_modes": n_modes, "u_max": u_max, "length_m": 1e-6, "step_s": 1e-6,
            "chunk_walkers": n_walkers, "coin_bits": 53, "p_rel_error": 1e-6, "bounce_budget": 4,
            "stochastic_rounding": {"seed": 0},
            "levels": {"walker": {"steps": [1.0] * n_modes, "rho": [0.0] * (n_modes - 1)}}, "sealed_objects": [],
            "reference": {"designs": designs}}


# ---------------------------------------------------------------------------------------------------------------------
# 1. the weight's identities, by enumeration
# ---------------------------------------------------------------------------------------------------------------------

#: two objects, three trials each (the trial variable ``u``), four nodes; the target per object
U_TRIALS = np.array([[0.3, 0.55, 0.8], [0.2, 0.45, 0.9]])
NODE_K = np.array([0.15, 0.4, 0.9, 1.6])
REQUESTED = [0.1, 0.2, 0.3, 0.4]
TARGET = np.array([0.7, 0.35])
#: the modes of the trial variable: the series of log(1 + kappa u) truncated far below 1e-12 here
M_ENUM = 30


def bernoulli(kappa, g):
    """The probability of the grant pattern ``g`` (2, 3) of the trials ``U_TRIALS`` at ``kappa`` (2,) per object: per
    object ``prod p^g (1 - p)^(1 - g)``, ``p = x / (1 + x)``, ``x = kappa u``; (2,) per object."""
    x = np.asarray(kappa, np.float64)[:, None] * U_TRIALS
    p = x / (1.0 + x)
    return np.prod(np.where(g == 1, p, 1.0 - p), 1)


def test_importance_identity_by_enumeration():
    """A walker design of four nodes (shares 0.75, its 48 walkers) and a walker_object design of the same nodes (0.25, 16
    walkers; the rule's realised masses beside its thresholds): ``W = q' / (0.75 m_A + 0.25 m_B)`` as the reader forms it
    from a float column, on every one of the 2^6 grant patterns of six trials, against the test's own Bernoulli law.
    ``sum m W = 1``, ``sum m W F = sum q' F`` and ``sum m W^2 = sum q'^2 / m`` to 1e-12."""
    tau = thresholds(REQUESTED)
    f = np.array(masses(tau))
    rungs = np.repeat(NODE_K[:, None], 2, 1)
    h = header(64, 2, M_ENUM, [walker_design((0, 48), rungs, f.tolist(), seed=3),
                               object_design((48, 64), rungs, REQUESTED, seed=11, index_first=48)])
    assert [d.share for d in wr.distinct_designs(h)] == [0.75, 0.25]       # the header's walker counts
    pats = (np.arange(64)[:, None] >> np.arange(6)[None, :]) & 1             # walker w: grant pattern w
    walker, obj, ng, U = [], [], [], []
    for w, bits in enumerate(pats):
        g = bits.reshape(2, 3)
        for o in range(2):
            walker.append(w)
            obj.append(o)
            ng.append(int(g[o].sum()))
            U.append(wb.mode_increments(U_TRIALS[o], 1.0, M_ENUM).sum(0))
    col = wc.Column("object", 64, np.array(walker), np.zeros(128, np.int64), np.array(obj), None, np.array(ng),
                    np.array(U), np.zeros(M_ENUM), 1.0, 1)
    lw, bound, _ = wr.log_weight_column(col, h, TARGET[None, :])
    assert np.max(bound) < 1e-14
    W = np.exp(lw)
    q_t = np.array([np.prod(bernoulli(TARGET, b.reshape(2, 3))) for b in pats])
    per_obj = np.array([[bernoulli(np.full(2, k), b.reshape(2, 3)) for k in NODE_K] for b in pats])   # (64, K, 2)
    m_a = np.sum(f[None, :] * np.prod(per_obj, 2), 1)
    m_b = np.prod(np.sum(f[None, :, None] * per_obj, 1), 1)
    m = 0.75 * m_a + 0.25 * m_b
    F = pats[:, :3].sum(1) - 0.3 * pats[:, 3:].sum(1) + 1.0
    assert abs(q_t.sum() - 1.0) < 1e-15 and abs(m.sum() - 1.0) < 1e-15
    assert abs(np.sum(m * W) - 1.0) < 1e-12
    assert abs(np.sum(m * W * F) - np.sum(q_t * F)) < 1e-12
    assert abs(np.sum(m * W * W) - np.sum(q_t ** 2 / m)) < 1e-12
    assert np.max(np.abs(W - q_t / m)) < 1e-12 * np.max(q_t / m)


# ---------------------------------------------------------------------------------------------------------------------
# 2. the per-walker pooled form, against the prototype
# ---------------------------------------------------------------------------------------------------------------------

#: the prototype's per-walker form at full precision and its exact grid sum (``mix_bound_full.py``): (beta, sigma) ->
#: (prototype, exact)
PROTOTYPE = {(0.8, 0.25): (1.7589465648939813, 1.6965021513438665), (0.5, 0.25): (1.6853281599936691, 1.6064734707694603),
             (0.8, 1.0): (4.894833952672615, 4.598130492492429), (0.5, 1.0): (3.713863281054236, 3.484789399530802),
             (0.8, 2.0): (213.28207922050413, 209.01105782165024), (0.5, 2.0): (109.37786917838044, 108.07297284753474)}


def test_pooled_form_from_the_readers_functions():
    """The prototype's draw (``default_rng(1)``: 21 nodes ``geomspace(0.05, 5, 21)`` at ``dirichlet(5 x 1)``), two groups
    of exposure ``e = (0.6, 0.9)``, the target ``exp(-sigma), exp(sigma)``; linear loads fed directly. Design A (one node
    per walker: one block of two groups) by the joint sum, design B (per object: a block per group) by the product of
    the one-group sums; combined per walker by :func:`~dmipy_replay.replay.weights.reader.pooled_log_second_moment` at
    shares ``beta, 1 - beta``: the prototype's value to relative 1e-11, and above the exact pooled sum."""
    rng = np.random.default_rng(1)
    kap = np.geomspace(0.05, 5, 21)
    f = rng.dirichlet(np.ones(21) * 5)
    e = np.array([0.6, 0.9])
    for (beta, sigma), (proto, exact) in PROTOTYPE.items():
        at = np.exp(np.array([-1.0, 1.0]) * sigma) * e
        ak = kap[:, None] * e[None, :]
        h_a = wr.poisson_mixture_second_moment_nd(at[None, :], ak[None, :, :], f)[0]
        h_b = np.prod([wr.poisson_mixture_second_moment(np.array([at[g]]), ak[:, g][None, :], f)[0] for g in range(2)])
        v = float(np.exp(wr.pooled_log_second_moment(np.log([[h_a], [h_b]]), [beta, 1.0 - beta]))[0])
        assert abs(v / proto - 1.0) < 1e-11, (beta, sigma, v, proto)
        assert v >= exact
        assert v <= min(h_a / beta, h_b / (1.0 - beta))                 # never above the least single-design bound


def test_the_pooled_form_in_logs():
    """``1 / sum_d (s_d / H_d)`` in logs: one design of share 1 is its factor exactly; an infinite factor adds nothing; a
    factor 0 gives 0; every factor infinite gives inf; shares must be positive."""
    with np.errstate(divide="ignore"):
        lh = np.log(np.array([[1.3, 7.0, np.inf, 0.0, np.inf], [2.0, 5.0, 4.0, 3.0, np.inf]]))
    got = np.exp(wr.pooled_log_second_moment(lh, [0.25, 0.75]))
    want = [1 / (0.25 / 1.3 + 0.75 / 2.0), 1 / (0.25 / 7.0 + 0.75 / 5.0), 4.0 / 0.75, 0.0, np.inf]
    assert np.allclose(got[:3], want[:3], rtol=1e-15, atol=0) and got[3] == 0.0 and got[4] == np.inf
    one = np.log(np.array([[1.0, 2.5, 1e300]]))
    assert np.array_equal(wr.pooled_log_second_moment(one, [1.0]), one[0])
    with pytest.raises(ValueError):
        wr.pooled_log_second_moment(lh, [0.0, 1.0])
    assert not hasattr(wr, "predicted_v_pack")                          # the least of C_d / s_d is gone


# ---------------------------------------------------------------------------------------------------------------------
# 3. one design: unchanged
# ---------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------
# 5, 6. the tail diagnostics
# ---------------------------------------------------------------------------------------------------------------------

def lomax_weights():
    """``W = 1 + Lomax(1 / xi)`` at ``xi = 0.3, 0.8, 1.2`` in that order from one generator (``khat_check.py``'s draw), n =
    10^5 each."""
    rng = np.random.default_rng(20261123)
    return {xi: 1.0 + rng.pareto(1.0 / xi, 10 ** 5) for xi in (0.3, 0.8, 1.2)}


def plan(W, label="x"):
    F = np.linspace(0.0, 1.0, len(W))
    return wr.read_plan(label, "population", F, np.log(W), np.zeros(len(W)), 1.0, v_budget=wr.BUDGET_MAX, tol=0.1,
                        n_modes=4, quant_exponent=None)


def test_khat_on_known_tails():
    """k-hat of known generalized-Pareto tails at n = 10^5 (M = 948, the floor of PSIS's tail size): the regularised value
    within 0.25 of the shape at 0.3 and 0.8 (sd 0.044 and 0.060 over 400 replications, ``tools/khat_check.py``); 0.3
    neither flagged nor refused; 0.8 and 1.2 above the threshold 0.7 and refused ``weights_tail_too_heavy`` naming k-hat
    and the threshold; equal weights have a tail of zero spread: nothing is fitted (k-hat None), the read is served with
    ``weights_tail_not_fitted`` and is not flagged heavy. Both the raw and the regularised value are stated."""
    assert wr.pareto_tail_size(10 ** 5) == 948 and wr.pareto_tail_size(400) == 60 and wr.pareto_tail_size(10) == 2
    assert wr.pareto_tail_size(100) == 20 and wr.pareto_tail_size(1000) == 94
    W = lomax_weights()
    fit = {xi: wr.pareto_khat_fit(w) for xi, w in W.items()}
    k = {xi: f[1] for xi, f in fit.items()}
    assert all(f[2] == 948 and f[1] == (948 * f[0] + 10 * 0.5) / (948 + 10) for f in fit.values())
    assert abs(k[0.3] - 0.3) <= 0.25 and abs(k[0.8] - 0.8) <= 0.25
    assert abs(fit[0.3][0] - 0.32685) < 5e-5 and abs(fit[0.8][0] - 0.73160) < 5e-5 and abs(fit[1.2][0] - 1.22478) < 5e-5
    assert abs(k[0.3] - 0.32866) < 5e-5 and abs(k[0.8] - 0.72918) < 5e-5 and abs(k[1.2] - 1.21721) < 5e-5
    light = plan(W[0.3])
    w_read = np.exp(np.log(W[0.3]))                                             # the plan's W: exp of its log weights
    assert light.served and "weights_tail_heavy" not in light.flags and light.counts["khat"] == wr.pareto_khat(w_read)
    assert (light.counts["khat_raw"], light.counts["khat"], light.counts["khat_tail"]) == wr.pareto_khat_fit(w_read)
    assert light.counts["khat_threshold"] == 0.7
    assert light.counts["ess"] == float(w_read.sum() ** 2 / np.sum(w_read ** 2))
    mid = plan(W[0.8])                                                          # k-hat 0.729: above the threshold 0.7
    assert mid.refusals == ("weights_tail_too_heavy",) and "weights_tail_heavy" in mid.flags
    between = plan(lomax_weights()[0.3] ** 2)                                   # xi 0.6: k-hat between the thresholds
    assert wr.KHAT_FLAG < between.counts["khat"] <= between.counts["khat_threshold"]
    assert between.served and "weights_tail_heavy" in between.flags
    heavy = plan(W[1.2])
    assert heavy.refusals == ("weights_tail_too_heavy",) and "weights_tail_heavy" in heavy.flags
    assert abs(heavy.counts["khat"] - k[1.2]) < 1e-9
    assert f"k-hat {heavy.counts['khat']:.4g} (raw {heavy.counts['khat_raw']:.4g})" in heavy.statistical.source
    assert "threshold min(1 - 1/log10 S, 0.7) = 0.7 at S = 100000" in heavy.statistical.source
    with pytest.raises(wr.WeightsRefusal, match="weights_tail_too_heavy"):
        heavy.check()
    unit = plan(np.ones(10 ** 5))
    assert wr.pareto_khat_fit(np.ones(10 ** 5)) == (None, None, 948) and wr.pareto_khat(np.ones(10 ** 5)) is None
    assert (unit.counts["khat"], unit.counts["khat_raw"], unit.counts["khat_tail"]) == (None, None, 948)
    assert unit.counts["khat_threshold"] == 0.7
    assert unit.served and "weights_tail_heavy" not in unit.flags and "weights_tail_not_fitted" in unit.flags
    assert "weights_tail_not_fitted" not in light.flags and "weights_tail_not_fitted" not in heavy.flags
    assert (wr.KHAT_FLAG, wr.KHAT_REFUSE, wr.KHAT_MIN_SAMPLE) == (0.5, 0.7, 10)


def test_khat_threshold_follows_the_sample_size():
    """The threshold ``min(1 - 1/log10 S, 0.7)`` (PSIS's eq. 13): 0 at 10, 0.5 at 100, 0.616 at 400, 2/3 at 1000, 0.7
    from 2155 on. A read of 400 weights whose k-hat lies between its threshold and 0.7 is refused; with fewer than 10
    weights a read has no tail diagnostic and is refused ``weights_tail_sample_too_small``."""
    assert wr.khat_threshold(10) == 0.0 and wr.khat_threshold(100) == 0.5
    assert abs(wr.khat_threshold(400) - (1 - 1 / np.log10(400))) < 1e-15 and abs(wr.khat_threshold(1000) - 2 / 3) < 1e-15
    assert wr.khat_threshold(2154) < 0.7 and wr.khat_threshold(2155) == 0.7 and wr.khat_threshold(10 ** 6) == 0.7
    w = mid_tail_400()
    p = plan(w)
    assert p.counts["khat_tail"] == 60 and p.counts["khat_threshold"] == wr.khat_threshold(400)
    assert wr.khat_threshold(400) < p.counts["khat"] <= wr.KHAT_REFUSE
    assert p.refusals == ("weights_tail_too_heavy",) and "= 0.6157 at S = 400" in p.statistical.source
    small = plan(np.array([1.0, 2.0, 0.5, 1.5, 1.0, 3.0, 0.2, 1.0, 0.8]))
    assert small.refusals == ("weights_tail_sample_too_small",) and np.isfinite(small.value)
    assert all(small.counts[c] is None for c in ("khat", "khat_raw", "khat_tail", "khat_threshold"))
    assert "weights_tail_heavy" not in small.flags
    with pytest.raises(ValueError, match="KHAT_MIN_SAMPLE"):
        wr.pareto_khat(np.ones(9))


#: the seed of a 400-weight tail whose k-hat (0.6454, raw 0.6696) lies between the threshold at S = 400 and 0.7
MID_SEED = 13


def mid_tail_400():
    """400 weights ``1 + Lomax(1 / 0.65)`` from ``default_rng(MID_SEED)``: k-hat between the threshold at S = 400 and
    0.7."""
    return 1.0 + np.random.default_rng(MID_SEED).pareto(1.0 / 0.65, 400)


def test_khat_reads_the_largest_weights():
    """The tail is the largest weights: the same values reversed, shuffled or with the smallest ones changed read the
    same k-hat; the largest ones moved change it."""
    W = lomax_weights()[0.8]
    k = wr.pareto_khat(W)
    assert wr.pareto_khat(W[::-1]) == k and wr.pareto_khat(np.random.default_rng(0).permutation(W)) == k
    low = W.copy()
    low[np.argsort(W)[:1000]] = 1.0
    assert wr.pareto_khat(low) == k
    high = W.copy()
    high[np.argsort(W)[-10:]] *= 50.0
    assert wr.pareto_khat(high) > k + 0.05
    with pytest.raises(ValueError):
        wr.pareto_khat(np.array([1.0]))


def test_voxel_tail_refusal_is_per_voxel():
    """Four voxels: voxel 2 holds the ``xi = 1.2`` weights, the others unit weights. Only voxel 2 is refused, by name, its
    plan naming its k-hat; the others are served, their tails of zero spread not fitted (k-hat None)."""
    heavy = lomax_weights()[1.2]
    sizes = [500, 700, len(heavy), 600]
    vox = np.repeat(np.arange(4), sizes)
    W = np.ones(len(vox))
    W[vox == 2] = heavy
    rng = np.random.default_rng(5)
    x = rng.normal(size=len(vox))
    plans = voxel_plans(x, np.ones(len(vox)), np.log(W), np.zeros(len(vox)), None, np.ones(4), vox, 4,
                        v_budget=wr.BUDGET_MAX, tol=0.1, n_modes=4)
    assert [p.refusals for p in plans] == [(), (), ("weights_tail_too_heavy",), ()]
    assert plans[2].observable == "voxel 2" and f"k-hat {plans[2].counts['khat']:.4g}" in plans[2].statistical.source
    assert [p.counts["khat"] for p in plans] == [None, None, wr.pareto_khat(np.exp(np.log(heavy))), None]
    assert ["weights_tail_not_fitted" in p.flags for p in plans] == [True, True, False, True]


#: the seed of 400 light-tailed weights ``1 + Lomax(1 / 0.3)`` (k-hat 0.357, below KHAT_FLAG and the threshold 0.616 at
#: S = 400): a read of them is inside its budget (V 2.0 against BUDGET_MAX 10) and fine in its tail
FLOOR_SEED = 2
#: a limit on the floor for the read-level tests below (a certified pack's comes from its certificate)
LIMIT = 1e-2


def floor_plan(scale, **kw):
    """The read of the FLOOR_SEED weights with ``F = scale x linspace(0, 1, 400)``: its floor (its own standard error) is
    proportional to ``scale``, its weights, V and k-hat are not."""
    W = 1.0 + np.random.default_rng(FLOOR_SEED).pareto(1.0 / 0.3, 400)
    return wr.read_plan("x", "population", scale * np.linspace(0.0, 1.0, len(W)), np.log(W), np.zeros(len(W)), 1.0,
                        v_budget=wr.BUDGET_MAX, tol=0.1, n_modes=4, quant_exponent=None, **kw)


def test_a_read_whose_floor_exceeds_its_floor_max_is_refused_by_name_inside_its_budget():
    """The reader card: a weighted read is served only where its own floor is within its limit and k-hat < 0.7. A read of
    400 light-tailed weights, V inside its budget and k-hat below its threshold, whose floor is 0.0208, held to
    floor_max = 1e-2: its statistical term is refused ``weights_floor_exceeds_maximum``, the term's source naming the
    floor, the limit and where the limit came from, and nothing else is the reason. The plan states the limit."""
    assert "weights_floor_exceeds_maximum" in wr.REFUSALS and not hasattr(wr, "FLOOR_MAX")    # no module-wide limit
    p = floor_plan(1.0, floor_max=LIMIT, floor_max_source="the test's limit")
    assert p.v_predicted <= p.v_budget <= wr.BUDGET_MAX                         # inside the budget
    assert p.counts["khat"] < wr.KHAT_FLAG < p.counts["khat_threshold"]          # the tail is fine
    assert p.floor > LIMIT and (p.floor_max, p.floor_max_source) == (LIMIT, "the test's limit")
    assert p.refusals == ("weights_floor_exceeds_maximum",) and not p.served and p.tail is None
    assert p.statistical.value is None and f"floor {p.floor:.4g}" in p.statistical.source
    assert "above floor_max = 0.01 (the test's limit)" in p.statistical.source
    assert p.as_dict()["floor_max"] == LIMIT
    with pytest.raises(wr.WeightsRefusal, match="^weights_floor_exceeds_maximum:") as e:
        p.check()
    assert e.value.name == "weights_floor_exceeds_maximum" and e.value.tails == ()


def test_the_same_read_with_its_floor_at_or_just_under_its_floor_max_is_served():
    """The read of the test above held to a limit just above its floor, and to its floor exactly: served, and bit for bit
    the plan it is with no limit but for the limit it states (the check refuses; it changes no served number)."""
    import dataclasses
    free = floor_plan(1.0)
    for limit in (free.floor / 0.995, free.floor):
        p = floor_plan(1.0, floor_max=limit)
        assert p.served and p.statistical.value == p.floor == free.floor and p.floor_max == limit
        assert p.floor_max_source == "floor_max= (the caller's)"
        p.check()
        assert dataclasses.replace(p, floor_max=None, floor_max_source=None) == free


def test_with_no_floor_max_a_read_states_its_floor_and_is_held_to_no_limit():
    """``floor_max`` None (an uncertified pack's read with no caller's limit): the read of floor 0.0208 is served, its
    floor stated; its plan states no limit, and its dict carries no ``floor_max`` key (as with no ``uncertified``)."""
    p = floor_plan(1.0, uncertified="uncertified pack")
    assert p.served and p.floor > LIMIT and p.statistical.value == p.floor
    assert (p.floor_max, p.floor_max_source, p.uncertified) == (None, None, "uncertified pack")
    d = p.as_dict()
    assert d["floor"] == p.floor and d["uncertified"] == "uncertified pack" and "floor_max" not in d
    with pytest.raises(ValueError, match="positive, finite"):
        floor_plan(1.0, floor_max=0.0)


def certified_meta(floor=0.005):
    return {"fidelity": {"per_voxel": {"floor_median": floor, "grid": {}}}}


def limit(value=0.01, where="x/certificate.json figures.sd_limit"):
    return wr.CertificateLimit(value, where)


def test_the_limit_is_the_certificates_promise_and_a_caller_may_tighten_it_never_loosen_it():
    """:func:`certified_floor_max`: a certified columnar object's limit is its certificate's PROMISE
    (``certificate.json`` ``figures.sd_limit``, read at open), never the header's measured ``floor_median``; the
    caller's smaller ``floor_max`` is the limit, an equal one too, a larger one is refused by name
    (``weights_floor_max_above_certificate``), not clamped. A certificate stating no ``sd_limit`` (or an invalid one) is
    refused by name (``weights_certificate_limit_absent``). A certified ``.rpk`` (no certificate limit): the caller's
    limit, else none, its source saying why. An uncertified header: the caller's limit, else none."""
    assert wr.CERTIFICATE_LIMIT_KEY == "figures.sd_limit"
    where = "x/certificate.json figures.sd_limit"
    assert wr.certified_floor_max(certified_meta(), None, limit()) == (0.01, f"the certificate's figures.sd_limit ({where})")
    lim, src = wr.certified_floor_max(certified_meta(), 0.005, limit())
    assert lim == 0.005 and src.startswith("floor_max= (the caller's)") and "figures.sd_limit = 0.01" in src
    assert wr.certified_floor_max(certified_meta(), 0.01, limit())[0] == 0.01
    with pytest.raises(wr.WeightsRefusal, match="^weights_floor_max_above_certificate:.*0.03 above") as e:
        wr.certified_floor_max(certified_meta(), 0.03, limit())
    assert e.value.name == "weights_floor_max_above_certificate"
    for value in (None, -1.0, 0.0, float("nan"), float("inf"), "0.01"):
        with pytest.raises(wr.WeightsRefusal, match=r"^weights_certificate_limit_absent: .*\(x/certificate\.json figures\.sd_limit \(value"):
            wr.certified_floor_max(certified_meta(), None, limit(value))
        with pytest.raises(wr.WeightsRefusal, match="^weights_certificate_limit_absent:"):
            wr.certified_floor_max(certified_meta(), 0.001, limit(value))          # a caller's limit is no promise
    for meta in (certified_meta(), {}, certified_meta(None)):                 # a certified .rpk: no stated limit
        assert wr.certified_floor_max(meta) == (None, wr.RPK_NO_LIMIT)
        lim, src = wr.certified_floor_max(meta, 0.5)
        assert lim == 0.5 and src.startswith("floor_max= (the caller's)") and ".rpk header states no per-voxel" in src
    unc = {"uncertified": "uncertified pack"}
    assert wr.certified_floor_max(unc, None, limit()) == (None, None)        # the label decides, as at open
    assert wr.certified_floor_max(unc) == (None, None)
    assert wr.certified_floor_max(unc, 0.5) == (0.5, "floor_max= (the caller's)")
    for bad in (0.0, -1e-3, float("nan"), float("inf"), "x"):
        with pytest.raises(ValueError, match="positive, finite"):
            wr.certified_floor_max(unc, bad)


def test_a_read_whose_khat_equals_its_threshold_is_refused_and_one_just_below_is_served(monkeypatch):
    """The card: served only where k-hat < 0.7, strictly. The FLOOR_SEED read (k-hat 0.357, S = 400) with the cap
    KHAT_REFUSE set to its own k-hat, so :func:`khat_threshold` is exactly its k-hat: refused
    ``weights_tail_too_heavy``; with the cap one float above its k-hat: served, the plan of the unpatched read."""
    free = floor_plan(1.0)
    k = free.counts["khat"]
    monkeypatch.setattr(wr, "KHAT_REFUSE", k)
    at = floor_plan(1.0)
    assert at.counts["khat_threshold"] == at.counts["khat"] == k
    assert at.refusals == ("weights_tail_too_heavy",) and at.tail.threshold == k
    assert "at or above the threshold" in at.statistical.source
    monkeypatch.setattr(wr, "KHAT_REFUSE", float(np.nextafter(k, 1.0)))
    below = floor_plan(1.0)
    assert below.counts["khat"] == k < below.counts["khat_threshold"]
    assert below.served and below.statistical.value == free.statistical.value == below.floor


def cert_plan(v_raw, sd, scale=1.0, **kw):
    """The FLOOR_SEED read (S = 400) of a certified columnar object whose certificate states ``sd_limit = sd``: its
    ``v_raw`` stated, held to the certificate's line ``400 x sd^2`` (a), its k-hat to the threshold (b) and its floor to
    ``sd`` (c), as :func:`certified_floor_max` resolves it."""
    W = 1.0 + np.random.default_rng(FLOOR_SEED).pareto(1.0 / 0.3, 400)
    lim, src = wr.certified_floor_max(certified_meta(), None, limit(sd))
    return wr.read_plan("x", "population", scale * np.linspace(0.0, 1.0, len(W)), np.log(W), np.zeros(len(W)), v_raw,
                        v_budget=wr.BUDGET_MAX, tol=0.1, n_modes=4, quant_exponent=None, floor_max=lim,
                        floor_max_source=src, certificate_limit=limit(sd), **kw)


def test_a_certified_columnar_read_is_held_to_its_certificates_line_on_v_raw_just_under_served_just_over_refused():
    """Rule (a): a certified columnar object's read is served only where ``v_raw <= n x sd_limit^2``, the certificate's
    own line (hold (b), ``n_v >= V_v / sd^2``), with no factor. At the line exactly and one float under it: served; one
    float over it: refused ``weights_variance_exceeds_budget``, the plan stating the line and its source. A read of
    ``v_raw`` 8 (``V_SAFETY x v_raw`` = 16 above BUDGET_MAX) under a line of 9: served by the certificate's line, and
    refused by the budget when read without it (a .rpk or an uncertified pack: unchanged). ``v_budget`` above
    BUDGET_MAX is still refused by name. An invalid limit is refused by name."""
    sd = 0.05
    line = 400 * sd ** 2
    for v in (line, float(np.nextafter(line, 0.0))):
        p = cert_plan(v, sd)
        assert p.served and p.v_line == line and p.v_raw == v and p.floor < sd
        assert p.v_line_source == ("n_v x sd_limit^2 = 400 x 0.05^2, the certificate's line on v_raw "
                                   "(x/certificate.json figures.sd_limit); v_raw includes the column's rounding "
                                   "factor v_q, so a rounded column is never looser than its certificate")
        assert p.as_dict()["v_line"] == line
    over = cert_plan(float(np.nextafter(line, np.inf)), sd)
    assert over.refusals == ("weights_variance_exceeds_budget",) and over.v_line == line
    assert "the certificate's line" in over.statistical.source and "not used" in over.statistical.source
    with pytest.raises(wr.WeightsRefusal, match=r"^weights_variance_exceeds_budget: .*v_raw 1 above the line 1 \(n_v x "
                                                r"sd_limit\^2 = 400 x 0\.05\^2"):
        over.check()
    p = cert_plan(8.0, 0.15)                                        # line 9: the certificate's worst cells' case
    assert p.v_predicted == 16.0 > wr.BUDGET_MAX and p.v_line == pytest.approx(9.0) and p.served
    budget = wr.read_plan("x", "population", np.linspace(0.0, 1.0, 400),
                          np.log(1.0 + np.random.default_rng(FLOOR_SEED).pareto(1.0 / 0.3, 400)), np.zeros(400), 8.0,
                          v_budget=wr.BUDGET_MAX, tol=0.1, n_modes=4, quant_exponent=None)
    assert budget.refusals == ("weights_variance_exceeds_budget",) and budget.v_line is None
    assert "v_line" not in budget.as_dict()
    beyond = wr.read_plan("x", "population", np.linspace(0.0, 1.0, 400), np.zeros(400), np.zeros(400), 1.0,
                          v_budget=2 * wr.BUDGET_MAX, tol=0.1, n_modes=4, quant_exponent=None,
                          certificate_limit=limit(sd))
    assert beyond.refusals == ("weights_budget_beyond_validated_range",)
    for bad in (None, 0.0, -1.0, float("nan"), float("inf"), "0.01"):
        with pytest.raises(wr.WeightsRefusal, match="^weights_certificate_limit_absent:"):
            wr.read_plan("x", "population", np.linspace(0.0, 1.0, 400), np.zeros(400), np.zeros(400), 1.0,
                         v_budget=wr.BUDGET_MAX, tol=0.1, n_modes=4, quant_exponent=None, certificate_limit=limit(bad))


def test_a_certified_columnar_read_under_its_line_is_refused_at_its_khat_threshold(monkeypatch):
    """Rule (b) beside (a): ``v_raw`` under the certificate's line, the k-hat cap set to the read's own k-hat: refused
    ``weights_tail_too_heavy`` (strictly below the threshold is served); one float above: served."""
    free = cert_plan(1.0, 0.06)
    assert free.served and free.v_raw < free.v_line
    k = free.counts["khat"]
    monkeypatch.setattr(wr, "KHAT_REFUSE", k)
    at = cert_plan(1.0, 0.06)
    assert at.counts["khat_threshold"] == k and at.refusals == ("weights_tail_too_heavy",)
    monkeypatch.setattr(wr, "KHAT_REFUSE", float(np.nextafter(k, 1.0)))
    assert cert_plan(1.0, 0.06).served


def test_a_certified_columnar_read_under_its_line_is_refused_for_a_floor_just_over_sd_limit():
    """Rule (c) beside (a): ``v_raw`` under the line (1 against 1.44), the observable scaled so the read's floor is just
    over ``sd_limit`` = 0.06: refused ``weights_floor_exceeds_maximum`` naming the certificate's field; just under it:
    served."""
    sd = 0.06
    f1 = cert_plan(1.0, sd).floor
    over = cert_plan(1.0, sd, scale=1.001 * sd / f1)
    assert over.v_raw < over.v_line and over.floor > sd
    assert over.refusals == ("weights_floor_exceeds_maximum",)
    assert "the certificate's figures.sd_limit" in over.statistical.source
    under = cert_plan(1.0, sd, scale=0.999 * sd / f1)
    assert under.served and under.floor < sd


#: the review's input (round 1, minor 2): eight zero weights, then 0.840454457443934 and 1. Its two exceedances over the
#: third largest weight (0) are 0.840454457443934 and 1, for which the Zhang-Stephens grid holds a candidate theta = 0
ZERO_CANDIDATE = np.array([0.0] * 8 + [0.840454457443934, 1.0])


def test_a_zero_candidate_is_the_exponential_member():
    """The grid of the review's input holds ``theta = 0`` exactly, where ``n (log(theta / k) + k - 1)`` reads ``0 / 0``.
    The candidate is the generalized Pareto law's exponential member: ``k(0) = 0`` and its profile log likelihood the
    limit ``n (-log mean x - 1)``, so the estimate is finite and continuous there: within ``10 eps`` of the estimate with
    the candidate moved to ``+-eps``, ``eps = 1e-9``, where the formula has its own value (the posterior mean of theta
    moves by at most ``eps``; measured 3.6e-12). Never a NaN taken as 0: the estimate is not 0 and
    a read of the weights states it (S = 10: M = 2, threshold 0)."""
    x = np.sort(ZERO_CANDIDATE)[-2:] - np.sort(ZERO_CANDIDATE)[-3]
    n, m = len(x), 30 + int(np.sqrt(len(x)))
    theta = 1.0 / x[-1] + (1.0 - np.sqrt(m / (np.arange(1, m + 1) - 0.5))) / (3.0 * x[int(n / 4 + 0.5) - 1])
    assert np.count_nonzero(theta == 0.0) == 1                                  # the case is reached
    got = wr.gpd_shape_zhang_stephens(x)

    def moved(eps):
        th = np.where(theta == 0.0, eps, theta)
        k = -np.mean(np.log1p(-th[:, None] * x[None, :]), axis=1)
        ll = n * (np.log(th / k) + k - 1.0)
        w = 1.0 / np.sum(np.exp(ll[None, :] - ll[:, None]), axis=1)
        keep = w >= 10 * np.finfo(np.float64).eps
        w, th = w[keep] / np.sum(w[keep]), th[keep]
        return float(np.mean(np.log1p(-np.sum(th * w) * x)))
    assert np.isfinite(got) and got != 0.0
    assert abs(got - moved(1e-9)) < 1e-8 and abs(got - moved(-1e-9)) < 1e-8
    k_raw, k, M = wr.pareto_khat_fit(ZERO_CANDIDATE)
    assert (k_raw, M) == (got, 2) and k == (2 * got + 10 * 0.5) / (2 + 10)
    with np.errstate(divide="ignore"):                                          # the zero weights' log: -inf
        p = plan(ZERO_CANDIDATE)
    assert p.counts["khat_raw"] == got and p.counts["khat_threshold"] == 0.0
    assert p.refusals == ("weights_tail_too_heavy",) and p.tail == wr.TailDiagnostic("x", "weights_tail_too_heavy", 10,
                                                                                     2, got, k, 0.0)


# ---------------------------------------------------------------------------------------------------------------------
# 7. the moved records
# ---------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------
# 8, 9. the object-node rule
# ---------------------------------------------------------------------------------------------------------------------

def _draw(name, meta):
    """The pairs ``tools/object_nodes_reference.py`` drew (its ``draw``), redrawn; held to the recorded digest."""
    rng = np.random.default_rng(meta[name]["draw_seed"])
    seed = int(rng.integers(0, 2 ** 63))
    index = rng.integers(0, meta[name]["index_max"], meta[name]["n_draw"]).astype(np.uint64)
    obj = rng.integers(0, meta[name]["n_objects"], meta[name]["n_draw"]).astype(np.uint64)
    h = hashlib.sha256()
    for a in (np.array([seed], np.uint64), index, obj):
        h.update(np.ascontiguousarray(a).tobytes())
    assert h.hexdigest() == str(NODES[f"{name}|draw_digest"])
    return seed, index, obj


def test_object_node_rule_is_the_simulators():
    """``rung_of`` on the realised masses is the simulator's integer node rule bit for bit, against the recorded file
    (dmipy-sim a195336b): 10^5 (seed, stable index, object) triples at K = 5 and K = 201 and every boundary value ``m in
    {tau_i - 1, tau_i}``. The masses' cumulative sums are the thresholds exactly. The recorded reference is what CI holds;
    the live comparison below runs only where that simulator is importable."""
    meta = json.loads(str(NODES["meta"]))
    assert meta["simulator_commit"].startswith("a195336b")
    for name in ("K5", "K201"):
        tau = NODES[f"{name}|thresholds"].astype(object).tolist()
        real = NODES[f"{name}|masses"]
        assert real.tolist() == masses(tau) and tau == thresholds(NODES[f"{name}|fractions"].tolist())
        assert np.array_equal(np.cumsum(real)[:-1] * 2.0 ** 53, np.array(tau, np.float64))
        seed, index, obj = _draw(name, meta)
        assert int(NODES[f"{name}|seed"]) == seed
        assert np.array_equal(rung_of(seed, real, index, obj), NODES[f"{name}|node"])
        edge = NODES[f"{name}|edge_m"]
        assert len(edge) == 2 * len(tau)
        assert np.array_equal(rung_index(edge.astype(np.float64) * 2.0 ** -53, real), NODES[f"{name}|edge_node"])


def _rule_header():
    """Four walkers of one rung, then 16 walkers drawing per (walker, object) from K = 5 nodes, the simulator's run of
    stable indices from 1000; node ``k`` of object ``o`` at ``0.1 (k + 1) + 0.01 o``."""
    meta = json.loads(str(NODES["meta"]))
    run = meta["run"]
    req = NODES["K5|fractions"].tolist()
    rungs = 0.1 * (np.arange(5)[:, None] + 1) + 0.01 * np.arange(run["objects"])[None, :]
    designs = [walker_design((0, 4), np.full((1, run["objects"]), 0.2), [1.0]),
               object_design((4, 4 + run["walkers"]), rungs, req, int(NODES["K5|seed"]), run["first"])]
    return header(4 + run["walkers"], run["objects"], 4, designs), rungs, run


def test_object_rule_header_refusals():
    """Each refusal of the walker_object rule by name (``weights_header_field_invalid``); ``own_reference`` at
    ``index_first`` 1000 reproduces the simulator's recorded nodes of the run."""
    h, rungs, run = _rule_header()
    wc.check_header(h)
    W = run["walkers"]
    rows_w = np.repeat(np.arange(4, 4 + W), run["objects"])
    rows_o = np.tile(np.arange(run["objects"]), W)
    col = wc.Column("object", 4 + W, rows_w, np.zeros(len(rows_w), np.int64), rows_o, None,
                    np.zeros(len(rows_w), np.int64), np.ones((len(rows_w), 4)), np.zeros(4), 1.0, 1)
    kr = wc.own_reference(h, col)
    want = NODES["K5|run_node"].astype(np.int64)                    # (walkers, objects), stable indices 1000 ..
    assert np.array_equal(kr, rungs[want.reshape(-1), rows_o])
    # the stable index, not the pack's: index_first 4 (the pack's own index) draws other nodes
    h4 = json.loads(json.dumps(h))
    h4["reference"]["designs"][1]["rule"]["index_first"] = 4
    assert not np.array_equal(wc.own_reference(h4, col), kr)

    def refused(edit, match):
        bad = json.loads(json.dumps(h))
        edit(bad["reference"]["designs"][1])
        with pytest.raises(wc.CodecRefusal, match=r"^weights_header_field_invalid: .* \(reference\.designs\[1\]\." + match):
            wc.check_header(bad)
    refused(lambda d: d.pop("rule"), r"rule = None")
    refused(lambda d: d["rule"].pop("index_first"), r"rule = ")
    refused(lambda d: d["rule"].update(extra=1), r"rule = ")
    refused(lambda d: d.update(rule="object_nodes/1"), r"rule = ")
    refused(lambda d: d["rule"].update(name="object_nodes/2"), r"rule\.name")
    refused(lambda d: d["rule"].update(index_first=-1), r"rule\.index_first")
    refused(lambda d: d["rule"].update(index_first=1000.0), r"rule\.index_first")
    refused(lambda d: d["rule"].update(thresholds=d["rule"]["thresholds"][:-1]), r"rule\.thresholds")
    refused(lambda d: d["rule"].update(thresholds=d["rule"]["thresholds"][::-1]), r"rule\.thresholds")
    refused(lambda d: d["rule"].update(thresholds=[-1] + d["rule"]["thresholds"][1:]), r"rule\.thresholds")
    refused(lambda d: d["rule"].update(thresholds=d["rule"]["thresholds"][:-1] + [2 ** 53 + 1]), r"rule\.thresholds")
    refused(lambda d: d["rule"].update(thresholds=[float(t) for t in d["rule"]["thresholds"]]), r"rule\.thresholds")
    # the requested fractions are not the masses (F5): refused, naming the first that differs
    req = NODES["K5|fractions"].tolist()
    assert masses(thresholds(req)) != req
    refused(lambda d: d.update(fractions=req), r"fractions\[0\]")
    refused(lambda d: d["rule"].update(thresholds=[t + 1 for t in d["rule"]["thresholds"]]), r"fractions\[0\]")
    # a design per walker: its rule (optional) is not read
    hw = json.loads(json.dumps(h))
    hw["reference"]["designs"][0]["rule"] = {"ticket": "any"}
    wc.check_header(hw)


def test_own_reference_refuses_a_bad_span_by_name_even_past_check_header(monkeypatch):
    """``own_reference`` re-checks each design's ``walkers`` span and refuses a bad one by naming the field
    (``reference.designs[i].walkers``). ``check_header`` refuses the same span first on the public path, so the test passes
    ``check_header`` by to reach the second check."""
    h, rungs, run = _rule_header()
    bad = json.loads(json.dumps(h))
    bad["reference"]["designs"][1]["walkers"] = [0.5, 3]
    monkeypatch.setattr(wc, "check_header", lambda header: None)
    W = run["walkers"]
    rows_w = np.repeat(np.arange(4, 4 + W), run["objects"])
    rows_o = np.tile(np.arange(run["objects"]), W)
    col = wc.Column("object", 4 + W, rows_w, np.zeros(len(rows_w), np.int64), rows_o, None,
                    np.zeros(len(rows_w), np.int64), np.ones((len(rows_w), 4)), np.zeros(4), 1.0, 1)
    with pytest.raises(wc.CodecRefusal, match=r"reference\.designs\[1\]\.walkers: two integer endpoints"):
        wc.own_reference(bad, col)


def test_a_design_may_offer_a_rung_it_never_draws_but_not_a_negative_share_or_a_sum_other_than_one():
    """``fractions`` of 0 is allowed (a rung offered and never drawn); a negative one and a sum that is not one are refused."""
    def checked(fractions):
        d = walker_design((0, 4), [[0.1, 0.1], [0.2, 0.2]], fractions, seed=3)
        return wc.check_header(header(4, 2, 4, [d]))

    checked([0.0, 1.0])
    checked([1.0, 0.0])
    for bad in ([-0.25, 1.25], [0.5, 0.25], [0.6, 0.6], [0.0, 0.0]):
        with pytest.raises(wc.CodecRefusal, match=r"^weights_header_field_invalid: .*\(reference\.designs\[0\]\.fractions: "):
            checked(bad)
