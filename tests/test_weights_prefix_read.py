"""Validate the stored two-segment column and compare weighted reads with independently summed trials."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay.weights import basis as wb
from dmipy_replay.replay.weights import column as wc
from dmipy_replay.replay.weights import pack as wpk
from dmipy_replay.replay.weights.read import WeightedReplay, WeightsColumn, target_table
from dmipy_replay.spec.tissue import Tissue

DATA = Path(__file__).parent / "data"
W = DATA / "weights"
REC = json.loads((W / "two_segment.json").read_text())
Z = np.load(W / "two_segment.npz", allow_pickle=False)
META = REC["meta"]
TENSORS = {k: Z[k] for k in Z.files if wpk.is_column_tensor(k)}
TRIALS = {k: Z[f"trial_{k}"] for k in ("walker", "seg", "obj", "u", "granted")}
EXT = json.loads((W / "one_pack_extents.json").read_text())

# copied from tests/test_weights_replay.py: the pack's D, the column's length unit, the reference's kappa* and the read's budgets
D = 2e-9
LENGTH = 1e-6
KAPPA_REF = 0.025 * D / LENGTH
KAPPA_TARGET = np.array([0.5, 0.6, 0.7]) * KAPPA_REF            # per object, m/s
V_BUDGET, WEIGHTS_TOL = 8.0, 0.25


def column():
    """The fixture's column, read from its tensors as a pack's is."""
    return wpk.pack_column(META, wpk.ArraySource(TENSORS))


def held_header():
    """The fixture's header as a read holds it (each design's ``rungs`` from the pack's rung table tensor), as JSON: a copy
    a test may change."""
    h = wpk.resolve_header(META["compression"]["channels"]["permeability_weights"]["header"], wpk.ArraySource(TENSORS))
    return json.loads(json.dumps({**h, "reference": {"designs": [{**d, "rungs": d["rungs"].tolist()}
                                                                 for d in h["reference"]["designs"]]}}))


@pytest.fixture(scope="module")
def col():
    return column()


@pytest.fixture(scope="module")
def table(col):
    return target_table(col.to_column_units(KAPPA_TARGET, D), col.n_bands, col.n_objects)


# ---------------------------------------------------------------------------------------------- 1. the format's column
def test_the_column_matches_the_stored_header_and_tensor_schema():
    v = REC["format_checks"]
    assert v["weights_flag_refusals"] == v["weights_header_refusals"] == v["weights_refusals"] == v["unchecked"] == []
    assert set(v["tensors_known"]) == set(TENSORS) and wpk.rungs_name(0) in TENSORS
    h = META["compression"]["channels"]["permeability_weights"]["header"]
    assert [d["rungs_sha256"] for d in h["reference"]["designs"]] == [wpk.rungs_sha256(TENSORS[wpk.rungs_name(0)])] * 2
    assert [n for n, _ in enumerate(wpk.stored_tables(h))] == [0] and len(wpk.stored_tables(h)) == 1
    assert tuple(h) == wc.HEADER_FIELDS                                              # the writer's keys are the client's list
    assert wpk.column_block(META, TENSORS) is not None
    assert wc.check_header(wpk.resolve_header(h, wpk.ArraySource(TENSORS))) is not None
    assert {f"wcol_walker_s{s:03d}_trials" for s in (0, 1)} <= set(TENSORS)


def test_the_fixture_is_the_stated_one(col):
    h = col.header
    assert (h["n_walkers"], h["chunk_walkers"], h["n_objects"], h["sealed_objects"]) == (256, 128, 3, [2])
    assert (h["band_edges"], h["bands_per_segment"], h["n_segments"], h["n_modes"]) == ([0, 40, 90], 1, 2, 4)
    assert col.levels == ("walker", "object") and h["stochastic_rounding"] == {"seed": 429}
    ds = h["reference"]["designs"]
    assert [d["walkers"] for d in ds] == [[0, 128], [128, 256]] and [d["seed"] for d in ds] == [11, 12]
    assert all(d["kind"] == "walker" and d["fractions"] == [0.1, 0.15, 0.2, 0.25, 0.3] for d in ds)
    assert all(np.asarray(d["rungs"]).shape == (5, 3) and not np.any(np.asarray(d["rungs"])[:, 2]) for d in ds)
    assert not np.any(TRIALS["obj"] == 2)                                            # no trial on the sealed object
    # the committed unrounded sums are the trials' modes
    for w, s, o, S in zip(Z["row_walker"], Z["row_seg"], Z["row_obj"], Z["row_S"]):
        k = (TRIALS["walker"] == w) & (TRIALS["seg"] == s) & (TRIALS["obj"] == o)
        assert np.allclose(S, wb.mode_increments(TRIALS["u"][k], h["u_max"], 4).sum(0), rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------------------------- 2. the duration rule
def check_selection(c, table):
    """The prefix/full selection at the edges: ``(0,)`` at 40 steps, ``(0, 1)`` just past and at 90, refused at 91."""
    st = c.step_s
    assert c.read(table, 40 * st).needs.segments == (0,)
    assert c.read(table, 40 * st + st / 2).needs.segments == (0, 1)
    assert c.read(table, 90 * st).needs.segments == (0, 1)
    with pytest.raises(wc.CodecRefusal, match="weights_horizon_beyond_column"):
        c.read(table, 91 * st)


def test_a_read_ending_by_the_prefix_edge_reads_segment_0_and_a_longer_one_both(col, table):
    check_selection(col, table)
    assert col.read(table, 40 * col.step_s).needs.bands == (0,) and col.needs(table, 90 * col.step_s).bands == (0, 1)


def _reach_with_le(self, duration_s):
    """The planted fault: the bands whose start edge is AT OR below the read's last step (``<=`` for ``<``)."""
    n_steps = int(np.ceil(float(duration_s) / self.step_s - 1e-9))
    edges = self.band_edges
    if n_steps > edges[-1]:
        raise wc.CodecRefusal("weights_horizon_beyond_column", f"{n_steps} steps")
    bands = tuple(int(b) for b in np.nonzero(edges[:-1] <= n_steps)[0])
    return bands, tuple(sorted({b // self.bands_per_segment for b in bands}))


def test_planted_a_band_starting_at_the_reads_end_is_read_and_the_selection_check_fails(monkeypatch, table):
    monkeypatch.setattr(WeightsColumn, "_reach", _reach_with_le)
    with pytest.raises(AssertionError):
        check_selection(column(), table)


# ------------------------------------------------------------------------------- 3. the one pack's 26 points
def one_pack_column():
    """A column of the one pack's step and band edges (the fixture's other fields): what the client's rule reads of it."""
    h = held_header()
    h.update(step_s=float(EXT["step_s"]), band_edges=EXT["band_edges"])
    return WeightsColumn(wc.Encoded(h, {}))


def check_one_pack(duration_of):
    """For every served point: the client's segments are the bands below the stored end step; NEXI-U's 20 read segment 0 (the
    prefix), FEXI's 6 both. ``duration_of(point)`` is the duration the client is given."""
    c = one_pack_column()
    tab = target_table(0.01, c.n_bands, c.n_objects)
    got = {}
    for p in EXT["points"]:
        assert p["segments"] == [i for i, e in enumerate(EXT["band_edges"][:-1]) if e < p["end_step"]]   # segment start precedes the end step
        got[p["label"]] = c.needs(tab, duration_of(p)).segments
        assert list(got[p["label"]]) == p["segments"], p["label"]
    nexi = [got[p["label"]] for p in EXT["points"] if p["protocol"] == "NEXI-U"]
    fexi = [got[p["label"]] for p in EXT["points"] if p["protocol"] == "FEXI-L"]
    assert len(nexi) == 20 and set(nexi) == {(0,)} and len(fexi) == 6 and set(fexi) == {(0, 1)}


def test_acquisition_extents_select_the_required_segments():
    assert EXT["step_s"] == repr(0.135 / 983097) and EXT["band_edges"] == [0, 436932, 983097]
    assert len(EXT["points"]) == 26
    assert float(EXT["step_s"]) * 436932 == pytest.approx(0.06, rel=1e-15)            # the prefix edge is 60 ms
    assert max(float(p["extent_s"]) for p in EXT["points"] if p["protocol"] == "NEXI-U") == pytest.approx(58.791e-3, abs=5e-7)
    assert {p["read"] for p in EXT["points"] if p["protocol"] == "NEXI-U"} == {"prefix"}
    check_one_pack(lambda p: float(p["extent_s"]))


def test_planted_the_window_taken_as_the_duration_fails_the_one_pack_check():
    with pytest.raises((AssertionError, wc.CodecRefusal)):
        check_one_pack(lambda p: 0.135)


# --------------------------------------------------------------------------------------------- 4. the weights are right
def reference(col, table, segments, pooled=True):
    """Per walker, independently of the reader: ``log(L_target / m)`` from the trials of ``segments`` (``L_kappa = prod
    kappa^granted / (1 + kappa u)`` over the trials, each on its object), ``m = sum_d s_d sum_k f_dk L_dk`` the pack's density
    over every design ``d`` of the header (``s_d`` its share of the walkers, ``k`` its nodes); and ``delta``, the largest over the
    designs and their nodes of ``sum over the read's rows and modes of |c_j(target) - c_j(node)| step_j`` from the decoded
    rows' layout (an object-level row per walker, segment and object met). ``pooled=False`` is the planted fault: ``m`` the
    walker's own design's ``sum_k f_k L_k`` alone."""
    h = col.header
    n, u_max, M = h["n_walkers"], h["u_max"], h["n_modes"]
    steps = np.asarray(h["levels"]["object"]["steps"], np.float64)
    kt = table[0]                                                                  # per object (one value every band)
    designs = h["reference"]["designs"]
    lw, delta = np.zeros(n), np.zeros(n)
    for w in range(n):
        sel = (TRIALS["walker"] == w) & np.isin(TRIALS["seg"], segments)
        o, u, g = TRIALS["obj"][sel], TRIALS["u"][sel], TRIALS["granted"][sel]
        cells = sorted({(int(s), int(ob)) for s, ob in zip(TRIALS["seg"][sel], o)})

        def log_L(kappa_obj):
            k = kappa_obj[o]
            return float(np.sum(np.where(g, np.log(k), 0.0)) - np.sum(np.log1p(k * u)))
        terms, dl = [], []
        for d in designs:
            a, b = d["walkers"]
            if not pooled and not a <= w < b:
                continue
            share = 1.0 if not pooled else (b - a) / n
            for node, f in zip(np.asarray(d["rungs"], np.float64), d["fractions"]):
                terms.append(np.log(share * f) + log_L(node))
                dl.append(sum(float(np.sum(np.abs(wb.coefficients(kt[ob], u_max, M) - wb.coefficients(node[ob], u_max, M))
                                           * steps)) for _, ob in cells))
        terms = np.asarray(terms)
        mx = terms.max()
        lw[w] = log_L(kt) - (mx + np.log(np.sum(np.exp(terms - mx))))
        delta[w] = max(dl) if cells else 0.0
    return lw, delta


def check_weights(read, ref_lw, ref_delta):
    """``|log_w - reference| <= bound + delta + 1e-12`` per walker, and ``delta`` the reference's to 1e-12 relative."""
    assert read.log_w.shape == read.bound.shape == read.delta.shape == ref_lw.shape
    excess = np.abs(read.log_w - ref_lw) - (read.bound + read.delta + 1e-12)
    assert np.all(excess <= 0.0), (int(np.argmax(excess)), float(excess.max()))
    assert np.allclose(read.delta, ref_delta, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("steps, segments", [(40, (0,)), (90, (0, 1))], ids=["prefix", "full"])
def test_the_weight_is_the_marginal_over_the_nodes_within_its_stated_bounds(col, table, steps, segments):
    r = col.read(table, steps * col.step_s)
    assert r.needs.segments == segments and r.needs.level == "object"
    lw, delta = reference(col, table, segments)
    check_weights(r, lw, delta)
    assert np.all(r.delta > 0) and np.all(r.delta < 1e-2) and float(np.max(np.abs(r.log_w))) > 0.05   # the read is not trivial


def test_planted_segment_1_folded_into_the_prefix_read_fails_the_weights_check(col, table):
    lw, delta = reference(col, table, (0,))
    full = col.read(table, 90 * col.step_s)
    with pytest.raises(AssertionError):
        check_weights(full, lw, delta)


def test_planted_the_own_nodes_weight_in_place_of_the_marginal_fails_the_weights_check(col, table):
    from dmipy_replay.replay.weights.rung import rung_of
    r = col.read(table, 90 * col.step_s)
    lw, delta = reference(col, table, (0, 1))
    h = col.header
    own = np.zeros_like(lw)
    for d in h["reference"]["designs"]:
        nodes = np.asarray(d["rungs"], np.float64)
        ws = np.arange(*d["walkers"])
        for w, k in zip(ws, rung_of(d["seed"], d["fractions"], ws)):
            sel = TRIALS["walker"] == w
            o, u, g = TRIALS["obj"][sel], TRIALS["u"][sel], TRIALS["granted"][sel]
            kt, kr = table[0][o], nodes[k][o]
            own[w] = np.sum(np.where(g, np.log(kt / kr), 0.0)) - np.sum(np.log1p(kt * u) - np.log1p(kr * u))
    assert np.array_equal(Z["node"], np.concatenate([rung_of(d["seed"], d["fractions"], np.arange(*d["walkers"]))
                                                     for d in h["reference"]["designs"]]))     # the nodes that walked them
    with pytest.raises(AssertionError):
        check_weights(type(r)(r.needs, own, r.bound, r.qexp, r.delta, r.v_raw, r.n_modes), lw, delta)


def differing_designs():
    """The fixture's column with the second design's density changed (its nodes doubled, its fractions reversed): the two
    designs differ, so the weight's pooling over them (``m = sum_d s_d m_d``) is not any one design's marginal."""
    meta = json.loads(json.dumps(META))
    d1 = meta["compression"]["channels"]["permeability_weights"]["header"]["reference"]["designs"][1]
    doubled = 2.0 * np.asarray(TENSORS[wpk.rungs_name(0)], np.float64)
    d1["rungs_sha256"] = wpk.rungs_sha256(doubled)                     # the second design's own table: the pack's second tensor
    d1["fractions"] = d1["fractions"][::-1]
    return wpk.pack_column(meta, wpk.ArraySource({**TENSORS, wpk.rungs_name(1): doubled}))


@pytest.mark.parametrize("steps, segments", [(40, (0,)), (90, (0, 1))], ids=["prefix", "full"])
def test_two_differing_designs_are_pooled_by_their_shares(table, steps, segments):
    c = differing_designs()
    ds = c.header["reference"]["designs"]
    assert not np.array_equal(ds[0]["rungs"], ds[1]["rungs"]) and ds[0]["fractions"] != ds[1]["fractions"]
    r = c.read(table, steps * c.step_s)
    assert r.needs.segments == segments
    lw, delta = reference(c, table, segments)
    check_weights(r, lw, delta)
    own, _ = reference(c, table, segments, pooled=False)
    assert float(np.max(np.abs(own - lw))) > 1e-2                         # the pooling moves the weights: the case has teeth


def test_planted_a_weight_not_pooled_over_the_designs_fails_the_weights_check(table):
    c = differing_designs()
    r = c.read(table, 90 * c.step_s)
    lw, delta = reference(c, table, (0, 1))
    own, _ = reference(c, table, (0, 1), pooled=False)
    with pytest.raises(AssertionError):
        check_weights(type(r)(r.needs, own, r.bound, r.qexp, r.delta, r.v_raw, r.n_modes), lw, delta)


# ---------------------------------------------------------------------------------------- 5. the weighted replay of each read
@pytest.fixture(scope="module")
def single_rung_pack():
    """The first 256 walkers of the single-rung permeability reference."""
    source = W / "permeable_weights.rpk"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == "8a8984a1b127721510b2518d3deec01d882a40c5c4cfaad77a7daa233b713e3c"
    return dr.read_rpk(str(source), allow_uncertified=True).walkers(0, 256)


@pytest.fixture(scope="module")
def plain_pack(single_rung_pack):
    """The same walkers with the weight column removed."""
    meta = json.loads(json.dumps(single_rung_pack.meta))
    del meta["compression"]["channels"]["permeability_weights"]
    meta["replay_envelope"]["permeability_weights"] = False
    return dr.ReplayPack(dict(single_rung_pack.arrays), meta)


@pytest.fixture(scope="module")
def toy(plain_pack):
    """The same walkers with the two-segment column (its ``step_s`` the pack's ``dt``, its last edge within the walk)."""
    meta = json.loads(json.dumps(plain_pack.meta))
    meta["compression"]["channels"]["permeability_weights"] = META["compression"]["channels"]["permeability_weights"]
    meta["replay_envelope"]["permeability_weights"] = True
    p = dr.ReplayPack({**dict(plain_pack.arrays), **TENSORS}, meta)
    assert p.weights.step_s == p.dt and p.weights.band_edges[-1] * p.dt <= p.meta["walk_params"]["T_max"]
    return p


SHORT = dict(delta=0.0015, Delta=0.0035)        # ends at 32.7 steps: inside segment 0
LONG = dict(delta=0.003, Delta=0.006)           # ends at 57.7 steps: inside segment 1


def seq(t):
    return dr.pgse([[1, 0, 0], [0, 0, 1]], t["delta"], t["Delta"], gradient_strengths=0.04, slew_rate=200.0)


@pytest.mark.parametrize("t, segments", [(SHORT, (0,)), (LONG, (0, 1))], ids=["prefix", "full"])
def test_a_weighted_replay_of_each_read(toy, plain_pack, t, segments):
    s = seq(t)
    out = toy.replay_weighted(s, tissue=Tissue(kappa_target=KAPPA_TARGET), v_budget=V_BUDGET, weights_tol=WEIGHTS_TOL)
    assert isinstance(out, WeightedReplay) and np.all(np.isfinite(out.signal)) and out.signal.shape == (2,)
    assert out.weights.needs.segments == segments and out.weights.needs.level == "object"
    assert all(p.served for pair in out.plans for p in pair)
    assert out.read_plan.K == plain_pack.plan(s).K                            # the plan of the same paths
    with pytest.raises(ValueError, match="^read_needs_permeability:"):
        toy.plan(s)
    print(f"\n{segments}: {out.weights.needs}; signal {out.signal}; V predicted {out.plans[0][0].v_predicted:.4g}")


def test_the_plain_replay_refuses_kappa_target_and_a_pack_without_a_column_refuses_the_weighted_read(toy, plain_pack):
    s = seq(SHORT)
    with pytest.raises(ValueError, match="^read_needs_permeability:"):
        toy.replay(s, tissue=Tissue(kappa_target=KAPPA_TARGET))
    with pytest.raises(ValueError, match="kappa_target is read from the replay pack's weight column by replay_weighted"):
        plain_pack.replay(s, tissue=Tissue(kappa_target=KAPPA_TARGET))
    assert plain_pack.weights is None
    with pytest.raises(wc.CodecRefusal, match="^weights_column_absent"):
        plain_pack.replay_weighted(s, tissue=Tissue(kappa_target=KAPPA_TARGET), v_budget=V_BUDGET, weights_tol=WEIGHTS_TOL)


def test_the_column_does_not_change_the_plain_replay(toy, plain_pack, single_rung_pack):
    for t in (SHORT, LONG):
        s = seq(t)
        assert np.array_equal(single_rung_pack.replay(s), plain_pack.replay(s))
        with pytest.raises(ValueError, match="^read_needs_permeability:"):
            toy.replay(s)


GOLDEN = np.load(W / "plain_replay_main.npz", allow_pickle=False)
GOLDEN_SPEC = json.loads(bytes(GOLDEN["spec"]).decode())
GOLDEN_KEYS = sorted(k for k in GOLDEN.files if k != "spec")
# The largest array magnitude sets the rounding tolerance.
GOLDEN_ULP = 4.0


def test_the_plain_replay_is_mains_on_the_fixture_packs():
    """Naive replay of every fixture pack at the sequences ``tools/plain_replay_golden.py`` recorded under main 0ccb249 (the
    command in its docstring): the same arrays, to the last place up to the machine's rounding."""
    assert GOLDEN_SPEC["client_commit"] == "0ccb249" and len(GOLDEN_KEYS) == 19
    assert len(GOLDEN_SPEC["served"]) == 7 and "weights/permeable_weights.rpk" in GOLDEN_SPEC["served"]
    exact = 0
    for rel, names in GOLDEN_SPEC["served"].items():
        p = dr.read_rpk(str(DATA / rel), allow_uncertified=True)
        for name in names:
            want = GOLDEN[f"{rel}|{name}"]
            seq = dr.pgse(GOLDEN_SPEC["directions"], **GOLDEN_SPEC["sequences"][name])
            got = np.asarray(p.replay(seq, estimator="naive", tol=0.25))   # recorded under the plan of 0.25
            assert got.shape == want.shape and got.dtype == want.dtype, (rel, name)
            assert np.all(np.abs(got - want) <= GOLDEN_ULP * np.spacing(np.max(np.abs(want)))), (rel, name)
            exact += bool(np.array_equal(got, want))
    print(f"\nplain replay vs main 0ccb249: {exact} of {len(GOLDEN_KEYS)} arrays exactly equal, all within {GOLDEN_ULP:g} ulp")


# ----------------------------------------------------------------------------------------------- 6. the header's keys
def _header():
    return held_header()


def test_a_header_lacking_coin_bits_is_refused_by_its_name():
    h = _header()
    del h["coin_bits"]
    with pytest.raises(wc.CodecRefusal, match="^weights_header_field_missing: .*coin_bits"):
        wc.check_header(h)


RUNG_32, RUNG_64 = "rung_float32_kappa_factor_x_length_over_D/1", "rung_float64_kappa_over_D_x_radius_x_factor/1"


@pytest.mark.parametrize("bits, rule", [(32, None), (53, None), (32, RUNG_32), (64, RUNG_64)])
def test_a_header_with_the_rung_rule_of_its_coin_is_read(bits, rule):
    h = dict(_header(), coin_bits=bits)
    if rule is not None:
        h["rung_rule"] = rule
    wc.check_header(h)


@pytest.mark.parametrize("bits, rule, refusal", [
    (64, None, "weights_header_field_missing: .*rung_rule"),
    (64, RUNG_32, "weights_header_field_invalid: .*rung_rule .*coin_bits = 64"),
    (32, RUNG_64, "weights_header_field_invalid: .*rung_rule .*coin_bits = 32"),
    (53, RUNG_64, "weights_header_field_invalid: .*rung_rule .*coin_bits = 53"),
    (64, "", "weights_header_field_invalid: .*rung_rule"),
])
def test_a_header_without_the_rung_rule_of_its_coin_is_refused_by_name(bits, rule, refusal):
    h = dict(_header(), coin_bits=bits)
    if rule is not None:
        h["rung_rule"] = rule
    with pytest.raises(wc.CodecRefusal, match="^" + refusal):
        wc.check_header(h)


def test_the_old_header_level_seed_is_refused_by_its_name():
    h = _header()
    h["seed"] = 5
    with pytest.raises(wc.CodecRefusal, match="^weights_header_field_invalid: .*seed: not a field of the weight column"):
        wc.check_header(h)


def test_a_design_of_several_nodes_without_its_seed_is_refused_by_its_name():
    h = _header()
    del h["reference"]["designs"][1]["seed"]
    with pytest.raises(wc.CodecRefusal, match=r"^weights_header_field_missing: .*reference\.designs\[1\]\.seed"):
        wc.check_header(h)


@pytest.mark.parametrize("key, value, name", [
    ("p_rel_error", 1.5, "weights_header_field_invalid"), ("bounce_budget", 0, "weights_header_field_invalid"),
    ("stochastic_rounding", {"seed": 1, "extra": 2}, "weights_header_field_invalid"),
    ("stochastic_rounding", {}, "weights_header_field_missing"), ("sealed_objects", [3], "weights_header_field_invalid")])
def test_the_writers_declarations_are_checked_for_their_form(key, value, name):
    h = _header()
    h[key] = value
    with pytest.raises(wc.CodecRefusal, match=f"^{name}"):
        wc.check_header(h)


def test_a_node_on_a_sealed_object_and_a_rule_that_is_not_an_object_are_refused():
    h = _header()
    h["reference"]["designs"][0]["rungs"][2][2] = 0.01
    with pytest.raises(wc.CodecRefusal, match="^weights_header_field_invalid: .*sealed"):
        wc.check_header(h)
    h = _header()
    h["reference"]["designs"][0]["rule"] = "a ticket"
    with pytest.raises(wc.CodecRefusal, match="^weights_header_field_invalid: .*rule"):
        wc.check_header(h)


def test_a_designs_rule_is_accepted_and_not_read(table):
    reads = []
    for rule in (None, {"ticket": "one"}, {"ticket": "two", "nodes": 201}):
        meta = json.loads(json.dumps(META))
        if rule is not None:
            for d in meta["compression"]["channels"]["permeability_weights"]["header"]["reference"]["designs"]:
                d["rule"] = rule
        reads.append(wpk.pack_column(meta, wpk.ArraySource(TENSORS)).read(table, 90 * column().step_s))
    for r in reads[1:]:
        assert np.array_equal(r.log_w, reads[0].log_w) and np.array_equal(r.delta, reads[0].delta)
