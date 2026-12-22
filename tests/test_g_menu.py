"""The g-ratio menu read (requests, the 21-column read, the limits, the nearest valid request) and the multi-echo
gradient echo, on a pack WRITTEN by dmipy-sim main (1c1085bc) with the released grouped layout (``tests/data/g_menu``,
made by ``tools/make_g_menu_fixture.py``; no dmipy-sim here).

Frozen beside the pack: the writer's ``salted-hash/2`` bucket and sign of every subset key and source, the requests,
each one's statistics from the menu's definitions, and the reference read 'Q0' (Legendre P0..P5 means over the whole
radius range, per-quartile spread, the grouped sketch's Jensen term) with the released sketch rule, run on per-source
phases whose layout projections are the pack's columns, per voxel with its two-level standard error. The promise in
the pack's header (``g-promise/2``) is hand-made and its numbers are fixture-only."""
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from dmipy_analytic.constants import GAMMA
from dmipy_replay import ScannerLimits, Tissue, cpmg, gre, mgre, pgse, pgste, read_rpk
from dmipy_replay.replay import compression, g_menu, host_dither
from dmipy_replay.replay.dither import DitherRefusal
from dmipy_replay.replay.field import CHANNEL_NAMES, contract, path_gate_projection
from dmipy_replay.replay.g_menu import (GNodes, GRequest, chi_eff_ppm, dephasing_t_ppm_ms, nearest_valid,
                                        quartile_edges, quartile_groups, realise, request_statistics, select_level,
                                        te_eff)
from dmipy_replay.replay.g_read import two_level
from dmipy_replay.replay.replay import ReplayPack
from dmipy_replay.replay.weighted_field import (WeightedFieldRefused, descriptor, group_columns, salted_bucket_sign,
                                                sketch_spec_grouped)
from test_g_read import _host_pack, _stored_host, linked_host  # noqa: F401 (fixture)

DATA = Path(__file__).parent / "data" / "g_menu"
RTOL = 1e-12
N_SOURCES = 36
SIN2_POSE = 0.7699691124581545          # sin^2 of the fixture pose's fibre-to-B0 angle (its B0 in the substrate frame)
TRANSVERSE = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])


@pytest.fixture(scope="module")
def ref():
    return json.loads((DATA / "reference.json").read_text())


@pytest.fixture(scope="module")
def arrays():
    with np.load(DATA / "reference.npz") as z:
        return {k: z[k] for k in z.files}


@pytest.fixture(scope="module")
def pack(ref):
    path = DATA / "g_menu.rpk"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ref["pack_sha256"]
    return read_rpk(path)


@pytest.fixture(scope="module")
def radii(pack):
    return np.asarray(pack.meta["compression"]["channels"]["susceptibility_grid"]["source"]["outer_radii"])


def gate(key, ref):
    """The fixture's single-echo gates on 10 us samples: gradient echoes of 2 and 4 ms, a 4 ms spin echo, CPMG trains
    of one and two 2 ms intervals."""
    n = ref["n_t_per_ms"]
    return {"fid2": lambda: gre(2e-3, n_t=2 * n + 1), "fid4": lambda: gre(4e-3, n_t=4 * n + 1),
            "se4": lambda: pgse([[1.0, 0.0, 0.0]], 1e-3, 2e-3, bvalues=[0.0], TE=4e-3, n_t=4 * n + 1),
            "cpmg1": lambda: cpmg(1, 2e-3, n_t_per_echo=2 * n),
            "cpmg2": lambda: cpmg(2, 2e-3, n_t_per_echo=2 * n)}[key]()


def request(ref, name):
    r = ref["requests"][name]
    if "table" in r:
        return np.asarray(r["table"])
    return GRequest([tuple(pair) for pair in r["bins"]], tuple(r["drift"]))


def read(pack, ref, arrays, seq, req, **kw):
    args = dict(n_voxels=2, request=req, tissue=Tissue(chi_iso=ref["chi_iso"]), scanner=ref["scanner_B0"],
                orientation=np.asarray(ref["rotation"]))
    args.update(kw)
    return pack.replay_g_menu_voxels(seq, arrays["voxel"], **args)


def close(a, b, rtol=RTOL):
    return abs(a - b) <= rtol * abs(b)


def check_voxel(r, v, rv, echo=-1):
    """The frozen reference is the decode of the pack's columns as stored: the read before the g columns' dither
    attenuation is divided out (``uncorrected``; the division is held exactly in ``test_g_pools.py``)."""
    value = complex(*rv["value"])
    raw, raw_se = r.uncorrected[v]
    assert close(raw[echo], value), (v, raw[echo], value)
    assert close(raw_se[echo], rv["se"]), (v, raw_se[echo], rv["se"])
    assert (r.n_walkers[v], r.n_subset[v]) == (rv["n_all"], rv["n_subset"])


def test_the_fixture_is_the_frozen_bytes(ref):
    assert hashlib.sha256((DATA / "g_menu.rpk").read_bytes()).hexdigest() == ref["pack_sha256"]


@pytest.fixture(scope="module")
def exchange_pack():
    path = DATA / "exchange.rpk"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == path.with_suffix(".rpk.sha256").read_text().strip()
    return read_rpk(path)


def _small_menu_read(pack):
    return pack.replay_g_menu_voxels(
        gre(1e-3, n_t=101), np.zeros(pack.n_walkers, int), n_voxels=1,
        request=GRequest([([0.73], [1.0])] * 4), tissue=Tissue(chi_iso=1e-6), scanner=7.0,
        orientation=TRANSVERSE,
    )


def _plain_wall(meta):
    walls = meta["substrate"]["walls"]
    inside = {w["inside_pool"] for w in walls}
    enclosing = {w["outside_pool"] for w in walls}
    return next(w for w in walls if w["inside_pool"] not in enclosing and w["outside_pool"] not in inside)


def _start_at(meta, side):
    meta["substrate"]["seeding"]["pools"] = [_plain_wall(meta)[f"{side}_pool"]]


@pytest.mark.parametrize("record", ["channel", "header", "envelope"])
def test_a_permeability_reference_is_refused(pack, ref, arrays, record):
    path = DATA.parent / "seeded_reference" / "seeded_reference.rpk"
    checksums = {name: digest for digest, name in map(str.split, path.with_name("SHA256SUMS").read_text().splitlines())}
    assert hashlib.sha256(path.read_bytes()).hexdigest() == checksums[path.name]
    reference = read_rpk(path, allow_uncertified=True).meta

    def add_reference(meta):
        if record == "envelope":
            meta["replay_envelope"]["permeability_weights"] = reference["replay_envelope"]["permeability_weights"]
        else:
            channel = reference["compression"]["channels"]["permeability_weights"]
            meta["compression"]["channels"]["permeability_weights"] = (
                channel if record == "channel" else {"header": channel["header"]}
            )

    edited = _edited(pack, add_reference)
    with pytest.raises(WeightedFieldRefused, match="^g_read_needs_permeability: .*signal of no tissue"):
        read(edited, ref, arrays, gate("fid4", ref), request(ref, "table"))


def test_exchanging_water_is_refused_before_judging_the_request(exchange_pack):
    def relabel(meta):
        sub = meta["substrate"]
        ids = {pool["id"]: 23 - pool["id"] for pool in sub["pools"]}
        for pool in sub["pools"]:
            pool.update(id=ids[pool["id"]], name="water")
        for wall in sub["walls"]:
            wall.update(inside_pool=ids[wall["inside_pool"]], outside_pool=ids[wall["outside_pool"]], name="wall")
        sub["walls"].reverse()
        sub["seeding"]["pools"] = [ids[pool] for pool in sub["seeding"]["pools"]]

    with pytest.raises(WeightedFieldRefused, match="^g_limits_unmeasured: .*impermeable walls and starts outside"):
        _small_menu_read(_edited(exchange_pack, relabel))


def test_outside_starts_beside_a_permeable_axon_are_refused(exchange_pack):
    edited = _edited(exchange_pack, lambda m: _start_at(m, "outside"))
    with pytest.raises(WeightedFieldRefused, match="^g_partial_exchange_start: "):
        _small_menu_read(edited)


def test_plain_axon_starts_alone_are_refused(exchange_pack):
    edited = _edited(exchange_pack, lambda m: _start_at(m, "inside"))
    with pytest.raises(WeightedFieldRefused, match="^g_partial_exchange_start: "):
        _small_menu_read(edited)


def test_outside_starts_beside_a_permeable_sheath_are_refused(pack, ref, arrays):
    def open_sheath(meta):
        sub = meta["substrate"]
        outside, = sub["seeding"]["pools"]
        wall = next(w for w in sub["walls"] if w["outside_pool"] == outside)
        wall["permeability"].update(in_to_out=1e-4, out_to_in=1e-4)

    edited = _edited(pack, open_sheath)
    with pytest.raises(WeightedFieldRefused, match="^g_limits_unmeasured: .*impermeable walls and starts outside"):
        read(edited, ref, arrays, gate("fid4", ref), request(ref, "table"))


def test_an_impermeable_plain_axon_start_is_outside_the_measured_scope(exchange_pack):
    def seal_plain_axon(meta):
        _start_at(meta, "inside")
        _plain_wall(meta)["permeability"].update(in_to_out=0.0, out_to_in=0.0)

    edited = _edited(exchange_pack, seal_plain_axon)
    with pytest.raises(WeightedFieldRefused, match="^g_pool_not_decoded: .*outside the measured scope"):
        _small_menu_read(edited)


@pytest.mark.parametrize("direction", ["in_to_out", "out_to_in"])
def test_a_one_way_wall_is_refused(exchange_pack, direction):
    def close_one_way(meta):
        _start_at(meta, "outside")
        _plain_wall(meta)["permeability"][direction] = 0.0

    edited = _edited(exchange_pack, close_one_way)
    with pytest.raises(WeightedFieldRefused, match="^g_wall_one_way: .*only one direction"):
        _small_menu_read(edited)


def test_a_one_way_wall_inside_a_sheath_is_refused(pack, ref, arrays):
    def open_one_way(meta):
        sub = meta["substrate"]
        enclosing = {w["outside_pool"] for w in sub["walls"]}
        lumen_wall = next(w for w in sub["walls"] if w["outside_pool"] in enclosing - set(sub["seeding"]["pools"]))
        lumen_wall["permeability"]["in_to_out"] = 1e-4

    edited = _edited(pack, open_one_way)
    with pytest.raises(WeightedFieldRefused, match="^g_wall_one_way: "):
        read(edited, ref, arrays, gate("fid4", ref), request(ref, "table"))


def test_a_wall_without_an_outside_pool_is_refused(exchange_pack):
    edited = _edited(exchange_pack, lambda m: _plain_wall(m).pop("outside_pool"))
    with pytest.raises(WeightedFieldRefused, match="^g_wall_pool_missing: .*outside_pool"):
        _small_menu_read(edited)


def test_a_single_open_wall_instance_is_enough_to_refuse(exchange_pack):
    def seal_one_instance(meta):
        wall = _plain_wall(meta)
        for key in ("centers", "radii"):
            wall["surface"]["instances"][key] *= 2
        wall["permeability_table"] = dict(breakpoints=[], in_to_out=[[2e-4, 0.0]], out_to_in=[[2e-4, 0.0]])

    edited = _edited(exchange_pack, seal_one_instance)
    with pytest.raises(WeightedFieldRefused, match="^g_limits_unmeasured: "):
        _small_menu_read(edited)


def test_opposite_one_way_instances_do_not_make_a_two_way_wall(exchange_pack):
    def split_directions(meta):
        wall = _plain_wall(meta)
        for key in ("centers", "radii"):
            wall["surface"]["instances"][key] *= 2
        rate = wall["permeability"]["in_to_out"]
        wall["permeability_table"] = dict(breakpoints=[], in_to_out=[[rate, 0.0]], out_to_in=[[0.0, rate]])

    with pytest.raises(WeightedFieldRefused, match="^g_wall_one_way: "):
        _small_menu_read(_edited(exchange_pack, split_directions))


# ---- the layout ----------------------------------------------------------------------------------------------------

def test_group_columns_are_the_released_grouped_layout(pack, ref):
    assert group_columns(pack.meta) == {0: (0, True), **{c: (1, False) for c in range(1, 21)}}
    sketch = descriptor(pack.meta)["weights"]["sketch"]
    assert sketch["spec_sha256"] == g_menu.LAYOUT_SPEC_SHA256_GROUPED == ref["layout_spec_sha256"]
    blocks = [[1 + 4 * q + j for j in range(4)] for q in range(4)]
    assert sketch_spec_grouped(4, range(1, 6), blocks) == sketch["spec"]


def test_grouped_rule_matches_the_released_bucket_and_sign(arrays):
    buckets, signs = salted_bucket_sign(arrays["keys"], np.arange(N_SOURCES), 4, rule="salted-hash/2")
    np.testing.assert_array_equal(buckets, arrays["buckets"])
    np.testing.assert_array_equal(signs, arrays["signs"])
    other, _ = salted_bucket_sign(arrays["keys"], np.arange(N_SOURCES), 4)          # salted-hash/1: another domain
    assert np.any(other != arrays["buckets"])


def test_quartiles_are_the_layout_edges_and_a_tie_goes_to_the_lower_group(radii, ref, pack):
    edges = quartile_edges(radii)
    assert edges.tolist() == ref["edges"]
    stored = [float.fromhex(h) for h in descriptor(pack.meta)["weights"]["sketch"]["edges"]]
    assert stored == edges.tolist()
    q = quartile_groups(radii, edges)
    np.testing.assert_array_equal(q, ref["quartile"])
    on_edge = np.flatnonzero(radii == edges[1])
    assert len(on_edge) == 2 and np.all(q[on_edge] == 1)                 # the median edge is a tie of two sources
    assert np.bincount(q).tolist() == [9, 10, 8, 9]


# ---- the request ---------------------------------------------------------------------------------------------------

def test_request_statistics_match_the_definitions(pack, ref, radii):
    for name in ref["requests"]:
        req = request(ref, name)
        req = req if isinstance(req, GRequest) else GRequest.from_table(req, radii)
        stats = request_statistics(realise(req, radii), radii)
        for k, want in ref["stats"][name].items():             # an exact zero to 1e-12 of a u-spread of 1e-3
            assert abs(stats[k] - want) <= RTOL * max(abs(want), 1e-3), (name, k, stats[k], want)


def test_a_table_converts_to_its_quartile_histograms(ref, radii):
    table = np.asarray(ref["requests"]["table"]["table"])
    req = GRequest.from_table(table, radii)
    q = np.asarray(ref["quartile"])
    for k, (g, w) in enumerate(req.bins):
        np.testing.assert_array_equal(g, table[q == k])
        np.testing.assert_allclose(w, 1.0 / np.sum(q == k), rtol=0, atol=0)
    assert req.conversion["from"] == "per-cylinder table"
    assert req.conversion["n_cylinders"] == N_SOURCES and req.conversion["per_quartile"] == [9, 10, 8, 9]
    nodes = realise(req, radii)                                          # every source sees its quartile's ensemble
    for i in range(N_SOURCES):
        assert sorted(nodes.g[i][nodes.w[i] > 0]) == sorted(table[q == q[i]])


def test_a_table_is_read_as_its_ensemble(pack, ref, arrays, radii):
    """The read of a table is the read of its converted histograms, reported; moving values between cylinders of one
    quartile changes nothing (the request is position-free)."""
    table = np.asarray(ref["requests"]["table"]["table"])
    seq = gate("se4", ref)
    r = read(pack, ref, arrays, seq, table)
    assert r.conversion is not None and r.conversion["from"] == "per-cylinder table"
    r2 = read(pack, ref, arrays, seq, GRequest.from_table(table, radii))
    q = np.asarray(ref["quartile"])
    shuffled = table.copy()
    for k in range(4):
        idx = np.flatnonzero(q == k)
        shuffled[idx] = table[idx[::-1]]
    r3 = read(pack, ref, arrays, seq, shuffled)
    for v in r.value:
        np.testing.assert_array_equal(r.value[v], r2.value[v])
        np.testing.assert_allclose(r.value[v], r3.value[v], rtol=1e-15, atol=0)
    assert GRequest([(b[0], b[1]) for b in GRequest.from_table(table, radii).bins]).conversion is None


def test_weighted_bins_read_as_their_repeated_nodes(pack, ref, arrays):
    nodes = [(0.6, 0.65, 0.7), (0.66, 0.7, 0.74), (0.7, 0.73, 0.76), (0.75, 0.78, 0.81)]
    weighted = GRequest([(g, (0.25, 0.5, 0.25)) for g in nodes])
    repeated = GRequest([((a, b, b, c), (0.25,) * 4) for a, b, c in nodes])
    seq = gate("se4", ref)
    r1, r2 = read(pack, ref, arrays, seq, weighted), read(pack, ref, arrays, seq, repeated)
    assert r1.served == r2.served == "request"
    for v in r1.value:
        np.testing.assert_allclose(r1.value[v], r2.value[v], rtol=1e-14, atol=0)


@pytest.mark.parametrize("bins, drift", [
    ([((0.7,), (0.9,))] * 4, (0.0,) * 4),                               # weights not summing to 1
    ([((0.3, 0.7), (0.5, 0.5))] * 4, (0.0,) * 4),                       # g below 0.4
    ([((0.7,), (1.0,))] * 3, (0.0,) * 3),                               # three quartiles
    ([((0.7,), (1.0,))] * 4, (0.0, 0.0, 0.0, 2.0)),                     # a drift carrying nodes off [0.4, 1]
])
def test_a_malformed_request_is_refused_by_name(radii, bins, drift):
    with pytest.raises(WeightedFieldRefused, match="^g_request_malformed: "):
        realise(GRequest(bins, drift), radii)


# ---- the read ------------------------------------------------------------------------------------------------------

SERVED = [(g, n) for g in ("se4", "fid2", "cpmg1", "cpmg2") for n in ("steps", "skewed", "table")] + [("fid4", "table")]


@pytest.mark.parametrize("gkey, name", SERVED)
def test_the_read_matches_the_reference_q0(pack, ref, arrays, gkey, name):
    """The public read of every served (gate, request, voxel) against the reference 'Q0' and its two-level value and
    standard error, to 1e-12; the Legendre coefficients and the per-quartile spreads with it."""
    r = read(pack, ref, arrays, gate(gkey, ref), request(ref, name))
    rr = ref["reads"][f"{gkey} | {name}"]
    assert r.served == "request" and r.crossed == ()
    assert float(np.max(np.abs(r.coef - rr["coef"]))) <= RTOL * float(np.max(np.abs(rr["coef"])))
    np.testing.assert_allclose(r.k2q, rr["k2q"], rtol=RTOL, atol=0)
    assert set(r.value) == ({0} if r.level == "B" else {0, 1})          # the fixture refuses level B in voxel 1
    for v in r.value:
        check_voxel(r, v, rr["voxels"][str(v)])


def test_a_multi_echo_gradient_echo_reads_each_echo_and_is_judged_by_its_longest(pack, ref, arrays):
    n = ref["n_t_per_ms"]
    seq = mgre((2e-3, 4e-3), n_t=4 * n + 1)
    r = read(pack, ref, arrays, seq, request(ref, "table"))
    assert r.echo_times == pytest.approx((2e-3, 4e-3), rel=1e-12)
    assert (r.te_kind, r.level) == ("gre", "B") and r.te_eff == pytest.approx(4e-3, rel=1e-12)
    assert r.sin2_theta == pytest.approx(SIN2_POSE, rel=1e-12) and r.chi_eff_ppm == pytest.approx(1e6 * ref["chi_iso"])
    assert r.dephasing_t_ppm_ms == pytest.approx(ref["scanner_B0"] * 1e6 * ref["chi_iso"] * SIN2_POSE * 4.0, rel=1e-12)
    assert set(r.value) == {0} and [(x.voxel, x.name) for x in r.refused] == [(1, "g_level_refused")]
    check_voxel(r, 0, ref["reads"]["fid2 | table"]["voxels"]["0"], echo=0)
    check_voxel(r, 0, ref["reads"]["fid4 | table"]["voxels"]["0"], echo=1)


def _host_echoes(ref, **kwargs):
    return mgre((2e-3, 4e-3), n_t=4 * ref["n_t_per_ms"] + 1, **kwargs)


@pytest.fixture(params=("table", "maximum_host_weight"))
def host_target(request, ref):
    if request.param == "table":
        return np.asarray(ref["requests"]["table"]["table"])
    # g = 0.4 everywhere reaches the maximum possible coefficient of the host phase.
    return GRequest([((0.4,), (1.0,))] * 4)


def test_menu_host_dither_mean_matches_float(pack, ref, arrays, linked_host, host_target):
    modes, names = _stored_host(pack)
    echoes = _host_echoes(ref)
    expected = read(_host_pack(pack, modes, names), ref, arrays, echoes, host_target)
    assert expected.served == "request" and expected.value
    step = 0.0065
    seeds = np.random.default_rng(16).integers(0, 2**64, size=384, dtype=np.uint64)
    samples = [read(_host_pack(pack, modes, names, coding=linked_host, step=step, seed=int(seed)),
                    ref, arrays, echoes, host_target)
               for seed in seeds]
    for voxel, target in expected.value.items():
        draws = np.array([sample[voxel] for sample in samples])
        errors = [(part.mean(axis=0) - want) / (part.std(axis=0, ddof=1) / np.sqrt(len(part)))
                  for part, want in ((draws.real, target.real), (draws.imag, target.imag))]
        assert np.all(np.abs(errors) < 4), (voxel, errors)


def test_menu_host_dither_corrects_both_levels_with_linked_weights(pack, ref, arrays, linked_host, host_target,
                                                                 monkeypatch):
    """The `[table]` case is the only one that notices when the g columns' own attenuation factor is lost on a dithered
    host, so it is not to be thinned away."""
    def forbid_positions(*args, **kwargs):
        pytest.fail("the zero-gradient menu decoded position bands")

    monkeypatch.setattr(compression, "read_position_coeffs", forbid_positions)
    original, names = _stored_host(pack)
    stored = linked_host["channels"]
    modes = original[:, [names.index(name) for name in stored]]
    step = 0.014
    coded = _host_pack(pack, modes, stored, coding=linked_host, step=step, seed=190, linked=True)

    chi = ref["chi_iso"] / 4
    B0 = ref["scanner_B0"]
    axis = np.array([1., 1., 0.]) / np.sqrt(2)
    scanner = replace(ScannerLimits.of("connectom"), field_T=B0, b0_axis=tuple(axis))
    kw = dict(tissue=Tissue(chi_iso=chi, chi_aniso=-3 * chi), scanner=scanner, orientation=np.eye(3))
    echoes = _host_echoes(ref)
    corrected = read(coded, ref, arrays, echoes, host_target, **kw)

    u = host_dither.stream(coded.arrays[host_dither.FIELD_KEY], *modes.shape[1:])
    decoded = (coded.arrays["susc_path_dct"] - u) * step
    plain = _host_pack(pack, np.concatenate([decoded, -decoded / 6], axis=1), names)
    raw = read(plain, ref, arrays, echoes, host_target, **kw)
    assert raw.served == "request" and raw.value

    weights = contract(np.eye(len(CHANNEL_NAMES)), axis, B0=B0, chi_iso=chi, chi_aniso=-3 * chi)
    sources = [CHANNEL_NAMES.index(name) for name in stored]
    links = [CHANNEL_NAMES.index(name) for name in ("aniso_G_xx", "aniso_G_yy", "aniso_G_xy")]
    effective = weights[sources] - weights[links] / 6
    coef0 = raw.coef[0]
    attenuation = []
    for echo in ("fid2", "fid4"):
        g = path_gate_projection(gate(echo, ref), pack.T_window, modes.shape[-1], t0=0.)
        x = GAMMA * np.outer(effective, g) * step * coef0 / (2 * ref["u_walk"])
        assert np.max(np.abs(x)) > 0.02  # the exact sinc product applies
        attenuation.append(np.prod(np.sinc(x / np.pi)))
    for voxel in raw.value:
        np.testing.assert_allclose(corrected[voxel], raw[voxel] / attenuation, rtol=RTOL, atol=0)
        np.testing.assert_allclose(corrected.se[voxel], raw.se[voxel] / attenuation, rtol=RTOL, atol=0)
        np.testing.assert_allclose(corrected.uncorrected[voxel], raw.uncorrected[voxel], rtol=RTOL, atol=0)
    for factors, g_factors, a_host in zip(corrected.attenuation, raw.attenuation, attenuation):
        for factor, a_g in zip(factors, g_factors):
            np.testing.assert_allclose(factor, a_g * a_host, rtol=RTOL, atol=0)


def test_menu_host_dither_refuses_below_the_floor(pack, ref, arrays, linked_host):
    modes, names = _stored_host(pack)
    coarse = _host_pack(pack, modes, names, coding=linked_host, step=0.04, seed=5)
    with pytest.raises(DitherRefusal, match="^dither_attenuation_too_strong:"):
        read(coarse, ref, arrays, _host_echoes(ref), request(ref, "table"))


def test_menu_refuses_a_diffusion_weighted_echo_on_a_dithered_pack(pack, ref, arrays, linked_host):
    modes, names = _stored_host(pack)
    coded = _host_pack(pack, modes, names, coding=linked_host, step=0.008, seed=190)
    seq = _host_echoes(ref, gradient_directions=[[1., 0., 0.]], bvalues=[1e5], delta=5e-4, Delta=1e-3)
    with pytest.raises(WeightedFieldRefused, match="^g_read_gradient:"):
        read(coded, ref, arrays, seq, request(ref, "table"))


def test_a_cpmg_train_reads_each_echo_and_is_judged_by_its_spacing(pack, ref, arrays):
    r = read(pack, ref, arrays, gate("cpmg2", ref), request(ref, "steps"))
    assert (r.te_kind, r.level) == ("cpmg", "A") and r.te_eff == pytest.approx(2e-3, rel=1e-12)
    for v in ("0", "1"):
        check_voxel(r, int(v), ref["reads"]["cpmg1 | steps"]["voxels"][v], echo=0)
        check_voxel(r, int(v), ref["reads"]["cpmg2 | steps"]["voxels"][v], echo=1)


def test_te_eff_of_each_sequence_kind():
    assert te_eff(gre(4e-3, n_t=401)) == ("gre", pytest.approx(4e-3, rel=1e-12))
    assert te_eff(mgre((1e-3, 2e-3, 3e-3), n_t=301)) == ("gre", pytest.approx(3e-3, rel=1e-12))
    assert te_eff(pgse([[1.0, 0, 0]], 1e-3, 2e-3, bvalues=[0.0], TE=4e-3, n_t=401)) == \
        ("spin_echo", pytest.approx(2e-3, rel=1e-12))
    assert te_eff(cpmg(3, 2e-3, n_t_per_echo=100)) == ("cpmg", pytest.approx(2e-3, rel=1e-12))   # TE 6 ms: ESP
    with pytest.raises(WeightedFieldRefused, match="^g_sequence_kind: "):
        te_eff(pgste([[1.0, 0, 0]], 1e-3, 5e-3, bvalues=[0.0], n_t=401))


def test_the_level_is_the_first_whose_dephasing_covers(pack):
    levels = pack.meta["g_promise"]["levels"]
    assert [select_level(levels, d)["name"] for d in (0.0, 22.0, 22.000001, 70.0, 1e9)] == ["A", "A", "B", "B", "C"]
    with pytest.raises(WeightedFieldRefused, match="^g_dephasing_outside_menu: "):
        select_level(levels[:2], 70.5)
    assert pack.meta["g_promise"]["units"]["max_dephasing"] == "T x ppm x ms"


def test_the_dephasing_is_the_requests_chi_at_7t_fid_60ms(pack):
    """B0 x chi_eff x sin^2(theta) x TE_eff in T x ppm x ms, chi_eff = |chi_I + chi_A / 6| of the request: one request
    at 0.05 and at 0.10 ppm, 7 T, a 60 ms FID, no stated angle (sin^2 = 1), falls in two levels."""
    levels = pack.meta["g_promise"]["levels"]
    kind, t = te_eff(gre(60e-3, n_t=601))
    assert (kind, t) == ("gre", pytest.approx(60e-3, rel=1e-12))
    low = dephasing_t_ppm_ms(7.0, chi_eff_ppm(0.05e-6), 1.0, t)
    high = dephasing_t_ppm_ms(7.0, chi_eff_ppm(0.10e-6), 1.0, t)
    assert (low, high) == (pytest.approx(21.0, rel=1e-12), pytest.approx(42.0, rel=1e-12))
    assert (select_level(levels, low)["name"], select_level(levels, high)["name"]) == ("A", "B")
    assert chi_eff_ppm(0.06e-6, 0.24e-6) == pytest.approx(0.10, rel=1e-12)              # chi_I + chi_A / 6


def test_a_missing_susceptibility_is_refused_not_read_as_zero():
    for chi_iso, chi_aniso in ((None, 0.0), (0.05e-6, None)):
        with pytest.raises(WeightedFieldRefused, match="^g_read_no_chi: "):
            chi_eff_ppm(chi_iso, chi_aniso)
    assert chi_eff_ppm(-0.10e-6) == pytest.approx(0.10, rel=1e-12)


def test_the_read_judges_the_requests_chi_not_the_envelope(pack, ref, arrays):
    """The read's level follows the tissue's susceptibility (below the pack's chi_max it lands lower), and the fibre
    angle of its stated pose; with no pose it takes sin^2 = 1."""
    b0 = np.asarray(pack.pose_rotation(np.asarray(ref["rotation"])), float).T @ np.array([0.0, 0.0, 1.0])
    assert 1.0 - b0[2] ** 2 == pytest.approx(SIN2_POSE, rel=1e-12)                    # the fibre axis is z
    seq, req = gate("fid4", ref), request(ref, "table")
    at_max = read(pack, ref, arrays, seq, req)
    lower = read(pack, ref, arrays, seq, req, tissue=Tissue(chi_iso=0.9e-6))
    assert at_max.chi_eff_ppm == pytest.approx(1.06) and lower.chi_eff_ppm == pytest.approx(0.9)
    assert at_max.dephasing_t_ppm_ms == pytest.approx(7.0 * 1.06 * SIN2_POSE * 4.0, rel=1e-12)
    assert lower.dephasing_t_ppm_ms == pytest.approx(7.0 * 0.9 * SIN2_POSE * 4.0, rel=1e-12)
    assert (at_max.level, lower.level) == ("B", "A")
    assert lower.served == "request" and set(lower.value) == {0, 1}
    bare = read(pack, ref, arrays, seq, req, tissue=Tissue(chi_iso=0.5e-6), orientation=None)
    assert bare.sin2_theta == 1.0 and bare.dephasing_t_ppm_ms == pytest.approx(7.0 * 0.5 * 4.0, rel=1e-12)


def test_a_level_refused_in_a_voxel_is_refused_by_name(pack, ref, arrays):
    r = read(pack, ref, arrays, gate("fid4", ref), request(ref, "table"))
    assert r.level == "B" and "B" in pack.meta["g_promise"]["refused"]["1"]
    assert set(r.value) == {0} and [(x.voxel, x.name) for x in r.refused] == [(1, "g_level_refused")]
    with pytest.raises(ValueError, match="g_level_refused"):
        r[1]


# ---- outside the menu: refusal, the nearest valid request -----------------------------------------------------------

def test_a_request_outside_a_limit_is_refused_by_name_with_its_nearest(pack, ref, arrays):
    r = read(pack, ref, arrays, gate("fid4", ref), request(ref, "steps"))
    assert r.level == "B" and r.served is None and r.value == {}
    assert set(r.crossed) == {"max_spread", "max_skew_u"}
    assert [(x.voxel, x.name) for x in r.refused] == [(0, "g_request_outside_menu"), (1, "g_request_outside_menu")]
    with pytest.raises(ValueError, match="g_request_outside_menu"):
        r[0]
    assert isinstance(r.nearest, GNodes) and r.report is not None


def test_the_nearest_valid_report(pack, ref, arrays, radii):
    """Every move names the limit it answers, the value it found, the bound, what moved and by how much in g; the
    nearest request is inside every limit of its level and its means are the request's projected means."""
    level = {lv["name"]: lv for lv in pack.meta["g_promise"]["levels"]}["B"]
    nodes = realise(request(ref, "drift"), radii)
    nearest, report = nearest_valid(nodes, radii, level)
    assert report["level"] == "B" and set(report["crossed"]) == set(g_menu.LIMITS)
    assert report["stats"] == pytest.approx(ref["stats"]["drift"], rel=1e-12)
    limits = [m["limit"] for m in report["moves"]]
    assert limits[:4] == ["max_shift", "max_unevenness", "max_spread", "max_skew_u"]
    for m in report["moves"]:
        assert {"limit", "value", "bound", "what", "factor", "max_move_g"} <= set(m)
        assert m["value"] > m["bound"] and m["max_move_g"] > 0
    assert report["max_move_g"] == max(m["max_move_g"] for m in report["moves"])
    after = request_statistics(nearest, radii)
    assert after == pytest.approx(report["nearest_stats"], rel=1e-12)
    for k in g_menu.LIMITS:
        assert after[k] <= level[k]
    assert after["max_shift"] < 1e-12
    # the means: the request's own, projected onto P0..P5 over the whole range (the other moves keep them)
    x = 2 * (radii - radii.min()) / (radii.max() - radii.min()) - 1
    B6 = np.polynomial.legendre.legvander(x, 5)
    mu = np.sum(nodes.w * (1 - nodes.g ** 2), axis=1)
    proj = B6 @ np.linalg.lstsq(B6, mu, rcond=None)[0]
    np.testing.assert_allclose(np.sum(nearest.w * (1 - nearest.g ** 2), axis=1), proj, rtol=1e-12, atol=1e-15)
    assert np.all((nearest.g >= 0.4) & (nearest.g <= 1.0))


def test_the_spread_is_shrunk_to_the_limit_with_the_means_kept(pack, ref, radii):
    level = {lv["name"]: lv for lv in pack.meta["g_promise"]["levels"]}["B"]
    level = dict(level, max_skew_u=None)                                   # the spread alone
    nodes = realise(request(ref, "steps"), radii)
    nearest, report = nearest_valid(nodes, radii, level)
    assert [m["limit"] for m in report["moves"]] == ["max_spread"]
    spread = request_statistics(nearest, radii)["max_spread"]
    assert level["max_spread"] * (1 - 1e-9) <= spread <= level["max_spread"]
    mu = np.sum(nodes.w * (1 - nodes.g ** 2), axis=1)
    np.testing.assert_allclose(np.sum(nearest.w * (1 - nearest.g ** 2), axis=1), mu, rtol=1e-13, atol=0)


def test_the_skew_blend_keeps_mean_and_variance(pack, ref, radii):
    level = dict(name="T", max_dephasing=None, max_shift=None, max_spread=None, max_unevenness=None, max_skew_u=1e-4)
    nodes = realise(request(ref, "skewed"), radii)
    nearest, report = nearest_valid(nodes, radii, level)
    assert [m["limit"] for m in report["moves"]] == ["max_skew_u"]
    U0, U1 = 1 - nodes.g ** 2, 1 - nearest.g ** 2
    m0, m1 = np.sum(nodes.w * U0, 1), np.sum(nearest.w * U1, 1)
    np.testing.assert_allclose(m1, m0, rtol=1e-13, atol=0)
    v0 = np.sum(nodes.w * (U0 - m0[:, None]) ** 2, 1)
    v1 = np.sum(nearest.w * (U1 - m1[:, None]) ** 2, 1)
    np.testing.assert_allclose(v1, v0, rtol=1e-10, atol=0)
    k3 = np.abs(np.sum(nearest.w * (U1 - m1[:, None]) ** 3, 1))
    assert k3.max() <= 1e-4 and k3.max() >= 1e-4 * (1 - 1e-9)


def _q0_reference(Ph, buckets, signs, quartile, mu, var, radii):
    """The menu script's 'Q0' read (its k2q and Sq lines) on per-source phases ``Ph`` with the writer's released
    buckets and signs: ``log S`` per walker and the moment coefficients."""
    x = 2 * (radii - radii.min()) / (radii.max() - radii.min()) - 1
    B6 = np.polynomial.legendre.legvander(x, 5)
    coef = np.linalg.lstsq(B6, mu, rcond=None)[0]
    proj = B6 @ coef
    nw = Ph.shape[0]
    r, i = np.nonzero(Ph)
    p = Ph[r, i]
    Qq = np.bincount((r * 4 + quartile[i]) * 4 + buckets[r, i].astype(np.int64), signs[r, i] * p,
                     nw * 16).reshape(nw, 4, 4)
    p2q = (Qq ** 2).sum(2)
    lead = np.bincount(r, proj[i] * p, nw)
    k2q = np.array([var[quartile == q].mean() for q in range(4)])
    return 1j * lead - (k2q[None] / 2 * p2q).sum(1) - ((k2q[None] / 2) ** 2 * p2q ** 2 / 4).sum(1), coef


def test_accept_nearest_serves_the_nearest_and_records_it(pack, ref, arrays, radii):
    seq = gate("fid4", ref)
    refused = read(pack, ref, arrays, seq, request(ref, "steps"))
    r = read(pack, ref, arrays, seq, request(ref, "steps"), accept_nearest=True)
    assert r.served == "nearest" and r.report is not None and r.nearest is not None
    assert set(r.crossed) == {"max_spread", "max_skew_u"} and r.report["crossed"] == list(r.crossed)
    np.testing.assert_array_equal(r.nearest.g, refused.nearest.g)
    assert set(r.value) == {0} and [(x.voxel, x.name) for x in r.refused] == [(1, "g_level_refused")]
    # the served value is the reference read of the nearest request
    U = 1 - r.nearest.g ** 2
    mu = np.sum(r.nearest.w * U, 1)
    var = np.sum(r.nearest.w * (U - mu[:, None]) ** 2, 1)
    sub = np.asarray(ref["subset_rows"])
    Ph = arrays["Ph_fid4"]
    log_s, coef = _q0_reference(Ph[sub], arrays["buckets"], arrays["signs"], np.asarray(ref["quartile"]), mu, var,
                                radii)
    x = 2 * (radii - radii.min()) / (radii.max() - radii.min()) - 1
    base = np.exp(1j * (coef[0] * Ph.sum(1) + coef[1] * (Ph @ np.polynomial.legendre.legvander(x, 5)[:, 1])))
    members = np.flatnonzero(arrays["voxel"] == 0)
    in_sub = np.isin(sub, members)
    value, se = two_level(base[members], log_s[in_sub], np.searchsorted(members, sub[in_sub]))
    assert close(r.uncorrected[0][0][-1], value) and close(r.uncorrected[0][1][-1], se)


def test_a_served_request_inside_the_limits_carries_no_nearest(pack, ref, arrays):
    r = read(pack, ref, arrays, gate("se4", ref), request(ref, "steps"), accept_nearest=True)
    assert r.served == "request" and r.nearest is None and r.report is None and r.crossed == ()
    assert r.water == "extra-axonal" and r.start_pools == (0,)


# ---- refusals by name ----------------------------------------------------------------------------------------------

def _edited(pack, edit):
    meta = copy.deepcopy(pack.meta)
    edit(meta)
    return ReplayPack(dict(pack.arrays), meta)


def _promise(meta):
    return meta["g_promise"]


def _weights(meta):
    return meta["compression"]["channels"]["weighted_field"]["weights"]


def _set_edges(meta, edges):
    sk = _weights(meta)["sketch"]
    sk["edges"] = [float(e).hex() for e in edges]
    sk["edges_sha256"] = hashlib.sha256(np.asarray(edges, dtype="<f8").tobytes()).hexdigest()


READ_REFUSALS = {
    "g_promise_absent": lambda m: m.pop("g_promise"),
    "g_promise_rule": lambda m: _promise(m).update(rule="g-promise/1"),
    "g_promise_rule/scope": lambda m: _promise(m).update(scope="per-cylinder"),
    "g_promise_rule/units": lambda m: _promise(m)["units"].update(max_shift="u"),
    "g_promise_rule/te_eff": lambda m: _promise(m)["te_eff"].update(spin_echo="TE"),
    "g_promise_rule/order": lambda m: _promise(m)["levels"].reverse(),
    "g_promise_rule/unbounded": lambda m: _promise(m)["levels"][0].update(max_dephasing=None),
    "g_promise_rule/refused": lambda m: _promise(m)["refused"].update({"0": ["D"]}),
    "g_promise_rule/provenance": lambda m: _promise(m)["provenance"].pop("freeze_sha256"),
    "g_layout_edges": lambda m: _set_edges(m, [9.6e-7, 1.0914285714285714e-06, 1.25e-06]),
    "weighted_field_sketch_digest": lambda m: _weights(m)["sketch"].update(edges_sha256="0" * 64),
    "g_weights_digest": lambda m: _weights(m).update(sha256="0" * 64),
    "g_pool_not_decoded": lambda m: m["substrate"]["seeding"].update(pools=[0, 1]),
    "g_dephasing_outside_menu": lambda m: (_promise(m)["levels"].pop(),
                                           _promise(m)["levels"][1].update(max_dephasing=20.0),
                                           _promise(m)["levels"][0].update(max_dephasing=10.0)),
}


@pytest.mark.parametrize("key", sorted(READ_REFUSALS))
def test_the_menu_read_refuses_by_name(pack, ref, arrays, key):
    name = key.split("/")[0]
    edited = _edited(pack, READ_REFUSALS[key])
    with pytest.raises(WeightedFieldRefused, match=f"^{name}: "):
        read(edited, ref, arrays, gate("fid4", ref), request(ref, "table"))


def test_the_menu_read_refuses_the_ungrouped_layout():
    other = read_rpk(Path(__file__).parent / "data" / "g_read" / "g_read.rpk")
    voxel = np.zeros(other.n_walkers, int)
    with pytest.raises(WeightedFieldRefused, match="^g_promise_rule: "):        # its promise is g-promise/1
        other.replay_g_menu_voxels(gre(4e-3, n_t=401), voxel, n_voxels=2, request=np.full(16, 0.7),
                                   tissue=Tissue(chi_iso=1e-6), scanner=7.0)
    meta = copy.deepcopy(other.meta)
    meta["g_promise"] = copy.deepcopy(read_rpk(DATA / "g_menu.rpk").meta["g_promise"])
    with pytest.raises(WeightedFieldRefused, match="^g_layout_not_released: "):
        ReplayPack(dict(other.arrays), meta).replay_g_menu_voxels(
            gre(4e-3, n_t=401), voxel, n_voxels=2, request=np.full(16, 0.7), tissue=Tissue(chi_iso=1e-6), scanner=7.0)


def test_the_law_read_refuses_the_grouped_layout(pack, ref, arrays):
    with pytest.raises(WeightedFieldRefused, match="^g_promise_rule: "):
        pack.replay_g_law_voxels(gate("fid4", ref), arrays["voxel"], n_voxels=2, cell="FID 4 ms | 1 chi | A",
                                 tissue=Tissue(chi_iso=ref["chi_iso"]), scanner=ref["scanner_B0"])


def test_a_grouped_spec_must_be_the_canonical_one(pack, ref, arrays):
    def respec(meta):
        sk = _weights(meta)["sketch"]
        spec = json.loads(sk["spec"])
        spec["G_g"] = 2
        sk["spec"] = json.dumps(spec, sort_keys=True, separators=(",", ":"))
        sk["spec_sha256"] = hashlib.sha256(sk["spec"].encode()).hexdigest()
    with pytest.raises(WeightedFieldRefused, match="^weighted_field_layout_spec: "):
        read(_edited(pack, respec), ref, arrays, gate("fid4", ref), request(ref, "table"))


# ---- the multi-echo gradient echo ----------------------------------------------------------------------------------

def test_mgre_reads_at_the_stated_echo_times():
    times = (1e-3, 2.5e-3, 4e-3)
    seq = mgre(times, n_t=401)
    assert seq.family == "mgre" and len(seq.readout) == 3
    np.testing.assert_allclose(np.asarray(seq.readout) * seq.dt, times, rtol=1e-12, atol=0)
    assert seq.echo_idx == seq.n_t - 1 and seq.echoes == () and len(seq.rf) == 1
    assert np.all(seq.G == 0)
    with pytest.raises(ValueError, match="fall between samples"):
        mgre((1.234e-3, 4e-3), n_t=401)
    with pytest.raises(ValueError, match="increasing"):
        mgre((2e-3, 1e-3), n_t=401)


def test_a_one_echo_mgre_is_gre_at_that_te():
    for kw in ({}, dict(gradient_directions=[[0.0, 1.0, 0.0]], bvalues=[1e5], delta=5e-4, Delta=1e-3)):
        a, b = mgre([4e-3], n_t=401, **kw), gre(4e-3, n_t=401, **kw)
        assert a.G.tobytes() == b.G.tobytes() and a.dt == b.dt and a.readout == b.readout
        assert a.rf.to_dicts() == b.rf.to_dicts()
        np.testing.assert_array_equal(a.effective_gate, b.effective_gate)
        np.testing.assert_array_equal(a.encoding.TE, b.encoding.TE)
        np.testing.assert_array_equal(a.b(), b.b())


def test_a_weighted_mgre_ends_its_encoding_by_the_first_echo():
    seq = mgre((2e-3, 4e-3), gradient_directions=[[1.0, 0.0, 0.0]], bvalues=[1e5], delta=5e-4, Delta=1e-3, n_t=401)
    assert seq.readout == (200, 400) and np.all(seq.G[:, 200:] == 0)
    with pytest.raises(ValueError, match="past the first echo"):
        mgre((1e-3, 4e-3), gradient_directions=[[1.0, 0.0, 0.0]], bvalues=[1e5], delta=5e-4, Delta=1e-3, n_t=401)
