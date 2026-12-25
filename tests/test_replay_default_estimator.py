"""The default replay's choice of estimator, row by row.

``pack.replay(waveform)`` averages over the pack's declared symmetry where that keeps the expectation, and reads the
plain mean where it does not. These tests pin what decides it:

* the collinearity of an encoding is judged at the waveform's own float32 precision and length, so an oblique
  direction takes the sphere's, the cylinder's and the ODF route's average, and one row that does not allow an average
  takes it from no other row (M1);
* pack spin weights that vary within a pool are not orbit-averaged, and the plan says why (M2);
* a walker mask is never averaged by default; the rows of a protocol of several sequences keep each their own value,
  ``.se``, ``.cutoff_error``, plan and estimator (M4);
* the axial read's J0 is exact to 1e-14, 1 at zero, and needs numpy alone (M3).

The fixtures are the committed ``cylinder.rpk`` and ``sphere.rpk`` (sha256 checked). Each assertion on a row compares the
mixed call with the same rows read alone, on rows that differ, so a swapped or shared value cannot pass.
"""
import dataclasses
import hashlib
import math
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.acquisition.scanner_sequence import _gradient_profiles, collinearity_rtol
from dmipy_replay.replay import compile_scheme, orbit, replay_signal
from dmipy_replay.replay.compression import position_starts

DATA = Path(__file__).parent / "data"
SHA256 = {
    "cylinder.rpk": "c7370ac806261324db3601d6e4622eb87b78a7761f5581ae50446a344f4508a4",
    "sphere.rpk": "1cd01944856a595d8d06f0129db1cfd701261200286dd0467b562abb1fd50d72",
}


def pack_of(name):
    path = DATA / name
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == SHA256[name], f"{name}: sha256 {digest} != pinned {SHA256[name]}"
    return dr.read_rpk(path, allow_uncertified=True)


def oblique(n, seed=5):
    d = np.random.default_rng(seed).normal(size=(n, 3))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def pgse(directions, b, n_t=200):
    return dr.pgse(np.atleast_2d(directions), 0.006, 0.02, bvalues=np.broadcast_to(b, (len(directions),)), n_t=n_t)


def wobbled(seq, row, amount=0.5):
    """``seq`` with row ``row`` summed with a PGSE of its own timing along y: still balanced, no longer collinear."""
    other = dr.pgse(np.array([[0.0, 1.0, 0.0]]), 0.004, 0.02, bvalues=np.array([4e9]), n_t=seq.G.shape[1])
    G = np.array(seq.G)
    G[row] += amount * np.asarray(other.G)[0]
    return dataclasses.replace(seq, G=G)


def with_weights(pack, weights):
    arrays = dict(pack.arrays)
    arrays["spin_weights"] = np.asarray(weights, np.float32)
    pack.arrays = arrays
    return pack


def test_compiled_replay_of_plain_arrays_matches_the_pack_bit_for_bit():
    pack = pack_of("cylinder.rpk")
    seq = pgse([[1, 0, 0], [0, 0, 1]], [1e9, 3e9])
    W = compile_scheme(seq.G_eff, seq.dt, pack.K, T=pack.T_window)
    arrays = dict(pack.arrays)
    for options in ({}, {"rho2_over_D": 500.0}):
        expected = replay_signal(pack, W, complex_signal=True, **options)
        actual = replay_signal(arrays, W, complex_signal=True, **options)
        assert actual.tobytes() == expected.tobytes()
    with pytest.raises(ValueError, match="gated surface relaxivity requires a ReplayPack"):
        replay_signal(arrays, W, rho2_over_D=500.0, gate=np.ones(seq.G.shape[1]), dt_gate=seq.dt)


# ------------------------------------------------------------------------------------ M1: the collinearity test

@pytest.mark.parametrize("n_t", [50, 200, 1000])
def test_float32_oblique_rows_are_collinear_at_the_waveforms_own_precision(n_t):
    seq = pgse(oblique(60), 2e9, n_t=n_t)
    G = np.asarray(seq.G_eff, np.float64)
    rtol = collinearity_rtol(seq.G.dtype, n_t)
    assert _gradient_profiles(G, rtol=rtol)[2].all()
    assert not _gradient_profiles(G, rtol=1e-12)[2].any()          # the previous fixed tolerance judged none of them


def test_the_tolerance_follows_the_precision_and_the_length_and_still_refuses_a_real_wobble():
    f32, f64 = np.float32, np.float64
    assert collinearity_rtol(f32, 400) == pytest.approx(2 * collinearity_rtol(f32, 100), rel=1e-12)
    assert collinearity_rtol(f64, 200) < 1e-13 < collinearity_rtol(f32, 200) / 1e6
    assert collinearity_rtol(np.int32, 200) == collinearity_rtol(f64, 200)
    seq = wobbled(pgse(oblique(5), 4e9), 2)
    G = np.asarray(seq.G_eff, np.float64)
    collinear = _gradient_profiles(G, rtol=collinearity_rtol(seq.G.dtype, G.shape[1]))[2]
    assert collinear.tolist() == [True, True, False, True, True]


def test_sphere_oblique_directions_take_the_full_orbit_average():
    pack = pack_of("sphere.rpk")
    seq = pgse(oblique(12), 4e9)
    auto = pack.replay(seq, complex_signal=True, K=pack.K)
    naive = pack.replay(seq, complex_signal=True, K=pack.K, estimator="naive")
    assert auto.estimator == "full-orbit"                     # a single name: every row took the average
    assert auto.plan.estimator_note is None
    assert np.all(naive.se / auto.se > 3.0)                   # the sphere's gain, 3.3 on this fixture at this b
    assert np.all(np.abs(auto - naive) < 5 * naive.se)        # the same expectation


def test_sphere_oblique_average_against_the_matrix_method():
    pytest.importorskip("scipy")
    from dmipy_analytic.restricted.matrix_method import matrix_restricted_signal
    pack = pack_of("sphere.rpk")
    D = pack.meta["walk_params"]["diffusivity"]
    radius = pack.meta["substrate"]["walls"][0]["surface"]["radius"]
    seq = pgse(oblique(6), 4e9)
    auto = pack.replay(seq, complex_signal=True, K=pack.K)
    G = np.asarray(seq.G_eff, np.float64)
    _, profile, _ = _gradient_profiles(G, rtol=collinearity_rtol(seq.G.dtype, G.shape[1]))
    for i in range(6):
        exact = matrix_restricted_signal("sphere", profile[i], seq.dt, D, 2 * radius)
        assert abs(auto[i].real - exact) < 5 * auto.se[i] + 3e-3, (i, auto[i], exact)


def test_cylinder_oblique_directions_take_the_axial_orbit_average():
    pack = pack_of("cylinder.rpk")
    seq = pgse(oblique(8), 3e9)
    auto = pack.replay(seq, complex_signal=True, K=pack.K)
    naive = pack.replay(seq, complex_signal=True, K=pack.K, estimator="naive")
    assert auto.estimator == "axial-orbit"
    assert np.all(np.abs(auto - naive) < 5 * naive.se)
    assert np.all(auto.se < naive.se)


def test_odf_route_serves_oblique_directions():
    pack = pack_of("cylinder.rpk")
    from dmipy_replay.replay.odf_read import odf_read
    d = oblique(4, seed=9)
    b = np.full(4, 1e9)
    fod = dr.FOD.isotropic()
    got = pack.replay(pgse(d, b), orientation=fod, complex_signal=True, K=pack.K)
    assert got.estimator == "odf"
    want = odf_read(pack, lambda dd, bb: pgse(dd, bb), b, d, fod, axis=(0, 0, 1), K=pack.K).value.diagonal()
    np.testing.assert_allclose(got, want, atol=1e-6, rtol=0)    # the oblique waveform rounds in float32 apart from the coordinate ones


def test_one_row_that_allows_no_average_takes_it_from_no_other_row():
    pack = pack_of("sphere.rpk")
    d = oblique(6)
    b = np.array([1e9, 2e9, 3e9, 4e9, 5e9, 6e9])             # rows differ in value and in se
    seq = wobbled(pgse(d, b), 3)
    mixed = pack.replay(seq, complex_signal=True, K=pack.K)
    want = ["full-orbit"] * 6
    want[3] = "naive"
    assert mixed.estimator == tuple(want)                     # one name per measurement, in acquisition order
    other = [0, 1, 2, 4, 5]
    avg = pack.replay(seq.select(other), complex_signal=True, K=pack.K)
    alone = pack.replay(seq.select([3]), complex_signal=True, K=pack.K, estimator="naive")
    assert avg.estimator == "full-orbit" and alone.estimator == "naive"
    np.testing.assert_array_equal(mixed[other], avg)
    np.testing.assert_array_equal(mixed[[3]], alone)
    np.testing.assert_array_equal(mixed.se[other], avg.se)
    np.testing.assert_array_equal(mixed.se[[3]], alone.se)
    np.testing.assert_array_equal(mixed.cutoff_error[other], avg.cutoff_error)
    np.testing.assert_array_equal(mixed.cutoff_error[[3]], alone.cutoff_error)
    assert len(set(np.round(mixed.se, 12))) == 6              # the rows do differ
    plan_avg, plan_other = mixed.plan
    assert plan_avg == avg.plan and plan_avg.estimator_note is None
    assert plan_other.estimator_note is not None and "[3]" in plan_other.estimator_note
    assert dataclasses.replace(plan_other, estimator_note=None) == alone.plan


@pytest.mark.parametrize("estimator", ["auto", "naive", "axial-orbit"])
def test_study_matches_each_pair_replay_including_standard_error(estimator):
    pack = pack_of("cylinder.rpk")
    seq = pgse(oblique(3), np.array([1e9, 2e9, 3e9]))
    t2 = {p["name"]: 0.07 for p in pack.meta["substrate"]["pools"]}
    tissue = dr.Tissue(T2=t2)
    acquisition = dr.Acquisition(seq, orientation=[0, 1, 0])
    study = dr.Study([acquisition, seq.select([1])], tissues=[None, lambda scanner: tissue], scanners=[None, 3.0],
                     pairs=[(1, 1), (0, 0), (1, 1)])
    got = pack.study(study) if estimator == "auto" else pack.study(study, estimator=estimator)
    for k in range(len(study)):
        t, scanner = study.resolved(k)
        for i, (a, sl) in enumerate(zip(study.protocol, study.protocol.slices)):
            want = pack.replay(a.waveform, tissue=t, scanner=scanner, orientation=a.orientation, estimator=estimator)
            np.testing.assert_array_equal(got[k, sl], want)
            np.testing.assert_array_equal(got[k, sl].se, want.se)
            assert got.estimator[k][i] == want.estimator


def test_study_chooses_the_estimator_per_row_of_an_acquisition():
    pack = pack_of("sphere.rpk")
    seq = wobbled(pgse(oblique(3), np.array([1e9, 2e9, 3e9])), 1)
    got = pack.study([seq])
    for rows, name in (([0, 2], "full-orbit"), ([1], "naive")):
        want = pack.replay(seq.select(rows))
        assert want.estimator == name
        np.testing.assert_array_equal(got[0, rows], want)
        np.testing.assert_array_equal(got.se[0, rows], want.se)
    assert got.estimator == ((("full-orbit", "naive", "full-orbit"),),)


@pytest.mark.parametrize("route", ["replay", "replay_bloch", "walker_signals", "walker_phases", "plan"])
def test_echo_beyond_the_walk_is_refused_by_name(route):
    import re

    from dmipy_replay.acquisition.rf import RFEvent

    pack = pack_of("sphere.rpk")
    duration = pack.T_window
    seq = dr.ScannerSequence(np.zeros((1, 103, 3)), duration / 100, rf=[RFEvent(0, 90)], readout=(101,))
    echo = 101 * seq.dt
    # the message prints both times at full precision, so they always differ -- nine significant figures
    # would round a small overrun and the duration to the same string
    match = re.escape(f"echo_beyond_walk: echo time {echo!r} s exceeds the walk's duration {duration!r} s")
    assert f"{echo:.9g}" != f"{echo!r}" or f"{duration:.9g}" != f"{duration!r}"   # the formats differ here
    with pytest.raises(ValueError, match=match):
        getattr(pack, route)(seq)


@pytest.mark.parametrize("route", ["replay", "replay_bloch", "walker_signals"])
def test_a_small_echo_overrun_prints_times_that_differ(route):
    """An overrun far below nine significant figures still names both times exactly: the echo time and the
    walk's duration print differently, where %.9g would round both to the same string."""
    import re

    from dmipy_replay.acquisition.rf import RFEvent

    pack = pack_of("sphere.rpk")
    duration = pack.T_window
    dt = duration / 100 * (1.0 + 2e-12)          # the echo at sample 100 sits 2e-12 past the walk's end
    seq = dr.ScannerSequence(np.zeros((1, 103, 3)), dt, rf=[RFEvent(0, 90)], readout=(100,))
    echo = 100 * dt
    assert echo > duration * (1.0 + 1e-12)
    assert f"{echo:.9g}" == f"{duration:.9g}"               # nine figures round both to the same string
    assert f"{echo!r}" != f"{duration!r}"                   # full precision keeps them apart
    with pytest.raises(ValueError, match=re.escape(
            f"echo_beyond_walk: echo time {echo!r} s exceeds the walk's duration {duration!r} s")):
        getattr(pack, route)(seq)


@pytest.mark.parametrize("route", ["replay", "replay_bloch", "walker_signals", "walker_phases", "plan"])
def test_the_echo_guard_is_exact_at_the_walks_end(route):
    """The guard's limit is the walk's end exactly, with no slack either way: an echo ON the last sample is
    served, an echo ONE sample past it -- under a per cent beyond, where a relaxed guard would serve it -- is
    refused by name."""
    import re

    from dmipy_replay.acquisition.rf import RFEvent

    pack = pack_of("sphere.rpk")
    duration = pack.T_window * pack.n_windows
    dt = duration / 200
    at_end = dr.ScannerSequence(np.zeros((1, 203, 3)), dt, rf=[RFEvent(0, 90)], readout=(200,))
    assert 200 * dt <= duration * (1.0 + 1e-12)          # on the end, within the guard's rounding tolerance
    getattr(pack, route)(at_end)                          # served
    past = dr.ScannerSequence(np.zeros((1, 203, 3)), dt, rf=[RFEvent(0, 90)], readout=(201,))
    echo = 201 * dt
    assert duration < echo < duration * 1.01             # one sample past: under a per cent beyond the end
    with pytest.raises(ValueError, match=re.escape(
            f"echo_beyond_walk: echo time {echo!r} s exceeds the walk's duration {duration!r} s")):
        getattr(pack, route)(past)


@pytest.mark.parametrize("route", ["replay", "replay_bloch"])
def test_dead_time_after_the_echo_can_extend_past_the_walk(route):
    from dmipy_replay.acquisition.rf import RFEvent

    pack = pack_of("sphere.rpk")
    seq = dr.ScannerSequence(np.zeros((1, 103, 3)), pack.T_window / 100, rf=[RFEvent(0, 90)], readout=(100,))
    np.testing.assert_allclose(getattr(pack, route)(seq), 1.0, rtol=0, atol=1e-12)


def test_the_odf_route_averages_its_collinear_rows_and_leaves_the_others_to_the_pose_expansion():
    pytest.importorskip("scipy")                              # the pose expansion is the pose extra's
    pack = pack_of("cylinder.rpk")
    fod = dr.FOD.isotropic()
    seq = wobbled(pgse(oblique(4, seed=9), np.array([1e9, 2e9, 3e9, 4e9])), 2)
    got = pack.replay(seq, orientation=fod, complex_signal=True, K=pack.K)
    assert got.estimator == ("odf", "odf", "pose", "odf")
    rest = [0, 1, 3]
    avg = pack.replay(seq.select(rest), orientation=fod, complex_signal=True, K=pack.K)
    alone = pack.replay(seq.select([2]), orientation=fod, complex_signal=True, K=pack.K)
    assert avg.estimator == "odf" and alone.estimator == "pose"
    np.testing.assert_array_equal(got[rest], avg)
    np.testing.assert_array_equal(got[[2]], alone)
    np.testing.assert_array_equal(got.se[rest], avg.se)
    assert "pose" in got.plan[1].estimator_note and "[2]" in got.plan[1].estimator_note
    assert len(set(np.round(np.asarray(got).real, 9))) == 4


def test_an_explicit_orbit_estimator_still_refuses_a_row_that_does_not_allow_it():
    pack = pack_of("sphere.rpk")
    seq = wobbled(pgse(oblique(3), 4e9), 1)
    with pytest.raises(ValueError, match="do not support this estimator"):
        pack.replay(seq, estimator="full-orbit", K=pack.K)


# ------------------------------------------------------------------------------------ M2: the pack's spin weights

def _weighted_cylinder(kind):
    pack = pack_of("cylinder.rpk")
    r0 = np.asarray(position_starts(pack.arrays))
    R = pack.meta["substrate"]["walls"][0]["surface"]["radius"]
    w = {"constant": np.full(pack.n_walkers, 2.5), "3:1": np.where(r0[:, 0] > 0, 3.0, 1.0),
         "ramp": 1 + 0.9 * r0[:, 0] / R}[kind]
    return with_weights(pack, w)


def test_constant_pool_weights_are_averaged_as_before():
    plain = pack_of("cylinder.rpk")
    pack = _weighted_cylinder("constant")
    seq = pgse(oblique(4), 3e9)
    got, ref = pack.replay(seq, complex_signal=True, K=pack.K), plain.replay(seq, complex_signal=True, K=plain.K)
    assert got.estimator == "axial-orbit" and got.plan.estimator_note is None
    np.testing.assert_allclose(got, ref, atol=1e-6, rtol=0)   # float32 weights of 2.5 are exact; the mean is of unit weights


@pytest.mark.parametrize("kind", ["3:1", "ramp"])
def test_position_dependent_weights_are_the_plain_weighted_mean_and_the_plan_says_why(kind):
    pack = _weighted_cylinder(kind)
    seq = pgse(oblique(4), 3e9)
    got = pack.replay(seq, complex_signal=True, K=pack.K)
    naive = pack.replay(seq, complex_signal=True, K=pack.K, estimator="naive")
    assert got.estimator == "naive"
    np.testing.assert_array_equal(got, naive)
    np.testing.assert_array_equal(got.se, naive.se)
    assert "spin weights vary within pool" in got.plan.estimator_note
    assert "plain mean" in got.plan.estimator_note
    assert naive.plan.estimator_note is None                  # a read that was asked to be naive has nothing to explain
    with pytest.raises(ValueError, match="axial-orbit: the pack's spin weights vary within pool"):
        pack.replay(seq, estimator="axial-orbit", K=pack.K)


# ------------------------------------------------------------------------------------ M4: what is scattered back

def test_the_weights_of_the_pool_that_is_read_decide_and_not_those_of_the_others():
    pack = dr.read_rpk(DATA / "isolated_lumen.rpk", allow_uncertified=True)
    pools = np.asarray(pack.arrays["comp_static"])
    assert np.unique(pools).tolist() == [0, 1, 2]
    # Constant in pool 0, in the ratio 3 : 1 in the two others.
    pack = with_weights(pack, np.where((pools > 0) & (np.arange(pools.size) % 2 == 0), 3.0, 1.0))
    T = float(pack.meta["walk_params"]["T_max"])
    seq = dr.pgse(oblique(3), 0.2 * T, 0.5 * T, bvalues=np.full(3, 40.0), n_t=200)
    constant, varying = (pack.replay(seq, compartment=pool) for pool in (0, 1))
    assert getattr(constant.plan, "estimator_note", None) is None
    assert "vary within pool 1 " in varying.plan.estimator_note


def test_a_walker_mask_is_never_averaged_by_default():
    pack = pack_of("cylinder.rpk")
    mask = np.arange(pack.n_walkers) % 3 == 0
    seq = pgse(oblique(4), 3e9)
    got = pack.replay(seq, compartment=mask, complex_signal=True, K=pack.K)
    assert got.estimator == "naive"
    np.testing.assert_array_equal(got, pack.replay(seq, compartment=mask, complex_signal=True, K=pack.K, estimator="naive"))
    with pytest.raises(ValueError, match="boolean walker mask"):
        pack.replay(seq, compartment=mask, estimator="axial-orbit", K=pack.K)


def test_a_protocol_keeps_each_rows_own_value_se_cutoff_error_plan_and_estimator():
    pack = pack_of("cylinder.rpk")
    d = oblique(4)
    quiet, loud = pgse(d, 3e6), pgse(d, 3e9)                  # one TE each; the rows' se differ more than 30-fold
    rows = (np.array([0, 2, 4, 6]), np.array([1, 3, 5, 7]))
    got = pack.replay(dr.Protocol([quiet, loud], rows=rows), complex_signal=True, tol=0.25)   # a planned read: the plans differ
    parts = [pack.replay(s, complex_signal=True, tol=0.25) for s in (quiet, loud)]
    assert got.se.max() > 30 * got.se.min()
    assert not np.array_equal(parts[0].cutoff_error, parts[1].cutoff_error)
    assert parts[0].plan != parts[1].plan
    for part, r in zip(parts, rows):
        np.testing.assert_array_equal(got[r], part)
        np.testing.assert_array_equal(got.se[r], part.se)
        np.testing.assert_array_equal(got.cutoff_error[r], part.cutoff_error)
    assert got.plan == (parts[0].plan, parts[1].plan)
    assert got.estimator == (parts[0].estimator, parts[1].estimator)


def test_a_protocol_of_sequences_that_choose_different_estimators_names_each():
    pack = pack_of("sphere.rpk")
    avg, odd = pgse(oblique(2), 4e9), wobbled(pgse(oblique(2, seed=7), 2e9), 0)
    got = pack.replay(dr.Protocol([avg, odd], rows=(np.array([1, 3]), np.array([0, 2]))), complex_signal=True, K=pack.K)
    assert got.estimator == ("full-orbit", ("naive", "full-orbit"))
    np.testing.assert_array_equal(got[[1, 3]], pack.replay(avg, complex_signal=True, K=pack.K))
    np.testing.assert_array_equal(got.se[[0, 2]], pack.replay(odd, complex_signal=True, K=pack.K).se)


# ------------------------------------------------------------------------------------ M3: the cost of J0

def test_j0_is_the_circles_mean_to_1e_14_on_both_sides_of_its_join():
    # The mean of cos(x cos(angle)) over 16384 points of the circle, summed without rounding, against the function.
    nodes = np.cos((np.arange(4096) + 0.5) * np.pi / 8192)
    inside = np.random.default_rng(0).uniform(0.0, 32.0, 200)
    x = np.concatenate([[1e-9, 2.404825557695773, 31.999999999999996, 32.0, 32.00000000000001, 57.3, 1234.5], inside])
    want = np.array([math.fsum(np.cos(v * nodes)) / nodes.size for v in x])
    assert np.max(np.abs(orbit.j0(x) - want)) < 1e-14
    np.testing.assert_array_equal(orbit.j0(-x), orbit.j0(x))
    assert orbit.j0(0.0) == 1.0 and np.isnan(orbit.j0(np.nan))


def test_the_averaged_axial_read_holds_a_block_of_temporaries_and_equals_the_whole_array_form():
    import tracemalloc
    rng = np.random.default_rng(2)
    n, m = 5000, 64
    phase, cosine, sine = (rng.normal(size=(n, m)) for _ in range(3))
    field = rng.normal(size=(n, 1))
    whole = orbit._axial_average(phase + field, np.hypot(cosine, sine))
    for block in (1, 7, 4096, 10000):
        np.testing.assert_array_equal(
            orbit._axial_average_blocked(phase, cosine, sine, field, block=block), whole)
    np.testing.assert_array_equal(
        orbit._axial_average_blocked(phase, cosine, sine, None),
        orbit._axial_average(phase, np.hypot(cosine, sine)))
    tracemalloc.start()
    orbit._axial_average_blocked(phase, cosine, sine, field, block=250)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 1.5 * n * m * 16                            # the result (complex128) plus a block; the whole-array form holds ~4 such arrays


@pytest.mark.parametrize("route", ["replay", "replay_bloch", "walker_signals"])
def test_preparation_counts_toward_the_pack_horizon(route):
    pack = pack_of("sphere.rpk")
    te = pack.T_window
    timing = dr.SequenceTiming(0.0, 0.0, 0.0, t_prep=te / 10)
    seq = dr.gre(te, n_t=101, timing=timing)
    assert seq.encoding.TE[0] == te
    with pytest.raises(ValueError, match="echo_beyond_walk: the full sequence grid including preparation"):
        getattr(pack, route)(seq)


@pytest.mark.parametrize("storage", [False, True], ids=["spin", "stimulated"])
def test_idle_preparation_does_not_count_as_t1_storage(storage):
    pack = pack_of("sphere.rpk")
    dt = pack.T_window / 1000
    te, tm, prep = 600 * dt, 200 * dt, 100 * dt
    t1 = 0.04
    timing = dr.SequenceTiming(0.0, 0.0, 0.0, t_prep=prep)
    kwargs = dict(bvalues=0, TE=te, n_t=601, slew_rate=np.inf, timing=timing)
    if storage:
        seq = dr.pgste([1, 0, 0], 50 * dt, tm, **kwargs)
        expected = 0.5 * np.exp(-tm / t1)
    else:
        seq = dr.pgse([1, 0, 0], 50 * dt, 200 * dt, **kwargs)
        expected = 1.0
    tissue = dr.Tissue(T1={pool.name: t1 for pool in pack.substrate.pools})
    np.testing.assert_allclose(pack.replay(seq, tissue=tissue), expected, atol=1e-12, rtol=0)


def test_prepared_pathway_counts_only_storage_for_t1():
    from dmipy_replay.phantom.substrates import FreeWater

    pack = pack_of("sphere.rpk")
    dt = pack.T_window / 1000
    t1 = 0.04
    timing = dr.SequenceTiming(0.0, 0.0, 0.0, t_prep=100 * dt)
    sign = np.r_[np.zeros(100), np.ones(200), np.zeros(200), -np.ones(200), 0.0]
    seq = dr.ScannerSequence(np.zeros((1, len(sign), 3)), dt, gate=sign, timing=timing)
    tissue = dr.Tissue(T1={pool.name: t1 for pool in pack.substrate.pools})
    water = FreeWater(m0=1.0, tissue=dr.Tissue(D=2e-9, T1=t1))
    expected = np.exp(-200 * dt / t1)
    np.testing.assert_allclose(pack.replay(seq, tissue=tissue), expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(water.response(seq), expected, atol=1e-12, rtol=0)
