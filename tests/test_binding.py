"""Reversible surface binding on stored walks."""

import numpy as np
import pytest

from dmipy_replay.replay.replay import ReplayPack
from dmipy_replay.spec.substrate import Domain, PoolSpec, Seeding, SubstrateSpec, Surface, Validity, Wall


def expm(matrix):
    """The matrix exponential of the references; the reader itself needs no scipy."""
    return pytest.importorskip("scipy.linalg").expm(matrix)


def reflecting_spec(kind="plane", radius=0.5):
    walls = []
    boundary = ["reflect", "open", "open"]
    if kind != "plane":
        walls = [Wall("wall", Surface(kind, radius=radius, center=[0, 0, 0], axis=[0, 0, 1]), 1, None)]
        boundary[0] = "open"
    return SubstrateSpec("test/reflecting", Domain([-radius] * 3, [radius] * 3, boundary),
                         [PoolSpec(0, "extra", None, 0), PoolSpec(1, "intra", None)],
                         walls, Seeding([1]), Validity(radius, ["gradient"]))


def fixed_uniforms(seed, walker, ordinal):
    """Use a fixed contact threshold and a unit exponential dwell deviate."""
    return np.broadcast_to([0.25, 0.5, np.exp(-1)], (walker.size, 3))


def contact_pack(slope, amplitude):
    slope, amplitude = np.atleast_1d(slope), np.atleast_1d(amplitude)
    arrays = {
        "pos_x": np.zeros((slope.size, 2)),
        "blt_start": np.zeros(slope.size),
        "blt_endpoint": -slope,
        "blt_bridge_dst": -amplitude[:, None] / np.sqrt(2),
    }
    meta = {
        "walk_params": {"diffusivity": 1.0, "T_max": 1.0, "block": {"h": 0.1},
                        "windows": {"T": 1.0, "n": 1}},
        "compression": {"channels": {"boundary_local_time": {"T": 1.0, "K": 1}}},
    }
    meta["substrate"] = reflecting_spec().to_dict()
    return ReplayPack(arrays, meta)


def whole_curves(bridge, rows):
    """The growing curves at every place of the grid, from their cells."""
    curves = bridge.curves(rows)
    cells = [curves.within(np.arange(rows.size), np.full(rows.size, cell))[:, :-1] for cell in range(bridge.cells)]
    return np.column_stack([*cells, curves.end])


@pytest.mark.parametrize("K", [1, 2, 9, 130])
def test_the_curve_by_cells_is_the_curve_on_the_whole_grid(K):
    """The curve's definition on the whole grid, one large transform a walker, and every crossing found on it."""
    from dmipy_replay.replay.binding_contact import _ContactBridge, _Curves

    rng, n = np.random.default_rng(K), 23
    contact = np.cumsum(rng.random((n, 4 * K + 1))**8, axis=1)
    contact -= contact[:, :1]
    x = np.linspace(0, 1, 4 * K + 1)
    bands = (contact - contact[:, -1:] * x) @ np.sin(np.pi * x[:, None] * np.arange(1, K + 1)) / (2 * K)
    bands += rng.normal(scale=0.03, size=bands.shape) * contact[:, -1:] / K**0.5          # as few bits leave it
    bridge = _ContactBridge(0.3, 2.0, rng.random(n), contact[:, -1], bands)
    assert bridge.grid.size == 192 * K + 1

    place = np.pi * np.linspace(0, 1, 192 * K + 1)
    wavering = bridge.base[:, None] + bridge.slope[:, None] * bridge.grid + bands @ np.sin(np.outer(np.arange(1, K + 1), place))
    wavering[:, 0], wavering[:, -1] = bridge.base, bridge.end
    growing = (np.maximum.accumulate(wavering, axis=1) + np.minimum.accumulate(wavering[:, ::-1], axis=1)[:, ::-1]) / 2
    growing = np.minimum(growing, bridge.end[:, None])
    assert np.any(np.diff(wavering, axis=1) < 0)                                          # it does waver
    np.testing.assert_allclose(whole_curves(bridge, np.arange(n)), growing, atol=1e-12 * bridge.slope.max())

    kept: dict = {}
    for rows in (np.arange(n), np.array([4, 2, 11])):                                     # the second lot takes over the memory of the first
        curves = _Curves(bridge, rows, kept)
        for share in (-0.02, 0.003, 0.37, 0.81, 1.0, 1.01):
            level = bridge.base[rows] + share * bridge.slope[rows]
            hit = bridge.first_crossings(curves, np.arange(rows.size), level, np.zeros(rows.size), np.full(rows.size, 9.0))
            for row, height, at in zip(rows, level, hit, strict=True):
                right = np.searchsorted(growing[row], height)
                if right == growing.shape[1]:
                    assert at == np.inf
                elif right == 0:
                    assert at == 0.3
                else:
                    low, high = growing[row, right - 1:right + 1]
                    assert at == pytest.approx(0.3 + 2.0 * (right - 1 + (height - low) / (high - low)) / (192 * K), abs=1e-8 / K)


def test_binding_contact_grows_and_keeps_each_window_endpoint():
    from dmipy_replay.replay.binding_contact import contact_bridges

    first = contact_pack([1.0, 1.0, 0.0], [-4.0, 4.0, 4.0])
    second = contact_pack([2.0, 3.0, 1.0], [4.0, -4.0, -4.0])
    rows = np.arange(3)
    cumulative = np.zeros(rows.size)
    for bridge, pack in zip(contact_bridges([(first, 0, 1), (second, 1, 1)], 3, 2),
                           (first, second)):
        stored = whole_curves(bridge, rows)
        assert np.all(stored[:, 0] <= cumulative)
        cumulative = cumulative + pack.arrays["blt_start"] - pack.arrays["blt_endpoint"]
        np.testing.assert_array_equal(stored[:, -1], cumulative)
        assert np.all(np.diff(stored, axis=1) >= 0)
    # An overshoot is pinned to the endpoint, and a dip stays below the start, where no binding level lies.
    np.testing.assert_allclose(stored[:, stored.shape[1] // 2], [3, -0.25, -1.75], rtol=0, atol=1e-14)

    # A band can reverse the bridge even after clipping to its exact bounds.
    ringing = contact_pack(1.0, 0.0)
    ringing.arrays["blt_bridge_dst"] = np.array([[0, -0.25 / np.sqrt(2)]])
    bridge, = contact_bridges(ringing._windows(), 1, 1)
    projected = whole_curves(bridge, np.array([0]))
    assert np.all(np.diff(projected, axis=1) >= 0)
    assert projected[0, 0] <= 0 and projected[0, -1] == 1


def test_rounded_bands_bind_no_water_that_has_met_no_wall():
    """A pack may keep few bits a band. Water that first touches at half time must not bind before, however coarse the rounding."""
    from dmipy_replay.replay.binding_contact import bound_start, contact_bridges

    n, K = 2000, 64
    t = np.linspace(0, 1, 8 * K + 1)
    rng = np.random.default_rng(5)
    B = rng.uniform(1, 3, n)[:, None] * np.maximum(t - 0.5, 0) * 2
    B[:200] = 0                                                              # these never touch at all
    residual = B[:, -1:] * t - B                                             # bands of minus the contact, as a pack holds them
    bands = np.sqrt(2) * residual @ np.sin(np.pi * t[:, None] * np.arange(1, K + 1)) / (t.size - 1)
    count = 0.02
    pack = contact_pack(np.ones(n), np.zeros(n))
    pack.arrays |= dict(blt_start=np.zeros(n), blt_endpoint=-B[:, -1], blt_bridge_dst=np.rint(bands / count + rng.uniform(-0.5, 0.5, bands.shape)) * count)
    pack.meta["compression"]["channels"]["boundary_local_time"]["K"] = K
    bridge, = contact_bridges(pack._windows(), n, 1.0)
    contact = whole_curves(bridge, np.arange(n))
    assert np.all(contact[:200] <= 0)
    contact, B = contact[200:], B[200:]
    noise = np.std(contact[:, contact.shape[1] // 4])
    early = contact[:, contact.shape[1] // 4].mean()
    assert noise > 0.01 and abs(early) < 0.2 * noise                         # as often below nought as above
    late = contact[:, 3 * contact.shape[1] // 4].mean()
    assert late == pytest.approx(B[:, 6 * K].mean(), abs=0.006)          # four errors of the mean
    _, _, weights, _, _ = bound_start([bridge], n, 0.25, D=1.0, K=0.2, seed=1)       # a window before the first touch: no share below nought
    assert np.all(weights >= 0)


def test_binding_contact_uses_the_projected_curve_for_crossings(monkeypatch):
    from dmipy_replay.replay import binding_contact

    def uniforms(seed, walker, ordinal):
        return np.broadcast_to([np.exp(-1.5), 0.5, np.exp(-1)], (walker.size, 3))

    monkeypatch.setattr(binding_contact, "_uniforms", uniforms)
    pack = contact_pack(1.0, 4.0)
    result = pack._binding_events(kappa=1, tau=0.1, seed=2, acquisition_end=1)
    assert result.n_events == 0


def test_binding_contact_resumes_at_the_crossed_level_with_plain_dwell(monkeypatch):
    from dmipy_replay.replay import binding_contact

    monkeypatch.setattr(binding_contact, "_uniforms", fixed_uniforms)
    pack = contact_pack([10.0, 0.0], [0.0, 0.0])
    result = pack._binding_events(kappa=1, tau=0.1, seed=2, acquisition_end=0.65)
    crossings = np.arange(1, 4) * np.log(4) / 10
    binds = crossings + np.arange(3) * 0.1
    np.testing.assert_array_equal(result.offsets, [0, 5, 5])
    np.testing.assert_allclose(result.t, [binds[0], binds[0] + 0.1, binds[1], binds[1] + 0.1, binds[2]],
                               atol=1e-10, rtol=0)


def test_binding_contact_stitches_window_local_contact(monkeypatch):
    from dmipy_replay.replay import binding_contact

    monkeypatch.setattr(binding_contact, "_uniforms", fixed_uniforms)
    pack = contact_pack(1.0, 0.0)
    pack.meta["walk_params"]["windows"]["n"] = 2
    pack.meta["walk_params"]["T_max"] = 2
    pack.arrays.update({f"s1/{name}": tensor for name, tensor in list(pack.arrays.items())})
    result = pack._binding_events(kappa=1, tau=0.1, seed=2, acquisition_end=2)
    np.testing.assert_allclose(result.t, [np.log(4), np.log(4) + 0.1], atol=1e-10, rtol=0)


def test_binding_contact_reads_the_negative_c2_log_weight():
    from hashlib import sha256
    from pathlib import Path

    path = Path(__file__).parent / "data" / "cylinder.rpk"
    assert sha256(path.read_bytes()).hexdigest() == "c7370ac806261324db3601d6e4622eb87b78a7761f5581ae50446a344f4508a4"
    pack = ReplayPack.load(path, allow_uncertified=True)
    result = pack._binding_events(kappa=1e-4, tau=0.005, seed=13, acquisition_end=0.002)
    assert 20 < np.count_nonzero(result.counts) < pack.n_walkers


def test_a_truncated_late_contact_has_a_negative_early_window_increment():
    from dmipy_replay.replay.compression import local_time_at

    # A true unit contact at the window endpoint has residual -t on [0, 1)
    # and first sine amplitude -2/pi. Its early reconstructed increment is negative.
    pack = contact_pack(1.0, -2 / np.pi)
    b0, bw = -local_time_at(pack.arrays, {"T": 1.0}, [0, 0.25], smoothed=True)[0]
    assert bw - b0 == pytest.approx(-0.20015815807855303)
    increments = np.r_[bw - b0, np.full(4, 1.3)]
    assert increments.mean() > 0
    assert 1 + np.var(increments) / increments.mean() ** 2 < 4


def test_contact_replay_conserves_mz_and_separates_pools(monkeypatch):
    from dmipy_replay.replay import binding_contact

    monkeypatch.setattr(binding_contact, "_uniforms", fixed_uniforms)
    pack = contact_pack([10.0, 0.0], [0.0, 0.0])
    result = pack.replay_binding(times=[0, 0.12, 0.17, 0.24], kappa=1, tau=0.1, seed=2,
                                 T1_free=np.inf, T2_free=np.inf, T1_bound=np.inf, T2_bound=np.inf)
    np.testing.assert_array_equal(result.bound_share, [0, 0, 0.5, 0])
    np.testing.assert_array_equal(result.bound.signal[:, 2], result.bound_share)
    np.testing.assert_array_equal(result.free.signal[:, 2], 1 - result.bound_share)
    np.testing.assert_array_equal(result.total.signal[:, 2], 1)
    np.testing.assert_array_equal(result.bound.se[:, 2], [0, 0, 0.5, 0])
    np.testing.assert_array_equal(result.total.se, 0)


def test_contact_replay_applies_rf_and_bound_transverse_decay(monkeypatch):
    from dmipy_replay.acquisition.rf import RFEvent
    from dmipy_replay.replay import binding_contact

    monkeypatch.setattr(binding_contact, "_uniforms", fixed_uniforms)
    pack = contact_pack([10.0, 0.0], [0.0, 0.0])
    result = pack.replay_binding(times=[0, 0.17], kappa=1, tau=0.1, seed=2,
                                 rf=[RFEvent(0, 90, "Mz→Mxy")],
                                 T1_free=np.inf, T2_free=np.inf, T1_bound=np.inf, T2_bound=0.01)
    bound_time = 0.17 - np.log(4) / 10
    np.testing.assert_allclose(result.bound.signal[:, 1], [0, -0.5 * np.exp(-bound_time / 0.01)], atol=1e-10)
    np.testing.assert_allclose(result.free.signal[:, 1], [-1, -0.5], atol=1e-12)
    np.testing.assert_allclose(result.total.signal, result.free.signal + result.bound.signal, atol=1e-12)


def test_contact_replay_recovers_longitudinal_magnetisation_across_binding(monkeypatch):
    from dmipy_replay.replay import binding_contact

    monkeypatch.setattr(binding_contact, "_uniforms", fixed_uniforms)
    pack = contact_pack([10.0, 0.0], [0.0, 0.0])
    result = pack.replay_binding(times=[0, 0.17], kappa=1, tau=0.1, seed=2, initial_mz=0,
                                 T1_free=0.3, T2_free=np.inf, T1_bound=0.5, T2_bound=np.inf,
                                 recover_longitudinal=True)
    bind = np.log(4) / 10
    np.testing.assert_allclose(result.bound.signal[:, 2], [0, -0.5 * np.expm1(-bind / 0.3 - (0.17 - bind) / 0.5)],
                               atol=1e-10)
    np.testing.assert_allclose(result.free.signal[:, 2], [0, -0.5 * np.expm1(-0.17 / 0.3)], atol=1e-12)


def test_zero_binding_matches_ordinary_bloch_bit_for_bit():
    from dmipy_replay.acquisition.rf import RFEvent
    from dmipy_replay.replay.bloch import replay_bloch

    pack = contact_pack([10.0, 0.0], [0.0, 0.0])
    rf = [RFEvent(0.0, 90.0, "Mz→Mxy"), RFEvent(0.1, 180.0, "Mxy→Mxy")]
    t2 = 0.3
    states, _ = replay_bloch(np.zeros((2, 3, 3)), 0.1, np.zeros((1, 3, 3)), 0.1, rf,
                             T2=t2, T1=np.inf, return_state=True)
    without = pack.replay_binding(times=[0, 0.2], kappa=0, tau=0, seed=2, rf=rf,
                                  T1_free=np.inf, T2_free=t2, T1_bound=0.5, T2_bound=0.2)
    np.testing.assert_array_equal(without.total.signal[-1], states[0].mean(axis=-1))
    np.testing.assert_array_equal(without.free.signal, without.total.signal)
    np.testing.assert_array_equal(without.bound.signal, 0)


@pytest.mark.parametrize("shape, strength, dwell", [
    ("planes", 0.5, 0.3), ("planes", 1.0, 0.3), ("disk", 1.0, 0.3),
])
def test_free_start_matches_walked_in_and_finite_volumes(shape, strength, dwell):
    from binding_walk import encounters, finite_volume_share, walked_in, write_record

    R, D, count = 1e-6, 2e-9, 6000
    unit = R ** 2 / D
    kappa, tau = strength * D / R, dwell * unit
    times = unit * np.array([0, 0.03, 0.1, 0.2, 0.5, 1.0])
    records, dt, duration = encounters(shape, R, D, 0.06 * R, times[-1], count, seed=131)
    pack = write_record(records, dt, duration, D, count, 50, reflecting_spec("plane" if shape == "planes" else "cylinder", R))
    direct_records, direct_dt, _ = encounters(shape, R, D, 0.06 * R, times[-1], count, seed=132)
    direct = walked_in(direct_records, direct_dt, D, count, times, kappa, tau, seed=912)
    expected_bound = finite_volume_share(R, D, kappa, tau, times, "free", dimension=1 if shape == "planes" else 2)
    for route in ("contact",):
        result = pack.replay_binding(times=times, kappa=kappa, tau=tau, seed=913, route=route,
                                     T1_free=np.inf, T2_free=np.inf, T1_bound=np.inf, T2_bound=np.inf)
        np.testing.assert_array_equal(result.total.signal[:, 2], 1)
        np.testing.assert_array_equal(result.total.se[:, 2], 0)
        np.testing.assert_array_equal(result.free.signal[:, 2] + result.bound.signal[:, 2], 1)
        error = result.bound.signal[1:, 2] - expected_bound[1:]
        se = result.bound.se[1:, 2]
        direct_error = result.bound.signal[1:, 2] - direct.mean(axis=0)[1:]
        combined_se = np.hypot(se, direct.std(axis=0, ddof=1)[1:] / np.sqrt(count))
        print(f"{shape} {strength:g} {dwell:g} {route}: oracle z={error / se}, direct z={direct_error / combined_se}")
        assert np.all(np.abs(error) < 5 * se)
        assert np.all(np.abs(direct_error) < 5 * combined_se)


def test_binding_views_match_fresh_scaled_walks():
    from binding_walk import encounters, write_record

    R, D, count = 1e-6, 2e-9, 400
    unit = R ** 2 / D
    kappa, tau = D / R, 0.3 * unit
    times = unit * np.array([0, 0.03, 0.1, 0.3])
    root = 1.25

    def make_pack(radius, diffusivity, duration, kappa_max):
        records, dt, duration = encounters("planes", radius, diffusivity, 0.08 * radius, duration, count, seed=15)
        return write_record(records, dt, duration, diffusivity, count, 15, reflecting_spec(radius=radius))

    pack = make_pack(R, D, 0.5 * unit, root * kappa)
    settings = [
        (pack.at_length_scale(2), make_pack(2 * R, 4 * D, 0.5 * unit, 2 * root * kappa), times, 2 * kappa, tau),
        (pack.at_diffusivity(2 * D), make_pack(R, 2 * D, 0.25 * unit, 2 * root * kappa), times / 2, 2 * kappa, tau / 2),
    ]
    decay = dict(T1_free=np.inf, T2_free=np.inf, T1_bound=np.inf, T2_bound=np.inf)
    for view, fresh, marks, reactivity, dwell in settings:
        for route in ("contact",):
            got = view.replay_binding(times=marks, kappa=reactivity, tau=dwell, seed=27, route=route, **decay)
            expected = fresh.replay_binding(times=marks, kappa=reactivity, tau=dwell, seed=27, route=route, **decay)
            np.testing.assert_array_equal(got.bound_share, expected.bound_share)
            np.testing.assert_array_equal(got.total.signal, expected.total.signal)


def test_walked_in_plane_reference_starts_bound_and_at_equilibrium():
    from binding_walk import encounters, finite_volume_share, walked_in

    R, D, count = 1e-6, 2e-9, 5000
    unit = R ** 2 / D
    kappa, tau = D / R, 0.3 * unit
    times = unit * np.array([0, 0.03, 0.1, 0.2, 0.5, 1.0])
    volume, dt, _ = encounters("planes", R, D, 0.06 * R, times[-1], count, seed=135)
    wall, wall_dt, _ = encounters("planes", R, D, 0.06 * R, times[-1], count, seed=47, on_wall=True)
    free = walked_in(volume, dt, D, count, times, kappa, tau, seed=791)
    bound = walked_in(wall, wall_dt, D, count, times, kappa, tau, seed=119, initially_bound=True)
    bound_weight = kappa * tau / (R + kappa * tau)
    equilibrated = bound_weight * bound + (1 - bound_weight) * free
    for start, samples in (("bound", bound), ("equilibrium", equilibrated)):
        expected = finite_volume_share(R, D, kappa, tau, times, start)
        difference = samples.mean(axis=0) - expected
        se = samples.std(axis=0, ddof=1) / np.sqrt(count)
        print(f"walked-in {start}: z={difference[1:] / se[1:]}")
        np.testing.assert_allclose(difference[0], 0, atol=1e-12)
        assert np.all(np.abs(difference[1:]) < 5 * se[1:])


def test_exchange_free_bound_copy_contributes_from_zero():
    pack = contact_pack([2.0, 4.0], [0.0, 0.0])
    options = dict(times=[0, 0.2], kappa=0, tau=np.inf, seed=2,
                   T1_free=np.inf, T2_free=np.inf, T1_bound=np.inf, T2_bound=np.inf)
    free = pack.replay_binding(**options)
    bound = pack.replay_binding(**options, start="bound", window=0.5, K=0.25)
    mixed = pack.replay_binding(**options, start="equilibrium", window=0.5, K=0.25)
    np.testing.assert_array_equal(free.bound_share, 0)
    np.testing.assert_array_equal(bound.bound_share, 1)
    np.testing.assert_allclose(mixed.bound_share, 3 / 7)
    np.testing.assert_allclose(mixed.free.signal[:, 2], 4 / 7)
    np.testing.assert_array_equal(mixed.total.signal[:, 2], 1)
    np.testing.assert_array_equal(mixed.total.se, 0)
    assert mixed.variance_factor == pytest.approx(1 + 1 / 9)
    assert mixed.window_local_time == pytest.approx(1.5)
    assert mixed.window_normalization == "ensemble"


def test_equilibrium_standard_error_uses_paired_walker_residuals():
    pack = contact_pack([2.0, 4.0], [0.0, 0.0])
    result = pack.replay_binding(times=[0], kappa=0, tau=np.inf, seed=2, start="equilibrium", window=0.5, K=0.25,
                                 T1_free=np.inf, T2_free=np.inf, T1_bound=np.inf, T2_bound=np.inf)
    np.testing.assert_allclose(result.bound.se[:, 2], 4 / 49)
    np.testing.assert_allclose(result.free.se[:, 2], 4 / 49)
    np.testing.assert_array_equal(result.total.se, 0)
    np.testing.assert_allclose(result.bound_share_se, 4 / 49)


def test_binding_standard_error_above_floor_refuses_by_name():
    pack = contact_pack([2.0, 4.0], [0.0, 0.0])
    with pytest.raises(ValueError, match=r"^binding_error_above_floor: no tested window through 0.8 s"):
        pack.replay_binding(times=[0, 0.2], kappa=0, tau=np.inf, seed=2, start="equilibrium", window=0.5,
                            K=0.25, error_floor=0.01,
                            T1_free=np.inf, T2_free=np.inf, T1_bound=np.inf, T2_bound=np.inf)


def test_sealed_cylinder_bound_share_for_each_start():
    from hashlib import sha256
    from pathlib import Path

    from binding_walk import finite_volume_share

    path = Path(__file__).parent / "data" / "cylinder.rpk"
    assert sha256(path.read_bytes()).hexdigest() == "c7370ac806261324db3601d6e4622eb87b78a7761f5581ae50446a344f4508a4"
    pack = ReplayPack.load(path, allow_uncertified=True)
    radius, D = 2e-6, pack.diffusivity
    kappa, tau = D / radius, 0.3 * radius ** 2 / D
    times = np.array([0, 0.002, 0.004, 0.008])
    for start in ("free", "bound", "equilibrium"):
        opts = {} if start == "free" else {"window": 0.032}
        got = pack.replay_binding(times=times, kappa=kappa, tau=tau, seed=13, start=start,
                                  T1_free=np.inf, T2_free=np.inf, T1_bound=np.inf, T2_bound=np.inf, **opts)
        expected = finite_volume_share(radius, D, kappa, tau, times, start, dimension=2)
        print(f"sealed cylinder {start}: share {got.bound_share}, SE {got.bound_share_se}, expected {expected}")
        np.testing.assert_array_less(np.abs(got.bound_share - expected), 5 * got.bound_share_se + 1e-10)


def test_binding_resolution_restarts_at_the_end_of_each_rf_pulse():
    from hashlib import sha256
    from pathlib import Path

    from dmipy_replay.acquisition.rf import RFEvent

    path = Path(__file__).parent / "data" / "cylinder.rpk"
    assert sha256(path.read_bytes()).hexdigest() == "c7370ac806261324db3601d6e4622eb87b78a7761f5581ae50446a344f4508a4"
    pack = ReplayPack.load(path, allow_uncertified=True)
    opts = dict(times=[0, 0.001, 0.002, 0.0025, 0.003, 0.004, 0.006], kappa=0, tau=0, seed=13,
                rf=[RFEvent(0.00325, 90, "pulse", duration_s=0.0015)],
                T1_free=np.inf, T2_free=np.inf, T1_bound=np.inf, T2_bound=np.inf)
    got = pack.replay_binding(**opts)
    # 2.5 ms is the first instant of the pulse: nothing has been played yet, so the sample belongs to the time before it.
    assert got.resolved == (False, False, True, True, False, False, True)
    np.testing.assert_array_equal(got.cohort_error, [0.02, 0.02, np.nan, np.nan, 0.02, 0.02, np.nan])
    assert contact_pack(1.0, 0.0).replay_binding(**opts).resolved == (False,) * 7


def test_binding_resolution_holds_up_to_the_first_instant_of_the_next_pulse():
    """In a train the sample just before each pulse is resolved, also where centre minus half a duration rounds below it."""
    from dmipy_replay.acquisition.rf import RFEvent
    from dmipy_replay.replay.binding import contact_resolution

    period, duration, count = 0.1, 0.01, 30
    rf = [RFEvent(k * period + duration / 2, 90, "pulse", duration_s=duration) for k in range(count)]
    before = np.array([(k + 1) * period for k in range(count)])
    ends = np.array([k * period + duration for k in range(count)])
    assert contact_resolution(before, rf, band_s=0.004, diffusion_s=0.02)[0] == (True,) * count
    assert contact_resolution(before + 1e-6, rf, band_s=0.004, diffusion_s=0.02)[0] == (False,) * (count - 1) + (True,)
    assert contact_resolution(ends, rf, band_s=0.004, diffusion_s=0.02)[0] == (False,) * count


def test_binding_pulse_train_does_not_depend_on_walker_blocks():
    from dmipy_replay.acquisition.rf import RFEvent

    pack = contact_pack([0, 100, 8, 24, 0, 44], [0] * 6)
    rf = [RFEvent(0.06, 110, "pulse", duration_s=0.1, offset_hz=4),
          RFEvent(0.22, 65, "pulse", duration_s=0.1, offset_hz=-7)]
    options = dict(times=[0, 0.11, 0.17, 0.27, 0.3], kappa=1, tau=0.08, seed=3,
                   T1_free=0.3, T2_free=0.07, T1_bound=0.5, T2_bound=0.02,
                   rf=rf, longitudinal="recover", rf_step_s=0.001, start="equilibrium", window=0.25)
    expected = pack.replay_binding(**options, walker_block_size=1)
    assert np.any(expected.bound.signal[1:, 2])
    for size in (2, 6):
        actual = pack.replay_binding(**options, walker_block_size=size)
        for pool in ("free", "bound", "total"):
            np.testing.assert_allclose(getattr(actual, pool).signal, getattr(expected, pool).signal, rtol=0, atol=1e-12)
            np.testing.assert_allclose(getattr(actual, pool).se, getattr(expected, pool).se, rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual.bound_share, expected.bound_share, rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual.bound_share_se, expected.bound_share_se, rtol=0, atol=1e-12)


def test_binding_accepts_one_rounding_step_past_walk_end():
    pack = contact_pack(1.0, 0.0)
    pack.meta["walk_params"]["windows"]["T"] = 0.3
    opts = dict(kappa=0, tau=0, seed=1, T1_free=1, T2_free=1, T1_bound=1, T2_bound=1)
    expected = pack.replay_binding(times=[0, 0.3], **opts)
    rounded = np.nextafter(0.3, np.inf)
    actual = pack.replay_binding(times=[0, rounded], **opts)
    assert actual.times[-1] == rounded
    np.testing.assert_array_equal(actual.total.signal, expected.total.signal)
    with pytest.raises(ValueError, match="binding_acquisition_invalid"):
        pack.replay_binding(times=[0, np.nextafter(rounded, np.inf)], **opts)


def checked_binding_fixture(name):
    from hashlib import sha256
    from pathlib import Path

    root = Path(__file__).parent / "data" / "binding"
    digests = {name: digest for digest, name in
               (line.split() for line in (root / "SHA256SUMS").read_text().splitlines())}
    path = root / name
    assert sha256(path.read_bytes()).hexdigest() == digests[name]
    return path


def cylinder_pack():
    from hashlib import sha256
    from pathlib import Path

    path = Path(__file__).parent / "data" / "cylinder.rpk"
    assert sha256(path.read_bytes()).hexdigest() == "c7370ac806261324db3601d6e4622eb87b78a7761f5581ae50446a344f4508a4"
    return ReplayPack.load(path, allow_uncertified=True)


def producer_binding_pack(name):
    return ReplayPack.load(checked_binding_fixture(name), allow_uncertified=True)


def test_walked_binding_is_refused_on_both_routes_and_views():
    pack = producer_binding_pack("binding-walked.rpk")
    assert any("bound_events_t" in key and pack.arrays[key].size for key in pack.arrays)
    for view in (pack, pack.window(1), pack.walkers(1, 4), pack.at_diffusivity(pack.diffusivity / 2)):
        for route in ("contact", "candidates"):
            with pytest.raises(ValueError, match=r"^binding_already_walked"):
                view.replay_binding(times=[0], kappa=0, tau=0, seed=4, T1_free=1, T2_free=1,
                                    T1_bound=1, T2_bound=1, route=route)


def test_binding_distinguishes_changed_permeability_from_permeable_walls():
    from dmipy_replay.spec.tissue import Tissue

    pack = cylinder_pack()
    wall = pack.meta["substrate"]["walls"][0]
    walked = 1e-5
    wall.update(outside_pool=0, permeability={"in_to_out": walked, "out_to_in": walked})
    options = dict(times=[0, pack.T_window], kappa=0, tau=0, seed=2,
                   T1_free=1, T2_free=1, T1_bound=1, T2_bound=1)
    with pytest.raises(ValueError, match=r"^binding_geometry_unproven: permeable walls.*one sealed cylinder"):
        pack.replay_binding(**options, tissue=Tissue(kappa_target=walked))
    with pytest.raises(ValueError, match=r"^binding_with_changed_permeability"):
        pack.at_permeability(2 * walked).replay_binding(**options)
    with pytest.raises(ValueError, match=r"^binding_with_changed_permeability"):
        pack.replay_binding(**options, tissue=Tissue(kappa_target=2 * walked))
    wall["permeability"]["out_to_in"] = 0.0
    with pytest.raises(ValueError, match=r"^binding_with_changed_permeability"):
        pack.replay_binding(**options, tissue=Tissue(kappa_target=walked))


def same_events(actual, expected, duration):
    """Whether the same walkers bind equally often, at times equal to rounding, which another block length or processor does otherwise."""
    return (np.array_equal(actual.offsets, expected.offsets) and np.array_equal(actual.label, expected.label)
            and np.allclose(actual.t, expected.t, rtol=0, atol=1e-12 * duration))


def test_binding_contact_reuses_projected_rows_and_preserves_draws_across_blocks(monkeypatch):
    from dmipy_replay.replay import binding_contact

    pack = contact_pack([5.0, 10.0, 0.1, 100.0, 15.0], [1.0, -2.0, 0.0, 5.0, 0.2])
    bridges = binding_contact.contact_bridges(pack._windows(), pack.n_walkers, 0.7)
    projected = []
    original = binding_contact._ContactBridge.curves

    def trace(bridge, rows, kept):
        projected.extend(rows)
        return original(bridge, rows, kept)

    monkeypatch.setattr(binding_contact._ContactBridge, "curves", trace)
    options = dict(kappa=1, tau=0.025, D=1, seed=3, acquisition_end=0.7)
    expected = binding_contact.binding_events(bridges, pack.n_walkers, **options, walker_block_size=1)
    binds = np.flatnonzero(np.diff(expected.offsets))
    assert 0 < binds.size < pack.n_walkers and projected == list(binds)          # each once, and no curve for water whose level the window never reaches
    projected.clear()
    actual = binding_contact.binding_events(bridges, pack.n_walkers, **options, walker_block_size=3)
    assert projected == list(binds)
    assert same_events(actual, expected, 0.7)
    np.testing.assert_array_equal(actual.offsets, expected.offsets)


@pytest.mark.parametrize("window", [None, 0.06, 0.1, 0.15])
def test_the_curves_left_folded_change_no_draw(window):
    """Two stored windows of 100 ms in few bits, every walker by hand with the curve of every window unpacked: the same bindings at the same instants, for water that
    starts free, or bound in a stretch of the walk that ends within the first window, at its end or within the second."""
    from pathlib import Path

    from dmipy_replay import read_rpk
    from dmipy_replay.replay import binding_contact
    from dmipy_replay.replay.binding import _physical_events, _uniforms

    pack = read_rpk(Path(__file__).parent / "data" / "windows.rpk", allow_uncertified=True)
    n, D, seed, kappa, tau = pack.n_walkers, pack.diffusivity, 11, 1.5e-4, 0.01
    bridges = binding_contact.contact_bridges(pack._windows(), n, 1.0)
    ends = [b.origin + b.duration for b in bridges]
    assert len(bridges) == 2
    whole = [b.curves(np.arange(n)) for b in bridges]
    first = np.full(n, np.iinfo(np.uint32).max)

    def crossing(i, level, start, stop):
        for b, curve, end in zip(bridges, whole, ends):
            if start <= end and stop >= b.origin:
                hit = b.first_crossings(curve, np.array([i]), np.array([level]), np.array([start]), np.array([stop]))[0]
                if np.isfinite(hit):
                    return hit
        return np.inf

    if window is None:
        origins = levels = None
    else:
        origins, levels, _, _, _ = binding_contact.bound_start(bridges, n, window, D=D, K=1e-7, seed=seed)
        last = [b for b in bridges if b.origin < window][-1]
        at = np.array([np.interp((window - last.origin) / last.duration, last.grid, c) for c in whole_curves(last, np.arange(n))])
        by_hand = np.maximum(at, 0) * _uniforms(seed, np.arange(n), first)[:, 0]
        np.testing.assert_allclose(levels, by_hand, rtol=1e-9)
        np.testing.assert_allclose(origins, [crossing(i, v, 0.0, window) if v > 0 else 0.0 for i, v in enumerate(levels)], rtol=1e-12)
    end = ends[-1] - (0.01 if window is None else window)
    events = binding_contact.binding_events(bridges, n, kappa=kappa, tau=tau, D=D, seed=seed, acquisition_end=end, bound_origins=origins, bound_levels=levels)
    seen = []
    for i in range(n):
        start = level = delay = 0.0
        if origins is not None:
            start, level = origins[i], levels[i]
            delay = -np.log(_uniforms(seed, np.array([i]), first[:1])[0, 2]) * tau
            seen.append((i, start, 0.0, delay))
        now, ordinal = start, 0
        while delay + now - start < end:
            u = _uniforms(seed, np.array([i]), np.array([ordinal]))[0]
            level += -np.log(u[0]) * D / kappa
            now = crossing(i, level, now, end - delay + start)
            if not np.isfinite(now) or delay + now - start >= end:
                break
            seen.append((i, now, delay + now - start, -np.log(u[2]) * tau))
            delay += seen[-1][3]
            ordinal += 1
    walker, instant, at, dwell = np.array(seen).T
    assert np.unique(walker, return_counts=True)[1].max() > 3 and np.sum(instant > ends[0]) > 100
    by_hand = _physical_events(n, walker.astype(int), at, at + dwell, end)
    np.testing.assert_array_equal(events.offsets, by_hand.offsets)
    np.testing.assert_allclose(events.t, by_hand.t, rtol=1e-12)
    np.testing.assert_array_equal(events.label, by_hand.label)


def test_binding_contact_finds_first_crossing_between_samples(monkeypatch):
    from dmipy_replay.replay import binding_contact

    # A monotone bridge still crosses strictly between knots of the projection grid.
    pack = contact_pack(1.0, 0.1)
    bridge, = binding_contact.contact_bridges(pack._windows(), pack.n_walkers, 1)
    j = bridge.grid.size // 2
    fraction = 0.27
    a, b = bridge.grid[j:j + 2]
    endpoint_levels = bridge.grid[j:j + 2] + 0.1 * np.sin(np.pi * bridge.grid[j:j + 2])
    level = (1 - fraction) * endpoint_levels[0] + fraction * endpoint_levels[1]
    monkeypatch.setattr(binding_contact, "_uniforms",
                        lambda seed, walker, ordinal: np.broadcast_to(
                            [np.exp(-level), 0.5, np.exp(-1)], (walker.size, 3)))
    events = pack._binding_events(kappa=1, tau=0.1, seed=2, acquisition_end=1)
    np.testing.assert_allclose(events.t[0], a + fraction * (b - a), atol=1e-14, rtol=0)


def test_binding_error_floor_suggests_a_window_that_meets_it():
    import re

    pack = contact_pack([4.0, 4.0, 4.0, 4.0], [-1.0, -0.5, 0.5, 1.0])
    options = dict(times=[0], kappa=0, tau=np.inf, seed=5, start="equilibrium", K=0.25,
                   error_floor=0.01, T1_free=np.inf, T2_free=np.inf, T1_bound=np.inf, T2_bound=np.inf)
    with pytest.raises(ValueError, match=r"^binding_error_above_floor") as refused:
        pack.replay_binding(**options, window=0.125)
    suggestion = re.search(r"window (\S+) s meets", str(refused.value))
    assert suggestion is not None
    longer = float(suggestion.group(1))
    read = pack.replay_binding(**options, window=longer)
    print(f"Suggested window {longer:g} s: bound share {read.bound_share[0]:.9g} +/- {read.bound_share_se[0]:.9g}")
    assert read.window == longer
    assert np.max([read.free.se, read.bound.se, read.total.se]) <= options["error_floor"]


def test_two_cylinder_bound_start_samples_wall_area():
    from dmipy_replay.replay.binding import binding_signal
    from dmipy_replay.replay.compression import bridge_basis, read_position_coeffs
    from dmipy_replay.replay.binding_contact import bound_start, contact_bridges

    with np.load(checked_binding_fixture("outside-two-cylinders.npz")) as data:
        D, T, radius = (float(data[key]) for key in ("diffusivity", "duration", "radius"))
        centers = data["centers"]
        arrays = {key: data[key] for key in ("pos_x", "pos_y", "blt_start", "blt_endpoint", "blt_bridge_dst")}
    channels = {"boundary_local_time": {"T": T, "K": arrays["blt_bridge_dst"].shape[1]}}
    pack = ReplayPack(arrays, {"compression": {"channels": channels},
                              "walk_params": {"diffusivity": D, "windows": {"T": T, "n": 1}}})
    n = pack.n_walkers
    bridges = contact_bridges(pack._windows(), n, T)
    origins, _, weights, _, _ = bound_start(bridges, n, T, D=D, K=radius, seed=120)
    coeff = read_position_coeffs(pack.arrays)
    basis, fraction = bridge_basis(origins, coeff.shape[1] - 2, T)
    position = coeff[:, 0] + coeff[:, 1] * fraction[:, None] + np.einsum("wkc,kw->wc", coeff[:, 2:], basis)
    radial = position[:, None, :] - centers
    nearest = np.argmin(np.sum(radial ** 2, axis=2), axis=1)
    normal = radial[np.arange(n), nearest]
    angle = np.deg2rad(20)
    facing = np.abs(np.arctan2(normal[:, 1], np.where(nearest == 0, normal[:, 0], -normal[:, 0]))) < angle
    result = binding_signal(facing * weights, weights)
    expected = angle / np.pi
    print(f"Facing wall: share {result.signal:.9g} +/- {result.se:.9g}; area share {expected:.9g}")
    assert abs(result.signal - expected) <= 4 * result.se


def test_binding_resolves_finite_pulses_with_longitudinal_decay():
    from dmipy_replay.acquisition.rf import RFEvent

    pack = contact_pack([100, 8, 24], [0, 0, 0])
    options = dict(times=[0, 0.11, 0.17], kappa=1, tau=0.08, seed=3,
                   T1_free=np.inf, T2_free=0.07, T1_bound=np.inf, T2_bound=0.02,
                   rf=[RFEvent(0.06, 110, "pulse", duration_s=0.1, offset_hz=4)], rf_step_s=0.001)
    decay = pack.replay_binding(**options)
    recovery = pack.replay_binding(**options, longitudinal="recover")
    np.testing.assert_array_equal(decay.total.signal, recovery.total.signal)
    np.testing.assert_array_equal(decay.total.se, recovery.total.se)


def test_route_z_refuses_ambiguous_water_diffusivities():
    pack = cylinder_pack()
    pools = pack.meta["substrate"]["pools"]
    for i, pool in enumerate(pools, start=1):
        pool.update(D=i * pack.diffusivity, water_fraction=1)
    options = dict(times=[0, pack.T_window], kappa=1e-4, tau=1e-4, seed=2,
                   T1_free=1, T2_free=1, T1_bound=1, T2_bound=1)
    with pytest.raises(ValueError, match=r"^binding_diffusivity_ambiguous"):
        pack.replay_binding(**options, route="contact")


def test_multiband_binding_events_do_not_depend_on_walker_blocks():
    from dmipy_replay.replay import binding_contact

    pack = cylinder_pack().walkers(0, 13)
    end = pack.T_window * pack.n_windows
    bridges = binding_contact.contact_bridges(pack._windows(), pack.n_walkers, end)
    opts = dict(kappa=4e-3, tau=0.00015, D=pack.diffusivity, seed=18, acquisition_end=end)
    actual = binding_contact.binding_events(bridges, pack.n_walkers, **opts, walker_block_size=1)
    expected = binding_contact.binding_events(bridges, pack.n_walkers, **opts, walker_block_size=13)
    assert actual.n_events > 0
    assert same_events(actual, expected, end)


def test_binding_finite_pulse_cuts_at_each_walkers_own_exchange_event():
    from dmipy_replay.acquisition.rf import RFEvent
    from dmipy_replay.replay.binding import read_binding_bloch
    from dmipy_replay.replay.events import EventList

    duration, step, t2_bound = 0.01, 0.005, 0.004
    binds = np.array([0.0031, 0.0069])
    events = EventList([0, 1, 2], binds, [1, 1])
    pulse = RFEvent(duration / 2, 180, "pulse", duration_s=duration)
    got, _ = read_binding_bloch(events, np.array([0, duration]), [pulse], duration,
                               T1_free=np.inf, T2_free=np.inf, T1_bound=np.inf, T2_bound=t2_bound, initial_mz=1,
                               longitudinal="recover", rf_step_s=step, walker_block_size=2)
    w = np.pi / duration
    for i, bind in enumerate(binds):
        free, bound = np.array([[0, -w], [w, 0]]), np.array([[-1 / t2_bound, -w], [w, 0]])
        y, z = expm(bound * (duration - bind)) @ expm(free * bind) @ [0, 1]
        np.testing.assert_allclose(got[i, -1], [0, y, z], atol=1e-13, rtol=0)


def test_binding_rf_offset_uses_both_pools_and_chooses_step_from_train_error():
    from hashlib import sha256
    from pathlib import Path

    from dmipy_analytic.constants import GAMMA
    from dmipy_replay.acquisition.rf import B1Pulse, RFEvent

    path = Path(__file__).parent / "data" / "cylinder.rpk"
    assert sha256(path.read_bytes()).hexdigest() == "c7370ac806261324db3601d6e4622eb87b78a7761f5581ae50446a344f4508a4"
    pack = ReplayPack.load(path, allow_uncertified=True).walkers(0, 64)
    pack = pack.at_length_scale(2.5675 / 2).at_diffusivity(2e-9)
    duration, period, n_pulses = 0.002, 0.01, 5
    x = 3 * (2 * (np.arange(1000) + 0.5) / 1000 - 1)
    shape = np.sinc(x) * (0.54 + 0.46 * np.cos(np.pi * x / 3))
    envelope = B1Pulse(np.deg2rad(400) * shape / (shape.mean() * duration * GAMMA), duration / shape.size)
    rf = [RFEvent(i * period + duration / 2, envelope=envelope, offset_hz=3000) for i in range(n_pulses)]
    times = np.r_[0, np.column_stack((np.arange(n_pulses) * period + duration, np.arange(1, n_pulses + 1) * period)).ravel()]
    options = dict(rf=rf, times=times, seed=13, kappa=0, tau=np.inf, K=3e-6, start="equilibrium", window=0.01,
                   T1_free=0.1, T2_free=0.03, T1_bound=0.05, T2_bound=0.0001, longitudinal="recover")
    coarse = pack.replay_binding(**options, rf_step_s=25e-6)
    fine = pack.replay_binding(**options, rf_step_s=1.5625e-6)
    chosen = pack.replay_binding(**options)
    assert coarse.rf_step_s == 25e-6
    assert 0 < chosen.rf_step_s < coarse.rf_step_s
    assert chosen.rf_mz_error_estimate <= 1e-4 < coarse.rf_mz_error_estimate
    delta = coarse.total.signal[:, 2] - fine.total.signal[:, 2]
    j = np.argmax(np.abs(delta))
    assert np.abs(delta[j]) > 1e-4
    estimate = coarse.rf_mz_offset[j]
    assert 0.5 <= estimate / delta[j] <= 2
    assert np.max(np.abs(chosen.total.signal[:, 2] - fine.total.signal[:, 2])) <= 1e-4
    free_offset = (coarse.free.signal[j, 2] - fine.free.signal[j, 2]) / (1 - coarse.bound_share[j])
    bound_offset = (coarse.bound.signal[j, 2] - fine.bound.signal[j, 2]) / coarse.bound_share[j]
    actual_se = abs(bound_offset - free_offset) * coarse.bound_share_se[j]
    print(f"RF step {chosen.rf_step_s:.9g} s, train estimate {chosen.rf_mz_error_estimate:.9g}; "
          f"at 25 us offset {estimate:+.9g} +/- {coarse.rf_mz_offset_se[j]:.9g}, "
          f"actual {delta[j]:+.9g} +/- {actual_se:.9g}")


def reference_binding_train(events, times, rf, dt, cuts, *, T1_free, T2_free, T1_bound, T2_bound,
                            initial_mz, longitudinal, rf_step_s):
    Rotation = pytest.importorskip("scipy.spatial.transform").Rotation

    timeline = [(float(t), 1, int(label)) for t, label in zip(events.t, events.label)]
    timeline.extend((float(t), 2, i) for i, t in enumerate(times))
    grid = np.arange(int(np.ceil(times[-1] / dt)) + 1) * dt
    for pulse in rf:
        start, stop = pulse.window
        if pulse.is_hard:
            segments = [(start, pulse.flip_deg)]
        else:
            subdivisions = int(np.ceil(pulse.duration_s / rf_step_s - 1e-9))
            edges = sorted({start, stop, *[t for t in np.r_[grid, cuts, times,
                             np.linspace(start, stop, subdivisions + 1)] if start < t < stop]})
            segments = [((a + b) / 2, pulse.flip_deg * (b - a) / pulse.duration_s)
                        for a, b in zip(edges[:-1], edges[1:])]
        for t, flip in segments:
            phase = np.deg2rad(pulse.axis_deg) + 2 * np.pi * pulse.offset_hz * (t - start)
            direction = np.array([np.cos(phase), np.sin(phase), 0])
            timeline.append((t, 0, np.deg2rad(flip) * direction))
    state = np.array([0., 0., initial_mz])
    pool, previous = 0, 0.0
    vectors = np.empty((1, len(times), 3))
    occupancy = np.empty((1, len(times)), bool)
    for t, action, arg in sorted(timeline, key=lambda event: event[:2]):
        t1, t2 = ((T1_free, T2_free), (T1_bound, T2_bound))[pool]
        equilibrium = np.array([0., 0., float(longitudinal == "recover")])
        state = equilibrium + np.exp(-(t - previous) / np.array([t2, t2, t1])) * (state - equilibrium)
        if action == 0:
            state = Rotation.from_rotvec(arg).apply(state)
        elif action == 1:
            pool = arg
        else:
            vectors[0, arg] = state
            occupancy[0, arg] = pool
        previous = t
    return vectors, occupancy


def train_by_integration(events, times, rf, options):
    """One walker's magnetisation in the water frame, the Bloch equation integrated in time piece by piece."""
    solve_ivp = pytest.importorskip("scipy.integrate").solve_ivp

    rates = 1 / np.array([[options["T1_free"], options["T2_free"]], [options["T1_bound"], options["T2_bound"]]])
    windows = [(p, *p.window) for p in rf]
    edges = sorted({*times, *events.t, *(t for _, lo, hi in windows for t in (lo, hi))})
    state, pool, out, held = np.array([0, 0, options["initial_mz"]], float), 0, {}, {}
    for left, right in zip(edges, edges[1:] + [None]):
        for t, label in zip(events.t, events.label):
            pool = label if t == left else pool
        for p, lo, hi in windows:
            if p.is_hard and lo == left:
                a, f = np.deg2rad(p.axis_deg), np.deg2rad(p.flip_deg)
                turn = np.array([[0, 0, np.sin(a)], [0, 0, -np.cos(a)], [-np.sin(a), np.cos(a), 0]])
                state = expm(f * turn) @ state
        if left in times:
            out[left], held[left] = state.copy(), bool(pool)
        if right is None:
            break
        on = [(p, lo) for p, lo, hi in windows if not p.is_hard and lo <= left and right <= hi]

        def slope(t, m, on=on, pool=pool):
            bx = by = 0.0
            for p, lo in on:
                phase = np.deg2rad(p.axis_deg) + 2 * np.pi * p.offset_hz * (t - lo)
                bx, by = np.deg2rad(p.flip_deg) / p.duration_s * np.array([np.cos(phase), np.sin(phase)])
            r1, r2 = rates[pool]
            return [by * m[2] - r2 * m[0], -bx * m[2] - r2 * m[1], bx * m[1] - by * m[0] + r1 * (1 - m[2])]

        state = solve_ivp(slope, (left, right), state, method="DOP853", rtol=1e-12, atol=1e-13).y[:, -1]
    return np.array([out[t] for t in times]), np.array([held[t] for t in times])


def test_binding_shared_pulse_maps_keep_free_and_bound_residences_distinct():
    from dmipy_replay.acquisition.rf import RFEvent
    from dmipy_replay.replay.binding import read_binding_bloch
    from dmipy_replay.replay.events import EventList

    times = np.array([0, 0.003, 0.009, 0.017, 0.027])
    rf = [RFEvent(0.005, 110, duration_s=0.008, offset_hz=130),
          RFEvent(0.012, 36, axis_deg=35),
          RFEvent(0.018, 150, duration_s=0.008, offset_hz=-270)]
    events = EventList([0, 0, 1, 4, 6], [0, 0.0037, 0.0192, 0.0195, 0.001, 0.009], [1, 1, 0, 1, 1, 0])
    options = dict(T1_free=0.12, T2_free=0.03, T1_bound=0.07, T2_bound=0.0007,
                   initial_mz=0.35, longitudinal="recover", rf_step_s=0.001)
    actual, membership = read_binding_bloch(events, times, rf, 0.003, **options, walker_block_size=4)
    for i in range(events.n_walkers):
        one = events.take([i])
        expected, expected_membership = train_by_integration(one, times, rf, options)
        np.testing.assert_allclose(actual[i], expected, rtol=0, atol=2e-9)
        np.testing.assert_array_equal(membership[i], expected_membership)


def test_contact_sine_transform_matches_direct_sum_at_all_grid_points():
    from dmipy_replay.replay.binding_contact import _ContactBridge

    rng = np.random.default_rng(42)
    base, slope = np.array([0, 0.2, 0.1]), np.array([1.0, 1.5, 0.8])
    bands = rng.normal(size=(base.size, 594)) * 0.0005
    bridge = _ContactBridge(0, 1, base, slope, bands)
    rows = np.array([2, 0, 1])
    deviation = np.empty((rows.size, bridge.grid.size))
    for first in range(0, bridge.grid.size, 4096):
        sl = slice(first, first + 4096)
        phase = np.sin(np.pi * np.arange(1, bands.shape[1] + 1)[:, None] * bridge.grid[sl])
        deviation[:, sl] = np.einsum("wk,kg->wg", bands[rows], phase)
    sampled = base[rows, None] + slope[rows, None] * bridge.grid + deviation
    ends = (base + slope)[rows, None]
    sampled[:, :1], sampled[:, -1:] = base[rows, None], ends
    expected = (np.maximum.accumulate(sampled, axis=1) + np.minimum.accumulate(sampled[:, ::-1], axis=1)[:, ::-1]) / 2
    np.testing.assert_allclose(whole_curves(bridge, rows), np.minimum(expected, ends), rtol=0, atol=1e-12)


def test_binding_rf_step_scales_the_signed_train_offsets_in_both_pools(monkeypatch):
    from dmipy_replay.acquisition.rf import RFEvent
    from dmipy_replay.replay import binding

    def train(rf, times, dt, step, initial_mz, relaxation, longitudinal):
        return np.array([[0, 0], [1, -3]]) * (step / 0.000025) ** 2 * 1e-4

    monkeypatch.setattr(binding, "_homogeneous_rf", train)
    times = np.array([0, 0.002])
    rf = [RFEvent(0.001, 180, duration_s=0.002)]
    step, offsets, error = binding.binding_rf_accuracy(
        rf, times, 0.001, relaxation=(1, 1, 1, 1), initial_mz=1, longitudinal="recover",
        rf_step_s=None, rf_step_error=2e-4,
    )
    assert step == 12.5e-6
    np.testing.assert_allclose(offsets[1], [2.5e-5, -7.5e-5], rtol=1e-12)
    assert error == pytest.approx(1.5e-4)


@pytest.mark.parametrize("limit,below,above", [(0.38, 0.020, 0.027), (1.0, 0.027, 0.055), (7.2, 0.055, None)])
def test_contact_cohort_error_limits_use_diffusion_time(limit, below, above):
    from dmipy_replay.replay.binding import contact_resolution

    for ratio, expected in ((np.nextafter(limit, 0), below), (limit, below), (np.nextafter(limit, np.inf), above)):
        resolved, error = contact_resolution(np.array([0.0, 30.0]), (), band_s=ratio, diffusion_s=1.0)
        if expected is None:
            assert resolved == (None, None)
            assert np.all(np.isnan(error))
        else:
            assert resolved == (False, True)
            np.testing.assert_array_equal(error, [expected, np.nan])


def test_binding_resolves_single_sealed_cylinder_in_either_surface_form():
    from copy import deepcopy
    from hashlib import sha256
    from pathlib import Path

    path = Path(__file__).parent / "data" / "cylinder.rpk"
    assert sha256(path.read_bytes()).hexdigest() == "c7370ac806261324db3601d6e4622eb87b78a7761f5581ae50446a344f4508a4"
    source = ReplayPack.load(path, allow_uncertified=True).walkers(0, 3)
    times = np.array([0, 0.001, 0.002])
    expected = (False, False, True)
    packed = source.arrays["blt_b0u6"]
    assert packed.shape[1] != 64
    opts = binding_settings(times=times, kappa=0)
    assert source.replay_binding(**opts).resolved == expected

    spec = deepcopy(source.meta["substrate"])
    wall = spec["walls"][0]
    surface = wall["surface"]
    radius, center = surface.pop("radius"), surface.pop("center")
    surface["instances"] = {"radii": [radius], "centers": [center]}
    wall["outside_pool"] = 0
    pack = ReplayPack(source.arrays, dict(source.meta, substrate=spec))
    assert pack.replay_binding(**opts).resolved == expected

    surface["instances"] = {"radii": [radius, radius], "centers": [center, [1e-5, 0, 0]]}
    with pytest.raises(ValueError, match="binding_geometry_unproven"):
        pack.replay_binding(**(opts | {"start": "bound", "window": 0.005}))


def test_binding_effective_walkers_use_absolute_weighted_values_and_flag_sparse_samples():
    from dmipy_replay.replay.binding import BINDING_EFFECTIVE_WALKERS_LIMIT, binding_signal

    n = BINDING_EFFECTIVE_WALKERS_LIMIT
    values = np.zeros((n, 3, 3))
    values[:2, 0, 2] = [3, -1]
    values[:, 1, 2] = 1
    signal = binding_signal(values, np.ones(n))
    np.testing.assert_array_equal(signal.effective_walkers[:, 2], [1.6, n, 0])
    assert signal.low_effective_samples == (0, 2)

    pack = contact_pack([100, *([0] * (n - 1))], [0] * n)
    result = pack.replay_binding(times=[0], start="equilibrium", window=0.1, K=0.25, kappa=0, tau=np.inf, seed=2,
                                 T1_free=1, T2_free=1, T1_bound=1, T2_bound=1)
    assert result.effective_walkers_limit == n
    assert result.free.effective_walkers[0, 2] == n
    assert result.bound.effective_walkers[0, 2] == 1
    assert result.bound.low_effective_samples == (0,)
    assert result.free.low_effective_samples == ()


def test_binding_tissue_checks_every_declared_field():
    from dataclasses import fields

    from dmipy_replay.spec.tissue import Tissue

    pack = cylinder_pack().walkers(0, 3)
    options = dict(times=[0, pack.T_window], kappa=0, tau=0, seed=2,
                   T1_free=1, T2_free=1, T1_bound=1, T2_bound=1)
    baseline = pack.replay_binding(**options)
    equal = pack.replay_binding(**options, tissue=Tissue(kappa_target=0))
    np.testing.assert_array_equal(baseline.total.signal, equal.total.signal)
    np.testing.assert_array_equal(baseline.total.se, equal.total.se)
    for field in fields(Tissue):
        error = "binding_with_changed_permeability" if field.name == "kappa_target" else "binding_tissue_unsupported"
        with pytest.raises(ValueError, match=rf"^{error}: .*{field.name}"):
            pack.replay_binding(**options, tissue=Tissue(**{field.name: 2}))


@pytest.mark.parametrize("override,name", [
    ({"window": 0.1}, "binding_start_unsupported: window"),
    ({"K": 0.1}, "binding_start_unsupported: K"),
    ({"longitudinal": "decay", "recover_longitudinal": True}, "binding_longitudinal_conflict: longitudinal"),
    ({"rf_step_s": 0.001}, "binding_rf_step_unused: rf_step_s"),
    ({"initial_mz": np.nan}, "binding_initial_mz_invalid: initial_mz"),
    ({"start": "bound", "window": 0.1, "K": 0.1}, "binding_dwell_invalid: .*tau"),
])
def test_binding_refuses_settings_that_cannot_be_applied(override, name):
    pack = contact_pack([1.0, 1.0], [0.0, 0.0])
    options = dict(times=[0, 0.1], kappa=0, tau=0, seed=2, T1_free=1, T2_free=1, T1_bound=1, T2_bound=1)
    with pytest.raises(ValueError, match=f"^{name}"):
        pack.replay_binding(**(options | override))


def test_binding_explicit_rf_step_must_meet_an_explicit_error_budget():
    from dmipy_analytic.constants import GAMMA
    from dmipy_replay.acquisition.rf import B1Pulse, RFEvent

    pack = contact_pack(20, 0)
    options = dict(times=[0, 0.1], kappa=0, tau=0, seed=2, T1_free=1, T2_free=0.03, T1_bound=1, T2_bound=0.02,
                   rf=[RFEvent(0.05, envelope=B1Pulse(np.radians(165) / 0.055 / GAMMA * np.linspace(0.1, 1, 100), 0.001), offset_hz=4)],
                   rf_step_s=0.01, longitudinal="recover")
    result = pack.replay_binding(**options)
    with pytest.raises(ValueError, match="^binding_rf_error_above_budget: .*rf_step_error"):
        pack.replay_binding(**options, rf_step_error=result.rf_mz_error_estimate / 2)
    same = pack.replay_binding(**options, rf_step_error=result.rf_mz_error_estimate)
    np.testing.assert_array_equal(result.total.signal, same.total.signal)


def test_binding_long_weak_pulse_far_off_resonance_is_one_exact_cell():
    from dmipy_replay.acquisition.rf import RFEvent
    from dmipy_replay.replay.binding import _binding_pulse_segments, read_binding_bloch
    from dmipy_replay.replay.events import EventList

    times = np.array([0, 0.004])
    pulse = RFEvent(0.002, 360 * 700 * 0.004, axis_deg=20, duration_s=0.004, offset_hz=9100)
    options = dict(T1_free=1.0, T2_free=0.05, T1_bound=1.0, T2_bound=1e-4, initial_mz=1, longitudinal="recover", rf_step_s=25e-6)
    events = EventList([0, 0, 2], [0.0011, 0.0027], [1, 0])
    actual, _ = read_binding_bloch(events, times, [pulse], 1e-3, **options, walker_block_size=2)
    for i in range(2):
        expected, _ = train_by_integration(events.take([i]), times, [pulse], options)
        np.testing.assert_allclose(actual[i], expected, rtol=0, atol=1e-8)
    rates = 1 / np.array([[1.0, 0.05], [1.0, 1e-4]])
    (_, (edges, *_)), = _binding_pulse_segments(pulse, times, 1e-3, 25e-6, rates, True)
    assert edges.size == 2


def test_binding_overlapping_rf_preserves_rotation_order_and_exchange_cuts():
    from dmipy_replay.acquisition.rf import RFEvent
    from dmipy_replay.replay.binding import read_binding_bloch
    from dmipy_replay.replay.events import EventList

    times = np.array([0, 0.003, 0.008, 0.014, 0.027])
    rf = [RFEvent(0.005, 110, duration_s=0.008, offset_hz=130),
          RFEvent(0.007, 150, axis_deg=80, duration_s=0.008, offset_hz=-270),
          RFEvent(0.008, 36, axis_deg=35)]
    events = EventList([0, 0, 1, 4], [0, 0.0037, 0.0062, 0.0065], [1, 1, 0, 1])
    options = dict(T1_free=0.12, T2_free=0.03, T1_bound=0.07, T2_bound=0.0007,
                   initial_mz=0.35, longitudinal="recover", rf_step_s=0.001)
    actual, membership = read_binding_bloch(events, times, rf, 0.003, **options, walker_block_size=3)
    split, split_membership = read_binding_bloch(events, times, rf, 0.003, **options, walker_block_size=1)
    np.testing.assert_array_equal(actual, split)
    np.testing.assert_array_equal(membership, split_membership)
    for i in range(events.n_walkers):
        one = events.take([i])
        cuts = one.t[(one.t > 0.001) & (one.t < 0.011)]
        expected, expected_membership = reference_binding_train(one, times, rf, 0.003, cuts, **options)
        np.testing.assert_allclose(actual[i], expected[0], rtol=0, atol=2e-13)
        np.testing.assert_array_equal(membership[i], expected_membership[0])


def binding_settings(**overrides):
    options = dict(times=[0, 0.1], kappa=1, tau=0.1, seed=3, T1_free=np.inf, T2_free=np.inf,
                   T1_bound=np.inf, T2_bound=np.inf)
    options.update(overrides)
    return options


def coverage_pack(geometry):
    from dataclasses import replace

    pack = contact_pack([10.0, 20.0], [0.0, 0.0])
    kind = "sphere" if "sphere" in geometry else ("plane" if geometry == "planes" else "cylinder")
    spec = reflecting_spec(kind, 1.0)
    if geometry == "annulus":
        outer = spec.walls[0]
        inner = Wall("inner", replace(outer.surface, radius=0.5), 0, 1)
        spec = replace(spec, walls=[inner, outer])
    elif geometry.startswith("packed") or geometry == "two radii":
        wall = spec.walls[0]
        radii = [1.0, 1.5 if geometry == "two radii" else 1.0]
        surface = replace(wall.surface, radius=None, center=None,
                          instances={"radii": radii, "centers": [[-2, 0, 0], [2, 0, 0]]})
        domain = Domain([-4] * 3, [4] * 3, ["periodic"] * 3)
        pools = [PoolSpec(0, "extra", None), spec.pools[1]]
        seeded = [0] if geometry.endswith("out") else [1]
        spec = replace(spec, walls=[replace(wall, surface=surface, outside_pool=0)],
                       domain=domain, pools=pools, seeding=Seeding(seeded))
    pack.meta["substrate"] = spec.to_dict()
    return pack


@pytest.mark.parametrize("geometry,cap,starts", [
    ("planes", 1, ("free", "bound", "equilibrium")), ("planes", 5, ("free",)),
    ("cylinder", 1, ("free", "bound", "equilibrium")), ("cylinder", 5, ("free",)),
    ("sphere", 1, ("free",)), ("sphere", 5, ("free",)),
    ("annulus", 1, ("free",)), ("annulus", 5, ("free",)),
    ("packed cylinders in", 1, ("free",)), ("packed cylinders in", 5, ("free",)),
    ("packed cylinders out", 1, ("free",)), ("packed cylinders out", 5, ("free",)),
    ("packed spheres in", 1, ("free",)), ("packed spheres out", 1, ("free",)),
    ("two radii", 1, ("free",)),
])
def test_binding_serves_measured_bound_share_rows(geometry, cap, starts):
    pack = coverage_pack(geometry)
    kappa = cap * {"annulus": 2, "two radii": 1 / 1.5}.get(geometry, 1)           # over the inner radius of the ring, the largest of two
    for start in starts:
        options = binding_settings(kappa=kappa, start=start)
        if start != "free":
            options["window"] = 0.4
        result = pack.replay_binding(**options)
        assert result.coverage_measurement
        np.testing.assert_array_equal(result.total.signal[:, 2], 1)
        np.testing.assert_array_equal(result.bound_share, result.bound.signal[:, 2])


@pytest.mark.parametrize("geometry, kappa", [("planes", 5.0), ("cylinder", 1.0), ("annulus", 2.0), ("packed cylinders in", 1.0),
                                             ("packed cylinders out", 4e-4), ("two radii", 4.17e-4 / 1.5)])
@pytest.mark.parametrize("start", ["free", "bound", "equilibrium"])
def test_binding_serves_uneven_pulse_trains_for_all_starts(geometry, kappa, start):
    from dmipy_replay.acquisition.rf import RFEvent

    pack = coverage_pack(geometry)
    rf = [RFEvent(0.018, 90, duration_s=0.014, offset_hz=33),
          RFEvent(0.075, 115, duration_s=0.019, offset_hz=-64)]
    options = binding_settings(rf=rf, start=start, longitudinal="recover", rf_step_s=0.001, kappa=kappa)
    if start != "free":
        options["window"] = 0.4
    result = pack.replay_binding(**options)
    assert result.coverage_measurement
    assert abs(result.total.signal[-1, 2] - 1) > 0.05
    assert result.rf_mz_error_estimate == 0                              # a constant amplitude is played exactly


@pytest.mark.parametrize("geometry,options,detail,nearest", [
    ("sphere", {"start": "bound"}, "bound start", "one sealed sphere, free start"),
    ("annulus", {"start": "equilibrium"}, "equilibrium start", "concentric reflecting cylinders, free start"),
    ("packed cylinders in", {"start": "bound"}, "bound start", "interior water, free start"),
    ("packed cylinders out", {"pulse": True}, "pulse-train", "exterior water, free start"),
    ("packed spheres in", {"kappa": 1.01}, "kappa R/D", "interior water, free start"),
    ("packed spheres out", {"pulse": True}, "pulse-train", "exterior water, free start"),
    ("two radii", {"kappa": 1.01 / 1.5}, "kappa R/D", "different radii, free start"),
    ("cylinder", {"kappa": 5.01}, "kappa R/D", "one sealed cylinder, free start"),
    ("planes", {"pulse": True, "kappa": 5.01}, "kappa R/D", "reflecting planes, free start"),
    ("annulus", {"pulse": True, "kappa": 2.02}, "kappa R/D", "concentric reflecting cylinders, free start"),
    ("packed cylinders in", {"pulse": True, "kappa": 1.01}, "kappa R/D", "interior water, free start"),
    ("two radii", {"pulse": True, "kappa": 4.18e-4 / 1.5}, "kappa R/D", "different radii, free start"),
])
def test_binding_refuses_cases_beside_the_measured_rows(geometry, options, detail, nearest):
    from dmipy_replay.acquisition.rf import RFEvent

    overrides = dict(options)
    if overrides.pop("pulse", False):
        overrides["rf"] = [RFEvent(0.05, 90)]
    with pytest.raises(ValueError, match=f"^binding_geometry_unproven: .*{detail}.*nearest served case: .*{nearest}"):
        coverage_pack(geometry).replay_binding(**binding_settings(**overrides))


@pytest.mark.parametrize("override,name", [
    ({"kappa": {"wall": 1}}, "binding_strength_table_unsupported"),
    ({"tau": np.inf}, "binding_endless_dwell"),
    ({"delta_omega_b": 31.7}, "binding_bound_offset_unsupported"),
    ({"route": "candidates"}, "binding_record_unsupported"),
    ({"route": "unknown"}, "binding_geometry_unproven: route"),
    ({"start": "first contact"}, "binding_geometry_unproven: start"),
])
def test_binding_refuses_unsupported_physics_by_name(override, name):
    with pytest.raises(ValueError, match=f"^{name}"):
        coverage_pack("cylinder").replay_binding(**binding_settings(**override))


def test_binding_refuses_a_mesh_by_nearest_served_cell():
    pack = coverage_pack("sphere")
    pack.meta["substrate"]["walls"][0]["surface"]["kind"] = "mesh"
    with pytest.raises(ValueError, match=r"^binding_geometry_unproven: mesh.*nearest served case: one sealed sphere"):
        pack.replay_binding(**binding_settings())


def tissue_pack():
    """Axons in sheaths and bare axons in one cell, three waters that do not mix, walkers of the three in random order."""
    rng = np.random.default_rng(8)
    n = 90
    pool = rng.permutation(np.repeat([0, 1, 2], 30))
    pack = contact_pack(rng.uniform(3, 9, n), rng.normal(0, 2, n))             # bent enough that it matters where water is let go
    centers = [[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]]

    def wall(name, at, radius, inside, outside):
        return Wall(name, Surface("cylinder", axis=[0, 0, 1], instances={"centers": at, "radii": [radius] * len(at)}), inside, outside)

    walls = [wall("axolemma", centers, 0.7, 1, 2), wall("sheath", centers, 1.0, 2, 0), wall("membrane", [[0.0, 2.5, 0.0]], 0.7, 1, 0)]
    spec = SubstrateSpec("test/tissue", Domain([-4] * 3, [4] * 3, ["periodic", "periodic", "open"]),
                         [PoolSpec(0, "extra", 1.0), PoolSpec(1, "intra", 1.0), PoolSpec(2, "myelin", 1.0)],
                         walls, Seeding([0, 1, 2]), Validity(0.7, ["gradient"]))
    pack.meta["substrate"] = spec.to_dict()
    pack.arrays["comp_static"] = pool.astype(np.int8)
    pack.arrays["spin_weights"] = np.where(pool == 2, 0.5, 1.0)
    return pack, pool


@pytest.mark.parametrize("water, geometry", [(0, "sealed cylinders of different radii"), (1, "packed sealed cylinders, interior water"),
                                             (2, "water between concentric reflecting cylinders")])
def test_one_water_of_a_tissue_is_read_like_a_pack_of_its_own(water, geometry, monkeypatch):
    from dmipy_replay.replay import binding

    pack, pool = tissue_pack()
    assert binding._binding_geometry(pack.substrate, water) == (geometry, 0.7, 1.0 if water == 0 else 0.7)
    options = binding_settings(times=[0, 0.1, 0.4], kappa=0.3, tau=0.1)
    got = pack.replay_binding(**options, compartment=water)
    # a pack of this water only, its walkers at the same places: the others never touch, never bind, and are taken out of the mean
    kept = pool == water
    arrays = {k: v * kept.reshape((-1,) + (1,) * (v.ndim - 1)) if k.startswith("blt") else v for k, v in pack.arrays.items()}
    arrays["comp_static"], arrays["spin_weights"] = np.full(kept.size, water, np.int8), np.ones(kept.size)
    monkeypatch.setattr(binding, "_binding_geometry", lambda spec, w=None: (geometry, 0.7, 0.7))
    alone = ReplayPack(arrays, pack.meta).replay_binding(**options, compartment=water)
    np.testing.assert_allclose(got.bound_share * kept.sum(), alone.bound_share * kept.size, rtol=0, atol=1e-10)
    assert got.bound_share[-1] > 0
    if water:                                                                    # bound water is weighed by its contact, so the others count for nothing
        from dmipy_replay.acquisition.rf import RFEvent

        options |= dict(start="bound", window=0.5, times=[0, 0.1, 0.2, 0.3, 0.4], kappa=0.9, longitudinal="recover", rf=[RFEvent(0.05, 70, duration_s=0.02, offset_hz=9)])
        got, alone = pack.replay_binding(**options, compartment=water), ReplayPack(arrays, pack.meta).replay_binding(**options, compartment=water)
        np.testing.assert_allclose(got.bound_share, alone.bound_share, rtol=0, atol=1e-12)
        np.testing.assert_allclose(got.bound.signal, alone.bound.signal, rtol=0, atol=1e-12)
        assert 0 < got.bound_share[-1] < 1


@pytest.mark.parametrize("start", ["free", "bound", "equilibrium"])
def test_two_waters_of_equal_contact_read_with_one_seed_share_no_draw(start):
    from dmipy_replay.acquisition.rf import RFEvent

    pack, pool = tissue_pack()
    for name in [k for k in pack.arrays if k.startswith("blt")]:                 # every water the same contact, molecule for molecule
        for water in (1, 2):
            pack.arrays[name][pool == water] = pack.arrays[name][pool == 0]
    options = binding_settings(times=np.linspace(0, 0.4, 21), tau=0.1, start=start, longitudinal="recover", kappa=0.9,
                               rf=[RFEvent(0.05, 70, duration_s=0.02, offset_hz=9)]) | ({} if start == "free" else dict(window=0.5))
    axons, sheaths = (pack.replay_binding(**options, compartment=water).bound_share for water in (1, 2))
    assert not np.array_equal(axons, sheaths)
    pauses = [pack._binding_events(kappa=0.3, tau=0.1, seed=5, acquisition_end=0.4, rows=np.flatnonzero(pool == water), compartment=water)
              for water in (0, 1, 2)]
    for a, b in ((0, 1), (0, 2), (1, 2)):
        assert pauses[a].t.size and not np.intersect1d(pauses[a].t[pauses[a].t > 0], pauses[b].t[pauses[b].t > 0]).size


def test_strength_is_judged_by_the_largest_radius_and_time_by_the_smallest():
    from dmipy_replay.replay.binding import _PULSES, binding_coverage

    pack, _ = tissue_pack()                                                      # radii 0.7 and 1 outside
    _, time = binding_coverage(pack.substrate, 1.0, 4.17e-4, "free", _PULSES, 0)
    assert time == pytest.approx(0.7 ** 2)
    with pytest.raises(ValueError, match="kappa R/D"):
        binding_coverage(pack.substrate, 1.0, 4.2e-4, "free", _PULSES, 0)


def test_water_between_walls_of_two_middles_is_no_sheath():
    from dmipy_replay.replay import binding

    pack, _ = tissue_pack()
    walls = pack.meta["substrate"]["walls"]
    walls[0]["surface"]["instances"]["centers"][0][0] += 0.1
    moved = ReplayPack(pack.arrays, pack.meta)
    with pytest.raises(ValueError, match="^binding_geometry_unproven"):
        binding._binding_geometry(moved.substrate, 2)


def test_one_water_keeps_its_own_diffusivity_and_its_own_surface():
    """Twice the diffusivity of a pool is half its binding strength over D: the same draws as at half the reactivity."""
    pack, _ = tissue_pack()
    from dmipy_replay.acquisition.rf import RFEvent

    options = binding_settings(times=[0, 0.1, 0.4], start="equilibrium", window=0.5, rf=[RFEvent(0.05, 70, duration_s=0.02, offset_hz=9)],
                               longitudinal="recover")
    plain = pack.replay_binding(**options | dict(kappa=0.2), compartment=2)
    pack.meta["substrate"]["pools"][2]["D"] = 2.0
    pack.meta["walk_params"]["surface_to_volume_m_inv"] = 123.0            # of all the pack's water, so of no use to one of them
    faster = ReplayPack(pack.arrays, pack.meta)
    got = faster.replay_binding(**options | dict(kappa=0.4), compartment=2)
    np.testing.assert_allclose(got.total.signal, plain.total.signal, rtol=0, atol=1e-12)
    np.testing.assert_allclose(got.bound_share, plain.bound_share, rtol=0, atol=1e-12)
    assert got.window_normalization == "ensemble" and got.window_local_time == pytest.approx(plain.window_local_time)
    with pytest.raises(ValueError, match="^binding_diffusivity_ambiguous"):
        faster._binding_diffusivity()


def test_a_tissue_is_refused_without_a_water_and_a_water_nobody_started_in():
    pack, _ = tissue_pack()
    with pytest.raises(ValueError, match="^binding_geometry_unproven"):
        pack.replay_binding(**binding_settings())
    with pytest.raises(ValueError, match="^binding_compartment_empty"):
        pack.replay_binding(**binding_settings(), compartment=5)
    leaky = pack.meta["substrate"]["walls"][0]["permeability"]
    leaky["in_to_out"] = leaky["out_to_in"] = 1e-3
    fresh = ReplayPack(pack.arrays, pack.meta)
    with pytest.raises(ValueError, match="^binding_geometry_unproven: permeable walls"):
        fresh.replay_binding(**binding_settings(kappa=0.3), compartment=2)
    fresh.replay_binding(**binding_settings(kappa=0.3), compartment=0)                # the leak is not at this water's walls
    del pack.arrays["comp_static"]
    with pytest.raises(ValueError, match="^binding_compartment_unstated"):
        pack.replay_binding(**binding_settings(), compartment=1)


def test_binding_reports_the_measured_band_offset_separately_from_rf():
    from dmipy_replay.replay.binding import contact_band_offset

    fine = contact_band_offset(0.113)
    assert (fine.mz_offset, fine.se) == (-0.0034, 0.0006)
    assert "0.3 R^2/D" in fine.measurement
    assert "1.5 R^2/D" in fine.measurement
    assert "falls with the square of T/K" in fine.measurement
    coarse = contact_band_offset(np.nextafter(0.113, np.inf))
    assert (coarse.mz_offset, coarse.se) == (None, None)
    assert coarse.measurement == "not measured at this band"
    pack = cylinder_pack().walkers(0, 3)
    read = pack.replay_binding(**binding_settings(kappa=0, times=[0, 0.01]))
    assert read.contact_band_offset.band_s_over_diffusion_s == pytest.approx(0.3125)
    assert read.contact_band_offset == contact_band_offset(read.contact_band_offset.band_s_over_diffusion_s)


def test_a_window_before_recorded_binding_cannot_bind_the_walk_again():
    pack = contact_pack([10.0, 20.0], [0.0, 0.0])
    pack.meta["walk_params"].update(T_max=2.0, windows={"n": 2, "T": 1.0})
    pack.arrays.update({f"s1/{key}": values for key, values in list(pack.arrays.items())})
    pack.arrays["s1/bound_events_t"] = np.array([0.3])
    first = pack.window(0)
    assert "bound_events_t" not in first.arrays
    with pytest.raises(ValueError, match=r"^binding_already_walked"):
        first.replay_binding(**binding_settings())


def test_binding_refuses_a_truncated_pulse_start_and_decay_after_preparation():
    from dmipy_replay.acquisition.rf import RFEvent

    pack = coverage_pack("cylinder")
    outside = RFEvent(0.005, 60, duration_s=0.02, offset_hz=47)
    with pytest.raises(ValueError, match=r"^rf_pulse_starts_before_sequence: .*0.01 s"):
        pack.replay_binding(**binding_settings(rf=[outside]))
    prepare = RFEvent(0.02, 180, "inversion")
    with pytest.raises(ValueError, match=r"^bloch_longitudinal_recovery: .*inversion"):
        pack.replay_binding(**binding_settings(rf=[prepare], kappa=0, T1_free=0.1))
    recovered = pack.replay_binding(**binding_settings(rf=[prepare], kappa=0, T1_free=0.1, longitudinal="recover"))
    np.testing.assert_allclose(recovered.total.signal[-1, 2], 1 - 2 * np.exp(-0.08 / 0.1), atol=1e-14)


def test_binding_refuses_a_nonuniformly_weighted_walk():
    pack = coverage_pack("cylinder")
    pack.arrays["spin_weights"] = np.array([0.75, 0.25])
    with pytest.raises(ValueError, match=r"^binding_geometry_unproven: varying spin weights"):
        pack.replay_binding(**binding_settings())


def test_binding_refuses_a_walk_without_contact_bands():
    pack = coverage_pack("cylinder")
    del pack.arrays["blt_bridge_dst"]
    with pytest.raises(ValueError, match=r"^binding_contact_absent"):
        pack.replay_binding(**binding_settings(kappa=0))


def test_binding_window_can_use_the_full_walk_despite_subtraction_roundoff():
    pack = coverage_pack("cylinder")
    end, window = 0.01873, 0.03
    horizon = end + window
    assert horizon - end < window
    pack.meta["walk_params"].update(T_max=horizon, windows={"n": 1, "T": horizon})
    result = pack.replay_binding(**binding_settings(times=[0, end], start="bound", window=window))
    assert result.window == pytest.approx(window)
    with pytest.raises(ValueError, match=r"^binding_window_invalid"):
        pack.replay_binding(**binding_settings(times=[0, end], start="bound", window=window + 1e-8))
    with pytest.raises(ValueError, match=r"^binding_window_invalid"):
        pack.replay_binding(**binding_settings(times=[0, horizon], start="bound", window=1e-30))
