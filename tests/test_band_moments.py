"""D(t) and K(t) at stated times from the stored position bands (``dmipy_replay.replay.band_moments``)."""

from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
import dmipy_replay.replay.band_moments as bm
from band_walks import (LONG_TIME_KURTOSIS, fake_pack, msd_cylinder, msd_slab, msd_sphere, spec_of, walk_bands)
from dmipy_replay.replay.compression import bridge_basis

DATA = Path(__file__).parent / "data"


def opened(name):
    return dr.read_rpk(DATA / name, allow_uncertified=True)


def z_of(value, exact, se):
    return (value - exact) / se


# ---------------------------------------------------------------- the stored packs against the closed forms

@pytest.mark.parametrize("t", [1e-3, 3e-3, 1e-2, 3e-2])
def test_stored_sphere_msd_matches_the_closed_form(t):
    m = opened("sphere.rpk").displacement_moments("0", str(t), direction=[1, 0, 0], kurtosis=False)
    exact = msd_sphere(5e-6, 2e-9, np.array([t]))[0]
    assert m["source"] == "bands"
    assert abs(z_of(m["msd"], exact, m["msd_se"])) < 3
    assert m["D"] == pytest.approx(m["msd"] / (2 * t))


@pytest.mark.parametrize("t", [1e-3, 3e-3, 1e-2, 3e-2])
def test_stored_cylinder_across_msd_matches_the_closed_form(t):
    m = opened("cylinder.rpk").displacement_moments("0", str(t), direction=[1, 0, 0], kurtosis=False)
    exact = msd_cylinder(2e-6, 2e-9, np.array([t]))[0]
    assert abs(z_of(m["msd"], exact, m["msd_se"])) < 3
    assert m["msd_stored"] < m["msd"]                    # the term raises the stored position's msd


def test_stored_cylinder_along_the_axis_is_free_diffusion_and_adds_no_term():
    pack = opened("cylinder.rpk")
    m = pack.displacement_moments("0", "1/50", direction=[0, 0, 1])
    assert abs(z_of(m["msd"], 2 * 2e-9 * 0.02, m["msd_se"])) < 3
    assert abs(m["K"]) < 3 * m["K_se"]
    p = m["per_direction"][0]
    assert p["a_wall"] == 0.0 and abs(p["a_fit"]) < 3 * p["a_fit_se"] + 0.05
    assert m["added_share"] < 0.005


def test_the_wall_and_the_fit_agree_on_the_stored_sphere_and_the_gap_is_reported():
    m = opened("sphere.rpk").displacement_moments("0", "1/100", direction=[1, 1, 1])
    p = m["per_direction"][0]
    assert p["a_source"] == "wall" and p["wall_kind"] == "sphere"
    assert p["a"] == p["a_wall"] == pytest.approx(np.sqrt(2e-9 * 0.04 / (2 * np.pi)) / 5e-6)     # S / (3 V) = 1 / R
    assert p["a_gap"] == pytest.approx(abs(p["a_fit"] - p["a_wall"]) / p["a_wall"])
    assert p["a_gap"] < 0.15


def test_three_axes_are_averaged_and_each_is_read_with_its_own_wall():
    m = opened("cylinder.rpk").displacement_moments("0", "1/100", kurtosis=False)
    walls = [p["a_wall"] for p in m["per_direction"]]
    assert walls[0] == walls[1] > 0 and walls[2] == 0.0
    assert m["added_msd"] == pytest.approx(np.mean([p["added_msd"] for p in m["per_direction"]]))
    assert m["added_share"] == pytest.approx(m["added_msd"] / m["msd"])


def test_a_difference_is_formed_per_walker_and_has_its_own_error():
    pack = opened("cylinder.rpk")
    m = pack.displacement_moments("1/100", "1/50", direction=[0, 0, 1])
    assert abs(z_of(m["msd"], 2 * 2e-9 * 0.01, m["msd_se"])) < 3
    a = pack.displacement_moments("0", "1/100", direction=[0, 0, 1])
    b = pack.displacement_moments("0", "1/50", direction=[0, 0, 1])
    independent = np.hypot(a["msd_se"], b["msd_se"])
    assert m["msd_se"] < independent             # the same walkers enter both times
    assert m["dt_s"] == pytest.approx(0.01)


# ---------------------------------------------------------------- the term itself

def test_the_term_vanishes_at_the_window_ends():
    T, D = 0.04, 2e-9
    assert bm.missing_variance(1.5, 64, T, D, 0.0, T) < 1e-12 * bm.missing_variance(1.5, 64, T, D, 0.0, T / 2)
    mid = bm.missing_variance(1.5, 64, T, D, 0.0, T / 2)
    assert mid > 0
    # free water, no stored bands: the bridge's variance 2 D t (1 - t / T)
    assert bm.missing_variance(0.0, 0, T, D, 0.0, T / 4) == pytest.approx(2 * D * (T / 4) * (1 - 0.25), rel=1e-5)


def test_a_pack_exact_at_both_ends_adds_nothing():
    m = opened("cylinder.rpk").displacement_moments("0", "1/25", direction=[1, 0, 0])
    assert m["added_share"] < 1e-12 and m["source"] == "bands"


def test_rounding_is_taken_out_of_the_level(monkeypatch):
    K, T, D, n = 64, 0.04, 2e-9, 20000
    rng = np.random.default_rng(5)
    k = np.arange(1, K + 1)
    a_true = 0.6
    sd = np.sqrt((1 - a_true / np.sqrt(k)) * 2 * D * T ** 2 / (np.pi * k) ** 2)
    step = 1.2 * sd                                              # the rounding, s^2 / 12, is 12 % of each band's variance
    bands = rng.normal(size=(n, K)) * sd
    stored = bands + rng.uniform(-0.5, 0.5, size=(n, K)) * step  # stochastic rounding: independent, variance s^2 / 12
    C = np.zeros((n, K + 2, 3))
    C[:, 2:, 0] = stored
    arrays = {"pos_x_ends": C[:, :2, 0], "pos_y_ends": C[:, :2, 1], "pos_z_ends": C[:, :2, 2],
              "pos_band_scale": np.broadcast_to(step[None, None, :], (1, 3, K)).copy(),
              "comp_static": np.ones(n, np.int8)}
    pack = fake_pack(C, T, D)
    pack.arrays = arrays
    monkeypatch.setattr(bm._compression, "read_position_coeffs", lambda a, dtype=None: C)
    monkeypatch.setattr(bm._compression, "position_shape", lambda a: (n, K + 2, 3))
    m = bm.band_moments(pack, "0", "1/100", direction=[1, 0, 0], max_a_over_sqrt_k=2.0, kurtosis=False)
    p = m["per_direction"][0]
    assert abs(p["a_fit"] - a_true) < 3 * p["a_fit_se"] + 0.02


def test_the_level_is_fitted_on_the_last_half_of_the_bands_only():
    K, T, D = 64, 0.04, 2e-9
    k = np.arange(1, K + 1)
    level = np.where(k < K / 2, 0.5, 1.0 - 1.2 / np.sqrt(k))     # the law has not set in on the lower half
    a, a_se, L = bm.level_fit(level * 2 * D * T ** 2 / (np.pi * k) ** 2, np.zeros(K), K, T, D)
    assert a == pytest.approx(1.2, abs=1e-12)
    assert a_se == pytest.approx(0.0, abs=1e-9)


def test_the_rounding_variance_of_the_stored_numbers():
    K, n = 16, 4
    step = np.linspace(1e-9, 2e-9, K)
    arrays = {"pos_x_ends": np.zeros((n, 2)), "pos_band_scale": np.stack([step, 2 * step, 3 * step])[None]}
    got = bm._rounding_variance(arrays, n, np.array([0.6, 0.0, 0.8]), "bands")
    want = (0.36 * step ** 2 + 0.64 * (3 * step) ** 2) / 12
    assert got.shape == (n, K) and got[0] == pytest.approx(want, rel=1e-12, abs=0)
    assert not bm._rounding_variance(arrays, n, np.array([1.0, 0, 0]), "float").any()


# ---------------------------------------------------------------- refusals by name

def test_a_two_micron_cylinder_with_256_bands_over_100_ms_is_refused():
    K, T, D, n = 256, 0.1, 2e-9, 4000
    k = np.arange(1, K + 1)
    a = 0.54 * np.sqrt(K)
    sd = np.sqrt(np.where(k < K / 2, 1.0, 1 - a / np.sqrt(k)) * 2 * D * T ** 2 / (np.pi * k) ** 2)
    rng = np.random.default_rng(2)
    C = np.zeros((n, K + 2, 3))
    C[:, 2:, 0] = rng.normal(size=(n, K)) * sd
    C[:, 1, 0] = rng.normal(size=n) * np.sqrt(2 * D * T)
    C[:, 2:, 1] = C[:, 2:, 0]
    pack = fake_pack(C, T, D, spec_of("cylinder", 2e-6))
    with pytest.raises(ValueError, match=r"band_moments_wall_near: a / sqrt\(K\) = 0\.[0-9]+ .*limit 0\.3"):
        bm.band_moments(pack, "0", "1/100", direction=[1, 0, 0])
    # the fit alone refuses it too, where the spec says nothing of the wall
    bare = fake_pack(C, T, D)
    with pytest.raises(ValueError, match="band_moments_wall_near"):
        bm.band_moments(bare, "0", "1/100", direction=[1, 0, 0])


def test_the_limit_is_a_stated_argument():
    pack = opened("cylinder.rpk")
    with pytest.raises(ValueError, match=r"band_moments_wall_near.*limit 0\.1"):
        pack.displacement_moments("0", "1/100", direction=[1, 0, 0], max_a_over_sqrt_k=0.1)
    assert pack.displacement_moments("0", "1/100", direction=[1, 0, 0], max_a_over_sqrt_k=0.3, kurtosis=False)


def test_kurtosis_is_refused_where_the_term_is_large_and_can_be_left_out():
    pack = opened("cylinder.rpk")
    with pytest.raises(ValueError, match=r"band_moments_kurtosis_term: the added term is [0-9.]+% of <dx\^2>"):
        pack.displacement_moments("0", "1/1000", direction=[1, 0, 0])
    m = pack.displacement_moments("0", "1/1000", direction=[1, 0, 0], kurtosis=False)
    assert m["K"] is None and m["K_se"] is None and m["K_model_error"] is None and m["msd"] > 0


def test_times_pools_windows_and_few_bands_are_refused_by_name():
    pack = opened("cylinder.rpk")
    with pytest.raises(ValueError, match="band_moments_time"):
        pack.displacement_moments("0", "1/10")
    with pytest.raises(ValueError, match="position_integrals_moments: the two instants must differ"):
        pack.displacement_moments("1/100", "1/100")
    walks = fake_pack(np.zeros((8, 20, 3)), 0.04, 2e-9, labels=np.array([0, 1] * 4, np.int8))
    with pytest.raises(ValueError, match=r"band_moments_compartment: the walkers read hold the pools \[0, 1\]"):
        bm.band_moments(walks, "0", "1/100")
    few = fake_pack(np.zeros((8, 6, 3)), 0.04, 2e-9)
    with pytest.raises(ValueError, match="band_moments_bands"):
        bm.band_moments(few, "0", "1/100")
    two = fake_pack(np.zeros((8, 20, 3)), 0.04, 2e-9)
    two.n_windows = 2
    with pytest.raises(ValueError, match="band_moments_windows"):
        bm.band_moments(two, "0", "1/100")
    with pytest.raises(ValueError, match="band_moments_compartment: the requested compartment has no walkers"):
        opened("sphere.rpk").displacement_moments("0", "1/100", compartment=0)


def test_a_pool_is_named_by_its_name_or_its_id():
    pack = opened("sphere.rpk")
    assert pack.displacement_moments("0", "1/100", compartment="intra") == pack.displacement_moments("0", "1/100", compartment=1)
    with pytest.raises(ValueError, match="band_moments_compartment: .*unknown compartment 'axon'.*'intra' \\(1\\)"):
        pack.displacement_moments("0", "1/100", compartment="axon")


def test_a_plane_and_an_outside_pool_state_no_wall_and_are_read_by_the_fit():
    spec = spec_of("sphere", 5e-6)
    assert bm.wall_a(spec, 0, [1, 0, 0], 2e-9, 0.04)[0] is None            # the pool outside a wall
    d = spec.to_dict()
    d["walls"][0]["surface"] = {"kind": "plane", "point": [0, 0, 0], "normal": [1, 0, 0]}
    plane = type(spec).from_dict(d)
    a, _, why = bm.wall_a(plane, 1, [1, 0, 0], 2e-9, 0.04)
    assert a is None and "side" in why


# ---------------------------------------------------------------- the column keeps its exactness

def test_exact_positions_are_used_as_they_are_and_add_no_term():
    pack = opened("ideal_pulses/column-and-bands.rpk")
    m = pack.displacement_moments("1/200", "1/100")
    assert m["source"] == "column" and "added_msd" not in m
    mid = pack.displacement_moments("1/500", "1/100", kurtosis=False)        # 1/500 s is not a stored instant
    assert mid["source"] == "bands" and mid["added_msd"] > 0


def test_a_column_pack_without_bands_still_refuses_an_instant_it_does_not_store():
    with pytest.raises(ValueError, match="position_integrals_instant_missing"):
        opened("ideal_pulses/free.rpk").displacement_moments("1/25", "7/100")


# ---------------------------------------------------------------- the cases the ticket left untested, measured on small walks

WALK = dict(D=2.0, T=2.0)           # um and ms: R^2 / D = 0.5 ms for the pores below


@pytest.fixture(scope="module")
def walks():
    out = {}
    for kind, size, seed in (("sphere", 1.0, 31), ("cylinder", 1.0, 32), ("slab", 2.0, 33)):
        out[kind] = (size, walk_bands(kind, size, WALK["D"], WALK["T"], 1600, 48, steps=4000, seed=seed)[0])
    return out


CLOSED = {"sphere": msd_sphere, "cylinder": msd_cylinder, "slab": msd_slab}


@pytest.mark.parametrize("kind", ["sphere", "cylinder"])
def test_sphere_factor_three_and_cylinder_factor_two_give_the_closed_msd(walks, kind):
    size, C = walks[kind]
    pack = fake_pack(C, WALK["T"], WALK["D"], spec_of(kind, size))
    times = np.array([0.1, 0.2, 0.5, 1.0, 1.5])
    exact = CLOSED[kind](size, WALK["D"], times)
    for t, e in zip(times, exact):
        m = bm.band_moments(pack, "0", str(t), direction=[1, 0, 0], max_a_over_sqrt_k=1.0, kurtosis=False)
        p = m["per_direction"][0]
        assert p["a_source"] == "wall" and p["a_wall"] == pytest.approx(np.sqrt(WALK["D"] * WALK["T"] / (2 * np.pi)) / size)
        assert abs(z_of(m["msd"], e, m["msd_se"])) < 3, (kind, t)
        assert m["msd_stored"] < m["msd"]


def test_planes_factor_one_gives_the_closed_msd_of_a_slab(walks):
    d, C = walks["slab"]
    K, T, D = C.shape[1] - 2, WALK["T"], WALK["D"]
    a_wall = (2.0 / d) * np.sqrt(D * T / (2 * np.pi))                  # S / (n V) = 2 / d, n = 1
    times = np.array([0.1, 0.2, 0.5, 1.0, 1.5])
    S, tau = bridge_basis(times, K, T)
    dx = C[:, 1, 0][:, None] * tau[None, :] + C[:, 2:, 0] @ S
    for i, (t, e) in enumerate(zip(times, msd_slab(d, D, times))):
        v = bm.missing_variance(a_wall, K, T, D, 0.0, t)
        q = dx[:, i] ** 2 + v
        assert abs(z_of(q.mean(), e, q.std(ddof=1) / np.sqrt(len(q)))) < 3, t
    # and the bands alone say so: the fitted level is the wall's within its scatter
    a, a_se, _ = bm.level_fit((C[:, 2:, 0] ** 2).mean(0), np.zeros(K), K, T, D)
    assert abs(a - a_wall) < 3 * a_se + 0.05 * a_wall


@pytest.mark.parametrize("kind", ["sphere", "cylinder", "slab"])
def test_kurtosis_with_the_term_matches_the_long_time_limit(walks, kind):
    size, C = walks[kind]
    T, D = WALK["T"], WALK["D"]
    pack = fake_pack(C, T, D, spec_of(kind, size) if kind != "slab" else None)
    served = 0
    for t in (1.2, 1.5, 1.9):
        try:
            m = bm.band_moments(pack, "0", str(t), direction=[1, 0, 0], max_a_over_sqrt_k=1.0)
        except ValueError as exc:
            assert "band_moments_kurtosis_term" in str(exc)           # refused by name, never served with a remark
            continue
        served += 1
        assert m["added_share"] <= bm.KURTOSIS_SHARE_LIMIT
        assert abs(m["K"] - LONG_TIME_KURTOSIS[kind]) < 3 * m["K_se"] + m["K_model_error"], (kind, t)
    assert served >= 1


def kurtosis_parts(x):
    """K of the displacements ``x`` ``(n,)`` and each walker's influence on it."""
    q2, q4 = x ** 2, x ** 4
    m2, m4 = q2.mean(), q4.mean()
    return m4 / m2 ** 2 - 3, (q4 - m4) / m2 ** 2 - 2 * m4 * (q2 - m2) / m2 ** 3


@pytest.mark.parametrize("kind, axes", [("sphere", 3), ("cylinder", 2)])
def test_the_true_kurtosis_lies_between_its_values_with_and_without_the_term(kind, axes):
    T, D, n = WALK["T"], WALK["D"], 40_000
    C, middle = walk_bands(kind, 1.0, D, T, n, 48, steps=1000, seed=41, chunk=100, at=500)
    pack = fake_pack(C, T, D, spec_of(kind, 1.0))
    S, tau = bridge_basis([0.0, 1.0], 48, T)
    below, above, read = [], [], []
    for i in range(axes):
        m = bm.band_moments(pack, "0", "1", direction=np.eye(3)[i], max_a_over_sqrt_k=1.0)
        shrink = (1 - m["added_share"]) ** 2
        without, u = kurtosis_parts(C[:, 1, i] * tau[1] + C[:, 2:, i] @ S[:, 1])
        true, w = kurtosis_parts(middle[:, i] - C[:, 0, i])
        assert m["K"] == pytest.approx(without * (1 + shrink) / 2)
        assert m["K_model_error"] == pytest.approx(-without * (1 - shrink) / 2)
        assert abs(m["K"] - LONG_TIME_KURTOSIS[kind]) < 3 * m["K_se"] + m["K_model_error"]
        below.append((without - true, u - w))
        above.append((without * shrink - true, shrink * u - w))
        read.append((m["K"] - true, m["K_model_error"]))

    def z(side):                       # the same walkers on both sides: the error is that of the difference
        return np.mean([gap for gap, _ in side]) / (np.mean([x for _, x in side], axis=0).std() / np.sqrt(n))

    assert z(below) < -2 and z(above) > 2                            # either side alone misses (seeds give 2.5 to 7)
    assert abs(np.mean([gap for gap, _ in read])) < np.mean([e for _, e in read])


def test_the_two_sides_meet_where_nothing_is_missing():
    end = opened("cylinder.rpk").displacement_moments("0", "1/25", direction=[1, 0, 0])
    assert end["source"] == "bands" and end["K_model_error"] < 1e-12
    column = opened("ideal_pulses/free.rpk").displacement_moments("3/100", "7/100")
    assert column["source"] == "column" and column["K_model_error"] == 0.0


# ---------------------------------------------------------------- walkers of unequal weight

def weighted_pack(pack, weights):
    return type(pack)(dict(pack.arrays, spin_weights=np.asarray(weights, np.float32)), pack.meta, source=pack.source)


def uneven(n):
    w = np.linspace(0.2, 4.0, n)
    w[::3] = 0.0
    return w.astype(np.float32).astype(np.float64)


def formed_directly(d, v, w, dt):
    """The weighted moments of the per-walker displacements ``d`` (one direction) plus an independent Gaussian ``v``, by the
    rule of the weighted walker estimate: mean ``sum(w x) / sum(w)``, error ``sqrt(sum(w (x - mean))^2 n / (n - 1)) / sum(w)``."""
    keep = w > 0
    d, w = d[keep], w[keep]
    n, total = len(w), w.sum()
    q2, q4 = d ** 2 + v, d ** 4 + 6 * d ** 2 * v + 3 * v ** 2
    m2, m4 = (w * q2).sum() / total, (w * q4).sum() / total
    se = lambda x: np.sqrt(np.sum((w * x) ** 2) * n / (n - 1)) / total          # noqa: E731
    infl = (q4 - m4) / m2 ** 2 - 2 * m4 * (q2 - m2) / m2 ** 3
    return {"msd": m2, "msd_se": se(q2 - m2), "K": m4 / m2 ** 2 - 3, "K_se": se(infl), "n_walkers": n,
            "D": m2 / (2 * dt)}


def test_column_moments_count_the_pack_s_weights():
    from dmipy_replay.replay import position_integrals as pi
    plain = opened("ideal_pulses/free.rpk")
    w = uneven(plain.n_walkers)
    pack = weighted_pack(plain, w)
    record = pi._record_of(pack)
    entries = pi._entries(record)
    idx, _ = pi._anchor_index(record, entries)
    d = (pi._decode(pack, record, pi._instant_entry(entries, idx, pi._time("7/100", "t")))
         - pi._decode(pack, record, pi._instant_entry(entries, idx, pi._time("3/100", "t"))))[:, 0]
    got = pack.displacement_moments("3/100", "7/100", direction=[1, 0, 0])
    want = formed_directly(d, 0.0, w, 0.04)
    assert got["n_walkers"] == want["n_walkers"] < plain.n_walkers
    for key in ("msd", "msd_se", "D", "K", "K_se"):
        assert got[key] == pytest.approx(want[key], rel=1e-12), key
    assert got["msd"] != pytest.approx(plain.displacement_moments("3/100", "7/100", direction=[1, 0, 0])["msd"], rel=1e-9)


def test_band_moments_count_the_pack_s_weights():
    plain = opened("cylinder.rpk")
    w = uneven(plain.n_walkers)
    pack = weighted_pack(plain, w)
    got = pack.displacement_moments("0", "1/100", direction=[0, 0, 1], kurtosis=False)
    C = bm._compression.read_position_coeffs(plain.arrays, dtype=np.float64)
    K, T = C.shape[1] - 2, plain.T_window
    S, tau = bridge_basis([0.0, 0.01], K, T)
    d = C[:, 1, 2] * (tau[1] - tau[0]) + C[:, 2:, 2] @ (S[:, 1] - S[:, 0])
    want = formed_directly(d, got["added_msd"], w, 0.01)
    assert got["weighted"] and got["n_walkers"] == want["n_walkers"]
    for key in ("msd", "msd_se", "D"):
        assert got[key] == pytest.approx(want[key], rel=1e-12), key
    # a compartment mask counts only the weighted walkers of that water as well
    both = pack.displacement_moments("0", "1/100", direction=[0, 0, 1], compartment=1, kurtosis=False)
    assert both["n_walkers"] == want["n_walkers"]


def test_a_pack_with_equal_weights_gives_what_it_gave_before_bit_for_bit():
    plain = opened("ideal_pulses/free.rpk")
    d = plain.displacement_moments("3/100", "7/100", direction=[1, 0, 0])
    from dmipy_replay.replay import position_integrals as pi
    record = pi._record_of(plain)
    entries = pi._entries(record)
    idx, _ = pi._anchor_index(record, entries)
    x = (pi._decode(plain, record, pi._instant_entry(entries, idx, pi._time("7/100", "t")))
         - pi._decode(plain, record, pi._instant_entry(entries, idx, pi._time("3/100", "t"))))[:, 0]
    n = len(x)
    # the plain means and counts, formed as the read always formed them
    assert d["msd"] == np.mean(x ** 2)
    assert d["msd_se"] == np.std(x ** 2 - np.mean(x ** 2), ddof=1) / np.sqrt(n)
    assert d["n_walkers"] == n
    for scale in (3.0, 0.25):
        same = weighted_pack(plain, np.full(n, scale)).displacement_moments("3/100", "7/100", direction=[1, 0, 0])
        assert same == d
    cyl = opened("cylinder.rpk")
    base = cyl.displacement_moments("0", "1/100", direction=[1, 0, 0], kurtosis=False)
    again = weighted_pack(cyl, np.full(cyl.n_walkers, 2.0)).displacement_moments("0", "1/100", direction=[1, 0, 0],
                                                                                   kurtosis=False)
    assert {k: v for k, v in again.items() if k != "weighted"} == {k: v for k, v in base.items() if k != "weighted"}


def test_weights_that_cannot_count_are_refused_by_name():
    plain = opened("ideal_pulses/free.rpk")
    with pytest.raises(ValueError, match="position_integrals_weights: no walker of the read has a positive weight"):
        weighted_pack(plain, np.zeros(plain.n_walkers)).displacement_moments("3/100", "7/100")
    with pytest.raises(ValueError, match="position_integrals_weights: .* not negative"):
        weighted_pack(plain, -np.ones(plain.n_walkers)).displacement_moments("3/100", "7/100")
