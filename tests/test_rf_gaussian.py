"""B1Pulse.gaussian: the requested flip, the Gaussian-to-Gaussian small-tip profile, truncation."""
import numpy as np
import pytest

from dmipy_analytic.constants import GAMMA
from dmipy_replay.acquisition.rf import B1Pulse, bloch_simulate

DT = 2e-6


@pytest.mark.parametrize("flip", [5.0, 30.0, 90.0, 180.0])
def test_on_resonance_tip_equals_flip(flip):
    p = B1Pulse.gaussian(2e-3, DT, flip_deg=flip, time_bandwidth=4.0)
    mxy, mz = bloch_simulate(p)
    # a real envelope on resonance rotates about one axis: the Bloch step is exact
    assert np.degrees(np.arctan2(np.abs(mxy[0]), mz[0])) == pytest.approx(flip, abs=1e-6)
    assert p.flip_deg == flip


@pytest.mark.parametrize("tbw", [1.0, 2.0, 8.0])
def test_truncated_area_matches_flip(tbw):
    # TBW 1 truncates hard (ends at ~0.6 of peak); the area is solved after truncation
    p = B1Pulse.gaussian(2e-3, DT, flip_deg=37.0, time_bandwidth=tbw)
    assert p.nominal_flip_deg == pytest.approx(37.0, rel=1e-12)


def test_small_tip_profile_is_gaussian_ft():
    sigma, flip = 100e-6, 1.0
    p = B1Pulse.gaussian(12 * sigma, DT, flip_deg=flip, sigma=sigma)   # +-6 sigma: truncation ~1e-8
    f = np.linspace(-3.0, 3.0, 61) / (2 * np.pi * sigma)               # out to 3 sigma_f
    mxy, _ = bloch_simulate(p, df_hz=f)
    expect = np.deg2rad(flip) * np.exp(-2 * np.pi**2 * sigma**2 * f**2)
    # stated tolerance: 2e-3 of the on-resonance peak (small-tip second order ~ theta^2/2 ~ 1.5e-4)
    assert np.max(np.abs(np.abs(mxy) - expect)) < 2e-3 * np.deg2rad(flip)
    # independent midpoint transform of the played samples, about the pulse centre
    tc = p.times + 0.5 * DT - 0.5 * p.duration
    ft = np.array([abs(GAMMA * np.sum(p.b1 * np.exp(-2j * np.pi * fk * tc)) * DT) for fk in f])
    assert np.max(np.abs(ft - expect)) < 1e-4 * np.deg2rad(flip)


def test_time_bandwidth_sets_sigma():
    d, tbw = 2e-3, 4.0
    p = B1Pulse.gaussian(d, DT, flip_deg=1.0, time_bandwidth=tbw)
    sigma = d * np.sqrt(2 * np.log(2)) / (np.pi * tbw)
    q = B1Pulse.gaussian(d, DT, flip_deg=1.0, sigma=sigma)
    assert np.allclose(p.b1, q.b1, rtol=1e-13, atol=0)
    # spectrum FWHM x duration = TBW, from the played samples
    tc = p.times + 0.5 * DT - d / 2
    f = np.linspace(0, 3 / d * tbw, 4001)
    spec = np.abs(np.exp(-2j * np.pi * np.outer(f, tc)) @ p.b1)
    fwhm = 2 * f[np.argmin(np.abs(spec / spec[0] - 0.5))]
    assert fwhm * d == pytest.approx(tbw, rel=5e-3)


def test_built_on_from_samples(monkeypatch):
    calls = []
    orig = B1Pulse.from_samples.__func__
    monkeypatch.setattr(B1Pulse, "from_samples",
                        classmethod(lambda c, *a, **k: calls.append(1) or orig(c, *a, **k)))
    B1Pulse.gaussian(1e-3, DT, flip_deg=10.0, sigma=1e-4)
    assert calls == [1]


@pytest.mark.parametrize("kw", [{}, {"sigma": 1e-4, "time_bandwidth": 2.0}, {"sigma": -1e-4},
                                {"time_bandwidth": 0.0}])
def test_refusals(kw):
    with pytest.raises(ValueError):
        B1Pulse.gaussian(1e-3, DT, flip_deg=10.0, **kw)


def test_phase_and_symmetry():
    p = B1Pulse.gaussian(1e-3, DT, flip_deg=20.0, sigma=1e-4, phase_deg=90.0)
    assert np.allclose(p.b1.real, 0, atol=1e-18) and np.all(p.b1.imag > 0)
    assert np.allclose(p.b1, p.b1[::-1])


@pytest.mark.parametrize("duration", [1e-3, 1e-3 - DT])    # even (500) and odd (499) raster
def test_narrow_sigma_stays_finite_and_exact(duration):
    p = B1Pulse.gaussian(duration, DT, flip_deg=20.0, sigma=20e-9)
    assert np.all(np.isfinite(p.b1))
    assert p.nominal_flip_deg == pytest.approx(20.0, rel=1e-12)
    mxy, mz = bloch_simulate(p)
    assert np.degrees(np.arctan2(np.abs(mxy[0]), mz[0])) == pytest.approx(20.0, abs=1e-6)


def test_sub_dwell_sigma_has_exactly_symmetric_central_pair():
    p = B1Pulse.gaussian(1e-3, DT, flip_deg=20.0, sigma=1e-12)
    np.testing.assert_array_equal(p.b1, p.b1[::-1])
    assert p.b1[249].real > 0


@pytest.mark.parametrize("sigma", [1e-161, 1e-320])
@pytest.mark.parametrize("n, central", [(499, [249]), (500, [249, 250])])
def test_extreme_sigma_concentrates_flip_in_nearest_samples(sigma, n, central):
    p = B1Pulse.gaussian(n * DT, DT, flip_deg=20.0, sigma=sigma)
    np.testing.assert_array_equal(np.flatnonzero(p.b1), central)
    np.testing.assert_array_equal(p.b1, p.b1[::-1])
    assert p.nominal_flip_deg == pytest.approx(20.0, rel=1e-12)


@pytest.mark.parametrize("duration, dt, name", [
    (0.0, DT, "duration"), (-1e-3, DT, "duration"), (float("nan"), DT, "duration"),
    (float("inf"), DT, "duration"), (1e-3, 0.0, "dt"), (1e-3, -DT, "dt"),
    (-1e-3, -DT, "duration"), (1e-3, float("nan"), "dt"), (1e-3, float("inf"), "dt")])
def test_raster_must_be_positive_and_finite(duration, dt, name):
    with pytest.raises(ValueError, match=name):
        B1Pulse.gaussian(duration, dt, flip_deg=20.0, sigma=1e-4)


def test_sample_count_and_played_duration_follow_rounding():
    # 500.4 dwell intervals requested: 500 played, not 501 and not 500.4
    p = B1Pulse.gaussian(1.0008e-3, DT, flip_deg=20.0, sigma=1e-4)
    assert p.n == 500
    assert p.duration == pytest.approx(500 * DT, rel=1e-12)
    q = B1Pulse.gaussian(0.9993e-3, DT, flip_deg=20.0, sigma=1e-4)   # 499.65 rounds up
    assert q.n == 500 and q.duration == pytest.approx(500 * DT, rel=1e-12)
