"""Idealised pulses at the start of the walk and at the ends of stored windows of an ordinary pack, with and without a wall that takes signal."""
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay import window_ends

DATA = Path(__file__).parent / "data"
NOTICE = "Idealised pulses, not playable on a scanner"


def pulses(*stated, echo):
    return {"pulse_shape": "ideal", "notice": NOTICE, "echo_s": echo,
            "pulses": [{"time_s": t, "moment_rad_per_m": list(q)} for t, q in stated]}


@pytest.fixture(scope="module", params=["cylinder.rpk", "sphere.rpk", "windows.rpk"])
def pack(request):
    return dr.read_rpk(DATA / request.param, allow_uncertified=True)


def test_the_echo_is_the_mean_over_the_stored_ends(pack):
    """By hand from the stored tensors: each window's start, its displacement and its contact."""
    windows, q = pack._windows(), np.array([7e5, -3e5, 2e5])
    start = np.stack([np.asarray(windows[0][0].arrays[f"pos_{a}_ends" if f"pos_{a}_ends" in pack.arrays else f"pos_{a}"], float)[:, 0] for a in "xyz"], axis=1)
    here, met = start.copy(), np.zeros(pack.n_walkers)
    for seg, t0, T in windows:
        here += np.stack([np.asarray(seg.arrays[f"pos_{a}_ends" if f"pos_{a}_ends" in seg.arrays else f"pos_{a}"], float)[:, 1] for a in "xyz"], axis=1)
        met += np.asarray(seg.arrays["blt_start"], float) - np.asarray(seg.arrays["blt_endpoint"], float) if pack.has_surface else 0.0
        rows = np.exp(1j * (start - here) @ q)
        S = pack.replay(pulses((0.0, q), (t0 + T, -q), echo=t0 + T), complex_signal=True)
        assert abs(S[0] - rows.mean()) < 1e-6 and S.plan["position_source"] == "window_ends"
        assert S.se[0] == pytest.approx(np.sqrt((np.abs(rows - rows.mean()) ** 2).sum() / (len(rows) * (len(rows) - 1))), rel=1e-6)
        if pack.has_surface:
            rho = pack.diffusivity / met.mean()                               # takes two thirds of the signal by this window's end, whatever the limit of the stored bands
            wall = np.exp(-rho / pack.diffusivity * met) * rows
            S = pack.replay(pulses((0.0, q), (t0 + T, -q), echo=t0 + T), tissue=dr.Tissue(rho2=rho), complex_signal=True)
            assert abs(S[0] - wall.mean()) < 1e-6
            block, D, left = pack.meta["walk_params"]["block"], pack.diffusivity, np.exp(-met / met.mean()).mean()
            t = t0 + T
            whole = sum(float(np.mean(np.asarray(one.arrays["blt_start"], float) - np.asarray(one.arrays["blt_endpoint"], float))) for one, _, _ in windows)
            step = (pack.meta["walk_params"]["qv"]["local_time"] / whole / 1.2161) ** 2 / 6 / D
            assert step < block["h"] / 5
            by_hand = 1e-5 + rho * step * -left * np.log(left) * (1.6 * met.mean() / D / t + 0.75 / np.sqrt(D * t))      # the wall alone, whatever the pulses took
            assert S.plan["contact_error"] == pytest.approx(by_hand, rel=1e-6)
            assert abs(rows.mean() - wall.mean()) > 0.01 * abs(rows.mean())


def test_the_windows_hang_together():
    pack = dr.read_rpk(DATA / "windows.rpk", allow_uncertified=True)
    at, off = window_ends.places(pack)
    assert at.shape == (pack.n_windows + 1, pack.n_walkers, 3) and off < 1e-11
    for i, (seg, _, _) in enumerate(pack._windows()):
        starts = np.stack([np.asarray(seg.arrays[f"pos_{a}_ends" if f"pos_{a}_ends" in seg.arrays else f"pos_{a}"], float)[:, 0] for a in "xyz"], axis=1)
        np.testing.assert_allclose(at[i], starts, rtol=0, atol=1e-10)
    between = pack.replay(pulses((0.1, [5e5, 0, 0]), (0.2, [-5e5, 0, 0]), echo=0.2), complex_signal=True)
    assert abs(between[0] - np.exp(1j * 5e5 * (at[1] - at[2])[:, 0]).mean()) < 1e-9


def test_views_and_poses():
    pack = dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)
    T, q, D = 0.04, 6e5, pack.diffusivity
    want = pack.replay(pulses((0.0, [q, 0, 0]), (T, [-q, 0, 0]), echo=T), tissue=dr.Tissue(rho2=3e-5), complex_signal=True)
    got = pack.at_length_scale(0.5).replay(pulses((0.0, [2 * q, 0, 0]), (T, [-2 * q, 0, 0]), echo=T), tissue=dr.Tissue(rho2=1.5e-5), complex_signal=True)
    np.testing.assert_allclose(got, want, rtol=1e-10)
    got = pack.replay(pulses((0.0, [q, 0, 0]), (2 * T, [-q, 0, 0]), echo=2 * T), tissue=dr.Tissue(rho2=1.5e-5, D=D / 2), complex_signal=True)
    np.testing.assert_allclose(got, want, rtol=1e-10)
    assert got.plan["contact_error"] == pytest.approx(want.plan["contact_error"], rel=1e-6)
    turned = pack.replay(pulses((0.0, [q, 0, 0]), (T, [-q, 0, 0]), echo=T), orientation=(1, 0, 0), complex_signal=True)
    along = pack.replay(pulses((0.0, [0, 0, q]), (T, [0, 0, -q]), echo=T), complex_signal=True)
    np.testing.assert_allclose(np.abs(turned), np.abs(along), rtol=1e-6)


def test_one_water_by_name_by_number_and_by_mask():
    pack = dr.read_rpk(DATA / "isolated_lumen.rpk", allow_uncertified=True)
    T = pack.T_window
    wave = pulses((0.0, [5e6, 0, 0]), (T, [-5e6, 0, 0]), echo=T)
    labels = np.asarray(pack.arrays["comp_static"]).astype(int)
    reads = [pack.replay(wave, compartment=c, complex_signal=True) for c in (1, "intra", labels == 1)]
    np.testing.assert_array_equal(reads[0], reads[1])
    np.testing.assert_array_equal(reads[0], reads[2])
    assert abs(reads[0][0] - pack.replay(wave, complex_signal=True)[0]) > 1e-4


def test_what_is_not_exact_is_refused_by_name():
    pack = dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)
    q = [5e5, 0, 0]
    with pytest.raises(ValueError, match=r"position_integrals_missing: a pulse at 0.01 s; .* the nearest at 0 s"):
        pack.replay(pulses((0.01, q), (0.04, q), echo=0.04))
    with pytest.raises(ValueError, match=r"position_integrals_missing: the echo at 0.03 s; .* the nearest at 0.04 s"):
        pack.replay(pulses((0.0, q), echo=0.03))
    with pytest.raises(ValueError, match="stored stretches"):
        pack.replay({"pulse_shape": "square", "notice": NOTICE, "echo_s": 0.04, "intervals_s": [[0.0, 0.04]], "gradients_t_per_m": [q]})
    with pytest.raises(ValueError, match="position_integrals_notice"):
        pack.replay(dict(pulses((0.0, q), echo=0.04), notice="playable"))
    with pytest.raises(ValueError, match="only the walls' rho2"):
        pack.replay(pulses((0.0, q), echo=0.04), tissue=dr.Tissue(rho1=1e-5))


def test_a_running_sum_of_contact_pays_for_its_step_too():
    """Two stored windows of a running sum: the mean contact of the whole walk, from the sums themselves, gives the step with the header's squared contact."""
    pack = dr.read_rpk(DATA / "contact_sum" / "two_windows.rpk", allow_uncertified=True)
    D, rho = pack.diffusivity, 1e-6
    windows = list(pack._windows())
    end = sum(T for _, _, T in windows)
    lost = window_ends.contact(pack, pack.n_windows, rho)
    met, block = lost.mean() * D / rho, pack.meta["walk_params"]["block"]["h"]
    for steps in (1, 5):
        length = np.sqrt(6 * D * block / steps)
        squared = 1.2161 * length * met
        pack.meta["walk_params"]["qv"] = {"local_time": squared, "positions": [2 * D * end - squared / 2, 2 * D * end, 2 * D * end]}
        S = pack.replay(pulses((0.0, [0, 0, 0]), (end, [0, 0, 0]), echo=end), tissue=dr.Tissue(rho2=rho), complex_signal=True)
        left = np.exp(-lost).mean()
        by_hand = 1e-5 + rho * block / steps * -left * np.log(left) * (1.6 * met / D / end + 0.75 / np.sqrt(D * end))
        assert S.plan["contact_error"] == pytest.approx(by_hand, rel=1e-6)
        assert "contact_step" not in S.plan
    pack.meta["walk_params"]["qv"] = {}
    S = pack.replay(pulses((0.0, [0, 0, 0]), (end, [0, 0, 0]), echo=end), tissue=dr.Tissue(rho2=rho), complex_signal=True)
    assert "a whole block" in S.plan["contact_step"]
