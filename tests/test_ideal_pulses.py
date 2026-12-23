"""Idealised pulses read from stored instants and stretches: closed forms, views, refusals.

The packs are small files written by ``data/ideal_pulses/make_fixture.py`` in the form of
`docs/ideal-pulses.md` (one column, instants and stretches, one anchor — the zero row — and
whole numbers of a stated step); every file opened here is checked against its sha256.
Free water answers ``exp(-b D)`` with ``K = 0``; the sphere answers its exact long-time
limits (MSD per axis ``2 R^2 / 5``, ``K = -3/7``, pair signal ``|F(q)|^2`` with the sphere
form factor). One test per view reads the closed form through the view.
"""
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from dmipy_analytic.constants import GAMMA

from dmipy_replay import ReplayPack

DATA = Path(__file__).parent / "data" / "ideal_pulses"
NOTICE = "idealised pulses, not playable on a scanner"
D0, D1 = 2.3e-9, 1.0e-9          # the free pack's two waters (labels 0 and 1)
R = 5e-6                          # the sphere pack's radius


def opened(name):
    checksums = {file: sha for sha, file in (line.split() for line in (DATA / "SHA256SUMS").read_text().splitlines())}
    path = DATA / f"{name}.rpk"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == checksums[path.name]
    return ReplayPack.load(path)


def maker():
    spec = importlib.util.spec_from_file_location("ideal_pulses_maker", DATA / "make_fixture.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pair(t1, t2, q, echo=0.1, notice=NOTICE):
    return {"pulse_shape": "ideal", "sequence_notice": notice, "echo_s": echo,
            "pulses": [{"time_s": t1, "moment_rad_per_m": list(q)},
                       {"time_s": t2, "moment_rad_per_m": [-v for v in q]}]}


def _trapz(y, x):
    """Trapezoid integration on any numpy lane (``np.trapezoid`` is numpy 2 only)."""
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def form_factor(q):
    qR = q * R
    return 3 * (np.sin(qR) - qR * np.cos(qR)) / qR ** 3


def free_phase_variance(pulses, lobes, anchor, D):
    """Var of the phase of a mixed read on free water, by quadrature of the exact kernel.

    ``pulses`` is ``[(t, q_x)]``, ``lobes`` ``[(a, b, G_x)]``; per axis x the phase is
    ``sum_i q_i (x(t_i) - x(anchor)) + GAMMA sum_k G_k int_a^b (x - x(anchor)) dt`` (the
    pulses are balanced, so the anchor reference drops out of their sum). Free water's
    kernel is ``Cov(x(s) - x(a), x(u) - x(a)) = 2D (min(s,u) - min(s,a) - min(u,a) + a)``.
    """
    terms = [("pulse", t, q) for t, q in pulses] + [("lobe", a, b, g) for a, b, g in lobes]

    def cov(term1, term2):
        if term1[0] == "pulse" and term2[0] == "pulse":
            _, t1, q1 = term1
            _, t2, q2 = term2
            return q1 * q2 * 2 * D * (min(t1, t2) - min(t1, anchor) - min(t2, anchor) + anchor)
        if term1[0] == "lobe" and term2[0] == "lobe":
            _, a1, b1, g1 = term1
            _, a2, b2, g2 = term2
            s = np.linspace(a1, b1, 401)
            u = np.linspace(a2, b2, 401)
            k = 2 * D * (np.minimum(s[:, None], u[None, :]) - np.minimum(s[:, None], anchor)
                         - np.minimum(u[None, :], anchor) + anchor)
            inner = np.array([_trapz(row, u) for row in k])
            return g1 * g2 * GAMMA ** 2 * _trapz(inner, s)
        if term1[0] == "lobe":
            term1, term2 = term2, term1
        _, t, q = term1
        _, a, b, g = term2
        s = np.linspace(a, b, 801)
        k = 2 * D * (np.minimum(t, s) - min(t, anchor) - np.minimum(s, anchor) + anchor)
        return q * g * GAMMA * _trapz(k, s)

    return sum(cov(t1, t2) for t1 in terms for t2 in terms)


# ---------------------------------------------------------------- signal, closed forms

def test_free_signal_matches_exp_minus_bD():
    pack = opened("free")
    for t1, t2 in (("0.01", "0.03"), ("0.03", "0.08"), ("0.02", "0.05")):
        dt = abs(float(t2) - float(t1))
        for q in (3e4, 5e4, 8e4):
            wave = pair(t1, t2, [q, 0.0, 0.0])
            b = q ** 2 * dt
            for compartment, D in ((0, D0), (1, D1)):
                got = pack.replay(wave, complex_signal=True, compartment=compartment)[0].real
                se = np.sqrt(max(0.0, 1 - np.exp(-2 * b * D)) / 256)
                assert got == pytest.approx(np.exp(-b * D), abs=4 * se)
            got = pack.replay(wave, complex_signal=True)[0].real
            exact = 0.5 * (np.exp(-b * D0) + np.exp(-b * D1))
            assert got == pytest.approx(exact, abs=4 * np.sqrt(max(0.0, 1 - exact ** 2) / 512))
            assert pack.replay(wave).plan["position_source"] == "position_integrals"


def test_sphere_signal_matches_form_factor():
    pack = opened("sphere")
    for q in (5e4, 1e5, 1.5e5):
        got = pack.replay(pair("0.05", "0.09", [q, 0.0, 0.0]), complex_signal=True)[0].real
        exact = form_factor(q) ** 2
        se = np.sqrt(max(0.0, 1 - exact ** 2) / 512)
        assert got == pytest.approx(exact, abs=4 * se)


def test_lobe_read_matches_quadrature_closed_form():
    pack = opened("free")
    anchor = 0.02
    lobes = [(0.03, 0.05, 0.03), (0.05, 0.08, -0.02)]   # balanced: 0.03*0.02 = 0.02*0.03
    wave = {"pulse_shape": "square", "sequence_notice": NOTICE, "echo_s": 0.1,
            "intervals_s": [[a, b] for a, b, _ in lobes],
            "gradients_t_per_m": [[g, 0.0, 0.0] for _, _, g in lobes]}
    var = free_phase_variance([], lobes, anchor, D0)
    got = pack.replay(wave, complex_signal=True, compartment=0)[0].real
    se = np.sqrt(max(0.0, 1 - np.exp(-var)) / 256)
    assert got == pytest.approx(np.exp(-var / 2), abs=4 * se + 2e-3)


def test_mixed_pulse_and_lobe_read():
    pack = opened("free")
    anchor = 0.02
    pulses = [(0.01, 4e4), (0.08, -4e4)]
    lobes = [(0.03, 0.05, 0.03), (0.05, 0.08, -0.02)]
    wave = {"pulse_shape": "ideal", "sequence_notice": NOTICE, "echo_s": 0.1,
            "pulses": [{"time_s": repr(t), "moment_rad_per_m": [q, 0.0, 0.0]} for t, q in pulses],
            "intervals_s": [[a, b] for a, b, _ in lobes],
            "gradients_t_per_m": [[g, 0.0, 0.0] for _, _, g in lobes]}
    only_pulses = {k: v for k, v in wave.items() if k not in ("intervals_s", "gradients_t_per_m")}
    only_lobes = {k: v for k, v in wave.items() if k != "pulses"}
    only_lobes["pulse_shape"] = "square"
    w_mixed, _, e_mixed = pack.walker_signals(wave, compartment=0)
    _, _, e_pulses = pack.walker_signals(only_pulses, compartment=0)
    _, _, e_lobes = pack.walker_signals(only_lobes, compartment=0)
    np.testing.assert_allclose(e_mixed[:, 0], e_pulses[:, 0] * e_lobes[:, 0], atol=1e-12)
    var = free_phase_variance(pulses, lobes, anchor, D0)
    got = pack.replay(wave, complex_signal=True, compartment=0)[0].real
    se = np.sqrt(max(0.0, 1 - np.exp(-var)) / 256)
    assert got == pytest.approx(np.exp(-var / 2), abs=4 * se + 2e-3)


# ---------------------------------------------------------------- moments

def test_free_moments_match_closed_form():
    pack = opened("free")
    for t1, t2 in (("0.01", "0.03"), ("0.03", "0.08")):
        dt = abs(float(t2) - float(t1))
        for compartment, D in ((0, D0), (1, D1), (None, None)):
            m = pack.displacement_moments(t1, t2, compartment=compartment)
            if D is None:
                exact_msd = 0.5 * (2 * D0 * dt + 2 * D1 * dt)
            else:
                exact_msd = 2 * D * dt
            assert m["msd"] == pytest.approx(exact_msd, abs=4 * m["msd_se"])
            assert m["D"] == pytest.approx(m["msd"] / (2 * dt))
            assert abs(m["K"]) <= 4 * m["K_se"]          # free water: K = 0
            assert m["n_walkers"] == (512 if compartment is None else 256)
    m = pack.displacement_moments("0.03", "0.08", direction=[1.0, 1.0, 1.0], compartment=0)
    assert m["msd"] == pytest.approx(2 * D0 * 0.05, abs=4 * m["msd_se"])
    assert abs(m["K"]) <= 4 * m["K_se"]


def test_moments_from_the_anchor():
    pack = opened("free")
    for t, dt in (("0.05", 0.03), ("0.01", 0.01), ("0.08", 0.06)):
        m = pack.displacement_moments("0.02", t, compartment=0)
        assert m["msd"] == pytest.approx(2 * D0 * dt, abs=4 * m["msd_se"])
    sphere = opened("sphere")
    m = sphere.displacement_moments("0.06", "0.09")
    assert m["msd"] == pytest.approx(2 * R ** 2 / 5, abs=4 * m["msd_se"])


def test_sphere_moments_match_long_time_limits():
    pack = opened("sphere")
    for t1, t2 in (("0.05", "0.09"), ("0.05", "0.07"), ("0.07", "0.09")):
        m = pack.displacement_moments(t1, t2)
        assert m["msd"] == pytest.approx(2 * R ** 2 / 5, abs=4 * m["msd_se"])
        assert m["K"] == pytest.approx(-3 / 7, abs=4 * m["K_se"])
        assert m["D"] == pytest.approx(m["msd"] / (2 * abs(float(t2) - float(t1))))


def test_kurtosis_se_by_repetition():
    """K's standard error, formed by the delta method, against the spread over repeated packs.

    The pair (0.03, 0.05) shares the anchor at 0.02, so the two times' displacements are
    strongly correlated: an error formed as if the walkers at the two times were independent
    inflates the standard error by ~1.6x and falls outside the band below. The delta method
    itself runs ~10 % conservative at n = 256 (verified against 2000 pure-Gaussian
    repetitions), which the band allows for.
    """
    module = maker()
    ks, ses = [], []
    for seed in range(20240, 20240 + 48):
        meta, arrays = module.build_free(seed=seed)
        pack = ReplayPack(arrays, meta)
        m = pack.displacement_moments("0.03", "0.05", compartment=0)
        ks.append(m["K"])
        ses.append(m["K_se"])
    ks, ses = np.array(ks), np.array(ses)
    ratio = ks.std(ddof=1) / ses.mean()
    assert 0.8 <= ratio <= 1.4
    assert abs(ks.mean()) <= 4 * ses.mean() / np.sqrt(len(ks))       # free water: K = 0


def test_msd_se_by_repetition():
    """The MSD standard error against the spread over repeated packs (same correlated pair)."""
    module = maker()
    ms, ses = [], []
    for seed in range(20300, 20300 + 48):
        meta, arrays = module.build_free(seed=seed)
        pack = ReplayPack(arrays, meta)
        m = pack.displacement_moments("0.03", "0.05", compartment=0)
        ms.append(m["msd"])
        ses.append(m["msd_se"])
    ms, ses = np.array(ms), np.array(ses)
    ratio = ms.std(ddof=1) / ses.mean()
    assert 0.75 <= ratio <= 1.3
    assert ms.mean() == pytest.approx(2 * D0 * 0.02, abs=4 * ses.mean() / np.sqrt(len(ms)))


# ---------------------------------------------------------------- the views carry the column

def test_at_length_scale_carries_the_column():
    pack = opened("free")
    view = pack.at_length_scale(2.0)
    dt = 0.05
    for q in (2.5e4, 4e4):
        got = view.replay(pair("0.03", "0.08", [q, 0.0, 0.0]), complex_signal=True, compartment=0)[0].real
        exact = np.exp(-q ** 2 * (4 * D0) * dt)      # lengths x2, diffusivity x4
        se = np.sqrt(max(0.0, 1 - exact ** 2) / 256)
        assert got == pytest.approx(exact, abs=4 * se)
    m = view.displacement_moments("0.03", "0.08", compartment=0)
    assert m["msd"] == pytest.approx(4 * 2 * D0 * dt, abs=4 * m["msd_se"])
    assert abs(m["K"]) <= 4 * m["K_se"]               # a ratio: unchanged by the scale
    # the stored rows are byte-identical; the scale is applied at read
    np.testing.assert_array_equal(np.asarray(view.arrays["position_integrals"]),
                                  np.asarray(pack.arrays["position_integrals"]))


def test_at_diffusivity_carries_the_column():
    pack = opened("free")
    view = pack.at_diffusivity(2 * D0)
    record = view.meta["walk_params"]["position_integrals"]
    times = [e.get("time_s") or e.get("from_s") for e in record["entries"]]
    assert times == ["0.005", "0.01", "0.015", "0.015", "0.025", "0.025", "0.04"]
    got = view.replay(pair("0.015", "0.04", [5e4, 0.0, 0.0], echo=0.05),
                      complex_signal=True, compartment=0)[0].real
    exact = np.exp(-(5e4) ** 2 * D0 * 0.05)          # the same dimensionless read
    se = np.sqrt(max(0.0, 1 - exact ** 2) / 256)
    assert got == pytest.approx(exact, abs=4 * se)
    m = view.displacement_moments("0.015", "0.04", compartment=0)
    assert m["D"] == pytest.approx(2 * D0, abs=4 * m["D_se"])   # D(t) of the faster water
    with pytest.raises(ValueError, match=r"position_integrals_instant_missing: 0.03 s.*0.025 s"):
        view.replay(pair("0.03", "0.04", [5e4, 0.0, 0.0], echo=0.05), complex_signal=True)


def test_prefix_carries_the_column():
    pack = opened("free")
    view = pack.prefix(0.05)
    got = view.replay(pair("0.01", "0.03", [5e4, 0.0, 0.0], echo=0.05),
                      complex_signal=True, compartment=0)[0].real
    exact = np.exp(-(5e4) ** 2 * D0 * 0.02)
    assert got == pytest.approx(exact, abs=4 * np.sqrt(max(0.0, 1 - exact ** 2) / 256))
    m = view.displacement_moments("0.02", "0.05", compartment=0)
    assert m["msd"] == pytest.approx(2 * D0 * 0.03, abs=4 * m["msd_se"])
    with pytest.raises(ValueError, match=r"position_integrals_instant_missing: 0.08 s.*0.05 s"):
        view.displacement_moments("0.02", "0.08")
    with pytest.raises(ValueError, match="position_integrals_prefix"):
        pack.prefix(0.2)


def test_walker_prefix_carries_the_column():
    pack = opened("free")
    half = pack.walkers(0, 256)
    assert half.n_walkers == 256
    m_half = half.displacement_moments("0.03", "0.08", compartment=0)
    m_full = pack.displacement_moments("0.03", "0.08", compartment=0)
    # the first 256 walkers are all label 0: the same water read on half the walkers
    assert m_half["n_walkers"] == 256
    assert m_half["msd"] == pytest.approx(m_full["msd"], abs=4 * m_half["msd_se"])
    got = half.replay(pair("0.03", "0.08", [5e4, 0.0, 0.0]), complex_signal=True, compartment=0)[0].real
    exact = np.exp(-(5e4) ** 2 * D0 * 0.05)
    assert got == pytest.approx(exact, abs=4 * np.sqrt(max(0.0, 1 - exact ** 2) / 256))


# ---------------------------------------------------------------- refusals by name

def test_instant_not_stored_names_nearest():
    pack = opened("free")
    with pytest.raises(ValueError, match=r"position_integrals_instant_missing: 0.04 s.*0.03 s"):
        pack.replay(pair("0.04", "0.08", [5e4, 0.0, 0.0]), complex_signal=True)
    with pytest.raises(ValueError, match=r"position_integrals_instant_missing: 0.04 s.*0.03 s"):
        pack.displacement_moments("0.04", "0.08")
    with pytest.raises(ValueError, match="position_integrals_moments: the two instants must differ"):
        pack.displacement_moments("0.03", "0.03")


def test_idealised_sequence_on_bands_pack_refused():
    bands = ReplayPack.load(Path(__file__).parent / "data" / "sphere.rpk")
    with pytest.raises(ValueError, match="position_integrals_missing"):
        bands.replay(pair("0.01", "0.02", [5e4, 0.0, 0.0]), complex_signal=True)
    with pytest.raises(ValueError, match="position_integrals_missing"):
        bands.displacement_moments("0.01", "0.02")
    with pytest.raises(ValueError, match="position_integrals_missing"):
        bands.prefix(0.05)


def test_surface_relaxation_and_field_refused_naming_reserved_columns():
    pack = opened("free")
    with pytest.raises(ValueError, match="local_time_instants"):
        pack.replay(pair("0.03", "0.08", [5e4, 0.0, 0.0]), tissue="something")
    with pytest.raises(ValueError, match="field_instants"):
        pack.replay(pair("0.03", "0.08", [5e4, 0.0, 0.0]), scanner="connectom")
    with pytest.raises(ValueError, match="local_time_instants"):
        pack.walker_signals(pair("0.03", "0.08", [5e4, 0.0, 0.0]), scanner="connectom")


def test_gradient_and_moment_above_limit_refused():
    pack = opened("free")
    with pytest.raises(ValueError, match=r"position_integrals_moment_limit: .*exceeds the certified 1e\+06"):
        pack.replay(pair("0.03", "0.08", [2e6, 0.0, 0.0]), complex_signal=True)
    wave = {"pulse_shape": "square", "sequence_notice": NOTICE, "echo_s": 0.1,
            "intervals_s": [[0.03, 0.05], [0.05, 0.08]],
            "gradients_t_per_m": [[2.0, 0.0, 0.0], [-2.0 * 0.02 / 0.03, 0.0, 0.0]]}
    with pytest.raises(ValueError, match=r"position_integral_gradient_limit: 2 T/m exceeds the certified 1.2 T/m"):
        pack.replay(wave, complex_signal=True)


def test_unbalanced_moments_refused():
    pack = opened("free")
    wave = pair("0.03", "0.08", [5e4, 0.0, 0.0])
    wave["pulses"][1]["moment_rad_per_m"] = [-4e4, 0.0, 0.0]
    with pytest.raises(ValueError, match="position_integrals_balance: the pulse moments must sum to zero"):
        pack.replay(wave, complex_signal=True)


def test_whole_numbers_of_the_stated_step_enforced():
    module = maker()
    meta, arrays = module.build_free(seed=20231)
    arrays = {k: np.array(v) for k, v in arrays.items()}
    arrays["position_integrals"] = arrays["position_integrals"] * 1.001   # off the step grid
    with pytest.raises(ValueError, match="position_integrals_whole_numbers"):
        ReplayPack(arrays, meta)


def test_zero_row_costs_no_bytes():
    pack = opened("free")
    record = pack.meta["walk_params"]["position_integrals"]
    assert len(record["entries"]) == np.asarray(pack.arrays["position_integrals"]).shape[1] + 1
    anchor = [e for e in record["entries"] if e["kind"] == "anchor"][0]
    assert anchor["time_s"] == record["anchor_s"] == "0.02"
    with pytest.raises(ValueError, match="must differ"):
        pack.displacement_moments("0.02", "0.02")
    # the anchor reads as the zero row: a pulse at the anchor alone contributes no phase
    wave = {"pulse_shape": "ideal", "sequence_notice": NOTICE, "echo_s": 0.1,
            "pulses": [{"time_s": "0.02", "moment_rad_per_m": [5e4, 0.0, 0.0]},
                       {"time_s": "0.03", "moment_rad_per_m": [-5e4, 0.0, 0.0]}]}
    got = pack.replay(wave, complex_signal=True, compartment=0)[0].real
    exact = np.exp(-(5e4) ** 2 * D0 * 0.01)
    assert got == pytest.approx(exact, abs=4 * np.sqrt(max(0.0, 1 - exact ** 2) / 256))
