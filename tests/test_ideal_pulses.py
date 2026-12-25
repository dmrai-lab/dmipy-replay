"""Idealised pulses read from stored instants and stretches: closed forms, views, refusals.

The packs are small files written by ``data/ideal_pulses/make_fixture.py`` in the writer's
form (feature ``position_integrals/2``: one column of instants and stretches, both referred
to the anchor instant — the zero row, which costs no bytes — whole numbers of a stated step,
losslessly coded per entry); ``ideal-position-example.rpk`` beside them is the writer's own
example pack, brought in as it is. Every file opened here is checked against its sha256.
Free water answers ``exp(-b D)`` with ``K = 0``; the sphere answers its exact long-time
limits (MSD per axis ``2 R^2 / 5``, ``K = -3/7``, pair signal ``|F(q)|^2`` with the sphere
form factor). One test per view reads the closed form through the view.
"""
import copy
import dataclasses
import hashlib
import importlib.util
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from dmipy_analytic.constants import GAMMA

from dmipy_replay import ReplayPack, ScannerSequence
from dmipy_replay.replay.codec import decode_chunks

DATA = Path(__file__).parent / "data" / "ideal_pulses"
NOTICE = "Idealised pulses, not playable on a scanner"
D0, D1 = 2.3e-9, 1.0e-9          # the free pack's two waters (labels 0 and 1)
BOX = 5e-5                        # the free pack's start box, per axis
R = 5e-6                          # the sphere pack's radius
D_EX = 2e-9                       # the writer's example pack's diffusivity
D_BOTH = 2e-9                     # the column-and-bands pack's diffusivity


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
    return {"pulse_shape": "ideal", "notice": notice, "echo_s": echo,
            "pulses": [{"time_s": t1, "moment_rad_per_m": list(q)},
                       {"time_s": t2, "moment_rad_per_m": [-v for v in q]}]}


def lobes(intervals, gradients, echo=0.1, notice=NOTICE):
    return {"pulse_shape": "square", "notice": notice, "echo_s": echo,
            "intervals_s": intervals, "gradients_t_per_m": gradients}


def _trapz(y, x):
    """Trapezoid integration on any numpy lane (``np.trapezoid`` is numpy 2 only)."""
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def form_factor(q):
    qR = q * R
    return 3 * (np.sin(qR) - qR * np.cos(qR)) / qR ** 3


def free_phase_variance(pulses, lobe_list, anchor, D):
    """Var of the phase of a mixed read on free water, by quadrature of the exact kernel.

    ``pulses`` is ``[(t, q_x)]``, ``lobe_list`` ``[(a, b, G_x)]``; per axis x the phase is
    ``sum_i q_i (x(t_i) - x(anchor)) + GAMMA sum_k G_k int_a^b (x - x(anchor)) dt``. Free
    water's kernel is ``Cov(x(s) - x(a), x(u) - x(a)) = 2D (min(s,u) - min(s,a) - min(u,a) + a)``.
    """
    terms = [("pulse", t, q) for t, q in pulses] + [("lobe", a, b, g) for a, b, g in lobe_list]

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


def decode_entry(pack, index):
    """One entry's rows decoded with the lab codec directly (not through the reader module)."""
    record = pack.meta["walk_params"]["position_integrals"]
    item = record["entries"][index]
    q = decode_chunks(pack.arrays[item["stream"]], pack.arrays[item["chunks"]], item["bits"],
                      record["chunk_walkers"], pack.n_walkers, (3,), codec=record["codec"])
    return np.asarray(q, np.float64) * float(item["number_step"])


def entry_index(meta, kind, left, right=None):
    record = meta["walk_params"]["position_integrals"]
    for i, e in enumerate(record["entries"]):
        if e["kind"] != kind:
            continue
        if kind == "instant" and Fraction(e["time_s"]) == Fraction(left):
            return i
        if kind == "stretch" and Fraction(e["from_s"]) == Fraction(left) and Fraction(e["to_s"]) == Fraction(right):
            return i
    raise AssertionError(f"no {kind} entry at {left}..{right}")


# ---------------------------------------------------------------- signal, closed forms

def test_position_integral_se_uses_only_the_selected_walkers():
    pack = opened("free")
    wave = pair("3/100", "7/100", [2e5, 0.0, 0.0])
    d1 = decode_entry(pack, entry_index(pack.meta, "instant", "3/100"))
    d2 = decode_entry(pack, entry_index(pack.meta, "instant", "7/100"))
    phase = d1 @ np.array([2e5, 0.0, 0.0])
    phase += d2 @ np.array([-2e5, 0.0, 0.0])
    rows = np.exp(1j * phase[:, None])
    labels = pack.arrays["comp_static"]
    for compartment, mask in ((1, labels == 1), (None, np.ones_like(labels, dtype=bool)),
                              (labels == 0, labels == 0)):
        read = pack.replay(wave, compartment=compartment, complex_signal=True)
        expected = (mask[:, None] * rows).sum(axis=0) / mask.sum()
        assert read.tobytes() == expected.tobytes()
        np.testing.assert_allclose(read.se, rows[mask].std(axis=0, ddof=1) / np.sqrt(mask.sum()), rtol=2e-15)


def test_position_integral_se_tracks_200_free_walks():
    module = maker()
    template = opened("free")
    meta = copy.deepcopy(template.meta)
    record = meta["walk_params"]["position_integrals"]
    anchor, end = "1/50", "3/100"
    anchor_entry = next(item for item in record["entries"] if item["zero"])
    declared = module._declare([("instant", Fraction(anchor), None), ("instant", Fraction(end), None)])
    n, repetitions = 4096, 200
    meta["walk_params"]["n_walkers"] = n
    record["start_position"] = None
    wave = pair(anchor, end, [3e5, 0.0, 0.0])
    rng = np.random.default_rng(20261)
    sigma = np.sqrt(2 * D0 * float(Fraction(end) - Fraction(anchor)))
    signals, errors, real_errors = [], [], []
    for seed in range(repetitions):
        # A free walk between two instants is exactly one 3D Gaussian increment.
        delta = rng.normal(0.0, sigma, size=(n, 3))
        item, arrays = module._entry_meta(declared[1], delta, anchor, seed)
        record["entries"] = [anchor_entry, item]
        meta["compression"]["channels"]["position_integrals"] = copy.deepcopy(record)
        arrays["comp_static"] = np.zeros(n, dtype=np.int8)
        pack = ReplayPack(arrays, meta)
        read = pack.replay(wave, complex_signal=True)
        _, _, rows = pack.walker_signals(wave)
        real_se = rows.real.std(ddof=1) / np.sqrt(n)
        imag_se = rows.imag.std(ddof=1) / np.sqrt(n)
        assert read.se[0] == pytest.approx(np.hypot(real_se, imag_se), rel=2e-15)
        signals.append(read[0])
        errors.append(read.se[0])
        real_errors.append(real_se)
    assert np.std(signals, ddof=1) == pytest.approx(np.mean(errors), rel=0.1)
    assert np.std(np.real(signals), ddof=1) == pytest.approx(np.mean(real_errors), rel=0.1)


@pytest.mark.parametrize("complex_signal", [False, True])
def test_position_integral_batch_matches_single_reads(complex_signal):
    pack = opened("free")
    waves = [
        pair("3/100", "7/100", [5e4, 0.0, 0.0]),
        lobes([[0.03, 0.05], [0.05, 0.07]], [[0.02, 0, 0], [-0.02, 0, 0]]),
        pair("1/100", "3/100", [0.0, 0.0, 9e4]),
    ]
    opts = dict(compartment=1, complex_signal=complex_signal)
    singles = [pack.replay(wave, **opts) for wave in waves]
    batch = pack.replay(waves, **opts)
    assert batch.tobytes() == np.concatenate(singles).tobytes()
    assert batch.se.tobytes() == np.concatenate([r.se for r in singles]).tobytes()
    assert batch.plan == tuple(r.plan for r in singles)
    empty = pack.replay([], **opts)
    assert empty.shape == empty.se.shape == (0,)
    assert empty.dtype == batch.dtype


def test_position_integral_pool_selection_by_name_or_id():
    pack = opened("free")
    wave = pair("3/100", "7/100", [5e4, 0.0, 0.0])
    named = pack.replay(wave, compartment="intra", complex_signal=True)
    numbered = pack.replay(wave, compartment=1, complex_signal=True)
    assert named.tobytes() == numbered.tobytes()
    assert named.se.tobytes() == numbered.se.tobytes()
    assert (pack.displacement_moments("3/100", "7/100", compartment="intra")
            == pack.displacement_moments("3/100", "7/100", compartment=1))
    empty = pack.walkers(0, 1)
    for compartment in ("intra", 1):
        with pytest.raises(ValueError, match="no walkers"):
            empty.replay(wave, compartment=compartment)
    assert np.isnan(empty.replay(wave, compartment="extra").se[0])


@pytest.mark.parametrize("compartment", ["axon", 7])
def test_position_integral_unknown_pool_lists_available_pools(compartment):
    pack = opened("free")
    wave = pair("3/100", "7/100", [5e4, 0.0, 0.0])
    with pytest.raises(ValueError, match=rf"unknown compartment {compartment!r}.*extra.*0.*intra.*1"):
        pack.replay(wave, compartment=compartment)


@pytest.mark.parametrize("compartment", [None, 1])
def test_position_integral_se_respects_spin_weights(compartment):
    plain = opened("free")
    wave = pair("3/100", "7/100", [2e5, 0.0, 0.0])
    weights = np.linspace(0.2, 4.0, plain.n_walkers, dtype=np.float32)
    weights[::3] = 0.0
    weighted = ReplayPack(dict(plain.arrays, spin_weights=weights), plain.meta)
    start, stop = 5, plain.n_walkers - 7
    for pack, expected_weights in ((weighted, weights), (weighted.walkers(start, stop), weights[start:stop])):
        keep = expected_weights > 0
        if compartment is not None:
            keep &= pack.arrays["comp_static"] == compartment
        _, _, rows = pack.walker_signals(wave)
        weights_read = expected_weights[keep].astype(np.float64)
        factors = rows[keep, 0]
        mean = np.average(factors, weights=weights_read)
        residual = weights_read * (factors - mean)
        expected_se = residual.std(ddof=1) * np.sqrt(keep.sum()) / weights_read.sum()
        read = pack.replay(wave, compartment=compartment, complex_signal=True)
        assert read[0] == pytest.approx(mean, abs=1e-15)
        assert read.se[0] == pytest.approx(expected_se, rel=2e-15)

def test_free_signal_matches_exp_minus_bD():
    pack = opened("free")
    for t1, t2 in (("1/100", "3/100"), ("3/100", "7/100"), ("1/50", "1/20")):
        dt = abs(float(Fraction(t2)) - float(Fraction(t1)))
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


def test_four_pulse_sequence_matches_closed_form():
    """Any number of pulses whose moments sum to zero reads the displacements directly."""
    pack = opened("free")
    q = 4e4
    pulses = [(0.01, q), (0.03, -2 * q), (0.05, 2 * q), (0.07, -q)]     # moments sum to zero
    wave = {"pulse_shape": "ideal", "notice": NOTICE, "echo_s": 0.1,
            "pulses": [{"time_s": str(Fraction(t).limit_denominator(10 ** 6)),
                        "moment_rad_per_m": [v, 0.0, 0.0]} for t, v in pulses]}
    var = free_phase_variance(pulses, [], 0.02, D0)
    got = pack.replay(wave, complex_signal=True, compartment=0)[0].real
    se = np.sqrt(max(0.0, 1 - np.exp(-var)) / 256)
    assert got == pytest.approx(np.exp(-var / 2), abs=4 * se + 2e-3)


def test_sphere_signal_matches_form_factor():
    pack = opened("sphere")
    for q in (5e4, 1e5, 1.5e5):
        got = pack.replay(pair("1/20", "9/100", [q, 0.0, 0.0]), complex_signal=True)[0].real
        exact = form_factor(q) ** 2
        se = np.sqrt(max(0.0, 1 - exact ** 2) / 512)
        assert got == pytest.approx(exact, abs=4 * se)


def test_lobe_read_matches_quadrature_closed_form():
    pack = opened("free")
    lobe_list = [(0.03, 0.05, 0.03), (0.05, 0.07, -0.03)]      # equal durations: balanced
    wave = lobes([[a, b] for a, b, _ in lobe_list], [[g, 0.0, 0.0] for _, _, g in lobe_list])
    var = free_phase_variance([], lobe_list, 0.02, D0)
    got = pack.replay(wave, complex_signal=True, compartment=0)[0].real
    se = np.sqrt(max(0.0, 1 - np.exp(-var)) / 256)
    assert got == pytest.approx(np.exp(-var / 2), abs=4 * se + 2e-3)


def test_mixed_pulse_and_lobe_read():
    pack = opened("free")
    pulses = [(0.01, 4e4), (0.07, -4e4)]
    lobe_list = [(0.03, 0.05, 0.03), (0.05, 0.07, -0.03)]
    wave = {"pulse_shape": "ideal", "notice": NOTICE, "echo_s": 0.1,
            "pulses": [{"time_s": str(Fraction(t).limit_denominator(10 ** 6)),
                        "moment_rad_per_m": [q, 0.0, 0.0]} for t, q in pulses],
            "intervals_s": [[a, b] for a, b, _ in lobe_list],
            "gradients_t_per_m": [[g, 0.0, 0.0] for _, _, g in lobe_list]}
    only_pulses = {k: v for k, v in wave.items() if k not in ("intervals_s", "gradients_t_per_m")}
    only_lobes = {k: v for k, v in wave.items() if k != "pulses"}
    only_lobes["pulse_shape"] = "square"
    _, _, e_mixed = pack.walker_signals(wave, compartment=0)
    _, _, e_pulses = pack.walker_signals(only_pulses, compartment=0)
    _, _, e_lobes = pack.walker_signals(only_lobes, compartment=0)
    np.testing.assert_allclose(e_mixed[:, 0], e_pulses[:, 0] * e_lobes[:, 0], atol=1e-12)
    var = free_phase_variance(pulses, lobe_list, 0.02, D0)
    got = pack.replay(wave, complex_signal=True, compartment=0)[0].real
    se = np.sqrt(max(0.0, 1 - np.exp(-var)) / 256)
    assert got == pytest.approx(np.exp(-var / 2), abs=4 * se + 2e-3)


def test_example_pack_answers_free_water_closed_forms():
    """The writer's own example pack, brought in as it is: D = 2e-9, anchor at 0.01 s."""
    pack = opened("ideal-position-example")
    record = pack.meta["walk_params"]["position_integrals"]
    assert record["anchor_s"] == "1/100"
    assert [e["time_s"] for e in record["entries"] if e["kind"] == "instant"] == ["0", "1/100", "1/10"]
    assert [(e["from_s"], e["to_s"]) for e in record["entries"] if e["kind"] == "stretch"] == \
        [("0", "1/100"), ("9/100", "1/10")]
    assert pack.n_walkers == 4096
    m = pack.displacement_moments("1/100", "1/10")
    assert m["D"] == pytest.approx(D_EX, abs=4 * m["D_se"])
    assert abs(m["K"]) <= 4 * m["K_se"]                       # free water: K = 0
    assert m["msd"] == pytest.approx(2 * D_EX * 0.09, abs=4 * m["msd_se"])
    q = 3e4
    got = pack.replay(pair("1/100", "1/10", [q, 0.0, 0.0]), complex_signal=True)[0].real
    exact = np.exp(-q ** 2 * D_EX * 0.09)
    assert got == pytest.approx(exact, abs=4 * np.sqrt(max(0.0, 1 - exact ** 2) / 4096))
    # an unbalanced sequence is served here: the pack stores the start instant and position
    single = {"pulse_shape": "ideal", "notice": NOTICE, "echo_s": 0.1,
              "pulses": [{"time_s": "1/10", "moment_rad_per_m": [q, 0.0, 0.0]}]}
    assert abs(pack.replay(single, complex_signal=True)[0]) <= 1.0


# ---------------------------------------------------------------- moments

def test_free_moments_match_closed_form():
    pack = opened("free")
    for t1, t2 in (("1/100", "3/100"), ("3/100", "7/100")):
        dt = abs(float(Fraction(t2)) - float(Fraction(t1)))
        for compartment, D in ((0, D0), (1, D1), (None, None)):
            m = pack.displacement_moments(t1, t2, compartment=compartment)
            exact_msd = 2 * dt * (D if D is not None else 0.5 * (D0 + D1))
            assert m["msd"] == pytest.approx(exact_msd, abs=4 * m["msd_se"])
            assert m["D"] == pytest.approx(m["msd"] / (2 * dt))
            assert abs(m["K"]) <= 4 * m["K_se"]          # free water: K = 0
            assert m["n_walkers"] == (512 if compartment is None else 256)
    m = pack.displacement_moments("3/100", "7/100", direction=[1.0, 1.0, 1.0], compartment=0)
    assert m["msd"] == pytest.approx(2 * D0 * 0.04, abs=4 * m["msd_se"])
    assert abs(m["K"]) <= 4 * m["K_se"]
    mask = np.asarray(pack.arrays["comp_static"]) == 1
    m = pack.displacement_moments("1/100", "3/100", compartment=mask)
    assert m["n_walkers"] == 256 and m["D"] == pytest.approx(D1, abs=4 * m["D_se"])


def test_displacements_are_the_rows_the_moments_average():
    pack = opened("free")
    before = np.asarray(pack.arrays["comp_static"])
    for compartment, pick in ((None, slice(None)), (0, before == 0), ("intra", before == 1), (before == 1, before == 1)):
        d = pack.displacements("3/100", "7/100", compartment=compartment)
        m = pack.displacement_moments("3/100", "7/100", compartment=compartment)
        assert d.dtype == np.float64 and d.shape == (m["n_walkers"], 3)
        assert float(np.mean([np.mean(np.asarray(d)[:, i] ** 2) for i in range(3)])) == m["msd"]
        assert d.plan == {"t1_s": "3/100", "t2_s": "7/100", "dt_s": m["dt_s"], "n_walkers": m["n_walkers"]}
        np.testing.assert_array_equal(d, np.asarray(pack.displacements("3/100", "7/100"))[pick])
    np.testing.assert_array_equal(pack.displacements("7/100", "3/100"), -np.asarray(pack.displacements("3/100", "7/100")))
    there, back = pack.displacements("1/100", "3/100"), pack.displacements("3/100", "7/100")
    np.testing.assert_allclose(there + back, pack.displacements("1/100", "7/100"), rtol=0, atol=1e-18)
    # one phase per walker: the pair of pulses read from the rows and by the replay
    q = np.array([5e4, -2e4, 3e4])
    signal = np.mean(np.exp(-1j * (np.asarray(back) @ q)))      # +q at the first instant, -q at the second
    assert abs(signal - pack.replay(pair("3/100", "7/100", list(q)), complex_signal=True)[0]) < 1e-9


def test_displacements_follow_the_length_scale():
    pack = opened("free")
    view = pack.at_length_scale(1.7)
    np.testing.assert_allclose(view.displacements("3/100", "7/100"), 1.7 * np.asarray(pack.displacements("3/100", "7/100")), rtol=1e-12)


def test_displacements_are_refused_as_the_moments_are():
    pack = opened("free")
    for read in (pack.displacements, pack.displacement_moments):
        with pytest.raises(ValueError, match="the two instants must differ"):
            read("3/100", "3/100")
        with pytest.raises(ValueError, match="^position_integral"):
            read("3/100", "1/3")
        with pytest.raises(ValueError, match="no walkers"):
            read("3/100", "7/100", compartment=np.zeros(pack.n_walkers, bool))


def test_moments_from_the_anchor():
    pack = opened("free")
    for t, dt in (("1/20", 0.03), ("1/100", 0.01), ("7/100", 0.05)):
        m = pack.displacement_moments("1/50", t, compartment=0)
        assert m["msd"] == pytest.approx(2 * D0 * dt, abs=4 * m["msd_se"])
    sphere = opened("sphere")
    m = sphere.displacement_moments("3/50", "9/100")
    assert m["msd"] == pytest.approx(2 * R ** 2 / 5, abs=4 * m["msd_se"])


def test_sphere_moments_match_long_time_limits():
    pack = opened("sphere")
    for t1, t2 in (("1/20", "9/100"), ("1/20", "7/100"), ("7/100", "9/100")):
        m = pack.displacement_moments(t1, t2)
        assert m["msd"] == pytest.approx(2 * R ** 2 / 5, abs=4 * m["msd_se"])
        assert m["K"] == pytest.approx(-3 / 7, abs=4 * m["K_se"])
        assert m["D"] == pytest.approx(m["msd"] / (2 * abs(float(Fraction(t2)) - float(Fraction(t1)))))


def test_kurtosis_se_by_repetition():
    """K's standard error, formed by the delta method, against the spread over repeated packs.

    The pair (0.03, 0.05) straddles the anchor at 0.02, so the two times' displacements are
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
        m = pack.displacement_moments("3/100", "1/20", compartment=0)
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
        m = pack.displacement_moments("3/100", "1/20", compartment=0)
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
    dt = 0.04
    for q in (2.5e4, 4e4):
        got = view.replay(pair("3/100", "7/100", [q, 0.0, 0.0]), complex_signal=True, compartment=0)[0].real
        exact = np.exp(-q ** 2 * (4 * D0) * dt)      # lengths x2, diffusivity x4
        se = np.sqrt(max(0.0, 1 - exact ** 2) / 256)
        assert got == pytest.approx(exact, abs=4 * se)
    m = view.displacement_moments("3/100", "7/100", compartment=0)
    assert m["msd"] == pytest.approx(4 * 2 * D0 * dt, abs=4 * m["msd_se"])
    assert abs(m["K"]) <= 4 * m["K_se"]               # a ratio: unchanged by the scale
    # the stored streams are byte-identical; the scale is applied at read
    for name, value in pack.arrays.items():
        if name.startswith("position_integrals_"):
            np.testing.assert_array_equal(np.asarray(view.arrays[name]), np.asarray(value))
    # the q limit moves down with the lengths
    with pytest.raises(ValueError, match=r"position_integrals_moment_limit: .*exceeds the certified 500000 rad/m"):
        view.replay(pair("3/100", "7/100", [6e5, 0.0, 0.0]), complex_signal=True)


def test_at_diffusivity_carries_the_column():
    pack = opened("free")
    view = pack.at_diffusivity(2 * D0)
    record = view.meta["walk_params"]["position_integrals"]
    original = pack.meta["walk_params"]["position_integrals"]
    half = Fraction(1, 2)                            # the clock: D / D' = 1/2
    moved = [str(Fraction(e["time_s"] if e["kind"] == "instant" else e["from_s"]) * half)
             for e in original["entries"]]
    assert [e["time_s"] if e["kind"] == "instant" else e["from_s"] for e in record["entries"]] == moved
    assert record["anchor_s"] == str(Fraction(original["anchor_s"]) * half)
    got = view.replay(pair("1/200", "3/200", [5e4, 0.0, 0.0], echo=0.05),
                      complex_signal=True, compartment=0)[0].real
    exact = np.exp(-(5e4) ** 2 * D0 * 0.02)          # the same dimensionless read
    se = np.sqrt(max(0.0, 1 - exact ** 2) / 256)
    assert got == pytest.approx(exact, abs=4 * se)
    m = view.displacement_moments("1/200", "3/200", compartment=0)
    assert m["D"] == pytest.approx(2 * D0, abs=4 * m["D_se"])   # D(t) of the faster water
    # a time on the old clock is refused, naming the nearest moved instant
    with pytest.raises(ValueError, match=r"position_integrals_instant_missing: 3/100 s.*1/40 s"):
        view.replay(pair("3/100", "7/200", [5e4, 0.0, 0.0], echo=0.05), complex_signal=True)


def test_prefix_carries_the_column():
    pack = opened("free")
    view = pack.prefix("1/20")
    kept = [(e["kind"], e.get("time_s") or (e["from_s"], e["to_s"]))
            for e in view.meta["walk_params"]["position_integrals"]["entries"]]
    assert kept == [("instant", "0"), ("instant", "1/100"), ("instant", "1/50"), ("instant", "3/100"),
                    ("stretch", ("3/100", "1/20")), ("instant", "1/20")]
    got = view.replay(pair("1/100", "3/100", [5e4, 0.0, 0.0], echo=0.05),
                      complex_signal=True, compartment=0)[0].real
    exact = np.exp(-(5e4) ** 2 * D0 * 0.02)
    assert got == pytest.approx(exact, abs=4 * np.sqrt(max(0.0, 1 - exact ** 2) / 256))
    m = view.displacement_moments("1/50", "1/20", compartment=0)
    assert m["msd"] == pytest.approx(2 * D0 * 0.03, abs=4 * m["msd_se"])
    with pytest.raises(ValueError, match=r"position_integrals_instant_missing: 7/100 s.*1/20 s"):
        view.displacement_moments("1/50", "7/100")
    with pytest.raises(ValueError, match=r"position_integrals_prefix: the cut at 1/100 s lies before the anchor 1/50 s"):
        pack.prefix("1/100")
    with pytest.raises(ValueError, match="position_integrals_prefix"):
        pack.prefix(0.2)


def test_walker_prefix_carries_the_column():
    pack = opened("free")
    half = pack.walkers(0, 256)
    assert half.n_walkers == 256
    m_half = half.displacement_moments("3/100", "7/100", compartment=0)
    m_full = pack.displacement_moments("3/100", "7/100", compartment=0)
    # the first 256 walkers are all label 0: the same water read on half the walkers
    assert m_half["n_walkers"] == 256
    assert m_half["msd"] == pytest.approx(m_full["msd"], abs=4 * m_half["msd_se"])
    got = half.replay(pair("3/100", "7/100", [5e4, 0.0, 0.0]), complex_signal=True, compartment=0)[0].real
    exact = np.exp(-(5e4) ** 2 * D0 * 0.04)
    assert got == pytest.approx(exact, abs=4 * np.sqrt(max(0.0, 1 - exact ** 2) / 256))


# ---------------------------------------------------------------- refusals by name

def test_instant_not_stored_names_nearest():
    pack = opened("free")
    with pytest.raises(ValueError, match=r"position_integrals_instant_missing: 1/25 s.*3/100 s"):
        pack.replay(pair("1/25", "7/100", [5e4, 0.0, 0.0]), complex_signal=True)
    with pytest.raises(ValueError, match=r"position_integrals_instant_missing: 1/25 s.*3/100 s"):
        pack.displacement_moments("1/25", "7/100")
    with pytest.raises(ValueError, match="position_integrals_moments: the two instants must differ"):
        pack.displacement_moments("3/100", "3/100")


def test_edge_not_stored_names_nearest():
    pack = opened("free")
    with pytest.raises(ValueError, match=r"position_integrals_edge_missing: the interval 1/100\.\.3/100 s.*3/100 s"):
        pack.replay(lobes([[0.01, 0.03]], [[0.03, 0.0, 0.0]]), complex_signal=True)
    # covered by the union of the stretches but not by whole entries: never cut mid-stretch
    with pytest.raises(ValueError, match=r"position_integrals_edge_missing: the interval 3/100\.\.3/50 s.*1/20 s"):
        pack.replay(lobes([[0.03, 0.06]], [[0.03, 0.0, 0.0]]), complex_signal=True)


def test_idealised_sequence_on_bands_pack_refused():
    bands = ReplayPack.load(Path(__file__).parent / "data" / "sphere.rpk")
    with pytest.raises(ValueError, match="position_integrals_missing"):
        bands.replay(pair("1/100", "1/50", [5e4, 0.0, 0.0]), complex_signal=True)
    # the moments are read from the stored bands, with the term they lack (tests/test_band_moments.py)
    assert bands.displacement_moments("1/100", "1/50", kurtosis=False)["source"] == "bands"
    neither = type(bands)({k: v for k, v in bands.arrays.items() if not k.startswith("pos_")}, bands.meta,
                          source=bands.source)
    with pytest.raises(ValueError, match="position_integrals_missing"):
        neither.displacement_moments("1/100", "1/50")
    with pytest.raises(ValueError, match="position_integrals_missing"):
        bands.prefix(0.05)


def _fibre_wave(kind, axis, strength=1.0):
    """A pulse pair at 5e5 rad/m, square lobes of 20 mT/m, or both in one sequence, along ``axis`` in the scanner."""
    axis = np.asarray(axis, float)
    wave = {"pulse_shape": "square" if kind == "lobes" else "ideal", "notice": NOTICE, "echo_s": 0.05}
    if kind != "lobes":
        wave["pulses"] = [{"time_s": t, "moment_rad_per_m": list(s * strength * 5e5 * axis)}
                          for t, s in (("1/200", 1), ("3/200", -1))]
    if kind != "pulses":
        wave |= {"intervals_s": [["1/200", "3/200"], ["7/200", "9/200"]],
                 "gradients_t_per_m": [list(s * strength * 0.02 * axis) for s in (1, -1)]}
    return wave


@pytest.mark.parametrize("kind", ["pulses", "lobes", "both"])
def test_the_packs_orientation_turns_every_pulse_shape(kind):
    """A fibre turned to x and encoded along x is free along itself; the read equals the unturned pack encoded along z,
    walker by walker, and a tilted pose equals the sequence turned the other way."""
    pack = opened("cylinder")
    turned = pack.walker_signals(_fibre_wave(kind, [1, 0, 0]), orientation=[1, 0, 0])[2]
    along = pack.walker_signals(_fibre_wave(kind, [0, 0, 1]))[2]
    np.testing.assert_allclose(turned.real, along.real, atol=1e-9)
    across = pack.walker_signals(_fibre_wave(kind, [1, 0, 0]))[2]
    assert abs(across.mean()) > abs(along.mean()) + 0.05        # a forgotten orientation is one a read can see
    tilt = np.array([0.6, 0.0, 0.8])
    R = np.asarray(pack.pose_rotation(tilt))
    direction = np.array([0.48, 0.6, 0.64])
    np.testing.assert_allclose(pack.walker_signals(_fibre_wave(kind, direction), orientation=tilt)[2],
                               pack.walker_signals(_fibre_wave(kind, direction @ R))[2], atol=1e-9)


def test_a_turned_fibre_gives_free_water_along_itself():
    """Closed form: free diffusion along the axis, 1.7e-9 m^2/s, for the pulse pair and for the lobes."""
    pack = opened("cylinder")
    pulses = pack.replay(_fibre_wave("pulses", [1, 0, 0]), orientation=[1, 0, 0])[0]
    assert pulses == pytest.approx(np.exp(-(5e5) ** 2 * 1.7e-9 * 0.01), abs=4 / np.sqrt(2 * 2048))
    b = (GAMMA * 0.02 * 0.01) ** 2 * (0.03 - 0.01 / 3)
    lobes_signal = pack.replay(_fibre_wave("lobes", [1, 0, 0]), orientation=[1, 0, 0])[0]
    assert lobes_signal == pytest.approx(np.exp(-b * 1.7e-9), abs=4 / np.sqrt(2 * 2048))


def test_a_partition_phantoms_pose_reaches_the_idealised_read():
    """The pose of a phantom that places the pack turns the pulses too."""
    from dmipy_replay.phantom import Grid, PackSubstrate, PartitionPhantom, Pose

    pack = opened("cylinder")
    phantom = PartitionPhantom([PackSubstrate(pack, m0=1.0)], Grid(shape=(1, 1, 1), voxel_size_m=(1e-3,) * 3))
    turn = np.asarray(pack.pose_rotation([1, 0, 0]))
    seen = phantom.with_pose(Pose(turn)).replay(_fibre_wave("pulses", [1, 0, 0]), complex_signal=True)
    flat = np.asarray(seen).reshape(-1)
    flat = flat[np.isfinite(flat)]
    assert abs(flat).max() < 0.3 < abs(pack.replay(_fibre_wave("pulses", [1, 0, 0]))[0])


@pytest.mark.parametrize("kind", ["pulses", "lobes", "both"])
def test_a_distribution_of_orientations_is_refused_by_name(kind):
    pytest.importorskip("scipy")
    from dmipy_replay import FOD

    fod = FOD.watson(4.0, [0, 0, 1])
    with pytest.raises(ValueError, match="position_integral_orientation"):
        opened("cylinder").replay(_fibre_wave(kind, [1, 0, 0]), orientation=fod)


def test_a_read_states_the_rounding_of_the_entries_it_used():
    """Each use of a stored time counts: two pulses at one time carry that entry's rounding twice, which the header's bound
    for one use of every entry does not cover."""
    pack = opened("cylinder")
    entries = {e.get("time_s", e.get("from_s")) + e["kind"]: e["rounding_max"]
               for e in pack.meta["walk_params"]["position_integrals"]["entries"]}

    def stated(pulses):
        return pack.replay({"pulse_shape": "ideal", "notice": NOTICE, "echo_s": 0.05, "pulses": [
            {"time_s": t, "moment_rad_per_m": [0.6 * q, 0.8 * q, 0.0]} for t, q in pulses]}).plan["rounding_phase_max"]

    early, late = entries["3/200instant"], entries["9/200instant"]
    assert stated([("3/200", 2e6), ("9/200", -2e6)]) == pytest.approx(2e6 * (early + late), rel=1e-12)
    three = stated([("3/200", 1e6), ("3/200", 1e6), ("9/200", -2e6)])
    assert three == pytest.approx(2e6 * (early + late), rel=1e-12)
    many = stated([("3/200", 2e6), ("3/200", 2e6), ("9/200", -2e6), ("9/200", -2e6), ("3/200", 2e6), ("9/200", -2e6)])
    assert many > pack.meta["walk_params"]["position_integrals"]["rounding_signal_bound"]
    lone = stated([("3/200", 1e6)])                      # unbalanced: the start entry carries the whole moment
    assert lone == pytest.approx(1e6 * (early + entries["0instant"]), rel=1e-12)
    lobes_read = pack.replay(_fibre_wave("lobes", [0.6, 0.0, 0.8])).plan["rounding_phase_max"]
    assert lobes_read == pytest.approx(GAMMA * 0.02 * (entries["1/200stretch"] + entries["7/200stretch"]), rel=1e-12)
    both = pack.replay(_fibre_wave("both", [0.6, 0.0, 0.8])).plan["rounding_phase_max"]
    assert both == pytest.approx(lobes_read + 5e5 * early, rel=1e-12)


def test_a_pack_without_starts_is_not_placed_in_voxels():
    pack = opened("cylinder")
    record = pack.meta["walk_params"]["position_integrals"]
    assert pack.r0.shape == (pack.n_walkers, 3) and np.abs(pack.r0[:, :2]).max() <= 3e-6 * (1 + 1e-6)
    del pack.arrays[record["start_position"]]
    with pytest.raises(ValueError, match="position_integrals_start_missing"):
        _ = pack.r0


@pytest.mark.parametrize("ratio", [1.0, 1 / 3, 0.7])
def test_the_stored_times_of_a_view_are_ready_to_state(ratio):
    """``instants`` and ``stretches`` give text that every read of the view takes, also where the times are fractions."""
    pack = opened("cylinder").at_diffusivity(1.7e-9 * ratio)
    assert len(pack.instants) == 4 and len(pack.stretches) == 2
    _, first, second, last = sorted(pack.instants, key=Fraction)
    pack.displacement_moments(first, last)
    echo = float(Fraction(last))
    pack.replay({"pulse_shape": "ideal", "notice": NOTICE, "echo_s": last, "pulses": [
        {"time_s": first, "moment_rad_per_m": [1e5, 0, 0]}, {"time_s": second, "moment_rad_per_m": [-1e5, 0, 0]}]})
    pack.replay({"pulse_shape": "square", "notice": NOTICE, "echo_s": echo, "intervals_s": [list(s) for s in pack.stretches],
                 "gradients_t_per_m": [[0.01, 0, 0], [-0.01, 0, 0]]})


@pytest.mark.parametrize("options", [dict(estimator="axial-orbit"), dict(estimator="odf"),
                                     dict(estimator="axial-orbit", axial_diffusion="free")])
def test_orientation_averages_are_refused_for_an_idealised_sequence(options):
    """The orbit and distribution estimators average over orientations of the bands; an idealised read must not drop them."""
    pack = opened(BOTH)
    with pytest.raises(ValueError, match="^position_integral_estimator: .*needs the stored bands"):
        pack.replay(pair("1/200", "3/200", [5e4, 0.0, 0.0], echo=0.02), **options)


def test_surface_relaxation_and_field_refused_naming_reserved_columns():
    pack = opened("free")
    with pytest.raises(ValueError, match="local_time_instants"):
        pack.replay(pair("3/100", "7/100", [5e4, 0.0, 0.0]), tissue="something")
    with pytest.raises(ValueError, match="field_instants"):
        pack.replay(pair("3/100", "7/100", [5e4, 0.0, 0.0]), scanner="connectom")
    with pytest.raises(ValueError, match="local_time_instants"):
        pack.walker_signals(pair("3/100", "7/100", [5e4, 0.0, 0.0]), scanner="connectom")


def test_gradient_and_moment_above_limit_refused():
    pack = opened("free")
    with pytest.raises(ValueError, match=r"position_integrals_moment_limit: .*exceeds the certified 1e\+06"):
        pack.replay(pair("3/100", "7/100", [2e6, 0.0, 0.0]), complex_signal=True)
    wave = lobes([[0.03, 0.05], [0.05, 0.07]], [[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match=r"position_integral_gradient_limit: 2 T/m exceeds the certified 1.2 T/m"):
        pack.replay(wave, complex_signal=True)


def test_notice_mismatch_refused():
    pack = opened("free")
    with pytest.raises(ValueError, match="position_integrals_notice"):
        pack.replay(pair("3/100", "7/100", [5e4, 0.0, 0.0], notice="something else"), complex_signal=True)


def test_bands_beside_the_column_declared_consistently():
    """Bands may be stored beside the column, but the record must declare them in both fields or
    neither, and the pack must actually carry them."""
    module = maker()
    meta, arrays = module.build_free(seed=20231)
    # one-sided declarations are refused by name
    meta1 = copy.deepcopy(meta)
    meta1["walk_params"]["position_integrals"]["band_hz"] = 100.0
    with pytest.raises(ValueError, match="position_integrals: band_hz and bands_per_window must agree"):
        ReplayPack(arrays, meta1)
    meta2 = copy.deepcopy(meta)
    meta2["walk_params"]["position_integrals"]["bands_per_window"] = 16
    with pytest.raises(ValueError, match="position_integrals: band_hz and bands_per_window must agree"):
        ReplayPack(arrays, meta2)
    # both fields naming bands, with no band storage behind them, is refused by name
    meta3 = copy.deepcopy(meta)
    meta3["walk_params"]["position_integrals"]["band_hz"] = 100.0
    meta3["walk_params"]["position_integrals"]["bands_per_window"] = 16
    with pytest.raises(ValueError, match="position_integrals: the record declares bands beside the column"):
        ReplayPack(arrays, meta3)


def test_unbalanced_sequence_served_with_start():
    """An unbalanced sequence recovers the absolute anchor position from the start instant
    (time 0) and the stored start position: phase = q . (start + d(t) - d(0))."""
    pack = opened("free")
    q = 3e4
    wave = {"pulse_shape": "ideal", "notice": NOTICE, "echo_s": 0.1,
            "pulses": [{"time_s": "3/100", "moment_rad_per_m": [q, 0.0, 0.0]}]}
    _, _, rows = pack.walker_signals(wave, compartment=0)
    manual = np.exp(1j * ((np.asarray(pack.arrays["position_start"], np.float64)
                           + decode_entry(pack, entry_index(pack.meta, "instant", "3/100"))
                           - decode_entry(pack, entry_index(pack.meta, "instant", "0")))
                          @ np.array([q, 0.0, 0.0])))
    np.testing.assert_allclose(rows[:, 0], manual, atol=1e-12)
    # and the ensemble answer is the closed form: sinc(q box) * exp(-q^2 D t)
    got = pack.replay(wave, complex_signal=True, compartment=0)[0]
    exact = np.sinc(q * BOX / np.pi) * np.exp(-q ** 2 * D0 * 0.03)
    assert got.real == pytest.approx(exact, abs=4 * np.sqrt(max(0.0, 1 - exact ** 2) / 256))
    assert abs(got.imag) <= 4 * np.sqrt(max(0.0, 1 - exact ** 2) / 256)


def _without(pack_meta, arrays, drop_entry=None, drop_start=False):
    """An in-memory pack with one entry or the start position removed (check still passes)."""
    meta = copy.deepcopy(pack_meta)
    arrays = dict(arrays)
    record = meta["walk_params"]["position_integrals"]
    mirror = meta["compression"]["channels"]["position_integrals"]
    if drop_entry is not None:
        item = record["entries"].pop(drop_entry)
        mirror["entries"].pop(drop_entry)
        for key in (item["stream"], item["chunks"]):
            if key is not None:
                arrays.pop(key)
    if drop_start:
        name = record.pop("start_position")
        mirror.pop("start_position")
        arrays.pop(name)
    return meta, arrays


def test_unbalanced_sequence_refused_without_start_instant():
    module = maker()
    meta, arrays = module.build_free(seed=20231)
    meta, arrays = _without(meta, arrays, drop_entry=0)       # the instant at time 0
    pack = ReplayPack(arrays, meta)
    # a balanced read still works: the displacements need no absolute position
    got = pack.replay(pair("1/100", "3/100", [5e4, 0.0, 0.0]), complex_signal=True, compartment=0)[0].real
    assert got == pytest.approx(np.exp(-(5e4) ** 2 * D0 * 0.02),
                                abs=4 * np.sqrt(max(0.0, 1 - np.exp(-2 * (5e4) ** 2 * D0 * 0.02)) / 256))
    wave = {"pulse_shape": "ideal", "notice": NOTICE, "echo_s": 0.1,
            "pulses": [{"time_s": "3/100", "moment_rad_per_m": [3e4, 0.0, 0.0]}]}
    with pytest.raises(ValueError, match=r"position_integrals_unbalanced: .*start instant \(time 0\)"):
        pack.replay(wave, complex_signal=True)


def test_unbalanced_sequence_refused_without_start_position():
    module = maker()
    meta, arrays = module.build_free(seed=20231)
    meta, arrays = _without(meta, arrays, drop_start=True)
    pack = ReplayPack(arrays, meta)
    got = pack.replay(pair("1/100", "3/100", [5e4, 0.0, 0.0]), complex_signal=True, compartment=0)[0].real
    assert got == pytest.approx(np.exp(-(5e4) ** 2 * D0 * 0.02),
                                abs=4 * np.sqrt(max(0.0, 1 - np.exp(-2 * (5e4) ** 2 * D0 * 0.02)) / 256))
    wave = {"pulse_shape": "ideal", "notice": NOTICE, "echo_s": 0.1,
            "pulses": [{"time_s": "3/100", "moment_rad_per_m": [3e4, 0.0, 0.0]}]}
    with pytest.raises(ValueError, match=r"position_integrals_unbalanced: .*stored start position"):
        pack.replay(wave, complex_signal=True)


def test_corrupted_stream_refused():
    module = maker()
    meta, arrays = module.build_free(seed=20231)
    # a chunk table reaching past its stream is refused at admission
    meta1, arrays1 = copy.deepcopy(meta), {k: np.array(v) for k, v in arrays.items()}
    item = meta1["walk_params"]["position_integrals"]["entries"][entry_index(meta1, "instant", "3/100")]
    arrays1[item["chunks"]] = arrays1[item["chunks"]].copy()
    arrays1[item["chunks"]][-1] += 1
    with pytest.raises(ValueError, match="the chunks reach past the stream"):
        ReplayPack(arrays1, meta1)
    # a corrupted stream keeps its length and table, passes admission, and is refused when read
    meta2, arrays2 = copy.deepcopy(meta), {k: np.array(v) for k, v in arrays.items()}
    item = meta2["walk_params"]["position_integrals"]["entries"][entry_index(meta2, "instant", "3/100")]
    arrays2[item["stream"]] = arrays2[item["stream"]] ^ np.uint8(0xFF)
    pack = ReplayPack(arrays2, meta2)
    with pytest.raises(ValueError, match="does not inflate"):
        pack.replay(pair("1/100", "3/100", [5e4, 0.0, 0.0]), complex_signal=True)


def test_zero_row_costs_no_bytes():
    pack = opened("free")
    record = pack.meta["walk_params"]["position_integrals"]
    anchor = [e for e in record["entries"] if e["zero"]][0]
    assert anchor["kind"] == "instant" and anchor["time_s"] == record["anchor_s"] == "1/50"
    assert anchor["stream"] is None and anchor["chunks"] is None and anchor["bits"] == 0
    streams = [n for n in pack.arrays if n.startswith("position_integrals_") and not n.endswith("_chunks")]
    assert len(streams) == len(record["entries"]) - 1          # the zero row stores nothing
    # the anchor reads as the zero row: a pulse at the anchor alone contributes no phase
    wave = {"pulse_shape": "ideal", "notice": NOTICE, "echo_s": 0.1,
            "pulses": [{"time_s": "1/50", "moment_rad_per_m": [5e4, 0.0, 0.0]},
                       {"time_s": "3/100", "moment_rad_per_m": [-5e4, 0.0, 0.0]}]}
    got = pack.replay(wave, complex_signal=True, compartment=0)[0].real
    exact = np.exp(-(5e4) ** 2 * D0 * 0.01)
    assert got == pytest.approx(exact, abs=4 * np.sqrt(max(0.0, 1 - exact ** 2) / 256))


# ---------------------------------------------------------------- water outside packed objects

def _with_exterior(meta, arrays, pools=(0,), value="unmeasured"):
    """Declare pool(s) as water outside packed objects, with the exterior's stated step error.

    The field names are the reader's choice, named in the job report: the writer's half was
    still being changed when the rule arrived. The step record takes the example file's place,
    the fidelity block, beside its ``continuum_step_error``.
    """
    meta = copy.deepcopy(meta)
    meta["walk_params"]["position_integrals"]["exterior_pools"] = list(pools)
    meta["compression"]["channels"]["position_integrals"]["exterior_pools"] = list(pools)
    if value is not None:
        meta["fidelity"]["exterior_step_error"] = value
    return meta, arrays


def test_exterior_step_error_carried_in_results():
    """A read that contains water outside packed objects carries the stated step error in its
    result; a read of the inside alone does not."""
    module = maker()
    meta, arrays = _with_exterior(*module.build_free(seed=20231), pools=(0,), value="unmeasured")
    pack = ReplayPack(arrays, meta)
    assert pack.displacement_moments("1/100", "3/100")["exterior_step_error"] == "unmeasured"
    assert pack.displacement_moments("1/100", "3/100", compartment=0)["exterior_step_error"] == "unmeasured"
    assert "exterior_step_error" not in pack.displacement_moments("1/100", "3/100", compartment=1)
    assert pack.displacements("1/100", "3/100").plan["exterior_step_error"] == "unmeasured"
    assert "exterior_step_error" not in pack.displacements("1/100", "3/100", compartment=1).plan
    wave = pair("1/100", "3/100", [5e4, 0.0, 0.0])
    assert pack.replay(wave).plan["exterior_step_error"] == "unmeasured"
    assert "exterior_step_error" not in pack.replay(wave, compartment=1).plan
    # a numeric statement is carried as the number
    meta2, arrays2 = _with_exterior(*module.build_free(seed=20231), pools=(0,), value=1.5e-9)
    pack2 = ReplayPack(arrays2, meta2)
    assert pack2.displacement_moments("1/100", "3/100")["exterior_step_error"] == 1.5e-9
    # a pack that declares no exterior water carries nothing (every pack written so far)
    plain = opened("free")
    assert "exterior_step_error" not in plain.displacement_moments("1/100", "3/100")
    assert "exterior_step_error" not in plain.replay(wave).plan


def test_exterior_step_error_stated_by_name():
    module = maker()
    meta, arrays = module.build_free(seed=20231)
    # declared exterior water without the statement is refused by name
    meta1, arrays1 = _with_exterior(meta, arrays, pools=(0,), value=None)
    with pytest.raises(ValueError, match="position_integrals_exterior_step_error"):
        ReplayPack(arrays1, meta1)
    # an invalid statement is refused
    for bad in ("unknown", -1.0):
        meta2, arrays2 = _with_exterior(meta, arrays, pools=(0,), value=bad)
        with pytest.raises(ValueError, match="position_integrals_exterior_step_error"):
            ReplayPack(arrays2, meta2)
    # a declared pool that is not a substrate pool is refused
    meta3, arrays3 = _with_exterior(meta, arrays, pools=(7,), value="unmeasured")
    with pytest.raises(ValueError, match="position_integrals.exterior_pools"):
        ReplayPack(arrays3, meta3)


# ---------------------------------------------------------------- bands beside the column

BOTH = "column-and-bands"          # the writer's pack with the column and the bands stored


def _without_column(pack):
    """The same pack without the column: the feature declaration, the record and its streams dropped."""
    meta = copy.deepcopy(pack.meta)
    meta["requires"] = [r for r in meta.get("requires") or [] if r != "position_integrals/2"]
    meta["walk_params"].pop("position_integrals")
    meta["compression"]["channels"].pop("position_integrals")
    arrays = {k: v for k, v in pack.arrays.items() if not k.startswith("position_integrals_")}
    return ReplayPack(arrays, meta)


def _finite_pair(pack, t1, t2, q, delta):
    """A scanner sequence: two lobes of ``delta`` s opening at ``t1`` and ``t2``, moments +-q."""
    n_t = pack.n_t
    G = np.zeros((1, n_t, 3), np.float32)
    g = q / (GAMMA * delta)
    w = int(round(delta / pack.dt))
    i1, i2 = int(round(t1 / pack.dt)), int(round(t2 / pack.dt))
    G[0, i1:i1 + w, 0] = g
    G[0, i2:i2 + w, 0] = -g
    return ScannerSequence(G, pack.dt, readout=(n_t - 1,))


def test_both_pack_ideal_pair_read_from_the_column():
    """An idealised sequence on a pack with bands reads the column, never the bands."""
    pack = opened(BOTH)
    q = 5e4
    S = pack.replay(pair("1/200", "3/200", [q, 0.0, 0.0], echo=0.02), complex_signal=True)
    assert S.plan["position_source"] == "position_integrals"
    # the answer is the column's own numbers, formed per walker before averaging
    d1 = decode_entry(pack, entry_index(pack.meta, "instant", "1/200"))
    d2 = decode_entry(pack, entry_index(pack.meta, "instant", "3/200"))
    manual = np.exp(1j * ((d1 - d2) @ np.array([q, 0.0, 0.0]))).mean()
    np.testing.assert_allclose(S[0], manual, rtol=0, atol=1e-12)
    exact = np.exp(-q ** 2 * D_BOTH * 0.01)
    se = np.sqrt(max(0.0, 1 - exact ** 2) / pack.n_walkers)
    assert S[0].real == pytest.approx(exact, abs=4 * se)


def test_both_pack_square_lobes_read_from_the_column():
    """Square lobes given as edges read the column's stretches, not the bands."""
    pack = opened(BOTH)
    wave = lobes([[0.005, 0.01], [0.01, 0.015]], [[0.03, 0.0, 0.0], [-0.03, 0.0, 0.0]], echo=0.02)
    S = pack.replay(wave, complex_signal=True)
    assert S.plan["position_source"] == "position_integrals"
    phase = np.zeros(pack.n_walkers)
    for (a, b), g in zip((("1/200", "1/100"), ("1/100", "3/200")),
                         ([0.03, 0.0, 0.0], [-0.03, 0.0, 0.0])):
        phase += GAMMA * (decode_entry(pack, entry_index(pack.meta, "stretch", a, b))
                          @ np.asarray(g, np.float64))
    rows = np.exp(1j * phase)
    np.testing.assert_allclose(S[0], rows.mean(), rtol=0, atol=1e-12)
    assert S.se[0] == pytest.approx(rows.std(ddof=1) / np.sqrt(pack.n_walkers), rel=2e-15)


def test_both_pack_finite_pair_read_from_the_bands():
    """A finite gradient reads the bands exactly as the same pack without the column does."""
    pack = opened(BOTH)
    plain = _without_column(pack)
    seq = _finite_pair(pack, 0.005, 0.015, 5e4, 0.0025)
    S = pack.replay(seq, complex_signal=True, tol=0.25)
    S_plain = plain.replay(seq, complex_signal=True, tol=0.25)
    assert S.plan.position_source == "bands"
    assert S_plain.plan.position_source is None
    np.testing.assert_array_equal(np.asarray(S), np.asarray(S_plain))
    assert dataclasses.replace(S.plan, position_source=None) == S_plain.plan


def test_both_pack_short_finite_pair_agrees_with_ideal_pair():
    """The same two times as a very short finite pair (bands) and as an ideal pair (column)
    agree within both stated errors."""
    pack = opened(BOTH)
    q, delta = 5e4, 0.00125
    S_fin = pack.replay(_finite_pair(pack, 0.005, 0.015, q, delta), complex_signal=True)
    S_id = pack.replay(pair("1/200", "3/200", [q, 0.0, 0.0], echo=0.02), complex_signal=True)
    record = pack.meta["walk_params"]["position_integrals"]
    stated = float(S_fin.se[0]) + float(S_fin.plan.error) + float(record["rounding_signal_bound"])
    assert abs(S_fin[0] - S_id[0]) <= stated


def test_both_pack_unbalanced_read_uses_the_first_window_start():
    """An unbalanced sequence recovers the anchor from the first band window's start when
    start_position names no stored array."""
    pack = opened(BOTH)
    record = pack.meta["walk_params"]["position_integrals"]
    assert record["start_position"] not in pack.arrays
    q = 3e4
    wave = {"pulse_shape": "ideal", "notice": NOTICE, "echo_s": 0.02,
            "pulses": [{"time_s": "1/50", "moment_rad_per_m": [q, 0.0, 0.0]}]}
    S = pack.replay(wave, complex_signal=True)
    d_end = decode_entry(pack, entry_index(pack.meta, "instant", "1/50"))
    d_zero = decode_entry(pack, entry_index(pack.meta, "instant", "0"))
    manual = np.exp(1j * ((pack.r0 + d_end - d_zero) @ np.array([q, 0.0, 0.0]))).mean()
    np.testing.assert_allclose(S[0], manual, rtol=0, atol=1e-12)


def test_both_pack_views_move_column_and_bands_together():
    """Each view moves both halves: the length scale and the diffusivity change the record
    beside the ordinary arrays, the walker slice cuts both, and a shortening prefix is
    refused by name with the reason."""
    pack = opened(BOTH)
    record = pack.meta["walk_params"]["position_integrals"]
    q = 5e4
    parent = pack.replay(pair("1/200", "3/200", [q, 0.0, 0.0], echo=0.02), complex_signal=True)[0]

    # the length scale: steps and limits by s, the ordinary length arrays by s, streams identical
    view = pack.at_length_scale(2.0)
    vrec = view.meta["walk_params"]["position_integrals"]
    for e, v in zip(record["entries"], vrec["entries"]):
        if not e["zero"]:
            assert v["number_step"] == pytest.approx(2 * e["number_step"])
    assert vrec["q_rad_per_m_max"] == pytest.approx(record["q_rad_per_m_max"] / 2)
    np.testing.assert_allclose(np.asarray(view.arrays["pos_x"]), 2 * np.asarray(pack.arrays["pos_x"]))
    for k in pack.arrays:
        if k.startswith("position_integrals_"):
            np.testing.assert_array_equal(np.asarray(view.arrays[k]), np.asarray(pack.arrays[k]))
    scaled = view.replay(pair("1/200", "3/200", [q / 2, 0.0, 0.0], echo=0.02), complex_signal=True)[0]
    np.testing.assert_allclose(scaled, parent, rtol=0, atol=1e-12)
    m_view = view.displacement_moments("1/200", "3/200")
    m_parent = pack.displacement_moments("1/200", "3/200")
    assert m_view["msd"] == pytest.approx(4 * m_parent["msd"], rel=1e-12)

    # the diffusivity: every time to t D / D' exactly, the declared band by the clock
    view = pack.at_diffusivity(2 * D_BOTH)
    vrec = view.meta["walk_params"]["position_integrals"]
    half = Fraction(1, 2)
    moved = [str(Fraction(e["time_s"]) * half) for e in record["entries"] if e["kind"] == "instant"]
    assert [e["time_s"] for e in vrec["entries"] if e["kind"] == "instant"] == moved
    assert vrec["anchor_s"] == str(Fraction(record["anchor_s"]) * half)
    assert vrec["band_hz"] == pytest.approx(2 * record["band_hz"])
    assert vrec["bands_per_window"] == record["bands_per_window"]
    assert float(view.meta["walk_params"]["T_max"]) == pytest.approx(0.01)
    for k in pack.arrays:
        if k.startswith("position_integrals_"):
            np.testing.assert_array_equal(np.asarray(view.arrays[k]), np.asarray(pack.arrays[k]))
    moved_read = view.replay(pair("1/400", "3/400", [q, 0.0, 0.0], echo=0.01), complex_signal=True)[0]
    np.testing.assert_allclose(moved_read, parent, rtol=0, atol=1e-12)
    # a time on the old clock is refused, naming the nearest moved instant
    with pytest.raises(ValueError, match=r"position_integrals_instant_missing: 3/200 s.*1/100 s"):
        view.displacement_moments("1/200", "3/200")

    # the walker slice cuts both halves on the same rows
    half = pack.walkers(0, pack.n_walkers // 2)
    assert half.n_walkers == pack.n_walkers // 2
    assert np.asarray(half.arrays["pos_x"]).shape[0] == half.n_walkers
    mask = np.arange(pack.n_walkers) < half.n_walkers
    np.testing.assert_allclose(
        half.replay(pair("1/200", "3/200", [q, 0.0, 0.0], echo=0.02), complex_signal=True)[0],
        pack.replay(pair("1/200", "3/200", [q, 0.0, 0.0], echo=0.02), complex_signal=True,
                    compartment=mask)[0], rtol=0, atol=1e-12)

    # a prefix that would shorten the walk is refused by name, with the reason
    with pytest.raises(ValueError, match="position_integrals_prefix: a pack that stores bands"):
        pack.prefix("1/100")
    end = pack.prefix("1/50")
    assert len(end.meta["walk_params"]["position_integrals"]["entries"]) == len(record["entries"])
