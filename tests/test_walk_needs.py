"""Exact planning clocks and physical checks for the reference-walk mapping."""
import doctest
from dataclasses import replace
from fractions import Fraction as F
from itertools import chain
from math import cos, exp, pi, sin
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.acquisition.timing import SequenceTiming
from test_ideal_pulses import maker


def test_instantaneous_pulse_ladder_shares_its_endpoints():
    # The three windows contain 11 separations each. The two boundary times
    # (100 us and 10 ms) occur twice. The longest pulse is at 1 s.
    mantissas = (10, 16, 25, 40, 63, 100, 160, 250, 400, 630, 1000)
    sequences = [dr.ideal_pgse(axis, gap * scale, bvalue=1e8)
                 for scale in (1e-7, 1e-5, 1e-3) for gap in mantissas
                 for axis in ((1, 0, 0), (0, 1, 0))]
    microseconds = (0, 1, 1.6, 2.5, 4, 6.3, 10, 16, 25, 40, 63, 100, 160, 250, 400,
                    630, 1000, 1600, 2500, 4000, 6300, 10000, 16000, 25000, 40000, 63000,
                    100000, 160000, 250000, 400000, 630000, 1000000)
    needs = dr.walk_needs(sequences)
    assert needs.length_s == 1
    assert needs.scanner is None
    assert needs.cut_points.edges_s == ()
    assert needs.cut_points.instants_s == tuple(F(str(t)) / 10**6 for t in microseconds)
    assert needs.cut_points.common_interval_s == F(1, 10**7)
    assert needs.cut_points.q_rad_per_m_max == pytest.approx(1e7)


def test_radial_square_lobes_share_edges_across_a_half_turn():
    # Each first lobe is [0, 10] ms. Second lobes start at 15 through 60 ms
    # in 5 ms increments and end 10 ms later. The echo stays at 75 ms.
    sequences = [
        dr.square_pgse((cos(k * pi / 180), sin(k * pi / 180), 0), 0.01, gap / 1000,
                       gradient_strength=0.3, TE=0.075)
        for k in range(180) for gap in range(15, 61, 5)
    ]
    needs = dr.walk_needs(sequences)
    assert needs.length_s == F(75, 1000)
    assert needs.cut_points.edges_s == tuple(F(t, 1000) for t in (0, 10, *range(15, 71, 5)))
    assert needs.cut_points.instants_s == (F(0),)
    assert needs.cut_points.common_interval_s == F(5, 1000)
    assert needs.cut_points.gradient_t_per_m_max == pytest.approx(0.3)


def test_square_gradient_ladder_keeps_its_echo_padding():
    # The ends (in ms) of the second lobes are 2.5 ms after each onset.
    # The last lobe ends at 82.5 ms, with 17.5 ms still needed to the echo.
    sequences = [dr.square_pgse((1, 0, 0), 0.0025, gap / 1000, gradient_strength=k * 0.08, TE=0.1)
                 for k in range(16) for gap in (10, 15, 20, 30, 40, 50, 60, 80)]
    expected_half_ms = (0, 5, 20, 25, 30, 35, 40, 45, 60, 65, 80, 85, 100, 105, 120, 125, 160, 165)
    needs = dr.walk_needs(sequences)
    assert needs.length_s == F(1, 10)
    assert needs.cut_points.edges_s == tuple(F(t, 2000) for t in expected_half_ms)
    assert needs.cut_points.instants_s == (F(0),)
    assert needs.cut_points.common_interval_s == F(1, 400)
    assert needs.cut_points.gradient_t_per_m_max == pytest.approx(1.2)


def test_exact_times_merge_and_a_fine_common_clock_is_returned():
    a = dr.ideal_pgse((1, 0, 0), 0.1 + 0.2, bvalue=1e8)
    b = dr.ideal_pgse((0, 1, 0), "0.3", bvalue=1e8)
    c = dr.ideal_pgse((1, 0, 0), "1/30000001", bvalue=1e8)
    needs = dr.walk_needs([a, b, c])
    assert needs.cut_points.instants_s == (F(0), F(1, 30000001), F(3, 10))
    assert needs.cut_points.common_interval_s == F(1, 300000010)


def test_off_grid_and_mixed_sequences_name_the_offending_inputs():
    bad = dr.ideal_pgse((1, 0, 0), "1/30", bvalue=1e8)
    bad["pulses"][1]["time_s"] = 1 / 30
    with pytest.raises(ValueError, match=r"sequences\[0\].*position_integral_time_grid.*pulses\[1\].time_s"):
        dr.walk_needs([bad])
    played = dr.pgse((1, 0, 0), 0.01, 0.02, gradient_strengths=0.05)
    with pytest.raises(ValueError, match=r"walk_needs_mixed_pulses: idealised \[\(0, 'ideal'\)\], played \[\(1, 'pgse'\)\]"):
        dr.walk_needs([bad, played])


def test_scanner_needs_measure_the_played_axes_and_off_steps():
    played = np.array([[0.125, 0.25, 0], [0, -0.125, 0], [0.25, 0, 0], [0.5, 0, 0]])
    imposed = np.broadcast_to(np.array([1.0, 2.0, 3.0]), (1, 4, 3))
    sequence = dr.ScannerSequence(G=played + imposed, imposed_gradient=imposed, dt=0.001, readout=(2,))
    needs = dr.walk_needs([sequence])
    assert needs.length_s == 0.002
    assert needs.cut_points is None
    assert needs.scanner == dr.PlayedLimits(0.5, 500.0)
    sequence.check_slew(needs.scanner.slew_max)
    with pytest.raises(ValueError, match="above the slew limit"):
        sequence.check_slew(needs.scanner.slew_max - 1)
    prepared = replace(sequence, timing=SequenceTiming(0, 0, 0, t_prep=0.001))
    assert dr.walk_needs([prepared]).length_s == 0.003
    named = replace(sequence, scanner="connectom")
    assert dr.walk_needs([named, named]).scanner == "connectom"
    assert dr.walk_needs([named, sequence]).scanner == needs.scanner
    assert dr.walk_needs([named, replace(named, scanner="prisma")]).scanner == needs.scanner


@pytest.mark.parametrize("direction", [(1.0, 0, 0), (0, 0, 1.0)])
def test_diameter_scaling_preserves_the_exact_cylinder_signal(direction):
    def exact(sequence, diameter):
        pulse, second = sequence["pulses"]
        qx, _, qz = pulse["moment_rad_per_m"]
        diffusion_time = float(F(second["time_s"]) - F(pulse["time_s"]))
        # Axial diffusion is exactly Gaussian. Transversely the disk form factor
        # is exact at equilibrium. The Neumann spectral gap is (1.841/R)^2,
        # so the first correction here is below exp(-500) at either diameter.
        x, weights = np.polynomial.legendre.leggauss(128)
        theta = x * pi / 2
        disk = np.sum(weights * np.cos(qx * diameter / 2 * np.sin(theta)) * np.cos(theta)**2)
        return disk**2 * exp(-2e-9 * diffusion_time * qz**2)

    original = dr.ideal_pgse(direction, 1.0, bvalue=1e11)
    diameters = [4e-6, 7e-6]
    scaled = dr.scaled_sequences([original], diameters, 5e-6)
    assert dr.walk_needs(chain.from_iterable(scaled)).cut_points.instants_s == (F(0), F(25, 49), F(25, 16))
    for (sequence,), d in zip(scaled, diameters, strict=True):
        assert exact(sequence, 5e-6) == pytest.approx(exact(original, d), rel=1e-12, abs=1e-90)


def test_scaled_gradients_and_rf_follow_the_same_clock():
    pgse = dr.pgse((1, 0, 0), 0.01, 0.02, gradient_strengths=0.0625, n_t=251)
    square = dr.square_pgse((1, 0, 0), 0.01, 0.02, gradient_strength=0.0625, TE=0.04)
    ratio = 2
    ((played, ideal),) = dr.scaled_sequences([pgse, square], [8e-6], 4e-6)
    np.testing.assert_array_equal(played.G, pgse.G * 8)
    np.testing.assert_allclose(played.b(), pgse.b(), rtol=1e-12)
    assert played.dt == pgse.dt / 4
    assert [rf.t_s for rf in played.rf] == [rf.t_s / 4 for rf in pgse.rf]
    assert dr.walk_needs([ideal]).cut_points.edges_s == (F(0), F(1, 400), F(1, 200), F(3, 400))
    assert dr.walk_needs([ideal]).cut_points.gradient_t_per_m_max == 0.0625 * ratio**3


def test_small_walk_serves_its_needs_and_refuses_a_later_echo():
    module = maker()
    sequence = dr.ideal_pgse((1, 0, 0), 0.001, bvalue=1e8)
    needs = dr.walk_needs([sequence])
    cuts = needs.cut_points
    diffusivity, count, seed = 2e-9, 512, 46
    starts = np.zeros((count, 3))
    rng = np.random.default_rng(seed)
    declared = module._declare([("instant", t, None) for t in cuts.instants_s])
    arrays = {"comp_static": np.zeros(count, dtype=np.int8), "position_start": starts.astype(np.float32)}
    entries = []
    position = starts.copy()
    last = F(0)
    for entry, t in zip(declared, cuts.instants_s, strict=True):
        if t != 0:
            position += rng.normal(0, np.sqrt(2 * diffusivity * float(t - last)), position.shape)
        item, coded = module._entry_meta(entry, None if t == 0 else position, "0", seed)
        entries.append(item)
        arrays.update(coded)
        last = t
    step = cuts.common_interval_s
    steps = int(needs.length_s / step)
    record, roundoff = module._record(entries, 0, needs.length_s, step, steps, F(str(diffusivity)), declared)
    record.update(q_rad_per_m_max=cuts.q_rad_per_m_max, gradient_t_per_m_max=cuts.gradient_t_per_m_max)
    wp = {"T_max": float(needs.length_s), "diffusivity": diffusivity, "seed": seed, "first_walker": 0,
          "n_walkers": count, "block": {"h": float(step), "n_blocks": steps}, "position_integrals": record}
    substrate = module._substrate(module._pools([(0, "water", diffusivity, 1.0)]), 1e-4, "Free diffusion")
    pack = dr.ReplayPack(arrays, module._meta("free", substrate, wp, record, roundoff, {0: count}, "exact instants"))
    assert pack.replay(sequence)[0] == pytest.approx(exp(-1e8 * diffusivity), abs=0.035)
    with pytest.raises(ValueError, match="position_integral_window"):
        pack.replay({**sequence, "echo_s": "1/500"})


def test_ideal_pulse_planning_documentation():
    doc = Path(__file__).resolve().parents[1] / "docs" / "ideal-pulses.md"
    result = doctest.testfile(str(doc), module_relative=False)
    assert result.failed == 0
    assert result.attempted == 6
