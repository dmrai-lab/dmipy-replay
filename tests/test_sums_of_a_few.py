"""Many waveforms of one call that are sums of a few: the molecules are multiplied with the few.

What a molecule turns is linear in the waveform. Strengths of one pulse, angles between two blocks or directions in a plane are sums of a few
waveforms, so ``_band_phase`` forms the phases of the few and adds them up. Each sum is held to the rounding its waveform already has."""
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay import orbit
from dmipy_replay.replay import replay as reader

DATA = Path(__file__).parent / "data"
ROUNDING = 2.0 ** -24


def two_blocks(strengths, angles, n=1000, dt=2e-5, out_of_plane=0.0):
    """A pulse pair along x and a second one at an angle to it, each at every strength: sums of four waveforms (two blocks, two axes). The
    pulses are rounded: a flat one is rounded alike at all its samples, and its rounding would be a sum of the same few."""
    def block(first, second, length=137):
        g, pulse = np.zeros(n), np.sin(np.pi * np.arange(length) / (length - 1))
        g[first:first + length], g[second:second + length] = pulse, -pulse
        return g

    one, two = block(11, 303), block(477, 809)
    G = np.array([np.stack([a * one + b * np.cos(t) * two, b * np.sin(t) * two, out_of_plane * (a * one + b * two)], axis=1)
                  for a in strengths for b in strengths for t in np.radians(angles)])
    return dr.ScannerSequence(G=G, dt=dt)


def weights_of(sequence, K=40):
    from dmipy_replay.replay.compression import band_projection

    G = np.asarray(sequence.G, np.float64)
    W = band_projection(G, sequence.dt, (G.shape[1] - 1) * sequence.dt, K)
    return W.reshape(len(G), -1).T


@pytest.fixture
def products(monkeypatch):
    """How many columns the molecules are multiplied with, product by product. The test walks are small, so the search may cost what it likes."""
    monkeypatch.setattr(reader, "_MOLECULES_PER_COLUMN", 1e-3)
    monkeypatch.setattr(reader, "_multiples_of_few", lambda profiles: None)          # its own road, tests/test_multiples_of_few.py
    counted, whole = [], reader._molecules_times

    def counting(seg, weights, **read):
        counted.append(weights.shape[1])
        return whole(seg, weights, **read)

    monkeypatch.setattr(reader, "_molecules_times", counting)
    return counted


def all_columns(monkeypatch):
    monkeypatch.setattr(reader, "_few_columns", lambda *a, **k: None)


@pytest.mark.parametrize("name, estimator", [("cylinder.rpk", "axial-orbit"), ("cylinder.rpk", "naive")])
@pytest.mark.parametrize("out_of_plane", [0.0, 0.37])
def test_a_grid_of_strengths_and_angles_costs_the_molecules_a_few_waveforms(name, estimator, out_of_plane, products, monkeypatch):
    pack = dr.read_rpk(DATA / name, allow_uncertified=True)
    sequence = two_blocks([0.0, 0.11, 0.53, 1.3], [0.0, 41.0, 90.0, 133.0, 180.0], out_of_plane=out_of_plane)
    few = pack.replay(sequence, estimator=estimator, complex_signal=True, tol=None)
    assert sequence.n_meas == 80 and len(products) == 1 and products[0] <= 6
    products.clear()
    all_columns(monkeypatch)
    many = pack.replay(sequence, estimator=estimator, complex_signal=True, tol=None)
    assert products == [240 if estimator == "axial-orbit" else 80]
    assert np.abs(many).min() < 0.9                                   # the gradients do something
    assert few.dtype == many.dtype == np.complex128 and few.estimator == many.estimator == estimator
    np.testing.assert_allclose(few, many, rtol=0, atol=1e-7)
    np.testing.assert_allclose(few.se, many.se, rtol=0, atol=1e-7)
    still = np.flatnonzero(~np.any(np.asarray(sequence.G), axis=(1, 2)))
    assert still.size == 5
    np.testing.assert_array_equal(few[still], many[still])            # without a gradient nothing turns, to the last bit


def test_a_weak_waveform_is_as_exact_as_a_strong_one():
    """Strengths a thousand apart in one call, and a weak waveform whose own second lobe is some 1e-5 of it. Held to the strongest
    waveform that lobe would be lost."""
    grid = np.asarray(two_blocks([0.3, 0.211, 0.083], [0.0, 59.0, 120.0]).G, np.float64)
    weak = 1e-3 * grid
    weak[:, 850:990, 0] += 1e-3 * 1e-5 * 0.3
    sequence = dr.ScannerSequence(G=np.concatenate([grid, weak]), dt=2e-5)
    W = weights_of(sequence)
    basis, sums = reader._few_columns(W, 10 ** 6)
    left = np.linalg.norm(W - basis @ sums, axis=0) / np.linalg.norm(W, axis=0)
    assert basis.shape[1] <= 8 and left.max() <= 1.01 * ROUNDING


def test_a_part_that_is_only_rounding_is_held_to_its_waveform():
    """Across a tilted axis the part along it is zero on paper and rounding in the computer. Held to itself it would be as many waveforms
    as there are rows."""
    sequence = two_blocks([0.07, 0.19, 0.3], [0.0, 30.0, 75.0, 140.0])
    along = np.random.default_rng(4).normal(size=(weights_of(sequence).shape[0], 36))
    across = weights_of(sequence)
    along *= 0.1 * ROUNDING * np.linalg.norm(across, axis=0) / np.linalg.norm(along, axis=0)
    W = np.concatenate([along, across], axis=1)
    basis, sums = reader._few_columns(W, 10 ** 6, parts=2)
    assert basis.shape[1] <= 6
    left = np.linalg.norm(W - basis @ sums, axis=0).reshape(2, -1) / np.linalg.norm(across, axis=0)
    assert left.max() <= 1.01 * ROUNDING
    assert reader._few_columns(W, 10 ** 6, parts=1) is None


def test_gradients_across_a_tilted_cylinder_cost_a_few_waveforms(products):
    """The same gradients and the cylinder turned together: along its axis only the rounding of the turned samples is left."""
    pack = dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)
    flat = two_blocks([0.0, 0.11, 0.53, 1.3], [0.0, 41.0, 90.0, 133.0, 180.0])
    a, b = 0.7, 0.4
    turn = (np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
            @ np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]]))
    tilted = dr.ScannerSequence(G=np.asarray(flat.G, np.float64) @ turn.T, dt=flat.dt)
    straight = pack.replay(flat, complex_signal=True, tol=None)
    products.clear()
    got = pack.replay(tilted, orientation=turn, complex_signal=True, tol=None)
    assert got.estimator == straight.estimator == "axial-orbit" and len(products) == 1 and products[0] <= 8
    np.testing.assert_allclose(got, straight, rtol=0, atol=1e-6)


def test_waveforms_that_are_no_sums_are_read_as_before_to_the_last_bit(products, monkeypatch):
    pack = dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)
    rng = np.random.default_rng(1)
    half = np.repeat(rng.normal(size=(24, 25, 3)), 20, axis=1) * 0.2
    sequence = dr.ScannerSequence(G=np.concatenate([0 * half[:, :1], half, 0 * half[:, :1], -half, 0 * half[:, :1]], axis=1), dt=2e-5)
    own = pack.replay(sequence, complex_signal=True, estimator="naive", tol=None)
    assert products == [24]
    all_columns(monkeypatch)
    np.testing.assert_array_equal(own, pack.replay(sequence, complex_signal=True, estimator="naive", tol=None))


def test_the_search_is_left_where_it_cannot_gain():
    W = np.outer(np.arange(1.0, 60.0), np.arange(1.0, 41.0))
    assert reader._few_columns(W, 10 ** 6)[0].shape == (59, 1)
    assert reader._few_columns(W[:, :15], 10 ** 6) is None            # few waveforms
    assert reader._few_columns(W, 499) is None                        # few molecules
    assert reader._few_columns(np.zeros((59, 40)), 10 ** 6) is None   # no gradient on the axes that are read
    assert reader._few_columns(np.where(W == 1.0, np.nan, W), 10 ** 6) is None


def test_an_average_without_a_phase_is_real_and_the_same_to_the_last_bit():
    rng = np.random.default_rng(8)
    cosine, sine = rng.normal(size=(2, 311, 17)) * 9.0
    still = np.zeros((311, 17))
    real = orbit._axial_average_blocked(still, cosine, sine, None, block=100)
    whole = orbit._axial_average(still, np.hypot(cosine, sine))
    assert real.dtype == np.float64 and not whole.imag.any()
    np.testing.assert_array_equal(real, whole.real)
    field = np.full((311, 1), 0.3)
    np.testing.assert_array_equal(orbit._axial_average_blocked(still, cosine, sine, field), whole * np.exp(0.3j))
