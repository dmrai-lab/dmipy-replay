"""A pulse of finite length under a gradient selects a slice of the stated voxel, also where the gradient balances at the readout: against
rotations of single spins written out here."""
import dataclasses
import warnings
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_analytic.constants import GAMMA
from dmipy_replay.acquisition.rf import B1Pulse, RFEvent
from dmipy_replay.acquisition.scanner_sequence import Prescription, ScannerSequence

DATA = Path(__file__).parent / "data"
STEP, N, END, SLICE = 1e-5, 300, 700, 5e-3                                       # s, samples, samples, m


def _envelope():
    t = (np.arange(N) + 0.5) / N - 0.5
    shape = np.sinc(4 * t) * (0.5 + 0.5 * np.cos(2 * np.pi * t))
    return shape * (np.pi / 2) / (GAMMA * STEP * shape.sum())                     # T, 90 degrees in the middle


def _sequence(rephase=1.0, axis=2):
    strength = 2 * np.pi * 4 / (N * STEP) / (GAMMA * SLICE)
    g = np.zeros((1, END + 1, 3))
    g[0, :N, axis] = strength
    g[0, N:N + N // 2, axis] = -strength * rephase
    rf = [RFEvent(N * STEP / 2, 90, "excite", envelope=B1Pulse.from_samples(_envelope(), STEP, flip_deg=90))]
    return ScannerSequence(g, STEP, rf=rf)


def _spins(z, g):
    """``Mx + i My`` of spins at rest at ``z`` after the pulse and the gradient, one rotation a sample."""
    b1, M = np.r_[_envelope(), np.zeros(END - N)], np.tile([[0.0], [0.0], [1.0]], (1, z.size))
    for b, gz in zip(b1, g):
        w = np.stack([np.full(z.size, GAMMA * b), np.zeros(z.size), GAMMA * gz * z])
        size = np.maximum(np.linalg.norm(w, axis=0), 1e-30)
        u, a = w / size, size * STEP
        M = np.cos(a) * M + np.sin(a) * np.cross(u.T, M.T).T + (1 - np.cos(a)) * u * (u * M).sum(0)
    return M[0] + 1j * M[1]


def _placed(seq, size):
    return seq.with_prescription(Prescription(voxel_size_m=(1e-3, 1e-3, size), matrix=(1, 1, 1)))


@pytest.fixture(scope="module")
def pack():
    return dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("size", [5e-3, 20e-3])
def test_the_slice_is_its_share_of_the_voxel(pack, size, backend):
    if backend == "jax":
        pytest.importorskip("jax")
    seq = _sequence()
    assert not seq.unbalanced
    read = pack.replay_bloch(_placed(seq, size), complex_signal=True, per_walker=True, backend=backend, crusher_seed=4)[:, 0]
    place = (np.random.default_rng(5).random((pack.n_walkers, 3)) - 0.5)[:, 2] * size
    want = _spins(place, np.asarray(seq.G, float)[0, :-1, 2])
    assert abs(read.mean() - want.mean()) < 2e-3                               # the walk itself moves a little within the gradient
    assert np.sqrt(np.mean(np.abs(read - want) ** 2)) < 0.02
    if size == 20e-3:
        assert 0.2 < abs(read.mean()) < 0.3                                   # it was 1.00


def test_without_a_gradient_under_the_pulse_or_without_a_voxel_the_read_is_as_it_was(pack):
    seq = _sequence()
    quiet = ScannerSequence(np.zeros_like(seq.G), STEP, rf=seq.rf)
    still = pack.replay_bloch(quiet, complex_signal=True)
    assert pack.replay_bloch(_placed(quiet, 20e-3), complex_signal=True).tobytes() == still.tobytes()
    late = np.zeros_like(seq.G)
    late[0, N:N + 50, 2], late[0, N + 100:N + 150, 2] = 0.005, -0.005             # a balanced pair after the pulse selects nothing
    after = ScannerSequence(late, STEP, rf=seq.rf)
    assert pack.replay_bloch(_placed(after, 20e-3), complex_signal=True).tobytes() == pack.replay_bloch(after, complex_signal=True).tobytes()
    hard = ScannerSequence(seq.G, STEP, rf=[RFEvent((N / 2 + 0.5) * STEP, 90, "excite")])          # between two samples
    both = [pack.replay_bloch(s, complex_signal=True) for s in (hard, _placed(hard, 20e-3))]
    assert both[0].tobytes() == both[1].tobytes()                                # a pulse without length selects nothing


def test_a_slice_nobody_is_placed_in_says_so_by_name(pack):
    seq = _sequence()
    with pytest.warns(UserWarning, match="^slice_read_at_its_middle: .*with_prescription.*voxel_scale='substrate'"):
        whole = pack.replay_bloch(seq, complex_signal=True)
    assert abs(whole[0]) > 0.99
    crushed = dataclasses.replace(_placed(seq, 20e-3), crusher={"windows_s": [(0.0051, 0.0061)], "n_cycles": 1.0})
    with pytest.warns(UserWarning, match="^slice_read_at_its_middle: "):
        pack.replay_bloch(crushed, complex_signal=True)


def test_who_states_the_voxel_or_the_substrate_or_plays_no_slice_hears_nothing(pack):
    seq = _sequence()
    quiet = ScannerSequence(np.zeros_like(seq.G), STEP, rf=seq.rf)
    hard = ScannerSequence(seq.G, STEP, rf=[RFEvent((N / 2 + 0.5) * STEP, 90, "excite")])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for s in (_placed(seq, 20e-3), ScannerSequence(seq.G, STEP, rf=seq.rf, voxel_scale="substrate"), quiet, hard):
            pack.replay_bloch(s, complex_signal=True)
