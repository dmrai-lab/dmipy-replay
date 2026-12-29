"""A pulse train the phase route cannot follow, and a pulse whose role nobody states, are refused by name instead of
returning a number (a steady-state train of 60 degree pulses read as one gradient echo)."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from dmipy_analytic.constants import GAMMA

import dmipy_replay as dr
from dmipy_replay.acquisition.rf import RFEvent, RFSchedule
from dmipy_replay.acquisition.scanner_sequence import Prescription, ScannerSequence

EXCITE = "Mz→Mxy"
N, PERIODS = 8, 5                                             # samples a period, periods


@pytest.fixture(scope="module")
def pack():
    return dr.read_rpk(Path(__file__).parent / "data" / "isolated_lumen.rpk", allow_uncertified=True)


def _sequence(pack, pulses, **kw):
    """One lobe at the start of every period, wound across a 10 mm voxel, and ``pulses`` as (period, flip, label)."""
    dt = pack.n_windows * pack.T_window / (N * PERIODS)
    G = np.zeros((1, N * PERIODS + 1, 3))
    G[0, :-1, 0] = np.tile(np.r_[np.ones(N // 2), np.zeros(N // 2)], PERIODS) * 4 * np.pi / (GAMMA * 1e-2 * (N // 2) * dt)
    rf = [RFEvent(k * N * dt, flip, label) for k, flip, label in pulses]
    return ScannerSequence(G=G, dt=dt, rf=rf, readout=(N * PERIODS,), prescription=Prescription(
        voxel_size_m=(1e-2,) * 3, matrix=(1, 1, 1)), **kw)


def _train(flip, label):
    return [(k, flip, label) for k in range(PERIODS)]


def _alternating(pack, first, **kw):
    """Four lobes of alternating sign, no net moment at the readout, a pulse before each: the first period plays none."""
    seq = _sequence(pack, _train(60, EXCITE), **kw)
    lobe = np.abs(seq.G[:, :N])
    return replace(seq, G=np.concatenate([0 * lobe, *(first * (-1) ** k * lobe for k in range(4)), seq.G[:, -1:]], axis=1))


def _spread_over_the_voxel(first, turns, n=100_000):
    """The same train on molecules at rest, evenly over the voxel (hard pulses about x, no relaxation): this test's own."""
    phase = 2 * np.pi * turns * (np.arange(n) + 0.5) / n
    x, y, z = np.zeros(n), np.zeros(n), np.ones(n)
    c, s = np.cos(np.pi / 3), np.sin(np.pi / 3)
    for sign in (0, first, -first, first, -first):
        y, z = y * c - z * s, y * s + z * c
        x, y = x * np.cos(sign * phase) - y * np.sin(sign * phase), x * np.sin(sign * phase) + y * np.cos(sign * phase)
    return abs(np.mean(x + 1j * y))


PHASE_ROUTES = {
    "replay": lambda pack, seq: pack.replay(seq),
    "naive": lambda pack, seq: pack.replay(seq, estimator="naive"),
    "walker_signals": lambda pack, seq: pack.walker_signals(seq),
    "pose": lambda pack, seq: pack.pose_response(seq),
    "study": lambda pack, seq: pack.walker_primitives(seq).signals(None, None),
}


@pytest.mark.parametrize("route", PHASE_ROUTES)
@pytest.mark.parametrize("pulses,name", [
    (_train(60, EXCITE), "rf_pathway_sum"),
    (_train(90, EXCITE), "rf_pathway_sum"),
    (_train(60, ""), "rf_role_unknown"),
    (_train(60, "pulse"), "rf_role_unknown"),
    ([(0, 90, "x")], "rf_role_unknown"),
    ([(0, 60, "")], "rf_role_unknown"),
    ([(0, 90, EXCITE), (1, 60, "")], "rf_role_unknown"),
    ([(0, 90, EXCITE), (1, 90, "recall")], "rf_pathway_sum"),
])
def test_the_phase_route_refuses_what_is_not_one_pathway(pack, route, pulses, name):
    with pytest.raises(ValueError, match=f"^{name}: "):
        PHASE_ROUTES[route](pack, _sequence(pack, pulses))


def test_the_refusal_names_the_pulse_and_the_way_out(pack):
    with pytest.raises(ValueError, match="60 degree pulse 'Mz→Mxy' at .* ms .*replay_bloch"):
        pack.replay(_sequence(pack, _train(60, EXCITE)))
    with pytest.raises(ValueError, match="unknown label 'pulse'.*'Mz→Mxy'"):
        pack.replay_bloch(_sequence(pack, _train(60, "pulse")))


@pytest.mark.parametrize("label", ["pulse", ""])
def test_the_bloch_route_refuses_a_pulse_without_a_role_and_plays_it_with_one(pack, label):
    with pytest.raises(ValueError, match="^rf_role_unknown: "):
        pack.replay_bloch(_sequence(pack, _train(60, label)))
    stated = _sequence(pack, _train(60, EXCITE))
    assert stated.unbalanced and np.isfinite(pack.replay_bloch(stated)).all()


@pytest.mark.parametrize("first", [1, -1])
def test_a_train_whose_lobes_cancel_at_the_readout_is_still_wound_across_the_voxel(pack, first):
    seq = _alternating(pack, first)
    assert not seq.unbalanced
    each = pack.replay_bloch(seq, per_walker=True, complex_signal=True)
    exact, at_one_place = _spread_over_the_voxel(first, 2.0), _spread_over_the_voxel(first, 0.0)
    scatter = np.std(each) / np.sqrt(len(each))
    assert abs(at_one_place - exact) > 10 * scatter, "the test must tell the two apart"
    assert abs(abs(each.mean()) - exact) < 4 * scatter
    np.testing.assert_allclose(pack.replay_bloch(_alternating(pack, first, voxel_scale="declared")), at_one_place, rtol=1e-3)


def test_a_wound_train_without_a_voxel_size_is_refused_and_a_balanced_one_is_not_moved(pack):
    seq = replace(_alternating(pack, 1), prescription=None)
    with pytest.raises(ValueError, match="between two pulses of a train .* no voxel size is declared"):
        pack.replay_bloch(seq)
    pack.replay_bloch(replace(seq, voxel_scale="declared"))
    shares = np.r_[0.1, 0.2, 0.3, 0.4, -0.4, -0.3, -0.2, -0.1][None, :, None]    # a period without a moment, but for the rounding
    balanced = replace(seq, G=np.concatenate([shares * seq.G[:, N:N + 1]] * PERIODS + [seq.G[:, -1:]], axis=1))
    assert not np.any(balanced.wound_between_pulses(balanced.rf))
    np.testing.assert_array_equal(pack.replay_bloch(balanced, complex_signal=True),
                                  pack.replay_bloch(replace(balanced, voxel_scale="declared"), complex_signal=True))


@pytest.mark.parametrize("pulses", [[(0, 90, EXCITE), (2.5, 120, "refocus")], [(0, 90, EXCITE), (1, 60, "store"), (3, 60, "recall")]])
def test_one_pathway_whose_lobes_refocus_is_not_moved(pack, pulses):
    """Its unwanted pathways need a declared crusher, as before."""
    seq = _sequence(pack, pulses)
    G = np.zeros_like(seq.G)
    again = 3 * N + 2
    G[:, 2:4] = G[:, again:again + 2] = seq.G[:, :1]
    seq = replace(seq, G=G)
    assert not seq.unbalanced and np.any(seq.wound_between_pulses(seq.rf))
    np.testing.assert_array_equal(pack.replay_bloch(seq, complex_signal=True),
                                  pack.replay_bloch(replace(seq, voxel_scale="declared"), complex_signal=True))


def test_the_played_gradient_winds_a_stored_period_too(pack):
    seq = _sequence(pack, _train(90, ""))
    assert seq.rf.splitting_pulse is None and not np.all(np.any(seq.G_eff[0, :-1].reshape(PERIODS, N, 3), axis=(1, 2)))
    assert np.all(seq.wound_between_pulses(seq.rf)[0, 1:, 0])


def test_the_moment_between_pulses_that_fall_inside_a_step(pack):
    seq = _alternating(pack, 1)
    rf = RFSchedule(RFEvent((k * N + 2.25) * seq.dt, 60, EXCITE) for k in range(1, 5))
    step = GAMMA * float(seq.G[0, N, 0]) * seq.dt
    np.testing.assert_allclose(seq.wound_between_pulses(rf)[0, :, 0] / step, [2.25, -0.5, 0.5, -0.5, -1.75], rtol=1e-6)


def test_a_role_that_decides_nothing_is_not_asked_for(pack):
    """Without a gradient, or with the voxel's winding declared elsewhere, the label changes no number."""
    for kw, scale in (({}, 0.0), (dict(voxel_scale="declared"), 1.0)):
        read = [_sequence(pack, _train(60, label), **kw) for label in ("pulse", EXCITE)]
        read = [replace(s, G=s.G * scale) for s in read]
        np.testing.assert_array_equal(*[pack.replay_bloch(s, complex_signal=True) for s in read])


@pytest.mark.parametrize("pulses", [
    [(0, 90, "")], [(0, 90, EXCITE)], [(0, 90, "excite")], [(0, 60, EXCITE)], [(0, 60, "excitation")],
    [(0, 90, ""), (2, 180, "")], [(0, 90, EXCITE), (2, 120, "refocus")],
    [(0, 90, EXCITE), (1, 180, "refocus"), (3, 180, "refocus")],
    [(0, 90, EXCITE), (1, 60, "store"), (3, 60, "recall")], [(0, 90, ""), (1, 90, ""), (3, 90, "")],
    [(0, 180, "inversion"), (2, 90, EXCITE)], [(0, 90, EXCITE), (2, 0, "")],
])
def test_one_pathway_is_still_followed(pulses):
    RFSchedule(RFEvent(float(t), flip, label) for t, flip, label in pulses).refuse_pathway_sum()


def test_the_refusal_lists_every_known_role_and_the_builders_use_no_other():
    from dmipy_replay.acquisition import rf
    from dmipy_replay.sequences import bssfp, inversion_recovery, saturation_recovery, vfa_spgr

    with pytest.raises(ValueError) as refused:
        RFSchedule([RFEvent(0.0, 90, "x")]).refuse_unknown_roles()
    assert all(repr(label) in str(refused.value) for label in rf._KNOWN_LABELS)
    spoiler = dict(dt=1e-4, crusher_duration=1e-3, crusher_cycles=4.0)
    for built in (bssfp(5e-3, 40, n_dummy=3), inversion_recovery(0.05, TE=0.01, dt=1e-4),
                  saturation_recovery(0.05, TE=0.01, **spoiler), vfa_spgr([20], 0.01, 2e-3, n_dummy=3, **spoiler)):
        for seq in [built] if isinstance(built, ScannerSequence) else built:
            seq.rf.refuse_unknown_roles()


def test_a_pulse_after_the_readout_is_not_read(pack):
    seq = _sequence(pack, [(0, 90, EXCITE)])
    later = _sequence(pack, [(0, 90, EXCITE), (PERIODS + 1, 60, "pulse")])
    np.testing.assert_array_equal(pack.replay(seq), pack.replay(later))
