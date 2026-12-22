"""The Bloch route's longitudinal model, as its docstring states it: ``M_z`` decays by ``exp(-t / T1)`` and does not
recover toward equilibrium. An ideal 90-180 spin echo reads the same as a propagator that recovers; a stimulated
echo's recall and a repeated excitation train do not, so a schedule where a later pulse can tip the regrown
longitudinal magnetisation back into the read is REFUSED by name (``bloch_longitudinal_recovery``) while the
tissue states a finite T1 -- whether or not any pulse carries a preparation label. The served cases (a single
excitation, later pulses that are all half turns, no interval after a pulse, no finite T1) are pinned here too,
with the exact values both models give on them. A change to the model changes these tests and the docstring
together."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.acquisition.rf import B1Pulse, RFEvent
from dmipy_replay.replay.bloch import BlochRefusal, _bloch_timeline, replay_bloch
from dmipy_replay.sequences import gre, inversion_recovery, saturation_recovery

H, T1, T2 = 1e-4, 1.0, 0.08


def _rot(flip_deg, axis_deg):
    f, a = np.deg2rad(flip_deg), np.deg2rad(axis_deg)
    u = np.array([np.cos(a), np.sin(a), 0.0])
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + np.sin(f) * K + (1 - np.cos(f)) * K @ K


def _closed_form(pulses, T, recover):
    """``Mx + i My`` at ``T`` of one spin under hard ``pulses`` ``[(t, flip, axis), ...]``, relaxing between them, with
    or without recovery toward equilibrium."""
    M, t = np.array([0.0, 0.0, 1.0]), 0.0
    def free(M, d):
        e1, e2 = np.exp(-d / T1), np.exp(-d / T2)
        return np.array([M[0] * e2, M[1] * e2, M[2] * e1 + ((1.0 - e1) if recover else 0.0)])
    for ts, f, ax in pulses:
        M = _rot(f, ax) @ free(M, ts - t); t = ts
    M = free(M, T - t)
    return M[0] + 1j * M[1]


def _bloch(pulses, T, **kw):
    n_t = int(round(T / H)) + 1
    rf = [RFEvent(ts, f, "Mz→Mxy", axis_deg=ax) for ts, f, ax in pulses]
    return replay_bloch(np.zeros((4, n_t, 3), np.float32), H, np.zeros((1, n_t, 3)), H, rf, T1=T1, T2=T2, **kw)


def test_a_walker_below_equilibrium_decays_and_does_not_recover():
    M_init = np.zeros((1, 3, 4)); M_init[0, 0] = 0.4; M_init[0, 2] = 0.3
    M, _ = _bloch([], 0.05, M_init=M_init, return_state=True)
    np.testing.assert_allclose(M[0, 2], 0.3 * np.exp(-0.05 / T1), rtol=1e-12)
    np.testing.assert_allclose(M[0, 0], 0.4 * np.exp(-0.05 / T2), rtol=1e-12)


SPIN_ECHO = ([(0.0, 90.0, 90.0), (0.025, 180.0, 0.0)], 0.05)
STIMULATED = ([(0.0, 90.0, 0.0), (0.005, 90.0, 0.0), (0.015, 90.0, 0.0)], 0.02)
TRAIN = ([(k * 0.1, 60.0, 0.0) for k in range(20)], 1.901)


def test_an_ideal_spin_echo_is_exact_under_the_model():
    s = complex(_bloch(*SPIN_ECHO)[0])
    assert abs(s - _closed_form(*SPIN_ECHO, recover=True)) <= 1e-12


@pytest.mark.parametrize("read,omitted", [(STIMULATED, 1.08e-2), (TRAIN, 1.0)])
def test_a_pulse_that_tips_regrown_magnetisation_back_is_refused_by_name(read, omitted):
    """A later pulse that tips the regrown longitudinal magnetisation back into the read is outside the
    decay-only model, so the schedule is REFUSED by name rather than served silently wrong -- whether or not
    any pulse carries a preparation label. The closed forms state what the two models read on it: the
    decay-only answer the route would have given, and the recovering one, whose relative difference
    (``omitted``) is the error the refusal prevents."""
    with pytest.raises(BlochRefusal, match=r"^bloch_longitudinal_recovery: ") as exc:
        _bloch(*read)
    assert exc.value.name == "bloch_longitudinal_recovery"
    decay = _closed_form(*read, recover=False)
    ref = _closed_form(*read, recover=True)
    assert abs(decay - ref) / abs(ref) == pytest.approx(omitted, rel=1e-2)


# ── the named refusal ──────────────────────────────────────────────────────────────────────────────────────────

RECOVERY_T1, RECOVERY_T2 = 0.8, 0.09


def _replay_sequence(seq, **kw):
    """Replay a built sequence on its own grid through the vector-Bloch route, on static walkers."""
    n_t = seq.G.shape[1]
    traj = np.zeros((4, n_t, 3), np.float32)
    return replay_bloch(traj, seq.dt, seq.G, seq.dt, seq.rf, **kw)


def _refused():
    return pytest.raises(BlochRefusal, match=r"^bloch_longitudinal_recovery: ")


def test_an_inversion_recovery_with_a_finite_t1_is_refused_by_name():
    seq = inversion_recovery(0.5, TE=0.003, dt=H)
    with _refused() as exc:
        _replay_sequence(seq, T1=RECOVERY_T1, T2=RECOVERY_T2)
    assert exc.value.name == "bloch_longitudinal_recovery"


def test_a_saturation_recovery_with_a_finite_t1_is_refused_by_name():
    seq = saturation_recovery(0.3, TE=0.003, dt=H, crusher_duration=0.05, crusher_cycles=4.0)
    with _refused():
        _replay_sequence(seq, T1=RECOVERY_T1, T2=RECOVERY_T2)



def test_vfa_spgr_with_a_finite_t1_is_refused_by_name():
    protocol = dr.vfa_spgr([5, 15], 0.01, 0.003, dt=H, n_dummy=2, crusher_duration=0.002, crusher_cycles=2)
    for seq in protocol:
        with _refused() as exc:
            _replay_sequence(seq, T1=RECOVERY_T1, T2=RECOVERY_T2)
        assert exc.value.name == "bloch_longitudinal_recovery"
        assert np.all(np.isfinite(_replay_sequence(seq, T1=np.inf, T2=RECOVERY_T2)))


def test_a_finite_pulse_preparation_is_refused_by_name():
    """The interval runs from the END of a finite preparation pulse to the next pulse."""
    pulse = B1Pulse.adiabatic_hs(0.008, H, peak_b1=22e-6)
    seq = inversion_recovery(0.16, TE=0.003, dt=H, pulse=pulse)
    with _refused():
        _replay_sequence(seq, T1=RECOVERY_T1, T2=RECOVERY_T2)


def test_a_per_pool_finite_t1_is_refused_by_name():
    """The pack route states T1 per pool (``T1_per_comp`` with the pieces' occupancies); the refusal reads it."""
    seq = inversion_recovery(0.5, TE=0.003, dt=H)
    n_t = seq.G.shape[1]
    n_p = _bloch_timeline(seq.rf, n_t, seq.dt)[0].shape[0] - 1
    comp = np.ones((4, n_p, 1))                                     # every walker in the one pool, every piece
    traj = np.zeros((4, n_t, 3), np.float32)
    with _refused():
        replay_bloch(traj, seq.dt, seq.G, seq.dt, seq.rf, comp_traj=comp,
                     T1_per_comp=[RECOVERY_T1], T2_per_comp=[RECOVERY_T2])


@pytest.mark.parametrize("family", ["inversion_recovery", "vfa_spgr"])
def test_the_pack_route_refuses_the_same_sequence_by_name(family):
    """``ReplayPack.replay_bloch`` resolves the tissue's T1 per pool and reaches the one shared terms."""
    fixture = Path(__file__).parent / "data" / "cylinder.rpk"
    assert sha256(fixture.read_bytes()).hexdigest() == "c7370ac806261324db3601d6e4622eb87b78a7761f5581ae50446a344f4508a4"
    p = dr.read_rpk(fixture, allow_uncertified=True)
    if family == "vfa_spgr":
        seq, = dr.vfa_spgr([12], 0.01, 0.004, dt=H, n_dummy=2, crusher_duration=0.003, crusher_cycles=1)
    else:
        seq = inversion_recovery(0.02, TE=0.004, dt=H)
    tissue = dr.Tissue(T1={"extra": 1.0, "intra": RECOVERY_T1}, T2={"extra": 0.1, "intra": RECOVERY_T2})
    with _refused():
        p.replay_bloch(seq, tissue=tissue)


def test_a_window_inside_the_recovery_interval_is_refused():
    """The pack route replays window by window (``t0``); a window inside the interval still omits regrowth."""
    seq = inversion_recovery(0.5, TE=0.003, dt=H)
    n_t = seq.G.shape[1]
    traj = np.zeros((4, n_t, 3), np.float32)
    with _refused():
        replay_bloch(traj, seq.dt, seq.G, seq.dt, seq.rf, T1=RECOVERY_T1, T2=RECOVERY_T2, t0=0.25)


# ── the served cases ───────────────────────────────────────────────────────────────────────────────────────────

def test_a_preparation_with_no_recovery_interval_is_served():
    """TI = 0: the excitation follows the preparation at once, and both models read the same."""
    seq = inversion_recovery(0.0, TE=0.003, dt=H)
    s = complex(_replay_sequence(seq, T1=T1, T2=T2)[0])
    pulses = [(e.t_s, e.flip_deg, e.axis_deg) for e in seq.rf]
    T = (seq.G.shape[1] - 1) * seq.dt
    assert abs(s - _closed_form(pulses, T, recover=True)) <= 1e-12
    assert abs(s - _closed_form(pulses, T, recover=False)) <= 1e-12   # no interval: nothing regrows


def test_a_finite_preparation_with_no_recovery_interval_is_served():
    pulse = B1Pulse.adiabatic_hs(0.008, H, peak_b1=22e-6)
    seq = inversion_recovery(0.0, TE=0.003, dt=H, pulse=pulse)
    s = _replay_sequence(seq, T1=RECOVERY_T1, T2=RECOVERY_T2)
    assert np.all(np.isfinite(s))


@pytest.mark.parametrize("t1", [None, np.inf])
def test_a_preparation_with_no_finite_t1_is_served(t1):
    """No finite T1 means ``E1`` = 1: nothing decays and nothing regrows, so the model is exact."""
    seq = inversion_recovery(0.5, TE=0.003, dt=H)
    s = _replay_sequence(seq, T1=t1, T2=RECOVERY_T2)
    assert np.all(np.isfinite(s))


def test_a_window_after_the_recovery_interval_is_served():
    """A window that starts after the next pulse holds no part of the preparation's interval."""
    seq = inversion_recovery(0.5, TE=0.003, dt=H)
    n_t = seq.G.shape[1]
    traj = np.zeros((4, n_t, 3), np.float32)
    s = replay_bloch(traj, seq.dt, seq.G, seq.dt, seq.rf, T1=RECOVERY_T1, T2=RECOVERY_T2, t0=0.6)
    assert np.all(np.isfinite(s))


def test_a_sequence_without_a_preparation_is_served():
    seq = gre(0.006)
    s = _replay_sequence(seq, T1=RECOVERY_T1, T2=RECOVERY_T2)
    assert np.all(np.isfinite(s))


def test_a_single_excitation_is_served_with_its_exact_decay():
    """One 90° excitation and a read 20 ms later, T2 = 80 ms: the decay-only model is exact, and the value
    is the closed form -i exp(-20/80) (a later pulse that could tip regrown magnetisation back is what the
    refusal above catches; a single excitation has none)."""
    s = complex(_bloch([(0.0, 90.0, 0.0)], 0.02)[0])
    assert abs(s - (-1j * np.exp(-0.02 / T2))) <= 1e-13       # the propagator against the closed form
    assert abs(s - (-0.7788007830714103j)) <= 1e-15          # the pinned value
