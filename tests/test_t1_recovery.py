"""Recovery preparations checked with equilibrium Bloch propagation and closed-form Mz."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_analytic.constants import GAMMA
from dmipy_replay.acquisition.rf import bloch_simulate
from dmipy_replay.acquisition.rf import role_of
from dmipy_replay.replay.bloch import _build_crusher
from dmipy_replay.sequences import gre, instantaneous

DT = 1e-4
TE = 0.003
T1 = 0.8
T2 = 0.09


def _play_rf(event, state, df_hz, T1, T2):
    if event.is_hard:
        pulse = dr.B1Pulse.hard(event.flip_deg, DT, DT, phase_deg=event.axis_deg)
        mxy, mz = bloch_simulate(pulse, M0=state, df_hz=np.zeros_like(df_hz))
    else:
        n = round(event.duration_s / DT)
        flips, axes = event.flip_split(n)
        pulse = dr.B1Pulse.from_samples(flips * np.exp(1j * axes) / (GAMMA * DT), DT)
        mxy, mz = bloch_simulate(pulse, M0=state, df_hz=df_hz, T1=T1, T2=T2)
    return np.array([mxy.real, mxy.imag, mz])


def _free(state, steps, df_hz, T1, T2):
    pulse = dr.B1Pulse.from_samples(np.zeros(steps), DT)
    return bloch_simulate(pulse, M0=state, df_hz=df_hz, T1=T1, T2=T2)


def _play(seq, df_hz=0.0, T1=T1):
    """Drive the scheduled events with the recovering single-pulse solver."""
    prep, excitation = seq.rf
    assert prep.window[0] == pytest.approx(0.0)
    state = _play_rf(prep, None, df_hz, T1, T2)
    recovery_steps = round((excitation.t_s - prep.window[1]) / seq.dt)
    mxy, mz = _free(state, recovery_steps, df_hz, T1, T2)
    if seq.crusher is not None:
        rate, _ = _build_crusher(seq.crusher, seq.dt, seq.n_t)
        voxel_positions = (np.arange(32) + 0.5) / 32
        mxy = mxy * np.exp(1j * rate.sum() * voxel_positions)
        mz = np.broadcast_to(mz, mxy.shape)
        df_hz = np.broadcast_to(df_hz, mxy.shape)
    tipped = _play_rf(excitation, np.array([mxy.real, mxy.imag, mz]), df_hz, T1, T2)
    echo_steps = seq.readout[0] - round(excitation.t_s / seq.dt)
    signal, _ = _free(tipped, echo_steps, df_hz, T1, T2)
    return mxy, mz, signal


@pytest.mark.parametrize("TI", [0.0, 0.12, 0.5545, 1.2])
def test_perfect_inversion_recovers_with_the_signed_closed_form(TI):
    seq = dr.inversion_recovery(TI, TE=TE, dt=DT)
    _, mz, signal = _play(seq)
    expected = 1.0 - 2.0 * np.exp(-TI / T1)
    np.testing.assert_allclose(mz, expected, rtol=0, atol=3e-12)
    np.testing.assert_allclose(signal, -1j * expected * np.exp(-TE / T2), rtol=0, atol=3e-12)


def test_adiabatic_inversion_retains_the_sampled_waveform_and_bloch_recovery():
    pulse = dr.B1Pulse.adiabatic_hs(0.008, DT, peak_b1=22e-6)
    TI = 0.16
    offsets = np.array([-180.0, 0.0, 230.0])
    seq = dr.inversion_recovery(TI, TE=TE, dt=DT, pulse=pulse)
    prep, excitation = seq.rf
    assert prep.envelope is pulse
    assert prep.window == pytest.approx((0.0, pulse.duration))
    assert excitation.t_s == pytest.approx(pulse.duration + TI)
    _, prepared_mz = bloch_simulate(pulse, df_hz=offsets, T1=T1, T2=T2)
    _, mz, _ = _play(seq, df_hz=offsets)
    expected = 1.0 + (prepared_mz - 1.0) * np.exp(-TI / T1)
    np.testing.assert_allclose(mz, expected, rtol=0, atol=3e-12)


@pytest.mark.parametrize("TS", [0.004, 0.12, 1.2])
def test_spoiled_saturation_recovers_from_zero_with_the_closed_form(TS):
    seq = dr.saturation_recovery(TS, TE=TE, dt=DT, crusher_duration=0.004, crusher_cycles=2)
    transverse, mz, signal = _play(seq)
    expected = 1.0 - np.exp(-TS / T1)
    window, = seq.crusher["windows_s"]
    assert window == pytest.approx((0.0, 0.004))
    assert abs(transverse.mean()) < 1e-15
    np.testing.assert_allclose(mz, expected, rtol=0, atol=3e-12)
    np.testing.assert_allclose(signal.mean(), -1j * expected * np.exp(-TE / T2), rtol=0, atol=3e-12)


def test_recovery_preparation_leaves_the_gre_readout_gate_and_grid_intact():
    from dmipy_replay.sequences import inversion_recovery

    seq = inversion_recovery(0.12, TE=TE, dt=DT)
    readout = gre(TE, n_t=round(TE / DT) + 1)
    offset = round(0.12 / DT)
    assert seq.rf[1:] == tuple(readout.rf.shifted(offset * DT))
    assert seq.readout == (offset + readout.readout[0],)
    assert seq.encoding.TE[0] == pytest.approx(seq.T)
    assert seq.rf.n_refocusing == 0
    assert seq.rf.gate_integral(seq.T) == pytest.approx(TE)
    np.testing.assert_array_equal(seq.effective_gate[:offset], 0)
    np.testing.assert_array_equal(seq.effective_gate[offset:], readout.effective_gate)
    assert instantaneous(seq).rf == seq.rf


def test_finite_saturation_uses_the_rectangular_pulse_and_spoils_after_it():
    pulse = dr.B1Pulse.hard(90, 0.002, DT)
    seq = dr.saturation_recovery(0.12, TE=TE, dt=DT, pulse=pulse,
                                 crusher_duration=0.004, crusher_cycles=2)
    assert seq.rf[0].envelope is pulse
    assert seq.crusher["windows_s"][0] == pytest.approx((pulse.duration, pulse.duration + 0.004))
    assert seq.rf[1].t_s == pytest.approx(pulse.duration + 0.12)
    transverse, mz, _ = _play(seq, T1=np.inf)
    assert abs(transverse.mean()) < 1e-15
    _, prepared_mz = bloch_simulate(pulse, T2=T2)
    np.testing.assert_allclose(mz, prepared_mz[0], rtol=0, atol=1e-14)
    assert seq.rf.gate_integral(seq.T) == pytest.approx(TE)


@pytest.mark.parametrize("TI,TE_,dt,name", [
    (-DT, TE, DT, "TI"), (0.25 * DT, TE, DT, "TI"), (np.nan, TE, DT, "TI"),
    (10.000004, TE, DT, "TI"),
    (0.12, 0.0, DT, "TE"), (0.12, TE, 0.0, "dt"), (0.12, TE + 0.5 * DT, DT, "TE"),
])
def test_inversion_refuses_invalid_or_off_grid_timing(TI, TE_, dt, name):
    with pytest.raises(ValueError, match=name):
        dr.inversion_recovery(TI, TE=TE_, dt=dt)


@pytest.mark.parametrize("TS,duration,cycles,name", [
    (0.003, 0.004, 2, "crusher_duration"), (0.12, 0.0, 2, "crusher_duration"),
    (0.12, 0.00405, 2, "crusher_duration"), (0.12, 0.004, 0, "crusher_cycles"),
    (0.12, 0.004, np.inf, "crusher_cycles"),
])
def test_saturation_refuses_an_invalid_crusher(TS, duration, cycles, name):
    with pytest.raises(ValueError, match=name):
        dr.saturation_recovery(TS, TE=TE, dt=DT, crusher_duration=duration, crusher_cycles=cycles)


def _spgr_echo(seq, t1):
    """TIMING AND IDEAL-MODEL ORACLE, not a check of the emitted train's spoiling: it tracks Mz alone and discards
    the transverse magnetisation at each crusher end by assumption. It verifies the pulse times, flips and
    recovery intervals against the closed form; the spoiling itself is tested below on the emitted train."""
    mz = 1.0
    previous = 0.0
    for pulse, (_, spoil_end) in zip(seq.rf[:-1], seq.crusher["windows_s"], strict=True):
        mz = 1.0 + (mz - 1.0) * np.exp(-(pulse.t_s - previous) / t1)
        mz *= np.cos(np.deg2rad(pulse.flip_deg))
        mz = 1.0 + (mz - 1.0) * np.exp(-(spoil_end - pulse.t_s) / t1)
        previous = spoil_end
    excite = seq.rf[-1]
    mz = 1.0 + (mz - 1.0) * np.exp(-(excite.t_s - previous) / t1)
    te = seq.readout[0] * seq.dt - excite.t_s
    return mz * np.sin(np.deg2rad(excite.flip_deg)) * np.exp(-te / T2)


@pytest.mark.parametrize("TR,t1", [(0.01, 0.9), (0.024, 0.45)])
def test_vfa_spgr_timing_oracle_matches_the_ideal_closed_form_and_ernst_angle(TR, t1):
    e1 = np.exp(-TR / t1)
    ernst = np.rad2deg(np.arccos(e1))
    angles = np.array([ernst - 2, ernst, ernst + 2, 45])
    protocol = dr.vfa_spgr(angles, TR, TE, dt=DT, n_dummy=int(np.ceil(25 * t1 / TR)),
                           crusher_duration=0.002, crusher_cycles=2)
    signals = [_spgr_echo(seq, t1) for seq in protocol]
    alpha = np.deg2rad(angles)
    expected = np.sin(alpha) * (1 - e1) / (1 - e1 * np.cos(alpha)) * np.exp(-TE / T2)
    np.testing.assert_allclose(signals, expected, rtol=2e-10, atol=0)
    assert np.argmax(signals) == 1


def test_vfa_spgr_preserves_angle_order_and_composes_gre_with_post_echo_crushers():
    from dmipy_replay.sequences import vfa_spgr

    TR, n_dummy, duration = 0.012, 3, 0.009
    angles = [25, 6, 25, 175]
    protocol = vfa_spgr(angles, TR, TE, dt=DT, n_dummy=n_dummy, crusher_duration=duration, crusher_cycles=2)
    assert isinstance(protocol, dr.Protocol)
    assert protocol.n_meas == len(angles)
    readout = gre(TE, n_t=round(TE / DT) + 1)
    offset = round(n_dummy * TR / DT)
    for i, (seq, angle) in enumerate(zip(protocol, angles, strict=True)):
        np.testing.assert_array_equal(protocol.rows[i], [i])
        assert seq.dt == DT
        assert seq.family == "vfa_spgr"
        assert seq.T == pytest.approx(n_dummy * TR + TE)
        assert [pulse.t_s for pulse in seq.rf] == pytest.approx(np.arange(n_dummy + 1) * TR)
        assert all(pulse.is_hard and pulse.flip_deg == angle for pulse in seq.rf)
        assert [pulse.axis_deg for pulse in seq.rf] == pytest.approx(_zur_phases(n_dummy + 1, 117.0))
        assert seq.rf.n_refocusing == 0
        assert seq.rf[-1].label == "spoiled_read" and role_of(seq.rf[-1]) == role_of(readout.rf[0]) == "excite"
        np.testing.assert_array_equal(seq.rf.sign(np.arange(seq.n_t) * DT), 1)
        assert seq.readout == (offset + readout.readout[0],)
        assert seq.encoding.TE[0] == pytest.approx(seq.T)
        np.testing.assert_array_equal(seq.effective_gate[:offset], 0)
        np.testing.assert_array_equal(seq.effective_gate[offset:], readout.effective_gate)
        np.testing.assert_array_equal(seq.G[:, offset:], readout.G)
        np.testing.assert_array_equal(seq.G[:, :offset], 0)

        windows = seq.crusher["windows_s"]
        np.testing.assert_allclose(windows, [(k * TR + TE, (k + 1) * TR) for k in range(n_dummy)])
        rate, has_crusher = _build_crusher(seq.crusher, DT, seq.n_t)
        assert has_crusher
        voxel_positions = (np.arange(32) + 0.5) / 32
        for start, end in windows:
            winding = rate[round(start / DT):round(end / DT)].sum()
            assert winding == pytest.approx(4 * np.pi)
            assert abs(np.exp(1j * winding * voxel_positions).mean()) < 1e-14


@pytest.mark.parametrize("updates, name", [
    ({"flip_angles_deg": []}, "flip_angles_deg"),
    ({"flip_angles_deg": [[5], [20]]}, "flip_angles_deg"),
    ({"flip_angles_deg": ["invalid"]}, "flip_angles_deg"),
    ({"flip_angles_deg": [0, 20]}, "flip_angles_deg"),
    ({"flip_angles_deg": [np.nan, 20]}, "flip_angles_deg"),
    ({"flip_angles_deg": [181]}, "flip_angles_deg"),
    ({"TR": 0.01205}, "TR"), ({"TR": np.inf}, "TR"), ({"TR": -0.02}, "TR"),
    ({"TE": 0.00305}, "TE"), ({"TE": 0.012}, "TE"), ({"TE": 0}, "TE"),
    ({"dt": 0}, "dt"), ({"n_dummy": 0}, "n_dummy"), ({"n_dummy": 1.5}, "n_dummy"),
    ({"crusher_duration": 0.01}, "crusher_duration"),
    ({"crusher_duration": 0.00205}, "crusher_duration"),
    ({"crusher_cycles": 0}, "crusher_cycles"),
])
def test_vfa_spgr_refuses_invalid_or_off_grid_inputs(updates, name):
    args = dict(flip_angles_deg=[5, 15], TR=0.012, TE=TE, dt=DT, n_dummy=2,
                crusher_duration=0.002, crusher_cycles=2)
    with pytest.raises(ValueError, match=name):
        dr.vfa_spgr(**(args | updates))


def _zur_phases(n, increment_deg):
    """phi_0 = 0, phi_k = phi_(k-1) + k * Phi (mod 360), by recurrence: Zur et al., Magn Reson Med 1991; 21:251."""
    phases = [0.0]
    for k in range(1, n):
        phases.append((phases[-1] + k * increment_deg) % 360.0)
    return phases


def test_vfa_spgr_rf_phase_follows_the_zur_quadratic_schedule():
    args = dict(TR=0.012, TE=TE, dt=DT, n_dummy=6, crusher_duration=0.002, crusher_cycles=2)
    default, = dr.vfa_spgr([20], **args)
    assert [e.axis_deg for e in default.rf] == pytest.approx(_zur_phases(7, 117.0))
    assert [e.axis_deg for e in default.rf][:4] == pytest.approx([0.0, 117.0, 351.0, 117 * 6 % 360.0])
    other, = dr.vfa_spgr([20], rf_phase_increment_deg=50.0, **args)
    assert [e.axis_deg for e in other.rf] == pytest.approx(_zur_phases(7, 50.0))
    plain, = dr.vfa_spgr([20], rf_phase_increment_deg=0.0, **args)
    assert [e.axis_deg for e in plain.rf] == [0.0] * 7
    with pytest.raises(ValueError, match="rf_phase_increment_deg"):
        dr.vfa_spgr([20], rf_phase_increment_deg=np.nan, **args)


@pytest.mark.parametrize("increment", [1e308, -1e308, 117.0 + 360.0 * 1e6, -117.0])
def test_vfa_spgr_rf_phase_increment_is_wrapped_before_accumulating(increment):
    args = dict(TR=0.012, TE=TE, dt=DT, n_dummy=6, crusher_duration=0.002, crusher_cycles=2)
    seq, = dr.vfa_spgr([20], rf_phase_increment_deg=increment, **args)
    axes = [e.axis_deg for e in seq.rf]
    assert np.all(np.isfinite(axes))
    assert axes == pytest.approx(_zur_phases(7, increment % 360.0), abs=1e-6)


# The emitted train through the real replay path (the pack route applies the crusher). The pack's walk is 40 ms, so the
# train is short (7 dummies at TR 5 ms) and T1 is infinite here by choice -- the test targets the TRANSVERSE part:
# the ideal-spoiling prediction at infinite T1 is sin(a) cos(a)^n exp(-TE/T2).
_PACK = Path(__file__).parent / "data" / "cylinder.rpk"
_PACK_SHA256 = "c7370ac806261324db3601d6e4622eb87b78a7761f5581ae50446a344f4508a4"
_TR_SHORT, _TE_SHORT, _N_SHORT = 0.005, 0.002, 7
#: relative tolerance of the RF-spoiled replay against the ideal prediction, for flips up to 10 degrees on this train
#: (measured: 0.4 % at 5 deg, 1.6 % at 10 deg; larger flips leave a transient that a 7-pulse train does not damp)
_REPLAY_RTOL = 0.02


def _replay_short_train(angle, phi):
    assert sha256(_PACK.read_bytes()).hexdigest() == _PACK_SHA256
    pack = dr.read_rpk(_PACK, allow_uncertified=True)
    seq, = dr.vfa_spgr([angle], _TR_SHORT, _TE_SHORT, dt=DT, n_dummy=_N_SHORT, crusher_duration=0.002,
                       crusher_cycles=2, rf_phase_increment_deg=phi)
    tissue = dr.Tissue(T1={"extra": np.inf, "intra": np.inf}, T2={"extra": T2, "intra": T2})
    return abs(complex(np.asarray(pack.replay_bloch(seq, tissue=tissue)).ravel()[0]))


@pytest.mark.parametrize("angle", [5.0, 10.0])
def test_vfa_spgr_emitted_train_replays_to_the_ideal_spoiled_signal_with_rf_spoiling(angle):
    ideal = np.sin(np.deg2rad(angle)) * np.cos(np.deg2rad(angle)) ** _N_SHORT * np.exp(-_TE_SHORT / T2)
    assert _replay_short_train(angle, 117.0) == pytest.approx(ideal, rel=_REPLAY_RTOL)


def test_vfa_spgr_crusher_alone_leaves_coherence_that_rf_spoiling_removes():
    angle = 10.0
    ideal = np.sin(np.deg2rad(angle)) * np.cos(np.deg2rad(angle)) ** _N_SHORT * np.exp(-_TE_SHORT / T2)
    crusher_only = _replay_short_train(angle, 0.0)
    assert abs(crusher_only - ideal) / ideal > 0.10          # measured -12.7 %: the coherence the review reproduced
    assert abs(_replay_short_train(angle, 117.0) - ideal) / ideal < _REPLAY_RTOL


def test_vfa_spgr_two_dummy_crusher_only_train_reproduces_the_unspoiled_reading():
    """The review's direct replay: 60 deg, 2 dummies, TR 12 ms, TE 3 ms, T2 90 ms, infinite T1, two crusher turns."""
    pack = dr.read_rpk(_PACK, allow_uncertified=True)
    seq, = dr.vfa_spgr([60], 0.012, 0.003, dt=DT, n_dummy=2, crusher_duration=0.002, crusher_cycles=2,
                       rf_phase_increment_deg=0.0)
    tissue = dr.Tissue(T1={"extra": np.inf, "intra": np.inf}, T2={"extra": T2, "intra": T2})
    got = abs(complex(np.asarray(pack.replay_bloch(seq, tissue=tissue)).ravel()[0]))
    # 0.129310 before replay_bloch read a readout at its own instant (it read the nearest end of a block, 0.075 per cent off)
    assert got == pytest.approx(0.129213, abs=2e-6)
    assert got < 0.209408 * 0.65                                # complete spoiling reads 0.209408


def _emitted_train_ensemble(seq, t1, cycles=2, n_spins=2000):
    """Independent static ensemble of the EMITTED train: each event's flip and axis, relaxation between events, and the
    declared crusher as a phase ramp over its window (``cycles`` turns, spins spread over one coordinate). Runs
    at finite T1, with the longitudinal part recovering toward 1 as the replay route now does."""
    def rotation(flip, axis):
        u = np.array([np.cos(axis), np.sin(axis), 0.0])
        k = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
        return np.eye(3) + np.sin(flip) * k + (1 - np.cos(flip)) * k @ k

    def relax(m, dt):
        m[:, :2] *= np.exp(-dt / T2)
        m[:, 2] = 1.0 + (m[:, 2] - 1.0) * np.exp(-dt / t1)

    theta = (np.arange(n_spins) + 0.5) / n_spins * 2 * np.pi * cycles
    m = np.zeros((n_spins, 3))
    m[:, 2] = 1.0
    now = 0.0
    windows = list(seq.crusher["windows_s"])
    for k, pulse in enumerate(seq.rf):
        relax(m, pulse.t_s - now)
        m = m @ rotation(np.deg2rad(pulse.flip_deg), np.deg2rad(pulse.axis_deg)).T
        now = pulse.t_s
        if k < len(windows):
            start, end = windows[k]
            relax(m, end - now)
            c, s = np.cos(theta), np.sin(theta)
            m[:, 0], m[:, 1] = m[:, 0] * c - m[:, 1] * s, m[:, 0] * s + m[:, 1] * c
            now = end
    relax(m, seq.readout[0] * seq.dt - now)
    return abs((m[:, 0] + 1j * m[:, 1]).mean())


@pytest.mark.parametrize("angle,rtol", [(5.0, 0.01), (10.0, 0.01), (20.0, 0.035)])
def test_vfa_spgr_emitted_train_reaches_the_finite_t1_closed_form_with_rf_spoiling(angle, rtol):
    """Zur RF spoiling (117 deg) on 500 dummies: within 1 % of the closed form at 5 and 10 deg, 3.5 % at 20 deg (the
    measured residuals: +0.4 %, +0.05 %, -2.5 %). RF spoiling is imperfect at large flips with T2 long against TR; 40 deg
    leaves +12 %, outside this test's range, and the README says so."""
    TR, t1 = 0.012, 0.8
    seq, = dr.vfa_spgr([angle], TR, TE, dt=DT, n_dummy=500, crusher_duration=0.002, crusher_cycles=2)
    e1, a = np.exp(-TR / t1), np.deg2rad(angle)
    closed = np.sin(a) * (1 - e1) / (1 - e1 * np.cos(a)) * np.exp(-TE / T2)
    assert _emitted_train_ensemble(seq, t1) == pytest.approx(closed, rel=rtol)


def test_vfa_spgr_crusher_only_ensemble_misses_the_closed_form():
    """The review's static-ensemble figure: crusher alone, 40 deg, 500 dummies, T1 800 ms reads 0.1084 for 0.0377."""
    TR, t1, a = 0.012, 0.8, np.deg2rad(40.0)
    seq, = dr.vfa_spgr([40], TR, TE, dt=DT, n_dummy=500, crusher_duration=0.002, crusher_cycles=2,
                       rf_phase_increment_deg=0.0)
    e1 = np.exp(-TR / t1)
    closed = np.sin(a) * (1 - e1) / (1 - e1 * np.cos(a)) * np.exp(-TE / T2)
    assert _emitted_train_ensemble(seq, t1) > 2.5 * closed


def test_existing_fexi_flip_175_gradient_signs_are_byte_identical_to_main():
    """The fixture was made on the merge base by ``tests/data/make_fexi_flip175_main.py``; the VFA sign handling must not
    change an existing plain excitation at a flip near 180 degrees (its effective gradient stays negative)."""
    import sys
    data = Path(__file__).parent / "data"
    fixture = data / "fexi_flip175_main.npz"
    assert sha256(fixture.read_bytes()).hexdigest() == "1998dacf068cdda128e886f525284b588e32cf5a0b0b1ef335150977cfcd536d"
    sys.path.insert(0, str(data))
    try:
        import make_fexi_flip175_main as maker
    finally:
        sys.path.remove(str(data))
    built = maker.case()
    with np.load(fixture) as recorded:
        assert set(built) == set(recorded.files)
        for key in built:
            assert built[key].dtype == recorded[key].dtype and built[key].tobytes() == recorded[key].tobytes(), key
        active = np.flatnonzero(np.any(recorded["G"] != 0, axis=(0, 2)))[0]
        assert recorded["effective_G"][0, active, 0] < 0 < recorded["G"][0, active, 0]
