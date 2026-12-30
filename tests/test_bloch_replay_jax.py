"""`replay_bloch_jax` is `replay_bloch` with every feature, to float32 rounding.

The two propagate one operator per step: RF sub-rotations, free precession, transverse wall
attenuation, relaxation. The numpy loop is the reference; the JAX scan takes the same arguments
and must agree on every path a sequence can exercise -- finite and shaped pulses with an
off-resonance carrier, slice-select, per-walker B1+, the MT bound-pool blend, an extra
(susceptibility) phase per step, surface relaxivity, per-compartment relaxation, weights and per-walker echo readout.
"""
import numpy as np
from dmipy_replay.acquisition.rf import B1Pulse, RFEvent
from dmipy_analytic.constants import GAMMA
import pytest

jax = pytest.importorskip("jax")                      # the jax extra

from dmipy_replay.replay.bloch import replay_bloch            # noqa: E402
from dmipy_replay.replay.bloch_jax import replay_bloch_jax    # noqa: E402

DT = 1e-4
N_T, N_W = 120, 64


def _walk(seed=0):
    rng = np.random.default_rng(seed)
    steps = rng.normal(scale=np.sqrt(2 * 2e-9 * DT), size=(N_W, N_T, 3))
    return np.cumsum(steps, axis=1).astype(np.float32)


def _gradient(n_meas=2):
    G = np.zeros((n_meas, N_T, 3))
    G[0, 10:40, 0] = 0.03
    G[0, 70:100, 0] = 0.03                       # physical same-sign lobes: the 180 refocuses
    if n_meas > 1:
        G[1, 10:40, 2] = 0.05
        G[1, 70:100, 2] = 0.05
    return G


def _rf(finite=False):
    """A 90_y then a 180_x; when finite, 8-step pulses, the 90 shaped (a 0.2 / 1.0 / 0.2 envelope) and carried
    at 40 Hz off resonance."""
    dur = 8 * DT if finite else 0.0
    if finite:
        w = np.array([0.2, 1.0, 0.2])
        env = B1Pulse.from_samples(w * (np.pi / 2) / (GAMMA * w.sum() * (dur / 3)), dur / 3)   # a 90 by area
        exc = RFEvent(5 * DT, None, 'Mz→Mxy', axis_deg=90.0, offset_hz=40.0, envelope=env)
    else:
        exc = RFEvent(5 * DT, 90.0, 'Mz→Mxy', axis_deg=90.0)
    return [exc, RFEvent(55 * DT, 180.0, 'refocus', duration_s=dur)]


def _close(a, b, tol=2e-5):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, (a.shape, b.shape)
    assert np.abs(a - b).max() < tol, np.abs(a - b).max()


def test_hard_pulses_relaxation_and_echo_readout():
    traj, G = _walk(), _gradient()
    kw = dict(T2=40e-3, T1=0.8)
    _close(replay_bloch_jax(traj, DT, G, DT, _rf(), **kw), replay_bloch(traj, DT, G, DT, _rf(), **kw))
    echoes = [60, 110, 119]
    _close(replay_bloch_jax(traj, DT, G, DT, _rf(), echo_steps=echoes, **kw),
           replay_bloch(traj, DT, G, DT, _rf(), echo_steps=echoes, **kw))
    per_j = replay_bloch_jax(traj, DT, G, DT, _rf(), echo_steps=echoes, echo_per_walker=True, **kw)
    per_n = replay_bloch(traj, DT, G, DT, _rf(), echo_steps=echoes, echo_per_walker=True, **kw)
    assert per_j.shape == (2, 3, N_W)
    _close(per_j, per_n)
    Mj, sj = replay_bloch_jax(traj, DT, G, DT, _rf(), return_walker_signals=True, **kw)
    Mn, sn = replay_bloch(traj, DT, G, DT, _rf(), return_walker_signals=True, **kw)
    assert Mj.shape == (3, N_W)
    _close(Mj, Mn)
    _close(sj, sn)


def test_finite_shaped_pulses_with_carrier_slice_and_b1_scale():
    traj, G = _walk(1), _gradient()
    rng = np.random.default_rng(1)
    kw = dict(T2=40e-3, b1_scale=rng.uniform(0.8, 1.2, N_W), slice_offsets=rng.uniform(-2e-3, 2e-3, N_W),
              slice_gradient=5e-3)
    j = replay_bloch_jax(traj, DT, G, DT, _rf(finite=True), **kw)
    n = replay_bloch(traj, DT, G, DT, _rf(finite=True), **kw)
    _close(j, n)
    plain = replay_bloch(traj, DT, G, DT, _rf(finite=True), T2=40e-3)
    assert np.abs(n - plain).max() > 1e-3           # the features acted


def test_mt_blend_susceptibility_surface_compartments_and_weights():
    traj, G = _walk(2), _gradient()
    rng = np.random.default_rng(2)
    # the occupancies of every piece of the walk (the 119 blocks; both pulses fall on block ends and cut nothing): the
    # geometric label and the bound fraction held at each block's end, constant over the block, the bound occupancy taken
    # out of the geometric pools' (RPK.md 5.3: f_bound = b, f_g = (1 - b) [comp = g])
    label = (rng.uniform(size=(N_W, N_T)) < 0.4).astype(int)[:, 1:]
    bound = rng.uniform(0, 0.3, (N_W, N_T))[:, 1:]
    comp = np.eye(2)[label] * (1.0 - bound)[:, :, None]
    kw = dict(comp_traj=comp, T2_per_comp=[30e-3, 80e-3], T1_per_comp=[0.6, 1.2],
              bound_frac=bound, T2_bound=12e-6, T1_bound=1.0,
              off_resonance_bound=250.0,
              extra_phase_per_step=rng.normal(scale=0.02, size=(N_W, N_T)),
              dlog_boundary_unit=-rng.exponential(2e-7, (N_W, N_T)), surface_relaxivity=5e-6, D=2e-9,
              weights=rng.uniform(0.5, 1.5, N_W))
    j = replay_bloch_jax(traj, DT, G, DT, _rf(), **kw)
    n = replay_bloch(traj, DT, G, DT, _rf(), **kw)
    _close(j, n)
    plain = replay_bloch(traj, DT, G, DT, _rf(), T2=40e-3)
    assert np.abs(n - plain).max() > 1e-3


def test_both_engines_refuse_an_incomplete_mt_or_surface_spec():
    traj, G = _walk(), _gradient(1)
    for fn in (replay_bloch, replay_bloch_jax):
        with pytest.raises(ValueError, match="T2_bound"):
            fn(traj, DT, G, DT, _rf(), bound_frac=np.zeros((N_W, N_T - 1)))
        with pytest.raises(ValueError, match="D required"):
            fn(traj, DT, G, DT, _rf(), dlog_boundary_unit=np.zeros((N_W, N_T)), surface_relaxivity=1e-6)
        with pytest.raises(ValueError, match="comp_traj"):
            fn(traj, DT, G, DT, _rf(), T2_per_comp=[0.1, 0.2])


def test_measurement_batching_is_invisible_in_the_result():
    """A budget that fits one, two or all six phase tables gives the same signals and echoes."""
    traj, G = _walk(3), np.concatenate([_gradient()] * 3)
    one_table = 4 * N_T * N_W
    ref = replay_bloch(traj, DT, G, DT, _rf(), T2=40e-3, echo_steps=[60, 119], echo_per_walker=True)
    for budget in (1, 2 * one_table, 6 * one_table):
        out = replay_bloch_jax(traj, DT, G, DT, _rf(), T2=40e-3, echo_steps=[60, 119], echo_per_walker=True,
                               phase_table_bytes=budget)
        _close(out, ref)


def test_the_longitudinal_model_is_the_references_recovery_toward_equilibrium():
    """Both backends recover the longitudinal part toward the equilibrium 1 over the walk:
    ``M_z <- 1 + (M_z - 1) exp(-T / T1)`` from the stated ``M_init``, numpy to 1e-12 and the float32 scan to
    its rounding."""
    traj, G = _walk(), np.zeros((1, N_T, 3))
    M_init = np.zeros((1, 3, N_W)); M_init[0, 2] = 0.3
    kw = dict(T2=40e-3, T1=0.8, M_init=M_init, return_state=True)
    Mj, _ = replay_bloch_jax(traj, DT, G, DT, [], **kw)
    Mn, _ = replay_bloch(traj, DT, G, DT, [], **kw)
    T = (N_T - 1) * DT
    expected = 1.0 + (0.3 - 1.0) * np.exp(-T / 0.8)
    np.testing.assert_allclose(np.asarray(Mn)[0, 2], expected, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(Mj)[0, 2], expected, rtol=1e-6)


def test_a_long_recovery_in_short_pieces_keeps_its_digits_in_single_precision():
    """100,000 pieces of 10 us against T1 = 1 s, from zero: the fraction recovered per piece is added to what is there,
    so single precision holds the closed curve; ``Mz E1 + (1 - E1)`` drifts by 3e-4."""
    n_t, h, T1 = 100_001, 1e-5, 1.0
    M, _ = replay_bloch_jax(np.zeros((1, n_t, 3), np.float32), h, np.zeros((1, n_t, 3), np.float32), h, [],
                            T1=T1, T2=0.1, M_init=np.zeros((1, 3, 1)), return_state=True)
    assert abs(M[0, 2, 0] - (1.0 - np.exp(-(n_t - 1) * h / T1))) < 5e-6


@pytest.mark.parametrize("turns", [4, 5, 30])
def test_many_turns_in_one_piece_do_not_lengthen_the_program_and_keep_their_order(turns):
    """A finite pulse that began before the window puts all its earlier turns into the first piece. Written out one after another
    they made a program that XLA did not finish compiling (16 turns: two minutes); the size of the program is what is held
    here, for a test of the time would hang."""
    from dmipy_replay.replay import bloch, bloch_jax

    rng = np.random.default_rng(turns)
    n_p, n_w = 3, 5
    flips, axes = rng.uniform(0.1, 0.5, (2, n_p, turns))
    one, r = np.ones(n_p, np.float32), np.zeros((n_w, n_p, 3), np.float32)
    args = (np.zeros((1, 2, n_p, 3), np.float32), np.tile(np.array([[[0.0], [0.0], [1.0]]], np.float32), (1, 1, n_w)), r, r,
            flips.astype(np.float32), axes.astype(np.float32), np.float32(1.0), np.zeros((n_p, 1), np.float32),
            np.ones((n_p, 1), np.float32), one, one, 0 * one, np.full(n_w, 1.0 / n_w, np.float32))
    scan = bloch_jax._bloch_scan_batch()
    size = len(str(jax.make_jaxpr(lambda *a: scan(*a, echo_idx=None, per_walker=True, recover=False))(*args)))
    assert size < 30000, size                                               # 30 turns written out: far more
    got = np.asarray(scan(*args, echo_idx=None, per_walker=True, recover=False)[0])[0]
    M = np.tile(np.array([[0.0], [0.0], [1.0]]), (1, n_w))
    for i in range(n_p):
        for j in range(turns):
            M = bloch._rf_increment(M, flips[i, j], axes[i, j])
    np.testing.assert_allclose(got, M, rtol=0, atol=3e-6)
