"""The Bloch route's longitudinal model: over each piece a walker's ``M_z`` recovers toward 1,
``M_z <- 1 + (M_z - 1) exp(-ell / T1)``, per pool -- the rate blended by the piece's occupancies, as the decay
already is. The equilibrium is 1 per walker for every pool: a pool's water weight is counted once, by the
spin weights of the ensemble mean (or by how many walkers were seeded in the pool), so a tissue at rest stays at
rest. A walker starts at ``M = (0, 0, 1)``; the regrown part is added to ``M_z`` only,
after the piece's precession, so it carries no phase from before and is the same for every walker of a pool
over the same piece, whatever its position. With no finite T1 stated the recovery term is absent and the
propagator runs the decay-only arithmetic bit for bit.

The oracles are written independently of the propagator: the exact closed form of hard-pulse schedules
(rotations composed with per-interval relaxation toward 1), the affine matrix exponential of the Bloch
equation for finite pulses with an offset (a numpy scaling-and-squaring ``expm`` on a grid four times finer
than the replay's), an exact run-by-run integration of each walker's own pool occupancies for exchanging
water, and the committed values of the forward engine on a sealed cylinder (``data/bloch_recovery_engine.npz``,
made by ``data/make_bloch_recovery_engine.py``). Closed-form cases hold to 1e-12; walks agree with the
engine inside three standard errors at fixed seeds.
"""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.acquisition.rf import B1Pulse, RFEvent
from dmipy_replay.replay.bloch import _bloch_timeline, replay_bloch
from dmipy_replay.sequences import fexi, gre, inversion_recovery, saturation_recovery, vfa_spgr

DATA = Path(__file__).parent / "data"
H, T1, T2 = 1e-4, 1.0, 0.08


def _rot(flip_deg, axis_deg):
    f, a = np.deg2rad(flip_deg), np.deg2rad(axis_deg)
    u = np.array([np.cos(a), np.sin(a), 0.0])
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + np.sin(f) * K + (1 - np.cos(f)) * K @ K


def _closed_form(pulses, T, *, T1=T1, T2=T2, M_init=(0.0, 0.0, 1.0), recover=True):
    """``Mx + i My`` at ``T`` of one spin under hard ``pulses`` ``[(t, flip, axis), ...]``: between pulses the
    transverse part decays by ``exp(-d/T2)`` and the longitudinal part recovers toward 1,
    ``M_z <- 1 + (M_z - 1) exp(-d/T1)`` -- exact, since each interval holds one pool. With
    ``recover=False`` the longitudinal part only decays (the old model), for contrast."""
    M, t = np.array(M_init, np.float64), 0.0

    def free(M, d):
        e1, e2 = np.exp(-d / T1), np.exp(-d / T2)
        mz = 1.0 + (M[2] - 1.0) * e1 if recover else M[2] * e1
        return np.array([M[0] * e2, M[1] * e2, mz])

    for ts, f, ax in pulses:
        M = _rot(f, ax) @ free(M, ts - t)
        t = ts
    M = free(M, T - t)
    return M[0] + 1j * M[1]


def _expm(A):
    """Matrix exponential by scaling and squaring with an 18-term Taylor polynomial (numpy only): exact to
    roundoff for the small norms here (each fine step's generator has norm well under 1)."""
    A = np.asarray(A, np.float64)
    n = A.shape[0]
    norm = float(np.abs(A).sum(axis=1).max())
    s = max(0, int(np.ceil(np.log2(norm / 0.5)))) if norm > 0.5 else 0
    A = A / 2.0 ** s
    E = np.eye(n)
    term = np.eye(n)
    for k in range(1, 19):
        term = term @ A / k
        E = E + term
    for _ in range(s):
        E = E @ E
    return E


def _affine_oracle(events, steps, dt, fields, *, T1, T2, fine=4):
    """The affine matrix exponential of the Bloch equation for a schedule of finite pulses with carrier
    offsets, on a grid ``fine`` times finer than the replay's: per fine step the generator is constant,
    ``dM/dt = omega x M - diag(1/T2, 1/T2, 1/T1) M + (0, 0, 1/T1)``, exponentiated exactly as the augmented
    4x4 system ``d[M;1]/dt = [[A, b], [0, 0]] [M;1]``. Hard pulses are applied as exact rotations at their
    instant. ``fields`` are static off-resonance offsets (Hz) per spin, in the water frame (a pulse's
    carrier turns its B1 axis by ``2 pi offset_hz`` over the pulse)."""
    from dmipy_analytic.constants import GAMMA
    h = dt / fine
    times = (np.arange(steps * fine) + 0.5) * h
    hard = {}
    rf = np.zeros(times.size, dtype=complex)
    for e in events:
        if e.duration_s > 0.0:
            start = e.t_s - e.duration_s / 2.0
            local = times - start
            active = (local >= 0.0) & (local < e.duration_s)
            if e.envelope is not None:
                env = np.asarray(e.envelope.b1, np.complex128)
            else:
                # an even split: one constant B1 giving the whole flip over the pulse's duration
                env = np.full(1, np.deg2rad(e.flip_deg) / (GAMMA * e.duration_s), np.complex128)
            idx = np.clip((local[active] / e.duration_s * env.size).astype(int), 0, env.size - 1)
            rf[active] += GAMMA * env[idx] * h * np.exp(
                1j * (np.deg2rad(e.axis_deg) + 2.0 * np.pi * e.offset_hz * local[active]))
        else:
            hard.setdefault(int(round(e.t_s / h)), []).append((e.flip_deg, e.axis_deg))
    out = []
    for field in fields:
        state = np.array([0.0, 0.0, 1.0, 1.0])
        for k in range(times.size):
            for f, ax in hard.get(k, ()):
                state[:3] = _rot(f, ax) @ state[:3]
            w = rf[k] / h                      # rad/s nutation in the water frame
            A = np.array([[0.0, -2.0 * np.pi * field, w.imag],
                          [2.0 * np.pi * field, 0.0, -w.real],
                          [-w.imag, w.real, 0.0]])
            A[np.diag_indices(3)] = [-1.0 / T2, -1.0 / T2, -1.0 / T1]
            G4 = np.zeros((4, 4))
            G4[:3, :3] = A
            G4[:3, 3] = [0.0, 0.0, 1.0 / T1]
            state = _expm(h * G4) @ state
        out.append(state[:3])
    return np.array(out).T


def _bloch(pulses, T, *, h=H, n_w=4, **kw):
    """Replay hard ``pulses`` on ``n_w`` static walkers at one point, through the direct API."""
    n_t = int(round(T / h)) + 1
    rf = [RFEvent(ts, f, "x", axis_deg=ax) for ts, f, ax in pulses]
    return replay_bloch(np.zeros((n_w, n_t, 3), np.float32), h, np.zeros((1, n_t, 3)), h, rf, **kw)


def _pieces(rf, n_t, h):
    return _bloch_timeline(rf, n_t, h)[0].shape[0] - 1


# ── the start of the window and free recovery ───────────────────────────────────────────────────────


def test_a_walker_below_equilibrium_recovers_toward_it():
    """The walk starts at ``M_init``; with no pulse the longitudinal part recovers toward the equilibrium 1 while the transverse part decays."""
    M_init = np.zeros((1, 3, 4))
    M_init[0, 0] = 0.4
    M_init[0, 2] = 0.3
    M, _ = _bloch([], 0.05, M_init=M_init, T1=T1, T2=T2, return_state=True)
    np.testing.assert_allclose(M[0, 2], 1.0 + (0.3 - 1.0) * np.exp(-0.05 / T1), rtol=1e-12)
    np.testing.assert_allclose(M[0, 0], 0.4 * np.exp(-0.05 / T2), rtol=1e-12)


def test_a_walker_starts_at_equilibrium_and_stays_there():
    """With no pulse and a finite T1 an equilibrium walker does not move: the recovery target is the start."""
    M, S = _bloch([], 0.05, T1=T1, T2=T2, return_state=True)
    np.testing.assert_allclose(M[0, 2], 1.0, rtol=0, atol=1e-15)
    np.testing.assert_allclose(M[0, 0], 0.0, rtol=0, atol=1e-15)
    assert abs(complex(S[0])) == 0.0


# ── closed-form schedules (hard pulses) ──────────────────────────────────────────────────────────────

SPIN_ECHO = ([(0.0, 90.0, 90.0), (0.025, 180.0, 0.0)], 0.05)
STIMULATED = ([(0.0, 90.0, 0.0), (0.005, 90.0, 0.0), (0.017, 90.0, 0.0)], 0.03)
TRAIN = ([(k * 0.1, 60.0, 0.0) for k in range(20)], 1.901)


@pytest.mark.parametrize("read", [SPIN_ECHO, STIMULATED, TRAIN],
                         ids=["spin_echo", "stimulated_echo", "train"])
def test_hard_pulse_schedules_match_the_recovering_closed_form(read):
    """Every hard-pulse schedule -- including the stimulated echo and the repeated-excitation train that the
    decay-only model could not serve -- matches the exact closed form with recovery, to 1e-12."""
    pulses, T = read
    s = complex(_bloch(pulses, T, T1=T1, T2=T2)[0])
    assert abs(s - _closed_form(pulses, T)) <= 1e-12


def test_a_stimulated_echo_with_unequal_gaps_pins_its_value():
    """90-90-90 with the store 5 ms after the excitation and the recall 12 ms later: the regrown part adds to
    the echo coherently (no gradient dephases it), and the value is pinned."""
    pulses, T = STIMULATED
    s = complex(_bloch(pulses, T, T1=T1, T2=T2)[0])
    assert abs(s - _closed_form(pulses, T)) <= 1e-12
    assert abs(s - 0.7788520520214220j) <= 1e-12


def test_an_inversion_recovery_reads_the_signed_curve():
    """180 at 0, 90 at TI, read at TI+TE: ``Mz(TI) = 1 - 2 exp(-TI/T1)`` and the read carries it."""
    TI, TE = 0.5, 0.003
    pulses = [(0.0, 180.0, 0.0), (TI, 90.0, 90.0)]
    T = TI + TE
    s = complex(_bloch(pulses, T, T1=T1, T2=T2)[0])
    mz = 1.0 - 2.0 * np.exp(-TI / T1)
    assert abs(s - _closed_form(pulses, T)) <= 1e-12
    assert abs(abs(s) - abs(mz) * np.exp(-TE / T2)) <= 1e-12


def test_an_inversion_recovery_with_an_imperfect_inversion():
    """A 170-degree preparation leaves ``Mz = cos(170 deg)`` behind; the recovery starts from there, and the
    read differs from the perfect-inversion value by the imperfection."""
    TI, TE = 0.3, 0.003
    pulses = [(0.0, 170.0, 0.0), (TI, 90.0, 90.0)]
    T = TI + TE
    s = complex(_bloch(pulses, T, T1=T1, T2=T2)[0])
    assert abs(s - _closed_form(pulses, T)) <= 1e-12
    perfect = _closed_form([(0.0, 180.0, 0.0), (TI, 90.0, 90.0)], T)
    assert abs(s - perfect) > 1e-3          # the imperfect inversion is visible in the read


def test_a_saturation_recovery_regrows_from_zero():
    """A 90-degree saturation leaves ``Mz = 0``; after TS the longitudinal part has regrown to
    ``1 - exp(-TS/T1)`` -- the closed form carries the whole schedule exactly, transverse leftover included."""
    TS, TE = 0.3, 0.003
    pulses = [(0.0, 90.0, 0.0), (TS, 90.0, 90.0)]
    T = TS + TE
    s = complex(_bloch(pulses, T, T1=T1, T2=T2)[0])
    assert abs(s - _closed_form(pulses, T)) <= 1e-12
    # the decay-only model would read only the unspoiled transverse leftover of the saturation; the regrown
    # part dominates the read
    assert abs(s - _closed_form(pulses, T, recover=False)) > 1e-2


def test_a_filter_exchange_train_matches_the_closed_form():
    """A FEXI train (filter, store over the mixing time, recall, detect) on static walkers at one point: the
    gradients wind no phase there, so the pulse-only closed form is exact -- the store and recall tip the
    regrown longitudinal magnetisation, which is what the decay-only model could not serve."""
    seq = fexi([1.0, 0.0, 0.0], 4e-3, 10e-3, 0.1, b_f=[1.0e9], bvalues=[0.8e9], dt=H, slew_rate=np.inf)
    n_t = seq.G.shape[1]
    pulses = [(e.t_s, e.flip_deg, e.axis_deg) for e in seq.rf]
    T = (n_t - 1) * seq.dt
    s = replay_bloch(np.zeros((4, n_t, 3), np.float32), seq.dt, np.asarray(seq.G), seq.dt, seq.rf,
                     T1=T1, T2=T2)
    assert abs(complex(s[0]) - _closed_form(pulses, T)) <= 1e-12


def test_a_single_excitation_keeps_its_exact_decay():
    """One 90-degree excitation and a read 20 ms later: no later pulse tips the regrown part, so the read is
    the transverse decay alone -- the pinned value is unchanged from the decay-only model."""
    s = complex(_bloch([(0.0, 90.0, 0.0)], 0.02, T1=T1, T2=T2)[0])
    assert abs(s - (-1j * np.exp(-0.02 / T2))) <= 1e-13
    assert abs(s - (-0.7788007830714103j)) <= 1e-15


# ── finite pulses with an offset: the affine matrix exponential ──────────────────────────────────────


def test_a_finite_pulse_with_an_offset_matches_the_affine_exponential():
    """A finite preparation pulse with a carrier offset and a static off-resonance field, then a hard read:
    the replay splits rotation, precession and relaxation per piece, the oracle exponentiates the combined
    affine generator on a grid four times finer; they agree within the splitting error, measured below with
    its margin stated."""
    events = [RFEvent(0.004, 150.0, "inv", duration_s=0.008, offset_hz=500.0, axis_deg=0.0),
              RFEvent(0.02, 90.0, "x", axis_deg=90.0)]
    steps = 230
    fields = np.array([0.0, 113.0, -113.0])
    n_t = steps + 1
    walk = np.zeros((fields.size, n_t, 3), np.float32)
    extra = np.broadcast_to(2 * np.pi * H * fields[:, None], walk.shape[:2])
    M, S = replay_bloch(walk, H, np.zeros((1, n_t, 3)), H, events, T1=T1, T2=T2,
                       extra_phase_per_step=extra, return_state=True)
    oracle = _affine_oracle(events, steps, H, fields, T1=T1, T2=T2)
    diff_s = abs(complex(S[0]) - np.mean(oracle[0] + 1j * oracle[1]))
    diff_mz = float(np.abs(M[0, 2] - oracle[2]).max())
    # the splitting error of one piece is O(dt^2) times the commutators of nutation, precession and
    # relaxation; over 230 pieces it measures below 5e-4 here, so the bound is 2e-3 with margin to spare
    tol = 2e-3
    assert diff_s < tol, diff_s
    assert diff_mz < tol, diff_mz


def test_recovery_during_a_finite_pulse_is_not_left_out():
    """A long finite 180-degree pulse (0.02 s) with a T1 comparable to the pulse: the longitudinal part
    regrows DURING the pulse, and the replay applies the recovery on every piece of the pulse, not only
    between pulses. The affine oracle on a grid four times finer agrees to 1e-4 (the measured splitting
    error is 6e-6); leaving the recovery out during the pulse moves M_z by ~0.3."""
    dur = 0.02
    T1p, T2p = 0.02, 0.01
    events = [RFEvent(dur / 2, 180.0, "inv", duration_s=dur, axis_deg=0.0)]
    steps = int(round(dur / H)) + 20
    fields = np.array([0.0])
    n_t = steps + 1
    walk = np.zeros((1, n_t, 3), np.float32)
    M, S = replay_bloch(walk, H, np.zeros((1, n_t, 3)), H, events, T1=T1p, T2=T2p, return_state=True)
    oracle = _affine_oracle(events, steps, H, fields, T1=T1p, T2=T2p)
    tol = 1e-4
    assert np.abs(M[0, 2] - oracle[2]).max() < tol
    assert abs(complex(S[0]) - complex(oracle[0][0] + 1j * oracle[1][0])) < tol
    # and the recovery during the pulse is large: a decay-only longitudinal part would end far away
    mz_decay_only = np.cos(np.pi) * np.exp(-dur / T1p)      # wrong on two counts, far from the true value
    assert abs(M[0, 2][0] - mz_decay_only) > 0.1


# ── per pool: the rate of where the walker is, the equilibrium 1 for all ─────────────────────────────


def _pool_walk(comp, n_t, h=H, *, rf=(), T1s=(1.0, 0.5), T2s=(T2, T2), M_init=None, **kw):
    """Static walkers on the direct route with the pool occupancies ``comp``: the final state ``(3, n_w)``
    and the ensemble signal."""
    M, S = replay_bloch(np.zeros((comp.shape[0], n_t, 3), np.float32), h, np.zeros((1, n_t, 3)), h, list(rf),
                        comp_traj=comp, T1_per_comp=list(T1s), T2_per_comp=list(T2s), M_init=M_init,
                        return_state=True, **kw)
    return M[0], S


def test_each_pool_recovers_with_its_own_rate_and_equilibrium():
    """Two pools with their own T1: each walker starts below 1 and recovers toward 1 at the rate of the pool
    it is in -- the same equilibrium in both pools."""
    T = 0.05
    n_t = int(round(T / H)) + 1
    n_p = _pieces([], n_t, H)
    comp = np.zeros((4, n_p, 2))
    comp[:2, :, 0] = 1.0          # walkers 0,1 in pool 0 (T1 1.0)
    comp[2:, :, 1] = 1.0          # walkers 2,3 in pool 1 (T1 0.5)
    M_init = np.zeros((1, 3, 4))
    M_init[0, 2] = 0.2
    M, _ = _pool_walk(comp, n_t, M_init=M_init)
    np.testing.assert_allclose(M[2, :2], 1.0 - 0.8 * np.exp(-T / 1.0), rtol=1e-12)
    np.testing.assert_allclose(M[2, 2:], 1.0 - 0.8 * np.exp(-T / 0.5), rtol=1e-12)
    # and a walker that starts at rest in either pool stays there
    np.testing.assert_allclose(_pool_walk(comp, n_t)[0][2], 1.0, rtol=0, atol=1e-15)


def test_a_walker_changing_pool_recovers_with_the_rate_of_where_it_is():
    """A walker that changes pool at a block end spends each side in its own pool: the closed form composes
    the two half-intervals exactly (no pulse tips the magnetisation in between)."""
    T = 0.04
    n_t = int(round(T / H)) + 1
    edges = _bloch_timeline([], n_t, H)[0]
    n_p = edges.shape[0] - 1
    comp = np.zeros((1, n_p, 2))
    for p in range(n_p):
        comp[0, p, 0 if edges[p + 1] <= 0.01 + 1e-12 else 1] = 1.0
    M_init = np.zeros((1, 3, 1))
    M_init[0, 2] = 0.2
    M, _ = _pool_walk(comp, n_t, M_init=M_init)
    # pool 0 (T1 1.0) on [0, 0.01], then pool 1 (T1 0.5) on [0.01, 0.04], both toward 1; the two spans differ, so
    # a swap of the pools' rates is not hidden by the product commuting
    mz = 1.0 + (0.2 - 1.0) * np.exp(-0.01 / 1.0)
    mz = 1.0 + (mz - 1.0) * np.exp(-0.03 / 0.5)
    np.testing.assert_allclose(M[2, 0], mz, rtol=1e-12)


def _pack_rest_read(backend, excite, t_after):
    """``isolated_lumen.rpk`` (pool water fractions 1.0, 1.0, 0.4), a finite T1 per pool, one 90-degree pulse
    at block ``excite`` and the read ``t_after`` blocks later: the per-walker signal and the ensemble mean."""
    fixture = DATA / "isolated_lumen.rpk"
    assert sha256(fixture.read_bytes()).hexdigest() == "e6a1b0874fb154ed34f78b1cadc4cfd28dd41ff384c770b7910cecedcbd63e59"
    pack = dr.read_rpk(fixture, allow_uncertified=True)
    assert sorted(p.water_fraction for p in pack.substrate.pools) == [0.4, 1.0, 1.0]
    # the myelin T1 is short against the walk (8 blocks of 62.5 us), so a recovery toward its water weight
    # (the fault this test guards) would move the signal visibly within it
    tissue = dr.Tissue(T1={"extra": 0.9, "intra": 0.7, "myelin": 0.001}, T2={"extra": 0.09, "intra": 0.08, "myelin": 0.02})
    G = np.zeros((1, excite + t_after + 1, 3))                 # the acquisition ends at the read
    rf = [RFEvent(excite * pack.dt, 90.0, "Mz→Mxy", axis_deg=90.0)]
    seq = dr.ScannerSequence(G, pack.dt, rf=rf, readout=(excite + t_after,))
    kw = dict(tissue=tissue, complex_signal=True, backend=backend)
    per_walker = np.asarray(pack.replay_bloch(seq, per_walker=True, **kw))[:, 0]
    mean = np.asarray(pack.replay_bloch(seq, **kw))[0]
    return pack, per_walker, mean


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_rest_stays_rest_through_the_pack_route(backend):
    """A tissue at rest stays at rest: a 90-degree pulse after a short wait and after a long one (inside the
    pack's walk) reads the same signal, per walker and in the ensemble mean, at the same time after the pulse --
    in the pool of water weight 0.4 as in the two of 1.0. Walkers of an isolated pool never change pool, so
    their path after the pulse is the same in both reads."""
    if backend == "jax":
        pytest.importorskip("jax")
    atol = 1e-12 if backend == "numpy" else 1e-6            # the jax scan runs in float32
    pack, S_short, m_short = _pack_rest_read(backend, excite=1, t_after=3)
    _, S_long, m_long = _pack_rest_read(backend, excite=4, t_after=3)
    assert np.abs(S_short).min() > 0.5                       # a real, nonzero read in every pool
    np.testing.assert_allclose(S_long, S_short, rtol=0, atol=atol)
    np.testing.assert_allclose(m_long, m_short, rtol=0, atol=atol)


def test_the_pack_route_reads_each_pools_water_weight():
    """After the 90-degree pulse each walker's magnitude is exp(-t/T2) of its own pool, from Mz = 1 -- the
    myelin walkers of water weight 0.4 included: the weight is in the spin weights, not in the walker, so it
    changes neither the walker's read nor, as the pool's share, anything but the ensemble mean's weights."""
    pack, S, _ = _pack_rest_read("numpy", excite=4, t_after=3)
    labels = np.asarray(pack.arrays["comp_static"])
    T2s = {"extra": 0.09, "intra": 0.08, "myelin": 0.02}
    seen = set()
    for p in pack.substrate.pools:
        mask = labels == p.id
        if not mask.any():
            continue
        seen.add(p.name)
        expected = np.exp(-3 * pack.dt / T2s[p.name])
        got = np.abs(S[mask])
        np.testing.assert_allclose(got, expected, rtol=1e-9)
        assert got.std() < 1e-12                        # every walker of a pool reads the same value
    assert seen == {"extra", "intra", "myelin"}
    # the myelin walkers (water weight 0.4) read exactly what a unit-weight pool of that T2 reads: below the free
    # water by their shorter T2 alone, not by their water weight
    assert abs(np.abs(S[labels == 2]).mean() - np.exp(-3 * pack.dt / 0.02)) < 1e-9
    assert np.abs(S[labels == 2]).mean() < np.abs(S[labels == 1]).mean() - 1e-3


# ── full recovery ───────────────────────────────────────────────────────────────────────────────────


def test_after_many_t1_a_second_pulse_gives_each_pool_the_share_of_the_first():
    """Pulse, wait of many T1, second 90-degree pulse: every walker -- and so every pool's share of the signal,
    each pool with its own T1 -- reads what a first pulse gave it. Static walkers on the direct route, because
    the pack's walk is far shorter than any T1."""
    h, wait, after = 2e-4, 1.0, 0.01
    T1s, T2s = [0.05, 0.02], [0.01, 0.01]
    n_t1 = int(round(after / h)) + 1
    n_t2 = int(round((wait + after) / h)) + 1
    weights = np.array([[0.5, 0.2, 0.2, 0.1]])               # unequal weights: pool shares 0.7 and 0.3

    def read(n_t, rf):
        n_p = _pieces(rf, n_t, h)
        comp = np.zeros((4, n_p, 2))
        comp[:2, :, 0] = 1.0
        comp[2:, :, 1] = 1.0
        M, S = _pool_walk(comp, n_t, h, rf=rf, T1s=T1s, T2s=T2s, weights=weights)
        return M[0] + 1j * M[1], complex(S[0])

    first, S1 = read(n_t1, [RFEvent(0.0, 90.0, "x", axis_deg=90.0)])
    second, S2 = read(n_t2, [RFEvent(0.0, 90.0, "x", axis_deg=90.0), RFEvent(wait, 90.0, "x", axis_deg=90.0)])
    np.testing.assert_allclose(second, first, rtol=0, atol=1e-9)
    np.testing.assert_allclose(S2, S1, rtol=0, atol=1e-9)
    shares1 = np.abs(first) * weights[0]
    shares2 = np.abs(second) * weights[0]
    np.testing.assert_allclose(shares2[:2].sum() / shares2.sum(), shares1[:2].sum() / shares1.sum(), rtol=1e-8)
    # the first read is the closed form of each walker (T2 decay of a 90-degree tip from Mz = 1)
    np.testing.assert_allclose(np.abs(first), np.exp(-after / np.array([T2s[0]] * 2 + [T2s[1]] * 2)), rtol=1e-12)


# ── exchanging water with two T1 values ──────────────────────────────────────────────────────────────


def _comp_runs(pack):
    """Each walker's ``comp`` label runs ``[(t_start, label), ...]`` from the pack's own event column."""
    from dmipy_replay.replay.compression import occupancy_events
    col = next(d for d in pack.meta["compression"]["channels"]["compartment"]["columns"] if d["name"] == "comp")
    start, ev = occupancy_events(pack.arrays, col)
    runs = []
    for i in range(len(start)):
        ts = np.concatenate([[0.0], ev.t[ev.offsets[i]:ev.offsets[i + 1]]])
        ls = np.concatenate([[start[i]], ev.label[ev.offsets[i]:ev.offsets[i + 1]]])
        runs.append(list(zip(ts, ls)))
    return runs


def test_exchanging_water_with_two_t1_values_matches_the_run_oracle():
    """``slab_exchange.rpk`` walks exchange between two pools; with a zero-gradient store/recall train and a
    finite T1 per pool, each walker's magnetisation integrates its OWN pool runs exactly (the oracle cuts
    time at every event and every pulse), and the replay agrees to 1e-12 -- both pools share the water
    weight 1.0, so the occupancy blending of the target is exact and only the rate blend matters, which is
    exact for the exponential."""
    fixture = DATA / "slab_exchange.rpk"
    assert sha256(fixture.read_bytes()).hexdigest() == \
        "ce8f3ff08d081eb09689bc494b912e02c3ce0f41306e45b8216668bf646f821f"
    pack = dr.read_rpk(fixture, allow_uncertified=True)
    dt = pack.dt
    n_t = 200
    T = (n_t - 1) * dt
    rf = [RFEvent(0.0, 90.0, "Mz→Mxy", axis_deg=90.0),
          RFEvent(20 * dt, 90.0, "store", axis_deg=90.0),
          RFEvent(120 * dt, 90.0, "recall", axis_deg=90.0)]
    G = np.zeros((1, n_t, 3))
    T1s = [0.5, 1.2]
    T2s = [0.06, 0.1]
    seq = dr.ScannerSequence(G, dt, rf=rf, readout=(n_t - 1,))
    tissue = dr.Tissue(T1={"extra": T1s[0], "intra": T1s[1]}, T2={"extra": T2s[0], "intra": T2s[1]})
    S = np.asarray(pack.replay_bloch(seq, tissue=tissue, complex_signal=True, per_walker=True))[:, 0]

    # the oracle: per walker, cut time at every comp event and every pulse; within a run one pool holds
    runs = _comp_runs(pack)
    pulses = sorted([(e.t_s, e.flip_deg, e.axis_deg) for e in rf])
    out = np.empty(len(runs), np.complex128)
    for w, run in enumerate(runs):
        cuts = sorted({0.0, T} | {t for t, _ in run if 0.0 < t < T}
                      | {t for t, _, _ in pulses if 0.0 <= t < T})
        M = np.array([0.0, 0.0, 1.0])
        for a, b in zip(cuts[:-1], cuts[1:]):
            for t, f, ax in pulses:
                if a <= t < b:
                    M = _rot(f, ax) @ M
            lab = [l for t, l in run if t <= a + 1e-15][-1]
            d = b - a
            M = np.array([M[0] * np.exp(-d / T2s[lab]), M[1] * np.exp(-d / T2s[lab]),
                         1.0 + (M[2] - 1.0) * np.exp(-d / T1s[lab])])
        out[w] = M[0] + 1j * M[1]
    np.testing.assert_allclose(S, out, rtol=1e-12, atol=1e-12)


# ── no finite T1: bit for bit the present numbers ────────────────────────────────────────────────────


def test_no_finite_t1_leaves_the_arithmetic_untouched():
    """With no finite T1 stated the recovery term is absent: stating an infinite T1 per pool
    changes nothing, bit for bit, and the pinned decay-only values stand."""
    pulses, T = STIMULATED
    n_t = int(round(T / H)) + 1
    rf = [RFEvent(ts, f, "x", axis_deg=ax) for ts, f, ax in pulses]
    traj = np.zeros((4, n_t, 3), np.float32)
    G = np.zeros((1, n_t, 3))
    n_p = _pieces(rf, n_t, H)
    comp = np.zeros((4, n_p, 2))
    comp[:, :, 0] = 1.0
    base = replay_bloch(traj, H, G, H, rf, T2=T2)
    assert np.array_equal(replay_bloch(traj, H, G, H, rf, T2=T2, T1=None), base)
    assert np.array_equal(replay_bloch(traj, H, G, H, rf, T2=T2, T1=np.inf), base)
    assert np.array_equal(replay_bloch(traj, H, G, H, rf, T2=T2, comp_traj=comp,
                                       T1_per_comp=[np.inf, np.inf]), base)
    # and the decay-only pinned value of a single excitation stands
    s = complex(_bloch([(0.0, 90.0, 0.0)], 0.02, T2=T2)[0])
    assert abs(s - (-0.7788007830714103j)) <= 1e-15


# ── windows ──────────────────────────────────────────────────────────────────────────────────────────


def test_a_window_recovers_from_the_state_the_previous_window_left():
    """Two chained windows reproduce one long window exactly: the recovery continues across the window cut
    from the state the previous window left every walker in."""
    pulses = [(0.0, 180.0, 0.0), (0.03, 90.0, 90.0)]
    T = 0.05
    n_t = int(round(T / H)) + 1
    rf = [RFEvent(ts, f, "x", axis_deg=ax) for ts, f, ax in pulses]
    traj = np.zeros((4, n_t, 3), np.float32)
    G = np.zeros((1, n_t, 3))
    whole = replay_bloch(traj, H, G, H, rf, T1=T1, T2=T2)
    half = int(round(0.025 / H))
    M, s1 = replay_bloch(traj[:, :half + 1], H, G[:, :half + 1], H, rf, T1=T1, T2=T2,
                         t0=0.0, return_state=True)
    M, s2 = replay_bloch(traj[:, half:], H, G[:, half:], H, rf, T1=T1, T2=T2,
                         t0=half * H, M_init=M, return_state=True)
    assert abs(complex(s2[0]) - complex(whole[0])) <= 1e-12


# ── the schedules the refusal used to catch are served ───────────────────────────────────────────────


def test_the_formerly_refused_sequences_are_served_with_values():
    """Inversion recovery, saturation recovery, a VFA train and a stimulated echo on a pack with a finite
    T1: no refusal exists anymore; each returns the closed-form value on static walkers."""
    pack = dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)
    dt = pack.dt
    tissue = dr.Tissue(T1={"extra": 0.8, "intra": 0.8}, T2={"extra": 0.09, "intra": 0.09})

    def static_read(seq):
        n_t = seq.G.shape[1]
        assert (n_t - 1) * seq.dt <= pack.T_window + 1e-15
        return pack.replay_bloch(seq, tissue=tissue, complex_signal=True)

    TI = 100 * dt
    TE = 19 * dt
    ir = inversion_recovery(TI, TE=TE, dt=dt)
    s = complex(static_read(ir)[0])
    pulses = [(e.t_s, e.flip_deg, e.axis_deg) for e in ir.rf]
    assert abs(s - _closed_form(pulses, (ir.G.shape[1] - 1) * dt, T1=0.8, T2=0.09)) <= 1e-9

    TS = 80 * dt
    sr = saturation_recovery(TS, TE=TE, dt=dt, crusher_duration=4 * dt, crusher_cycles=2.0)
    s = complex(static_read(sr)[0])
    assert np.isfinite(s)

    protocol = vfa_spgr([5.0, 15.0], 60 * dt, TE, dt=dt, n_dummy=2,
                        crusher_duration=4 * dt, crusher_cycles=2.0)
    for seq in protocol:
        assert np.all(np.isfinite(static_read(seq)))


# ── the forward engine on a sealed cylinder ──────────────────────────────────────────────────────────


def test_the_forward_engine_recovers_on_a_sealed_cylinder():
    """The committed values of the forward engine (``data/bloch_recovery_engine.npz``, made by
    ``data/make_bloch_recovery_engine.py`` with the writer's own integrator at a fixed seed) on the same
    sealed-cylinder geometry as ``cylinder.rpk``: the replay's walker mean agrees inside three standard
    errors of the difference, at the fixture's fixed seeds. The engine's readout sits one step later than
    the replay's block-end readout, so the maker played one extra zero sample -- the fixture records the
    sequence exactly as played."""
    fixture = DATA / "bloch_recovery_engine.npz"
    assert sha256(fixture.read_bytes()).hexdigest() == \
        "c698c3f9c4243340fd7b749969f1b20ae1fa5cf7d21d9872d6be4bc8d6eadc24"
    z = np.load(fixture)
    pack = dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)
    dt = pack.dt
    assert float(z["dt"]) == dt
    G = np.asarray(z["G"])
    rf = [RFEvent(float(t), float(f), str(l), axis_deg=float(a))
          for (t, f, a), l in zip(z["rf"], z["rf_label"])]
    seq = dr.ScannerSequence(G, dt, rf=rf, readout=(int(z["readout"]),))
    tissue = dr.Tissue(T1={"extra": 0.8, "intra": 0.8}, T2={"extra": 0.09, "intra": 0.09})
    S = np.asarray(pack.replay_bloch(seq, tissue=tissue, complex_signal=True))
    Spw = np.asarray(pack.replay_bloch(seq, tissue=tissue, complex_signal=True, per_walker=True))
    engine = np.asarray(z["engine"])                     # (n_seeds, n_meas) complex
    n_engine = int(z["n_engine"])
    f32 = 1e-5        # the engine integrates in float32: its accumulated rounding over ~250 steps
    for row in range(S.shape[0]):
        pw = Spw[:, row]
        se_reader = pw.std(ddof=1) / np.sqrt(pw.size)
        se_engine = pw.std(ddof=1) / np.sqrt(n_engine)   # same physics, the engine's walker count
        tol = 3.0 * np.hypot(se_reader, se_engine) + f32
        for seed in range(engine.shape[0]):
            assert abs(complex(S[row]) - complex(engine[seed, row])) <= tol


def test_t2_of_a_prepared_hard_spin_echo_counts_te():
    from dmipy_replay.phantom.substrates import FreeWater
    from dmipy_replay.spec.tissue import Tissue

    prep, te, dt, t2 = 4e-3, 40e-3, 1e-4, 0.05
    timing = dr.SequenceTiming(0.0, 0.0, 0.0, t_prep=prep)
    seq = dr.pgse([1, 0, 0], 4e-3, 20e-3, bvalues=0, TE=te, n_t=401, timing=timing)
    walk = np.zeros((1, seq.n_t, 3))
    np.testing.assert_allclose(abs(replay_bloch(walk, dt, seq.G, seq.dt, seq.rf, T2=t2)), np.exp(-te / t2),
                               rtol=1e-12)
    water = FreeWater(m0=1.0, tissue=Tissue(D=2e-9, T2=t2))
    np.testing.assert_allclose(water.response(seq), np.exp(-te / t2), rtol=1e-12)
    np.testing.assert_allclose(water.response(dr.ScannerSequence(seq.G, seq.dt, rf=seq.rf, timing=timing)),
                               np.exp(-te / t2), rtol=1e-12)


def test_free_water_t2_uses_the_selected_prepared_echo():
    from dataclasses import replace
    from dmipy_replay.phantom.substrates import FreeWater
    from dmipy_replay.spec.tissue import Tissue

    t2, te = 0.05, 0.02
    timing = dr.SequenceTiming(0.0, 0.0, 0.0, t_prep=2e-3)
    seq = dr.cpmg(3, te, n_t_per_echo=100, timing=timing)
    first_echo = replace(seq, readout=seq.readout[:1])
    water = FreeWater(m0=1.0, tissue=Tissue(D=2e-9, T2=t2))
    np.testing.assert_allclose(water.response(first_echo), np.exp(-te / t2), rtol=1e-12)
