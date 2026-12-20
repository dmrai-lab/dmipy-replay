"""Triple diffusion encoding: three PGSE pairs (directions n1, n2, n3) separated by two mixing times, as a spin echo.

Oracles, each independent of the builder:

* Stejskal-Tanner: a pair of square lobes (width delta, onsets Delta apart) has
  ``b = (gamma G delta)^2 (Delta - delta / 3)``. Pairs separated by a mixing time have no cross term, so
  ``B = sum_k b_k n_k n_k^T`` and for free diffusion ``E = exp(-<B, D>) = exp(-b_total D)`` for isotropic D.
  The sampled waveform adds ``(gamma G)^2 delta dt^2 / 3`` per pair (trapezoidal rule), which the tests state.
* Restricted diffusion, long mixing time: the spins forget their position between pairs, so the three encodings are
  independent and ``E_TDE = E_1 E_2 E_3`` (Shemesh et al., "Conventional and double diffusion encoding", J. Chem. Phys.
  2010, the DDE factorisation at long mixing time, extended by one more independent block; Mitra, Phys. Rev. B 51,
  15074, 1995). The single-encoding signals come from an eigenfunction matrix-method solution of the Bloch-Torrey
  equation in a slab (reflecting walls, width a), which this file implements itself from the waveform samples.
* Narrow pulses, long diffusion time, slab: each single-encoding signal is Callaghan's diffraction form
  ``E(q) = sinc^2(q a / 2)`` with ``q = gamma G delta`` (Callaghan, Principles of NMR Microscopy, 1991), so the
  TDE signal is the product of three such factors.
"""
import numpy as np
import pytest
from dmipy_analytic.constants import GAMMA

from dmipy_replay import ScannerSequence
from dmipy_replay.sequences import builders, dde, instantaneous, tde

DT = 1e-4
DELTA, BIG_DELTA = 8e-3, 20e-3
TAU = (10e-3, 6e-3)                      # the two mixing times, deliberately unequal
GS = (0.04, 0.03, 0.05)
N1 = np.array([1.0, 0.0, 0.0])
N2 = np.array([0.6, 0.0, 0.8])
N3 = np.array([0.0, 1.0, 0.0])
RTOL = 1e-4                              # the sampled-vs-continuous b, stated per test below


def _b_pair(G, delta=DELTA, Delta=BIG_DELTA):
    return (GAMMA * G * delta) ** 2 * (Delta - delta / 3.0)


def _build(n=(N1, N2, N3), G=GS, tau=TAU, **kw):
    return tde(*n, G, DELTA, BIG_DELTA, tau, dt=DT, **kw)


def _lobes(seq):
    """Maximal runs of constant non-zero effective gradient: (start sample, stop sample, vector)."""
    g = np.asarray(seq.G_eff[0], np.float64)
    on = np.abs(g).sum(1) > 0
    out, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1] and np.allclose(g[j + 1], g[i]):
                j += 1
            out.append((i, j + 1, g[i].copy()))
            i = j + 1
        else:
            i += 1
    return out


# ── the b-tensor is the analytic sum of the pairs ───────────────────────────────────────────────────────────────────

def test_btensor_is_the_sum_of_the_three_pairs():
    seq = _build()
    expected = sum(_b_pair(G) * np.outer(n, n) for G, n in zip(GS, (N1, N2, N3)))
    sampling = DT ** 2 / (3 * DELTA * (BIG_DELTA - DELTA / 3))     # the trapezoid's per-pair excess, relative
    atol = (sampling + 4 * np.finfo(np.float32).eps) * np.trace(expected)
    np.testing.assert_allclose(seq.btensor()[0], expected, rtol=0, atol=atol)
    # no cross term: the same B as the three pairs built apart (one pair on, two off) and summed
    parts = []
    for k, n in enumerate((N1, N2, N3)):
        Gk = [0.0, 0.0, 0.0]
        Gk[k] = GS[k]
        parts.append(_build(n=(n, n, n), G=Gk).btensor()[0])
    np.testing.assert_allclose(seq.btensor()[0], sum(parts), rtol=1e-6, atol=1e-6 * np.trace(expected))


def test_btensor_does_not_depend_on_the_mixing_times():
    ref = _build().btensor()[0]
    for tau in ((2e-3, 2e-3), (30e-3, 1e-3), 12e-3):
        np.testing.assert_allclose(_build(tau=tau).btensor()[0], ref, rtol=1e-6, atol=1e-6 * np.trace(ref))


def test_b_per_pair_is_realised_exactly():
    """bvalues= states b per pair; the builder returns the amplitude that realises it, sampling included."""
    b = np.array([0.5e9, 1.0e9, 2.0e9])
    seq = tde(N1, N2, N3, None, DELTA, BIG_DELTA, TAU, dt=DT, bvalues=b)
    B = seq.btensor()[0]
    # the three directions are not orthogonal (n1.n2 = 0.6): read b_k from the lobes' amplitude instead
    amp = np.array([np.linalg.norm(_lobes(seq)[2 * k][2]) for k in range(3)])
    sampled = (DELTA ** 2 * (BIG_DELTA - DELTA / 3) + DELTA * DT ** 2 / 3)
    np.testing.assert_allclose((GAMMA * amp) ** 2 * sampled, b, rtol=1e-6)
    np.testing.assert_allclose(np.trace(B), b.sum(), rtol=1e-6)
    np.testing.assert_allclose(seq.encoding.bvalues[0], b.sum(), rtol=1e-6)


# ── free diffusion ─────────────────────────────────────────────────────────────────────────────────────────────────

def test_free_isotropic_signal_is_exp_minus_b_total_D():
    D = 1.7e-9
    seq = _build()
    b_total = sum(_b_pair(G) for G in GS)                          # the unit directions: trace B = sum b_k
    E = np.exp(-D * np.trace(seq.btensor()[0]))
    np.testing.assert_allclose(E, np.exp(-b_total * D), rtol=RTOL)
    np.testing.assert_allclose(np.exp(-D * seq.b()[0]), np.exp(-b_total * D), rtol=RTOL)


def test_free_anisotropic_signal_is_the_product_of_the_pairs():
    Dt = np.array([[2.0e-9, 0.3e-9, 0.0], [0.3e-9, 1.0e-9, 0.1e-9], [0.0, 0.1e-9, 0.5e-9]])
    seq = _build()
    E = np.exp(-np.sum(seq.btensor()[0] * Dt))
    ref = np.prod([np.exp(-_b_pair(G) * n @ Dt @ n) for G, n in zip(GS, (N1, N2, N3))])
    np.testing.assert_allclose(E, ref, rtol=RTOL)


# ── restricted diffusion in a slab: the matrix method ──────────────────────────────────────────────────────────────

def expm(m, terms=24):
    """Matrix exponential by scaling and squaring of a Taylor series (numpy only; the matrices here are small)."""
    squarings = max(0, int(np.ceil(np.log2(max(np.abs(m).sum(axis=1).max(), 1e-300)))) + 1)
    x = m / 2.0 ** squarings
    out = term = np.eye(len(m), dtype=complex)
    for k in range(1, terms):
        term = term @ x / k
        out = out + term
    for _ in range(squarings):
        out = out @ out
    return out


class Slab:
    """Reflecting slab [0, a], gradient along x, Neumann cosine eigenfunctions: the matrix-method propagator for a
    piecewise-constant effective gradient. ``G[k]`` acts over ``[k dt, (k + 1) dt)``."""

    def __init__(self, a, D, n_modes=48):
        m = np.arange(n_modes)
        self.a, self.D, self.k2 = a, D, (m * np.pi / a) ** 2
        x = np.linspace(0.0, a, 4001)
        phi = np.where(m[:, None] == 0, 1.0 / np.sqrt(a), np.sqrt(2.0 / a) * np.cos(np.outer(m, np.pi * x / a)))
        w = np.full_like(x, x[1] - x[0])
        w[[0, -1]] /= 2.0
        self.X = (phi * (w * x)) @ phi.T                           # <phi_m| x |phi_n>
        self.cache = {}

    def _step(self, g, dt):
        key = round(float(g), 12)
        if key not in self.cache:
            self.cache[key] = expm(dt * (-self.D * np.diag(self.k2) + 1j * GAMMA * key * self.X))
        return self.cache[key]

    def signal(self, gx, dt):
        psi = np.zeros(len(self.k2), complex)
        psi[0] = 1.0                                               # uniform start
        for g in gx:
            psi = self._step(g, dt) @ psi
        return abs(psi[0])                                         # uniform readout, real by symmetry


A_SLAB, D_SLAB = 10e-6, 1.0e-9                                     # a^2 / D = 100 ms
SLAB_DT = 1e-3
SLAB_GS = (0.15, 0.22, 0.28)                                       # q a / 2 = 0.8, 1.2, 1.5 at delta = 4 ms


def _slab_seq(Gs, tau):
    dirs = (np.array([1.0, 0, 0]), np.array([-1.0, 0, 0]), np.array([1.0, 0, 0]))
    return tde(*dirs, Gs, 4e-3, 12e-3, tau, dt=SLAB_DT)


def _hand_pair_waveforms(Gs, tau, n_t, dt=SLAB_DT, delta=4e-3, Delta=12e-3):
    """The three single-pair effective-gradient waveforms along x, assembled by hand on the grid of a TDE sequence of
    ``n_t`` samples, WITHOUT calling ``tde()``. Pair k alone carries amplitude ``Gs[k]``; its first effective lobe
    points along ``+x`` (pairs 1 and 3) or ``-x`` (pair 2), the second is the opposite, width ``delta`` and onsets
    ``Delta`` apart. Pair 1 starts at sample 1 plus the dead time that the longer mixing time puts in front of it;
    pair 2 starts ``tau[0]`` and pair 3 ``tau[1]`` after the previous pair ends."""
    n_d, n_D = round(delta / dt), round(Delta / dt)
    n_tau = [round(t / dt) for t in tau]
    start1 = 1 + max(n_tau) - n_tau[0]
    starts = [start1, start1 + n_D + n_d + n_tau[0]]
    starts.append(starts[1] + n_D + n_d + n_tau[1])
    waves = []
    for k, (G, sign) in enumerate(zip(Gs, (1.0, -1.0, 1.0))):
        g = np.zeros(n_t)
        g[starts[k]:starts[k] + n_d] = sign * G
        g[starts[k] + n_D:starts[k] + n_D + n_d] = -sign * G
        waves.append(g)
    return waves


def test_long_mixing_time_signal_is_the_product_of_three_single_encodings():
    """Mixing-time condition: both gaps between the pairs far exceed the pore's diffusion time, a^2 / (pi^2 D)
    (here 10 and 12 a^2 / D, i.e. ~99 and ~118 a^2 / (pi^2 D)); then the spins forget their position between pairs
    and E_TDE = E1 E2 E3. The reference E_k are solved from hand-assembled single-pair waveforms, not from tde()."""
    Gs = SLAB_GS
    tau = (1.0, 1.2)
    slab = Slab(A_SLAB, D_SLAB)
    t_pore = A_SLAB ** 2 / (np.pi ** 2 * D_SLAB)
    assert min(tau) > 50 * t_pore                                  # both mixing times >> a^2 / (pi^2 D)
    seq = _slab_seq(Gs, tau)
    waves = _hand_pair_waveforms(Gs, tau, seq.G_eff.shape[1])
    # the hand-built pairs add up to the very waveform the builder made: the layout is independent but identical
    np.testing.assert_allclose(sum(waves), seq.G_eff[0, :, 0], atol=1e-6)
    E = slab.signal(seq.G_eff[0, :, 0], SLAB_DT)
    singles = [slab.signal(w, SLAB_DT) for w in waves]
    # the single encodings must actually attenuate, or the product is a vacuous check
    assert all(0.05 < s < 0.95 for s in singles), singles
    np.testing.assert_allclose(E, np.prod(singles), rtol=1e-6)


def test_the_slab_signal_is_not_free_diffusion():
    """Guards the matrix method itself: restricted diffusion at long time is well above exp(-b D)."""
    slab = Slab(A_SLAB, D_SLAB)
    seq = _slab_seq(SLAB_GS, (1.0, 1.2))
    free = np.exp(-D_SLAB * seq.b()[0])
    assert slab.signal(seq.G_eff[0, :, 0], SLAB_DT) > 2 * free


def test_short_mixing_time_does_not_factorise():
    """The factorisation is a long-mixing-time statement: at a mixing time well below a^2/D it fails (negative control)."""
    Gs = SLAB_GS
    slab = Slab(A_SLAB, D_SLAB)
    tau = (4e-3, 4e-3)
    E = slab.signal(_slab_seq(Gs, tau).G_eff[0, :, 0], SLAB_DT)
    prod = np.prod([slab.signal(_slab_seq(tuple(G if j == k else 0.0 for j in range(3)), tau).G_eff[0, :, 0], SLAB_DT)
                    for k, G in enumerate(Gs)])
    assert abs(E - prod) > 0.01 * prod


def test_narrow_pulse_signal_matches_callaghan_diffraction_product():
    """Narrow pulses (delta = dt), diffusion and mixing times of ~6 a^2/D: E = prod sinc^2(q_k a / 2)."""
    a, D, dt = 10e-6, 1.0e-9, 1e-3
    slab = Slab(a, D)
    qa2 = (1.0, 1.5, 0.7)                                          # q_k a / 2, chosen off the diffraction zeros
    Gs = tuple(2 * v / (a * GAMMA * dt) for v in qa2)
    dirs = (np.array([1.0, 0, 0]),) * 3
    seq = tde(*dirs, Gs, dt, 0.601, (0.6, 0.6), dt=dt)
    expected = np.prod([np.sinc(v / np.pi) ** 2 for v in qa2])     # np.sinc(x) = sin(pi x)/(pi x)
    np.testing.assert_allclose(slab.signal(seq.G_eff[0, :, 0], dt), expected, atol=0.02)


# ── the waveform ───────────────────────────────────────────────────────────────────────────────────────────────────

def test_lobe_layout_signs_and_timings():
    seq = _build()
    lobes = _lobes(seq)
    assert len(lobes) == 6
    n_d, n_D = round(DELTA / DT), round(BIG_DELTA / DT)
    for k, (n, G) in enumerate(zip((N1, N2, N3), GS)):
        first, second = lobes[2 * k], lobes[2 * k + 1]
        np.testing.assert_allclose(first[2], G * n, atol=1e-6)          # first effective lobe along +n
        np.testing.assert_allclose(second[2], -G * n, atol=1e-6)        # balanced
        assert first[1] - first[0] == second[1] - second[0] == n_d
        assert second[0] - first[0] == n_D                              # onsets Delta apart
    n_tau = [round(t / DT) for t in TAU]
    block = n_D + n_d
    assert lobes[2][0] - (lobes[0][0] + block) == n_tau[0]              # the mixing times
    assert lobes[4][0] - (lobes[2][0] + block) == n_tau[1]
    np.testing.assert_allclose(seq.G_eff[0].sum(0), 0.0, atol=1e-6)    # balanced overall


def test_negative_amplitude_flips_the_pair_and_the_sign_of_n_is_kept():
    base = _lobes(_build())
    flipped = _lobes(_build(G=(GS[0], -GS[1], GS[2])))
    np.testing.assert_allclose(flipped[2][2], -base[2][2], atol=1e-7)
    neg = _lobes(_build(n=(N1, N2, -N3)))
    np.testing.assert_allclose(neg[4][2], -GS[2] * N3, atol=1e-6)
    np.testing.assert_allclose(_build(n=(N1, N2, -N3)).btensor(), _build().btensor(), rtol=1e-6, atol=1e-3)


def test_the_180_sits_in_the_gap_of_the_middle_pair_and_TE_is_stated():
    seq = _build()
    lobes = _lobes(seq)
    i180 = round(float(seq.rf.refocus_time) / DT)
    assert lobes[2][1] <= i180 <= lobes[3][0]                           # between the two lobes of pair 2
    np.testing.assert_allclose(2 * i180 * DT, float(seq.encoding.TE[0]), rtol=1e-9)
    # the physical gradient is the effective one with the 180's sign folded back: pair 2 straddles the 180 and plays
    # both lobes at one polarity; pair 1 (before) plays as effective, pair 3 (after) with the sign reversed
    G, Ge = seq.G[0], seq.G_eff[0]
    np.testing.assert_allclose(G[lobes[2][0]], G[lobes[3][0]], atol=1e-7)
    np.testing.assert_allclose(G[lobes[0][0]], Ge[lobes[0][0]], atol=1e-7)
    np.testing.assert_allclose(G[lobes[4][0]], -Ge[lobes[4][0]], atol=1e-7)


def test_family_build_spec_and_record():
    seq = _build()
    assert isinstance(seq, ScannerSequence) and seq.family == "tde"
    name, spec = seq.build_spec
    assert name == "tde" and spec["dt"] == DT and spec["mixing_time"] == TAU
    rec = seq.build_record
    assert rec["family"] == "tde"
    assert rec["mixing_times_s"] == pytest.approx(TAU)
    assert rec["delta_s"] == pytest.approx(DELTA) and rec["Delta_s"] == pytest.approx(BIG_DELTA)
    assert rec["TE_s"] == pytest.approx(3 * (DELTA + BIG_DELTA) + 2 * max(TAU) + 2 * DT)
    assert float(seq.encoding.TE[0]) == pytest.approx(rec["TE_s"])
    np.testing.assert_allclose(rec["b_per_pair"][0], [_b_pair(G) for G in GS],
                               rtol=DT ** 2 / (3 * DELTA * (BIG_DELTA - DELTA / 3)) * 2)
    again = instantaneous(seq)                                         # rebuilt from its own spec
    np.testing.assert_array_equal(again.G, seq.G)


def test_scalar_mixing_time_is_both_mixing_times_and_scalar_G_is_all_three_pairs():
    a = tde(N1, N2, N3, 0.04, DELTA, BIG_DELTA, 10e-3, dt=DT)
    b = tde(N1, N2, N3, (0.04, 0.04, 0.04), DELTA, BIG_DELTA, (10e-3, 10e-3), dt=DT)
    np.testing.assert_array_equal(a.G, b.G)


def test_batch_rows_broadcast():
    n1 = np.array([N1, N2])
    G = np.array([[0.04, 0.03, 0.02], [0.01, 0.02, 0.03]])
    seq = tde(n1, N2, N3, G, DELTA, BIG_DELTA, TAU, dt=DT)
    assert seq.G.shape[0] == 2
    for row in range(2):
        one = tde(n1[row], N2, N3, G[row], DELTA, BIG_DELTA, TAU, dt=DT)
        np.testing.assert_array_equal(seq.G[row], one.G[0])


def test_matches_dde_when_the_third_pair_is_off():
    """With pair 3 off and equal mixing times the first two pairs are a DDE (up to the 180's position)."""
    t = tde(N1, N2, N3, (GS[0], GS[1], 0.0), DELTA, BIG_DELTA, (10e-3, 10e-3), dt=DT)
    d = dde(N1, N2, (GS[0], GS[1]), DELTA, BIG_DELTA, 10e-3, dt=DT)
    np.testing.assert_allclose(t.btensor()[0], d.btensor()[0], rtol=1e-6, atol=1e-6 * np.trace(d.btensor()[0]))


# ── refusals, by name ──────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("kwargs, match", [
    (dict(dt=0.0), "tde: dt must be positive"),
    (dict(dt=float("nan")), "tde: dt must contain finite"),
    (dict(delta=8.05e-3), "tde: delta must be a whole multiple of dt"),
    (dict(Delta=20.05e-3), "tde: Delta must be a whole multiple of dt"),
    (dict(delta=0.0), "tde: delta must be at least dt"),
    (dict(Delta=8e-3), "tde: Delta must exceed delta"),
    (dict(Delta=7e-3), "tde: Delta must exceed delta"),
    (dict(delta=7.1e-3), "tde: delta \\+ Delta must be an even multiple of dt"),
    (dict(mixing_time=0.0), "tde: mixing_time must be positive"),
    (dict(mixing_time=(1e-3, -1e-3)), "tde: mixing_time must be positive"),
    (dict(mixing_time=(1e-3, 1e-3, 1e-3)), "tde: mixing_time must be a scalar or one per gap"),
    (dict(mixing_time=1.05e-3), "tde: mixing_time must be a whole multiple of dt"),
    (dict(n3=(0.0, 0.0, 0.0)), "tde: n3 has a zero direction"),
    (dict(n2=(1.0, 0.0)), "tde: n2 must be"),
    (dict(n1=(np.nan, 0, 1)), "tde: n1 must contain finite"),
    (dict(G=(0.04, 0.03)), "tde: G must be scalar"),
    (dict(G=(0.04, np.inf, 0.03)), "tde: G must contain finite"),
    (dict(G=(1e39, 0.0, 0.0)), "tde: G amplitudes must be within"),
    (dict(G=None), "tde: give G"),
    (dict(G=GS, bvalues=(1e9, 1e9, 1e9)), "tde: give G or bvalues, not both"),
    (dict(G=None, bvalues=(1e9, -1e9, 1e9)), "tde: bvalues must be non-negative"),
    (dict(G=None, bvalues=(1e9, 1e9)), "tde: bvalues must be scalar"),
    (dict(n1=np.ones((2, 3)), G=np.ones((3, 3)) * 0.01), "tde: incompatible measurement counts"),
    (dict(n1=np.ma.masked_array([1.0, 0, 0], mask=[0, 1, 0])), "tde: n1 must not be or contain masked"),
])
def test_refusals_name_the_family_and_the_argument(kwargs, match):
    args = dict(n1=N1, n2=N2, n3=N3, G=GS, delta=DELTA, Delta=BIG_DELTA, mixing_time=TAU, dt=DT)
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        tde(args.pop("n1"), args.pop("n2"), args.pop("n3"), args.pop("G"), args.pop("delta"), args.pop("Delta"),
            args.pop("mixing_time"), **args)


def test_tde_is_exported():
    import dmipy_replay
    assert dmipy_replay.tde is tde and "tde" in dmipy_replay.__all__ and "tde" in builders.__all__
