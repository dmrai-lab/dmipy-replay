"""Double diffusion encoding: two PGSE blocks (directions n1, n2) separated by a mixing time.

Oracles (Shemesh et al., "Conventional and double diffusion encoding", J. Chem. Phys. 2010; Mitra, Phys. Rev. B 51,
15074, 1995): for non-overlapping square blocks the cross term of the b-tensor vanishes,
``B = b1 n1 n1^T + b2 n2 n2^T`` with ``b_k = (gamma G_k delta)^2 (Delta - delta/3)`` (Stejskal-Tanner), and for free
diffusion ``E = exp(-<B, D>)``.
"""
import numpy as np
import pytest
from dmipy_analytic.constants import GAMMA

from dmipy_replay.sequences import dde

DT = 1e-4
DELTA, BIG_DELTA, TAU_M = 8e-3, 20e-3, 10e-3
G1, G2 = 0.04, 0.03
N1 = np.array([1.0, 0.0, 0.0])
N2 = np.array([0.6, 0.0, 0.8])
ATOL_REL = 1e-4          # the rectangular-rule b of square lobes on the grid, relative to b (measured 2e-5)


def _b_block(G):
    return (GAMMA * G * DELTA) ** 2 * (BIG_DELTA - DELTA / 3.0)


def _build(n2=N2, tau_m=TAU_M, G=(G1, G2)):
    return dde(N1, n2, G, DELTA, BIG_DELTA, tau_m, dt=DT)


def _lobe_moments(seq):
    """The effective-gradient lobes as (start sample, stop sample, signed amplitude vector): maximal runs of
    constant non-zero G_eff."""
    g = np.asarray(seq.G_eff[0], np.float64)
    on = np.abs(g).sum(1) > 0
    lobes, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1] and np.allclose(g[j + 1], g[i]):
                j += 1
            lobes.append((i, j + 1, g[i].copy()))
            i = j + 1
        else:
            i += 1
    return lobes


def test_btensor_is_the_sum_of_the_two_blocks():
    seq = _build()
    expected = _b_block(G1) * np.outer(N1, N1) + _b_block(G2) * np.outer(N2, N2)
    B = seq.btensor()[0]
    np.testing.assert_allclose(B, expected, rtol=0, atol=ATOL_REL * np.trace(expected))
    # the cross term vanishes: the same B as the two blocks built apart and summed, to floating point
    a = dde(N1, N1, (G1, 0.0), DELTA, BIG_DELTA, TAU_M, dt=DT).btensor()[0]
    b = dde(N2, N2, (0.0, G2), DELTA, BIG_DELTA, TAU_M, dt=DT).btensor()[0]
    np.testing.assert_allclose(seq.btensor()[0], a + b, rtol=1e-6, atol=1e-6 * np.trace(expected))


def test_free_diffusion_signal_is_exp_minus_B_dot_D():
    D = np.array([[2.0e-9, 0.3e-9, 0.0], [0.3e-9, 1.0e-9, 0.1e-9], [0.0, 0.1e-9, 0.5e-9]])
    seq = _build()
    E = np.exp(-np.sum(seq.btensor()[0] * D))
    E_ref = np.exp(-(_b_block(G1) * N1 @ D @ N1 + _b_block(G2) * N2 @ D @ N2))
    np.testing.assert_allclose(E, E_ref, rtol=ATOL_REL)
    np.testing.assert_allclose(np.log(E), -np.sum(seq.btensor()[0] * D), rtol=1e-12)


def test_second_block_direction_sign_is_kept():
    """B is blind to the sign of n2 (n n^T), so the lobes are read: the first lobe of each block points along +n."""
    lobes = _lobe_moments(_build())
    assert len(lobes) == 4
    g1_first, g2_first = lobes[0][2], lobes[2][2]
    np.testing.assert_allclose(g1_first, G1 * N1, atol=1e-6)
    np.testing.assert_allclose(g2_first, G2 * N2, atol=1e-6)
    np.testing.assert_allclose(_build(n2=-N2).G_eff[0, lobes[2][0]], -G2 * N2, atol=1e-6)


def test_mixing_time_places_the_second_block_without_changing_its_moment():
    """Each block is a bipolar pair, so its net moment is zero wherever it sits; the gap from the end of block 1 to
    the start of block 2 is the mixing time, and the lobe widths and separation stay delta and Delta."""
    for tau in (TAU_M, 2 * TAU_M):
        seq = _build(tau_m=tau)
        lobes = _lobe_moments(seq)
        (s1, e1, _), (s2, e2, _), (s3, e3, _), (s4, e4, _) = lobes
        assert (e1 - s1) * DT == pytest.approx(DELTA) and (e3 - s3) * DT == pytest.approx(DELTA)
        assert (s2 - s1) * DT == pytest.approx(BIG_DELTA) and (s4 - s3) * DT == pytest.approx(BIG_DELTA)
        assert (s3 - e2) * DT == pytest.approx(tau)
        q = np.cumsum(np.asarray(seq.G_eff[0], np.float64), axis=0) * DT
        np.testing.assert_allclose(q[e2], 0.0, atol=1e-12)     # block 1 balanced
        np.testing.assert_allclose(q[-1], 0.0, atol=1e-12)     # block 2 balanced
        # B does not depend on tau_m: the blocks do not overlap
        np.testing.assert_allclose(seq.btensor()[0], _build().btensor()[0], rtol=1e-6)


def test_the_180_sits_in_the_middle_of_the_mixing_time():
    seq = _build()
    lobes = _lobe_moments(seq)
    mid = 0.5 * (lobes[1][1] + lobes[2][0]) * DT
    assert seq.rf.refocus_time == pytest.approx(mid, abs=DT)


def test_off_grid_timings_are_refused():
    with pytest.raises(ValueError, match="whole"):
        dde(N1, N2, (G1, G2), DELTA, BIG_DELTA, TAU_M + 0.3 * DT, dt=DT)
    with pytest.raises(ValueError, match="mixing_time"):
        dde(N1, N2, (G1, G2), DELTA, BIG_DELTA, -DT, dt=DT)
