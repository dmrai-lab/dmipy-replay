"""Double diffusion encoding: two PGSE blocks (directions n1, n2) separated by a mixing time.

Oracles (Shemesh et al., "Conventional and double diffusion encoding", J. Chem. Phys. 2010; Mitra, Phys. Rev. B 51,
15074, 1995): for non-overlapping square blocks the cross term of the b-tensor vanishes,
``B = b1 n1 n1^T + b2 n2 n2^T`` with ``b_k = (gamma G_k delta)^2 (Delta - delta/3)`` (Stejskal-Tanner), and for free
diffusion ``E = exp(-<B, D>)``.
"""
import numpy as np
import pytest
from dmipy_analytic.constants import GAMMA

from dmipy_replay import ScannerSequence
from dmipy_replay.sequences import builders, dde, instantaneous

DT = 1e-4
DELTA, BIG_DELTA, TAU_M = 8e-3, 20e-3, 10e-3
G1, G2 = 0.04, 0.03
N1 = np.array([1.0, 0.0, 0.0])
N2 = np.array([0.6, 0.0, 0.8])
ATOL_REL = 1e-4  # Relative tolerance for the free-diffusion signal.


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
    relative_error = DT**2 / (3 * DELTA * (BIG_DELTA - DELTA / 3))
    rounding = 4 * np.finfo(np.float32).eps
    np.testing.assert_allclose(B, expected, rtol=0, atol=(relative_error + rounding) * np.trace(expected))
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


@pytest.mark.parametrize("scale", [2.0, 0.125])
def test_second_direction_is_normalized(scale):
    np.testing.assert_array_equal(_build(n2=scale * N2).G_eff, _build().G_eff)


def test_build_spec_round_trips_two_rows():
    seq = dde([2 * N1, 3 * N2], [0, 2, 0], [[G1, G2], [G2, G1]],
              DELTA, BIG_DELTA, TAU_M, dt=DT)
    assert isinstance(seq, ScannerSequence)
    assert seq.n_meas == 2
    lobes = _lobe_moments(seq)
    np.testing.assert_allclose(seq.G_eff[1, lobes[0][0]], G2 * N2)
    name, kwargs = seq.build_spec
    assert seq.family == name == "dde"
    for rebuilt in (getattr(builders, name)(**kwargs), instantaneous(seq)):
        np.testing.assert_array_equal(rebuilt.G, seq.G)
        np.testing.assert_array_equal(rebuilt.btensor(), seq.btensor())
        assert rebuilt.rf == seq.rf
        assert rebuilt.T == seq.T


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


@pytest.mark.parametrize("mixing_steps", [2, 4, 10, 100])
def test_the_180_sits_in_the_middle_of_the_mixing_time(mixing_steps):
    seq = _build(tau_m=mixing_steps * DT)
    lobes = _lobe_moments(seq)
    mid = 0.5 * (lobes[1][1] + lobes[2][0]) * DT
    rounding = np.finfo(float).eps * seq.T
    assert seq.rf.refocus_time == pytest.approx(mid, abs=rounding, rel=0)
    assert seq.rf.gate_integral(seq.T) == pytest.approx(0, abs=rounding, rel=0)


@pytest.mark.parametrize("mixing_steps", [1, 3, 5])
def test_odd_mixing_samples_are_refused(mixing_steps):
    with pytest.raises(ValueError, match=r"mixing_time.*even"):
        _build(tau_m=mixing_steps * DT)


@pytest.mark.parametrize(("width", "separation"), [(1, 1), (2, 3), (3, 3)])
def test_coarse_grid_gives_identical_blocks_equal_b(width, separation):
    delta, Delta = width * DT, separation * DT
    seq = dde(N1, [0, 1, 0], G1, delta, Delta, 2 * DT, dt=DT)
    b = seq.btensor()[0]
    np.testing.assert_allclose(b[0, 0], b[1, 1], rtol=8 * np.finfo(float).eps, atol=0)

    # Each ramp integrates a quadratic. The two trapezoidal errors sum to
    # (gamma G)^2 delta dt^2 / 3; the plateau integrates exactly.
    slope = GAMMA * G1
    exact = (slope * delta) ** 2 * (Delta - delta / 3)
    discretization = slope**2 * delta * DT**2 / 3
    rounding = 4 * np.finfo(np.float32).eps * (exact + discretization)
    np.testing.assert_allclose(b, np.diag([exact, exact, 0]), rtol=0, atol=discretization + rounding)


@pytest.mark.parametrize("directions", [N2, N2[None]])
def test_g_measurements_broadcast_shared_directions(directions):
    amplitudes = [[G1, G2], [G2, -G1]]
    seq = _build(n2=directions, G=amplitudes)
    assert seq.n_meas == 2
    for waveform, pair in zip(seq.G, amplitudes, strict=True):
        np.testing.assert_array_equal(waveform, _build(G=pair).G[0])


@pytest.mark.parametrize("amplitudes", [G1, (G1, G2), [[G1, G2]]])
def test_direction_measurements_broadcast_shared_amplitudes(amplitudes):
    seq = _build(n2=[N1, N2], G=amplitudes)
    assert seq.n_meas == 2
    for waveform, direction in zip(seq.G, (N1, N2), strict=True):
        np.testing.assert_array_equal(waveform, _build(n2=direction, G=amplitudes).G[0])


@pytest.mark.parametrize(("name", "value"), [
    ("dt", np.inf), ("dt", 0), ("dt", [DT]),
    ("delta", None), ("delta", 0), ("delta", DELTA + DT / 2),
    ("Delta", np.nan), ("Delta", DT), ("Delta", BIG_DELTA + DT / 2),
    ("mixing_time", np.inf), ("mixing_time", 0), ("mixing_time", -DT),
    ("G", np.nan), ("G", [G1, np.inf]), ("G", [G1, G1, G1]), ("G", np.empty((0, 2))),
    ("G", [[G1], [G2]]), ("G", "invalid"), ("G", np.array([G1 + 1j, G2])),
    ("G", float(np.finfo(np.float32).max) * 2),
    ("n1", [1, 0]), ("n1", [0, 0, 0]), ("n1", np.empty((0, 3))), ("n1", None),
    ("n2", [np.nan, 0, 0]), ("n2", [[[1, 0, 0]]]), ("n2", [[1, 0], [1]]),
])
def test_invalid_input_is_refused_by_name(name, value):
    kwargs = dict(n1=N1, n2=N2, G=G1, delta=DELTA, Delta=BIG_DELTA, mixing_time=TAU_M, dt=DT)
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        dde(**(kwargs | {name: value}))


@pytest.mark.parametrize(("n1", "n2", "G", "names"), [
    ([N1, N2], [N1, N2, N1], G1, r"n1.*n2"),
    ([N1, N2, N1], N2, [[G1, G2], [G2, G1]], r"n1.*G"),
    (N1, [N1, N2], [[G1, G2], [G2, G1], [G1, G2]], r"n2.*G"),
])
def test_conflicting_measurement_counts_are_refused_by_name(n1, n2, G, names):
    with pytest.raises(ValueError, match=names):
        dde(n1, n2, G, DELTA, BIG_DELTA, TAU_M, dt=DT)


def test_off_grid_timings_are_refused():
    with pytest.raises(ValueError, match="whole"):
        dde(N1, N2, (G1, G2), DELTA, BIG_DELTA, TAU_M + 0.3 * DT, dt=DT)
    with pytest.raises(ValueError, match="mixing_time"):
        dde(N1, N2, (G1, G2), DELTA, BIG_DELTA, -DT, dt=DT)
