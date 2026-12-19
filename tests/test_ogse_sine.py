"""The oracle for ``ogse(shape="sine")``: the closed-form b of a sine OGSE pair, derived from the definition
``b = γ² ∫ (∫₀ᵗ G dt')² dt``, against the built waveform's numerically integrated b, and the zeroth moment at
the echo.

The sine OGSE pair (Does, Parsons & Gore 2003, MRM 49:206, the oscillating-gradient literature): a block
``G sin(2πf t)`` over ``σ = N/f`` -- ``N`` whole periods -- on each side of the 180, the same block played
twice so the 180 folds the second into ``G_eff = B, -B``. Within a block the moment is
``q(t) = γG(1 - cos 2πf t)/(2πf)``, which returns to zero at the block's end (whole periods), so the gap
between the blocks carries no moment and

    b = 2 γ²G²/(2πf)² ∫₀^σ (1 - cos 2πf t)² dt = 2 γ²G²/(2πf)² · 3σ/2 = 3 γ²G²σ/(2πf)²,

independent of the block separation Δ. The tests below state that closed form, check it against a numerical
integration of the definition, and check the built waveform's numerical b against it across N = 1..8.
"""

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_analytic.constants import GAMMA
from dmipy_replay.sequences import instantaneous

U32 = 2.0 ** -24          # the rounding unit of the float32 the built waveform is held in

F = 50.0                  # Hz, the oscillation frequency of every build here
DT = 1e-6                 # s, the oracle grid step: 20000 steps per period, so σ is whole on the grid
G = 0.03                  # T/m, the amplitude the oracle builds play
GAP = 5e-3                # s between the two blocks (Δ - σ)
DEAD = 5e-3               # s of dead time at each end of the grid

PERIODS = [1, 2, 3, 4, 5, 6, 7, 8]


def _closed_form_b(n_cycles, amplitude=G, frequency=F):
    """``b = 3γ²G²σ/(2πf)²`` of a sine OGSE pair with ``σ = N/f`` (Does, Parsons & Gore 2003, MRM 49:206)."""
    sigma = n_cycles / frequency
    return 3.0 * GAMMA ** 2 * amplitude ** 2 * sigma / (2.0 * np.pi * frequency) ** 2


def _grid(n_cycles, gap, dt=DT):
    """``(σ, TE, n_t)``: the block duration, an echo time with dead time at both ends, and a grid of step
    ``dt`` -- so σ is a whole number of steps, every block fits whole, and the 180 sits in the gap."""
    sigma = n_cycles / F
    te = 2.0 * sigma + gap + 2.0 * DEAD
    return sigma, te, int(round(te / dt)) + 1


def _build(n_cycles, gap, **kwargs):
    sigma, te, n_t = _grid(n_cycles, gap)
    return dr.ogse([[1.0, 0.0, 0.0]], F, sigma, shape="sine", Delta=sigma + gap, TE=te, n_t=n_t,
                   slew_rate=np.inf, **kwargs)


def _simpson(f, a, b, intervals):
    """Simpson's rule on ``intervals`` (even) subintervals of [a, b]; numpy's pairwise sum keeps the
    rounding near log2(n)·eps, far below the truncation error's own scale here."""
    h = (b - a) / intervals
    y = f(a + h * np.arange(intervals + 1))
    return h / 3.0 * (y[0] + y[-1] + 4.0 * y[1:-1:2].sum() + 2.0 * y[2:-1:2].sum())


@pytest.mark.parametrize("n_cycles", PERIODS)
def test_the_closed_form_is_the_definition_integrated_numerically(n_cycles):
    """From ``b = γ²∫(∫₀ᵗ G dt')²dt`` with ``G = G sin(2πf t)``: the moment at each of the block's ``N``
    peaks is ``2γG/(2πf)`` (Simpson integration of the gradient, against the antiderivative
    ``q = γG(1-cos 2πft)/(2πf)``), the moment returns to zero at the block's end (whole periods, so the gap
    carries none), and ``b = 2∫₀^σ q²dt = 3γ²G²σ/(2πf)²`` (Simpson integration of ``q²``). Source: Does,
    Parsons & Gore 2003, MRM 49:206."""
    sigma = n_cycles / F
    w = 2.0 * np.pi * F
    q_scale = 2.0 * GAMMA * G / w

    for m in range(n_cycles):                                   # the moment at each peak, from the definition
        t = (2 * m + 1) / (2.0 * F)
        q_num = GAMMA * _simpson(lambda x: G * np.sin(w * x), 0.0, t, 200000)
        assert q_num == pytest.approx(q_scale, rel=1e-12)

    q_end = GAMMA * _simpson(lambda x: G * np.sin(w * x), 0.0, sigma, 200000)
    assert abs(q_end) <= 1e-12 * q_scale                        # whole periods: q returns to zero at σ

    q_closed = lambda t: GAMMA * G * (1.0 - np.cos(w * t)) / w  # the antiderivative the peaks verified
    b_num = 2.0 * _simpson(lambda t: q_closed(t) ** 2, 0.0, sigma, 200000)   # two blocks, no gap moment
    assert b_num == pytest.approx(_closed_form_b(n_cycles), rel=1e-12)


@pytest.mark.parametrize("n_cycles", PERIODS)
def test_the_built_waveforms_b_matches_the_closed_form(n_cycles):
    """The built waveform's numerically integrated b against the closed form, across N = 1..8 whole periods.

    The waveform is held in float32, so its numerical b can match the closed form only to the float32
    rounding (``4 U32``, the package's read-back standard); the grid step DT holds the mid-step sampling
    term ``(ω·dt)²/12`` at 8.2e-9 (ω = 2π·50 Hz), well inside that allowance. ``encoding.bvalues`` is
    integrated in float64 at build time, so it is held to the sampling term alone."""
    seq = _build(n_cycles, GAP, gradient_strengths=G)
    b_cf = _closed_form_b(n_cycles)
    assert seq.b()[0] == pytest.approx(b_cf, rel=4 * U32)
    assert seq.encoding.bvalues[0] == pytest.approx(b_cf, rel=1e-7)


@pytest.mark.parametrize("n_cycles", PERIODS)
def test_the_zeroth_moment_is_zero_at_the_echo(n_cycles):
    """``q(TE) = 0`` -- the 180 folds the second block into ``G_eff = B, -B`` -- and ``q`` is zero through
    the gap between the blocks, each block returning the moment to zero at its own end (whole periods).
    That gap property is what the closed form's independence of Δ rests on."""
    seq = _build(n_cycles, GAP, gradient_strengths=G)
    assert seq.refocusing_residual <= 1e-12
    g = np.asarray(seq.G_eff[0, :, 0], np.float64)
    q = np.cumsum(g) * seq.dt * GAMMA
    on = np.flatnonzero(g)
    between = np.zeros(g.shape, bool)
    between[on[0]:on[-1]] = True
    gap_idx = np.flatnonzero(between & (g == 0.0))
    assert gap_idx.size > 0
    assert np.abs(q[gap_idx]).max() <= 1e-12 * np.abs(q).max()


def test_the_b_is_independent_of_the_block_separation():
    """The gap carries no moment, so Δ does not enter the closed form: two block separations build the same
    b, each matching it."""
    for gap in (GAP, 9e-3):
        seq = _build(3, gap, gradient_strengths=G)
        assert seq.b()[0] == pytest.approx(_closed_form_b(3), rel=4 * U32)


@pytest.mark.parametrize("n_cycles", PERIODS)
def test_the_bvalues_argument_realises_the_closed_form_amplitude(n_cycles):
    """With ``bvalues`` the amplitude is solved so the numeric b is the target; the closed form predicts
    that amplitude, ``g = sqrt(b·(2πf)²/(3γ²σ))``, to the mid-step sampling term ``(ω·dt)²/24`` of this
    coarser grid (4.1e-7 at dt = 1e-5, F = 50 Hz)."""
    dt = 1e-5
    sigma, te, n_t = _grid(n_cycles, GAP, dt=dt)
    b_target = 1e9
    seq = dr.ogse([[1.0, 0.0, 0.0]], F, sigma, shape="sine", Delta=sigma + GAP, bvalues=b_target,
                  TE=te, n_t=n_t, slew_rate=np.inf)
    g_cf = np.sqrt(b_target * (2.0 * np.pi * F) ** 2 / (3.0 * GAMMA ** 2 * sigma))
    assert seq.encoding.gradient_strengths[0] == pytest.approx(g_cf, rel=1e-5)
    assert seq.b()[0] == pytest.approx(b_target, rel=1e-7)


def test_a_fractional_period_count_is_refused_by_name():
    sigma, te, n_t = _grid(2, GAP)
    with pytest.raises(ValueError, match="the number of periods f sigma of a sine OGSE block must be whole"):
        dr.ogse([[1.0, 0.0, 0.0]], F, sigma + 0.5 / F, shape="sine", gradient_strengths=G, TE=te, n_t=n_t)


def test_an_over_slew_sine_is_refused_by_name():
    sigma, te, n_t = _grid(2, GAP)
    with pytest.raises(ValueError, match=r"a sine at 50\.0 Hz and 0\.5000 T/m slews at 157\.1 T/m/s, "
                                         r"above the 100\.0 T/m/s limit"):
        dr.ogse([[1.0, 0.0, 0.0]], F, sigma, shape="sine", gradient_strengths=0.5, slew_rate=100.0,
                TE=te, n_t=n_t)


def test_an_unknown_shape_is_refused_by_name():
    sigma, te, n_t = _grid(2, GAP)
    with pytest.raises(ValueError, match="ogse shape must be 'trapezoid', 'cosine' or 'sine'"):
        dr.ogse([[1.0, 0.0, 0.0]], F, sigma, shape="triangle", gradient_strengths=G, TE=te, n_t=n_t)


def test_a_finite_slew_sine_holds_the_limit_without_edge_ramps():
    """A sine starts and ends at zero, so it needs no edge ramp: its own slope ``2πfG`` is what the slew
    limit binds, the build at a finite slew plays the same samples as the instantaneous limit, and a
    quarter period ``1/(4f)`` is declared as its rise time."""
    sigma, te, n_t = _grid(2, GAP)
    seq = dr.ogse([[1.0, 0.0, 0.0]], F, sigma, shape="sine", Delta=sigma + GAP, gradient_strengths=G,
                  TE=te, n_t=n_t, slew_rate=200.0)
    assert seq.encoding.gradient_rise_time[0] == pytest.approx(0.25 / F)
    assert seq.b()[0] == pytest.approx(_closed_form_b(2), rel=4 * U32)
    sq = instantaneous(seq)
    np.testing.assert_array_equal(np.asarray(sq.G), np.asarray(seq.G))
