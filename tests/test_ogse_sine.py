"""The oracle for ``ogse(shape="sine")``: the closed-form b of a sine OGSE pair, derived from the definition
``b = γ² ∫ (∫₀ᵗ G dt')² dt``, against the built waveform's numerically integrated b, and the zeroth moment at
the echo.

The sine OGSE pair (Does, Parsons & Gore 2003, MRM 49:206, the oscillating-gradient literature): a block
``G sin(2πf t)`` over ``σ = N/f`` -- ``N`` whole periods -- on each side of the 180, the same block played
twice so the 180 folds the second into ``G_eff = B, -B``. Within a block the moment is
``q(t) = γG(1 - cos 2πf t)/(2πf)`` (a non-zero mean, γG/(2πf)), which returns to zero at the block's end
(whole periods, on a grid where the block is a whole number of steps), so the gap
between the blocks carries no moment and

    b = 2 γ²G²/(2πf)² ∫₀^σ (1 - cos 2πf t)² dt = 2 γ²G²/(2πf)² · 3σ/2 = 3 γ²G²σ/(2πf)²,

independent of the block separation Δ. The tests below state that closed form, check it against a numerical
integration of the definition, and check the built waveform's numerical b against it across N = 1..8.
"""

import re
import warnings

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


def _block_samples(n_cycles, gap):
    """The ideal signed mid-step samples of one block, ``G sin(2πf (k + ½) dt)``, the grid's first sample
    index of block one, and the index step to block two (``Δ/dt``)."""
    sigma, te, n_t = _grid(n_cycles, gap)
    n = int(round(sigma / DT))
    ideal = G * np.sin(2.0 * np.pi * F * (np.arange(n) + 0.5) * DT)
    return ideal, int(round((sigma + gap) / DT))


@pytest.mark.parametrize("n_cycles", [1, 2, 5])
def test_sine_pair_plays_signed_midpoint_samples(n_cycles):
    """The SIGNED samples, not b alone (b is blind to q -> -q, to the polarity of a zero-area block, and to
    the sample clock): block one plays ``G sin(2πf (k + ½) dt)`` in ``G`` and in ``G_eff``; block two plays the
    same samples in ``G`` (the 180 is the other half) and their negation in ``G_eff``; nothing else is played.
    A half-period phase shift negates the samples, a left-edge clock shifts them by half a step, and a lost
    reversal flips ``G_eff`` of block two -- each fails here."""
    ideal, step = _block_samples(n_cycles, GAP)
    n = ideal.size
    seq = _build(n_cycles, GAP, gradient_strengths=G)
    atol = 4 * U32 * G
    for name, sign in (("G", +1.0), ("G_eff", -1.0)):
        a = np.asarray(getattr(seq, name)[0, :, 0] if np.ndim(getattr(seq, name)) == 3 else getattr(seq, name),
                       np.float64)
        i0 = np.flatnonzero(a)[0]
        np.testing.assert_allclose(a[i0:i0 + n], ideal, rtol=0.0, atol=atol)
        np.testing.assert_allclose(a[i0 + step:i0 + step + n], sign * ideal, rtol=0.0, atol=atol)
        played = np.zeros(a.shape, bool)
        played[i0:i0 + n] = played[i0 + step:i0 + step + n] = True
        assert np.all(a[~played] == 0.0)


@pytest.mark.parametrize("n_cycles", [1, 3])
def test_each_block_has_zero_first_moment_at_its_end(n_cycles):
    """The first moment of each block's samples returns to zero at the block's end and peaks at the
    sine's ``2γG/(2πf)`` -- read from the samples (``Σ g dt``), with its sign: positive through block one."""
    seq = _build(n_cycles, GAP, gradient_strengths=G)
    g = np.asarray(seq.G[0, :, 0] if np.ndim(seq.G) == 3 else seq.G, np.float64)
    n = int(round(n_cycles / F / DT))
    i0 = np.flatnonzero(g)[0]
    q = np.cumsum(g[i0:i0 + n]) * DT * GAMMA
    q_peak = 2.0 * GAMMA * G / (2.0 * np.pi * F)
    assert q.min() >= -4 * U32 * q_peak                       # never negative: q = γG(1 - cos)/ω
    assert q.max() == pytest.approx(q_peak, rel=1e-4)
    assert abs(q[-1]) <= 4 * U32 * q_peak                     # back to zero at the block's end


def test_an_off_grid_block_is_refused_by_name():
    """σ = 20 ms on a 3 ms step is 6.67 steps: the sampled block's moment would not return to zero (the
    gap would carry moment into b and the played step could exceed the nominal slope), so the build refuses
    by name rather than playing it."""
    sigma = 1.0 / F
    with pytest.raises(ValueError, match="must be a whole number of steps"):
        dr.ogse([[1.0, 0.0, 0.0]], F, sigma, shape="sine", Delta=sigma + 6e-3, gradient_strengths=G,
                TE=0.06, n_t=21, slew_rate=np.inf)


def test_the_off_grid_slew_case_is_refused_by_the_block_not_the_played_step():
    """The case the played-gradient check used to refuse (``slew_rate=10`` at 50 Hz, 0.03 T/m, ``Delta`` =
    29 ms, an off-grid step) is now refused at the block, by the grid's own name."""
    sigma = 1.0 / F
    with pytest.raises(ValueError, match="must be a whole number of steps"):
        dr.ogse([[1.0, 0.0, 0.0]], F, sigma, shape="sine", Delta=0.029, gradient_strengths=G, slew_rate=10.0)


def test_a_coarse_aligned_grid_holds_zero_moment_and_the_slew_bound():
    """On a coarse grid where σ IS whole (dt = 0.1 ms, 200 steps per period): the block's moment is zero at its
    end, and the played step slope stays under the sine's ideal ``2πfG`` (mean value theorem)."""
    dt = 1e-4
    sigma, te, n_t = _grid(1, GAP, dt=dt)
    bound = 2.0 * np.pi * F * G
    seq = dr.ogse([[1.0, 0.0, 0.0]], F, sigma, shape="sine", Delta=sigma + GAP, gradient_strengths=G,
                  TE=te, n_t=n_t, slew_rate=bound * (1.0 + 1e-6))
    g = np.asarray(seq.G[0, :, 0] if np.ndim(seq.G) == 3 else seq.G, np.float64)
    i0 = np.flatnonzero(g)[0]
    block = g[i0:i0 + int(round(sigma / dt))]
    assert abs(block.sum() * dt * GAMMA) <= 4 * U32 * (2.0 * GAMMA * G / (2.0 * np.pi * F))
    assert np.abs(np.diff(g)).max() / dt <= bound


# ── a timing budget with an explicit TE: the margin must never cut a sine block ───────────────────────────────────

from dmipy_replay.acquisition.timing import SequenceTiming

BUDGET_DT = 1e-5          # s, the grid of the budget builds: σ = 20 ms is exactly 2000 steps
BUDGET_GAP = 4e-3         # s, the refocusing window


def _budget_build(lead, slew_factor, extra_dead=0.0):
    """A sine pair at TE = te_min (+ ``extra_dead``) with a ``SequenceTiming`` budget whose excitation lead-in is
    ``lead``; slew limit ``slew_factor`` × 2πfG (``inf`` for no limit)."""
    sigma = 1.0 / F
    tm = SequenceTiming(t_excite=lead, t_refocus=BUDGET_GAP, t_readout_pre_echo=0.0)
    te = 2.0 * sigma + BUDGET_GAP + 2.0 * lead + extra_dead
    slew = np.inf if np.isinf(slew_factor) else slew_factor * 2.0 * np.pi * F * G
    return dr.ogse([[1.0, 0.0, 0.0]], F, sigma, shape="sine", Delta=sigma + BUDGET_GAP, gradient_strengths=G,
                   TE=te, n_t=int(round(te / BUDGET_DT)) + 1, slew_rate=slew, timing=tm)


def _assert_whole_pair(seq, slew_factor):
    """Zero gap moment, block two's G_eff the negation of block one's, b at the closed form, slew in bound."""
    g = np.asarray(seq.G[0, :, 0], np.float64)
    ge = np.asarray(seq.G_eff[0, :, 0], np.float64)
    on = np.flatnonzero(g)
    runs = np.split(on, np.flatnonzero(np.diff(on) > 1) + 1)
    b1, b2 = runs[0], runs[-1]
    n = int(round(1.0 / F / seq.dt))
    assert len(b1) == len(b2) == n                                 # no sample cut from either block
    ideal = G * np.sin(2.0 * np.pi * F * (np.arange(n) + 0.5) * seq.dt)
    atol = 4 * U32 * G
    np.testing.assert_allclose(g[b1], ideal, rtol=0.0, atol=atol)
    np.testing.assert_allclose(ge[b1], ideal, rtol=0.0, atol=atol)
    np.testing.assert_allclose(ge[b2], -ideal, rtol=0.0, atol=atol)
    q = np.cumsum(ge) * seq.dt * GAMMA
    q_peak = 2.0 * GAMMA * G / (2.0 * np.pi * F)
    assert abs(q[b1[-1] + 1:b2[0]]).max() <= 4 * U32 * q_peak     # the gap carries no moment
    assert abs(q[-1]) <= 4 * U32 * q_peak
    # the closed form is the continuum b; the mid-step grid sum differs from it by (2πf dt)²/12 (a pure
    # discretisation term, 8.2e-7 at dt = 10 µs), which is allowed on top of the PR's 4·U32 rounding tolerance --
    # a cut block is off by 5.8e-6, seven times this
    disc = (2.0 * np.pi * F * seq.dt) ** 2 / 12.0
    assert seq.b()[0] == pytest.approx(_closed_form_b(1), rel=4 * U32 + 1.01 * disc)
    if np.isfinite(slew_factor):
        assert np.abs(np.diff(g)).max() / seq.dt <= slew_factor * 2.0 * np.pi * F * G * (1.0 + 1e-6)


@pytest.mark.parametrize("slew_factor", [np.inf, 1.2, 2.0])
def test_a_margin_that_would_cut_a_sine_block_is_refused_by_name(slew_factor):
    """The probe's case: a 100.5-step lead-in binds the block by half a step at TE = te_min. Dropping its first
    sample would play the second block with the first's polarity in G_eff, leave moment in the gap and a 1.5× first
    step; the build refuses by name instead, at every slew limit (not by the played-step check)."""
    with pytest.raises(ValueError, match="must be played whole"):
        _budget_build(1.005e-3, slew_factor)


@pytest.mark.parametrize("slew_factor", [np.inf, 1.2, 2.0])
@pytest.mark.parametrize("lead", [1.0e-3, 1.5e-3])
def test_a_sine_with_a_budget_and_room_plays_whole_blocks(lead, slew_factor):
    """With a budget and an explicit TE whose margin leaves room (a lead-in on the grid, or one with dead time to
    spare), the build plays both blocks whole: zero gap moment, the reversal, closed-form b, slew in bound."""
    _assert_whole_pair(_budget_build(lead, slew_factor), slew_factor)


@pytest.mark.parametrize("slew_factor", [np.inf, 1.2, 2.0])
def test_a_sine_with_a_budget_and_dead_time_plays_whole_blocks(slew_factor):
    _assert_whole_pair(_budget_build(1.005e-3, slew_factor, extra_dead=2e-3), slew_factor)


# ── the default grid: a refusal names an n_t that works ──────────────────────────────────────────────────────────

def _default_sine(**kwargs):
    kwargs.setdefault("gradient_strengths", 0.05)
    return dr.ogse([[1.0, 0.0, 0.0]], F, 0.02, shape="sine", **kwargs)


def _assert_whole_and_closed_form(seq, amplitude=0.05):
    """The block (0.02 s) is a whole number of steps and the numeric b is the closed form's."""
    n_steps = 0.02 / float(seq.dt() if callable(seq.dt) else seq.dt)
    assert abs(n_steps - round(n_steps)) < 1e-6
    np.testing.assert_allclose(np.asarray(seq.b(), np.float64).ravel()[0], _closed_form_b(1, amplitude), rtol=1e-4)


def test_a_default_grid_sine_builds_whole_or_its_refusal_names_a_working_n_t():
    """With the default ``n_t = 1000`` and no gap the block is 499.5 steps: the call either builds whole, or its
    refusal names an ``n_t`` with which the same call builds whole."""
    try:
        seq = _default_sine()
    except ValueError as err:
        found = re.search(r"n_t=(\d+)", str(err))
        assert found, f"the refusal names no n_t: {err}"
        assert int(found.group(1)) != 1000
        seq = _default_sine(n_t=int(found.group(1)))
    _assert_whole_and_closed_form(seq)


@pytest.mark.parametrize("extra", [dict(), dict(Delta=0.03), dict(TE=0.0503)], ids=["no-gap", "delta", "explicit-te"])
def test_the_n_t_a_sine_refusal_names_builds(extra):
    """Whatever the timing, a refused default-grid sine names an ``n_t`` that the identical call builds with."""
    with pytest.raises(ValueError, match=r"n_t=\d+") as excinfo:
        _default_sine(**extra)
    n_t = int(re.search(r"n_t=(\d+)", str(excinfo.value)).group(1))
    _assert_whole_and_closed_form(_default_sine(n_t=n_t, **extra))


# ── the named n_t is found by building with it: every row, its placement, the search's endpoint, its minimum ──────

def _row_call(directions, freq, duration, **kwargs):
    kwargs.setdefault("gradient_strengths", 0.005)
    kwargs.setdefault("slew_rate", np.inf)
    return dr.ogse(directions, freq, duration, shape="sine", **kwargs)


def _named_n_t(call, **kwargs):
    """The ``n_t`` a refused call names (the call must be refused with one)."""
    with pytest.raises(ValueError, match=r"n_t=\d+") as excinfo:
        call(**kwargs)
    return int(re.search(r"n_t=(\d+)", str(excinfo.value)).group(1))


def _builds(call, n_t, **kwargs):
    try:
        call(n_t=n_t, **kwargs)
    except ValueError:
        return False
    return True


def _first_building(call, start, stop, **kwargs):
    """The smallest ``n_t`` in ``(start, stop]`` with which the call builds, by building with each in turn."""
    return next((n for n in range(start + 1, stop + 1) if _builds(call, n, **kwargs)), None)


def _placement_case_a():
    """A block whose whole-step grid would start the first block before the first sample."""
    f = 23.0
    sigma = 1 / f
    kw = dict(Delta=sigma + 0.0017, TE=2 * sigma + 0.0017)
    return (lambda **k: _row_call([[1, 0, 0]], f, sigma, **kw, **k)), {}


def _placement_case_b():
    """A block that is a whole number of steps whose grid has room for one step fewer than the block needs."""
    kw = dict(Delta=0.024, TE=0.04601,
              timing=SequenceTiming(t_excite=0.001005, t_refocus=0.004, t_readout_pre_echo=0.0))
    return (lambda **k: _row_call([[1, 0, 0]], 50.0, 0.02, **kw, **k)), {}


@pytest.mark.parametrize("case", [_placement_case_a, _placement_case_b], ids=["starts-before-sample-0", "one-step-short"])
def test_the_named_n_t_builds_where_the_block_is_placed(case):
    """The hint is checked by the placement the builder uses: the call with the named ``n_t`` builds."""
    call, kw = case()
    named = _named_n_t(call, **kw)
    assert _builds(call, named), f"n_t={named} does not build"


def test_the_named_n_t_for_a_placement_failure_is_the_first_that_builds():
    call, _ = _placement_case_b()
    named = _named_n_t(call)
    assert named == 9203
    assert not any(_builds(call, n) for n in range(1001, named, 211))


def _two_rows():
    return (lambda **k: _row_call([[1, 0, 0], [1, 0, 0]], [50.0, 47.0], [0.02, 1 / 47], TE=0.05, **k)), {}


def test_the_named_n_t_builds_every_row_not_only_the_first_refused():
    call, _ = _two_rows()
    named = _named_n_t(call)
    assert _builds(call, named), f"n_t={named} fails on a later row"


def test_the_named_n_t_for_two_rows_is_the_smallest_that_builds_both():
    call, _ = _two_rows()
    assert _named_n_t(call) == _first_building(call, 1000, 1400) == 1176


def test_the_search_reaches_its_endpoint():
    """The documented range (up to a hundredfold the starting grid) includes its last value."""
    call = lambda **k: _row_call([[1, 0, 0]], 1000.0, 0.001, TE=0.1495, **k)   # noqa: E731
    named = _named_n_t(call, n_t=3)
    assert named == 300
    assert _builds(call, 300)


def test_a_refusal_that_exhausts_the_search_says_so():
    call = lambda **k: _row_call([[1, 0, 0]], 50.0, 0.02, TE=0.040000004, **k)   # noqa: E731
    with pytest.raises(ValueError) as excinfo:
        call(n_t=1000)
    text = str(excinfo.value)
    assert not re.search(r"n_t=\d+", text)
    assert re.search(r"no n_t from 1001 to 100000", text), text


def test_sine_hint_names_the_smallest_larger_grid():
    """50 Hz, a 20 ms block, no gap, TE = 40 ms: the smallest larger grid is 1001, by an independent enumeration."""
    call = lambda **k: _row_call([[1, 0, 0]], 50.0, 0.02, TE=0.04, **k)   # noqa: E731
    assert _first_building(call, 1000, 1100) == 1001
    assert _named_n_t(call) == 1001


# ── the hint is a courtesy: it names a grid only if the whole public call builds, within a stated budget, quietly ──

def test_a_named_n_t_builds_through_the_b_value_solve_and_validation():
    """A finite slew: the layout can be whole at n_t=5 while the b-value cannot be played within the slew. The
    refusal must not name a grid the identical call then refuses."""
    def call(**k):
        return dr.ogse([[1, 0, 0]], 50, 0.02, shape="sine", TE=0.04, bvalues=1e9, slew_rate=1.0, **k)

    with pytest.raises(ValueError) as excinfo:
        call(n_t=3)
    named = re.search(r"n_t=(\d+) (?:would make it whole|builds)", str(excinfo.value))
    assert named is None or _builds(call, int(named.group(1))), str(excinfo.value)
    assert "no n_t found within the first" in str(excinfo.value)


def test_an_exhausting_two_row_refusal_is_bounded_and_states_its_budget():
    import time
    f2 = 1 / 0.019999996
    start = time.monotonic()
    with pytest.raises(ValueError) as excinfo:
        _row_call([[1, 0, 0], [1, 0, 0]], [50.0, f2], [0.02, 0.019999996], TE=0.04, n_t=1000)
    assert time.monotonic() - start < 5.0
    assert re.search(r"no n_t found within the first \d+ candidates above n_t=1000", str(excinfo.value))


def _underflowing_two_rows(**k):
    return _row_call([[1, 0, 0], [1, 0, 0]], [50.0, 47.0], [0.02, 1 / 47], TE=0.05,
                     gradient_strengths=[1e-310, 0.005], **k)


def test_a_failed_probe_leaks_no_warning():
    with np.errstate(under="warn"), warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with pytest.raises(ValueError):
            _underflowing_two_rows()
    assert [str(w.message) for w in seen] == []


def test_a_failed_probe_cannot_replace_the_refusal_under_raising_errstate():
    with np.errstate(under="raise"):
        with pytest.raises(ValueError, match="whole number of steps"):
            _underflowing_two_rows()
