"""A refocusing pulse between two samples: the step that holds it counts its time on each side.

On a grid of an odd number of steps (``n_t = 1000`` is 999 of them, the default of ``pgse`` and ``ogse``) the 180 at TE/2
lies in the middle of a step. It used to be played at the next sample, so a static field acted over one more step before
the pulse than after it and the echo kept that step's phase. ``RFSchedule.step_sign`` is the one rule (a step that holds a
refocusing pulse takes ``f`` of its time before and ``1 - f`` after); these tests hold every builder with a refocusing
pulse to it, at its default grid and at an even and an odd number of samples.
"""
from dataclasses import replace

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.acquisition.rf import RFEvent, RFSchedule
from dmipy_replay.phantom.substrates import FreeWater
from dmipy_replay.replay import pathways
from dmipy_replay.replay._replay_kernel import field_gate as kernel_field_gate
from dmipy_replay.replay.phantom import ReplayPhantom
from dmipy_replay.replay.reuse import field_gate as reuse_field_gate
from dmipy_replay.sequences import builders as B

Z = [[0.0, 0.0, 1.0]]
X, Y = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]
DT = 1e-4


def _kw(n_t, name="n_t"):
    return {} if n_t is None else {name: n_t}


# every builder with a refocusing pulse, at its default and at an even and an odd number of samples (n_t, or n_t_per_echo)
CASES = {
    "pgse": (lambda n: B.pgse(Z, 0.010, 0.030, bvalues=[1e9], **_kw(n)), [None, 1000, 1001, 1234, 777]),
    "pgse-TE": (lambda n: B.pgse(Z, 0.010, 0.030, bvalues=[1e9], TE=0.060, **_kw(n)), [None, 1000, 1001]),
    "pgse-ramped-budget": (lambda n: B.pgse(Z, 0.010, 0.030, bvalues=[1e9], TE=0.090, timing=_budget(), **_kw(n)),
                           [None, 1000, 1001]),
    "ogse-trapezoid": (lambda n: B.ogse(Z, 100.0, 0.020, bvalues=[1e8], TE=0.060, slew_rate=np.inf, **_kw(n)), [None, 1000, 1002, 1001]),
    "ogse-cosine": (lambda n: B.ogse(Z, 100.0, 0.020, shape="cosine", bvalues=[1e8], TE=0.060, **_kw(n)), [None, 1000, 1001]),
    "cpmg": (lambda n: B.cpmg(4, 0.02, gradient_directions=Z, bvalues=[1e8], **_kw(n, "n_t_per_echo")), [None, 100, 101, 77]),
    "cpmg-alternate": (lambda n: B.cpmg(4, 0.02, gradient_directions=Z, bvalues=[1e8], polarity="alternate",
                                       **_kw(n, "n_t_per_echo")), [None, 100, 101]),
    "splice": (lambda n: B.splice(Z, 0.005, 0.02, 3, 0.01, bvalues=[1e8], TE_prep=0.04, **_kw(n, "n_t_per_echo")),
               [None, 40, 41]),
    "dde": (lambda n: B.dde(X, Y, 0.04, 20 * DT, 30 * DT, 10 * DT, dt=DT, TE=None if n is None else n * DT), [None, 116, 115]),
    "tde": (lambda n: B.tde(X, Y, Z[0], 0.04, 20 * DT, 30 * DT, 10 * DT, dt=DT, TE=None if n is None else n * DT),
            [None, 176, 175]),
    "mde": (lambda n: B.mde([X, Y, Z[0]], 20 * DT, 30 * DT, [10 * DT, 10 * DT], G=0.04, dt=DT,
                            TE=None if n is None else n * DT), [None, 176, 175]),
    "constant_gradient": (lambda n: B.constant_gradient(0.01, 0.05, gradient_directions=Z, **_kw(n, "n_t_per_echo")),
                          [None, 100, 40]),
    "constant_gradient-train": (lambda n: B.constant_gradient(0.01, 0.06, n_echoes=3, gradient_directions=Z,
                                                              **_kw(n, "n_t_per_echo")), [None, 100]),
    "from_btensor": (lambda n: _btensor(1000 if n is None else n), [None, 1000, 1001]),
}


def _budget():
    from dmipy_replay.acquisition.timing import SequenceTiming
    return SequenceTiming(t_excite=2e-3, t_refocus=4e-3, t_readout_pre_echo=3e-3)


def _btensor(n_t):
    """The same lobes twice and a 180 between them, played through to the step before the readout."""
    G = np.zeros((1, n_t, 3), np.float32)
    k = n_t - 1
    G[0, 20:k // 2 - 20, 2] = 0.03
    G[0, k - (k // 2 - 20):k - 20, 2] = 0.03
    return B.from_btensor_waveform(G, 6e-2 / k)


def _cases():
    for name, (make, ns) in CASES.items():
        for n in ns:
            yield pytest.param(make, n, id=f"{name}-{'default' if n is None else n}")


def _echo_moments(seq):
    """At every readout: the sum of the effective gate over the steps before it, and the zeroth moment of ``G_eff`` (T s/m)."""
    gate = np.asarray(seq.effective_gate, np.float64)
    G_eff = np.asarray(seq.G_eff, np.float64)
    for i in seq.readout:
        yield gate[:i].sum(), np.abs(G_eff[:, :i].sum(axis=1)).max() * seq.dt


@pytest.mark.parametrize("make, n", list(_cases()))
def test_the_effective_gate_integrates_to_zero_over_every_echo(make, n):
    seq = make(n)
    for gate_sum, moment in _echo_moments(seq):
        assert gate_sum == pytest.approx(0.0, abs=1e-5)       # in steps: float32 shares
        assert moment < 1e-6 * max(1e-3, float(np.abs(seq.G).max()) * seq.dt * seq.n_t)


@pytest.mark.parametrize("make, n", list(_cases()))
def test_a_static_off_resonance_gives_a_real_echo(make, n):
    """The phase a uniform field accrues through the gate, read the way the replay's field tier and the reuse ladders read it
    (the gate on the pack's grid, per block end; the gate on the sequence's grid): zero, and the phantom's exact integral
    agrees with it."""
    seq = make(n)
    gamma_dB0 = 2 * np.pi * 42.576e6 * 0.24e-6 * 7.0                 # 0.24 ppm at 7 T, rad / s
    for i in seq.readout:
        exact = ReplayPhantom.gate_integral(seq) if len(seq.readout) == 1 else 0.0
        steps = np.asarray(seq.effective_gate, np.float64)[:i].sum() * seq.dt
        assert abs(gamma_dB0 * steps) < 1e-6 * gamma_dB0 * seq.dt
        assert abs(gamma_dB0 * exact) < 1e-6 * gamma_dB0 * seq.dt
    if len(seq.readout) == 1:
        dt_pack = seq.dt * 2.5                                          # a pack grid that does not divide the sequence's
        n_pack = int(seq.echo_idx * seq.dt / dt_pack) + 1
        w = np.asarray(kernel_field_gate(seq, n_pack + 1, dt_pack), np.float64)
        assert abs(gamma_dB0 * w.sum() * dt_pack) < 5e-6 * gamma_dB0 * dt_pack * 2 + 1e-3 * gamma_dB0 * seq.dt   # the partial last block
        assert abs(reuse_field_gate(seq).sum() * seq.dt) < 1e-5 * seq.dt


def test_the_default_spin_echo_refocuses_a_static_field_completely():
    seq = dr.pgse(Z, 0.010, 0.030, bvalues=[1e9], TE=0.060)
    assert seq.n_t == 1000
    assert float(np.asarray(seq.effective_gate, np.float64)[:seq.echo_idx].sum()) == pytest.approx(0.0, abs=1e-6)
    # the step that holds the 180 counts half its time on each side
    assert float(seq.effective_gate[499]) == 0.0
    assert set(np.unique(seq.effective_gate)) == {-1.0, 0.0, 1.0}


def test_a_gradient_played_through_the_pulse_step_is_balanced_by_the_shares():
    """A steady gradient through a 180 in the middle of a step: its effective moment is zero, which the sample read gave
    one step short of (the old gate left ``G dt``)."""
    n_t = 1000
    G = np.zeros((1, n_t, 3), np.float32)
    G[0, :-1, 2] = 0.02
    seq = B.from_btensor_waveform(G, 5e-5)
    assert float(np.abs(np.asarray(seq.G_eff, np.float64)[0].sum(axis=0)).max()) * seq.dt < 1e-9
    assert seq.refocusing_residual < 1e-6


# ── the rule itself ───────────────────────────────────────────────────────────────────────────────────────────────

def test_pulse_in_step_is_the_share_of_the_step_before_the_pulse():
    from dmipy_replay.acquisition.rf import pulse_in_step
    t = np.arange(11) * 1.0
    assert pulse_in_step(t, 4.25) == (4, 0.25)
    assert pulse_in_step(t, 4.5) == (4, 0.5)
    assert pulse_in_step(t, 4.0) is None                    # on a sample
    assert pulse_in_step(t, 4.0 + 1e-14) is None            # on a sample to rounding
    assert pulse_in_step(t, 10.0) is None and pulse_in_step(t, 11.5) is None and pulse_in_step(t, -1.0) is None
    assert pulse_in_step(np.array([0.0]), 0.5) is None


def test_step_sign_takes_the_shares_of_a_refocusing_pulse_and_nothing_else():
    t = np.arange(11) * 1.0
    se = RFSchedule([RFEvent(0.0, 90, "Mz→Mxy"), RFEvent(4.25, 180, "refocus")])
    s = se.step_sign(t)
    assert s[:4].tolist() == [1.0] * 4 and s[5:].tolist() == [-1.0] * 6
    assert float(s[4]) == pytest.approx(0.25 - 0.75)
    # the sum over the steps is the exact integral of the sign
    assert float(s[:-1].sum()) == pytest.approx(se.gate_integral(10.0), abs=1e-6)
    # two refocusing pulses in one step: the integral of the alternating sign
    two = RFSchedule([RFEvent(0.0, 90, "Mz→Mxy"), RFEvent(4.25, 180, "refocus"), RFEvent(4.5, 180, "refocus")])
    assert float(two.step_sign(t)[4]) == pytest.approx(0.25 - 0.25 + 0.5)
    assert float(two.step_sign(t)[:-1].sum()) == pytest.approx(two.gate_integral(10.0), abs=1e-6)
    # a recall keeps its sample (its gate is the transverse one), and so does a sample on a pulse
    ste = RFSchedule([RFEvent(0.0, 90, "Mz→Mxy"), RFEvent(2.0, 90, "store"), RFEvent(6.5, 90, "recall")])
    assert ste.step_sign(t).tolist() == ste.sign(t).tolist()
    on = RFSchedule([RFEvent(0.0, 90, "Mz→Mxy"), RFEvent(5.0, 180, "refocus")])
    assert on.step_sign(t).tobytes() == on.sign(t).tobytes()


def test_a_free_decay_and_a_pulse_on_a_sample_are_unchanged_byte_for_byte():
    cases = [dr.gre(0.04, gradient_directions=Z, bvalues=[1e8], delta=0.005, Delta=0.01, n_t=500),
             dr.pgse(Z, 0.010, 0.030, bvalues=[1e9], TE=0.060, n_t=1001),
             dr.cpmg(3, 0.01, n_t_per_echo=100), dr.constant_gradient(0.01, 0.05, gradient_directions=Z),
             dr.pgste(Z, 0.005, 0.03, bvalues=[1e9], n_t=999)]
    for seq in cases:
        t = np.arange(seq.n_t) * seq.dt
        assert seq.rf.step_sign(t).tobytes() == seq.rf.sign(t).tobytes()
        expected = seq.rf.sign(t) if seq._transverse is None else seq.rf.sign(t) * np.asarray(seq._transverse, np.float32)
        assert np.asarray(seq.effective_gate).tobytes() == np.asarray(expected, np.float32).tobytes()


def test_the_free_decay_has_no_pulse_to_place():
    gre = dr.gre(0.04, gradient_directions=Z, bvalues=[1e8], delta=0.005, Delta=0.01, n_t=500)
    assert set(np.unique(gre.effective_gate)) == {1.0}


def test_no_builder_changes_its_b_or_timing_by_the_rule():
    """The shares touch the one step that holds the pulse, which the pair builders leave empty: b, G and TE are the sample
    rule's to float32."""
    for make, n in ((CASES["pgse"][0], None), (CASES["ogse-cosine"][0], None), (CASES["dde"][0], 115)):
        seq = make(n)
        t = np.arange(seq.n_t) * seq.dt
        old = seq.G.astype(np.float64) * seq.rf.sign(t)[None, :, None]
        new = np.asarray(seq.G_eff, np.float64)
        assert np.abs(new - old).max() == 0.0
        assert seq.rf.refocus_time == pytest.approx(seq.T / 2.0, rel=1e-12)


@pytest.mark.parametrize("fraction", [0.1, 0.3, 0.5, 0.75, 0.9])
def test_the_gate_integral_is_the_exact_one_for_a_pulse_anywhere_in_a_step(fraction):
    """The sum of the steps' gate is the integral the schedule gives with the pulse at its instant, for a pulse at any share
    of a step (not only the middle, where the two shares are equal), and the step holds ``2 f - 1``."""
    dt, k = 1e-4, 480
    t = np.arange(1001) * dt
    t180 = (k + fraction) * dt
    rf = RFSchedule([RFEvent(0.0, 90, "Mz→Mxy"), RFEvent(t180, 180, "refocus")])
    gate = rf.step_sign(t)
    T = 1000 * dt
    assert float(gate[:-1].astype(np.float64).sum()) * dt == pytest.approx(rf.gate_integral(T), abs=1e-6 * dt)
    assert float(gate[:-1].astype(np.float64).sum()) * dt == pytest.approx(t180 - (T - t180), abs=1e-6 * dt)
    assert float(gate[k]) == pytest.approx(2.0 * fraction - 1.0, abs=1e-6)


# ── the readers that carry their own gate ─────────────────────────────────────────────────────────────────────────

def test_a_pathways_gate_counts_the_step_that_holds_the_pulse_as_the_sequence_does():
    seq = dr.pgse(Z, 0.010, 0.030, bvalues=[1e9], TE=0.060)           # 999 steps: the 180 at 499.5
    edges = [0.0, 499.5 * seq.dt, 999 * seq.dt]
    s = pathways.gate_sign(("F+", "F-"), edges, seq.n_t, seq.dt)
    assert float(s[499]) == pytest.approx(0.0, abs=1e-12)
    assert float(s[:-1].sum()) == pytest.approx(0.0, abs=1e-9)
    # a stored interval keeps its samples
    z = pathways.gate_sign(("F+", "Z", "F-"), [0.0, 10.25 * seq.dt, 20.25 * seq.dt, 30 * seq.dt], 31, seq.dt)
    assert set(np.unique(z)) <= {-1.0, 0.0, 1.0}


def test_a_time_segment_may_end_at_the_pulse_and_one_across_it_is_refused():
    """The segments of a partition are sorted by the sign they hold: the half before a mid-step 180 is one segment (as it
    was when the pulse was played at the next sample), and a segment across the pulse is refused by name."""
    from dmipy_replay.replay.time_segments import Partition
    seq = dr.pgse(Z, 0.010, 0.030, bvalues=[1e9], TE=0.060)           # 999 steps: the 180 at 499.5
    half = 499.5 * seq.dt
    assert Partition.of("before", seq, [(0.0, half)]).gate == (1,)
    lobes = Partition.of("lobes", seq).gate
    assert set(lobes) == {1, -1} and list(lobes) == sorted(lobes, reverse=True)      # + before the pulse, - after it
    with pytest.raises(ValueError, match="changes sign"):
        Partition.of("across", seq, [(0.0, 2.0 * half)])


def _splice(n, beta=150.0, **amplitude):
    return B.splice([X], 0.008, 0.02, 4, 0.01, TE_prep=0.05, beta_deg=beta, n_t_per_echo=n, **amplitude)


def test_shared_refocusing_steps_relax_like_the_even_grid_and_free_water():
    D, T2 = 2e-9, 0.07
    form = FreeWater(m0=1.0, tissue=dr.Tissue(D=D, T2=T2))
    bare = FreeWater(m0=1.0, tissue=dr.Tissue(D=D))
    signals = []
    for n in (39, 40):
        nonideal = _splice(n, bvalues=[2e8])
        decay = np.exp(-nonideal.T / T2)
        with_t2 = pathways.closed_form_train(form, nonideal).at()
        without_t2 = pathways.closed_form_train(bare, nonideal).at()
        np.testing.assert_allclose(with_t2, without_t2 * decay, rtol=1e-12)
        ideal = _splice(n, beta=180.0, bvalues=[2e8])
        signal = pathways.closed_form_train(form, ideal).at()
        np.testing.assert_allclose(np.abs(signal), np.exp(-2e8 * D - ideal.T / T2), rtol=1e-6)
        signals.append(signal)
    np.testing.assert_allclose(*signals, rtol=1e-6)


@pytest.mark.parametrize("build, grids", [
    pytest.param(lambda n: _splice(n, gradient_strengths=[0.05]), range(1, 61), id="splice"),
    pytest.param(lambda n: B.cpmg(4, 0.02, gradient_directions=[X], gradient_strengths=[0.02],
                                 beta_deg=150.0, n_t_per_echo=n), range(1, 61), id="cpmg"),
    pytest.param(lambda n: B.cpmg(4, 0.02, gradient_directions=[X], gradient_strengths=[0.02],
                                 beta_deg=150.0, polarity="alternate", n_t_per_echo=n), range(1, 61), id="cpmg-alternate"),
    pytest.param(lambda n: B.constant_gradient(0.01, 0.06, n_echoes=3, gradient_directions=[X], n_t_per_echo=n),
                 range(2, 61, 2), id="constant-gradient"),
])
def test_train_pathways_without_storage_have_no_tm_on_supported_grids(build, grids):
    for n in grids:
        seq = build(n)
        gated, *_ = pathways._gates(seq, 1.0, None)
        transverse = [w for gate, w in gated.items() if "Z" not in gate]
        assert transverse, n
        for w in transverse:
            assert w.TM is None, n
            assert w.chi_perp is None, n


_ON_SAMPLES = (40, 80, 120, 160)            # n_t_per_echo at which every pulse of the trains below lies on a sample


@pytest.mark.parametrize("build", [
    pytest.param(lambda n: B.splice([X], 0.004, 0.010, 4, 0.008, TE_prep=0.028, beta_deg=150.0, n_t_per_echo=n,
                                    gradient_strengths=[0.05]), id="splice-28-8"),
    pytest.param(lambda n: _splice(n, gradient_strengths=[0.05]), id="splice-50-10"),
    pytest.param(lambda n: B.cpmg(4, 0.02, gradient_directions=[X], gradient_strengths=[0.02], beta_deg=150.0,
                                  n_t_per_echo=n), id="cpmg"),
    pytest.param(lambda n: B.cpmg(4, 0.02, gradient_directions=[X], gradient_strengths=[0.02], beta_deg=150.0,
                                  polarity="alternate", n_t_per_echo=n), id="cpmg-alternate"),
    pytest.param(lambda n: B.constant_gradient(0.01, 0.06, n_echoes=3, gradient_directions=[X], n_t_per_echo=n),
                 id="constant-gradient"),
])
def test_a_pathway_counts_each_interval_whole_where_a_pulse_lies_on_a_sample(build):
    """A pulse on a sample ends one interval and starts the next with that sample: no step keeps the sign, or the
    storage, of the interval before. A field then refocuses to zero and the stored time is the sum of the Z intervals.
    The sample's time ``i dt`` may lie a rounding below the pulse's own time, which used to leave it on the old side."""
    for n in (*_ON_SAMPLES, *range(4, 64, 4)):
        seq = build(n)
        gated, edges, _, _, tau, durations = pathways._gates(seq, 1.0, None)
        at = np.asarray(edges) / seq.dt
        if np.abs(at - np.rint(at)).max() > 1e-6:
            assert n not in _ON_SAMPLES, f"the grid of {n} was meant to hold every pulse"
            continue
        first = np.rint(at).astype(int)
        for gate, w in gated.items():
            for i, j in zip(first, first[1:]):
                assert np.unique(w.gate[i:j]).size == np.unique(w.transverse_gate[i:j]).size == 1, (n, gate, i, j)
            prepared = slice(0, first[len(gate)])
            np.testing.assert_allclose(w.gate[prepared].sum(dtype=float) * seq.dt, tau[gate], rtol=0, atol=1e-12, err_msg=f"{n} {gate}")
            stored = sum(d for state, d in zip(gate, durations) if state == "Z")
            np.testing.assert_allclose((w.transverse_gate[prepared] == 0).sum() * seq.dt, stored, rtol=0, atol=1e-12, err_msg=f"{n} {gate}")


def test_train_accepts_a_refocusing_pulse_at_three_tenths_of_a_step():
    seq = _splice(39, gradient_strengths=[0.05])
    events = list(seq.rf)
    k = int(events[2].t_s / seq.dt)
    events[2] = replace(events[2], t_s=(k + 0.3) * seq.dt)
    seq = replace(seq, rf=RFSchedule(events))
    gated, *_ = pathways._gates(seq, 1.0, None)
    transverse = [w for gate, w in gated.items() if "Z" not in gate]
    assert transverse
    for w in transverse:
        assert abs(float(w.gate[k])) == pytest.approx(0.4)
        assert w.transverse_gate[k] == 1
        assert w.TM is None


def test_a_prepared_pathway_counts_relaxation_from_its_transverse_gate():
    phase = np.array([0, 1, 0, -0.4, -1, 0])
    transverse = np.array([0, 1, 1, 1, 1, 0])
    timing = dr.SequenceTiming(0.0, 0.0, 0.0, t_prep=DT)
    w = dr.ScannerSequence(np.zeros((len(phase), 3)), DT, gate=phase, transverse_gate=transverse, timing=timing)
    form = FreeWater(m0=1.0, tissue=dr.Tissue(D=2e-9, T2=DT, T1=DT))
    np.testing.assert_allclose(form.response(w), np.exp(-4.0), rtol=1e-12)


def test_the_refusal_names_where_the_default_pulse_fell_and_the_sample_that_plays_it():
    """A designed waveform whose bipolar pair ends before TE/2 is refused when the default 180 falls between two
    samples: on 200 samples TE/2 = 99.5 steps, the middle of step 99, whose share zeroes one sample of the
    pair's second lobe and leaves it one sample out of balance (|q(TE)|/max|q| = 2.00e-02). The refusal says
    where the default pulse fell, in steps, and that a stated ``echo_idx`` plays it on a sample; following the
    advice accepts the same waveform, with the 180 on sample 100."""
    n_t, dt = 200, 1e-4
    G = np.zeros((1, n_t, 3), np.float32)
    G[0, :50, 0] = 0.05
    G[0, 50:100, 0] = -0.05                       # the pair over the first 100 samples, zero after it
    with pytest.raises(ValueError) as refused:
        B.from_btensor_waveform(G, dt)
    message = str(refused.value)
    assert "the played gradient is not refocused at the echo" in message
    assert "TE/2 = 99.5 steps" in message
    assert "between samples 99 and 100" in message
    assert "echo_idx=100" in message
    seq = B.from_btensor_waveform(G, dt, echo_idx=100)
    assert seq.rf.refocus_time == pytest.approx(100 * dt)      # the 180 plays ON sample 100
    assert seq.refocusing_residual < 1e-6


def test_a_stated_echo_idx_keeps_the_shared_refusal_text():
    """The explanation is about the DEFAULT pulse only: with ``echo_idx`` stated, and with the default pulse on a
    sample (TE an even number of steps), the refusal is the shared one, as every other builder's is. A physical
    sign flip at the stated sample cancels the gate's flip there, so that waveform is refused either way."""
    n_t, dt = 200, 1e-4
    G = np.zeros((1, n_t, 3), np.float32)
    G[0, :100, 0] = 0.05
    G[0, 100:, 0] = -0.05                         # the physical flip at sample 100 cancels the gate's flip there
    with pytest.raises(ValueError, match="the played gradient is not refocused at the echo") as stated:
        B.from_btensor_waveform(G, dt, echo_idx=100)
    assert "default refocusing pulse" not in str(stated.value)
    with pytest.raises(ValueError, match="the played gradient is not refocused at the echo") as on_sample:
        B.from_btensor_waveform(G, dt, TE=200 * dt)       # TE/2 = 100 steps exactly: the default pulse is on a sample
    assert "default refocusing pulse" not in str(on_sample.value)
