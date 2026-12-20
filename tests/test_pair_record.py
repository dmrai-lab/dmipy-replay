"""The build record and the build spec of the multi-pair builders state what the plan built.

* ``pair_starts_s`` and ``b_per_pair`` are DERIVED from the assembled pairs -- where the plan put each pair (with its ramps
  and the timing budget) and the b of the samples it plays -- so they hold for every slew rate, budget and TE. The oracle
  reads the played waveform back: its runs of non-zero samples are the lobes, two to a pair, and the b of a pair is the
  b of its own two runs.
* ``instantaneous(seq)`` rebuilds ``dde``, ``tde`` and ``mde`` with everything the call stated (slew, budget, TE): the
  spec carries those options, so the rebuilt sequence is the same one with vertical ramps.
"""
import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.acquisition.waveforms import b_from_gradient
from dmipy_replay.sequences import builders

DT = 20e-6
BUDGET = dict(t_excite=2e-3, t_refocus=4e-3, t_readout_pre_echo=3e-3)
DIRS4 = ([1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [0.6, 0.0, 0.8])
GS4 = (0.04, -0.03, 0.05, 0.035)
X, Y, Z = [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]


def _runs(seq):
    """The runs of non-zero samples of the played gradient (one measurement): ``[(first, stop), ...]``."""
    on = np.abs(np.asarray(seq.G[0], np.float64)).sum(axis=1) > 0
    edges = np.flatnonzero(np.diff(np.concatenate([[False], on, [False]]).astype(int)))
    return list(zip(edges[::2], edges[1::2]))


def _pairs_read_back(seq):
    """``(first sample, b)`` of every pair, from the played waveform alone: lobes 2k and 2k + 1 are pair k."""
    runs = _runs(seq)
    assert len(runs) % 2 == 0
    G_eff = np.asarray(seq.G_eff[0], np.float64)
    out = []
    for k in range(0, len(runs), 2):
        alone = np.zeros_like(G_eff)
        for a, z in runs[k:k + 2]:
            alone[a:z] = G_eff[a:z]
        out.append((runs[k][0], float(b_from_gradient(alone[None].astype(np.float32), seq.dt)[0])))
    return out


def test_the_n4_record_is_the_assembled_pairs():
    """The review's N = 4 call: gaps (12, 10, 6) ms, ramps at 200 T/m/s and a budget (2, 4, 3) ms."""
    seq = dr.mde(DIRS4, 8e-3, 20e-3, (12e-3, 10e-3, 6e-3), G=GS4, dt=DT, slew_rate=200.0, timing=dr.SequenceTiming(**BUDGET))
    rec = seq.build_record
    read = _pairs_read_back(seq)
    np.testing.assert_allclose(rec["pair_starts_s"], [first * DT for first, _ in read], rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.array(rec["pair_starts_s"]) * 1e3, [3.00, 43.20, 81.36, 115.60], rtol=0, atol=1e-9)
    assert rec["b_per_pair"] is not None
    np.testing.assert_allclose(rec["b_per_pair"][0], [b for _, b in read], rtol=1e-6)
    np.testing.assert_allclose(rec["G_per_pair"][0], GS4)


@pytest.mark.parametrize("slew", [np.inf, 200.0, 40.0])
@pytest.mark.parametrize("budget", [None, BUDGET])
def test_the_record_follows_the_pairs_for_every_slew_budget_and_te(slew, budget):
    timing = None if budget is None else dr.SequenceTiming(**budget)
    floor = dr.mde(DIRS4[:3], 8e-3, 20e-3, 10e-3, G=GS4[:3], dt=DT, slew_rate=slew, timing=timing).encoding.TE[0]
    for TE in (None, floor + 40 * DT):
        seq = dr.mde(DIRS4[:3], 8e-3, 20e-3, 10e-3, G=GS4[:3], dt=DT, slew_rate=slew, timing=timing, TE=TE)
        read = _pairs_read_back(seq)
        np.testing.assert_allclose(seq.build_record["pair_starts_s"], [first * DT for first, _ in read], rtol=0, atol=1e-12)
        np.testing.assert_allclose(seq.build_record["b_per_pair"][0], [b for _, b in read], rtol=1e-6)


def test_a_batch_with_different_ramps_states_each_measurements_starts():
    """Ramps follow the amplitude: two measurements of one call place their pairs differently, so the record states both."""
    seq = dr.mde((X, Y), 8e-3, 20e-3, 10e-3, G=[[0.04, 0.04], [0.01, 0.01]], dt=DT, slew_rate=20.0)
    starts = np.array(seq.build_record["pair_starts_s"])
    assert starts.shape == (2, 2) and not np.array_equal(starts[0], starts[1])
    for m in range(2):
        on = np.abs(np.asarray(seq.G[m], np.float64)).sum(axis=1) > 0
        edges = np.flatnonzero(np.diff(np.concatenate([[False], on, [False]]).astype(int)))
        assert starts[m][0] == pytest.approx(edges[0] * DT, abs=1e-12)
        assert starts[m][1] == pytest.approx(edges[4] * DT, abs=1e-12)


def test_a_pair_of_zero_amplitude_still_has_its_place():
    seq = dr.tde(X, Y, Z, None, 8e-3, 20e-3, 10e-3, dt=DT, bvalues=(1e8, 0.0, 4e8), slew_rate=200.0)
    starts = np.array(seq.build_record["pair_starts_s"])
    assert starts.shape == (3,) and np.all(np.diff(starts) > 0)
    assert seq.build_record["b_per_pair"][0][1] == 0.0


# ── the build spec carries the options ──────────────────────────────────────────────────────────────────────────

def _options():
    return dict(slew_rate=200.0, timing=dr.SequenceTiming(**BUDGET), TE=0.150)


CALLS = dict(
    dde=lambda **kw: dr.dde(X, Y, 0.04, 8e-3, 20e-3, 10e-3, dt=DT, **kw),
    tde=lambda **kw: dr.tde(X, Y, Z, 0.04, 8e-3, 20e-3, 10e-3, dt=DT, **kw),
    mde=lambda **kw: dr.mde((X, Y, Z, Y), 8e-3, 20e-3, 10e-3, G=0.04, dt=DT, **kw),
)


@pytest.mark.parametrize("name", sorted(CALLS))
def test_the_spec_rebuilds_the_same_sequence(name):
    seq = CALLS[name](**_options())
    again = getattr(builders, seq.build_spec[0])(**seq.build_spec[1])
    assert np.array_equal(again.G, seq.G) and again.encoding.TE[0] == seq.encoding.TE[0] == pytest.approx(0.150)
    assert again.timing == seq.timing and again.rf.refocus_time == seq.rf.refocus_time


@pytest.mark.parametrize("name", sorted(CALLS))
def test_instantaneous_keeps_the_budget_and_the_te(name):
    """With the review's inputs (G = 0.04 T/m, TE = 150 ms, a budget, a slew limit): the square limit of the SAME call."""
    seq = CALLS[name](**_options())
    square = builders.instantaneous(seq)
    direct = CALLS[name](**dict(_options(), slew_rate=np.inf))
    assert square.encoding.TE[0] == pytest.approx(0.150) and square.timing == seq.timing
    assert np.array_equal(square.G, direct.G) and square.rf.refocus_time == pytest.approx(0.075)
    assert square.build_spec[1]["slew_rate"] == np.inf
