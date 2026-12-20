"""One spin-echo pair plan behind pgse, dde and tde.

* A finite ``slew_rate`` gives dde and tde ramps, and their b-tensor is the sum of the pairs' trapezoid b, from an oracle
  that integrates the IDEAL continuous waveform on a fine grid (nothing of the builder's sampling in it).
* The timing budget, an explicit TE and the slew limit hold for several pairs as they do for one.
* dde and tde are built through the shared plan, and no builder places a pair by hand (a future builder cannot add a
  second definition of "a pair" without failing here).
"""
import ast
import inspect
import textwrap

import numpy as np
import pytest
from dmipy_analytic.constants import GAMMA

import dmipy_replay as dr
from dmipy_replay.sequences import assemble, builders

DT = 2e-5
X, Y, Z = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
BUDGET = dict(t_excite=2e-3, t_refocus=4e-3, t_readout_pre_echo=3e-3)


# ── the oracle: the ideal trapezoid pair, integrated on a fine grid ──────────────────────────────────────────────

def _ideal_pair_b(G, delta, Delta, eps, h=2e-7):
    """b of one pair of ideal trapezoid lobes (ramp ``eps``, half-amplitude width ``delta``, onsets ``Delta`` apart) in the
    EFFECTIVE gradient (+ lobe, - lobe), by the trapezoid rule on a ``h`` grid: b = gamma^2 int F(t)^2 dt."""
    t = np.arange(0.0, Delta + delta + eps + 2 * h, h)
    lobe = lambda t0: np.clip(np.minimum(t - t0, delta + eps - (t - t0)) / eps, 0.0, 1.0) if eps > 0 else \
        ((t >= t0) & (t < t0 + delta)).astype(float)
    g = G * (lobe(0.0) - lobe(Delta - (0.0)))
    F = np.cumsum(0.5 * (g[1:] + g[:-1])) * h
    return GAMMA ** 2 * float(np.sum(0.5 * (F[1:] ** 2 + F[:-1] ** 2)) * h)


@pytest.mark.parametrize("slew", [20.0, 8.0])
def test_dde_with_ramps_is_the_sum_of_the_pairs_trapezoid_b(slew):
    G = (0.04, 0.03)
    seq = dr.dde(X, Y, G, 8e-3, 20e-3, 10e-3, dt=DT, slew_rate=slew)
    B = np.diag([_ideal_pair_b(G[0], 8e-3, 20e-3, G[0] / slew), _ideal_pair_b(G[1], 8e-3, 20e-3, G[1] / slew), 0.0])
    assert seq.btensor()[0] == pytest.approx(B, rel=2e-3, abs=1e-3 * B.max())
    square = dr.dde(X, Y, G, 8e-3, 20e-3, 10e-3, dt=DT)
    assert abs(seq.encoding.bvalues[0] / square.encoding.bvalues[0] - 1) > 1e-3     # the ramps are in the waveform
    assert np.max(seq.peak_slew()) <= slew * (1 + 1e-4)   # float32 samples


@pytest.mark.parametrize("slew", [20.0, 8.0])
def test_tde_with_ramps_is_the_sum_of_the_pairs_trapezoid_b(slew):
    G = (0.04, -0.03, 0.05)
    seq = dr.tde(X, Y, Z, G, 8e-3, 20e-3, (10e-3, 6e-3), dt=DT, slew_rate=slew)
    B = np.diag([_ideal_pair_b(g, 8e-3, 20e-3, abs(g) / slew) for g in G])
    assert seq.btensor()[0] == pytest.approx(B, rel=2e-3, abs=1e-3 * B.max())
    assert np.max(seq.peak_slew()) <= slew * (1 + 1e-4)   # float32 samples
    assert seq.refocusing_residual < 1e-9


def test_tde_bvalues_at_a_finite_slew_play_the_b_asked_for_per_pair():
    b = (1e8, 0.0, 4e8)
    seq = dr.tde(X, Y, Z, None, 8e-3, 20e-3, (10e-3, 6e-3), dt=DT, bvalues=b, slew_rate=100.0)
    assert np.diag(seq.btensor()[0]) == pytest.approx(b, rel=1e-5, abs=1e3)
    record = seq.build_record
    assert record["amplitude_from"] == "bvalues"
    assert np.asarray(record["b_per_pair"])[0] == pytest.approx(b, rel=1e-5, abs=1e3)
    assert np.asarray(record["G_per_pair"])[0, 1] == 0.0 and np.all(np.asarray(record["G_per_pair"])[0, [0, 2]] > 0)


def test_the_default_lobes_stay_square():
    seq = dr.dde(X, Y, 0.04, 8e-3, 20e-3, 10e-3, dt=DT)
    steps = np.abs(np.diff(seq.G[0], axis=0)).max(axis=1)
    assert set(np.round(steps[steps > 0], 6)) == {np.float32(0.04)}           # every step is a full-amplitude jump: no ramp


# ── the budget, TE and the grid are the assembler's, for several pairs ───────────────────────────────────────────

@pytest.mark.parametrize("build", [
    lambda **kw: dr.dde(X, Y, 0.04, 8e-3, 20e-3, 10e-3, dt=DT, **kw),
    lambda **kw: dr.tde(X, Y, Z, 0.04, 8e-3, 20e-3, (10e-3, 6e-3), dt=DT, **kw)], ids=["dde", "tde"])
class TestOptions:
    def test_a_timing_budget_keeps_the_gradient_out_of_its_windows(self, build):
        tm = dr.SequenceTiming(**BUDGET)
        seq = build(slew_rate=200.0, timing=tm)
        assert seq.timing is tm
        gate = np.abs(seq.G[0]).max(axis=1) > 0
        t = np.arange(seq.n_t) * seq.dt
        te = float(seq.encoding.TE[0])
        assert not gate[t < tm.t_lead - 1e-9].any()
        assert not gate[t > te - tm.t_readout_pre_echo + 1e-9].any()
        assert not gate[np.abs(t - te / 2) < tm.t_refocus / 2 - 1e-9].any()

    def test_an_explicit_te_adds_dead_time_symmetrically(self, build):
        floor = build()
        te = float(floor.encoding.TE[0]) + 10 * DT
        seq = build(TE=te)
        assert seq.encoding.TE[0] == pytest.approx(te) and not seq.encoding.te_auto
        assert seq.encoding.minimum_te == pytest.approx(floor.encoding.TE[0])
        lobes = np.flatnonzero(np.abs(seq.G[0]).max(axis=1) > 0)
        assert seq.n_t == floor.n_t + 10 and lobes[0] == np.flatnonzero(np.abs(floor.G[0]).max(axis=1) > 0)[0] + 5
        assert np.array_equal(seq.G[0][5:-5].astype(np.float64) + 0.0, floor.G[0].astype(np.float64) + 0.0)

    def test_te_below_the_floor_or_off_the_grid_is_refused(self, build):
        floor = float(build().encoding.TE[0])
        with pytest.raises(ValueError, match="TE"):
            build(TE=floor - 2 * DT)
        with pytest.raises(ValueError, match="whole multiple of dt"):
            build(TE=floor + 0.5 * DT)


def test_a_gap_narrower_than_the_180_is_refused():
    tm = dr.SequenceTiming(t_excite=1e-3, t_refocus=30e-3, t_readout_pre_echo=1e-3)
    with pytest.raises(ValueError, match="refocusing window"):
        dr.dde(X, Y, 0.04, 8e-3, 20e-3, 10e-3, dt=DT, timing=tm)
    with pytest.raises(ValueError, match="refocusing window"):
        dr.tde(X, Y, Z, 0.04, 8e-3, 20e-3, 10e-3, dt=DT, timing=tm)       # tde's middle pair: its 12 ms gap


def test_every_lobe_of_dde_and_tde_is_the_same_lobe():
    """One pair is one pair: at one amplitude, ramp and grid, every lobe dde and tde play is the same sampled shape."""
    def lobes(seq):
        g = np.abs(seq.G[0]).max(axis=1)
        edges = np.flatnonzero(np.diff((g > 0).astype(int)))
        return [g[a + 1:b + 1] for a, b in zip(edges[0::2], edges[1::2])]

    runs = lobes(dr.dde(Z, Z, 0.04, 8e-3, 20e-3, 10e-3, dt=DT, slew_rate=20.0)) + \
        lobes(dr.tde(Z, Z, Z, 0.04, 8e-3, 20e-3, (10e-3, 6e-3), dt=DT, slew_rate=20.0))
    assert len(runs) == 4 + 6 and all(np.array_equal(r, runs[0]) for r in runs)
    assert runs[0].max() == np.float32(0.04) and runs[0][0] < runs[0].max()        # ramped


# ── no second definition of "a pair" ─────────────────────────────────────────────────────────────────────────────

def _calls(fn):
    return {n.func.id if isinstance(n.func, ast.Name) else n.func.attr
            for n in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(fn)))) if isinstance(n, ast.Call)}


@pytest.mark.parametrize("name,pairs", [("pgse", 1), ("ogse", 1), ("dde", 2), ("tde", 3)])
def test_the_builders_run_through_the_shared_plan(monkeypatch, name, pairs):
    seen = []
    original = assemble.SpinEchoPairs.layout

    def spy(self, *a, **kw):
        seen.append(self.n_pairs)
        return original(self, *a, **kw)

    monkeypatch.setattr(assemble.SpinEchoPairs, "layout", spy)
    call = dict(pgse=lambda: dr.pgse(Z, 8e-3, 20e-3, bvalues=1e9, n_t=300),
                ogse=lambda: dr.ogse(Z, 100.0, 0.02, bvalues=1e7, n_t=300),
                dde=lambda: dr.dde(X, Y, 0.04, 8e-3, 20e-3, 10e-3, dt=DT),
                tde=lambda: dr.tde(X, Y, Z, 0.04, 8e-3, 20e-3, 10e-3, dt=DT))[name]
    call()
    assert seen and set(seen) == {pairs}


def test_only_the_plan_defines_a_pair():
    """pgse, dde, tde and mde place no block of their own: they hand their pairs to ``_spin_echo_pairs`` (directly or through
    ``_grid_pairs`` / ``_mde_grid``), and nothing else in the module builds the pair assembler (``_play_pairs``, which
    ``ogse`` calls too with its own lobe) or a waveform for them."""
    for name in ("pgse", "dde", "tde", "mde"):
        fn = getattr(builders, name)
        calls = _calls(fn)
        assert calls & {"_spin_echo_pairs", "_grid_pairs", "_mde_grid"}, f"{name} does not call the shared pair plan"
        assert not calls & {"SpinEchoPairs", "assemble", "from_btensor_waveform", "zeros", "zeros_like", "full", "empty",
                            "trapezoid", "bipolar"}, f"{name} places a block by hand: {sorted(calls)}"
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        stores = [n for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AugAssign))
                  and any(isinstance(t, ast.Subscript) for t in (n.targets if isinstance(n, ast.Assign) else [n.target]))]
        assert not stores, f"{name} writes into an array by index (a hand-placed block)"
    module = ast.parse(inspect.getsource(builders))
    makers = {f.name for f in ast.walk(module) if isinstance(f, ast.FunctionDef)
              and any(isinstance(n, ast.Name) and n.id == "SpinEchoPairs" for n in ast.walk(f))}
    assert makers == {"_play_pairs"}, makers
    assert "_play_pairs" in _calls(builders.ogse) and not _calls(builders.ogse) & {"SpinEchoPairs", "assemble"}
    assert not hasattr(builders, "_spin_echo_of_blocks")
