"""Multiple diffusion encoding, ``mde()``: N PGSE pairs with a mixing time between each two, as a spin echo.

N = 4 is covered by no named builder, so its oracles are assembled by hand and never call ``mde()`` for the reference:

* the b-tensor is the sum of the four pairs' b: the whole effective waveform is written down pair by pair on a fine
  grid (the pair's own formula ``b = (gamma G delta)^2 (Delta - delta / 3)`` is the cross-check) and integrated;
* at long mixing time in a slab the signal is the product of four single-encoding signals, each solved from one
  hand-placed pair on its own (the matrix-method slab of ``test_tde``).
The named cases are N = 1, 2, 3 of the same constructor: dde and tde equal ``mde`` sample for sample, and keep
their own families.
"""
import ast
import inspect
import pickle
import textwrap

import numpy as np
import pytest
from dmipy_analytic.constants import GAMMA

import dmipy_replay as dr
from dmipy_replay.sequences import assemble, builders
from test_tde import A_SLAB, D_SLAB, Slab

DT = 2e-5
X, Y, Z = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
W = np.array([0.6, 0.0, 0.8])
DIRS4 = (X, Y, W, Z)
GS4 = (0.04, -0.03, 0.05, 0.035)
DELTA, BIG = 8e-3, 20e-3
MIX4 = (12e-3, 10e-3, 6e-3)


def _b_pair(G, delta=DELTA, Delta=BIG):
    return (GAMMA * G * delta) ** 2 * (Delta - delta / 3.0)


def _hand_starts(n_d, n_D, n_mix):
    """Start sample of each of four pairs: pair 1 one sample after the excitation plus the dead time that the longer
    side puts in front of it (the 180 is the midpoint of the middle mixing time); the pairs are packed after it."""
    length = n_d + n_D
    left = 2 * length + n_mix[0] + n_mix[1] // 2
    right = 2 * length + n_mix[2] + n_mix[1] // 2
    s = [1 + max(left, right) - left]
    for m in n_mix:
        s.append(s[-1] + length + m)
    return s


def _hand_pair(G, n, start, n_d, n_D, n_t):
    """The EFFECTIVE gradient (n_t, 3) of one pair by hand: +G n for n_d samples at ``start``, -G n at ``start + n_D``."""
    g = np.zeros((n_t, 3))
    g[start:start + n_d] = G * n
    g[start + n_D:start + n_D + n_d] = -G * n
    return g


def _build4(**kw):
    return dr.mde(DIRS4, DELTA, BIG, MIX4, G=GS4, dt=DT, **kw)


def test_n4_btensor_is_the_sum_of_the_four_pairs_built_by_hand():
    seq = _build4()
    n_d, n_D = round(DELTA / DT), round(BIG / DT)
    n_mix = [round(m / DT) for m in MIX4]
    starts = _hand_starts(n_d, n_D, n_mix)
    pairs = [_hand_pair(G, n, s, n_d, n_D, seq.n_t) for G, n, s in zip(GS4, DIRS4, starts)]
    # the hand-placed pairs ARE the sequence's effective waveform (the layout is independent and identical)
    np.testing.assert_allclose(sum(pairs), seq.G_eff[0], atol=1e-6)
    assert seq.build_record["pair_starts_s"] == pytest.approx([s * DT for s in starts])
    # b-tensor of the sum of the pairs, by hand: gamma^2 int F F^T dt (trapezoid rule on the samples), then compared
    # with the sum of the four pairs' own Stejskal-Tanner b (the sampled rule adds gamma^2 G^2 delta dt^2 / 3)
    F = np.cumsum(sum(pairs), axis=0) * DT
    F = F - 0.5 * sum(pairs) * DT
    B = GAMMA ** 2 * (F.T @ F) * DT
    expected = sum(_b_pair(G) * np.outer(n, n) for G, n in zip(GS4, DIRS4))
    np.testing.assert_allclose(B, expected, rtol=2e-3, atol=2e-3 * expected.max())
    np.testing.assert_allclose(seq.btensor()[0], expected, rtol=2e-3, atol=2e-3 * expected.max())
    # no cross term between pairs: each pair alone has zero moment, and B is the sum of the single-pair tensors
    single = []
    for g in pairs:
        f = np.cumsum(g, axis=0) * DT - 0.5 * g * DT
        single.append(GAMMA ** 2 * (f.T @ f) * DT)
    np.testing.assert_allclose(B, sum(single), rtol=1e-9, atol=1e-9 * expected.max())
    assert seq.refocusing_residual < 1e-9


def test_n4_bvalues_play_the_b_asked_for_per_pair():
    b = (1e8, 3e8, 0.0, 2e8)
    seq = dr.mde(DIRS4, DELTA, BIG, MIX4, bvalues=b, dt=DT)
    expected = sum(bk * np.outer(n, n) for bk, n in zip(b, DIRS4))
    np.testing.assert_allclose(seq.btensor()[0], expected, rtol=1e-5, atol=1e3)
    assert seq.build_record["amplitude_from"] == "bvalues"


# ── restricted diffusion, long mixing times: the product of four single encodings ─────────────────────────────────

SLAB_DT = 1e-3
SLAB_GS = (0.15, 0.22, 0.28, 0.18)
SLAB_DIRS = (X, -X, X, -X)
SLAB_TAU = (1.2, 1.0, 1.1)


def test_n4_long_mixing_signal_is_the_product_of_four_single_encodings():
    """Mixing times of 100 a^2 / D and more, far above the pore's diffusion time a^2 / (pi^2 D): the spins forget their
    position between the pairs and E = E1 E2 E3 E4. Each E_k is solved from one hand-placed pair, not from mde()."""
    slab = Slab(A_SLAB, D_SLAB)
    assert min(SLAB_TAU) > 50 * A_SLAB ** 2 / (np.pi ** 2 * D_SLAB)
    seq = dr.mde(SLAB_DIRS, 4e-3, 12e-3, SLAB_TAU, G=SLAB_GS, dt=SLAB_DT)
    n_d, n_D = 4, 12
    starts = _hand_starts(n_d, n_D, [round(t / SLAB_DT) for t in SLAB_TAU])
    waves = [_hand_pair(G, n, s, n_d, n_D, seq.n_t)[:, 0] for G, n, s in zip(SLAB_GS, SLAB_DIRS, starts)]
    np.testing.assert_allclose(sum(waves), seq.G_eff[0, :, 0], atol=1e-6)
    singles = [slab.signal(w, SLAB_DT) for w in waves]
    assert all(0.05 < s < 0.95 for s in singles), singles          # each encoding attenuates: the product is not vacuous
    E = slab.signal(seq.G_eff[0, :, 0], SLAB_DT)
    np.testing.assert_allclose(E, np.prod(singles), rtol=1e-6)


# ── the named cases are N = 2 and N = 3 of the same constructor ──────────────────────────────────────────────────

def _same_waveform(a, b):
    assert np.array_equal(a.G.astype(np.float64) + 0.0, b.G.astype(np.float64) + 0.0)
    assert a.dt == b.dt and a.n_t == b.n_t
    assert np.array_equal(a.encoding.TE, b.encoding.TE)


@pytest.mark.parametrize("slew", [np.inf, 20.0])
def test_dde_is_two_pairs_of_mde(slew):
    named = dr.dde(X, Y, (0.04, -0.03), DELTA, BIG, 10e-3, dt=DT, slew_rate=slew)
    general = dr.mde((X, Y), DELTA, BIG, 10e-3, G=(0.04, -0.03), dt=DT, slew_rate=slew)
    _same_waveform(named, general)
    assert (named.family, general.family) == ("dde", "mde")


@pytest.mark.parametrize("slew", [np.inf, 20.0])
def test_tde_is_three_pairs_of_mde(slew):
    named = dr.tde(X, Y, Z, (0.04, -0.03, 0.05), DELTA, BIG, (10e-3, 6e-3), dt=DT, slew_rate=slew)
    general = dr.mde((X, Y, Z), DELTA, BIG, (10e-3, 6e-3), G=(0.04, -0.03, 0.05), dt=DT, slew_rate=slew)
    _same_waveform(named, general)
    assert (named.family, general.family) == ("tde", "mde")
    for key in ("pair_starts_s", "t180_s", "TE_s", "mixing_times_s"):
        assert general.build_record[key] == pytest.approx(named.build_record[key])


def test_pairs_may_differ_in_lobe_and_separation():
    seq = dr.mde((X, Y, Z), (6e-3, 8e-3, 4e-3), (16e-3, 20e-3, 12e-3), (10e-3, 10e-3), G=0.04, dt=DT)
    expected = sum(_b_pair(0.04, d, D_) * np.outer(n, n) for d, D_, n in zip((6e-3, 8e-3, 4e-3), (16e-3, 20e-3, 12e-3), (X, Y, Z)))
    np.testing.assert_allclose(seq.btensor()[0], expected, rtol=2e-3, atol=2e-3 * expected.max())


def test_family_build_spec_and_pickle():
    seq = _build4()
    assert seq.family == "mde" and seq.build_spec[0] == "mde"
    rebuilt = dr.sequences.instantaneous(seq)
    np.testing.assert_array_equal(rebuilt.G, seq.G)
    assert pickle.loads(pickle.dumps(seq)).family == "mde"
    assert dr.mde is dr.sequences.mde


def test_options_hold_for_four_pairs():
    tm = dr.SequenceTiming(t_excite=2e-3, t_refocus=4e-3, t_readout_pre_echo=3e-3)
    seq = _build4(slew_rate=200.0, timing=tm)
    gate = np.abs(seq.G[0]).max(axis=1) > 0
    t = np.arange(seq.n_t) * seq.dt
    te = float(seq.encoding.TE[0])
    assert not gate[t < tm.t_lead - 1e-9].any() and not gate[t > te - tm.t_readout_pre_echo + 1e-9].any()
    assert not gate[np.abs(t - te / 2) < tm.t_refocus / 2 - 1e-9].any()
    floor = float(_build4().encoding.TE[0])
    assert dr.mde(DIRS4, DELTA, BIG, MIX4, G=GS4, dt=DT, TE=floor + 10 * DT).encoding.TE[0] == pytest.approx(floor + 10 * DT)


@pytest.mark.parametrize("kw,match", [
    (dict(directions=(X,)), "at least two pairs"),
    (dict(directions=X), "direction arrays"),
    (dict(G=None), "G"),
    (dict(bvalues=1e9), "not both"),
    (dict(mixing_times=(1e-2, 1e-2)), "one per gap"),
    (dict(mixing_times=(1e-2, 0.0, 1e-2)), "positive"),
    (dict(mixing_times=(1e-2, 1e-2 + DT, 1e-2)), "middle mixing time"),
    (dict(delta=(DELTA, DELTA)), "one per pair"),
    (dict(delta=BIG * 2), "at least delta"),
    (dict(G=(0.04, 0.04)), "G must be"),
])
def test_refusals_name_mde(kw, match):
    args = dict(directions=DIRS4, delta=DELTA, Delta=BIG, mixing_times=MIX4, G=GS4, dt=DT)
    args.update(kw)
    with pytest.raises(ValueError, match=match) as err:
        dr.mde(args.pop("directions"), args.pop("delta"), args.pop("Delta"), args.pop("mixing_times"), **args)
    assert "mde" in str(err.value)


def test_an_odd_count_needs_its_middle_pair_to_straddle_the_180():
    with pytest.raises(ValueError, match="middle pair"):
        dr.mde((X, Y, Z), DELTA, DELTA, 10e-3, G=0.04, dt=DT)


# ── mde and the wrappers share one pair definition ───────────────────────────────────────────────────────────────

def _calls(fn):
    return {n.func.id if isinstance(n.func, ast.Name) else n.func.attr
            for n in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(fn)))) if isinstance(n, ast.Call)}


def test_mde_builds_its_pairs_the_way_the_wrappers_do(monkeypatch):
    seen = []
    original = assemble.SpinEchoPairs.layout

    def spy(self, *a, **kw):
        seen.append(self.n_pairs)
        return original(self, *a, **kw)

    monkeypatch.setattr(assemble.SpinEchoPairs, "layout", spy)
    _build4()
    assert seen and set(seen) == {4}
    for name in ("mde", "tde"):
        calls = _calls(getattr(builders, name))
        assert "_mde_grid" in calls, name
        assert not calls & {"SpinEchoPairs", "assemble", "_spin_echo_pairs", "_grid_pairs", "trapezoid", "bipolar"}, name
    assert "_grid_pairs" in _calls(builders.dde)
    assert "_grid_pairs" in _calls(builders._mde_grid)
