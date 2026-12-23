"""Encoding timings measured on the played samples and differences from the declared timings."""
from dataclasses import replace
import itertools

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_analytic.constants import GAMMA
from dmipy_replay.sequences import fexi, from_pgste_waveform, from_waveform, instantaneous, to_gradient_array
from dmipy_replay.sequences.assemble import pair_timings

DIRS = [[0.0, 0.0, 1.0], [0.6, 0.0, 0.8]]


def _crossings(g, dt, square=False):
    """This test's own measurement: ``[(t_up, t_down), ...]`` of the first two lobes of ``g`` (runs of non-zero samples,
    sample ``k`` at ``k dt``, zero outside the grid), each where ``|g|`` crosses half that lobe's own peak, interpolated
    linearly between the samples about the crossing."""
    a = np.r_[0.0, g, 0.0]
    t = (np.arange(a.size) - 1) * dt
    nz = np.flatnonzero(a)
    if not nz.size:
        return []
    runs = np.split(nz, np.flatnonzero((np.diff(nz) > 1) | (a[nz[:-1]] * a[nz[1:]] < 0)) + 1)
    out = []
    for r in runs[:2]:
        if square:
            out.append((t[r[0]], t[r[-1] + 1]))
            continue
        seg, ts = np.sign(a[r[0]]) * a[r[0] - 1:r[-1] + 2], t[r[0] - 1:r[-1] + 2]
        h = seg.max() / 2
        i = np.flatnonzero((seg[:-1] < h) & (seg[1:] >= h))[0]
        j = np.flatnonzero((seg[:-1] >= h) & (seg[1:] < h))[-1]
        out.append((ts[i] + (h - seg[i]) / (seg[i + 1] - seg[i]) * dt, ts[j] + (seg[j] - h) / (seg[j] - seg[j + 1]) * dt))
    return out


def _measured(seq, m, square=False):
    """``(width, separation, last crossing)`` of row ``m`` by :func:`_crossings` on the sequence's stored samples."""
    d = np.asarray(seq.encoding.gradient_directions[m], np.float64)
    g = np.asarray(seq.G_eff, np.float64)[m] @ (d / np.linalg.norm(d))
    (u1, d1), (u2, d2) = _crossings(g, seq.dt, square)
    return d1 - u1, u2 - u1, d2


def _build(family, delta, Delta, te, n_t, slew):
    if family == "pgse":
        TE = None if te is None else Delta + delta + 0.02
        return dr.pgse(DIRS, delta, Delta, bvalues=[2e8, 1e9], TE=TE, n_t=n_t, slew_rate=slew)
    TM = Delta - delta
    TE = None if te is None else 2 * delta + TM + 0.01
    return dr.pgste(DIRS, delta, TM, bvalues=[2e8, 1e9], TE=TE, n_t=n_t, slew_rate=slew)


SCAN = list(itertools.product(["pgse", "pgste"], [(5e-3, 12e-3), (9e-3, 29e-3), (7.3e-3, 20e-3)], [None, "given"],
                              [100, 200, 500, 1000], [200.0, np.inf]))


@pytest.mark.parametrize("family,timings,te,n_t,slew", SCAN)
def test_the_built_pair_is_the_tests_own_measurement_of_the_stored_samples(family, timings, te, n_t, slew):
    seq = _build(family, *timings, te, n_t, slew)
    e = seq.encoding
    for m in range(2):
        width, sep, last = _measured(seq, m, square=np.isinf(slew))
        tol = 8 * np.spacing(last)                                       # a few float64 ulps of the crossing time
        assert abs(e.delta_built[m] - width) <= tol
        assert abs(e.Delta_built[m] - sep) <= tol
        assert e.delta[m] == e.delta_built[m]
        assert e.Delta[m] == e.Delta_built[m]


#: (family, delta, Delta or TM, TE, the built half-amplitude width (s), the built onset separation (s)),
#: one direction, b 2e8 s/m^2, n_t 1000, slew 200 T/m/s
FIGURES = [("pgse", 5e-3, 12e-3, None, 5.000000e-3, 12.025009e-3),
           ("pgse", 9e-3, 29e-3, None, 9.000000e-3, 29.009219e-3),
           ("pgse", 7.3e-3, 20e-3, None, 7.300000e-3, 20.010523e-3),
           ("pgse", 9e-3, 29e-3, 0.0701, 9.000000e-3, 29.050450e-3),
           ("pgste", 4e-3, 10e-3, None, 4.000000e-3, 14.600808e-3)]


def _figure_seq(family, a, b, te):
    if family == "pgse":
        return dr.pgse([[0, 0, 1]], a, b, bvalues=[2e8], TE=te, n_t=1000, slew_rate=200.0)
    return dr.pgste([[0, 0, 1]], a, b, bvalues=[2e8], n_t=1000, slew_rate=200.0)


@pytest.mark.parametrize("family,a,b,te,width,sep", FIGURES)
def test_the_built_pair_has_its_figures(family, a, b, te, width, sep):
    seq = _figure_seq(family, a, b, te)
    # the figures' rounding, or the float32 storage of G over the ramp's slope, whichever is larger
    tol = max(1e-9, 2 * float(np.spacing(np.float32(np.abs(seq.G).max()))) / 200.0)
    e = seq.encoding
    assert abs(e.delta[0] - width) <= tol
    assert abs(e.Delta[0] - sep) <= tol
    assert e.delta_built[0] == e.delta[0] and e.Delta_built[0] == e.Delta[0]


def test_the_pair_is_the_first_two_lobes_not_a_later_readout_lobe():
    seq = _figure_seq("pgse", 5e-3, 12e-3, None)
    G = np.asarray(seq.G_eff, np.float64)
    on = np.flatnonzero(np.abs(G[0, :, 2]))
    readout = np.zeros((1, 400, 3)); readout[0, 100:300] = G[0, on[:200]]   # lobe 1's first 200 samples, played again
    G_ro = np.concatenate([G, readout], axis=1)                          # a third lobe after the echo
    width, sep = pair_timings(G_ro, [[0, 0, 1]], seq.dt)
    assert abs(sep[0] - 12.025009e-3) <= 1e-9 and abs(width[0] - 5e-3) <= 1e-9
    # lobe 1 and the readout lobe (lobe 2 taken out) are another pair: picking them misses the figure by milliseconds
    lobe2 = on[on > on[0] + int(round(7e-3 / seq.dt))]
    G_wrong = G_ro.copy(); G_wrong[0, lobe2] = 0.0
    assert abs(pair_timings(G_wrong, [[0, 0, 1]], seq.dt)[1][0] - 12.025009e-3) > 1e-3


def test_a_lobe_abutting_one_of_the_opposite_sign_is_read_through_zero():
    # samples at k dt: a negative lobe on 2-3 directly followed by a positive one on 4-6; g linear between samples
    # crosses -1/2 at 1.5 and 3.25, +1/2 at 3.75 and 6.5
    g = np.array([0, 0, -1, -1, 1, 1, 1, 0, 0], float)
    G = np.zeros((1, g.size, 3)); G[0, :, 2] = g
    width, sep = pair_timings(G, [[0, 0, 1]], 1.0)
    assert width[0] == pytest.approx(3.25 - 1.5, abs=1e-15)
    assert sep[0] == pytest.approx(3.75 - 1.5, abs=1e-15)


@pytest.mark.parametrize("slew,count", [(100_000.0, 160), (np.inf, 159)], ids=["substep-ramp", "square"])
def test_off_grid_pgse_closes_the_square_b_relation(slew, count):
    # At high finite slew the ramps fit inside half a step, so the sampled lobes are square too.
    seq = dr.pgse([0, 0, 1], 0.012, 0.04, bvalues=1e9, TE=0.075, slew_rate=slew)
    e = seq.encoding
    width, sep, _ = _measured(seq, 0, square=np.isinf(slew))
    assert e.delta[0] == pytest.approx(width, abs=1e-15)
    assert e.delta[0] == pytest.approx(count * seq.dt, abs=1e-15)
    assert e.Delta[0] == pytest.approx(sep, abs=1e-15)
    effective_time = e.Delta[0] - e.delta[0] / 3
    analytic_b = (2 * np.pi * e.qvalues[0]) ** 2 * effective_time
    # Each of the 2 * count lobe steps adds dt * (2πq / count)² / 6 in the trapezoidal
    # rule for the squared moment. Dividing by analytic_b gives 4.376693e-6 for the
    # 159-step square PGSE and 4.343294e-6 for the 160-step substep-ramp case.
    relative_error = seq.dt**2 / (3 * e.delta[0] * effective_time)
    assert abs(e.bvalues[0] / analytic_b - 1) <= relative_error + 64 * np.finfo(float).eps
    assert e.bvalues[0] == pytest.approx(analytic_b * (1 + relative_error), rel=64 * np.finfo(float).eps)
    assert np.trace(seq.btensor()[0]) == pytest.approx(seq.b()[0], rel=1e-12)


def test_pgse_with_resolved_ramps_states_the_measured_scalars():
    seq = dr.pgse([0, 0, 1], 0.012, 0.04, bvalues=1e9, TE=0.075, n_t=101, slew_rate=100.0)
    e = seq.encoding
    width, sep, _ = _measured(seq, 0)
    g = seq.G_eff[0, :-1, 2].astype(np.float64)
    assert len(np.unique(g[g > 0])) > 2
    assert e.delta[0] == pytest.approx(width, abs=1e-15)
    assert e.Delta[0] == pytest.approx(sep, abs=1e-15)
    assert e.qvalues[0] == pytest.approx(np.max(np.abs(np.cumsum(g))) * seq.dt * GAMMA / (2 * np.pi),
                                         rel=1e-7)
    k = np.cumsum(seq.G_eff[0, :, 2].astype(np.float64) * seq.dt) * GAMMA
    b = np.trapezoid((k - k[-1]) ** 2, dx=seq.dt)
    assert e.bvalues[0] == pytest.approx(b, rel=1e-7)


def test_square_pgse_lobes_can_share_a_step_boundary():
    seq = dr.pgse([0, 0, 1], 0.012, 0.012, bvalues=1e9, n_t=101, slew_rate=np.inf)
    e = seq.encoding
    assert e.delta[0] == pytest.approx(50 * seq.dt, abs=1e-15)
    assert e.Delta[0] == pytest.approx(50 * seq.dt, abs=1e-15)
    q_step = 2 * np.pi * e.qvalues[0] / 50
    analytic_b = (2 * np.pi * e.qvalues[0]) ** 2 * (e.Delta[0] - e.delta[0] / 3)
    # Both lobes have 50 steps. The quadrature starts after the first held step, so
    # subtract that first interval's trapezoid, dt * q_step² / 2.
    assert e.bvalues[0] == pytest.approx(analytic_b + seq.dt * q_step**2 * (100 / 6 - 1 / 2),
                                         rel=64 * np.finfo(float).eps)


def test_build_record_reports_off_grid_timings_by_name():
    declarations = {"delta": 0.012, "Delta": 0.04}
    seq = dr.pgse([0, 0, 1], **declarations, bvalues=1e9, TE=0.075, slew_rate=np.inf)
    record = seq.build_record
    assert record["timing_tolerance_s"] == 1e-9
    entries = {item["name"]: item for item in record["timing_adjustments"]}
    assert entries.keys() == declarations.keys()
    for name, declared in declarations.items():
        built = getattr(seq.encoding, name)[0]
        assert entries[name] == dict(name=name, row=0, declared=declared, built=built,
                                     difference=built - declared)
        assert abs(built - declared) > record["timing_tolerance_s"]
    on_grid = dr.pgse([0, 0, 1], 0.012, 0.0399, bvalues=1e9, TE=0.075, n_t=1001, slew_rate=np.inf)
    assert on_grid.build_record["timing_adjustments"] == []


def test_a_row_with_no_pair_states_the_built_timing_of_its_declared_pulse():
    # 0.3.2 stated NaN here; 0.3.3 stated the declaration, which differs from its siblings' built timing and moved the
    # b = 0 shell in a consumer's shell table. A row with no built pair states the built timing of the rows that share its
    # declared pulse, and the build record names the row it was taken from.
    seq = dr.pgse(DIRS, 5e-3, 12e-3, bvalues=[0.0, 1e9], n_t=500, slew_rate=200.0)
    e = seq.encoding
    assert e.delta[0] == e.delta[1] and e.Delta[0] == e.Delta[1]
    assert e.delta_built[0] == e.delta[0] and e.Delta_built[0] == e.Delta[0]
    notes = [a for a in seq.build_record["timing_adjustments"] if a["row"] == 0]
    assert {a["name"] for a in notes} == {"delta", "Delta"}
    assert all(a["built"] is None and a["from_row"] == 1 and a["stated"] == getattr(e, a["name"])[1] for a in notes)
    simulated, _ = to_gradient_array(seq)
    assert not np.any(simulated[0])
    assert np.any(simulated[1])


@pytest.mark.parametrize("delta, Delta, slew", [(12e-3, 40e-3, np.inf), (10e-3, 20e-3, np.inf), (12e-3, 40e-3, 200.0)])
def test_one_declared_pulse_states_one_timing_on_every_row(delta, Delta, slew):
    """Every row of one declared pulse states the same delta and Delta, b = 0 rows included, so a consumer grouping rows by
    their stated timings (the shell table) finds the declaration's grouping and order; every stated scalar is finite."""
    seq = dr.pgse(np.tile(DIRS[:1], (5, 1)), delta, Delta, bvalues=[0.0, 0.0, 1e9, 2e9, 3e9], n_t=1000, slew_rate=slew)
    e = seq.encoding
    for name in ("delta", "Delta", "delta_built", "Delta_built", "qvalues", "bvalues"):
        v = getattr(e, name, None)
        if v is not None:
            assert np.all(np.isfinite(np.asarray(v, np.float64))), name
    if np.isinf(slew):                                   # square lobes: every built row has the same width and onset
        assert len(set(np.asarray(e.delta).tolist())) == 1 and len(set(np.asarray(e.Delta).tolist())) == 1
    for row in (0, 1):                                   # the b = 0 rows state a built value of their own pulse
        assert e.delta[row] in set(np.asarray(e.delta[2:]).tolist())
        assert e.Delta[row] in set(np.asarray(e.Delta[2:]).tolist())


def test_the_built_timings_survive_the_encodings_round_trips():
    seq = _figure_seq("pgse", 5e-3, 12e-3, None)
    e = seq.encoding
    copied = replace(e)
    assert copied.delta_built[0] == e.delta_built[0] and copied.Delta_built[0] == e.Delta_built[0]
    for view in (dr.set_b(seq, [1e9]), dr.rotate_waveform(seq, theta=0.7)):
        assert view.encoding.delta_built[0] == e.delta_built[0] and view.encoding.Delta_built[0] == e.Delta_built[0]
        width, sep, last = _measured(view, 0)                            # still what the view's samples play
        tol = 2 * float(np.spacing(np.float32(np.abs(view.G).max()))) / 200.0 + 8 * np.spacing(last)
        assert abs(width - e.delta_built[0]) <= tol and abs(sep - e.Delta_built[0]) <= tol
    square = instantaneous(seq)                                          # the build_spec rebuilt at infinite slew
    width, sep, _ = _measured(square, 0, square=True)
    assert square.encoding.delta_built[0] == pytest.approx(width, abs=1e-15)
    assert square.encoding.Delta_built[0] == pytest.approx(sep, abs=1e-15)


def test_sequences_without_a_pulsed_pair_state_no_lobe_width():
    others = [dr.ogse([[0, 0, 1]], 50.0, 0.02, bvalues=[1e9], n_t=500),
              dr.ste(0.02, bvalues=[1e9], n_t=500, slew_rate=np.inf),
              dr.pte([0, 0, 1], 0.02, bvalues=[1e9], n_t=500, slew_rate=np.inf)]
    for seq in others:
        assert seq.encoding.delta is None
        assert seq.encoding.delta_built is None and seq.encoding.Delta_built is None
    for seq in others[1:]:
        assert seq.encoding.Delta is None
        assert seq.encoding.gradient_duration[0] == 0.02


def test_the_other_pairs_state_built_timings():
    sq = dr.pgse([[0, 0, 1]], 5e-3, 12e-3, bvalues=[1e9], n_t=500, slew_rate=np.inf)
    others = [dr.gre(0.04, gradient_directions=[[0, 0, 1]], bvalues=[1e8], delta=5e-3, Delta=10e-3, n_t=500),
              dr.cpmg(2, 0.004, bvalues=1e7),
              dr.splice([[1.0, 0.0, 0.0]], 15e-3, 25e-3, 3, 10e-3, bvalues=[1e9], TE_prep=80e-3, beta_deg=150.0,
                        n_t_per_echo=40),
              fexi([1.0, 0.0, 0.0], 4e-3, 10e-3, 0.1, b_f=[1e9], bvalues=[0.8e9], dt=1e-5, slew_rate=np.inf),
              from_waveform(np.asarray(sq.G_eff), sq.dt, [[0, 0, 1]], delta=5e-3, Delta=12e-3)]
    for seq in others:
        width, sep, _ = _measured(seq, 0, square=seq.family == "fexi")
        assert seq.encoding.delta[0] == pytest.approx(width, abs=1e-15), seq.family
        assert seq.encoding.Delta[0] == pytest.approx(sep, abs=1e-15), seq.family


def test_imported_pgste_measures_the_lobes_separately_from_the_rf_times():
    G = np.zeros((28, 3))
    G[2:6, 2] = G[20:24, 2] = 0.03
    seq = from_pgste_waveform(G, 1e-3, store_idx=8, recall_idx=19)
    assert seq.encoding.delta[0] == pytest.approx(0.004, abs=1e-15)
    assert seq.encoding.Delta[0] == pytest.approx(0.018, abs=1e-15)


@pytest.mark.parametrize("shape", ["trapezoid", "cosine"])
def test_ogse_delta_measures_block_onsets_instead_of_adjacent_lobes(shape):
    seq = dr.ogse([0, 0, 1], 50.0, 0.02, Delta=0.027, shape=shape, bvalues=1e8, TE=0.061, n_t=300)
    g = seq.G_eff[0, :, 2].astype(np.float64)
    i_refocus = round(seq.n_t / 2)
    first = _crossings(g[:i_refocus], seq.dt)[0][0]
    second = _crossings(g[i_refocus:], seq.dt)[0][0] + i_refocus * seq.dt
    e = seq.encoding
    assert e.Delta[0] == pytest.approx(second - first, abs=1e-15)
    entries = {item["name"]: item for item in seq.build_record["timing_adjustments"]}
    assert entries["Delta"]["declared"] == 0.027
    assert entries["Delta"]["built"] == e.Delta[0]
    assert e.gradient_duration[0] == 0.02


@pytest.mark.parametrize("shape", ["cosine", "trapezoid"])
def test_ogse_b0_rows_state_a_finite_delta_from_their_siblings(shape):
    # 0.3.2-0.3.3: an OGSE built without a declared Delta stated NaN on its b = 0 rows (no lobes, no block onsets), and a
    # consumer grouping rows by their timings put those rows into the wrong shell. Every OGSE row now states a finite
    # Delta; the b = 0 rows take their siblings' built separation.
    seq = dr.ogse(np.tile(DIRS[:1], (4, 1)), [0.0, 0.0, 50.0, 100.0], 0.02, shape=shape,
                  bvalues=[0.0, 0.0, 2e8, 4e8], n_t=1000)
    D = np.asarray(seq.encoding.Delta, np.float64)
    assert np.all(np.isfinite(D))
    assert D[0] == D[1] and D[0] in set(D[2:].tolist())
    notes = [a for a in seq.build_record["timing_adjustments"] if a["name"] == "Delta" and a["row"] in (0, 1)]
    assert len(notes) == 2 and all(a["built"] is None and a["from_row"] >= 2 for a in notes)


_PREP_DT = 20e-6
_EXCITE = 2e-3
_REFOCUS = 0.12e-3
_PREP = _EXCITE / 2
_TE = 60e-3
_AXIS = [1., 0., 0.]
_OTHER = [0., 1., 0.]
_THIRD = [0., 0., 1.]
_PREP_FAMILIES = (
    "pgse", "pgste", "ogse-trapezoid", "ogse-cosine", "ogse-sine", "dde", "tde", "mde",
    "fexi", "cpmg", "splice", "from_btensor_waveform", "from_pgste_waveform",
    "gre", "mgre", "ste", "pte", "from_waveform",
)


def _prepared_echo(family, timing):
    from dmipy_replay import sequences as seqs

    step = _PREP_DT
    grid = dict(TE=_TE, n_t=3001, timing=timing, slew_rate=np.inf)
    weight = dict(bvalues=2e7)
    if family == "pgse":
        return seqs.pgse(_AXIS, 4e-3, 20e-3, **weight, **grid)
    if family == "pgste":
        return seqs.pgste(_AXIS, 4e-3, 20e-3, **weight, **grid)
    if family.startswith("ogse"):
        return seqs.ogse(_AXIS, 100, 10e-3, shape=family.split("-")[1], Delta=20e-3, **weight, **grid)
    if family == "dde":
        return seqs.dde(_AXIS, _OTHER, 0.03, 3e-3, 8e-3, 6e-3, dt=step, timing=timing, TE=_TE)
    if family == "tde":
        return seqs.tde(_AXIS, _OTHER, _THIRD, 0.03, 3e-3, 8e-3, 6e-3, dt=step, timing=timing, TE=_TE)
    if family == "mde":
        return seqs.mde([_AXIS, _OTHER, _THIRD, _AXIS], 2e-3, 5e-3, [4e-3] * 3, G=0.03,
                        dt=step, timing=timing, TE=_TE)
    if family == "fexi":
        return seqs.fexi(_AXIS, 3e-3, 8e-3, 20e-3, b_f=2e7, dt=step, slew_rate=np.inf, timing=timing, **weight)
    if family == "cpmg":
        return seqs.cpmg(3, 20e-3, n_t_per_echo=1000, timing=timing, **weight)
    if family == "splice":
        return seqs.splice(_AXIS, 4e-3, 20e-3, 2, 20e-3, TE_prep=_TE, n_t_per_echo=1000,
                           timing=timing, slew_rate=np.inf, **weight)
    if family.startswith("from_"):
        G = np.zeros((3001, 3))
        G[300:500, 0] = G[2500:2700, 0] = 0.03
        if family == "from_waveform":
            G[2500:2700, 0] *= -1
            return seqs.from_waveform(G[None], step, [_AXIS], TE=_TE, timing=timing)
        if family == "from_btensor_waveform":
            return seqs.from_btensor_waveform(G, step, timing=timing)
        return seqs.from_pgste_waveform(G, step, store_idx=1000, recall_idx=2000,
                                       gradient_directions=[_AXIS], timing=timing)
    if family == "gre":
        return seqs.gre(delta=3e-3, Delta=8e-3, **weight, **grid)
    if family == "mgre":
        return seqs.mgre([20e-3, 40e-3, _TE], delta=3e-3, Delta=8e-3,
                         **weight, **{k: v for k, v in grid.items() if k != "TE"})
    if family == "ste":
        return seqs.ste(16e-3, **weight, **grid)
    if family == "pte":
        return seqs.pte(_AXIS, 16e-3, **weight, **grid)
    raise AssertionError(family)


@pytest.mark.parametrize("family", _PREP_FAMILIES)
def test_preparation_translates_the_whole_echo_once(family):
    timing = dr.SequenceTiming(_EXCITE, _REFOCUS, 2e-3)
    relative = _prepared_echo(family, timing)
    prepared = _prepared_echo(family, replace(timing, t_prep=_PREP))
    prefix = round(_PREP / prepared.dt)
    assert prepared.dt == relative.dt
    assert prepared.T == pytest.approx(relative.T + _PREP)
    assert prepared.readout == tuple(index + prefix for index in relative.readout)
    np.testing.assert_array_equal(prepared.G[:, prefix:], relative.G)
    np.testing.assert_array_equal(prepared.G_eff[:, prefix:], relative.G_eff)
    assert not np.any(prepared.G[:, :prefix])
    np.testing.assert_allclose([e.t_s for e in prepared.rf], [e.t_s + _PREP for e in relative.rf], atol=1e-15, rtol=0)
    np.testing.assert_array_equal(prepared.encoding.TE, relative.encoding.TE)
    np.testing.assert_array_equal(prepared.encoding.bvalues, relative.encoding.bvalues)
    np.testing.assert_allclose(prepared.b(), relative.b(), rtol=1e-12, atol=1e-8)
    np.testing.assert_allclose(prepared.btensor(), relative.btensor(), rtol=1e-12, atol=1e-8)
    if relative.TM is None:
        assert prepared.TM is None
    else:
        assert prepared.TM == pytest.approx(relative.TM)
    if relative.crusher is not None:
        np.testing.assert_allclose(prepared.crusher["windows_s"], np.asarray(relative.crusher["windows_s"]) + _PREP,
                                   atol=1e-15, rtol=0)
    if family in ("tde", "mde"):
        np.testing.assert_allclose(prepared.build_record["pair_starts_s"],
                                   np.asarray(relative.build_record["pair_starts_s"]) + _PREP, atol=1e-15, rtol=0)
        assert prepared.build_record["t180_s"] == pytest.approx(relative.build_record["t180_s"] + _PREP)
        assert prepared.build_record["TE_s"] == relative.build_record["TE_s"]


def test_preparation_moves_the_windows_but_is_outside_the_echo_time_budget():
    timing = dr.SequenceTiming(3e-3, 6e-3, 2e-3)
    prepared = replace(timing, t_prep=1.5e-3)
    floor = 12e-3
    assert prepared.min_TE() == timing.min_TE() == floor
    assert prepared.resolve_TE() == prepared.resolve_TE(floor) == floor
    te = 40e-3
    origin = np.arange(401) * 1e-4
    np.testing.assert_array_equal(prepared.on_mask(origin + prepared.t_prep, te), timing.on_mask(origin, te))
    assert prepared.on_mask([0.0, prepared.t_prep / 2], te).tolist() == [0.0, 0.0]
    np.testing.assert_allclose(prepared.encoding_windows(te),
                               np.array(timing.encoding_windows(te)) + prepared.t_prep)
    assert prepared.windows(te)[0] == (0.0, prepared.t_prep + timing.t_excite, "excitation")
    np.testing.assert_allclose([e.t_s for e in prepared.rf_events(te)], [1.5e-3, 21.5e-3])


def test_default_pgse_grid_reads_within_half_a_step_of_the_prepared_echo():
    timing = dr.SequenceTiming(3e-3, 6e-3, 4e-3, t_prep=1.5e-3)
    seq = dr.pgse(_AXIS, 4e-3, 20e-3, bvalues=2e7, TE=70e-3, timing=timing)
    assert seq.rf.refocus_time == pytest.approx(36.5e-3)
    assert seq.T == pytest.approx(71.5e-3, abs=seq.dt / 2)
