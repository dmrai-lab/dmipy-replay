"""The balanced SSFP builder against the analytic steady state.

The oracle is written out here, independent of the builder and of the EPG code it is compared with:

* ``freeman_hill`` -- the closed-form steady state of a balanced SSFP train of RF pulses with relaxation and
  off-resonance: Freeman R, Hill HDW (1971), J. Magn. Reson. 4:366-383, in the form of Hargreaves BA et al. (2001),
  Magn. Reson. Med. 46:149-158 (eq. 1-3) and Haacke et al., *Magnetic Resonance Imaging* (1999), ch. 18. With
  ``E1 = exp(-TR/T1)``, ``E2 = exp(-TR/T2)``, ``theta`` the phase a spin gains over one TR::

      D  = (1 - E1 cos a)(1 - E2 cos theta) - E2 (E1 - cos a)(E2 - cos theta)
      Mx = M0 (1 - E1) E2 sin a sin(theta) / D
      My = M0 (1 - E1)    sin a (1 - E2 cos theta) / D

  the magnetisation just after a pulse, carried to the echo at TE = TR/2 by ``exp(-TE/T2)`` and half the phase.
* ``on_resonance_alternating`` -- the closed form at ``theta = pi`` (RF phase alternating 0, pi, on resonance),
  Scheffler K, Lehnhardt S (2003), Eur. Radiol. 13:2409-2418:
  ``M0 (1 - E1) sin a / (1 - (E1 - E2) cos a - E1 E2)`` (times ``exp(-TE/T2)`` at the echo).
* ``SMALL_TR_PEAK`` -- the published optimum of the short-TR limit: ``S = (M0 / 2) sqrt(T2 / T1)`` at
  ``cos a = (T1/T2 - 1) / (T1/T2 + 1)`` (Scheffler & Lehnhardt 2003; Hargreaves 2012, J. Magn. Reson. Imaging
  36:1300-1313).

The EPG side is the repository's driver, which reads only the built sequence's RF schedule and readout.
"""
import numpy as np
import pytest


def _bssfp(*args, **kw):
    from dmipy_replay.sequences import bssfp
    return bssfp(*args, **kw)


def _signal(seq, **kw):
    from dmipy_replay.acquisition.epg import bssfp_signal
    return bssfp_signal(seq, **kw)


# ── the oracle: independent closed forms ─────────────────────────────────────────────────────────────────────────

def freeman_hill(T1, T2, TR, flip_deg, df_hz, phase_increment_deg=0.0):
    """Complex transverse magnetisation at the echo TE = TR/2, M0 = 1, in the EPG convention (counter-clockwise
    precession, a pulse about x tips z to -y): the conjugate of the Hargreaves form, whose pulse tips to +y.
    A per-pulse RF phase increment ``inc`` is a shift of the precession angle, ``theta - inc``."""
    a = np.radians(flip_deg)
    theta = 2 * np.pi * np.asarray(df_hz, float) * TR - np.radians(phase_increment_deg)
    E1, E2 = np.exp(-TR / T1), np.exp(-TR / T2)
    D = (1 - E1 * np.cos(a)) * (1 - E2 * np.cos(theta)) - E2 * (E1 - np.cos(a)) * (E2 - np.cos(theta))
    Mx = (1 - E1) * E2 * np.sin(a) * np.sin(theta) / D
    My = (1 - E1) * np.sin(a) * (1 - E2 * np.cos(theta)) / D
    return np.conj((Mx + 1j * My) * np.exp(-1j * theta / 2)) * np.exp(-TR / (2 * T2))


def on_resonance_alternating(T1, T2, TR, flip_deg):
    a = np.radians(flip_deg)
    E1, E2 = np.exp(-TR / T1), np.exp(-TR / T2)
    return (1 - E1) * np.sin(a) / (1 - (E1 - E2) * np.cos(a) - E1 * E2) * np.exp(-TR / (2 * T2))


def small_tr_peak(T1, T2):
    return 0.5 * np.sqrt(T2 / T1), np.degrees(np.arccos((T1 / T2 - 1) / (T1 / T2 + 1)))


# enough pulses for the transient to be gone: the approach runs on a time between T2 and T1
def _dummies(T1, TR, n_times=12):
    return int(np.ceil(n_times * T1 / TR))


# ── the closed form against the EPG of the built sequence ────────────────────────────────────────────────────────

CASES = [  # T1, T2, TR (s), flip (deg)
    (1.0, 0.1, 0.004, 30.0),
    (1.0, 0.1, 0.004, 60.0),
    (0.8, 0.08, 0.005, 40.0),
    (0.3, 0.05, 0.003, 70.0),
    (1.5, 0.5, 0.006, 20.0),
]
OFFSETS_FRAC = [0.0, 0.07, 0.19, 0.31, 0.5, 0.63, 0.88]       # off-resonance in units of 1/TR


@pytest.mark.parametrize("T1,T2,TR,flip", CASES)
def test_profile_matches_freeman_hill_with_no_phase_cycling(T1, T2, TR, flip):
    seq = _bssfp(TR, flip, n_dummy=_dummies(T1, TR), phase_increment_deg=0.0)
    df = np.array(OFFSETS_FRAC) / TR
    got = _signal(seq, T1=T1, T2=T2, off_resonance_hz=df)
    want = freeman_hill(T1, T2, TR, flip, df)
    np.testing.assert_allclose(got, want, rtol=2e-4, atol=1e-6 * abs(want).max())


@pytest.mark.parametrize("T1,T2,TR,flip", CASES)
def test_profile_matches_freeman_hill_with_alternating_phase(T1, T2, TR, flip):
    seq = _bssfp(TR, flip, n_dummy=_dummies(T1, TR), phase_increment_deg=180.0)
    df = np.array(OFFSETS_FRAC) / TR
    got = _signal(seq, T1=T1, T2=T2, off_resonance_hz=df)
    want = freeman_hill(T1, T2, TR, flip, df, 180.0)
    # the receiver follows the pulse phase: the signal is compared in magnitude, and its phase against the
    # oracle's up to one constant (the frame of the last pulse), which cannot vary with the offset
    np.testing.assert_allclose(abs(got), abs(want), rtol=2e-4, atol=1e-6 * abs(want).max())
    ratio = got / want
    assert np.ptp(np.angle(ratio * ratio[0].conj() / abs(ratio[0]))) < 1e-3


@pytest.mark.parametrize("inc", [60.0, 90.0, 120.0])
def test_other_phase_increments_follow_the_shifted_profile(inc):
    T1, T2, TR, flip = 0.9, 0.08, 0.005, 40.0
    seq = _bssfp(TR, flip, n_dummy=_dummies(T1, TR), phase_increment_deg=inc)
    df = np.array(OFFSETS_FRAC) / TR
    got = _signal(seq, T1=T1, T2=T2, off_resonance_hz=df)
    np.testing.assert_allclose(abs(got), abs(freeman_hill(T1, T2, TR, flip, df, inc)), rtol=2e-4)


def test_the_complex_signal_is_the_oracles_not_only_its_magnitude():
    """With no cycling the frame is the excitation's: modulus AND phase of the echo are the closed form's."""
    T1, T2, TR, flip = 1.0, 0.1, 0.004, 45.0
    seq = _bssfp(TR, flip, n_dummy=_dummies(T1, TR), phase_increment_deg=0.0)
    df = np.linspace(-0.5, 0.5, 21) / TR
    got = _signal(seq, T1=T1, T2=T2, off_resonance_hz=df)
    want = freeman_hill(T1, T2, TR, flip, df)
    np.testing.assert_allclose(got, want, rtol=2e-4, atol=1e-6)


# ── the banding profile ──────────────────────────────────────────────────────────────────────────────────────────

def test_with_alternating_phase_the_band_sits_at_half_over_TR_and_the_profile_repeats_every_over_TR():
    T1, T2, TR, flip = 0.5, 0.05, 0.005, 60.0
    seq = _bssfp(TR, flip, n_dummy=_dummies(T1, TR), phase_increment_deg=180.0)
    df = np.linspace(0.0, 1.0, 101) / TR
    s = abs(_signal(seq, T1=T1, T2=T2, off_resonance_hz=df))
    assert df[np.argmin(s)] == pytest.approx(0.5 / TR)                       # the null: theta = pi
    assert np.argmax(s) in (0, len(df) - 1)                                  # the peak: on resonance
    assert s[0] == pytest.approx(s[-1], rel=1e-9)                            # one band period is 1/TR
    assert s.min() < 0.1 * s.max()                                           # a deep band, not a ripple
    want = abs(freeman_hill(T1, T2, TR, flip, df, 180.0))                    # the closed form puts the null in the same place
    assert df[np.argmin(want)] == df[np.argmin(s)]


def test_with_constant_phase_the_band_is_on_resonance():
    T1, T2, TR, flip = 0.5, 0.05, 0.005, 60.0
    seq = _bssfp(TR, flip, n_dummy=_dummies(T1, TR), phase_increment_deg=0.0)
    df = np.linspace(0.0, 1.0, 101) / TR
    s = abs(_signal(seq, T1=T1, T2=T2, off_resonance_hz=df))
    assert np.argmin(s) in (0, len(df) - 1)                                  # the null on resonance ...
    assert df[np.argmax(s)] == pytest.approx(0.5 / TR)                       # ... and the peak half a band away
    assert s.min() < 0.1 * s.max()


def test_alternating_phase_shifts_the_profile_by_half_a_band():
    T1, T2, TR, flip = 0.5, 0.05, 0.005, 60.0
    plain = _bssfp(TR, flip, n_dummy=_dummies(T1, TR), phase_increment_deg=0.0)
    alt = _bssfp(TR, flip, n_dummy=_dummies(T1, TR), phase_increment_deg=180.0)
    df = np.array([0.0, 0.5 / TR])
    s_plain = abs(_signal(plain, T1=T1, T2=T2, off_resonance_hz=df))
    s_alt = abs(_signal(alt, T1=T1, T2=T2, off_resonance_hz=df))
    np.testing.assert_allclose(s_alt, s_plain[::-1], rtol=1e-9)             # the profile shifted by 1/(2 TR)
    assert s_alt[1] < 0.1 * s_alt[0]                                         # the band moved off resonance


# ── the on-resonance closed form and the published short-TR optimum ──────────────────────────────────────────────

@pytest.mark.parametrize("flip", [10.0, 25.0, 45.0, 90.0, 140.0])
def test_alternating_phase_on_resonance_is_the_scheffler_form(flip):
    T1, T2, TR = 1.0, 0.1, 0.005
    seq = _bssfp(TR, flip, n_dummy=_dummies(T1, TR), phase_increment_deg=180.0)
    got = abs(_signal(seq, T1=T1, T2=T2, off_resonance_hz=0.0))
    assert got == pytest.approx(on_resonance_alternating(T1, T2, TR, flip), rel=2e-4)


def test_the_short_TR_optimum_is_half_sqrt_T2_over_T1():
    T1, T2, TR = 1.0, 0.1, 0.0005
    peak, alpha_opt = small_tr_peak(T1, T2)
    assert alpha_opt == pytest.approx(35.1, abs=0.1)                         # the published angle, T1/T2 = 10
    seq = _bssfp(TR, alpha_opt, n_dummy=_dummies(T1, TR, 10), phase_increment_deg=180.0, n_t_per_TR=10)
    got = abs(_signal(seq, T1=T1, T2=T2, off_resonance_hz=0.0))
    assert got == pytest.approx(peak, rel=0.01)                              # the TR -> 0 limit, to the order of TR/T2
    # and it IS the maximum over the flip angle
    for off in (-5.0, 5.0):
        other = _bssfp(TR, alpha_opt + off, n_dummy=_dummies(T1, TR, 10), phase_increment_deg=180.0, n_t_per_TR=10)
        assert abs(_signal(other, T1=T1, T2=T2, off_resonance_hz=0.0)) < got


# ── the dummies ──────────────────────────────────────────────────────────────────────────────────────────────────

def test_too_few_dummies_are_not_the_steady_state_and_enough_are():
    T1, T2, TR, flip = 1.0, 0.1, 0.004, 40.0
    want = abs(freeman_hill(T1, T2, TR, flip, 30.0))
    errs = []
    for n in (0, 20, 100, _dummies(T1, TR)):
        seq = _bssfp(TR, flip, n_dummy=n, phase_increment_deg=0.0)
        errs.append(abs(abs(_signal(seq, T1=T1, T2=T2, off_resonance_hz=30.0)) - want) / want)
    assert errs[0] > 0.2 and errs[-1] < 2e-4                                 # the first pulse alone is far off
    assert all(b < a for a, b in zip(errs, errs[1:]))                        # and the error only falls


def test_the_pulse_count_is_the_dummies_plus_the_read_pulse():
    seq = _bssfp(0.005, 30.0, n_dummy=7)
    assert len(seq.rf) == 8
    assert seq.build_record["n_dummy"] == 7 and seq.build_spec[1]["n_dummy"] == 7


# ── what the sequence is: pulses, phases, balance, record ────────────────────────────────────────────────────────

def test_the_rf_schedule_is_a_train_at_TR_with_the_phase_increment():
    TR, flip, inc = 0.005, 35.0, 90.0
    seq = _bssfp(TR, flip, n_dummy=5, phase_increment_deg=inc, n_t_per_TR=20)
    t = np.array([e.t_s for e in seq.rf])
    np.testing.assert_allclose(np.diff(t), TR, atol=1e-12)
    assert [e.flip_deg for e in seq.rf] == [flip] * 6
    assert [e.axis_deg for e in seq.rf] == [(k * inc) % 360.0 for k in range(6)]
    assert seq.readout == (int(round((t[-1] + TR / 2) / seq.dt)),)           # the echo at TE = TR / 2 after the last pulse
    assert seq.dt * 20 == pytest.approx(TR)


def test_the_gradients_balance_over_each_TR():
    seq = _bssfp(0.005, 30.0, n_dummy=6, n_t_per_TR=20)
    n = 20
    G = np.asarray(seq.G, float)
    for k in range(6):
        np.testing.assert_allclose(G[:, k * n:(k + 1) * n, :].sum(axis=1) * seq.dt, 0.0, atol=1e-12)
    assert seq.encoding.refocused is True
    assert seq.build_record["net_gradient_moment_per_TR"] == 0.0
    assert seq.build_record["balanced"] is True


def test_family_label_defaults_and_build_record():
    seq = _bssfp(0.004, 30.0, n_dummy=10)
    assert seq.family == "bssfp"
    name, spec = seq.build_spec
    assert name == "bssfp"
    # every default is stated in the spec, not left implicit
    assert spec == dict(TR=0.004, flip_deg=30.0, n_dummy=10, phase_increment_deg=180.0, TE=0.002, n_t_per_TR=40)
    rec = seq.build_record
    assert rec["TR"] == 0.004 and rec["TE"] == 0.002 and rec["TE_is_default"] is True
    assert rec["n_dummy"] == 10 and rec["n_pulses"] == 11
    assert rec["phase_increment_deg"] == 180.0 and rec["flip_deg"] == 30.0
    assert rec["dummy_duration_s"] == pytest.approx(10 * 0.004)
    assert "steady state" in rec["note"]
    assert seq.encoding.TE[0] == pytest.approx(10 * 0.004 + 0.002)           # the grid runs to the readout
    # an explicit echo time is taken, and recorded as given
    explicit = _bssfp(0.004, 30.0, n_dummy=10, TE=0.001)
    assert explicit.build_record["TE_is_default"] is False and explicit.build_record["TE"] == 0.001


def test_the_builder_is_exported_at_the_top_level():
    import dmipy_replay as dr
    from dmipy_replay.sequences import builders
    assert dr.bssfp is builders.bssfp and "bssfp" in builders.__all__


# ── refusals, by name ────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("kw,needle", [
    (dict(TR=0.0, flip_deg=30.0, n_dummy=5), "TR"),
    (dict(TR=-0.004, flip_deg=30.0, n_dummy=5), "TR"),
    (dict(TR=float("nan"), flip_deg=30.0, n_dummy=5), "TR"),
    (dict(TR=0.004, flip_deg=0.0, n_dummy=5), "flip_deg"),
    (dict(TR=0.004, flip_deg=181.0, n_dummy=5), "flip_deg"),
    (dict(TR=0.004, flip_deg=30.0, n_dummy=-1), "n_dummy"),
    (dict(TR=0.004, flip_deg=30.0, n_dummy=2.5), "n_dummy"),
    (dict(TR=0.004, flip_deg=30.0, n_dummy=5, TE=0.0), "TE"),
    (dict(TR=0.004, flip_deg=30.0, n_dummy=5, TE=0.005), "TE"),
    (dict(TR=0.004, flip_deg=30.0, n_dummy=5, n_t_per_TR=3), "n_t_per_TR"),
    (dict(TR=0.004, flip_deg=30.0, n_dummy=5, n_t_per_TR=40, TE=0.00133), "TE"),        # between samples of the grid
    (dict(TR=0.004, flip_deg=30.0, n_dummy=5, phase_increment_deg=float("inf")), "phase_increment_deg"),
])
def test_bad_inputs_are_refused_naming_the_argument(kw, needle):
    with pytest.raises(ValueError, match=needle) as e:
        _bssfp(**kw)
    assert "bssfp" in str(e.value)


def test_the_dummy_count_has_no_default():
    with pytest.raises(TypeError, match="n_dummy"):
        _bssfp(0.004, 30.0)


def test_a_diffusion_encoding_is_not_accepted():
    with pytest.raises(TypeError):
        _bssfp(0.004, 30.0, n_dummy=5, bvalues=[1e9])


@pytest.mark.parametrize("kw", [dict(T1=None, T2=0.1), dict(T1=1.0, T2=None), dict(T1=-1.0, T2=0.1),
                                dict(T1=1.0, T2=0.0)])
def test_the_driver_refuses_a_missing_or_unphysical_relaxation_time(kw):
    seq = _bssfp(0.004, 30.0, n_dummy=5)
    with pytest.raises(ValueError, match="T1|T2"):
        _signal(seq, off_resonance_hz=0.0, **kw)


def test_the_single_pathway_weight_refuses_a_steady_state_train():
    """A bSSFP readout is a sum over a train's pathways at every order of dummy; ``pathway_weight`` would read the
    first pulse alone and return ``sin(alpha)``."""
    from dmipy_replay.acquisition.epg import pathway_weight
    seq = _bssfp(0.004, 30.0, n_dummy=5)
    with pytest.raises(ValueError, match="bssfp"):
        pathway_weight(seq)


# ── the shared Encoding schema is unchanged ──────────────────────────────────────────────────────────────────────

MAIN_ENCODING_FIELDS = (
    "bvalues", "gradient_directions", "TE", "qvalues", "gradient_strengths", "delta", "Delta", "delta_built",
    "Delta_built", "minimum_te", "te_auto", "tau_perp_SE", "ste_flip_angles", "ramp_time", "oscillation_frequency",
    "gradient_rise_time", "n_oscillation_cycles", "gradient_duration", "cpmg_n_echoes", "cpmg_TE", "cpmg_beta_deg",
    "cpmg_refocus_axis_deg", "splice_n_echoes", "splice_TE_echo", "splice_TE_prep", "splice_beta_deg",
    "splice_refocus_axis_deg", "n_t_per_echo", "refocused",
)                                                   # the field list of Encoding before bssfp(), in order


def test_encoding_schema_is_the_one_before_bssfp():
    import dataclasses
    from dmipy_replay.acquisition.scanner_sequence import Encoding
    assert len(MAIN_ENCODING_FIELDS) == 29
    assert tuple(f.name for f in dataclasses.fields(Encoding)) == MAIN_ENCODING_FIELDS


def test_a_built_bssfp_has_the_same_encoding_shape_as_any_other():
    import dataclasses
    seq = _bssfp(0.005, 30.0, n_dummy=3)
    assert tuple(f.name for f in dataclasses.fields(seq.encoding)) == MAIN_ENCODING_FIELDS
    assert len(dataclasses.astuple(seq.encoding)) == 29 and len(dataclasses.asdict(seq.encoding)) == 29


def test_a_pickle_of_a_built_pgse_matches_the_bytes_made_before_bssfp():
    import hashlib
    import pickle
    from copy import copy, deepcopy
    from dataclasses import replace
    from pathlib import Path
    d = Path(__file__).parent / "data" / "pgse_pickle"
    raw = (d / "pgse_main.pkl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == (d / "pgse_main.pkl.sha256").read_text().split()[0]
    from dmipy_replay.sequences import pgse
    seq = pgse(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), 0.010, 0.030, bvalues=np.array([1e9, 2e9]), n_t=200)
    assert pickle.dumps(seq, protocol=4) == raw
    old = pickle.loads(raw)
    assert "n_dummy" not in old.encoding.__dict__
    for candidate in (old, copy(old), deepcopy(old), replace(old), pickle.loads(pickle.dumps(old))):
        assert candidate.transverse_gate is None
        np.testing.assert_equal(
            dict(candidate.__getstate__(), encoding=vars(candidate.encoding)),
            dict(seq.__getstate__(), encoding=vars(seq.encoding)),
        )


def test_a_pickle_of_a_pathway_preserves_the_transverse_gate():
    import pickle
    from copy import copy, deepcopy
    from dataclasses import asdict, replace

    from dmipy_replay import ScannerSequence

    phase = np.array([1.0, 0.0, -1.0, 0.0, 0.0])
    transverse = np.array([1.0, 1.0, 1.0, 0.0, 0.0])
    seq = ScannerSequence(np.zeros((phase.size, 3)), 1e-4, gate=phase, transverse_gate=transverse)
    for restored in (copy(seq), deepcopy(seq), replace(seq), pickle.loads(pickle.dumps(seq))):
        np.testing.assert_equal(asdict(restored), asdict(seq))
        np.testing.assert_array_equal(restored.effective_gate, phase)
        np.testing.assert_array_equal(restored.chi_perp, transverse)
        assert restored.TM == seq.dt


def test_signal_reads_the_dummy_count_from_the_build_record():
    from dataclasses import replace
    seq = _bssfp(0.005, 30.0, n_dummy=4)
    broken = replace(seq, build_record={k: v for k, v in seq.build_record.items() if k != "n_dummy"})
    with pytest.raises(ValueError, match="n_dummy"):
        _signal(broken, T1=1.0, T2=0.1, off_resonance_hz=0.0)
    wrong = replace(seq, build_record=dict(seq.build_record, n_dummy=9))
    with pytest.raises(ValueError, match="n_dummy"):
        _signal(wrong, T1=1.0, T2=0.1, off_resonance_hz=0.0)
