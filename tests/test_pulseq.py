"""Pulseq import against the frozen pypulseq-based readings and analytical signal and encoding checks."""
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from dmipy_analytic.constants import GAMMA_BAR

from dmipy_replay.acquisition.rf import B1Pulse, RFEvent, bloch_simulate, role_of
from dmipy_replay.replay.bloch import replay_bloch
from dmipy_replay.sequences.pulseq import from_pulseq, read_seq, decompress_shape

DATA = Path(__file__).parent / "data" / "seq"
REF = np.load(DATA / "reference.npz")
INDEX = json.loads((DATA / "reference.json").read_text())
NAMES = sorted(INDEX)
EXCITATION_LEAD_SAMPLES = {"foreign_arbitrary": 25, "foreign_block_se_150": 50, "foreign_sinc_se": 150}
SEQ_SHA256 = dict(
    export_ogse="1c639bd403c1fc8930c30219850bf220cd03664e2d3e7019b5fd2b6ee27add62",
    export_pgse="272d3e79d698bac87b461e8195cbcd6989832e06543371187128dd9dbd71098b",
    export_pgste="dcb0b0b1a822cf46f14c3e0f1a5b42c57787b5b0c8e7fe67bdbf685574e73f90",
    foreign_arbitrary="92aa9a660fa744ed9fd9e1fd2be1aaf7743dd8e644635e89a11dcc4c16c01ce7",
    foreign_block_se_150="e8986685a9398d3ffec60d6c47648d8a5feb05edef6494f36abac0a28049c0fb",
    foreign_sinc_se="c3263da1a4f6b1f23ada4e4153c31dbe004ab0051cf1355cad8d1c2246df04ee",
)


def seq_path(name):
    path = DATA / f"{name}.seq"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SEQ_SHA256[name]
    return path


@pytest.mark.parametrize("name", NAMES)
def test_gradient_grid_readout(name):
    s = from_pulseq(seq_path(name))
    lead = EXCITATION_LEAD_SAMPLES[name] if name in EXCITATION_LEAD_SAMPLES else 0
    assert s.dt == pytest.approx(float(REF[f"{name}/dt"]), rel=1e-12)
    np.testing.assert_array_equal(np.asarray(s.readout), REF[f"{name}/readout"] + lead)
    G, G_ref = np.asarray(s.G, np.float64), REF[f"{name}/G"]
    G_ref = np.pad(G_ref, ((0, 0), (lead, 0), (0, 0)))
    assert G.shape == G_ref.shape
    np.testing.assert_allclose(G, G_ref, rtol=0, atol=1e-6 * max(np.abs(G_ref).max(), 1e-12))


@pytest.mark.parametrize("name", NAMES)
def test_rf_instants_and_roles(name):
    s = from_pulseq(seq_path(name))
    shift = EXCITATION_LEAD_SAMPLES[name] * s.dt if name in EXCITATION_LEAD_SAMPLES else 0.0
    np.testing.assert_allclose([e.t_s for e in s.rf], REF[f"{name}/rf_t"] + shift, atol=1e-9)
    assert [e.label for e in s.rf] == INDEX[name]["labels"]


@pytest.mark.parametrize("name", [n for n in NAMES if n.startswith("foreign")])
def test_flips_are_the_files(name):
    """The imported envelope keeps the file's samples and plays its stated flip on resonance."""
    s = from_pulseq(seq_path(name))
    assert all(e.envelope is not None for e in s.rf)
    np.testing.assert_allclose([e.envelope.total_nutation_deg for e in s.rf],
                               REF[f"{name}/nutation_pypulseq"], rtol=1e-6)
    for event in s.rf:
        _, mz = bloch_simulate(event.envelope)
        assert mz[0] == pytest.approx(np.cos(np.deg2rad(event.flip_deg)), abs=1e-9)
    if name == "foreign_sinc_se":
        np.testing.assert_allclose([e.flip_deg for e in s.rf], [90, 180], atol=5e-4)


def _vary_excitation_phase(source):
    rid = next(row[1] for row in source.blocks.values() if row[1])
    phase_shape = source.rf[rid]["phase"]
    phase = source.shapes[phase_shape]
    source.shapes[phase_shape] = phase + np.linspace(0.0, 0.1, phase.size)
    return rid


@pytest.mark.parametrize("use", ["excitation", None], ids=["stated-use", "inferred-use"])
def test_phase_varying_pulseq_replays_at_its_carrier(use):
    source = read_seq(seq_path("foreign_sinc_se"))
    rid = _vary_excitation_phase(source)
    carrier = -721.0
    phase = 0.37
    source.rf[rid].update(freq=carrier, phase_offset=phase, use=use)
    if use is None:
        source.rf[rid]["amp"] *= 0.98  # keep the unstated-use case below the 1.4 flip threshold
    imported = from_pulseq(source)
    event = imported.rf[0]
    _, signal = source.rf_signal(rid)
    dt = source.rf_raster
    samples = B1Pulse.from_samples(signal / GAMMA_BAR, dt)
    np.testing.assert_array_equal(event.envelope.b1, samples.b1)
    assert role_of(event) == "excite"
    assert event.offset_hz == carrier
    want_xy, want_z = bloch_simulate(samples, df_hz=0.0)
    assert event.flip_deg == pytest.approx(np.degrees(np.arccos(want_z[0])), abs=1e-10)

    n_t = samples.n + 1
    walk = np.zeros((1, n_t, 3))
    state, xy = replay_bloch(walk, dt, imported.G, imported.dt, [event],
                             extra_phase_per_step=np.full((1, n_t), 2 * np.pi * carrier * dt),
                             t0=0.0, return_walker_signals=True)
    want_xy *= np.exp(1j * (phase + 2 * np.pi * carrier * samples.duration))
    np.testing.assert_allclose(xy, want_xy, rtol=0, atol=1e-11)
    np.testing.assert_allclose(state[2], want_z, rtol=0, atol=1e-11)


def test_phase_varying_pulseq_requires_a_stated_flip():
    """Scheduling the file's pulse by hand requires a flip, which the schedule metadata can supply."""
    source = read_seq(seq_path("foreign_sinc_se"))
    sequence = from_pulseq(source)
    rid = _vary_excitation_phase(source)
    _, signal = source.rf_signal(rid)
    with pytest.raises(ValueError, match="flip_deg.*phase-varying"):
        RFEvent(sequence.rf[0].t_s, envelope=B1Pulse.from_samples(signal / GAMMA_BAR, source.rf_raster))
    pulse = B1Pulse.from_samples(signal / GAMMA_BAR, source.rf_raster, flip_deg=90)
    excitation = replace(sequence.rf[0], flip_deg=90, envelope=pulse)
    source.definitions.update(dmipy_rf_events=json.dumps([e.to_dict() for e in (excitation, *sequence.rf[1:])]),
                              dmipy_echo_idx=sequence.echo_idx, dmipy_n_t=sequence.n_t)
    imported = from_pulseq(source)
    assert imported.rf[0].flip_deg == 90
    np.testing.assert_array_equal(imported.rf[0].envelope.b1, pulse.b1)


def _single_pulse_seq(pulse, use):
    step_us = pulse.dt * 1e6
    magnitude = "\n".join(map(str, pulse.magnitude / pulse.peak_b1))
    phase = "\n".join(map(str, pulse.phase / (2 * np.pi)))
    return f"""[VERSION]
major 1
minor 5
revision 0
[DEFINITIONS]
BlockDurationRaster {pulse.dt}
GradientRasterTime {pulse.dt}
RadiofrequencyRasterTime {pulse.dt}
[BLOCKS]
1 {pulse.n} 1 0 0 0 0 0
[RF]
1 {pulse.peak_b1 * GAMMA_BAR} 1 2 0 {pulse.n * step_us / 2} 0 0 0 0 0 {use}
[SHAPES]
shape_id 1
num_samples {pulse.n}
{magnitude}
shape_id 2
num_samples {pulse.n}
{phase}
"""


def test_pulseq_adiabatic_inversion_reads_about_180_degrees():
    pulse = B1Pulse.adiabatic_hs(0.012, 2e-5, peak_b1=15e-6)
    event, = from_pulseq(_single_pulse_seq(pulse, "i")).rf
    assert event.label == "inversion"
    assert event.flip_deg == pytest.approx(180.0, abs=3.0)


@pytest.mark.parametrize(("use", "label"), [("e", "Mz→Mxy"), ("s", "saturation")])
def test_pulseq_multiband_uses_the_stated_role_at_near_zero_centre_flip(use, label):
    dt, n, band_hz = 2e-5, 400, 1000.0
    angle = 2 * np.pi * band_hz * (np.arange(n) + 0.5) * dt
    shape = np.hanning(n)
    b1 = shape * (np.exp(1j * angle) + 0.8 * np.exp(-1j * angle)) / (4 * GAMMA_BAR * dt * shape.sum())
    pulse = B1Pulse.from_samples(b1, dt)
    event, = from_pulseq(_single_pulse_seq(pulse, use)).rf
    assert event.label == label
    assert event.flip_deg < 2.0
    mxy, _ = bloch_simulate(event.envelope, df_hz=[-band_hz, band_hz])
    assert np.min(np.abs(mxy)) > 0.9


def test_refocusing_phase_is_the_axis():
    s = from_pulseq(seq_path("foreign_sinc_se"))
    assert s.rf[1].axis_deg == pytest.approx(90.0, abs=1e-3)              # the file writes the phase to its precision


def test_shape_decompression():
    """Pulseq's run-length code of the derivative: a value written twice is followed by its extra repeat count."""
    x = np.array([0.0, 0.1, 0.2, 0.2, 0.2, 0.2, 0.1, 0.0, 0.0])
    d = np.diff(np.concatenate([[0.0], x]))
    np.testing.assert_allclose(decompress_shape(9, [0.0, 0.1, 0.1, 0.0, 0.0, 0.0, 1.0, -0.1, -0.1, 0.0, 0.0]), x, atol=1e-12)
    np.testing.assert_allclose(decompress_shape(9, d), d)          # as many values as samples: stored as is


def test_version_is_read():
    f = read_seq(seq_path("foreign_sinc_se"))
    assert f.version[:2] >= (1, 4)


@pytest.mark.parametrize("shape", [(1.0, 1.0, 1.0, 1.0), (0.5, 1.5, 1.5, 0.5)], ids=["block", "shaped"])
def test_native_excitation_keeps_the_whole_pulse_and_starts_encoding_at_its_centre(shape):
    mag = "\n".join(map(str, shape))
    text = f"""[VERSION]
major 1
minor 5
revision 0
[DEFINITIONS]
BlockDurationRaster 0.00001
GradientRasterTime 0.00001
RadiofrequencyRasterTime 0.00025
[BLOCKS]
1 110 1 1 0 0 0 0
2 40 0 2 0 0 0 0
3 40 0 3 0 0 0 0
4 2810 0 0 0 0 0 0
5 20 0 0 0 0 1 0
[RF]
1 250 1 2 0 500 100 0 0 0 0 e
[TRAP]
1 1000000 100 200 100 100
2 1000000 100 200 100 0
3 -1000000 100 200 100 0
[ADC]
1 20 10000 0 0 0 0 0 0
[SHAPES]
shape_id 1
num_samples 4
{mag}
shape_id 2
num_samples 4
0
0
0
0
"""
    seq = from_pulseq(text, readout_s=(0.0294, 0.0296))
    pulse, = seq.rf
    assert pulse.window == pytest.approx((0.0, 0.001), abs=1e-15)
    assert pulse.flip_deg == pytest.approx(90.0)
    assert seq.echo_idx * seq.dt == pytest.approx(0.030)
    assert seq.readout_window == pytest.approx((0.0299, 0.0301))
    assert np.any(seq.G[0, :50, 0])
    assert not np.any(seq.G_eff[0, :50])

    dt = 1e-5
    lobe = np.r_[np.arange(10) / 10, np.ones(20), np.arange(10, 0, -1) / 10]
    q = 2 * np.pi * 1e6 * dt * np.cumsum(np.r_[np.zeros(100), lobe, -lobe, 0.0])
    assert seq.b()[0] == pytest.approx(dt * np.sum(q ** 2), rel=5e-8)
    assert np.max(seq.G) == pytest.approx(1e6 / GAMMA_BAR)

    # Exact constant-rate Bloch evolution of (transverse, longitudinal) on each RF raster interval.
    # The static spin at the gradient origin accrues only RF rotation and T2 decay.
    t2, step = 0.030, 0.00025
    decay = 0.5 / t2
    state = np.array([0.0, 1.0])
    for magnitude in shape:
        omega = 2 * np.pi * 250 * magnitude
        nu = np.sqrt(omega ** 2 - decay ** 2)
        generator = np.array([[-decay, omega], [-omega, decay]])
        state = np.exp(-decay * step) * (np.cos(nu * step) * state + np.sin(nu * step) / nu * (generator @ state))
    want = state[0] * np.exp(-(0.030 - 0.001) / t2)
    walk = np.zeros((1, seq.echo_idx + 1, 3))
    got = replay_bloch(walk, seq.dt, seq.G, seq.dt, seq.rf, T2=t2)
    np.testing.assert_allclose(np.abs(got), want, rtol=2e-6, atol=0)


def test_pulseq_single_adc_reads_only_the_second_spin_echo():
    text = """[VERSION]
major 1
minor 5
revision 0
[DEFINITIONS]
BlockDurationRaster 0.00002
GradientRasterTime 0.00002
RadiofrequencyRasterTime 0.00002
[BLOCKS]
1 800 1 0 0 0 0 0
2 1600 2 0 0 0 0 0
3 810 2 0 0 0 0 0
4 20 0 0 0 0 1 0
[RF]
1 312.5 1 2 3 400 0 0 0 0 0 e
2 625 1 2 3 400 0 0 0 0 0 r
[ADC]
1 20 20000 0 0 0 0 0 0
[SHAPES]
shape_id 1
num_samples 2
1
1
shape_id 2
num_samples 2
0
0
shape_id 3
num_samples 2
0
40
"""
    seq = from_pulseq(text)
    assert seq.echoes == pytest.approx((0.0324, 0.0644))
    assert seq.readout == (3220,)
    assert seq.echo_idx * seq.dt == pytest.approx(0.0644)
    assert seq.rf.n_refocusing == 2
