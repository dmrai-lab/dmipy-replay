"""Independent water-frame oracles for the finite RF carrier."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from dmipy_analytic.constants import GAMMA

from dmipy_replay import ScannerSequence, read_rpk
from dmipy_replay.acquisition.rf import B1Pulse, RFEvent
from dmipy_replay.replay.bloch import _bloch_timeline, replay_bloch
from dmipy_replay.replay.bloch_jax import replay_bloch_jax
from dmipy_replay.sequences.pulseq import from_pulseq

from test_built_timings import _PREP_FAMILIES, _EXCITE, _PREP, _REFOCUS, _prepared_echo

DT = 20e-6
FLOAT32_ATOL = 3e-5   # roundoff in the JAX scan over hundreds of pieces


@pytest.fixture(params=[replay_bloch, replay_bloch_jax], ids=['numpy', 'jax'])
def engine(request):
    if request.param is replay_bloch_jax:
        pytest.importorskip('jax')
    return request.param


def _pulse(start, length, flip, offset, axis=23.0):
    return RFEvent((start + length / 2) * DT, flip, axis_deg=axis, duration_s=length * DT, offset_hz=offset)


def _replay(engine, events, steps, *, fields=(0.0,), start=None, z=None, G=None, **kw):
    fields = np.asarray(fields)
    walk = np.zeros((fields.size, steps + 1, 3))
    if z is not None:
        walk[..., 2] = np.asarray(z)[:, None]
    if G is None:
        G = np.zeros((1, steps + 1, 3))
    extra = np.broadcast_to(2 * np.pi * DT * fields[:, None], walk.shape[:2])
    t0 = None if start is None else start * DT
    return engine(walk, DT, G, DT, events, t0=t0, extra_phase_per_step=extra, return_state=True, **kw)


def _expm(A):
    """Stacked matrix exponential by scaling and squaring with an 18-term Taylor polynomial (numpy only, so
    the oracle runs on the core lane without scipy): exact to roundoff for the small norms here."""
    A = np.asarray(A, np.float64)
    norm = float(np.abs(A).sum(axis=-1).max())
    s = max(0, int(np.ceil(np.log2(norm / 0.5)))) if norm > 0.5 else 0
    A = A / 2.0 ** s
    E = np.broadcast_to(np.eye(A.shape[-1]), A.shape).copy()
    term = E.copy()
    for k in range(1, 19):
        term = term @ A / k
        E = E + term
    for _ in range(s):
        E = E @ E
    return E


def _water_oracle(events, steps, fields, T1=np.inf, T2=np.inf, M0=1.0, *, slice_fields=None, dt=DT):
    """Integrate the affine Bloch equation dM/dt = omega(t) x M - diag(1/T2, 1/T2, 1/T1) M + (0, 0, M0/T1).

    At fixed field, each midpoint generator is exponentiated on a grid four times
    finer than replay's, as the augmented 4x4 system d[M;1]/dt = [[A, b], [0, 0]] [M;1] with b = (0, 0, M0/T1)
    -- the longitudinal recovery toward the equilibrium M0. The B1 vector turns directly in the water frame.
    """
    h = dt / 4
    times = (np.arange(steps * 4) + 0.5) * h
    rf = np.zeros(times.size, dtype=complex)
    in_pulse = np.zeros(times.size, dtype=bool)
    for event in events:
        start = event.t_s - event.duration_s / 2
        local = times - start
        active = (local >= 0.0) & (local < event.duration_s)
        in_pulse |= active
        axis = np.deg2rad(event.axis_deg) + 2 * np.pi * event.offset_hz * local[active]
        rf[active] += np.deg2rad(event.flip_deg) / event.duration_s * np.exp(1j * axis)
    generator = np.zeros((times.size, 4, 4))
    generator[:, 0, 2], generator[:, 2, 0] = rf.imag, -rf.imag
    generator[:, 1, 2], generator[:, 2, 1] = -rf.real, rf.real
    generator[:, range(3), range(3)] = [-1 / T2, -1 / T2, -1 / T1]
    generator[:, 2, 3] = M0 / T1 if np.isfinite(T1) else 0.0
    out = []
    for i, field in enumerate(fields):
        hz = field if slice_fields is None else field + slice_fields[i] * in_pulse
        generator[:, 0, 1], generator[:, 1, 0] = -2 * np.pi * hz, 2 * np.pi * hz
        state = np.array([0.0, 0.0, 1.0, 1.0])
        for evolution in _expm(h * generator):
            state = evolution @ state
        out.append(state[:3])
    return np.array(out).T


def _splitting_tolerance(events, fields, T1=np.inf, T2=np.inf, *, dt=DT):
    # The midpoint rotation splits precession and RF. Bound the double commutator
    # terms by the RF area times dt**2 * (rate**2 + 2*rate*nutation) / 12 per pulse.
    error = FLOAT32_ATOL
    for event in events:
        flip = abs(np.deg2rad(event.flip_deg))
        rate = 2 * np.pi * max(abs(f - event.offset_hz) for f in fields) + 1 / T1 + 1 / T2
        error += flip * dt**2 * rate * (rate + 2 * flip / event.duration_s) / 12
    return error


@pytest.mark.parametrize('count,offset,length,period,ordinary', [
    (2, 500.0, 100, 200, False),   # whole cycles over the pulse and the period
    (2, 500.0, 75, 200, False),    # fractional pulse, whole period
    (3, 500.0, 100, 207, True),    # whole pulse, fractional period, ordinary pulse after offset
    (4, 1000.0, 50, 100, False),  # whole cycles at 1000 Hz
    (4, 1000.0, 37, 107, False),  # fractional pulse and period
    (4, 750.0, 75, 207, True),     # fractional pulse and period
])
@pytest.mark.parametrize('flip', [30.0, 60.0, 105.0])
@pytest.mark.parametrize('relax', [False, True])
def test_carrier_train_against_water_frame(engine, count, offset, length, period, ordinary, flip, relax):
    events = [_pulse(10 + i * period, length, flip, 0.0 if ordinary and i == 1 else offset, 23 + 31 * i)
              for i in range(count)]
    steps = 20 + (count - 1) * period + length
    fields = [0.0] if count == 2 else [113.0, -113.0]
    T1, T2 = (0.09, 0.025) if relax else (np.inf, np.inf)
    # At a finite T1 the magnetisation regrows toward equilibrium over the intervals between the pulses and a
    # later pulse tips the regrown part back into the read: the route serves the train with the recovery, and
    # the oracle comparison below runs against the affine (recovering) water frame. At infinite T1 nothing
    # regrows and the same comparison runs against the decaying frame.
    expected = _water_oracle(events, steps, fields, T1, T2)
    actual, _ = _replay(engine, events, steps, fields=fields, T1=T1, T2=T2)
    np.testing.assert_allclose(actual[0], expected, atol=_splitting_tolerance(events, fields, T1, T2), rtol=0)


def test_a_single_carrier_pulse_at_a_finite_t1_still_matches_the_water_frame(engine):
    """One pulse is a single excitation: nothing later tips the regrown longitudinal magnetisation back, so
    the read is the transverse decay alone and the carrier plus relaxation still compose against the oracle
    (which now carries the recovery on its longitudinal part)."""
    pulse = _pulse(10, 100, 60.0, 500.0)
    steps = 20 + 100
    fields = [113.0, -113.0]
    T1, T2 = 0.09, 0.025
    expected = _water_oracle([pulse], steps, fields, T1, T2)
    actual, _ = _replay(engine, [pulse], steps, fields=fields, T1=T1, T2=T2)
    np.testing.assert_allclose(actual[0], expected, atol=_splitting_tolerance([pulse], fields, T1, T2), rtol=0)


def test_returns_to_water_frame_at_pulse_end_across_windows(engine):
    pulse = _pulse(10, 75, 72.0, 500.0)
    next_pulse = _pulse(192, 60, 53.0, 0.0, 71.0)
    events = [pulse, next_pulse]
    fields = [113.0, -113.0]
    state, _ = _replay(engine, events, 48, start=0, fields=fields)
    # End the second window at the first pulse's end and check the phase against the water frame.
    state, _ = _replay(engine, events, 37, start=48, fields=fields, M_init=state)
    expected = _water_oracle([pulse], 85, fields)
    np.testing.assert_allclose(state[0], expected, atol=_splitting_tolerance([pulse], fields), rtol=0)
    state, _ = _replay(engine, events, 175, start=85, fields=fields, M_init=state)
    whole, _ = _replay(engine, events, 260, fields=fields)
    np.testing.assert_allclose(state, whole, atol=FLOAT32_ATOL, rtol=0)


def test_the_carrier_step_and_piece_use_the_same_unclipped_clock():
    from dmipy_replay.acquisition.rf import rf_carrier_phase

    edges = [0.0, 0.0015, 0.002, 0.0025, 0.003]
    expected = 2 * np.pi * 500 * np.asarray([-0.0005, -0.0005, 0.001, 0.0])
    steps = [rf_carrier_phase(500.0, 0.001, 0.0025, a, b) for a, b in zip(edges, edges[1:])]
    pieces = rf_carrier_phase(500.0, 0.001, 0.0025, edges[:-1], edges[1:])
    np.testing.assert_array_equal(steps, pieces)
    np.testing.assert_allclose(pieces, expected, atol=1e-14, rtol=0)


def test_a_packed_walk_carries_the_carrier_across_its_window(engine):
    path = Path(__file__).parent / 'data' / 'windows.rpk'
    assert sha256(path.read_bytes()).hexdigest() == '402adfa5b655c6da2ec488874e734414074343ff02b9874e9e238402a591df6b'
    pack = read_rpk(path, allow_uncertified=True).walkers(0, 2)
    mid = pack.T_window
    duration = 20 * pack.dt
    frequency, phase = 36.0, 23.0
    end = mid + 15 * pack.dt
    pulse = RFEvent(mid, 90.0, axis_deg=phase, duration_s=duration, offset_hz=frequency)
    seq = ScannerSequence(G=np.zeros((1, int(round(end / pack.dt)) + 1, 3)), dt=pack.dt, rf=[pulse])
    backend = 'numpy' if engine is replay_bloch else 'jax'
    resonant, opposite = pack.replay_bloch(seq, backend=backend, complex_signal=True, per_walker=True,
                                         off_resonance_T=(2 * np.pi * frequency / GAMMA) * np.array([1.0, -1.0]))[:, 0]
    # On resonance the pulse tips about its starting axis, while the water phase
    # advances throughout the interval from the beginning of the pulse to readout.
    expected = -1j * np.exp(1j * (np.deg2rad(phase) + 2 * np.pi * frequency * (end - (mid - duration / 2))))
    assert resonant == pytest.approx(expected, abs=FLOAT32_ATOL)
    assert abs(opposite) < 0.35


@pytest.mark.parametrize('field_source', ['water', 'bound'])
def test_positive_offset_matches_positive_field_and_turning_envelope(engine, field_source):
    fields = [500.0, -500.0] if field_source == 'water' else [500.0, 0.0]
    pulse = _pulse(20, 173, 90.0, 500.0)
    stops = 221
    opts = dict(fields=fields)
    if field_source == 'bound':
        edges, _, _ = _bloch_timeline([pulse], stops + 1, DT)
        bound = np.broadcast_to([[1.0], [0.0]], (2, edges.size - 1))
        opts = dict(fields=[0.0, 0.0], bound_frac=bound, off_resonance_bound=500.0, T1_bound=np.inf, T2_bound=np.inf)
    times = (np.arange(173) + 0.5) * DT
    amp = (np.pi / 2) / (GAMMA * pulse.duration_s)
    envelope = B1Pulse(amp * np.exp(2j * np.pi * pulse.offset_hz * times), DT)
    turning = replace(pulse, offset_hz=0.0, envelope=envelope)
    actual, _ = _replay(engine, [pulse], stops, **opts)
    explicit, _ = _replay(engine, [turning], stops, **opts)
    np.testing.assert_allclose(actual, explicit, atol=FLOAT32_ATOL, rtol=0)
    np.testing.assert_allclose(actual[0], _water_oracle([pulse], stops, fields),
                               atol=_splitting_tolerance([pulse], fields), rtol=0)
    assert abs(actual[0, 2, 0]) < 0.001
    assert actual[0, 2, 1] > 0.9


def test_phase_conversions_and_abutting_pulses(engine):
    start, length, f = 13, 74, 713.0
    phase_at_centre = 47.0
    pulse = _pulse(start, length, 110.0, f, phase_at_centre - 180 * f * length * DT)
    ref_phase = phase_at_centre - 360 * f * (start + length / 2) * DT
    def continuous_axis(step):
        return ref_phase + 360 * f * step * DT

    next_pulse = _pulse(167, 46, 63.0, f, continuous_axis(167))
    folded = [_pulse(start, length // 2, 55.0, f, pulse.axis_deg),
              _pulse(start + length // 2, length // 2, 55.0, f, pulse.axis_deg + 180 * f * length * DT),
              next_pulse]
    # Write both carriers directly on the envelope raster, using centre and global time.
    explicit = []
    for event, axes in ((pulse, phase_at_centre + 360 * f * (np.arange(length) + 0.5 - length / 2) * DT),
                        (next_pulse, continuous_axis(167 + np.arange(46) + 0.5))):
        b1 = np.deg2rad(event.flip_deg) / (GAMMA * event.duration_s) * np.exp(1j * np.deg2rad(axes))
        explicit.append(replace(event, axis_deg=0.0, offset_hz=0.0, envelope=B1Pulse(b1, DT)))
    fields = [200.0, -200.0]
    actual, _ = _replay(engine, [pulse, next_pulse], 240, fields=fields)
    for schedule in (folded, explicit):
        other, _ = _replay(engine, schedule, 240, fields=fields)
        np.testing.assert_allclose(actual, other, atol=FLOAT32_ATOL, rtol=0)

    # Combine a complex envelope with a carrier on the same event. Its phase
    # must add to both the starting axis and the carrier advance at each sample.
    sample = np.arange(length) + 0.5
    shape_phase = 0.6 * np.sin(2 * np.pi * sample / length) + 0.35
    amp = np.deg2rad(pulse.flip_deg) / (GAMMA * pulse.duration_s)
    shaped = replace(pulse, envelope=B1Pulse(amp * np.exp(1j * shape_phase), DT))
    played_phase = np.deg2rad(pulse.axis_deg) + 2 * np.pi * f * sample * DT + shape_phase
    played = replace(pulse, axis_deg=0.0, offset_hz=0.0, envelope=B1Pulse(amp * np.exp(1j * played_phase), DT))
    actual, _ = _replay(engine, [shaped, next_pulse], 240, fields=fields)
    expected, _ = _replay(engine, [played, next_pulse], 240, fields=fields)
    np.testing.assert_allclose(actual, expected, atol=FLOAT32_ATOL, rtol=0)


def test_zero_offset_instantaneous_pulses_and_single_pulse_magnitude(engine):
    atol = 2e-14 if engine is replay_bloch else FLOAT32_ATOL
    pulse = _pulse(10, 75, 60.0, 0.0)
    hard = replace(pulse, duration_s=0.0)
    hard_state, _ = _replay(engine, [hard], 100)
    offset_hard, _ = _replay(engine, [replace(hard, offset_hz=500.0)], 100)
    np.testing.assert_array_equal(hard_state, offset_hard)
    finite, _ = _replay(engine, [pulse], 100)
    np.testing.assert_allclose(finite, hard_state, atol=atol, rtol=0)
    assert np.linalg.norm(finite[0, :2, 0]) == pytest.approx(np.sqrt(3) / 2, abs=atol)
    # Released on-resonance-water values for a single finite 60 degree pulse.
    for offset in (500.0, -500.0):
        state, _ = _replay(engine, [replace(pulse, offset_hz=offset)], 100)
        magnitude = np.linalg.norm(state[0, :2, 0])
        assert magnitude == pytest.approx(0.2856878393934987, abs=atol)
        assert state[0, 2, 0] == pytest.approx(0.9583227318720342, abs=atol)


def _slice_profile(engine, event, positions, *, route, grad, start, length, steps):
    """The magnetisation of static spins at ``positions`` under ``event`` with a slice gradient stated one of two ways."""
    if route == 'slice_offsets':
        opts = dict(slice_offsets=positions, slice_gradient=grad)
    else:
        G = np.zeros((1, steps + 1, 3))
        G[0, start:start + length, 2] = grad
        opts = dict(z=positions, G=G)
    state, _ = _replay(engine, [event], steps, fields=np.zeros(positions.size), **opts)
    return state[0]


def _slice_pulse(start, length, grad, z0):
    f = GAMMA / (2 * np.pi) * grad * z0
    x = (np.arange(length) + 0.5) / length - 0.5
    shape = np.sinc(6 * x) * (0.5 + 0.5 * np.cos(2 * np.pi * x))
    b1 = shape * (np.pi / 2) / (GAMMA * DT * shape.sum())
    return replace(_pulse(start, length, 90.0, f), flip_deg=None, envelope=B1Pulse(b1, DT))


@pytest.mark.parametrize('gradient_route', ['slice_offsets', 'waveform'])
def test_off_centre_slice_translates_profile(engine, gradient_route):
    start, length, steps = 25, 150, 210
    grad, z0 = 0.01, 0.01
    pulse = _slice_pulse(start, length, grad, z0)
    turning = np.exp(2j * np.pi * pulse.offset_hz * (np.arange(length) + 0.5) * DT)
    explicit = replace(pulse, offset_hz=0.0, envelope=B1Pulse(pulse.envelope.b1 * turning, DT))
    delta = z0 * np.arange(-8, 3) / 4   # includes -z0 and +z0 after translation

    def profile(event, positions):
        return _slice_profile(engine, event, positions, route=gradient_route, grad=grad, start=start, length=length, steps=steps)

    shifted = profile(pulse, delta + z0)
    centred = profile(replace(pulse, offset_hz=0.0), delta)
    np.testing.assert_allclose(shifted, profile(explicit, delta + z0), atol=FLOAT32_ATOL, rtol=0)
    np.testing.assert_allclose(np.linalg.norm(shifted[:2], axis=0), np.linalg.norm(centred[:2], axis=0),
                               atol=FLOAT32_ATOL, rtol=0)
    assert abs(shifted[2, 0]) > 0.99      # -z0
    assert abs(shifted[2, 8]) < 0.001     # +z0


def test_the_precession_of_a_slice_gradient_stays_after_the_pulse(engine):
    # The carrier's phase is returned at the pulse end; the slice gradient's is real precession and is not. Both ways of
    # stating the gradient give the same magnetisation, the transverse phase included.
    start, length, steps = 25, 150, 210
    grad, z0 = 0.0073, 0.0037   # off the symmetric points, and a fractional number of carrier turns
    pulse, positions = _slice_pulse(start, length, grad, z0), z0 + np.array([-3.1e-3, -0.7e-3, 0.0, 1.3e-3])
    one, two = (_slice_profile(engine, pulse, positions, route=route, grad=grad, start=start, length=length, steps=steps)
                for route in ('slice_offsets', 'waveform'))
    assert np.linalg.norm(one[:2], axis=0).min() > 0.1   # the phase is defined at every position
    np.testing.assert_allclose(one, two, atol=FLOAT32_ATOL, rtol=0)


@pytest.mark.parametrize('slice_select', [False, True], ids=['negative-saturation', 'positive-slice'])
def test_pulseq_rf_offsets_keep_the_file_sign_and_start_phase(engine, slice_select, tmp_path):
    # A 4 ms block pulse, with the time shape explicitly giving both edges.
    frequency = 521 if slice_select else -521
    use = 'e' if slice_select else 's'
    gz = 1 if slice_select else 0
    text = f"""[VERSION]
major 1
minor 5
revision 0
[DEFINITIONS]
BlockDurationRaster 0.00002
GradientRasterTime 0.00002
RadiofrequencyRasterTime 0.00002
[BLOCKS]
1 230 1 0 0 {gz} 0 0
[RF]
1 62.5 1 2 3 2000 200 0 0 {frequency} 0.37 {use}
[TRAP]
1 52100 200 4000 200 0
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
200
"""
    seq_file = tmp_path / 'block.seq'
    seq_file.write_text(text)
    seq = from_pulseq(seq_file)
    pulse, = seq.rf
    assert pulse.offset_hz == frequency
    assert np.deg2rad(pulse.axis_deg) == pytest.approx(0.37)
    fields = [0.0, 0.0] if slice_select else [-521.0, 521.0]
    z = [0.01, -0.01] if slice_select else None
    state, _ = _replay(engine, seq.rf, seq.n_t - 1, fields=fields, z=z, G=seq.G)
    assert abs(state[0, 2, 0]) < 0.001
    assert state[0, 2, 1] > 0.99
    if not slice_select:
        expected = _water_oracle([pulse], seq.n_t - 1, fields)
        np.testing.assert_allclose(state[0], expected, atol=_splitting_tolerance([pulse], fields), rtol=0)


@pytest.mark.parametrize('count,offset,length,period', [(2, 500.0, 100, 200), (4, 1000.0, 38, 107)])
@pytest.mark.parametrize('route', ['slice_offsets', 'waveform', 'binding'])
def test_carrier_train_with_slice_selection_or_binding(engine, count, offset, length, period, route):
    events = [_pulse(10 + i * period, length, 60.0, offset, 23 + 31 * i) for i in range(count)]
    steps = 20 + (count - 1) * period + length
    T1, T2 = 0.09, 0.025
    grad = 0.01
    positions = np.array([0.002, -0.003])
    slice_fields = GAMMA * grad * positions / (2 * np.pi)
    if route == 'binding':
        fields = [113.0, 0.0]
        edges, _, _ = _bloch_timeline(events, steps + 1, DT)
        bound = np.broadcast_to([[1.0], [0.0]], (2, edges.size - 1))
        opts = dict(T1=T1, T2=T2, bound_frac=bound, off_resonance_bound=113.0, T1_bound=T1, T2_bound=T2)
        expected = _water_oracle(events, steps, fields, T1, T2)
    else:
        fields = [0.0, 0.0]
        opts = dict(T1=T1, T2=T2)
        if route == 'slice_offsets':
            opts.update(slice_offsets=positions, slice_gradient=grad)
        else:
            G = np.zeros((1, steps + 1, 3))
            for i in range(count):
                start = 10 + i * period
                G[0, start:start + length, 2] = grad
            opts.update(G=G, z=positions)
        expected = _water_oracle(events, steps, fields, T1, T2, slice_fields=slice_fields)
        fields = slice_fields
    actual, _ = _replay(engine, events, steps, fields=[0.0, 0.0], **opts)
    np.testing.assert_allclose(actual[0], expected, atol=_splitting_tolerance(events, fields, T1, T2), rtol=0)


def test_a_readout_inside_the_second_pulse_is_in_the_water_frame(engine):
    events = [_pulse(10, 75, 60.0, 500.0), _pulse(130, 38, 60.0, 1000.0, 54.0)]
    echo = 157
    fields, T1, T2 = [113.0], 0.09, 0.025
    reference = _water_oracle(events, echo, fields, T1, T2)[:, 0]
    state, _ = _replay(engine, events, echo, fields=fields, T1=T1, T2=T2, start=0)
    _, signals = _replay(engine, events, 190, fields=fields, T1=T1, T2=T2, echo_steps=[echo])
    expected = reference[0] + 1j * reference[1]
    tol = _splitting_tolerance(events, fields, T1, T2)
    assert signals[0, 0] == pytest.approx(expected, abs=tol)
    np.testing.assert_allclose(state[0, :, 0], reference, atol=tol, rtol=0)


@pytest.mark.parametrize('offsets', [(0.0, 0.0), (500.0, 1000.0)], ids=['on-resonance', 'offset'])
@pytest.mark.parametrize('shift', [0.0, 0.25, 0.5])
def test_a_walk_that_ends_inside_a_pulse_is_the_longer_walk_read_there(engine, offsets, shift):
    # shift 0.5 puts the partial rotations of the second pulse on the block ends themselves
    events = [_pulse(10 + shift, 75, 60.0, offsets[0]), _pulse(130 + shift, 38, 60.0, offsets[1], 54.0)]
    kw = dict(fields=[113.0], T1=0.09, T2=0.025)
    for end in (135, 149, 157, 168, 169, 175):
        _, longer = _replay(engine, events, 190, echo_steps=[end], **kw)
        _, last = _replay(engine, events, end, echo_steps=[end], **kw)
        state, _ = _replay(engine, events, end, start=0, **kw)
        first, _ = _replay(engine, events, 60, start=0, **kw)
        resumed, _ = _replay(engine, events, end - 60, start=60, M_init=first, **kw)
        for signal in (last[0, 0], state[0, 0, 0] + 1j * state[0, 1, 0], resumed[0, 0, 0] + 1j * resumed[0, 1, 0]):
            assert signal == pytest.approx(longer[0, 0], abs=2e-6 if engine is replay_bloch_jax else 1e-12)


def test_a_pulse_that_begins_after_the_walk_is_refused_and_one_that_runs_past_it_is_not(engine):
    _replay(engine, [_pulse(90, 40, 60.0, 0.0)], 100, start=None)
    for event in (_pulse(101, 40, 60.0, 0.0), RFEvent(101 * DT, 60.0)):
        with pytest.raises(ValueError, match='lies outside the walk'):
            _replay(engine, [event], 100, start=None)


@pytest.mark.parametrize('centre_steps', [0.0, 10.0, 49.0])
@pytest.mark.parametrize('offset', [0.0, 500.0])
def test_a_pulse_that_begins_before_the_sequence_is_refused_with_the_nearest_valid_one(engine, centre_steps, offset):
    """A finite pulse is stated by its centre, so one centred earlier than half its length begins before ``t = 0``.
    Neither is the pulse shifted to start at 0 nor are its first steps cut: it is refused by name and the message
    states the same pulse centred at half its length."""
    length = 100
    event = RFEvent(centre_steps * DT, 60.0, axis_deg=23.0, duration_s=length * DT, offset_hz=offset)
    with pytest.raises(ValueError, match='rf_pulse_starts_before_sequence') as refused:
        _replay(engine, [event], 140)
    assert f't_s = {length * DT / 2:.6g} s (half its length)' in str(refused.value)
    assert f'SequenceTiming, state t_prep = {length * DT / 2:.6g} s or more' in str(refused.value)
    assert f'begins at {(centre_steps - length / 2) * DT:.6g} s' in str(refused.value)
    with pytest.raises(ValueError, match='rf_pulse_starts_before_sequence'):
        _bloch_timeline([event], 141, DT)
    # The pulse beside it, stated the way the message states it, plays.
    _replay(engine, [RFEvent(length * DT / 2, 60.0, axis_deg=23.0, duration_s=length * DT, offset_hz=offset)], 140)


def test_a_hard_pulse_at_zero_and_a_window_of_the_walk_are_not_refused(engine):
    _replay(engine, [RFEvent(0.0, 90.0)], 50)
    # The replay of a window (``t0`` given) takes the schedule of the whole walk as it is: what lies before the window
    # belongs to another window, and the whole schedule is checked once, without ``t0``.
    early = RFEvent(20 * DT, 60.0, duration_s=100 * DT)
    first, _ = _replay(engine, [early], 40, start=0)
    _replay(engine, [early], 40, start=40, M_init=first)


@pytest.mark.parametrize('relax', [False, True])
@pytest.mark.parametrize('offset', [0.0, 500.0])
@pytest.mark.parametrize('written', ['centre', 'half-length', 'just-before'])
def test_the_nearest_valid_pulse_and_a_pulse_that_begins_at_zero_match_the_water_frame(engine, relax, offset, written):
    """The pulse the refusal names, centred at half its length, begins at exactly 0 and is played to the engine's own
    step error against the water frame, however its centre is written. A centre one rounding below half the
    length is within the tolerance (1e-9 of the step) and is played too."""
    length = 100
    centre = {'centre': length / 2 * DT, 'half-length': (length * DT) / 2.0,
              'just-before': np.nextafter(length * DT / 2.0, 0.0)}[written]
    event = RFEvent(centre, 60.0, axis_deg=23.0, duration_s=length * DT, offset_hz=offset)
    steps, fields = length + 20, [113.0, -113.0]
    T1, T2 = (0.09, 0.025) if relax else (np.inf, np.inf)
    expected = _water_oracle([event], steps, fields, T1, T2)
    actual, _ = _replay(engine, [event], steps, fields=fields, T1=T1, T2=T2)
    np.testing.assert_allclose(actual[0], expected, atol=_splitting_tolerance([event], fields, T1, T2), rtol=0)


def test_random_trains_agree_with_the_bloch_equations(engine):
    rng = np.random.default_rng(20261223)
    for case in range(12):
        events, at = [], 20
        for _ in range(int(rng.integers(1, 5))):
            length = int(rng.integers(20, 120))
            events.append(_pulse(at, length, float(rng.uniform(20, 180)), float(rng.choice([0.0, rng.uniform(-1500, 1500)])),
                                 float(rng.uniform(0, 360))))
            begin, at = at, at + length + int(rng.integers(5, 180))
        inside, after = begin + int(rng.integers(3, length - 3)), begin + length + int(rng.integers(3, 60))
        fields = [float(rng.uniform(-300, 300))]
        T1, T2 = (np.inf, np.inf) if case % 3 == 0 else (float(rng.uniform(0.05, 1.0)), float(rng.uniform(0.01, 0.08)))
        _, signals = _replay(engine, events, after, fields=fields, T1=T1, T2=T2, echo_steps=[inside, after])
        tol = _splitting_tolerance(events, fields, T1, T2)
        for got, step in zip(signals[0], (inside, after)):
            want = _water_oracle(events, step, fields, T1, T2)[:, 0]
            assert got == pytest.approx(want[0] + 1j * want[1], abs=tol)


@pytest.mark.parametrize('count,frequency,length,period', [(2, 500.0, 100, 200), (4, 1000.0, 38, 107)])
@pytest.mark.parametrize('relax', [False, True])
def test_analytic_voxel_plays_the_field_during_the_offset_train(tmp_path, count, frequency, length, period, relax):
    pytest.importorskip('scipy')
    from dmipy_replay import Tissue
    from dmipy_replay.phantom import FreeWater
    from dmipy_replay.replay.phantom import read_rph, write_rph

    path = tmp_path / 'water.rph'
    T1, T2 = (0.09, 0.025) if relax else (np.inf, np.inf)
    tissue = Tissue(D=3e-9, T1=T1, T2=T2) if relax else Tissue(D=3e-9)
    form = FreeWater(m0=1.0, tissue=tissue)
    write_rph(path, voxel_index=[[0, 0, 0]], substrate_id=[[0]], geometric_fraction=[[1.0]],
              substrates=[form.to_meta()], grid=dict(shape=(1, 1, 1), voxel_size_m=(1e-3,) * 3),
              pose_quat=np.array([[[1.0, 0.0, 0.0, 0.0]]]), id='water', license='CC0-1.0', citation='test')
    phantom = read_rph(path)
    events = [_pulse(10 + i * period, length, 60.0, frequency, 23 + 31 * i) for i in range(count)]
    steps, field = 15 + (count - 1) * period + length, 275.0
    seq = ScannerSequence(G=np.zeros((1, steps + 1, 3)), dt=DT, rf=events)
    ref = _water_oracle(events, steps, [field], T1, T2)[:, 0]
    _, signals = phantom.replay_bloch(seq, off_resonance=2 * np.pi * field / GAMMA,
                                     off_resonance_tolerance=None, complex_signal=True)
    assert signals[0, 0] == pytest.approx(ref[0] + 1j * ref[1], abs=_splitting_tolerance(events, [field], T1, T2))


@pytest.mark.parametrize('field', [0.0, 50.0])
@pytest.mark.parametrize('pulses,steps', [
    ([(0, 0, 90, 90), (5e-3, 0, 90, 90), (25e-3, 0, 90, 90)], 1500),
    ([(0, 3e-3, 90, 90), (10e-3, 3e-3, 180, 0)], 1075),
    ([(0, 2e-3, 30, 90)], 600),
], ids=['stimulated-echo', 'long-spin-echo', 'gradient-echo'])
def test_free_water_in_a_voxel_relaxes_and_precesses_with_the_pulses(tmp_path, pulses, steps, field):
    """T1 while the magnetisation is stored, T2 while it is transverse, the field on during the pulses."""
    pytest.importorskip('scipy')
    from dmipy_replay import Tissue
    from dmipy_replay.phantom import FreeWater
    from dmipy_replay.replay.phantom import read_rph, write_rph

    T1, T2 = 1.0, 0.05
    path = tmp_path / 'water.rph'
    write_rph(path, voxel_index=[[0, 0, 0]], substrate_id=[[0]], geometric_fraction=[[1.0]],
              substrates=[FreeWater(m0=1.0, tissue=Tissue(D=3e-9, T1=T1, T2=T2)).to_meta()],
              grid=dict(shape=(1, 1, 1), voxel_size_m=(1e-3,) * 3), pose_quat=np.array([[[1.0, 0.0, 0.0, 0.0]]]),
              id='water', license='CC0-1.0', citation='test')
    events = [RFEvent(start + length / 2, flip, axis_deg=axis, duration_s=length) for start, length, flip, axis in pulses]
    seq = ScannerSequence(G=np.zeros((1, steps + 1, 3)), dt=DT, rf=events)
    options = dict(off_resonance=2 * np.pi * field / GAMMA) if field else {}
    _, signals = read_rph(path).replay_bloch(seq, off_resonance_tolerance=None, complex_signal=True, **options)

    # The Bloch equations of one still spin, each stretch between pulse edges solved exactly.
    from scipy.linalg import expm
    omega, m, now = 2 * np.pi * field, np.array([0.0, 0.0, 1.0, 1.0]), 0.0

    def stretch(state, seconds, b1):
        return expm(seconds * np.array([[-1 / T2, -omega, b1.imag, 0], [omega, -1 / T2, -b1.real, 0],
                                        [-b1.imag, b1.real, -1 / T1, 1 / T1], [0, 0, 0, 0]])) @ state

    for start, length, flip, axis in pulses:
        m = stretch(m, start - now, 0j)
        angle, turn = np.deg2rad(flip), np.exp(1j * np.deg2rad(axis))
        if length:
            m = stretch(m, length, angle / length * turn)
        else:
            generator = np.zeros((4, 4))
            generator[0, 2], generator[1, 2] = angle * turn.imag, -angle * turn.real
            generator[2, 0], generator[2, 1] = -angle * turn.imag, angle * turn.real
            m = expm(generator) @ m
        now = start + length
    m = stretch(m, steps * DT - now, 0j)
    assert signals[0, 0] == pytest.approx(m[0] + 1j * m[1], abs=1e-3)


@pytest.mark.parametrize('count,frequency,length,period', [(2, 500.0, 100, 200), (4, 1000.0, 38, 107)])
def test_pulseq_offset_train_plays_the_stated_start_phases(engine, count, frequency, length, period):
    # A native Pulseq train uses the file's block clock and RF delay. Build
    # the reference schedule directly from the prescribed phases and durations.
    phase = [23.0 + 31.0 * i for i in range(count)]
    blocks = "\n".join(f"{i} {period} {i} 0 0 0 0 0" for i in range(1, count + 1))
    amp = 1 / (6 * length * DT)
    pulses = "\n".join(
        f"{i} {amp:.16g} 1 2 3 {length * DT * 5e5:.16g} 0 0 0 {frequency} {np.deg2rad(ax):.16g} s"
        for i, ax in enumerate(phase, 1)
    )
    seq = from_pulseq(f"""[VERSION]
major 1
minor 5
revision 0
[DEFINITIONS]
BlockDurationRaster {DT}
GradientRasterTime {DT}
RadiofrequencyRasterTime {DT}
[BLOCKS]
{blocks}
[RF]
{pulses}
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
{length}
""")
    events = [_pulse(i * period, length, 60.0, frequency, ax) for i, ax in enumerate(phase)]
    T1, T2, fields = 0.09, 0.025, [113.0]
    steps = count * period
    actual, _ = _replay(engine, seq.rf, steps, fields=fields, T1=T1, T2=T2)
    expected = _water_oracle(events, steps, fields, T1, T2)
    np.testing.assert_allclose(actual[0], expected, atol=_splitting_tolerance(events, fields, T1, T2), rtol=0)


@pytest.mark.parametrize('count,frequency,duration,period', [(2, 500.0, 0.002, 0.004), (4, 1000.0, 0.00075, 0.002125)])
@pytest.mark.parametrize('route', ['numpy', 'jax', 'walker', 'packed-voxel', 'binding-pack'])
def test_offset_train_through_pack_reads(route, count, frequency, duration, period, tmp_path):
    if route == 'packed-voxel':
        pytest.importorskip('scipy')
    from dmipy_replay import Tissue
    from dmipy_replay.replay.phantom import read_rph, write_rph

    if route == 'jax':
        pytest.importorskip('jax')
    path = Path(__file__).parent / 'data' / 'slab_exchange.rpk'
    assert sha256(path.read_bytes()).hexdigest() == 'ce8f3ff08d081eb09689bc494b912e02c3ce0f41306e45b8216668bf646f821f'
    pack = read_rpk(path, allow_uncertified=True).walkers(0, 2)
    dt = pack.dt
    events = [RFEvent(4 * dt + i * period + duration / 2, 60.0, axis_deg=23 + 31 * i,
                      duration_s=duration, offset_hz=frequency) for i in range(count)]
    steps = int(round(events[-1].window[1] / dt)) + 15
    seq = ScannerSequence(G=np.zeros((1, steps + 1, 3)), dt=dt, rf=events)
    field, T1, T2 = 113.0, 0.09, 0.025
    off = 2 * np.pi * field / GAMMA
    names = ('extra', 'intra')
    tissue = Tissue(T1=dict.fromkeys(names, T1), T2=dict.fromkeys(names, T2))
    if route == 'walker':
        _, _, got = pack.walker_signals(seq, off_resonance_T=off, tissue=tissue)
    elif route == 'packed-voxel':
        phantom_path = tmp_path / 'pack.rph'
        write_rph(phantom_path, voxel_index=[[0, 0, 0]], substrate_id=[[0]], geometric_fraction=[[1.0]],
                  substrates=[dict(id='pack', kind='pack', m0=1.0, tissue=dict(T1=[T1] * len(names), T2=[T2] * len(names)))],
                  grid=dict(shape=(1, 1, 1), voxel_size_m=(1e-3,) * 3),
                  pose_quat=np.array([[[1.0, 0.0, 0.0, 0.0]]]), id='pack', license='CC0-1.0', citation='test',
                  embed_packs={0: pack})
        _, got = read_rph(phantom_path, allow_uncertified=True).replay_bloch(
            seq, off_resonance=off, off_resonance_tolerance=None, complex_signal=True)
    elif route == 'binding-pack':
        from copy import deepcopy
        from dmipy_replay.replay.replay import ReplayPack

        meta = deepcopy(pack.meta)
        meta['compression']['channels']['compartment']['columns'].append(dict(name='bound', kind='static'))
        bound_pack = ReplayPack(dict(pack.arrays, bound_static=np.ones(2, dtype=np.int8)), meta)
        got = bound_pack.replay_bloch(seq, tissue=tissue, T1_b=T1, T2_b=T2,
                                      delta_omega_b=2 * np.pi * field, complex_signal=True, per_walker=True)
    else:
        got = pack.replay_bloch(seq, backend=route, off_resonance_T=off, tissue=tissue,
                                complex_signal=True, per_walker=True)
    ref = _water_oracle(events, steps, [field], T1, T2, dt=dt)[:, 0]
    np.testing.assert_allclose(got, ref[0] + 1j * ref[1],
                               atol=_splitting_tolerance(events, [field], T1, T2, dt=dt), rtol=0)


def test_a_spin_echo_moved_as_the_message_says_refocuses_a_static_field(engine):
    """The excitation at half its length, the 180 and the readout moved by the same time: a spread of static offsets is
    back in phase at the readout, up to the dephasing inside the finite 90 itself (its effective centre lies 0.137 of
    its length before the middle). Moving the excitation alone leaves the spread clearly out of phase."""
    length, half_echo = 100, 300
    late = length // 2
    fields = np.linspace(-100.0, 100.0, 9)
    def spread(refocus, steps):
        state, _ = _replay(engine, [RFEvent(late * DT, 90.0, duration_s=length * DT), RFEvent(refocus * DT, 180.0)],
                           steps, fields=fields)
        m = np.asarray(state)[:, 0] + 1j * np.asarray(state)[:, 1]
        return abs(m.mean()) / np.abs(m).mean()
    moved, alone = spread(late + half_echo, late + 2 * half_echo), spread(half_echo, 2 * half_echo)
    assert 1 - moved < 0.01 and 1 - alone > 5 * (1 - moved), (moved, alone)


def _prepared_echo_spread(sequence, fields, *, hard):
    from dmipy_replay.replay.bloch import _build_crusher

    rf = [replace(e, duration_s=0.0) for e in sequence.rf] if hard else sequence.rf
    rate, _ = _build_crusher(sequence.crusher, sequence.dt, sequence.n_t)
    if sequence.stimulated_echo and sequence.crusher is None:
        # Select the stored pathway by winding it before storage and unwinding it after recall.
        # A different winding during storage cancels pathways left in the transverse plane.
        store, recall = sequence.rf[1:]
        rate[round(store.window[0] / sequence.dt) - 2] = 2 * np.pi
        rate[round((store.t_s + recall.t_s) / (2 * sequence.dt))] = 6 * np.pi
        rate[round(recall.window[1] / sequence.dt) + 2] = 2 * np.pi
    offsets = np.arange(17) / 17 if np.any(rate) else np.zeros(1)
    extra = (2 * np.pi * sequence.dt * fields[:, None, None] + offsets[None, :, None] * rate[None, None, :])
    extra = extra.reshape(-1, sequence.n_t)
    walk = np.zeros((*extra.shape, 3))
    echoes = replay_bloch(walk, sequence.dt, sequence.G, sequence.dt, rf, extra_phase_per_step=extra,
                          echo_steps=sequence.readout, echo_per_walker=True)
    return echoes[0].reshape(len(sequence.readout), len(fields), -1).mean(axis=-1)


@pytest.mark.parametrize("family", _PREP_FAMILIES)
def test_builder_finite_pulses_keep_coherence_at_the_prepared_readout(family):
    from dmipy_replay import SequenceTiming

    sequence = _prepared_echo(family, SequenceTiming(_EXCITE, _REFOCUS, 2e-3, t_prep=_PREP))
    fields = np.linspace(-100.0, 100.0, 9)
    hard = _prepared_echo_spread(sequence, fields, hard=True)
    finite = _prepared_echo_spread(sequence, fields, hard=False)
    assert np.min(np.abs(hard)) > 0.49
    if sequence.rf.n_refocusing or sequence.stimulated_echo:
        np.testing.assert_allclose(hard, np.broadcast_to(hard[:, 4:5], hard.shape), atol=1e-10, rtol=0)
    # Compare phase coherence independently of flip efficiency. The hard pulse sets the phase reference
    # at each offset, including free precession for the gradient echoes.
    phase = finite / hard
    coherence = np.abs(phase.mean(axis=1)) / np.abs(phase).mean(axis=1)
    # The effective time of a rectangular 90 is earlier by (2/pi - 1/2) times its length.
    # For equal store and recall rotations their conjugate transfer coefficients cancel in phase.
    # Bound each 180's additional displacement by its half-width and the midpoint raster by half a step.
    delay = (2 / np.pi - 0.5) * _EXCITE + sequence.rf.n_refocusing * _REFOCUS / 2 + sequence.dt / 2
    floor = np.mean(np.cos(2 * np.pi * fields * delay))
    print(f"{family}: hard=1 finite={coherence.tolist()} floor={floor:.9f}")
    assert np.all(coherence >= floor)
