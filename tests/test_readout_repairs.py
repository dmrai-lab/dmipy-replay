"""The readout repairs of the 0.4.0 review, each pinned at an exact value.

* Relaxation and phase end at the stated readout (``_duration`` is the echo time, and a tail the grid plays
  past the echo is truncated before any gate, gradient or field term reads it): a dead time after an in-walk
  echo no longer counts, a tail never demands a window the pack does not hold, and a multi-echo acquisition is
  refused by name (``multi_echo_read``) on a route that reads one value, while the vector-Bloch route reads
  each echo at its own time.
* An echo at the walk's end with a pulse at the same instant reads the state AFTER the pulse (the review's
  case gave the pre-kick 0; the post-kick state is -i), as an in-walk echo after a pulse does.
* An imported Pulseq file's clock begins at its first pulse, whatever its frequency offset: a zero-offset
  preparation before the excitation starts the walk instead of lying outside it.

The packs are sha256-checked; the values below were computed on this head and, where a sequence ends at its
echo, are bit-for-bit the base's (see ``test_a_sequence_ending_at_its_echo_is_bit_for_bit_unchanged``).
"""
import dataclasses
import hashlib
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.acquisition.rf import RFEvent

DATA = Path(__file__).parent / "data"
SHA256 = {
    "field.rpk": "929970ee7cddc9ffb7f8fbc03baefbc31671640f35dc75f20af025d54c8c054b",
    "windows.rpk": "402adfa5b655c6da2ec488874e734414074343ff02b9874e9e238402a591df6b",
    "sphere.rpk": "1cd01944856a595d8d06f0129db1cfd701261200286dd0467b562abb1fd50d72",
}


def pack_of(name):
    path = DATA / name
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == SHA256[name], f"{name}: sha256 {digest} != pinned {SHA256[name]}"
    return dr.read_rpk(path, allow_uncertified=True)


def field_tissue(pack, T2):
    return dr.Tissue(T2={p["name"]: T2 for p in pack.meta["substrate"]["pools"]})


# ── repair 1: nothing after the echo counts ───────────────────────────────────────────────────────────────────

def test_relaxation_stops_at_the_echo_and_not_at_the_grid_end():
    """A 5 ms echo on a 7 ms grid with T2 = 31 ms reads exp(-5/31) exactly: the 2 ms of dead time the grid
    plays past the echo no longer relaxes, and the scalar route agrees with the vector-Bloch route and with
    the same sequence truncated at its echo, bit for bit."""
    pack = pack_of("field.rpk")
    tissue = field_tissue(pack, 0.031)
    seq = dr.ScannerSequence(np.zeros((1, 36, 3)), 0.0002, rf=[RFEvent(0, 90)], readout=(25,))
    truncated = dataclasses.replace(seq, G=seq.G[:, :26])          # the grid ends at the echo
    scalar = pack.replay(seq, tissue=tissue).item()
    assert scalar == pack.replay(truncated, tissue=tissue).item()   # bit for bit
    assert abs(scalar - 0.8510449576692257) <= 1e-15                # the pinned value
    assert abs(scalar - float(np.exp(-0.005 / 0.031))) <= 1e-15     # the closed form
    vector = pack.replay_bloch(seq, tissue=tissue).item()
    assert abs(vector - scalar) <= 1e-15


def test_a_tail_after_the_echo_never_demands_an_unloaded_window():
    """On a pack holding only the first of its two windows, an echo at the window's end with a zero tail
    past it is served and reads exactly what the same sequence truncated at its echo reads; at the base the
    tail's grid span demanded the second window and the read was refused."""
    pack = pack_of("windows.rpk")
    pack.meta = dict(pack.meta, windows_present=1)                  # what load(windows=range(1)) fetches
    k = round(pack.T_window / pack.dt)
    assert k * pack.dt == pytest.approx(pack.T_window)
    tail = dr.ScannerSequence(np.zeros((1, k + 5, 3)), pack.dt, rf=[RFEvent(0, 90)], readout=(k,))
    exact = dr.ScannerSequence(np.zeros((1, k + 1, 3)), pack.dt, rf=tail.rf)   # readout at the last sample
    for route in ("replay", "replay_bloch"):
        a = np.asarray(getattr(pack, route)(exact)).ravel()
        b = np.asarray(getattr(pack, route)(tail)).ravel()
        assert np.array_equal(a, b)
        assert np.allclose(a, 1.0, rtol=0, atol=1e-12)
    _, _, E_exact = pack.walker_signals(exact)
    _, _, E_tail = pack.walker_signals(tail)
    assert np.array_equal(np.asarray(E_exact), np.asarray(E_tail))


def test_no_gradient_phase_accrues_past_the_echo():
    """Gradient lobes the grid plays after the readout contribute nothing: the read is bit-for-bit the read
    of the same sequence with the tail zeroed."""
    pack = pack_of("field.rpk")
    G = np.zeros((1, 36, 3), np.float32)
    G[0, 5:10, 0], G[0, 10:15, 0] = 0.01, -0.01
    G[0, 25:30, 0], G[0, 30:35, 0] = 0.02, -0.02                  # lobes past the echo at sample 20
    with_tail = dr.ScannerSequence(G, pack.dt, rf=[RFEvent(0, 90)], readout=(20,))
    G_zeroed = G.copy()
    G_zeroed[0, 25:35, 0] = 0.0
    without_tail = dr.ScannerSequence(G_zeroed, pack.dt, rf=[RFEvent(0, 90)], readout=(20,))
    a = pack.replay(with_tail, complex_signal=True, tol=0.25).item()
    b = pack.replay(without_tail, complex_signal=True, tol=0.25).item()
    assert a == b
    assert abs(a - (0.9999996194379138 + 2.277576868675626e-05j)) <= 1e-15


def test_a_multi_echo_acquisition_is_refused_by_name_where_a_route_reads_one_value():
    """A route that forms one value per measurement refuses a multi-echo acquisition by name
    (``multi_echo_read``); the vector-Bloch route reads each echo at its own time -- under a finite T2 the
    two echoes differ by exactly the decay between them."""
    pack = pack_of("field.rpk")
    seq = dr.mgre((2e-3, 4e-3), n_t=41, gradient_directions=[[1.0, 0.0, 0.0]], bvalues=[1e5],
                  delta=5e-4, Delta=1e-3)
    for route in ("replay", "walker_signals", "walker_phases", "plan"):
        with pytest.raises(ValueError, match="^multi_echo_read: "):
            getattr(pack, route)(seq)
    tissue = field_tissue(pack, 0.031)
    out = np.asarray(pack.replay_bloch(seq, tissue=tissue, complex_signal=True)).ravel()
    assert out.shape == (2,)
    assert out[0] != out[1]                                       # each echo at its own time
    assert abs(abs(out[0]) - 0.9374758193751211) <= 1e-12         # pinned: exp(-2/31) up to the encoding
    assert abs(abs(out[1]) - 0.8789032609382126) <= 1e-12         # pinned: exp(-4/31) up to the encoding


# ── repair 2: an echo at the walk's end with a pulse at the same instant ──────────────────────────────────────

def test_an_echo_at_the_walks_end_with_a_pulse_at_the_same_instant_reads_the_post_pulse_state():
    """A hard 90° pulse and the echo both at the walk's end: the read is the state AFTER the pulse, -i, as
    an in-walk echo after a pulse reads; the review's case gave the pre-kick 0. Mid-walk, an echo at a
    pulse's instant still reads the pre-kick state, unchanged."""
    pack = pack_of("field.rpk")
    k = pack.n_t - 1
    at_end = dr.ScannerSequence(np.zeros((1, k + 3, 3)), pack.dt, rf=[RFEvent(k * pack.dt, 90)], readout=(k,))
    got = pack.replay_bloch(at_end, complex_signal=True).item()
    assert abs(got - (-1j)) <= 1e-12
    m = k // 2
    mid = dr.ScannerSequence(np.zeros((1, k + 1, 3)), pack.dt, rf=[RFEvent(m * pack.dt, 90)], readout=(m,))
    assert abs(pack.replay_bloch(mid, complex_signal=True).item() - 0j) <= 1e-12


# ── repair 3: an imported file's clock begins at its first pulse ──────────────────────────────────────────────

def _pulseq_text(preparation, frequency=0.0):
    """A file whose first block plays an inversion (use 'i', zero offset) before the excitation, then a
    refocusing pulse and an ADC; without ``preparation`` the first block is empty and the excitation starts
    the file's events."""
    prep = "1 80 2 0 0 0 0 0" if preparation else "1 80 0 0 0 0 0 0"
    return f"""[VERSION]
major 1
minor 5
revision 0
[DEFINITIONS]
BlockDurationRaster 0.00002
GradientRasterTime 0.00002
RadiofrequencyRasterTime 0.00002
[BLOCKS]
{prep}
2 90 1 0 0 0 0 0
3 180 0 0 0 0 0 0
4 20 0 0 0 0 1 0
[RF]
1 312.5 1 2 3 400 240 0 0 {frequency} 0 e
2 625 1 2 3 400 0 0 0 0 0 i
[TRAP]
1 630000 20 780 20 240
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


def test_the_imported_clock_begins_at_the_first_pulse_whatever_its_offset(tmp_path):
    """A zero-offset inversion played before the excitation starts the clock: its window opens at 0 (at the
    base it lay before the clock's start, outside the walk), the echo index moves to the longer grid, and
    the file replays. Without the preparation the clock is unchanged (echo index 268), and a nonzero offset
    on the preparation changes nothing."""
    from dmipy_replay.replay.bloch import replay_bloch
    from dmipy_replay.sequences.pulseq import from_pulseq

    def build(text):
        path = tmp_path / "case.seq"
        path.write_text(text)
        return from_pulseq(path)

    plain = build(_pulseq_text(preparation=False))
    assert plain.echo_idx == 268                                   # unchanged from the base
    prep = build(_pulseq_text(preparation=True))
    assert prep.rf[0].window[0] == 0.0                             # the inversion starts the clock
    assert prep.echo_idx == 360
    walk = np.zeros((1, prep.echo_idx + 1, 3))
    out = np.asarray(replay_bloch(walk, prep.dt, prep.G[:, :prep.echo_idx + 1], prep.dt, prep.rf))
    assert np.all(np.isfinite(out))
    offset = build(_pulseq_text(preparation=True, frequency=477.0))
    assert offset.rf[0].window[0] == 0.0
    assert offset.echo_idx == 360


# ── repair 1, bit for bit: a sequence that ends at its echo is unchanged ──────────────────────────────────────

def test_a_sequence_ending_at_its_echo_is_bit_for_bit_unchanged():
    """Every value below was computed on the base (base/reader-040b) and is reproduced exactly on this head:
    a sequence whose grid ends at its readout is read bit for bit as before, on the scalar route, the
    vector-Bloch route and the per-walker route. (The full battery -- these six sequences through replay,
    replay_bloch and walker_signals, 24 readouts -- was diffed between the two trees and is identical.)"""
    pack = pack_of("field.rpk")
    tissue = field_tissue(pack, 0.031)
    sphere = pack_of("sphere.rpk")
    rf_echo = dr.ScannerSequence(np.zeros((1, 251, 3)), 0.00002,
                                 rf=[RFEvent(0.0, 90), RFEvent(0.0025, 180)], readout=(250,))
    cases = [
        (pack, dr.gre(0.005, n_t=251), dict(tissue=tissue),
         0.8510449576692257 + 0j, -0.851044957669225j),
        (pack, dr.gre(0.004, n_t=401, gradient_directions=[[1.0, 0.0, 0.0]], bvalues=[1e6],
                      delta=1e-3, Delta=2e-3), dict(tissue=tissue),
         0.878831300920042 + 0j, 0.002558466775862823 - 0.8785166151123568j),
        (pack, dr.gre(0.006, n_t=301), dict(tissue=tissue),
         0.8240299628128848 + 0j, -0.8240299628128834j),
        (pack, rf_echo, dict(tissue=tissue),
         0.8510449576692257 + 0j, 0.851044957669225j),
        (sphere, dr.gre(0.006, n_t=301), {},
         1 + 0j, -0.9999999999999993j),
        (sphere, dr.gre(0.006, n_t=601, gradient_directions=[[0.0, 0.0, 1.0]], bvalues=[1e6],
                        delta=2e-3, Delta=3e-3), {},
         0.9999879381476543 + 0j, -3.713933903880988e-05 - 0.9991256204670672j),
    ]
    for p, seq, kw, want_scalar, want_vector in cases:
        assert tuple(seq.readout) == (seq.n_t - 1,)          # the grid ends at its echo
        assert complex(np.asarray(p.replay(seq, tol=0.25, **kw)).ravel()[0]) == want_scalar
        kwb = dict(kw, complex_signal=True)
        # the places are one matrix product, whose last bit is the linear-algebra library's
        assert abs(complex(np.asarray(p.replay_bloch(seq, **kwb)).ravel()[0]) - want_vector) < 1e-15
    # the per-walker route, first walker, on the two weighted cases (base literals)
    w, ew, E = pack.walker_signals(cases[1][1], tissue=tissue, tol=0.25)
    assert complex(np.asarray(E).ravel()[0]) == 0.9999529774466704 - 0.009697571631011988j
    assert float(np.asarray(ew).ravel()[0]) == 0.8789456120040122
    w, ew, E = sphere.walker_signals(cases[5][1], tol=0.25)
    assert complex(np.asarray(E).ravel()[0]) == 0.9999732718379306 - 0.007311334334041008j
    assert float(np.asarray(ew).ravel()[0]) == 1.0


def _twice_refocused(readout, *, g=0.018):
    dt = 0.00025
    G = np.zeros((1, 281, 3))
    for start_ms in (4, 20, 36, 52):
        start = 4 * start_ms
        G[0, start:start + 32, 0] = g
    rf = [RFEvent(0, 90, "excite"), RFEvent(0.016, 180, "refocus"), RFEvent(0.048, 180, "refocus")]
    return dr.ScannerSequence(G, dt, rf=rf, readout=readout)


def test_virtual_phase_references_leave_only_real_echoes():
    rf = [RFEvent(0, 90, "excite"), *(RFEvent(t, 180, "refocus") for t in (0.0015, 0.002, 0.0025))]
    G = np.zeros((1, 51, 3))
    seq = dr.ScannerSequence(G, 0.0001, rf=rf, readout=(40,))
    assert seq.echoes == pytest.approx((0.004,))
    assert seq.rf.n_refocusing == 3
    assert seq.rf.gate_integral(0.004) == pytest.approx(0.0, abs=1e-16)
    for prevented in (10, 30):
        with pytest.raises(ValueError, match="readout.*schedule's echoes"):
            dataclasses.replace(seq, readout=(prevented,))
    # The next pulse lands on the previous candidate; this is one echo at the next pulse.
    boundary = dr.ScannerSequence(G, 0.0001, rf=rf[:2] + [RFEvent(0.003, 180, "refocus")], readout=(30,))
    assert boundary.echoes == pytest.approx((0.003,))


def test_stated_echo_subsets_preserve_encoding_and_timing():
    from dmipy_analytic.constants import GAMMA

    all_echoes = _twice_refocused(None)
    first, last = _twice_refocused((128,)), _twice_refocused((256,))
    assert all_echoes.echoes == first.echoes == last.echoes == pytest.approx((0.032, 0.064))
    assert all_echoes.readout == (128, 256)
    assert (first.echo_idx, last.echo_idx) == (128, 256)
    assert first.TM is last.TM is None
    assert first.rf.mixing_time == last.rf.mixing_time == (None, False)
    with pytest.raises(ValueError, match="readout.*schedule's echoes"):
        _twice_refocused((128, 200))
    train = dr.cpmg(4, 0.004)
    subset = dataclasses.replace(train, readout=train.readout[1::2])
    assert subset.readout == train.readout[1::2]
    assert subset.with_split_readout().readout == train.with_split_readout().readout
    ste = dr.pgste([[1, 0, 0]], 0.004, 0.02, gradient_strengths=0.0)
    assert ste.TM == pytest.approx(ste.rf.mixing_time[0])
    assert ste.rf.mixing_time[1]

    delta, separation, g = 0.008, 0.016, 0.018
    # b() uses trapezoidal integration of the moments. For each of the two lobes in a pair,
    # this rule adds (gamma G)^2 * delta * dt^2 / 6 to the continuous integral.
    one_pair = (GAMMA * g * delta)**2 * (separation - delta / 3)
    correction = (GAMMA * g)**2 * delta * first.dt**2 / 3
    assert first.b()[0] == pytest.approx(one_pair + correction)
    assert last.b()[0] == pytest.approx(2 * (one_pair + correction))
    np.testing.assert_allclose(np.trace(last.btensor(), axis1=1, axis2=2), last.b())


def test_twice_refocused_bloch_matches_free_diffusion_and_refocuses_static_field():
    from dmipy_analytic.constants import GAMMA
    from dmipy_replay.replay.bloch import replay_bloch

    seq = _twice_refocused((256,))
    D, dt, delta, separation = 2e-9, seq.dt, 0.008, 0.016
    g = float(seq.G[0, 16, 0])
    exact_b = 2 * (GAMMA * g * delta)**2 * (separation - delta / 3)
    signed = seq.G[0, :seq.echo_idx, 0].astype(np.float64)
    signed[64:192] *= -1                     # the two 180s reverse then restore the phase slope

    # For Gaussian free diffusion only the projection of the vector of independent Brownian increments
    # onto these phase weights is needed. Integrate that standard normal with Gauss-Hermite nodes.
    phase_weights = GAMMA * dt * (np.cumsum(signed[::-1])[::-1] - signed / 2)
    nodes, weights = np.polynomial.hermite.hermgauss(16)
    increments = np.sqrt(4 * D * dt) * nodes[:, None] * phase_weights / np.linalg.norm(phase_weights)
    paths = np.zeros((nodes.size, seq.n_t, 3))
    paths[:, 1:seq.echo_idx + 1, 0] = np.cumsum(increments, axis=1)
    paths[:, seq.echo_idx + 1:, 0] = paths[:, seq.echo_idx:seq.echo_idx + 1, 0]
    kw = dict(echo_steps=seq.readout, weights=weights / np.sqrt(np.pi))
    got = replay_bloch(paths, dt, seq.G, dt, seq.rf, **kw).item()
    # The block-end interpolant omits the within-block Brownian bridge variance.
    omitted_b = dt**3 * np.sum((GAMMA * signed)**2) / 12
    assert abs(got) == pytest.approx(np.exp(-D * (exact_b - omitted_b)), abs=1e-12)
    assert abs(got) == pytest.approx(np.exp(-D * exact_b), abs=1e-5)
    field = GAMMA * dt * np.linspace(-1e-6, 1e-6, nodes.size)[:, None] * np.ones((1, seq.n_t))
    shifted = replay_bloch(paths, dt, seq.G, dt, seq.rf, extra_phase_per_step=field, **kw).item()
    assert shifted == pytest.approx(got, abs=1e-12)


def test_one_stated_echo_limits_field_depth_and_every_read():
    pack = pack_of("field.rpk")
    pack = pack.at_diffusivity(pack.diffusivity * pack.T_window / 0.070)
    # Store a per-walker static field using the same pack's cosine channel. Its DC mode is the
    # field times sqrt(T); the higher modes vanish and the offsets differ across walkers.
    compression = pack.meta["compression"]
    channels = compression["channels"]
    stored = channels["susc_field_basis"]
    basis = {k: v for k, v in stored.items() if k != "container"}
    basis["dtype"] = "float64"
    modes = np.zeros((pack.n_walkers, basis["n_ch"], basis["K"]))
    modes[:, basis["channels"].index("iso_local"), 0] = np.linspace(-1, 1, pack.n_walkers) * np.sqrt(basis["T"])
    arrays = {k: v for k, v in pack.arrays.items() if not k.startswith("susc_path_")}
    arrays["susc_path_dct"] = modes
    meta = {**pack.meta, "compression": {**compression, "channels": {**channels, "susc_field_basis": basis}}}
    pack = dr.ReplayPack(arrays, meta)
    no_field = field_tissue(pack, 0.089)
    tissue = dataclasses.replace(no_field, chi_iso=-1e-8)
    first, last = _twice_refocused((128,)), _twice_refocused((256,))
    assert pack.has_field
    for seq in (first, last):
        opts = dict(tissue=tissue, scanner=3.0)
        scalar = pack.replay(seq, tol=None, estimator="naive", **opts).item()
        reference = pack.replay(seq, tol=None, estimator="naive", tissue=no_field).item()
        assert scalar == pytest.approx(reference, abs=2e-12)
        vector = pack.replay_bloch(seq, **opts).item()
        assert vector == pytest.approx(pack.replay_bloch(seq, tissue=no_field).item(), abs=2e-12)
        # Scalar replay projects the continuous bridge. Bloch reads its block-end interpolant (2 ms).
        assert vector == pytest.approx(scalar, abs=5e-5)
        assert pack.replay_bloch(seq, off_resonance_T=2e-6, **opts).item() == pytest.approx(vector, abs=2e-12)
        assert pack.replay_bloch(seq, per_walker=True, **opts).shape == (pack.n_walkers, 1)
        plan = pack.plan(seq, tol=None, **opts)
        assert plan.modes > 0
        w, ew, signal = pack.walker_signals(seq, tol=None, **opts)
        assert abs(np.dot(ew, signal[:, 0]) / w.sum()) == pytest.approx(scalar, abs=2e-12)

    env = pack.meta["replay_envelope"]
    pack.meta = {**pack.meta, "replay_envelope": {
        **env, "acquisition": {**env["acquisition"], "max_refocusing_pulses": 1},
    }}
    train = _twice_refocused(None)
    for route in (pack.replay, pack.plan, pack.walker_phases, pack.walker_signals):
        route(first, tissue=tissue, scanner=3.0)
        with pytest.raises(ValueError, match="plays 2 refocusing pulses.*beyond the 1"):
            route(last, tissue=tissue, scanner=3.0)
        with pytest.raises(ValueError, match="multi_echo_read"):
            route(train, tissue=tissue, scanner=3.0)


def test_relaxation_reads_the_first_stated_spin_echo():
    pack = pack_of("field.rpk")
    pack = pack.at_diffusivity(pack.diffusivity * pack.T_window / 0.040)
    first = _twice_refocused((128,), g=0.0)
    tissue = field_tissue(pack, 0.089)
    expected = np.exp(-0.032 / 0.089)
    assert pack.replay(first, tissue=tissue).item() == pytest.approx(expected, abs=1e-12)
    assert pack.replay_bloch(first, tissue=tissue).item() == pytest.approx(expected, abs=1e-12)
