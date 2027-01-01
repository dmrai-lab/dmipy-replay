"""Many waveforms of one call that are multiples of a few: an orbit average multiplies the walkers with the few.

The average needs one number of a walker, its radius, and the radius of a multiple of a waveform is that multiple of it. And what a call
holds beside its phases and its answer is a block counted in values, however many its waveforms are."""
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay import orbit
from dmipy_replay.replay import replay as reader

DATA = Path(__file__).parent / "data"
ROUNDING = 2.0 ** -24
STRENGTHS = np.array([0.013, 0.11, 0.29, 0.53, 0.71, 0.97])
KINDS = [(60, 300), (77, 341), (94, 382)]


def pulse(length, apart, n=1000):
    g, half = np.zeros(n), np.sin(np.pi * np.arange(length) / (length - 1))
    g[7:7 + length], g[7 + apart:7 + apart + length] = half, -half
    return g


def strengths_of_pulse_pairs(top, turn=0.0, along=0.0, zero=False):
    """Three pulse pairs, each at six strengths and each strength turned in the plane by ``turn`` more than the one before."""
    rows = [[a * np.cos(i * turn) * pulse(*kind), a * np.sin(i * turn) * pulse(*kind), along * a * pulse(*kind)]
            for kind in KINDS for i, a in enumerate(top * STRENGTHS)]
    if zero:
        rows += [[np.zeros(1000)] * 3] * 2
    return dr.ScannerSequence(G=np.moveaxis(np.array(rows), 1, 2), dt=2e-5)


def turning(strengths, seed=0, sense=1):
    """One waveform whose direction turns in the plane as it plays, at several strengths, each turned as a whole as well."""
    time = np.arange(601) / 600
    wave = np.sin(np.pi * time) * np.exp(sense * 7j * time)
    wave = np.concatenate([wave, -wave, [0]])
    turned = [a * np.exp(1.1j * i) * wave for i, a in enumerate(strengths)]
    return dr.ScannerSequence(G=np.array([np.stack([z.real, z.imag, 0 * z.real], axis=1) for z in turned]), dt=2e-5)


@pytest.fixture
def values(monkeypatch):
    """How many values of J0 and of sin(x)/x were asked, and the columns the walkers were multiplied with."""
    asked, columns = [], []
    for name in ("j0", "_sinc"):
        whole = getattr(orbit, name)
        monkeypatch.setattr(orbit, name, lambda x, whole=whole: (asked.append(np.size(x)), whole(x))[1])
    products = reader._molecules_times
    monkeypatch.setattr(reader, "_molecules_times",
                        lambda seg, weights, **read: (columns.append(weights.shape[1]), products(seg, weights, **read))[1])
    return asked, columns


def walker_by_walker(monkeypatch, pack, sequence, **options):
    with monkeypatch.context() as patch:
        patch.setattr(reader, "_multiples_of_few", lambda profiles: None)
        return pack.replay(sequence, **options)


@pytest.mark.parametrize("name, estimator, top", [("cylinder.rpk", "axial-orbit", 0.02), ("cylinder.rpk", "axial-orbit", 1.0),
                                                  ("cylinder.rpk", "axial-orbit", 9.0), ("sphere.rpk", "full-orbit", 0.02),
                                                  ("sphere.rpk", "full-orbit", 1.0)])
def test_strengths_cost_the_walkers_the_few(name, estimator, top, values, monkeypatch):
    pack = dr.read_rpk(DATA / name, allow_uncertified=True)
    sequence = strengths_of_pulse_pairs(top, turn=0.4)
    _, columns = values
    few = pack.replay(sequence, estimator=estimator, complex_signal=True, tol=None)
    assert sum(columns) == (6 if estimator == "axial-orbit" else 9)                    # three waveforms, two or three components
    columns.clear()
    many = walker_by_walker(monkeypatch, pack, sequence, estimator=estimator, complex_signal=True, tol=None)
    assert columns == [3 * sequence.n_meas]
    assert few.estimator == many.estimator == estimator and few.dtype == many.dtype == np.complex128
    assert np.ptp(many.real) > 1e-5
    np.testing.assert_allclose(few, many, rtol=0, atol=3e-8 * top)                    # the rounding of the waveforms' samples
    np.testing.assert_allclose(few.se, many.se, rtol=1e-6, atol=0)


def test_the_plain_read_of_strengths_costs_the_walkers_the_few(values, monkeypatch):
    """What a walker turns by is the multiple, sign and all."""
    monkeypatch.setattr(reader, "_few_columns", lambda *a, **k: None)                 # its own road, tests/test_sums_of_a_few.py
    pack = dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)
    G = np.asarray(strengths_of_pulse_pairs(4.0, along=0.3, zero=True).G) * np.where(np.arange(20) % 4 == 1, -1, 1)[:, None, None]
    sequence = dr.ScannerSequence(G=G[np.random.default_rng(2).permutation(20)], dt=2e-5)                     # the groups mixed
    options = dict(estimator="naive", complex_signal=True, tol=None)
    few = pack.replay(sequence, **options)
    assert values[1] == [4]                                           # three pulse pairs, and the rows without a gradient
    many = walker_by_walker(monkeypatch, pack, sequence, **options)
    assert values[1] == [4, 20] and np.abs(many).min() < 0.5 and np.abs(many.imag).max() > 1e-3
    np.testing.assert_allclose(few, many, rtol=0, atol=2e-7)
    np.testing.assert_allclose(few.se, many.se, rtol=1e-6, atol=1e-15)


@pytest.mark.parametrize("waveforms", [1, 2, 20, 2632])
@pytest.mark.parametrize("attenuation", [None, "one", "walkers"])
def test_the_plain_read_forms_a_few_waveforms_at_a_time_with_the_same_bits(waveforms, attenuation, monkeypatch):
    rng, n = np.random.default_rng(3), 1_200_000 // waveforms
    phase, voxel = rng.normal(size=(n, waveforms)) * 3, rng.uniform(0.5, 1, waveforms)
    A = None if attenuation is None else rng.uniform(0.96, 1, (1 if attenuation == "one" else n, waveforms))
    monkeypatch.setattr(reader, "_dither_attenuation", lambda P, waveform, **k: A)
    P = dict(voxel=voxel)
    whole = reader._dither_corrected_signal(phase, P, None)
    blocks = list(reader._signal_columns(phase, P, None))
    np.testing.assert_array_equal(np.concatenate(blocks, axis=1), whole)
    assert all(b.shape[1] > 1 for b in blocks) or waveforms == 1
    assert max(b.size for b in blocks) <= max(1.5 * orbit.AXIAL_BLOCK, 3 * n)
    ew = rng.uniform(0, 1, n)[:, None]
    np.testing.assert_array_equal(np.concatenate([(ew * b).sum(0) for b in blocks]), (ew * whole).sum(0))


def test_the_default_read_takes_the_same_road(values):
    pack = dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)
    read = pack.replay(strengths_of_pulse_pairs(1.0), tol=None)
    assert read.estimator == "axial-orbit" and sum(values[1]) == 6 and read.dtype == np.float64


@pytest.mark.parametrize("name, rho2", [("cylinder.rpk", 2e-5), ("sphere.rpk", 0.0)])
def test_walkers_of_unequal_weight_and_rows_without_a_gradient(name, rho2, monkeypatch):
    """Contact with the wall weighs every walker of the cylinder differently; two rows have no gradient."""
    pack = dr.read_rpk(DATA / name, allow_uncertified=True)
    sequence = strengths_of_pulse_pairs(1.0, zero=True)
    tissue = dr.Tissue(T2={"extra": 0.08, "intra": 0.05}, rho2=rho2)
    few = pack.replay(sequence, tissue=tissue, complex_signal=True, tol=None)
    many = walker_by_walker(monkeypatch, pack, sequence, tissue=tissue, complex_signal=True, tol=None)
    plain = pack.replay(sequence, complex_signal=True, tol=None)
    assert np.all(np.abs(many) < 0.8 * np.abs(plain)) and (many.se[-1] > 1e-5) == (rho2 > 0)
    np.testing.assert_allclose(few, many, rtol=0, atol=1e-7)
    np.testing.assert_allclose(few.se, many.se, rtol=1e-6, atol=1e-15)
    np.testing.assert_allclose(few[-2:], many[-2:], rtol=1e-12, atol=0)


def test_a_waveform_turned_about_the_axis_is_a_multiple_and_its_mirror_image_is_not():
    strengths = [0.4, 0.9, 0.2, 0.7] * 4
    one, mirrored = (np.asarray(turning(strengths, sense=s).G, np.float64) for s in (1, -1))
    plane = np.concatenate([one, mirrored]) @ [1, 1j, 0]
    groups = reader._multiples_of_few(plane)
    assert sorted(sorted(rows.tolist()) for _, rows, _ in groups) == [list(range(16)), list(range(16, 32))]
    for row, rows, factors in groups:
        assert row % 4 == 1
        np.testing.assert_allclose(np.abs(factors), np.array(strengths * 2)[rows] / 0.9, rtol=1e-7)
        np.testing.assert_allclose(plane[rows], factors[:, None] * plane[row], rtol=0, atol=3e-7)


def test_a_turning_waveform_is_read_as_walker_by_walker(values, monkeypatch):
    pack = dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)
    sequence = turning(np.linspace(0.05, 0.9, 16))
    few = pack.replay(sequence, estimator="axial-orbit", complex_signal=True, tol=None)
    assert values[1] == [2]
    many = walker_by_walker(monkeypatch, pack, sequence, estimator="axial-orbit", complex_signal=True, tol=None)
    assert many.real.min() < 0.9
    np.testing.assert_allclose(few, many, rtol=0, atol=1e-7)
    np.testing.assert_allclose(few.se, many.se, rtol=1e-6, atol=0)


def test_multiples_are_held_to_the_rounding_of_their_samples():
    wave = np.sin(np.arange(700) * 0.0137) * np.cos(np.arange(700) * 0.231)
    strengths = np.geomspace(1e-4, 1.0, 16)
    stored = (strengths[:, None] * wave).astype(np.float32)
    strengths[::3] *= -1
    stored[::3] *= -1
    (row, rows, factors), = reader._multiples_of_few(stored)
    assert row == 15 and rows.size == 16
    np.testing.assert_allclose(factors, strengths[rows] / strengths[15], rtol=1e-7)
    other = stored.astype(np.float64)
    other[3] += 1e-6 * np.abs(other[3]).max() * np.sin(np.arange(700) * 0.05)          # ten times the rounding, in the weakest but three
    groups = reader._multiples_of_few(other)
    assert sorted(rows.size for _, rows, _ in groups) == [1, 15]
    assert reader._multiples_of_few(stored[:15]) is None                              # few waveforms
    assert reader._multiples_of_few(np.random.default_rng(0).normal(size=(40, 90))) is None
    other[5, 5] = np.nan
    assert reader._multiples_of_few(other) is None


def test_waveforms_alike_in_the_mark_are_told_apart():
    """The first look compares one number of each waveform. Two that share it and are no multiples of one another stay two groups."""
    n = 80
    probe = np.random.default_rng(0).standard_normal(n)
    a, b = np.random.default_rng(5).normal(size=(2, n))
    a, b = (x - probe * (probe @ x) / (probe @ probe) for x in (a, b))
    groups = reader._multiples_of_few(np.concatenate([np.outer(np.arange(1.0, 10.0), a), np.outer(-np.arange(1.0, 10.0), b)]))
    assert sorted(sorted(rows.tolist()) for _, rows, _ in groups) == [list(range(9)), list(range(9, 18))]


@pytest.mark.parametrize("case", ["along the axis", "few multiples"])
def test_other_waveforms_are_read_as_before_to_the_last_bit(case, values, monkeypatch):
    pack = dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)
    sequence = strengths_of_pulse_pairs(1.0, along=0.3) if case == "along the axis" else dr.ScannerSequence(
        G=np.array([np.stack([0.3 * pulse(60 + k, 300 + 7 * k), 0 * pulse(60, 300), 0 * pulse(60, 300)], axis=1) for k in range(18)]), dt=2e-5)
    options = dict(estimator="axial-orbit", complex_signal=True, tol=None)
    own = pack.replay(sequence, **options)
    assert sum(values[0]) == sequence.n_meas * pack.n_walkers
    before = walker_by_walker(monkeypatch, pack, sequence, **options)
    np.testing.assert_array_equal(own, before)
    np.testing.assert_array_equal(own.se, before.se)


def test_free_motion_along_the_fibre_is_a_factor_of_the_row(values, monkeypatch):
    path, = (DATA / "free_axial").glob("*.rpk")
    pack = dr.read_rpk(path, allow_uncertified=True)
    profile = np.r_[np.zeros(1), np.sin(np.pi * np.arange(60) / 59), np.zeros(20), -np.sin(np.pi * np.arange(60) / 59), np.zeros(1)]
    tilt = np.radians(np.linspace(5, 85, 18))
    sequence = dr.ScannerSequence(G=0.1 * profile[None, :, None] * np.stack([np.cos(tilt), 0 * tilt, np.sin(tilt)], axis=1)[:, None], dt=5e-4)
    options = dict(estimator="axial-orbit", axial_diffusion="free", complex_signal=True, tol=None)
    few = pack.replay(sequence, **options)
    assert values[1] == [2] and "free" in few.plan.estimator_note
    many = walker_by_walker(monkeypatch, pack, sequence, **options)
    assert many.real.min() < 0.5 * many.real.max()
    np.testing.assert_allclose(few, many, rtol=0, atol=1e-7)
    np.testing.assert_allclose(few.se, many.se, rtol=1e-6, atol=0)
    with monkeypatch.context() as patch:                                              # two diffusivities: no one factor
        patch.setattr(orbit, "_free_axial_walker_diffusivities", lambda meta, P: np.where(np.arange(P["n_w"]) % 2, 2e-9, 1e-9))
        own = pack.replay(sequence, **options)
        np.testing.assert_array_equal(own, walker_by_walker(monkeypatch, pack, sequence, **options))


@pytest.fixture(scope="module")
def sheathed():
    """A lumen in a sheath beside water outside, all three seeded: its walkers' signal is asked of one pool, and its lumen's field is uniform."""
    return dr.read_rpk(DATA / "isolated_lumen.rpk", allow_uncertified=True)


def short_pairs(n=14, direction=(1, 0, 0)):
    wave = np.r_[0, np.ones(4), 0, 0, -np.ones(4), np.zeros(n - 11)]
    return dr.ScannerSequence(G=0.3 * np.linspace(0.1, 1, 16)[:, None, None] * np.outer(wave, direction), dt=0.00025 / (n - 1))


def test_one_pool_of_several_is_held_to_its_own_water(sheathed, values, monkeypatch):
    few = sheathed.replay(short_pairs(), compartment=1, tol=None, complex_signal=True)
    assert values[1] == [2] and few.estimator == "axial-orbit"
    many = walker_by_walker(monkeypatch, sheathed, short_pairs(), compartment=1, tol=None, complex_signal=True)
    assert 0 < 1 - many.real[-1] < 1e-3
    np.testing.assert_allclose(few, many, rtol=0, atol=1e-13)
    np.testing.assert_allclose(few.se, many.se, rtol=1e-6, atol=1e-15)


def test_a_susceptibility_phase_keeps_the_read_with_the_walkers(sheathed, values, monkeypatch):
    options = dict(compartment=1, tol=None, complex_signal=True, estimator="axial-orbit", tissue=dr.Tissue(chi_iso=-1e-7, chi_aniso=-1e-7),
                   scanner=7.0, orientation=(1, 0, 0))                                 # the fibre across the field, the gradient across the fibre
    sequence = short_pairs(direction=(0, 1, 0))
    own = sheathed.replay(sequence, **options)
    assert sum(values[0]) == 16 * sheathed.n_walkers and np.abs(own.imag).min() > 1e-7
    np.testing.assert_array_equal(own, walker_by_walker(monkeypatch, sheathed, sequence, **options))


def test_the_voxel_and_the_pathway_scale_signal_and_error_and_signed_weights_are_left_to_the_walkers():
    """Every read that comes this far has a voxel factor and a pathway of one today; what is stated is used all the same."""
    pack = dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)
    sequence = strengths_of_pulse_pairs(1.0)
    P = pack._prepare(sequence, tissue=None, scanner=None, orientation=None, compartment=None, read=dict(tol=None, K=None, modes=None))
    axis = np.array([0.0, 0.0, 1.0])
    plain = pack._estimate_by_multiples(P, sequence, None, axis=axis)
    voxel = np.linspace(-0.5, 1, sequence.n_meas)
    scaled = pack._estimate_by_multiples(dict(P, voxel=voxel, pathway=0.5), sequence, None, axis=axis)
    np.testing.assert_allclose(scaled.value, 0.5 * voxel * plain.value, rtol=1e-13)
    np.testing.assert_allclose(scaled.se, 0.5 * np.abs(voxel) * plain.se, rtol=1e-9)
    signed = np.where(np.arange(pack.n_walkers) % 5, 1.0, -0.1)
    for change in (dict(w=signed), dict(norm=0.0)):
        assert pack._estimate_by_multiples(dict(P, **change), sequence, None, axis=axis) is None


@pytest.mark.parametrize("waveforms", [1, 20, 2632])
def test_a_block_is_counted_in_values_however_many_the_waveforms(waveforms, monkeypatch):
    """A block counted in walkers held 21 million values for 2,632 waveforms: every temporary was fresh memory of the system's."""
    sizes, whole = [], orbit.j0
    monkeypatch.setattr(orbit, "j0", lambda x: (sizes.append(x.size), whole(x))[1])
    rng = np.random.default_rng(1)
    n = 600_000 // waveforms
    cosine, sine = rng.normal(size=(2, n, waveforms))
    still = np.zeros((n, waveforms))
    for phase in (still, still + 0.1):
        sizes.clear()
        averaged = orbit._axial_average_blocked(phase, cosine, sine, None)
        assert sum(sizes) == still.size and max(sizes) <= orbit.AXIAL_BLOCK and len(sizes) < 5
        np.testing.assert_array_equal(averaged, whole(np.hypot(cosine, sine)) * (1 if phase is still else np.exp(0.1j)))
    sizes.clear()
    w, multiples = np.ones(n), np.linspace(0, 2, waveforms)
    read = orbit.estimate_of_multiples(orbit.j0, cosine[:, 0], multiples, w, 0.3 * w)
    assert sum(sizes) == still.size and max(sizes) <= max(orbit.AXIAL_BLOCK, n) and read.bound is None
    want = orbit.walker_estimate(w, 0.3 * w, whole(np.multiply.outer(cosine[:, 0], multiples)))
    np.testing.assert_allclose(read.value, want.value, rtol=1e-12)
    np.testing.assert_allclose(read.se, want.se, rtol=1e-9, atol=1e-15)


def test_j0_is_formed_in_pieces_and_is_the_same_to_the_last_bit(monkeypatch):
    sizes, whole = [], orbit._j0_piece
    monkeypatch.setattr(orbit, "_j0_piece", lambda x: (sizes.append(x.size), whole(x))[1])
    x = np.random.default_rng(6).uniform(-50, 50, (7, 3 * orbit._J0_PIECE // 5))
    for values in (x, x.T):
        sizes.clear()
        np.testing.assert_array_equal(orbit.j0(values), whole(values))
        assert len(sizes) == 5 and max(sizes) == orbit._J0_PIECE
