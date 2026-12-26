"""The closed-form symmetry-orbit averages of a walker's phase read (:mod:`dmipy_replay.replay.orbit`).

Oracles: (1) each form against dense angle quadrature of ``exp(i n . M)`` over its orbit, to roundoff; (2) the read on
an isolated cylinder (``tests/data/cylinder.rpk``) and on an isolated sphere (``tests/data/sphere.rpk``) against the
exact matrix-method signal of dmipy-analytic, within the sampling error of the walkers plus the packs' stated
truncation; (3) the phase vectors against the pack's own oblique-direction phases (the one band contraction).
The matrix-method oracles need scipy (the ``pose`` extra: the extras lane runs them); both forms and the plumbing run on
numpy alone."""
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay import orbit

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"
SPHERE_SHA256 = "1cd01944856a595d8d06f0129db1cfd701261200286dd0467b562abb1fd50d72"   # tools/make_orbit_packs.py sphere 2000

QUADRATURE_TOL = 1e-12
"""Absolute: both quadratures converge geometrically (an entire integrand), so what is left is the roundoff of
summing ~1e5 terms of modulus 1 weighted to 1."""


def _sphere_quadrature(M, n_u=320, n_phi=400):
    """``(1 / 4 pi) int exp(i n . M) dOmega``: Gauss-Legendre in ``u = cos(polar)`` (``n_u`` nodes, exact for the
    polynomial part and geometrically convergent past ``|M|``) times the trapezoid rule in the azimuth (``n_phi``
    nodes, geometrically convergent for a periodic integrand past ``|M|``)."""
    u, wu = np.polynomial.legendre.leggauss(n_u)
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    s = np.sqrt(1 - u ** 2)[:, None]
    n = np.stack([s * np.cos(phi), s * np.sin(phi), np.broadcast_to(u[:, None], (n_u, n_phi))], -1)
    return (wu[:, None] * np.exp(1j * (n @ M))).sum() / (2 * n_phi)


def _azimuth_quadrature(M, theta, axis, n_alpha=1024):
    """``(1 / 2 pi) int exp(i n_alpha . M) d alpha`` at polar angle ``theta`` from the unit ``axis``: the trapezoid
    rule on the periodic integrand, ``n_alpha`` nodes (geometrically convergent once ``n_alpha > |M| + 40``)."""
    a = np.asarray(axis, float)
    e1 = np.cross(a, [0.3, -0.5, 0.8])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    al = 2 * np.pi * np.arange(n_alpha) / n_alpha
    n = np.cos(theta) * a + np.sin(theta) * (np.cos(al)[:, None] * e1 + np.sin(al)[:, None] * e2)
    return np.exp(1j * (n @ M)).mean()


def _vectors(rng, radii):
    v = rng.normal(size=(len(radii), 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True) * np.asarray(radii)[:, None]


# ---------------------------------------------------------------- quadrature oracles

def test_full_orbit_matches_sphere_quadrature():
    M = _vectors(np.random.default_rng(1), [1e-9, 1e-3, 0.3, 1.0, 2.5, 7.0, 20.0, 60.0, 120.0])
    got = orbit.full_orbit(M)
    want = np.array([_sphere_quadrature(m) for m in M])
    assert np.max(np.abs(want.imag)) < QUADRATURE_TOL                            # a sphere's read is real
    assert np.max(np.abs(got - want.real)) < QUADRATURE_TOL


def test_axial_orbit_matches_azimuth_quadrature():
    rng = np.random.default_rng(2)
    M = _vectors(rng, [1e-9, 1e-3, 0.4, 1.0, 3.0, 9.0, 25.0, 80.0, 200.0, 300.0])
    for axis in ((0.0, 0.0, 1.0), tuple(np.array([2.0, -1.0, 2.0]) / 3.0)):
        for theta in (0.0, 0.2, np.pi / 4, 1.2, np.pi / 2, 2.4):
            got = orbit.axial_orbit(M, theta, axis=axis)
            want = np.array([_azimuth_quadrature(m, theta, axis) for m in M])
            assert np.max(np.abs(got - want)) < QUADRATURE_TOL, (axis, theta)


def test_default_axial_orbit_kernel_agrees_with_azimuth_quadrature():
    radii = np.array([0.0, 1e-6, 1.0, 2.4, 17.0, 31.999, 32.0, 32.001, 50.0, 100.0, 300.0])
    angles = np.arange(4096) * (2 * np.pi / 4096)
    expected = np.cos(radii[:, None] * np.cos(angles)).mean(axis=1)
    np.testing.assert_allclose(orbit.j0(radii), expected, atol=1e-14, rtol=0)


def test_axial_orbit_pieces_each_have_their_own_check():
    """Both factors on their own, so that no single quadrature has to carry a plant: the phase ``exp(i cos(theta) M_a)``
    is the whole read when ``M`` lies along the axis; ``J0(sin(theta) |M_perp|)`` is the whole read (real) when it is
    perpendicular to it."""
    pytest.importorskip("scipy")
    special = pytest.importorskip("scipy.special")
    z = (0.0, 0.0, 1.0)
    along = np.array([[0, 0, 3.0], [0, 0, -1.7]])
    got = orbit.axial_orbit(along, 0.7, axis=z)
    assert np.max(np.abs(got - np.exp(1j * np.cos(0.7) * along[:, 2]))) < 1e-15
    perp = np.array([[4.0, 0, 0], [0, -2.5, 0]])
    got = orbit.axial_orbit(perp, 0.7, axis=z)
    assert np.max(np.abs(got - special.j0(np.sin(0.7) * np.linalg.norm(perp, axis=1)))) < 1e-15


# ---------------------------------------------------------------- limits, shapes, refusals

def test_limits_at_zero_and_large_phase():
    assert orbit.full_orbit(np.zeros((2, 3))).tolist() == [1.0, 1.0]
    r = np.array([1e-300, 1e-170, 1e-8, 1e-4])
    M = np.stack([r, 0 * r, 0 * r], -1)
    assert np.max(np.abs(orbit.full_orbit(M) - (1 - r ** 2 / 6 + r ** 4 / 120))) < 2e-16
    big = np.array([[1e6, 0, 0], [3e9, 4e9, 0]])
    assert np.max(np.abs(orbit.full_orbit(big) - np.sin([1e6, 5e9]) / [1e6, 5e9])) < 1e-15
    assert orbit.full_orbit(np.zeros(3)).shape == ()                              # one vector, no leading axes


def test_axial_limits_at_zero_and_large_phase():
    special = pytest.importorskip("scipy.special")
    z = (0.0, 0.0, 1.0)
    assert orbit.axial_orbit(np.zeros((2, 3)), 0.9, axis=z).tolist() == [1.0, 1.0]
    r = np.array([1e-300, 1e-8, 1e-4])
    M = np.stack([r, 0 * r, 0 * r], -1)
    assert np.max(np.abs(orbit.axial_orbit(M, np.pi / 2, axis=z) - (1 - r ** 2 / 4 + r ** 4 / 64))) < 2e-16
    M = np.array([[1e6, 0, 0], [0, -3e5, 4e5]])
    got = orbit.axial_orbit(M, np.pi / 2, axis=z)
    # cos(pi / 2) is 6e-17 in floating point: the phase 6e-17 * M_z (2e-11 here) is the read's, not an error
    assert np.max(np.abs(got - special.j0([1e6, 3e5]))) < 1e-10
    assert np.all(np.abs(got) < 1e-2)                                              # J0 decays as 1 / sqrt(x)


def test_refusals():
    pytest.importorskip("scipy")
    z = (0.0, 0.0, 1.0)
    for bad in (np.zeros((4, 2)), np.zeros((4, 3), int), np.array([[np.nan, 0, 0]]), np.array([[0, np.inf, 0]])):
        with pytest.raises(ValueError, match="phase vectors"):
            orbit.full_orbit(bad)
        with pytest.raises(ValueError, match="phase vectors"):
            orbit.axial_orbit(bad, 0.5, axis=z)
    for bad in ((0, 0, 2.0), (1, 0), (np.nan, 0, 1)):
        with pytest.raises(ValueError, match="unit 3-vector"):
            orbit.axial_orbit(np.zeros(3), 0.5, axis=bad)
    with pytest.raises(ValueError, match="polar angle"):
        orbit.axial_orbit(np.zeros(3), np.nan, axis=z)
    with pytest.raises(TypeError):
        orbit.axial_orbit(np.zeros(3), 0.5)                                       # the axis has no default


def test_both_orbit_forms_need_numpy_alone():
    code = ("import sys\nsys.path.insert(0, %r)\n"
            "for m in ('scipy', 'scipy.special'):\n    sys.modules[m] = None\n"
            "import numpy as np\nfrom dmipy_replay.replay import orbit\n"
            "print(orbit.full_orbit(np.array([[3.0, 0, 0]]))[0])\n"
            "print(orbit.axial_orbit(np.array([3.0, 0, 0]), np.pi / 2, axis=(0, 0, 1)).real)\n"
            % str(ROOT))
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    first, second = map(float, r.stdout.split())
    assert abs(first - np.sin(3.0) / 3.0) < 1e-16 and abs(second - -0.2600519549019334) < 1e-15


# ---------------------------------------------------------------- the plug-in: the pack's one band contraction

PGSE = dict(delta=0.006, Delta=0.02, n_t=200)


def _build(d, b):
    return dr.pgse(d, PGSE["delta"], PGSE["Delta"], bvalues=b, n_t=PGSE["n_t"])


def test_phase_vectors_are_the_phases_of_every_direction():
    """Linearity of the one band contraction: ``n . M`` is the pack's own phase of a gradient along ``n`` at the same
    b and the same sequence timing (a ladder's rows share one time grid, which the ramp of its largest b sets, so the
    comparison is made b by b)."""
    pack = dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)
    n = np.array([[0.6, 0.0, 0.8], [-0.48, 0.64, 0.6]])
    for bk in (5e8, 2e9):
        w, ew, M = orbit.phase_vectors(pack, _build, [bk], K=pack.K)           # every band: the default plan follows the ladder's largest b
        assert M.shape == (2000, 1, 3)
        _, _, phi = pack.walker_phases(_build(n, np.array([bk, bk])), K=pack.K)
        assert np.max(np.abs(phi - M[:, 0, :] @ n.T)) < 1e-6 * np.max(np.abs(phi))
        w2, ew2, phi_x = pack.walker_phases(_build(np.eye(3)[[0]], np.array([bk])), K=pack.K)
        assert np.max(np.abs(phi_x[:, 0] - M[:, 0, 0])) < 1e-12 and np.array_equal(w, w2) and np.array_equal(ew, ew2)


# ---------------------------------------------------------------- an active field term is refused

def _gre_build(d, b):
    return dr.gre(0.006, gradient_directions=d, bvalues=b, delta=0.0005, Delta=0.002, n_t=200)


def _field_read():
    pack = dr.read_rpk(DATA / "field.rpk", allow_uncertified=True)
    return pack, dict(tissue=dr.Tissue(chi_iso=-1e-7), scanner=3.0, K=pack.K)


def test_an_active_field_term_is_refused_by_name():
    """An unrefocused gradient echo on the field pack carries a direction-independent field term, which ``n . M``
    would count ``sum(n)`` times: refused, naming the term."""
    pack, read = _field_read()
    assert pack.field_term_active(_gre_build(np.eye(3), np.full(3, 1e5)), **read)
    with pytest.raises(ValueError, match="susceptibility-field term"):
        orbit.phase_vectors(pack, _gre_build, [1e5], **read)


def test_the_same_pack_with_the_field_inactive_matches_every_direction():
    """No tissue chi (the bare diffusion read): no field term, so ``n . M`` is the pack's own phase along ``n`` (1e-6 relative)."""
    pack, read = _field_read()
    read = dict(read, tissue=None)
    assert not pack.field_term_active(_gre_build(np.eye(3), np.full(3, 1e5)), **read)
    n = np.array([[0.6, 0.0, 0.8], [-0.48, 0.64, 0.6]])
    _, _, M = orbit.phase_vectors(pack, _gre_build, [1e5], **read)
    _, _, phi = pack.walker_phases(_gre_build(n, np.array([1e5, 1e5])), **read)
    assert np.max(np.abs(phi)) > 0 and np.max(np.abs(phi - M[:, 0, :] @ n.T)) < 1e-6 * np.max(np.abs(phi))


def test_a_refocused_read_has_no_field_term_and_is_served():
    """A spin echo refocuses the field: the term vanishes, ``phase_vectors`` serves it, and ``n . M`` holds."""
    pack, read = _field_read()
    read = dict(read, tol=0.25)                    # the plan of 0.25 drops this echo's residual; the default read keeps every mode
    short = lambda d, b: dr.pgse(d, 0.0005, 0.002, bvalues=b, n_t=200)     # inside the field pack's 7 ms window
    assert not pack.field_term_active(short(np.eye(3), np.full(3, 1e5)), **read)
    n = np.array([[0.6, 0.0, 0.8]])
    _, _, M = orbit.phase_vectors(pack, short, [1e5], **read)
    _, _, phi = pack.walker_phases(short(n, np.array([1e5])), **read)
    assert np.max(np.abs(phi - M[:, 0, :] @ n.T)) < 1e-6 * np.max(np.abs(phi))


# ---------------------------------------------------------------- the physical oracles


def test_isolated_cylinder_j0_read_against_the_matrix_method():
    pytest.importorskip("scipy")
    from dmipy_analytic.restricted.matrix_method import matrix_restricted_signal
    pack = dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)
    surf = pack.meta["substrate"]["walls"][0]["surface"]
    assert surf["kind"] == "cylinder" and surf["axis"] == [0.0, 0.0, 1.0]
    radius, D = surf["radius"], pack.meta["walk_params"]["diffusivity"]
    b = np.array([1.5e9, 3e9])
    w, ew, M = orbit.phase_vectors(pack, _build, b, K=pack.K)
    for k, bk in enumerate(b):
        g = np.asarray(_build(np.eye(3)[[0]], b[k:k + 1]).G_eff)[0, :, 0]            # the perpendicular profile at this b
        dt = _build(np.eye(3)[[0]], b[k:k + 1]).dt
        for theta in (np.pi / 2, np.pi / 4):
            # exact: free diffusion along the axis (the Gaussian factor of the b along it) times the restricted signal
            # across it at the amplitude sin(theta) g -- the reference of the symmetrised read of every walker
            exact = np.exp(-D * bk * np.cos(theta) ** 2) * matrix_restricted_signal("cylinder", np.sin(theta) * g, dt,
                                                                                      D, 2 * radius)
            E = orbit.axial_orbit(M[:, k, :], theta, axis=(0.0, 0.0, 1.0))
            got = abs((ew * E).sum() / w.sum())
            tol = 5 * orbit.ensemble_read(ew, ew, E)[1] + 3e-3                                              # 5 sigma + the pack's err_truncation + err_quantisation
            assert abs(got - exact) < tol, (bk, theta, got, exact, tol)


def test_isolated_sphere_sinc_read_against_the_matrix_method():
    pytest.importorskip("scipy")
    from dmipy_analytic.restricted.matrix_method import matrix_restricted_signal
    raw = (DATA / "sphere.rpk").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SPHERE_SHA256
    pack = dr.read_rpk(DATA / "sphere.rpk", allow_uncertified=True)
    D = pack.meta["walk_params"]["diffusivity"]
    radius = pack.meta["substrate"]["walls"][0]["surface"]["radius"]
    assert pack.meta["substrate"]["walls"][0]["surface"]["kind"] == "sphere"
    b = np.array([4e9, 1e10])
    w, ew, M = orbit.phase_vectors(pack, _build, b, K=pack.K)
    for k in range(len(b)):
        g = np.asarray(_build(np.eye(3)[[0]], b[k:k + 1]).G_eff)[0, :, 0]
        dt = _build(np.eye(3)[[0]], b[k:k + 1]).dt
        exact = matrix_restricted_signal("sphere", g, dt, D, 2 * radius)
        E = orbit.full_orbit(M[:, k, :])
        got = abs((ew * E).sum() / w.sum())
        assert abs(got - exact) < 5 * orbit.ensemble_read(ew, ew, E)[1] + 3e-3, (b[k], got, exact)


def test_the_orbit_average_keeps_the_expectation_and_lowers_the_variance():
    """On one walk, the mean over walkers of the orbit average and of the read at a fixed direction agree within
    their sampling error, and the orbit average's is the smaller (the cylinder, ``n`` perpendicular to the axis)."""
    pytest.importorskip("scipy")
    pack = dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)
    b = np.array([1e9, 3e9])
    w, ew, M = orbit.phase_vectors(pack, _build, b, K=pack.K)
    for k in range(len(b)):
        naive = np.exp(1j * M[:, k, 0])
        sym = orbit.axial_orbit(M[:, k, :], np.pi / 2, axis=(0.0, 0.0, 1.0))
        s_naive, s_sym = orbit.ensemble_read(ew, ew, naive)[1], orbit.ensemble_read(ew, ew, sym)[1]
        assert abs((ew * naive).sum() - (ew * sym).sum()) / w.sum() < 5 * s_naive
        assert s_sym < s_naive


# ---------------------------------------------------------------- the conditional axial read

AXIAL_STEP = 0.0005
AXIAL_D = np.array([0.6e-9, 2.4e-9, 0.0])


@pytest.fixture
def axial_pack():
    directory = DATA / "axial_diffusion"
    digest, filename = (directory / "SHA256SUMS").read_text().split()
    assert filename == "isolated.rpk"
    path = directory / filename
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    return dr.read_rpk(path, allow_uncertified=True)


def _axial_gradient(direction=(0.4, 0.0, 0.8), sample=AXIAL_STEP):
    from dmipy_replay.acquisition.scanner_sequence import ScannerSequence

    shape = np.array([0, 1, 1, -1, -1, 0, 0, 0], np.float64)
    g = (0.25 * shape[:, None] * np.asarray(direction))
    return ScannerSequence(G=np.concatenate([g, np.zeros((1, 3))])[None], dt=sample, family="gre")


def _lobed_gradient(direction=(0.4, 0.0, 0.8), amplitude=0.6, lobes=8, sample=AXIAL_STEP):
    """Alternating ``sample``-long lobes at ``amplitude`` T/m along ``direction``, balanced at the readout and
    spanning exactly one storage window: a mixed waveform with a stored-frame z beside its transverse part."""
    from dmipy_replay.acquisition.scanner_sequence import ScannerSequence

    shape = np.zeros(2 * lobes + 1)
    shape[:lobes] = np.tile([1.0, -1.0], lobes // 2 + 1)[:lobes]
    g = amplitude * shape[:, None] * np.asarray(direction, np.float64)
    return ScannerSequence(G=g[None], dt=sample, family="gre")


def _discrete_weights(waveform):
    # For gradients constant on each physics step, summation by parts of the
    # trapezoidal position phase gives these increment weights.
    g = waveform.G_eff[0, :-1, 2].astype(float)
    q = np.r_[0., np.cumsum(g) * AXIAL_STEP]
    return (q[:-1] + q[1:]) / 2


@pytest.mark.parametrize("field_on", [False, True])
def test_axial_z_matches_gaussian_walk_with_transverse_and_field_phase(axial_pack, field_on):
    from dataclasses import replace

    from dmipy_analytic.constants import GAMMA
    from dmipy_replay.acquisition.scanners import ScannerLimits

    pack = axial_pack
    wf, transverse = _axial_gradient(), _axial_gradient((0.4, 0, 0))
    read = dict(compartment=1, K=pack.K)
    if field_on:
        scanner = replace(ScannerLimits.of("connectom"), field_T=7.0, b0_axis=(1, 0, 0))
        read.update(tissue=dr.Tissue(chi_iso=-3e-7, chi_aniso=-5e-7), scanner=scanner)
        _, _, no_field = pack.walker_phases(transverse, compartment=1, K=pack.K)
        _, _, with_field = pack.walker_phases(transverse, **read)
        assert np.max(np.abs(with_field - no_field)) > 1e-3
    assert pack.field_term_active(wf, **read) == field_on

    _, _, xy = pack.walker_signals(transverse, **read)
    q = _discrete_weights(wf)
    expected = xy[:, 0] * np.exp(-AXIAL_D[1] * GAMMA ** 2 * AXIAL_STEP * (q @ q))
    w, ew, actual = pack.walker_signals(wf, axial_diffusion=True, **read)
    lumen = w > 0
    np.testing.assert_allclose(actual[lumen, 0], expected[lumen], atol=2e-14, rtol=0)
    target = orbit.walker_estimate(w, ew, actual)

    # The writer-made pack retains the same transverse and field phases
    # together with its independent Gaussian z increments.
    _, _, stochastic = pack.walker_signals(wf, **read)
    paired = orbit.walker_estimate(w, ew, stochastic - actual)
    assert abs(paired.value[0]) < 5 * paired.se[0]
    assert target.se[0] < orbit.walker_estimate(w, ew, stochastic).se[0]


def test_axial_z_uses_each_impermeable_walkers_diffusivity(axial_pack):
    from dmipy_analytic.constants import GAMMA
    from dmipy_replay.replay.compression import occupancy_events

    pack = axial_pack
    col, = pack.meta["compression"]["channels"]["compartment"]["columns"]
    labels, _ = occupancy_events(pack.arrays, col)
    assert set(labels) == {0, 1}
    wf = _axial_gradient((0, 0, 1))
    w, ew, actual = pack.walker_signals(wf, axial_diffusion=True, K=pack.K)
    q = _discrete_weights(wf)
    want = np.exp(-AXIAL_D[labels] * GAMMA ** 2 * AXIAL_STEP * (q @ q))
    np.testing.assert_allclose(actual[:, 0], want, atol=2e-14, rtol=0)
    got = orbit.axial_diffusion(pack, wf, K=pack.K)
    assert got.value[0] == pytest.approx((ew * want).sum() / w.sum())
    assert got.se[0] > 0


def _axial_event_pack(axial_pack):
    from copy import deepcopy

    source, meta = axial_pack, deepcopy(axial_pack.meta)
    meta["substrate"]["walls"][0]["permeability"] = {"in_to_out": 1e-5, "out_to_in": 1e-5}
    col, = meta["compression"]["channels"]["compartment"]["columns"]
    col["kind"] = "events"
    switch = 3 + np.arange(source.n_walkers) % 2
    arrays = dict(source.arrays)
    arrays.pop("comp_static")
    arrays.update(comp_events_offsets=2 * np.arange(source.n_walkers + 1),
                  comp_events_t=np.column_stack([np.zeros_like(switch), switch * AXIAL_STEP]).ravel(),
                  comp_events_label=np.tile(np.array([1, 2], np.int8), source.n_walkers))
    return dr.ReplayPack(arrays, meta), switch


def test_axial_z_uses_the_pool_at_the_start_of_each_physics_step(axial_pack):
    from dmipy_analytic.constants import GAMMA

    pack, switch = _axial_event_pack(axial_pack)
    wf = _axial_gradient((0, 0, 1))
    _, _, actual = pack.walker_signals(wf, axial_diffusion=True, K=pack.K)
    q = _discrete_weights(wf)
    D = np.where(np.arange(len(q))[None, :] < switch[:, None], AXIAL_D[1], AXIAL_D[2])
    np.testing.assert_allclose(actual[:, 0], np.exp(-GAMMA ** 2 * AXIAL_STEP * (D @ q**2)), rtol=0, atol=2e-14)


def test_axial_z_replays_a_standalone_later_window_with_compartment_events(axial_pack):
    from copy import deepcopy

    from dmipy_replay.acquisition.scanner_sequence import ScannerSequence

    direct, _ = _axial_event_pack(axial_pack)
    T = direct.T_window
    meta = deepcopy(direct.meta)
    wp = meta["walk_params"]
    wp["T_max"] = 2 * T
    wp["windows"].update(n=2, walks=[dict(first=0, last=1, seed=wp["seed"])])
    arrays = dict(direct.arrays)
    arrays.update({f"s1/{name}": array for name, array in direct.arrays.items()})
    arrays["s1/comp_events_t"] = arrays["comp_events_t"] + T
    parent = dr.ReplayPack(arrays, meta)

    wf = _axial_gradient((0, 0, 1))
    delay = round(T / wf.dt)
    parent_wf = ScannerSequence(G=np.pad(wf.G, ((0, 0), (delay, 0), (0, 0))), dt=wf.dt, family="gre")
    read = dict(axial_diffusion=True, K=direct.K)
    expected = direct.walker_signals(wf, **read)[2]
    np.testing.assert_allclose(parent.walker_signals(parent_wf, **read)[2], expected, atol=2e-14, rtol=0)
    np.testing.assert_allclose(parent.window(1).walker_signals(wf, **read)[2], expected, atol=2e-14, rtol=0)

    arrays["s1/comp_events_t"] = arrays["s1/comp_events_t"].copy()
    arrays["s1/comp_events_t"][0] += AXIAL_STEP
    with pytest.raises(ValueError, match="compartment events must lie on the walk's physics step grid"):
        dr.ReplayPack(arrays, meta).window(1).walker_signals(wf, **read)


def test_axial_z_standalone_later_window_keeps_the_per_pool_t2_decay(axial_pack):
    """A standalone later window reads the parent C1 clock for relaxation too: with T2 on the two pools the
    events address, its signal equals the parent's read of the same window and the directly assembled read --
    the stored event times are on the parent clock while the standalone pack's acquisition clock starts at zero,
    and the runs between events must be weighed on one clock or the decay is dropped."""
    from copy import deepcopy

    from dmipy_replay.acquisition.scanner_sequence import ScannerSequence

    direct, _ = _axial_event_pack(axial_pack)
    T = direct.T_window
    meta = deepcopy(direct.meta)
    wp = meta["walk_params"]
    wp["T_max"] = 2 * T
    wp["windows"].update(n=2, walks=[dict(first=0, last=1, seed=wp["seed"])])
    arrays = dict(direct.arrays)
    arrays.update({f"s1/{name}": array for name, array in direct.arrays.items()})
    arrays["s1/comp_events_t"] = arrays["comp_events_t"] + T
    parent = dr.ReplayPack(arrays, meta)

    wf = _axial_gradient((0, 0, 1))
    delay = round(T / wf.dt)
    # the parent's waveform: the local one delayed onto the last window, its coherence gate stored (0) through
    # the first window so the T2 decay accrues over the last window alone
    gate = np.concatenate([np.zeros(delay), np.ones(wf.G.shape[1])])
    parent_wf = ScannerSequence(G=np.pad(wf.G, ((0, 0), (delay, 0), (0, 0))), dt=wf.dt, family="gre", gate=gate)
    tissue = dr.Tissue(T2={"extra": np.inf, "intra": 0.010, "myelin": 0.004})
    read = dict(axial_diffusion=True, K=direct.K, tissue=tissue)

    def value(pack, waveform, **kw):
        w, ew, signals = pack.walker_signals(waveform, **dict(read, **kw))
        return (ew * signals[:, 0]).sum() / w.sum()

    expected = value(direct, wf)
    standalone = value(parent.window(1), wf)
    assert abs(standalone - expected) < 2e-14                      # the standalone window keeps the decay
    assert abs(value(parent, parent_wf) - expected) < 2e-14         # ... as does the parent's read of it
    assert abs(standalone - value(direct, wf, tissue=None)) > 0.1   # and the decay is really applied, not dropped
    w1, ew1, e1 = parent.window(1).walker_signals(wf, **read)
    w2, ew2, e2 = direct.walker_signals(wf, **read)
    np.testing.assert_allclose(e1, e2, atol=2e-14, rtol=0)
    np.testing.assert_allclose(ew1, ew2, atol=2e-14, rtol=0)


def _three_window_event_pack(axial_pack):
    from copy import deepcopy

    direct, switch = _axial_event_pack(axial_pack)
    T = direct.T_window
    meta = deepcopy(direct.meta)
    wp = meta["walk_params"]
    wp["T_max"] = 3 * T
    wp["windows"].update(n=3, walks=[dict(first=0, last=2, seed=wp["seed"])])
    arrays = dict(direct.arrays)
    for i in (1, 2):
        arrays.update({f"s{i}/{name}": array for name, array in direct.arrays.items()})
        arrays[f"s{i}/comp_events_t"] = arrays["comp_events_t"] + i * T
    return dr.ReplayPack(arrays, meta), direct, switch


@pytest.mark.parametrize("window_index", [0, 1, 2], ids=["first", "middle", "last"])
def test_bloch_standalone_windows_read_parent_clock_events(axial_pack, window_index):
    from dmipy_replay.acquisition.rf import RFEvent
    from dmipy_replay.acquisition.scanner_sequence import ScannerSequence

    parent, direct, switch = _three_window_event_pack(axial_pack)
    T = direct.T_window

    def waveform(start):
        n_steps = round((start + T) / AXIAL_STEP)
        return ScannerSequence(G=np.zeros((1, n_steps + 1, 3)), dt=AXIAL_STEP, family="gre",
                               rf=[RFEvent(start, 90.0, "x", axis_deg=0.0)])

    local_wf = waveform(0.0)
    tissue = dr.Tissue(T2={"extra": 0.020, "intra": 0.010, "myelin": 0.004})
    read = dict(tissue=tissue, per_walker=True, complex_signal=True)
    switch_time = switch * AXIAL_STEP
    expected = np.exp(-switch_time / 0.010 - (T - switch_time) / 0.004)
    local = direct.replay_bloch(local_wf, **read)
    whole = parent.replay_bloch(waveform(window_index * T), **read)
    standalone = parent.window(window_index).replay_bloch(local_wf, **read)
    np.testing.assert_allclose(np.abs(local[:, 0]), expected, atol=2e-14, rtol=0)
    np.testing.assert_allclose(whole, local, atol=2e-14, rtol=0)
    np.testing.assert_allclose(standalone, local, atol=2e-14, rtol=0)


@pytest.mark.parametrize("window_index", [0, 1, 2], ids=["first", "middle", "last"])
def test_study_standalone_windows_read_parent_clock_events(axial_pack, window_index):
    from dmipy_replay.replay.study import walker_primitives

    parent, direct, switch = _three_window_event_pack(axial_pack)
    T = direct.T_window
    local_gradients = np.zeros((1, round(T / AXIAL_STEP) + 1, 3))
    local = dr.ScannerSequence(G=local_gradients, dt=AXIAL_STEP, family="gre")
    delay = round(window_index * T / AXIAL_STEP)
    whole = dr.ScannerSequence(G=np.pad(local_gradients, ((0, 0), (delay, 0), (0, 0))), dt=AXIAL_STEP,
                               family="gre", gate=np.r_[np.zeros(delay), np.ones(local.n_t)])
    switch_time = switch * AXIAL_STEP
    expected = np.column_stack([np.zeros_like(switch_time), switch_time, T - switch_time])
    for pack, seq in [(direct, local), (parent, whole), (parent.window(window_index), local)]:
        got = walker_primitives(pack, seq).exposure_t2
        np.testing.assert_allclose(got, expected, atol=2e-14, rtol=0)


def test_axial_z_adaptive_mixed_read_keeps_the_whole_gradient_band_count(axial_pack):
    """The default adaptive read of a mixed gradient keeps the band count the waveform's own plan makes -- the
    ordinary read's plan of the same waveform, which is the count the read had before the axial phase left the
    band contraction -- while the stated error and the bytes stay transverse-only. Its value is pinned against
    that earlier read on the same waveform."""
    wf = _lobed_gradient()
    ordinary = axial_pack.plan(wf, tol=0.25)
    assert ordinary.K == 1                                            # the waveform's own plan
    w, ew, actual = axial_pack.walker_signals(wf, axial_diffusion=True, tol=0.25)
    _, _, at_count = axial_pack.walker_signals(wf, axial_diffusion=True, K=ordinary.K)
    assert actual.plan.K == ordinary.K
    np.testing.assert_allclose(actual, at_count, atol=2e-14, rtol=0)   # the same bands, bit for bit
    assert actual.plan.band_error == at_count.plan.band_error          # the transverse error is still stated
    assert actual.plan.bytes_read == at_count.plan.bytes_read          # the same transverse bytes as the explicit read
    assert actual.plan.bytes_read < ordinary.bytes_read                 # ... fewer than the ordinary all-axes plan
    assert actual.plan.bytes_stored == ordinary.bytes_stored
    value = (ew * actual[:, 0]).sum() / w.sum()
    # the value the default read returned before the axial route projected the stored-frame z out of the plan
    assert abs(value - (0.9926743303903717 - 0.0007148183435663643j)) < 2e-14


@pytest.mark.parametrize("plan_args", [dict(tol=0.0), dict(tol=None), dict(K=1)], ids=["adaptive", "full", "explicit"])
def test_axial_z_plan_reads_no_position_tensors_for_a_pure_axial_gradient(axial_pack, plan_args):
    wf = _axial_gradient((0, 0, 1))
    full = axial_pack.walker_signals(wf, axial_diffusion=True, K=axial_pack.K)[2]
    actual = axial_pack.walker_signals(wf, axial_diffusion=True, **plan_args)[2]
    np.testing.assert_array_equal(actual, full)
    assert actual.plan.K == 0
    assert actual.plan.band_error == 0
    assert actual.plan.bytes_read == 0
    assert actual.plan.bytes_stored > 0


def test_axial_z_plan_counts_only_the_transverse_position_tensors(axial_pack):
    wf, transverse = _axial_gradient(), _axial_gradient((0.4, 0, 0))
    ordinary = axial_pack.plan(transverse, tol=0.0)
    _, _, actual = axial_pack.walker_signals(wf, axial_diffusion=True, tol=0.0)
    _, _, full = axial_pack.walker_signals(wf, axial_diffusion=True, K=axial_pack.K)
    np.testing.assert_array_equal(actual, full)
    z_bytes = sum(array.nbytes for name, array in axial_pack.arrays.items() if name.startswith("pos_z"))
    assert actual.plan.K == ordinary.K == axial_pack.K
    assert actual.plan.band_error == ordinary.band_error
    assert actual.plan.bytes_read == ordinary.bytes_read - z_bytes
    assert actual.plan.bytes_stored == ordinary.bytes_stored


def test_axial_z_refuses_an_undeclared_grid_and_a_curved_fibre(axial_pack):
    from copy import deepcopy

    wf = _axial_gradient()
    meta = deepcopy(axial_pack.meta)
    del meta["provenance"]["axial_diffusion"]
    pack = dr.ReplayPack(axial_pack.arrays, meta)
    with pytest.raises(ValueError, match="axial_diffusion.*Gaussian"):
        pack.walker_signals(wf, axial_diffusion=True, K=pack.K)
    meta = deepcopy(axial_pack.meta)
    meta["substrate"]["walls"][0]["surface"]["kind"] = "swept_polyline"
    pack = dr.ReplayPack(axial_pack.arrays, meta)
    with pytest.raises(ValueError, match="straight.*cylinder"):
        pack.walker_signals(wf, axial_diffusion=True, K=pack.K)


def test_axial_z_integrates_waveform_knots_inside_a_physics_step(axial_pack):
    from dmipy_analytic.constants import GAMMA

    # The waveform's knots are twice as fine as the walk's Gaussian increments.
    # Integrate the phase response to a unit increment by the trapezoid on
    # every held-gradient interval. Each ramp is linear on those intervals.
    wf = _axial_gradient((0, 0, 1), sample=AXIAL_STEP / 2)
    times = np.arange(wf.n_t) * wf.dt
    start = times[:-1:2]
    response = np.clip((times[:, None] - start) / AXIAL_STEP, 0.0, 1.0)
    weights = (wf.G_eff[0, :-1, 2] @ (response[:-1] + response[1:])) * (wf.dt / 2)
    expected = np.exp(-AXIAL_D[1] * GAMMA ** 2 * AXIAL_STEP * (weights @ weights))
    assert axial_pack.dt != AXIAL_STEP
    got = orbit.axial_diffusion(axial_pack, wf, compartment=1, K=axial_pack.K, alpha=0.05)
    np.testing.assert_allclose(got.value, [expected], atol=2e-14, rtol=0)
    assert got.se[0] < 2e-15
    assert 0 < got.bound[0] < 0.1


def test_axial_z_refuses_an_active_field_without_a_transverse_source(axial_pack):
    from copy import deepcopy

    meta = deepcopy(axial_pack.meta)
    meta["compression"]["channels"]["susceptibility_grid"]["source"]["kind"] = "unspecified"
    pack = dr.ReplayPack(axial_pack.arrays, meta)
    read = dict(tissue=dr.Tissue(chi_iso=-3e-7), scanner=7.0, K=pack.K)
    with pytest.raises(ValueError, match="susceptibility-field term.*transverse-only"):
        pack.walker_signals(_axial_gradient(), axial_diffusion=True, **read)


def test_automatic_axial_read_in_a_direction_ladder(axial_pack):
    seq = dr.pgse([[0, 0, 1], [1, 0, 0]], 0.0005, 0.0015, bvalues=[2e6, 2e6], n_t=80, slew_rate=np.inf)
    read = dict(compartment=1, K=axial_pack.K, complex_signal=True)
    automatic = axial_pack.replay(seq, **read)
    explicit = axial_pack.replay(seq, estimator="axial", **read)
    assert automatic.estimator == "axial"
    assert "estimator='axial'" in repr(automatic)
    np.testing.assert_array_equal(automatic, explicit)
    np.testing.assert_array_equal(automatic.se, explicit.se)


def test_automatic_axial_mean_and_se_on_shared_walkers(axial_pack):
    seq = _lobed_gradient(lobes=4)
    read = dict(compartment=1, K=axial_pack.K)
    auto = axial_pack.replay(seq, complex_signal=True, **read)
    naive = axial_pack.replay(seq, estimator="naive", complex_signal=True, **read)
    w, ew, conditional = axial_pack.walker_signals(seq, axial_diffusion=True, **read)
    _, _, observed = axial_pack.walker_signals(seq, **read)
    paired = orbit.walker_estimate(w, ew, observed - conditional)
    assert auto.estimator == "axial"
    np.testing.assert_allclose(naive - auto, paired.value, atol=2e-15, rtol=0)
    assert np.all(np.abs(naive - auto) <= paired.se)
    assert np.all(auto.se <= naive.se)
    np.testing.assert_allclose(auto.se, orbit.walker_estimate(w, ew, conditional).se, atol=2e-15, rtol=0)


def test_replay_standard_error_uses_only_the_selected_compartment(axial_pack):
    # Take all 600 lumen walkers and half of the 600 extra-axonal walkers.
    pack = axial_pack.walkers(0, 900)
    seq = _lobed_gradient(lobes=4)
    whole = pack.replay(seq, K=pack.K)
    labels = pack.arrays["comp_static"].ravel()
    assert np.unique(labels, return_counts=True)[1].tolist() == [300, 600]
    for pool, estimator in [(0, "naive"), (1, "axial")]:
        w, ew, factors = pack.walker_signals(seq, K=pack.K, axial_diffusion=(estimator == "axial"))
        keep = labels == pool
        # The fixture has unit statistical weights and this read applies no relaxation.
        np.testing.assert_array_equal(w[keep], np.ones(keep.sum()))
        np.testing.assert_array_equal(ew[keep], w[keep])
        samples = np.asarray(factors)[keep]
        expected = samples.std(axis=0, ddof=1) / np.sqrt(keep.sum())
        selected = pack.replay(seq, compartment=pool, K=pack.K)
        assert selected.estimator == estimator
        np.testing.assert_allclose(selected.se, expected, atol=2e-15, rtol=0)
        assert np.all(np.abs(selected.se - whole.se) > 1e-6)


def test_force_naive_keeps_the_original_scalar_result_bit_for_bit(axial_pack):
    seq = _axial_gradient()
    read = dict(compartment=1, K=axial_pack.K)
    w, _, _ = axial_pack.walker_signals(seq, axial_diffusion=True, **read)
    _, ew, factors = axial_pack.walker_signals(seq, **read)
    expected = (ew[:, None] * factors).sum(0) / w[w > 0].sum()
    got = axial_pack.replay(seq, estimator="naive", complex_signal=True, **read)
    assert np.asarray(got).tobytes() == expected.tobytes()
    assert got.estimator == "naive"


def test_unbalanced_encoding_keeps_the_direct_phase(axial_pack):
    seq = dr.ScannerSequence(G=np.array([[[0.0, 0.0, 0.02], [0.0, 0.0, 0.0]]]),
                             dt=AXIAL_STEP, family="gre", voxel_scale="declared")
    read = dict(compartment=1, K=axial_pack.K)
    assert seq.unbalanced
    assert axial_pack.replay(seq, **read).estimator == "naive"
    with pytest.raises(ValueError, match="axial-orbit: an unbalanced encoding"):
        axial_pack.replay(seq, estimator="axial-orbit", **read)
