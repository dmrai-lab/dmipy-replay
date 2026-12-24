"""The orientation-distribution reads (:mod:`dmipy_replay.replay.odf_read`): each walker's axially averaged
kernel convolved with an SH orientation distribution by Funk--Hecke, with an adaptive ``l_max`` and its proved
tail bound.

Oracles, each independent of the code it checks:

* the kernel's Legendre coefficients against dense azimuth quadrature of the kernel itself, and against
  Gauss--Legendre projection of it (both numpy alone);
* the isotropic ODF -- Watson ``kappa = 0`` -- against :func:`dmipy_replay.replay.orbit.full_orbit`, exactly;
* a measured FOD (projected onto SH by quadrature), an intermediate-``kappa`` Watson and a Bingham against
  dense orientation quadrature of the density, per walker;
* ``kappa -> infinity`` against the undispersed read (:func:`dmipy_replay.replay.orbit.axial_orbit` at the
  angle between the encoding direction and the mean axis), within the proved bound, which shrinks as
  ``kappa`` grows;
* the adaptive ``l_max`` against the bound re-derived in the test from its stated formula, and the read
  against the quadrature oracle within that bound -- so a truncation below what the bound requires fails.

The Watson and Bingham forms and the J0 kernel need scipy (the ``pose`` extra: the extras lane runs them);
the coefficient, isotropic, measured-FOD, adaptivity, error-bar and refusal tests run on numpy alone.
"""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_analytic import harmonics
from dmipy_replay.replay import odf_read as odfm
from dmipy_replay.replay import orbit
from dmipy_replay.replay.fod import FOD

DATA = Path(__file__).parent / "data"
CYLINDER_SHA256 = "c7370ac806261324db3601d6e4622eb87b78a7761f5581ae50446a344f4508a4"
FIELD_SHA256 = "929970ee7cddc9ffb7f8fbc03baefbc31671640f35dc75f20af025d54c8c054b"

PGSE = dict(delta=0.006, Delta=0.02, n_t=200)
MU = np.array([0.6, 0.0, 0.8])


def _build(d, b):
    return dr.pgse(d, PGSE["delta"], PGSE["Delta"], bvalues=b, n_t=PGSE["n_t"])


def _gre(d, b):
    return dr.gre(0.006, gradient_directions=d, bvalues=b, delta=0.0005, Delta=0.002, n_t=200)


@pytest.fixture(scope="module")
def cylinder():
    raw = (DATA / "cylinder.rpk").read_bytes()
    assert sha256(raw).hexdigest() == CYLINDER_SHA256
    pack = dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)
    surf = pack.meta["substrate"]["walls"][0]["surface"]
    assert surf["kind"] == "cylinder"
    return pack, np.asarray(surf["axis"], np.float64)


def _dirs(n=3, seed=3):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


# ---------------------------------------------------------------- quadrature oracles (numpy alone)

def _sphere_rule(n_t, n_phi):
    """Gauss--Legendre (cos polar) x trapezoid (azimuth) nodes and dOmega weights; the weights sum to 4 pi."""
    x, wx = np.polynomial.legendre.leggauss(n_t)
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    s = np.sqrt(1 - x ** 2)
    u = np.stack([np.outer(s, np.cos(phi)), np.outer(s, np.sin(phi)),
                  np.broadcast_to(x[:, None], (n_t, n_phi))], -1).reshape(-1, 3)
    wq = (wx[:, None] * (2 * np.pi / n_phi) * np.ones((1, n_phi))).reshape(-1)
    return u, wq


def _frame(axis):
    a = np.asarray(axis, np.float64)
    e1 = np.cross(a, [0.3, -0.5, 0.8])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(a, e1)


def _kernel_quad(M, t, axis, n_alpha=64):
    """The kernel ``K_w(t) = axial_orbit(M, arccos t, axis)`` by dense azimuth quadrature of
    ``exp(i n' . M)`` over the circle of directions at cosine ``t`` from ``axis``: ``M`` ``(n_w, 3)``,
    ``t`` ``(n_dirs,)``, result ``(n_w, n_dirs)``. numpy alone, and independent of the J0 form."""
    e1, e2 = _frame(axis)
    al = 2 * np.pi * np.arange(n_alpha) / n_alpha
    t = np.asarray(t, np.float64)
    s = np.sqrt(np.maximum(1 - t ** 2, 0))
    n = (t[:, None, None] * np.asarray(axis)[None, None, :]
         + s[:, None, None] * (np.cos(al)[None, :, None] * e1[None, None, :]
                               + np.sin(al)[None, :, None] * e2[None, None, :]))
    return np.exp(1j * np.einsum("daq,wq->daw", n, M)).mean(axis=1).T


def _quad_read(M, axis, dirs, density, n_t=64, n_phi=128, n_alpha=64, n_w=8):
    """``f_w(n) = int p(u) K_w(n . u) du`` by dense quadrature over ``u`` (the sphere rule) with the kernel
    by azimuth quadrature: ``M`` ``(n_w, 3)``, ``density(u)`` the density at ``(n_q, 3)`` nodes, result
    ``(n_w, n_dirs)`` for the first ``n_w`` walkers."""
    u, wq = _sphere_rule(n_t, n_phi)
    p = np.asarray(density(u), np.float64)
    out = np.zeros((n_w, dirs.shape[0]), complex)
    Ms = M[:n_w]
    for i in range(0, u.shape[0], 1024):
        t = np.clip(dirs @ u[i:i + 1024].T, -1, 1)          # (n_dirs, n_c)
        for j in range(t.shape[1]):
            out += wq[i + j] * p[i + j] * _kernel_quad(Ms, t[:, j], axis, n_alpha)
    return out


def _project(density, lmax, n_t=200, n_phi=400):
    """SH coefficients of a density, by quadrature projection, normalised to unit integral."""
    u, wq = _sphere_rule(n_t, n_phi)
    p = np.asarray(density(u), np.float64)
    p = p / np.sum(wq * p)
    return (harmonics.real_sh(lmax, u) * (wq * p)[:, None]).sum(0)


def _measured_fod(kappa=6.0, lmax=16):
    """A measured FOD: a smooth density projected onto SH by quadrature (numpy alone)."""
    return FOD.native(_project(lambda u: np.exp(kappa * (u @ MU) ** 2), lmax),
                      source="quadrature projection of a smooth density")


# ---------------------------------------------------------------- the kernel's coefficients

def test_kernel_coeffs_reconstruct_the_kernel():
    """``sum_l kappa_l P_l(t)`` is the kernel itself, against dense azimuth quadrature, at every ``t`` --
    including ``M = 0`` (the kernel is 1) and an oblique axis."""
    rng = np.random.default_rng(5)
    for axis in (np.array([0.0, 0.0, 1.0]), np.array([2.0, -1.0, 2.0]) / 3.0):
        for radius in (0.0, 1e-8, 0.5, 3.0, 12.0, 40.0):
            M = rng.normal(size=(4, 3))
            M = M / np.linalg.norm(M, axis=1, keepdims=True) * radius
            lmax = int(4 * radius) + 40
            kap = odfm.kernel_coeffs(M, axis, lmax)
            assert kap.shape == (lmax + 1, 4)
            t = np.linspace(-1, 1, 41)
            series = np.stack([sum(kap[l, w] * np.polynomial.legendre.Legendre.basis(l)(t)
                                   for l in range(lmax + 1)) for w in range(4)])
            want = _kernel_quad(M, t, axis, n_alpha=256)
            assert np.max(np.abs(series - want)) < 1e-12, (axis, radius)
    zero = odfm.kernel_coeffs(np.zeros((2, 3)), np.array([0.0, 0.0, 1.0]), 6)
    assert zero[0].tolist() == [1.0, 1.0] and np.all(zero[1:] == 0)


def test_kernel_coeffs_match_gauss_legendre_projection():
    """``kappa_l = (2l + 1)/2 int K(t) P_l(t) dt`` with ``K`` from the azimuth quadrature: the closed form
    against a direct projection, order by order."""
    rng = np.random.default_rng(6)
    axis = np.array([0.0, 0.0, 1.0])
    M = rng.normal(size=(3, 3)) * 4.0
    lmax = 24
    x, wx = np.polynomial.legendre.leggauss(160)
    K = _kernel_quad(M, x, axis, n_alpha=256)                     # (n_w, n_q)
    kap = odfm.kernel_coeffs(M, axis, lmax)
    for l in range(0, lmax + 1, 2):
        P = np.polynomial.legendre.Legendre.basis(l)(x)
        want = (2 * l + 1) / 2 * (K * (wx * P)[None, :]).sum(axis=1)
        assert np.max(np.abs(kap[l] - want)) < 1e-10, l


def test_kernel_coeffs_refusals():
    z = np.array([0.0, 0.0, 1.0])
    for bad in (np.zeros((4, 2)), np.zeros((4, 3), int), np.array([[np.nan, 0, 0]]), np.array([[0, np.inf, 0]])):
        with pytest.raises(ValueError, match="phase vectors"):
            odfm.kernel_coeffs(bad, z, 4)
    for bad in ((0, 0, 2.0), (1, 0), (np.nan, 0, 1)):
        with pytest.raises(ValueError, match="unit 3-vector"):
            odfm.kernel_coeffs(np.zeros(3), bad, 4)
    with pytest.raises(ValueError, match="lmax"):
        odfm.kernel_coeffs(np.zeros(3), z, -1)


# ---------------------------------------------------------------- the powder limit, exactly

def test_the_isotropic_odf_gives_the_powder_read(cylinder):
    """Watson ``kappa = 0`` is the uniform density: the read is each walker's ``full_orbit`` exactly, at
    every encoding direction, and the adaptive order stops at 0 with a zero bound."""
    pack, axis = cylinder
    dirs = _dirs()
    b = [1e9, 3e9]
    r = odfm.odf_read(pack, _build, b, dirs, FOD.isotropic(8), axis=axis, trunc_tol=1e-12, K=pack.K)
    w, ew, M = orbit.phase_vectors(pack, _build, b, K=pack.K)
    assert r.l_max == 0 and np.all(r.bound == 0) and np.all(r.walker_bound == 0)
    for k in range(len(b)):
        full = orbit.full_orbit(M[:, k, :])
        assert np.max(np.abs(r.per_walker[:, k, :] - full[:, None])) < 1e-12
        assert np.max(np.abs(r.value[k] - (ew * full).sum() / w.sum())) < 1e-12
    r0 = odfm.odf_read(pack, _build, b[:1], dirs, FOD.isotropic(0), axis=axis, trunc_tol=1e-12, K=pack.K)
    w0, ew0, M0 = orbit.phase_vectors(pack, _build, b[:1], K=pack.K)     # its own ladder: one time grid per call
    assert np.max(np.abs(r0.per_walker[:, 0, :] - orbit.full_orbit(M0[:, 0, :])[:, None])) < 1e-12


# ---------------------------------------------------------------- dense orientation quadrature

def test_a_measured_fod_matches_dense_orientation_quadrature(cylinder):
    """A measured FOD (a smooth density projected onto SH): the read against dense quadrature of the
    band-limited density it represents, per walker, numpy alone."""
    pack, axis = cylinder
    dirs = _dirs()
    fod = _measured_fod()
    b = [3e9]
    r = odfm.odf_read(pack, _build, b, dirs, fod, axis=axis, trunc_tol=1e-12, K=pack.K)
    w, ew, M = orbit.phase_vectors(pack, _build, b, K=pack.K)
    q = _quad_read(M[:, 0, :], axis, dirs, lambda u: harmonics.real_sh(fod.lmax, u) @ fod.coeffs)
    assert np.max(np.abs(r.per_walker[:8, 0, :] - q)) < 1e-10
    # the ensemble value and its error bar are formed from the per-walker values
    value, se, _ = orbit.ensemble_read(w, ew, r.per_walker[:, 0, :])
    assert np.max(np.abs(r.value[0] - value)) < 1e-15 and np.max(np.abs(r.se[0] - se)) < 1e-15


def test_the_adaptive_l_max_is_the_one_the_bound_requires(cylinder):
    """The bound re-derived here from its stated formula -- dropping the orders above ``L`` moves walker
    ``w``'s read by at most ``sum_{l>L} sqrt(4 pi/(2l+1)) |kappa_l| ||p_l||_2`` (Cauchy--Schwarz and the
    addition theorem), the ensemble value by the ``|ew|``-weighted mean of those -- names the same ``l_max``
    the read chose, the returned bound meets ``trunc_tol``, and the read sits within its own per-walker
    bound of the quadrature oracle. A truncation below what the bound requires fails here."""
    pack, axis = cylinder
    dirs = _dirs()
    fod = _measured_fod()
    for b, trunc_tol in ((3e9, 1e-6), (1e10, 1e-6), (3e9, 1e-2)):
        r = odfm.odf_read(pack, _build, [b], dirs, fod, axis=axis, trunc_tol=trunc_tol, K=pack.K)
        w, ew, M = orbit.phase_vectors(pack, _build, [b], K=pack.K)
        ew = np.broadcast_to(np.asarray(ew)[:, None], (M.shape[0], 1))
        orders = np.arange(0, fod.lmax + 1, 2)
        kap = odfm.kernel_coeffs(M, axis, fod.lmax)[orders]
        p_norm = np.array([np.linalg.norm(fod.coeffs[harmonics.sh_block(int(l))]) for l in orders])
        tail = np.abs(kap) * (np.sqrt(4 * np.pi / (2 * orders + 1)) * p_norm)[:, None, None]
        cum = np.cumsum(tail[::-1], axis=0)[::-1]
        after = np.concatenate([cum[1:], np.zeros((1,) + tail.shape[1:])], axis=0)
        ens = np.einsum("wb,iwb->ib", np.abs(ew), after) / w.sum()
        ok = np.all(ens <= trunc_tol, axis=1)
        i_star = int(np.argmax(ok))
        required = int(orders[i_star])
        assert r.l_max == required
        if trunc_tol < 1e-3:
            assert required > 8                       # the bound genuinely needs orders a fixed l_max = 8 drops
        assert np.all(r.bound <= trunc_tol) and np.max(np.abs(r.bound - ens[i_star])) < 1e-15
        assert np.max(np.abs(r.walker_bound - after[i_star])) < 1e-15
        q = _quad_read(M[:, 0, :], axis, dirs, lambda u: harmonics.real_sh(fod.lmax, u) @ fod.coeffs)
        err = np.abs(r.per_walker[:8, 0, :] - q)
        assert np.max(err - r.walker_bound[:8, 0][:, None]) < 1e-10
    # a looser tolerance never needs a higher order
    loose = odfm.odf_read(pack, _build, [3e9], dirs, fod, axis=axis, trunc_tol=1e-2, K=pack.K)
    tight = odfm.odf_read(pack, _build, [3e9], dirs, fod, axis=axis, trunc_tol=1e-12, K=pack.K)
    assert loose.l_max <= tight.l_max


# ---------------------------------------------------------------- refusals

def test_refusals(cylinder):
    pack, axis = cylinder
    dirs = _dirs()
    fod = FOD.isotropic(4)
    with pytest.raises(TypeError, match="FOD"):
        odfm.odf_read(pack, _build, [1e9], dirs, fod.coeffs, axis=axis, K=pack.K)
    with pytest.raises(ValueError, match="unit vectors"):
        odfm.odf_read(pack, _build, [1e9], dirs * 2, fod, axis=axis, K=pack.K)
    bad = dirs.copy(); bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        odfm.odf_read(pack, _build, [1e9], bad, fod, axis=axis, K=pack.K)
    with pytest.raises(ValueError, match="unit 3-vector"):
        odfm.odf_read(pack, _build, [1e9], dirs, fod, axis=(0, 0, 2), K=pack.K)
    for bad_tol in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="trunc_tol"):
            odfm.odf_read(pack, _build, [1e9], dirs, fod, axis=axis, trunc_tol=bad_tol, K=pack.K)
    nan_fod = FOD.native(np.full(6, np.nan))
    with pytest.raises(ValueError, match="not all finite"):
        odfm.odf_read(pack, _build, [1e9], dirs, nan_fod, axis=axis, K=pack.K)
    for bad_conf in (0.0, 1.0, 1.5, np.nan):
        with pytest.raises(ValueError, match="eb_conf"):
            odfm.odf_read(pack, _build, [1e9], dirs, fod, axis=axis, eb_conf=bad_conf, K=pack.K)


def test_the_empirical_bernstein_bound_refuses_a_density_that_breaks_its_precondition(cylinder):
    """``|f_w| <= 1`` holds for a non-negative density; a band-limited density that dips negative enough
    breaks it, and the bound is refused by name rather than returned."""
    pack, axis = cylinder
    dirs = _dirs()
    c = np.zeros(6)
    c[0] = 1.0 / (2 * np.sqrt(np.pi))
    c[1] = 3.0                                   # a large order-2 coefficient: the density goes negative
    fod = FOD.native(c)
    r = odfm.odf_read(pack, _build, [1e9], dirs, fod, axis=axis, trunc_tol=1e-12, K=pack.K)
    assert np.max(np.abs(r.per_walker)) > 1.0
    with pytest.raises(ValueError, match="modulus"):
        odfm.odf_read(pack, _build, [1e9], dirs, fod, axis=axis, trunc_tol=1e-12, K=pack.K, eb_conf=0.05)


def test_the_field_term_is_refused_by_the_same_name():
    """The dispersion changes the fibre's angle to B0, so a read carrying a susceptibility-field term is
    refused -- by :func:`orbit.phase_vectors`, the one mechanism, not a second one here."""
    raw = (DATA / "field.rpk").read_bytes()
    assert sha256(raw).hexdigest() == FIELD_SHA256
    pack = dr.read_rpk(DATA / "field.rpk", allow_uncertified=True)
    with pytest.raises(ValueError, match="susceptibility-field term"):
        odfm.odf_read(pack, _gre, [1e5], _dirs(), FOD.isotropic(4), axis=np.array([0.0, 0.0, 1.0]),
                      tissue=dr.Tissue(chi_iso=-1e-7), scanner=3.0, K=pack.K)


# ---------------------------------------------------------------- the shared error-bar helper

def test_ensemble_read_forms_the_value_and_its_error_bars():
    rng = np.random.default_rng(9)
    w = np.full(50, 2.0)
    ew = rng.uniform(0.5, 1.5, 50)
    z = rng.normal(size=50) + 1j * rng.normal(size=50)
    value, se, eb = orbit.ensemble_read(w, ew, z)
    assert eb is None
    want = (ew * z).sum() / w.sum()
    assert abs(value - want) < 1e-15
    assert abs(se - np.sqrt((np.abs(ew * (z - want)) ** 2).sum()) / w.sum()) < 1e-15
    # uniform weights: the value is the plain mean and the SE its root-summed deviation
    value, se, _ = orbit.ensemble_read(np.ones(50), np.ones(50), z)
    assert abs(value - z.mean()) < 1e-15
    assert abs(se - np.sqrt((np.abs(z - z.mean()) ** 2).sum()) / 50) < 1e-15
    # a constant read has no sampling error, and the bound is its range term alone
    value, se, eb = orbit.ensemble_read(np.ones(50), np.ones(50), np.full(50, 0.3 + 0.1j), eb_conf=0.05)
    assert se < 1e-15
    log = np.log(2 / 0.05)
    assert abs(eb - np.hypot(1, 1) * 2 * 7 * log / (3 * 49)) < 1e-15


def test_ensemble_read_refusals():
    z = np.zeros(4)
    with pytest.raises(ValueError, match="lead with the"):
        orbit.ensemble_read(np.ones(3), np.ones(3), z)
    with pytest.raises(ValueError, match="spin weights"):
        orbit.ensemble_read(np.zeros(4), np.ones(4), z)
    with pytest.raises(ValueError, match="broadcast"):
        orbit.ensemble_read(np.ones(4), np.ones((4, 2)), np.zeros((4, 3)))
    with pytest.raises(ValueError, match="modulus"):
        orbit.ensemble_read(np.ones(4), np.ones(4), np.full(4, 1.5), eb_conf=0.05)
    with pytest.raises(ValueError, match="at least two walkers"):
        orbit.ensemble_read(np.ones(1), np.ones(1), np.zeros(1), eb_conf=0.05)


# ---------------------------------------------------------------- Watson and Bingham (scipy: the extras lane)

def test_watson_kappa_zero_is_the_powder_read(cylinder):
    pytest.importorskip("scipy")
    pack, axis = cylinder
    dirs = _dirs()
    fod = FOD.watson(0.0, MU, lmax=8)
    assert np.array_equal(fod.coeffs, FOD.isotropic(8).coeffs)
    r = odfm.odf_read(pack, _build, [1e9], dirs, fod, axis=axis, trunc_tol=1e-12, K=pack.K)
    w, ew, M = orbit.phase_vectors(pack, _build, [1e9], K=pack.K)
    assert np.max(np.abs(r.per_walker[:, 0, :] - orbit.full_orbit(M[:, 0, :])[:, None])) < 1e-12


def _watson_quadrature(M, axis, dirs, mu, kappa, n_t=200, n_phi=128, n_w=8):
    """``E_{u~Watson(mu, kappa)}[K_w(n . u)]`` by the factorised rule: Gauss--Legendre in ``t = u . mu``
    with the Watson weight ``exp(kappa t^2)``, trapezoid in the azimuth about ``mu``, the kernel by its J0
    form. The TRUE density, not its SH band."""
    pytest.importorskip("scipy")
    x, wx = np.polynomial.legendre.leggauss(n_t)
    wq = wx * np.exp(kappa * x ** 2)
    wq = wq / wq.sum()
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    e1, e2 = _frame(mu)
    out = np.zeros((n_w, dirs.shape[0]), complex)
    Ms = M[:n_w]
    for i in range(n_t):
        u = x[i] * mu + np.sqrt(1 - x[i] ** 2) * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
        t = np.clip(dirs @ u.T, -1, 1)
        E = orbit.axial_orbit(Ms[:, None, None, :], np.arccos(t)[None, :, :], axis=axis)
        out += wq[i] * E.mean(axis=-1)
    return out


def test_watson_intermediate_kappa_matches_dense_orientation_quadrature(cylinder):
    """The intermediate oracle: a Watson at ``kappa = 3`` (whose SH band at ``lmax = 16`` is the
    density to 1e-9) against dense quadrature of the true density, per walker."""
    pytest.importorskip("scipy")
    pack, axis = cylinder
    dirs = _dirs()
    fod = FOD.watson(3.0, MU, lmax=16)
    r = odfm.odf_read(pack, _build, [3e9], dirs, fod, axis=axis, trunc_tol=1e-12, K=pack.K)
    w, ew, M = orbit.phase_vectors(pack, _build, [3e9], K=pack.K)
    q = _watson_quadrature(M[:, 0, :], axis, dirs, MU, 3.0)
    assert np.max(np.abs(r.per_walker[:8, 0, :] - q)) < 1e-9


def test_watson_kappa_to_infinity_gives_the_undispersed_read(cylinder):
    """As ``kappa`` grows the read approaches the undispersed read -- the kernel at the angle between the
    encoding direction and the mean axis; an axis density sees its antipodal part, ``Re axial_orbit`` for
    real phase vectors. The gap is bounded by the kernel's even tail beyond the ODF's band plus
    ``sum_l |kappa_l| |r_l(kappa) - 1|`` over the band, both computed here; the error must sit within it
    and shrink as ``kappa`` grows."""
    pytest.importorskip("scipy")
    from dmipy_analytic.orientation import watson_zonal_ratios
    pack, axis = cylinder
    dirs = _dirs()
    b = [1e8]                                       # small |M|: the kernel's tail beyond l = 48 is nil
    w, ew, M = orbit.phase_vectors(pack, _build, b, K=pack.K)
    t = np.clip(dirs @ MU, -1, 1)
    target = np.real(orbit.axial_orbit(M[:, 0, :][:, None, :], np.arccos(t)[None, :], axis=axis))
    lmax = 48
    kap_hi = odfm.kernel_coeffs(M, axis, 4 * int(np.ceil(np.linalg.norm(M, axis=-1).max())) + 80)
    tail = np.max(np.sum(np.abs(kap_hi[lmax + 2::2]), axis=0))     # even orders beyond the band, |P_l| <= 1
    errs = []
    for kappa in (1e3, 1e5, 1e6):
        fod = FOD.watson(kappa, MU, lmax=lmax)
        r = odfm.odf_read(pack, _build, b, dirs, fod, axis=axis, trunc_tol=1e-12, K=pack.K)
        kap = odfm.kernel_coeffs(M, axis, lmax)
        r_zonal = watson_zonal_ratios(kappa, lmax)
        r_per = np.zeros(lmax + 1)
        for l in range(0, lmax + 1, 2):
            r_per[l] = r_zonal[l // 2]
        gap = np.max(np.sum(np.abs(kap[::2]) * np.abs(r_per[::2].reshape(-1, 1, 1) - 1.0), axis=0))
        bound = float(r.bound.max()) + tail + gap + 1e-12
        err = float(np.max(np.abs(r.per_walker[:, 0, :] - target)))
        assert err <= bound, (kappa, err, bound)
        errs.append(err)
    assert errs[0] > errs[1] > errs[2]              # the approach is monotone in kappa
    assert errs[-1] < 1e-4


def test_bingham_matches_dense_orientation_quadrature(cylinder):
    pytest.importorskip("scipy")
    pack, axis = cylinder
    dirs = _dirs()
    e1, e2 = _frame(MU)
    frame = np.stack([e1, e2, MU], axis=1)
    k1, k2 = 2.0, 8.0
    fod = FOD.bingham(frame, (k1, k2), lmax=16)
    r = odfm.odf_read(pack, _build, [1e9], dirs, fod, axis=axis, trunc_tol=1e-12, K=pack.K)
    w, ew, M = orbit.phase_vectors(pack, _build, [1e9], K=pack.K)
    u, wq = _sphere_rule(200, 128)
    p = np.exp(-k1 * (u @ e1) ** 2 - k2 * (u @ e2) ** 2)
    p = p / np.sum(wq * p)
    q = np.zeros((8, dirs.shape[0], u.shape[0]), complex)
    Ms = M[:8, 0, :]
    for i in range(0, u.shape[0], 2048):
        t = np.clip(dirs @ u[i:i + 2048].T, -1, 1)
        E = orbit.axial_orbit(Ms[:, None, None, :], np.arccos(t)[None, :, :], axis=axis)
        q[:, :, i:i + 2048] = (wq[i:i + 2048] * p[i:i + 2048])[None, None, :] * E
    q = q.sum(axis=-1)
    assert np.max(np.abs(r.per_walker[:8, 0, :] - q)) < 1e-9


def test_bingham_equal_concentrations_are_the_watson_and_its_refusals(cylinder):
    pytest.importorskip("scipy")
    e1, e2 = _frame(MU)
    frame = np.stack([e1, e2, MU], axis=1)
    a = FOD.bingham(frame, (5.0, 5.0), lmax=16)
    b = FOD.watson(5.0, MU, lmax=16)
    assert np.max(np.abs(a.coeffs - b.coeffs)) < 1e-10
    with pytest.raises(ValueError, match="rotation"):
        FOD.bingham(np.diag([1.0, 1.0, 2.0]), (1.0, 2.0))
    with pytest.raises(ValueError, match="non-negative"):
        FOD.bingham(frame, (-1.0, 2.0))


def test_watson_small_kappa_matches_dense_orientation_quadrature(cylinder):
    """A Watson at ``kappa = 0.01``: nearly isotropic, but its order-8 ratio is 4.9e-13, and the analytic
    library's recurrence returns 9.7e-6 there -- seven orders off -- which moved the read by ~6e-7 at
    b = 3e9. This package's own Watson evaluation must match dense quadrature of the true density."""
    pytest.importorskip("scipy")
    pack, axis = cylinder
    dirs = _dirs()
    fod = FOD.watson(0.01, MU, lmax=8)
    r = odfm.odf_read(pack, _build, [3e9], dirs, fod, axis=axis, trunc_tol=1e-12, K=pack.K)
    w, ew, M = orbit.phase_vectors(pack, _build, [3e9], K=pack.K)
    q = _watson_quadrature(M[:, 0, :], axis, dirs, MU, 0.01)
    assert np.max(np.abs(r.per_walker[:8, 0, :] - q)) < 1e-9


# ---------------------------------------------------------------- the free-axial kernel inside the orientation average

@pytest.fixture(scope="module")
def free_axial_cylinder():
    directory = DATA / "free_axial"
    digest, filename = (directory / "SHA256SUMS").read_text().split()
    path = directory / filename
    assert sha256(path.read_bytes()).hexdigest() == digest
    return dr.read_rpk(path, allow_uncertified=True)


def _free_axial_sequence(tilt=0, lobes=5, amplitude=0.3):
    from dmipy_replay.sequences.assemble import trapezoid_train

    span = {1: 0.030, 5: 0.060}[lobes]
    dt = 0.0005
    train = trapezoid_train(lobes, span / lobes, 0.0015, dt)
    profile = amplitude * np.r_[train, np.zeros(round(0.010 / dt)), -train, 0.0]
    angle = np.deg2rad(tilt)
    direction = np.array([np.cos(angle), 0.0, np.sin(angle)])
    return dr.ScannerSequence(G=(profile[:, None] * direction)[None], dt=dt, family="gre")


def _matrix_free_axial(pack, seq, t):
    from dmipy_analytic.constants import GAMMA
    from dmipy_analytic.restricted.matrix_method import matrix_restricted_batch

    g = np.linalg.norm(seq.G_eff[0, :seq.echo_idx], axis=1).astype(float)
    g = np.copysign(g, seq.G_eff[0, :seq.echo_idx, 0])
    q = np.r_[0.0, np.cumsum(g) * (GAMMA * seq.dt)]
    b = (seq.dt / 3) * np.sum(q[:-1] ** 2 + q[:-1] * q[1:] + q[1:] ** 2)
    D = pack.diffusivity
    diameter = 2 * pack.meta["substrate"]["walls"][0]["surface"]["radius"]
    across = np.sqrt(1 - t**2)[:, None] * g
    # Refine the propagation grid without changing the held gradient.
    subdivisions = 8
    restricted = matrix_restricted_batch("cylinder", np.repeat(across, subdivisions, axis=1),
                                         seq.dt / subdivisions, D, diameter, n_modes=(6, 5))
    return np.exp(-b * D * t**2) * restricted


def _uneven_oblique():
    """A balanced waveform whose lobes are NOT mirror images -- 0.3 T/m held for 10 samples against
    -0.2 T/m held for 15, which balances in exact arithmetic -- in an oblique direction. The stored
    samples round, so the net moment at the readout is the waveform's own rounding, not zero."""
    direction = np.array([0.3, -0.5, 0.8])
    direction = direction / np.linalg.norm(direction)
    profile = np.concatenate([np.full(10, 0.3), np.zeros(5), np.full(15, -0.2), np.zeros(1)])
    G = (profile[:, None] * direction[None, :]).astype(np.float32)
    return dr.ScannerSequence(G=G[None], dt=0.0005, family="gre")


@pytest.mark.parametrize("estimator", ["axial-orbit", "odf"])
def test_free_axial_balance_limit_follows_the_gradient_type(free_axial_cylinder, estimator, monkeypatch):
    """Uneven lobes in an oblique direction -- 0.3 T/m held for 10 samples against -0.2 T/m held for 15,
    which balances in exact arithmetic -- read at one pose and over a distribution. A ScannerSequence
    stores its gradient as float32 (scanner_sequence.py), so the waveform's own type is single precision:
    its stored samples round and the net moment is that rounding -- above the old fixed 1e-12 of the
    summed magnitude, which refuses this sound waveform (shown here by pinning the limit back to 1e-12),
    and below the limit that follows the gradient's type, which serves it."""
    from dmipy_replay.acquisition.scanner_sequence import balance_rtol

    pack = free_axial_cylinder
    seq = _uneven_oblique()
    assert seq.G.dtype == np.float32
    z = np.asarray(seq.G, np.float64)[0, :seq.echo_idx, 2]
    rel = abs(z.sum()) / np.abs(z).sum()
    assert 1e-12 < rel < balance_rtol(seq.G.dtype, seq.G.shape[1])
    orientation = FOD.isotropic() if estimator == "odf" else None
    read = dict(estimator=estimator, orientation=orientation, axial_diffusion="free", tol=None)
    monkeypatch.setattr(orbit, "balance_rtol", lambda dt, n: 1e-12)
    with pytest.raises(ValueError, match="must balance at the readout"):
        pack.replay(seq, **read)          # the old fixed limit refuses this sound waveform
    monkeypatch.undo()
    got = pack.replay(seq, **read)
    assert got.estimator == estimator
    assert np.all(np.isfinite(np.asarray(got)))


def test_the_balance_limit_follows_the_precision_and_the_length():
    """The one place the limit is stated (:func:`balance_rtol`): it follows the gradient's dtype -- single
    precision looser, double tighter by six orders, a non-floating dtype judged at double -- and the row's
    length, the rounding adding up as its square root."""
    from dmipy_replay.acquisition.scanner_sequence import balance_rtol

    f32, f64 = np.float32, np.float64
    assert balance_rtol(f32, 400) == pytest.approx(2 * balance_rtol(f32, 100), rel=1e-12)
    assert balance_rtol(f64, 200) < 1e-13 < balance_rtol(f32, 200) / 1e6
    assert balance_rtol(np.int32, 200) == balance_rtol(f64, 200)
    assert balance_rtol(f32, 200) == pytest.approx(4 * np.finfo(f32).eps * np.sqrt(200), rel=1e-12)


# ---------------------------------------------------------------- the plants the first round missed

def _bound_setup():
    """The synthetic free-axial read the bound plants are checked on: three walkers (radius and exponent
    per walker), one oblique direction, a near-delta Watson density (no scipy: the large-kappa
    constructor is the analytic limit)."""
    radius = np.array([[0.0], [4.1], [17.0]])
    exponent = np.array([[3.7], [5.1], [0.2]])
    lmax = 36
    fod = FOD.watson(1e12, lmax=lmax)
    M = np.stack((radius, np.zeros_like(radius), np.zeros_like(radius)), axis=-1)
    directions = np.array([[0.6, 0.0, 0.8]])
    return radius, exponent, lmax, fod, M, directions, np.ones(3), np.ones(3)


def _allowance_parts(radius, exponent, fod, w, ew, trunc_tol):
    """The projection allowance re-derived from the stated formula, and the projection tolerance and
    degree the read chooses: over the ODF's whole band, ``sum_l 8 (2l+1) H_w 2^-d sqrt(4 pi/(2l+1))
    ||p_l||_2`` with ``H_w = exp(9 A/16 + 3 r/4)`` and ``d = 2n - 1 - l_odf`` the degree the ``n``-node
    projection integrates exactly."""
    l_odf = int(fod.lmax)
    orders = np.arange(0, l_odf + 1, 2)
    c = np.asarray(fod.coeffs, np.float64).reshape(-1)
    p_norm = np.array([np.linalg.norm(c[harmonics.sh_block(int(l))]) for l in orders])
    scale = np.sqrt(odfm.funk_hecke_scale(orders)) * p_norm
    r = np.asarray(radius, np.float64).ravel()
    A = np.asarray(exponent, np.float64).ravel()
    log_H = (9.0 / 16.0) * A + (3.0 / 4.0) * r
    ew2 = np.broadcast_to(np.asarray(ew, np.float64).reshape(-1, 1), (r.size, 1))
    weight_ratio = float(np.abs(ew2).sum(axis=0).max()) / float(np.asarray(w, np.float64).sum())
    projection_scale = float((2 * orders + 1) @ scale) * weight_ratio
    projection_tol = min(1e-14, trunc_tol / (2 * max(projection_scale, 1.0)))
    target = (np.log(8.0) + log_H.max() - np.log(projection_tol)) / np.log(2.0)
    n = 2 * int(np.ceil((target + l_odf + 1) / 4))
    degree = 2 * n - 1 - l_odf
    allowance = 8.0 * 2.0 ** (-degree) * np.exp(log_H) * float((2 * orders + 1) @ scale)
    return allowance.reshape(np.asarray(radius).shape), projection_tol, scale, orders


def test_free_axial_bound_adds_the_projection_allowance():
    """Plant: the error allowance not added to the returned bound. The returned per-walker bound is the
    coefficient tail beyond the chosen order PLUS the projection allowance over the ODF's whole band;
    re-derived here from the stated formulas, the added part must equal the allowance -- dropping it from
    the returned bound fails here."""
    radius, exponent, lmax, fod, M, directions, w, ew = _bound_setup()
    trunc_tol = 1e-5
    axis = np.array([0.0, 0.0, 1.0])
    factors, bound, walker_bound, order = odfm._odf_factors(
        M, axis, directions, fod.coeffs, lmax, w, ew, trunc_tol, axial_exponent=exponent)
    allowance, projection_tol, scale, orders = _allowance_parts(radius, exponent, fod, w, ew, trunc_tol)
    assert np.max(np.abs(allowance)) > 1e-15        # the allowance is really there to be added
    radius_read = np.linalg.norm(np.cross(M, axis), axis=-1)
    coeffs, _error = odfm._free_axial_coeffs(radius_read, exponent, lmax, projection_tol)
    tail = np.abs(coeffs[::2]) * scale[:, None, None]
    cum = np.cumsum(tail[::-1], axis=0)[::-1]
    after = np.concatenate([cum[1:], np.zeros((1,) + tail.shape[1:])], axis=0)
    i_star = int(np.flatnonzero(orders == order)[0])
    added = walker_bound - after[i_star]
    assert np.allclose(added, allowance, rtol=1e-6, atol=1e-18)


def test_free_axial_allowance_matches_its_stated_formula():
    """Plant: the allowance a thousand times too small. The per-order projection error
    :func:`_free_axial_coeffs` returns is the docstring's ``8 (2l+1) H_w 2^-d`` with
    ``H_w = exp(9A/16 + 3r/4)`` and ``d`` the projection degree; re-derived here at a stated projection
    tolerance, the returned error must equal it order by order."""
    radius, exponent, lmax, fod, M, directions, w, ew = _bound_setup()
    projection_tol = 1e-14
    coeffs, error = odfm._free_axial_coeffs(radius, exponent, lmax, projection_tol)
    r = np.asarray(radius, np.float64).ravel()
    A = np.asarray(exponent, np.float64).ravel()
    log_H = (9.0 / 16.0) * A + (3.0 / 4.0) * r
    target = (np.log(8.0) + log_H.max() - np.log(projection_tol)) / np.log(2.0)
    n = 2 * int(np.ceil((target + lmax + 1) / 4))
    degree = 2 * n - 1 - lmax
    orders = np.arange(0, lmax + 1, 2)
    want = np.zeros_like(error)
    want[::2] = ((2 * orders + 1)[:, None, None] * 8.0 * 2.0 ** (-degree)
                 * np.exp(log_H).reshape(1, *np.asarray(radius).shape))
    assert np.all(error[1::2] == 0)
    assert np.allclose(error, want, rtol=1e-12, atol=0.0)
    assert np.max(np.abs(error)) > 0


def _unbalanced_oblique():
    """A collinear oblique waveform with a small but real net moment at the readout: 1e-4 T/m held for one
    sample on top of balanced lobes -- about 2e-5 of the summed magnitude, above any storage rounding and
    below the sequence's own coarser unbalanced gate."""
    direction = np.array([0.3, -0.5, 0.8])
    direction = direction / np.linalg.norm(direction)
    profile = np.concatenate([np.full(10, 0.3), np.zeros(5), np.full(15, -0.2),
                              np.full(1, 1e-4), np.zeros(1)])
    G = (profile[:, None] * direction[None, :]).astype(np.float32)
    return dr.ScannerSequence(G=G[None], dt=0.0005, family="gre")


@pytest.mark.parametrize("estimator", ["axial-orbit", "odf"])
def test_free_axial_refuses_a_gradient_that_does_not_balance(free_axial_cylinder, estimator):
    """Plant: a gradient that does not balance. Its net moment is orders above the rounding any storage
    type keeps, so it is refused by name at both estimators -- removing the balance check serves it and
    fails here."""
    from dmipy_replay.acquisition.scanner_sequence import balance_rtol

    pack = free_axial_cylinder
    seq = _unbalanced_oblique()
    assert not seq.unbalanced                       # below the sequence's own coarser gate
    z = np.asarray(seq.G, np.float64)[0, :seq.echo_idx, 2]
    assert abs(z.sum()) / np.abs(z).sum() > balance_rtol(seq.G.dtype, seq.G.shape[1])
    orientation = FOD.isotropic() if estimator == "odf" else None
    with pytest.raises(ValueError, match="must balance at the readout"):
        pack.replay(seq, estimator=estimator, orientation=orientation, axial_diffusion="free", tol=None)


@pytest.mark.parametrize("estimator", ["axial-orbit", "odf"])
def test_free_axial_refuses_a_gradient_at_the_readout(free_axial_cylinder, estimator):
    """Plant: a gradient after the readout. A nonzero gradient AT the readout sample (the sequence ends
    at its readout) is refused by name -- removing the check serves it and fails here -- while a gradient
    played after a readout that ends earlier counts for nothing: the read is bit for bit the read of the
    same waveform with a zero tail."""
    pack = free_axial_cylinder
    direction = np.array([0.3, -0.5, 0.8])
    direction = direction / np.linalg.norm(direction)
    lobes = np.concatenate([np.full(10, 0.3), np.zeros(5), np.full(15, -0.2)])   # balances at sample 30
    at = np.concatenate([lobes, np.full(1, 0.05)])
    seq_at = dr.ScannerSequence(G=(at[:, None] * direction[None, :]).astype(np.float32)[None],
                                dt=0.0005, family="gre")
    orientation = FOD.isotropic() if estimator == "odf" else None
    read = dict(estimator=estimator, orientation=orientation, axial_diffusion="free", tol=None)
    with pytest.raises(ValueError, match="zero gradient at and after the readout"):
        pack.replay(seq_at, **read)
    # a tail played past an earlier readout changes nothing
    cut = np.concatenate([lobes, np.zeros(5)])
    tail = np.concatenate([lobes, np.full(5, 0.05)])
    seq_cut = dr.ScannerSequence(G=(cut[:, None] * direction[None, :]).astype(np.float32)[None],
                                 dt=0.0005, family="gre", readout=(30,))
    seq_tail = dr.ScannerSequence(G=(tail[:, None] * direction[None, :]).astype(np.float32)[None],
                                  dt=0.0005, family="gre", readout=(30,))
    np.testing.assert_array_equal(np.asarray(pack.replay(seq_tail, **read)),
                                  np.asarray(pack.replay(seq_cut, **read)))


@pytest.mark.parametrize(("tilt", "lobes"), [(0, 1), (0, 5), (1, 5), (10, 5)])
def test_free_axial_orbit_matches_matrix_method(free_axial_cylinder, tilt, lobes):
    pytest.importorskip("scipy")
    pack = free_axial_cylinder
    seq = _free_axial_sequence(tilt, lobes)
    got = pack.replay(seq, estimator="axial-orbit", axial_diffusion="free", tol=None)
    exact, = _matrix_free_axial(pack, seq, np.array([np.sin(np.deg2rad(tilt))]))
    print(f"tilt={tilt}, lobes={lobes}: matrix={exact:.6f}, read={got[0]:.6f}, SE={got.se[0]:.6f}")
    assert got.estimator == "axial-orbit"
    # Allow for four sampling errors and the finite physics step and temporal bands of the fixture.
    assert abs(got[0] - exact) < 4 * got.se[0] + 0.002


def test_free_axial_orbit_se_scales_with_the_free_factor(free_axial_cylinder):
    pack = free_axial_cylinder
    angle = np.deg2rad(10)
    read = dict(estimator="axial-orbit", axial_diffusion="free", tol=None)
    tilted = pack.replay(_free_axial_sequence(10), **read)
    across = pack.replay(_free_axial_sequence(), **read)
    transverse = pack.replay(_free_axial_sequence(amplitude=0.3 * np.cos(angle)), **read)
    along = pack.replay(_free_axial_sequence(90, amplitude=0.3 * np.sin(angle)), **read)
    np.testing.assert_allclose(tilted, transverse * along, rtol=2e-6)
    np.testing.assert_allclose(tilted.se, transverse.se * along, rtol=2e-6)
    assert tilted.se[0] <= (across.se * along)[0]


@pytest.mark.parametrize("kappa", [8, 16])
def test_free_axial_watson_matches_matrix_method(free_axial_cylinder, kappa):
    pytest.importorskip("scipy")
    pack = free_axial_cylinder
    seq = _free_axial_sequence()
    got = pack.replay(seq, orientation=FOD.watson(kappa, lmax=36), estimator="odf", axial_diffusion="free", tol=None)
    # Integrate the matrix signal at each cosine to the gradient. The
    # Watson pole lies perpendicular to the gradient.
    t, w = np.polynomial.legendre.leggauss(64)
    t, w = t[32:], w[32:]
    phi = 2 * np.pi * np.arange(128) / 128
    density = np.exp(kappa * ((1 - t[:, None] ** 2) * np.cos(phi) ** 2 - 1)).mean(axis=1)
    w *= density
    exact = w @ _matrix_free_axial(pack, seq, t) / w.sum()
    print(f"Watson {kappa}: matrix={exact:.6f}, read={got[0]:.6f}, SE={got.se[0]:.6f}")
    assert got.estimator == "odf"
    assert abs(got[0] - exact) < 4 * got.se[0] + 0.002


def test_free_axial_watson_limit_matches_one_pose(free_axial_cylinder):
    pack = free_axial_cylinder
    seq = _free_axial_sequence(10)
    point = pack.replay(seq, estimator="axial-orbit", axial_diffusion="free", tol=None)
    dispersed = pack.replay(seq, orientation=FOD.watson(1e12, lmax=80), estimator="odf",
                           axial_diffusion="free", tol=None)
    np.testing.assert_allclose(dispersed, point, atol=1e-8, rtol=0)


@pytest.mark.parametrize("estimator", ["axial-orbit", "odf"])
def test_free_axial_similarity_views_follow_the_changed_clock(free_axial_cylinder, estimator):
    pack = free_axial_cylinder
    ratio = 4.0 / 3.7
    clock = 1 / ratio**2
    view = pack.at_length_scale(ratio).at_diffusivity(pack.diffusivity)
    seq = _free_axial_sequence(10)
    mapped = dr.ScannerSequence(G=(ratio / clock) * seq.G, dt=clock * seq.dt, family="gre")
    orientation = FOD.isotropic() if estimator == "odf" else None
    read = dict(estimator=estimator, orientation=orientation, axial_diffusion="free", tol=None)
    got = view.replay(seq, **read)
    expected = pack.replay(mapped, **read)
    np.testing.assert_allclose(got, expected, atol=2e-7, rtol=0)
    np.testing.assert_allclose(got.se, expected.se, atol=2e-8, rtol=0)


def test_free_axial_kernel_has_zero_odd_orders_and_preserves_the_tail_bound():
    radius = np.array([[0.0], [4.1], [17.0]])
    exponent = np.array([[3.7], [5.1], [0.2]])
    lmax = 36
    coeffs, errors = odfm._free_axial_coeffs(radius, exponent, lmax, 1e-14)
    assert np.all(coeffs[1::2] == 0)
    t, w = np.polynomial.legendre.leggauss(128)
    phi = 2 * np.pi * np.arange(128) / 128
    samples = np.cos(radius * np.sqrt(1 - t**2) * np.cos(phi[:, None, None])).mean(axis=0)
    kernel = samples * np.exp(-exponent * t**2)
    for l in range(0, lmax + 1, 2):
        basis = np.polynomial.legendre.Legendre.basis(l)(t)
        exact = (2 * l + 1) / 2 * (kernel @ (w * basis))
        # J0 and the independent quadrature both round before coefficient normalization.
        roundoff = (2 * l + 1) * 2e-14
        assert np.all(np.abs(exact - coeffs[l, :, 0]) <= errors[l, :, 0] + roundoff)
    # Compare in an oblique direction by integrating the finite-band density.
    # The large-kappa constructor uses the analytic limit and needs no extras.
    fod = FOD.watson(1e12, lmax=lmax)
    M = np.stack((radius, np.zeros_like(radius), np.zeros_like(radius)), axis=-1)
    directions = np.array([[0.6, 0.0, 0.8]])
    factors, bound, walker_bound, order = odfm._odf_factors(
        M, np.array([0, 0, 1]), directions, fod.coeffs, lmax, np.ones(3), np.ones(3),
        1e-5, axial_exponent=exponent)
    ref_nodes, ref_weights = _sphere_rule(64, 128)
    density = fod.evaluate(ref_nodes)
    t = directions[0] @ ref_nodes.T
    transverse = radius * np.sqrt(1 - t**2)
    # Integrate over azimuth separately to keep the reference independent of J0.
    azimuth = sum(np.cos(a * transverse) for a in np.cos(phi)) / len(phi)
    exact = (azimuth * np.exp(-exponent * t**2)) @ (density * ref_weights)
    error = np.abs(factors[:, 0, 0] - exact)
    assert order < lmax and bound[0] <= 1e-5
    assert np.all(error <= walker_bound[:, 0] + 3e-13)
    assert error.mean() <= bound[0] + 3e-13


@pytest.mark.parametrize("estimator", ["axial-orbit", "odf"])
@pytest.mark.parametrize("declaration", ["permeable", "unstated_wall", "binding", "unstated_binding",
                                          "finite", "curved", "across_fibre", "unstated_axis", "axis_not_z",
                                          "reflecting_ends", "periodic_ends", "unstated_ends"])
def test_free_axial_refuses_undeclared_physics(free_axial_cylinder, estimator, declaration):
    """The free read asks the header for what makes the split exact and refuses by name what breaks it: a
    permeable wall or an undeclared permeability, a wall that binds water or leaves ``mt_reactivity``
    undeclared, a finite or curved wall, a wall across the fibre, an unstated frame axis or one that is not
    the stored z, a box that is closed along the fibre or does not say."""
    from copy import deepcopy

    pack = free_axial_cylinder
    meta = deepcopy(pack.meta)
    wall = meta["substrate"]["walls"][0]
    names = {
        "permeable": r"wall 'membrane'.*zero permeability",
        "unstated_wall": r"wall 'membrane'.*zero permeability",
        "binding": r"wall 'membrane'.*mt_reactivity zero",
        "unstated_binding": r"wall 'membrane'.*mt_reactivity zero",
        "finite": r"wall 'membrane' states a length",
        "curved": r"wall 'membrane' is a 'sphere' surface",
        "across_fibre": r"wall 'membrane' must lie along the stored z axis",
        "unstated_axis": r"does not state the substrate frame's axis",
        "axis_not_z": r"stated frame axis is not the stored z",
        "reflecting_ends": r"open along the fibres",
        "periodic_ends": r"open along the fibres",
        "unstated_ends": r"open along the fibres",
    }
    if declaration == "permeable":
        wall["permeability"]["in_to_out"] = 1e-5
    elif declaration == "unstated_wall":
        del wall["permeability"]["in_to_out"]
    elif declaration == "binding":
        wall["mt_reactivity"]["inside"] = 0.5
    elif declaration == "unstated_binding":
        del wall["mt_reactivity"]
    elif declaration == "finite":
        wall["surface"]["length"] = 1e-4
    elif declaration == "curved":
        wall["surface"]["kind"] = "sphere"
    elif declaration == "across_fibre":
        wall["surface"]["axis"] = [1.0, 0.0, 0.0]
    elif declaration == "unstated_axis":
        del meta["substrate"]["frame"]["axis"]
    elif declaration == "unstated_ends":
        del meta["substrate"]["domain"]["boundary"]
    elif declaration.endswith("_ends"):
        meta["substrate"]["domain"]["boundary"][2] = declaration.removesuffix("_ends")
    else:
        meta["substrate"]["frame"]["axis"] = [1.0, 0.0, 0.0]
    pack = dr.ReplayPack(pack.arrays, meta)
    orientation = FOD.isotropic() if estimator == "odf" else None
    with pytest.raises(ValueError, match=names[declaration]):
        pack.replay(_free_axial_sequence(), estimator=estimator, orientation=orientation,
                    axial_diffusion="free", tol=None)


@pytest.mark.parametrize("estimator", ["axial-orbit", "odf"])
@pytest.mark.parametrize("declaration", ["pair_steps", "unstated_steps", "unstated_step_s"])
def test_free_axial_asks_no_step_law(free_axial_cylinder, estimator, declaration):
    """The free read uses nothing of the walk's own motion along the axis, so NO step law is asked of the
    header: a two-lengths increment law, no law at all and no step are served, and the read is bit for bit
    the one the declared header gives."""
    from copy import deepcopy

    pack = free_axial_cylinder
    seq = _free_axial_sequence()
    orientation = FOD.isotropic() if estimator == "odf" else None
    read = dict(estimator=estimator, orientation=orientation, axial_diffusion="free", tol=None)
    baseline = pack.replay(seq, **read)
    meta = deepcopy(pack.meta)
    if declaration == "pair_steps":
        meta["provenance"]["axial_diffusion"]["increment_law"] = "two_lengths"
    elif declaration == "unstated_step_s":
        del meta["provenance"]["axial_diffusion"]["step_s"]
    else:
        del meta["provenance"]["axial_diffusion"]
    changed = dr.ReplayPack(pack.arrays, meta).replay(seq, **read)
    np.testing.assert_array_equal(changed, baseline)
    np.testing.assert_array_equal(changed.se, baseline.se)


@pytest.mark.parametrize("estimator", ["axial-orbit", "odf"])
def test_free_axial_replaces_the_true_knob_and_names_the_choice(free_axial_cylinder, estimator):
    """``axial_diffusion=True`` is replaced by ``"free"`` in these two estimators and refused by name;
    ``"free"`` asks for one of them; the bound-pool arguments are refused by name; and the result's plan
    names the choice."""
    pack = free_axial_cylinder
    seq = _free_axial_sequence()
    orientation = FOD.isotropic() if estimator == "odf" else None
    with pytest.raises(ValueError, match="pass 'free'"):
        pack.replay(seq, estimator=estimator, orientation=orientation, axial_diffusion=True, tol=None)
    with pytest.raises(ValueError, match="bound-pool arguments"):
        pack.replay(seq, estimator=estimator, orientation=orientation, axial_diffusion="free",
                    T2_b=0.1, tol=None)
    got = pack.replay(seq, estimator=estimator, orientation=orientation, axial_diffusion="free", tol=None)
    assert got.estimator == estimator
    assert "axial_diffusion='free'" in got.plan.estimator_note
    with pytest.raises(ValueError, match="use estimator='axial-orbit' or estimator='odf'"):
        pack.replay(seq, estimator="auto", axial_diffusion="free", tol=None)


@pytest.mark.parametrize("estimator", ["axial-orbit", "odf"])
def test_free_axial_refuses_an_active_field_by_name(estimator):
    directory = DATA / "axial_diffusion"
    digest, filename = (directory / "SHA256SUMS").read_text().split()
    path = directory / filename
    assert sha256(path.read_bytes()).hexdigest() == digest
    pack = dr.read_rpk(path, allow_uncertified=True)
    profile = np.array([0, 0.1, 0.1, -0.1, -0.1, 0, 0])
    seq = dr.ScannerSequence(G=(profile[:, None] * np.array([1.0, 0.0, 0.0]))[None], dt=0.0005, family="gre")
    orientation = FOD.isotropic() if estimator == "odf" else None
    with pytest.raises(ValueError, match="susceptibility-field term"):
        pack.replay(seq, estimator=estimator, orientation=orientation, axial_diffusion="free",
                    tissue=dr.Tissue(chi_iso=-1e-7), scanner=7.0, tol=None)


# ---------------------------------------------------------------- tests of the free read itself

def _square_pair(direction=(0.0, 0.0, 1.0), g=0.1, dt=0.0005, delta_samples=2, gap_samples=4):
    """A pair of square gradient lobes along ``direction`` -- +g for ``delta_samples``, a gap, then -g --
    whose running moment q is a trapezoid: the textbook PGSE pair, aligned to the sample grid so the held
    gradient IS the waveform."""
    n = 2 * delta_samples + gap_samples + 1
    profile = np.zeros(n)
    profile[:delta_samples] = g
    profile[delta_samples + gap_samples:2 * delta_samples + gap_samples] = -g
    d = np.asarray(direction, np.float64)
    d = d / np.linalg.norm(d)
    return dr.ScannerSequence(G=(profile[:, None] * d[None, :]).astype(np.float32)[None], dt=dt, family="gre")


def _b_z_simpson(seq):
    """gamma^2 int q_z^2 dt of the held z-gradient up to the readout, by Simpson's rule on each sample
    (exact for the piecewise-linear q): an integration path independent of the reader's per-sample form."""
    from dmipy_analytic.constants import GAMMA

    g = np.asarray(seq.G_eff, np.float64)[0, :seq.echo_idx, 2]
    dt = float(seq.dt)
    q = np.concatenate([[0.0], np.cumsum(g) * dt])
    q0, q1 = q[:-1], q[1:]
    qmid = 0.5 * (q0 + q1)
    return GAMMA ** 2 * (dt / 6.0) * np.sum(q0 ** 2 + 4.0 * qmid ** 2 + q1 ** 2)


def test_free_axial_exponent_matches_the_trapezoid_pair_closed_form(free_axial_cylinder):
    """Against the exact exponent of a trapezoid pair in closed form: the square-lobe pair's moment q is a
    trapezoid, and its integral has the textbook closed form b = gamma^2 g^2 delta^2 (Delta - delta/3).
    The read's exponent must equal D times it exactly -- the continuous-time integral, not a step sum."""
    from dmipy_analytic.constants import GAMMA

    pack = free_axial_cylinder
    dt, delta_s, gap_s = 0.0005, 2, 4
    seq = _square_pair(g=0.1, dt=dt, delta_samples=delta_s, gap_samples=gap_s)
    g = float(np.asarray(seq.G, np.float64)[0, 0, 2])   # the stored (float32) lobe amplitude
    delta, Delta = delta_s * dt, (delta_s + gap_s) * dt
    b_closed = GAMMA ** 2 * g ** 2 * delta ** 2 * (Delta - delta / 3.0)
    assert abs(_b_z_simpson(seq) - b_closed) < 1e-12 * b_closed     # the quadrature agrees with the closed form
    P = pack._prepare(seq, tissue=None, scanner=None, orientation=None, compartment=None,
                      read=dict(tol=None, K=None, modes=None))
    exponent = orbit._free_axial_exponent(pack.meta, P, seq, P["G_eff_wf"][..., 2:3])
    D = pack.diffusivity                                   # the pool's D is null: the walk's
    want = D * b_closed
    assert np.allclose(exponent, want, rtol=1e-12, atol=0.0)
    assert exponent[0, 0] > 0


@pytest.mark.parametrize("h_factor", [1, 50])
def test_free_axial_exponent_exceeds_the_step_sum_by_its_h_squared_term(free_axial_cylinder, h_factor):
    """Against the summed exponent on steps of width h: on each step the step-average sum falls short of the
    continuous integral by exactly D gamma^2 h^2/12 times the integral of the squared slope of q (the held
    gradient), so the read's exponent is the continuous integral and exceeds the step sum by that term --
    verified at h = the sample width and at h = the pack's physics step."""
    from dmipy_analytic.constants import GAMMA

    pack = free_axial_cylinder
    seq = _square_pair(g=0.1)
    dt = float(seq.dt)
    h = dt / h_factor
    P = pack._prepare(seq, tissue=None, scanner=None, orientation=None, compartment=None,
                      read=dict(tol=None, K=None, modes=None))
    grad = P["G_eff_wf"][..., 2:3]
    exponent = orbit._free_axial_exponent(pack.meta, P, seq, grad)
    g = np.asarray(grad, np.float64)[0, :seq.echo_idx, 0]
    n_steps = int(round(seq.echo_idx * dt / h))
    assert abs(n_steps * h - seq.echo_idx * dt) < 1e-15
    edges = np.arange(n_steps + 1) * h
    q_edges = np.concatenate([[0.0], np.cumsum(g) * dt])
    q_at = np.interp(edges, np.arange(seq.echo_idx + 1) * dt, q_edges)
    q_bar = 0.5 * (q_at[:-1] + q_at[1:])
    D = pack.diffusivity
    discrete = D * GAMMA ** 2 * h * np.sum(q_bar ** 2)              # the step-grid sum, per the old read
    slope_integral = np.sum(g ** 2) * dt                             # int (q')^2 dt, q' = G held
    continuous = D * _b_z_simpson(seq)
    assert np.allclose(exponent, continuous, rtol=1e-12, atol=0.0)
    assert discrete < continuous
    assert np.allclose(exponent[0, 0], discrete + D * GAMMA ** 2 * (h ** 2 / 12.0) * slope_integral,
                       rtol=1e-12, atol=0.0)


def test_free_axial_uses_each_walkers_starting_pool_diffusivity():
    """Two pools with different D, on the writer-made two-pool fixture: each walker's exponent is its own
    starting pool's D times the waveform's b -- read per walker from the compartment column, so a single
    D for all walkers or the wrong pool's D fails here."""
    from dmipy_analytic.constants import GAMMA
    from dmipy_replay.replay.compression import occupancy_events

    directory = DATA / "axial_diffusion"
    digest, filename = (directory / "SHA256SUMS").read_text().split()
    path = directory / filename
    assert sha256(path.read_bytes()).hexdigest() == digest
    pack = dr.read_rpk(path, allow_uncertified=True)
    col, = pack.meta["compression"]["channels"]["compartment"]["columns"]
    labels, _ = occupancy_events(pack.arrays, col)
    assert set(np.unique(labels)) == {0, 1}          # walkers genuinely start in both pools
    D = np.array([p["D"] for p in pack.meta["substrate"]["pools"]])
    assert D[0] != D[1]
    seq = _square_pair(g=0.1, dt=0.0005, delta_samples=2, gap_samples=4)
    P = pack._prepare(seq, tissue=None, scanner=None, orientation=None, compartment=None,
                      read=dict(tol=None, K=None, modes=None))
    exponent = orbit._free_axial_exponent(pack.meta, P, seq, P["G_eff_wf"][..., 2:3])
    b_z = _b_z_simpson(seq)
    want = D[labels][:, None] * b_z
    assert np.allclose(exponent, want, rtol=1e-12, atol=0.0)
    assert not np.allclose(exponent, D[1] * b_z, rtol=1e-6, atol=0.0)   # not one D for all walkers


def test_free_axial_read_scales_with_the_pool_diffusivity(free_axial_cylinder):
    """End to end, two pools with different D: with the starting pool's D changed in the header the read's
    attenuation changes by exactly exp(-(D1 - D0) b_z), and a pool with D null takes the walk's D -- the
    per-walker D of the free read, not a fixed one."""
    from copy import deepcopy

    from dmipy_analytic.constants import GAMMA

    pack = free_axial_cylinder
    seq = _square_pair(direction=(0.6, 0.0, 0.8), g=0.1)
    read = dict(estimator="axial-orbit", axial_diffusion="free", tol=None)
    base = pack.replay(seq, **read)                     # pool D null: the walk's 1.7e-9
    b_z = _b_z_simpson(seq)
    signals = {}
    for D in (0.6e-9, 2.4e-9):
        meta = deepcopy(pack.meta)
        meta["substrate"]["pools"][1]["D"] = D
        signals[D] = dr.ReplayPack(pack.arrays, meta).replay(seq, **read)
        want = base * np.exp(-(D - pack.diffusivity) * b_z)
        assert np.allclose(np.asarray(signals[D]), np.asarray(want), rtol=1e-12, atol=0.0)
    meta = deepcopy(pack.meta)
    meta["substrate"]["pools"][1]["D"] = pack.diffusivity
    same = dr.ReplayPack(pack.arrays, meta).replay(seq, **read)
    np.testing.assert_array_equal(np.asarray(same), np.asarray(base))   # null D is the walk's D
    assert signals[0.6e-9][0] > base[0] > signals[2.4e-9][0]            # larger D attenuates more


def test_free_axial_serves_a_header_without_a_step_law(free_axial_cylinder):
    """The published cylinders state no step law, and the free read asks for none: stripping the
    declaration serves the read bit for bit, while the axial estimator -- which sums the walk's own
    motion on its step grid -- still refuses the same header by name."""
    from copy import deepcopy

    pack = free_axial_cylinder
    seq = _free_axial_sequence(10)
    meta = deepcopy(pack.meta)
    del meta["provenance"]["axial_diffusion"]
    bare = dr.ReplayPack(pack.arrays, meta)
    read = dict(estimator="axial-orbit", axial_diffusion="free", tol=None)
    np.testing.assert_array_equal(np.asarray(bare.replay(seq, **read)),
                                  np.asarray(pack.replay(seq, **read)))
    with pytest.raises(ValueError, match="independent Gaussian"):
        bare.replay(seq, estimator="axial", tol=None)
