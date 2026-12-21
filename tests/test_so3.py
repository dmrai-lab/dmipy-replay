"""The SO(3) representation of a pose response: the basis, and the distributions composed against it (#157)."""
import dmipy_replay.replay.so3 as _r_so3
import numpy as np
import pytest

pytest.importorskip("scipy")                    # the pose extra

from dmipy_analytic import harmonics

from dmipy_replay.replay import so3
from dmipy_replay.replay.fod import FOD


def test_the_basis_is_orthonormal_under_the_quadrature():
    """Peter-Weyl: ``sqrt(2l+1) D^l_{mn}`` are orthonormal in the normalised Haar measure, and the quadrature
    is exact for the band it is built for. Without this the composition is not an inner product."""
    lmax = 4
    R, w, _d, _r = so3.so3_quadrature(lmax)
    A = so3.so3_design(lmax, R)
    G = (A * w[:, None]).T @ A
    assert A.shape[1] == so3.n_so3_coeffs(lmax)
    np.testing.assert_allclose(G, np.eye(A.shape[1]), atol=1e-9)
    np.testing.assert_allclose(w.sum(), 1.0, atol=1e-12)


def test_a_band_limited_response_is_recovered_exactly():
    """A function in the space is recovered by the quadrature projection with no solve, and reproduced at
    rotations off the grid: the projection is exact, not an interpolation."""
    lmax, nmax = 4, 2
    truth = np.random.default_rng(0).normal(size=so3.n_so3_coeffs(lmax, nmax))
    R, w, A = so3.quadrature_design(lmax, nmax)
    c = so3.project(A, w, A @ truth)
    np.testing.assert_allclose(c, truth, atol=1e-10)
    Q = so3.haar_rotations(20, seed=4)
    np.testing.assert_allclose(so3.evaluate(c, lmax, Q, nmax),
                               so3.so3_design(lmax, Q, nmax) @ truth, atol=1e-9)
    # a whole acquisition projects in one product, real or complex
    Y = A @ np.random.default_rng(1).normal(size=(truth.size, 3)) * (1 + 2j)
    np.testing.assert_allclose(so3.project(A, w, Y).shape, (truth.size, 3))


def test_one_pose_composes_to_the_response_at_that_pose():
    """The delta distribution is the consistency check of the whole scheme: composing it must return the
    response evaluated there, so a phantom slot holding a single pose needs no separate code path."""
    lmax, nmax = 6, 3
    c = np.random.default_rng(1).normal(size=so3.n_so3_coeffs(lmax, nmax))
    R0 = so3.haar_rotations(1, seed=5)[0]
    f = so3.delta_coeffs(R0, lmax, nmax)
    np.testing.assert_allclose(f @ c, float(so3.evaluate(c, lmax, R0[None], nmax)[0]), rtol=1e-9)


def test_a_distribution_over_directions_has_no_azimuthal_coefficients():
    """An ODF says where the axis points and nothing about the substrate's spin about it. Its coefficients must
    therefore vanish for every ``n != 0``, which is what makes the roll integral exact and free -- no sampling
    of rolls anywhere."""
    lmax, nmax = 6, 3
    f = so3.axis_density_coeffs(FOD.watson(8.0, mu=(0.3, 0.5, 0.81), lmax=6).coeffs, lmax, nmax)
    idx = so3.so3_index(lmax, nmax)
    off = np.array([abs(v) for (l, m, n), v in zip(idx, f) if n != 0])
    on = np.array([abs(v) for (l, m, n), v in zip(idx, f) if n == 0])
    assert off.max() < 1e-8 < on.max()
    assert abs(f[0] - 1.0) < 1e-9                                    # a density integrates to one
    # and the contract that matters: composing through SO(3) equals the sphere integral of the same ODF
    # against the same response, for any response the band can hold
    lmax_r = 4
    c = np.random.default_rng(2).normal(size=so3.n_so3_coeffs(lmax_r, nmax))
    fod = FOD.watson(2.0, mu=(0.3, 0.5, 0.81), lmax=6)               # broad enough to be positive in band
    f_r = so3.axis_density_coeffs(fod.coeffs, lmax_r, nmax)
    from dmipy_replay.replay.so3 import sphere_quadrature
    dirs, w = sphere_quadrature(24, 48)
    rho = fod.evaluate(dirs)
    assert rho.min() > 0                                             # no clipping, so the two sides agree exactly
    rolls = np.arange(16) * (2 * np.pi / 16)
    R = np.stack([_r_so3.rotation_of(d, roll=r) for d in dirs for r in rolls])
    E = so3.evaluate(c, lmax_r, R, nmax).reshape(len(dirs), len(rolls))
    direct = float((w * rho * E.mean(axis=1)).sum() / (w * rho).sum())   # roll-averaged, ODF-weighted
    np.testing.assert_allclose(f_r @ c, direct, rtol=1e-6, atol=1e-9)


def test_watson_and_an_isotropic_bingham_are_the_same_distribution():
    """A Bingham with equal dispersions is a Watson: the anisotropic form must contain the isotropic one, or
    the two dispersion parameters do not mean what they claim."""
    lmax, nmax = 6, 2
    frame = _r_so3.rotation_of((0.0, 0.0, 1.0))
    w8 = so3.watson_coeffs(8.0, mu=(0.0, 0.0, 1.0), lmax=lmax, nmax=nmax)
    b8 = so3.bingham_coeffs(frame, (8.0, 8.0), lmax=lmax, nmax=nmax)   # equal concentrations: the same cone
    np.testing.assert_allclose(b8, w8, atol=1e-8)
    # and an anisotropic one is genuinely different: a fan in one plane, not a cone
    fan = so3.bingham_coeffs(frame, (1.0, 40.0), lmax=lmax, nmax=nmax)
    assert np.abs(fan - w8).max() > 1e-2
    assert abs(fan[0] - 1.0) < 1e-9


def test_the_azimuthal_band_is_measured_not_asserted():
    """``energy`` is what chooses ``nmax``: a response with structure only in the pose direction puts all its
    energy at ``n = 0``, and one with azimuthal structure does not."""
    lmax, nmax = 4, 2
    idx = so3.so3_index(lmax, nmax)
    axial = np.array([1.0 if n == 0 else 0.0 for (_l, _m, n) in idx])
    per_l, per_n = so3.energy(axial, lmax, nmax)
    assert per_n[0] > 0 and np.allclose(per_n[1:], 0.0)
    assert per_l.sum() == pytest.approx(per_n.sum())
    skew = np.array([1.0 if n == 1 else 0.0 for (_l, _m, n) in idx])
    _pl, pn = so3.energy(skew, lmax, nmax)
    assert pn[1] > 0 and pn[0] == 0.0


def test_two_real_wigner_blocks_multiply_through_the_coupling_tables():
    """``M^l1[m,n] M^l2[m',n'] = sum_L K_L[(m,m'),M] M^L[M,N] conj(K_L[(n,n'),N])`` with ``K_L`` from the complex
    Clebsch-Gordan coefficients and the real-from-complex unitaries: the product of two expansions on SO(3) is a
    contraction with these tables, the whole basis of composing a field with a gradient (#197 step 3)."""
    for (l1, l2) in [(1, 1), (2, 3), (4, 2), (6, 5), (9, 5)]:
        C = np.concatenate([so3.clebsch_gordan(l1, l2, L) for L in range(abs(l1 - l2), l1 + l2 + 1)], axis=1)
        np.testing.assert_allclose(C.T @ C, np.eye(C.shape[1]), atol=1e-10)          # CG: orthogonal
        np.testing.assert_allclose(C @ C.T, np.eye(C.shape[0]), atol=1e-10)
    Rs = so3.haar_rotations(3, 11)
    for (l1, l2) in [(3, 1), (4, 6), (9, 5)]:
        B1, B2 = harmonics.wigner_blocks(l1, Rs)[l1], harmonics.wigner_blocks(l2, Rs)[l2]
        BL = harmonics.wigner_blocks(l1 + l2, Rs)
        K = so3.coupling(l1, l2)
        for r in range(Rs.shape[0]):
            prod = sum(K[L] @ BL[L][r] @ K[L].conj().T for L in K)
            np.testing.assert_allclose(prod, np.kron(B1[r], B2[r]), atol=1e-12)


def test_the_watson_ratios_are_stable_at_small_kappa():
    """The analytic library's erfi recurrence computes the Watson zonal ratios in the unstable direction at
    small kappa -- at ``kappa = 0.01`` its order-8 ratio is seven orders of magnitude off -- so this package
    evaluates them itself (:func:`so3.watson_zonal_ratios`), as a power series whose every term is positive.
    The oracle here is independent: the moments ``int P_l(t) t^m dt`` computed EXACTLY in rational arithmetic
    from the Legendre polynomials' integer coefficients, and a Gauss-Legendre quadrature at a moderate kappa
    where nothing cancels."""
    from fractions import Fraction

    def legendre_poly(l):
        """``P_l`` as a list of exact rational coefficients, by the three-term recurrence."""
        p0, p1 = [Fraction(1)], [Fraction(0), Fraction(1)]
        if l == 0:
            return p0
        for k in range(1, l):
            nxt = [Fraction(0)] * (len(p1) + 1)
            for i, c in enumerate(p1):
                nxt[i + 1] += (2 * k + 1) * c
            for i, c in enumerate(p0):
                nxt[i] -= k * c
            p0, p1 = p1, [c / (k + 1) for c in nxt]
        return p1

    def moment(l, m):
        """``int_{-1}^{1} P_l(t) t^m dt``, exactly (zero unless m >= l and m - l is even)."""
        if m < l or (m - l) % 2:
            return Fraction(0)
        return sum(c * Fraction(2, m + i + 1) for i, c in enumerate(legendre_poly(l)) if (m + i) % 2 == 0)

    def ratios_oracle(kappa, l_max):
        import math
        out = []
        for l in range(0, l_max + 1, 2):
            s = 0.0
            for n in range(l // 2, 400):
                term = kappa ** n / math.factorial(n) * float(moment(l, 2 * n))
                s += term
                if n > kappa + 20 and term < 1e-20 * max(s, 1e-300):
                    break
            out.append(s)
        return np.array(out) / out[0]

    for kappa in (1e-4, 1e-2, 0.1, 1.0):
        got = so3.watson_zonal_ratios(kappa, 8)
        want = ratios_oracle(kappa, 8)
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=0.0)

    # a quadrature oracle at a moderate kappa, where the integrand does not cancel
    x, w = np.polynomial.legendre.leggauss(400)
    e = np.exp(3.0 * x ** 2)
    J = np.array([(w * e * np.polynomial.legendre.legval(x, [0] * l + [1])).sum() for l in range(0, 9, 2)])
    np.testing.assert_allclose(so3.watson_zonal_ratios(3.0, 8), J / J[0], rtol=1e-9, atol=0.0)

    # no switch at the analytic library's old cutoff: the series is read through kappa = 700 and well past it
    # (:func:`test_the_watson_ratios_match_an_independent_quadrature_across_the_old_cutoff`)
    k = 1000.0
    r = so3.watson_zonal_ratios(k, 8)
    assert np.all(np.diff(r) < 0) and r[0] == 1.0

    # and the refusals, by name
    with pytest.raises(ValueError, match="non-negative"):
        so3.watson_zonal_ratios(-1.0, 8)
    with pytest.raises(ValueError, match="even order"):
        so3.watson_zonal_ratios(1.0, 7)
    with pytest.raises(ValueError, match="non-zero"):
        so3.watson_sh((0.0, 0.0, 0.0), 1.0, 8)


def test_the_watson_coefficients_at_small_kappa_are_the_stable_ones():
    """End to end through the one Watson home: ``FOD.watson`` and ``so3.watson_coeffs`` read
    :func:`so3.watson_sh`, whose small-kappa ratios are the stable series, not the analytic library's
    unstable recurrence (which returns 9.7e-6 where the true order-8 ratio at kappa = 0.01 is 4.9e-13)."""
    mu = np.array([0.6, 0.0, 0.8])
    mu = mu / np.linalg.norm(mu)
    r = so3.watson_zonal_ratios(0.01, 8)
    assert abs(r[4] - 4.88e-13) < 1e-14                      # the true order-8 ratio, not the recurrence's 9.7e-6
    fod = FOD.watson(0.01, mu, lmax=8)
    Y = harmonics.real_sh(8, mu[None, :])[0]
    r_per = np.repeat(r, 2 * np.arange(0, 9, 2) + 1)
    np.testing.assert_allclose(fod.coeffs, Y * r_per, rtol=0, atol=1e-18)
    c = so3.watson_coeffs(0.01, mu=mu, lmax=8, nmax=0)
    assert abs(c[0] - 1.0) < 1e-12                           # a density integrates to one
    assert np.all(np.isfinite(c))


def _watson_ratios_by_quadrature(kappa, l_max):
    """``J_l / J_0`` with ``J_l = int_0^1 P_l(t) exp(-kappa (1 - t^2)) dt`` by composite Gauss--Legendre panels that
    refine toward ``t = 1`` where the integrand lives (its width is ``1 / (2 kappa)``): positive weights and the
    Legendre recurrence, no cancellation, independent of the series."""
    edges = [0.0] + [1.0 - c / kappa for c in (80.0, 30.0, 10.0, 4.0, 1.5, 0.5, 0.15, 0.04)] + [1.0] if kappa > 100 \
        else [0.0, 0.5, 0.9, 1.0]
    edges = np.array(sorted(set(e for e in edges if 0.0 <= e <= 1.0)))
    x, w = np.polynomial.legendre.leggauss(60)
    t = np.concatenate([0.5 * (b - a) * x + 0.5 * (a + b) for a, b in zip(edges[:-1], edges[1:])])
    wt = np.concatenate([0.5 * (b - a) * w for a, b in zip(edges[:-1], edges[1:])]) * np.exp(-kappa * (1.0 - t * t))
    J = np.array([(wt * so3.legendre(l, t)).sum() for l in range(0, l_max + 1, 2)])
    return J / J[0]


def test_the_watson_ratios_match_an_independent_quadrature_across_the_old_cutoff():
    """The first-order saddle-point asymptote the ratios used past ``kappa = 700`` lost accuracy at the switch
    (order 16: ``0.9030`` at ``kappa = 701`` against the true ``0.9074``, an absolute error of ``4.4e-3``, where
    ``kappa = 700`` was good to ``7e-13``). The ratios now hold to rounding across the whole range."""
    for kappa in (0.5, 5.0, 50.0, 300.0, 600.0, 650.0, 699.0, 700.0, 701.0, 702.0, 750.0, 800.0, 1000.0, 1500.0,
                  2000.0, 1e4, 1e5):
        got = so3.watson_zonal_ratios(kappa, 16)
        np.testing.assert_allclose(got, _watson_ratios_by_quadrature(kappa, 16), rtol=0.0, atol=3e-13,
                                   err_msg=f"kappa={kappa}")
    # the one value the review gave, to the digits it quoted (65-digit integration): order 16 at kappa = 701
    np.testing.assert_allclose(so3.watson_zonal_ratios(701.0, 16)[8], 0.907398667883, rtol=0.0, atol=1e-11)


def test_equal_bingham_concentrations_take_the_watson_evaluation():
    """Equal concentrations are a Watson distribution and read the one stable Watson evaluation: at ``kappa = 700``,
    order 16, the analytic library's Bingham quadrature gave ``0.6609`` against the Watson ``0.9073``."""
    from dmipy_replay.replay.fod import FOD
    F = np.eye(3)
    for kappa in (0.3, 20.0, 700.0, 2000.0):
        got = FOD.bingham(F, (kappa, kappa), lmax=16).coeffs
        want = so3.watson_sh(F[:, 2], kappa, 16)
        np.testing.assert_allclose(got, FOD.watson(kappa, F[:, 2], lmax=16).coeffs, rtol=0, atol=0)
        np.testing.assert_allclose(got, want * (got[0] / want[0]), rtol=0, atol=1e-12)
    coeffs_off = so3.bingham_sh_coeffs(F, (700.0, 700.0), 16)
    np.testing.assert_array_equal(coeffs_off, so3.watson_sh(F[:, 2], 700.0, 16))
    # a rotated frame carries its mean direction
    th = 0.7
    R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    np.testing.assert_array_equal(so3.bingham_sh_coeffs(R, 3.0, 8), so3.watson_sh(R[:, 2], 3.0, 8))


def test_equal_bingham_at_the_old_cutoff_has_the_watson_zonal_ratio():
    """The review's numbers: ``kappa = 700``, order 16, equal Bingham gave a zonal ratio of ``0.6609`` where the
    Watson oracle is ``0.9073`` -- read off the order-16 ``m = 0`` coefficient against the order-0 one."""
    from dmipy_replay.replay.fod import FOD
    c = FOD.bingham(np.eye(3), (700.0, 700.0), lmax=16).coeffs
    y = harmonics.real_sh(16, np.array([[0.0, 0.0, 1.0]]))[0]           # on the pole only the m = 0 harmonics live
    i = int(np.flatnonzero(np.abs(y) > 1e-12).max())                    # order 16's
    ratio = (c[i] / y[i]) / (c[0] / y[0])
    np.testing.assert_allclose(ratio, 0.907272497952, rtol=0.0, atol=1e-11)
