"""The exact per-walker derivative ``dS/ds`` at ``s = 1`` of a read under the length-scaled view
(:meth:`ReplayPack.length_derivative`, beside :meth:`ReplayPack.at_length_scale` whose scaling rule it
differentiates).

Oracles: (1) the symmetric finite difference of the read over the view itself converges to the exact derivative
quadratically in the step -- the slope of the log-log fit over several steps is 2; (2) on the isolated cylinder
(``tests/data/cylinder.rpk``) the derivative agrees with the closed form of dmipy-analytic's matrix method,
differentiated along the view's own path (diameter ``s d``, diffusivity ``s^2 D`` -- the similarity the view
applies), within the walker-level standard error plus the pack's stated error. The matrix-method oracle needs
scipy (the ``pose`` extra: the extras lane runs it), as does the cylinder closed form it reads.
"""
import copy
import hashlib
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay.compression import read_position_coeffs

DATA = Path(__file__).parent / "data"
CYLINDER_SHA256 = "c7370ac806261324db3601d6e4622eb87b78a7761f5581ae50446a344f4508a4"
FIELD_SHA256 = "929970ee7cddc9ffb7f8fbc03baefbc31671640f35dc75f20af025d54c8c054b"
POS_STRONG_SHA256 = "bb8078efa745e3700e01f562baa0a603cc0ce15e84948d1b919d3754847efdcb"

PGSE = dict(delta=0.006, Delta=0.02, n_t=200)


def _cylinder():
    raw = (DATA / "cylinder.rpk").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == CYLINDER_SHA256
    return dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)


def _seq(b, direction=(1.0, 0.0, 0.0)):
    b = np.atleast_1d(np.asarray(b, np.float64))
    return dr.pgse(np.tile(direction, (len(b), 1)), PGSE["delta"], PGSE["Delta"], bvalues=b, n_t=PGSE["n_t"])


def _fd_over_view(pack, seq, h, **kw):
    """The symmetric finite difference of the read over the length-scaled view, at step ``h``."""
    kw = dict(kw, complex_signal=True, tol=None)
    return (pack.at_length_scale(1.0 + h).replay(seq, **kw)
            - pack.at_length_scale(1.0 - h).replay(seq, **kw)) / (2.0 * h)


# ---------------------------------------------------------------- the result and its per-walker form

def test_the_result_carries_the_per_walker_derivative_and_its_error_bar():
    p = _cylinder()
    seq = _seq([0.0, 5e8, 1.5e9])
    d = p.length_derivative(seq, tol=None)
    assert d.per_walker.shape == (p.n_walkers, 3) and d.per_walker.dtype == np.complex128
    assert d.value.shape == (3,) and d.se_real.shape == (3,) and d.se_imag.shape == (3,)
    assert np.abs(d.per_walker.sum(0) - np.asarray(d.value)).max() <= 1e-15   # the walkers sum to the value
    assert np.all(d.se_real >= 0.0) and np.all(d.se_imag >= 0.0)
    assert type(d.value).__name__ == "Planned" and d.value.plan is not None   # the plan of the s = 1 read
    row = 0                                                           # b = 0: no gradient, no phase, no derivative
    assert np.all(d.per_walker[:, row] == 0.0) and d.value[row] == 0.0
    assert d.se_real[row] == 0.0 and d.se_imag[row] == 0.0
    assert np.any(d.per_walker[:, 1:] != 0.0)


def test_the_derivative_is_the_reads_own_phase_times_its_signal_factor():
    """Per walker ``dE_w/ds = i phi_w E_w``: the derivative rebuilt from the public per-walker routes
    (:meth:`walker_signals`, :meth:`walker_phases` -- the same preparation and the one band contraction) is
    bit for bit the result, so the derivative cannot drift from the read it differentiates."""
    p = _cylinder()
    seq = _seq([5e8, 1.5e9])
    d = p.length_derivative(seq, tol=None)
    w, ew, E = p.walker_signals(seq, tol=None)                 # ew carries the pathway, E the voxel factor
    _, _, phi = p.walker_phases(seq, tol=None)
    want = ew[:, None] * (1j * np.asarray(phi, np.float64)) * np.asarray(E) / w.sum()
    assert np.array_equal(d.per_walker, want)
    assert np.abs(np.asarray(d.value) - want.sum(0)).max() <= 1e-15       # up to the sum's rounding


def test_the_plan_is_resolved_at_s1_and_a_full_read_is_the_same_read():
    p = _cylinder()
    seq = _seq([5e8, 1.5e9])
    planned = p.length_derivative(seq)                                # the default tol: a planned read
    assert planned.value.plan is not None and 0 < planned.value.plan.K <= p.K
    full = p.length_derivative(seq, tol=None)
    atK = p.length_derivative(seq, K=p.K)
    assert np.array_equal(np.asarray(full.value), np.asarray(atK.value))   # every band == K = the stored count
    assert np.abs(np.asarray(planned.value) - np.asarray(full.value)).max() <= planned.value.plan.band_error + 1e-12


# ---------------------------------------------------------------- oracle 1: the finite difference over the view

def test_the_symmetric_difference_over_the_view_converges_quadratically():
    """``[S(view(1+h)) - S(view(1-h))] / 2h`` tends to the exact derivative with an ``O(h^2)`` error: the
    log-log slope over five steps is 2, and the smallest step agrees to 1e-8."""
    p = _cylinder()
    seq = _seq([5e8, 1.5e9])
    d = p.length_derivative(seq, tol=None)
    hs = np.array([0.1, 0.03, 0.01, 0.003, 0.001])
    errs = np.array([np.abs(_fd_over_view(p, seq, h) - np.asarray(d.value)) for h in hs])   # (len(hs), n_meas)
    assert np.all(np.diff(errs, axis=0) < 0.0)                      # strictly decreasing in h
    for k in range(errs.shape[1]):
        slope = np.polyfit(np.log(hs), np.log(errs[:, k]), 1)[0]
        assert 1.9 < slope < 2.1, (k, slope, errs[:, k])
    assert errs[-1].max() < 1e-8


def test_the_difference_over_the_view_agrees_with_a_pose_and_a_relaxing_tissue():
    """One pose and a T2 tissue are held fixed under the view (the pose turns the gradient, the relaxation reads
    clocks the view does not move), so the finite difference over the view agrees with the derivative read with
    the same arguments."""
    p = _cylinder()
    seq = _seq([5e8, 1.5e9])
    axis = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    tissue = dr.Tissue(T2={"extra": 0.06, "intra": 0.08})
    for kw in (dict(orientation=axis), dict(tissue=tissue), dict(orientation=axis, tissue=tissue)):
        d = p.length_derivative(seq, tol=None, **kw)
        fd = _fd_over_view(p, seq, 1e-3, **kw)
        assert np.abs(fd - np.asarray(d.value)).max() <= 5.0 * max(d.se_real.max(), d.se_imag.max()) + 1e-8


def test_a_tissue_stating_a_diffusivity_is_resolved_once_and_the_read_delegates():
    """A tissue whose ``D`` is not the walk's is resolved exactly as :meth:`replay` resolves it -- onto the
    diffusivity view -- and the derivative is that view's, bit for bit."""
    p = _cylinder()
    seq = _seq([5e8, 1.5e9])
    tissue = dr.Tissue(D=1e-9)                                       # slower than the walk: the view's clock grows
    got = p.length_derivative(seq, tissue=tissue, tol=None)
    want = p.at_diffusivity(1e-9).length_derivative(seq, tol=None)
    assert np.abs(np.asarray(got.value) - np.asarray(want.value)).max() == 0.0


# ---------------------------------------------------------------- oracle 2: the cylinder closed form

def test_the_cylinder_derivative_matches_the_matrix_method():
    """On the isolated cylinder the derivative agrees with dmipy-analytic's matrix method differentiated along
    the view's path -- diameter ``s d`` with diffusivity ``s^2 D`` (the similarity the view applies; at fixed
    ``D`` the closed form moves twice as fast and the test would fail) -- within 5 standard errors plus the
    pack's stated error."""
    pytest.importorskip("scipy")
    from dmipy_analytic.restricted.matrix_method import MatrixPore
    p = _cylinder()
    wall = p.meta["substrate"]["walls"][0]["surface"]
    assert wall["kind"] == "cylinder" and wall["axis"] == [0.0, 0.0, 1.0]
    diameter, D = 2.0 * wall["radius"], float(p.meta["walk_params"]["diffusivity"])
    err_max = float(p.meta["fidelity"]["err_max"])
    b = np.array([1.5e9, 3e9])
    seq = _seq(b)                                                   # perpendicular to the axis
    d = p.length_derivative(seq, tol=None)
    dt = float(seq.dt)

    def closed_form(g, s):
        return MatrixPore("cylinder", s * diameter, s * s * D).signal(g, dt)

    for k in range(len(b)):
        g = np.asarray(seq.G_eff, np.float64)[k, :, 0]
        ref = (closed_form(g, 1.0 + 1e-3) - closed_form(g, 1.0 - 1e-3)) / 2e-3
        if k == 0:                                                   # the reference itself is converged in h
            finer = (closed_form(g, 1.0 + 1e-4) - closed_form(g, 1.0 - 1e-4)) / 2e-4
            assert abs(ref - finer) <= 1e-6 * abs(ref)
        assert abs(d.value[k].real - ref.real) <= 5.0 * d.se_real[k] + err_max
        assert abs(d.value[k].imag - ref.imag) <= 5.0 * d.se_imag[k] + err_max


# ---------------------------------------------------------------- the shared scaling rule

def test_the_view_scaling_is_linear_through_the_decoded_coefficients():
    """The premise the derivative rests on, on both position containers: the view multiplies exactly the
    length-carrying tensors by ``s`` and the decode is linear in them, so the decoded coefficients of the view at
    ``s`` are ``s`` times the pack's (to float rounding) -- which makes the view's per-walker phase ``s`` times
    the pack's and its derivative at ``s = 1`` the pack's own phase."""
    p = _cylinder()                                                   # the bands container
    base = read_position_coeffs(p.arrays)
    for s in (0.5, 0.8, 1.7, 2.0):
        got = read_position_coeffs(p.at_length_scale(s).arrays)
        assert np.allclose(got, s * base, rtol=1e-12, atol=0.0)
    coeffs = read_position_coeffs(p.arrays)
    arrays = {ax: np.ascontiguousarray(coeffs[:, :, i], dtype=np.float32)
              for i, ax in enumerate(("pos_x", "pos_y", "pos_z"))}
    arrays["spin_weights"] = np.ones(p.n_walkers)
    floating = type(p)(arrays, copy.deepcopy(p.meta), source="synthetic")   # the float container
    base = read_position_coeffs(floating.arrays)
    for s in (0.5, 0.8, 1.7, 2.0):
        got = read_position_coeffs(floating.at_length_scale(s).arrays)
        assert np.allclose(got, s * base, rtol=1e-12, atol=0.0)


# ---------------------------------------------------------------- the scale-bound refusals

def test_a_field_on_read_is_refused_by_name():
    """A read that carries a susceptibility-field term is refused by name: a field keeps length scales of its
    own that the view's phase scaling does not move."""
    raw = (DATA / "field.rpk").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == FIELD_SHA256
    p = dr.read_rpk(DATA / "field.rpk", allow_uncertified=True)
    seq = dr.gre(0.006, gradient_directions=np.eye(3), bvalues=np.full(3, 1e5), delta=0.0005, Delta=0.002, n_t=200)
    tissue = dr.Tissue(chi_iso=-1e-7)
    assert p.field_term_active(seq, tissue=tissue, scanner=3.0, K=p.K)   # the read IS field-on
    with pytest.raises(ValueError, match="length_derivative_scale_bound"):
        p.length_derivative(seq, tissue=tissue, scanner=3.0, K=p.K)


def test_a_surface_read_is_refused_by_name():
    p = _cylinder()
    seq = _seq([1e9])
    for tissue in (dr.Tissue(rho2=2e-5), dr.Tissue(rho1=1e-5), dr.Tissue(rho2=2e-5, rho1=1e-5)):
        with pytest.raises(ValueError, match="length_derivative_scale_bound"):
            p.length_derivative(seq, tissue=tissue)


def test_a_host_dither_pack_is_refused_by_name():
    from dmipy_replay.replay import host_dither as hd
    raw = (DATA / "host_dither" / "pos_strong.rpk").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == POS_STRONG_SHA256
    p = dr.read_rpk(DATA / "host_dither" / "pos_strong.rpk", allow_uncertified=True)
    assert hd.has_dither(p.meta)
    with pytest.raises(ValueError, match="length_derivative_scale_bound"):
        p.length_derivative(_seq([1e8]))


def test_a_pose_distribution_and_a_protocol_are_refused_outright():
    p = _cylinder()
    seq = _seq([1e9])
    with pytest.raises(ValueError, match="ONE pose"):
        p.length_derivative(seq, orientation=dr.Distribution.uniform())
    with pytest.raises(ValueError, match="one ScannerSequence"):
        p.length_derivative(dr.Protocol([seq, seq]))
    d = p.length_derivative(seq, orientation=np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0))   # one pose is served
    assert np.all(np.isfinite(d.value))
