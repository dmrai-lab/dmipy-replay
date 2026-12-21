"""Replay phantom (.rph) reader/writer: the invariants RPH.md states as MUSTs."""
import json
import numpy as np
import numpy.testing as npt
import pytest

from dmipy_replay.replay.phantom import read_rph, write_rph, ReplayPhantom, SUBSTRATE_KINDS


def _minimal(tmp_path, fracs, embed=None, rpk=None):
    subs = [{"id": "wm/pack", "kind": "pack", "m0": 1.0},
            {"id": "csf/free-water", "kind": "analytic", "m0": 1.0,
             "model": "free_water", "params": {"diffusivity": 3e-9}},
            {"id": "background/inert", "kind": "inert", "m0": 0.0}]
    n = len(fracs)
    p = tmp_path / "t.rph"
    write_rph(p, voxel_index=np.zeros((n, 3), np.int32),
              substrate_id=np.tile([0, 1, 2], (n, 1)),
              geometric_fraction=np.asarray(fracs, np.float32),
              odf_sh=np.zeros((n, 3, 15), np.float32),
              substrates=subs, grid={"shape": [n, 1, 1], "voxel_size_m": [1e-3] * 3},
              lmax=4, id="test/phantom", license="CC0-1.0", citation="test",
              embed_packs=({0: rpk} if embed else None))
    return p


def test_fractions_must_sum_to_one(tmp_path):
    """A voxel is always full: an unmodelled remainder is a substrate, not an absence.
    The writer checks rather than trusting, because a phantom that quietly sums to 0.9 makes
    every signal 10% low with nothing to point at."""
    _minimal(tmp_path, [[0.5, 0.3, 0.2]])                      # fine
    with pytest.raises(ValueError, match="summing to"):
        _minimal(tmp_path, [[0.5, 0.3, 0.1]])                  # 0.9 -- refused
    with pytest.raises(ValueError, match="summing to"):
        _minimal(tmp_path, [[0.6, 0.3, 0.2]])                  # 1.1 -- refused


def test_roundtrip_and_structure(tmp_path):
    p = _minimal(tmp_path, [[0.5, 0.3, 0.2], [1.0, 0.0, 0.0]])
    ph = read_rph(p)
    assert isinstance(ph, ReplayPhantom) and ph.n_voxels == 2 and ph.lmax == 4
    assert [s["kind"] for s in ph.substrates] == ["pack", "analytic", "inert"]
    npt.assert_allclose(ph.geometric_fraction.sum(1), 1.0, atol=1e-6)
    assert "ReplayPhantom" in repr(ph) and "test/phantom" in repr(ph)


def test_pack_accessor_refuses_what_it_cannot_give(tmp_path):
    """Asking for walkers that are not there must say which of the three reasons applies."""
    ph = read_rph(_minimal(tmp_path, [[0.5, 0.3, 0.2]]))
    with pytest.raises(ValueError, match="not embedded|not a pack|uri"):
        ph.pack(0)                       # a pack, but referenced not embedded
    with pytest.raises(ValueError, match="not a pack"):
        ph.pack(1)                       # analytic: a closed form, no walkers
    with pytest.raises(ValueError, match="not a pack"):
        ph.pack(2)                       # inert: emits nothing


def test_unknown_substrate_kind_is_refused(tmp_path):
    with pytest.raises(ValueError, match="not in"):
        write_rph(tmp_path / "x.rph", voxel_index=np.zeros((1, 3), np.int32),
                  substrate_id=np.zeros((1, 1), np.int16),
                  geometric_fraction=np.ones((1, 1), np.float32),
                  odf_sh=np.zeros((1, 1, 15), np.float32),
                  substrates=[{"id": "?", "kind": "air", "m0": 1.0}],
                  grid={"shape": [1, 1, 1], "voxel_size_m": [1e-3] * 3}, lmax=4, id="t", license="CC0-1.0", citation="t")


def test_tiers_are_the_intersection_over_packs(tmp_path):
    """A phantom adds no capability: a channel missing from any cited pack is missing from the
    phantom, so `tiers` intersects and `require` refuses rather than silently dropping it."""
    p = _minimal(tmp_path, [[0.5, 0.3, 0.2]])
    ph = read_rph(p)
    ph.substrates[0].update(embedded=True, pack_meta={
        "replay_envelope": {"gradient": True, "bulk_relaxation": True, "field": False}})
    assert ph.tiers() == {"gradient", "bulk_relaxation"}
    ph.require("gradient", "bulk_relaxation")
    with pytest.raises(ValueError, match="cannot serve"):
        ph.require("field")


def _gaussian_axis_band(a):
    """``(L, eps)`` for the kernel ``exp(-a (1 - t^2))``, ``a >= 0``: its Chebyshev series (:func:`_chebyshev_band`),
    which with ``t^2 = (1 + T_2(t)) / 2`` has the ``T_{2k}`` coefficient ``2 exp(-a/2) I_k(a/2)`` and so needs about
    ``11 sqrt(a)`` orders; the interpolant is taken well above that."""
    return _chebyshev_band(lambda t: np.exp(-float(a) * (1.0 - np.asarray(t) ** 2)),
                           degree=int(14 * np.sqrt(a)) + 64)


def _zeppelin_phantom_memory_case():
    """One voxel with perpendicular encoding and an axially symmetric Gaussian compartment."""
    import hashlib
    import json
    from pathlib import Path

    from dmipy_analytic.gaussian import zeppelin_btensor
    import dmipy_replay as dr
    from dmipy_replay.phantom import Fan, Frames, Grid, PackSubstrate, Peaks, Phantom, Watson
    from dmipy_replay.replay.pose import analytic_pose_response
    from dmipy_replay.replay.so3 import sphere_quadrature

    class Zeppelin:
        kind, name, m0, oriented, tissue = "analytic", "zeppelin", 1.0, True, None
        axial, radial = 1.7e-9, 0.3e-9
        axially_symmetric_about_gradient = True

        def to_meta(self):
            return {"id": self.name, "kind": self.kind, "m0": self.m0,
                    "model": "gaussian:Zeppelin", "params": {}, "oriented": self.oriented}

        def response(self, seq, pose):
            return zeppelin_btensor(seq.btensor(), pose[:, 2], self.axial, self.radial)

        def angular_band(self, seq):
            # exp(-b (radial + (axial - radial) x^2)) with x the cosine to the encoding axis: a Gaussian in x
            return _gaussian_axis_band(float(np.max(np.trace(seq.btensor(), axis1=-2, axis2=-1))) * (self.axial - self.radial))

    path = Path(__file__).parent / "data" / "cylinder.rpk"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "c7370ac806261324db3601d6e4622eb87b78a7761f5581ae50446a344f4508a4"
    pack = dr.read_rpk(path, allow_uncertified=True)
    time = pack.T_window
    seq = dr.pgse([[1, 0, 0]], 0.2 * time, 0.5 * time, bvalues=[5e9], TE=0.95 * time, slew_rate=np.inf)
    grid = Grid(shape=(1, 1, 1), voxel_size_m=(1e-3, 1e-3, 1e-3))
    cylinder, zeppelin = PackSubstrate(pack, m0=1.0, allow_uncertified=True), Zeppelin()
    z = np.array([0.0, 0.0, 1.0]).reshape(grid.shape + (3,))
    peaks = Peaks(z)
    frames = Frames(np.eye(3).reshape(grid.shape + (3, 3)))
    watson = Watson(mu=z, kappa=3.0, lmax=32)

    def signal(field, fractions):
        phantom = Phantom.compose(grid, fractions={s: np.full(grid.shape, w) for s, w in fractions.items()},
                                  orientation={s: field for s in fractions})
        return phantom.replay(seq, complex_signal=True).ravel()

    for field in (peaks, frames):
        mix = signal(field, {cylinder: 0.5, zeppelin: 0.5})
        direct = zeppelin.response(seq, pose=np.eye(3))
        npt.assert_allclose(2 * mix - signal(field, {cylinder: 1.0}), direct, rtol=0, atol=2e-15)

    mix = signal(watson, {cylinder: 0.5, zeppelin: 0.5})
    dispersed = 2 * mix - signal(watson, {cylinder: 1.0})
    dirs, weights = sphere_quadrature(72, 144)
    w = weights * np.exp(3 * dirs[:, 2] ** 2)
    b = seq.btensor()[0, 0, 0]
    kernel = np.exp(-b * (zeppelin.radial + (zeppelin.axial - zeppelin.radial) * dirs[:, 0] ** 2))
    direct = (w @ kernel) / w.sum()
    response = analytic_pose_response(zeppelin, seq, keep=(32, 0))
    assert 0 < response.lmax < 32, response.lmax
    # The phantom stores the ODF in float32. Include its storage rounding in the comparison.
    error = float(np.abs(dispersed[0] - direct))
    stored = watson.coeffs.astype(np.float32).astype(np.float64)
    storage_bound = np.sqrt(4 * np.pi) * np.linalg.norm(stored - watson.coeffs)
    assert error <= response.misfit[0] + storage_bound + 2e-15, (error, response.misfit, storage_bound)
    fan = Fan(np.eye(3).reshape(grid.shape + (3, 3)), kappa=(2.0, 5.0), roll_kappa=4.0)
    w = weights * np.exp(-2 * dirs[:, 0] ** 2 - 5 * dirs[:, 1] ** 2)
    direct = (w @ kernel) / w.sum()
    fan_bound = analytic_pose_response(zeppelin, seq).misfit[0]
    npt.assert_allclose(signal(fan, {zeppelin: 1.0}), direct, rtol=0, atol=fan_bound + 2e-15)
    # Linux resets this high-water mark on exec, so earlier tests in the parent
    # (including torch imports) cannot inflate the child's measured peak.
    status = Path("/proc/self/status").read_text()
    peak_rss_kib = next(int(line.split()[1]) for line in status.splitlines() if line.startswith("VmHWM:"))
    print(json.dumps({"peak_rss_kib": peak_rss_kib, "watson_error": error,
                      "analytic_tail_and_check": float(response.misfit[0]), "odf_storage_bound": float(storage_bound)}))


def test_one_voxel_zeppelin_replay_stays_under_500_mb():
    pytest.importorskip("scipy")
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys

    child = """
import resource
import runpy
import sys
# Make a dense allocation fail in the child before it can exhaust the host.
resource.setrlimit(resource.RLIMIT_AS, (900_000_000, 900_000_000))
runpy.run_path(sys.argv[1])["_zeppelin_phantom_memory_case"]()
"""
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    run = subprocess.run([sys.executable, "-c", child, str(Path(__file__).resolve())],
                         capture_output=True, text=True, env=env, timeout=90)
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    print(result)
    assert result["peak_rss_kib"] * 1024 < 500_000_000, result


# ---------------------------------------------------------------- the analytic pose projection (replay/pose.py)


class _AxisForm:
    """An axially symmetric test compartment: ``exp(-a (1 - t^2))`` per measurement, with ``t`` the cosine of
    the angle between the substrate axis (the pose's third column) and the row's encoding direction. Sharp in
    ``t`` for large ``a`` -- the shape the analytic projection's error bound has to answer for."""

    oriented = True
    axially_symmetric_about_gradient = True
    kind, name, m0, tissue = "analytic", "test-axis-form", 1.0, None

    def __init__(self, a):
        self.a = float(a)

    def response(self, seq, pose=None):
        d = np.asarray(seq.encoding.gradient_directions, np.float64).reshape(-1, 3)
        d = d / np.linalg.norm(d, axis=1, keepdims=True)
        n = np.asarray(pose, np.float64).reshape(3, 3)[:, 2] if pose is not None else np.array([0.0, 0.0, 1.0])
        t = np.clip(d @ n, -1.0, 1.0)
        return np.exp(-self.a * (1.0 - t ** 2)).astype(np.complex128)

    def angular_band(self, seq):
        return _gaussian_axis_band(self.a)

    def to_meta(self):
        return {"id": self.name, "kind": self.kind, "m0": self.m0, "model": "test:AxisForm", "params": {}}


def _analytic_seq(dirs, b=1e9):
    import dmipy_replay as dr
    dirs = np.asarray(dirs, np.float64).reshape(-1, 3)
    return dr.pgse(dirs, 0.006, 0.02, bvalues=np.full(len(dirs), b), n_t=200)


def test_declared_axial_form_keeps_the_meridian_rule(monkeypatch):
    from dmipy_replay.replay import so3
    from dmipy_replay.replay.pose import analytic_pose_response
    seq = _analytic_seq([[0.0, 0.0, 1.0]])
    form = _AxisForm(3.0)

    def reject_sphere(*args):
        pytest.fail("the declared axial form should use the meridian rule")

    monkeypatch.setattr(so3, "sphere_quadrature", reject_sphere)
    result = analytic_pose_response(form, seq, keep=(0, 0))
    nodes, weights = so3.leggauss(17)
    expected = 0.5 * (weights @ np.exp(-form.a * (1.0 - nodes ** 2)))
    got = result.compose(so3.Distribution.uniform(result.lmax, result.nmax))[0]
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=2e-15)


def test_the_zonal_projection_reads_a_two_dimensional_unique_inverse(monkeypatch):
    """NumPy 2.0.0 returns ``np.unique(..., axis=0, return_inverse=True)``'s inverse with the input's shape --
    ``(n, 1)`` -- and the numpy-floor CI leg pins exactly that version, where the dispersed analytic replay
    crashed with ``IndexError: too many indices for array``. Read as 1-D, every supported NumPy gives the
    same coefficients."""
    from dmipy_replay.replay.pose import analytic_pose_response
    seq = _analytic_seq([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    ref = analytic_pose_response(_AxisForm(3.0), seq, keep=(8, 0))

    real_unique = np.unique

    def unique_2d_inverse(a, axis=None, return_inverse=False):
        out = real_unique(a, axis=axis, return_inverse=return_inverse)
        if return_inverse and axis == 0:                      # NumPy 2.0.0's inverse shape for axis=0
            rows, inv = out
            return rows, np.asarray(inv).reshape(-1, 1)
        return out

    monkeypatch.setattr(np, "unique", unique_2d_inverse)
    got = analytic_pose_response(_AxisForm(3.0), seq, keep=(8, 0))
    np.testing.assert_array_equal(got.coeffs, ref.coeffs)
    np.testing.assert_array_equal(got.misfit, ref.misfit)
    assert got.lmax == ref.lmax


def test_a_sharp_kernel_is_refused_or_computed_within_its_bound():
    """A kernel whose angular feature both of the old grids missed -- ``exp(-a (1 - t^2))`` at ``a = 1e5``,
    whose peak at ``t = ±1`` is far narrower than the gap between the last Gauss node and the endpoint at
    the default order -- used to be accepted silently: the old error estimate, the gap between two grids
    that both read ~0, reported a misfit of ~1e-70 while the true powder signal is ~3e-3. It must now be
    refused by name, or computed within the bound it reports; and a sharp kernel given the band and grid it
    needs must be computed within that bound. (The form now states its band, so the very sharp one is refused
    by that band, past what the projection computes.)"""
    from dmipy_replay.replay import so3
    from dmipy_replay.replay.pose import analytic_pose_response
    seq = _analytic_seq([[0.0, 0.0, 1.0]])
    t = np.linspace(-1.0, 1.0, 400001)
    computed = 0
    for a, kw in ((1e5, {}), (300.0, {"l_cap": 256}), (3.0, {})):
        true = 0.5 * np.trapezoid(np.exp(-a * (1.0 - t ** 2)), t)     # the isotropic composition, directly
        try:
            r = analytic_pose_response(_AxisForm(a), seq, **kw)
        except ValueError as e:
            assert "angular band" in str(e) or "tail" in str(e), e
            continue                                                # refused by name: acceptable
        computed += 1
        composed = r.compose(so3.Distribution.uniform(r.lmax, r.nmax))
        assert abs(composed[0] - true) <= r.misfit[0] + 1e-12, (a, composed[0], true, r.misfit[0])
    assert computed >= 1                                             # the computable cases are computed


def test_the_projection_evaluates_only_the_rows_each_node_needs():
    """With every measurement a distinct direction, the zonal projection used to evaluate the whole
    acquisition once per node per direction and then slice -- 10,752 row evaluations for 16 measurements,
    growing quadratically (43,008 for 32, 172,032 for 64). It now evaluates only the rows each node and
    direction needs, so the count grows linearly."""
    from dmipy_replay.replay.pose import analytic_pose_response

    class CountingForm(_AxisForm):
        def __init__(self, a):
            super().__init__(a)
            self.rows_evaluated = 0

        def response(self, seq, pose=None):
            self.rows_evaluated += int(seq.n_meas)
            return super().response(seq, pose)

    rng = np.random.default_rng(7)
    counts = []
    for n in (16, 32, 64):
        d = rng.normal(size=(n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        form = CountingForm(3.0)
        analytic_pose_response(form, _analytic_seq(d), keep=(8, 0))
        counts.append(form.rows_evaluated)
    assert counts[0] > 0
    assert counts[1] < 3 * counts[0] and counts[2] < 3 * counts[1], counts      # linear, not quadratic


class _RingForm:
    """A smooth, even axial response with Gaussian rings at ``t = ±centre`` of width ``sigma`` -- a kernel with a
    feature narrower than the gaps of every rule the projection uses, which no finite sampling of it can
    bound. It states no band unless it is given one."""

    oriented = True
    axially_symmetric_about_gradient = True
    kind, name, m0, tissue = "analytic", "test-ring-form", 1.0, None

    def __init__(self, centre, sigma, band=None):
        self.centre, self.sigma, self.band = float(centre), float(sigma), band

    def kernel(self, t):
        t = np.asarray(t, np.float64)
        return np.exp(-0.5 * ((t - self.centre) / self.sigma) ** 2) + np.exp(-0.5 * ((t + self.centre) / self.sigma) ** 2)

    def response(self, seq, pose=None):
        d = np.asarray(seq.encoding.gradient_directions, np.float64).reshape(-1, 3)
        d = d / np.linalg.norm(d, axis=1, keepdims=True)
        n = np.asarray(pose, np.float64).reshape(3, 3)[:, 2] if pose is not None else np.array([0.0, 0.0, 1.0])
        return self.kernel(np.clip(d @ n, -1.0, 1.0)).astype(np.complex128)

    def to_meta(self):
        return {"id": self.name, "kind": self.kind, "m0": self.m0, "model": "test:RingForm", "params": {}}


def _chebyshev_band(kernel, floor=1e-11, degree=1000):
    """``(L, eps)`` of an even kernel on ``[-1, 1]``: the smallest even ``L`` whose dropped Chebyshev coefficients
    (from the degree-``degree`` interpolant, which resolves the kernel to rounding) sum below ``floor`` (above the
    rounding noise the dropped coefficients themselves carry); ``eps`` is that sum (``|T_n| <= 1``) plus the
    interpolation's own ``1e-15``."""
    c = np.polynomial.chebyshev.chebinterpolate(kernel, degree)
    tails = np.concatenate((np.cumsum(np.abs(c)[::-1])[::-1], [0.0]))          # tails[k] = sum_{n >= k} |c_n|
    L = int(np.argmax(tails[1:] <= floor))                                        # drop n > L
    L += L % 2
    return L, float(tails[L + 1] + 1e-15)


def test_a_ring_kernel_between_the_nodes_is_refused_for_want_of_a_band_limit():
    """The kernel the verify found: even, smooth, with Gaussian rings at ``t = ±0.059`` of width ``0.003``, which
    falls between both projection rules and every off-grid sample. Its isotropic signal is ``5.3e-3``; the
    projection used to return ``1.9e-169`` with a misfit of ``2e-43`` and a one-voxel Watson replay did the same.
    A form that states no band is refused by name -- at the projection and through ``Phantom.replay`` -- and
    one that states its true band, which is far past what is computed, is refused by that band."""
    from dmipy_replay.replay.pose import analytic_pose_response
    seq = _analytic_seq([[0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="angular band limit, which is not established"):
        analytic_pose_response(_RingForm(0.059, 0.003), seq, keep=(0, 0))
    honest = _RingForm(0.059, 0.003)
    honest.angular_band = lambda s: _chebyshev_band(honest.kernel, degree=3000, floor=1e-8)
    assert honest.angular_band(seq)[0] > 256
    with pytest.raises(ValueError, match="declares an angular band of"):
        analytic_pose_response(honest, seq, keep=(0, 0))


def test_an_undeclared_form_is_refused_through_a_phantom_replay():
    from dmipy_replay.phantom import Grid, Phantom, Watson
    grid = Grid(shape=(1, 1, 1), voxel_size_m=(1e-3, 1e-3, 1e-3))
    z = np.array([0.0, 0.0, 1.0]).reshape(grid.shape + (3,))
    form = _RingForm(0.059, 0.003)
    phantom = Phantom.compose(grid, fractions={form: np.ones(grid.shape)},
                              orientation={form: Watson(mu=z, kappa=0.0, lmax=8)})
    with pytest.raises(ValueError, match="not established"):
        phantom.replay(_analytic_seq([[0.0, 0.0, 1.0]]), complex_signal=True)


def test_a_ring_kernel_with_an_established_band_is_computed_within_its_bound():
    """The same family with a band the projection resolves (rings at ``±0.5`` of width ``0.1``): given its band
    the powder signal is computed within the reported bound of the independently integrated one."""
    from dmipy_replay.replay import so3
    from dmipy_replay.replay.pose import analytic_pose_response
    form = _RingForm(0.5, 0.1)
    band = _chebyshev_band(form.kernel)
    assert band[0] <= 256
    form.angular_band = lambda s: band
    seq = _analytic_seq([[0.0, 0.0, 1.0]])
    t = np.linspace(-1.0, 1.0, 400001)
    true = 0.5 * np.trapezoid(form.kernel(t), t)
    for kw in ({"keep": (0, 0)}, {"l_cap": 256}):                    # an isotropic read, and the whole band
        r = analytic_pose_response(form, seq, **kw)
        composed = r.compose(so3.Distribution.uniform(r.lmax, r.nmax))
        assert abs(composed[0] - true) <= r.misfit[0] + 1e-12, (kw, composed[0], true, r.misfit[0])
    assert r.misfit[0] < 1e-6 and abs(composed[0] - true) < 1e-9     # with the whole band the bound is tight


@pytest.mark.parametrize("near_collinear", [False, True], ids=["collinear", "near-collinear"])
def test_exact_transverse_polynomial_respects_its_bound(near_collinear):
    from dmipy_replay.phantom import Grid, Phantom, Watson
    from dmipy_replay.replay import so3
    from dmipy_replay.replay.pose import analytic_pose_response

    degree = 256
    sample = 10

    class Transverse:
        kind, name, m0, oriented, tissue = "analytic", "transverse", 1.0, True, None

        def to_meta(self):
            return {"id": self.name, "kind": self.kind, "m0": self.m0,
                    "model": "test:Transverse", "params": {}, "oriented": self.oriented}

        def angular_band(self, seq):
            return degree, 0.0

        def response(self, seq, pose):
            if near_collinear:
                transverse = seq.G[:, sample, :2]
                transverse = transverse / np.linalg.norm(transverse, axis=1, keepdims=True)
                return (transverse @ pose[:2, 2]) ** degree
            return np.full(seq.n_meas, pose[1, 2] ** degree)

    form = Transverse()
    seq = _analytic_seq([[0.0, 0.0, 1.0]])
    if near_collinear:
        gradient = seq.G.copy()
        gradient[0, sample, 1] = 1e-13 * np.max(np.abs(gradient))
        seq = seq.with_gradient(gradient)
    result = analytic_pose_response(form, seq, keep=(0, 0))
    got = result.compose(so3.Distribution.uniform(result.lmax, result.nmax))[0]
    expected = 1.0 / (degree + 1)
    assert abs(got - expected) <= result.misfit[0]
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-13)

    grid = Grid(shape=(1, 1, 1), voxel_size_m=(1e-3, 1e-3, 1e-3))
    z = np.array([0.0, 0.0, 1.0]).reshape(grid.shape + (3,))
    phantom = Phantom.compose(grid, fractions={form: np.ones(grid.shape)},
                              orientation={form: Watson(mu=z, kappa=0.0, lmax=0)})
    replayed = phantom.replay(seq, complex_signal=True).item()
    assert abs(replayed - expected) <= result.misfit[0]
    np.testing.assert_allclose(replayed, expected, rtol=np.finfo(np.float32).eps, atol=0.0)
