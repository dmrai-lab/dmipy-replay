"""The field-scope rule: the per-compartment declaration, the named refusal of ``varying``, and the oracle.

The declaration (:func:`dmipy_replay.replay.orbit.field_scopes`) is decided from each pack's declared field
structure; the refusal (:func:`check_field_scope`) is the one gate of every orientation-average read. The oracle is
the small committed fixture ``tests/data/field_scope_oracle.npz`` (maker script beside it, sha256 checked here):
per walker a phase vector, a field phase and a compartment, on an exactly orbit-symmetric ensemble, where the naive
read and the diffusion-only rotated read are compared by compartment — zero bias where the declaration says
``uniform``, the exact cross-term bias where it says ``varying``.

Real packs carry the declaration and the refusal; the fixture carries the bias physics, because no committed pack
combines a walked uniform-field compartment with a readable field channel at a field strength where the bias
exceeds the Monte-Carlo noise (measured: the certified envelopes give bias/noise ratios of order 1).
"""
import dataclasses
import hashlib
import json
import types
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay import orbit

DATA = Path(__file__).parent / "data"

SHA256 = {
    "cylinder.rpk": "c7370ac806261324db3601d6e4622eb87b78a7761f5581ae50446a344f4508a4",
    "sphere.rpk": "1cd01944856a595d8d06f0129db1cfd701261200286dd0467b562abb1fd50d72",
    "field.rpk": "929970ee7cddc9ffb7f8fbc03baefbc31671640f35dc75f20af025d54c8c054b",
    "plane_linear_field.rpk": "d6528bc6fcf05eeaf4fb968c8bc4b540ff9bb38668b64b0d1b3c52f5eb3bf6c9",
    "host_dither/cell_plain.rpk": "cbb254a12bcb51684284e17e4b601b51d3f18e641c5488c39abf9b1f47d75569",
    "host_dither/lumen_dither_linked.rpk": "391afcf8bda72a01809cd6d8bdaf53a92f50b4a811deea41cd0f6245638ee792",
    "slab_exchange.rpk": "ce8f3ff08d081eb09689bc494b912e02c3ce0f41306e45b8216668bf646f821f",
    "field_scope_oracle.npz": "1167fa5660a34faea124c91756f351c6cb49f997de91ba357f35880cbfd26047",
}


def pack_of(name):
    path = DATA / name
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == SHA256[name], f"{name}: sha256 {digest} != pinned {SHA256[name]}"
    return dr.read_rpk(path, allow_uncertified=True)


def scanner_x(field_T=7.0):
    return dataclasses.replace(dr.ScannerLimits.of("connectom"), field_T=field_T, b0_axis=(1.0, 0.0, 0.0))


def gre_cell(d, b):
    """An unrefocused gradient echo inside the cell packs' two 0.25 ms windows (field term active)."""
    d = np.atleast_2d(d)
    return dr.gre(0.00045, gradient_directions=d, gradient_strengths=[0.25] * len(d), delta=5e-5, Delta=1.2e-4,
                 n_t=400, slew_rate=1e5)


def se_cell(d, b):
    """A refocused spin echo inside the same windows (no field term)."""
    d = np.atleast_2d(d)
    return dr.pgse(d, 8e-5, 1.2e-4, gradient_strengths=[0.29] * len(d), slew_rate=1e5, n_t=400)


def gre_field(d, b):
    """The unrefocused 6 ms gradient echo of tests/test_orbit.py on field.rpk."""
    d = np.atleast_2d(d)
    return dr.gre(0.006, gradient_directions=d, bvalues=b, delta=0.0005, Delta=0.002, n_t=200)


def pgse_cyl(d, b):
    d = np.atleast_2d(d)
    return dr.pgse(d, 0.006, 0.02, bvalues=b, n_t=200)


CELL_TISSUE = dr.Tissue(chi_iso=5e-7, chi_aniso=-2e-7)
FIELD_TISSUE = dr.Tissue(chi_iso=-1e-7, chi_aniso=-1e-7)


# --------------------------------------------------------------------------- the declaration


def test_field_scopes_are_decided_from_the_declared_structure():
    cell = pack_of("host_dither/cell_plain.rpk")
    assert orbit.field_scopes(cell) == {"extra": "varying", "intra_sealed": "uniform",
                                        "myelin": "varying", "intra_exchanging": "varying"}
    # the DiSCo pack's strand superposition is not a structure this reader decides: conservative varying
    assert orbit.field_scopes(pack_of("field.rpk")) == {"extra": "varying", "intra": "varying", "myelin": "varying"}
    # a prescribed grid field with no source record: conservative varying
    assert orbit.field_scopes(pack_of("plane_linear_field.rpk")) == {"extra": "varying", "intra": "varying"}
    # no magnetic pool: the field is identically zero
    assert orbit.field_scopes(pack_of("cylinder.rpk")) == {"extra": "off", "intra": "off"}
    assert orbit.field_scopes(pack_of("sphere.rpk")) == {"extra": "off", "intra": "off"}


def test_symmetry_is_decided_from_the_declared_structure():
    assert orbit.symmetry(pack_of("cylinder.rpk")) == ("axial", (0.0, 0.0, 1.0))
    assert orbit.symmetry(pack_of("sphere.rpk")) == ("full",)
    # a lattice of off-axis cylinders, curved strands, a permeable slab: no declared symmetry
    assert orbit.symmetry(pack_of("host_dither/cell_plain.rpk")) is None
    assert orbit.symmetry(pack_of("host_dither/lumen_dither_linked.rpk")) is None
    assert orbit.symmetry(pack_of("field.rpk")) is None
    assert orbit.symmetry(pack_of("plane_linear_field.rpk")) is None
    assert orbit.symmetry(pack_of("slab_exchange.rpk")) is None


def test_an_undeclared_physical_value_is_refused_not_guessed():
    """A missing axis, centre or frame axis is not read as z or the origin: the declaration is undecidable and
    :func:`symmetry` answers ``None``, where the same structure fully declared answers its symmetry."""

    def stub(sub):
        return types.SimpleNamespace(meta={"substrate": sub})

    base = {
        "seeding": {"rule": "uniform_by_volume", "pools": [0]},
        "domain": {"box_min": [-1.0, -1.0, -1.0], "box_max": [1.0, 1.0, 1.0]},
        "frame": {"axis": [0.0, 0.0, 1.0]},
        "pools": [{"name": "intra"}],
    }
    wall = {"inside_pool": 0, "outside_pool": 0,
            "permeability": {"in_to_out": 0, "out_to_in": 0},
            "mt_reactivity": {"inside": 0, "outside": 0},
            "surface": {"kind": "cylinder", "axis": [0.0, 0.0, 1.0], "center": [0.0, 0.0, 0.0], "radius": 0.5}}
    # fully declared: axial about z
    assert orbit.symmetry(stub({**base, "walls": [wall]})) == ("axial", (0.0, 0.0, 1.0))
    # the cylinder axis undeclared: not guessed z
    no_axis = {**wall, "surface": {k: v for k, v in wall["surface"].items() if k != "axis"}}
    assert orbit.symmetry(stub({**base, "walls": [no_axis]})) is None
    # the cylinder centre undeclared: not guessed the origin
    no_center = {**wall, "surface": {k: v for k, v in wall["surface"].items() if k != "center"}}
    assert orbit.symmetry(stub({**base, "walls": [no_center]})) is None
    # the frame axis undeclared: not guessed z
    no_frame = {k: v for k, v in base.items() if k != "frame"}
    assert orbit.symmetry(stub({**no_frame, "walls": [wall]})) is None
    # a sphere wall without a declared centre: not guessed the origin, so no full symmetry
    sphere = {**wall, "surface": {"kind": "sphere", "radius": 0.5}}
    assert orbit.symmetry(stub({**base, "walls": [sphere]})) is None
    sphere_ok = {**wall, "surface": {"kind": "sphere", "center": [0.0, 0.0, 0.0], "radius": 0.5}}
    assert orbit.symmetry(stub({**base, "walls": [sphere_ok]})) == ("full",)


# --------------------------------------------------------------------------- the refusal


def test_a_varying_compartment_read_is_refused_by_name():
    """The plant-catching test: a field-active read on a varying compartment must be refused, naming it."""
    cell = pack_of("host_dither/cell_plain.rpk")
    for compartment, name in ((0, "extra"), (3, "intra_exchanging")):
        with pytest.raises(ValueError, match="susceptibility-field term") as exc:
            orbit.phase_vectors(cell, gre_cell, [1e5], tissue=CELL_TISSUE, scanner=scanner_x(),
                                compartment=compartment, tol=None)
        assert "varying" in str(exc.value) and name in str(exc.value)
        with pytest.raises(ValueError, match="varying"):
            orbit.axial_read(cell, gre_cell, [1e5], np.pi / 2, tissue=CELL_TISSUE, scanner=scanner_x(),
                             compartment=compartment, tol=None)
    with pytest.raises(ValueError, match="varying") as exc:
        orbit.phase_vectors(cell, gre_cell, [1e5], tissue=CELL_TISSUE, scanner=scanner_x(), tol=None)
    assert "extra" in str(exc.value) and "intra_exchanging" in str(exc.value)
    # the strand-superposition pack: every compartment varying, refused with the same named reason
    with pytest.raises(ValueError, match="susceptibility-field term"):
        orbit.phase_vectors(pack_of("field.rpk"), gre_field, [1e5], tissue=FIELD_TISSUE, scanner=scanner_x(3.0),
                            tol=None)


def test_a_field_free_read_passes_the_scope_gate():
    """A refocused read carries no field term: the scope gate passes (phase_vectors serves), and the symmetry gate
    — checked after it — is what refuses on a pack with no declared symmetry."""
    cell = pack_of("host_dither/cell_plain.rpk")
    w, ew, M, Phi = orbit.phase_vectors(cell, se_cell, [1e5], compartment=0, tol=None)
    assert Phi is None and M.shape == (cell.n_walkers, 1, 3)
    with pytest.raises(ValueError, match="no symmetry"):
        orbit.axial_read(cell, se_cell, [1e5], np.pi / 2, compartment=0, tol=None)
    # a uniform compartment passes the scope gate too (the selection then finds no walkers in this pack)
    with pytest.raises(ValueError, match="matched no walkers"):
        orbit.phase_vectors(cell, gre_cell, [1e5], tissue=CELL_TISSUE, scanner=scanner_x(), compartment=1, tol=None)


def test_the_served_reads_on_symmetric_field_free_packs():
    """The reads that need no scipy (the sinc form, the refusals that fire before any J0): the full-rotation read
    on a fully symmetric pack, the sphere average refused on an axially symmetric pack (it would read the powder
    mean), and an axis the declared symmetry does not allow."""
    sph = pack_of("sphere.rpk")
    res2 = orbit.full_read(sph, pgse_cyl, np.array([4e9]), bernstein=0.05)
    assert res2.estimator == "full-orbit" and "full rotational symmetry" in res2.reason
    cyl = pack_of("cylinder.rpk")
    with pytest.raises(ValueError, match="full rotational symmetry"):
        orbit.full_read(cyl, pgse_cyl, np.array([1e9]))
    with pytest.raises(ValueError, match="declares axial symmetry"):
        orbit.axial_read(cyl, pgse_cyl, np.array([1e9, 3e9]), np.pi / 2, axis=(1.0, 0.0, 0.0))


def test_the_axial_read_served_states_its_estimator_and_bound():
    """The axial read on a symmetric field-free pack, with its standard error and empirical-Bernstein bound. J0
    needs scipy (the ``pose`` extra), so this test skips where the extra is not installed, as the repo's other J0
    tests do; the extras lane runs it."""
    pytest.importorskip("scipy")
    cyl = pack_of("cylinder.rpk")
    b = np.array([1e9, 3e9])
    res = orbit.axial_read(cyl, pgse_cyl, b, np.pi / 2)
    assert res.estimator == "axial-orbit"
    assert "axial symmetry" in res.reason and "field off" in res.reason
    assert res.value.shape == (2,) and res.se.shape == (2,) and res.bound is None
    res_b = orbit.axial_read(cyl, pgse_cyl, b, np.pi / 2, bernstein=0.05)
    assert res_b.bound is not None and np.all(res_b.bound > res_b.se)


def test_the_orbit_average_keeps_the_expectation_and_lowers_the_se():
    """On a symmetric field-free pack the averaged read and the naive mean agree within the naive SE, and the
    averaged SE is the smaller (the steward note's variance-drop check, at the read level). J0 needs scipy (the
    ``pose`` extra): skips where it is not installed, as the repo's other J0 tests do."""
    pytest.importorskip("scipy")
    cyl = pack_of("cylinder.rpk")
    b = np.array([1e9, 3e9])
    res = orbit.axial_read(cyl, pgse_cyl, b, np.pi / 2)
    w, ew, M, Phi = orbit.phase_vectors(cyl, pgse_cyl, b)
    assert Phi is None
    n = np.array([1.0, 0.0, 0.0])
    for k in range(b.size):
        f_naive = np.exp(1j * (M[:, k, :] @ n))
        v_naive, se_naive, _ = orbit.ensemble(ew, f_naive, norm=w.sum())
        assert abs(res.value[k] - v_naive) < 5.0 * se_naive
        assert res.se[k] < se_naive


# --------------------------------------------------------------------------- the split on real data


def test_the_split_separates_the_field_phase_on_real_data(monkeypatch):
    """With the declaration forced to uniform (the pack's own structure declares varying), phase_vectors serves a
    field-active read and returns the gradient-only vectors beside the per-walker field phases: n . M + Phi
    reproduces the pack's own phase at an oblique direction."""
    pack = pack_of("field.rpk")
    names = [p["name"] for p in pack.meta["substrate"]["pools"]]
    monkeypatch.setattr(orbit, "field_scopes", lambda p: {name: "uniform" for name in names})
    b = np.array([1e5])
    w, ew, M, Phi = orbit.phase_vectors(pack, gre_field, b, tissue=FIELD_TISSUE, scanner=scanner_x(3.0), tol=None)
    assert Phi is not None and Phi.shape == (pack.n_walkers, 1) and np.abs(Phi).max() > 1e-3
    # the field phase is the same for every coordinate direction (it does not scale with the gradient)
    w2, ew2, phi_on = pack.walker_phases(gre_field(np.eye(3), np.full(3, 1e5)), tissue=FIELD_TISSUE,
                                         scanner=scanner_x(3.0), tol=None)
    phi_on = np.asarray(phi_on).reshape(pack.n_walkers, 1, 3)
    assert np.max(np.abs((phi_on - M) - Phi[:, :, None])) < 1e-9 * max(1.0, np.abs(phi_on).max())
    # n . M + Phi is the pack's own phase at an oblique direction (the existing linearity tolerance)
    n = np.array([[0.6, 0.0, 0.8], [0.0, 1.0, 0.0]])
    _, _, phi_oblique = pack.walker_phases(gre_field(n, np.full(2, 1e5)), tissue=FIELD_TISSUE,
                                          scanner=scanner_x(3.0), tol=None)
    pred = M[:, 0, :] @ n.T + Phi
    scale = max(1.0, float(np.abs(phi_oblique).max()))
    assert np.max(np.abs(np.asarray(phi_oblique) - pred)) < 1e-6 * scale
    # and M is the field-free phase vector
    _, _, M_off, Phi_off = orbit.phase_vectors(pack, gre_field, b, tol=None)
    assert Phi_off is None and np.array_equal(M, M_off)


def test_the_served_field_active_read_states_its_estimator(monkeypatch):
    """With declaration and symmetry forced to allow it, the field-active axial read serves and its values are the
    per-walker orbit averages with the walkers' own field phases. J0 needs scipy (the ``pose`` extra): skips where
    it is not installed."""
    pytest.importorskip("scipy")
    pack = pack_of("field.rpk")
    names = [p["name"] for p in pack.meta["substrate"]["pools"]]
    monkeypatch.setattr(orbit, "field_scopes", lambda p: {name: "uniform" for name in names})
    monkeypatch.setattr(orbit, "symmetry", lambda p: ("axial", (0.0, 0.0, 1.0)))
    b = np.array([1e5])
    res = orbit.axial_read(pack, gre_field, b, np.pi / 2, tissue=FIELD_TISSUE, scanner=scanner_x(3.0), tol=None)
    assert res.estimator == "axial-orbit" and "declared uniform" in res.reason
    w, ew, M, Phi = orbit.phase_vectors(pack, gre_field, b, tissue=FIELD_TISSUE, scanner=scanner_x(3.0), tol=None)
    f = orbit.axial_orbit(M[:, 0, :], np.pi / 2, axis=(0.0, 0.0, 1.0)) * np.exp(1j * Phi[:, 0])
    v, s, _ = orbit.ensemble(ew, f, norm=w.sum())
    assert abs(res.value[0] - v) < 1e-12 and abs(res.se[0] - s) < 1e-12


# --------------------------------------------------------------------------- the oracle fixture


def _oracle():
    path = DATA / "field_scope_oracle.npz"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == SHA256["field_scope_oracle.npz"], f"field_scope_oracle.npz: sha256 {digest} != pinned"
    with np.load(path, allow_pickle=False) as z:
        declaration = json.loads(str(z["declaration"]))
        return z["M"], z["Phi"], z["compartment"], declaration


def _quadrature_rotated(M, Phi, n, n_dirs=512):
    """The diffusion-only rotated read by dense azimuth quadrature about z (independent of the closed form)."""
    al = 2.0 * np.pi * np.arange(n_dirs) / n_dirs
    nx, ny, nz = n
    na = np.stack([nx * np.cos(al) - ny * np.sin(al), nx * np.sin(al) + ny * np.cos(al),
                   np.full_like(al, nz)], axis=-1)
    out = 0.0
    for i in range(0, len(M), 512):
        ph = M[i:i + 512] @ na.T
        out = out + (np.exp(1j * ph).mean(axis=1) * np.exp(1j * Phi[i:i + 512])).sum()
    return out / len(M)


def test_the_oracle_shows_zero_bias_where_declared_uniform():
    """The decisive oracle, the uniform compartment: the naive read and the diffusion-only rotated read agree to
    roundoff. The closed-form rotated read is J0 (scipy, the ``pose`` extra): skips where it is not installed."""
    pytest.importorskip("scipy")
    M, Phi, comp, declaration = _oracle()
    assert declaration["scopes"] == {"intra": "uniform", "myelin": "varying", "extra": "varying"}
    n = np.asarray(declaration["read"]["direction"])
    theta = declaration["read"]["theta"]
    sel = comp == declaration["labels"]["intra"]
    naive = np.exp(1j * (M[sel] @ n + Phi[sel]))
    rotated = orbit.axial_orbit(M[sel], theta, axis=(0.0, 0.0, 1.0)) * np.exp(1j * Phi[sel])
    v_n, _, _ = orbit.ensemble(np.ones(sel.sum()), naive)
    v_r, _, _ = orbit.ensemble(np.ones(sel.sum()), rotated)
    assert abs(v_n - v_r) < 1e-12          # the uniform field phase factors out: zero bias, to roundoff


def test_the_oracle_shows_the_cross_term_bias_where_declared_varying():
    """The decisive oracle, the varying compartments: the cross-term bias is many standard errors and is the exact
    cross-term (the rotated read matches dense azimuth quadrature). J0 needs scipy (the ``pose`` extra): skips
    where it is not installed."""
    pytest.importorskip("scipy")
    M, Phi, comp, declaration = _oracle()
    n = np.asarray(declaration["read"]["direction"])
    theta = declaration["read"]["theta"]
    for name in ("myelin", "extra"):
        sel = comp == declaration["labels"][name]
        Ms, Ps = M[sel], Phi[sel]
        naive = np.exp(1j * (Ms @ n + Ps))
        rotated = orbit.axial_orbit(Ms, theta, axis=(0.0, 0.0, 1.0)) * np.exp(1j * Ps)
        v_n, _, _ = orbit.ensemble(np.ones(sel.sum()), naive)
        v_r, _, _ = orbit.ensemble(np.ones(sel.sum()), rotated)
        d = naive - rotated
        se = np.sqrt((np.abs(d - d.mean()) ** 2).sum()) / sel.sum()
        bias = abs(v_n - v_r)
        assert bias > 20.0 * se, f"{name}: bias {bias:.3e} is not many standard errors ({se:.3e})"
        # the bias is the exact cross-term, not noise and not a closed-form error: the rotated read matches dense
        # azimuth quadrature over the same walkers
        r_quad = _quadrature_rotated(Ms, Ps, n)
        assert abs(v_r - r_quad) < 1e-9
        assert abs(bias - abs(v_n - r_quad)) < 1e-9


# --------------------------------------------------------------------------- the error bar helper


def test_the_ensemble_helper_value_se_and_bound():
    rng = np.random.default_rng(7)
    f = np.exp(1j * rng.normal(scale=0.3, size=4000))
    w = np.ones(4000)
    value, se, bound = orbit.ensemble(w, f, bernstein=0.05)
    assert abs(value - f.mean()) < 1e-15
    assert abs(se - np.std(f) / np.sqrt(4000)) < 1e-12
    assert bound > se
    # the bound covers the error of the mean over repeated draws (seeded, generous margin)
    covered = 0
    trials = 200
    for t in range(trials):
        g = np.exp(1j * rng.normal(scale=0.3, size=4000))
        v, _, bd = orbit.ensemble(w, g, bernstein=0.05)
        covered += abs(v - f.mean()) <= bd + 1e-12   # against the first draw's mean as reference
    assert covered >= 0.80 * trials
    # refused by name: non-uniform weights, |f| > 1, a bad delta
    with pytest.raises(ValueError, match="not all equal"):
        orbit.ensemble(np.arange(1.0, 5.0), np.ones(4), bernstein=0.05)
    with pytest.raises(ValueError, match="\\|f\\| <= 1"):
        orbit.ensemble(np.ones(4), np.full(4, 2.0), bernstein=0.05)
    with pytest.raises(ValueError, match="delta"):
        orbit.ensemble(np.ones(4), np.ones(4), bernstein=1.5)
    v, s, bd = orbit.ensemble(np.ones(4), np.ones(4))
    assert bd is None and abs(v - 1.0) < 1e-15 and s < 1e-15
