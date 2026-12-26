"""The field-scope rule: the per-compartment declaration, the named refusal of ``varying``, and the oracle.

The declaration (:func:`dmipy_replay.replay.orbit.field_scopes`) is decided from each pack's declared field
structure; the refusal (:func:`check_field_scope`) is the one gate of every orientation-average read. The oracle is
the small committed fixture ``tests/data/field_scope_oracle.npz`` (maker script beside it, sha256 checked here):
per walker a phase vector, a field phase and a compartment, on an exactly orbit-symmetric ensemble, where the naive
read and the diffusion-only rotated read are compared by compartment — zero bias where the declaration says
``uniform``, the exact cross-term bias where it says ``varying``.

Real packs carry the declaration and the refusal: the writer-made ``isolated_lumen.rpk`` (maker script beside it,
sha256 checked here) walks ONE isolated myelinated cylinder — its lumen is declared uniform and its field-active
read is served end to end — while the committed cell packs declare a lattice, which is varying. The oracle fixture
carries the bias physics. In the field-on reads sampled on two committed field packs the coupling was of order one paired
standard error — an observation of those reads, not a repository-wide noise claim. The fixture's 6,144 entries per
compartment are 96 base walkers with 64 deterministic azimuth copies each: the copies are not independent, so the
standard errors below are computed from the 96 base walkers.
"""
import copy
import dataclasses
import hashlib
import json
import types
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay import orbit
from dmipy_replay.replay.field import CHANNEL_NAMES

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
    # made by the writer's own assembly path: tests/data/make_isolated_lumen_pack.py
    "isolated_lumen.rpk": "e6a1b0874fb154ed34f78b1cadc4cfd28dd41ff384c770b7910cecedcbd63e59",
    # the writer's own field-source records for all three summation modes: tests/data/make_writer_field_modes.py
    "writer_field_modes.json": "c7c215554ad2b44971f75966c6011488d820c33b6307e5a22a74ca1e3e060229",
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
    """A refocused spin echo inside the same windows. It is field-free only as the read RESOLVES, not by being a
    spin echo: by its plan (the default ``tol=`` drops the echo's residual field modes; ``tol=None`` keeps them and
    the read is then field-active) and by its tissue (the reads below pass no chi, so no term exists at any
    ``tol=``)."""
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
    # the cell's source declares a periodic LATTICE of three hollow cylinders: the field inside a lumen carries the
    # neighbours' and the images' fields (iso_P_xx differs between points of one lumen), so no lumen is uniform even
    # though its wall's radius matches a source radius
    cell_src = cell.meta["compression"]["channels"]["susceptibility_grid"]["source"]
    assert cell_src["summation"] == "lattice" and len(cell_src["inner_radii"]) == 3
    assert orbit.field_scopes(cell) == {"extra": "varying", "intra_sealed": "varying",
                                        "myelin": "varying", "intra_exchanging": "varying"}
    # the DiSCo pack's strand superposition is not a structure this reader decides: conservative varying
    assert orbit.field_scopes(pack_of("field.rpk")) == {"extra": "varying", "intra": "varying", "myelin": "varying"}
    # a prescribed grid field with no source record: conservative varying
    assert orbit.field_scopes(pack_of("plane_linear_field.rpk")) == {"extra": "varying", "intra": "varying"}
    # no magnetic pool: the field is identically zero
    assert orbit.field_scopes(pack_of("cylinder.rpk")) == {"extra": "off", "intra": "off"}
    assert orbit.field_scopes(pack_of("sphere.rpk")) == {"extra": "off", "intra": "off"}


def _isolated_hollow_cylinder():
    """The substrate and source record of ONE isolated hollow cylinder (a lumen, a magnetic sheath, the outside), as
    plain data, the source written as the writer records a field without images (``summation: "none"``, ``L: null``,
    ``periodic`` all false, ``channels`` the writer's own list; the committed ``isolated_lumen.rpk`` carries this
    record): the only structure :func:`field_scopes` declares a lumen uniform for."""
    zero = {"permeability": {"in_to_out": 0, "out_to_in": 0}, "mt_reactivity": {"inside": 0, "outside": 0}}

    def cyl(r):
        return {"kind": "cylinder", "axis": [0.0, 0.0, 1.0], "center": [1e-6, 2e-6, 0.0], "radius": r}

    meta = {
        "substrate": {
            "pools": [{"name": "outside", "susceptibility": None}, {"name": "lumen", "susceptibility": None},
                      {"name": "sheath", "susceptibility": {"chi_iso": None}}],
            "walls": [{"name": "axolemma", "surface": cyl(1.4e-6), "inside_pool": 1, "outside_pool": 2, **zero},
                      {"name": "sheath", "surface": cyl(2.0e-6), "inside_pool": 2, "outside_pool": 0, **zero}]},
        "compression": {"channels": {"susceptibility_grid": {"source": {
            "kind": "hollow_cylinder", "summation": "none", "L": None, "centers": [[1e-6, 2e-6]],
            "inner_radii": [1.4e-6], "outer_radii": [2.0e-6], "periodic": [False, False, False],
            "channels": list(CHANNEL_NAMES), "mean_subtracted": False}}}},
    }
    return meta


def _scopes_of(meta):
    return orbit.field_scopes(types.SimpleNamespace(meta=meta, susceptibility_field="present"))


def test_a_lumen_is_uniform_only_for_the_whole_declared_isolated_structure():
    """Matching inner radii do not make a lumen uniform. The isolated hollow cylinder's lumen is (the one structure
    whose field there is the uniform one); removing or changing any part of the declaration, or declaring the
    lattice the committed cell packs carry, is ``varying`` — never a fallback to ``uniform``."""
    names = ("outside", "lumen", "sheath")
    full = _scopes_of(_isolated_hollow_cylinder())
    assert full == {"outside": "varying", "lumen": "uniform", "sheath": "varying"}

    def varied(edit):
        meta = _isolated_hollow_cylinder()
        edit(meta)
        return _scopes_of(meta)

    src = lambda m: m["compression"]["channels"]["susceptibility_grid"]["source"]
    walls = lambda m: m["substrate"]["walls"]
    edits = {
        "source centres deleted": lambda m: src(m).pop("centers"),
        "source outer radii deleted": lambda m: src(m).pop("outer_radii"),
        "source summation not declared": lambda m: src(m).pop("summation"),
        "source is a lattice": lambda m: src(m).update(summation="lattice"),
        "source is a near / far lattice": lambda m: src(m).update(summation="lattice_near_far"),
        "source summation is the retired spelling": lambda m: src(m).update(summation="isolated"),
        "source summation unknown": lambda m: src(m).update(summation="images"),
        "source states a positive cell side": lambda m: src(m).update(L=8e-6),
        "source cell side not declared": lambda m: src(m).pop("L"),
        "source periodic not declared": lambda m: src(m).pop("periodic"),
        "source periodic on the axis only": lambda m: src(m).update(periodic=[False, False, True]),
        "source periodic of the wrong length": lambda m: src(m).update(periodic=[False, False]),
        "source periodic in the transverse plane": lambda m: src(m).update(periodic=[True, True, False]),
        "source kind unsupported": lambda m: src(m).update(kind="strands"),
        "source centre moved": lambda m: src(m).update(centers=[[0.0, 0.0]]),
        "source outer radius differs from the sheath wall": lambda m: src(m).update(outer_radii=[2.5e-6]),
        "source has a second cylinder": lambda m: src(m).update(
            centers=[[1e-6, 2e-6], [5e-6, 2e-6]], inner_radii=[1.4e-6, 1.4e-6], outer_radii=[2.0e-6, 2.0e-6]),
        "wall centre deleted": lambda m: walls(m)[0]["surface"].pop("center"),
        "sheath wall centre deleted": lambda m: walls(m)[1]["surface"].pop("center"),
        "sheath wall deleted": lambda m: walls(m).pop(1),
        "sheath wall radius differs": lambda m: walls(m)[1]["surface"].update(radius=2.2e-6),
        "wall permeability deleted": lambda m: walls(m)[0].pop("permeability"),
        "a second wall bounds the lumen": lambda m: walls(m).append(
            {**walls(m)[0], "name": "extra", "inside_pool": 0, "outside_pool": 1}),
        "the lumen is itself magnetic": lambda m: m["substrate"]["pools"][1].update(susceptibility={"chi_iso": None}),
        "a second magnetic pool": lambda m: m["substrate"]["pools"][0].update(susceptibility={"chi_iso": None}),
    }
    for what, edit in edits.items():
        got = varied(edit)
        assert got == {n: "varying" for n in names}, f"{what}: {got}"


def test_the_isolated_source_accepts_exactly_the_writers_record():
    """The writer reshapes source centres to TWO coordinates and always emits ``channels`` and
    ``mean_subtracted: false``; ``summation`` is one of ``none`` / ``lattice`` / ``lattice_near_far`` and only ``none``
    can be uniform. The writer-made record (``isolated_lumen.rpk``) is accepted; each record the writer cannot emit —
    three coordinates, no ``channels``, ``mean_subtracted`` true, a numeric string, a non-mapping — is ``varying``."""
    pack = pack_of("isolated_lumen.rpk")
    real = pack.meta["compression"]["channels"]["susceptibility_grid"]["source"]
    assert orbit._isolated_source(real) is not None
    assert orbit.field_scopes(pack)["intra"] == "uniform"
    for summation in ("lattice", "lattice_near_far"):
        assert orbit._isolated_source({**real, "summation": summation}) is None

    def scopes(edit):
        rec = copy.deepcopy(real)
        edit(rec)
        meta = copy.deepcopy(pack.meta)
        meta["compression"]["channels"]["susceptibility_grid"]["source"] = rec
        return orbit.field_scopes(types.SimpleNamespace(meta=meta, susceptibility_field="present"))

    mutations = {
        "three-coordinate centre": lambda r: r.update(centers=[c + [0.0] for c in r["centers"]]),
        "channels missing": lambda r: r.pop("channels"),
        "mean_subtracted true": lambda r: r.update(mean_subtracted=True),
        "mean_subtracted missing": lambda r: r.pop("mean_subtracted"),
        "centre as numeric strings": lambda r: r.update(centers=[["0.0", "0.0"]]),
    }
    for what, edit in mutations.items():
        got = scopes(edit)
        assert set(got.values()) == {"varying"}, f"{what}: {got}"
    assert orbit._isolated_source("hollow_cylinder") is None and orbit._isolated_source(["x"]) is None


def test_the_isolated_source_schema_is_the_writers_record():
    """The schema is the writer's record, not a hand list: its keys EQUAL the committed writer-made fixture
    record's keys (``isolated_lumen.rpk``, sha256 checked), every fixture value satisfies its checker, and the
    fixture's own types are the schema's types — so a key the writer adds, a key the schema invents, or a value
    whose type the schema misstates fails here."""
    pack = pack_of("isolated_lumen.rpk")
    record = pack.meta["compression"]["channels"]["susceptibility_grid"]["source"]
    assert set(orbit.ISOLATED_SOURCE_SCHEMA) == set(record)
    for key, check in orbit.ISOLATED_SOURCE_SCHEMA.items():
        assert check(record[key]), f"{key}: {record[key]!r}"
    assert type(record["kind"]) is str and type(record["summation"]) is str
    assert type(record["centers"]) is list and len(record["centers"]) == 1
    assert all(type(c) is float for c in record["centers"][0])
    assert all(type(r) is float for r in record["inner_radii"] + record["outer_radii"])
    assert record["L"] is None
    assert record["channels"] == list(CHANNEL_NAMES) and all(type(c) is str for c in record["channels"])
    assert type(record["mean_subtracted"]) is bool and record["mean_subtracted"] is False
    assert all(type(p) is bool and not p for p in record["periodic"])
    assert orbit._isolated_source(record) is not None


def _writer_modes():
    """The writer's own field-source records for all three ``summation`` modes (maker script beside the file,
    sha256 checked here)."""
    path = DATA / "writer_field_modes.json"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == SHA256["writer_field_modes.json"], f"writer_field_modes.json: sha256 {digest} != pinned"
    return json.loads(path.read_text())


_DELETE = object()


def _probe_mutation_cases():
    """The review probe's case set, verbatim: the writer's three ``summation`` records, every one-field mutation of
    the ``none`` record, a non-mapping source, and each lattice record with one key replaced by the ``none``
    record's value. Each case carries the outcome the strict schema must give it as ``(predicate, lumen)`` —
    whether :func:`_isolated_source` accepts the record and whether the pack's lumen is declared uniform. Only the
    exact writer record is accepted and uniform; a schema-valid record at another centre passes the predicate but
    is refused by the pack's declared walls."""
    modes = _writer_modes()
    ref = modes["none"]
    pack = pack_of("isolated_lumen.rpk")
    assert pack.meta["compression"]["channels"]["susceptibility_grid"]["source"] == ref
    mutations = {
        "third_coordinate": ("centers", [[*ref["centers"][0], 1e-6]]),
        "numeric_strings": ("centers", [[str(x) for x in ref["centers"][0]]]),
        "mixed_boolean_center": ("centers", [[False, ref["centers"][0][1]]]),
        "shifted_center": ("centers", [[1e-6, 0.0]]),
        "second_center": ("centers", [*ref["centers"], *ref["centers"]]),
        "inner_radius_string": ("inner_radii", [str(ref["inner_radii"][0])]),
        "nonpositive_inner_radius": ("inner_radii", [0.0]),
        "outer_radius_string": ("outer_radii", [str(ref["outer_radii"][0])]),
        "missing_channels": ("channels", _DELETE),
        "null_channels": ("channels", None),
        "empty_channels": ("channels", []),
        "truncated_channels": ("channels", ref["channels"][:-1]),
        "wrong_channels_type": ("channels", "invalid"),
        "mean_subtracted_true": ("mean_subtracted", True),
        "mean_subtracted_zero": ("mean_subtracted", 0),
        "missing_mean_subtracted": ("mean_subtracted", _DELETE),
        "legacy_image_marker": ("n_images", 6),
        "lattice_marker": ("lattice_rows", modes["lattice"]["lattice_rows"]),
        "near_far_marker": ("series_order", modes["lattice_near_far"]["series_order"]),
        "positive_cell_side": ("L", 60e-6),
        "missing_cell_side": ("L", _DELETE),
        "periodic_x": ("periodic", [True, False, False]),
        "numeric_periodic": ("periodic", [0, False, False]),
        "missing_periodic": ("periodic", _DELETE),
        "summation_lattice_only": ("summation", "lattice"),
        "summation_near_far_only": ("summation", "lattice_near_far"),
        "unknown_summation": ("summation", "unknown"),
        "missing_summation": ("summation", _DELETE),
        "wrong_kind": ("kind", "other"),
    }
    cases = [(mode, record, mode == "none", mode == "none") for mode, record in modes.items()]
    for label, (key, value) in mutations.items():
        record = copy.deepcopy(ref)
        if value is _DELETE:
            del record[key]
        else:
            record[key] = value
        cases.append((label, record, label == "shifted_center", False))
    cases.append(("non_mapping_source", "hollow_cylinder", False, False))
    for mode in ("lattice", "lattice_near_far"):
        for key in ("summation", "L", "periodic"):
            cases.append((f"{mode}_replace_{key}", {**modes[mode], key: ref[key]}, False, False))
    return cases


_PROBE_CASES = _probe_mutation_cases()


@pytest.mark.parametrize("label, record, predicate, lumen", _PROBE_CASES, ids=[case[0] for case in _PROBE_CASES])
def test_the_probe_mutations_classify_as_varying(label, record, predicate, lumen):
    """The probe's mutation table, ported: every one-field mutation of the writer's isolated-source record — and
    every record the writer cannot emit for an isolated source — classifies as varying (the strict schema refuses
    it, or the pack's declared walls do), so no pool is declared uniform and a field-active read of the lumen is
    refused. Only the exact writer record is accepted, and it alone declares the lumen uniform."""
    pack = pack_of("isolated_lumen.rpk")
    assert (orbit._isolated_source(record) is not None) == predicate, label
    meta = copy.deepcopy(pack.meta)
    meta["compression"]["channels"]["susceptibility_grid"]["source"] = record
    scopes = orbit.field_scopes(types.SimpleNamespace(meta=meta, susceptibility_field="present"))
    if lumen:
        assert scopes == {"extra": "varying", "intra": "uniform", "myelin": "varying"}, label
    else:
        assert set(scopes.values()) == {"varying"}, f"{label}: {scopes}"


def test_the_writers_own_isolated_lumen_pack_is_uniform_and_served_end_to_end():
    """``isolated_lumen.rpk`` is made by the writer's assembly path from one isolated myelinated cylinder: its source
    record is what the writer declares (``summation: "none"``, no cell side, no periodic axis), nothing typed by hand.
    The lumen is declared uniform, the read of the lumen alone is axially symmetric (its walkers never reach the box;
    the all-pool read reaches the open exterior and is not), and the active gradient-echo read is served with no
    forcing: it equals the direct read along the axis exactly, and carries a bound. The sheath and the exterior stay
    refused. J0 needs scipy (the ``pose`` extra): skips where it is not installed."""
    pytest.importorskip("scipy")
    pack = pack_of("isolated_lumen.rpk")
    src = pack.meta["compression"]["channels"]["susceptibility_grid"]["source"]
    assert (src["kind"], src["summation"], src["L"], src["periodic"]) == ("hollow_cylinder", "none", None,
                                                                         [False, False, False])
    names = [p["name"] for p in pack.meta["substrate"]["pools"]]
    assert orbit.field_scopes(pack) == {"extra": "varying", "intra": "uniform", "myelin": "varying"}
    lumen = names.index("intra")
    assert orbit.symmetry(pack) is None and orbit.symmetry(pack, names.index("extra")) is None
    assert orbit.symmetry(pack, lumen) == ("axial", (0.0, 0.0, 1.0))
    read = dict(tissue=CELL_TISSUE, scanner=scanner_x(), tol=None)
    b = np.array([3e8])
    assert pack.field_term_active(gre_cell(np.eye(3)[:1], b), compartment=lumen, **read)
    res = orbit.axial_read(pack, gre_cell, b, 0.0, compartment=lumen, bernstein=0.05, **read)
    assert res.estimator == "axial-orbit" and "field on" in res.reason and res.bound is not None
    w, ew, phi = pack.walker_phases(gre_cell(np.array([[0.0, 0.0, 1.0]]), b), compartment=lumen, **read)
    assert abs(res.value[0] - np.exp(1j * phi[ew > 0, 0]).mean()) < 1e-12
    assert abs(res.value[0]) > 0.0 and res.bound[0] > 0.0
    # the lumen's field phase is one number: factored out of the average
    _, _, _, Phi = orbit.phase_split(pack, gre_cell, b, compartment=lumen, **read)
    assert np.ptp(Phi[ew > 0, 0]) < 1e-9 and abs(Phi[ew > 0, 0].mean()) > 1e-3
    for pool in ("extra", "myelin"):
        with pytest.raises(ValueError, match="susceptibility-field term"):
            orbit.axial_read(pack, gre_cell, b, 0.0, compartment=names.index(pool), **read)
    with pytest.raises(ValueError, match="susceptibility-field term"):
        orbit.axial_read(pack, gre_cell, b, 0.0, **read)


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


def test_a_reachable_box_declares_no_symmetry():
    """A reflecting or periodic square box has quarter-turn symmetry only, and an average over a continuous azimuth
    needs invariance at every angle: a box the walkers can reach declares no symmetry; a cylinder whose walkers never
    reach the box (seeded inside the wall, wall clear of the box) does."""

    def stub(sub):
        return types.SimpleNamespace(meta={"substrate": sub})

    wall = {"inside_pool": 0, "outside_pool": 1,
            "permeability": {"in_to_out": 0, "out_to_in": 0}, "mt_reactivity": {"inside": 0, "outside": 0},
            "surface": {"kind": "cylinder", "axis": [0.0, 0.0, 1.0], "center": [0.0, 0.0, 0.0], "radius": 0.5}}
    base = {"seeding": {"rule": "uniform_by_volume", "pools": [0]},
            "domain": {"box_min": [-1.0, -1.0, -1.0], "box_max": [1.0, 1.0, 1.0]},
            "frame": {"axis": [0.0, 0.0, 1.0]}, "pools": [{"name": "in"}, {"name": "out"}], "walls": [wall]}
    assert orbit.symmetry(stub(base)) == ("axial", (0.0, 0.0, 1.0))
    # free diffusion in a square box: reachable, quarter-turn only
    assert orbit.symmetry(stub({**base, "walls": []})) is None
    # the outside pool is seeded: its walkers reach the (square) box
    assert orbit.symmetry(stub({**base, "seeding": {"rule": "uniform_by_volume", "pools": [0, 1]}})) is None
    # the wall touches the box
    big = {**wall, "surface": {**wall["surface"], "radius": 1.0}}
    assert orbit.symmetry(stub({**base, "walls": [big]})) is None


# --------------------------------------------------------------------------- the refusal


def test_a_varying_compartment_read_is_refused_by_name():
    """The plant-catching test: a field-active read on a varying compartment must be refused, naming it."""
    cell = pack_of("host_dither/cell_plain.rpk")
    for compartment, name in ((0, "extra"), (3, "intra_exchanging")):
        with pytest.raises(ValueError, match="susceptibility-field term") as exc:
            orbit.phase_split(cell, gre_cell, [1e5], tissue=CELL_TISSUE, scanner=scanner_x(),
                                compartment=compartment, tol=None)
        assert "varying" in str(exc.value) and name in str(exc.value)
        with pytest.raises(ValueError, match="varying"):
            orbit.axial_read(cell, gre_cell, [1e5], np.pi / 2, tissue=CELL_TISSUE, scanner=scanner_x(),
                             compartment=compartment, tol=None)
    with pytest.raises(ValueError, match="varying") as exc:
        orbit.phase_split(cell, gre_cell, [1e5], tissue=CELL_TISSUE, scanner=scanner_x(), tol=None)
    assert "extra" in str(exc.value) and "intra_exchanging" in str(exc.value)
    # the strand-superposition pack: every compartment varying, refused with the same named reason
    with pytest.raises(ValueError, match="susceptibility-field term"):
        orbit.phase_split(pack_of("field.rpk"), gre_field, [1e5], tissue=FIELD_TISSUE, scanner=scanner_x(3.0),
                            tol=None)


def test_a_field_free_read_passes_the_scope_gate():
    """A refocused read carries no field term: the scope gate passes (phase_vectors serves), and the symmetry gate
    — checked after it — is what refuses on a pack with no declared symmetry."""
    cell = pack_of("host_dither/cell_plain.rpk")
    w, ew, M, Phi = orbit.phase_split(cell, se_cell, [1e5], compartment=0, tol=None)
    assert Phi is None and M.shape == (cell.n_walkers, 1, 3)
    with pytest.raises(ValueError, match="no symmetry"):
        orbit.axial_read(cell, se_cell, [1e5], np.pi / 2, compartment=0, tol=None)
    # a uniform compartment passes the scope gate too (the selection then finds no walkers in this pack)
    with pytest.raises(ValueError, match="matched no walkers"):
        orbit.phase_split(cell, gre_cell, [1e5], tissue=CELL_TISSUE, scanner=scanner_x(), compartment=1, tol=None)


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
    averaged SE is smaller. J0 is provided by scipy (the ``pose`` extra)."""
    pytest.importorskip("scipy")
    cyl = pack_of("cylinder.rpk")
    b = np.array([1e9, 3e9])
    res = orbit.axial_read(cyl, pgse_cyl, b, np.pi / 2)
    w, ew, M, Phi = orbit.phase_split(cyl, pgse_cyl, b)
    assert Phi is None
    n = np.array([1.0, 0.0, 0.0])
    for k in range(b.size):
        f_naive = np.exp(1j * (M[:, k, :] @ n))
        v_naive, se_naive, _ = orbit.ensemble(ew, f_naive, norm=w.sum())
        assert abs(res.value[k] - v_naive) < 5.0 * se_naive
        assert res.se[k] < se_naive


# --------------------------------------------------------------------------- the frame of the average


def _direct(pack, direction, b, **read):
    """The pack's own read along one lab direction: the mean of ``exp(i phi_w)``, weighted as the averaged reads."""
    w, ew, phi = pack.walker_phases(pgse_cyl(np.atleast_2d(direction), np.array([b])), **read)
    return orbit.ensemble(ew, np.exp(1j * phi[:, 0]), norm=w.sum())[0]


def test_the_axial_read_acts_on_the_orbit_of_the_posed_substrate():
    """The phase vectors are in the lab frame when the specimen is posed, and the declared axis is the substrate's:
    the read's axis is the pose's image of it. At the polar angle zero the average IS the direct read along the
    axis, so a pack posed with its axis along lab x must read the direct x signal, not the z-axis one; and the average
    is the same number as the unposed average at the same polar angle (pose covariance, per walker). J0 needs scipy
    (the ``pose`` extra): skips where it is not installed."""
    pytest.importorskip("scipy")
    cyl = pack_of("cylinder.rpk")
    b = 3e9
    axis_x = np.array([1.0, 0.0, 0.0])
    on_axis = orbit.axial_read(cyl, pgse_cyl, [b], 0.0, orientation=axis_x)
    assert abs(on_axis.value[0] - _direct(cyl, axis_x, b, orientation=axis_x)) < 1e-9
    # the old frame mix-up read the average about stored z at lab x's polar angle: it was nowhere near
    assert abs(on_axis.value[0] - _direct(cyl, [0.0, 0.0, 1.0], b, orientation=axis_x)) > 1e-2
    for theta in (0.0, np.pi / 3, np.pi / 2):
        posed = orbit.axial_read(cyl, pgse_cyl, [b], theta, orientation=axis_x)
        unposed = orbit.axial_read(cyl, pgse_cyl, [b], theta)
        assert abs(posed.value[0] - unposed.value[0]) < 1e-9
    # an explicit axis is in the phase vectors' frame: the posed axis (lab x) is allowed, stored z is not
    orbit.axial_read(cyl, pgse_cyl, [b], 0.0, orientation=axis_x, axis=axis_x)
    with pytest.raises(ValueError, match="declares axial symmetry"):
        orbit.axial_read(cyl, pgse_cyl, [b], 0.0, orientation=axis_x, axis=(0.0, 0.0, 1.0))
    # a pose given as a rotation matrix of the canonical frame carries the canonical axis to R @ z
    rot = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])        # z -> lab x
    by_matrix = orbit.axial_read(cyl, pgse_cyl, [b], 0.0, orientation=rot)
    assert abs(by_matrix.value[0] - _direct(cyl, rot @ np.array([0.0, 0.0, 1.0]), b, orientation=rot)) < 1e-9


def test_the_axial_read_on_a_pack_whose_stored_frame_is_rotated():
    """The positions are stored in the substrate's frame ``F`` (``d_stored = F d_canonical``) and the declared axis is
    the canonical one: the average's axis in the stored phase-vector frame is ``F axis``. A pack whose stored frame
    is rotated (its frame declared with the structure axis along x) must average about stored x, which at the
    polar angle zero is the direct stored-x read; stored z (the unrotated axis) is not. The frame is declared on a copy
    of the committed cylinder, so the check is of the transformation of the axis, not of the walk."""
    pytest.importorskip("scipy")
    cyl = pack_of("cylinder.rpk")
    F = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])          # canonical z -> stored x
    turned = copy.deepcopy(cyl)
    turned.meta["walk_params"] = dict(turned.meta.get("walk_params") or {}, substrate_frame=F.tolist())
    assert np.allclose(turned.frame_axis, [1.0, 0.0, 0.0])
    b = 3e9
    res = orbit.axial_read(turned, pgse_cyl, [b], 0.0)
    assert abs(res.value[0] - _direct(turned, [1.0, 0.0, 0.0], b)) < 1e-9
    assert abs(res.value[0] - _direct(turned, [0.0, 0.0, 1.0], b)) > 1e-2
    # the frame-aware axis, with a lab pose of the canonical frame on top (stored -> lab is R F^T)
    assert np.allclose(orbit.read_axis(turned, (0.0, 0.0, 1.0)), [1.0, 0.0, 0.0])
    assert np.allclose(orbit.read_axis(turned, (0.0, 0.0, 1.0), np.eye(3)), [0.0, 0.0, 1.0])
    posed = orbit.axial_read(turned, pgse_cyl, [b], 0.0, orientation=np.eye(3))
    assert abs(posed.value[0] - _direct(turned, [0.0, 0.0, 1.0], b, orientation=np.eye(3))) < 1e-9
    with pytest.raises(ValueError, match="declares axial symmetry"):
        orbit.axial_read(turned, pgse_cyl, [b], 0.0, axis=(0.0, 0.0, 1.0))


def test_the_orbit_reads_refuse_selections_that_are_not_orbit_symmetric():
    """A boolean walker mask or caller weights select an ensemble the orbit need not leave invariant (selecting the
    walkers with x phase above a cut keeps the read of one direction and drops the average's expectation): refused
    by name, where a pool selected by id is served."""
    cyl = pack_of("cylinder.rpk")
    mask = np.zeros(cyl.n_walkers, bool)
    mask[: cyl.n_walkers // 2] = True
    for read in (lambda **kw: orbit.axial_read(cyl, pgse_cyl, [1e9], np.pi / 2, **kw),
                 lambda **kw: orbit.full_read(pack_of("sphere.rpk"), pgse_cyl, [1e9], **kw)):
        with pytest.raises(ValueError, match="boolean walker mask"):
            read(compartment=mask)
        with pytest.raises(ValueError, match="caller weights"):
            read(weights=np.zeros((1, 1)))
    # by id, the pool is a union of orbits: served (the sinc form needs no scipy)
    orbit.full_read(pack_of("sphere.rpk"), pgse_cyl, [1e9], compartment=1)


# --------------------------------------------------------------------------- the split on real data


def test_the_split_separates_the_field_phase_on_real_data(monkeypatch):
    """With the declaration forced to uniform (the pack's own structure declares varying), phase_split serves a
    field-active read and returns the gradient-only vectors beside the per-walker field phases: n . M + Phi
    reproduces the pack's own phase at an oblique direction."""
    pack = pack_of("field.rpk")
    names = [p["name"] for p in pack.meta["substrate"]["pools"]]
    monkeypatch.setattr(orbit, "field_scopes", lambda p: {name: "uniform" for name in names})
    b = np.array([1e5])
    w, ew, M, Phi = orbit.phase_split(pack, gre_field, b, tissue=FIELD_TISSUE, scanner=scanner_x(3.0), tol=None)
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
    _, _, M_off, Phi_off = orbit.phase_split(pack, gre_field, b, tol=None)
    assert Phi_off is None and np.array_equal(M, M_off)


def test_the_served_field_active_read_states_its_estimator(monkeypatch):
    """With declaration and symmetry forced to allow it, the field-active axial read serves and its values are the
    per-walker orbit averages with the walkers' own field phases. J0 needs scipy (the ``pose`` extra): skips where
    it is not installed."""
    pytest.importorskip("scipy")
    pack = pack_of("field.rpk")
    names = [p["name"] for p in pack.meta["substrate"]["pools"]]
    monkeypatch.setattr(orbit, "field_scopes", lambda p: {name: "uniform" for name in names})
    monkeypatch.setattr(orbit, "symmetry", lambda p, compartment=None: ("axial", (0.0, 0.0, 1.0)))
    b = np.array([1e5])
    res = orbit.axial_read(pack, gre_field, b, np.pi / 2, tissue=FIELD_TISSUE, scanner=scanner_x(3.0), tol=None)
    assert res.estimator == "axial-orbit" and "declared uniform" in res.reason
    w, ew, M, Phi = orbit.phase_split(pack, gre_field, b, tissue=FIELD_TISSUE, scanner=scanner_x(3.0), tol=None)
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
    """The decisive oracle, the varying compartments: the cross-term bias is many standard errors (about 26 for the
    myelin and 26 for the extra compartment, from the 96 independent base walkers each: the 64 azimuth copies of one
    walker are deterministic, not independent draws) and is the exact cross-term (the rotated read matches dense
    azimuth quadrature). J0 needs scipy (the ``pose`` extra): skips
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
        # the ring's copies of one base walker are NOT independent (they share the base phase vector, and each
        # copy's field phase is fixed by its azimuth): the independent units are the base walkers, so the standard
        # error is computed from the per-base-walker means of the difference, not from every copy
        ring = declaration["ring"]
        assert sel.sum() == declaration["base_per_compartment"] * ring
        d = (naive - rotated).reshape(-1, ring).mean(axis=1)
        se = np.sqrt((np.abs(d - d.mean()) ** 2).sum() / (len(d) - 1) / len(d))
        bias = abs(v_n - v_r)
        assert bias > 20.0 * se, f"{name}: bias {bias:.3e} is not many standard errors ({se:.3e})"
        assert bias < 40.0 * se       # about 26 SE on the 96 independent base walkers (the copies alone overstate it)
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


def test_the_bound_describes_the_returned_value():
    """The empirical-Bernstein bound is for the plain mean of the values: a value divided by another normaliser, a
    weighted value, a NaN, an infinite normaliser and a modulus above one are refused by name, and the bound is the
    one-sided theorem at delta / 4 per tail."""
    ones = np.ones(4000)
    # the review's case: 4000 unit values, norm 400 -> the value is 10, the bound was that of a mean of 1
    value, _, _ = orbit.ensemble(ones, ones, norm=400.0)
    assert abs(value - 10.0) < 1e-12
    with pytest.raises(ValueError, match="different quantity"):
        orbit.ensemble(ones, ones, norm=400.0, bernstein=0.05)
    orbit.ensemble(ones, ones, norm=4000.0, bernstein=0.05)                     # the sum itself: the plain mean
    with pytest.raises(ValueError, match="different quantity"):
        orbit.ensemble(np.full(4000, 0.5), ones, norm=4000.0, bernstein=0.05)   # equal weights of 0.5: a half
    with pytest.raises(ValueError, match="finite"):
        orbit.ensemble(ones, np.where(np.arange(4000) == 3, np.nan, 1.0) + 0j, bernstein=0.05)
    with pytest.raises(ValueError, match="finite and positive"):
        orbit.ensemble(ones, ones, norm=np.inf)
    with pytest.raises(ValueError, match="\\|f\\| <= 1"):
        orbit.ensemble(ones, np.full(4000, 1.0 + 1e-9), bernstein=0.05)
    # the radius: Theorem 4 (one-sided, ln(2 / delta_tail)) at delta / 4 for each of the four tails
    rng = np.random.default_rng(3)
    f = np.exp(1j * rng.normal(scale=0.5, size=500))
    _, _, bound = orbit.ensemble(np.ones(500), f, bernstein=0.1)
    log = np.log(2.0 / (0.1 / 4.0))
    radius = lambda x: np.sqrt(2.0 * x.var(ddof=1) * log / 500) + 7.0 * log / (3.0 * 499)
    assert abs(bound - 2.0 * (radius((f.real + 1) / 2) + radius((f.imag + 1) / 2))) < 1e-12


def test_the_bound_is_for_the_selected_plain_mean_in_every_accepted_path():
    """Whatever the weights do outside the selection, the value returned with a bound IS the arithmetic mean of the
    selected values: padded zero weights (an unselected pool) take no part; equal weights of any size normalised by
    their own sum give the plain mean even where the weighted product would underflow; and every path that returns a
    bound returns the same number as the plain mean of the selected rows."""
    rng = np.random.default_rng(11)
    f = np.exp(1j * rng.normal(scale=0.4, size=31))
    # the wrapper's shape: 31 selected rows with unit weight and 47 excluded rows padded with zero weight
    w = np.concatenate([np.ones(31), np.zeros(47)])
    pad = np.concatenate([f, np.full(47, 7.0 + 0j)])           # excluded values need not even satisfy |f| <= 1
    v, s, bd = orbit.ensemble(w, pad, norm=31.0, bernstein=0.05)
    v2, s2, bd2 = orbit.ensemble(np.ones(31), f, bernstein=0.05)
    assert v == f.mean() and v == v2 and s == s2 and bd == bd2 and bd > 0.0
    # equal weights of 0.5 normalised by their sum: the plain mean again (the value and the bound agree)
    half = np.full(4000, 0.5)
    g = np.exp(1j * rng.normal(scale=0.3, size=4000))
    v, _, bd = orbit.ensemble(half, g, norm=2000.0, bernstein=0.05)
    assert v == g.mean() and bd is not None
    # the weighted product of denormal weights underflows to zero: the value must still be the true mean
    tiny = np.full(4000, np.nextafter(0.0, 1.0))
    quarter = np.full(4000, 0.25 + 0j)
    v, _, bd = orbit.ensemble(tiny, quarter, bernstein=0.05)
    assert v == 0.25 and bd is not None
    assert orbit.ensemble(tiny, quarter)[0] == 0.25
    # the bound still refuses a value that is not that mean, however the selection is padded
    with pytest.raises(ValueError, match="different quantity"):
        orbit.ensemble(w, pad, norm=62.0, bernstein=0.05)
    with pytest.raises(ValueError, match="not all equal"):
        orbit.ensemble(np.concatenate([np.ones(30), [2.0], np.zeros(47)]), pad, bernstein=0.05)
    with pytest.raises(ValueError, match="no walker has a positive weight"):
        orbit.ensemble(np.zeros(4), np.ones(4), norm=1.0)


def test_the_bound_of_the_served_reads_is_the_selected_plain_mean():
    """The returned value and the bound are the same quantity in the wrappers: a pool read of the isolated lumen
    (selected rows among zero-padded ones) and the field-free one-pool read with equal weights both return a bound,
    and the value is the arithmetic mean of the selected walkers' orbit-averaged reads."""
    pytest.importorskip("scipy")
    pack = pack_of("isolated_lumen.rpk")
    names = [p["name"] for p in pack.meta["substrate"]["pools"]]
    lumen, b = names.index("intra"), np.array([3e8])
    read = dict(tissue=CELL_TISSUE, scanner=scanner_x(), tol=None)
    res = orbit.axial_read(pack, gre_cell, b, np.pi / 3, compartment=lumen, bernstein=0.05, **read)
    w, ew, M, Phi = orbit.phase_split(pack, gre_cell, b, compartment=lumen, **read)
    sel = ew > 0
    assert 1 < sel.sum() < pack.n_walkers and np.ptp(ew[sel]) == 0.0
    f = orbit.axial_orbit(M[sel, 0, :], np.pi / 3, axis=(0.0, 0.0, 1.0)) * np.exp(1j * Phi[sel, 0])
    alone = orbit.ensemble(np.ones(sel.sum()), f, bernstein=0.05)
    assert res.value[0] == alone[0] and res.se[0] == alone[1] and res.bound[0] == alone[2]
    # field-free, one pool, equal weights: a bound again, for the same mean
    free = orbit.axial_read(pack, se_cell, b, np.pi / 3, compartment=lumen, bernstein=0.05, tol=None)
    _, ew2, M2, Phi2 = orbit.phase_split(pack, se_cell, b, compartment=lumen, tol=None)
    assert Phi2 is None
    f2 = orbit.axial_orbit(M2[ew2 > 0, 0, :], np.pi / 3, axis=(0.0, 0.0, 1.0))
    assert free.bound is not None and free.value[0] == f2.mean()


def test_phase_vectors_keeps_its_three_tuple_and_its_refusal():
    """``phase_vectors`` returns ``(w, ew, M)`` as it always did and refuses every field-active read; the field phase
    and the per-compartment scope are :func:`phase_split`'s, whose M is the same array."""
    cell = pack_of("host_dither/cell_plain.rpk")
    out = orbit.phase_vectors(cell, se_cell, [1e5], compartment=0, tol=None)
    assert len(out) == 3
    split = orbit.phase_split(cell, se_cell, [1e5], compartment=0, tol=None)
    assert len(split) == 4 and split[3] is None and np.array_equal(out[2], split[2])
    for compartment in (0, 3, None):
        with pytest.raises(ValueError, match="susceptibility-field term"):
            orbit.phase_vectors(cell, gre_cell, [1e5], tissue=CELL_TISSUE, scanner=scanner_x(),
                                compartment=compartment, tol=None)
    assert orbit.__all__.count("phase_vectors") == 1 and "phase_split" in orbit.__all__


# --------------------------------------------------------------------------- the schema's types are the writer's


def _record_with(slot, value):
    record = copy.deepcopy(_writer_modes()["none"])
    key, index = slot
    if index is None:
        record[key] = value
    elif key == "centers":
        record[key][0][index] = value
    else:
        record[key][0] = value
    return record


_NUMERIC_SLOTS = [("centers", 0), ("centers", 1), ("inner_radii", None), ("outer_radii", None)]
_WRONG_TYPES = {
    "int": lambda x: 3 if x != 0.0 else 0,
    "zero_int": lambda x: 0,
    "bool": lambda x: True,
    "numpy_float64": lambda x: np.float64(x),
    "numpy_float32": lambda x: np.float32(x),
    "numpy_int64": lambda x: np.int64(2),
    "fraction": lambda x: __import__("fractions").Fraction(x),
    "decimal": lambda x: __import__("decimal").Decimal(x),
    "string": lambda x: str(x),
    "nan": lambda x: float("nan"),
    "inf": lambda x: float("inf"),
    "big_int": lambda x: 10 ** 400,
}


@pytest.mark.parametrize("slot", _NUMERIC_SLOTS, ids=[f"{k}{'' if i is None else i}" for k, i in _NUMERIC_SLOTS])
@pytest.mark.parametrize("kind", sorted(_WRONG_TYPES))
def test_each_wrong_type_in_each_numeric_slot_is_varying(slot, kind):
    """The writer casts the centre and radii to float64 and emits Python floats, so the schema accepts exactly a
    finite ``float`` there. An integer (a big one included: refused by type before any arithmetic, no
    ``OverflowError``), a NumPy scalar, a ``Fraction``, a ``Decimal``, a string or a boolean is another record: every
    pool is varying."""
    ref = _writer_modes()["none"]
    key, index = slot
    original = ref[key][0][index] if key == "centers" else ref[key][0]
    record = _record_with(slot, _WRONG_TYPES[kind](original))
    assert orbit._isolated_source(record) is None
    pack = pack_of("isolated_lumen.rpk")
    meta = copy.deepcopy(pack.meta)
    meta["compression"]["channels"]["susceptibility_grid"]["source"] = record
    scopes = orbit.field_scopes(types.SimpleNamespace(meta=meta, susceptibility_field="present"))
    assert set(scopes.values()) == {"varying"}


def test_a_401_digit_integer_is_refused_without_an_overflow():
    for slot in _NUMERIC_SLOTS:
        assert orbit._isolated_source(_record_with(slot, 10 ** 400)) is None
        assert orbit._isolated_source(_record_with(slot, -(10 ** 400))) is None


def test_channel_entries_of_another_type_are_refused_not_raised():
    ref = _writer_modes()["none"]
    for bad in (np.str_(ref["channels"][0]), np.arange(3)):
        record = {**ref, "channels": [bad, *ref["channels"][1:]]}
        assert orbit._isolated_source(record) is None
    assert orbit._isolated_source({**ref, "channels": [np.array([1, 2]), *ref["channels"][1:]]}) is None
    assert orbit._isolated_source(ref) is not None


# --------------------------------------------------------------------------- the ensemble's domain


def test_ensemble_refuses_non_floating_input():
    """An integer array overflows in ``abs`` (the minimum int64 stays negative): it is refused by dtype, not read."""
    f = np.where(np.arange(4000) % 2 == 0, np.iinfo(np.int64).min, 0).astype(np.int64)
    for bernstein in (None, 0.05):
        with pytest.raises(ValueError, match="floating"):
            orbit.ensemble(np.ones(4000), f, bernstein=bernstein)
    for bad in (np.ones(8, np.int32), np.ones(8, bool), np.ones(8, object)):
        with pytest.raises(ValueError, match="floating"):
            orbit.ensemble(np.ones(8), bad)
    orbit.ensemble(np.ones(8), np.ones(8, np.float32))
    orbit.ensemble(np.ones(8), np.ones(8, np.complex64))


def test_ensemble_does_not_clip_a_value_beyond_one():
    """A value of 1 + 5e-13 is inside the documented domain [-1 - 1e-12, 1 + 1e-12]; it is NOT clipped: the mean
    returned and the bound are computed on the same, unclipped values. 1 + 2e-12 is outside and refused."""
    n = 4000
    f = np.where(np.arange(n) % 2 == 0, 1.0 + 5e-13, 0.0).astype(complex)
    value, se, bound = orbit.ensemble(np.ones(n), f, bernstein=0.05)
    assert value == f.mean() and abs(value.real - 0.5 * (1.0 + 5e-13)) < 1e-15
    # the bound on the clipped values is the bound on a rescaled copy; the unclipped one is larger by the range factor
    clipped = orbit.ensemble(np.ones(n), np.where(np.arange(n) % 2 == 0, 1.0, 0.0).astype(complex), bernstein=0.05)[2]
    assert bound >= clipped and bound == pytest.approx(clipped, rel=1e-9)
    # and it is the bound OF these values: a 1 + 5e-13 value moves it relative to the clipped set
    g = f.copy()
    g[0] = 0.0
    assert orbit.ensemble(np.ones(n), g, bernstein=0.05)[2] != bound
    with pytest.raises(ValueError, match="refused, not clipped"):
        orbit.ensemble(np.ones(n), np.full(n, 1.0 + 2e-12), bernstein=0.05)
    with pytest.raises(ValueError, match="refused, not clipped"):
        orbit.ensemble(np.ones(n), np.full(n, -1.0 - 2e-12), bernstein=0.05)


def test_ensemble_bound_is_defined_at_the_extreme_deltas():
    """``delta`` is used through its logarithm: 1e-308 on constant values is not NaN and 5e-324 does not divide by
    zero."""
    ones = np.ones(4000)
    for delta in (1e-308, 5e-324):
        value, _, bound = orbit.ensemble(ones, ones + 0j, bernstein=delta)
        assert value == 1.0 and np.isfinite(bound) and bound > 0.0
        assert bound == pytest.approx(
            4.0 * 7.0 * (np.log(8.0) - np.log(delta)) / (3.0 * 3999), rel=1e-9)   # x the range 1 + 1e-12


def test_ensemble_bound_is_computed_on_the_unclipped_values(monkeypatch):
    """With the domain tolerance widened to 0.1 so that clipping would be visible, half the walkers at 1.05 and half
    at 0: the mean is 0.525 (not 0.5, the mean of clipped values) and the bound equals the Maurer-Pontil radius of
    those very values mapped onto [0, 1] by their range 2 * 1.1, times that range — not the radius of clipped values."""
    monkeypatch.setattr(orbit, "BERNSTEIN_DOMAIN_TOL", 0.1)
    n, delta, s = 4000, 0.05, 1.1
    f = np.where(np.arange(n) % 2 == 0, 1.05, 0.0)
    value, _, bound = orbit.ensemble(np.ones(n), f + 0j, bernstein=delta)
    assert value == pytest.approx(0.525, abs=1e-15)
    log = np.log(8.0 / delta)

    def tail(x):
        return np.sqrt(2.0 * x.var(ddof=1) * log / n) + 7.0 * log / (3.0 * (n - 1))
    expected = 2.0 * s * (tail((f + s) / (2.0 * s)) + tail(np.full(n, 0.5)))
    assert bound == pytest.approx(expected, rel=1e-12)


def test_default_read_refuses_to_average_an_active_varying_field():
    pack = pack_of("isolated_lumen.rpk")
    myelin = next(i for i, pool in enumerate(pack.meta["substrate"]["pools"]) if pool["name"] == "myelin")
    wf = gre_cell([[0.6, 0, 0.8]], [3e8])
    read = dict(compartment=myelin, scanner=scanner_x(), tissue=CELL_TISSUE, tol=None)
    assert orbit.symmetry(pack, myelin) == ("axial", (0.0, 0.0, 1.0))
    assert pack.field_term_active(wf, **read)
    _, ew, on = pack.walker_phases(wf, **read)
    _, _, off = pack.walker_phases(wf, compartment=myelin, tol=None)
    assert np.ptp((on - off)[ew > 0]) > 1e-2
    with pytest.raises(ValueError, match="axial-orbit: .*susceptibility-field term.*myelin.*varying"):
        pack.replay(wf, estimator="axial-orbit", **read)
    fallback = pack.replay(wf, complex_signal=True, **read)
    assert fallback.estimator == "naive"
    np.testing.assert_array_equal(fallback, pack.replay(wf, estimator="naive", complex_signal=True, **read))


def test_default_orbit_read_serves_the_uniform_lumen():
    pytest.importorskip("scipy")
    pack = pack_of("isolated_lumen.rpk")
    b = np.array([3e8])
    read = dict(compartment=1, scanner=scanner_x(), tissue=CELL_TISSUE, tol=None)
    expected = orbit.axial_read(pack, gre_cell, b, np.arccos(0.8), **read)
    actual = pack.replay(gre_cell([[0.6, 0, 0.8]], b), complex_signal=True, **read)
    assert actual.estimator == "axial-orbit"
    # Building the oblique waveform rounds its float32 gradient independently of the coordinate rows.
    np.testing.assert_allclose(actual, expected.value, atol=1e-12, rtol=0)


def test_default_collinear_fod_read_agrees_with_funk_hecke():
    from dmipy_replay.replay.odf_read import odf_read

    pack = pack_of("cylinder.rpk")
    directions = np.eye(3)[:2]
    b = np.array([5e8, 1e9])
    fod = dr.FOD.isotropic()
    expected = odf_read(pack, pgse_cyl, b, directions, fod, axis=(0, 0, 1), K=pack.K)
    actual = pack.replay(pgse_cyl(directions, b), orientation=fod, complex_signal=True, K=pack.K)
    assert actual.estimator == "odf"
    np.testing.assert_allclose(actual, expected.value.diagonal(), atol=2e-14, rtol=0)


@pytest.mark.parametrize("filename, build, shells, read", [
    ("cylinder.rpk", pgse_cyl, [0.0, 1e9, 3e9, 1e10], {}),
    ("field.rpk", gre_field, [0.0, 1e4, 5e4, 2e5], dict(tissue=FIELD_TISSUE, scanner=scanner_x())),
], ids=["field-free", "field-active"])
def test_cutoff_error_on_field_free_and_field_active_reference_cases(filename, build, shells, read):
    pack = pack_of(filename)
    seq = build(np.tile([1, 0, 0], (len(shells), 1)), shells)
    adaptive = pack.replay(seq, tol=0.25, **read)
    full = pack.replay(seq, tol=None, **read)

    assert adaptive.plan.K < pack.K
    if read:
        assert adaptive.plan.mode_error > 0
        assert adaptive.plan.modes < full.plan.modes
    else:
        assert adaptive.plan.modes_stored == 0
    assert adaptive.cutoff_error.shape == adaptive.shape
    assert adaptive.cutoff_error[0] == adaptive.plan.mode_error   # b=0 has only the gate's field term
    assert np.all(np.diff(adaptive.cutoff_error) > 0)
    np.testing.assert_array_equal(full.cutoff_error, np.zeros(full.shape))
    np.testing.assert_array_less(np.abs(adaptive - full), adaptive.cutoff_error + 2e-15)


def test_transverse_pgse_cutoff_estimate_can_understate_the_stored_signal_change():
    from dmipy_analytic.constants import GAMMA

    from dmipy_replay.replay.compression import band_projection, band_variances

    pack = pack_of("cylinder.rpk")
    seq = dr.pgse([[1, 0, 0]] * 3, 0.013, 0.023, bvalues=[1e9, 2e9, 8e9], TE=0.04, n_t=400, slew_rate=200)
    read = dict(compartment=1, estimator="naive")
    cutoff = pack.replay(seq, K=40, **read)
    full = pack.replay(seq, tol=None, **read)

    projection = band_projection(seq.G_eff, seq.dt, pack.T_window, pack.K)[:, cutoff.plan.K + 2:, 0]
    variance = band_variances(pack.K, pack.T_window, pack.diffusivity)[cutoff.plan.K:]
    expected = 0.5 * GAMMA ** 2 * (projection ** 2 @ variance)
    np.testing.assert_allclose(cutoff.cutoff_error, expected, rtol=1e-12, atol=0)
    assert full.plan.K == pack.K
    np.testing.assert_array_equal(full.cutoff_error, np.zeros(full.shape))
    np.testing.assert_array_less(cutoff.cutoff_error, np.abs(cutoff - full))
    assert "error estimate" in str(cutoff.plan) and "(estimate)" in repr(cutoff)


def test_cutoff_error_follows_compartment_slices_pickle_and_protocol_rows():
    import pickle

    from dmipy_replay.acquisition.scanner_sequence import Protocol

    pack = pack_of("cylinder.rpk")
    seq = pgse_cyl(np.tile([1, 0, 0], (4, 1)), [0.0, 1e9, 3e9, 1e10])
    selected = pack.replay(seq, compartment=1)
    np.testing.assert_array_equal(selected.cutoff_error, pack.replay(seq).cutoff_error)
    assert "se=" in repr(selected) and "cutoff_error=" in repr(selected)
    subset = pickle.loads(pickle.dumps(selected[[3, 0]]))
    np.testing.assert_array_equal(subset.cutoff_error, selected.cutoff_error[[3, 0]])
    np.testing.assert_array_equal(subset.se, selected.se[[3, 0]])

    protocol = Protocol([seq.select([0, 1]), seq.select([2, 3])], rows=([1, 3], [0, 2]))
    combined = pack.replay(protocol, compartment=1)
    for indices, part in zip(protocol.rows, protocol):
        expected = pack.replay(part, compartment=1)
        np.testing.assert_array_equal(combined.cutoff_error[indices], expected.cutoff_error)


def test_ensemble_refuses_complex64_modulus_rounded_to_one():
    f = np.array([1 + 2e-5j, 0], dtype=np.complex64)
    assert np.abs(f[0]) == 1
    assert np.abs(np.complex128(f[0])) > 1 + orbit.BERNSTEIN_DOMAIN_TOL
    with pytest.raises(ValueError, match=r"per-walker values with \|f\| <= 1"):
        orbit.ensemble(np.ones(2), f, bernstein=0.05)
