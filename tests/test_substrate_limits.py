"""The optional ``limits`` block of a substrate spec (:class:`~dmipy_replay.spec.substrate.Limits`, beside
``validity``): the supported limits of the spec's physics -- ``max_field_T``, the largest field at which the
substrate's susceptibility is to be read, and ``max_surface_relaxivity_m_per_s``, the largest surface relaxivity to
be read on any wall (one number, or one per wall by name). The block parses, checks, writes out and is documented
like ``validity``; a spec without it serialises byte for byte as before; the spec's own values may not exceed its
limits and a limit without the physics it limits is refused by name; and
:func:`~dmipy_replay.replay.envelope.envelope_part_of` gives the part of an envelope that follows from the spec,
which a read beyond is refused by."""
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay.container import loads_header, parse_header
from dmipy_replay.replay.envelope import EnvelopePart, envelope_part_of
from dmipy_replay.spec.substrate import (Directional, Domain, Limits, PermeabilityTable, PoolSpec, Seeding,
                                         Sided, SpecError, SubstrateSpec, Susceptibility, Surface, Validity, Wall,
                                         load_spec, validate)

DATA = Path(__file__).parent / "data"


def _spec(limits=None, *, chi=1e-6, chi_aniso=None, rho=2e-5, dom_rho=0.0, nom=None, magnetic=True):
    """A two-pool spec with one relaxing wall and (by default) one magnetic pool."""
    surf = Surface("cylinder", axis=[0.0, 0.0, 1.0], radius=1e-6)
    wall = Wall("membrane", surf, 1, 0, surface_relaxivity=Sided(rho, rho))
    pools = [PoolSpec(0, "extra", None),
             PoolSpec(1, "intra", None,
                      susceptibility=Susceptibility(chi_iso=chi, chi_aniso=chi_aniso) if magnetic else None)]
    tiers = ["gradient", "surface"] + (["field"] if magnetic else [])
    dom = Domain([-4e-6] * 3, [4e-6] * 3, ["periodic"] * 3, surface_relaxivity=dom_rho)
    return SubstrateSpec("test/limits", dom, pools, [wall], Seeding([0, 1]), Validity(0.8e-6, tiers),
                         limits=limits, nominal_field_T=nom)


def _two_wall_spec(limits):
    """A spec with two relaxing walls, for the per-wall form of the relaxivity limit."""
    spec = _spec(limits)
    surf2 = Surface("sphere", center=[0.0, 0.0, 0.0], radius=2e-6)
    wall2 = Wall("outer", surf2, 1, 0, surface_relaxivity=Sided(1e-5, 1e-5))
    import dataclasses
    return dataclasses.replace(spec, walls=spec.walls + [wall2]).validate()


def _collect_specs(node, prefix, out):
    """Every substrate spec under ``node``, keyed by its path from ``prefix``."""
    if isinstance(node, dict):
        # A writer identity record carries cited hashes in place of the spec's provenance.
        if "substrate_spec_version" in node and "cited_sha256" not in node:
            out[prefix] = node
        for k, v in node.items():
            _collect_specs(v, f"{prefix}.{k}", out)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _collect_specs(v, f"{prefix}[{i}]", out)


def _embedded_specs():
    """Every substrate spec embedded in the test data: the ``substrate`` block of each pack header and each spec a
    JSON fixture carries."""
    specs = {}
    for p in sorted(DATA.rglob("*.rpk")):
        with open(p, "rb") as fh:
            _, header = parse_header(fh.read(8 + 100_000_000))
        meta = header.get("__metadata__")
        if isinstance(meta, str):
            meta = loads_header(meta)
        if isinstance(meta, dict) and isinstance(meta.get("substrate"), dict):
            specs[str(p.relative_to(DATA))] = meta["substrate"]
    for p in sorted(DATA.rglob("*.json")):
        content = p.read_text()
        if '"substrate_spec_version"' in content:
            _collect_specs(loads_header(content), str(p.relative_to(DATA)), specs)
    return specs


# ----------------------------------------------------------------------------- round trip
def test_the_block_round_trips_through_the_file(tmp_path):
    for limits in (Limits(max_field_T=7.0, max_surface_relaxivity_m_per_s=5e-5),
                   Limits(max_surface_relaxivity_m_per_s={"membrane": 5e-5}),
                   Limits(max_field_T=3.0)):
        spec = _spec(limits, nom=1.5 if limits.max_field_T else None).validate()
        again = SubstrateSpec.from_json(spec.to_json())
        assert again == spec and again.limits == limits
        path = tmp_path / "with-limits.sub.json"
        spec.save(path)
        assert load_spec(path) == spec
        d = spec.to_dict()
        assert list(d).index("limits") == list(d).index("validity") + 1     # beside validity
        assert SubstrateSpec.from_dict(d) == spec


def test_a_spec_without_the_block_serialises_byte_for_byte_as_before():
    specs = _embedded_specs()
    assert specs, "the test data holds no embedded spec: the test has no teeth"
    payload = b"\n".join(SubstrateSpec.from_dict(d).to_json().encode() for d in specs.values())
    assert hashlib.sha256(payload).hexdigest() == "033181b1308aef991b53a654fb356e707d234b79c7528081e60915bdd098a6b9"
    for name, d in specs.items():
        assert "limits" not in d, name
        out = SubstrateSpec.from_dict(d).to_dict()
        assert out == d, name                                             # nothing added, nothing dropped
        assert "limits" not in out, name
        assert SubstrateSpec.from_json(SubstrateSpec.from_dict(d).to_json()) == SubstrateSpec.from_dict(d), name
    plain = _spec().validate()
    assert "limits" not in plain.to_dict() and "limits" not in json.loads(plain.to_json())


def _exchange_spec(pair, *, radii=None, table=None):
    spec = _spec(Limits(wall_exchange_time_s=pair))
    wall = spec.wall("membrane")
    if radii is not None:
        wall = dataclasses.replace(wall, surface=dataclasses.replace(wall.surface, instances={"radii": radii}))
    wall = dataclasses.replace(wall, permeability=Directional(1e-5, 2e-5), permeability_table=table)
    return dataclasses.replace(spec, walls=[wall], validity=Validity(0.8e-6, ["gradient", "surface", "field", "exchange"]))


@pytest.mark.parametrize("pair", [[0.05, 0.05], {"membrane": [0.05, 0.05]}])
def test_exchange_time_round_trips_at_inclusive_bounds(pair, tmp_path):
    spec = _exchange_spec(pair).validate()
    path = spec.save(tmp_path / "exchange.sub.json")
    assert load_spec(path) == spec
    assert spec.to_dict()["limits"]["wall_exchange_time_s"] == pair


@pytest.mark.parametrize("pair", [1.0, [0.05], [0.05, 0.05, 0.05], [0.0, 0.05], [0.05, -1.0],
                                  [True, 0.05], [0.05, float("inf")], [float("nan"), 0.05]])
def test_exchange_time_requires_two_positive_finite_numbers(pair):
    with pytest.raises(SpecError, match=r"limits\.wall_exchange_time_s"):
        _exchange_spec(pair).validate()


def test_exchange_time_refuses_null_in_a_spec_file(tmp_path):
    d = _spec(Limits(max_field_T=7.0)).to_dict()
    d["limits"]["wall_exchange_time_s"] = None
    path = tmp_path / "exchange.sub.json"
    path.write_text(json.dumps(d))
    with pytest.raises(SpecError, match=r"limits\.wall_exchange_time_s"):
        load_spec(path)


def test_exchange_time_refuses_reversed_bounds():
    with pytest.raises(SpecError, match=r"limits\.wall_exchange_time_s.*shortest"):
        _exchange_spec([0.06, 0.04]).validate()


def test_exchange_time_refuses_a_named_closed_wall():
    pair = {"membrane": [0.04, 0.06], "closed": [0.04, 0.06]}
    spec = _exchange_spec(pair)
    closed = dataclasses.replace(spec.wall("membrane"), name="closed", permeability=Directional())
    with pytest.raises(SpecError, match=r"limits\.wall_exchange_time_s.*closed"):
        dataclasses.replace(spec, walls=spec.walls + [closed]).validate()
    dataclasses.replace(spec, walls=spec.walls + [closed],
                        limits=Limits(wall_exchange_time_s=[0.04, 0.06])).validate()


def test_exchange_time_requires_a_permeable_wall():
    with pytest.raises(SpecError, match=r"limits\.wall_exchange_time_s.*needs a permeable wall"):
        _spec(Limits(wall_exchange_time_s=[0.04, 0.06])).validate()


def test_exchange_time_map_names_all_and_only_permeable_walls():
    with pytest.raises(SpecError, match=r"limits\.wall_exchange_time_s.*unknown"):
        _exchange_spec({"unknown": [0.04, 0.06]}).validate()
    spec = _exchange_spec({"membrane": [0.04, 0.06]})
    sphere = Wall("sphere", Surface("sphere", center=[0.0] * 3, radius=3e-6), 1, 0,
                  permeability=Directional(1e-5, 2e-5))
    spec = dataclasses.replace(spec, walls=spec.walls + [sphere])
    with pytest.raises(SpecError, match=r"limits\.wall_exchange_time_s.*does not name.*sphere"):
        spec.validate()
    dataclasses.replace(spec, limits=Limits(
        wall_exchange_time_s={"membrane": [0.05, 0.05], "sphere": [0.1, 0.1]})).validate()


def test_exchange_time_checks_every_object():
    radii = [1e-6, 2e-6]
    _exchange_spec([0.05, 0.1], radii=radii).validate()
    with pytest.raises(SpecError, match=r"limits\.wall_exchange_time_s.*instance 1.*outside"):
        _exchange_spec([0.04, 0.06], radii=radii).validate()
    with pytest.raises(SpecError, match=r"limits\.wall_exchange_time_s.*instance 0.*outside"):
        _exchange_spec([0.06, 0.12], radii=radii).validate()


def test_exchange_time_uses_each_instances_permeability_in_each_interval():
    radii = [1e-6, 2e-6]
    table = PermeabilityTable([0.1], [[1e-5, 1e-5], [1e-5, 5e-6]], [[2e-5, 2e-5], [2e-5, 2e-5]])
    _exchange_spec([0.05, 0.2], radii=radii, table=table).validate()
    with pytest.raises(SpecError, match=r"limits\.wall_exchange_time_s.*instance 1, interval 1.*outside"):
        _exchange_spec([0.05, 0.1], radii=radii, table=table).validate()
    closed_interval = dataclasses.replace(table, in_to_out=[[1e-5, 1e-5], [0.0, 5e-6]])
    with pytest.raises(SpecError, match=r"limits\.wall_exchange_time_s.*interval 1.*inside-to-outside permeability"):
        _exchange_spec([0.05, 0.2], radii=radii, table=closed_interval).validate()


def test_exchange_time_requires_geometry_and_inside_to_outside_permeability():
    spec = _exchange_spec([0.04, 0.06])
    wall = spec.wall("membrane")
    mesh = dataclasses.replace(wall, surface=Surface("mesh", file="mesh.ply", format="ply"))
    with pytest.raises(SpecError, match=r"limits\.wall_exchange_time_s.*mesh"):
        dataclasses.replace(spec, walls=[mesh]).validate()
    reverse_only = dataclasses.replace(wall, permeability=Directional(0.0, 2e-5))
    with pytest.raises(SpecError, match=r"limits\.wall_exchange_time_s.*inside-to-outside permeability"):
        dataclasses.replace(spec, walls=[reverse_only]).validate()


@pytest.mark.parametrize("per_wall", [False, True])
@pytest.mark.parametrize("column_only", [False, True])
def test_exchange_time_range_scales_with_the_embedded_spec(per_wall, column_only):
    pair = [0.05, 0.2]
    table = PermeabilityTable([0.1], [[1e-5, 1e-5], [1e-5, 5e-6]], [[2e-5, 2e-5], [2e-5, 2e-5]])
    spec = _exchange_spec({"membrane": pair} if per_wall else pair, radii=[1e-6, 2e-6], table=table).validate()
    if column_only:
        root = DATA / "ideal_pulses"
        checksums = {name: sha for sha, name in (line.split() for line in (root / "SHA256SUMS").read_text().splitlines())}
        path = root / "free.rpk"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checksums[path.name]
        original = dr.ReplayPack.load(path)
        pack = dr.ReplayPack(original.arrays, {**original.meta, "substrate": spec.to_dict()})
    else:
        pack = dr.ReplayPack({}, {"substrate": spec.to_dict(),
                                  "walk_params": {"diffusivity": 2e-9, "block": {"h": 0.01}, "T_max": 0.2}})

    longer = pack.at_length_scale(1.7)
    faster = longer.at_diffusivity(2.5 * longer.diffusivity)
    for view, clock, rate in ((longer, 1.0, 1.7), (faster, 0.4, 1.7 * 2.5)):
        moved = view.substrate.validate()
        wall = moved.wall("membrane")
        bounds = moved.limits.wall_exchange_time_s
        if per_wall:
            bounds = bounds["membrane"]
        assert wall.permeability.in_to_out == pytest.approx(1e-5 * rate)
        assert wall.permeability_table.breakpoints == pytest.approx([0.1 * clock])
        assert bounds == pytest.approx([t * clock for t in pair])
        times = [r / (2 * kappa) for row in wall.permeability_table.in_to_out
                 for r, kappa in zip(wall.surface.instances["radii"], row)]
        assert [min(times), max(times)] == pytest.approx(bounds)
        # a stated range is a promise about the reads: the walls of a view are the same with and without it
        silent = dr.ReplayPack(pack.arrays, {**pack.meta, "substrate": dataclasses.replace(spec, limits=None).to_dict()})
        silent = silent.at_length_scale(1.7)
        if view is faster:
            silent = silent.at_diffusivity(2.5 * silent.diffusivity)
        assert silent.substrate.walls == moved.walls
    assert pack.substrate == spec


# ----------------------------------------------------------------------------- refused by name
@pytest.mark.parametrize("limits, match", [
    (Limits(max_field_T=0.0), "positive finite"),
    (Limits(max_field_T=-1.0), "positive finite"),
    (Limits(max_field_T=float("inf")), "positive finite"),
    (Limits(max_field_T=float("nan")), "positive finite"),
    (Limits(max_field_T=True), "positive finite"),
    (Limits(max_surface_relaxivity_m_per_s=0.0), "positive finite"),
    (Limits(max_surface_relaxivity_m_per_s=-1e-5), "positive finite"),
    (Limits(max_surface_relaxivity_m_per_s=float("inf")), "positive finite"),
    (Limits(max_surface_relaxivity_m_per_s=True), "positive finite"),
    (Limits(max_surface_relaxivity_m_per_s={"membrane": 0.0}), "positive finite"),
    (Limits(max_surface_relaxivity_m_per_s={"membrane": float("nan")}), "positive finite"),
    (Limits(max_surface_relaxivity_m_per_s={}), "names no wall"),
    (Limits(max_surface_relaxivity_m_per_s={"no_such_wall": 5e-5}), "does not have"),
    (Limits(max_surface_relaxivity_m_per_s={"membrane": 1e-5}), "above its limit"),
    (Limits(max_surface_relaxivity_m_per_s=1e-5), "above limits.max_surface_relaxivity_m_per_s"),
])
def test_a_bad_limit_is_refused_by_name(limits, match):
    with pytest.raises(SpecError, match=match):
        _spec(limits).validate()


def test_a_field_limit_without_a_susceptibility_is_refused_by_name():
    with pytest.raises(SpecError, match="no pool states a susceptibility"):
        _spec(Limits(max_field_T=7.0), magnetic=False).validate()


def test_a_specs_own_value_above_its_limit_is_refused_by_name():
    with pytest.raises(SpecError, match="nominal_field_T"):
        _spec(Limits(max_field_T=7.0), nom=9.0).validate()
    _spec(Limits(max_field_T=7.0), nom=7.0).validate()                     # at the limit: accepted
    with pytest.raises(SpecError, match="the domain states a surface relaxivity"):
        _spec(Limits(max_surface_relaxivity_m_per_s=5e-5), dom_rho=1e-4).validate()
    with pytest.raises(SpecError, match="no wall name covers the domain"):
        _spec(Limits(max_surface_relaxivity_m_per_s={"membrane": 5e-5}), dom_rho=1e-4).validate()


def test_a_relaxivity_limit_without_the_physics_it_limits_is_refused_by_name():
    spec = _spec(Limits(max_surface_relaxivity_m_per_s=5e-5), rho=0.0).validate()   # set at the read, up to the limit
    assert envelope_part_of(spec).rho2_max == 5e-5
    with pytest.raises(SpecError, match="no wall and no reflecting face"):
        dataclasses.replace(spec, walls=[], validity=Validity(0.8e-6, ["gradient", "field"])).validate()
    with pytest.raises(SpecError, match="does not name"):
        _two_wall_spec(Limits(max_surface_relaxivity_m_per_s={"membrane": 5e-5}))


def test_an_unknown_key_and_a_malformed_block_are_refused_by_name():
    d = _spec(Limits(max_field_T=7.0)).to_dict()
    d["limits"]["max_B0"] = 7.0
    with pytest.raises(SpecError, match="unknown keys"):
        validate(d)
    with pytest.raises(SpecError, match="unknown keys"):
        SubstrateSpec.from_dict({**_spec(Limits(max_field_T=7.0)).to_dict(),
                                 "limits": {"max_field_T": 7.0, "typo": 1}})
    d = _spec(Limits(max_field_T=7.0)).to_dict()
    d["limits"] = {}
    with pytest.raises(SpecError, match="states no limit"):
        validate(d)
    d["limits"] = 7.0
    with pytest.raises(SpecError, match="must be an object"):
        validate(d)


# ----------------------------------------------------------------------------- the envelope part
def test_the_envelope_part_that_follows_from_a_spec():
    spec = _spec(Limits(max_field_T=7.0, max_surface_relaxivity_m_per_s=5e-5), chi=1e-6, chi_aniso=2e-6).validate()
    part = envelope_part_of(spec)
    assert part == EnvelopePart(B0_list=(7.0,), chi_max=3e-6, rho2_max=5e-5)   # |chi_iso| + |chi_aniso|
    assert envelope_part_of(spec.to_dict()) == part                            # a dict reads the same
    assert dr.envelope_part_of is envelope_part_of                             # the top-level spelling
    only_field = envelope_part_of(_spec(Limits(max_field_T=7.0)).validate())
    assert only_field == EnvelopePart(B0_list=(7.0,), chi_max=1e-6, rho2_max=None)
    only_rho = envelope_part_of(_spec(Limits(max_surface_relaxivity_m_per_s=5e-5)).validate())
    assert only_rho == EnvelopePart(B0_list=(), chi_max=None, rho2_max=5e-5)
    assert envelope_part_of(_spec().validate()) == EnvelopePart()             # no block: nothing follows
    per_wall = envelope_part_of(_two_wall_spec(Limits(
        max_surface_relaxivity_m_per_s={"membrane": 5e-5, "outer": 3e-5})))
    assert per_wall.rho2_max == 5e-5                                          # the largest of the map
    assert per_wall.B0_list == () and per_wall.chi_max is None


def test_a_field_limit_with_no_susceptibility_value_is_refused_by_name():
    spec = _spec(Limits(max_field_T=7.0), chi=None).validate()               # magnetic, but every chi null
    with pytest.raises(SpecError, match="no pool states a susceptibility value"):
        envelope_part_of(spec)
    with pytest.raises(SpecError, match="no pool states a susceptibility value"):
        envelope_part_of(_spec(Limits(max_field_T=7.0), chi=0.0).validate())


def test_a_size_scale_scales_the_relaxivity_limit_and_keeps_the_field_limit():
    spec = _spec(Limits(max_field_T=7.0, max_surface_relaxivity_m_per_s=5e-5)).validate()
    out = spec.scaled(2.0)
    assert out.limits.max_field_T == 7.0                                    # a field strength is not a length
    assert out.limits.max_surface_relaxivity_m_per_s == 1e-4                 # a rate scales like every wall rate
    per_wall = _spec(Limits(max_surface_relaxivity_m_per_s={"membrane": 5e-5})).validate().scaled(2.0)
    assert per_wall.limits.max_surface_relaxivity_m_per_s == {"membrane": 1e-4}
    assert SubstrateSpec.from_json(out.to_json()) == out


def test_the_limits_are_not_part_of_the_specs_identity():
    """Two specs that differ only in a limit are the same tissue: every digest or seed the repositories make from a
    spec is taken over the spec without its ``limits`` (the sim's `_spec_identity` functions drop the block; the
    reader makes no digest from a substrate spec at all), so the two give the same one. Here: the reader's own
    reading of the two specs agrees on everything but the block."""
    a = _spec(Limits(max_field_T=7.0)).validate()
    b = _spec(Limits(max_field_T=3.0)).validate()
    da, db = a.to_dict(), b.to_dict()
    da.pop("limits"), db.pop("limits")
    assert da == db
    assert dr.spec.substrate.susceptibility_field_of(a) == dr.spec.substrate.susceptibility_field_of(b)


# ----------------------------------------------------------------------------- a read beyond
def _pack_with_envelope_of(part, fixture="field"):
    """The ``fixture`` pack with its stated envelope's field and contact bounds replaced by ``part`` (the envelope
    part a spec's limits give)."""
    p = dr.read_rpk(DATA / f"{fixture}.rpk", allow_uncertified=True)
    meta = {k: (dict(v) if isinstance(v, dict) else v) for k, v in p.meta.items()}
    env = {k: (dict(v) if isinstance(v, dict) else v) for k, v in p.meta["replay_envelope"].items()}
    acq = dict(env["acquisition"])
    if part.B0_list:
        acq["B0_list"] = [float(b) for b in part.B0_list]
    else:
        acq.pop("B0_list", None)
    env["acquisition"] = acq
    tissue = dict(env.get("tissue") or {})
    if part.chi_max is not None:
        tissue["chi_max"] = float(part.chi_max)
    else:
        tissue.pop("chi_max", None)
    D = float((meta.get("walk_params") or {}).get("diffusivity"))
    if part.rho2_max is not None:
        tissue["rho2_over_D_max"] = float(part.rho2_max) / D
    else:
        tissue.pop("rho2_over_D_max", None)
    env["tissue"] = tissue
    meta["replay_envelope"] = env
    return type(p)(p.arrays, meta, source=p.source)


def test_a_read_beyond_the_limits_envelope_is_refused_by_the_reader():
    part = envelope_part_of(_spec(Limits(max_field_T=7.0, max_surface_relaxivity_m_per_s=5e-5)).validate())
    p = _pack_with_envelope_of(part)
    assert p.envelope.B0_list == (7.0,) and p.envelope.chi_max == 1e-6
    chi = dr.Tissue(chi_iso=-1e-7)
    assert np.all(np.isfinite(p.replay(dr.gre(0.006), tissue=chi, scanner=7.0)))     # at the field limit
    assert np.all(np.isfinite(p.replay(dr.gre(0.006), tissue=chi, scanner=3.0)))     # below it
    with pytest.raises(ValueError, match=r"B0 = 11\.7 T is beyond the 7 T"):
        p.replay(dr.gre(0.006), tissue=chi, scanner=11.7)                            # beyond max_field_T
    with pytest.raises(ValueError, match="certified field scale"):
        p.replay(dr.gre(0.006), tissue=dr.Tissue(chi_iso=-1e-5), scanner=7.0)        # beyond the pools' chi
    waveform = dr.pgste([[1.0, 0.0, 0.0]], 0.001, 0.004, gradient_strengths=0.0)
    limit = p.rho2_over_D_max * p.diffusivity
    assert limit == pytest.approx(5e-5)                                              # the relaxivity limit
    with pytest.raises(ValueError, match="beyond this pack's contact envelope"):
        p.replay(waveform, tissue=dr.Tissue(rho2=2.0 * limit))                       # beyond the limit
    assert np.all(np.isfinite(p.replay(waveform, tissue=dr.Tissue(rho2=0.5 * limit))))
