"""A pool that lives on a wall's surface in a substrate spec (:attr:`~dmipy_replay.spec.substrate.PoolSpec.on_surface`): it
parses, validates and writes out again unchanged; it holds no volume and is seeded alone by area; every declaration that
describes no walkable surface pool is refused by a name of its own; and a spec without one serialises byte for byte as before."""
import copy
import json
from pathlib import Path

import pytest

from dmipy_replay import ReplayPack
from dmipy_replay.spec.substrate import (SCHEMA_PATH, SEEDING_RULES, PoolSpec, SpecError, SubstrateSpec, load_spec,
                                         validate)

DATA = Path(__file__).parent / "data"


def spec_dict(instance=0):
    """Water on the surface of a sealed 4.3 um cylinder, or on one or all of three cylinders."""
    surface = {"kind": "cylinder", "axis": [0.0, 0.0, 1.0]}
    if instance == 0:
        surface.update(center=[0.7e-6, -1.1e-6, 0.0], radius=4.3e-6)
    else:
        surface["instances"] = {"centers": [[-6e-6, 0.0, 0.0], [0.0, 3.1e-6, 0.0], [6e-6, -1e-6, 0.0]],
                                "radii": [1.3e-6, 0.37e-6, 2.9e-6]}
    zero = {"inside": 0.0, "outside": 0.0}
    return {"substrate_spec_version": "0.1", "id": "test/surface-pool",
            "domain": {"box_min": [-13e-6, -11e-6, -17e-6], "box_max": [13e-6, 11e-6, 17e-6],
                       "boundary": ["open", "open", "open"], "surface_relaxivity": 0.0},
            "pools": [{"id": 0, "name": "extra", "D": 2e-9, "water_fraction": 0.0, "T2": None, "T1": None,
                       "susceptibility": None},
                      {"id": 1, "name": "intra", "D": 2e-9, "water_fraction": 0.0, "T2": None, "T1": None,
                       "susceptibility": None},
                      {"id": 2, "name": "lamella", "D": 0.83e-9, "T2": 0.0137, "T1": None, "susceptibility": None,
                       "on_surface": {"wall": "membrane", "instance": instance}}],
            "walls": [{"name": "membrane", "surface": surface, "inside_pool": 1, "outside_pool": 0,
                       "permeability": {"in_to_out": 0.0, "out_to_in": 0.0}, "surface_relaxivity": dict(zero),
                       "mt_reactivity": dict(zero)}],
            "seeding": {"pools": [2], "rule": "uniform_by_area", "positions": None},
            "validity": {"smallest_feature": 0.37e-6, "tiers": ["gradient", "surface"], "min_gap": None,
                         "mesh_edge_feature_ratio": None, "thinnest_shell": None},
            "frame": {"axis": [0.0, 0.0, 1.0], "in_plane": None, "source": None}, "description": "",
            "nominal_field_T": None, "request": None, "realisation": None, "provenance": None}


@pytest.mark.parametrize("instance", [0, 1, 2, "all"])
def test_a_surface_pool_validates_and_writes_out_unchanged(instance, tmp_path):
    d = spec_dict(instance)
    spec = SubstrateSpec.from_dict(copy.deepcopy(d)).validate()
    assert spec.to_dict() == d                              # no water_fraction appears, nothing is lost
    pool = spec.pool("lamella")
    assert pool.on_surface == {"wall": "membrane", "instance": instance}
    assert pool.water_fraction is None and spec.seeding.weights is None
    assert load_spec(spec.save(tmp_path / "s.sub.json")).to_dict() == d


def test_the_scaled_spec_keeps_its_surface_pool():
    spec = SubstrateSpec.from_dict(spec_dict("all")).validate().scaled(1.7)
    pool = spec.pool("lamella")
    assert pool.D == pytest.approx(0.83e-9 * 1.7 ** 2) and pool.on_surface["instance"] == "all"
    assert spec.walls[0].surface.instances["radii"] == pytest.approx([1.3e-6 * 1.7, 0.37e-6 * 1.7, 2.9e-6 * 1.7])


def test_a_volume_walk_may_stand_beside_an_unseeded_surface_pool():
    d = spec_dict()
    d["pools"][1]["water_fraction"] = 1.0
    d["seeding"].update(pools=[1], rule="uniform_by_volume", weights="water_fraction")
    validate(d)


def _set(path, value):
    def change(d):
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = value
    return change


def _drop(path):
    def change(d):
        for k in path[:-1]:
            d = d[k]
        del d[path[-1]]
    return change


POOL, SURFACE = ("pools", 2), ("walls", 0, "surface")


@pytest.mark.parametrize("change, name", [
    (_set((*POOL, "on_surface"), "membrane"), "surface_pool_declaration"),
    (_set((*POOL, "on_surface"), {"wall": "membrane"}), "surface_pool_declaration"),
    (_set((*POOL, "on_surface"), {"wall": "membrane", "instance": 0, "side": "inside"}), "surface_pool_declaration"),
    (_set((*POOL, "D"), None), "surface_pool_declaration"),
    (_set((*POOL, "D"), 0.0), "surface_pool_declaration"),
    (_set((*POOL, "D"), float("nan")), "surface_pool_declaration"),
    (_set((*POOL, "water_fraction"), 0.0), "surface_pool_volume"),
    (_set((*POOL, "water_fraction"), 0.31), "surface_pool_volume"),
    (_set(("walls", 0, "inside_pool"), 2), "surface_pool_volume"),
    (_set(("walls", 0, "outside_pool"), 2), "surface_pool_volume"),
    (_set((*POOL, "on_surface", "wall"), "sheath"), "surface_pool_wall"),
    (_set((*POOL, "on_surface", "wall"), ["membrane"]), "surface_pool_wall"),
    (_set((*SURFACE, "kind"), "sphere"), "surface_pool_kind"),
    (_set((*POOL, "on_surface", "instance"), 1), "surface_pool_instance"),
    (_set((*POOL, "on_surface", "instance"), -1), "surface_pool_instance"),
    (_set((*POOL, "on_surface", "instance"), False), "surface_pool_instance"),
    (_set((*POOL, "on_surface", "instance"), "every"), "surface_pool_instance"),
    (_set((*SURFACE, "radius"), -4.3e-6), "surface_pool_instance"),
    (_set(("seeding",), {"pools": [2], "rule": "uniform_by_volume", "weights": "thin"}), "surface_pool_seeding"),
    (_set(("seeding", "weights"), "water_fraction"), "surface_pool_seeding"),
    (_set(("seeding", "weights"), "thin"), "surface_pool_seeding"),
    (_set(("seeding", "pools"), [1, 2]), "surface_pool_seeding"),
    (_set(("seeding", "pools"), [1]), "surface_pool_seeding"),
    (_set((*SURFACE, "axis"), [0.0, 0.1, 1.0]), "surface_pool_axis"),
    (_set(("domain", "boundary"), ["open", "open", "reflect"]), "surface_pool_domain"),
    (_set((*SURFACE, "center"), [9.1e-6, 0.0, 0.0]), "surface_pool_domain"),
])
def test_a_declaration_that_describes_no_walkable_surface_pool_is_refused_by_name(change, name):
    d = spec_dict()
    change(d)
    with pytest.raises(SpecError, match=f"^{name}: "):
        validate(d)


def test_one_instance_of_many_that_leaves_the_box_is_named():
    d = spec_dict("all")
    d["walls"][0]["surface"]["instances"]["centers"][1] = [0.0, 10.9e-6, 0.0]
    with pytest.raises(SpecError, match="^surface_pool_domain: .*instance 1 "):
        validate(d)
    d["domain"]["boundary"] = ["open", "periodic", "open"]            # it wraps across a periodic face
    validate(d)
    d["walls"][0]["surface"]["instances"]["centers"][1] = [0.0, 11.1e-6, 0.0]
    with pytest.raises(SpecError, match="^surface_pool_domain: .*instance 1 "):
        validate(d)


def test_the_area_rule_belongs_to_a_pool_on_a_surface():
    d = spec_dict()
    del d["pools"][2]["on_surface"]
    d["pools"][2]["water_fraction"] = 1.0
    with pytest.raises(SpecError, match="^surface_pool_seeding: "):
        validate(d)
    d["seeding"]["rule"] = "uniform_by_volume"
    with pytest.raises(SpecError, match="seeding.*weights"):          # a volume walk still says how its walkers count
        validate(d)
    d["seeding"]["weights"] = "thin"
    validate(d)


def test_how_finely_a_walk_stores_the_pool_is_no_part_of_the_substrate():
    d = spec_dict()
    d["pools"][2]["path_basis"] = {"order": 16}
    with pytest.raises(SpecError, match="unknown keys.*path_basis"):
        SubstrateSpec.from_dict(d)


def test_a_volume_pool_still_states_its_water_fraction():
    d = spec_dict()
    del d["pools"][1]["water_fraction"]
    with pytest.raises(SpecError, match="'intra'.*water_fraction"):
        validate(d)
    assert PoolSpec(1, "intra", None).water_fraction == 1.0


def test_a_spec_without_a_surface_pool_serialises_as_before():
    meta = ReplayPack.load(DATA / "cylinder.rpk", allow_uncertified=True).meta["substrate"]
    assert json.dumps(SubstrateSpec.from_dict(copy.deepcopy(meta)).to_dict()) == json.dumps(meta)
    assert not any("on_surface" in p for p in SubstrateSpec.from_dict(meta).to_dict()["pools"])


def test_the_schema_states_the_surface_pool():
    schema = json.loads(SCHEMA_PATH.read_text())
    pool = schema["properties"]["pools"]["items"]
    assert "on_surface" in pool["properties"] and "path_basis" not in pool["properties"]
    assert schema["properties"]["seeding"]["properties"]["rule"]["enum"] == list(SEEDING_RULES)
