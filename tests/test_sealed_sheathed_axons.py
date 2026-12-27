"""Water behind sealed walls is served also where two walls share a centre: a myelinated axon is ONE object of the weights.

The published packs of this kind hold some axons that are closed and have a myelin sheath: two concentric walls (the axolemma and
the sheath) of one object of the permeability weights. Counting wall instances (two per sheathed axon) against the weights'
objects (one per axon) found no match, so no water could be shown to be sealed. Walls with one centre and one axis are one object;
where the walls cannot be matched to the weights' objects one to one, the refusal stays.

THE FIXTURE (:func:`sheathed_pack`) is the committed ``tests/data/weights/permeable_weights.rpk`` (sha256 checked; 2,000 real
walkers, whose stored paths are what is replayed) with a substrate and a weights reference written over its header: four
sheathed axons, the first two sealed and the other two leaking, then two plain axons that leak, in a medium of outside water.
Where each walker STARTS (its pool and its position) is given by :data:`WALKERS`, because the file's own walkers all start in
one cylinder; the weights' column is not read by a plain read, only its header is. No writer made this file's headers.

  object  0  1  2  3  4  5          pools  0 outside, 1 lumen, 2 myelin water, 3 lumen of a plain axon
  axon    sheathed (axolemma + sheath)   plain
  weights sealed  leaking (ladder 2e-5 .. 8e-5 m/s, as the file's 5e-5 is not the only one walked)
"""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay.weights import read as weights_read
from dmipy_replay.spec.substrate import SubstrateSpec

from test_weights_replay import KAPPA_REF, PACK, fresh

PACK_SHA256 = "8a8984a1b127721510b2518d3deec01d882a40c5c4cfaad77a7daa233b713e3c"
INNER, OUTER = 2e-6, 3e-6
CENTRES = [[10e-6 * i, 0.0, 0.0] for i in range(6)]
FILE_KAPPA = 5e-5
LADDER = (2e-5, 8e-5)
SEALED = [0, 1]

#: start group -> (first walker, one past the last, pool, the object whose water it is, where it starts)
WALKERS = {"lumen 0": (0, 300, 1, 0, "lumen"), "lumen 1": (300, 600, 1, 1, "lumen"),
           "lumen 2": (600, 800, 1, 2, "lumen"), "lumen 3": (800, 1000, 1, 3, "lumen"),
           "myelin 0": (1000, 1100, 2, 0, "myelin"), "myelin 2": (1100, 1200, 2, 2, "myelin"),
           "plain": (1200, 1400, 3, 4, "lumen"), "outside": (1400, 2000, 0, None, "outside")}


def mask(*groups):
    out = np.zeros(2000, dtype=bool)
    for g in groups:
        out[WALKERS[g][0]:WALKERS[g][1]] = True
    return out


def starts_of():
    """Pool labels and start positions of the 2,000 walkers: each in the disk, annulus or outside water it is named for."""
    rng = np.random.default_rng(20)
    labels = np.zeros(2000, dtype=np.int64)
    xyz = np.zeros((2000, 3))
    for first, stop, pool, obj, where in WALKERS.values():
        n = stop - first
        labels[first:stop] = pool
        if where == "outside":
            xyz[first:stop] = rng.uniform([-5e-6, 6e-6, -1e-6], [55e-6, 9e-6, 1e-6], (n, 3))
            continue
        low, high = (0.0, 0.9 * INNER) if where == "lumen" else (1.1 * INNER, 0.9 * OUTER)
        r = np.sqrt(rng.uniform(low ** 2, high ** 2, n))
        phi = rng.uniform(0, 2 * np.pi, n)
        xyz[first:stop] = np.array(CENTRES[obj]) + np.stack([r * np.cos(phi), r * np.sin(phi), rng.uniform(-1e-6, 1e-6, n)], 1)
    return labels, xyz


def substrate_dict(base, *, sheath_kappa=FILE_KAPPA, sheathed=4):
    """Four sheathed axons then two plain ones (``sheathed`` of them with a sheath: fewer leaves a bare axolemma)."""
    sub = copy.deepcopy(base)
    sub["pools"] = [{"id": i, "name": n, "D": d, "water_fraction": f, "T2": None, "T1": None, "susceptibility": None}
                    for i, (n, d, f) in enumerate([("extra", 2e-9, 1.0), ("intra", 2e-9, 1.0), ("myelin", 0.0, 0.4),
                                                   ("plain", 2e-9, 1.0)])]
    sub["seeding"] = {"pools": [0, 1, 2, 3], "rule": "uniform_by_volume", "weights": "water_fraction", "positions": None}

    def wall(name, centres, radius, inside, outside, kappa):
        return {"name": name, "surface": {"kind": "cylinder", "radius": radius, "axis": [0.0, 0.0, 1.0],
                                          "instances": {"centers": [list(c) for c in centres], "radii": [radius] * len(centres)}},
                "inside_pool": inside, "outside_pool": outside,
                "permeability": {"in_to_out": kappa, "out_to_in": kappa},
                "surface_relaxivity": {"inside": 0.0, "outside": 0.0}, "mt_reactivity": {"inside": 0.0, "outside": 0.0}}

    sub["walls"] = [wall("axolemma", CENTRES[:4], INNER, 1, 2, FILE_KAPPA),
                    wall("sheath", CENTRES[:sheathed], OUTER, 2, 0, sheath_kappa),
                    wall("membrane", CENTRES[4:], INNER, 3, 0, FILE_KAPPA)]
    return sub


def reference_of(pack, rungs, n_objects=6):
    """The weights' header of ``pack`` with the reference ``rungs`` (m/s per design, per object), 50/50, sealed objects 0 and 1."""
    header = dict(pack.weights.header, n_objects=n_objects, sealed_objects=list(SEALED))
    to_column = pack.weights.length_m / pack.diffusivity
    designs = [{"walkers": [0, 2000], "kind": "walker", "rungs": np.array(rungs) * to_column,
                "fractions": [1.0 / len(rungs)] * len(rungs)}]
    header["reference"] = {"designs": designs}
    return header


def sheathed_pack(monkeypatch, *, rungs=None, sheath_kappa=FILE_KAPPA, sheathed=4, n_objects=6):
    """A real pack whose substrate and weights' header are the layout above and whose walkers start where WALKERS says."""
    assert hashlib.sha256(PACK.read_bytes()).hexdigest() == PACK_SHA256
    pack = fresh()
    if rungs is None:
        rungs = [[0, 0, LADDER[0], LADDER[0], LADDER[0], LADDER[0]], [0, 0, LADDER[1], LADDER[1], LADDER[1], LADDER[1]]]
    header = reference_of(pack, rungs, n_objects)
    pack.meta = {**pack.meta, "substrate": substrate_dict(pack.meta["substrate"], sheath_kappa=sheath_kappa, sheathed=sheathed)}
    pack._reference_loader = lambda: header
    labels, xyz = starts_of()

    def start_rows(pack_, compartment):
        keep = np.ones(2000, bool) if compartment is None else np.asarray(compartment)
        return labels[keep], lambda: xyz[keep]
    monkeypatch.setattr(weights_read, "_start_rows", start_rows)
    return pack


@pytest.fixture(scope="module")
def seq():
    return dr.pgse([[1, 0, 0], [0, 0, 1]], 0.006, 0.02, bvalues=[1e9, 3e9])


def unchecked(pack, seq, **kw):
    """The read that asks nothing of the walls: what the pack served before the refusal existed."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(weights_read, "check_plain_permeability", lambda *a, **k: None)
        return pack.replay(seq, **kw)


REFUSED = r"^read_needs_permeability: this pack was walked at many permeabilities, from 2e-05 to 8e-05 m/s"


# ----- the layout, counted -----------------------------------------------------------------------------------------------
def test_the_walls_of_a_sheathed_axon_are_one_object(monkeypatch):
    pack = sheathed_pack(monkeypatch)
    objects = weights_read._wall_objects(pack.substrate.walls, 6)
    assert [o.tolist() for o in objects] == [[0, 1, 2, 3], [0, 1, 2, 3], [4, 5]]


def test_walls_of_two_different_axons_are_not_one_object_where_they_touch():
    """Sheaths 6 um apart touch (3 + 3 um); an axon's sheath touching its neighbour's is no object of its own."""
    walls = SubstrateSpec.from_dict(substrate_dict(fresh().meta["substrate"])).walls
    two = [w for w in walls[:2]]
    cut = []
    for w in two:
        instances = {"centers": [[0.0, 0, 0], [6e-6, 0, 0]], "radii": [w.surface.radius] * 2}
        cut.append(type(w)(**{**vars(w), "surface": type(w.surface)(**{**vars(w.surface), "instances": instances})}))
    assert [o.tolist() for o in weights_read._wall_objects(cut, 2)] == [[0, 1], [0, 1]]
    assert weights_read._wall_objects(cut, 1) is None


def test_walls_that_cannot_be_matched_to_the_objects_one_to_one_are_not_counted(monkeypatch):
    walls = sheathed_pack(monkeypatch).substrate.walls
    assert weights_read._wall_objects(walls, 5) is None and weights_read._wall_objects(walls, 7) is None
    assert weights_read._wall_objects(walls, 12) is None                 # 4 + 4 + 2 instances is no count of axons
    def walls_of(edit):
        sub = substrate_dict(fresh().meta["substrate"])
        edit(sub["walls"])
        return SubstrateSpec.from_dict(sub).walls

    shifted = walls_of(lambda w: w[1]["surface"]["instances"]["centers"][0].__setitem__(0, 1e-9))
    assert weights_read._wall_objects(shifted, 6) is None              # a sheath that is not that axolemma's: seven objects
    assert weights_read._wall_objects(shifted, 7) is not None
    twice = walls_of(lambda w: w[0]["surface"]["instances"]["centers"].__setitem__(1, list(CENTRES[0])))
    assert weights_read._wall_objects(twice, 5) is None                # one wall holding one centre twice


def test_walls_that_share_no_centre_are_counted_as_before(monkeypatch):
    walls = [w for w in sheathed_pack(monkeypatch).substrate.walls if w.name != "sheath"]
    assert [o.tolist() for o in weights_read._wall_objects(walls, 6)] == [[0, 1, 2, 3], [4, 5]]


# ----- what is served and what is refused --------------------------------------------------------------------------------
@pytest.mark.parametrize("groups", [("lumen 0",), ("lumen 1",), ("lumen 0", "lumen 1")])
def test_the_water_of_the_sealed_sheathed_axons_alone_is_served_with_the_bits_it_always_had(monkeypatch, seq, groups):
    pack = sheathed_pack(monkeypatch)
    selected = mask(*groups)
    assert np.array_equal(pack.replay(seq, compartment=selected), unchecked(pack, seq, compartment=selected))


@pytest.mark.parametrize("groups", [("myelin 0",), ("myelin 2",), ("myelin 0", "lumen 0"), ("lumen 2",), ("lumen 3",),
                                    ("lumen 2", "lumen 3"), ("plain",), ("outside",), ("lumen 0", "lumen 2"),
                                    ("lumen 0", "outside")])
def test_the_sheaths_water_the_leaking_axons_and_the_water_outside_are_refused(monkeypatch, seq, groups):
    pack = sheathed_pack(monkeypatch)
    with pytest.raises(ValueError, match=REFUSED):
        pack.replay(seq, compartment=mask(*groups))


def test_the_whole_is_refused(monkeypatch, seq):
    pack = sheathed_pack(monkeypatch)
    with pytest.raises(ValueError, match=REFUSED):
        pack.replay(seq)
    with pytest.raises(ValueError, match=REFUSED):
        pack.replay(seq, compartment=np.ones(2000, bool))


def test_a_sheathed_pack_whose_walls_are_not_one_to_one_with_the_objects_refuses_even_the_sealed_water(monkeypatch, seq):
    for n_objects in (5, 7):
        pack = sheathed_pack(monkeypatch, n_objects=n_objects,
                             rungs=[[0, 0] + [2e-5] * (n_objects - 2), [0, 0] + [8e-5] * (n_objects - 2)])
        with pytest.raises(ValueError, match=REFUSED):
            pack.replay(seq, compartment=mask("lumen 0", "lumen 1"))


def test_a_pack_walked_at_its_files_value_is_read_whole_and_the_sealed_water_alone_as_before(monkeypatch, seq):
    rungs = [[0, 0] + [FILE_KAPPA] * 4]
    pack = sheathed_pack(monkeypatch, rungs=rungs)
    assert weights_read.walked_permeabilities(pack) is None
    assert np.array_equal(pack.replay(seq), unchecked(pack, seq))


@pytest.mark.parametrize("groups", [(), ("lumen 0", "lumen 1")])
def test_a_sheath_walked_leaking_where_its_file_says_closed_is_refused_beyond_the_sealed_water(monkeypatch, seq, groups):
    """The axolemmas match their file's value, the outer walls (sheaths) do not: the object is not read at its file's values."""
    pack = sheathed_pack(monkeypatch, rungs=[[0, 0] + [FILE_KAPPA] * 4], sheath_kappa=0.0)
    if groups:
        selected = mask(*groups)
        assert np.array_equal(pack.replay(seq, compartment=selected), unchecked(pack, seq, compartment=selected))
        return
    for selected in (None, mask("lumen 2"), mask("outside")):
        with pytest.raises(ValueError, match=r"^read_needs_permeability: this pack was walked at 5e-05 m/s"):
            pack.replay(seq, compartment=selected)
