"""The shared tissue dictionary on a pack read from the Hub, and the permeability in it.

* A :class:`~dmipy_replay.replay.remote.RemotePack` takes the same dictionary through the same translation
  (``takes_tissue_dictionary``): its substrate comes with its header, so no channel is fetched for it (the requests are counted).
* ``walls.<name>.permeability`` is the walked pair unless the read is ``replay_weighted`` on a pack whose weights hold the
  target: then it is ``kappa_target``. Every other case is refused by the solver's key.

``tests/data/weights/permeable_weights.rpk`` is the smallest weighted pack: one wall, ``membrane``, walked at 5e-5 m/s both ways,
and its column declares that one permeability alone (a single rung); a wider declared range is stood in for where a test needs it.
"""
import dataclasses
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay.container import read_safetensors, write_safetensors
from dmipy_replay.replay.remote import RemotePack
from dmipy_replay.replay.weights import read as weights_read
from dmipy_replay.replay.weights.pack import is_column_tensor
from dmipy_replay.replay.weights.reader import WeightsRefusal
from dmipy_replay.spec.substrate import Directional, SubstrateSpec
from dmipy_replay.spec.tissue import SAME_VALUE, Tissue, tissue_from_dictionary

from test_remote import _serve
from test_tissue_dictionary import SHARED, refused
from test_weights_replay import KAPPA_REF, PACK, fresh

DATA = Path(__file__).parent / "data"
WALL = "membrane"
PACK_SHA256 = "8a8984a1b127721510b2518d3deec01d882a40c5c4cfaad77a7daa233b713e3c"
WALKED = 5e-5                  # the pack's own wall, as its substrate states it (KAPPA_REF is the column's unit conversion of it)
TABLE_MAX = 3e-5


def leak(kappa, wall=WALL):
    return {"walls": {wall: {"permeability": kappa}}}


@pytest.fixture(scope="module")
def pack():
    assert hashlib.sha256(PACK.read_bytes()).hexdigest() == PACK_SHA256
    return fresh()


@pytest.fixture(scope="module")
def table_file(tmp_path_factory):
    """Exercise a three-cylinder table in the serialized header of a pack without weights."""
    assert hashlib.sha256(PACK.read_bytes()).hexdigest() == PACK_SHA256
    arrays, header = read_safetensors(PACK)
    meta = json.loads(header["rpk"])
    wall = meta["substrate"]["walls"][0]
    wall["surface"]["instances"] = dict(centers=[[0, 0, 0], [5e-6, 0, 0], [-5e-6, 0, 0]], radii=[2e-6] * 3)
    wall["permeability"] = dict(in_to_out=TABLE_MAX, out_to_in=TABLE_MAX)
    wall["permeability_table"] = dict(breakpoints=[], in_to_out=[[0, 1e-5, TABLE_MAX]], out_to_in=[[0, 2e-5, TABLE_MAX]])
    path = tmp_path_factory.mktemp("permeability_table") / "table.rpk"
    meta["replay_envelope"].pop("permeability_weights")
    meta["compression"]["channels"].pop("permeability_weights")
    paths = {name: data for name, data in arrays.items() if not is_column_tensor(name)}
    write_safetensors(path, paths, {**header, "rpk": json.dumps(meta)})
    return path


@pytest.fixture(scope="module")
def seq():
    return dr.pgse([[1, 0, 0], [0, 0, 1]], 0.006, 0.02, bvalues=[1e9, 3e9])


def weighted(pack, seq, tissue, **kw):
    return pack.replay_weighted(seq, tissue=tissue, v_budget=8.0, weights_tol=0.25, **kw)


def same(a, b):
    assert np.array_equal(a.signal, b.signal) and np.array_equal(a.weights.log_w, b.weights.log_w)
    assert [p.value for pair in a.plans for p in pair] == [p.value for pair in b.plans for p in pair]


@pytest.fixture
def wider_range(monkeypatch):
    """The pack stands for one that declares 0.4 to 1.6 times its reference (the fixture declares the reference alone)."""
    monkeypatch.setattr(weights_read, "declared_permeability", lambda pack: (0.4 * KAPPA_REF, 1.6 * KAPPA_REF))


def two_walls(permeable=(2e-5, 3e-5), **limits):
    """The shared file with both its walls permeable (walked ``permeable``) and, optionally, ``limits`` beside its own."""
    spec = SubstrateSpec.from_dict(json.loads((SHARED / "fig8.sub.json").read_text()))
    walls = [dataclasses.replace(w, permeability=Directional(k, k)) for w, k in zip(spec.walls, permeable)]
    return dataclasses.replace(spec, walls=walls, limits=dataclasses.replace(spec.limits, **limits))


# ----- the permeability, against the present argument ---------------------------------------------------------------------
def test_the_walls_permeability_is_kappa_target_to_the_bit(pack, seq):
    same(weighted(pack, seq, leak(KAPPA_REF)), weighted(pack, seq, Tissue(kappa_target=KAPPA_REF)))
    assert pack.overrides == [{"key": "walls[0] 'membrane'.permeability", "file": {"in_to_out": WALKED, "out_to_in": WALKED},
                               "tissue": {"in_to_out": KAPPA_REF, "out_to_in": KAPPA_REF}, "from": "tissue.walls.membrane"}]


def test_a_number_and_the_two_directions_are_the_same_target(pack, seq):
    both = {"in_to_out": KAPPA_REF, "out_to_in": KAPPA_REF}
    same(weighted(pack, seq, leak(both)), weighted(pack, seq, leak(KAPPA_REF)))


def test_a_target_inside_the_declared_range_is_read_to_the_bit(pack, seq, wider_range):
    k = 0.6 * KAPPA_REF
    got = weighted(pack, seq, leak(k))
    same(got, weighted(pack, seq, Tissue(kappa_target=k)))
    assert not np.allclose(got.signal, weighted(pack, seq, Tissue(kappa_target=KAPPA_REF)).signal, atol=1e-6)
    assert pack.overrides[0]["tissue"] == {"in_to_out": k, "out_to_in": k} and pack.overrides[0]["file"]["in_to_out"] == WALKED


def test_the_rest_of_the_dictionary_goes_through_the_weighted_read(pack, seq):
    doc = {"surface_relaxivity": 3e-6, "nominal_field_T": 3.0, **leak(KAPPA_REF)}
    want = pack.nominal.replace(rho2=3e-6, kappa_target=KAPPA_REF)
    same(weighted(pack, seq, doc), weighted(pack, seq, want, scanner=3.0))
    assert [o["key"] for o in pack.overrides] == ["walls[0] 'membrane'.surface_relaxivity", "walls[0] 'membrane'.permeability",
                                                  "nominal_field_T"]                  # the permeability follows the wall's relaxivity


def test_without_a_permeability_the_weighted_read_asks_for_one(pack, seq):
    with pytest.raises(ValueError, match="states its permeability"):
        weighted(pack, seq, {"surface_relaxivity": 3e-6})


# ----- every other read serves the walked value only ---------------------------------------------------------------------
def test_a_plain_read_takes_the_walked_permeability_and_refuses_another(pack, seq):
    got = pack.replay(seq, tissue=leak(KAPPA_REF))
    assert np.array_equal(got, pack.replay(seq))
    near = KAPPA_REF * (1 + SAME_VALUE / 2)
    assert np.array_equal(pack.replay(seq, tissue=leak(near)), got)
    for k in (0.6 * KAPPA_REF, 0.0, KAPPA_REF * (1 + 2 * SAME_VALUE)):
        with pytest.raises(ValueError, match=r"^walls\[0\] 'membrane'\.permeability: .*not the walked pair"):
            pack.replay(seq, tissue=leak(k))
        with pytest.raises(ValueError, match=r"^walls\[0\] 'membrane'\.permeability: .*not the walked pair"):
            pack.plan(seq, tissue=leak(k))


@pytest.mark.parametrize("from_hub", [False, True], ids=["local", "hub"])
def test_per_cylinder_wall_refuses_its_largest_value_in_plain_and_weighted_reads(table_file, seq, from_hub):
    def check(p):
        message = r"^tissue\.walls\.membrane\.permeability: this file holds one value per cylinder"
        with pytest.raises(ValueError, match=message):
            p.replay(seq, tissue=leak(TABLE_MAX))
        with pytest.raises(ValueError, match=message):
            weighted(p, seq, leak({"in_to_out": TABLE_MAX, "out_to_in": TABLE_MAX}))
        doc = {"walls": {WALL: {}}}
        assert np.array_equal(p.replay(seq, tissue=doc), p.replay(seq))

    if from_hub:
        data = table_file.read_bytes()
        with _serve(data) as (url, _):
            check(remote_of(data, url))
    else:
        check(dr.read_rpk(table_file, allow_uncertified=True))


def test_the_walked_table_is_reported_with_statistics_for_each_direction(table_file, seq):
    pack = dr.read_rpk(table_file, allow_uncertified=True)
    pack.replay(seq, tissue={})
    assert pack.overrides == [{
        "key": "walls[0] 'membrane'.permeability",
        "file": {"table": {
            "in_to_out": {"count": 3, "lowest": 0.0, "median": 1e-5, "highest": TABLE_MAX},
            "out_to_in": {"count": 3, "lowest": 0.0, "median": 2e-5, "highest": TABLE_MAX},
        }},
        "tissue": None,
        "from": "file",
    }]


RUNGS = (2e-5, 5e-5, 8e-5)     # what the three objects of the fixture are said to have been walked at


@pytest.fixture(scope="module")
def ladder_file(tmp_path_factory):
    """The weighted fixture whose column states three walked permeabilities; its substrate still states one, 5e-5 m/s."""
    assert hashlib.sha256(PACK.read_bytes()).hexdigest() == PACK_SHA256
    arrays, header = read_safetensors(PACK)
    scale = KAPPA_REF / arrays["wref_rungs_d0"][0, 0]                      # m/s per column unit
    path = tmp_path_factory.mktemp("several_permeabilities") / "ladder.rpk"
    table = np.array([RUNGS]) / scale
    was, now = (hashlib.sha256(t.tobytes()).hexdigest() for t in (arrays["wref_rungs_d0"], table))
    assert header["rpk"].count(was) == 1
    write_safetensors(path, {**arrays, "wref_rungs_d0": table}, {**header, "rpk": header["rpk"].replace(was, now)})
    return path


@pytest.mark.parametrize("from_hub", [False, True], ids=["local", "hub"])
def test_a_plain_read_of_a_pack_walked_at_several_permeabilities_serves_none(ladder_file, seq, from_hub):
    """dmipy-replay served such a pack's average as the signal at the number its file states: 0.287 where 0.207 was right."""
    def check(p):
        assert float(p.substrate.walls[0].permeability.in_to_out) == WALKED       # the file still states one number
        message = r"^read_needs_permeability: this pack was walked at many permeabilities, from 2e-05 to 8e-05 m/s"
        for k in (WALKED, KAPPA_REF, RUNGS[0], RUNGS[2], 0.0, {"in_to_out": WALKED, "out_to_in": WALKED}):
            for read in (p.replay, p.plan):
                with pytest.raises(ValueError, match=message):
                    read(seq, tissue=leak(k))
        doc = {"surface_relaxivity": 0.0}
        for read in (p.replay, p.plan):
            for tissue in (None, doc, Tissue()):
                with pytest.raises(ValueError, match=message) as refused:
                    read(seq, tissue=tissue)
                assert "replay_weighted(..., tissue=Tissue(kappa_target=...))" in str(refused.value)

    if from_hub:
        data = ladder_file.read_bytes()
        with _serve(data) as (url, _):
            check(remote_of(data, url))
    else:
        check(dr.read_rpk(ladder_file, allow_uncertified=True))


def test_a_view_whose_weights_are_stored_apart_serves_no_permeability(seq):
    """A columnar layout keeps its weights outside a view: the header's flag stands, the channel block does not (as in the views of
    myelin-mosaic-10k-p16)."""
    apart = fresh()
    channels = {k: v for k, v in apart.meta["compression"]["channels"].items() if k != "permeability_weights"}
    apart.meta = {**apart.meta, "compression": {**apart.meta["compression"], "channels": channels}}
    assert apart.meta["replay_envelope"]["permeability_weights"] is True
    message = r"^read_needs_permeability: .*stated with its weights, which this view does not hold"
    with pytest.raises(ValueError, match=message):
        apart.replay(seq, tissue=leak(WALKED))
    with pytest.raises(ValueError, match=message) as refused:
        apart.replay(seq)
    assert "replay_weighted(..., " in str(refused.value)


def reference_view(pack, rungs, *, sealed=(), fractions=None):
    """Use the fixture's wall declaration and replace only the resolved reference metadata."""
    scale = pack.diffusivity / pack.weights.length_m
    header = dict(pack.weights.header, sealed_objects=list(sealed))
    if fractions is None:
        fractions = [[1 / len(table)] * len(table) for table in rungs]
    header["reference"] = {"designs": [
        {"rungs": np.array(table) / scale, "fractions": shares}
        for table, shares in zip(rungs, fractions)]}
    return SimpleNamespace(_reference_loader=lambda: header, substrate=pack.substrate,
                           diffusivity=pack.diffusivity, meta=pack.meta)


@pytest.mark.parametrize("rungs, walked", [
    ([[5e-5, 5e-5, 5e-5]], None),
    ([[5e-5, 5e-5, 5e-5 * (1 + SAME_VALUE / 2)]], None),
    ([[3e-5, 5e-5, 5e-5]], (3e-5, 5e-5)),
    ([[2e-6] * 3, [5e-5] * 3], (2e-6, 5e-5)),
    ([[2e-6, 5e-5, 5e-5], [5e-5] * 3], (2e-6, 5e-5)),
    ([[0.0] * 3, [5e-5] * 3], (0.0, 5e-5)),
    ([[5.1e-5] * 3], (5.1e-5, 5.1e-5)),
], ids=["one", "one in single precision", "by object", "by rung", "ladder on one object",
        "with a closed rung", "off the file value"])
def test_the_walked_permeabilities_are_read_from_the_columns_reference(pack, rungs, walked):
    got = weights_read.walked_permeabilities(reference_view(pack, [rungs]))
    assert got is None if walked is None else got == pytest.approx(walked, rel=1e-12)


def test_sealed_objects_and_later_designs_count_as_they_were_walked(pack):
    def walked(sealed, *designs):
        return weights_read.walked_permeabilities(reference_view(pack, designs, sealed=sealed))

    assert walked([0], [[0.0, 5e-5, 5e-5]]) is None
    assert walked([0, 1, 2], [[0.0] * 3]) is None
    assert walked([], [[5e-5] * 3], [[1e-5] * 3]) == pytest.approx((1e-5, 5e-5))


def test_a_rung_of_zero_probability_cannot_change_the_plain_read(pack, seq, tmp_path):
    arrays, header = read_safetensors(PACK)
    meta = json.loads(header["rpk"])
    reference = meta["compression"]["channels"]["permeability_weights"]["header"]["reference"]
    design, = reference["designs"]
    nominal = arrays["wref_rungs_d0"]
    table = np.concatenate((nominal * 0.04, nominal))
    design.update(rungs_shape=list(table.shape), rungs_sha256=hashlib.sha256(table.tobytes()).hexdigest(),
                  fractions=[0.0, 1.0], seed=27)
    path = tmp_path / "zero-probability.rpk"
    write_safetensors(path, {**arrays, "wref_rungs_d0": table}, {**header, "rpk": json.dumps(meta)})
    view = dr.read_rpk(path, allow_uncertified=True)
    assert np.array_equal(view.replay(seq), pack.replay(seq))


def test_a_selected_sealed_lumen_can_be_read_beside_leaking_ones(pack):
    view = reference_view(pack, [[[0.0, 2e-5, 5e-5]]], sealed=[0])
    wall = view.substrate.walls[0]
    surface = dataclasses.replace(wall.surface, axis=[0.0, 0.0, 1.0],
                                  instances={"centers": [[0.0, 0.0, 0.0], [1e-5, 0.0, 0.0], [-1e-5, 0.0, 0.0]],
                                             "radii": [2e-6] * 3})
    view.substrate = dataclasses.replace(view.substrate, walls=[dataclasses.replace(wall, surface=surface)])
    labels = np.array([wall.inside_pool, wall.inside_pool])
    starts = np.array([[0.0, 0.0, 0.0], [1e-5, 0.0, 0.0]])
    separate_walls = [dataclasses.replace(
        wall, name=f"membrane_{i}", surface=dataclasses.replace(
            surface, instances=None, center=center, radius=radius),
        permeability=Directional(0.0, 0.0) if i == 0 else wall.permeability)
        for i, (center, radius) in enumerate(zip(surface.instances["centers"], surface.instances["radii"]))]
    for walls in (view.substrate.walls, separate_walls):
        view.substrate = dataclasses.replace(view.substrate, walls=walls)
        weights_read.check_plain_permeability(view, start_rows=lambda: (labels[:1], lambda: starts[:1]))
        with pytest.raises(ValueError, match="^read_needs_permeability:"):
            weights_read.check_plain_permeability(view, start_rows=lambda: (labels, lambda: starts))
        with pytest.raises(ValueError, match="^read_needs_permeability:"):
            weights_read.check_plain_permeability(view)

    # one walker outside decides: no start position is asked for, whatever the order of the pools
    outside = np.array([wall.inside_pool, wall.inside_pool, wall.outside_pool])

    def no_starts():
        raise AssertionError("a start position was read")
    with pytest.raises(ValueError, match="^read_needs_permeability:"):
        weights_read.check_plain_permeability(view, start_rows=lambda: (outside, no_starts))


@pytest.mark.parametrize("odd_one, looked_at", [(None, [256, 744]), (3, [256]), (900, [256, 744])])
def test_a_few_starts_are_looked_at_before_all_of_them(monkeypatch, odd_one, looked_at):
    starts, seen = np.zeros((1000, 3)), []
    if odd_one is not None:
        starts[odd_one] = 1.0

    def enclosed(*args):
        seen.append(len(args[-1]))
        return not args[-1].any()
    monkeypatch.setattr(weights_read, "_all_enclosed", enclosed)
    assert weights_read._isolated_in_pool(1, [], [], np.zeros(1, bool), None, starts) == (odd_one is None)
    assert seen == looked_at


def test_a_remote_plain_refusal_reads_only_the_rung_table(ladder_file, seq):
    with _serve(ladder_file.read_bytes()) as (url, handler):
        remote = remote_of(ladder_file.read_bytes(), url)
        opened = len(handler.asked)
        for read in (remote.plan, remote.replay, remote.plan):
            with pytest.raises(ValueError, match="^read_needs_permeability:"):
                read(seq)
        assert [stop - start + 1 for start, stop in handler.asked[opened:]] == [24]
        assert remote.weights_bytes == 24


def test_all_pack_routes_refuse_a_plain_read_of_the_ladder(ladder_file, seq):
    from dmipy_replay.acquisition.scanner_sequence import Protocol
    from dmipy_replay.replay.study import Study

    pack = dr.read_rpk(ladder_file, allow_uncertified=True)
    for read in (
        lambda: pack.replay(Protocol([seq, seq])),
        lambda: pack.replay([{"pulse_shape": "square"}]),
        lambda: pack.replay_bloch(seq),
        lambda: pack.replay_bloch(seq, backend="jax"),
        lambda: pack.pose_response(seq),
        lambda: pack.pose_responses([seq]),
        lambda: pack.pose_series([seq], backend="jax"),
        lambda: pack.walker_phases(seq),
        lambda: pack.walker_signals(seq),
        lambda: pack.walker_primitives(seq),
        lambda: pack.study(Study([seq])),
    ):
        with pytest.raises(ValueError, match=r"^read_needs_permeability: .*replay_weighted"):
            read()


def test_a_plain_pair_names_the_directional_dictionary_spelling(pack, seq):
    message = r"^tissue\.walls\.membrane\.permeability: a pair is written as \{in_to_out, out_to_in\}$"
    for pair in ([WALKED, WALKED], (WALKED, WALKED)):
        with pytest.raises(ValueError, match=message):
            pack.replay(seq, tissue=leak(pair))


def test_a_weighted_target_for_another_wall_cannot_change_a_walked_table(table_file):
    spec = dr.read_rpk(table_file, allow_uncertified=True).substrate
    uniform = dataclasses.replace(spec.walls[0], name="uniform", permeability_table=None)
    spec = dataclasses.replace(spec, walls=[*spec.walls, uniform])
    with pytest.raises(ValueError, match=r"^walls\[0\] 'membrane'\.permeability: this file holds one value per cylinder"):
        tissue_from_dictionary(spec, leak(TABLE_MAX, "uniform"), other_permeability=lambda: (1e-5, 5e-5))


def test_a_pack_without_weights_serves_its_walked_permeability_only(seq):
    plain = dr.read_rpk(str(DATA / "permeable.rpk"), allow_uncertified=True)
    assert plain.weights is None and plain.permeability == WALKED
    with pytest.raises(ValueError, match=r"^walls\[0\] 'membrane'\.permeability: .*this pack holds no weights"):
        weighted(plain, seq, leak(0.6 * KAPPA_REF))
    with pytest.raises(Exception, match="weights_column_absent"):                  # the walked value passes the translation
        weighted(plain, seq, leak(KAPPA_REF))


def test_a_target_outside_the_declared_range_is_refused_by_its_key(pack, seq):
    for k in (0.6 * KAPPA_REF, 1.4 * KAPPA_REF, 0.0):
        with pytest.raises(ValueError, match=r"^walls\[0\] 'membrane'\.permeability: .*outside the permeabilities the pack's weights hold"):
            weighted(pack, seq, leak(k))


def test_a_target_just_beyond_either_end_of_the_range_is_refused():
    spec = SubstrateSpec.from_dict(json.loads((SHARED / "fig8.sub.json").read_text()))
    spec = dataclasses.replace(spec, walls=[dataclasses.replace(w, permeability=Directional(1e-5, 1e-5)) for w in spec.walls])
    both = lambda k: {"walls": {"axolemma": {"permeability": k}, "sheath": {"permeability": k}}}
    reach = lambda: (4e-6, 1.6e-5)
    assert tissue_from_dictionary(spec, both(4e-6), other_permeability=reach)[0].kappa_target == 4e-6
    assert tissue_from_dictionary(spec, both(1.6e-5), other_permeability=reach)[0].kappa_target == 1.6e-5
    for k in (3.9e-6, 1.61e-5):
        refused("walls[0] 'axolemma'.permeability", both(k), spec, other_permeability=reach)


def test_zero_on_a_wall_that_leaks_needs_a_range_that_holds_it(pack, seq, monkeypatch):
    with pytest.raises(ValueError, match=r"^walls\[0\] 'membrane'\.permeability: .*outside the permeabilities"):
        weighted(pack, seq, leak(0.0))
    monkeypatch.setattr(weights_read, "declared_permeability", lambda pack: (0.0, 2 * KAPPA_REF))
    got = weighted(pack, seq, leak(0.0))
    same(got, weighted(pack, seq, Tissue(kappa_target=0.0)))


def test_unequal_directions_are_refused_unless_they_are_the_walked_pair(pack, seq, wider_range):
    unequal = {"in_to_out": KAPPA_REF, "out_to_in": 0.5 * KAPPA_REF}
    with pytest.raises(ValueError, match=r"^walls\[0\] 'membrane'\.permeability: .*not the walked pair"):
        pack.replay(seq, tissue=leak(unequal))
    with pytest.raises(ValueError, match=r"^walls\[0\] 'membrane'\.permeability: .*one permeability both ways"):
        weighted(pack, seq, leak(unequal))
    spec = pack.substrate
    asymmetric = dataclasses.replace(spec, walls=[dataclasses.replace(spec.walls[0], permeability=Directional(2e-5, 1e-5))])
    refused("walls[0] 'membrane'.permeability", leak({"in_to_out": 2e-5, "out_to_in": 3e-5}), asymmetric)
    got, _, _ = tissue_from_dictionary(asymmetric, leak({"in_to_out": 2e-5, "out_to_in": 1e-5}))      # the walked pair, whole
    assert got.kappa_target is None


def test_the_directions_are_both_given_and_known():
    spec = SubstrateSpec.from_dict(json.loads((SHARED / "fig8.sub.json").read_text()))
    refused("tissue.walls.axolemma.permeability.out_to_in", leak({"in_to_out": 0.0}, "axolemma"), spec)
    refused("tissue.walls.axolemma.permeability.sideways", leak({"in_to_out": 0.0, "out_to_in": 0.0, "sideways": 1.0}, "axolemma"), spec)
    refused("tissue.walls.axolemma.permeability.in_to_out", leak({"in_to_out": -1.0, "out_to_in": 0.0}, "axolemma"), spec)
    refused("tissue.walls.nope", leak(1e-6, "nope"), spec)


def test_a_permeability_is_nowhere_at_the_top_level_or_in_a_pool():
    spec = SubstrateSpec.from_dict(json.loads((SHARED / "fig8.sub.json").read_text()))
    refused("tissue.permeability", {"permeability": 1e-6}, spec)
    refused("tissue.pools.intra.permeability", {"pools": {"intra": {"permeability": 1e-6}}}, spec)


def test_a_closed_wall_is_not_made_to_leak():
    spec = SubstrateSpec.from_dict(json.loads((SHARED / "fig8.sub.json").read_text()))
    reach = lambda: (0.0, 1.0)
    refused("tissue.walls.axolemma.permeability", leak(1e-6, "axolemma"), spec, other_permeability=reach)
    refused("tissue.walls.axolemma.permeability", leak({"in_to_out": 0.0, "out_to_in": 1e-6}, "axolemma"), spec)
    got, _, overrides = tissue_from_dictionary(spec, leak(0.0, "axolemma"), other_permeability=reach)     # closed asked closed
    assert got.kappa_target is None and overrides[0]["key"] == "walls[0] 'axolemma'.permeability"


# ----- walls: one number for every permeable wall -------------------------------------------------------------------------
def test_the_permeability_is_listed_beside_the_relaxivity_of_its_wall_with_the_files_pair_and_the_pair_used():
    spec = two_walls()
    doc = {"surface_relaxivity": 0.0, "walls": {"sheath": {"permeability": 2e-5}, "axolemma": {"permeability": {"in_to_out": 2e-5, "out_to_in": 2e-5}}}}
    got, _, overrides = tissue_from_dictionary(spec, doc, other_permeability=lambda: (1e-5, 4e-5))
    assert got.kappa_target == 2e-5
    pair = lambda k: {"in_to_out": k, "out_to_in": k}
    assert overrides == [
        {"key": "walls[0] 'axolemma'.surface_relaxivity", "file": {"inside": 0.0, "outside": 0.0}, "tissue": {"inside": 0.0, "outside": 0.0}, "from": "tissue"},
        {"key": "walls[0] 'axolemma'.permeability", "file": pair(2e-5), "tissue": pair(2e-5), "from": "tissue.walls.axolemma"},
        {"key": "walls[1] 'sheath'.surface_relaxivity", "file": {"inside": 0.0, "outside": 0.0}, "tissue": {"inside": 0.0, "outside": 0.0}, "from": "tissue"},
        {"key": "walls[1] 'sheath'.permeability", "file": pair(3e-5), "tissue": pair(2e-5), "from": "tissue.walls.sheath"}]


def test_each_wall_is_judged_by_its_own_permeability():
    spec = two_walls()
    reach = lambda: (1e-5, 4e-5)
    refused("walls[1] 'sheath'.permeability", {"walls": {"axolemma": {"permeability": 2e-5}, "sheath": {"permeability": 3e-5}}},
            spec, other_permeability=reach)                              # one number for every permeable wall
    refused("walls[0] 'axolemma'.permeability", leak(3e-5, "sheath"), dataclasses.replace(spec, walls=[
        dataclasses.replace(spec.walls[0], permeability=Directional(1e-5, 1e-5)), spec.walls[1]]), other_permeability=reach)
    refused("walls[0] 'axolemma'.permeability", leak(3e-5, "sheath"), spec, other_permeability=reach)   # a wall not named is held where it was walked
    both_at_walked_second = {"walls": {"axolemma": {"permeability": 3e-5}, "sheath": {"permeability": 3e-5}}}
    assert tissue_from_dictionary(spec, both_at_walked_second, other_permeability=reach)[0].kappa_target == 3e-5


def test_a_target_the_exchange_time_limit_does_not_hold_is_refused_by_its_key():
    reach = lambda: (0.0, 1e6)
    spec = two_walls((2e-5, 2e-5), wall_exchange_time_s=[0.0, 1.0])
    both = lambda k: {"walls": {"axolemma": {"permeability": k}, "sheath": {"permeability": k}}}
    assert tissue_from_dictionary(spec, both(3e-5), other_permeability=reach)[0].kappa_target == 3e-5
    tight = two_walls((2e-5, 2e-5), wall_exchange_time_s=[0.0, 0.02])
    refused("walls[0] 'axolemma'.permeability", both(1e-9), tight, other_permeability=reach)
    refused("walls[0] 'axolemma'.permeability", both(0.0), tight, other_permeability=reach)
    quick = two_walls((2e-5, 2e-5), wall_exchange_time_s=[1e-4, 10.0])
    refused("walls[0] 'axolemma'.permeability", both(1e3), quick, other_permeability=reach)
    named = two_walls((2e-5, 2e-5), wall_exchange_time_s={"axolemma": [0.0, 1000.0], "sheath": [0.0, 0.02]})
    refused("walls[1] 'sheath'.permeability", both(1e-9), named, other_permeability=reach)


def test_the_exchange_time_limit_is_met_by_the_walked_pair_itself():
    spec = two_walls((2e-5, 2e-5), wall_exchange_time_s=[0.0, 1e-9])             # the walked pair is outside; the spec may state it
    both = {"walls": {"axolemma": {"permeability": 2e-5}, "sheath": {"permeability": 2e-5}}}
    assert tissue_from_dictionary(spec, both, other_permeability=lambda: (0.0, 1.0))[0].kappa_target == 2e-5


# ----- a pack from the Hub -----------------------------------------------------------------------------------------------
def remote_of(data, url):
    return RemotePack("hf://owner/w/permeable_weights.rpk", url=url, revision="rev0", allow_uncertified=True)


def test_a_remote_read_with_the_dictionary_is_the_remote_read_with_the_tissue_to_the_bit(pack, seq):
    doc = {"surface_relaxivity": 3e-6, "nominal_field_T": 3.0}
    want_tissue = pack.nominal.replace(rho2=3e-6)
    data = PACK.read_bytes()
    with _serve(data) as (url, handler):
        asked = handler.asked
        remote = remote_of(data, url)
        got = remote.replay(seq, tissue=doc)
        assert [o["key"] for o in remote.overrides] == ["walls[0] 'membrane'.surface_relaxivity", "nominal_field_T"]
        after_dictionary = list(asked)
        asked.clear()
        want = remote_of(data, url).replay(seq, tissue=want_tissue, scanner=3.0)
        want_asked = list(asked)[2:]                                          # the second pack opens again: its header
        assert np.array_equal(got, want) and np.array_equal(got, pack.replay(seq, tissue=want_tissue, scanner=3.0))
        assert sorted(after_dictionary[2:]) == sorted(want_asked)             # the same ranges: nothing is fetched for the dictionary
        plan = remote.plan(seq, tissue=doc)
        assert plan.K == pack.plan(seq, tissue=want_tissue, scanner=3.0).K


def test_a_remote_pack_fetches_no_channel_for_the_translation(seq):
    data = PACK.read_bytes()
    with _serve(data) as (url, handler):
        asked = handler.asked
        remote = remote_of(data, url)
        opened = len(asked)
        remote.plan(seq, tissue={"T2": 0.08, "surface_relaxivity": 3e-6, "nominal_field_T": 3.0, **leak(KAPPA_REF)})
        assert [stop - start + 1 for start, stop in asked[opened:]] == [24]     # the three permeabilities it was walked at
        opened = len(asked)
        remote.plan(seq, tissue={"T2": 0.08, "surface_relaxivity": 3e-6})
        assert len(asked) == opened                                            # planning reads the header alone
        with pytest.raises(ValueError, match=r"^walls\[0\] 'membrane'\.permeability: .*not the walked pair"):
            remote.replay(seq, tissue=leak(0.6 * KAPPA_REF))
        with pytest.raises(ValueError, match=r"^tissue\.walls\.nope: "):
            remote.replay_weighted(seq, tissue=leak(KAPPA_REF, "nope"), v_budget=8.0, weights_tol=0.25)
        assert len(asked) == opened                                            # a refusal fetched nothing


def test_a_remote_weighted_read_takes_the_permeability_as_kappa_target_to_the_bit(pack, seq):
    data = PACK.read_bytes()
    with _serve(data) as (url, handler):
        asked = handler.asked
        remote = remote_of(data, url)
        got = weighted(remote, seq, {"surface_relaxivity": 3e-6, **leak(KAPPA_REF)})
        got_asked = sorted(asked[2:])
        assert [o["key"] for o in remote.overrides] == ["walls[0] 'membrane'.surface_relaxivity", "walls[0] 'membrane'.permeability"]
        asked.clear()
        want = weighted(remote_of(data, url), seq, pack.nominal.replace(rho2=3e-6, kappa_target=KAPPA_REF))
        assert sorted(asked[2:]) == got_asked                                  # the column's rung table and the planned ranges, no more
    same(got, want)
    same(got, weighted(pack, seq, pack.nominal.replace(rho2=3e-6, kappa_target=KAPPA_REF)))


def test_a_remote_weighted_read_judges_the_target_by_the_range_of_its_weights(pack, seq):
    data = PACK.read_bytes()
    with _serve(data) as (url, _):
        remote = remote_of(data, url)
        with pytest.raises(ValueError, match=r"^walls\[0\] 'membrane'\.permeability: .*outside the permeabilities the pack's weights hold"):
            weighted(remote, seq, leak(0.6 * KAPPA_REF))
        with pytest.raises(ValueError, match=r"^walls\[0\] 'membrane'\.permeability: .*not the walked pair"):
            remote.replay(seq, tissue=leak(0.6 * KAPPA_REF))


# ----- sealed objects beside leaking ones -----------------------------------------------------------------------------------
class _Column:
    """What the two functions ask of a column: 4 objects, two of them sealed, and two designs of 3 rungs."""
    n_objects, n_bands, length_m = 4, 2, 1e-6
    header = {"sealed_objects": [0, 2], "reference": {"designs": [
        {"rungs": [[0, 0.01, 0, 0.02], [0, 0.03, 0, 0.05], [0, 0.04, 0, 0.07]]},
        {"rungs": [[0, 0.02, 0, 0.02], [0, 0.03, 0, 0.05], [0, 0.06, 0, 0.06]]}]}}

    def to_column_units(self, kappa, D):
        return np.asarray(kappa, np.float64) * self.length_m / D


def test_the_declared_range_is_that_of_the_leaking_objects_alone():
    pack = SimpleNamespace(weights=_Column(), diffusivity=2e-9)
    assert weights_read.declared_permeability(pack) == pytest.approx((0.02 * 2e-3, 0.06 * 2e-3))


def test_one_number_is_the_permeability_of_the_leaking_objects_and_leaves_the_sealed_ones_closed():
    for kappa in (4e-5, 1.2e-4):                       # both ends of the declared range
        table = weights_read._weighted_target(_Column(), Tissue(kappa_target=kappa), 2e-9)
        by_hand = weights_read._weighted_target(_Column(), Tissue(kappa_target=np.array([0, kappa, 0, kappa])), 2e-9)
        assert np.array_equal(table, by_hand) and np.all(table[:, [0, 2]] == 0) and np.all(table[:, [1, 3]] > 0)


def test_a_pack_whose_every_object_is_sealed_holds_no_range():
    column = _Column()
    column.header = dict(column.header, sealed_objects=[0, 1, 2, 3])
    assert "sealed" in weights_read.declared_permeability(SimpleNamespace(weights=column, diffusivity=2e-9))


def test_one_number_is_refused_by_name_where_no_wall_leaks_and_zero_is_not():
    column = _Column()
    column.header = dict(column.header, sealed_objects=[0, 1, 2, 3])
    with pytest.raises(WeightsRefusal, match="^weights_every_wall_sealed: .*all 4 objects"):
        weights_read._weighted_target(column, Tissue(kappa_target=4e-5), 2e-9)
    assert np.all(weights_read._weighted_target(column, Tissue(kappa_target=0.0), 2e-9) == 0)


@pytest.mark.parametrize("sealed", [[], [1], [0, 2]])
def test_the_answer_says_how_many_objects_took_the_number_and_how_many_stayed_closed(pack, seq, monkeypatch, sealed):
    """Seen on the numbers handed to the result: the pack in the tests has one object, so the count of more is stood in for."""
    out = weighted(pack, seq, Tissue(kappa_target=KAPPA_REF))
    assert (out.leaking_objects, out.closed_objects) == (pack.weights.n_objects, 0)
    column = _Column()
    column.header = dict(column.header, sealed_objects=sealed)
    table = weights_read._weighted_target(column, Tissue(kappa_target=4e-5), 2e-9)
    assert weights_read._leaking(table, column) == 4 - len(sealed)


# ----- a view at another length scale ---------------------------------------------------------------------------------
# A view at length scale s has the walls' permeability s times the walk's (m/s: lengths times s, the clock the same), and the
# file's wall states it so; the weights' rungs are in the walk's own units, so the permeability the view was walked at is
# the rung's, times D_view / length_m (D_view = s^2 D), over s: s times the walked one.
@pytest.mark.parametrize("s", [0.5, 2.0])
def test_a_pack_walked_at_its_files_permeability_is_read_plainly_at_another_length_scale(pack, seq, s):
    view = pack.at_length_scale(s)
    assert float(view.substrate.walls[0].permeability.in_to_out) == pytest.approx(s * WALKED, rel=1e-12)
    assert weights_read.walked_permeabilities(view) is None
    served = view.replay(seq)
    with pytest.MonkeyPatch.context() as patch:                    # the same bits as the read that asks nothing of the walls
        patch.setattr(weights_read, "check_plain_permeability", lambda *a, **k: None)
        assert np.array_equal(served, view.replay(seq))


@pytest.mark.parametrize("s", [0.5, 2.0])
def test_a_view_at_another_length_scale_names_the_permeability_it_has_times_s(ladder_file, seq, s):
    """The ladder 2e-5 to 8e-5 m/s is, at length scale s, 2e-5 s to 8e-5 s m/s; each read of it is refused, by that range."""
    view = dr.read_rpk(ladder_file, allow_uncertified=True).at_length_scale(s)
    low, high = weights_read.walked_permeabilities(view)
    assert (low, high) == pytest.approx((RUNGS[0] * s, RUNGS[2] * s), rel=1e-9)
    message = rf"^read_needs_permeability: this pack was walked at many permeabilities, from {low:.4g} to {high:.4g} m/s"
    for read in (view.replay, view.plan):
        with pytest.raises(ValueError, match=message):
            read(seq)


def test_a_view_of_a_pack_walked_off_its_file_value_is_refused_at_s_times_that_value(pack, seq):
    """Walked at 5.1e-5 m/s where the file states 5e-5: at s = 2 it was walked at 1.02e-4 m/s and the file states 1e-4."""
    view = reference_view(pack, [[[5.1e-5] * 3]])
    view.meta = {**pack.meta, "provenance": {"length_scaled": {"s": 2.0}}}
    view.substrate = pack.at_length_scale(2.0).substrate
    view.diffusivity = 4 * pack.diffusivity                         # D s^2, as the view's own
    assert weights_read.walked_permeabilities(view) == pytest.approx((2 * 5.1e-5,) * 2, rel=1e-12)
    with pytest.raises(ValueError, match=r"^read_needs_permeability: this pack was walked at 0\.000102 m/s, which differs"):
        weights_read.check_plain_permeability(view)


def test_displacement_moments_asks_the_permeability_check_itself(ladder_file):
    """Its refusal of such a pack did not come from the permeability but from its pool labels changing in time."""
    p = dr.read_rpk(ladder_file, allow_uncertified=True)
    for compartment in (None, 1):
        with pytest.raises(ValueError, match="^read_needs_permeability: this pack was walked at many permeabilities"):
            p.displacement_moments(0.001, 0.01, compartment=compartment)
