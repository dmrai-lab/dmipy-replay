"""One tissue for the walk and for a solver: ``tissue=`` taken as the solver's dictionary (``dmipy_analytic.substrate``).

The dictionary is translated ONCE, by :func:`~dmipy_replay.spec.tissue.takes_tissue_dictionary` on every pack read, into the
settings a read already has (``Tissue`` and ``scanner=``). Here: each setting read through the dictionary equals, to the bit, the
read through the present argument; every refusal is by the solver's key; and ONE committed substrate file and ONE committed
tissue (``tests/data/tissue_dictionary``) have their list of overrides written down as a constant -- the solver's package
carries the same file, tissue and constant.
"""
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.acquisition.rf import RFEvent
from dmipy_replay.spec.substrate import SubstrateSpec
from dmipy_replay.spec.tissue import tissue_from_dictionary

DATA = Path(__file__).parent / "data"
SHARED = DATA / "tissue_dictionary"
SHA256 = {"fig8.sub.json": "d2ff9310a921c000d2a5774c5c2da12325cdd2f994fe8f62fa384749314a0b2a"}
LUMEN_SHA256 = "e6a1b0874fb154ed34f78b1cadc4cfd28dd41ff384c770b7910cecedcbd63e59"

# What the shared tissue overrides on the shared file, in the solver's form and order (``Substrate.overrides``); the solver's
# package carries this same constant, file and tissue.
SHARED_OVERRIDES = [
    {"key": "pools[1] 'intra'.T2", "file": None, "tissue": 0.08, "from": "tissue.pools.intra"},
    {"key": "pools[2] 'myelin'.susceptibility.chi_iso", "file": None, "tissue": -1e-07, "from": "tissue"},
    {"key": "pools[2] 'myelin'.susceptibility.chi_aniso", "file": None, "tissue": -1e-07, "from": "tissue"},
    {"key": "walls[0] 'axolemma'.surface_relaxivity", "file": {"inside": 0.0, "outside": 0.0},
     "tissue": {"inside": 4.886e-06, "outside": 4.886e-06}, "from": "tissue"},
    {"key": "walls[1] 'sheath'.surface_relaxivity", "file": {"inside": 0.0, "outside": 0.0},
     "tissue": {"inside": 4.886e-06, "outside": 4.886e-06}, "from": "tissue"},
    {"key": "nominal_field_T", "file": None, "tissue": 3.0, "from": "tissue"},
]
R = 4.886e-6
CHI = {"chi_iso": -1e-7, "chi_aniso": -1e-7}


def shared():
    for name, digest in SHA256.items():
        assert hashlib.sha256((SHARED / name).read_bytes()).hexdigest() == digest, name
    return (SubstrateSpec.from_dict(json.loads((SHARED / "fig8.sub.json").read_text())),
            json.loads((SHARED / "tissue.json").read_text()))


@pytest.fixture(scope="module")
def lumen():
    """``isolated_lumen.rpk``: pools extra / intra / myelin (the source), walls axolemma / sheath; a field, T1 / T2 and contact."""
    path = DATA / "isolated_lumen.rpk"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == LUMEN_SHA256
    return dr.read_rpk(path, allow_uncertified=True)


@pytest.fixture(scope="module")
def seq():
    d = np.array([[1.0, 0.0, 0.0]])
    return dr.gre(0.00045, gradient_directions=d, gradient_strengths=[0.25], delta=5e-5, Delta=1.2e-4, n_t=400, slew_rate=1e5)


def two_pulses(pack):
    G = np.zeros((1, 8, 3))                                    # the walk is 8 blocks
    rf = [RFEvent(0.0, 90.0, "Mz→Mxy", axis_deg=90.0), RFEvent(4 * pack.dt, 90.0, "Mz→Mxy", axis_deg=90.0)]
    return dr.ScannerSequence(G, pack.dt, rf=rf, readout=(7,))


def refused(key, doc, spec, **kw):
    with pytest.raises(ValueError) as e:
        tissue_from_dictionary(spec, doc, **kw)
    assert str(e.value).startswith(key + ": "), str(e.value)


def same(a, b):
    """Bit equality of what a read returns (an array, or a tuple of them)."""
    assert type(a) is type(b)
    for x, y in zip(a if isinstance(a, tuple) else (a,), b if isinstance(b, tuple) else (b,)):
        assert np.array_equal(np.asarray(x), np.asarray(y))


# ----- the shared file and tissue ------------------------------------------------------------------------------------
def test_the_shared_tissue_overrides_the_shared_file_as_the_constant_says():
    spec, tissue = shared()
    got, scanner, overrides = tissue_from_dictionary(spec, tissue)
    assert overrides == SHARED_OVERRIDES
    assert [list(o) for o in overrides] == [["key", "file", "tissue", "from"]] * len(SHARED_OVERRIDES)
    assert (got.T2, got.rho2, got.chi_iso, got.chi_aniso, scanner) == ({"intra": 0.08}, R, -1e-7, -1e-7, 3.0)


# ----- each setting: the dictionary equals the present argument, to the bit -------------------------------------------------
ALL = {"extra": 0.08, "intra": 0.08, "myelin": 0.08}
SETTINGS = {
    "rho2": ({"surface_relaxivity": R}, None, dict(rho2=R), None),
    "rho2 per wall": ({"walls": {"axolemma": {"surface_relaxivity": R}, "sheath": {"surface_relaxivity": R}}}, None, dict(rho2=R), None),
    "rho2 both sides": ({"surface_relaxivity": {"inside": R, "outside": R}}, None, dict(rho2=R), None),
    "T2": ({"T2": 0.08}, None, dict(T2=ALL), None),
    "T1": ({"T1": 1.2}, None, dict(T1={"extra": 1.2, "intra": 1.2, "myelin": 1.2}), None),
    "T2 of one pool": ({"T2": 0.08, "pools": {"intra": {"T2": 0.05}}}, None, dict(T2={**ALL, "intra": 0.05}), None),
    "chi and field": ({"susceptibility": CHI, "nominal_field_T": 3.0}, None, CHI, 3.0),
    "chi of the pool": ({"pools": {"myelin": {"susceptibility": CHI}}, "nominal_field_T": 3.0}, None, CHI, 3.0),
    "field alone": ({"nominal_field_T": 3.0}, None, {}, 3.0),
    "field given both ways, equal": ({"nominal_field_T": 3.0, "susceptibility": CHI}, 3.0, CHI, 3.0),
    "D equal to the pool's": ({"pools": {"extra": {"D": 2e-9}, "intra": {"D": 2e-9}}}, None, {}, None),
}


@pytest.mark.parametrize("what", SETTINGS)
def test_each_setting_through_the_dictionary_is_the_read_through_the_present_argument(lumen, seq, what):
    doc, scanner, present, field = SETTINGS[what]
    tissue = lumen.nominal.replace(**present)
    read = lumen.replay_bloch if what == "T1" else lumen.replay             # T1 is read by the vector-Bloch route
    sequence = two_pulses(lumen) if what == "T1" else seq                   # on two pulses: the first one's recovery is read
    got = read(sequence, tissue=doc, scanner=scanner, complex_signal=True)
    want = read(sequence, tissue=tissue, scanner=field, complex_signal=True)
    same(got, want)
    if what not in ("D equal to the pool's", "field alone"):                  # the setting moves the read (a field needs a chi)
        assert not np.array_equal(got, read(sequence, tissue=lumen.nominal, complex_signal=True))


def test_the_direction_of_the_field_stays_the_scanners(lumen, seq):
    scanner = dataclasses.replace(dr.ScannerLimits.of("connectom"), field_T=3.0, b0_axis=(1.0, 0.0, 0.0))
    got = lumen.replay(seq, tissue={"susceptibility": CHI, "nominal_field_T": 3.0}, scanner=scanner, complex_signal=True)
    same(got, lumen.replay(seq, tissue=lumen.nominal.replace(**CHI), scanner=scanner, complex_signal=True))
    along_z = lumen.replay(seq, tissue=lumen.nominal.replace(**CHI), scanner=3.0, complex_signal=True)
    assert not np.array_equal(got, along_z)


@pytest.mark.parametrize("poses", [False, True])
def test_every_read_of_a_pack_takes_the_dictionary(lumen, seq, poses):
    if poses:
        pytest.importorskip("scipy.special")                     # the rotations of the 'pose' extra
    doc = {"surface_relaxivity": R, "susceptibility": CHI, "nominal_field_T": 3.0, "T2": 0.08}
    tissue = lumen.nominal.replace(rho2=R, T2=ALL, **CHI)
    reads = {
        "replay": lambda t, s: lumen.replay(seq, tissue=t, scanner=s, complex_signal=True),
        "walker_signals": lambda t, s: lumen.walker_signals(seq, tissue=t, scanner=s),
        "walker_phases": lambda t, s: lumen.walker_phases(seq, tissue=t, scanner=s),
        "field_term_active": lambda t, s: lumen.field_term_active(seq, tissue=t, scanner=s),
        "plan": lambda t, s: np.asarray(lumen.plan(seq, tissue=t, scanner=s).K),
        "replay_bloch": lambda t, s: lumen.replay_bloch(seq, tissue=t, scanner=s, complex_signal=True),
        "pose_responses": lambda t, s: tuple(r.coeffs for r in lumen.pose_responses([seq], tissue=t, scanner=s)),
        "pose_series": lambda t, s: tuple(np.asarray(r.coeffs) for r in lumen.pose_series([seq], tissue=t, scanner=s).responses()),
    }
    for name, read in reads.items():
        if name.startswith("pose") is not poses:
            continue
        same(read(doc, None), read(tissue, 3.0))
        assert [o["key"] for o in lumen.overrides][-1] == "nominal_field_T", name
        lumen.overrides = []


def test_the_overrides_are_on_the_pack_after_the_read(lumen, seq):
    lumen.replay(seq, tissue={"T2": 0.08, "pools": {"intra": {"T2": 0.05}}})
    assert lumen.overrides == [{"key": "pools[0] 'extra'.T2", "file": None, "tissue": 0.08, "from": "tissue"},
                               {"key": "pools[1] 'intra'.T2", "file": None, "tissue": 0.05, "from": "tissue.pools.intra"},
                               {"key": "pools[2] 'myelin'.T2", "file": None, "tissue": 0.08, "from": "tissue"}]


def test_the_walks_own_diffusivity_passes_where_the_spec_leaves_it_open():
    pack = dr.read_rpk(DATA / "sphere.rpk", allow_uncertified=True)
    got, _, overrides = tissue_from_dictionary(pack.substrate, {"D": pack.diffusivity}, walk_D=pack.diffusivity)
    assert got.D is None and [o["key"] for o in overrides] == ["pools[0] 'extra'.D", "pools[1] 'intra'.D"]
    refused("tissue.D", {"D": 3e-9}, pack.substrate, walk_D=pack.diffusivity)


# ----- every refusal, by the solver's key ----------------------------------------------------------------------------
def test_what_the_walk_fixed_is_refused_by_name_when_it_differs():
    spec, _ = shared()
    refused("tissue.pools.extra.D", {"pools": {"extra": {"D": 4e-9}}}, spec)
    tissue_from_dictionary(spec, {"D": 3e-9}, walk_D=3e-9)          # the file's own pool D is 3.000000026e-9
    refused("tissue.D", {"D": 3e-9 * (1 + 2e-6)}, spec, walk_D=3e-9)
    refused("tissue.pools.intra.D", {"pools": {"intra": {"D": 1e-9}}}, spec, walk_D=1e-9)
    tissue_from_dictionary(spec, {"pools": {"extra": {"D": spec.pool("extra").D}}})


def test_a_name_the_pack_does_not_have_and_an_unknown_key_are_refused_by_the_solvers_key():
    spec, _ = shared()
    refused("tissue.pools.glia", {"pools": {"glia": {"T2": 0.1}}}, spec)
    refused("tissue.walls.membrane", {"walls": {"membrane": {"surface_relaxivity": R}}}, spec)
    refused("tissue.T3", {"T3": 1.0}, spec)
    refused("tissue.pools.intra.T3", {"pools": {"intra": {"T3": 1.0}}}, spec)
    refused("tissue.walls.axolemma.permeability", {"walls": {"axolemma": {"permeability": 1e-6}}}, spec)
    refused("tissue.susceptibility.chi_x", {"susceptibility": {"chi_x": 1.0}}, spec)
    refused("tissue.pools.intra.susceptibility", {"pools": {"intra": {"susceptibility": CHI}}}, spec)
    refused("tissue.T2", {"T2": -1.0}, spec)
    refused("tissue.surface_relaxivity.outside", {"surface_relaxivity": {"inside": R}}, spec)
    refused("tissue.nominal_field_T", {"nominal_field_T": 0.0}, spec)
    refused("tissue.pools", {"pools": [1]}, spec)


def test_a_value_beyond_the_limits_is_refused_by_the_solvers_key():
    spec, _ = shared()                                                         # limits.max_field_T = 3.0
    refused("tissue.nominal_field_T", {"nominal_field_T": 3.5}, spec)
    capped = dataclasses.replace(spec, limits=dataclasses.replace(spec.limits, max_surface_relaxivity_m_per_s=1e-5))
    refused("walls[0] 'axolemma'.surface_relaxivity", {"surface_relaxivity": 2e-5}, capped)
    tissue_from_dictionary(capped, {"surface_relaxivity": 1e-5})


def test_a_susceptibility_needs_a_field_source():
    spec, _ = shared()
    no_source = dataclasses.replace(spec, pools=[dataclasses.replace(p, susceptibility=None) for p in spec.pools])
    refused("tissue.susceptibility", {"susceptibility": CHI}, no_source)


def test_unequal_faces_are_refused_for_the_one_contact_channel():
    spec, _ = shared()
    refused("walls[0] 'axolemma'.surface_relaxivity.outside", {"surface_relaxivity": {"inside": R, "outside": 2 * R}}, spec)
    refused("walls[1] 'sheath'.surface_relaxivity.inside", {"walls": {"axolemma": {"surface_relaxivity": R}}}, spec)


def test_a_setting_given_both_ways_is_refused_unless_equal(lumen, seq):
    spec, _ = shared()
    refused("tissue.nominal_field_T", {"nominal_field_T": 3.0}, spec, scanner=1.5)
    tissue_from_dictionary(spec, {"nominal_field_T": 3.0}, scanner=3.0)
    with pytest.raises(ValueError, match="tissue.nominal_field_T: 3.0 T, and scanner= gives 7.0 T"):
        lumen.replay(seq, tissue={"nominal_field_T": 3.0}, scanner=7.0)


def test_a_pack_without_a_spec_refuses_a_dictionary(lumen, seq):
    bare = dr.read_rpk(DATA / "isolated_lumen.rpk", allow_uncertified=True)
    bare.meta = {k: v for k, v in bare.meta.items() if k != "substrate"}
    with pytest.raises(ValueError, match="^tissue: a dictionary is read against the pack's substrate"):
        bare.replay(seq, tissue={"T2": 0.1})


def test_one_diffusivity_for_all_the_water_passes_by_a_pool_the_walk_held_still():
    doc = json.loads((SHARED / "fig8.sub.json").read_text())
    next(p for p in doc["pools"] if p["name"] == "myelin")["D"] = 0.0
    spec = SubstrateSpec.from_dict(doc)
    _, _, overrides = tissue_from_dictionary(spec, {"D": 3e-9}, walk_D=3e-9)
    assert [o["key"] for o in overrides] == ["pools[0] 'extra'.D", "pools[1] 'intra'.D"]
    refused("tissue.pools.myelin.D", {"pools": {"myelin": {"D": 3e-9}}}, spec, walk_D=3e-9)
