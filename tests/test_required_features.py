"""A header's ``requires``: an object or phantom listing a feature this reader does not implement is refused by
name (``feature_not_supported``) on every route that opens its header, before any data is read; ``requires`` absent or
``[]`` reads exactly as before; a ``requires`` that is not a list of strings is refused by name (``requires_invalid``).

The routes, by the header they open: a ``.rpk`` file (local ``read_rpk`` / ``ReplayPack.load``, the Hub by range
``ReplayPack.open`` / ``RemotePack``, the Hub whole ``ReplayPack.load`` and the Hub windowed ``ReplayPack.load(windows=)``);
a columnar layout's ``manifest.json`` (``open_columnar`` / ``ReplayPack.open``, with and without ``allow_uncertified``,
and its weight column ``open_weights``); a time-segment layout's ``manifest.json`` (local and Hub); a weight column's own
header (``check_header``); and a ``.rph`` phantom's header and an embedded pack's ``pack_meta`` (``read_rph`` /
``Phantom.read`` / ``ReplayPhantom.pack``)."""
import json
import os
import shutil
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.phantom import Phantom
from dmipy_replay.replay import columnar, container, features, read_rpk
from dmipy_replay.replay.container import read_safetensors, write_safetensors
from dmipy_replay.replay.features import SUPPORTED_FEATURES, FeatureRefusal, refuse_unsupported_features
from dmipy_replay.replay.phantom import ReplayPhantom, read_rph
from dmipy_replay.replay.remote import RemotePack
from dmipy_replay.replay.time_segments import TimeSegmentLayout
from dmipy_replay.replay.weights import column as wc, columnar as wcol

from test_remote import _pgse
from test_rpk_fidelity import URI, _Hub, _certify, _load_prefix, _with_header, _write_phantom

DATA = Path(__file__).parent / "data"
FEATURE = "sealed_pore_reuse/1"
REFUSED = r"^feature_not_supported: "
MISSING_WATER = r"^tissue_water_missing: "
INVALID = r"^requires_invalid: "
ABSENT = object()
MALFORMED = [FEATURE, [FEATURE, 1], None, {"sealed_pore_reuse": 1}, [[FEATURE]]]


def test_runtime_version_matches_installed_distribution():
    try:
        expected = version("dmipy-replay")
    except PackageNotFoundError:
        expected = "unknown"
    assert dr.__version__ == expected


def _set_requires(value):
    def change(meta):
        meta.pop("requires", None)
        if value is not ABSENT:
            meta["requires"] = value
        if value == [FEATURE]:
            meta["start_pools"] = _water_records()
    return change


def _water_records():
    return {"pools": [{"role": "exchanging", "area": "5/8"}, {"role": "sealed_pore_reused", "area": "3/8"},
                      {"role": "sheath_water_reused", "area": "1/4"}]}


def _assert_refused(exc, where, *features_):
    msg = str(exc.value)
    assert exc.value.name == "tissue_water_missing" and isinstance(exc.value, ValueError)
    assert f": {where}: " in msg and f"dmipy-replay {dr.__version__} " in msg
    assert all(f in msg for f in features_)
    assert "37.500000% of tissue water excluding myelin water" in msg


def test_the_reader_implements_the_reuse_features_on_their_route_only():
    host = dict.fromkeys(("host_dither/1", "linked_channels/1"), (features.PACK_ROUTE, features.COLUMNAR_ROUTE))
    expected = {FEATURE: (features.REUSE_ROUTE,), "myelin_water_reuse/1": (features.REUSE_ROUTE,), **host,
                features.WEIGHTED_FIELD_ESCAPES: (features.PACK_ROUTE, features.COLUMNAR_ROUTE,
                                                  features.COLUMNAR_REFERENCE_ROUTE),
                "position_integrals/2": (features.PACK_ROUTE,)}
    assert isinstance(SUPPORTED_FEATURES, frozenset) and SUPPORTED_FEATURES == expected.keys()
    assert features.ROUTE_FEATURES == expected
    for header in ({}, {"requires": []}, {"other": 1}):
        before = json.dumps(header)
        refuse_unsupported_features(header, "x")
        assert json.dumps(header) == before
    with pytest.raises(FeatureRefusal, match=REFUSED) as exc:
        refuse_unsupported_features({"requires": ["a/1", "b/2", "a/1", FEATURE]}, "x")
    assert exc.value.features == ("a/1", "b/2")               # each named once, in the order stated
    assert "requires a/1, b/2, which" in str(exc.value)
    with pytest.raises(FeatureRefusal, match=MISSING_WATER) as exc:  # a route feature on another route: named, with its route
        refuse_unsupported_features({"requires": [FEATURE, "myelin_water_reuse/1", FEATURE]}, "x")
    assert exc.value.features == (FEATURE, "myelin_water_reuse/1")
    assert "on other routes (sealed_pore_reuse/1 by the reuse read" in str(exc.value)
    header = {"requires": [FEATURE, "myelin_water_reuse/1"]}
    refuse_unsupported_features(header, "x", route=features.REUSE_ROUTE)          # its own route reads it
    with pytest.raises(FeatureRefusal, match=REFUSED) as exc:  # an unknown feature is refused on that route too
        refuse_unsupported_features({"requires": [FEATURE, "b/2"]}, "x", route=features.REUSE_ROUTE)
    assert exc.value.features == ("b/2",)


@pytest.mark.parametrize("value", MALFORMED, ids=repr)
def test_a_requires_that_is_not_a_list_of_strings_is_refused_by_name(value):
    with pytest.raises(FeatureRefusal, match=INVALID) as exc:
        refuse_unsupported_features({"requires": value}, "x")
    assert exc.value.name == "requires_invalid"


def test_required_myelin_water_alone_reports_its_share():
    meta = {"requires": ["myelin_water_reuse/1"], "start_pools": _water_records()}
    with pytest.raises(FeatureRefusal, match=r"^tissue_water_missing: .*myelin water is missing \(20.000000%"):
        refuse_unsupported_features(meta, "host")


def test_a_missing_water_area_is_reported_without_a_share():
    meta = {"requires": [FEATURE], "start_pools": _water_records()}
    del meta["start_pools"]["pools"][0]["area"]
    with pytest.raises(FeatureRefusal, match=r"^tissue_water_missing: .*sealed-lumen water.*share is unavailable") as exc:
        refuse_unsupported_features(meta, "host")
    assert "%" not in exc.value.detail


@pytest.mark.parametrize("required", [[FEATURE], [FEATURE, "myelin_water_reuse/1"]], ids=["lumens", "lumens and myelin"])
def test_no_share_is_stated_when_the_header_lists_only_the_missing_water(required):
    """The sum of the missing waters is not the tissue's water: a share of it would say 100 %."""
    meta = {"requires": required, "start_pools": _water_records()}
    pools = meta["start_pools"]["pools"]
    pools[:] = [p for p in pools if p["role"] in ("sealed_pore_reused", "sheath_water_reused")]
    assert len(pools) >= 2
    with pytest.raises(FeatureRefusal, match=r"^tissue_water_missing: .*share is unavailable") as exc:
        refuse_unsupported_features(meta, "host")
    assert "%" not in exc.value.detail


# ---------------------------------------------------------------------------------------------------------------- .rpk
@pytest.fixture
def certified(tmp_path):
    return _with_header(DATA / "windows.rpk", tmp_path / "certified.rpk", _certify)


def _rpk(certified, tmp_path, value, name):
    return _with_header(certified, tmp_path / f"{name}.rpk", _set_requires(value))


ROUTES = {
    "read-rpk": (lambda src, **kw: read_rpk(src, **kw), "local"),
    "load-local": (lambda src, **kw: dr.ReplayPack.load(src, **kw), "local"),
    "open-range": (lambda src, **kw: dr.ReplayPack.open(src, **kw), "range"),
    "remote-range": (lambda src, **kw: RemotePack(src, **kw), "range"),
    "load-whole": (lambda src, **kw: dr.ReplayPack.load(src, **kw), "whole"),
    "load-prefix": (_load_prefix, "prefix"),
}


@pytest.mark.parametrize("route", sorted(ROUTES))
@pytest.mark.parametrize("allow_uncertified", [False, True])
def test_an_rpk_listing_an_unimplemented_feature_is_refused_on_every_route(certified, tmp_path, monkeypatch, route,
                                                                          allow_uncertified):
    opener, kind = ROUTES[route]
    path = _rpk(certified, tmp_path, [FEATURE], "requires")
    hub = _Hub(path, tmp_path, monkeypatch)
    source = path if kind == "local" else URI

    def no_tensor(*args, **kwargs):
        pytest.fail("a tensor was read before the header was refused")

    monkeypatch.setattr(container, "tensor_of", no_tensor)
    with pytest.raises(FeatureRefusal, match=MISSING_WATER) as exc:
        opener(source, allow_uncertified=allow_uncertified)
    _assert_refused(exc, source, FEATURE)
    if kind in ("range", "prefix"):
        assert hub.ranges == hub.header_ranges                   # the header's two ranges, no tensor's


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_an_rpk_with_an_empty_or_absent_requires_reads_as_before(certified, tmp_path, monkeypatch, route):
    opener, kind = ROUTES[route]
    seq = _pgse()
    got = {}
    for value, name in ((ABSENT, "absent"), ([], "empty")):
        path = _rpk(certified, tmp_path, value, name)
        _Hub(path, tmp_path / name, monkeypatch)                 # its own cache: the two files differ
        pack = opener(path if kind == "local" else URI)
        meta = dict(pack.meta)
        assert meta.pop("requires", ABSENT) == value
        arrays = {k: np.asarray(v) for k, v in pack.arrays.items()} if kind != "range" else {}
        got[name] = (meta, arrays, np.asarray(pack.replay(seq)))
    (meta_a, arr_a, s_a), (meta_e, arr_e, s_e) = got["absent"], got["empty"]
    assert meta_a == meta_e and sorted(arr_a) == sorted(arr_e)
    for k in arr_a:
        assert arr_a[k].dtype == arr_e[k].dtype and np.array_equal(arr_a[k], arr_e[k]), k
    assert s_a.dtype == s_e.dtype and np.array_equal(s_a.view(np.uint8), s_e.view(np.uint8))


@pytest.mark.parametrize("value", MALFORMED, ids=repr)
def test_an_rpk_with_a_malformed_requires_is_refused_by_name(certified, tmp_path, value):
    path = _rpk(certified, tmp_path, value, "malformed")
    with pytest.raises(FeatureRefusal, match=INVALID) as exc:
        read_rpk(path, allow_uncertified=True)
    assert f": {path}: " in str(exc.value)


@pytest.mark.parametrize("route", ["g menu", "weighted read", "weighted voxel read"])
def test_in_memory_menu_and_weighted_reads_refuse_missing_tissue_water(certified, route):
    pack = read_rpk(certified)
    _set_requires([FEATURE])(pack.meta)
    voxel = np.zeros(pack.n_walkers, int)
    seq = dr.gre(1e-3)
    with pytest.raises(FeatureRefusal, match=MISSING_WATER) as exc:
        if route == "g menu":
            pack.replay_g_menu_voxels(seq, voxel, n_voxels=1, request=[], tissue=dr.Tissue(chi_iso=1e-6), scanner=7.0)
        else:
            kw = dict(tissue=dr.Tissue(kappa_target=1e-5), v_budget=1.0, weights_tol=0.1)
            if route == "weighted read":
                pack.replay_weighted(seq, **kw)
            else:
                pack.replay_weighted_voxels(seq, voxel, n_voxels=1, **kw)
    _assert_refused(exc, "g menu" if route == "g menu" else "weighted read", FEATURE)


# ------------------------------------------------------------------------------------------------------- columnar layout
def _layout(src, tmp_path, value, name):
    """A copy of the fixture layout ``src`` (its sibling directories with it) whose manifest's meta states ``value``."""
    root = shutil.copytree(src.parent, tmp_path / name)
    manifest = root / src.name / "manifest.json"
    doc = json.loads(manifest.read_bytes())
    _set_requires(value)(doc["meta"])
    manifest.write_text(json.dumps(doc))
    return root / src.name


def _record_files(monkeypatch):
    opened = []
    text = columnar.ColumnSource.text

    def recorded(self, rel):
        opened.append(rel)
        return text(self, rel)

    def no_read(self, rel, *args):
        pytest.fail(f"a column was read before the header was refused: {rel}")

    monkeypatch.setattr(columnar.ColumnSource, "text", recorded)
    monkeypatch.setattr(columnar.ColumnSource, "read", no_read)
    monkeypatch.setattr(columnar.ColumnSource, "read_many", no_read)
    return opened


SHARD_SET = DATA / "shard_set" / "layout"
WEIGHTS = DATA / "weights_columnar" / "layout"


@pytest.mark.parametrize("opener", [columnar.open_columnar, dr.ReplayPack.open], ids=["open_columnar", "ReplayPack.open"])
@pytest.mark.parametrize("allow_uncertified", [False, True])
@pytest.mark.parametrize("fixture", [SHARD_SET, WEIGHTS], ids=["shard_set", "weights_columnar"])
def test_a_columnar_layout_listing_an_unimplemented_feature_is_refused(tmp_path, monkeypatch, opener, allow_uncertified,
                                                                      fixture):
    path = _layout(fixture, tmp_path, [FEATURE], "requires")
    opened = _record_files(monkeypatch)
    with pytest.raises(FeatureRefusal, match=MISSING_WATER) as exc:
        opener(str(path), allow_uncertified=allow_uncertified)          # the opt-in admits a floorless header, not this
    _assert_refused(exc, str(path), FEATURE)
    assert opened == ["manifest.json"]


@pytest.mark.parametrize("fixture", [SHARD_SET, WEIGHTS], ids=["shard_set", "weights_columnar"])
def test_a_columnar_layout_with_an_empty_or_absent_requires_reads_as_before(tmp_path, fixture):
    got = {}
    for value, name in ((ABSENT, "absent"), ([], "empty")):
        lay = columnar.open_columnar(str(_layout(fixture, tmp_path, value, name)), allow_uncertified=True)
        meta = dict(lay.meta)
        assert meta.pop("requires", ABSENT) == value
        ijk = tuple(lay.index["rows"][0]["ijk"])
        view = lay.view(voxels=[ijk])
        got[name] = (meta, lay.index, lay.columns, lay.certified, lay.floor,
                     {k: np.asarray(v) for k, v in view.arrays.items()})
    a, e = got["absent"], got["empty"]
    assert a[:5] == e[:5] and sorted(a[5]) == sorted(e[5])
    for k in a[5]:
        assert a[5][k].dtype == e[5][k].dtype and np.array_equal(a[5][k], e[5][k]), k


def test_a_weight_column_of_a_layout_listing_an_unimplemented_feature_is_refused(tmp_path, monkeypatch):
    path = _layout(WEIGHTS, tmp_path, [FEATURE], "requires")
    opened = _record_files(monkeypatch)
    with pytest.raises(FeatureRefusal, match=MISSING_WATER) as exc:
        wcol.open_weights(path)
    _assert_refused(exc, str(path), FEATURE)
    assert opened == ["manifest.json"]                                  # weights.json not read


def test_a_weight_column_of_a_layout_with_an_empty_or_absent_requires_reads_as_before(tmp_path):
    got = []
    for value, name in ((ABSENT, "absent"), ([], "empty")):
        w = wcol.open_weights(_layout(WEIGHTS, tmp_path, value, name))
        got.append((w.doc, w.stored, w.voxel_start.tolist()))
    assert got[0] == got[1]


# --------------------------------------------------------------------------------------------------- time-segment layout
def _segments(tmp_path, value, name):
    root = shutil.copytree(DATA / "time_segments", tmp_path / name)
    doc = json.loads((root / "manifest.json").read_bytes())
    _set_requires(value)(doc)
    (root / "manifest.json").write_text(json.dumps(doc))
    return root


def test_a_time_segment_layout_listing_an_unimplemented_feature_is_refused(tmp_path, monkeypatch):
    root = _segments(tmp_path, [FEATURE], "requires")
    with pytest.raises(FeatureRefusal, match=MISSING_WATER) as exc:
        TimeSegmentLayout(str(root))
    _assert_refused(exc, str(root), FEATURE)

    from dmipy_replay.replay import hub
    monkeypatch.setenv("DMIPY_REPLAY_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(hub, "revision_of", lambda repo, revision="main": "c0ffee")
    asked = []

    def download(url, dest, *, where=None):
        rel = url.split("/resolve/c0ffee/", 1)[1].split("/", 1)[1]
        asked.append(rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy(root / rel, dest)

    monkeypatch.setattr(hub, "_download", download)
    monkeypatch.setattr(hub, "_digests", lambda repo, sha: {})        # no digests: kept by revision, as before
    uri = "hf://owner/name/time_segments"
    with pytest.raises(FeatureRefusal, match=MISSING_WATER) as exc:
        TimeSegmentLayout.open(uri)
    _assert_refused(exc, uri, FEATURE)
    assert asked == ["manifest.json"]                                    # no column fetched


def test_a_time_segment_layout_with_an_empty_or_absent_requires_reads_as_before(tmp_path):
    from test_time_segments import ACQ
    seq = ACQ["box"][1]
    got = []
    for value, name in ((ABSENT, "absent"), ([], "empty")):
        lay = TimeSegmentLayout(str(_segments(tmp_path, value, name)))
        S, floor = lay.image(seq)
        got.append((np.asarray(S), np.asarray(floor)))
    for x, y in zip(got[0], got[1]):
        assert x.dtype == y.dtype and np.array_equal(x.view(np.uint8), y.view(np.uint8))


# ------------------------------------------------------------------------------------------------- the weight column's header
@pytest.fixture(scope="module")
def encoded():
    return wc.load(DATA / "weights" / "synthetic_column.npz")


def test_a_weight_column_header_listing_an_unimplemented_feature_is_refused(encoded):
    with pytest.raises(wc.CodecRefusal, match=MISSING_WATER) as exc:
        wc.check_header(dict(encoded.header, requires=[FEATURE]))
    assert exc.value.name == "tissue_water_missing" and FEATURE in str(exc.value) and dr.__version__ in str(exc.value)
    assert "share is unavailable" in str(exc.value)
    for value in MALFORMED:
        with pytest.raises(wc.CodecRefusal, match=INVALID):
            wc.check_header(dict(encoded.header, requires=value))
    assert "feature_not_supported" in wc.REFUSALS and "requires_invalid" in wc.REFUSALS


def test_a_weight_column_header_with_an_empty_or_absent_requires_reads_as_before(encoded):
    assert "requires" not in encoded.header
    plain = wc.check_header(encoded.header)
    assert plain is encoded.header
    empty = dict(encoded.header, requires=[])
    assert wc.check_header(empty) is empty
    a = wc.decode(encoded, "walker", [0])
    e = wc.decode(wc.Encoded(empty, encoded.streams), "walker", [0])
    assert sorted(vars(a)) == sorted(vars(e))
    for k, v in vars(a).items():
        w = vars(e)[k]
        assert np.array_equal(np.asarray(v), np.asarray(w)) if isinstance(v, np.ndarray) else v == w or k == "header", k


# ------------------------------------------------------------------------------------------------------------- phantoms
def _rewrite_rph(src, dest, change):
    arrays, header = read_safetensors(src)
    meta = json.loads(header["rph"])
    change(meta)
    write_safetensors(dest, {k: np.asarray(v) for k, v in arrays.items()}, dict(header, rph=json.dumps(meta)))
    return dest


@pytest.fixture
def embedded(certified, tmp_path):
    path = tmp_path / "embedded.rph"
    _write_phantom(path, embed=read_rpk(certified).window(0))
    return path


def test_a_phantom_listing_an_unimplemented_feature_is_refused(embedded, tmp_path, monkeypatch):
    own = _rewrite_rph(embedded, tmp_path / "own.rph", _set_requires([FEATURE]))
    packs = _rewrite_rph(embedded, tmp_path / "pack.rph",
                         lambda m: _set_requires([FEATURE])(m["substrates"][0]["pack_meta"]))

    def no_tensor(*args, **kwargs):
        pytest.fail("a tensor was read before the header was refused")

    monkeypatch.setattr(container, "tensor_of", no_tensor)
    for opener in (read_rph, Phantom.read):
        with pytest.raises(FeatureRefusal, match=MISSING_WATER) as exc:
            opener(own)
        _assert_refused(exc, str(own), FEATURE)
        with pytest.raises(FeatureRefusal, match=MISSING_WATER) as exc:
            opener(packs, allow_uncertified=True)
        _assert_refused(exc, f"{packs}: substrate 0 (windowed)", FEATURE)
    monkeypatch.undo()
    arrays, header = read_safetensors(packs)                             # a phantom held in memory, its pack opened
    with pytest.raises(FeatureRefusal, match=MISSING_WATER):
        ReplayPhantom(arrays, json.loads(header["rph"]), source="mem").pack(0)


def test_a_phantom_with_an_empty_or_absent_requires_reads_as_before(embedded, tmp_path):
    got = []
    for value, name in ((ABSENT, "absent"), ([], "empty")):
        path = _rewrite_rph(embedded, tmp_path / f"{name}.rph", lambda m: (
            _set_requires(value)(m), _set_requires(value)(m["substrates"][0]["pack_meta"])))
        ph = read_rph(path)
        meta = json.loads(json.dumps(ph.meta))
        assert meta.pop("requires", ABSENT) == value
        assert meta["substrates"][0]["pack_meta"].pop("requires", ABSENT) == value
        pk = ph.pack(0, allow_uncertified=True)
        got.append((meta, {k: np.asarray(v) for k, v in pk.arrays.items()}, type(Phantom.read(path, allow_uncertified=True)).__name__))
    assert got[0][0] == got[1][0] and got[0][2] == got[1][2] and sorted(got[0][1]) == sorted(got[1][1])
    for k, v in got[0][1].items():
        assert np.array_equal(v, got[1][1][k]), k


def test_the_refusal_is_registered_and_pickles():
    import pickle
    assert set(features.REFUSALS) == {"feature_not_supported", "requires_invalid", "tissue_water_missing"}
    with pytest.raises(KeyError):
        FeatureRefusal("no_such_refusal", "x", "y")
    err = FeatureRefusal("feature_not_supported", "x", "detail", (FEATURE,))
    back = pickle.loads(pickle.dumps(err))
    assert str(back) == str(err) and back.features == (FEATURE,) and back.name == err.name
