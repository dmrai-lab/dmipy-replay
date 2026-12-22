"""The standalone reader and embedded packs share columnar fidelity admission."""
import hashlib
import io
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.phantom import Grid, PackSubstrate, Phantom
from dmipy_replay.replay import columnar, hub, read_rpk
from dmipy_replay.replay.container import read_safetensors, write_safetensors
from dmipy_replay.replay.phantom import read_rph, write_rph
from dmipy_replay.replay.planning import FLOOR_CERTIFICATE, FLOOR_N_WALKERS
from dmipy_replay.replay.planning import stated_error_message
from dmipy_replay.replay.remote import RemotePack, open_remote
from dmipy_replay.replay.study import Acquisition

from test_columnar_fidelity import ABSENT
from test_remote import _pgse, _slice_range

DATA = Path(__file__).parent / "data"
LABEL = "uncertified pack"
REFUSAL = r"^columnar_fidelity_absent: "
URI = "hf://fixture/local/windows.rpk"
REVISION = "fixture-revision"
REPO, FILE = hub.parse_uri(URI)
GRID = Grid(shape=(1, 1, 1), voxel_size_m=(1e-3,) * 3)


def _with_header(source, dest, change):
    arrays, header = read_safetensors(source)
    meta = json.loads(header["rpk"])
    change(meta)
    write_safetensors(dest, arrays, dict(header, rpk=json.dumps(meta)))
    return dest


def test_full_scale_stated_error_warns_once_for_a_replay(tmp_path):
    from dmipy_replay.acquisition.scanner_sequence import Protocol

    source = DATA / FILE
    assert hashlib.sha256(source.read_bytes()).hexdigest() == (
        "402adfa5b655c6da2ec488874e734414074343ff02b9874e9e238402a591df6b"
    )

    def large_error(meta):
        _certify(meta)
        meta["fidelity"]["err_max"] = 1.36

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pack = dr.ReplayPack.load(_with_header(source, tmp_path / "large-error.rpk", large_error))
        assert pack.stated_error == 1.36
        assert "stated systematic error=1.36" in str(pack)
        assert not caught
        seq = _pgse()
        result = pack.replay(Protocol([seq, seq]), estimator="naive")
        assert result.stated_error == 1.36
        assert "this pack certifies nothing at that sequence" in str(result)
        assert len(caught) == 1
        assert "1.36" in str(caught[0].message)


def test_replay_with_no_fidelity_certificate(tmp_path):
    source = DATA / FILE
    assert hashlib.sha256(source.read_bytes()).hexdigest() == (
        "402adfa5b655c6da2ec488874e734414074343ff02b9874e9e238402a591df6b"
    )
    path = _with_header(source, tmp_path / "uncertified.rpk", lambda meta: meta.pop("fidelity"))
    pack = dr.ReplayPack.load(path, allow_uncertified=True)
    assert pack.stated_error is pack.stated_floor is None
    assert "no fidelity certificate" in str(pack)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = pack.replay(_pgse(), estimator="naive")
        assert result.stated_error is None
        assert "systematic error" not in str(result)
    assert not caught


def test_missing_voxel_statistical_error_is_left_out():
    message = stated_error_message(1.1e-3, [[2.3e-4], [None], [4e-3]], {}, voxel_shape=(3,))
    assert "statistical error in 1 of 3 voxels" in message
    assert stated_error_message(1.1e-3, [[None]], {}, voxel_shape=(1,)) == ""
    assert stated_error_message(1.1e-3, [1.1e-3], {}) == ""


def test_a_value_that_is_exact_by_definition_is_left_out():
    """The signal at b = 0 has no statistical error, so any stated error exceeds it; that is not worth a word."""
    assert stated_error_message(1.1e-3, [0.0, 4e-3], {}) == ""
    message = stated_error_message(1.1e-3, [0.0, 4e-3, 2.3e-4, 5e-4], {})
    assert "statistical error of 2 of 4 values (smallest: 2.3e-4)" in message


def test_the_sequence_is_named_in_words():
    """A reader sees a sequence and its range, never the header's keys and lists."""
    battery = dict(bvals=[0.0, 1e9, 3e9], dirs=[[0, 0, 1]], shortd_b=1e9, shortd_deltas_frac=[0.2, 0.1])
    for family, words in (("SHORTD", "PGSE with short pulses"), ("PGSE", "PGSE"), ("OGSE1", "OGSE with 1 oscillation")):
        fidelity = dict(per_family={family: dict(err_max=1.1e-3), "other": dict(err_max=1e-4)}, battery=battery)
        message = stated_error_message(1.1e-3, [2.3e-4], fidelity)
        assert message.startswith(f"The systematic error stated for this pack (1.1e-3, measured at {words}, up to b = 3 ms/µm²) is")


def _certify(meta):
    meta["fidelity"]["per_voxel"] = dict(grid=GRID.to_meta(), floor_median=0.1)


def _drop_median(meta):
    del meta["fidelity"]["per_voxel"]["floor_median"]
    meta["fidelity"].setdefault("absent", []).append(
        {"key": "per_voxel.floor_median", "reason": "floor deliberately omitted in the test fixture"})


@pytest.fixture
def certified(tmp_path):
    return _with_header(DATA / FILE, tmp_path / "certified.rpk", _certify)


@pytest.fixture
def floorless(tmp_path, certified):
    return _with_header(certified, tmp_path / "floorless.rpk", _drop_median)


class _Hub:
    """The Hub HTTP boundary, with the same inclusive range slicing and log as _serve."""

    def __init__(self, path, tmp_path, monkeypatch):
        self.body = path.read_bytes()
        self.ranges = []
        self.requests = []
        self.pack_url = hub._resolve_url(REPO, FILE, REVISION)
        self.explicit_url = "https://fixture.invalid/windows.rpk"
        self.manifest_url = hub._resolve_url(REPO, "manifest.json", REVISION)
        self.revision_url = f"{hub.ENDPOINT}/api/datasets/{REPO}/revision/"
        self.manifest = json.dumps({"schema": "substratecommons/1", "packs": [
            {"path": FILE, "sha256": hashlib.sha256(self.body).hexdigest()}]}).encode()
        monkeypatch.setenv("DMIPY_REPLAY_CACHE", str(tmp_path / "cache"))
        monkeypatch.setenv("HF_HOME", str(tmp_path))
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.setattr(hub.urllib.request, "urlopen", self.urlopen)

    @property
    def header_ranges(self):
        n = int.from_bytes(self.body[:8], "little")
        return [(0, 7), (0, 8 + n - 1)]

    def urlopen(self, request, *, timeout):
        url = request.full_url
        byte_range = request.get_header("Range")
        self.requests.append((url, byte_range))
        status = 200
        if url.startswith(self.revision_url):
            assert byte_range is None
            body = json.dumps({"sha": REVISION}).encode()
        elif url == self.manifest_url:
            assert byte_range is None
            body = self.manifest
        else:
            assert url in (self.pack_url, self.explicit_url), url
            body = self.body
            if byte_range is not None:
                _, _, body = _slice_range(body, byte_range, self.ranges)
                status = 206
        reply = io.BytesIO(body)
        reply.status = status
        return reply


def test_remote_replay_names_the_certificates_sequence(certified, tmp_path, monkeypatch):
    source = DATA / FILE
    assert hashlib.sha256(source.read_bytes()).hexdigest() == (
        "402adfa5b655c6da2ec488874e734414074343ff02b9874e9e238402a591df6b"
    )
    _Hub(certified, tmp_path, monkeypatch)
    pack = dr.ReplayPack.open(URI)
    result = pack.replay(_pgse(), estimator="naive")
    assert result.stated_error == pack.stated_error == 0.0120239
    result.se = np.full(result.shape, 1e-3)                     # less noise than this small pack has
    assert "stated floor=0.0873872" in str(pack)
    assert "measured at OGSE with 5 oscillations)" in str(result)


@pytest.fixture
def floorless_hub(floorless, tmp_path, monkeypatch):
    return _Hub(floorless, tmp_path, monkeypatch)


def _load_prefix(source, **kw):
    return dr.ReplayPack.load(source, windows=range(1), **kw)


def _substrate(source, **kw):
    return PackSubstrate(source, m0=1.0, **kw).pack


def _substrate_prefix(source, **kw):
    return _substrate(source, windows=range(1), **kw)


@pytest.mark.parametrize("opener, route", [
    pytest.param(dr.read_rpk, "local", id="read-rpk"),
    pytest.param(dr.ReplayPack.load, "local", id="load-local"),
    pytest.param(dr.ReplayPack.open, "range", id="open"),
    pytest.param(RemotePack, "range", id="remote"),
    pytest.param(open_remote, "range", id="open-remote"),
    pytest.param(dr.ReplayPack.load, "whole", id="load-whole"),
    pytest.param(_load_prefix, "prefix", id="load-prefix"),
    pytest.param(_substrate, "local", id="substrate-local"),
    pytest.param(_substrate, "whole", id="substrate-whole"),
    pytest.param(_substrate_prefix, "prefix", id="substrate-prefix"),
])
def test_each_route_refuses_by_default_and_forwards_opt_in(floorless, floorless_hub, opener, route):
    source = floorless if route == "local" else URI
    assert dr.read_rpk is read_rpk
    with pytest.raises(ValueError, match=REFUSAL) as exc:
        opener(source)
    assert str(exc.value).startswith(f"columnar_fidelity_absent: {source}: ")
    if route in ("range", "prefix"):
        assert floorless_hub.ranges == floorless_hub.header_ranges

    pack = opener(source, allow_uncertified=True)
    assert pack.meta["uncertified"] == LABEL
    if route == "prefix":
        def check_prefix(view):
            assert view.windows_present == 1
            assert not any(name.startswith("s1/") for name in view.arrays)
            assert view.meta["uncertified"] == LABEL

        check_prefix(pack)
        ranges = list(floorless_hub.ranges)
        check_prefix(opener(source, allow_uncertified=True))
        with pytest.raises(ValueError, match=REFUSAL) as exc:
            opener(source)
        assert f": {URI}: " in str(exc.value)
        assert floorless_hub.ranges == ranges


def test_windowed_load_keeps_explicit_url_revision_and_range_checks(floorless_hub):
    url = floorless_hub.explicit_url
    with pytest.raises(ValueError, match="asks for more than it has"):
        dr.ReplayPack.load(URI, windows=range(3), url=url, revision=REVISION, allow_uncertified=True)
    assert floorless_hub.ranges == floorless_hub.header_ranges
    pk = _load_prefix(URI, url=url, revision=REVISION, allow_uncertified=True)
    assert pk.meta["provenance"]["hub_window_read"]["revision"] == REVISION
    assert pk.windows_present == 1 and pk.meta["uncertified"] == LABEL
    assert all(request_url == url for request_url, _ in floorless_hub.requests)


def test_one_fidelity_helper_handles_columnar_local_and_range_opens(floorless, floorless_hub, monkeypatch):
    layout = str(DATA / "shard_set" / "layout")
    expected = [
        (layout, json.loads((Path(layout) / "manifest.json").read_text())["meta"]),
        (floorless, json.loads(read_safetensors(floorless)[1]["rpk"])),
        (URI, json.loads(read_safetensors(floorless)[1]["rpk"])),
    ]
    calls = []
    helper = columnar.refuse_fidelity_absent

    def record(meta, where):
        calls.append((where, meta))
        return helper(meta, where)

    monkeypatch.setattr(columnar, "refuse_fidelity_absent", record)
    errors = []
    for (source, _), opener in zip(expected, (columnar.open_columnar, read_rpk, RemotePack)):
        with pytest.raises(ValueError, match=REFUSAL) as exc:
            opener(source)
        assert f": {source}: " in str(exc.value)
        errors.append(str(exc.value).replace(f": {source}: ", ": <source>: ", 1))
        opener(source, allow_uncertified=True)
    assert errors[0] == errors[1] == errors[2]
    assert calls == [call for call in expected for _ in range(2)]

    def reject_other_error(meta, where):
        raise ValueError("unrelated header failure")

    monkeypatch.setattr(columnar, "refuse_fidelity_absent", reject_other_error)
    with pytest.raises(ValueError, match="^unrelated header failure$"):
        read_rpk(floorless, allow_uncertified=True)


@pytest.mark.parametrize("case", ["absent", "no_grid"])
@pytest.mark.parametrize("route", ["local", "range"])
def test_missing_header_shapes_refuse_by_name(certified, tmp_path, monkeypatch, case, route):
    change, shape = ABSENT[case]
    path = _with_header(certified, tmp_path / "incomplete.rpk", change)
    if route == "range":
        transport = _Hub(path, tmp_path, monkeypatch)
        opener, source = RemotePack, URI
    else:
        opener, source = read_rpk, path
    with pytest.raises(ValueError, match=REFUSAL) as exc:
        opener(source)
    assert f"({shape})" in str(exc.value) and f": {source}: " in str(exc.value)
    if route == "range":
        assert transport.ranges == transport.header_ranges


def _assert_plan_advisory(plan):
    assert plan.uncertified == LABEL
    assert plan.as_dict()["uncertified"] == LABEL
    assert json.loads(json.dumps(plan.as_dict()))["uncertified"] == LABEL
    assert str(plan).split("; ")[-1] == LABEL


def test_a_local_open_labels_plans_results_and_derived_pack_views(floorless):
    pack = read_rpk(floorless, allow_uncertified=True)
    seq = _pgse()
    plan = pack.plan(seq)
    assert (plan.floor_source, plan.floor) == (FLOOR_CERTIFICATE, 0.0873872)
    _assert_plan_advisory(plan)
    full = pack.plan(seq, tol=None)
    assert np.isnan(full.floor) and full.floor_source == "none: a full read has no truncation to bound"
    _assert_plan_advisory(full)
    _assert_plan_advisory(pack.replay(seq).plan)
    _assert_plan_advisory(pack.walker_primitives(Acquisition(seq)).plan)
    window = pack.window(0)
    assert window.meta["fidelity"] == pack.meta["fidelity"]["windows"][0]
    for view in (window, pack.walkers(0, 2), pack.at_diffusivity(1.1 * pack.diffusivity)):
        assert view.meta["uncertified"] == LABEL
        _assert_plan_advisory(view.plan(seq))


def test_the_fallback_floor_keeps_the_advisory(floorless, tmp_path):
    path = _with_header(floorless, tmp_path / "no-floor-max.rpk", lambda m: m["fidelity"].pop("floor_max"))
    plan = read_rpk(path, allow_uncertified=True).plan(_pgse())
    assert (plan.floor_source, plan.floor) == (FLOOR_N_WALKERS, 1 / np.sqrt(600))
    _assert_plan_advisory(plan)


def test_remote_plans_views_results_and_whole_load_inherit_admission(floorless_hub):
    remote = dr.ReplayPack.open(URI, allow_uncertified=True)
    seq = _pgse()
    plan = remote.plan(seq, K=4, modes=0)
    for p in (plan, remote.plan(seq, tol=None), remote._skeleton.plan(seq)):
        _assert_plan_advisory(p)
    view = remote.view(plan, contact=False, field=False)
    assert view.meta["uncertified"] == LABEL
    ranges = list(floorless_hub.ranges)
    cached = remote.view(plan, contact=False, field=False)
    assert cached is view and cached.meta["uncertified"] == LABEL
    assert floorless_hub.ranges == ranges
    _assert_plan_advisory(cached.plan(seq))
    _assert_plan_advisory(remote.replay(seq).plan)
    before = len(floorless_hub.requests)
    whole = remote.load()
    assert whole.meta["uncertified"] == LABEL and whole.source == URI
    assert floorless_hub.requests[before] == (floorless_hub.revision_url + REVISION, None)
    assert (floorless_hub.pack_url, None) in floorless_hub.requests[before:]
    _assert_plan_advisory(whole.plan(seq))


def _array_map(arrays):
    out = {}
    for name, value in arrays.items():
        a = np.asarray(value)
        out[name] = dict(dtype=a.dtype.str, shape=list(a.shape), sha256=hashlib.sha256(a.tobytes(order="C")).hexdigest())
    return out


def test_the_certified_planned_view_matches_every_pinned_array(certified, tmp_path, monkeypatch):
    oracle = json.loads((DATA / "rpk_windows_reference.json").read_text())
    transport = _Hub(certified, tmp_path, monkeypatch)
    assert hashlib.sha256(transport.body).hexdigest() == oracle["fixture_sha256"]
    seq = _pgse()
    remote = RemotePack(URI)
    plan = remote.plan(seq, K=4, modes=0)
    assert str(plan) == oracle["plan_text"]
    assert sorted(plan.as_dict()) == oracle["plan_keys"]
    view = remote.view(plan, contact=False, field=False)
    got = _array_map(view.arrays)
    assert got and got == oracle["arrays"]
    local = read_rpk(certified)
    whole = dr.ReplayPack.load(URI, allow_uncertified=True)
    assert _array_map(local.arrays) == _array_map(whole.arrays)
    prefix = _load_prefix(URI, allow_uncertified=True)
    assert prefix.windows_present == 1
    for pack in (local, read_rpk(certified, allow_uncertified=True), whole, prefix, view,
                 RemotePack(URI, allow_uncertified=True)):
        assert "uncertified" not in pack.meta
        p = pack.plan(seq)
        assert p.uncertified is None and "uncertified" not in p.as_dict() and LABEL not in str(p)


def _write_phantom(path, *, embed=None, substrate=None):
    sub = substrate or {"kind": "pack", "id": "windowed", "m0": 1.0}
    write_rph(path, voxel_index=[[0, 0, 0]], substrate_id=[[0]], geometric_fraction=[[1.0]],
              pose_quat=[[[0.0, 0.0, 0.0, 1.0]]], substrates=[sub], grid=GRID,
              id="test/pack-fidelity", license="CC0-1.0", citation="test",
              embed_packs=None if embed is None else {0: embed})


def test_phantom_replay_and_embedding_open_paths_strictly(floorless, tmp_path):
    path = tmp_path / "referenced.rph"
    _write_phantom(path)
    ph = read_rph(path)
    seq = _pgse()
    with pytest.raises(ValueError, match=REFUSAL):
        ph.replay(seq, packs={"windowed": floorless})
    pack = read_rpk(floorless, allow_uncertified=True)
    supplied = Phantom.read(path, packs={"windowed": pack}).substrates[0].pack
    assert supplied is pack
    _assert_plan_advisory(supplied.plan(seq))
    with pytest.raises(ValueError, match=REFUSAL):
        _write_phantom(tmp_path / "embedded.rph", embed=floorless)


def test_embedded_pack_exports_and_legacy_admission(floorless, certified, tmp_path):
    path = tmp_path / "embedded.rph"
    labeled = read_rpk(floorless, allow_uncertified=True).window(0)
    _write_phantom(path, embed=labeled)
    arrays, header = read_safetensors(path)
    meta = json.loads(header["rph"])
    pack_meta = meta["substrates"][0]["pack_meta"]
    assert pack_meta["uncertified"] == LABEL
    ph = read_rph(path)
    assert ph.substrates[0]["pack_meta"]["uncertified"] == LABEL
    _assert_plan_advisory(ph.pack(0, allow_uncertified=True).plan(_pgse()))

    del pack_meta["uncertified"]
    old = tmp_path / "legacy.rph"
    write_safetensors(old, arrays, dict(header, rph=json.dumps(meta)))
    with pytest.raises(ValueError, match=REFUSAL) as exc:
        read_rph(old).pack(0)
    assert str(old) in str(exc.value)
    with pytest.raises(ValueError, match=REFUSAL):
        Phantom.read(old)
    reconstructed = read_rph(old, allow_uncertified=True).pack(0)
    assert reconstructed.meta["uncertified"] == LABEL
    _assert_plan_advisory(reconstructed.plan(_pgse()))
    _assert_plan_advisory(Phantom.read(old, allow_uncertified=True).substrates[0].pack.plan(_pgse()))

    _write_phantom(path, embed=read_rpk(certified, allow_uncertified=True))
    ph = read_rph(path, allow_uncertified=True)
    assert "uncertified" not in ph.substrates[0]["pack_meta"]
    assert "uncertified" not in ph.pack(0).plan(_pgse()).as_dict()


def test_partition_phantom_applies_the_same_embedded_admission(floorless, tmp_path):
    pack = read_rpk(floorless, allow_uncertified=True)
    ph = Phantom.partition(PackSubstrate(pack, m0=1.0))
    path = tmp_path / "partition.rph"
    ph.write(path, id="test/partition", license="CC0-1.0", citation="test", embed=True)
    arrays, header = read_safetensors(path)
    meta = json.loads(header["rph"])
    del meta["substrates"][0]["pack_meta"]["uncertified"]
    write_safetensors(path, arrays, dict(header, rph=json.dumps(meta)))
    with pytest.raises(ValueError, match=REFUSAL):
        Phantom.read(path)
    _assert_plan_advisory(Phantom.read(path, allow_uncertified=True).substrates[0].pack.plan(_pgse()))


def test_a_resolved_uri_citation_exports_the_advisory(floorless, tmp_path):
    sub = PackSubstrate(floorless, m0=1.0, allow_uncertified=True)
    assert sub.pack.meta["uncertified"] == LABEL
    ph = Phantom.partition(sub, GRID)
    path = tmp_path / "cited.rph"
    ph.write(path, id="test/citation", license="CC0-1.0", citation="test")
    entry = read_rph(path).substrates[0]
    assert entry["uri"] == str(floorless)
    assert entry["pack_meta"]["uncertified"] == LABEL
    with pytest.raises(ValueError, match=REFUSAL):
        Phantom.read(path).substrates[0].pack


def test_a_windowed_citation_accepts_an_explicitly_admitted_pack(floorless_hub, tmp_path):
    sub = {"kind": "pack", "id": "windowed", "m0": 1.0, "uri": URI, "windows": 1}
    path = tmp_path / "windowed-citation.rph"
    _write_phantom(path, substrate=sub)
    with pytest.raises(ValueError, match=REFUSAL):
        Phantom.read(path).substrates[0].pack
    prefix = _load_prefix(URI, allow_uncertified=True)
    restored = Phantom.read(path, packs={"windowed": prefix}).substrates[0].pack
    assert restored is prefix and restored.windows_present == 1
    _assert_plan_advisory(restored.plan(_pgse()))
