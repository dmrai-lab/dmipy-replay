"""A pack's address names its commit: ``hf://owner/name@REVISION/path`` on every route that takes an address, read against
a local server that answers as the Hub does (``fake_hub``): the same bytes by sha, by tag, by branch and by main; the
opened pack states the full commit it was read at, and that address reopens it; every file of one open comes from that
one commit even when a branch moves between two requests; the cache is keyed by the commit; the three refusals name
the address; a token goes to the Hub's own host only, also across a redirect."""
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay import hub
from dmipy_replay.replay.columnar import ColumnFileMissing, open_columnar
from dmipy_replay.replay.time_segments import TimeSegmentLayout
from fake_hub import files_of, serving

DATA = Path(__file__).parent / "data"
REPO = "owner/packs"
PACK = "packs/p.rpk"
OLD_BYTES = (DATA / "cylinder.rpk").read_bytes()      # at "old", "v1" and "feat/x"
NEW_BYTES = (DATA / "sphere.rpk").read_bytes()        # at main and "dev"
TOKEN = "zq9xv7kjw3"
FULL_SHA = re.compile(r"[0-9a-f]{40}")


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A Hub with two commits of one dataset and a second host over the same files; the reader pointed at it, an empty
    cache, no token anywhere."""
    layouts = {**files_of(DATA / "columnar_quant", "col"), **files_of(DATA / "time_segments", "seg")}
    with serving() as (fake, cdn):
        w = type("World", (), {})()
        w.hub, w.cdn = fake, cdn
        w.old = fake.commit(REPO, {PACK: OLD_BYTES, **layouts, "manifest.json": b'{"schema": "substratecommons/1", "packs": []}'},
                            "old", "v1", "feat/x")
        w.new = fake.commit(REPO, {PACK: NEW_BYTES, **layouts}, "main", "dev")
        w.cache = tmp_path / "cache"
        monkeypatch.setattr(hub, "ENDPOINT", fake.url)
        monkeypatch.setenv("DMIPY_REPLAY_CACHE", str(w.cache))
        monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
        monkeypatch.delenv("HF_TOKEN", raising=False)
        yield w


def _resolved_revisions(fake):
    return {e["segs"][4] for e in fake.requests("resolve")}


# ----------------------------------------------------------------------------------- the routes
# every route that takes an address: (name, call(address, **kw) -> (what it opened, the commit sha it was read at), the dataset path)
def _pinned(pack):
    return pack, pack.pinned.sha


def _from_cache_path(path):
    """The commit a cache path is under: ``.../datasets--owner--name/<sha>/...``."""
    parts = Path(path).parts
    return parts[next(i for i, p in enumerate(parts) if p.startswith("datasets--")) + 1]


def _repo_spec(address):
    """``owner/name@revision`` as the address wrote it (the repository argument of ``manifest`` and ``fetch_tree``)."""
    return "/".join(address[len("hf://"):].split("/")[:2])


def _manifest(address, **kw):
    return hub.manifest(_repo_spec(address), **kw), None


def _tree(address, **kw):
    root = hub.fetch_tree(_repo_spec(address), [PACK], **kw)
    return root, _from_cache_path(root)


ROUTES = {
    "open": (lambda a, **kw: _pinned(dr.ReplayPack.open(a, allow_uncertified=True, **kw)), "hf://owner/packs{at}/" + PACK),
    "read_rpk": (lambda a, **kw: _pinned(dr.read_rpk(a, allow_uncertified=True, **kw)), "hf://owner/packs{at}/" + PACK),
    "load": (lambda a, **kw: _pinned(dr.ReplayPack.load(a, allow_uncertified=True, **kw)), "hf://owner/packs{at}/" + PACK),
    "load_windows": (lambda a, **kw: _pinned(dr.ReplayPack.load(a, windows=range(1), allow_uncertified=True, **kw)),
                     "hf://owner/packs{at}/" + PACK),
    "fetch": (lambda a, **kw: (lambda p: (p, _from_cache_path(p)))(hub.fetch(a, **kw)), "hf://owner/packs{at}/" + PACK),
    "fetch_windows": (lambda a, **kw: (lambda p: (p, _from_cache_path(p)))(hub.fetch_windows(a, range(1), **kw)),
                      "hf://owner/packs{at}/" + PACK),
    "fetch_tree": (_tree, "hf://owner/packs{at}/" + PACK),
    "manifest": (_manifest, "hf://owner/packs{at}/" + PACK),
    "open_columnar": (lambda a, **kw: _pinned(open_columnar(a, **kw)), "hf://owner/packs{at}/col"),
    "open_columnar_by_open": (lambda a, **kw: _pinned(dr.ReplayPack.open(a, **kw)), "hf://owner/packs{at}/col"),
    "time_segments": (lambda a, **kw: _pinned(TimeSegmentLayout.open(a, **kw)), "hf://owner/packs{at}/seg"),
}
ROUTE_IDS = sorted(ROUTES)


def _address(route, at=""):
    return ROUTES[route][1].format(at=at)


def _named(route, address):
    """What a refusal of ``route`` names: the address; a route that takes a dataset and no path names the dataset's."""
    return "hf://" + _repo_spec(address) if route in ("fetch_tree", "manifest") else address


def _call(route, address, **kw):
    return ROUTES[route][0](address, **kw)


@pytest.fixture
def addresses(world):
    """The ways of naming the newer commit and the older one, each with the sha it must read."""
    return [("", world.new), ("@dev", world.new), (f"@{world.new}", world.new), ("@old", world.old), ("@v1", world.old),
            ("@feat%2Fx", world.old), (f"@{world.old}", world.old)]


@pytest.mark.parametrize("route", ROUTE_IDS)
def test_every_route_reads_the_commit_its_address_names(world, addresses, route):
    """No @: main; a branch, a tag, a sha, a branch with a slash (percent-encoded): its commit, and every file of the
    open is asked for by that sha, never by the name."""
    for at, sha in addresses:
        world.hub.log.clear()
        _, read_at = _call(route, _address(route, at))
        if route != "manifest":
            assert read_at == sha, (route, at)
        assert _resolved_revisions(world.hub) <= {sha}, (route, at)
        assert FULL_SHA.fullmatch(sha)
        world.hub.requests()                         # (the cache is shared: a later address may be served without a download)


@pytest.mark.parametrize("route", ROUTE_IDS)
def test_a_revision_argument_beside_another_address_is_refused_by_name(world, route):
    for at, other in (("@dev", "old"), ("@old", "dev"), (f"@{world.new}", "old")):
        world.hub.log.clear()
        with pytest.raises(ValueError, match=r"states revision .* and revision=.* was also given; state one"):
            _call(route, _address(route, at), revision=other)
        assert world.hub.log == []                      # refused before a request: no route ignores either


@pytest.mark.parametrize("route", ROUTE_IDS)
def test_the_same_revision_twice_is_fine_and_a_lone_argument_is_read(world, route):
    _, sha = _call(route, _address(route, "@dev"), revision="dev")
    if route != "manifest":
        assert sha == world.new
    _, sha = _call(route, _address(route, ""), revision="old")           # the argument alone names the revision
    if route != "manifest":
        assert sha == world.old
    _, sha = _call(route, _address(route, "@feat%2Fx"), revision="feat/x")   # the encoded name and the plain one agree
    if route != "manifest":
        assert sha == world.old


# ----------------------------------------------------------------------------------- the pinned attribute
PACK_ROUTES = ["open", "read_rpk", "load", "load_windows", "open_columnar", "open_columnar_by_open", "time_segments"]


@pytest.mark.parametrize("route", PACK_ROUTES)
def test_the_opened_pack_states_its_commit_and_the_address_that_reopens_it(world, route):
    for at, sha in (("", world.new), ("@dev", world.new), ("@v1", world.old)):
        pack, _ = _call(route, _address(route, at))
        p = pack.pinned
        assert (p.repo, p.sha) == (REPO, sha) and FULL_SHA.fullmatch(p.sha)
        assert p.path == hub.parse_address(_address(route))[2]
        assert p.uri == f"hf://{REPO}@{sha}/{p.path}" == str(p)
        world.hub.move(REPO, "dev", world.old)                          # the branch moves away; the sha does not
        again, _ = _call(route, p.uri)
        assert again.pinned == p
        world.hub.move(REPO, "dev", world.new)


def test_the_pinned_address_is_the_same_on_every_pack_route(world):
    seen = {_call(r, _address(r, "@dev"))[0].pinned for r in ("open", "read_rpk", "load", "load_windows")}
    assert len(seen) == 1
    columnar = {_call(r, _address(r, "@dev"))[0].pinned for r in ("open_columnar", "open_columnar_by_open")}
    assert len(columnar) == 1


def test_a_local_pack_and_a_local_layout_have_no_commit_and_no_revision_to_give(world, tmp_path):
    assert dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True).pinned is None
    assert open_columnar(str(DATA / "columnar_quant")).pinned is None
    with pytest.raises(ValueError, match="names a revision of a dataset on the Hub; a local file has none"):
        dr.read_rpk(str(DATA / "cylinder.rpk"), revision="main", allow_uncertified=True)
    with pytest.raises(ValueError, match="a local directory has none"):
        open_columnar(str(DATA / "columnar_quant"), revision="main")
    with pytest.raises(ValueError, match="a local directory has none"):
        TimeSegmentLayout.open(str(DATA / "time_segments"), revision="main")


def test_the_same_pack_by_sha_by_branch_and_by_main_is_the_same_bytes(world):
    by = {at: Path(hub.fetch(f"hf://{REPO}{at}/{PACK}")).read_bytes() for at in ("", "@dev", f"@{world.new}")}
    assert set(by.values()) == {NEW_BYTES}
    old = {at: Path(hub.fetch(f"hf://{REPO}{at}/{PACK}")).read_bytes() for at in ("@old", "@v1", f"@{world.old}", "@feat%2Fx")}
    assert set(old.values()) == {OLD_BYTES}
    metas = {at: json.dumps(dr.read_rpk(f"hf://{REPO}{at}/{PACK}", allow_uncertified=True).meta, sort_keys=True, default=str)
             for at in ("", "@dev", f"@{world.new}")}
    assert len(set(metas.values())) == 1


# ----------------------------------------------------------------------------------- one open, one commit
@pytest.mark.parametrize("route", [r for r in ROUTE_IDS if r != "manifest"])
def test_a_branch_that_moves_during_an_open_does_not_mix_two_commits(world, route):
    """main moves to the older commit after the revision lookup answered: every later request of the open still asks for
    the commit the lookup named."""
    world.hub.on_request = lambda e: world.hub.move(REPO, "main", world.old) if e["kind"] == "api" else None
    _, sha = _call(route, _address(route, ""))
    assert sha == world.new
    assert _resolved_revisions(world.hub) <= {world.new}


def test_a_pack_opened_by_range_reads_every_range_and_its_whole_load_at_the_one_commit(world):
    remote = dr.ReplayPack.open(_address("open"), allow_uncertified=True)
    world.hub.move(REPO, "main", world.old)                                # main moves after the open
    whole = remote.load()
    assert whole.pinned == remote.pinned and whole.pinned.sha == world.new
    assert Path(hub.fetch(remote.pinned.uri)).read_bytes() == NEW_BYTES
    assert _resolved_revisions(world.hub) == {world.new}


@pytest.mark.parametrize("route", ["open_columnar", "open_columnar_by_open"])
def test_a_layout_opened_by_range_reads_its_columns_at_the_opened_commit(world, route):
    """The layout's manifest is read when it opens and its columns by range afterwards; main moves in between."""
    lay, _ = _call(route, _address(route))
    world.hub.move(REPO, "main", world.old)
    world.hub.log.clear()
    lay.view(K=4)
    assert world.hub.requests("resolve") and _resolved_revisions(world.hub) == {world.new}


def test_an_answer_from_another_commit_than_the_pinned_one_is_refused(world):
    world.hub.commit_header = world.old
    with pytest.raises(hub.HubError, match="the open is pinned to"):
        hub.fetch(f"hf://{REPO}@dev/{PACK}")


# ----------------------------------------------------------------------------------- the cache
def _cache_files(world):
    """The files held, not the per-revision table of digests (bookkeeping that holds no file's content)."""
    return [str(p) for p in world.cache.rglob("*") if p.is_file() and p.name != hub.DIGESTS]


def test_the_cache_is_keyed_by_the_commit_and_a_cached_sha_needs_no_network(world):
    first = hub.fetch(f"hf://{REPO}@dev/{PACK}")
    assert _from_cache_path(first) == world.new
    names = {p.name for p in world.cache.rglob("*") if p.is_dir()}
    assert world.new in names and not names & {"dev", "main", "old", "v1"}
    world.hub.log.clear()
    assert hub.fetch(f"hf://{REPO}@{world.new}/{PACK}") == first             # by sha: no request at all
    assert hub.fetch(f"hf://{REPO}@{world.new}/{PACK}", revision=world.new) == first
    assert world.hub.requests("resolve") == [] and world.hub.requests("api") == []
    world.hub.log.clear()
    assert hub.fetch(f"hf://{REPO}/{PACK}") == first                          # by main: one lookup, no download
    assert [e["kind"] for e in world.hub.log] == ["api"]
    world.hub.move(REPO, "main", world.old)                                   # main is another commit now: another file
    assert Path(hub.fetch(f"hf://{REPO}/{PACK}")).read_bytes() == OLD_BYTES
    assert Path(hub.fetch(f"hf://{REPO}@dev/{PACK}")).read_bytes() == NEW_BYTES


def test_a_windowed_read_of_a_cached_commit_needs_no_network(world):
    first = hub.fetch_windows(f"hf://{REPO}@{world.new}/{PACK}", range(1))
    world.hub.log.clear()
    assert hub.fetch_windows(f"hf://{REPO}@{world.new}/{PACK}", range(1)) == first
    assert world.hub.log == []


# ----------------------------------------------------------------------------------- the three refusals
UNKNOWN = "f" * 40


@pytest.mark.parametrize("route", ROUTE_IDS)
@pytest.mark.parametrize("bad", [UNKNOWN, "no-such-branch"])
def test_an_unknown_revision_is_refused_by_name_and_nothing_is_cached(world, route, bad):
    address = _address(route, f"@{bad}")
    with pytest.raises(hub.UnknownRevision) as e:
        _call(route, address)
    assert _named(route, address) in str(e.value) and "no revision" in str(e.value)
    assert not isinstance(e.value, (hub.NoSuchFile, hub.PrivateOrMissing))
    assert _cache_files(world) == [] and not [p for p in world.cache.rglob("datasets--*")]
    assert world.hub.requests("resolve") == []


@pytest.mark.parametrize("route, where", [("fetch", "packs/none.rpk"), ("open", "packs/none.rpk"), ("load", "packs/none.rpk"),
                                          ("load_windows", "packs/none.rpk"), ("fetch_windows", "packs/none.rpk"),
                                          ("read_rpk", "packs/none.rpk")])
def test_a_missing_file_at_a_revision_is_refused_by_name(world, route, where):
    address = f"hf://{REPO}@dev/{where}"
    with pytest.raises(hub.NoSuchFile) as e:
        _call(route, address)
    msg = str(e.value)
    assert f"hf://{REPO}@{world.new}/{where}" in msg and "has no file" in msg and "no revision" not in msg
    assert _cache_files(world) == []


def test_a_missing_file_of_a_layout_and_of_a_tree_is_refused_by_name(world):
    with pytest.raises(ColumnFileMissing, match=re.escape(f"hf://{REPO}@{world.new}/nowhere/manifest.json")):
        open_columnar(f"hf://{REPO}@dev/nowhere")
    with pytest.raises(hub.NoSuchFile, match=re.escape(f"hf://{REPO}@{world.new}/nowhere/manifest.json")):
        TimeSegmentLayout.open(f"hf://{REPO}@dev/nowhere")
    with pytest.raises(hub.NoSuchFile, match="has no file 'packs/none.rpk'"):
        hub.fetch_tree(f"{REPO}@dev", ["packs/none.rpk"])


@pytest.mark.parametrize("route", ROUTE_IDS)
def test_a_private_dataset_and_an_absent_one_are_refused_alike_naming_the_token_sources(world, route):
    world.hub.commit("owner/secret", {PACK: NEW_BYTES}, "main", private=True, token="not-yours")
    seen = []
    for repo in ("owner/secret", "owner/absent"):
        address = _address(route).replace("owner/packs", repo)
        with pytest.raises(hub.PrivateOrMissing) as e:
            _call(route, address)
        msg = str(e.value)
        assert _named(route, address) in msg and "private" in msg and "does not exist" in msg
        assert "HF_TOKEN" in msg and "token file" in msg and "none was found" in msg
        seen.append(msg.replace(repo, "R").replace(_named(route, address), "A"))
    assert seen[0] == seen[1]


def test_the_refusal_says_whether_a_token_was_found_and_never_shows_it(world, tmp_path, monkeypatch):
    world.hub.commit("owner/secret", {PACK: NEW_BYTES}, "main", private=True, token="not-yours")
    address = f"hf://owner/secret/{PACK}"
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    with pytest.raises(hub.PrivateOrMissing) as e:
        hub.fetch(address)
    assert "one was found, in HF_TOKEN" in str(e.value)
    grams = {TOKEN[i:i + 4] for i in range(len(TOKEN) - 3)}
    assert not [g for g in grams if g in str(e.value)] and TOKEN not in repr(e.value.__dict__)
    monkeypatch.delenv("HF_TOKEN")
    (tmp_path / "hf").mkdir(exist_ok=True)
    (tmp_path / "hf" / "token").write_text(TOKEN + "\n")
    with pytest.raises(hub.PrivateOrMissing) as e:
        hub.fetch(address)
    assert f"one was found, in {tmp_path / 'hf' / 'token'}" in str(e.value)
    assert not [g for g in grams if g in str(e.value).replace(str(tmp_path), "")]


def test_a_token_reads_a_private_dataset_from_either_source(world, tmp_path, monkeypatch):
    world.hub.commit("owner/secret", {PACK: NEW_BYTES}, "main", private=True, token=TOKEN)
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    assert Path(hub.fetch(f"hf://owner/secret/{PACK}")).read_bytes() == NEW_BYTES
    monkeypatch.delenv("HF_TOKEN")
    (tmp_path / "hf").mkdir(exist_ok=True)
    (tmp_path / "hf" / "token").write_text(TOKEN)
    assert Path(hub.fetch(f"hf://owner/secret@main/{PACK}")).read_bytes() == NEW_BYTES


# ----------------------------------------------------------------------------------- the token goes to the Hub's host only
def _bearer(log):
    return [e for e in log if e["auth"]]


@pytest.mark.parametrize("route", ["fetch", "fetch_windows", "open", "load_windows", "open_columnar", "time_segments"])
def test_a_token_is_sent_to_the_hub_and_never_across_a_redirect_to_another_host(world, monkeypatch, route):
    """The Hub redirects its files to a second host (its CDN); the token goes with the Hub's requests and with none of
    the second host's, whether it is the first hop or a location kept from an earlier read."""
    world.hub.commit("owner/secret", {PACK: NEW_BYTES, **files_of(DATA / "columnar_quant", "col"),
                                      **files_of(DATA / "time_segments", "seg")}, "main", private=True, token=TOKEN)
    world.hub.redirect_to = world.cdn
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    address = _address(route).replace("owner/packs", "owner/secret")
    for _ in range(2):
        _call(route, address)
        if route in ("open_columnar",):
            pack, _ = _call(route, address)
            pack.view(K=4)
    assert world.cdn.requests("blob"), "the redirect was never followed"
    assert _bearer(world.cdn.log) == []
    assert _bearer(world.hub.log), "the Hub itself was sent no token"


def test_a_token_stays_with_a_redirect_that_stays_on_the_hubs_host(world, monkeypatch):
    world.hub.commit("owner/secret", {PACK: NEW_BYTES}, "main", private=True, token=TOKEN)
    world.hub.redirect_self = True
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    assert Path(hub.fetch(f"hf://owner/secret/{PACK}")).read_bytes() == NEW_BYTES
    assert [e["kind"] for e in world.hub.log if e["auth"]].count("blob") == 1


def test_no_token_is_sent_where_none_exists(world):
    hub.fetch(f"hf://{REPO}/{PACK}")
    assert _bearer(world.hub.log) == []


# ----------------------------------------------------------------------------------- the parser
@pytest.mark.parametrize("uri, expect", [
    ("hf://o/n/a/b.rpk", ("o/n", None, "a/b.rpk")),
    ("hf://o/n@main/a.rpk", ("o/n", "main", "a.rpk")),
    ("hf://o/n@v1.2/a/b.rpk", ("o/n", "v1.2", "a/b.rpk")),
    ("hf://o/n@" + "a" * 40 + "/a.rpk", ("o/n", "a" * 40, "a.rpk")),
    ("hf://o/n@feat%2Fx/a.rpk", ("o/n", "feat/x", "a.rpk")),
    ("hf://o/n@refs%2Fpr%2F7/a.rpk", ("o/n", "refs/pr/7", "a.rpk")),
    ("hf://o/n/dir@x/f.rpk", ("o/n", None, "dir@x/f.rpk")),               # an @ in the path is the path's
])
def test_the_one_parser(uri, expect):
    assert hub.parse_address(uri) == expect


@pytest.mark.parametrize("uri", ["hf://o/n@/a.rpk", "hf://o/n@a@b/a.rpk", "hf://o@x/n/a.rpk", "hf://o/n@x", "hf://o/n", "hf://o//a",
                                 "o/n/a.rpk", "hf://@x/n/a"])
def test_a_malformed_address_is_refused(uri):
    with pytest.raises(ValueError):
        hub.parse_address(uri)


def test_parse_uri_does_not_drop_a_revision_unread():
    assert hub.parse_uri("hf://o/n/a.rpk") == ("o/n", "a.rpk")
    with pytest.raises(ValueError, match="reads no revision"):
        hub.parse_uri("hf://o/n@dev/a.rpk")


def test_packs_are_listed_by_the_address_that_pins_them(world):
    rows = [dict(path=PACK, sha256=hashlib.sha256(NEW_BYTES).hexdigest())]
    new = world.hub.commit(REPO, {PACK: NEW_BYTES, "manifest.json": json.dumps({"schema": "substratecommons/1", "packs": rows}).encode()},
                           "listed")
    (row,) = hub.packs(f"{REPO}@listed")
    assert row["uri"] == f"hf://{REPO}@{new}/{PACK}"
    assert Path(hub.fetch(row["uri"])).read_bytes() == NEW_BYTES
    assert dr.read_rpk(row["uri"], allow_uncertified=True).pinned.sha == new


def test_a_manifest_sha256_still_refuses_a_pack_that_differs(world):
    rows = [dict(path=PACK, sha256="0" * 64)]
    world.hub.commit(REPO, {PACK: NEW_BYTES, "manifest.json": json.dumps({"schema": "substratecommons/1", "packs": rows}).encode()},
                     "bad")
    with pytest.raises(ValueError, match="the manifest says 0000"):
        hub.fetch(f"hf://{REPO}@bad/{PACK}")
    assert np.all([not p.endswith(".rpk") for p in _cache_files(world)])
