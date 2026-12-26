"""The download cache keeps a file by its content (the sha256 the Hub states for it), has an optional limit in bytes, and
two commands. Read against a local server that answers as the Hub does (``fake_hub``); no test uses the network."""
import hashlib
import os
import threading
from pathlib import Path

import pytest

from dmipy_replay.replay import hub, hub_cache
from fake_hub import serving

REPO = "owner/packs"
PACK = "packs/p.rpk"
A, B, C = (bytes([i]) * n for i, n in ((1, 4000), (2, 3000), (3, 2000)))


def _sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def world(tmp_path, monkeypatch):
    with serving() as (fake, cdn):
        w = type("World", (), {})()
        w.hub, w.cache = fake, tmp_path / "cache"
        monkeypatch.setattr(hub, "ENDPOINT", fake.url)
        monkeypatch.setenv("DMIPY_REPLAY_CACHE", str(w.cache))
        monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.delenv(hub_cache.LIMIT_ENV, raising=False)
        monkeypatch.setattr(hub_cache, "_IN_USE", set())       # a fresh process
        hub._VERIFIED.clear()
        yield w


def _downloads(world, path=PACK):
    return [e for e in world.hub.requests("resolve") if "/".join(e["segs"][5:]) == path]


def _blobs(world):
    d = world.cache / hub_cache.BLOBS
    return sorted(p.name for p in d.iterdir()) if d.is_dir() else []


def _offline(monkeypatch):
    def refuse(request):
        raise AssertionError(f"network used: {request.full_url}")
    monkeypatch.setattr(hub, "_urlopen", refuse)


# ------------------------------------------------------------------------------------------ one copy per content
def test_two_revisions_with_the_same_file_download_it_once_and_keep_one_copy(world):
    r1 = world.hub.commit(REPO, {PACK: A, "other.bin": B}, "main")
    r2 = world.hub.commit(REPO, {PACK: A, "other.bin": C}, "dev")
    p1, p2 = hub.fetch(f"hf://{REPO}@{r1}/{PACK}"), hub.fetch(f"hf://{REPO}@{r2}/{PACK}")
    assert Path(p1).read_bytes() == Path(p2).read_bytes() == A
    assert p1 != p2 and os.path.realpath(p1) == os.path.realpath(p2)
    assert len(_downloads(world)) == 1
    assert _blobs(world) == [_sha(A)]


def test_a_changed_file_is_two_downloads_and_two_copies(world):
    r1 = world.hub.commit(REPO, {PACK: A}, "main")
    r2 = world.hub.commit(REPO, {PACK: B}, "dev")
    assert Path(hub.fetch(f"hf://{REPO}@{r1}/{PACK}")).read_bytes() == A
    assert Path(hub.fetch(f"hf://{REPO}@{r2}/{PACK}")).read_bytes() == B
    assert len(_downloads(world)) == 2
    assert _blobs(world) == sorted([_sha(A), _sha(B)])


def test_a_revision_names_the_digests_once_and_the_tree_shares_files_across_revisions(world):
    r1 = world.hub.commit(REPO, {"t/a.bin": A, "t/b.bin": B}, "main")
    r2 = world.hub.commit(REPO, {"t/a.bin": A, "t/b.bin": C}, "dev")
    root1 = hub.fetch_tree(f"{REPO}@{r1}", ["t/a.bin", "t/b.bin"])
    root2 = hub.fetch_tree(f"{REPO}@{r2}", ["t/a.bin", "t/b.bin"])
    assert (Path(root2) / "t" / "a.bin").read_bytes() == A and (Path(root2) / "t" / "b.bin").read_bytes() == C
    assert len(_downloads(world, "t/a.bin")) == 1 and len(_downloads(world, "t/b.bin")) == 2
    assert len(world.hub.requests("digests")) == 2                       # one per revision, not one per file
    assert Path(root1).name == "tree" and len(_blobs(world)) == 3


def test_a_pinned_revision_already_read_needs_no_network_at_all(world, monkeypatch):
    sha = world.hub.commit(REPO, {PACK: A, "other.bin": B}, "main")
    first = hub.fetch(f"hf://{REPO}@{sha}/{PACK}")
    hub._VERIFIED.clear()                                                # a new process
    _offline(monkeypatch)
    assert hub.fetch(f"hf://{REPO}@{sha}/{PACK}") == first               # the same file again
    assert Path(hub.fetch(f"hf://{REPO}@{sha}/{PACK}")).read_bytes() == A


def test_a_file_known_by_its_digest_at_a_new_revision_needs_no_download(world):
    r1 = world.hub.commit(REPO, {PACK: A}, "main")
    hub.fetch(f"hf://{REPO}@{r1}/{PACK}")
    r2 = world.hub.commit(REPO, {PACK: A, "new.bin": B}, "main")
    path = hub.fetch(f"hf://{REPO}@{r2}/{PACK}")
    assert Path(path).read_bytes() == A and len(_downloads(world)) == 1 and f"/{r2}/" in path


# ------------------------------------------------------------------------------------------ the digest is checked
def test_a_file_that_differs_from_the_stated_digest_is_refused_by_name_and_not_kept(world, monkeypatch):
    sha = world.hub.commit(REPO, {PACK: A}, "main")
    monkeypatch.setattr(hub, "_digests", lambda repo, s: {PACK: _sha(B)})      # the Hub states another content
    with pytest.raises(ValueError, match=r"hf://owner/packs@[0-9a-f]{40}/packs/p\.rpk.*refusing to load it") as e:
        hub.fetch(f"hf://{REPO}@{sha}/{PACK}")
    assert _sha(A) in str(e.value) and _sha(B) in str(e.value)
    assert _blobs(world) == [] and [p for p in world.cache.rglob("*") if p.is_file() and p.name != hub.DIGESTS] == []


def test_a_file_the_hub_states_no_digest_for_is_kept_by_revision_as_before(world):
    world.hub.no_digest = {PACK}
    r1 = world.hub.commit(REPO, {PACK: A}, "main")
    r2 = world.hub.commit(REPO, {PACK: A, "x.bin": B}, "dev")
    p1, p2 = hub.fetch(f"hf://{REPO}@{r1}/{PACK}"), hub.fetch(f"hf://{REPO}@{r2}/{PACK}")
    assert not os.path.islink(p1) and not os.path.islink(p2) and p1 != p2
    assert len(_downloads(world)) == 2 and _blobs(world) == []


# ------------------------------------------------------------------------------------------ the older folders
def test_a_file_in_an_old_per_revision_folder_is_used_and_not_downloaded(world, monkeypatch):
    sha = world.hub.commit(REPO, {PACK: A}, "main")
    old = world.cache / "datasets--owner--packs" / sha / "packs__p.rpk"
    old.parent.mkdir(parents=True)
    old.write_bytes(A)
    _offline(monkeypatch)
    assert hub.fetch(f"hf://{REPO}@{sha}/{PACK}") == str(old)
    assert _blobs(world) == []


# ------------------------------------------------------------------------------------------ no half file
def test_a_file_is_written_beside_its_place_and_renamed_into_it(world, monkeypatch):
    sha = world.hub.commit(REPO, {PACK: A}, "main")
    seen = []
    real = os.replace

    def replace(src, dst):
        if os.path.basename(os.path.dirname(dst)) == hub_cache.BLOBS:          # the file's place in the store
            seen.append((os.path.exists(dst), os.path.getsize(src), os.path.dirname(src) == os.path.dirname(dst)))
        return real(src, dst)
    monkeypatch.setattr(hub.os, "replace", replace)
    hub.fetch(f"hf://{REPO}@{sha}/{PACK}")
    assert seen and seen[0] == (False, len(A), True)          # complete, beside, and nothing at its place before


def test_two_processes_at_once_never_read_a_half_file(world):
    sha = world.hub.commit(REPO, {PACK: A * 50}, "main")
    got, errors = [], []

    def run():
        try:
            got.append(Path(hub.fetch(f"hf://{REPO}@{sha}/{PACK}")).read_bytes())
        except (OSError, ValueError, hub.HubError) as e:                 # pragma: no cover
            errors.append(e)
    threads = [threading.Thread(target=run) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and got == [A * 50] * 6
    assert _blobs(world) == [_sha(A * 50)]
    assert not [p for p in world.cache.rglob(f"{hub_cache.TMP}*")]


# ------------------------------------------------------------------------------------------ the limit
def _three(world):
    sha = world.hub.commit(REPO, {"a.bin": A, "b.bin": B, "c.bin": C}, "main")
    return sha, (lambda name: hub.fetch_tree(f"{REPO}@{sha}", [name]))


def _stamp(world, data, t):
    os.utime(world.cache / hub_cache.BLOBS / _sha(data), (t, t))


def test_over_the_limit_the_least_recently_read_leave_first(world, monkeypatch):
    sha, get = _three(world)
    get("a.bin"), get("b.bin")
    _stamp(world, A, 1000), _stamp(world, B, 2000)
    hub_cache._IN_USE.clear()                                            # a later process
    monkeypatch.setenv(hub_cache.LIMIT_ENV, str(len(B) + len(C)))
    get("c.bin")
    assert _blobs(world) == sorted([_sha(B), _sha(C)])                   # A, the oldest read, left


def test_a_read_counts_as_a_read(world, monkeypatch):
    sha, get = _three(world)
    get("a.bin"), get("b.bin")
    _stamp(world, A, 1000), _stamp(world, B, 2000)
    hub_cache._IN_USE.clear()
    get("a.bin")                                                         # A is read again: now the newest
    hub_cache._IN_USE.clear()
    monkeypatch.setenv(hub_cache.LIMIT_ENV, str(len(A) + len(C)))
    get("c.bin")
    assert _blobs(world) == sorted([_sha(A), _sha(C)])                   # B left


def test_a_file_in_use_by_the_running_process_is_never_removed(world, monkeypatch):
    sha, get = _three(world)
    monkeypatch.setenv(hub_cache.LIMIT_ENV, "0")
    root = get("a.bin")
    get("b.bin")
    assert _blobs(world) == sorted([_sha(A), _sha(B)])                   # both handed out by this process: both stay
    assert (Path(root) / "a.bin").read_bytes() == A
    hub_cache._IN_USE.clear()
    assert len(hub_cache.prune()) == 2 and _blobs(world) == []           # no longer held: the limit removes them
    assert (Path(get("a.bin")) / "a.bin").read_bytes() == A              # a removed file is fetched again, not an error


def test_no_limit_by_default_and_a_bad_limit_is_refused_by_name(world, monkeypatch):
    assert hub_cache.limit_bytes() is None and hub_cache.prune() == []
    assert hub_cache.limit_bytes(5) == 5
    for bad in ("abc", "-1", "1.5"):
        monkeypatch.setenv(hub_cache.LIMIT_ENV, bad)
        with pytest.raises(ValueError, match=hub_cache.LIMIT_ENV):
            hub_cache.limit_bytes()


# ------------------------------------------------------------------------------------------ the two commands
def test_info_shows_size_files_and_oldest_read_and_clear_empties(world, capsys):
    sha, get = _three(world)
    get("a.bin"), get("b.bin")
    _stamp(world, A, 1000), _stamp(world, B, 2000)
    legacy = world.cache / "datasets--owner--packs" / ("f" * 40) / "old.rpk"
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(C)
    os.utime(legacy, (500, 500))
    other = world.cache / "so3" / "table.npz"                            # another cache under the same folder
    other.parent.mkdir()
    other.write_bytes(b"x")
    i = hub_cache.info()
    assert (i["files"], i["bytes"], i["oldest_read"]) == (3, len(A) + len(B) + len(C), 500)
    assert (i["store_files"], i["store_bytes"]) == (2, len(A) + len(B))
    assert hub_cache.main(["info"]) == 0
    out = capsys.readouterr().out
    assert f"size: {len(A) + len(B) + len(C)} bytes" in out and "files: 3" in out and "oldest read: 1970-01-01" in out
    hub_cache._IN_USE.clear()
    assert hub_cache.main(["clear"]) == 0 and "removed 3 files" in capsys.readouterr().out
    assert hub_cache.info()["files"] == 0 and other.read_bytes() == b"x"
    assert (Path(get("a.bin")) / "a.bin").read_bytes() == A               # and it fills again
