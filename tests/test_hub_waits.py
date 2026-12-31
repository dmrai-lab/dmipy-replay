"""A busy Hub and a broken connection are waited out: how long, by whom together, how often, and what is said at the end.
Read against a local server that answers as the Hub does (``fake_hub``); the clock is the tests' own but where threads meet."""
import email.utils
import logging
import threading
import time
import urllib.error

import pytest

from dmipy_replay.replay import hub
from fake_hub import serving

REPO = "owner/packs"
FILES = {f"d/{i}.txt": f"file {i} ".encode() * 5000 for i in range(8)}


@pytest.fixture
def world(tmp_path, monkeypatch):
    with serving() as (fake, _):
        fake.sha = fake.commit(REPO, FILES, "main")
        fake.no_digest = set(FILES)                              # nothing but the length says that a file is whole
        monkeypatch.setattr(hub, "ENDPOINT", fake.url)
        monkeypatch.setattr(hub, "_VERIFIED", {(REPO, fake.sha)})
        monkeypatch.setattr(hub, "_HOLDS", {})
        monkeypatch.setenv("DMIPY_REPLAY_CACHE", str(tmp_path / "cache"))
        monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
        monkeypatch.delenv("HF_TOKEN", raising=False)
        yield fake


@pytest.fixture
def waits(monkeypatch):
    """The waits asked for; the clock moves by them and by nothing else."""
    clock, asked = [1000.0], []

    def sleep(seconds):
        asked.append(seconds)
        clock[0] += seconds
    monkeypatch.setattr(hub, "_sleep", sleep)
    monkeypatch.setattr(hub, "_now", lambda: clock[0])
    return asked


def answers(*script):
    """A fault for each request in turn, then none."""
    left = list(script)
    return lambda entry: left.pop(0) if left else None


def one(fake):
    root = hub.fetch_tree(REPO, ["d/0.txt"], revision=fake.sha, workers=1)
    with open(f"{root}/d/0.txt", "rb") as f:
        return f.read()


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_a_busy_hub_is_asked_again(world, waits, caplog, status):
    world.fault = answers(None, (status, {}), (status, {}))      # the digests, then the file twice
    with caplog.at_level(logging.WARNING, logger="dmipy_replay.hub"):
        assert one(world) == FILES["d/0.txt"]
    assert len(world.log) == 4 and len(waits) == 2
    assert 2 <= waits[0] <= 2.5 * 1.25 and 4 <= waits[1] <= 5 * 1.25
    said = [r.getMessage() for r in caplog.records]
    assert len(said) == 2 and all(f"HTTP {status}; waiting" in line for line in said) and "(2 of 6)" in said[0]


@pytest.mark.parametrize("headers, wait", [
    ({"Retry-After": "7"}, 7), ({"Retry-After": "0"}, 1), ({"Retry-After": "3600"}, 120),
    ({"RateLimit": '"resolvers";r=0;t=94'}, 94), ({"RateLimit": '"api";r=12;t=94'}, 2), ({"RateLimit": '"api";r=0;t=94', "Retry-After": "30"}, 30),
    ({"Retry-After": "soon"}, 2)])
def test_the_wait_is_the_one_the_answer_states(world, waits, headers, wait):
    world.fault = answers(None, (429, headers))
    assert one(world) == FILES["d/0.txt"]
    assert len(waits) == 1 and wait <= waits[0] <= wait * 1.25 + 2 * (wait > 2) + 0.7


def test_a_date_to_come_back_at_is_read(world, waits):
    world.fault = answers(None, (503, {"Retry-After": email.utils.formatdate(time.time() + 40, usegmt=True)}))
    assert one(world) == FILES["d/0.txt"]
    assert 37 <= waits[0] <= 43


@pytest.mark.parametrize("status, sort", [(401, hub.PrivateOrMissing), (403, hub.PrivateOrMissing), (404, hub.NoSuchFile), (418, urllib.error.HTTPError)])
def test_a_final_answer_is_told_at_once(world, waits, status, sort):
    world.fault = answers(None, (status, {}))
    with pytest.raises(sort):
        one(world)
    assert len(world.log) == 2 and waits == []


def test_a_file_that_breaks_off_is_begun_again_and_never_kept_as_whole(world, waits, tmp_path):
    world.fault = answers(None, "cut", "cut")
    assert one(world) == FILES["d/0.txt"] and len(world.log) == 4
    world.fault = lambda entry: "cut" if entry["segs"][-1] == "1.txt" else None
    with pytest.raises(hub.HubBusy, match="the connection broke, IncompleteRead on each of 6 attempts"):
        hub.fetch_tree(REPO, ["d/1.txt"], revision=world.sha, workers=1)
    assert [p.name for p in (tmp_path / "cache").rglob("*") if p.is_file() and p.suffix != ".json"] == ["0.txt"]


@pytest.mark.parametrize("cut", ["api", "digests"])
def test_a_listing_that_breaks_off_is_read_again(world, waits, monkeypatch, cut):
    monkeypatch.setattr(hub, "_VERIFIED", set())
    left = [cut]
    world.fault = lambda entry: "cut" if left and ("blobs" in entry["path"]) == (cut == "digests") and left.pop() else None
    hub.fetch_tree(REPO, ["d/0.txt"], workers=1)
    assert left == [] and len(waits) == 1


def test_at_the_end_the_refusal_names_the_token_and_not_the_signature(world, waits):
    world.fault = lambda entry: (429, {"Retry-After": "90"})
    with pytest.raises(hub.HubBusy, match=r"HTTP 429 on each of 6 attempts\..*HF_TOKEN raises the limit.*none was found") as refused:
        hub._get(f"{world.url}/blob/x?Signature=secret")
    assert "secret" not in str(refused.value) and len(world.log) == hub.TRIES and len(waits) == hub.TRIES - 1
    world.fault = lambda entry: (503, {})
    with pytest.raises(hub.HubBusy) as refused:
        hub._get(f"{world.url}/blob/x")
    assert "HF_TOKEN" not in str(refused.value)


def test_a_refused_connection_is_told_at_once(world, waits, monkeypatch):
    world.stop()
    with pytest.raises(urllib.error.URLError):
        hub._get(f"{world.url}/blob/x")
    assert waits == []
    world.start()


def test_eight_workers_wait_together(world, caplog):
    """The Hub is shut for a second from its first refusal: nobody asks again before it opens, and one line is said."""
    lock, shut = threading.Lock(), {}

    def fault(entry):
        if "blobs" in entry["path"]:
            return None
        with lock:
            now = time.monotonic()
            shut.setdefault("until", now + 1.0)
            if now < shut["until"]:
                shut["refused"] = shut.get("refused", 0) + 1  # lab: fallback-ok a counter begins at nought
                return 429, {"Retry-After": "1.2"}
        return None
    world.fault = fault
    with caplog.at_level(logging.WARNING, logger="dmipy_replay.hub"):
        root = hub.fetch_tree(REPO, list(FILES), revision=world.sha)
    for name, body in FILES.items():
        with open(f"{root}/{name}", "rb") as f:
            assert f.read() == body
    assert 1 <= shut["refused"] <= 8 and len(world.log) == 1 + shut["refused"] + 8
    assert len(caplog.records) == 1
