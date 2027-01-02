"""A kept download address that has expired is asked for anew; a file the Hub itself refuses is refused at once."""
import io
import urllib.error

import pytest

from dmipy_replay.replay import columnar, hub

NAMED = "https://hub.example/part"
BODY = bytes(range(64))


def refusal(url):
    return urllib.error.HTTPError(url, 403, "Forbidden", {}, io.BytesIO())


@pytest.fixture
def source(monkeypatch):
    """A remote source whose Hub address leads to a signed address; ``valid`` holds the signed ones still good."""
    monkeypatch.setattr(columnar.time, "sleep", lambda seconds: pytest.fail("no waiting for an expired address"))
    made = columnar.ColumnSource.__new__(columnar.ColumnSource)
    made.uri, made.remote, made.bytes_read, made.requests, made.workers = "hf://a/b", True, 0, 0, 2
    made.repo, made.prefix, made.revision = "a/b", "", "0" * 40
    made._resolved, made._lock = {}, columnar.threading.Lock()
    made.asked, made.valid, made.signed = [], set(), 0

    def ranged(url, start, length):
        made.asked.append(url)
        if url == NAMED:
            if made.signed is None:
                raise refusal(url)
            made.signed += 1
            url = f"https://cdn.example/{made.signed}"
            made.valid.add(url)
        elif url not in made.valid:
            raise refusal(url)
        return BODY[start:start + length], url

    monkeypatch.setattr(made, "_url", lambda rel: NAMED)
    monkeypatch.setattr(made, "_range", ranged)
    return made


def test_an_expired_address_is_asked_for_anew_and_the_new_one_is_kept(source):
    assert source.read("part", 0, 8) == BODY[:8]
    source.valid.clear()                                          # an hour later
    assert source.read("part", 8, 8) == BODY[8:16]
    assert source.read("part", 16, 8) == BODY[16:24]
    assert source.asked == [NAMED, "https://cdn.example/1", NAMED, "https://cdn.example/2"]


def test_a_file_the_hub_itself_refuses_is_refused_at_once(source):
    source.signed = None
    with pytest.raises(hub.PrivateOrMissing):
        source.read("part", 0, 8)
    assert source.asked == [NAMED]


def test_an_expired_address_of_a_file_since_withdrawn_is_refused_by_name(source):
    source.read("part", 0, 8)
    source.valid.clear()
    source.signed = None
    with pytest.raises(hub.PrivateOrMissing):
        source.read("part", 0, 8)
    assert source.asked == [NAMED, "https://cdn.example/1", NAMED]
