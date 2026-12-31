"""Packs on the Hugging Face Hub, read with the standard library: ``hf://owner/name[@revision]/path/to/pack.rpk``.

An address names a dataset, optionally the revision of it (a commit sha, a tag or a branch; a branch name with a slash
is written percent-encoded, ``feature%2Fx``, as the Hub client does) and a path; without ``@`` it is the dataset's
``main``. One parser (:func:`parse_address`) serves every route that takes an address, and one step (:func:`pin`) turns
it into the FULL commit sha it names, once per open: every file of one open is then asked for by that sha, so a branch
that moves between two requests cannot mix two commits (the Hub's ``X-Repo-Commit`` header, when an answer carries
one, is checked against it). The pinned address, ``hf://owner/name@<sha>/path``, reopens exactly what was read.

A dataset holds its packs and a ``manifest.json`` (``{"schema": "substratecommons/1", "packs": [row, ...]}``, one row
per pack: its path, sha256, bytes, licence, band, floor). The cache is keyed by the commit sha: a whole pack is
downloaded once and its sha256 checked against its row, and a pack whose sha is cached needs no network;
:func:`fetch_windows` reads only a pack's leading storage windows (RPK.md 4.3) by HTTP byte range. A file is kept
by its CONTENT where the Hub states a sha256 for it (every large file): one copy under that digest, linked from each
revision's folder, checked against the digest once when it arrives and refused by name when it differs; the digests
of a revision are one small request, kept beside the cache. Files the Hub states no sha256 for (small text files, the
manifest) are kept by revision, as before. See :mod:`dmipy_replay.replay.hub_cache` for the limit and the commands.
A token is read
from ``HF_TOKEN``, then the Hub client's own token file, when present, and is sent only to the Hub's own host (never
across a redirect to another); public datasets need none.

A busy Hub (HTTP 429, 500, 502, 503, 504) and a connection that breaks are tried again, :data:`TRIES` times in all. The wait
is what the answer states, else 2, 4, 8 ... seconds; all requests to that host wait together, and one line in the log says
so. A name that does not resolve and a refused connection are told at once.
"""
import email.utils
import hashlib
import http.client
import json
import logging
import os
import random
import re
import shutil
import ssl
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

import numpy as np

from . import hub_cache
from .container import loads_header, parse_header, tensor_of, read_safetensors, write_safetensors
from .terms import source_license, walk_license

ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
MANIFEST = "manifest.json"
TIMEOUT_S = 60
#: how often one request is made before it is given up, and the longest wait between two of them (s)
TRIES, LONGEST_WAIT_S = 6, 120
_LOG = logging.getLogger("dmipy_replay.hub")

__all__ = ["fetch", "fetch_windows", "fetch_tree", "manifest", "packs", "parse_address", "parse_uri", "pin", "Pinned",
           "is_hub_uri", "revision_of", "cache_dir", "HubError", "UnknownRevision", "NoSuchFile", "PrivateOrMissing", "HubBusy"]

_SHA = re.compile(r"[0-9a-f]{40}")
_SAFE_DIR = re.compile(r"[A-Za-z0-9._-]+")


# ------------------------------- the refusals -------------------------------
class HubError(ValueError):
    """A Hub address that cannot be read; the three subclasses are the three different answers. ``address`` is what
    could not be read, ``reason`` what the Hub said of it."""

    def __init__(self, address, reason=None):
        self.address, self.reason = address, reason
        super().__init__(address if reason is None else f"{address}: {reason}")


class UnknownRevision(HubError):
    """The dataset exists and has no such branch, tag or commit."""


class NoSuchFile(HubError):
    """The dataset has the revision and the revision has no such file."""


class PrivateOrMissing(HubError):
    """The Hub answers a private dataset and one that does not exist the same way."""


class HubBusy(HubError):
    """The Hub asked to come back later, failed, or broke the connection on each of :data:`TRIES` attempts."""


@dataclass(frozen=True)
class Pinned:
    """What an open was read at: the repository, the path and the FULL commit sha. ``uri`` (also ``str(pinned)``) is the
    address that reopens exactly it."""
    repo: str
    sha: str
    path: str

    @property
    def uri(self):
        return f"hf://{self.repo}@{self.sha}/{self.path}"

    def __str__(self):
        return self.uri


# ------------------------------- URIs -------------------------------
def is_hub_uri(x):
    """Whether ``x`` names a file on the hub (``hf://owner/name[@revision]/path``)."""
    return isinstance(x, str) and x.startswith("hf://")


def _name_revision(spec, whole):
    """``name`` or ``name@revision`` -> ``(name, revision or None)``; the revision is percent-decoded."""
    name, at, rev = spec.partition("@")
    if not name or (at and (not rev or "@" in rev)):
        raise ValueError(f"{whole!r}: a revision is written name@REVISION, once, and not empty "
                         "(a branch name with a slash is percent-encoded: feature%2Fx)")
    return name, (urllib.parse.unquote(rev) if at else None)


def parse_address(uri):
    """``hf://owner/name[@revision]/path/to/file`` -> ``("owner/name", revision or None, "path/to/file")``: the one
    parser of every route that takes an address. Anything else is refused."""
    if not is_hub_uri(uri):
        raise ValueError(f"not a hub URI: {uri!r} (expected hf://owner/name[@revision]/path/to/file.rpk)")
    parts = uri[len("hf://"):].split("/", 2)
    if len(parts) < 3 or not all(parts):
        raise ValueError(f"a hub URI names a repository and a file, hf://owner/name[@revision]/path/to/file.rpk: {uri!r}")
    owner, name, path = parts
    if "@" in owner:
        raise ValueError(f"{uri!r}: the revision follows the dataset's name, hf://owner/name@REVISION/path")
    name, rev = _name_revision(name, uri)
    return f"{owner}/{name}", rev, path


def parse_uri(uri):
    """:func:`parse_address` without the revision, refused where the address states one: a caller of this takes a
    repository and a path only, and must not drop an ``@`` unread."""
    repo, rev, path = parse_address(uri)
    if rev is not None:
        raise ValueError(f"{uri}: this reads no revision (use parse_address for hf://owner/name@REVISION/path)")
    return repo, path


def _split_repo(spec):
    """``owner/name`` or ``owner/name@revision`` (the repository argument of :func:`manifest` and :func:`fetch_tree`)
    -> ``("owner/name", revision or None)``; the address parser's rule for the revision."""
    owner, sep, rest = spec.partition("/")
    if not owner or not sep or not rest or "/" in rest or "@" in owner:
        raise ValueError(f"a dataset is owner/name[@revision]: {spec!r}")
    name, rev = _name_revision(rest, spec)
    return f"{owner}/{name}", rev


def _reconcile(where, stated, given):
    """The revision an address and a ``revision=`` argument agree on: one stated, or the same one twice; two that differ
    are refused by name."""
    if given is not None and not isinstance(given, str):
        raise TypeError(f"revision= is a string (a commit sha, a tag or a branch), not {type(given).__name__}")
    if given == "":
        raise ValueError(f"{where}: revision= is empty; leave it out for main")
    if stated is not None and given is not None and stated != given:
        raise ValueError(f"{where}: the address states revision {stated!r} and revision={given!r} was also given; "
                         "state one revision, not two")
    return stated if stated is not None else given


def cache_dir():
    """Where packs are cached: ``$DMIPY_REPLAY_CACHE``, else ``~/.cache/dmipy-replay``."""
    d = os.environ.get("DMIPY_REPLAY_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "dmipy-replay")
    os.makedirs(d, exist_ok=True)
    return d


# ------------------------------- HTTP -------------------------------
def _token_found():
    """``(token or None, where it was read from or None)``: ``HF_TOKEN``, then the Hub client's token file."""
    tok = os.environ.get("HF_TOKEN")
    if tok and tok.strip():
        return tok.strip(), "HF_TOKEN"
    path = _token_file()
    try:
        with open(path) as f:
            tok = f.read().strip()
    except OSError:
        return None, None
    return (tok, path) if tok else (None, None)


def _token_file():
    home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    return os.path.join(home, "token")


def _token():
    return _token_found()[0]


def _token_sentence():
    """Where a token is read from and whether one was found; never the token or any part of it."""
    _, source = _token_found()
    found = f"one was found, in {source}, and sent to the Hub" if source else "none was found"
    return f"A token is read from HF_TOKEN, then from the Hub client's token file ({_token_file()}); {found}."


def _origin(url):
    u = urllib.parse.urlsplit(url)
    return u.scheme, (u.hostname or "").lower(), u.port or {"https": 443, "http": 80}.get(u.scheme)


def _is_hub_host(url):
    return _origin(url) == _origin(ENDPOINT)


class _Redirect(urllib.request.HTTPRedirectHandler):
    """Follows a redirect without the token unless it stays on the Hub's own host (urllib would copy every header)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and not _is_hub_host(newurl):
            for held in (new.headers, new.unredirected_hdrs):
                for key in [k for k in held if k.lower() == "authorization"]:
                    del held[key]
        return new


_OPENER = urllib.request.build_opener(_Redirect())


# ------------------------------- trying again -------------------------------
_BUSY = frozenset({429, 500, 502, 503, 504})
_BROKEN = (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError, http.client.IncompleteRead,
           ssl.SSLEOFError, ssl.SSLZeroReturnError)
_sleep, _now = time.sleep, time.monotonic
_HOLDS: dict[tuple, tuple[float, float]] = {}        # host -> (when the wait was set, when it ends): one for every thread
_HOLDS_LOCK = threading.Lock()


def _stated_wait(headers):
    """The seconds an answer asks to wait: ``Retry-After`` (seconds, or a date), else the Hub's own ``RateLimit``
    (``"resolvers";r=0;t=134``: nothing left, 134 s to the next window); None where it states neither."""
    after = (headers.get("Retry-After") or "").strip() if headers is not None else ""
    if after:
        if re.fullmatch(r"\d+(\.\d+)?", after):
            return float(after)
        try:
            return max(0.0, email.utils.parsedate_to_datetime(after).timestamp() - time.time())
        except (TypeError, ValueError):
            pass
    limit = (headers.get("RateLimit") or "") if headers is not None else ""
    waits = [float(m[1]) for m in re.finditer(r";\s*r=0\s*;\s*t=(\d+)", limit)]
    return max(waits) if waits else None


def _why_again(error):
    """``(why, the wait the answer states or None)`` of a failure worth another try, or None for one that is final."""
    if isinstance(error, urllib.error.HTTPError):
        return (f"HTTP {error.code}", _stated_wait(error.headers)) if error.code in _BUSY else None
    cause = error.reason if isinstance(error, urllib.error.URLError) else error
    return (f"the connection broke, {type(cause).__name__}", None) if isinstance(cause, _BROKEN) else None


def _plain(url):
    """``url`` without its query: a redirect's may carry a signature, which belongs in no message."""
    return urllib.parse.urlsplit(url)._replace(query="", fragment="").geturl()


def _wait_out(host):
    """Wait while ``host`` is on hold; the threads that waited for one hold go on a little apart."""
    while (left := _HOLDS.get(host, (0.0, float("-inf")))[1] - _now()) > 0:
        _sleep(left + random.uniform(0, min(2.0, left / 4)))


def _hold(host, began, seconds, why, attempt):
    """Put ``host`` on hold for ``seconds``. A request that began before the present hold was set brings no news: it waits that one out."""
    with _HOLDS_LOCK:
        now = _now()
        set_at, until = _HOLDS.get(host, (float("-inf"), float("-inf")))
        if began < set_at and until > now:
            return
        _HOLDS[host] = now, now + seconds
    _LOG.warning("%s: %s; waiting %.0f s, then trying again (%d of %d)", host[1], why, seconds, attempt + 2, TRIES)


def _persevere(once, url):
    """``once()``, made again after a wait when the server is busy or the connection breaks."""
    host = _origin(url)
    for attempt in range(TRIES):
        _wait_out(host)
        began = _now()
        try:
            return once()
        except (OSError, http.client.IncompleteRead) as error:
            again = _why_again(error)
            if again is None:
                raise
            why, stated = again
            limited = isinstance(error, urllib.error.HTTPError) and error.code == 429
            if isinstance(error, urllib.error.HTTPError):
                error.close()
        if attempt + 1 < TRIES:
            wait = 2.0 ** (attempt + 1) * random.uniform(1, 1.25) if stated is None else stated
            _hold(host, began, min(max(wait, 1.0), LONGEST_WAIT_S), why, attempt)
    advice = (" The Hub allows fewer requests without a token: a free account's token in HF_TOKEN raises the limit. "
              + _token_sentence()) if limited else ""
    raise HubBusy(_plain(url), f"{why} on each of {TRIES} attempts.{advice}")


def _urlopen(request):
    return _OPENER.open(request, timeout=TIMEOUT_S)


def _open(url, *, headers=None, method=None, commit=None):
    """An open response for ``url``. The token goes only with a request to the Hub's own host; ``commit`` is the sha the
    caller pinned: an answer from the Hub that states another commit (``X-Repo-Commit``) is refused, never mixed in."""
    h = {"User-Agent": "dmipy-replay", **(headers or {})}
    if _is_hub_host(url):
        tok = _token()
        if tok:
            h["Authorization"] = f"Bearer {tok}"
    r = _persevere(lambda: _urlopen(urllib.request.Request(url, headers=h, method=method)), url)
    got = getattr(r, "headers", None) and r.headers.get("X-Repo-Commit")
    if commit and got and got != commit:
        r.close()
        raise HubError(f"{url}: the Hub answered from commit {got}, the open is pinned to {commit}; "
                       "a branch moved between two requests of one open, and the two are not mixed")
    return r


def _pieces(r):
    """The body of an open response in pieces; one that ends before the length it stated is a broken connection."""
    stated = getattr(r, "headers", None) and r.headers.get("Content-Length")
    got = 0
    for piece in iter(lambda: r.read(1 << 24), b""):
        got += len(piece)
        yield piece
    if stated is not None and got < int(stated):
        raise http.client.IncompleteRead(b"", int(stated) - got)


def _body(url, **how):
    """``(body, status)`` of ``url``, whole; read again when the connection breaks on the way."""
    def once():
        with _open(url, **how) as r:
            return b"".join(_pieces(r)), r.status
    return _persevere(once, url)


def _address(repo, revision, path=None):
    rev = f"@{urllib.parse.quote(revision, safe='')}" if revision else ""
    return f"hf://{repo}{rev}" + (f"/{path}" if path else "")


def _refused(e, repo, revision, path, stage):
    """The refusal for an ``HTTPError`` of the Hub, named by the address; the error itself when it is none of the three.
    ``stage`` is ``"revision"`` (the revision lookup) or ``"file"`` (a read at a resolved commit)."""
    if not isinstance(e, urllib.error.HTTPError):
        return e
    code = (e.headers.get("X-Error-Code") if e.headers is not None else None) or ""
    addr = _address(repo, revision, path)
    if e.code in (401, 403) or code == "RepoNotFound":
        return PrivateOrMissing(
            addr, f"the Hub answers HTTP {e.code} both for a dataset that is private and for one that does not exist, "
                  f"and says which of the two it is to nobody; check the owner and name {repo!r}, and for a private "
                  f"dataset give a token. {_token_sentence()}")
    if e.code == 404 and (code == "RevisionNotFound" or (stage == "revision" and code != "EntryNotFound")):
        return UnknownRevision(addr, f"the dataset {repo} has no revision {revision!r} (neither a branch, a tag nor "
                                     "a commit sha of it); nothing was read or cached")
    if e.code == 404:
        return NoSuchFile(addr, f"the dataset {repo} exists at commit {revision}, and that commit has no file {path!r}")
    return e


def _get(url, *, byte_range=None, where=None):
    """The body of ``url`` (bytes), or bytes ``[start, end]`` of it; a server that ignores the Range header and answers
    with the whole body is sliced to the same bytes rather than trusted as the range. ``where`` is the
    :class:`Pinned` the read belongs to: its refusals are named by it and its commit is checked."""
    headers = {}
    if byte_range is not None:
        headers["Range"] = f"bytes={int(byte_range[0])}-{int(byte_range[1])}"
    try:
        body, status = _body(url, headers=headers, commit=where.sha if where else None)
    except urllib.error.HTTPError as e:
        if where is None:
            raise
        raise _refused(e, where.repo, where.sha, where.path, "file") from None
    if byte_range is not None and status != 206:
        body = body[int(byte_range[0]):int(byte_range[1]) + 1]
    return body


def _resolve_url(repo, path, revision):
    return f"{ENDPOINT}/datasets/{repo}/resolve/{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(path)}"


def revision_of(repo, revision=None):
    """The FULL commit sha a dataset's ``revision`` (a branch, a tag or a sha; ``main`` when None) names now. ``repo`` may
    be ``owner/name@revision``. An unknown revision, and a dataset that is private or absent, are refused by name."""
    repo, stated = _split_repo(repo)
    revision = _reconcile(repo, stated, revision) or "main"
    try:
        sha = json.loads(_body(f"{ENDPOINT}/api/datasets/{repo}/revision/{urllib.parse.quote(revision, safe='')}")[0])["sha"]
    except urllib.error.HTTPError as e:
        raise _refused(e, repo, revision, None, "revision") from None
    if _SHA.fullmatch(revision) and sha != revision:
        raise UnknownRevision(_address(repo, revision), f"the Hub resolves it to {sha}, not to itself")
    if not _SAFE_DIR.fullmatch(sha):
        raise HubError(_address(repo, revision), f"the Hub named a commit {sha!r} that is not a sha")
    _VERIFIED.add((repo, sha))
    return sha


_VERIFIED: set[tuple[str, str]] = set()        # (repo, sha) pairs the Hub has resolved in this process: a commit never changes


def _sha_known(repo, sha):
    """Whether ``sha`` is a full commit sha of ``repo`` that needs no lookup: the Hub resolved it in this process, or
    it is in the cache (a commit is only ever put there after the Hub resolved it)."""
    if (repo, sha) in _VERIFIED:
        return True
    owner, name = repo.split("/", 1)
    return bool(_SHA.fullmatch(sha)) and os.path.isdir(os.path.join(cache_dir(), f"datasets--{owner}--{name}", sha))


def _resolved(repo, rev, path=None):
    """The commit sha of ``rev`` in ``repo``: a known full sha as it is, anything else looked up once; a refusal of the
    lookup names the whole address, the path included."""
    if rev is not None and _sha_known(repo, rev):
        return rev
    try:
        return revision_of(repo, rev)
    except HubError as e:
        if path is None or not e.reason or not e.address.startswith(_address(repo, rev)):
            raise
        raise type(e)(_address(repo, rev, path), e.reason) from None


def _pin_repo(repo, revision):
    """``(repo, sha)`` for ``owner/name[@revision]`` and a ``revision=`` argument: a known full sha is taken as it is,
    anything else is resolved once."""
    repo, stated = _split_repo(repo)
    return repo, _resolved(repo, _reconcile(repo, stated, revision))


def pin(uri, revision=None):
    """``hf://owner/name[@revision]/path`` and a ``revision=`` argument -> the :class:`Pinned` they name: the revision
    resolved to its commit sha once. Two revisions that differ are refused by name; a sha that is cached needs no
    network."""
    repo, stated, path = parse_address(uri)
    return Pinned(repo, _resolved(repo, _reconcile(uri, stated, revision), path), path)


def _download(url, dest, *, where=None, sha256=None):
    """``url`` into ``dest``, written beside it and renamed into place. With ``sha256`` the digest is computed on the way
    and checked before the rename: a file that differs is refused by name and not kept. A file that breaks off on the way is
    begun again, and never kept as whole."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=os.path.dirname(dest), prefix=hub_cache.TMP, delete=False)
    def once():
        tmp.seek(0)
        tmp.truncate()
        h = hashlib.sha256()
        with _open(url, commit=where.sha if where else None) as r:
            for piece in _pieces(r):
                h.update(piece)
                tmp.write(piece)
        return h.hexdigest()

    try:
        try:
            digest = _persevere(once, url)
        except urllib.error.HTTPError as e:
            if where is None:
                raise
            raise _refused(e, where.repo, where.sha, where.path, "file") from None
        tmp.close()
        if sha256 is not None and digest != sha256:
            raise ValueError(f"{where.uri if where else url}: the file's sha256 is {digest}, the Hub states "
                             f"{sha256}; refusing to load it (nothing was kept)")
        os.replace(tmp.name, dest)
    finally:
        tmp.close()
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _cached(repo, revision, path, suffix=""):
    """The cache path of ``path`` at commit ``revision``; nothing is created until a file is stored there."""
    if not _SAFE_DIR.fullmatch(revision):
        raise HubError(f"{revision!r} is not a commit sha; the cache is keyed by the commit")
    owner, name = repo.split("/", 1)
    return os.path.join(cache_dir(), f"datasets--{owner}--{name}", revision, path.replace("/", "__") + suffix)


# ------------------------------- the content store -------------------------------
_DIGEST = re.compile(r"[0-9a-f]{64}")
DIGESTS = ".digests.json"


def _digests(repo, sha):
    """``{path: sha256}`` of the files the Hub states a sha256 for at commit ``sha`` (the files it keeps as LFS objects;
    a small text file has none and is absent). One request per revision, kept in the revision's folder: a revision
    whose table is there needs no network."""
    local = _cached(repo, sha, DIGESTS)
    if os.path.isfile(local):
        with open(local) as f:
            return json.load(f)
    try:
        body = json.loads(_body(f"{ENDPOINT}/api/datasets/{repo}/revision/{urllib.parse.quote(sha, safe='')}?blobs=true", commit=sha)[0])
    except urllib.error.HTTPError as e:
        raise _refused(e, repo, sha, None, "revision") from None
    if body.get("sha") != sha:
        raise HubError(_address(repo, sha), f"the Hub answered for commit {body.get('sha')!r}, not for {sha}")
    table = {}
    for f in body.get("siblings") or []:
        d = ((f.get("lfs") or {}).get("sha256") or "").lower()
        if _DIGEST.fullmatch(d):
            table[f["rfilename"]] = d
    os.makedirs(os.path.dirname(local), exist_ok=True)
    tmp = tempfile.NamedTemporaryFile("w", dir=os.path.dirname(local), prefix=hub_cache.TMP, delete=False)
    with tmp:
        json.dump(table, tmp)
    os.replace(tmp.name, local)
    return table


def _link(blob, local):
    """``local`` -> ``blob``, made beside and renamed into place (a symbolic link, else a hard link, else a copy)."""
    os.makedirs(os.path.dirname(local), exist_ok=True)
    tmp = os.path.join(os.path.dirname(local), f"{hub_cache.TMP}{os.getpid()}-{threading.get_ident()}-{os.path.basename(local)}")
    for make in (os.symlink, os.link, shutil.copyfile):
        try:
            if os.path.lexists(tmp):
                os.unlink(tmp)
            make(os.path.abspath(blob), tmp)
            break
        except OSError:
            continue
    else:
        raise HubError(local, "could not link or copy the stored file into place")
    os.replace(tmp, local)


def _obtain(where, local):
    """Put the file ``where`` names at ``local``. Found there (a link, or a file an older version wrote): nothing to do
    and no network. Else, a file the Hub states a sha256 for is looked up in the content store by it and downloaded only
    when absent, checked on arrival; one it states none for is downloaded to ``local`` by revision. Returns the sha256
    the file was checked against, or ``None`` for a file kept by revision; ``False`` when nothing had to be fetched."""
    if os.path.isfile(local):
        if os.path.islink(local):               # a link into the store: read now, and held by this process
            hub_cache.use(os.path.realpath(local))
        return False
    digest = _digests(where.repo, where.sha).get(where.path)
    if digest is None:
        _download(_resolve_url(where.repo, where.path, where.sha), local, where=where)
        return None
    root = cache_dir()
    blob = hub_cache.blob_path(root, digest)
    if not os.path.isfile(blob):
        _download(_resolve_url(where.repo, where.path, where.sha), blob, where=where, sha256=digest)
    _link(blob, local)
    hub_cache.use(blob)
    hub_cache.prune(root=root)
    return digest


# ------------------------------- the manifest -------------------------------
def _manifest_at(repo, sha):
    local = _cached(repo, sha, MANIFEST)
    if not os.path.isfile(local):
        try:
            _obtain(Pinned(repo, sha, MANIFEST), local)
        except NoSuchFile:
            return None
    with open(local) as f:
        return loads_header(f.read())


def manifest(repo, *, revision=None):
    """A dataset's ``manifest.json`` at ``revision`` (``repo`` may be ``owner/name@revision``), or ``None`` when it has none."""
    repo, sha = _pin_repo(repo, revision)
    return _manifest_at(repo, sha)


def packs(repo, *, revision=None):
    """The packs a dataset lists: its manifest's rows, each with the address it loads by under ``uri``, pinned to the
    commit the manifest was read at (``hf://owner/name@<sha>/path``). ``license`` is the walk's, ``source_license`` its shape's."""
    repo, sha = _pin_repo(repo, revision)
    m = _manifest_at(repo, sha) or {}
    return [dict(row, uri=Pinned(repo, sha, row["path"]).uri, license=walk_license(row), source_license=source_license(row))
            for row in m.get("packs") or []]


# ------------------------------- whole packs -------------------------------
def _refuse_non_pack(uri, path):
    if not path.endswith(".rpk"):
        raise ValueError(f"{uri}: a pack is a .rpk file; the manifest and the card are not packs")


def fetch_pinned(pinned):
    """The local cache path of a :class:`Pinned` pack: found by its content when the Hub states a sha256 for it (downloaded
    only when no revision brought it before, checked against that digest on arrival), else downloaded once under its
    commit; when downloaded, also checked against the manifest row of that commit when it has one (a mismatch raises).
    A pack already cached needs no network."""
    local = _cached(pinned.repo, pinned.sha, pinned.path)
    got = _obtain(pinned, local)
    if got is not False:                        # fetched just now: the manifest's row is checked as well
        m = _manifest_at(pinned.repo, pinned.sha) or {}
        rows = [r for r in m.get("packs") or [] if r.get("path") == pinned.path]
        if rows and rows[0].get("sha256"):
            got = got or sha256_of(local)
            if got != rows[0]["sha256"]:
                os.unlink(local)
                raise ValueError(f"{pinned.uri}: the file's sha256 is {got}, the manifest says {rows[0]['sha256']}; "
                                 "refusing to load it")
    return local


def fetch(uri, *, revision=None):
    """``hf://owner/name[@revision]/path.rpk`` -> the file's local cache path, its sha256 checked against the dataset's
    manifest at the same commit when the manifest has a row for it (a mismatch raises). Refuses a URI that is not a
    ``.rpk``; ``revision=`` beside an address that states another revision is refused."""
    _refuse_non_pack(uri, parse_address(uri)[2])
    return fetch_pinned(pin(uri, revision))


def _fetch_tree(repo, sha, paths, workers=8):
    from concurrent.futures import ThreadPoolExecutor
    owner, name = repo.split("/", 1)
    root = os.path.join(cache_dir(), f"datasets--{owner}--{name}", sha, "tree")
    _digests(repo, sha)                        # once, before the workers: they would each ask for it

    def one(path):
        local = os.path.join(root, *path.split("/"))
        _obtain(Pinned(repo, sha, path), local)
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        list(ex.map(one, list(paths)))
    return root


def fetch_tree(repo, paths, *, revision=None, workers=8):
    """The files ``paths`` of the dataset ``repo`` (``owner/name`` or ``owner/name@revision``) at ``revision`` (resolved to
    its commit sha once) -> the local directory that holds them at their paths in the repository: each downloaded once
    into the cache under that commit, ``workers`` at a time."""
    repo, sha = _pin_repo(repo, revision)
    return _fetch_tree(repo, sha, paths, workers)


# ------------------------------- windowed load (RPK.md 4.3) -------------------------------
def window_prefix(windows):
    """``windows`` (a ``range`` or a sequence of window indices) as the plain count ``k`` it must be: a prefix
    ``0, 1, ..., k-1``. The walk is continuous (RPK.md 4.3), so a pack cannot serve window 2 without window 1,
    and any other selection is refused by name rather than silently read as a prefix."""
    seq = list(windows)
    if not seq or seq != list(range(len(seq))):
        raise ValueError(f"windows must be a prefix range(k) (0, 1, ..., k-1), the walk being continuous; got {windows!r}")
    return len(seq)


def _coalesce(ranges):
    """Sorted ``(start, end)`` inclusive byte ranges with every adjacent or overlapping pair merged into one."""
    out = []
    for s, e in sorted(ranges):
        if out and s <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _window_tensor_names(names, i, per_window):
    """The tensor names of window ``i``: window 0's are the unprefixed per-window names, window ``i > 0``'s its
    ``s{i}/`` ones. The shared tensors (weights, a static label, the voxel tables) belong to no window and are
    fetched once."""
    if i == 0:
        return sorted(per_window)
    p = f"s{int(i)}/"
    return [n for n in names if n.startswith(p)]


def fetch_windows_from(url, k, local_path, *, revision, _check_header=None, where=None):
    """The windowed read behind :func:`fetch_windows` from a plain resolvable ``url`` (a Hub resolve URL, or a test
    server's): the header by two range requests, the shared tensors and windows ``0..k-1`` by coalesced ranges,
    written as a local pack holding just them. A cached file holding fewer windows is extended in place.
    A reader can supply ``_check_header`` to check a newly fetched header before any tensor ranges move; ``where`` is
    the :class:`Pinned` the read belongs to (its refusals are named by it, its commit checked)."""
    cached_k = cached = None
    if os.path.isfile(local_path):
        cached, hdr = read_safetensors(local_path)
        cached = {k_: np.array(v) for k_, v in cached.items()}
        cached_k = loads_header(hdr.get("rpk") or "{}").get("windows_present")
        if cached_k is not None and int(cached_k) >= k:
            return local_path
    n = int.from_bytes(_get(url, byte_range=(0, 7), where=where), "little")
    _, header = parse_header(_get(url, byte_range=(0, 8 + n - 1), where=where))
    base = 8 + n
    names = [x for x in header if x != "__metadata__"]
    meta = loads_header((header.get("__metadata__") or {}).get("rpk") or "{}")
    n_stated = ((meta.get("walk_params") or {}).get("windows") or {}).get("n")
    if n_stated is None:
        raise ValueError(f"{url}: the pack states no walk_params.windows.n; its storage windows are not countable")
    n_total = int(n_stated)
    if k > n_total:
        raise ValueError(f"{url}: this pack stores {n_total} window(s); windows=range({k}) asks for more than it has")
    from copy import deepcopy
    from .header_columns import references, resolve

    columns = references(meta, header)
    if _check_header is not None and not columns:
        _check_header(meta, names)
    per_window = {x[3:] for x in names if x.startswith("s1/")}
    start = 0 if cached_k is None else int(cached_k)
    wanted = [x for x in names if "/" not in x and x not in per_window] if start == 0 else []
    for i in range(start, k):
        wanted += _window_tensor_names(names, i, per_window)
    spans = {x: (header[x]["data_offsets"][0] + base, header[x]["data_offsets"][1] + base - 1) for x in wanted}
    merged = _coalesce([s for s in spans.values() if s[1] >= s[0]])
    blobs = {r: _get(url, byte_range=r, where=where) for r in merged}
    arrays = dict(cached or {})
    for x, (s, e) in spans.items():
        if e < s:
            arrays[x] = tensor_of(b"", dict(header[x], data_offsets=[0, 0]), x)
            continue
        ms, me = next(r for r in merged if r[0] <= s and e <= r[1])
        entry = dict(header[x], data_offsets=[s - ms, e - ms + 1])
        arrays[x] = tensor_of(blobs[(ms, me)], entry, x)
    if columns:
        restored = deepcopy(meta)
        for name, (parent, key) in references(restored, arrays).items():
            parent[key] = resolve(arrays[name], parent[key])
        if _check_header is not None:
            _check_header(restored, [name for name in names if name not in columns])
    out = dict(meta, windows_present=k)
    prov = dict(out.get("provenance") or {})
    # a part of a file has no sha256 of the whole to be checked against: what is checkable is recorded instead
    prov["hub_window_read"] = dict(revision=revision, windows_present=k, bytes_fetched=int(sum(e - s + 1 for s, e in merged)))
    out["provenance"] = prov
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    write_safetensors(local_path, arrays, {"rpk": json.dumps(out)})
    return local_path


def fetch_windows_pinned(pinned, k, *, _check_header=None):
    """:func:`fetch_windows` for a :class:`Pinned` pack and a window count ``k``."""
    return fetch_windows_from(_resolve_url(pinned.repo, pinned.path, pinned.sha), k,
                              _cached(pinned.repo, pinned.sha, pinned.path, ".windows"), revision=pinned.sha,
                              _check_header=_check_header, where=pinned)


def fetch_windows(uri, windows, *, revision=None, url=None, _check_header=None):
    """``hf://owner/name[@revision]/path.rpk``'s leading windows (RPK.md 4.3) -> the local path of a pack holding just
    them. ``windows`` is a prefix ``range(k)``; a later call for a larger ``k`` fetches only the windows it lacks.
    ``url=`` reads from a plain HTTP server instead of the Hub, under the revision as stated (the tests of the windowed
    read alone)."""
    repo, stated, path = parse_address(uri)
    _refuse_non_pack(uri, path)
    k = window_prefix(windows)
    if url is not None:
        sha = _reconcile(uri, stated, revision) or "main"
        return fetch_windows_from(url, k, _cached(repo, sha, path, ".windows"), revision=sha, _check_header=_check_header)
    return fetch_windows_pinned(pin(uri, revision), k, _check_header=_check_header)
