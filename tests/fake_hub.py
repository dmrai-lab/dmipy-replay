"""A small local server that answers as the Hugging Face Hub does, for the tests of a pack's address: the revision
lookup (``/api/datasets/<owner>/<name>/revision/<revision>``), ``/datasets/<owner>/<name>/resolve/<revision>/<path>``
with the commit in ``X-Repo-Commit``, ranges, HEAD, 401 for a dataset that is private or absent (the Hub says the same
for both), 404 with ``X-Error-Code`` for an unknown revision and for a missing file, and redirects to a second host.
Every request is logged. Nothing of the reader is replaced: the reader is pointed at it through ``hub.ENDPOINT``."""
import contextlib
import hashlib
import json
import http.server
import threading
import urllib.parse
from pathlib import Path


def files_of(directory, prefix=""):
    """``{path: bytes}`` of every file under ``directory``, at ``prefix/<relative path>``."""
    root = Path(directory)
    return {(f"{prefix}/" if prefix else "") + p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(root.rglob("*")) if p.is_file()}


class FakeHub:
    def __init__(self, repos=None):
        self.repos = {} if repos is None else repos        # repo -> {"commits": {sha: {path: bytes}}, "refs": {name: sha}, ...}
        self.log = []
        self.redirect_to = None        # another FakeHub: resolve answers 302 to its /blob/ (a CDN on another host)
        self.redirect_self = False     # resolve answers 302 to this host's /blob/ (the Hub's own redirect)
        self.on_request = None         # called with the log entry before the answer is sent
        self.commit_header = None      # a commit to state in X-Repo-Commit instead of the true one
        self.fault = None              # called with the log entry: None, (status, headers) to answer in its place, or "cut" (half a body)
        self.no_digest = set()         # paths the Hub lists without a sha256 (as for small text files)
        self.url = None
        self._srv = None

    # ---- the data
    def commit(self, repo, files, *refs, private=False, token=None):
        """A commit of ``files`` in ``repo`` (made when absent), named by its sha and by each of ``refs`` (a branch or a tag)."""
        r = self.repos.setdefault(repo, {"commits": {}, "refs": {}, "private": private, "token": token})
        sha = hashlib.sha1(repr(sorted((k, hashlib.sha256(v).hexdigest()) for k, v in files.items())).encode()).hexdigest()
        r["commits"][sha] = dict(files)
        for ref in refs:
            r["refs"][ref] = sha
        return sha

    def move(self, repo, ref, sha):
        self.repos[repo]["refs"][ref] = sha

    def siblings(self, repo, sha):
        """The files of a commit as the Hub lists them with ``?blobs=true``: a file that is not small text carries its
        sha256 under ``lfs``; ``self.no_digest`` is a set of paths that never do."""
        out = []
        for path, data in sorted(self.repos[repo]["commits"][sha].items()):
            row = {"rfilename": path, "size": len(data)}
            if not path.endswith((".json", ".md")) and path not in self.no_digest:
                row["lfs"] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
            out.append(row)
        return out

    def requests(self, kind=None):
        return [e for e in self.log if kind is None or e["kind"] == kind]

    # ---- the server
    def _handler(self):
        hub = self

        class H(http.server.BaseHTTPRequestHandler):
            cut = False

            def log_message(self, *a):
                pass

            def do_HEAD(self):
                self.handle_request(head=True)

            def do_GET(self):
                self.handle_request(head=False)

            def reply(self, code, body=b"", headers=None, head=False):
                self.send_response(code)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if not head:
                    self.wfile.write(body[:len(body) // 2] if self.cut else body)
                self.close_connection = True

            def refuse(self, code, error, head):
                self.reply(code, error.encode(), {"X-Error-Code": error}, head)

            def allowed(self, repo):
                r = hub.repos.get(repo)
                if r is None:
                    return False
                return not r["private"] or self.headers.get("Authorization") == f"Bearer {r['token']}"

            def handle_request(self, head):
                segs = [urllib.parse.unquote(s) for s in urllib.parse.urlsplit(self.path).path.split("/")[1:]]
                entry = dict(method=self.command, path=self.path, auth=self.headers.get("Authorization"),
                             range=self.headers.get("Range"), kind="other", segs=segs)
                hub.log.append(entry)
                fault = hub.fault(entry) if hub.fault else None
                self.cut = fault == "cut"
                if fault and not self.cut:
                    return self.reply(fault[0], b"busy", fault[1], head)
                if segs[:2] == ["api", "datasets"] and len(segs) == 6 and segs[4] == "revision":
                    entry["kind"] = "api"
                    repo = f"{segs[2]}/{segs[3]}"
                    if not self.allowed(repo):
                        answer = (401, "RepoNotFound")          # a private dataset and an absent one are told alike
                    else:
                        sha = self.lookup(repo, segs[5])
                        answer = (404, "RevisionNotFound") if sha is None else (200, sha)
                    if hub.on_request:
                        hub.on_request(entry)
                    if answer[0] != 200:
                        return self.refuse(*answer, head)
                    if self.blobs_asked():
                        entry["kind"] = "digests"
                        body = {"sha": answer[1], "siblings": hub.siblings(repo, answer[1])}
                    else:
                        body = {"sha": answer[1]}
                    return self.reply(200, json.dumps(body).encode(), {"Content-Type": "application/json"}, head)
                if segs[:1] == ["datasets"] and len(segs) >= 6 and segs[3] == "resolve":
                    entry["kind"] = "resolve"
                    repo = f"{segs[1]}/{segs[2]}"
                    if not self.allowed(repo):
                        return self.refuse(401, "RepoNotFound", head)
                    sha = self.lookup(repo, segs[4])
                    path = "/".join(segs[5:])
                    if sha is None:
                        return self.refuse(404, "RevisionNotFound", head)
                    if path not in hub.repos[repo]["commits"][sha]:
                        return self.refuse(404, "EntryNotFound", head)
                    if hub.on_request:
                        hub.on_request(entry)
                    stated = hub.commit_header or sha
                    target = hub.redirect_to.url if hub.redirect_to else hub.url if hub.redirect_self else None
                    if target:
                        loc = f"{target}/blob/{repo}/{sha}/{urllib.parse.quote(path)}"
                        return self.reply(302, b"", {"Location": loc, "X-Repo-Commit": stated}, head)
                    return self.send_file(hub.repos[repo]["commits"][sha][path], head, {"X-Repo-Commit": stated})
                if segs[:1] == ["blob"] and len(segs) >= 5:
                    entry["kind"] = "blob"
                    repo = f"{segs[1]}/{segs[2]}"
                    data = hub.repos.get(repo, {}).get("commits", {}).get(segs[3], {}).get("/".join(segs[4:]))
                    if data is None:
                        return self.refuse(404, "EntryNotFound", head)
                    return self.send_file(data, head, {})
                self.reply(404, b"", {}, head)

            def blobs_asked(self):
                return "blobs=true" in urllib.parse.urlsplit(self.path).query.split("&")

            def lookup(self, repo, name):
                r = hub.repos[repo]
                if name in r["refs"]:
                    return r["refs"][name]
                return name if name in r["commits"] else None

            def send_file(self, data, head, headers):
                rng = self.headers.get("Range")
                if rng and not head:
                    a, _, b = rng.split("=", 1)[1].partition("-")
                    a, b = int(a), min(int(b), len(data) - 1)
                    return self.reply(206, data[a:b + 1], {**headers, "Content-Range": f"bytes {a}-{b}/{len(data)}"})
                self.reply(200, data, headers, head)
        return H

    def start(self):
        self._srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        threading.Thread(target=self._srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.url = f"http://127.0.0.1:{self._srv.server_address[1]}"
        return self

    def stop(self):
        self._srv.shutdown()
        self._srv.server_close()


@contextlib.contextmanager
def serving(repos=None):
    """A started :class:`FakeHub` and a second one over the same repositories (a CDN on another host)."""
    hubs = FakeHub(repos).start()
    cdn = FakeHub(hubs.repos).start()
    try:
        yield hubs, cdn
    finally:
        hubs.stop()
        cdn.stop()
