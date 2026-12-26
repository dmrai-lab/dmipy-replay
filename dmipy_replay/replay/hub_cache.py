"""The download cache keeps a file by its content, and may be given a limit.

A file the Hub states a sha256 for (every large file; the Hub stores those as LFS objects) is kept once, under that digest,
in ``<cache>/blobs/<digest>``; each revision's folder (``<cache>/datasets--owner--name/<revision>/...``) holds a link to
it, so two revisions that carry the same file share one copy and a new revision of a dataset downloads only what
changed. Files for which the Hub states no sha256 (small text files such as ``manifest.json``) are kept as before: a
file per revision.

The digests of a revision are learned with one small request per revision and kept beside the cache
(``<revision>/.digests.json``), so a file already known at a pinned revision needs no network at all.

Every stored file is checked against its stated digest once, when it arrives and before it is put in place; a file that
differs is refused by name and not kept. Files are written beside their place and renamed into it, so two processes at
once never read a half file.

Folders that earlier versions wrote (a real file per revision) stay readable: a file found there is used and not
downloaded again. They are counted by :func:`info` and removed by :func:`clear`, never by the limit and never by
themselves.

The limit
---------
``$DMIPY_REPLAY_CACHE_MAX_BYTES`` (or ``max_bytes=`` of :func:`prune`, ``--max-bytes`` of the command line) is a limit in
bytes on the content store; the default is no limit. Over it, the files read least recently leave first (every read
stamps the file's modification time); a file handed out by this process is never removed by it. The limit holds
after each file is stored. Another process's files in use are not known to this one.

Command line (``python -m dmipy_replay.replay.hub_cache``)::

    info [--max-bytes N]    size, files and oldest read of the cache
    clear                   remove every downloaded file (the coupling-table and pose caches are not touched)
"""
import argparse
import os
import shutil
import sys
import threading
import time

LIMIT_ENV = "DMIPY_REPLAY_CACHE_MAX_BYTES"
BLOBS = "blobs"
TMP = ".tmp-"                       # the prefix of a file being written; never read, never counted

__all__ = ["LIMIT_ENV", "limit_bytes", "info", "prune", "clear", "main"]

_IN_USE: set[str] = set()           # blob paths this process handed out: never removed by it
_LOCK = threading.Lock()


def root_of(root=None):
    if root is not None:
        return os.fspath(root)
    from . import hub
    return hub.cache_dir()


def blob_path(root, digest):
    return os.path.join(root, BLOBS, digest)


def limit_bytes(value=None):
    """The limit in bytes: ``value`` when given, else ``$DMIPY_REPLAY_CACHE_MAX_BYTES``; ``None`` (no limit) when neither.
    Anything that is not a whole number of bytes, 0 or more, is refused by name."""
    if value is None:
        value = os.environ.get(LIMIT_ENV)
        if value is None or not value.strip():
            return None
    where = "max_bytes" if not isinstance(value, str) else LIMIT_ENV
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{where}: a whole number of bytes, not {value!r}") from None
    if n < 0 or isinstance(value, bool):
        raise ValueError(f"{where}: a number of bytes, 0 or more, not {value!r}")
    return n


def use(path):
    """Mark the blob at ``path`` as read now and as in use by this process."""
    with _LOCK:
        _IN_USE.add(os.path.realpath(path))
    try:
        os.utime(path)
    except OSError:
        pass                        # read-only cache: the stamp is lost, the file is still served


def _blobs(root):
    """``[(mtime, size, path)]`` of the stored files."""
    d = os.path.join(root, BLOBS)
    out = []
    if os.path.isdir(d):
        for name in os.listdir(d):
            p = os.path.join(d, name)
            if name.startswith(TMP) or not os.path.isfile(p):
                continue
            try:
                st = os.stat(p)
            except OSError:
                continue
            out.append((st.st_mtime, st.st_size, p))
    return out


def _legacy(root):
    """``[(mtime, size, path)]`` of real files in the per-revision folders (links into the store are not files here)."""
    out = []
    for top in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        if not top.startswith("datasets--"):
            continue
        for here, _, names in os.walk(os.path.join(root, top)):
            for name in names:
                p = os.path.join(here, name)
                if os.path.islink(p) or name.startswith(TMP) or name == ".digests.json":
                    continue
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                out.append((st.st_mtime, st.st_size, p))
    return out


def info(root=None):
    """What the cache holds: ``bytes``, ``files`` and ``oldest_read`` (seconds since the epoch, ``None`` when empty), over
    the content store plus the folders per revision older versions wrote; ``store_bytes`` and ``store_files`` are the
    content store alone, the part the limit applies to, and ``limit`` is the limit in force (or ``None``). The oldest read
    of a file in an old folder is its modification time (when it arrived): those are not stamped by reads."""
    root = root_of(root)
    store, old = _blobs(root), _legacy(root)
    both = store + old
    return dict(root=root, bytes=sum(s for _, s, _ in both), files=len(both),
                oldest_read=min((m for m, _, _ in both), default=None),
                store_bytes=sum(s for _, s, _ in store), store_files=len(store), limit=limit_bytes())


def prune(max_bytes=None, root=None):
    """Remove the least recently read files of the content store until it is within the limit (``max_bytes``, else the
    environment's; no limit, nothing removed). A file this process handed out stays. Returns the removed paths."""
    root = root_of(root)
    limit = limit_bytes(max_bytes)
    if limit is None:
        return []
    store = sorted(_blobs(root))                   # oldest read first
    total = sum(s for _, s, _ in store)
    removed = []
    with _LOCK:
        held = set(_IN_USE)
    for _, size, path in store:
        if total <= limit:
            break
        if os.path.realpath(path) in held:
            continue
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        total -= size
        removed.append(path)
    return removed


def clear(root=None):
    """Remove every downloaded file: the content store and the folders per revision, old and new, except a file this
    process holds in use. Other caches under the same folder (coupling tables, poses) are not touched. Returns
    ``(files removed, bytes removed)``."""
    root = root_of(root)
    with _LOCK:
        held = set(_IN_USE)
    n = nbytes = 0
    for _, size, path in _blobs(root) + _legacy(root):
        if os.path.realpath(path) in held:
            continue
        os.unlink(path)
        n, nbytes = n + 1, nbytes + size
    for top in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        if top.startswith("datasets--"):
            shutil.rmtree(os.path.join(root, top))      # links and digest tables: a file now missing is fetched again
    return n, nbytes


def _fmt_time(t):
    return "-" if t is None else time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m dmipy_replay.replay.hub_cache", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("info", help="size, files and oldest read of the download cache")
    p.add_argument("--max-bytes", default=None, help=f"report against this limit instead of ${LIMIT_ENV}")
    sub.add_parser("clear", help="remove every downloaded file")
    args = ap.parse_args(argv)
    root = root_of()
    if args.command == "info":
        if args.max_bytes is not None:
            os.environ[LIMIT_ENV] = args.max_bytes
        i = info(root)
        print(f"cache: {i['root']}\nsize: {i['bytes']} bytes\nfiles: {i['files']}\noldest read: {_fmt_time(i['oldest_read'])}\n"
              f"content store: {i['store_bytes']} bytes in {i['store_files']} files\n"
              f"limit: {'none' if i['limit'] is None else str(i['limit']) + ' bytes'}")
    else:
        n, b = clear(root)
        print(f"removed {n} files, {b} bytes, from {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
