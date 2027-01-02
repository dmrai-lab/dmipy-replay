"""A replay pack in columns, read by reference (dmipy-sim#290): rows ordered by (block, voxel, pool), one file per
stored tensor in parts, the position bands and the field modes in groups, the pack's meta once in ``manifest.json``
with every column's byte layout, and ``index.json`` with the row range of every (voxel, pool). A consumer opens the
layout where it is -- a directory, or ``hf://owner/name/prefix`` on the Hugging Face Hub, read by HTTP range -- and
gets :class:`~dmipy_replay.replay.replay.ReplayPack` VIEWS of the rows and bands an acquisition needs; nothing is
downloaded whole, and every byte fetched is one the replay uses.

    pack = open_columnar("hf://SubstrateCommons/disco-replay/disco")
    plan = pack.plan(seq, tissue=..., scanner=...)            # bands, modes, tiers, bytes: before any transfer
    plan = pack.plan_for_envelope(envelope_of("prisma"))       # what every waveform a Prisma can play needs
    view = pack.view(K=32, voxels=[(20, 20, 20)])              # one voxel's rows at 32 bands: an ordinary ReplayPack
    S, floor, plan = pack.image([seq], settings=[(None, None), (tissue, 3.0)])   # every setting's volume, one pass

The layout is written by dmipy-sim's ``fill.consolidate``, or by its ``consolidate_shard_set`` (rows by voxel and
sub-cell, index rows that state no pool, events streams as a per-row count and records in row order).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import replace
from functools import cached_property

import numpy as np

from . import hub
from . import terms as _terms
from .container import loads_header
from .features import COLUMNAR_ROUTE
from ..phantom.grid import Grid
from ..spec.tissue import takes_tissue_dictionary

__all__ = ["ColumnarPack", "open_columnar", "ColumnSource", "ColumnFileMissing", "COLUMNAR_FORMATS", "COLUMN_LAYOUTS",
           "SHARD_SET_FORMAT", "SHARD_SET_2_FORMAT", "refuse_unsupported_format", "refuse_unsupported_column_codecs"]
_UNCERTIFIED = "uncertified pack"

POOL_KEY = "comp_static"
EVENT_COUNT_SUFFIX = "_events_count"        #: the per-row column of an events stream ``<c>``: each row's records
RETRIES = 6
DEFAULT_IMAGE_MEMORY_BUDGET = 2_000_000_000  #: bytes (2 GB)
DEFAULT_WEIGHTED_WALKERS = 500_000            #: walkers that one weighted read takes without being asked for more
WEIGHTED_FIELD_BYTES = 2_000_000_000          #: bytes of decoded field modes one weighted read takes likewise; its peak is some three times that
SLAB_ROWS = 1 << 15         #: rows whose exponential is formed at once in the numpy voxel sums
_ROWS, _SEGS = 1 << 16, 256                                     # rows and voxel runs padded to multiples: few compiled shapes


def _grid_of(meta):
    return Grid.from_meta(meta["fidelity"]["per_voxel"]["grid"])


FLOOR_KEY = "per_voxel.floor_median"        #: the certificate's median per-voxel floor, as ``fidelity.absent`` names it


def _floor_of(meta, uri):
    """``(floor, absent)``: the certificate's median per-voxel floor and None; or None and the ``fidelity.absent`` entry
    that names it (``{"key": "per_voxel.floor_median", "reason": ...}``) where the certificate states no such floor. A
    certificate that neither states the floor nor names it absent is refused by name: an unstated floor is never read
    as zero."""
    fid = meta.get("fidelity") or {}
    v = (fid.get("per_voxel") or {}).get("floor_median")
    if v is not None:
        if not _valid_certificate_number(v, positive=True):
            raise ValueError(f"columnar_fidelity_absent: {uri}: invalid fidelity.{FLOOR_KEY}")
        return float(v), None
    entry = next((dict(a) for a in fid.get("absent") or [] if isinstance(a, dict) and a.get("key") == FLOOR_KEY), None)
    if entry is None:
        raise ValueError(f"{uri}: the certificate states no fidelity.{FLOOR_KEY} and does not list it under fidelity.absent")
    return None, entry


def _certificate_limit_of(src, uri, manifest_sha256):
    """The per-voxel limit a certified layout's certificate PROMISES for its weighted reads, read at open as its floor
    is (:func:`_floor_of`): a :class:`~dmipy_replay.replay.weights.reader.CertificateLimit` of ``certificate.json``
    ``figures.sd_limit`` where the certificate is this object's (its ``object_manifest_sha256`` the manifest's) and
    states a positive, finite one; else one whose ``value`` is None and whose ``where`` says why. A layout that
    declares a weight column must carry its ``certificate.json``: an absent one is ``columnar_file_missing``
    (:class:`ColumnFileMissing`). A duplicate key is refused at open. An unavailable limit is refused when
    a weighted read needs it (``weights_certificate_limit_absent``)."""
    from .weights.reader import CERTIFICATE_LIMIT_KEY, CertificateLimit
    where = f"{uri}: certificate.json {CERTIFICATE_LIMIT_KEY}"
    try:
        certificate = loads_header(src.text("certificate.json"))         # one GET of the file in place of its HEAD
    except json.JSONDecodeError:
        return CertificateLimit(None, f"{uri}: certificate.json is not JSON")
    if not isinstance(certificate, dict) or certificate.get("object_manifest_sha256") != manifest_sha256:
        return CertificateLimit(None, f"{where}: the certificate is not this object's (object_manifest_sha256)")
    figures = certificate.get("figures")
    value = figures.get("sd_limit") if isinstance(figures, dict) else None
    if value is None:
        return CertificateLimit(None, f"{where}: not stated")
    if not _valid_certificate_number(value, positive=True):
        return CertificateLimit(None, f"{where}: invalid ({value!r})")
    return CertificateLimit(float(value), where)


def refuse_per_pool_read(meta):
    """Refuse a pool selection when the fidelity row covers all pools pooled."""
    summary = (meta.get("fidelity") or {}).get("per_voxel") or {}
    if summary.get("scope") == "whole_cell":
        raise ValueError("per_pool_read_of_whole_cell: fidelity.per_voxel covers all pools pooled")


def _valid_certificate_number(value, *, positive=False):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and (value > 0 if positive else value >= 0)
    except OverflowError:
        return False


def refuse_fidelity_absent(meta, where):
    """Refuse, by name (``columnar_fidelity_absent``), a columnar header that states no fidelity a layout serves: no
    ``fidelity``, ``fidelity`` None, or a ``fidelity.per_voxel`` without its ``floor_median`` or its ``grid``. Every
    pack carries its certificate (RPK.md 9.4 rule 4; 13, item 5), and a layout serves its median per-voxel floor
    (:attr:`ColumnarPack.floor`: the planner's tolerance and the truncation budget) on the certificate's grid, so a
    header without them is not a production object and is not read."""
    if "fidelity" not in meta:
        shape = "meta.fidelity absent"
    elif meta["fidelity"] is None:
        shape = "meta.fidelity is None"
    elif not isinstance(meta["fidelity"], dict):
        shape = f"meta.fidelity is a {type(meta['fidelity']).__name__}, not an object"
    elif not isinstance(meta["fidelity"].get("per_voxel"), dict):
        shape = ("meta.fidelity without per_voxel" if meta["fidelity"].get("per_voxel") is None
                 else "meta.fidelity.per_voxel is not an object")
    else:
        pv = meta["fidelity"]["per_voxel"]
        missing = [k for k in ("floor_median", "grid") if pv.get(k) is None]
        if missing:
            shape = f"meta.fidelity.per_voxel without {' or '.join(missing)}"
        elif not _valid_certificate_number(pv["floor_median"], positive=True):
            shape = "invalid meta.fidelity.per_voxel.floor_median"
        elif not isinstance(pv["grid"], dict):
            shape = "invalid meta.fidelity.per_voxel.grid"
        else:
            return
    whole = _whole_pack_accuracy(meta.get("fidelity"))
    if whole is not None:
        raise ValueError(f"columnar_fidelity_absent: {where}: the header states the accuracy of the whole pack only ({whole}), "
                         f"not of each voxel ({shape}). Pass allow_uncertified=True to open it on that statement.")
    raise ValueError(f"columnar_fidelity_absent: {where}: the header states no accuracy per voxel ({shape}); every pack "
                     "states its certificate's median floor per voxel, on the certificate's grid (RPK.md 9.4 rule 4). "
                     "Write the pack again with its certificate, or pass allow_uncertified=True to open it without one.")


def _whole_pack_accuracy(fidelity):
    """The measured errors a certificate without a per-voxel part states for the whole pack, as text; else None."""
    if not isinstance(fidelity, dict) or fidelity.get("per_voxel") is not None or fidelity.get("certified") != "measured":
        return None
    stated = [f"{key} {fidelity[key]:.3g}" for key in ("err_max", "floor_max") if _valid_certificate_number(fidelity.get(key))]
    return ", ".join(stated) or None



#: the shard-set layout's format id (``manifest.json`` ``format``), written by dmipy-sim's ``consolidate_shard_set``
SHARD_SET_FORMAT = "shard_set/1"
#: the shard-set layout whose band columns (positions, field, contact) are stored as per-voxel coded blocks
#: (``columns/<name>.z.bin``), every other column as in ``shard_set/1``; the weight column stays as it is
SHARD_SET_2_FORMAT = "shard_set/2"
#: the columnar formats this reader implements: a ``manifest.json`` whose ``format`` is any other value is refused by name
#: (``columnar_format_unsupported``). The voxel-major layout dmipy-sim's ``consolidate`` writes states no ``format``; a
#: manifest without the key is that layout and is read as before.
COLUMNAR_FORMATS = frozenset({SHARD_SET_FORMAT, SHARD_SET_2_FORMAT})

#: the layouts a coded column (one whose descriptor names a ``codec``) may be stored in: ``"voxel_blocks"``, one block per
#: voxel, its chunks counted from the voxel's first row
COLUMN_LAYOUTS = frozenset({"voxel_blocks"})


def refuse_unsupported_format(manifest, where):
    """Refuse, by name (``columnar_format_unsupported``), the columnar layout ``where`` whose ``manifest.json``
    (``manifest``, a dict) states a ``format`` not in :data:`COLUMNAR_FORMATS` -- an unknown id, of any type, ``null``
    included -- naming the value and the formats this reader implements. It runs before anything else of the manifest
    is read: a layout of an unknown format is never read as one this reader knows. No ``format`` passes."""
    if not isinstance(manifest, dict) or "format" not in manifest:
        return
    value = manifest["format"]
    if isinstance(value, str) and value in COLUMNAR_FORMATS:
        return
    from .. import __version__                         # lazy, as in features: the package may still be initialising
    raise ValueError(f"columnar_format_unsupported: {where}: manifest.json states format {value!r}, which "
                     f"dmipy-replay {__version__} does not implement (it implements: "
                     f"{', '.join(sorted(COLUMNAR_FORMATS))}, and the voxel-major layout, which states no format); "
                     "a layout of an unknown format is not read; read it with a reader that implements its format")


class _BandsMismatch(ValueError):
    """The descriptor's band count disagrees with the declared range."""


def _packed_band_count(name, column, meta):
    """Resolve the number of integers in a packed row, excluding its byte padding."""
    from . import codec

    match = re.fullmatch(r"(pos_[xyz]|blt|susc_path_dct)_b(\d+)u\d+", name)
    declared = None
    if match and meta is not None:
        try:
            _, _, declared = codec._range_entry(meta, match[1], int(match[2]))
        except ValueError:
            pass

    width, bits = column["shape"][-1], column["bits"]
    bands = column.get("bands", declared)
    if "bands" not in column and declared is None and width * 8 % bits == 0:
        bands = width * 8 // bits
    if declared is not None and (type(bands) is not int or bands != declared):
        raise _BandsMismatch(f"bands {bands!r} disagrees with the metadata range of {declared} bands")
    if type(bands) is not int or bands < 1 or (bands * bits + 7) // 8 != width:
        raise ValueError(f"bands {bands!r} must describe {width} packed bytes at {bits} bits per band")
    return bands


def refuse_unsupported_column_codecs(columns, where, *, meta=None):
    """Refuse, by name, a coded column of a layout's ``columns`` (``manifest.json``) whose ``codec`` or ``layout`` this
    reader does not implement: ``columnar_column_codec_unsupported`` names the codec and the codecs implemented;
    ``columnar_column_layout_unsupported`` names the layout and the layouts implemented. A coded column must also be a
    per-row band column whose ``bits`` agree with its ``dtype``, with a power-of-two ``chunk_walkers`` and a per-block
    index (``blocks``) of ``{voxel, rows, offset, length, sha256, chunks_offset, chunks_length}`` records; anything else
    is refused by name (``columnar_column_codec_unsupported``) rather than read as another form. Packed rows may
    declare ``bands``. When supplied, ``meta`` can provide the range's count and check any explicit declaration.
    Columns without a ``codec`` are the fixed-width columns of ``shard_set/1`` and pass."""
    from . import codec
    for name, c in columns.items():
        if not isinstance(c, dict) or "codec" not in c:
            continue
        cid = c["codec"]
        if cid not in codec.CODECS:
            raise ValueError(f"columnar_column_codec_unsupported: {where}: column {name!r} states codec {cid!r}, which "
                             f"this reader does not implement (it implements: {', '.join(codec.CODECS)}); a coded column "
                             "of an unknown codec is not read")
        layout = c.get("layout")
        if layout not in COLUMN_LAYOUTS:
            raise ValueError(f"columnar_column_layout_unsupported: {where}: column {name!r} states layout {layout!r}, "
                             f"which this reader does not implement (it implements: {', '.join(sorted(COLUMN_LAYOUTS))}); "
                             "a coded column of an unknown layout is not read")
        cw = c.get("chunk_walkers")
        if not isinstance(cw, int) or cw < 1 or cw & (cw - 1):
            raise ValueError(f"columnar_column_codec_unsupported: {where}: column {name!r} states chunk_walkers {cw!r}, "
                             "which must be a power of two")
        bits = c.get("bits")
        dt = np.dtype(c.get("dtype", "uint8"))
        if not isinstance(bits, int) or bits < 1 or bits > codec.MAX_BITS:
            raise ValueError(f"columnar_column_codec_unsupported: {where}: column {name!r} states bits {bits!r}")
        if c.get("per_row") is not True or not isinstance(c.get("shape"), list) or len(c["shape"]) < 2:
            raise ValueError(f"columnar_column_codec_unsupported: {where}: column {name!r} is not a per-row band column")
        if dt == np.dtype("uint8"):
            try:
                _packed_band_count(name, c, meta)
            except _BandsMismatch as exc:
                raise ValueError(f"columnar_bands_mismatch: {where}: column {name!r}: {exc}") from exc
            except ValueError as exc:
                raise ValueError(f"columnar_column_codec_unsupported: {where}: column {name!r}: {exc}") from exc
        elif dt.kind != "i" or bits != 8 * dt.itemsize:
            raise ValueError(f"columnar_column_codec_unsupported: {where}: column {name!r} states dtype {c.get('dtype')!r} "
                             f"with bits {bits!r}: a whole-byte lane holds its own bits")
        for key in ("file", "chunks_file"):
            if not isinstance(c.get(key), str) or not c[key]:
                raise ValueError(f"columnar_column_codec_unsupported: {where}: column {name!r} states no {key}")
        blocks = c.get("blocks")
        if not isinstance(blocks, list) or not blocks:
            raise ValueError(f"columnar_column_codec_unsupported: {where}: column {name!r} states no blocks index")
        integers = ("offset", "length", "chunks_offset", "chunks_length")
        for b in blocks:
            # every stated integer must be PRESENT and non-negative: a missing key is refused, never filled in
            if (not isinstance(b, dict) or not isinstance(b.get("voxel"), list) or len(b["voxel"]) != 3
                    or not isinstance(b.get("rows"), list) or len(b["rows"]) != 2
                    or not all(key in b for key in integers)
                    or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0
                               for x in b["rows"] + [b[key] for key in integers])
                    or not isinstance(b.get("sha256"), str) or len(b["sha256"]) != 64):
                raise ValueError(f"columnar_column_codec_unsupported: {where}: column {name!r} has an invalid block record "
                                 f"{b!r}: expected voxel, rows, offset, length, sha256, chunks_offset, chunks_length")


def _admit_object_fidelity(meta, where, layout):
    refuse_fidelity_absent(meta, where)
    if layout in COLUMNAR_FORMATS:
        for field in ("err_max", "floor_max"):
            if not _valid_certificate_number(meta["fidelity"].get(field)):
                raise ValueError(f"columnar_fidelity_absent: {where}: invalid or missing fidelity.{field}")

class ColumnFileMissing(FileNotFoundError):
    """``columnar_file_missing: <relative path>``: a file the layout states (its ``manifest.json``, or a weight column's
    ``weights.json``) that is absent -- locally a missing file, on the Hub a 404 (after the source's retries, for a range)
    -- refused by name, never a bare ``FileNotFoundError`` or ``HTTPError``. ``rel`` the path in the layout."""
    name = "columnar_file_missing"

    def __init__(self, rel, detail=""):
        self.rel = rel
        super().__init__(f"columnar_file_missing: {rel}: a file the layout states is absent" + (f" ({detail})" if detail else ""))


class ColumnSource:
    """Bytes of a column file by range: a directory, or a Hub dataset through HTTP range requests at one pinned
    commit (``revision`` resolved to its sha when the layout is opened, so every range of a session reads the same
    files), the CDN location of every file resolved once (afresh after a failed read), the ranges of a view fetched
    concurrently (``workers`` requests in flight), a failed range asked for again. A server that answers a range
    request with anything but the bytes asked for is retried, never sliced: a whole column part is gigabytes."""

    def __init__(self, uri, *, revision=None, workers=8):
        self.uri = uri; self.bytes_read = 0; self.requests = 0; self.workers = workers
        self._resolved = {}; self._lock = threading.Lock()
        self.remote = hub.is_hub_uri(uri)
        self.pinned = None
        if self.remote:
            self.pinned = hub.pin(uri, revision)
            self.repo, self.prefix, self.revision = self.pinned.repo, self.pinned.path, self.pinned.sha
        elif revision is not None:
            raise ValueError(f"{uri}: revision={revision!r} names a revision of a dataset on the Hub; "
                             "a local directory has none")

    def _named(self, rel):
        return hub.Pinned(self.repo, self.revision, f"{self.prefix}/{rel}" if self.prefix else rel)

    def _url(self, rel):
        return hub._resolve_url(self.repo, f"{self.prefix}/{rel}" if self.prefix else rel, self.revision)

    def _range(self, url, start, length):
        with hub._open(url, headers={"Range": f"bytes={start}-{start + length - 1}"}, commit=self.revision) as r:
            if r.status != 206:
                raise IOError(f"status {r.status} to a range request")
            body = r.read(length + 1)
            return body, r.geturl()

    def read(self, rel, start, length):
        with self._lock:
            self.requests += 1; self.bytes_read += length
        if not self.remote:
            try:
                fh = open(os.path.join(self.uri, rel), "rb")
            except FileNotFoundError:
                raise ColumnFileMissing(rel, f"no file under {self.uri}") from None
            with fh:
                fh.seek(start); return fh.read(length)
        err, missing, asked_anew = None, True, False
        for attempt in range(RETRIES):
            try:
                with self._lock:
                    loc = None if asked_anew else self._resolved.get(rel)
                body, final = self._range(loc or self._url(rel), start, length)
                if len(body) == length:
                    with self._lock:
                        self._resolved[rel] = final
                    return body
                err = f"{len(body)} of {length} bytes"
            except (OSError, urllib.error.URLError) as e:
                if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403):
                    if loc is not None:            # the kept CDN address is signed for about an hour: ask the Hub for a new one
                        asked_anew = True
                        with self._lock:
                            if self._resolved.get(rel) == loc:
                                del self._resolved[rel]
                        continue
                    n = self._named(rel)
                    raise hub._refused(e, n.repo, n.sha, n.path, "file") from None
                err = repr(e)
                missing = missing and isinstance(e, urllib.error.HTTPError) and e.code == 404
            else:
                missing = False                                    # an answer, short: not a missing file
            with self._lock:
                self._resolved.pop(rel, None)
            time.sleep(min(60, 2 * 2 ** attempt))
        if missing:
            raise ColumnFileMissing(rel, f"404 on each of {RETRIES} attempts at revision {self.revision} ({self._named(rel).uri})")
        raise IOError(f"range read of {rel} [{start}, +{length}) failed after {RETRIES} attempts: {err}")

    def read_many(self, jobs):
        """``[(rel, start, length), ...]`` fetched concurrently, in order."""
        from concurrent.futures import ThreadPoolExecutor
        if not self.remote or len(jobs) == 1:
            return [self.read(*j) for j in jobs]
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            return list(ex.map(lambda j: self.read(*j), jobs))

    def require_file(self, rel):
        """Check existence at the pinned revision without reading the file body."""
        if not self.remote:
            if not os.path.isfile(os.path.join(self.uri, rel)):
                raise ColumnFileMissing(rel, f"no file under {self.uri}")
            return
        try:
            with hub._open(self._url(rel), method="HEAD", commit=self.revision):
                pass
        except urllib.error.HTTPError as error:
            n = self._named(rel)
            refused = hub._refused(error, n.repo, n.sha, n.path, "file")
            if isinstance(refused, hub.NoSuchFile):
                raise ColumnFileMissing(rel, f"404 at revision {self.revision} ({n.uri})") from None
            raise refused from None

    def text(self, rel):
        """The whole of a JSON file of the layout (no Range; not counted in :attr:`bytes_read`)."""
        if not self.remote:
            try:
                with open(os.path.join(self.uri, rel), encoding="utf-8", newline="") as fh:
                    return fh.read()
            except FileNotFoundError:
                raise ColumnFileMissing(rel, f"no file under {self.uri}") from None
        try:
            return hub._get(self._url(rel), where=self._named(rel)).decode()
        except hub.NoSuchFile:
            raise ColumnFileMissing(rel, f"404 at revision {self.revision} ({self._named(rel).uri})") from None


def _numpy_voxel_sums(phi, ew, starts):
    """``(n_seg, n_meas)`` complex: ``sum_rows ew exp(i phi)`` over each run of rows that begins at ``starts``, the
    exponential formed a slab of rows at a time so a row group never holds ``rows x n_meas`` complex numbers."""
    if np.iscomplexobj(phi):                     # a corrected signal from ReplayPack.walker_signals
        return np.add.reduceat(phi * ew[:, None], starts, axis=0)
    n, n_m = phi.shape
    out = np.zeros((len(starts), n_m), complex)
    ends = np.r_[starts, n]
    first = 0
    while first < len(starts):
        a = starts[first]
        stop = np.searchsorted(ends, a + SLAB_ROWS, side="right") - 1
        if stop > first:
            # Pack whole runs into the slab so a run's sum never depends on its offset in the view.
            b = ends[stop]
            E = np.exp(1j * phi[a:b]) * ew[a:b, None]
            out[first:stop] = np.add.reduceat(E, starts[first:stop] - a, axis=0)
        else:
            stop = first + 1
            for lo in range(a, ends[stop], SLAB_ROWS):
                hi = min(lo + SLAB_ROWS, ends[stop])
                E = np.exp(1j * phi[lo:hi]) * ew[lo:hi, None]
                out[first] += np.add.reduceat(E, [0], axis=0)[0]
        first = stop
    return out


def _jax_voxel_sums():
    """The JAX voxel sums (``(phi, ew, starts) -> (n_seg, n_meas)`` complex128, :attr:`ColumnarPack.IMAGE_BACKENDS`):
    ``sum_rows ew exp(i phi)`` over each run of rows that begins at ``starts``, a ``segment_sum`` in double precision
    on the JAX device, the rows and runs padded to multiples so that a few shapes compile."""
    import functools
    from .._extras import need
    jax = need("jax")
    jnp = jax.numpy

    @functools.partial(jax.jit, static_argnums=3)
    def voxel_sums(phi, ew, seg, n_seg):
        signal = phi if jnp.iscomplexobj(phi) else jnp.exp(1j * phi)
        return jax.ops.segment_sum(signal * ew[:, None], seg, num_segments=n_seg)

    def sums(phi, ew, starts):
        was_x64 = bool(jax.config.read("jax_enable_x64"))
        jax.config.update("jax_enable_x64", True)
        try:
            n, n_seg = len(phi), len(starts)
            seg = np.repeat(np.arange(n_seg), np.diff(np.r_[starts, n]))
            n_pad = -(-n // _ROWS) * _ROWS; s_pad = -(-(n_seg + 1) // _SEGS) * _SEGS   # a spare segment takes the padding
            seg_p = np.full(n_pad, n_seg, np.int32); seg_p[:n] = seg
            p = np.zeros((n_pad, phi.shape[1]), phi.dtype); p[:n] = phi
            e = np.zeros(n_pad); e[:n] = ew
            return np.asarray(voxel_sums(jnp.asarray(p), jnp.asarray(e), jnp.asarray(seg_p), s_pad))[:n_seg]
        finally:
            jax.config.update("jax_enable_x64", was_x64)
    return sums


class ColumnarPack:
    """A pack in the columnar layout, open by reference. ``meta`` is the merged pack's header, ``columns`` the byte
    layout of every column (its parts), ``index`` the row range of every (voxel, pool), ``grid`` the certificate's
    grid, ``floor`` the certificate's median per-voxel floor -- None where the certificate states none and names it
    under ``fidelity.absent`` (:attr:`floor_absent` is then that entry, its reason with it).

    A :meth:`view` is a :class:`~dmipy_replay.replay.replay.ReplayPack`; :attr:`IMAGE_BACKENDS` are the reductions
    :meth:`image` can form its voxel sums with, ``"numpy"`` (the default) and ``"jax"``."""

    IMAGE_BACKENDS = {"numpy": lambda: _numpy_voxel_sums, "jax": _jax_voxel_sums}

    def __init__(self, uri, *, revision=None, workers=8, src=None, allow_uncertified=False, _weights_checked=False,
                 route=COLUMNAR_ROUTE):
        """Open the layout at ``uri`` (its bytes from ``src`` where given, else a :class:`ColumnSource`). A header that
        states no certified per-voxel floor on its grid is refused by name (:func:`refuse_fidelity_absent`,
        ``columnar_fidelity_absent``) unless ``allow_uncertified`` is stated: the layout is then read, :attr:`certified`
        is False, and every plan and view it gives is labelled ``uncertified = "uncertified pack"``; its floor follows
        :attr:`floor_absent` (planning needs ``floor=``). ``route`` names the opening route for a header's route
        features (:data:`~dmipy_replay.replay.features.ROUTE_FEATURES`; None on every route but the one that reads them)."""
        from .features import refuse_unsupported_features
        from .replay import _refuse_predating
        self.uri = uri; self.src = ColumnSource(uri, revision=revision, workers=workers) if src is None else src
        #: what an open on the Hub was read at (:class:`~dmipy_replay.replay.hub.Pinned`: repository, prefix, full commit
        #: sha; ``.uri`` reopens exactly it); None for a directory
        self.pinned = getattr(self.src, "pinned", None)
        manifest = self.src.text("manifest.json")
        m = loads_header(manifest)
        refuse_unsupported_format(m, uri)                       # before the meta, and outside allow_uncertified's try
        self.meta = m["meta"]
        refuse_unsupported_features(self.meta, uri, route=route)
        from .weighted_field import check_escape_requirement, is_weighted_tensor
        columns = m.get("columns", {}) | m.get("sparse_columns", {})
        check_escape_requirement(self.meta, columns, columnar=True)
        self._weighted_columns = {name: col for name, col in columns.items() if is_weighted_tensor(name)}
        self._manifest_sha256 = hashlib.sha256(manifest.encode("utf-8")).hexdigest()
        try:                                                    # certified: the header passes the refusal itself
            _admit_object_fidelity(self.meta, uri, m.get("format"))
            self.certified = True
        except ValueError:
            if not allow_uncertified:
                raise
            self.certified = False
        try:
            self.grid = _grid_of(self.meta)
        except (KeyError, TypeError, ValueError) as error:
            if self.certified:
                raise ValueError(f"columnar_fidelity_absent: {uri}: invalid fidelity.per_voxel.grid") from error
            raise
        self.floor, self.floor_absent = _floor_of(self.meta, uri)
        self.columns = m["columns"]
        self.shards = m.get("shards", [])
        from . import codec
        from .replay import refuse_class_route
        refuse_class_route(self.meta, "columnar")
        weighted = m.get("format") in COLUMNAR_FORMATS and _weights_checked
        if m.get("format") in COLUMNAR_FORMATS and not _weights_checked:
            from .weights.columnar import check_weight_declaration

            if check_weight_declaration(self.src, self.meta):
                if not self.certified:                                  # a certified layout reads it just below
                    self.src.require_file("certificate.json")
                weighted = True
        refuse_unsupported_column_codecs(self.columns, uri, meta=self.meta)
        # the per-voxel limit the certificate promises a weighted read, read at open as the floor is: only a certified
        # layout that carries a weight column has one to state (any other's weighted reads are refused for the column)
        self.certificate_limit = (_certificate_limit_of(self.src, uri, self._manifest_sha256)
                                  if self.certified and weighted else None)
        _refuse_predating(self.meta, uri, tensors=list(self.columns), columnar=True)
        codec.refuse_unknown(self.meta)
        if any("codec" in r for _, ranges in codec.container_ranges(self.meta) for r in ranges):
            raise NotImplementedError(f"{uri}: the columnar layout reads fixed-width band ranges only; this pack stores a range "
                                      f"under the {codec.CODEC!r} codec (read it from a .rpk file)")
        self.index = loads_header(self.src.text("index.json"))
        self._edges = {}
        self.n_rows = int(self.index["n_rows"]); self.band_groups = list(self.index["band_groups"]); self.path_groups = list(self.index.get("path_groups", []))
        self.K = int(self.meta["compression"]["K"])
        self.susceptibility_field
        from .columnar_origins import ColumnarOrigins
        self._origins = ColumnarOrigins.open(self)
        _terms.say(self.meta, uri)

    @property
    def license(self):
        """The terms the walk may be used under, or that its header does not state them."""
        return _terms.walk_license(self.meta)

    @property
    def source_license(self):
        """The licence of the shape that was walked, or None."""
        return _terms.source_license(self.meta)

    def __repr__(self):
        return _terms.in_words("ColumnarPack", self.meta, self.n_rows)

    @property
    def pack_license(self):
        """The terms the layout is published under (its header's ``pack_license``), or None if it states none."""
        return self.meta.get("pack_license")

    @property
    def dt(self):
        """The block length ``h`` (s) of the walk the layout stores (``walk_params.block``)."""
        return float(self.meta["walk_params"]["block"]["h"])

    @property
    def n_t(self):
        """The block ends of the walk, ``T_max / h + 1``: the grid a waveform built for the layout is sampled on."""
        return int(round(float(self.meta["walk_params"]["T_max"]) / self.dt)) + 1

    @property
    def T_window(self):
        """One storage window's duration (s): the interval the bands are on."""
        return float(self.meta["walk_params"]["windows"]["T"])

    @property
    def susceptibility_field(self):
        """The layout's susceptibility field, ``"present"`` or ``"absent"``, from its embedded spec's pools with its
        stored field modes as the field channel (:func:`~dmipy_replay.replay.replay.declared_susceptibility_field`);
        a layout without an embedded spec, or one that breaks the equivalence, is refused when it is opened."""
        from .replay import declared_susceptibility_field
        return declared_susceptibility_field(self.meta, has_field=bool(self.path_groups))

    def planning_floor(self, floor=None):
        """``(floor, source)``: the Monte-Carlo floor the band and mode rules and the truncation budget are held to --
        ``floor`` where the caller states one (its source ``"floor= (the caller's)"``), else the certificate's median
        per-voxel floor (``fidelity.per_voxel.floor_median``). A voxel's floor is larger than a shard's, so a layout
        whose per-voxel floor is absent (:attr:`floor_absent`) is not planned on ``fidelity.floor_max``: with no
        ``floor`` stated, planning is refused by name (``plan_needs_voxel_floor``). A view that asks for no planning
        (:meth:`view`, every stored band) opens and reads without one."""
        if floor is not None:
            floor = float(floor)
            if not np.isfinite(floor) or floor <= 0.0:
                raise ValueError(f"floor={floor!r}: a stated floor is a positive, finite number")
            return floor, "floor= (the caller's)"
        if self.floor is not None:
            return self.floor, f"fidelity.{FLOOR_KEY}"
        reason = (self.floor_absent or {}).get("reason")
        raise ValueError(f"plan_needs_voxel_floor: {self.uri}: fidelity.{FLOOR_KEY} is absent ({reason}), and a voxel's "
                         "floor is larger than a shard's, so planning the bands and modes on fidelity.floor_max would "
                         "choose too few and the stated error would not hold; state the per-voxel floor (floor=...) or "
                         "read a view with no planning (every stored band)")

    def floor_max_for(self, floor_max=None):
        """``(floor_max, source)``: the limit each plan's floor of a weighted read of this layout is held to
        (:func:`~dmipy_replay.replay.weights.reader.certified_floor_max`), for a read composed of the layout's weight
        column and :func:`~dmipy_replay.replay.weights.read.voxel_plans` (pass both as its ``floor_max`` and
        ``floor_max_source``). A certified layout: the per-voxel limit its certificate promises, ``certificate.json``
        ``figures.sd_limit`` (:attr:`certificate_limit`, read at open), which ``floor_max`` may tighten and never
        loosen; one whose certificate states none is refused by name (``weights_certificate_limit_absent``). An
        uncertified layout: ``floor_max``, else no limit. A view's weighted read resolves the same limit itself.

        The same composed read passes :attr:`certificate_limit` as ``voxel_plans``' ``certificate_limit``, which holds
        each voxel's ``v_raw`` to its certificate's line ``n_v x sd_limit^2`` (rule (a)) in place of ``v_budget``. A
        certified layout's read composed without it keeps the ``V_SAFETY x v_raw <= v_budget`` gate, which is stricter."""
        from .weights.reader import certified_floor_max
        meta = self.meta if self.certified else dict(self.meta, uncertified=_UNCERTIFIED)
        return certified_floor_max(meta, floor_max, self.certificate_limit)

    def truncation_budget_for(self, floor=None):
        """What a waveform may cost this layout in band truncation (:func:`~dmipy_replay.replay.replay.truncation_budget`):
        its ``fidelity.target_floor`` less its other certified terms; a layout that states no cap is held to its
        :meth:`planning_floor` (``floor`` the caller's, where stated)."""
        from .replay import truncation_budget
        stated_cap = (self.meta.get("fidelity") or {}).get("target_floor") is not None
        fl, src = (None, None) if stated_cap else self.planning_floor(floor)      # a stated cap reads no floor
        if not stated_cap:
            return truncation_budget(self.meta, floor=fl, floor_source=src)
        from .replay import NUMERICAL_TERMS

        certificate = loads_header(self.src.text("certificate.json"))
        figures = certificate.get("figures") if isinstance(certificate, dict) else None
        truncation = figures.get("err_truncation") if isinstance(figures, dict) else None
        fidelity = self.meta["fidelity"]
        if figures is None or certificate.get("object_manifest_sha256") != self._manifest_sha256:
            raise ValueError(f"columnar_certificate_invalid: {self.uri}: certificate.json object_manifest_sha256")
        if not _valid_certificate_number(truncation) or truncation > fidelity["err_max"]:
            raise ValueError(f"columnar_certificate_invalid: {self.uri}: certificate.json figures.err_truncation")
        budget_fidelity = {key: value for key, value in fidelity.items() if key not in NUMERICAL_TERMS}
        budget_fidelity["err_truncation"] = truncation
        return truncation_budget({"fidelity": budget_fidelity}, floor=fl, floor_source=src)

    @property
    def truncation_budget(self):
        """:meth:`truncation_budget_for` with no floor stated by the caller."""
        return self.truncation_budget_for()

    def _planning_windows(self):
        T = self.T_window
        n = int(self.meta["walk_params"]["windows"]["n"])
        return [(T, None)] if n == 1 else [(T, i * T) for i in range(n)]

    # ---- the plan: what an acquisition needs, before any byte moves
    def bands_for(self, seq, tol=0.25, *, floor=None):
        """``(K', error)``: the stored band group covering both the error-budget plan and the waveform's need, with its estimate.

        The budget plan estimates the stored tail with the worst populated voxel's band variances and adds the
        free-bridge tail beyond storage against ``tol * planning_floor``. The waveform's need is estimated
        at the pack's truncation budget. A need beyond storage is refused before any walker rows are read.
        """
        from .planning import band_tail, fewest, stored_band_variance, waveform_band_need
        from .replay import truncation_budget, zero_budget_message

        K, T = self.K, self.T_window
        G = np.asarray(seq.G_eff, np.float64)
        if seq.echo_idx < G.shape[1] - 1:
            G = G.copy()
            G[:, seq.echo_idx:, :] = 0.0
        D = self.meta["walk_params"].get("diffusivity")
        if D is None:
            raise ValueError("the layout records no diffusivity, so the truncation beyond its stored bands cannot be estimated")
        fl = self.planning_floor(floor)[0]
        budget = self.truncation_budget_for(floor)
        fidelity = self.meta["fidelity"]
        pack_floor = fidelity.get("floor_max")
        if fidelity.get("target_floor") is None and pack_floor and pack_floor < budget["budget"]:
            budget = truncation_budget(self.meta, floor=pack_floor, floor_source="fidelity.floor_max")
        windows = self._planning_windows()
        need, beyond = waveform_band_need(G, float(seq.dt), T, K, float(D), budget["budget"],
                                           windows=windows if len(windows) > 1 else None)
        if need > K:
            if budget["budget"] == 0.0:
                raise ValueError(zero_budget_message(budget))
            needed = f"{need} bands ({need / (2.0 * T):.4g} Hz)" if np.isfinite(need) else "more than the search limit"
            raise ValueError(f"replay_band_beyond_stored: the waveform needs {needed} over {T * 1e3:.4g} ms and "
                             f"the layout stores {K} bands ({K / (2.0 * T):.4g} Hz), with an estimated signal error "
                             f"of {beyond.max():.2e} from unstored phase against a budget of {budget['budget']:.2e} "
                             f"from {budget['cap_source']}")
        var, _ = stored_band_variance(self.meta, K)
        tail = (band_tail(G, seq.dt, windows, var) + beyond[:, None]).max(axis=0)
        return fewest(tail, [g for g in self.band_groups if need <= g <= K] or [K], tol * fl)

    def bands_for_envelope(self, envelope):
        """``K'``: the fewest stored band groups holding the band of ``envelope`` (an
        :class:`~dmipy_replay.replay.envelope.Envelope`, :func:`~dmipy_replay.replay.envelope.envelope_of` for a scanner
        class) over one window -- what every waveform inside it needs, whatever the waveform. An envelope whose band is
        wider than the layout's own is refused by name."""
        from .envelope import Envelope
        if not isinstance(envelope, Envelope):
            raise TypeError(f"bands_for_envelope takes an Envelope (envelope_of(scanner) for a scanner class); got "
                            f"{type(envelope).__name__}")
        own = Envelope.from_header(self.meta)
        need = envelope.mode_count(self.T_window)
        have = min(self.K, own.mode_count(self.T_window))
        if need > have:
            raise ValueError(f"the envelope {envelope.name!r} needs {need} bands per {self.T_window * 1e3:.4g} ms window "
                             f"({envelope.band_hz:.4g} Hz) and this layout is certified for {have} (its envelope "
                             f"{own.name!r}, {own.band_hz:.4g} Hz): it was built for a narrower band")
        return int(next(g for g in self.band_groups if g >= need))

    def modes_for(self, seq, scanner, tissue, tol=0.25, *, floor=None):
        """``(M, error)``: the fewest stored field modes and their error estimate at the scanner's field with the tissue's chi (0
        when :func:`~dmipy_replay.replay.replay.field_term` resolves the pair to no field term), by the rule of
        :mod:`~dmipy_replay.replay.planning` (:func:`~dmipy_replay.replay.planning.mode_tail`) on the manifest's per-mode
        variance, held to ``tol`` x :meth:`planning_floor` (``floor`` the caller's, where stated)."""
        from .planning import fewest
        tail = self._mode_errors(seq, scanner, tissue)
        return (0, 0.0) if tail is None else fewest(tail, self.path_groups, tol * self.planning_floor(floor)[0])

    def _mode_errors(self, seq, scanner, tissue):
        """The estimated error of keeping the first ``j`` field modes, for every ``j``; None where there is no field term."""
        from .replay import field_term
        from .planning import mode_tail
        f = field_term(self.susceptibility_field, tissue, scanner)
        if not f.active:
            return None
        if not self.path_groups:
            raise ValueError("this pair has a field term and the layout stores no field modes (C3 path channel)")
        gate = seq.effective_gate if seq.gate is None else seq.gate
        if seq.echo_idx < len(gate) - 1:
            gate = gate.copy()
            gate[seq.echo_idx:] = 0.0
        var = np.asarray(self.meta["columnar"]["path_mode_variance"], np.float64).sum(axis=0)
        return mode_tail(gate, seq.dt, self._planning_windows(), self.path_groups[-1], var, f.B0, abs(f.chi_iso) + abs(f.chi_aniso))

    def _tiers_of(self, tissue):
        contact = tissue is not None and (tissue.rho2 is not None or tissue.rho1 is not None)
        relax = tissue is not None and (tissue.T2 is not None or tissue.T1 is not None)
        return contact, relax

    def _plan(self, K, eK, M, eM, contact, relax, voxels):
        """The plan's rows, columns and bytes. ``bytes`` is the per-row columns' bytes over the rows; a layout with
        events streams adds ``events_bytes`` (the records' bytes from the index's offsets, :meth:`_events_bytes`) and
        ``events_bytes_source``. Where the index states no offset at a range's edge the records' bytes are not known
        before a byte moves: ``events_bytes`` is None, ``bytes`` counts the per-row columns only, and
        ``events_bytes_source`` says so."""
        ranges = self.rows_of(voxels); rows = sum(e - s for s, e in ranges)
        names = self._names(K, M, contact, relax)
        per_row = sum(self._rowbytes(n) for n in names if "codec" not in self.columns[n])
        coded = sum(self._coded_bytes(n, ranges) for n in names)          # a coded column's blocks, read whole
        streams = self._event_streams()
        out = dict(K=K, band_error=eK, modes=M, mode_error=eM, contact=contact, relaxation=relax, rows=rows,
                   bytes=per_row * rows + coded, bytes_per_row=per_row,
                   columns=names + [r for recs in streams.values() for r in recs])
        if M and self._origins is not None and self._origins.field:
            names, field_rowbytes = self._origins.field_storage(M)
            out["columns"] += names
            out["bytes"] += field_rowbytes * rows
            out["bytes_per_row"] += field_rowbytes
            out["origin_field_bytes_source"] = "per-row upper estimate from the widest source field codec"
        if not self.certified:
            out.update(uncertified=_UNCERTIFIED)
        if streams:                                                    # a layout of no events stream reads no records
            ev = self._events_bytes(ranges)
            if ev is None:
                out.update(events_bytes=None, events_bytes_source="not stated by index.rows[*].events at these rows' "
                                                                  "edges; bytes counts the per-row columns only")
            else:
                out.update(bytes=out["bytes"] + ev, events_bytes=ev, events_bytes_source="index.rows[*].events")
        return out

    def _rowbytes(self, name):
        c = self.columns[name]
        return int(np.prod(c["shape"][1:], dtype=np.int64)) * np.dtype(c["dtype"]).itemsize

    def _coded_bytes(self, name, ranges):
        """The bytes a coded column's read of ``ranges`` takes: the whole byte range of every voxel block intersecting
        them (the block's compressed stream) plus its chunk table (8 bytes an entry), as they are read (0 for an
        ordinary column)."""
        c = self.columns[name]
        if "codec" not in c:
            return 0
        return sum(int(b["length"]) + 8 * int(b["chunks_length"]) for b in c["blocks"]
                   if any(b["rows"][0] < hi and b["rows"][1] > lo for lo, hi in ranges))

    @property
    def substrate(self):
        from ..spec.substrate import SubstrateSpec

        spec = self.meta.get("substrate")
        return None if spec is None else SubstrateSpec.from_dict(spec)

    @property
    def diffusivity(self):
        return self.meta.get("walk_params", {}).get("diffusivity")

    @cached_property
    def _columnar_weights(self):
        from .weights.columnar import ColumnarWeights

        return ColumnarWeights(self.src, pack=self)

    def _weight_column(self):
        from .weights.pack import FLAG

        if (self.meta.get("replay_envelope") or {}).get(FLAG) is True:
            return self._columnar_weights
        return None

    def _reference_loader(self):
        return self._columnar_weights.header

    def _check_plain_selection(self, voxels):
        from .weights.pack import FLAG
        from .weights.read import check_plain_permeability

        if (self.meta.get("replay_envelope") or {}).get(FLAG) is not True:
            return
        rows = [r for r in self._index_rows(voxels) if r["end"] > r["start"]]
        pools = {int(r["pool"]) for r in rows} if all("pool" in r for r in rows) else None

        def start_rows():
            ranges = self.group_ranges(rows)
            if pools is not None:
                labels = np.repeat([int(r["pool"]) for r in rows], [r["end"] - r["start"] for r in rows])
            elif POOL_KEY in self.columns:
                labels = self.columns_over([POOL_KEY], ranges)[POOL_KEY]
            elif "comp_events_label" in self.columns:
                counts = [name + EVENT_COUNT_SUFFIX for name in self._event_streams()]
                arrays = self.columns_over(counts, ranges)
                self._attach_events(arrays, ranges, None, counts)
                labels = arrays["comp_events_label"][arrays["comp_events_offsets"][:-1]]
            else:
                return None, None

            def starts():
                axes = [f"pos_{axis}_ends" for axis in "xyz"]
                if not all(name in self.columns for name in axes):
                    axes = [f"pos_{axis}" for axis in "xyz"]
                arrays = self.columns_over(axes, ranges)
                return np.column_stack([arrays[name][:, 0] for name in axes])

            return labels, starts

        check_plain_permeability(self, pools=pools, start_rows=start_rows)

    def plan(self, seq, *, tissue=None, scanner=None, tol=0.25, voxels=None, floor=None):
        """What a replay of ``seq`` reads: bands, field modes, tiers, rows and bytes. A layout with permeability weights
        checks reference rungs and, if needed, starting pools and positions before planning. The plan states the
        floor it was planned against where the caller states it (``floor``, ``floor_source``; :meth:`planning_floor`;
        a plan on the layout's own ``fidelity.per_voxel.floor_median`` carries neither). ``band_error`` and
        ``mode_error`` are the planner's half-variance estimates. A waveform outside the
        envelope the layout is certified for is refused first
        (:func:`~dmipy_replay.replay.replay.check_acquisition_envelope`); a layout that states no per-voxel floor is
        refused by name (``plan_needs_voxel_floor``) unless the caller states one (``floor=``), recorded as the
        caller's."""
        from .replay import _assert_single_readout, check_acquisition_envelope, field_envelope_of, field_term
        self._check_plain_selection(voxels)
        _assert_single_readout(seq)
        f = field_term(self.susceptibility_field, tissue, scanner, field_envelope_of(self.meta))
        check_acquisition_envelope(self.meta, seq, field_active=f.active)
        fl, src = self.planning_floor(floor)
        K, eK = self.bands_for(seq, tol, floor=floor); M, eM = self.modes_for(seq, scanner, tissue, tol, floor=floor)
        out = self._plan(K, eK, M, eM, *self._tiers_of(tissue), voxels)
        if floor is not None:                       # a floor the layout does not state is recorded with the plan
            out.update(floor=fl, floor_source=src)
        return out

    def plan_for_envelope(self, envelope, *, tissue=None, scanner=None, voxels=None, floor=None):
        """What a replay of ANY waveform inside ``envelope`` reads (an :class:`~dmipy_replay.replay.envelope.Envelope`;
        :func:`~dmipy_replay.replay.envelope.envelope_of` for a scanner class): its bands (:meth:`bands_for_envelope`),
        every stored field mode when the tissue and the field make a field term (the gate of a waveform not yet named
        cannot be projected), the tiers the tissue asks for, rows and bytes. A marked absent floor requires
        a positive caller floor, as in :meth:`plan`."""
        from .replay import field_term
        self._check_plain_selection(voxels)
        fl, src = self.planning_floor(floor)
        K = self.bands_for_envelope(envelope)
        M = int(self.path_groups[-1]) if field_term(self.susceptibility_field, tissue, scanner).active else 0
        out = self._plan(K, None, M, None, *self._tiers_of(tissue), voxels)
        if floor is not None:
            out.update(floor=fl, floor_source=src)
        return out

    def _names(self, K, M, contact, relaxation):
        """The per-row columns a replay at ``K`` bands, ``M`` field modes and the tiers asked for reads: every
        column of the manifest except the band groups beyond ``K``, the mode groups beyond ``M``, and the contact
        channel unless asked for."""
        n_b = len([g for g in self.band_groups if g <= K]); n_m = len([g for g in self.path_groups if g <= M]) if M else 0
        names = []
        for n, c in self.columns.items():
            if not c["per_row"] or n in self._weighted_columns:
                continue
            _, _, base = n.rpartition("/")
            mb = re.fullmatch(r"pos_[xyz]_b(\d+)(?:u\d+)?", base)
            mp = re.fullmatch(r"susc_path_dct_b(\d+)(?:u\d+)?", base)
            if mb:
                if int(mb.group(1)) >= n_b:
                    continue
            elif mp:
                if int(mp.group(1)) >= n_m:
                    continue
            elif base.startswith("susc_path_m"):
                if int(base[len("susc_path_m"):]) >= n_m:
                    continue
            elif (base.startswith("blt_") and not contact) or (base == "susc_path_dct" and not M):
                continue
            names.append(n)
        return names

    # ---- rows
    def _index_rows(self, voxels=None, pools=None):
        """The index rows of the voxels (ijk triples; all when None) and pools asked for. A row that states no ``pool``
        (a voxel's rows of every pool, as a shard-set layout indexes them) is taken whenever its voxel is."""
        if pools is not None:
            refuse_per_pool_read(self.meta)
        want = None if voxels is None else {tuple(int(x) for x in v) for v in voxels}
        pools = None if pools is None else {int(p) for p in pools}
        return [r for r in self.index["rows"]
                if (want is None or tuple(r["ijk"]) in want) and (pools is None or "pool" not in r or int(r["pool"]) in pools)]

    def rows_of(self, voxels=None, pools=None):
        """Contiguous row ranges ``(start, end)`` of the voxels (ijk triples; all when None) and pools asked for,
        adjacent ranges merged; a (voxel, pool) walked in two passes has two. A voxel whose index row states no pool
        has its rows of every pool here; :meth:`view` keeps the pools asked for among them."""
        return self.group_ranges(self._index_rows(voxels, pools))

    def _parts(self, c):
        if "parts" in c:
            return c["parts"]
        return [{"file": c["file"], "rows": ([0, c["shape"][0]] if c["per_row"] else None), "data_offset": c["data_offset"], "nbytes": c["nbytes"]}]

    def _coded_tail(self, name, c):
        """The integers' tail shape of a coded column: its ``shape[1:]`` for a whole-byte lane (int8 / int16), else the
        band count behind the leading channel axis if any."""
        if np.dtype(c["dtype"]) == np.dtype("uint8"):
            return tuple(c["shape"][1:-1]) + (_packed_band_count(name, c, self.meta),)
        return tuple(c["shape"][1:])

    def _coded_jobs(self, name, ranges):
        """A coded column's read of ``ranges``: one byte range per voxel block intersecting them (the block's whole
        compressed stream) plus its chunk table, as ``[(file, start, length), ...]`` with the block records in the same
        order, two jobs per block (stream, then table). A sub-range of a voxel reads only the blocks it touches, never
        another voxel's."""
        c = self.columns[name]
        jobs, blocks = [], []
        for b in c["blocks"]:
            a, e = int(b["rows"][0]), int(b["rows"][1])
            if any(a < hi and e > lo for lo, hi in ranges):
                jobs.append((c["file"], int(b["offset"]), int(b["length"])))
                jobs.append((c["chunks_file"], 8 * int(b["chunks_offset"]), 8 * int(b["chunks_length"])))
                blocks.append(b)
        return jobs, None, c["shape"], blocks

    def _jobs(self, name, ranges):
        c = self.columns[name]
        if "codec" in c:
            return self._coded_jobs(name, ranges)
        return self._plain_jobs(c, ranges)

    def _plain_jobs(self, c, ranges):
        dt = np.dtype(c["dtype"]); shape = c["shape"]; parts = self._parts(c)
        if not c["per_row"]:
            p = parts[0]
            if shape and shape[0] == 0:
                return [], dt, shape, []
            return [(p["file"], p["data_offset"], p["nbytes"])], dt, shape, [None]
        rowbytes = int(np.prod(shape[1:], dtype=np.int64)) * dt.itemsize
        jobs, rs = [], []
        for s, e in ranges:
            for p in parts:
                ps, pe = p["rows"]; lo, hi = max(s, ps), min(e, pe)
                if lo < hi:
                    jobs.append((p["file"], p["data_offset"] + (lo - ps) * rowbytes, (hi - lo) * rowbytes)); rs.append((lo, hi))
        return jobs, dt, shape, rs

    def _decode_coded(self, name, ranges, blocks, raws):
        """A coded column over ``ranges``, decoded from the fetched blocks: each block's compressed bytes are held to
        the sha256 its ``blocks`` record states (``columnar_block_digest_mismatch``), then read as a
        range of the block's own walkers -- its chunks counted from the voxel's
        first row, the block's start -- so a row slice decodes only the chunks that hold it. The result is the
        fixed-width tensor (``codec.pack_fixed``), value for value the ``shard_set/1`` column's."""
        from . import codec
        c = self.columns[name]
        bits, cw = int(c["bits"]), int(c["chunk_walkers"])
        tail = self._coded_tail(name, c)
        check_padding = np.dtype(c["dtype"]) == np.dtype("uint8")
        ranges_of = []
        for b in blocks:
            stream = next(raws); table = np.frombuffer(next(raws), "<i8").astype(np.int64)
            digest = hashlib.sha256(stream).hexdigest()
            if digest != b["sha256"]:
                raise ValueError(f"columnar_block_digest_mismatch: {self.uri}: column {name!r} block of voxel "
                                 f"{b['voxel']} rows {b['rows']}: its compressed bytes hash to {digest}, the manifest's "
                                 f"blocks index states {b['sha256']}")
            a, e = int(b["rows"][0]), int(b["rows"][1])
            ranges_of.append((a, e, stream, table))
        pieces = []
        for lo, hi in ranges:
            if hi <= lo:
                pieces.append(np.empty((0,) + tail, codec.lane_dtype(bits)))
                continue
            parts = []
            for a, e, stream, table in ranges_of:
                if a < hi and e > lo:
                    try:
                        parts.append(codec.decode_chunks(stream, table, bits, cw, e - a, tail,
                                                         max(lo, a) - a, min(hi, e) - a, codec=c["codec"],
                                                         check_padding=check_padding))
                    except codec.NonzeroPadding as exc:
                        raise ValueError(f"columnar_padding_nonzero: {self.uri}: column {name!r} block rows "
                                         f"[{a}, {e}): {exc}") from exc
            if not parts:
                raise ValueError(f"columnar_column_block_absent: {self.uri}: column {name!r} has no block covering rows "
                                 f"[{lo}, {hi})")
            pieces.append(np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0])
        q = np.concatenate(pieces, axis=0) if len(pieces) > 1 else pieces[0]
        return codec.pack_fixed(q, bits).reshape((q.shape[0],) + tuple(c["shape"][1:]))

    def columns_over(self, names, ranges):
        """The columns as arrays over ``ranges``, every byte range of every column fetched concurrently. A coded
        column (a ``shard_set/2`` band column) is fetched as one byte range per voxel block plus its chunk table and
        decoded lazily per chunk, so a sub-voxel read decodes only the chunks it touches."""
        plan = {n: self._jobs(n, ranges) for n in names}
        jobs = [j for n in names for j in plan[n][0]]
        raws = iter(self.src.read_many(jobs)); out = {}
        for n in names:
            js, dt, shape, rs = plan[n]
            if "codec" in self.columns[n]:
                out[n] = self._decode_coded(n, ranges, rs, raws)
                continue
            out[n] = self._decode_plain(js, dt, shape, rs, raws)
        return out

    @staticmethod
    def _decode_plain(jobs, dtype, shape, ranges, raws):
        parts = []
        for _, r in zip(jobs, ranges):
            dims = shape if r is None else (r[1] - r[0], *shape[1:])
            parts.append(np.frombuffer(next(raws), dtype).reshape(dims))
        if not parts:
            return np.empty((0, *shape[1:]), dtype)
        return np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]

    # ---- events streams: ``<c>_events_count`` per row, the records ``<c>_events_*`` in row order, the index's offsets
    def _event_streams(self):
        """``{c: [record columns]}`` of the layout's events streams: every column whose ``count`` names ``<c>_events_count``."""
        out = {}
        for n, c in self.columns.items():
            if not c["per_row"] and c.get("count"):
                cnt = c["count"]
                if not cnt.endswith(EVENT_COUNT_SUFFIX) or cnt not in self.columns:
                    raise ValueError(f"column {n!r}: its count column {cnt!r} is not a per-row '<c>{EVENT_COUNT_SUFFIX}' of the layout")
                out.setdefault(cnt[:-len(EVENT_COUNT_SUFFIX)], []).append(n)
        return out

    def _event_edges(self, c):
        """``(rows, offsets)``, sorted: the record offset of stream ``c`` at every row the index states one at (the edges of
        each voxel and sub-cell, ``index.rows[*].events``), and 0 at row 0."""
        if c not in self._edges:
            m = {0: 0}
            for r in self.index["rows"]:
                ev = (r.get("events") or {}).get(c)
                if ev is not None:
                    at = r.get("sub") or [r["start"], r["end"]]
                    if len(at) != len(ev):
                        raise ValueError(f"index row {r['ijk']}: {len(ev)} offsets of events stream {c!r} for {len(at)} row edges")
                    m.update(zip((int(a) for a in at), (int(e) for e in ev)))
            rows = np.array(sorted(m), np.int64)
            self._edges[c] = (rows, np.array([m[int(x)] for x in rows], np.int64))
        return self._edges[c]

    def _event_offset(self, c, row):
        """The record offset of stream ``c`` at ``row``: the index's where it states one there, else the index's at the
        last edge before ``row`` plus the counts of the rows between (one range read of ``<c>_events_count``)."""
        rows, offs = self._event_edges(c)
        i = int(np.searchsorted(rows, row, side="right")) - 1
        a, off = int(rows[i]), int(offs[i])
        if a == row:
            return off
        cnt = self.columns_over([c + EVENT_COUNT_SUFFIX], [(a, int(row))])[c + EVENT_COUNT_SUFFIX]
        return off + int(np.asarray(cnt, np.int64).sum())

    def _events_bytes(self, ranges):
        """The bytes of the events records of the rows ``ranges``, from the index's offsets alone; None where a range
        does not begin and end on rows the index states offsets at."""
        total = 0
        for c, recs in self._event_streams().items():
            rows, offs = self._event_edges(c)
            at = dict(zip(rows.tolist(), offs.tolist()))
            for s, e in ranges:
                if s not in at or e not in at:
                    return None
                total += (at[e] - at[s]) * sum(self._rowbytes(r) for r in recs)
        return total

    def _attach_events(self, arrays, ranges, keep_pools, per_row):
        """The events streams of the rows ``ranges`` put into a view's ``arrays`` in place: each ``<c>_events_count``
        (read per row) replaced by ``<c>_events_offsets`` from 0 (the record columns' ``offsets_dtype``) and the
        records of those rows, each range's one byte range per record column from its offset. With ``keep_pools`` the
        rows whose ``comp_static`` is one of them are kept, of every per-row column and every stream."""
        streams = self._event_streams()
        counts = {c: np.asarray(arrays.pop(c + EVENT_COUNT_SUFFIX), np.int64) for c in streams}
        records, jobs, keys = {}, [], []
        for c, recs in streams.items():
            firsts = [self._event_offset(c, s) for s, _ in ranges]
            at, spans = 0, []
            for (s, e), first in zip(ranges, firsts):
                spans.append((first, int(counts[c][at:at + (e - s)].sum()))); at += e - s
            for name in recs:
                col = self.columns[name]; parts = self._parts(col)
                if len(parts) != 1:
                    raise ValueError(f"events records {name!r}: {len(parts)} parts; a record column is one file")
                p, rb = parts[0], self._rowbytes(name)
                for first, k in spans:
                    if k:
                        jobs.append((p["file"], p["data_offset"] + first * rb, k * rb)); keys.append(name)
        raws = iter(self.src.read_many(jobs)) if jobs else iter(())
        got = {}
        for name in keys:
            got.setdefault(name, []).append(next(raws))
        for c, recs in streams.items():
            for name in recs:
                col = self.columns[name]; dt = np.dtype(col["dtype"]); tail = tuple(col["shape"][1:])
                records[name] = np.frombuffer(b"".join(got.get(name, [])), dt).reshape((-1,) + tail)
        keep = None
        if keep_pools is not None:
            keep = np.isin(np.asarray(arrays[POOL_KEY]).astype(np.int64), keep_pools)
            for n in per_row:
                if n in arrays:
                    arrays[n] = arrays[n][keep]
            for c, recs in streams.items():
                rk = np.repeat(keep, counts[c])
                for name in recs:
                    records[name] = records[name][rk]
                counts[c] = counts[c][keep]
        for c, recs in streams.items():
            off_dt = np.dtype(self.columns[recs[0]].get("offsets_dtype", "int64"))
            arrays[c + "_events_offsets"] = np.r_[0, np.cumsum(counts[c])].astype(off_dt)
        arrays.update(records)
        return keep

    # ---- views
    def _attach_weighted_field(self, arrays, meta, ranges, keep):
        from .weighted_field import WeightedFieldRefused, select_rows

        columns = self._weighted_columns
        plans = {}
        for name, col in columns.items():
            if name.endswith("_codes"):
                continue
            if "parts" in col and all(p["rows"] is not None for p in col["parts"]):
                col = dict(col, per_row=True)
            plans[name] = self._plain_jobs(col, [(0, col["shape"][0])] if col["shape"] else [])
        raws = iter(self.src.read_many([job for plan in plans.values() for job in plan[0]]))
        tables = {}
        for name, (jobs, dtype, shape, spans) in plans.items():
            payloads = [next(raws) for _ in jobs]
            if "sha256" in columns[name]:
                digest = hashlib.sha256()
                for payload in payloads:
                    digest.update(payload)
                if digest.hexdigest() != columns[name]["sha256"]:
                    raise WeightedFieldRefused("weighted_field_escape_digest_mismatch",
                                               f"{self.uri}: {name} differs from its manifest sha256")
            try:
                tables[name] = self._decode_plain(jobs, dtype, shape, spans, iter(payloads))
            except ValueError as error:
                raise WeightedFieldRefused("weighted_field_tensors", f"{self.uri}: {name}: {error}") from error

        def read_codes(name, count, rows):
            col = columns.get(name)
            if col is None or not col["shape"] or col["shape"][0] != count:
                raise WeightedFieldRefused("weighted_field_tensors",
                                           f"{self.uri}: {name} must hold {count} group rows")
            parts = [dict(p, rows=[0, count]) if p["rows"] is None else p for p in self._parts(col)]
            picks = np.split(rows, np.flatnonzero(np.diff(rows) != 1) + 1)
            spans = [(int(p[0]), int(p[-1]) + 1) for p in picks if p.size]
            jobs, dtype, shape, pieces = self._plain_jobs(dict(col, per_row=True, parts=parts), spans)
            return self._decode_plain(jobs, dtype, shape, pieces, iter(self.src.read_many(jobs)))

        row_ranges = [np.arange(start, stop) for start, stop in ranges]
        selected = np.concatenate(row_ranges) if row_ranges else np.empty(0, np.intp)
        arrays.update(select_rows(tables, meta, selected if keep is None else selected[keep], self.n_rows, read_codes))

    def view(self, *, K=None, modes=0, voxels=None, pools=None, contact=False, relaxation=True, ranges=None,
             _weighted_field=True):
        """A :class:`~dmipy_replay.replay.replay.ReplayPack` of the rows and bands asked for: ``K`` bands (rounded up to a stored group; the
        pack's K when None), ``modes`` field modes (0: the field tier left out), the contact tier with ``contact``.
        ``pools`` keeps those pools' rows: by the index where its rows state a pool, else by the per-row
        ``comp_static`` column over the voxels' rows (every row of the voxels is then read). Every events stream
        (RPK.md 9.5.7) is the records of the rows read and their ``<c>_events_offsets`` from 0, as a pack holds them.
        A field view also carries the selected rows of the weighted field, in its stored mode groups."""
        if pools is not None and ranges is not None:
            refuse_per_pool_read(self.meta)
        ranges_given = ranges
        ranges = self.rows_of(voxels, pools) if ranges is None else ranges
        K = self.K if K is None else int(K)
        K_read = next((g for g in self.band_groups if g >= K), self.band_groups[-1])
        M_read = 0 if not modes else next((g for g in self.path_groups if g >= modes), self.path_groups[-1])
        tables = [n for n, c in self.columns.items() if not c["per_row"] and "count" not in c
                  and n not in self._weighted_columns
                  and (contact or not n.rsplit("/", 1)[-1].startswith("blt_"))
                  and (M_read or n.rsplit("/", 1)[-1] != "susc_path_scale")
                  and (self._origins is None or n != self._origins.name)]
        per_row = self._names(K_read, M_read, contact, relaxation)
        keep_pools = None
        if pools is not None and ranges_given is None and any("pool" not in r for r in self._index_rows(voxels, pools)):
            if POOL_KEY not in self.columns:
                raise ValueError(f"pools={sorted(pools)}: the index states no pool for these voxels and the layout has no "
                                 f"{POOL_KEY!r} column to select the pools' rows by")
            keep_pools = sorted(int(p) for p in pools)
        arrays = self.columns_over(per_row + tables, ranges)
        meta = loads_header(json.dumps(self.meta))
        comp = meta["compression"]
        comp["K"] = K_read
        n_b = sum(g <= K_read for g in self.band_groups)
        if comp.get("container"):
            comp["container"] = comp["container"][:n_b]
        pmeta = comp["channels"].get("susc_field_basis") or {}
        n_m = sum(g <= M_read for g in self.path_groups)
        prefixes = [""] + sorted({name.split("/")[0] + "/" for name in arrays
                                  if re.fullmatch(r"s\d+/pos_x(?:_ends)?", name)})
        if self._origins is not None:
            per_row += self._origins.attach(self, arrays, comp, ranges, prefixes, M_read)
        keep = self._attach_events(arrays, ranges, keep_pools, per_row)
        if self._weighted_columns:
            from .weighted_field import CHANNEL, clear_escape_requirement
            if M_read and _weighted_field:
                self._attach_weighted_field(arrays, meta, ranges, keep)
            else:
                comp["channels"].pop(CHANNEL, None)
                clear_escape_requirement(meta)
        for prefix in prefixes:
            step = prefix + "pos_band_scale"
            if step in arrays:
                arrays[step] = np.ascontiguousarray(arrays[step][..., :K_read])
            else:
                for a in "xyz":
                    name = prefix + f"pos_{a}"
                    if name in arrays:
                        arrays[name] = arrays[name][:, :K_read + 2]
                    else:
                        arrays[name] = np.concatenate([arrays.pop(name + "_ends")] +
                                                      [arrays.pop(f"{name}_b{i}") for i in range(n_b)], axis=1)
            if M_read and self._origins is None:
                field = prefix + "susc_path_dct"
                if pmeta.get("container") is None:
                    if field in arrays:
                        arrays[field] = arrays[field][..., :M_read]
                    else:
                        arrays[field] = np.concatenate([arrays.pop(prefix + f"susc_path_m{i}")
                                                        for i in range(n_m)], axis=2)
                step = prefix + "susc_path_scale"
                if step in arrays:
                    arrays[step] = np.ascontiguousarray(arrays[step][..., :M_read])
        if M_read:
            if pmeta.get("container"):
                pmeta["container"] = pmeta["container"][:n_m]
            pmeta["K"] = M_read
        else:
            comp["channels"].pop("susc_field_basis", None)
            comp["channels"].pop("susceptibility_grid", None)
            if self.path_groups:
                meta["view"] = dict(field="unread")
        if not contact:
            comp["channels"].pop("boundary_local_time", None)
        if not self.certified:                                             # the view's header says so, as a plan does
            meta["uncertified"] = _UNCERTIFIED
        from .replay import ReplayPack
        view = ReplayPack(arrays, meta)
        view._reference_loader = self._reference_loader
        view._columnar_view = True
        if pools is not None:
            view._plain_start_pools = tuple(int(pool) for pool in pools)
        view.certificate_limit = self.certificate_limit                    # the certificate's promise, read at open
        return view

    def row_groups(self, chunk_rows=2_000_000, *, voxels=None):
        """The index rows in groups of about ``chunk_rows`` rows, cut on (voxel, pool) boundaries: the groups
        :meth:`iter_views` reads, each a list of the index's ``{ijk, pool, start, end}`` rows in row order,
        restricted to ``voxels`` when given."""
        groups, cur, n = [], [], 0
        for r in self._index_rows(voxels):
            cur.append(r); n += r["end"] - r["start"]
            if n >= chunk_rows:
                groups.append(cur); cur, n = [], 0
        if cur:
            groups.append(cur)
        return groups

    @staticmethod
    def group_ranges(rows):
        """The contiguous row ranges ``(start, end)`` of a group of index rows, adjacent ranges merged."""
        rs = []
        for r in rows:
            if rs and rs[-1][1] == r["start"]:
                rs[-1] = (rs[-1][0], r["end"])
            else:
                rs.append((r["start"], r["end"]))
        return rs

    def iter_views(self, chunk_rows=2_000_000, *, voxels=None, **kw):
        """The pack in row groups of about ``chunk_rows`` on (voxel, pool) boundaries (:meth:`row_groups`; only the
        ``voxels`` asked for when given), each a view (``**kw`` as :meth:`view`), the next group's bytes fetched
        while the current one is contracted; a failed fetch reaches the consumer."""
        for view, _ in self._iter_indexed_views(self.row_groups(chunk_rows, voxels=voxels), **kw):
            yield view

    def _iter_indexed_views(self, groups, *, image_units=False, **kw):
        """Prefetch each view together with the index entries that supplied its rows."""
        import queue
        q = queue.Queue(maxsize=1)

        def fetch():
            try:
                for g in groups:
                    entries = (row for unit in g for row in unit) if image_units else g
                    q.put((self.view(ranges=self.group_ranges(entries), **kw), g))
                q.put(None)
            except BaseException as e:
                q.put(e)
        threading.Thread(target=fetch, daemon=True).start()
        while True:
            v = q.get()
            if v is None:
                return
            if isinstance(v, BaseException):
                raise v
            yield v

    def _image_units(self, voxels):
        """Whole voxel/pool runs in pool-index order. A voxel indexed without pools is read in one unit."""
        by_voxel = {}
        for row in self._index_rows(voxels):
            if row["start"] < row["end"]:
                by_voxel.setdefault(tuple(row["ijk"]), []).append(row)
        for entries in by_voxel.values():
            if any("pool" not in row for row in entries):
                yield entries
            else:
                by_pool = {}
                for row in entries:
                    by_pool.setdefault(int(row["pool"]), []).append(row)
                for pool in sorted(by_pool):
                    yield by_pool[pool]

    def _image_groups(self, voxels, *, chunk_rows, memory_budget_bytes, plan, n_meas, max_meas, backend):
        if chunk_rows is not None:
            limit = chunk_rows
            unit_size = lambda unit, rows: rows
        else:
            limit, unit_size = self._image_memory_cost(memory_budget_bytes, plan, n_meas, max_meas, backend)
        group, size = [], 0
        for unit in self._image_units(voxels):
            rows = sum(row["end"] - row["start"] for row in unit)
            cost = unit_size(unit, rows)
            if chunk_rows is None and group and size + cost > limit:
                yield group
                group, size = [], 0
            group.append(unit)
            size += cost
            if size >= limit:
                yield group
                group, size = [], 0
        if group:
            yield group

    def _image_memory_cost(self, budget, plan, n_meas, max_meas, backend):
        """The available bytes and estimated working bytes of each indivisible read unit."""
        import operator
        try:
            budget = operator.index(budget)
        except TypeError:
            raise ValueError("memory_budget_bytes must be a positive integer") from None
        if budget < 1:
            raise ValueError("memory_budget_bytes must be a positive integer")

        K, modes, contact = plan["K"], plan["modes"], plan["contact"]
        columns = self._names(K, modes, contact, relaxation=True)
        stored = sum(self._rowbytes(name) for name in columns)
        # Allow six equivalents of the stored bytes for live prefetched views, the
        # producer's raw range buffers, and concatenation and assembly copies.
        per_row = 6 * stored
        streams = []
        for name, records in self._event_streams().items():
            edges, offsets = self._event_edges(name)
            streams.append((name + EVENT_COUNT_SUFFIX, dict(zip(edges.tolist(), offsets.tolist())),
                            sum(self._rowbytes(record) for record in records)))
        per_row += 6 * 24 * len(streams)  # counts, their cumulative sums, and offsets

        channels = self.meta["compression"]["channels"]
        contact_meta = channels.get("boundary_local_time") or {}
        if contact_meta.get("mode") == "contact_sum":             # a decoded growth per interval and entry, no bands
            contact_bands = int(contact_meta["n_intervals"]) * len(contact_meta["entries"]) if contact else 0
        else:
            contact_bands = contact_meta.get("K", K) if contact else 0
        field_channels = max(12, len((channels.get("susc_field_basis") or {}).get("channels") or ())) if modes else 0
        pools = len((self.meta.get("substrate") or {}).get("pools") or ()) + 1
        # Charge each row for float64 decode and scale temporaries, weights, phases,
        # relaxation and field terms, pool/half indices and complex reduction terms.
        replay = 8 * (2 * (3 * (K + 2) + modes * field_channels + contact_bands)
                      + 24 + 6 * max_meas + 6 * pools)
        if self._origins is not None:
            windows = len(self._planning_windows())
            replay += 8 * (windows * (2 + 3 * (K + 2) + modes * field_channels) + 2 * max_meas)
            if modes and self._origins.field:
                _, field_rowbytes = self._origins.field_storage(modes)
                replay += 6 * field_rowbytes
        per_row += replay
        if backend == "jax":
            # Padded device inputs and intermediate arrays may coexist with their host copies.
            device = 8 * (12 + 6 * max_meas + 4 * pools)
            per_row += device
            budget -= _ROWS * device
        n_vox = math.prod(self.grid.shape)
        budget -= n_vox * (64 * plan["settings"] * n_meas + 32)

        def unit_size(unit, rows):
            cost = rows * per_row
            if streams:
                ranges = self.group_ranges(unit)
                for count, offsets, record_bytes in streams:
                    for start, end in ranges:
                        if start in offsets and end in offsets:
                            n = offsets[end] - offsets[start]
                        else:
                            counts = self.columns_over([count], [(start, end)])[count]
                            n = int(np.sum(counts, dtype=np.int64))
                        # Raw and assembled records plus float64 event/gate work arrays.
                        cost += n * (6 * record_bytes + 128)
            return cost

        return max(1, budget), unit_size

    def _iter_image_views(self, voxels, *, chunk_rows, memory_budget_bytes, plan, n_meas, max_meas, backend):
        groups = self._image_groups(voxels, chunk_rows=chunk_rows, memory_budget_bytes=memory_budget_bytes,
                                    plan=plan, n_meas=n_meas, max_meas=max_meas, backend=backend)
        for pk, group in self._iter_indexed_views(groups, image_units=True, K=plan["K"], modes=plan["modes"],
                                                  contact=plan["contact"], _weighted_field=False):
            start = 0
            for unit in group:
                end = start + sum(row["end"] - row["start"] for row in unit)
                # BLAS may choose a different contraction kernel at a different batch size.
                # Contract a fixed set of walkers regardless of how many units were fetched.
                view = pk if end - start == pk.n_walkers else pk.walkers(start, end)
                yield view, unit, end == pk.n_walkers
                start = end

    @staticmethod
    def _image_runs(pk, unit):
        """Pool starts in the reduction order, with stable walker order within each pool."""
        if all("pool" in row for row in unit):
            return np.array([0], dtype=np.intp), None
        pools = pk.arrays.get(POOL_KEY)
        if pools is None and "comp_events_offsets" in pk.arrays:
            # The first entry of each C1 events list holds its label at the walk's start.
            heads = pk.arrays["comp_events_offsets"][:-1]
            pools = pk.arrays["comp_events_label"][heads]
        if pools is None:
            return np.array([0], dtype=np.intp), None
        order = np.argsort(pools, kind="stable")
        pools = pools[order]
        return np.flatnonzero(np.r_[True, pools[1:] != pools[:-1]]), order

    @takes_tissue_dictionary(weighted=True)
    def replay_weighted(self, seq, *, tissue, voxels=None, v_budget, weights_tol, scanner=None, orientation=None,
                        complex_signal=False, strata=None, tol=None, K=None, modes=None, floor_max=None,
                        allow_uncertified=False, max_walkers=DEFAULT_WEIGHTED_WALKERS):
        """Read the layout's stored weights at `tissue.kappa_target` in m/s.

        Returns the same `WeightedVoxels` as `ReplayPack.replay_weighted_voxels`, its voxel axis in the order asked (the layout's
        own when `voxels` is None) and named in its `voxels`.
        Select a voxel by its (i, j, k) triple or pass a list of triples. By default read every indexed voxel.
        All selected walkers are held in memory at once, and time and memory grow with their number. More than
        `max_walkers` are refused before any row is read, with the count; None reads any number. Voxels are
        independent: a large pack is read in a loop over its voxels.
        With a susceptibility the field modes are planned before any is read, from the variances the layout states: the
        fewest whose estimated error is at most `tol` (0.25 when not stated) of the voxel floor, as `image` plans them.
        `modes` states the number instead. `read_plan` says how many of how many were read, and the estimated error of
        the rest (`mode_error`), which stands beside a plan's `floor` and is not in it. More than 2 GB of them (walkers x modes x channels x 8 bytes) are refused before any row is read, unless
        `max_walkers` is None. Several poses at once need every mode.
        `strata`, when supplied, labels the selected walkers in the layout's row order, whatever the order asked. Every selected voxel
        must be served, and a refusal names the affected coordinates. For the bands `K` and `tol` have the meaning
        they have in `ReplayPack.replay_weighted`. The layout may fetch an entire stored band or mode group.
        """
        from ..phantom.partition import whole_cell_grid
        from .planning import PLAN_TOL, fewest, planned
        from .replay import ReplayPack, _duration, field_envelope_of, field_term
        from .weights.column import CodecRefusal
        from .weights.columnar import ColumnarWeights, ColumnarWeightsRefusal, walker_signals
        from .weights.pack import FLAG
        from .weights.read import (
            _check_weighted_certificate, _weighted_limits, _weighted_target, _weighted_tissue,
            _weighted_voxel_result, voxel_counts_refusal,
        )
        from .weights.reader import WeightsRefusal

        if max_walkers is not None and not (isinstance(max_walkers, (int, float, np.integer, np.floating)) and max_walkers >= 1 and max_walkers % 1 == 0):
            raise ValueError(f"max_walkers = {max_walkers!r}: a whole number of walkers, or None for any number")
        _check_weighted_certificate(self, floor_max)
        if (self.meta.get("replay_envelope") or {}).get(FLAG) is not True:
            raise CodecRefusal("weights_column_absent", "this replay pack is read at its walked permeability by image()")
        plain = _weighted_tissue(self.meta, tissue, columnar=True)
        weights: ColumnarWeights = self._columnar_weights
        waveform = seq.waveform if hasattr(seq, "waveform") else seq
        duration = _duration(waveform)
        try:
            indices, _ = weights._selection(voxels)
        except ColumnarWeightsRefusal as error:
            if error.name != "columnar_weights_voxel_unknown":
                raise
            requested, _ = weights._voxel_list(voxels)
            missing = [ijk for ijk in requested if ijk not in weights._voxel]
            if all(all(0 <= i < size for i, size in zip(ijk, self.grid.shape)) for ijk in missing):
                raise WeightsRefusal("weights_voxel_without_walkers", f"voxels {missing}") from error
            raise
        selected = [weights._ijk[v] for v in indices]
        if not selected:
            raise ColumnarWeightsRefusal("columnar_weights_voxels_empty")
        counts = np.diff(weights.voxel_start)[indices]
        if max_walkers is not None and counts.sum() > max_walkers:
            raise ValueError(f"weighted_read_large: {len(selected)} voxels hold {counts.sum():,} walkers, above max_walkers = "
                             f"{max_walkers:,}, and time and memory grow with them. Read some with voxels=, one after another, "
                             f"or pass max_walkers=None")
        probe = weights._probe()
        table = _weighted_target(probe, tissue, self.diffusivity)
        try:
            outside, uncertified, limit, source, line_limit = _weighted_limits(
                self, probe, table, duration, floor_max, allow_uncertified, keep_sealed=True)
        except WeightsRefusal as error:
            if error.name != "weights_target_outside_declared_range":
                raise
            detail = f"voxels {selected}" if not error.detail else f"voxels {selected}: {error.detail}"
            raise WeightsRefusal(error.name, detail) from error

        if whole_cell_grid(self.meta) is not None and (len(selected) != 1 or counts[0] != self.n_rows):
            raise ValueError("voxel_finer_than_certified: the certificate covers one voxel containing the whole cell")
        labels = np.repeat(np.arange(len(selected)), counts)
        if strata is not None and np.shape(strata) != labels.shape:
            raise ValueError(f"strata: one label per selected walker, expected shape {labels.shape}")
        bad = voxel_counts_refusal(labels, len(selected), strata, voxel_names=selected)
        if bad is not None:
            raise bad

        field = field_term(self.susceptibility_field, plain, scanner, field_envelope_of(self.meta))
        all_poses = ReplayPack._as_distribution(orientation) is not None
        if K is not None and not 0 <= int(K) <= self.K:
            raise ValueError(f"K = {K} is outside 0 .. {self.K}, the bands this pack stores")
        field_modes = self.path_groups[-1] if self.path_groups else 0
        if field.active and modes is not None and not 0 <= int(modes) <= field_modes:
            raise ValueError(f"modes = {modes} is outside 0 .. {field_modes}, the field modes this pack stores")
        contact, relax = self._tiers_of(plain)
        view_modes, left_out, chosen, held_to = 0, 0.0, "planned", {}
        if field.active and all_poses:
            view_modes, chosen = field_modes, "full"
        elif field.active:
            errors = self._mode_errors(waveform, scanner, plain)
            if modes is None:
                floor, why = (self.planning_floor() if self.floor is not None else (floor_max, "floor_max= (the caller's)"))
                if floor is None:
                    raise ValueError("plan_needs_voxel_floor: this layout states no voxel floor to plan its field modes on: "
                                     "state modes= or floor_max=")
                share = PLAN_TOL if tol is None else float(tol)
                modes, left_out = fewest(errors, self.path_groups, share * floor)
                held_to = dict(tol=share, floor=float(floor), floor_source=why)
            else:
                left_out, chosen = float(errors[int(modes)]), "explicit"
            view_modes = max(int(modes), 1)
        channels = len(self.meta["columnar"]["path_mode_variance"]) if field.active else 0
        held = int(counts.sum()) * view_modes * channels * 8
        if max_walkers is not None and held > WEIGHTED_FIELD_BYTES:
            raise ValueError(f"weighted_read_large: {counts.sum():,} walkers x {view_modes:,} field modes x {channels} channels x 8 "
                             f"bytes = {held / 1e9:.1f} GB, above {WEIGHTED_FIELD_BYTES / 1e9:.0f} GB, and memory grows to some "
                             f"three times that. Read fewer voxels at a time with voxels=, or fewer modes with modes=, or "
                             f"pass max_walkers=None")
        view = self.view(voxels=selected, K=None if all_poses else K, contact=contact, relaxation=relax, modes=view_modes)
        view._plan_for_read(waveform, tissue=plain, scanner=scanner, orientation=orientation, tol=tol, K=K, modes=modes)
        wr = weights._replay_weights(selected, table, duration, probe, outside=outside)
        w, ew, E = walker_signals(view, waveform, tissue=plain, scanner=scanner, orientation=orientation,
                                  tol=tol, K=K, modes=modes)
        if field.active and not all_poses:              # the view held the planned modes only: the plan says what it left
            E = planned(np.asarray(E), replace(
                E.plan, modes=int(modes), modes_stored=int(field_modes), mode_error=left_out, modes_chosen=chosen,
                mode_variance="stored: header columnar.path_mode_variance (worst case over channels)",
                cutoff_error=tuple(e - E.plan.mode_error + left_out for e in E.plan.cutoff_error), **held_to))
        read = _weighted_voxel_result(w, ew, E, wr, labels, len(selected), v_budget=v_budget, weights_tol=weights_tol,
                                      strata=strata, complex_signal=complex_signal, outside=outside,
                                      uncertified=uncertified, limit=limit, limit_src=source, line_limit=line_limit,
                                      voxel_names=selected)
        return read if voxels is None else read.in_order_of(weights._voxel_list(voxels)[0])

    # ---- the image loop
    def image(self, seq, *, tissue=None, scanner=None, settings=None, tol=0.25, voxels=None, chunk_rows=None,
              memory_budget_bytes=DEFAULT_IMAGE_MEMORY_BUDGET, backend="numpy", progress=None, floor=None):
        """``(S, floor, plan)``: the signal of every voxel of the grid under ``seq`` (one sequence or a list, their
        measurements side by side; NaN where the pack has none, and outside ``voxels`` when given), the
        certificate's floor beside it (the worst pool's; NaN in every voxel of a layout that stores no per-voxel
        certificate), and the plan with what was read. One pass over the rows:
        each walker's phase and weight (:meth:`ReplayPack.walker_phases`) on the host, the exponential and the sum
        over each (voxel, pool) run by ``backend`` (:attr:`IMAGE_BACKENDS`), then the pool partials added in pool-index
        order. With ``settings`` (a list of ``(tissue, scanner)``) every setting's volume comes from the same pass
        and the settings differ only in what is applied
        to the rows -- and ``S`` gains a leading axis. ``progress(rows, bytes, seconds)`` is called after every
        row group. ``seq`` a :class:`~dmipy_replay.replay.study.Study` is :meth:`image_study`'s. ``backend`` is
        ``"numpy"`` unless ``"jax"`` (the ``jax`` extra) is stated. The rows are
        planned (:meth:`plan`): a layout that states no per-voxel floor needs ``floor=`` stated.
        Fetch groups are sized to an estimated working-memory budget of 2 GB (2,000,000,000 bytes).
        Raise ``memory_budget_bytes`` to read larger groups or set ``chunk_rows`` to override the budget.
        A single voxel/pool run (a whole voxel when indexed without pools) is read even if it exceeds the budget."""
        from .study import Study
        from .host_dither import has_dither
        if isinstance(seq, Study):
            return self.image_study(seq, tol=tol, chunk_rows=chunk_rows, memory_budget_bytes=memory_budget_bytes,
                                    backend=backend, progress=progress, floor=floor)
        backend_sums = self.IMAGE_BACKENDS[backend]
        seqs = list(seq) if isinstance(seq, (list, tuple)) else [seq]
        multi = settings is not None; settings = list(settings) if multi else [(tissue, scanner)]
        t0 = time.time(); plans = [self.plan(s, tissue=t_, scanner=B_, tol=tol, voxels=voxels, floor=floor) for s in seqs for t_, B_ in settings]
        plan = max(plans, key=lambda p: (p["K"], p["modes"]))
        plan = dict(plan, K=max(p["K"] for p in plans), modes=max(p["modes"] for p in plans), contact=any(p["contact"] for p in plans), settings=len(settings))
        sums_of = backend_sums()
        self.src.bytes_read = self.src.requests = 0
        n_meas = sum(int(np.asarray(s.G_eff).shape[0]) for s in seqs); n_vox = int(np.prod(self.grid.shape))
        num = np.zeros((len(settings), n_vox, n_meas), complex); den = np.zeros(n_vox); rows = 0
        max_meas = max(np.asarray(s.G_eff).shape[0] for s in seqs)
        for pk, unit, group_done in self._iter_image_views(voxels, chunk_rows=chunk_rows,
                                                          memory_budget_bytes=memory_budget_bytes,
                                                          plan=plan, n_meas=n_meas, max_meas=max_meas, backend=backend):
            starts, order = self._image_runs(pk, unit)
            voxel = np.ravel_multi_index(unit[0]["ijk"], self.grid.shape)
            walker_read = pk.walker_signals if has_dither(pk.meta) else pk.walker_phases
            for si, (t_, B_) in enumerate(settings):
                col = 0
                for s in seqs:
                    w, ew, p = walker_read(s, tissue=t_, scanner=B_, tol=None, _band_checked=True)
                    if order is not None:
                        ew, p = ew[order], p[order]
                    sums = sums_of(np.asarray(p), np.asarray(ew, np.float64), starts)
                    end = col + p.shape[1]
                    for partial in sums:
                        num[si, voxel, col:end] += partial
                    col = end
            if order is not None:
                w = w[order]
            for partial in np.add.reduceat(w, starts):
                den[voxel] += partial
            rows += pk.n_walkers
            if group_done and progress:
                progress(rows, self.src.bytes_read, time.time() - t0)
        S = np.full((len(settings), n_vox, n_meas), np.nan); m = den > 0; S[:, m] = np.abs(num[:, m] / den[m][None, :, None])
        floor = np.full(n_vox, np.nan)
        if "voxel_certificate" in self.columns:                        # a layout of no per-voxel certificate states no floor
            cert = self.columns_over(["voxel_ijk", "voxel_certificate"], [(0, 0)])
            vi = np.ravel_multi_index(np.asarray(cert["voxel_ijk"]).T, self.grid.shape)
            fl = np.asarray(cert["voxel_certificate"])[:, :, 1]; known = np.isfinite(fl).any(axis=1)
            floor[vi[known]] = np.nanmax(fl[known], axis=1)
        plan.update(bytes_read=self.src.bytes_read, requests=self.src.requests, seconds=time.time() - t0, rows=rows)
        S = S.reshape((len(settings),) + tuple(self.grid.shape) + (n_meas,))
        return (S if multi else S[0]), floor.reshape(self.grid.shape), plan

    def image_study(self, study, *, tol=0.25, chunk_rows=None, memory_budget_bytes=DEFAULT_IMAGE_MEMORY_BUDGET,
                    backend="numpy", progress=None, floor=None):
        """``(S, floor, plan)`` for a :class:`~dmipy_replay.replay.study.Study` (dmipy-sim#297): ``S`` is
        ``(pairs, *grid, n_meas)``, ``floor`` ``(pairs, *grid)`` the split-half floor of each volume (alternating rows of a
        voxel in two halves, ``max_m |S_a - S_b| / 2`` on the S0-normalised signal), ``plan`` what was read. One pass
        over the rows: per run the primitives of every acquisition once (the bands and the path channel
        contracted, the exposures and the contact read), and for each (tissue, scanner) pair an elementwise
        term and two sums per pool, added in pool-index order. The sums run on ``"numpy"`` (the default) or ``"jax"``
        (the ``jax`` extra, in double precision on its default device), where it is stated. ``floor`` is :meth:`plan`'s.
        Fetch groups use the same estimated 2 GB budget and ``chunk_rows`` override as :meth:`image`."""
        import functools
        from .host_dither import has_dither
        if backend not in ("numpy", "jax"):
            raise ValueError(f"backend is 'numpy' or 'jax', got {backend!r}")
        pairs = [study.resolved(k) for k in range(len(study))]
        plans = [self.plan(a.waveform, tissue=t_, scanner=s_, tol=tol, floor=floor) for a in study.protocol for t_, s_ in pairs]
        plan = dict(plans[0], K=max(p["K"] for p in plans), modes=max(p["modes"] for p in plans), contact=any(p["contact"] for p in plans),
                    relaxation=any(p["relaxation"] for p in plans), settings=len(pairs), study=study.to_meta())
        if backend == "jax":
            from .._extras import need
            jax = need("jax")
            jnp = jax.numpy
            was_x64 = bool(jax.config.read("jax_enable_x64"))
            jax.config.update("jax_enable_x64", True)
            put, f64 = jnp.asarray, jnp.float64
        else:
            put, f64 = np.asarray, np.float64
        try:
            self.src.bytes_read = self.src.requests = 0; t0 = time.time()
            n_meas = study.protocol.n_meas; n_vox = int(np.prod(self.grid.shape))
            num = np.zeros((len(pairs), 2, n_vox, n_meas), complex); den = np.zeros((2, n_vox)); rows = 0

            def pair_terms(xp, phi, fi, fa, et2, et1, ct, ct1, w, terms):
                """``Primitives.signals`` per row: `(ew[:, None] * E)`, with every term taken from
                :meth:`~dmipy_replay.replay.primitives.Primitives.reduction_terms` and none re-derived here."""
                a_i, a_a, rho_D, rho1_D, invT2, invT1, amp, vox = terms
                logw = -(et2 @ invT2) - (et1 @ invT1) + rho_D * ct + rho1_D * ct1
                ph = phi + (a_i * fi + a_a * fa)[:, None]
                E = xp.exp(1j * ph) * vox[None, :]                        # replay._signal_factor
                return E * (amp * w * xp.exp(logw))[:, None]

            if backend == "jax":
                @functools.partial(jax.jit, static_argnums=(10,))
                def pair_sums(phi, fi, fa, et2, et1, ct, ct1, w, seg2, terms, n_seg2):
                    """The rows' terms summed per pool and half on the device."""
                    return jax.ops.segment_sum(pair_terms(jnp, phi, fi, fa, et2, et1, ct, ct1, w, terms), seg2,
                                               num_segments=n_seg2)
            else:
                def pair_sums(phi, fi, fa, et2, et1, ct, ct1, w, seg2, terms, n_seg2):
                    """The rows' terms summed per pool and half on the host."""
                    E = pair_terms(np, phi, fi, fa, et2, et1, ct, ct1, w, terms)
                    out = np.zeros((n_seg2, E.shape[1]), E.dtype)
                    np.add.at(out, seg2, E)
                    return out
            seen = np.zeros(n_vox, dtype=np.intp)
            max_meas = max(sl.stop - sl.start for sl in study.protocol.slices)
            for pk, unit, group_done in self._iter_image_views(None, chunk_rows=chunk_rows,
                                                              memory_budget_bytes=memory_budget_bytes,
                                                              plan=plan, n_meas=n_meas, max_meas=max_meas, backend=backend):
                n = pk.n_walkers
                voxel = np.ravel_multi_index(unit[0]["ijk"], self.grid.shape)
                starts, order = self._image_runs(pk, unit)
                n_seg = len(starts)
                half = (seen[voxel] + np.arange(n)) % 2
                seen[voxel] += n
                if order is not None:
                    half = half[order]
                seg = np.repeat(np.arange(n_seg), np.diff(np.r_[starts, n]))
                n_pad, s_pad = n, n_seg
                if backend == "jax":
                    n_pad = -(-n // _ROWS) * _ROWS
                    s_pad = -(-(n_seg + 1) // _SEGS) * _SEGS
                seg2 = np.full(n_pad, 2 * n_seg, np.int32); seg2[:n] = 2 * seg + half
                w_all = None
                for a, sl in zip(study.protocol, study.protocol.slices):
                    if has_dither(pk.meta):
                        for k, (t_, s_) in enumerate(pairs):
                            w_all, ew, E = pk.walker_signals(a.waveform, tissue=t_, scanner=s_, tol=None, _band_checked=True)
                            terms = E * ew[:, None]
                            if order is not None:
                                terms = terms[order]
                            if backend == "jax":
                                sums = np.asarray(jax.ops.segment_sum(put(terms), put(seg2[:n]), num_segments=2 * n_seg))
                            else:
                                sums = np.zeros((2 * n_seg, terms.shape[1]), complex)
                                np.add.at(sums, seg2[:n], terms)
                            num[k, :, voxel, sl] += sums.reshape(n_seg, 2, -1).sum(axis=0)
                        continue
                    prim = pk.walker_primitives(a, tol=None, _band_checked=True); w_all = prim.w
                    prim.refuse_bound_pool([t_ for t_, _ in pairs], "image_study")
                    def pad(x, shape):
                        padded = np.zeros((n_pad,) + shape)
                        if x is not None:
                            padded[:n] = x if order is None else x[order]
                        return padded
                    n_pools = prim.n_pools or 1
                    phi = pad(prim.phi, (prim.phi.shape[1],)); fi = pad(prim.field_iso, ()); fa = pad(prim.field_aniso, ())
                    et2 = pad(prim.exposure_t2, (n_pools,)); et1 = pad(prim.exposure_t1, (n_pools,))
                    ct = pad(prim.contact, ()); ct1 = pad(prim.contact_t1, ()); w = pad(prim.w, ())
                    dev = [put(x) for x in (phi, fi, fa, et2, et1, ct, ct1, w)] + [put(seg2)]
                    for k, (t_, s_) in enumerate(pairs):
                        rt = prim.reduction_terms(t_, s_)                        # every per-pair term, resolved once
                        terms = (f64(rt["a_iso"]), f64(rt["a_aniso"]), f64(rt["rho2_over_D"]),
                                 f64(rt["rho1_over_D"]), put(rt["invT2"]), put(rt["invT1"]),
                                 f64(rt["amplitude"]), put(np.asarray(rt["voxel"], np.float64)))
                        sums = np.asarray(pair_sums(*dev, terms, 2 * s_pad))[:2 * n_seg].reshape(n_seg, 2, -1)
                        for partial in sums:
                            num[k, :, voxel, sl] += partial
                wh = np.zeros((2, n))
                wh[half, np.arange(n)] = w_all if order is None else w_all[order]
                for partial in np.add.reduceat(wh, starts, axis=1).T:
                    den[:, voxel] += partial
                rows += n
                if group_done and progress:
                    progress(rows, self.src.bytes_read, time.time() - t0)
            S = np.full((len(pairs), n_vox, n_meas), np.nan); floor = np.full((len(pairs), n_vox), np.nan)
            both = (den > 0).all(0); any_ = den.sum(0) > 0
            tot = num.sum(1); S[:, any_] = np.abs(tot[:, any_] / den.sum(0)[any_][None, :, None])
            Sa = np.abs(num[:, 0][:, both] / den[0][both][None, :, None]); Sb = np.abs(num[:, 1][:, both] / den[1][both][None, :, None])
            floor[:, both] = 0.5 * np.abs(Sa - Sb).max(-1)
            plan.update(bytes_read=self.src.bytes_read, requests=self.src.requests, seconds=time.time() - t0, rows=rows)
            return S.reshape((len(pairs),) + tuple(self.grid.shape) + (n_meas,)), floor.reshape((len(pairs),) + tuple(self.grid.shape)), plan
        finally:
            if backend == "jax":
                jax.config.update("jax_enable_x64", was_x64)


def open_columnar(uri, *, revision=None, workers=8, allow_uncertified=False, route=COLUMNAR_ROUTE):
    """The columnar layout at ``uri`` (a directory, or ``hf://owner/name/prefix``) as a :class:`ColumnarPack`; a header
    without a certified per-voxel floor is refused unless ``allow_uncertified`` (:class:`ColumnarPack`). ``route``: the
    opening route's name, for a header's route features (None but on the route that reads them)."""
    return ColumnarPack(uri, revision=revision, workers=workers, allow_uncertified=allow_uncertified, route=route)


def __getattr__(name):
    from .._moved import refuse
    raise refuse(__name__, name)
