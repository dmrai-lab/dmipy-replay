"""The weight column inside the replay pack, read lazily.

A replay pack that carries the column states it twice, and both must agree: the tier flag
``replay_envelope.permeability_weights`` (``true``) and the channel block ``compression.channels.permeability_weights``
(:data:`CHANNEL`): the column's header (:func:`~dmipy_replay.replay.weights.column.check_header`), and per level the order of
its fields inside a chunk, each field's lane per segment and each segment's stream bytes. Per (level, segment) the file holds
one uint8 stream ``wcol_<level>_s<seg:03d>`` -- the level's fields **chunk-major**, each piece one deflated
``bitshuffle-zlib`` chunk -- and one int64 table ``wcol_<level>_s<seg:03d>_chunks`` of the pieces' byte offsets
(``c n_fields + f``, the last entry the stream's length); the walker level also holds ``wcol_walker_s<seg:03d>_trials``, the
walker's trial count of the segment (uint32), used by :func:`trial_counts`. A walker prefix of ``n``
walkers is the stream's bytes ``[0, table[ceil(n / chunk_walkers) n_fields])``, one range.

**The rung tables.** The stored header's designs state their rung table by ``rungs_shape`` ``[K, n_objects]`` and
``rungs_sha256`` (the SHA-256 of the float64 little-endian table in C order), never the table itself; the pack holds each
distinct table once, as the float64 tensor ``wref_rungs_d<i>`` (:data:`RUNGS_PREFIX`), ``i`` the table's place among the
designs' distinct digests in the order of their first design. A read takes every design's ``rungs`` from that tensor, held
to the digest (:func:`resolve_header`); a pack whose designs state a table it does not carry is refused by name
(``weights_rung_table_missing``), and so is a tensor that is not the stated table (``weights_rung_table_mismatch``).

* :func:`resolve_header` -- the column's header as a read holds it: the stored header with each design's ``rungs`` taken
  from the pack's rung table tensor and held to its digest;
* :func:`column_block` -- the channel block of a pack's metadata, ``None`` where the pack states no column, refused by name
  (``weights_column_inconsistent``) where the flag, the block and the tensors disagree;
* :class:`PackStreams` -- the column's streams as :class:`~dmipy_replay.replay.weights.column.Encoded` reads them, pulled from
  a :class:`Source` only when a level and segment is first read (its table, then its stream's prefix), with the bytes pulled
  counted (:attr:`PackStreams.bytes_pulled`) and the bytes a read will pull stated before it (:meth:`PackStreams.nbytes`);
* :class:`ArraySource` -- the tensors of a pack read from a file (the arrays a safetensors file maps); the remote reader
  (:class:`~dmipy_replay.replay.remote.RemotePack`) is the other source, by HTTP byte range.

The column is never one of the pack's path arrays: its tensors are not walker-leading (a stream's length is bytes).
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping

import numpy as np

from .column import (CodecRefusal, DESIGN_OPTIONAL, Encoded, LEVELS, _is_int, _no_other_keys, check_header,
                     check_lane, has_walker_sets, reject_epoch_design, walker_chunks)
from .seeded import BETA_TABLE, DESIGN_A_MASK, checked_reference, density_name

CHANNEL = "permeability_weights"
METHOD = "weight_column"
CODEC = "bitshuffle-zlib"
FLAG = "permeability_weights"
PREFIX = "wcol_"
BLOCK_FIELDS = ("method", "codec", "header", "fields", "bits", "bytes")
#: the prefix of the pack's rung table tensors: ``wref_rungs_d<i>``, one per distinct table of the designs
RUNGS_PREFIX = "wref_rungs_d"
#: a stored design's fields (the header a read holds has ``rungs`` in place of the last two but one, :func:`resolve_header`)
STORED_DESIGN_FIELDS = ("walkers", "kind", "rungs_shape", "rungs_sha256", "fractions")
#: the dtype of a rung table tensor, the bytes its digest is of
RUNGS_DTYPE = np.dtype("<f8")


def fields(level, n_modes):
    """The streams of ``level`` in their order inside a chunk."""
    q = [f"q{m + 1}" for m in range(n_modes)]
    return {"walker": ["ng"] + q, "object": ["count", "obj", "ng"] + q, "band": ["count", "band", "ng"] + q,
            "cell": ["count", "obj", "mask", "ng"] + q}[level]


def stream_name(level, seg):
    return f"{PREFIX}{level}_s{int(seg):03d}"


def table_name(level, seg):
    return stream_name(level, seg) + "_chunks"


def trials_name(seg):
    """The walker level's trial counts of segment ``seg``."""
    return stream_name("walker", seg) + "_trials"


def _trial_segments(band_edges, bands_per_segment, end_steps):
    edges = list(band_edges)
    segments = []
    for end in end_steps:
        try:
            band = edges.index(end)
        except ValueError:
            raise ValueError(f"end_steps: {end} is not a band edge of the column {edges}") from None
        segments.append(-(-band // bands_per_segment))
    return segments


def trial_counts(tensors, band_edges, bands_per_segment, end_steps, n_walkers):
    """Per-walker int64 trial counts, one row per end step, through each end's last reached segment.

    An end step must be a band edge. If it falls inside a segment, the whole segment counts.
    """
    segments = _trial_segments(band_edges, bands_per_segment, end_steps)
    out = np.zeros((len(segments), n_walkers), np.int64)
    for s in range(max(segments, default=0)):
        name = trials_name(s)
        if name not in tensors:
            raise ValueError(f"weights_trials_absent: {name}")
        counts = np.asarray(tensors[name])
        if counts.shape != (n_walkers,) or counts.dtype != np.dtype("<u4"):
            raise ValueError(f"weights_trials_shape: {name}: expected uint32 {(n_walkers,)}, got {counts.dtype} {counts.shape}")
        counts = counts.astype(np.int64, copy=False)
        for i, stop in enumerate(segments):
            if s < stop:
                out[i] += counts
    return out


def rungs_name(i):
    """The rung table tensor of the ``i``-th distinct table of the designs."""
    return f"{RUNGS_PREFIX}{int(i)}"


def is_column_tensor(name):
    """Whether tensor ``name`` is one of the weight column's (a stream, a chunk table or a rung table)."""
    return name == BETA_TABLE or str(name).startswith(PREFIX) or str(name).startswith(RUNGS_PREFIX)


def rungs_sha256(table):
    """The digest a design states of its rung table: SHA-256 (hex) of the table's float64 little-endian bytes in C order.
    ``table`` must already be float64 little-endian: it is never converted, so the digest is of the bytes the pack holds."""
    t = np.asarray(table)
    if t.dtype != RUNGS_DTYPE:
        raise ValueError(f"a rung table is float64 little-endian; got {t.dtype}")
    return hashlib.sha256(np.ascontiguousarray(t).tobytes()).hexdigest()


def stored_tables(h):
    """``[(digest, (K, n_objects))]``: the distinct rung tables the stored header ``h``'s designs state, in the order of their
    first design (table ``i`` is the tensor :func:`rungs_name` ``(i)``). Refused by name: a design that lacks a field
    (``weights_header_field_missing``), holds a key the stored form does not have -- the table itself, ``rungs``, among them --
    or states a shape that is not ``[K >= 1, n_objects]`` or a digest that is not 64 lowercase hex digits
    (``weights_header_field_invalid``); one digest stated with two shapes (``weights_header_field_invalid``)."""
    if not isinstance(h, dict):
        raise CodecRefusal("weights_header_field_invalid", "header: an object")
    if "reference" not in h:
        raise CodecRefusal("weights_header_field_missing", "reference")
    ref = h["reference"]
    if not isinstance(ref, dict):
        raise CodecRefusal("weights_header_field_invalid", "reference: an object")
    if "designs" not in ref:
        raise CodecRefusal("weights_header_field_missing", "reference.designs")
    ds = ref["designs"]
    if not isinstance(ds, list) or not ds:
        raise CodecRefusal("weights_header_field_invalid", "reference.designs: a non-empty list")
    for i, d in enumerate(ds):
        if isinstance(d, dict):
            reject_epoch_design(d, f"reference.designs[{i}]")
    n_obj = h.get("n_objects")
    out = {}
    for i, d in enumerate(ds):
        p = f"reference.designs[{i}]"
        if not isinstance(d, dict):
            raise CodecRefusal("weights_header_field_invalid", f"{p}: an object")
        miss = [f"{p}.{f}" for f in STORED_DESIGN_FIELDS if f not in d]
        if miss:
            raise CodecRefusal("weights_header_field_missing", ", ".join(miss))
        _no_other_keys(d, f"{p}.", STORED_DESIGN_FIELDS + DESIGN_OPTIONAL)
        shape, dig = d["rungs_shape"], d["rungs_sha256"]
        if not (isinstance(shape, list) and len(shape) == 2 and all(_is_int(x) for x in shape) and shape[0] >= 1
                and shape[1] == n_obj):
            raise CodecRefusal("weights_header_field_invalid", f"{p}.rungs_shape = {shape!r}: [K >= 1, n_objects = {n_obj}]")
        if not (isinstance(dig, str) and len(dig) == 64 and all(c in "0123456789abcdef" for c in dig)):
            raise CodecRefusal("weights_header_field_invalid", f"{p}.rungs_sha256 = {dig!r}: 64 lowercase hex digits")
        if out.setdefault(dig, tuple(shape)) != tuple(shape):
            raise CodecRefusal("weights_header_field_invalid", f"{p}.rungs_shape = {shape!r}: another design states the "
                               f"digest {dig} with the shape {list(out[dig])}")
    return list(out.items())


def _shaped_header(h):
    """The stored header ``h`` with each design's table stood in for by zeros of its stated shape (a broadcast view, no
    memory): what :func:`~dmipy_replay.replay.weights.column.check_header` checks the layout and the designs' form on before
    the tables are read. The tables' values are checked on the header :func:`resolve_header` returns."""
    tables = {digest: np.broadcast_to(np.float64(0.0), shape) for digest, shape in stored_tables(h)}
    ds = [{**{k: v for k, v in d.items() if k not in ("rungs_shape", "rungs_sha256")},
           "rungs": tables[d["rungs_sha256"]]} for d in h["reference"]["designs"]]
    return {**h, "reference": {**h["reference"], "designs": ds}}


def resolve_header(h, source):
    """The column's header as a read holds it: the stored header ``h`` with each design's ``rungs_shape`` and
    ``rungs_sha256`` replaced by ``rungs``, the pack's tensor :func:`rungs_name` ``(i)`` of its table (read-only; designs
    of one table share one array), checked by :func:`~dmipy_replay.replay.weights.column.check_header`. Refused by name
    (``weights_rung_table_mismatch``): a tensor that is not float64, not of the stated shape, or whose SHA-256
    (:func:`rungs_sha256`) is not the stated digest."""
    tables = {}
    for i, (dig, shape) in enumerate(stored_tables(h)):
        t = np.asarray(source.rungs(rungs_name(i)))
        if t.dtype != RUNGS_DTYPE or t.shape != shape:
            raise CodecRefusal("weights_rung_table_mismatch", f"{rungs_name(i)}: {t.dtype} {t.shape}, the designs state float64 "
                               f"{shape}")
        got = rungs_sha256(t)
        if got != dig:
            raise CodecRefusal("weights_rung_table_mismatch", f"{rungs_name(i)}: sha256 {got}, the designs state {dig}")
        t = np.array(t, copy=True)
        t.setflags(write=False)
        tables[dig] = t
    ds = [{**{k: v for k, v in d.items() if k not in ("rungs_shape", "rungs_sha256")}, "rungs": tables[d["rungs_sha256"]]}
          for d in h["reference"]["designs"]]
    return check_header({**h, "reference": {**h["reference"], "designs": ds}})


def column_declaration(meta):
    """Check the file's C5 declarations without inspecting any tensor descriptor or data."""
    envelope = meta.get("replay_envelope") or {}
    channels = (meta.get("compression") or {}).get("channels") or {}
    flag = envelope.get(FLAG, False)
    if flag is False and CHANNEL not in channels:
        return None
    if flag is not True or not isinstance(channels.get(CHANNEL), dict):
        raise CodecRefusal("weights_column_inconsistent", f"replay_envelope.{FLAG} = {flag!r} and the channel block "
                           f"{'present' if CHANNEL in channels else 'absent'}: a true flag requires an object block")
    return channels[CHANNEL]


def has_seeded_column(meta):
    channels = (meta.get("compression") or {}).get("channels") or {}
    block = channels.get(CHANNEL)
    return isinstance(block, dict) and has_walker_sets(block.get("header"))


def check_column_declaration(meta, tensors):
    """Check C5 agreement using the flag, block type and presence of reserved tensor names."""
    block = column_declaration(meta)
    if (block is not None) != any(is_column_tensor(name) for name in tensors):
        raise CodecRefusal("weights_column_inconsistent", "the C5 declaration and the presence of C5 tensors disagree")


def require_column_declaration(meta):
    block = column_declaration(meta)
    if block is None:
        raise CodecRefusal("weights_column_absent", "this replay pack is read at its walked permeability by replay()")
    return block


def column_block(meta, tensors):
    """The channel block of the column the pack with metadata ``meta`` and tensor names ``tensors`` carries, or ``None``
    when it carries none (the flag ``false``, or flag, block and tensors all absent). Refused by name
    (``weights_column_inconsistent``): a flag without a block or a block without the flag, a block that lacks a field, a
    method or codec this reader does not implement, fields out of the order a chunk holds them in, a tensor of a level and
    segment the header names missing (a stream, its chunk table, and for the walker level its trial counts), or a ``wcol_``
    or ``wref_rungs_d`` tensor the block does not name; (``weights_rung_table_missing``) a rung table tensor
    (:func:`rungs_name`) of a table the designs state, missing. The header is checked in its stored form
    (:func:`stored_tables`); the tables' values when a read takes them (:func:`resolve_header`)."""
    names = set(tensors)
    ours = {n for n in names if is_column_tensor(n)}
    blk = column_declaration(meta)
    if blk is None:
        if ours:
            raise CodecRefusal("weights_column_inconsistent", f"tensors {sorted(ours)[:3]} without a channel block")
        return None
    if not isinstance(blk, dict):
        raise CodecRefusal("weights_column_inconsistent", f"compression.channels.{CHANNEL}: an object")
    miss = [f for f in BLOCK_FIELDS if f not in blk]
    if miss:
        raise CodecRefusal("weights_column_inconsistent", f"compression.channels.{CHANNEL} lacks {', '.join(miss)}")
    if blk["method"] != METHOD or blk["codec"] != CODEC:
        raise CodecRefusal("weights_column_inconsistent", f"method {blk['method']!r} / codec {blk['codec']!r}: this "
                           f"reader reads {METHOD!r} in {CODEC!r}")
    h = check_header(_shaped_header(blk["header"]))
    rungs = {rungs_name(i) for i in range(len(stored_tables(blk["header"])))}
    if rungs - names:
        raise CodecRefusal("weights_rung_table_missing", f"tensors {sorted(rungs - names)}: the designs state "
                           f"{len(rungs)} rung table(s) and the pack does not carry them")
    for key in ("fields", "bits", "bytes"):
        if not isinstance(blk[key], dict) or blk[key].keys() != h["levels"].keys():
            raise CodecRefusal("weights_column_inconsistent", f"{key}: one member per level")
    want = set(rungs)
    if has_walker_sets(h):
        if DESIGN_A_MASK not in names:
            raise CodecRefusal("design_mask_mismatch", f"missing mask tensor {DESIGN_A_MASK}")
        aux_tables = {BETA_TABLE} | {density_name(s) for s in range(h["n_segments"])}
        if aux_tables - names:
            raise CodecRefusal("design_table_mismatch", f"missing reference tensors {sorted(aux_tables - names)}")
        want |= {DESIGN_A_MASK} | aux_tables
    for level in h["levels"]:
        expected = fields(level, h["n_modes"])
        if blk["fields"][level] != expected:
            raise CodecRefusal("weights_column_inconsistent", f"fields of {level}: {fields(level, h['n_modes'])}")
        for k in ("bits", "bytes"):
            if not isinstance(blk[k][level], list) or len(blk[k][level]) != h["n_segments"]:
                raise CodecRefusal("weights_column_inconsistent", f"{k}.{level}: one entry per segment")
        for lanes in blk["bits"][level]:
            if not isinstance(lanes, list) or len(lanes) != len(expected):
                raise CodecRefusal("weights_column_inconsistent", f"bits.{level}: one lane per field")
            for lane in lanes:
                check_lane(lane)
        if any(not _is_int(size) or size < 0 for size in blk["bytes"][level]):
            raise CodecRefusal("weights_column_inconsistent", f"bytes.{level}: nonnegative integer lengths")
        want |= {f(level, s) for s in range(h["n_segments"]) for f in (stream_name, table_name)}
        if level == "walker":
            want |= {trials_name(s) for s in range(h["n_segments"])}
    if want - names or ours - want:
        raise CodecRefusal("weights_column_inconsistent", f"tensors missing {sorted(want - names)[:3]}, not named "
                           f"{sorted(ours - want)[:3]}")
    return blk


class ArraySource:
    """The column's tensors of a pack held as arrays (a safetensors file's mapped tensors): a table is its array, a stream
    prefix its leading bytes. ``bytes_read`` counts what was taken."""

    def __init__(self, arrays):
        self.arrays = arrays
        self.bytes_read = 0

    def table(self, name):
        t = np.asarray(self.arrays[name])
        self.bytes_read += t.nbytes
        return t

    def rungs(self, name):
        """A rung table tensor as stored (its dtype unconverted: :func:`resolve_header` holds it to float64)."""
        t = np.asarray(self.arrays[name])
        self.bytes_read += t.nbytes
        return t

    def stream_size(self, name):
        return self.arrays[name].nbytes

    def prefix(self, name, nbytes):
        b = np.asarray(self.arrays[name], np.uint8)[:int(nbytes)].tobytes()
        self.bytes_read += len(b)
        return b


class PackStreams(Mapping):
    """``(level, segment, field) -> (bits, bytes, chunk byte offsets)`` of the column's first ``n_walkers`` walkers, the
    mapping :class:`~dmipy_replay.replay.weights.column.Encoded` holds, filled from ``source`` per (level, segment) when one
    of its fields is first asked for: the segment's table, then its stream's prefix over the chunks those walkers lie in.
    Each field's offsets cover those chunks only (``C + 1`` entries), which is what
    :func:`~dmipy_replay.replay.weights.column.decode` of that prefix reads. ``header`` is the column's header as
    :func:`resolve_header` returned it."""

    def __init__(self, source, blk, n_walkers, header):
        h = check_header(header)
        self.source, self.blk, self.header = source, blk, h
        self.n_walkers = int(n_walkers)
        self.n_chunks = len(walker_chunks(h["n_walkers"], h["chunk_walkers"])) - 1
        self.chunks = -(-self.n_walkers // h["chunk_walkers"])
        self._tables, self._held = {}, {}
        self.bytes_pulled = 0

    def _keys(self):
        for level, fl in self.blk["fields"].items():
            for s in range(self.header["n_segments"]):
                for f in fl:
                    yield (level, s, f)

    def __iter__(self):
        return self._keys()

    def __len__(self):
        return sum(len(fl) for fl in self.blk["fields"].values()) * self.header["n_segments"]

    def __contains__(self, key):
        lv, s, f = key
        return lv in self.blk["fields"] and 0 <= s < self.header["n_segments"] and f in self.blk["fields"][lv]

    def _table(self, level, s):
        if (level, s) not in self._tables:
            F = len(self.blk["fields"][level])
            t = self.source.table(table_name(level, s))
            if t.dtype != np.dtype("<i8") or t.shape != (self.n_chunks * F + 1,) or t[0] != 0 or np.any(t[1:] < t[:-1]) \
                    or t[-1] != int(self.blk["bytes"][level][s]):
                raise CodecRefusal("weights_column_inconsistent", f"{table_name(level, s)} is not the table of "
                                   f"{self.n_chunks} chunks x {F} fields over {self.blk['bytes'][level][s]} bytes")
            stream_size = getattr(self.source, "stream_size", None)
            if stream_size is not None and stream_size(stream_name(level, s)) != t[-1]:
                raise CodecRefusal("weights_column_inconsistent", f"{stream_name(level, s)}: size disagrees with table")
            self._tables[(level, s)] = t
            self.bytes_pulled += t.nbytes
        return self._tables[(level, s)]

    def prefix_bytes(self, level, s):
        """The bytes of segment ``s``'s stream that hold the first ``n_walkers`` walkers (its table pulled if not held)."""
        return int(self._table(level, s)[self.chunks * len(self.blk["fields"][level])])

    def nbytes(self, level, segments):
        """The bytes a read of ``level`` over ``segments`` pulls: each segment's table and its stream's prefix (the tables
        are pulled to state it, and counted in :attr:`bytes_pulled`)."""
        F = len(self.blk["fields"][level])
        return sum(8 * (self.n_chunks * F + 1) + self.prefix_bytes(level, s) for s in segments)

    def _load(self, level, s):
        fl = self.blk["fields"][level]
        F, C = len(fl), self.chunks
        t = self._table(level, s)
        blob = self.source.prefix(stream_name(level, s), t[C * F]) if t[C * F] else b""
        self.bytes_pulled += len(blob)
        if len(blob) != t[C * F]:
            raise CodecRefusal("weights_column_inconsistent", f"{stream_name(level, s)}: {len(blob)} bytes for {t[C * F]}")
        for i, f in enumerate(fl):
            a, b = t[i:C * F:F], t[i + 1:C * F + 1:F]
            self._held[(level, s, f)] = (int(self.blk["bits"][level][s][i]),
                                         b"".join(blob[int(x):int(y)] for x, y in zip(a, b)),
                                         np.r_[0, np.cumsum(b - a)].astype(np.int64))

    def __getitem__(self, key):
        if key not in self:
            raise KeyError(key)
        if key not in self._held:
            self._load(key[0], key[1])
        return self._held[key]


def pack_column(meta, source, n_walkers=None, *, manifest=None, certificate=None):
    """The :class:`~dmipy_replay.replay.weights.read.WeightsColumn` of the column a pack's metadata ``meta`` declares,
    its streams pulled lazily from ``source`` for the first ``n_walkers`` walkers (all by default); the block is taken as
    :func:`column_block` returned it. The column carries the pack's own declaration that its walkers are in random order
    (``compression.precision_tiers.walkers_shuffled``; None where the pack states none): a prefix of fewer walkers than
    the column's is refused by name (``weights_prefix_not_fair``) unless it is ``True``. The header is the stored one with
    its designs' rung tables taken from ``source`` (:func:`resolve_header`). Seeded references verify the packed
    design selection, beta table and segment denominators when the column opens."""
    from .read import WeightsColumn
    blk = ((meta.get("compression") or {}).get("channels") or {})[CHANNEL]
    h = resolve_header(blk["header"], source)
    n = h["n_walkers"] if n_walkers is None else int(n_walkers)
    shuffled = ((meta.get("compression") or {}).get("precision_tiers") or {}).get("walkers_shuffled")
    seeded = None
    streams = PackStreams(source, blk, n, h)
    if has_walker_sets(h):
        from .reader import check_stored_mixture
        seeded = checked_reference(h, meta, source, manifest=manifest, certificate=certificate)
        full = streams if n == h["n_walkers"] else PackStreams(source, blk, h["n_walkers"], h)
        check_stored_mixture(h, full, seeded)
    return WeightsColumn(Encoded(h, streams, seeded), n_held=n,
                         walkers_shuffled=None if shuffled is None else bool(shuffled))


__all__ = ["CHANNEL", "FLAG", "PREFIX", "RUNGS_PREFIX", "STORED_DESIGN_FIELDS", "ArraySource", "PackStreams", "column_block",
           "fields", "is_column_tensor", "pack_column", "resolve_header", "rungs_name", "rungs_sha256", "stored_tables",
           "stream_name", "table_name", "trial_counts", "trials_name", "LEVELS"]
