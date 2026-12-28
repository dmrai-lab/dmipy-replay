"""The weight column of a columnar layout, read one voxel block at a time by byte range.

**The form** (stored alongside the columnar shard set, whose
``manifest.json`` and ``index.json`` it leaves as they are). The layout orders its rows by (voxel, sub-cell, shard, index in
shard). The column's streams are not row-addressable -- a stream is deflated chunks of ``chunk_walkers`` walkers -- so the
layout holds, per (level, segment), ONE byte file with every voxel's BLOCK back to back (``weights/wcol_<level>_s<seg:03d>.bin``)
and one int64 file with the blocks' chunk tables back to back (``..._chunks.bin``, each table from 0). A block is the ordinary
column (:mod:`~dmipy_replay.replay.weights.pack`'s stream and table) of the voxel's rows alone: the fields chunk-major, chunk
``c`` the block's rows ``[c cw, (c + 1) cw)`` counted from the VOXEL's first row, each field in the block's own lane. The
walker level's trial counts are one uint32 per ROW (``wcol_walker_s<seg:03d>_trials.bin``). ``weights.json`` states the one
stored header of the layout, every file, and per (level, segment) the blocks' byte offsets, chunk-table offsets and lanes.

**The header.** ONE for the layout: ``n_walkers`` its rows; the levels' steps and ONE ``rho`` per level (each shard's residuals
``q2 ... qM`` restated from it by the converter, so the integers a read rebuilds are the shard's own); ``reference.designs``
every shard's designs with ``walkers`` their range in SOURCE order (shard after shard), which is what gives each reference
density its share of the set. The rung tables are the REFERENCE TABLE files ``weights/wref_rungs_d<i>.bin``, each held to the
digest the designs state (:func:`~dmipy_replay.replay.weights.pack.resolve_header`).

**The read.** :meth:`ColumnarWeights.weights_block` pulls a voxel's blocks of the levels and segments asked for -- their byte
ranges and nothing of another voxel. :meth:`WeightsBlock.column` decodes a block as a column of its own walkers (a header of
the layout's with ``n_walkers`` the voxel's rows and one nominal design: decoding reads no design), and
:meth:`ColumnarWeights.read_horizons` reads it with
:meth:`~dmipy_replay.replay.weights.read.WeightsColumn.read_horizons` under the LAYOUT's header as the reference
(``reference=``): every number of a walker is a function of its own rows and of the reference's densities and shares, so it is
the number the walker has in the shard route wherever the shard's header states the same densities at the same shares (a set
of shards of one design, or of designs in one proportion per shard). The voxel's ``v_raw`` is the mean of its walkers'
second moments in LAYOUT order: against the shard route's mean in shard order it agrees to the reordering of a float sum.
:meth:`ColumnarWeights.finish_horizons` reads all placements and durations from per-block statistics using the same
layout reference, and returns the trial counts for the same segments.

**Source order**. :meth:`ColumnarWeights.finish_source_order` reads the FINISH weights of the voxels asked for (every
voxel by default), one voxel at a time, and returns them per walker in SOURCE order -- sorted by (shard place, index in shard),
the order of the pack file and of a certificate's per-shard reads -- by the stable argsort of the rows' ``row_source`` pairs
(read through :attr:`ColumnarWeights.pack`, the layout over the same source); each walker's numbers are those
:meth:`ColumnarWeights.prepare_finish` gives it. The same call reads a directory or ``hf://owner/name/prefix`` by range at one
pinned revision.

**The signals beside the weights.** The phase product of a replay is one BLAS contraction over a batch of walkers, and the last
``n mod 4`` walkers of a batch take another kernel path: their phases may differ from the same walkers' inside a larger batch in
the last bit. :func:`walker_signals` reads a pack -- a voxel's view, or a shard -- with its batch padded to a multiple of 4
walkers (copies of its last walker, dropped after), so a voxel's signals are bit for bit its walkers' signals in their shards.

Refused by name (:class:`ColumnarWeightsRefusal`, its ``name``): ``columnar_weights_absent`` (the layout has no
``weights.json``), ``columnar_weights_not_this_layout`` (a ``weights.json`` of another format, or whose voxels' rows are not
the index's), ``columnar_weights_voxel_unknown`` (a voxel not in the index), ``columnar_weights_voxel_without_walkers`` (a
voxel with no row), ``columnar_weights_not_read`` (a level or segment the block was not read for); for a source-order read,
``columnar_weights_voxels_empty`` (an empty selection), ``columnar_weights_voxel_repeated`` (a voxel named twice),
``columnar_row_source_absent`` (no ``row_source`` column) and ``columnar_row_source_not_a_permutation`` (pairs repeated, or naming
no walker of the shards ``weights.json`` states); and the column's own refusals
(:class:`~dmipy_replay.replay.weights.column.CodecRefusal`) on every block decoded. A stated file that is absent is
``columnar_file_missing`` (:class:`~dmipy_replay.replay.columnar.ColumnFileMissing`).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

from ..container import loads_header
from . import finish as fin
from . import pack as wpack
from .column import CodecRefusal, Encoded, _is_int, check_header, check_lane, walker_chunks
from .read import (
    DEFAULT_READ_CHUNK_WALKERS, LEVEL_ORDER, WeightsColumn, WeightsHorizons, WeightsNeeds, WeightsRead, _refuse_similarity_view,
)

#: the format of ``weights.json`` this reader reads
FORMAT = "dmrai/columnar-weights/1"
#: the layout of the blocks ``weights.json`` states
LAYOUT = "voxel_blocks"
#: the file of the layout that states its weight column
WEIGHTS_FILE = "weights.json"
#: the batch a padded read rounds a pack's walkers up to (:func:`walker_signals`)
PAD_WALKERS = 4

REFUSALS = {
    "weights_column_inconsistent": "the C5 flag and weights.json must agree",
    "columnar_weights_absent": "the layout has no weight column (no weights.json)",
    "columnar_weights_not_this_layout": "the weight column is not of this layout or not of this format",
    "columnar_weights_voxel_unknown": "a voxel the layout's index does not hold",
    "columnar_weights_voxel_without_walkers": "a voxel with no walker has no weights to read",
    "columnar_weights_not_read": "a level or segment the block was not read for",
    "columnar_weights_voxels_empty": "an empty selection of voxels reads nothing",
    "columnar_weights_voxel_repeated": "a voxel named twice in one selection",
    "columnar_row_source_absent": "the layout's manifest states no row_source column: its rows' source walkers are unknown",
    "columnar_row_source_not_a_permutation": "the rows' (shard place, index in shard) pairs are not distinct source walkers "
                                             "of the shards weights.json states",
}


class ColumnarWeightsRefusal(ValueError):
    """A refusal of this module: ``name`` one of :data:`REFUSALS`."""

    def __init__(self, name, detail=""):
        if name not in REFUSALS:
            raise KeyError(name)
        self.name = name
        super().__init__(f"{name}: {REFUSALS[name]}" + (f" ({detail})" if detail else ""))


# ------------------------------------------------------------------------------------------------------------------ one block
def block_header(header, n):
    """The header a block of ``n`` walkers is DECODED under: the layout's ``header`` (resolved) with ``n_walkers = n`` and
    its first design restated over ``[0, n)``. Decoding reads the layout (levels, steps, ``rho``, chunks) and no design;
    the reference a read forms the weights with is the layout's header, given as ``reference=``."""
    h = check_header(header)
    n = int(n)
    if n < 1:
        raise ColumnarWeightsRefusal("columnar_weights_voxel_without_walkers", f"a block of {n} walkers")
    d0 = dict(h["reference"]["designs"][0], walkers=[0, n])
    return check_header(dict(h, n_walkers=n, reference=dict(h["reference"], designs=[d0])))


class _BlockSource(wpack.ArraySource):
    """A block's tensors as :class:`~dmipy_replay.replay.weights.pack.PackStreams` pulls them; a tensor the block was not
    read for is refused by name rather than a ``KeyError``."""

    def table(self, name):
        if name not in self.arrays:
            raise ColumnarWeightsRefusal("columnar_weights_not_read", name)
        return super().table(name)

    def stream_size(self, name):
        if name not in self.arrays:
            raise ColumnarWeightsRefusal("columnar_weights_not_read", name)
        return super().stream_size(name)

    def prefix(self, name, nbytes):
        if name not in self.arrays:
            raise ColumnarWeightsRefusal("columnar_weights_not_read", name)
        return super().prefix(name, nbytes)


@dataclass(frozen=True)
class WeightsBlock:
    """One voxel's weight block as read from the layout: ``ijk`` the voxel, ``rows`` its ``[start, end)`` in the layout,
    ``levels`` and ``segments`` those read, ``tensors`` their streams (``wcol_<level>_s<seg>``, uint8), chunk tables
    (``..._chunks``, int64, from 0) and the walker level's per-row trial counts (``wcol_walker_s<seg>_trials``, uint32);
    ``bits`` / ``bytes`` ``{level: {seg: ...}}`` the lanes and stream bytes of EVERY level and segment of the column, read or
    not (``weights.json`` states them per voxel; a segment not read is refused when its stream is asked for, not here);
    ``bytes_read`` what was pulled for it."""
    ijk: tuple
    rows: tuple
    levels: tuple
    segments: tuple
    fields: dict
    tensors: dict
    bits: dict
    bytes: dict
    bytes_read: int = 0
    _columns: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def n_walkers(self):
        return int(self.rows[1] - self.rows[0])

    def column(self, header):
        """The :class:`~dmipy_replay.replay.weights.read.WeightsColumn` of the block: its streams, the levels and segments
        read, decoded under :func:`block_header` of the layout's resolved ``header``."""
        bh = block_header(header, self.n_walkers)
        n_seg, M = bh["n_segments"], bh["n_modes"]
        levels = [L for L in LEVEL_ORDER if L in bh["levels"]]           # every level: one not read is refused when asked for
        fl = {L: list(self.fields[L]) if L in self.fields else wpack.fields(L, M) for L in levels}
        blk = dict(fields=fl,
                   bits={L: [list(self.bits[L][s]) for s in range(n_seg)] for L in levels},      # weights.json's, per voxel
                   bytes={L: [int(self.bytes[L][s]) for s in range(n_seg)] for L in levels})
        src = _BlockSource(self.tensors)
        return WeightsColumn(Encoded(bh, wpack.PackStreams(src, blk, self.n_walkers, bh)))

    def trial_counts(self, header, end_steps):
        """``(len(end_steps), n_walkers)`` int64: each walker's trials up to each read end (a band edge, in steps): the walker
        level's per-row trial counts of the segments the read reaches, added. A segment not read is refused by name."""
        h = check_header(header)
        edges, bps = h["band_edges"], h["bands_per_segment"]
        end_steps = tuple(end_steps)
        segments = wpack._trial_segments(edges, bps, end_steps)
        for s in range(max(segments, default=0)):
            name = wpack.trials_name(s)
            if name not in self.tensors:
                raise ColumnarWeightsRefusal("columnar_weights_not_read", name)
        return wpack.trial_counts(self.tensors, edges, bps, end_steps, self.n_walkers)


@dataclass(frozen=True)
class ColumnarFinishedRead:
    """FINISH weights for (placement, duration, walker) and trial counts for (duration, walker).

    Walkers are in layout order within each voxel, with voxels in the order requested.
    """

    log_w: np.ndarray
    bound: np.ndarray
    qexp: np.ndarray
    delta: np.ndarray
    v_w: np.ndarray
    n_tr: np.ndarray


@dataclass(frozen=True)
class SourceOrderRead:
    """A FINISH read per walker in SOURCE order (:meth:`ColumnarWeights.finish_source_order`): ``log_w``, ``bound``,
    ``qexp``, ``delta`` float64 ``(P, H, n)``; ``v_w`` ``(P, H, n)`` when the read formed the variance, else None; ``n_tr``
    int64 ``(H, n)``; ``source`` int64 ``(n, 2)`` each walker's (shard place, index in shard), sorted; ``voxel`` int64
    ``(n,)`` the row of ``index.json`` the walker is in."""

    log_w: np.ndarray
    bound: np.ndarray
    qexp: np.ndarray
    delta: np.ndarray
    v_w: object
    n_tr: np.ndarray
    source: np.ndarray
    voxel: np.ndarray


def _check_pairs(src, n_walkers, where):
    """Refuse (``columnar_row_source_not_a_permutation``) rows whose (place, index) names no walker of the stated shards: a
    place outside ``[0, n_shards)`` or an index outside ``[0, n_walkers[place])``. Repeats are judged over the whole read."""
    place, idx = src[:, 0], src[:, 1]
    off = (place < 0) | (place >= len(n_walkers))
    if np.any(off):
        i = int(np.flatnonzero(off)[0])
        raise ColumnarWeightsRefusal("columnar_row_source_not_a_permutation",
                                     f"{where}: place {int(place[i])} of {len(n_walkers)} stated shards")
    beyond = (idx < 0) | (idx >= n_walkers[place])
    if np.any(beyond):
        i = int(np.flatnonzero(beyond)[0])
        raise ColumnarWeightsRefusal("columnar_row_source_not_a_permutation",
                                     f"{where}: index {int(idx[i])} in place {int(place[i])} of {int(n_walkers[place[i]])} "
                                     "walkers")



def check_weight_declaration(src, meta):
    """Check that the object's C5 flag and weight descriptor presence agree."""
    flag = (meta.get("replay_envelope") or {}).get(wpack.FLAG, False)
    try:
        src.require_file(WEIGHTS_FILE)
    except FileNotFoundError:
        if flag is False:
            return False
        raise ColumnarWeightsRefusal("weights_column_inconsistent",
                                     f"replay_envelope.{wpack.FLAG} = {flag!r} but weights.json is absent") from None
    if flag is not True:
        raise ColumnarWeightsRefusal("weights_column_inconsistent",
                                     f"replay_envelope.{wpack.FLAG} = {flag!r}; weights.json requires true")
    return True

# ------------------------------------------------------------------------------------------------------------------ the layout
class _TableFiles:
    """The reference table files as :func:`~dmipy_replay.replay.weights.pack.resolve_header` reads them: ``rungs(name)`` the
    float64 tensor of ``weights/<name>.bin``, read by its byte range."""

    def __init__(self, src, files):
        self.src, self.files = src, files

    def rungs(self, name):
        f = self.files.get(name)
        if f is None:
            raise CodecRefusal("weights_rung_table_missing", f"{name}: weights.json states no such file")
        return np.frombuffer(self.src.read(f["file"], 0, f["nbytes"]), "<f8").reshape(f["shape"])


class ColumnarWeights:
    """The weight column of the columnar layout read through ``src`` (a :class:`~dmipy_replay.replay.columnar.ColumnSource`, or
    anything with its ``read(rel, start, length)``, ``read_many(jobs)``, ``text(rel)`` and ``bytes_read`` counter): ``stored`` the stored header,
    :attr:`header` the header a read holds (its rung tables read from the reference table files, held to their digests),
    ``voxel_start`` the voxels' row edges, held to the layout's ``index.json``. :attr:`bytes_read` counts every byte pulled."""

    def __init__(self, src, *, pack=None):
        self.src = src
        from ..columnar import _admit_object_fidelity, refuse_unsupported_format
        from ..features import COLUMNAR_ROUTE, refuse_unsupported_features
        from ..replay import refuse_class_route

        where = getattr(src, "uri", src)
        manifest = loads_header(src.text("manifest.json"))
        refuse_unsupported_format(manifest, where)
        meta = manifest["meta"]
        refuse_unsupported_features(meta, where, route=None if pack is None else COLUMNAR_ROUTE)
        if pack is None or pack.certified:
            _admit_object_fidelity(meta, where, manifest.get("format"))
        refuse_class_route(meta, "columnar")
        if not check_weight_declaration(src, meta):
            raise ColumnarWeightsRefusal("columnar_weights_absent", f"{where}: no C5 declaration")
        _refuse_similarity_view(meta)
        try:
            doc = loads_header(src.text(WEIGHTS_FILE))
        except json.JSONDecodeError as error:
            raise ColumnarWeightsRefusal("columnar_weights_not_this_layout", f"weights.json: {error}") from error
        if not isinstance(doc, dict):
            raise ColumnarWeightsRefusal("columnar_weights_not_this_layout", "weights.json: an object")
        if doc.get("format") != FORMAT or doc.get("layout") != LAYOUT or doc.get("method") != wpack.METHOD \
                or doc.get("codec") != wpack.CODEC:
            raise ColumnarWeightsRefusal("columnar_weights_not_this_layout",
                                         f"format {doc.get('format')!r} layout {doc.get('layout')!r} method {doc.get('method')!r} "
                                         f"codec {doc.get('codec')!r}: this reader reads {FORMAT!r} {LAYOUT!r} {wpack.METHOD!r} "
                                         f"{wpack.CODEC!r}")
        if not isinstance(doc.get("header"), dict):
            raise ColumnarWeightsRefusal("columnar_weights_not_this_layout", "header: an object")
        h = check_header(wpack._shaped_header(doc["header"]))
        src.require_file("certificate.json")
        index = loads_header(src.text("index.json"))
        rows = index["rows"]
        edges = [0] + [int(r["end"]) for r in rows]
        if ([int(r["start"]) for r in rows] != edges[:-1] or any(b < a for a, b in zip(edges, edges[1:]))
                or doc.get("voxel_start") != edges or doc.get("n_rows") != index["n_rows"] or edges[-1] != index["n_rows"]):
            raise ColumnarWeightsRefusal("columnar_weights_not_this_layout", "weights.json's voxel rows are not the index's")
        for key in ("files", "fields", "blocks"):
            if not isinstance(doc.get(key), dict):
                raise ColumnarWeightsRefusal("columnar_weights_not_this_layout", f"{key}: an object")
        self.doc, self.stored, self.files, self.blocks = doc, doc["header"], doc["files"], doc["blocks"]
        self.voxel_start = np.asarray(edges, np.int64)
        self._voxel = {tuple(int(x) for x in r["ijk"]): v for v, r in enumerate(rows)}
        self._ijk = [tuple(int(x) for x in r["ijk"]) for r in rows]
        self._pack = pack
        self._header = None
        if int(h["n_walkers"]) != int(self.voxel_start[-1]):
            raise ColumnarWeightsRefusal("columnar_weights_not_this_layout", f"the header states {h['n_walkers']} walkers, the "
                                         f"layout {int(self.voxel_start[-1])} rows")
        if doc["fields"].keys() != h["levels"].keys() or self.blocks.keys() != h["levels"].keys():
            raise ColumnarWeightsRefusal("columnar_weights_not_this_layout", "fields and blocks must match header levels")
        for level in h["levels"]:
            fields = wpack.fields(level, h["n_modes"])
            segments = self.blocks[level]
            if doc["fields"][level] != fields or not isinstance(segments, list) or len(segments) != h["n_segments"]:
                raise ColumnarWeightsRefusal("columnar_weights_not_this_layout", f"level {level}: its fields or segments")
            for segment, block in enumerate(segments):
                self._check_block(level, segment, block, len(rows), len(fields))
        for name, descriptor in self.files.items():
            size = descriptor.get("nbytes") if isinstance(descriptor, dict) else None
            if not _is_int(size) or size < 0:
                raise ColumnarWeightsRefusal("columnar_weights_not_this_layout", f"{name}: no valid nbytes")
        for level, segments in self.blocks.items():
            for segment, block in enumerate(segments):
                self._check_file(wpack.stream_name(level, segment), np.dtype("u1"), block["bytes"][-1])
                self._check_file(wpack.table_name(level, segment), np.dtype("<i8"), block["chunks"][-1])
                if level == "walker":
                    trial_name = wpack.trials_name(segment)
                    if trial_name not in self.files:
                        raise ValueError(f"weights_trials_absent: {trial_name}")
                    self._check_file(trial_name, np.dtype("<u4"), edges[-1])
        self.source_shards()
        self.n_voxels = len(rows)
        self.header  # Resolve and authenticate the rung tables before any walker payload read.

    def _check_file(self, name, dtype, length):
        desc = self.files.get(name)
        if desc is None:
            raise CodecRefusal("weights_column_inconsistent", f"weights.json states no descriptor for {name}")
        # dtype spellings are accepted only when they describe these exact bytes.
        try:
            actual = np.dtype(desc["dtype"])
        except (KeyError, TypeError, ValueError):
            actual = None
        shape = length if isinstance(length, list) else [length]
        if actual != dtype or desc.get("shape") != shape or desc["nbytes"] != math.prod(shape) * dtype.itemsize:
            if name.endswith("_trials"):
                raise ValueError(f"weights_trials_shape: {name}: expected {dtype} [{length}]")
            raise ColumnarWeightsRefusal("columnar_weights_not_this_layout", f"{name}: expected {dtype} [{length}]")


    def _check_block(self, level, segment, block, n_voxels, n_fields):
        where = f"level {level} segment {segment}"
        if not isinstance(block, dict):
            raise ColumnarWeightsRefusal("columnar_weights_not_this_layout", f"{where}: a block object")
        for key in ("bytes", "chunks"):
            offsets = block.get(key)
            if (not isinstance(offsets, list) or len(offsets) != n_voxels + 1
                    or not all(_is_int(offset) for offset in offsets) or offsets[0] != 0
                    or any(b < a for a, b in zip(offsets, offsets[1:]))):
                raise ColumnarWeightsRefusal("columnar_weights_not_this_layout", f"{where}: invalid {key} offsets")
        lanes = block.get("bits")
        if (not isinstance(lanes, list) or len(lanes) != n_voxels
                or any(not isinstance(row, list) or len(row) != n_fields for row in lanes)):
            raise ColumnarWeightsRefusal("columnar_weights_not_this_layout", f"{where}: one lane per field per voxel")
        for row in lanes:
            for lane in row:
                check_lane(lane)

    @property
    def header(self):
        """The layout's column header as a read holds it (:func:`~dmipy_replay.replay.weights.pack.resolve_header` on the
        reference table files; each file also held to the digest ``weights.json`` states of it)."""
        if self._header is None:
            for i, (digest, shape) in enumerate(wpack.stored_tables(self.stored)):
                name = wpack.rungs_name(i)
                descriptor = self.files.get(name)
                if descriptor is None:
                    raise CodecRefusal("weights_rung_table_missing", name)
                self._check_file(name, np.dtype("<f8"), list(shape))
                if descriptor.get("file") != f"weights/{name}.bin":
                    raise ColumnarWeightsRefusal("columnar_weights_not_this_layout", f"{name}: invalid rung file path")
                if descriptor.get("sha256") != digest:
                    raise CodecRefusal("weights_rung_table_mismatch", f"{name}: descriptor digest differs from the designs")
            self._header = wpack.resolve_header(self.stored, _TableFiles(self.src, self.files))
        return self._header

    @property
    def bytes_read(self):
        """The bytes the source has pulled: its own ``bytes_read`` counter (part of the source's contract above)."""
        return int(self.src.bytes_read)

    @property
    def levels(self):
        return tuple(L for L in LEVEL_ORDER if L in self.stored["levels"])

    def voxel_of(self, ijk):
        """The index of voxel ``ijk`` among the index's rows; refused by name where the index has no such voxel."""
        key = tuple(int(x) for x in ijk)
        if key not in self._voxel:
            raise ColumnarWeightsRefusal("columnar_weights_voxel_unknown", f"{list(key)}")
        return self._voxel[key]

    def rows_of(self, ijk):
        """``(start, end)``: the rows of voxel ``ijk`` in the layout."""
        v = self.voxel_of(ijk)
        return int(self.voxel_start[v]), int(self.voxel_start[v + 1])

    @staticmethod
    def _voxel_list(voxels):
        a = np.asarray(voxels, np.int64)
        if a.ndim == 1 and a.shape == (3,):
            return [tuple(int(x) for x in a)], True
        if a.ndim == 2 and a.shape[1] == 3 and len(a):
            triples = [tuple(int(x) for x in r) for r in a]
            seen = set()
            for ijk in triples:
                if ijk in seen:
                    raise ColumnarWeightsRefusal("columnar_weights_voxel_repeated", f"{list(ijk)}")
                seen.add(ijk)
            return triples, False
        raise ValueError(f"voxels: an ijk triple or a list of them; got shape {a.shape}")

    def weights_block(self, voxels, levels=None, segments=None):
        """The :class:`WeightsBlock` of voxel ``voxels`` (an ijk triple), or the list of them for a list of triples: for each,
        its block of every level of ``levels`` (all the column's when None) and segment of ``segments`` (all when None) --
        the stream's and the chunk table's byte ranges -- and, for the walker level, its rows' trial counts; every range of
        every voxel pulled in one :meth:`read_many` and nothing of another voxel. A voxel with no row is refused by name."""
        vox, single = self._voxel_list(voxels)
        self.pack  # Admit the object before reading a block.
        H = self.stored
        levels = self.levels if levels is None else tuple(levels)
        segments = tuple(range(H["n_segments"])) if segments is None else tuple(int(s) for s in segments)
        bad = [L for L in levels if L not in H["levels"]]
        if bad or any(not 0 <= s < H["n_segments"] for s in segments):
            raise ValueError(f"levels {list(levels)} / segments {list(segments)}: the column's are {list(self.levels)} / "
                             f"0..{H['n_segments'] - 1}")
        jobs, keys = [], []
        plan = []
        for ijk in vox:
            v = self.voxel_of(ijk)
            a, b = int(self.voxel_start[v]), int(self.voxel_start[v + 1])
            if b <= a:
                raise ColumnarWeightsRefusal("columnar_weights_voxel_without_walkers", f"voxel {list(ijk)}")
            plan.append((ijk, v, a, b))
            for L in levels:
                for s in segments:
                    rec = self.blocks[L][s]
                    sn, tn = wpack.stream_name(L, s), wpack.table_name(L, s)
                    b0, b1 = int(rec["bytes"][v]), int(rec["bytes"][v + 1])
                    c0, c1 = int(rec["chunks"][v]), int(rec["chunks"][v + 1])
                    keys.append((ijk, sn, b1 - b0, np.uint8))
                    if b1 > b0:
                        jobs.append((self.files[sn]["file"], b0, b1 - b0))
                    keys.append((ijk, tn, c1 - c0, np.dtype("<i8")))
                    jobs.append((self.files[tn]["file"], 8 * c0, 8 * (c1 - c0)))
                    if L == "walker":
                        rn = wpack.trials_name(s)
                        keys.append((ijk, rn, b - a, np.dtype("<u4")))
                        jobs.append((self.files[rn]["file"], 4 * a, 4 * (b - a)))
        raws = iter(self.src.read_many(jobs)) if jobs else iter(())
        got = {ijk: {} for ijk in vox}
        nread = {ijk: 0 for ijk in vox}
        for ijk, name, n, dt in keys:
            raw = next(raws) if (n or dt != np.uint8) else b""
            got[ijk][name] = np.frombuffer(raw, dt) if dt == np.uint8 else np.frombuffer(raw, dt).astype(
                np.int64 if dt == np.dtype("<i8") else np.uint32)
            nread[ijk] += len(raw)
        out = []
        for ijk, v, a, b in plan:
            # the lanes and stream bytes of every level and segment (not only those read): weights.json states them per voxel,
            # and the block's column and its reads' ``stored`` figure are of the voxel's whole block
            every = range(H["n_segments"])
            bits = {L: {s: [int(x) for x in self.blocks[L][s]["bits"][v]] for s in every} for L in self.levels}
            nb = {L: {s: int(self.blocks[L][s]["bytes"][v + 1] - self.blocks[L][s]["bytes"][v]) for s in every}
                  for L in self.levels}
            out.append(WeightsBlock(ijk, (a, b), levels, segments, {L: list(self.doc["fields"][L]) for L in levels}, got[ijk],
                                    bits, nb, nread[ijk]))
        return out[0] if single else out

    def _probe(self):
        """A column of the layout's header with no stream: what the level and the segments a read takes are judged on
        (:meth:`~dmipy_replay.replay.weights.read.WeightsColumn._resolved_layout`), before any block is pulled."""
        return WeightsColumn(Encoded(self.header, {}))

    def needs(self, table, durations_s):
        """``(level, segments, bands)`` a read of ``table`` (column units) at the longest of ``durations_s`` takes: the coarsest
        level that resolves the target and the layout's reference, and the segments the read reaches."""
        d = np.atleast_1d(np.asarray(durations_s, np.float64))
        self.pack
        probe = self._probe()
        bands, segs = probe._reach(d[-1])
        return probe._resolved_layout(table, segs)[0].level, segs, bands

    def read_horizons(self, voxels, table, durations_s, *, chunk_walkers=DEFAULT_READ_CHUNK_WALKERS, blocks=None):
        """:meth:`~dmipy_replay.replay.weights.read.WeightsColumn.read_horizons` of the walkers of ``voxels`` (an ijk triple or
        a list of them), in the layout's row order, voxel after voxel: each voxel's block read under the LAYOUT's header as the
        reference (``reference=``), its walkers' ``log_w``, ``bound``, ``qexp``, ``delta`` and second moments (``v_walkers``)
        the numbers they have in their shards' columns wherever the shards state the layout's densities at its shares.
        ``v_raw`` (H,) is the mean of every walker's second moment read, ``v_raw_groups`` (H, n_voxels) each voxel's. Only the
        level and segments the read needs are pulled (:meth:`needs`); ``blocks`` the voxels' :class:`WeightsBlock` already
        pulled (one per voxel, holding them)."""
        vox, _ = self._voxel_list(voxels)
        d = np.asarray(durations_s, np.float64)
        if d.ndim != 1 or d.size < 1 or np.any(np.diff(d) <= 0):
            raise ValueError("durations_s: a strictly increasing 1-D list of read durations")
        level, segs, _ = self.needs(table, d)
        if blocks is None:
            blocks = self.weights_block(vox, levels=[level], segments=segs)
        elif len(blocks) != len(vox) or [b.ijk for b in blocks] != vox:
            raise ValueError("blocks: one per voxel, in the voxels' order")
        H = self.header
        reads = [b.column(H).read_horizons(table, d, chunk_walkers=chunk_walkers, reference=H, walker_moments=True)
                 for b in blocks]
        cat = lambda k: np.concatenate([getattr(r, k) for r in reads], axis=1)  # noqa: E731
        vw = cat("v_walkers")
        needs = tuple(WeightsNeeds(level, reads[0].needs[i].segments, reads[0].needs[i].bands,
                                   sum(r.needs[i].bytes_read for r in reads), self._stored_bytes()) for i in range(len(d)))
        v_raw = np.array([float(np.mean(m)) for m in vw])
        vg = np.stack([r.v_raw for r in reads], axis=1)
        return WeightsHorizons(needs, d, cat("log_w"), cat("bound"), cat("qexp"), cat("delta"), v_raw, reads[0].n_modes, vg, vw)

    def _replay_weights(self, selected, table, duration, probe, *, outside):
        """Read a single target, using FINISH when it is constant over the reached bands."""
        bands, segments = probe._reach(duration)
        if outside or not segments:
            return self.read_horizons(selected, table, [duration]).at(0)
        end = min((segments[-1] + 1) * probe.bands_per_segment, probe.n_bands)
        reached = table[:end]
        if np.any(reached != reached[:1]):
            return self.read_horizons(selected, table, [duration]).at(0)

        level = fin._target_level(probe, (table,), segments, self.header)
        tables = fin.build_tables(self.header, level, (table,), bands)
        fields: list[list[np.ndarray]] = [[], [], [], []]
        moments = []
        bytes_read = 0
        for ijk in selected:
            block = self.weights_block(ijk, levels=[level], segments=segments)
            column = block.column(self.header)
            needs = column._needs(level, duration)
            result = fin._read_with_tables(column, (needs,), tables)
            for values, name in zip(fields, ("log_w", "bound", "qexp", "delta")):
                values.append(getattr(result, name)[0, 0])
            moments.append(result.v_w[0, 0])
            bytes_read += needs.bytes_read
        needs = WeightsNeeds(level, segments, bands, bytes_read, self._stored_bytes())
        log_w, bound, qexp, delta = (np.concatenate(values) for values in fields)
        return WeightsRead(needs, log_w, bound, qexp, delta, float(np.concatenate(moments).mean()),
                           probe.n_modes, np.array([v.mean() for v in moments]))

    def finish_horizons(self, voxels, targets, durations_s, *, blocks=None, tables_store=None):
        """Read every placement in `targets` at the given durations through FINISH.

        The target tables must share a resolving level and be constant over the bands read.
        Trial counts cover the whole segments reached by each duration, like the weights.
        If supplied, `blocks` holds one block per voxel in the same order, including the
        walker level for its trial counts.
        """
        return self.prepare_finish(targets, durations_s, tables_store=tables_store)(voxels, blocks=blocks)

    def prepare_finish(self, targets, durations_s, *, variance=True, tables_store=None):
        """Prepare a FINISH read callable for repeated voxel reads at these placements and durations. ``variance``: as
        :func:`~dmipy_replay.replay.weights.finish.read_horizons` takes it (False leaves ``v_w`` NaN and forms no variance
        factor; the other numbers are the same either way). ``tables_store``: as
        :func:`~dmipy_replay.replay.weights.finish.build_tables` takes it."""
        d = np.array(durations_s, np.float64)
        if d.ndim != 1 or d.size < 1 or np.any(np.diff(d) <= 0):
            raise ValueError("durations_s: a strictly increasing 1-D list of read durations")
        targets = tuple(targets)
        self.pack
        probe = self._probe()
        header = probe.header
        reach = [probe._reach(duration) for duration in d]
        bands, segments = reach[-1]
        level = fin._target_level(probe, targets, segments, header)
        tables = fin.build_tables(header, level, targets, bands, tables_store=tables_store)
        levels = ["walker"] if level == "walker" else ["walker", level]
        end_steps = [probe.band_edges[bands[-1] + 1] for bands, _ in reach]

        def read(voxels, *, blocks=None):
            vox, _ = self._voxel_list(voxels)
            if blocks is None:
                blocks = self.weights_block(vox, levels=levels, segments=segments)
            elif len(blocks) != len(vox) or [b.ijk for b in blocks] != vox:
                raise ValueError("blocks: one per voxel, in the voxels' order")
            reads = []
            for block in blocks:
                column = block.column(header)
                needs = tuple(column._needs(level, duration) for duration in d)
                reads.append(fin._read_with_tables(column, needs, tables, variance=variance))
            fields = ("log_w", "bound", "qexp", "delta", "v_w")
            values = [np.concatenate([getattr(r, name) for r in reads], axis=-1) for name in fields]
            trials = np.concatenate([b.trial_counts(header, end_steps) for b in blocks], axis=-1)
            return ColumnarFinishedRead(*values, trials)

        return read

    def _stored_bytes(self):
        return int(sum(int(f["nbytes"]) for f in self.files.values()))   # every file's, held at open

    # ---------------------------------------------------------------------------------------------- source order
    @property
    def pack(self):
        """The layout as a :class:`~dmipy_replay.replay.columnar.ColumnarPack` over the SAME source (one revision, one
        byte count): opened once, on first use, so its header is held as every layout's is (``columnar_fidelity_absent``
        among them); the ``row_source`` column is read through it."""
        if self._pack is None:
            from ..columnar import ColumnarPack
            self._pack = ColumnarPack(getattr(self.src, "uri", None), src=self.src, _weights_checked=True)
            self._pack._columnar_weights = self
        return self._pack

    def source_shards(self):
        """``(n_shards,)`` int64: each shard place's walker count, ``weights.json`` ``shards[p].n_walkers`` (place ``p`` the
        list's ``p``-th entry, as it states). A list whose places are not 0, 1, ... in order is not this layout."""
        shards = self.doc.get("shards")
        if not isinstance(shards, list) or not shards or any(
            not isinstance(shard, dict) or not _is_int(shard.get("place")) or shard["place"] != place
            or not _is_int(shard.get("n_walkers")) or shard["n_walkers"] <= 0
            for place, shard in enumerate(shards)
        ):
            raise ColumnarWeightsRefusal("columnar_weights_not_this_layout", "weights.json states no shards in place order")
        return np.array([int(s["n_walkers"]) for s in shards], np.int64)

    def _selection(self, voxels):
        """The index rows of ``voxels`` (None: every voxel; an ijk triple; a list of them), in the index's order, and
        whether they are every voxel. Refused by name: an empty list, a voxel named twice, a voxel not in the index."""
        if voxels is None:
            return list(range(self.n_voxels)), True
        if len(voxels) == 0:
            raise ColumnarWeightsRefusal("columnar_weights_voxels_empty")
        vox, _ = self._voxel_list(voxels)
        rows = [self.voxel_of(ijk) for ijk in vox]
        rows = sorted(rows)
        return rows, len(rows) == self.n_voxels

    def finish_source_order(self, targets, durations_s, *, voxels=None, variance=False, on_voxel=None, tables_store=None):
        """:class:`SourceOrderRead`: the FINISH weights of the walkers of ``voxels`` (None: every voxel of the index; an
        ijk triple; a list of them) at ``targets`` (``P`` tables) and ``durations_s`` (``H``, strictly increasing), per
        walker in SOURCE order -- sorted by (shard place, index in shard) -- whatever the order asked.

        Each walker's numbers are the ones :meth:`prepare_finish` gives it; only the order changes, by the stable argsort of
        its rows' ``row_source`` pairs. No reduction over walkers is formed. Voxels are read one at a time: a voxel's blocks
        and working arrays are released before the next voxel is read, and only its returned arrays are kept;
        ``on_voxel(k, ijk, (start, end))`` is called after the ``k``-th voxel (0-based) with its layout rows (None: nothing).

        Reads: the three JSON files, the reference tables, the selected voxels' weight blocks of the level and segments the
        read needs, and the selected voxels' ``row_source`` rows (through :attr:`pack`, which holds the header). Refused by
        name (:class:`ColumnarWeightsRefusal`): ``columnar_weights_voxels_empty``, ``columnar_weights_voxel_repeated``,
        ``columnar_weights_voxel_unknown``, ``columnar_row_source_absent``, ``columnar_row_source_not_a_permutation`` (a
        pair repeated, a place beyond ``weights.json``'s shards, an index at or beyond its shard's walkers; on a read of
        every voxel, also pairs that are not every walker of every stated shard exactly once); a stated file that is absent
        is ``columnar_file_missing`` (:class:`~dmipy_replay.replay.columnar.ColumnFileMissing`)."""
        rows, whole = self._selection(voxels)
        pack = self.pack
        if "row_source" not in pack.columns:
            raise ColumnarWeightsRefusal("columnar_row_source_absent", f"{getattr(self.src, 'uri', self.src)}")
        n_walkers = self.source_shards()
        descriptor = pack.columns["row_source"]
        if (descriptor.get("dtype") not in ("uint32", "<u4", "=u4")
                or descriptor.get("shape") != [pack.n_rows, 2] or descriptor.get("per_row") is not True):
            raise ColumnarWeightsRefusal("columnar_row_source_not_a_permutation", "row_source must be a uint32 pair per row")
        manifest_shards = [(shard.get("place"), shard.get("file"), shard.get("n_walkers")) for shard in pack.shards]
        weight_shards = [(shard["place"], shard.get("file"), shard["n_walkers"]) for shard in self.doc["shards"]]
        if manifest_shards != weight_shards:
            raise ColumnarWeightsRefusal("columnar_row_source_not_a_permutation", "the descriptors disagree on source shards")
        if whole and int(n_walkers.sum()) != pack.n_rows:
            raise ColumnarWeightsRefusal("columnar_row_source_not_a_permutation", "source walker count differs from row count")
        read = self.prepare_finish(targets, durations_s, variance=variance, tables_store=tables_store)
        names = ("log_w", "bound", "qexp", "delta") + (("v_w",) if variance else ())
        parts = {k: [] for k in names + ("n_tr", "source", "voxel")}
        for k, v in enumerate(rows):
            ijk = self._ijk[v]
            a, b = int(self.voxel_start[v]), int(self.voxel_start[v + 1])
            if b <= a:
                raise ColumnarWeightsRefusal("columnar_weights_voxel_without_walkers", f"voxel {list(ijk)}")
            src = np.asarray(pack.columns_over(["row_source"], [(a, b)])["row_source"], np.int64).reshape(b - a, 2)
            _check_pairs(src, n_walkers, f"voxel {list(ijk)}")
            fr = read([ijk])
            for name in names:
                parts[name].append(getattr(fr, name))
            parts["n_tr"].append(fr.n_tr)
            parts["source"].append(src)
            parts["voxel"].append(np.full(b - a, v, np.int64))
            del fr, src
            if on_voxel is not None:
                on_voxel(k, ijk, (a, b))
        source = np.concatenate(parts.pop("source"), axis=0)
        order = np.lexsort((source[:, 1], source[:, 0]))              # stable: (place, index), as the pack file holds them
        source = source[order]
        repeated = np.flatnonzero(np.all(source[1:] == source[:-1], axis=1))
        if repeated.size:
            raise ColumnarWeightsRefusal("columnar_row_source_not_a_permutation",
                                         f"{repeated.size} pairs repeated, the first {source[repeated[0]].tolist()}")
        if whole and len(source) != int(n_walkers.sum()):
            raise ColumnarWeightsRefusal("columnar_row_source_not_a_permutation",
                                         f"every voxel read holds {len(source)} walkers, the shards state "
                                         f"{int(n_walkers.sum())}")
        out = {"source": source}
        for name in list(parts):
            got = np.concatenate(parts.pop(name), axis=-1)
            out[name] = np.take(got, order, axis=-1)
            del got
        return SourceOrderRead(log_w=out["log_w"], bound=out["bound"], qexp=out["qexp"], delta=out["delta"],
                               v_w=out.get("v_w"), n_tr=out["n_tr"], source=out["source"], voxel=out["voxel"])


def open_weights(uri, *, revision=None, workers=8):
    """The :class:`ColumnarWeights` of the layout at ``uri`` (a directory, or ``hf://owner/name/prefix``), read by range."""
    from ..columnar import ColumnSource
    return ColumnarWeights(ColumnSource(uri, revision=revision, workers=workers))


# ---------------------------------------------------------------------------------------------------------- padded signals
def take_walkers(arrays, idx):
    """The tensors of a pack's walkers ``idx`` (any order, repeats allowed; every window's under its ``s{i}/`` prefix): each
    walker-leading tensor gathered, an events stream gathered record by record with its offsets rebuilt, the tables whole
    (:func:`~dmipy_replay.replay.compression.walker_rows` for an index array)."""
    from ..compression import _per_walker, position_shape
    idx = np.asarray(idx, np.int64)
    n_w = position_shape(arrays)[0]
    if idx.ndim != 1 or (idx.size and (idx.min() < 0 or idx.max() >= n_w)):
        raise ValueError(f"idx: walker indices in [0, {n_w})")
    out = {}
    for k, v in arrays.items():
        base = k.split("/")[-1]
        if not _per_walker(k, arrays):
            out[k] = v
        elif base.endswith("_events_offsets"):
            off = np.asarray(v, np.int64)
            cnt = (off[1:] - off[:-1])[idx]
            out[k] = np.r_[0, np.cumsum(cnt)].astype(np.asarray(v).dtype)
        elif base.endswith(("_events_t", "_events_label")):
            off = np.asarray(arrays[k[:len(k) - len(base)] + base.rsplit("_events_", 1)[0] + "_events_offsets"], np.int64)
            a = np.asarray(v)
            out[k] = np.concatenate([a[off[i]:off[i + 1]] for i in idx]) if idx.size else a[:0]
        elif np.shape(v)[0] != n_w:
            raise ValueError(f"tensor {k!r} holds {np.shape(v)[0]} rows for {n_w} walkers: it is neither walker-leading "
                             "nor a table a reader keeps whole")
        else:
            out[k] = np.asarray(v)[idx]
    return out


def padded(pack, multiple=PAD_WALKERS):
    """``(pack', n)``: ``pack`` with its walkers padded to a multiple of ``multiple`` by copies of its last walker (``pack``
    itself where it is one already), and ``n`` its own walker count, the rows of ``pack'`` that are ``pack``'s."""
    from ..compression import position_shape
    from ..replay import check_class
    n = int(pack.n_walkers)
    pad = (-n) % int(multiple)
    if pad == 0:
        return pack, n
    check_class(pack.meta)
    arrays = take_walkers(pack.arrays, np.r_[np.arange(n), np.full(pad, n - 1)])
    wp = dict(pack.meta.get("walk_params") or {}, n_walkers=position_shape(arrays)[0])
    return type(pack)(arrays, dict(pack.meta, walk_params=wp), source=pack.source), n


def walker_signals(pack, waveform, *, multiple=PAD_WALKERS, **kw):
    """:meth:`~dmipy_replay.replay.replay.ReplayPack.walker_signals` ``(w, ew, E)`` of ``pack``'s walkers, the batch padded to
    a multiple of ``multiple`` walkers (:func:`padded`) and the padding dropped: every walker's phase product takes the
    batch's main kernel path, so a walker's signal is the same number in any batch that is so padded -- a voxel's view and
    the walker's shard alike. ``**kw`` as ``walker_signals``'. Similarity views are refused by name
    (``weights_similarity_view_not_read``)."""
    from ..planning import planned
    _refuse_similarity_view(pack.meta, kw.get("tissue"))
    p, n = padded(pack, multiple)
    w, ew, E = p._walker_signals_for_read(waveform, **kw)
    if p is pack:
        return w, ew, E
    return np.asarray(w)[:n], np.asarray(ew)[:n], planned(np.asarray(E)[:n], E.plan)


__all__ = ["FORMAT", "LAYOUT", "PAD_WALKERS", "REFUSALS", "WEIGHTS_FILE", "ColumnarWeights", "ColumnarWeightsRefusal",
           "SourceOrderRead", "WeightsBlock", "block_header", "open_weights", "padded", "take_walkers", "walker_signals"]
