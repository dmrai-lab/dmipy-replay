"""A weighted read in the client: the stored paths of a permeable reference replayed plainly, one likelihood weight per
walker at the mean, the permeability the read states being the tissue's (:attr:`~dmipy_replay.spec.tissue.Tissue.kappa_target`).

What this module adds to the reader (:mod:`~dmipy_replay.replay.weights.reader`, the formulas) and the decoder
(:mod:`~dmipy_replay.replay.weights.column`, the column) is the glue and nothing of their mathematics:

* :class:`WeightsColumn` -- an encoded column (the replay pack's own, :attr:`~dmipy_replay.replay.replay.ReplayPack.weights`,
  its streams pulled when a read first needs them: :mod:`~dmipy_replay.replay.weights.pack`) and **nothing beside it**: the reference it was walked at (a rung per walker,
  a rung per (walker, object), or the pooled replay pack of both with the 0 rung: the header's ``reference.designs``), the
  units (``length_m``, ``step_s``) and the layout are the header's, and a header that lacks a field is refused by that
  field's name (:func:`~dmipy_replay.replay.weights.column.check_header`);
* :func:`target_table` -- a permeability given as a number, one per object, or a (band x object) table, as the
  per-(band, object) table the reader reads;
* :meth:`WeightsColumn.needs` -- the **seam**: which level and which segments (and how many bytes) a read needs, stated
  before a stream is decoded and before any path is read; the level is the coarsest that resolves what the target AND the
  header's reference resolve; what fetches them (the Hub) reads this and nothing else;
* :meth:`WeightsColumn.read` -- the decoded read: log weight, truncation bound, quantisation exponent per walker and
  the light-tailed ``v_raw``; :meth:`WeightsColumn.read_horizons` -- the same at several durations, the terms formed once
  and folded cumulatively (what a design-point proof reads at every horizon). Both read the column **by walker chunk**: the
  rows of one chunk are decoded, folded into the walkers' sums and dropped, so the rows held at once are one chunk's
  (:data:`~dmipy_replay.replay.weights.reader.ROW_BYTES` bytes each of working memory), whatever the number of walkers;
* :func:`replay_weighted` (:meth:`~dmipy_replay.replay.replay.ReplayPack.replay_weighted`) -- the read of the replay pack's own
  column (a replay pack without one is refused by name, ``weights_column_absent``: it serves its walked permeability by its
  plain replay); the client's own
  :meth:`~dmipy_replay.replay.replay.ReplayPack.walker_signals` of the stored paths, every tier it carries unchanged,
  combined by the in-sample control variate and stated by one
  :class:`~dmipy_replay.replay.weights.reader.WeightsReadPlan` per observable (the real and imaginary part of every
  measurement). A read the plan refuses raises by name; no number stands in for it.

A column whose reference walk ended before the band edges is read as its header states it: edges cut at the walk's end (a
read of an instant beyond them is refused, ``weights_horizon_beyond_column``), or the full edges with segments that hold no
row (a segment without a trial decodes to no row). A header cannot tell the second form's walk end from its window, so a
producer that walks a reference short states the cut edges.

Not covered, and refused by name or absent: a time-switched (epoch) design (``weights_epoch_design_not_read``),
magnetisation transfer with a time-varying permeability.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace

import numpy as np

from . import column as col_mod
from . import reader as rd
from .column import CodecRefusal, Encoded, LEVELS, prefix_header

#: the levels from the coarsest to the finest: a read takes the first that serves its target
LEVEL_ORDER = ("walker", "object", "band", "cell")

DEFAULT_READ_CHUNK_WALKERS = 128
READ_WORKERS_ENV = "DMIPY_REPLAY_READ_WORKERS"


def _read_worker_count():
    value = os.environ.get(READ_WORKERS_ENV, "1")
    try:
        workers = int(value)
    except ValueError:
        workers = 0
    if workers < 1:
        raise ValueError(f"read_workers_invalid: {READ_WORKERS_ENV} must be a positive integer; got {value!r}")
    return workers


@dataclass(frozen=True)
class WeightsNeeds:
    """What a read needs of a column, stated before anything is decoded: the ``level`` (the coarsest that serves the
    target), the ``segments`` and ``bands`` the read's duration reaches, and the column's bytes of that level over those
    segments against the whole column's."""
    level: str
    segments: tuple
    bands: tuple
    bytes_read: int
    bytes_stored: int

    def __str__(self):
        return (f"level {self.level}, segments {list(self.segments)} (bands {self.bands[0]}..{self.bands[-1]}): reads "
                f"{self.bytes_read} of {self.bytes_stored} bytes")


@dataclass(frozen=True)
class WeightsRead:
    """The weights of one read: per walker ``log_w``, the truncation ``bound`` on it, the quantisation exponent ``qexp``
    and the rounding's pointwise interval ``delta`` (both from the decoded column's own rounding steps:
    :func:`~dmipy_replay.replay.weights.reader.log_weight_horizons`; ``|log_w - log_w(unrounded)| <= delta`` for every
    rounding, the interval a reader of the rounding term takes as ``Delta``), ``v_raw`` the light-tailed variance factor of
    the read and ``n_modes`` the modes the column stores; ``needs`` is what was read (its ``segments``: the time segments
    whose rows the weights hold)."""
    needs: WeightsNeeds
    log_w: np.ndarray
    bound: np.ndarray
    qexp: np.ndarray
    delta: np.ndarray
    v_raw: float
    n_modes: int
    v_raw_groups: np.ndarray | None = None     #: ``(n_groups,)`` the variance factor per group of walkers (a voxel), or None


@dataclass(frozen=True)
class WeightsHorizons:
    """:class:`WeightsRead` at several durations: ``needs`` one :class:`WeightsNeeds` per horizon, ``durations_s`` (H,),
    ``log_w``, ``bound``, ``qexp``, ``delta`` ``(H, n_walkers)`` and ``v_raw`` ``(H,)``; :meth:`at` is the read of one
    horizon."""
    needs: tuple
    durations_s: np.ndarray
    log_w: np.ndarray
    bound: np.ndarray
    qexp: np.ndarray
    delta: np.ndarray
    v_raw: np.ndarray
    n_modes: int
    v_raw_groups: np.ndarray | None = None     #: ``(H, n_groups)``, or None
    #: ``(H, n_walkers)`` each walker's predicted second moment, the terms ``v_raw`` is the mean of (``walker_moments=True``
    #: of :meth:`WeightsColumn.read_horizons`), or None
    v_walkers: np.ndarray | None = None

    def at(self, h):
        """The :class:`WeightsRead` of horizon ``h``."""
        return WeightsRead(self.needs[h], self.log_w[h], self.bound[h], self.qexp[h], self.delta[h], float(self.v_raw[h]),
                           self.n_modes, None if self.v_raw_groups is None else self.v_raw_groups[h])


def target_table(kappa, n_bands, n_objects):
    """The target as the ``(n_bands, n_objects)`` table of the reader, in the units the number was given in: a number
    (every band and object), ``(n_objects,)`` (per object, every band) or ``(n_bands, n_objects)`` (a schedule per
    object). Refused: a negative or non-finite value, any other shape. A one-column table is not built: uniform in
    objects is a number per band, which only a ``(n_bands, 1)`` array states, and that is the table form this returns
    for a number."""
    k = np.asarray(kappa, np.float64)
    if not np.all(np.isfinite(k)) or np.any(k < 0):
        raise ValueError("a permeability is finite and >= 0")
    if k.ndim == 0:
        return np.full((n_bands, 1), float(k))
    if k.shape == (n_objects,):
        return np.tile(k[None, :], (n_bands, 1))
    if k.shape == (n_bands, n_objects):
        return k
    raise ValueError(f"a permeability is a number, one per object {(n_objects,)} or a (band x object) table "
                     f"{(n_bands, n_objects)}; got shape {k.shape}")


@dataclass(frozen=True)
class WeightsColumn:
    """An encoded weight column, read through its header alone (:class:`~dmipy_replay.replay.weights.column.Encoded`).
    The header states the reference (``reference.designs``: the walkers each design draws, its rung table ``kappa*`` per
    object, probabilities, seed and kind), the units (``length_m``: the column's unit of length in metres, ``kappa* =
    kappa length_m / D``; ``step_s``: the seconds one step of ``band_edges`` is) and the layout. Nothing is passed beside
    it, and nothing is defaulted: a header that lacks a field or states one that cannot be right is refused by that
    field's name at construction. ``n_held`` is the walker prefix the column is read on (the first ``n_held`` walkers,
    those of a replay pack's walker prefix), or None for all of the column's walkers. A prefix is a fair sample of the
    walkers only if they are stored in random order, which the replay pack declares
    (``compression.precision_tiers.walkers_shuffled``) and ``walkers_shuffled`` carries (None: undeclared); a prefix of a
    column that does not carry ``True`` is refused by name (``weights_prefix_not_fair``)."""
    encoded: Encoded
    n_held: int | None = None
    walkers_shuffled: bool | None = None

    def __post_init__(self):
        h = col_mod.check_header(self.encoded.header)
        if self.n_held is not None and not 1 <= int(self.n_held) <= h["n_walkers"]:
            raise ValueError(f"n_held: a prefix of 1..{h['n_walkers']} walkers; got {self.n_held!r}")
        if self.n_held is not None and int(self.n_held) < h["n_walkers"] and self.walkers_shuffled is not True:
            raise CodecRefusal("weights_prefix_not_fair", f"a prefix of {self.n_held} of {h['n_walkers']} walkers is a fair "
                               f"sample only if the walkers are in random order; the pack's walkers_shuffled is "
                               f"{self.walkers_shuffled!r}")

    # -- the header, read once
    @property
    def n_walkers(self):
        """The walkers read: the prefix held, or all of the column's."""
        return int(self.encoded.header["n_walkers"] if self.n_held is None else self.n_held)

    @property
    def header(self):
        """The header of the walkers read (:func:`~dmipy_replay.replay.weights.column.prefix_header`)."""
        return prefix_header(self.encoded.header, self.n_walkers)

    def prefix(self, n):
        """This column on its first ``n`` walkers: a pack's streams pull only the chunks those walkers lie in."""
        from .pack import PackStreams
        st = self.encoded.streams
        if isinstance(st, PackStreams):
            return WeightsColumn(Encoded(self.encoded.header, PackStreams(st.source, st.blk, n, self.encoded.header),
                                         self.encoded.seeded_reference), n_held=int(n),
                                 walkers_shuffled=self.walkers_shuffled)
        return WeightsColumn(self.encoded, n_held=int(n), walkers_shuffled=self.walkers_shuffled)

    @property
    def bytes_pulled(self):
        """The column's bytes pulled from the replay pack so far (tables and stream prefixes); 0 for a column held whole."""
        from .pack import PackStreams
        st = self.encoded.streams
        return st.bytes_pulled if isinstance(st, PackStreams) else 0

    @property
    def n_objects(self):
        return int(self.encoded.header["n_objects"])

    @property
    def n_modes(self):
        return int(self.encoded.header["n_modes"])

    @property
    def u_max(self):
        return float(self.encoded.header["u_max"])

    @property
    def length_m(self):
        return float(self.encoded.header["length_m"])

    @property
    def step_s(self):
        return float(self.encoded.header["step_s"])

    @property
    def band_edges(self):
        return np.asarray(self.encoded.header["band_edges"], np.int64)

    @property
    def n_bands(self):
        return len(self.band_edges) - 1

    @property
    def bands_per_segment(self):
        return int(self.encoded.header["bands_per_segment"])

    @property
    def levels(self):
        """The levels this column ships, finest last."""
        return tuple(lv for lv in LEVEL_ORDER if lv in self.encoded.header["levels"])

    def to_column_units(self, kappa, D):
        """``kappa`` (m/s) as ``kappa* = kappa length_m / D``: the permeability in the units of ``1 / u``."""
        if not (np.isfinite(D) and D > 0):
            raise ValueError(f"the walk's diffusivity D is a positive number (m^2/s); got {D!r}")
        return np.asarray(kappa, np.float64) * self.length_m / float(D)

    # -- the seam
    def _reach(self, duration_s):
        """``(bands, segments)`` a read of ``duration_s`` seconds reaches: the bands that start before its end, and
        the segments holding them (a read takes whole segments: the weight is a martingale, so the extra time is
        unbiased and costs its variance)."""
        edges = self.band_edges
        n_steps = _trial_steps(duration_s, self.step_s, edges[-1])
        bands = tuple(int(b) for b in np.nonzero(edges[:-1] < n_steps)[0])
        bps = self.bands_per_segment
        return bands, tuple(sorted({b // bps for b in bands}))

    def _probe(self, level, segments):
        """A :class:`~dmipy_replay.replay.weights.column.Column` of the rows ``level`` holds for ``segments`` with no
        values: what :func:`~dmipy_replay.replay.weights.column.cell_kappa` judges a target against, so that the one rule
        of what a level can serve is the codec's, asked before anything is decoded."""
        bps, n_obj = self.bands_per_segment, self.n_objects
        segs = np.asarray(segments, np.int64)
        by_obj, by_band = LEVELS[level]
        seg = segs
        obj = band = None
        if by_band:
            band = np.concatenate([np.arange(s * bps, min((s + 1) * bps, self.n_bands)) for s in segs])
            seg = band // bps
        if by_obj:
            seg = np.repeat(seg, n_obj)
            obj = np.tile(np.arange(n_obj), len(seg) // n_obj)
            if band is not None:
                band = np.repeat(band, n_obj)
        z = np.zeros((len(seg), 1))
        return col_mod.Column(level, self.n_walkers, np.zeros(len(seg), np.int64), seg, obj, band,
                              np.zeros(len(seg), np.int64), z, np.zeros(1), self.u_max, bps)

    def _level(self, table, segs):
        """The coarsest level this column ships whose rows resolve what the target ``table`` AND the header's reference
        resolve over ``segs`` (:func:`~dmipy_replay.replay.weights.reader.check_resolves`, asked of the rows' layout before
        anything is decoded). Refused by name (``weights_level_too_coarse``) where none does."""
        return self._resolved_layout(table, segs)[0].level

    def _resolved_layout(self, table, segs, header=None):
        """``(layout, targets)`` of :meth:`_level`; ``header`` the header whose reference is judged (this column's when
        None)."""
        last = None
        h = self.header if header is None else header
        for level in self.levels:
            layout = self._probe(level, segs)
            try:
                targets = rd.check_resolves(layout, h, table)
            except CodecRefusal as e:
                last = e
                continue
            return layout, targets
        raise CodecRefusal("weights_level_too_coarse", f"none of this column's levels {list(self.levels)} serves the "
                           f"target and the reference; the finest said: {last}") from last

    def _read_reference(self, reference):
        """Check that a reference override describes this column's layout."""
        if reference is None:
            return self.header
        ref = col_mod.check_header(reference)
        own = self.header
        if col_mod.has_walker_sets(own) or col_mod.has_walker_sets(ref):
            raise CodecRefusal("design_table_mismatch", "seeded denominators belong to the pack's own reference")
        other = [k for k in sorted(own) if k not in ("n_walkers", "reference", "stochastic_rounding") and not
                 _same_value(own[k], ref[k])]
        if other:
            raise CodecRefusal("weights_header_field_invalid", f"reference: a header of another layout ({', '.join(other)} "
                               "differ from the column's)")
        return ref

    def _needs(self, level, duration_s):
        """What a read of ``duration_s`` at ``level`` pulls: a replay pack's column states it exactly from the tables of
        its segments (pulled to state it); a column held whole states its streams and offset tables."""
        from .pack import PackStreams
        bands, segs = self._reach(duration_s)
        st = self.encoded.streams
        if isinstance(st, PackStreams):
            stored = sum(int(b) + 8 * (st.n_chunks * len(st.blk["fields"][lv]) + 1)
                         for lv, bs in st.blk["bytes"].items() for b in bs)
            return WeightsNeeds(level, segs, bands, st.nbytes(level, segs), stored)
        nb = self.encoded.nbytes
        return WeightsNeeds(level, segs, bands, nb(level, segs), nb())

    def needs(self, table, duration_s):
        """:class:`WeightsNeeds` of a read of the target ``table`` (:func:`target_table`, column units) lasting
        ``duration_s``: the coarsest level this column ships that serves the target and the reference its header states.
        Refused by name (``weights_level_too_coarse``) where none does, ``weights_horizon_beyond_column`` where the read
        outlasts the column's band edges."""
        return self._needs(self._level(table, self._reach(duration_s)[1]), duration_s)

    def read(self, table, duration_s, *, groups=None, n_groups=None, chunk_walkers=DEFAULT_READ_CHUNK_WALKERS):
        """The weights of a read of the target ``table`` (column units) lasting ``duration_s``: only the streams
        :meth:`needs` names are decoded, and the weight is ``q' / m`` of the header's reference
        (:func:`~dmipy_replay.replay.weights.reader.log_weight_horizons`: one rung, a rung per walker, per (walker,
        object), or the pooled designs). The one-horizon case of :meth:`read_horizons`."""
        return self.read_horizons(table, [duration_s], groups=groups, n_groups=n_groups,
                                  chunk_walkers=chunk_walkers).at(0)

    def read_horizons(self, table, durations_s, *, groups=None, n_groups=None, chunk_walkers=DEFAULT_READ_CHUNK_WALKERS,
                      reference=None, walker_moments=False):
        """The weights of the read of ``table`` at each of several durations (strictly increasing, seconds):
        :class:`WeightsHorizons` ``h`` is the read of ``durations_s[h]`` (the segments it reaches; the rows' terms are formed
        once and folded over each prefix, :func:`~dmipy_replay.replay.weights.reader.log_weight_horizons`), all at the level
        the longest read takes (a shorter read alone may be served by a coarser level, with a different rounding; its
        weights are the same quantity). The column is read by walker chunk. The positive integer
        ``chunk_walkers`` sets the size of the calculation batch, independently of the stored chunk size. Encoded
        chunks are decoded in storage order and split or combined for the calculation. The batch's rows are folded into
        the walkers' sums and the variance factor (:class:`~dmipy_replay.replay.weights.reader.VFactor`) and dropped before
        the next batch. By default, one batch is computed at a time. Set ``DMIPY_REPLAY_READ_WORKERS`` to an integer greater
        than one to compute batches in spawned processes, each with a single BLAS thread. Decoded row memory scales with
        the number of workers, the calculation batch and the storage chunk sizes. Each walker's
        entries and each ``v_raw`` are bit for bit those of the whole column decoded at once
        (:func:`~dmipy_replay.replay.weights.column.decode`). With ``groups`` ((n_walkers,) ints in
        ``[0, n_groups)``, -1 none: the voxel each walker started in) the variance factor is also formed per group
        (``v_raw_groups``, :meth:`~dmipy_replay.replay.weights.reader.VFactor.values_by_group`).

        What does not depend on the chunk is done once per read, before the first chunk: the header's check, its
        densities, rung tables and basis terms (:class:`~dmipy_replay.replay.weights.reader.ReferenceTerms`), and the
        judgement that the level's rows resolve the target and the reference (:meth:`_level`, on the rows of every segment the read
        reaches: a chunk's rows, and a horizon's, are a part of them, so no chunk can draw a refusal the level did
        not).

        Memory: beside the chunk's rows (:data:`~dmipy_replay.replay.weights.reader.ROW_BYTES` per row and node) and the
        walkers' sums (:data:`~dmipy_replay.replay.weights.reader.WALKER_BYTES`), which do not grow with the header, the
        read holds the rung tables of its reference for its whole length, which ``ROW_BYTES`` does not count:
        :data:`~dmipy_replay.replay.weights.reader.RUNG_TABLE_BYTES` (12) bytes per node and object
        (:class:`~dmipy_replay.replay.weights.reader.RungTable`: the float64 rungs and their int32 index) for each
        density of the log weights and each design of the variance factor, about 24 MB per design at 201 nodes and
        10^4 objects, the same at every number of walkers. The basis uses another 32 bytes per distinct (target, rung)
        pair reachable at the level and segments read, plus the mode coefficients for each distinct permeability.

        ``reference``: the header whose REFERENCE (its designs: their densities and their shares of the walkers) the weights
        are formed with, in place of this column's own; None (the default) is this column's. A walker's numbers are a
        function of its own rows and of the reference's densities and shares alone, never of its index, so the rows of
        some walkers of a larger pack -- a voxel's block of a columnar layout
        (:mod:`~dmipy_replay.replay.weights.columnar`), decoded as a column of its own -- read under the PACK's header give
        each walker the numbers it has in the pack. The reference's header must state this column's layout (levels, steps,
        bands, objects, ``u_max``); only its designs and walker count differ. ``walker_moments`` also returns each walker's
        predicted second moment (``v_walkers``), the terms ``v_raw`` is the mean of."""
        workers = _read_worker_count()
        d = np.asarray(durations_s, np.float64)
        if d.ndim != 1 or d.size < 1 or np.any(np.diff(d) <= 0):
            raise ValueError("durations_s: a strictly increasing 1-D list of read durations")
        reached = self._reach(d[-1])[1]
        if not col_mod._is_int(chunk_walkers) or chunk_walkers < 1:
            raise ValueError("chunk_walkers: a positive integer")
        ref = self._read_reference(reference)
        layout, targets = self._resolved_layout(table, reached, ref)
        level = layout.level
        needs = tuple(self._needs(level, x) for x in d)
        h, n = ref, self.n_walkers
        whole = col_mod.check_header(self.encoded.header)
        lw, bound, qe, dl = (np.empty((len(d), n)) for _ in range(4))
        seeded = self.encoded.seeded_reference
        terms = rd.ReferenceTerms(h, seeded)
        terms._prepare_basis(layout, targets)
        del layout, targets
        # Collect path-integrity refusals in storage order before deciding support.
        # An impermeable reference cannot supply a variance ratio for a changed target.
        last_band = min((reached[-1] + 1) * self.bands_per_segment, self.n_bands)
        v = (None if terms.impermeable and np.any(np.asarray(table)[:last_band] > 0)
             else rd.VFactor(h, table, len(d), n, seeded))
        logs = None if seeded is None else seeded.logs[[nd.segments[-1] for nd in needs], :n]
        chunks = col_mod._read_chunks(whole, self.encoded.streams, level, needs[-1].segments, n, int(chunk_walkers))
        try:
            if workers == 1:
                for first, chunk in chunks:
                    last = first + chunk.n_walkers
                    ends = [int(np.searchsorted(chunk.seg, nd.segments[-1], side="right")) for nd in needs]
                    kt = col_mod.table_at(chunk, table)
                    lw[:, first:last], bound[:, first:last], qe[:, first:last], dl[:, first:last] = \
                        terms.log_weight_horizons(chunk, kt, ends, stored_log=None if logs is None else logs[:, first:last])
                    if v is not None:
                        for i, end in enumerate(ends):
                            v.add_rows(i, first, col_mod.head(chunk, end), kt[:end])
                    del chunk
            else:
                from ._parallel_read import read_chunks
                read_chunks(chunks, needs, terms, table, v, (lw, bound, qe, dl), workers, logs=logs)
        except (CodecRefusal, rd.WeightsRefusal):
            stored_size = whole["chunk_walkers"]
            if chunk_walkers == stored_size:
                raise
            # A refusal can name the count in a storage chunk. Use the original
            # boundaries for that diagnostic and for the order of refusals.
            return self.read_horizons(table, d, groups=groups, n_groups=n_groups, chunk_walkers=stored_size,
                                      reference=reference, walker_moments=walker_moments)
        if v is None:
            raise rd.WeightsRefusal("weights_reference_impermeable")
        vg = None if groups is None else v.values_by_group(groups, n_groups)
        vw = v._second_moments() if walker_moments else None
        return WeightsHorizons(needs, d, lw, bound, qe, dl, v.values(), self.n_modes, vg, vw)


def _same_value(a, b):
    """Whether two header values are the same (numbers, lists and dicts compared by value; arrays elementwise)."""
    if isinstance(a, dict) or isinstance(b, dict):
        return isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys() and all(_same_value(a[k], b[k]) for k in a)
    try:
        return bool(np.array_equal(np.asarray(a), np.asarray(b)))
    except (TypeError, ValueError):
        return a == b



def _outside_declared_range(weights, table, bands):
    rungs = {id(d["rungs"]): d["rungs"] for d in weights.header["reference"]["designs"]}.values()
    minimum = np.minimum.reduce([np.min(rung, axis=0) for rung in rungs])
    maximum = np.maximum.reduce([np.max(rung, axis=0) for rung in rungs])
    target = np.asarray(table)[list(bands)]
    return np.any(target < minimum) or np.any(target > maximum)


def declared_permeability(pack):
    """``(lowest, highest)`` in m/s of the one permeability target the pack's weights hold: at or above every object's lowest
    declared rung and at or below every object's highest (:func:`_outside_declared_range`, over every band, for a number).
    The sealed objects do not count: their rungs are 0, and one number leaves them closed (:func:`_weighted_target`). The sentence for why there is none is returned for a pack without a column or without the diffusivity that converts units."""
    from ..columnar import ColumnarPack
    if isinstance(pack, ColumnarPack):
        column = pack._weight_column()
        col = None if column is None else column._probe()
    else:
        col = pack.weights
    if col is None:
        return "this pack holds no weights for another permeability"
    if pack.diffusivity is None:
        return "the pack records no diffusivity, which converts the permeability to the column's units"
    leaking = np.setdiff1d(np.arange(col.n_objects), col.header["sealed_objects"])
    if not len(leaking):
        return "every wall of this pack is sealed"
    rungs = _leaking_rungs(col, leaking)
    lowest = np.minimum.reduce([r.min(axis=0) for r in rungs]).max()
    highest = np.maximum.reduce([r.max(axis=0) for r in rungs]).min()
    scale = float(pack.diffusivity) / col.length_m                 # kappa = kappa* D / length (the inverse of to_column_units)
    return float(lowest) * scale, float(highest) * scale


def _leaking_rungs(col, leaking):
    """Per design of the reference walk, the permeabilities (column units) by rung and leaking object."""
    rungs = {id(d["rungs"]): d["rungs"] for d in col.header["reference"]["designs"]}
    return [np.asarray(rung, np.float64)[:, leaking] for rung in rungs.values()]


def _walked_reference(pack):
    """Read the reference tables without opening the likelihood streams."""
    from .pack import ArraySource, CHANNEL, resolve_header

    loader = getattr(pack, "_reference_loader", None)
    if loader is not None:
        return loader()
    block = ((pack.meta.get("compression") or {}).get("channels") or {}).get(CHANNEL)
    if block is None:
        return None
    return resolve_header(block["header"], ArraySource(pack._column_tensors))


def _object_keys(wall, count):
    """What names each instance of a wall as an object in space: its kind, centre and axis (and length); ``None`` where the
    spec does not declare them all, so that nothing can be said of which instances share an object."""
    from ..orbit import _surface_cylinders

    surface = wall.surface
    if surface.kind not in ("cylinder", "sphere"):
        return None
    instances = _surface_cylinders(vars(surface))
    if len(instances) != count:
        return None
    axis = None
    if surface.kind == "cylinder":
        axis = None if surface.axis is None else np.asarray(surface.axis, dtype=float)
        if axis is None or axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) == 0:
            return None
        axis = axis / np.linalg.norm(axis)
        axis = axis * (1.0 if axis[np.flatnonzero(axis)[0]] > 0 else -1.0)      # an axis and its opposite are one axis
        axis = tuple(axis)
    length = None if surface.length is None else float(surface.length)
    return [(surface.kind, tuple(np.asarray(centre, dtype=float)), axis, length) for centre, _ in instances]


def _wall_objects(walls, n_objects):
    """Map the weights' objects to the walls' instances: per wall, the object of each of its instances.

    Walls with the same centre (and, for a cylinder, the same axis) are ONE object, as the inner wall and the sheath of a
    myelinated axon are: they are counted once, by first appearance, and each instance names its object. Where the spec does
    not declare every centre, instances are counted as they are. The objects must meet the weights' count one to one: a
    wall that holds one centre twice, or a count that differs, gives ``None`` (nothing can be matched)."""
    counts = [len((w.surface.instances or {}).get("radii") or [w.surface.radius]) for w in walls]
    keys = [_object_keys(w, c) for w, c in zip(walls, counts)]
    if any(k is None for k in keys):
        if sum(counts) != n_objects:
            return None
        edges = np.cumsum([0, *counts])
        return [np.arange(a, b) for a, b in zip(edges, edges[1:])]
    named: dict[tuple, int] = {}
    objects = []
    for wall_keys in keys:
        if len(set(wall_keys)) != len(wall_keys):
            return None
        objects.append(np.array([named.setdefault(key, len(named)) for key in wall_keys], dtype=np.intp))
    return objects if len(named) == n_objects else None


def _inside_objects(wall, domain, starts, wall_sealed):
    """Membership of starts in analytic instances. Unresolved geometry cannot prove isolation."""
    from ..orbit import _surface_cylinders

    surface = wall.surface
    if surface.kind not in ("cylinder", "sphere") or surface.length is not None:
        return None
    instances = _surface_cylinders(vars(surface))
    if len(instances) != len(wall_sealed):
        return None
    periodic = np.asarray(domain.boundary) == "periodic"
    size = (np.asarray(domain.box_max) - np.asarray(domain.box_min))[periodic]
    axis = np.asarray(surface.axis, dtype=float)
    if surface.kind == "cylinder":
        if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) == 0:
            return None
        axis = axis / np.linalg.norm(axis)
        if periodic.any() and np.count_nonzero(axis) != 1:
            return None
    memberships = np.zeros(len(starts), dtype=np.intp)
    in_sealed = np.zeros(len(starts), dtype=bool)
    for (centre, radius), sealed in zip(instances, wall_sealed):
        delta = starts - centre
        delta[:, periodic] -= size * np.rint(delta[:, periodic] / size)
        if surface.kind == "cylinder":
            delta -= (delta @ axis)[:, None] * axis
        within = np.linalg.norm(delta, axis=1) < radius
        memberships += within
        if sealed:
            in_sealed |= within
    return memberships, in_sealed


def _start_rows(pack, compartment):
    """Read starting pool labels and, when needed, the stored starts of the selected walkers."""
    from ..compression import occupancy_events
    from .. import position_integrals

    first = pack.window(0) if pack.n_windows > 1 else pack
    channel = ((first.meta.get("compression") or {}).get("channels") or {}).get("compartment") or {}
    col = next((c for c in channel.get("columns", ()) if c["name"] == "comp"), None)
    labels = occupancy_events(first.arrays, col)[0] if col is not None else None
    if position_integrals.only(first.meta):
        record = first.meta["walk_params"][position_integrals.SOURCE]
        labels = np.asarray(first.arrays[record["pool_at_start"]])
    start_pools = getattr(pack, "_plain_start_pools", pack.substrate.seeding.pools)
    if labels is None and len(start_pools) == 1:
        labels = np.full(first.n_walkers, next(iter(start_pools)))
    if labels is None:
        return None, None
    if compartment is None:
        return labels, lambda: first.r0
    selected = np.asarray(compartment)
    if selected.dtype != bool:
        selected = labels == int(selected)
    return labels[selected], lambda: first.r0[selected]


_FIRST_STARTS = 256          #: starts looked at before all of them


def _isolated_in_pool(pool, walls, objects, leaking, domain, starts):
    """Prove that every start belongs to one sealed enclosure of this pool. One start that does not decides: a few are
    looked at before all of them."""
    if any(wall.outside_pool == pool and leaking[indices].any() for wall, indices in zip(walls, objects)):
        return False
    return all(_all_enclosed(pool, walls, objects, leaking, domain, part) for part in np.split(starts, [_FIRST_STARTS]) if len(part))


def _all_enclosed(pool, walls, objects, leaking, domain, starts):
    """Every one of ``starts`` lies in exactly one enclosure of the pool, a sealed one."""
    memberships = np.zeros(len(starts), dtype=np.intp)
    in_sealed = np.zeros(len(starts), dtype=bool)
    for wall, indices in zip(walls, objects):
        if wall.inside_pool != pool:
            continue
        location = _inside_objects(wall, domain, starts, ~leaking[indices])
        if location is None:
            return False
        count, sealed = location
        memberships += count
        in_sealed |= sealed
    return np.all((memberships == 1) & in_sealed)


def _reachable_objects(pack, spec, walls, objects, leaking, suspect, pools, compartment, start_rows):
    """Suspect objects the selected starts could reach through exchanging pools: complete where there are none, else those
    of the first pool that reaches any. Pools no sealed wall encloses come first, since they need no start position."""
    if objects is None:
        return suspect if any(pools.intersection((w.inside_pool, w.outside_pool)) for w in walls) else np.zeros_like(suspect)
    if start_rows is None and getattr(pack, "_can_read_start_rows", False):
        start_rows = lambda: _start_rows(pack, compartment)
    try:
        labels, starts = (None, None) if start_rows is None else start_rows()
    except (ValueError, KeyError, OSError):
        labels, starts = None, None
    if labels is not None:
        pools = set(labels)
    reachable = np.zeros_like(suspect)
    open_walls = [(wall, indices) for wall, indices in zip(walls, objects) if np.any(leaking[indices])]
    enclosed = {pool: any(wall.inside_pool == pool and not leaking[indices].all() for wall, indices in zip(walls, objects))
                for pool in pools}
    for pool in sorted(pools, key=lambda p: enclosed[p]):
        if reachable.any():
            break
        if enclosed[pool] and starts is not None:
            try:
                isolated = _isolated_in_pool(pool, walls, objects, leaking, spec.domain, starts()[labels == pool])
            except (ValueError, KeyError, OSError):
                isolated = False
            if isolated:
                continue
        connected = {pool}
        while True:
            adjacent = {side for wall, _ in open_walls
                        if connected.intersection((wall.inside_pool, wall.outside_pool))
                        for side in (wall.inside_pool, wall.outside_pool) if side is not None}
            if adjacent <= connected:
                break
            connected.update(adjacent)
        for wall, indices in open_walls:
            if connected.intersection((wall.inside_pool, wall.outside_pool)):
                reachable[indices] = suspect[indices]
    return reachable


def _drawable_extrema(header):
    """The smallest and largest drawable rung per object, across the reference's designs."""
    n_objects = header["n_objects"]
    low = np.full(n_objects, np.inf)
    high = np.full(n_objects, -np.inf)
    # A layout repeats its few designs in every shard, with the same table objects: each is looked at once.
    distinct = {(id(d["rungs"]), tuple(np.asarray(d["fractions"]) > 0)): d["rungs"] for d in header["reference"]["designs"]}
    for (_, drawn), rungs in distinct.items():
        values = np.asarray(rungs, dtype=float)
        drawable = np.asarray(drawn)[:, None]
        np.minimum(low, np.min(values, axis=0, where=drawable, initial=np.inf), out=low)
        np.maximum(high, np.max(values, axis=0, where=drawable, initial=-np.inf), out=high)
    return np.stack((low, high))


def _matches_wall(walked, wall, indices):
    """Compare every drawable rung with the file's values by object and direction."""
    from ...spec.tissue import SAME_VALUE

    table = wall.permeability_table
    values = np.asarray([wall.permeability.in_to_out, wall.permeability.out_to_in] if table is None else
                        [table.in_to_out, table.out_to_in], dtype=float)
    if table is None:
        values = values[:, None]
    elif indices is None:
        return np.zeros(walked.shape[1], dtype=bool)
    else:
        values = values.reshape(-1, len(indices))
    return np.all(np.abs(walked[:, None, :] - values) <= SAME_VALUE * np.maximum(walked[:, None, :], values), axis=(0, 1))


def walked_permeabilities(pack, compartment=None, *, pools=None, start_rows=None):
    """The range of drawable permeabilities where a selected read needs weights, or why it cannot be checked.

    A read can use the plain paths if every reachable wall matches its file values, or if its water is isolated
    from the differing walls. A layout can supply pool labels and lazy start positions for its selection.
    """
    from .pack import FLAG

    if (pack.meta.get("replay_envelope") or {}).get(FLAG) is not True:
        return None
    spec = pack.substrate
    walls = [] if spec is None else spec.walls
    if pools is None and spec is not None:
        selected = None if compartment is None else np.asarray(compartment)
        start_pools = getattr(pack, "_plain_start_pools", spec.seeding.pools)
        pools = set(start_pools) if selected is None or selected.dtype == bool else {int(selected)}
    if spec is not None and not any(pools.intersection((w.inside_pool, w.outside_pool)) for w in walls):
        return None
    permeable = [w for w in walls if w.permeability.in_to_out or w.permeability.out_to_in]
    try:
        header = _walked_reference(pack)
    except (ValueError, KeyError, OSError) as exc:
        missing = f"the permeabilities this pack was walked at cannot be read ({exc})"
        header = None
    else:
        missing = "the permeabilities this pack was walked at are stated with its weights, which this view does not hold"
    if header is None:
        if spec is not None and not any(pools.intersection((w.inside_pool, w.outside_pool)) for w in permeable):
            return None
        return missing
    leaking = np.ones(header["n_objects"], dtype=bool)
    leaking[header["sealed_objects"]] = False
    if not leaking.any():
        return None
    if spec is None or pack.diffusivity is None:
        return "the file does not state the walls or diffusivity needed to check the walked permeabilities"
    scale = float(pack.diffusivity) / header["length_m"]
    length = ((pack.meta.get("provenance") or {}).get("length_scaled") or {}).get("s")
    if length is not None:
        scale /= float(length)
    walked = _drawable_extrema(header) * scale
    objects = _wall_objects(walls, len(leaking))
    if objects is None and permeable:
        walls = permeable
        objects = _wall_objects(walls, len(leaking))
    suspect = leaking.copy()
    if objects is None:
        matches = np.logical_and.reduce([_matches_wall(walked, w, None) for w in walls])
        suspect &= ~matches
    else:
        differs = np.zeros_like(suspect)                  # an object is read at its file values only if EVERY wall of it is
        for wall, indices in zip(walls, objects):
            matches = _matches_wall(walked[:, indices], wall, indices)
            if not (wall.permeability.in_to_out or wall.permeability.out_to_in):
                leaking[indices] &= np.any(walked[:, indices] > 0, axis=0)
            differs[indices] |= ~matches
        suspect &= differs
    low, high = walked
    from ...spec.tissue import SAME_VALUE
    suspect |= leaking & (high - low > SAME_VALUE * high)
    if not suspect.any():
        return None
    reachable = _reachable_objects(pack, spec, walls, objects, leaking, suspect, pools, compartment, start_rows)
    if not reachable.any():
        return None
    values = walked[:, leaking]
    return float(values.min()), float(values.max())


def check_plain_permeability(pack, compartment=None, *, pools=None, start_rows=None):
    """Refuse a pack-level plain read that cannot serve a declared wall permeability."""
    walked = walked_permeabilities(pack, compartment, pools=pools, start_rows=start_rows)
    if walked is None:
        return
    if isinstance(walked, str):
        why = walked
    elif walked[0] == walked[1]:
        why = f"this pack was walked at {walked[0]:.4g} m/s, which differs from its file's wall permeability"
    else:
        why = f"this pack was walked at many permeabilities, from {walked[0]:.4g} to {walked[1]:.4g} m/s"
    advice = "State one with replay_weighted(..., tissue=Tissue(kappa_target=...))."
    if getattr(pack, "_columnar_view", False):
        advice = ("This view does not hold weights. State one with pack.replay_weighted(..., voxels=..., "
                  "tissue=Tissue(kappa_target=...)) on its columnar pack.")
    raise ValueError(f"read_needs_permeability: {why}. {advice}")


def _weighted_limits(pack, weights, table, duration, floor_max, allow_uncertified, *, keep_sealed=False):
    """Check target membership and resolve the limits for the resulting read."""
    bands, _ = weights._reach(duration)
    if keep_sealed:
        sealed = weights.header["sealed_objects"]
        if sealed and np.any(table[:, sealed] > 0):
            raise rd.WeightsRefusal("weights_target_outside_declared_range", "the target opens a sealed object")
    outside = _outside_declared_range(weights, table, bands)
    meta = pack.meta
    if getattr(pack, "certified", None) is False and meta.get("uncertified") is None:
        meta = dict(meta, uncertified="uncertified pack")
    certificate_limit = getattr(pack, "certificate_limit", None)
    if outside and meta.get("uncertified") is None:
        if not allow_uncertified:
            raise rd.WeightsRefusal("weights_target_outside_declared_range")
        meta = dict(meta, uncertified="outside declared permeability range")
    limit, source = rd.certified_floor_max(meta, floor_max, certificate_limit)
    uncertified = meta.get("uncertified")
    line_limit = certificate_limit if uncertified is None else None
    return outside, uncertified, limit, source, line_limit


def _outside_range_advisory(plan):
    return replace(plan, flags=(*plan.flags, "weights_target_outside_declared_range"))


def _trial_steps(duration_s, step_s, last_edge):
    if not (np.isfinite(duration_s) and duration_s > 0):
        raise ValueError(f"a read lasts a positive time; got {duration_s!r}")
    n_steps = int(np.ceil(float(duration_s) / step_s - 1e-9))
    if n_steps > last_edge:
        raise CodecRefusal("weights_horizon_beyond_column",
                           f"the read lasts {n_steps} steps and the column covers {int(last_edge)}")
    return n_steps


def _check_trial_horizon(meta, duration_s):
    from .column import check_header
    from .pack import _shaped_header, require_column_declaration

    block = require_column_declaration(meta)
    if "header" not in block:
        raise CodecRefusal("weights_column_inconsistent", "the C5 channel block lacks header")
    header = check_header(_shaped_header(block["header"]))
    _trial_steps(duration_s, header["step_s"], header["band_edges"][-1])


def _refuse_similarity_view(meta, tissue=None):
    provenance = meta.get("provenance") or {}
    if "diffusivity_scaled" in provenance or "length_scaled" in provenance:
        raise rd.WeightsRefusal("weights_similarity_view_not_read", "the pack already has a time or length scale view")
    if getattr(tissue, "kappa", None) is not None or getattr(tissue, "D", None) is not None:
        raise rd.WeightsRefusal("weights_similarity_view_not_read", "the tissue also specifies kappa or D")


def _weighted_tissue(meta, tissue, *, columnar=False):
    from ...spec.tissue import Tissue
    from ..features import COLUMNAR_ROUTE, PACK_ROUTE, refuse_unsupported_features
    from .pack import require_column_declaration

    refuse_unsupported_features(meta, "weighted read", route=COLUMNAR_ROUTE if columnar else PACK_ROUTE)
    if not columnar:
        require_column_declaration(meta)
    if not isinstance(tissue, Tissue) or tissue.kappa_target is None:
        raise ValueError("a weighted read states its permeability: tissue=Tissue(kappa_target=...), or the dictionary's "
                         "walls.<name>.permeability")
    _refuse_similarity_view(meta, tissue)
    if (meta.get("replay_envelope") or {}).get("magnetization_transfer") is True:
        target = np.asarray(tissue.kappa_target)
        if target.ndim == 2 and np.any(target != target[:1]):
            raise rd.WeightsRefusal("weights_mt_time_varying_not_read")
    return tissue.replace(kappa_target=None)


def _check_weighted_certificate(pack, floor_max):
    certificate_limit = getattr(pack, "certificate_limit", None)
    if certificate_limit is not None and certificate_limit.value is None:
        rd.certified_floor_max(pack.meta, floor_max, certificate_limit)


def _weighted_inputs(pack, waveform, tissue, scanner, orientation, tol, K, modes, floor_max):
    """Check for a missing columnar limit before preparing ``(waveform, plain tissue, column, target table, duration)``.

    The layout records an absent or invalid limit as ``CertificateLimit(None, where)``. Resolve that case against the
    original metadata, since the range gate can change the read's certification status after planning."""
    from ..replay import _duration

    _check_weighted_certificate(pack, floor_max)
    if getattr(pack, "_columnar_view", False):
        raise CodecRefusal("weights_column_absent", "this view does not hold weights; call "
                           "pack.replay_weighted(..., voxels=..., tissue=Tissue(kappa_target=...)) on its columnar pack")
    plain = _weighted_tissue(pack.meta, tissue)
    waveform = waveform.waveform if hasattr(waveform, "waveform") else waveform
    duration = _duration(waveform)
    _check_trial_horizon(pack.meta, duration)
    pack._plan_for_read(waveform, tissue=plain, scanner=scanner, orientation=orientation, tol=tol, K=K, modes=modes)
    weights = pack.weights
    if weights.n_walkers != pack.n_walkers:
        raise CodecRefusal("weights_column_inconsistent", f"the column holds {weights.n_walkers} walkers and the replay "
                           f"pack {pack.n_walkers}: not this pack's")
    table = _weighted_target(weights, tissue, pack.diffusivity)
    return waveform, plain, weights, table, duration


def _weighted_target(weights, tissue, diffusivity):
    if diffusivity is None:
        raise ValueError("the pack records no diffusivity, which converts the permeability to the column's units")
    kappa = weights.to_column_units(tissue.kappa_target, diffusivity)
    sealed = weights.header["sealed_objects"]
    if kappa.ndim == 0 and sealed:                     # one number is the permeability of the walls that leak
        if kappa > 0 and len(sealed) == weights.n_objects:
            raise rd.WeightsRefusal("weights_every_wall_sealed", f"all {weights.n_objects} objects of this pack are sealed, and a "
                                    f"read does not make a closed wall leak: {float(tissue.kappa_target)!r} m/s sets nothing")
        kappa = np.full(weights.n_objects, float(kappa))
        kappa[sealed] = 0.0
    return target_table(kappa, weights.n_bands, weights.n_objects)


def _leaking(table, weights):
    """How many of the pack's objects the target ``table`` (one column for all, or one each) gives a permeability above zero."""
    return int(np.count_nonzero(np.broadcast_to(table, (weights.n_bands, weights.n_objects)).any(axis=0)))


@dataclass(frozen=True)
class WeightedReplay:
    """A weighted replay: ``signal`` ``(n_meas,)`` (the magnitude, or complex with ``complex_signal``), ``plans`` one
    ``(real part, imaginary part)`` pair of :class:`~dmipy_replay.replay.weights.reader.WeightsReadPlan` per measurement
    (each states its value, standard error, bounds and flags), ``read_plan`` the client's
    :class:`~dmipy_replay.replay.planning.ReadPlan` of the paths' bands and modes, ``weights`` the read's
    :class:`WeightsRead`. ``leaking_objects`` and ``closed_objects`` count the pack's objects by the permeability this read gave
    their walls: above zero, and none (the sealed ones, which one number for the pack leaves closed)."""
    signal: np.ndarray
    plans: tuple
    read_plan: object
    weights: WeightsRead
    leaking_objects: int
    closed_objects: int

    @property
    def uncertified(self):
        return self.plans[0][0].uncertified if self.plans else self.read_plan.uncertified


def replay_weighted(pack, waveform, *, tissue, v_budget, weights_tol, scanner=None, orientation=None,
                    complex_signal=False, strata=None, tol, K=None, modes=None, floor_max=None,
                    allow_uncertified=False):
    """The signal of ``waveform`` on the permeable reference ``pack`` read at ``tissue.kappa_target``: the client's own
    :meth:`~dmipy_replay.replay.replay.ReplayPack.walker_signals` of the stored paths (so every tier the pack carries, with
    the tissue's other values, is read as a plain replay reads it), ``F_i = ew_i E_i n / sum(w)`` per walker so that
    ``mean(F)`` is the plain replay, combined by the in-sample control variate
    (:func:`~dmipy_replay.replay.weights.reader.control_variate`) with the column's weights. The permeability is converted
    with the pack's recorded ``D``.

    The weights are the replay pack's own column (:attr:`~dmipy_replay.replay.replay.ReplayPack.weights`, pulled as the
    read needs it); a replay pack without one is refused by name (``weights_column_absent``). ``v_budget`` the budget on the variance factor ``V``
    (required; above :data:`~dmipy_replay.replay.weights.reader.BUDGET_MAX` the read is refused); ``weights_tol`` the share
    of the statistical error the truncation and quantisation bounds may take before they are flagged; ``strata`` per-walker
    labels the standard error is stratified by (the start pool), or None for one stratum; ``tol``, ``K``, ``modes`` as in
    :meth:`~dmipy_replay.replay.replay.ReplayPack.replay`. Refused by name, raising
    :class:`~dmipy_replay.replay.weights.reader.WeightsRefusal`, where a plan cannot be served; and refused: a tissue
    that also states ``kappa`` or ``D`` or a pack already scaled in time or space
    (``weights_similarity_view_not_read``), a compartment restriction
    (not given here: a pool's weighted fraction is a ratio of two weighted reads).

    ``floor_max`` the limit on each plan's floor (the read's own standard error): a view of a certified columnar object
    is held to the per-voxel limit its certificate promises (``certificate.json`` ``figures.sd_limit``, read when the
    layout was opened: :attr:`~dmipy_replay.replay.replay.ReplayPack.certificate_limit`), which ``floor_max`` may tighten
    and never loosen (a larger one is refused by name); a certified ``.rpk`` pack, whose header states no per-voxel
    limit, and an uncertified pack to ``floor_max`` alone, none where it is None
    (:func:`~dmipy_replay.replay.weights.reader.certified_floor_max`). For a certified pack, a target outside the
    column's declared permeability range requires ``allow_uncertified=True`` on the read. The extension uses the
    uncertified variance budget and the caller's floor limit.

    A certified columnar object with no valid ``sd_limit`` raises ``weights_certificate_limit_absent`` before input
    planning and the range gate, even with ``allow_uncertified=True``. The opt-in applies after that check and keeps
    in-range reads certified. After the range gate and limit resolution, statistical refusals give precedence to
    (a) the variance line (the budget for uncertified reads and .rpk reads), (b) the tail sample size and k-hat, then
    (c) the measured floor. See :func:`~dmipy_replay.replay.weights.reader.read_plan` for the budget cap and all-zero
    weights."""
    waveform, plain, weights, table, duration = _weighted_inputs(pack, waveform, tissue, scanner, orientation, tol, K,
                                                                 modes, floor_max)
    outside, uncertified, limit, limit_src, line_limit = _weighted_limits(
        pack, weights, table, duration, floor_max, allow_uncertified)
    wr = weights.read(table, duration)
    w, ew, E = pack._walker_signals_for_read(waveform, tissue=plain, scanner=scanner, orientation=orientation,
                                            tol=tol, K=K, modes=modes)
    F = (ew[:, None] * E) * (len(w) / float(np.sum(w)))                     # mean(F) = the plain replay
    plans, vals = [], []
    tail = rd.WeightsTail(wr.log_w)                     # every measurement reads these weights: fitted once
    for m in range(F.shape[1]):
        pair = tuple(rd.read_plan(f"measurement {m} {part}", "replay signal", np.asarray(x, np.float64), wr.log_w, wr.bound,
                                  wr.v_raw, v_budget=v_budget, tol=weights_tol, n_modes=wr.n_modes,
                                  quant_exponent=wr.qexp, strata=strata, uncertified=uncertified,
                                  floor_max=limit, floor_max_source=limit_src, certificate_limit=line_limit,
                                  tail=tail)
                     for part, x in (("real", F[:, m].real), ("imag", F[:, m].imag)))
        if outside:
            pair = tuple(_outside_range_advisory(p) for p in pair)
        for p in pair:
            p.check()
        plans.append(pair)
        vals.append(pair[0].value + 1j * pair[1].value)
    S = np.asarray(vals)
    leaking = _leaking(table, weights)
    return WeightedReplay(S if complex_signal else np.abs(S), tuple(plans),
                          replace(E.plan, uncertified=uncertified), wr, leaking, weights.n_objects - leaking)


@dataclass(frozen=True)
class WeightedVoxels:
    """A weighted read per voxel of one walk.

    ``signal`` ``(n_voxels, n_meas)``: the magnitude, or complex with ``complex_signal``. ``plans[v][m]`` is voxel ``v``'s
    ``(real part, imaginary part)`` pair of :class:`~dmipy_replay.replay.weights.reader.WeightsReadPlan` at measurement
    ``m``; each plan's ``floor`` is the read's own standard error, as for :func:`replay_weighted`. ``n_walkers``
    ``(n_voxels,)`` the walkers each voxel holds; ``ess_floor`` ``(n_voxels,)`` each voxel's ``sqrt(sum_v W^2) / sum_v W``
    (``1/sqrt(ESS)`` of its own weights); ``weight_sum`` ``(n_voxels,)`` each voxel's ``S_v = sum_v W x mean_v(w)`` and
    ``cell_norm`` the cell's ``T = sum W x mean(w)`` (``w`` the spin weights), by which the voxels' reads combine into the
    cell's (:func:`combine_voxels`); ``read_plan`` and ``weights`` as :class:`WeightedReplay`'s (``weights.v_raw_groups``
    the voxels' variance factors). ``voxels`` names the ``(i, j, k)`` of each entry of the voxel axis, in its order, where the
    pack states a grid of them; the rows of ``weights`` are the walkers in the pack's own order."""
    signal: np.ndarray
    plans: tuple
    n_walkers: np.ndarray
    ess_floor: np.ndarray
    weight_sum: np.ndarray
    cell_norm: float
    read_plan: object
    weights: WeightsRead
    voxels: tuple | None = None

    def in_order_of(self, voxels) -> WeightedVoxels:
        """The same read with its voxel axis in the order of ``voxels``, a permutation of :attr:`voxels`."""
        place = {ijk: v for v, ijk in enumerate(self.voxels or ())}
        order = [place[ijk] for ijk in voxels]
        if sorted(order) != list(range(len(place))):
            raise ValueError(f"voxels {list(voxels)} are not the {len(place)} of this read")
        groups = self.weights.v_raw_groups
        return replace(self, signal=self.signal[order], plans=tuple(self.plans[v] for v in order), n_walkers=self.n_walkers[order],
                       ess_floor=self.ess_floor[order], weight_sum=self.weight_sum[order], voxels=tuple(voxels),
                       weights=self.weights if groups is None else replace(self.weights, v_raw_groups=groups[order]))


def voxel_counts_refusal(voxel, n_voxels, strata=None, *, voxel_names=None):
    """The refusal of a partition before anything is read, or None. Every kind present is checked and EVERY walker or
    voxel concerned is named: a walker in no voxel (``-1``: ``weights_walker_off_grid``, the count and the first eight);
    a voxel with no walker (``weights_voxel_without_walkers``); a voxel with one walker, or with ``strata`` a start
    pool holding one walker of a voxel (``weights_voxel_too_few_walkers``: its standard error has no estimate). The
    refusal's name is the first of the kinds present in sorted order; the message lists each kind with its own."""
    vox = np.asarray(voxel, np.int64)
    found = {}
    off = np.flatnonzero(vox < 0)
    if off.size:
        found["weights_walker_off_grid"] = f"{off.size} walkers, the first {off[:8].tolist()}"
    on = vox >= 0
    n = np.bincount(vox[on], minlength=int(n_voxels))
    def labels_of(indices):
        return list(indices) if voxel_names is None else [voxel_names[v] for v in indices]

    if np.any(n == 0):
        found["weights_voxel_without_walkers"] = f"voxels {labels_of(np.flatnonzero(n == 0).tolist())}"
    few = set(np.flatnonzero(n == 1).tolist())
    if strata is not None:
        st = np.asarray(strata)
        for v in range(int(n_voxels)):
            _, c = np.unique(st[vox == v], return_counts=True)
            if np.any(c == 1):
                few.add(v)
    if few:
        found["weights_voxel_too_few_walkers"] = f"voxels {labels_of(sorted(few))}"
    if not found:
        return None
    names = sorted(found)
    return rd.WeightsRefusal(names[0], "; ".join([found[names[0]]] + [f"{k}: {found[k]}" for k in names[1:]]))


def voxel_tails(log_w, voxel, n_voxels):
    """The :class:`~dmipy_replay.replay.weights.reader.WeightsTail` of each voxel's weights (``log_w[voxel == v]``), for
    :func:`voxel_plans`' ``tails=``: built once per read, so that each voxel's tail is fitted once however many
    observables are read on it."""
    vox = np.asarray(voxel, np.int64)
    log_w = np.asarray(log_w, np.float64)
    return tuple(rd.WeightsTail(log_w[vox == v]) for v in range(int(n_voxels)))


def voxel_plans(F, w, log_w, bound, qexp, v_raw, voxel, n_voxels, *, v_budget, tol, n_modes, strata=None,
                label="voxel", uncertified=None, floor_max=None, floor_max_source=None, certificate_limit=None,
                tails=None):
    """The :class:`~dmipy_replay.replay.weights.reader.WeightsReadPlan` of each voxel for ONE observable.

    Voxel ``v`` is the weighted read of its own walkers alone (``voxel == v``), self-normalised over them, with the cell
    read's formulas (:func:`~dmipy_replay.replay.weights.reader.read_plan`) on the voxel's arrays: ``F_i = x_i n_v /
    sum_v w`` (``F`` here is ``x_i = ew_i E_i``; ``w`` the spin weights, normalised by the voxel's own count and sum),
    ``log_w``, ``bound``, ``qexp`` the voxel's walkers' entries, ``v_raw[v]`` the voxel's variance factor (the mean of its
    walkers' predicted second moments), ``strata`` the voxel's start-pool labels at the voxel's counts. A walker's
    weight is a function of its own path and reference, so a subset of walkers chosen by where they started is read by
    the same identity ``E[W F | start] = E_target[F | start]``. The partition is checked first
    (:func:`voxel_counts_refusal`, raised). Each voxel's tail is diagnosed on its own weights, by
    :func:`~dmipy_replay.replay.weights.reader.read_plan`: its ``counts['ess']`` and ``counts['khat']``
    (:func:`~dmipy_replay.replay.weights.reader.pareto_khat` of the voxel's ``W``), the flag ``weights_tail_heavy`` above
    ``KHAT_FLAG`` and the statistical term refused ``weights_tail_too_heavy`` at or above
    :func:`~dmipy_replay.replay.weights.reader.khat_threshold` of the voxel's walker count (``weights_tail_sample_too_small``
    below ``KHAT_MIN_SAMPLE`` walkers), that voxel alone; and its floor is held to ``floor_max`` (None: no limit),
    each voxel's own (``weights_floor_exceeds_maximum``), that voxel alone. A read composed on a columnar layout takes
    ``floor_max`` and ``floor_max_source`` from the layout's
    :meth:`~dmipy_replay.replay.columnar.ColumnarPack.floor_max_for` (a certified layout: its certificate's
    ``figures.sd_limit``).

    ``certificate_limit`` a certified columnar object's
    :class:`~dmipy_replay.replay.weights.reader.CertificateLimit` (the layout's
    :attr:`~dmipy_replay.replay.columnar.ColumnarPack.certificate_limit`; None for any other object, the default):
    each voxel is then served iff (a) its ``v_raw[v]`` is at most its certificate's line ``n_v x sd_limit^2`` at the
    voxel's own walker count (:func:`~dmipy_replay.replay.weights.reader.certificate_v_line`;
    ``weights_variance_exceeds_budget`` above it), (b) its ``k-hat`` is below the threshold and (c) its floor is at most
    ``floor_max``; ``v_budget`` does not gate it. None: each voxel's ``V_SAFETY x v_raw[v]`` is held to ``v_budget``.

    The estimand of voxel ``v`` is the signal of the walkers STARTED in it (the start's own law restricted to the tile),
    conditional on their starting voxel. Given ``n_v`` independent starts drawn from its area law, a bounded
    observable with ``|F| <= L``, and likelihood weights with ``E[W]=1`` and finite ``rho_v=E[W**2]``, the
    self-normalised ratio has absolute bias bounded by
    ``L * (sqrt(rho_v * (rho_v - 1)) + rho_v - 1) / n_v``. The bound assumes the ratio is defined,
    and the plan's reported error terms do not include it.

    ``tails``: :func:`voxel_tails` of the same ``log_w`` and partition, shared by every observable read on these
    weights, so that each voxel's tail is fitted once per read rather than once per observable; None (the default)
    fits each voxel's tail in this call. The plans are the same either way, bit for bit."""
    bad = voxel_counts_refusal(voxel, n_voxels, strata)
    if bad is not None:
        raise bad
    vox = np.asarray(voxel, np.int64)
    F = np.asarray(F, np.float64)
    if tails is not None and len(tails) != int(n_voxels):
        raise ValueError(f"tails: one per voxel ({int(n_voxels)}); got {len(tails)}")
    out = []
    for v in range(int(n_voxels)):
        m = vox == v
        nv = int(np.sum(m))
        Fv = F[m] * (nv / float(np.sum(w[m])))                                # the voxel's own normaliser
        out.append(rd.read_plan(f"{label} {v}", "replay signal", Fv, log_w[m], bound[m], v_raw[v], v_budget=v_budget,
                                tol=tol, n_modes=n_modes, quant_exponent=None if qexp is None else qexp[m],
                                strata=None if strata is None else np.asarray(strata)[m], uncertified=uncertified,
                                floor_max=floor_max, floor_max_source=floor_max_source,
                                certificate_limit=certificate_limit, tail=None if tails is None else tails[v]))
    return out


def combine_voxels(values, weight_sums, cell_norm):
    """The cell's read from its voxels' reads: ``sum_v S_v R_v / T`` (:attr:`WeightedVoxels.weight_sum`,
    :attr:`WeightedVoxels.cell_norm`). The cell's read is ``(n / sum w) sum_i W_i x_i / sum_i W_i`` and voxel ``v``'s
    ``R_v = (n_v / sum_v w) sum_v W x / sum_v W``, so ``sum_v W x = S_v R_v`` with ``S_v = sum_v W x mean_v(w)`` and the
    cell's read is ``sum_v S_v R_v / T``, ``T = sum W x mean(w)``, for ANY spin weights. ``sum_v S_v = T`` only where every
    voxel's mean spin weight is the cell's (equal spin weights, as a pack's walkers' are): only there is the cell the
    ``S_v / sum S``-weighted mean of its voxels. The count- or area-weighted mean of the voxels is a separate-ratio
    estimator of the same value: it agrees with the cell's to the order of the read's standard error, not exactly.

    The identity is linear: it holds on the COMPLEX reads (``complex_signal=True``), and the cell's magnitude is the
    magnitude of the recombined complex value. Recombining the voxels' magnitudes is not the cell's magnitude wherever
    the voxels' phases differ (``|sum_v S_v R_v| < sum_v S_v |R_v|``)."""
    S = np.asarray(weight_sums, np.float64)
    return np.tensordot(S, np.asarray(values), axes=(0, 0)) / float(cell_norm)


def replay_weighted_voxels(pack, waveform, voxel, *, n_voxels, tissue, v_budget, weights_tol, scanner=None,
                           orientation=None, complex_signal=False, strata=None, tol, K=None, modes=None,
                           floor_max=None, allow_uncertified=False):
    """The signal of ``waveform`` read at ``tissue.kappa_target`` in each voxel of the walk: the walkers STARTED in the
    voxel, self-normalised over them (the estimand and the per-voxel bias assumptions are :func:`voxel_plans`'s).

    ``voxel`` ``(n_walkers,)``: the voxel each walker STARTED in (``-1``: in none; :func:`~dmipy_replay.phantom.partition.start_voxels`
    bins the pack's starts wrapped into a periodic cell), ``n_voxels`` the partition's voxel count (required: stated,
    never inferred from the labels, so a trailing empty voxel is refused like any other). A whole-cell certificate
    permits one voxel holding every walker (``voxel_finer_than_certified`` otherwise). The partition is refused by
    name before the column is read (:func:`voxel_counts_refusal`). The column is read ONCE and the
    paths replayed ONCE (:func:`replay_weighted`'s inputs and refusals); each voxel is then the weighted read of its own
    walkers alone (:func:`voxel_plans`). A read in which ANY voxel's plan is refused at any measurement or part raises
    by the first of the refusals' names in sorted order, naming EVERY refused voxel (``voxels [...]``) and carrying the
    :class:`~dmipy_replay.replay.weights.reader.TailDiagnostic` of every plan refused for its tail (``tails``; the first
    eight refused plans are stated in the message, each with its tail); no partial map is returned. One voxel holding every walker is :func:`replay_weighted` bit for bit: every plan equal, field by field.

    ``floor_max`` the limit on each plan's floor (the read's own standard error): a view of a certified columnar object
    is held to the per-voxel limit its certificate promises (``certificate.json`` ``figures.sd_limit``, read when the
    layout was opened: :attr:`~dmipy_replay.replay.replay.ReplayPack.certificate_limit`), which ``floor_max`` may tighten
    and never loosen (a larger one is refused by name); a certified ``.rpk`` pack, whose header states no per-voxel
    limit, and an uncertified pack to ``floor_max`` alone, none where it is None
    (:func:`~dmipy_replay.replay.weights.reader.certified_floor_max`). Each voxel's floor is held to it.
    The certificate check, range opt-in and refusal order follow :func:`replay_weighted`."""
    waveform, plain, weights, table, duration = _weighted_inputs(pack, waveform, tissue, scanner, orientation, tol, K,
                                                                 modes, floor_max)
    outside, uncertified, limit, limit_src, line_limit = _weighted_limits(
        pack, weights, table, duration, floor_max, allow_uncertified)
    vox = np.asarray(voxel, np.int64)
    if vox.shape != (pack.n_walkers,) or np.any(vox < -1):
        raise ValueError(f"voxel: one int >= -1 per walker ({pack.n_walkers},); got {vox.shape}")
    G = int(n_voxels)
    if vox.max() >= G:
        raise ValueError(f"voxel labels in [0, {G}) or -1; got max {int(vox.max())}")
    from ...phantom.partition import whole_cell_grid
    if whole_cell_grid(pack.meta) is not None and (G > 1 or np.any(vox == -1)):
        raise ValueError("voxel_finer_than_certified: the certificate covers one voxel containing the whole cell")
    bad = voxel_counts_refusal(vox, G, strata)               # every walker and voxel concerned, of every kind
    if bad is not None:
        raise bad
    wr = weights.read(table, duration, groups=vox, n_groups=G)
    w, ew, E = pack._walker_signals_for_read(waveform, tissue=plain, scanner=scanner, orientation=orientation,
                                            tol=tol, K=K, modes=modes)
    return _weighted_voxel_result(w, ew, E, wr, vox, G, v_budget=v_budget, weights_tol=weights_tol, strata=strata,
                                  complex_signal=complex_signal, outside=outside, uncertified=uncertified,
                                  limit=limit, limit_src=limit_src, line_limit=line_limit)


def _weighted_voxel_result(w, ew, E, wr, vox, G, *, v_budget, weights_tol, strata, complex_signal, outside,
                           uncertified, limit, limit_src, line_limit, voxel_names=None):
    w = np.asarray(w, np.float64)
    ewE = ew[:, None] * E
    per: list[list[tuple[rd.WeightsReadPlan, ...]]] = [[] for _ in range(G)]
    tails = voxel_tails(wr.log_w, vox, G)                  # each voxel's weights: fitted once for every measurement
    for m in range(ewE.shape[1]):
        parts = [voxel_plans(x, w, wr.log_w, wr.bound, wr.qexp, wr.v_raw_groups, vox, G, v_budget=v_budget,
                             tol=weights_tol, n_modes=wr.n_modes, strata=strata, label=f"measurement {m} {part}: voxel",
                             uncertified=uncertified, floor_max=limit, floor_max_source=limit_src,
                             certificate_limit=line_limit, tails=tails)
                 for part, x in (("real", ewE[:, m].real), ("imag", ewE[:, m].imag))]
        for v in range(G):
            pair = (parts[0][v], parts[1][v])
            per[v].append(tuple(_outside_range_advisory(p) for p in pair) if outside else pair)
    refused = [(v, p) for v in range(G) for pair in per[v] for p in pair if not p.served]
    if refused:
        names = sorted({r for _, p in refused for r in p.refusals})
        tails = tuple(p.tail for _, p in refused if p.tail is not None)
        indices = sorted({v for v, _ in refused})
        named = indices if voxel_names is None else [voxel_names[v] for v in indices]
        raise rd.WeightsRefusal(names[0], f"voxels {named} -- " + "; ".join(
            f"{p.observable}: {', '.join(p.refusals)}" + ("" if p.tail is None else f" [{p.tail}]")
            for _, p in refused[:8]) + (f"; {len(tails)} refused for the tail in all" if tails else ""), tails=tails)
    S = np.array([[pair[0].value + 1j * pair[1].value for pair in per[v]] for v in range(G)])
    W = np.exp(wr.log_w)
    n_v = np.bincount(vox, minlength=G)
    ess = np.array([float(np.sqrt(np.sum(W[vox == v] ** 2)) / np.sum(W[vox == v])) for v in range(G)])
    wsum = np.array([float(np.sum(W[vox == v]) * np.mean(w[vox == v])) for v in range(G)])
    T = float(np.sum(W) * np.mean(w))
    return WeightedVoxels(S if complex_signal else np.abs(S), tuple(tuple(p) for p in per), n_v, ess, wsum, T,
                          replace(E.plan, uncertified=uncertified), wr,
                          None if voxel_names is None else tuple(voxel_names))
