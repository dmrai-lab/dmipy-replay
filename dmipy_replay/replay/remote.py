"""A single ``.rpk`` pack on the Hub, read by plan: ``hf://owner/name/path.rpk`` opened by reference, never downloaded whole.

A ``.rpk`` is a safetensors file: a header that gives every tensor's dtype, shape and byte range, then the tensors. The
position bands of a pack stored in a band container lie in one tensor per axis and band range
(``pos_x_b<i>[u<bits>]``, :func:`~dmipy_replay.replay.compression.range_name`), the field modes in one tensor per mode range
(``susc_path_dct_b<i>``); each is a contiguous byte range, a walker's row of it contiguous within. :class:`RemotePack`
reads the header (two HTTP Range requests), plans an acquisition from it
(:meth:`RemotePack.plan`: the rule of :mod:`~dmipy_replay.replay.planning`, the same plan the pack gives once downloaded), fetches
the byte ranges of the tensors that plan names and of nothing else (adjacent ranges in one request), and replays on them::

    pack = ReplayPack.open("hf://owner/repo/path.rpk")
    plan = pack.plan(seq)                        # header, any permeability rung tables and any field-mode pilot
    S = pack.replay(seq)                         # fetches the plan's tensors; S.plan is the plan, pack.bytes_fetched the cost
    whole = pack.load()                          # the whole file, when it is asked for

What a replay needs besides the bands is fetched whole: the endpoints and the band scales, the spin weights, the occupancy, the
contact tensors when the tissue has a relaxivity, the field modes when the tissue and the scanner give a field term. A tensor
fetched stays held, so a later acquisition fetches only the ranges it adds.
"""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np

from . import hub
from . import codec as _codec
from . import terms as _terms
from .container import DTYPES, loads_header, parse_header, tensor_of
from .hub import _coalesce, parse_address
from .planning import planned
from .replay import ReplayPack, _stored_channel
from .asked import counted
from ..spec.tissue import takes_tissue_dictionary

from .weights.pack import check_column_declaration, has_seeded_column, is_column_tensor


#: requests to the Hub at the same time
_CONNECTIONS = 8

_POS_RANGE = re.compile(r"pos_[xyz]_b(\d+)(?:u\d+)?$")
_MODE_RANGE = re.compile(r"susc_path_dct_b(\d+)(?:u\d+)?$")


class _Stub:
    """The shape and dtype of a tensor that has not been fetched: what a pack's shape readers ask of its arrays."""
    def __init__(self, shape, dtype):
        self.shape = tuple(int(x) for x in shape)
        self.dtype = np.dtype(dtype)
        self.ndim = len(self.shape)

    @property
    def nbytes(self):
        return int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize

    def __len__(self):
        return self.shape[0]


class _Skeleton(ReplayPack):
    """The pack of a remote file's header: shapes and metadata, no tensor. It plans; the field modes' pilot variance is
    the remote pack's to fetch."""
    remote = None

    def _mode_variance(self, seg, pm):
        from .planning import stored_mode_variance
        stored = stored_mode_variance(self.meta)
        return stored if stored is not None else self.remote._pilot_mode_variance(pm)


class RemotePack:
    """A ``.rpk`` file on the Hub, open by reference. ``uri`` is ``hf://owner/name[@revision]/path.rpk``, read at the
    revision it states or ``revision=`` gives (a branch, tag or commit; ``main`` by default; two that differ are
    refused), resolved to its commit sha once when the pack opens, so every range read comes from that one commit:
    :attr:`pinned` states it (repository, path, full sha; ``pinned.uri`` reopens exactly it). ``url=`` replaces the Hub's URL (how a test drives it past a plain HTTP server, as
    :func:`~dmipy_replay.replay.hub.fetch_windows` is). ``meta`` is the pack's header; :attr:`bytes_fetched` the bytes
    read so far, the header's included. The packs it builds are :class:`~dmipy_replay.replay.replay.ReplayPack`."""

    def __init__(self, uri, *, url=None, revision=None, allow_uncertified=False):
        self.uri = uri
        self._allow_uncertified = allow_uncertified
        repo, stated, path = parse_address(uri)
        self.pinned = None
        if not path.endswith(".rpk"):
            raise ValueError(f"{uri}: a pack on the Hub is a .rpk file; a columnar layout is opened by its prefix "
                             "(ReplayPack.open reads either)")
        hub_source = url is None
        if hub_source:
            self.pinned = hub.pin(uri, revision)
            revision = self.pinned.sha
            url = hub._resolve_url(repo, path, revision)
        else:
            revision = hub._reconcile(uri, stated, revision)
        self.url, self.revision = url, revision
        n = int.from_bytes(self._range(0, 7), "little")
        _, header = parse_header(self._range(0, 8 + n - 1))
        self._base = 8 + n
        self.bytes_fetched = 8 + n + 8
        self.meta = loads_header((header.pop("__metadata__", None) or {}).get("rpk") or "{}")
        from .features import refuse_unsupported_features
        from .header_columns import references, resolve
        from .replay import _admit_fidelity, _refuse_predating

        columns = references(self.meta, header)
        self._table = header
        self._held = {}
        self._coded = {}
        self._fetch(name for name in columns if self._table[name]["data_offsets"][0] < self._table[name]["data_offsets"][1])
        for name, (parent, key) in columns.items():
            descriptor = self._table[name]
            payload = self._held.pop(name) if name in self._held else tensor_of(b"", dict(descriptor, data_offsets=[0, 0]), name)
            parent[key] = resolve(payload, parent[key])
        self._header_columns = frozenset(columns)
        refuse_unsupported_features(self.meta, uri)
        from .weighted_field import check_escape_requirement
        check_escape_requirement(self.meta, header, unsupported_route=uri)
        _refuse_predating(self.meta, uri, tensors=list(header))
        self.meta = _admit_fidelity(self.meta, uri, allow_uncertified=allow_uncertified)
        check_column_declaration(self.meta, header)
        self._reference = None
        self._rung_tables = {}
        self._rung_bytes = 0
        self._views = {}
        self._variance = {}
        _codec.refuse_unknown(self.meta)
        self._coded = self._coded_ranges(header)
        stubs = {k: _Stub(header[k]["shape"], _NP[header[k]["dtype"]]) for k in self._names() if k not in self._coded}
        for fixed, c in self._coded.items():           # a coded range is planned by the bytes it is stored in
            dt = _codec.lane_dtype(c["bits"])
            stubs[fixed] = _Stub((-(-self._stored_bytes(c) // dt.itemsize),), dt)
        self._skeleton = _Skeleton(stubs, self.meta, source=uri)
        _terms.say(self.meta, uri)
        self._skeleton.remote = self
        self._skeleton._reference_loader = self._reference_loader
        self._skeleton.susceptibility_field                          # refuses a header whose declared field and channels disagree
        if has_seeded_column(self.meta):
            from .weights.seeded import manifest_row
            self._seeded_manifest = manifest_row(hub.manifest(repo, revision=revision), path) if hub_source else None
            _ = self.weights

    # ---- the ranges stored under a codec
    def _coded_ranges(self, header):
        """``{fixed-width name: description}`` of the band ranges the file stores under a codec: the chunk stream and chunk
        table tensors, the depth, the chunk size and the shape of the integers the range decodes to."""
        out = {}
        for name in header:
            m = _codec._STREAM.match(name)
            if not m:
                continue
            r, n_ch, width = _codec._range_entry(self.meta, m["base"], int(m["i"]))
            if r.get("codec") not in _codec.CODECS or int(r["bits"]) != int(m["bits"]):
                raise ValueError(f"tensor {name!r} is not the coded range the metadata declares ({r})")
            if f"{name}_chunks" not in header:
                raise ValueError(f"tensor {name!r} has no chunk table {name + '_chunks'!r}")
            from .compression import range_name
            fixed = m["prefix"] + range_name(m["base"], int(m["i"]), int(m["bits"]))
            out[fixed] = dict(stream=name, chunks=f"{name}_chunks", bits=int(m["bits"]), codec=r["codec"], chunk_walkers=int(r["chunk_walkers"]),
                              tail=(n_ch, width) if m["base"] == "susc_path_dct" else (width,))
        return out

    def _stored_bytes(self, c):
        a, b = self._table[c["stream"]]["data_offsets"]
        return int(b - a)

    def _names(self):
        """The tensors of the file as a reader names them: the file's, with each coded range's stream and chunk table
        replaced by the fixed-width name of the range."""
        return [n for n in self._table if n not in self._header_columns
                and not _codec.is_stored_range(n) and not is_column_tensor(n)] + list(self._coded)

    def _coded_range(self, fixed, n_rows=None):
        """The :class:`~dmipy_replay.replay.codec.CodecRange` of coded range ``fixed`` over its first ``n_rows`` walkers (all by
        default): the chunk table, and the stream's bytes up to the end of the last chunk those walkers need, by byte range."""
        c = self._coded[fixed]
        n_w = self.n_walkers
        n = n_w if n_rows is None else min(int(n_rows), n_w)
        self._fetch([c["chunks"]])
        chunks = self._held[c["chunks"]]
        end = int(chunks[-(-n // c["chunk_walkers"])])
        s, e = self._bytes_of(c["stream"])
        blob = self._range(s, s + end - 1) if end else b""
        self.bytes_fetched += end
        return _codec.CodecRange(np.frombuffer(blob, np.uint8), chunks, bits=c["bits"], chunk_walkers=c["chunk_walkers"],
                                 n_walkers=n_w, tail=c["tail"], n_held=n, codec=c["codec"])

    # ---- what the file holds
    overrides: list = []        # what the last read given a tissue DICTIONARY overrode, as ``ReplayPack.overrides``

    @property
    def substrate(self):
        """The substrate spec of the header (no channel is read for it): what a tissue dictionary is translated against."""
        return self._skeleton.substrate

    @property
    def diffusivity(self):
        """The walk's diffusivity (m^2/s) from the header, when recorded."""
        return self._skeleton.diffusivity

    @property
    def id(self):
        return self.meta.get("id")

    @property
    def license(self):
        """The terms the walk may be used under, or that its file does not state them."""
        return _terms.walk_license(self.meta)

    @property
    def source_license(self):
        """The licence of the shape that was walked, or None."""
        return _terms.source_license(self.meta)

    def __repr__(self):
        return _terms.in_words("RemotePack", self.meta, self.n_walkers)

    @property
    def K(self):
        return self._skeleton.K

    @property
    def n_walkers(self):
        return self._skeleton.n_walkers

    @property
    def nbytes(self):
        """The size of the file's tensors (bytes): what a whole download costs, beside the header."""
        return sum(int(d["data_offsets"][1] - d["data_offsets"][0]) for d in self._table.values())

    def load(self):
        """The whole file as a :class:`~dmipy_replay.replay.replay.ReplayPack`, downloaded at this pack's revision and checked against the
        dataset's manifest at that commit (:func:`~dmipy_replay.replay.hub.fetch`): the one call that moves the whole
        pack."""
        from .hub import fetch, fetch_pinned
        from .replay import _read_rpk
        local = fetch_pinned(self.pinned) if self.pinned else fetch(self.uri, revision=self.revision)
        pack = _read_rpk(local, self.uri, allow_uncertified=self._allow_uncertified,
                         manifest=getattr(self, "_seeded_manifest", None))
        pack.pinned = self.pinned
        return pack

    # ---- the plan
    @takes_tissue_dictionary
    def plan(self, waveform, *, tissue=None, scanner=None, orientation=None, tol=None, K=None, modes=None):
        """The :class:`~dmipy_replay.replay.planning.ReadPlan` of ``waveform`` -- :meth:`ReplayPack.plan` on the header. The
        band variances are the header's record or the free bridge's. A pack that declares permeability weights may need
        its rung tables before the plan can serve a plain read. A field
        term needs the mode variances, the header's record or a pilot of the first walkers' modes fetched once (their bytes are
        in :attr:`bytes_fetched`, not in the plan's ``bytes_read``)."""
        return self._skeleton._plan_for_read(waveform, tissue=tissue, scanner=scanner, orientation=orientation, tol=tol, K=K, modes=modes)

    def _pilot_mode_variance(self, pm):
        from .planning import pilot_size
        from .replay import _measured_mode_variance
        n_p, why = pilot_size(self.meta, self.n_walkers)
        key = (n_p, json.dumps(pm, sort_keys=True, default=str))
        if key not in self._variance:
            names = [k for k in self._names() if "/" not in k and (k.startswith("susc_path") or k == "band_block")]
            rows = self._fetch_rows(names, n_p)
            self._variance[key] = _measured_mode_variance(rows, pm)
        return self._variance[key], why

    # ---- byte ranges
    def _bytes_of(self, name):
        a, b = self._table[name]["data_offsets"]
        return self._base + a, self._base + b - 1

    def _range(self, start, end):
        """Bytes ``[start, end]`` (inclusive) of the file, by one HTTP Range request."""
        return hub._get(self.url, byte_range=(start, end), where=self.pinned)

    def _blob(self, ranges):
        """The bytes of ``ranges`` (inclusive ``(start, end)`` pairs), adjacent ranges coalesced into one request each."""
        merged = _coalesce(ranges)
        if len(merged) > 1:                                          # side by side: the waiting for each would cost more than its bytes
            with ThreadPoolExecutor(min(_CONNECTIONS, len(merged))) as several:
                got = dict(zip(merged, several.map(lambda r: self._range(*r), merged), strict=True))
        else:
            got = {r: self._range(*r) for r in merged}
        self.bytes_fetched += sum(e - s + 1 for s, e in merged)
        return merged, got

    def _fetch(self, names):
        """Fetch the tensors ``names`` not held yet, by byte range, and hold them (a coded range as a
        :class:`~dmipy_replay.replay.codec.CodecRange` over its chunks)."""
        want = [n for n in names if n not in self._held]
        for n in [n for n in want if n in self._coded]:
            self._held[n] = self._coded_range(n)
        want = [n for n in want if n not in self._coded]
        if not want:
            return
        spans = {n: self._bytes_of(n) for n in want}
        merged, got = self._blob(list(spans.values()))
        for n, (s, e) in spans.items():
            ms, me = next(r for r in merged if r[0] <= s and e <= r[1])
            d = self._table[n]
            blob = got[(ms, me)][s - ms: e - ms + 1]
            self._held[n] = np.frombuffer(blob, dtype=_NP[d["dtype"]]).reshape(d["shape"])

    def _fetch_rows(self, names, n_rows):
        """The first ``n_rows`` rows of the walker-leading tensors ``names`` (contiguous bytes at the start of each) and the
        tables among them whole: what a pilot of the first walkers reads."""
        n_w = self.n_walkers
        spans, shapes = {}, {}
        coded = {n: self._coded_range(n, n_rows) for n in names if n in self._coded}
        names = [n for n in names if n not in self._coded]
        for n in names:
            d = self._table[n]
            shape = list(d["shape"])
            s, e = self._bytes_of(n)
            if shape and shape[0] == n_w and not n.endswith("_scale"):
                row = (e - s + 1) // n_w
                e = s + n_rows * row - 1
                shape[0] = n_rows
            spans[n], shapes[n] = (s, e), shape
        merged, got = self._blob(list(spans.values()))
        out = {}
        for n, (s, e) in spans.items():
            ms, me = next(r for r in merged if r[0] <= s and e <= r[1])
            out[n] = np.frombuffer(got[(ms, me)][s - ms: e - ms + 1], dtype=_NP[self._table[n]["dtype"]]).reshape(shapes[n])
        out.update(coded)
        return out

    # ---- the replay
    def view(self, plan, *, contact=False, field=True):
        """The :class:`~dmipy_replay.replay.replay.ReplayPack` of the tensors ``plan`` names: the band ranges up to its ``K``,
        the mode ranges up to its ``modes`` (with ``field``), the contact tensors with ``contact``, and the tensors every replay
        reads. The ranges are fetched here, once; the pack holds the bands of the ranges that cover the plan, which is its
        ``K`` rounded up to a range's end."""
        names, K_read, M_read = self._select(plan, contact, field)
        for (k, m, c, f), pack in self._views.items():          # a view that already holds what the plan needs is the view
            if k >= K_read and m >= M_read and c >= bool(contact) and f >= bool(field):
                return pack
        key = (K_read, M_read, bool(contact), bool(field))
        self._views.clear()                                      # a wider view supersedes the narrower ones (and their decoded bands)
        self._fetch(names)
        pack = self._pack_of({n: self._held[n] for n in names}, K_read, M_read, contact)
        self._views[key] = pack
        return pack

    def _pack_of(self, arrays, K_read, M_read, contact, walkers=None):
        """The pack of these tensors, its metadata those of the bands, modes and channels they hold, and of the ``walkers`` where these are not all."""
        meta = loads_header(json.dumps(self.meta))
        if walkers is not None:
            meta["walk_params"]["n_walkers"] = walkers
        cx = meta["compression"]
        cx["K"] = K_read
        if cx.get("container"):
            cx["container"] = [r for r in cx["container"] if int(r["bands"][0]) < K_read]
        for n in arrays:
            if n.split("/")[-1] == "pos_band_scale":
                arrays[n] = np.ascontiguousarray(arrays[n][..., :K_read])
        pmeta = _stored_channel(cx.get("channels") or {}, "susc_field_basis")
        if M_read:
            pmeta["K"] = M_read
            if pmeta.get("container"):
                pmeta["container"] = [r for r in pmeta["container"] if int(r["modes"][0]) < M_read]
            for n in arrays:
                if n.split("/")[-1] == "susc_path_scale":
                    arrays[n] = np.ascontiguousarray(arrays[n][..., :M_read])
            if not (meta.get("columnar") or {}).get("path_mode_variance") and self._variance:
                var = next(iter(self._variance.values()))
                meta.setdefault("columnar", {})["path_mode_variance"] = [var.tolist()]          # the pilot's record, for the view's own plan
        elif pmeta is not None:
            cx["channels"].pop("susc_field_basis")
            cx["channels"].pop("susceptibility_grid", None)
            meta["view"] = dict(field="unread")
        if not contact:
            cx["channels"].pop("boundary_local_time", None)
        pack = ReplayPack(arrays, meta, source=self.uri)
        pack._reference_loader = self._reference_loader
        return pack

    def _replay_view(self, waveform, plan, *, contact, field):
        """Fetch ranges covering the stored-band check and the .rpk contraction's requested count."""
        if plan.K < self.K:
            needed = self._skeleton._check_band(waveform)
            if needed > plan.K:
                plan = replace(plan, K=needed)
        return self.view(plan, contact=contact, field=field)

    def _select(self, plan, contact, field):
        """``(names, K_read, M_read)``: the tensors a read of ``plan`` takes from the file, the bands the band ranges cover
        and the modes the mode ranges cover (0 without the field channel)."""
        cx = self.meta["compression"]
        b_starts = [int(r["bands"][0]) for r in cx.get("container") or []]
        b_ends = [int(r["bands"][1]) for r in cx.get("container") or []]
        pmeta = _stored_channel(cx.get("channels") or {}, "susc_field_basis") or {}
        m_starts = [int(r["modes"][0]) for r in pmeta.get("container") or []]
        m_ends = [int(r["modes"][1]) for r in pmeta.get("container") or []]
        names, K_read, M_read = [], 0, 0
        for n in self._names():
            base = n.split("/")[-1]
            mp, mm = _POS_RANGE.match(base), _MODE_RANGE.match(base)
            if mp:
                i = int(mp.group(1))
                if b_starts[i] >= plan.K:
                    continue
                K_read = max(K_read, b_ends[i])
            elif mm:
                i = int(mm.group(1))
                if not field or m_starts[i] >= max(plan.modes, 1):
                    continue
                M_read = max(M_read, m_ends[i])
            elif base == "susc_path_dct":
                if not field:
                    continue
                M_read = int(self._table[n]["shape"][2])
            elif base in ("susc_path_scale",):
                if not field:
                    continue
            elif base.startswith("blt_") and not contact:
                continue
            elif base.startswith(("susc_grid_", "voxel_")):
                continue
            elif base in ("pos_x", "pos_y", "pos_z"):
                K_read = int(self._table[n]["shape"][1]) - 2
            names.append(n)
        if not b_starts and K_read == 0:
            K_read = self.K
        return names, K_read, M_read

    @counted
    @takes_tissue_dictionary
    def replay(self, waveform, *, tissue=None, scanner=None, orientation=None, compartment=None, complex_signal=False,
               tol=None, K=None, modes=None, estimator="auto", axial_diffusion=False):
        """:meth:`ReplayPack.replay` on the tensors the plan reads, fetched by byte range: the same signal, bit for bit, as the
        pack downloaded whole and read at the same ``K`` and ``modes``. The array returned carries the plan
        (``S.plan``), of the whole pack; :attr:`bytes_fetched` is what the file cost so far."""
        if compartment is not None:
            from .columnar import refuse_per_pool_read
            refuse_per_pool_read(self.meta)
        waveform = waveform.waveform if hasattr(waveform, "waveform") else waveform
        plan = self._skeleton._plan_for_read(waveform, tissue=tissue, scanner=scanner, orientation=orientation, tol=tol, K=K, modes=modes)
        contact = tissue is not None and (getattr(tissue, "rho2", None) is not None or getattr(tissue, "rho1", None) is not None)
        field = plan.modes_stored > 0 and self._field_active(tissue, scanner)
        view = self._replay_view(waveform, plan, contact=contact, field=field)
        S = view.replay(waveform, tissue=tissue, scanner=scanner, orientation=orientation, compartment=compartment,
                        complex_signal=complex_signal, K=plan.K, modes=(plan.modes if field else None),
                        estimator=estimator, axial_diffusion=axial_diffusion)
        phase_error = S.unstored_phase_error
        if view.K != self.K:
            phase_error = self._skeleton._at_tissue(tissue)._unstored_phase_error(waveform)
        return planned(S, plan, estimator=S.estimator, se=S.se, unstored_phase_error=phase_error)

    @takes_tissue_dictionary
    def replay_as_it_comes(self, waveform, *, error=None, tissue=None, scanner=None, orientation=None, compartment=None, complex_signal=False,
                           tol=None, K=None, modes=None, estimator="auto", axial_diffusion=False):
        """:meth:`ReplayPack.replay_as_it_comes` of a file on the Hub: the molecules are fetched portion by portion, the next while the last is being read, and no more of them
        than the ``error`` asked for needs. ``so_far`` states the bytes fetched, and what could be checked: a file read in part is pinned to its commit, and its header and its
        tables are read whole, but the digest of the file needs every byte of it (:meth:`load` checks that)."""
        from . import as_it_comes
        from .compression import _per_walker

        as_it_comes.refuse_weighted(self.meta, self._table)
        if compartment is not None:
            from .columnar import refuse_per_pool_read
            refuse_per_pool_read(self.meta)
        waveform = waveform.waveform if hasattr(waveform, "waveform") else waveform
        asked = dict(tissue=tissue, scanner=scanner, orientation=orientation)
        plans = [self._skeleton._plan_for_read(one, **asked, tol=tol, K=K, modes=modes) for one in (waveform if isinstance(waveform, tuple) else (waveform,))]
        plan = max(plans, key=lambda one: one.K)
        plan = replace(plan, modes=max(one.modes for one in plans))
        contact = tissue is not None and (getattr(tissue, "rho2", None) is not None or getattr(tissue, "rho1", None) is not None)
        field = plan.modes_stored > 0 and self._field_active(tissue, scanner)
        if plan.K < self.K:
            plan = replace(plan, K=max([plan.K, *(self._skeleton._check_band(one) for one in (waveform if isinstance(waveform, tuple) else (waveform,)))]))
        names, K_read, M_read = self._select(plan, contact, field)
        portion = {self._coded[n]["chunk_walkers"] for n in names if n in self._coded} or {as_it_comes.PORTION}
        rows = as_it_comes.edges(self.n_walkers, max(portion))                   # chunks are powers of two: every stream begins one there
        tables = [n for n in names if not _per_walker(n, self._table) or n.endswith("_events_offsets")] + [self._coded[n]["chunks"] for n in names if n in self._coded]

        def fetched(number):
            self._fetch(tables)
            start, stop = rows[number]
            pack = self._pack_of(self._portion(names, start, stop), K_read, M_read, contact, walkers=stop - start)
            where = f"commit {self.pinned.sha}" if self.pinned else f"{self.url} at {self.revision}"
            return pack, stop - start, self.bytes_fetched, f"{where}, its header and tables; not the digest of the whole file"
        read = dict(asked, estimator=estimator, axial_diffusion=axial_diffusion, K=plan.K, modes=plan.modes if field else None)
        return as_it_comes.answers(as_it_comes.ahead(fetched, len(rows)), self.n_walkers, waveform, error=error, complex_signal=complex_signal, compartment=compartment, read=read)

    def _portion(self, names, start, stop):
        """The rows ``start .. stop - 1`` of the tensors ``names`` and the tables among them, whose chunk tables and event offsets are held; ``start`` begins a chunk."""
        from .compression import _per_walker

        spans, arrays = {}, {}
        for n in names:
            base = n.split("/")[-1]
            if n in self._coded:
                c = self._coded[n]
                chunks = np.asarray(self._held[c["chunks"]], np.int64)[start // c["chunk_walkers"]:-(-stop // c["chunk_walkers"]) + 1]
                spans[n] = self._bytes_of(c["stream"])[0] + np.array([chunks[0], chunks[-1]])
            elif not _per_walker(n, self._table):
                arrays[n] = self._held[n]
            elif base.endswith("_events_offsets"):
                offsets = np.asarray(self._held[n][start:stop + 1], np.int64)
                arrays[n] = offsets - offsets[0]
            else:
                shape, first, last = self._table[n]["shape"], start, stop
                if base.endswith(("_events_t", "_events_label")):
                    first, last = (int(self._held[n[:-len(base)] + base.rsplit("_events_", 1)[0] + "_events_offsets"][at]) for at in (start, stop))
                row = int(np.prod(shape[1:], dtype=np.int64)) * _NP[self._table[n]["dtype"]].itemsize
                spans[n] = self._bytes_of(n)[0] + row * np.array([first, last])
        merged, got = self._blob([(int(a), int(b) - 1) for a, b in spans.values() if b > a])
        for n, (a, b) in spans.items():
            at = next((r for r in merged if r[0] <= a and b - 1 <= r[1]), None) if b > a else None
            blob = got[at][a - at[0]:b - at[0]] if at is not None else b""
            if n in self._coded:
                c = self._coded[n]
                chunks = np.asarray(self._held[c["chunks"]], np.int64)[start // c["chunk_walkers"]:-(-stop // c["chunk_walkers"]) + 1]
                arrays[n] = _codec.CodecRange(np.frombuffer(blob, np.uint8), chunks - chunks[0], bits=c["bits"], chunk_walkers=c["chunk_walkers"],
                                              n_walkers=stop - start, tail=c["tail"], codec=c["codec"])
            else:
                arrays[n] = np.frombuffer(blob, _NP[self._table[n]["dtype"]]).reshape(-1, *self._table[n]["shape"][1:])
        return arrays

    # ---- the weight column
    def _reference_loader(self):
        from .weights.pack import column_declaration, resolve_header

        if self._reference is None:
            block = column_declaration(self.meta)
            if block is not None:
                self._reference = resolve_header(block["header"], _RangeSource(self))
        return self._reference

    @property
    def weights(self):
        """The replay pack's weight column on all its walkers (:class:`~dmipy_replay.replay.weights.read.WeightsColumn`),
        its streams pulled by byte range when a read first needs them, or ``None`` where the replay pack carries none;
        refused by name where its flag, channel block and tensors disagree (``weights_column_inconsistent``)."""
        from .weights.column import CodecRefusal
        from .weights.pack import column_block, pack_column
        if not hasattr(self, "_weights"):
            block = column_block(self.meta, self._table)
            if block is not None and block["header"]["n_walkers"] != self.n_walkers:
                raise CodecRefusal("weights_column_inconsistent", "the trial record and path walker counts differ")
            self._weights = (None if block is None else
                             pack_column(self.meta, _RangeSource(self), manifest=getattr(self, "_seeded_manifest", None)))
            self._columns = [] if self._weights is None else [self._weights]
        return self._weights

    @property
    def weights_bytes(self):
        """Bytes fetched for rung tables, any seeded reference tensors, chunk tables and stream prefixes.

        These bytes are also counted in :attr:`bytes_fetched`."""
        self.weights
        return self._rung_bytes + sum(c.bytes_pulled for c in self._columns)

    @counted
    @takes_tissue_dictionary(weighted=True)
    def replay_weighted(self, waveform, *, tissue, v_budget, weights_tol, walkers=None, scanner=None, orientation=None,
                        complex_signal=False, strata=None, tol=None, K=None, modes=None, floor_max=None,
                        allow_uncertified=False):
        """:meth:`ReplayPack.replay_weighted` of the paths the plan reads (fetched as :meth:`replay` fetches them) and the
        weight column's level and segments the target and duration need, pulled by byte range: each segment's table, then
        its stream's prefix over the first ``walkers`` walkers (all by default). The same result, bit for bit, as the replay
        pack downloaded whole and read on the same walker prefix. A replay pack without the column is refused by name
        (``weights_column_absent``). The paths of a walker prefix are read from the whole path tensors fetched (the path
        tensors have no prefix read here); the column's pull is the prefix's.
        ``allow_uncertified`` applies to the target range as in :meth:`ReplayPack.replay_weighted`."""
        from .weights.read import _check_trial_horizon, _weighted_target, _weighted_tissue
        from .replay import _duration

        plain = _weighted_tissue(self.meta, tissue)
        waveform = waveform.waveform if hasattr(waveform, "waveform") else waveform
        _check_trial_horizon(self.meta, _duration(waveform))
        plan = self._skeleton._plan_for_read(waveform, tissue=plain, scanner=scanner, orientation=orientation, tol=tol, K=K, modes=modes)
        col = self.weights
        n = self.n_walkers if walkers is None else int(walkers)
        held = col if n == col.n_walkers else col.prefix(n)
        _weighted_target(col, tissue, self._skeleton.diffusivity)
        contact = plain is not None and (getattr(plain, "rho2", None) is not None or getattr(plain, "rho1", None) is not None)
        field = plan.modes_stored > 0 and self._field_active(plain, scanner)
        view = self._replay_view(waveform, plan, contact=contact, field=field)
        if n != view.n_walkers:
            view = view.walkers(0, n)
        if held is not col:
            self._columns.append(held)
        view._column = held                                   # the view's column: this pack's, pulled by range
        return view.replay_weighted(waveform, tissue=tissue, v_budget=v_budget, weights_tol=weights_tol, scanner=scanner,
                                    orientation=orientation, complex_signal=complex_signal, strata=strata, tol=tol,
                                    K=plan.K, modes=(plan.modes if field else None), floor_max=floor_max,
                                    allow_uncertified=allow_uncertified)

    def _field_active(self, tissue, scanner):
        from .replay import field_term
        sk = self._skeleton
        return field_term(sk.susceptibility_field, tissue, scanner, sk.field_envelope).active


_NP = {k: np.dtype(v) for k, v in DTYPES.items()}


class _RangeSource:
    """The weight column's tensors of a :class:`RemotePack`, by HTTP byte range: a chunk table whole, a stream's leading
    bytes; every byte counted in the pack's :attr:`~RemotePack.bytes_fetched`."""

    def __init__(self, remote):
        self.remote = remote

    def table(self, name):
        from .weights.column import CodecRefusal

        desc = self.remote._table[name]
        start, end = self.remote._bytes_of(name)
        shape = desc["shape"]
        if desc["dtype"] != "I64" or len(shape) != 1 or end - start + 1 != shape[0] * 8:
            raise CodecRefusal("weights_column_inconsistent", f"{name}: expected an int64 vector")
        blob = self.remote._range(start, end) if end >= start else b""
        self.remote.bytes_fetched += len(blob)
        return np.frombuffer(blob, "<i8").copy()

    def stream_size(self, name):
        start, end = self.remote._bytes_of(name)
        return end - start + 1

    def rungs(self, name):
        """A rung table tensor whole, in the dtype and shape the file's header states (counted in the pack's
        :attr:`~RemotePack.weights_bytes` too). A dtype this reader does not know is refused by name
        (``weights_rung_table_mismatch``) before any byte is fetched."""
        from .weights.column import CodecRefusal

        d = self.remote._table[name]
        if d["dtype"] not in _NP:
            raise CodecRefusal("weights_rung_table_mismatch", f"{name}: dtype {d['dtype']!r}, the designs state a float64 table")
        if name in self.remote._rung_tables:
            return self.remote._rung_tables[name]
        s, e = self.remote._bytes_of(name)
        blob = self.remote._range(s, e) if e >= s else b""
        self.remote.bytes_fetched += e - s + 1
        self.remote._rung_bytes += e - s + 1
        table = np.frombuffer(blob, _NP[d["dtype"]]).reshape(d["shape"])
        self.remote._rung_tables[name] = table
        return table

    def prefix(self, name, nbytes):
        s, _ = self.remote._bytes_of(name)
        blob = self.remote._range(s, s + int(nbytes) - 1)
        self.remote.bytes_fetched += int(nbytes)
        return blob


def open_remote(uri, **kw):
    """:class:`RemotePack` for ``uri``, a ``.rpk`` on the Hub (``hf://owner/name/path.rpk``)."""
    return RemotePack(uri, **kw)
