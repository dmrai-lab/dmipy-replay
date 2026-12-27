"""Per-walker weights and variance factors from per-block statistics.

``tests/test_weights_finish.py`` compares the result against the row reader.

**The statistics.** A *block* is a (walker, object) pair the walker had a trial at (at a level that sums objects: the
walker, object 0). With a target that is constant in time over the read, everything the reader forms from a walker's rows
is a function of, per block and horizon (:class:`BlockStatistics`, :func:`reduce_rows`),

    NG_b = sum of the rows' granted crossings,   U_b[0 .. M-1] = sum of the rows' modes,   n_b = the rows stored,

and, for the variance factor, the same sums over the rows with a trial (``U_r0 > 0``): ``UV_b``, ``nv_b``. They are
TARGET-FREE: the target enters the finish alone.

**The finish** (:func:`finish_log_weights`). With ``c_j`` the basis coefficients, ``t_b`` the target at the block's object
and ``kd_{b,k}`` rung ``k`` of a density there, a row's log ratio is ``ng log(t / kd) + sum_j (c_j(kd) - c_j(t)) U_j``, so
per block ``x_{b,k} = -q_b - g_{b,k} + log f_k`` with

    q_b = NG_b log t_b - c(t_b) . U_b            (the target's part: M + 1 products per block and target)
    g_{b,k} = log f_k + NG_b log kd_{b,k} - c(kd_{b,k}) . U_b      (the rungs' part: target-free)

A density per (walker, object) has ``log m_d / q' = sum_b logsumexp_k g_{b,k} - Q`` and one per walker ``logsumexp_k
sum_b (g_{b,k} - log f_k) + log f_k - Q``, ``Q = sum_b q_b`` the SAME scalar for every density, so

    log W = Q(target) - L,        L = logsumexp_d (log s_d + G_d)   target-free,

for every target of a pack's placements in one pass over the rungs. The bounds are not target-free but need no
transcendental per block: the truncation remainder of a block and rung is ``(U_b0 + n_b step_0) tail(t_b, kd)`` and the
rounding's exponent and interval ``n_b qe(t_b, kd)``, ``n_b dl(t_b, kd)``, with ``tail``, ``qe``, ``dl`` tables per
(target value, rung) formed once on the host (:class:`FinishTables`).

**The variance factor.** :mod:`~dmipy_replay.replay.weights.finish_variance` forms the blocks' compensators from
``UV_b`` and sums the Poisson forms in fixed shapes for every target at once (what :func:`read_horizons` takes);
:func:`finish_second_moments` here hands the same compensators to the reader's own Poisson sums
(:func:`~dmipy_replay.replay.weights.reader.block_terms`), one "row" per block, target by target.

**When one pass serves many targets, and what is refused by name** (:data:`REFUSALS`): the reduction over a block's rows
needs the target and every rung table constant over the rows of a block, i.e. constant in time over the bands read
(``finish_target_changes_in_block``; a rung table never changes in time). Targets that the column serves at different
levels are not finished together (``finish_targets_at_different_levels``).

NumPy; :func:`finish_log_weights` also runs under ``jax.jit`` on padded statistics (:func:`pad_statistics`,
:func:`jax_finish`): fixed shapes, index tables from the host, the refusal a per-walker flag.
"""
from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import re
import tempfile
import zipfile
import zlib
from dataclasses import dataclass, field, fields, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import basis as wb
from . import reader as rd
from .column import CodecRefusal, check_header, row_objects

#: the refusals of a finish, by name
REFUSALS = {
    "finish_target_changes_in_block": "a target changes in time over the bands read: a block's rows do not share one "
                                      "target and their sums do not finish the read (read it with the reader)",
    "finish_targets_at_different_levels": "the targets are served by different levels of the column: they are not "
                                          "finished in one pass",
}


class FinishRefusal(ValueError):
    """A finish refused by name; ``name`` is a key of :data:`REFUSALS`."""

    def __init__(self, name, detail=""):
        if name not in REFUSALS:
            raise KeyError(name)
        self.name = name
        super().__init__(f"{name}: {REFUSALS[name]}" + (f" ({detail})" if detail else ""))


# ---------------------------------------------------------------------------------------------------------------------
# the statistics
# ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class BlockStatistics:
    """The block statistics of the walkers ``0 .. n_walkers - 1`` (a chunk's) at ``H`` horizons: ``walker`` and ``obj``
    ``(B,)`` the blocks in increasing (walker, object); per horizon ``ng`` ``(H, B)`` the granted crossings, ``n_rows``
    ``(H, B)`` the rows stored (0: the block has no row within the horizon), ``U`` ``(H, B, M)`` the modes' sums;
    ``n_used`` and ``UV`` the same over the rows with a trial (``U_r0 > 0``), or None where every row has one (then they
    are ``n_rows`` and ``U``)."""
    n_walkers: int
    walker: np.ndarray
    obj: np.ndarray
    ng: np.ndarray
    n_rows: np.ndarray
    U: np.ndarray
    n_used: np.ndarray | None = None
    UV: np.ndarray | None = None

    @property
    def nbytes(self):
        """The bytes of the statistics as held (int32 keys and counts, int16 row counts, float64 modes)."""
        return sum(a.nbytes for a in (self.walker, self.obj, self.ng, self.n_rows, self.U, self.n_used, self.UV)
                   if a is not None)

    def used(self):
        """``(n_used, UV)``: the sums over the rows with a trial."""
        return (self.n_rows, self.U) if self.UV is None else (self.n_used, self.UV)


def reduce_rows(col, ends, n_objects):
    """The :class:`BlockStatistics` of a decoded chunk ``col`` (:func:`~dmipy_replay.replay.weights.column.chunk_column`;
    rows in segment order) at the horizons whose rows are ``col``'s first ``ends[h]``. A block's rows are added in row
    order."""
    walker = np.asarray(col.walker, np.int64)
    key = walker * int(n_objects) + row_objects(col)
    ub, inv = np.unique(key, return_inverse=True)
    inv = inv.reshape(-1)
    B, M = len(ub), col.U.shape[1]
    H = len(ends)
    ng = np.zeros((H, B), np.int32)
    nr = np.zeros((H, B), np.int16)
    U = np.zeros((H, B, M))
    trial = col.U[:, 0] > 0
    every = bool(trial.all())
    nu = None if every else np.zeros((H, B), np.int16)
    UV = None if every else np.zeros((H, B, M))
    for h, end in enumerate(ends):
        i = inv[:end]
        ng[h] = np.bincount(i, col.ng[:end], B)
        nr[h] = np.bincount(i, minlength=B)
        for j in range(M):
            U[h, :, j] = np.bincount(i, col.U[:end, j], B)
        if not every:
            i, Ut = i[trial[:end]], col.U[:end][trial[:end]]
            nu[h] = np.bincount(i, minlength=B)
            for j in range(M):
                UV[h, :, j] = np.bincount(i, Ut[:, j], B)
    return BlockStatistics(int(col.n_walkers), (ub // int(n_objects)).astype(np.int32), (ub % int(n_objects)).astype(np.int32),
                           ng, nr, U, nu, UV)


# ---------------------------------------------------------------------------------------------------------------------
# the tables (host, once per pack, level and set of targets)
# ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class _Density:
    """One density's tables: ``kind``, ``log_share``, ``logf`` ``(K,)``, per object class ``kd`` ``(C, K)`` the rungs,
    ``logkd`` (``-inf`` at 0), ``cD`` ``(C, K, M)`` the coefficients; per target and site ``tail``, ``qe``, ``dl`` ``(T, S,
    K)`` and their maxima over the rungs ``*_max`` ``(T, S, 2)``: over every rung, and over the rungs ``kd > 0`` (those live
    for a block with a granted crossing)."""
    kind: str
    log_share: float
    logf: np.ndarray
    kd: np.ndarray
    logkd: np.ndarray
    cD: np.ndarray
    tail: np.ndarray
    qe: np.ndarray
    dl: np.ndarray
    tail_max: np.ndarray
    qe_max: np.ndarray
    dl_max: np.ndarray


@dataclass(frozen=True)
class _VDesign:
    """One design of the variance factor (:func:`~dmipy_replay.replay.weights.reader.canonical_designs`): ``kind``,
    ``share``, ``f`` ``(K,)``, ``kd`` ``(C, K)`` and the slopes ``slope`` ``(C, K, M)`` (``c_j'(kd)``)."""
    kind: str
    share: float
    f: np.ndarray
    kd: np.ndarray
    slope: np.ndarray


@dataclass(frozen=True)
class FinishTables:
    """What a finish reads beside the statistics, formed on the host once for a header, a level and ``T`` targets:
    ``cls`` ``(n_objects,)`` each object's class (the objects of one class have the same rungs in every density);
    ``site`` ``(T, n_objects)`` each object's site under a target (a site: a distinct (target value, class)); per target
    and site ``t`` ``(T, S)`` the target, ``logt`` (``-inf`` at 0), ``cN`` ``(T, S, M)`` its coefficients and ``slopeN``
    its slopes; ``densities`` (:class:`_Density`, the log weight's) and ``vdesigns`` (:class:`_VDesign`)."""
    n_objects: int
    n_modes: int
    u_max: float
    steps: np.ndarray
    cls: np.ndarray
    site: np.ndarray
    t: np.ndarray
    logt: np.ndarray
    cN: np.ndarray
    slopeN: np.ndarray
    densities: tuple
    vdesigns: tuple
    _table_inputs: dict | None = field(default=None, repr=False, compare=False)

    @property
    def n_targets(self):
        return self.site.shape[0]

    @property
    def one_rung(self):
        """The pack is one rung per walker (:attr:`~dmipy_replay.replay.weights.reader.VFactor.one_rung`): its variance
        factor is the single-rung predictor."""
        v = self.vdesigns
        return len(v) == 1 and v[0].kind == "walker" and len(v[0].f) == 1


def _pair_tables(t, kd, cN, cD, u_max, steps):
    """``(tail, qe, dl)`` ``(S, K)`` of the pairs (target ``t[s]``, rung ``kd[s, k]``), as the reader's basis forms them
    per pair (:class:`~dmipy_replay.replay.weights.reader._ReadRungBasis`)."""
    S, K = kd.shape
    M = len(steps)
    tail, qe, dl = (np.empty((S, K)) for _ in range(3))
    batch = max(1, 8192 // K)
    for a in range(0, S, batch):
        s = slice(a, a + batch)
        tail[s] = wb.tail_bound(np.broadcast_to(t[s, None], kd[s].shape), kd[s], u_max, M)
        gap = cD[s] - cN[s, None, :]
        qe[s] = np.sum(gap * gap * steps * steps, -1) / 8.0
        dl[s] = np.sum(np.abs(gap) * steps, -1)
    return tail, qe, dl


def _maxima(x, kd):
    """``(S, 2)``: the largest of ``x`` ``(S, K)`` over every rung, and over the rungs ``kd > 0`` (``-inf`` where none)."""
    return np.stack([x.max(1), np.where(kd > 0, x, -np.inf).max(1)], 1)


_FINISH_TABLES_CACHE = {}
_FINISH_TABLES_CACHE_MAX = 16


@lru_cache(maxsize=1)
def _finish_source_digest():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def _weights_source_digest():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _tables_numerics():
    features = np._core._multiarray_umath.__cpu_features__
    return dict(numpy=np.__version__, cpu_features=sorted(name for name, enabled in features.items() if enabled),
                NPY_DISABLE_CPU_FEATURES=os.environ.get("NPY_DISABLE_CPU_FEATURES"),
                OPENBLAS_CORETYPE=os.environ.get("OPENBLAS_CORETYPE"))


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=_json_numpy).encode()


def _json_numpy(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _array_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).reshape(-1)).hexdigest()


def _table_inputs(header, level, bands):
    # The checked header's rung arrays are represented by shape and byte digest.
    designs = []
    tables: dict[int, tuple[list[int], str]] = {}
    for design in header["reference"]["designs"]:
        ident = id(design["rungs"])
        if ident not in tables:
            rungs = np.asarray(design["rungs"], np.float64)
            tables[ident] = (list(rungs.shape), _array_digest(rungs))
        shape, digest = tables[ident]
        designs.append(dict({key: value for key, value in design.items() if key != "rungs"},
                            rungs_shape=shape, rungs_sha256=digest))
    layout = dict(header, reference={"designs": designs})
    return dict(header=_json_bytes(layout).decode(), rung_sha256=[d["rungs_sha256"] for d in designs],
                level=level, bands=np.asarray(bands, np.int64).tolist())


def _table_values_key(header, inputs, targets):
    """Hash the inputs that affect the arrays built by `_build_tables`.

    For example, shards can have different measured ``rho`` and sampling seeds even when they use identical
    rungs, design shares, targets and rounding steps. Their full keys differ and their arrays can be shared.
    """
    level = inputs["level"]
    designs = [(d["kind"], d["walkers"], d["fractions"], np.shape(d["rungs"]), digest)
               for d, digest in zip(header["reference"]["designs"], inputs["rung_sha256"])]
    values = dict(code=_finish_source_digest(), level=level, bands=inputs["bands"], targets=targets,
                  n_walkers=header["n_walkers"], n_objects=header["n_objects"], n_modes=header["n_modes"],
                  u_max=header["u_max"], steps=header["levels"][level]["steps"], designs=designs)
    return hashlib.sha256(_json_bytes(values)).digest()


def _write_table_group(directory, prefix, group):
    record = {}
    for name, value in vars(group).items():
        if name in ("densities", "vdesigns", "_table_inputs"):
            continue
        if isinstance(value, np.ndarray):
            np.save(directory / f"{prefix}{name}.npy", value, allow_pickle=False)
            value = dict(shape=list(value.shape), dtype=value.dtype.str)
        elif isinstance(value, float):
            value = value.hex()
        record[name] = value
    return record


def _load_table_group(directory, prefix, cls, record, **nested):
    expected = {f.name: f.type for f in fields(cls) if f.name not in (*nested, "_table_inputs")}
    if not isinstance(record, dict) or record.keys() != expected.keys():
        raise ValueError(f"{prefix or 'FinishTables'} fields in scalars.json")
    values = {}
    for name, kind in expected.items():
        value = record[name]
        if kind in (np.ndarray, "np.ndarray"):
            filename = f"{prefix}{name}.npy"
            try:
                array = np.load(directory / filename, mmap_mode="r", allow_pickle=False)
            except (OSError, EOFError, ValueError, zipfile.BadZipFile) as exc:
                raise ValueError(f"{filename}: {exc}") from exc
            if isinstance(array, np.lib.npyio.NpzFile):
                array.close()
                raise ValueError(f"{filename}: expected a .npy array")
            if not isinstance(array, np.memmap) or value != dict(shape=list(array.shape), dtype=array.dtype.str):
                raise ValueError(f"{filename}: shape or dtype differs from scalars.json")
            value = array
        elif kind in (float, "float"):
            value = float.fromhex(value)
        elif ((kind in (int, "int") and type(value) is not int)
              or (kind in (str, "str") and type(value) is not str)):
            raise ValueError(f"{prefix}{name}: invalid scalar in scalars.json")
        values[name] = value
    return cls(**values, **nested)


def _load_stored_tables(directory, key_json):
    try:
        stored_json = _json_bytes(json.loads((directory / "inputs.json").read_bytes()))
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError(f"finish_tables_store_malformed: {directory}: inputs.json: {exc}") from exc
    if stored_json != key_json:
        raise ValueError(f"finish_tables_store_mismatch: {directory}")
    try:
        record = json.loads((directory / "scalars.json").read_bytes())
        nested = {}
        for name, cls in (("densities", _Density), ("vdesigns", _VDesign)):
            groups = record.pop(name)
            if not isinstance(groups, list) or not groups:
                raise ValueError(f"{name}: expected a nonempty list in scalars.json")
            nested[name] = tuple(_load_table_group(directory, f"{name}_{i}_", cls, group)
                                 for i, group in enumerate(groups))
        return _load_table_group(directory, "", FinishTables, record, **nested)
    except (OSError, EOFError, ValueError, TypeError, AttributeError, KeyError, OverflowError, RecursionError,
            zipfile.BadZipFile) as exc:
        raise ValueError(f"finish_tables_store_malformed: {directory}: {exc}") from exc


def _publish_tables(directory, key_json, tables):
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=f"{directory.name}.tmp-{os.getpid()}-") as tmp:
        staging = Path(tmp)
        record = _write_table_group(staging, "", tables)
        for name in ("densities", "vdesigns"):
            record[name] = [_write_table_group(staging, f"{name}_{i}_", group)
                            for i, group in enumerate(getattr(tables, name))]
        (staging / "scalars.json").write_bytes(_json_bytes(record))
        (staging / "inputs.json").write_bytes(key_json)
        try:
            os.rename(staging, directory)
        except OSError as exc:
            if not isinstance(exc, FileExistsError) and exc.errno != errno.ENOTEMPTY:
                raise
        else:
            return tables, "built"
    return _load_stored_tables(directory, key_json), "disk"


def build_tables(header, level, targets, bands, *, cache=None, tables_store=None):
    """:class:`FinishTables` of the checked ``header``, the level ``level`` and the targets ``targets`` (each ``(n_bands,
    n_objects)`` or ``(n_bands, 1)``, column units) over the ``bands`` the longest read reaches. Refused by name
    (``finish_target_changes_in_block``) where a target changes between those bands. The shared cache holds 16
    entries with read-only arrays. Pass ``cache=False`` to bypass that cache. ``tables_store`` is an optional directory
    of tables keyed by their inputs, weights sources and NumPy dispatch. A disk hit opens read-only memory maps."""
    tables, _, _ = _resolve_tables(header, level, targets, bands, cache=cache, tables_store=tables_store)
    return tables


def _resolve_tables(header, level, targets, bands, *, cache, tables_store):
    h = check_header(header)
    bands = np.asarray(bands, np.int64)
    targets = tuple(np.asarray(tab, np.float64) for tab in targets)
    inputs = _table_inputs(h, level, bands)
    if cache is False and tables_store is None:
        return replace(_build_tables(h, level, targets, bands), _table_inputs=inputs), None, "built"
    target_inputs = [(list(tab.shape), _array_digest(tab)) for tab in targets]
    values_key = _table_values_key(h, inputs, target_inputs)
    key_json = _json_bytes(dict(values_key=values_key.hex(), code_weights=_weights_source_digest(),
                                numerics=_tables_numerics()))
    shared_key = hashlib.sha256(key_json).hexdigest()
    disk_key = shared_key if tables_store is not None else None
    full_key = hashlib.sha256(_json_bytes(dict(shared_key=shared_key, **inputs, targets=target_inputs))).digest()
    tables, source = None, "built"
    if cache is not False:
        cached = _FINISH_TABLES_CACHE.get(full_key)
        if cached is not None:
            return replace(cached[1], _table_inputs=inputs), disk_key, "memory"
        if disk_key is None:
            tables = next((tab for dig, tab in _FINISH_TABLES_CACHE.copy().values() if dig == shared_key), None)
            if tables is not None:
                source = "memory"
    if disk_key is not None:
        directory = Path(tables_store) / disk_key
        if os.path.lexists(directory):
            tables, source = _load_stored_tables(directory, key_json), "disk"
        else:
            tables, source = _publish_tables(directory, key_json, _build_tables(h, level, targets, bands))
    if tables is None:
        tables = _build_tables(h, level, targets, bands)
    if cache is not False and source == "built":
        for group in (tables, *tables.densities, *tables.vdesigns):
            for value in vars(group).values():
                if isinstance(value, np.ndarray):
                    value.setflags(write=False)
    if cache is not False:
        # A concurrent reader may have cached the same full key while we resolved it.
        _FINISH_TABLES_CACHE.setdefault(full_key, (shared_key, tables))
        if len(_FINISH_TABLES_CACHE) > _FINISH_TABLES_CACHE_MAX:
            _FINISH_TABLES_CACHE.pop(next(iter(_FINISH_TABLES_CACHE.copy())), None)
    return replace(tables, _table_inputs=inputs), disk_key, source


def _build_tables(h, level, targets, bands):
    n_obj, M, u_max = h["n_objects"], h["n_modes"], float(h["u_max"])
    steps = np.array(h["levels"][level]["steps"], np.float64)
    rows = []
    for i, tab in enumerate(targets):
        if tab.ndim == 1:
            tab = tab[:, None]
        part = tab[bands]
        if np.any(part != part[0]):
            raise FinishRefusal("finish_target_changes_in_block", f"target {i}")
        if np.any(part < 0) or not np.all(np.isfinite(part)):
            raise ValueError("a permeability is finite and >= 0")
        rows.append(np.broadcast_to(part[0], (n_obj,)))
    kt = np.stack(rows)                                                                     # (T, n_obj)
    T = len(kt)
    if rd.has_walker_sets(h):
        raise CodecRefusal("design_mask_mismatch", "seeded reference requires its verified packed mask")
    n = h["n_walkers"]
    dens = [(kind, rungs, f, float(sum(b - a for a, b in spans) / n))
            for kind, rungs, f, spans in rd._density_spans(h)]
    vdes = [d for d in dens if d[0] == "walker_object"]
    whole_walker = [(r, f, sh) for kind, r, f, sh in dens if kind == "walker"]
    if whole_walker:
        rung_sets, probabilities, shares = zip(*whole_walker)
        rungs, fractions, share = rd._pooled_rungs(rung_sets, probabilities, shares)
        vdes.insert(0, ("walker", rungs, fractions, share))
    # Variance designs only rearrange the density rungs. Each distinct
    # source table contributes to the object classes once.
    unique_rungs = {id(rungs): rungs for _, rungs, _, _ in dens}
    allr = np.concatenate(list(unique_rungs.values()))
    # Compare identical columns as bytes, then sort the distinct columns in the
    # original numeric order. Floats are finite here; the two zeros are equal.
    by_object = np.ascontiguousarray(allr.T)
    by_object += 0.0
    keys = by_object.view(np.dtype((np.void, by_object.shape[1] * by_object.itemsize))).ravel()
    _, first, group = np.unique(keys, return_index=True, return_inverse=True)
    order = np.lexsort(by_object[first, ::-1].T)
    cls = np.argsort(order)[group.reshape(-1)]
    first = first[order]
    C = len(first)
    # the sites of each target: distinct (target value, class)
    site = np.empty((T, n_obj), np.int32)
    tv, cv = [], []
    for i in range(T):
        vals, at = np.unique(kt[i], return_inverse=True)
        code, inv = np.unique(at.reshape(-1) * C + cls, return_inverse=True)
        site[i] = inv.reshape(-1)
        tv.append(vals[code // C])
        cv.append(code % C)
    S = max(len(x) for x in tv)
    t = np.zeros((T, S))
    sc = np.zeros((T, S), np.int64)
    for i in range(T):
        t[i, :len(tv[i])], sc[i, :len(cv[i])] = tv[i], cv[i]
    with np.errstate(divide="ignore"):
        logt = np.log(t)
    # The same permeability can appear in many sites, targets and tables.
    rates, at = np.unique(np.concatenate([t.ravel(), allr[:, first].ravel()]), return_inverse=True)
    coeff = wb.coefficients(rates, u_max, M)
    slope = wb.coefficient_slopes(rates, u_max, M)
    target_index = at[:t.size].reshape(t.shape)
    cN, slopeN = coeff[target_index], slope[target_index]
    pair_cache = {}
    out = []
    for kind, rungs, fractions, share in dens:
        kd = np.ascontiguousarray(rungs[:, first].T)              # (C, K)
        with np.errstate(divide="ignore"):
            logkd = np.log(kd)
        cD = coeff[np.searchsorted(rates, kd)]
        key = kd.shape, kd.tobytes()
        if key not in pair_cache:
            # A bound depends on the pair of rates, even across classes and targets.
            pairs = np.stack(np.broadcast_arrays(t[:, :, None], kd[sc]), axis=-1)
            distinct, inv = np.unique(pairs.reshape(-1, 2), axis=0, return_inverse=True)
            tn, dn = distinct.T
            cn, cd = coeff[np.searchsorted(rates, tn)], coeff[np.searchsorted(rates, dn)]
            tabs = _pair_tables(tn, dn[:, None], cn, cd[:, None, :], u_max, steps)
            pair_cache[key] = tuple(x.ravel()[inv.reshape(pairs.shape[:-1])] for x in tabs)
        tail, qe, dl = pair_cache[key]
        mx = [np.stack([_maxima(x[i], kd[sc[i]]) for i in range(T)]) for x in (tail, qe, dl)]
        out.append(_Density(kind, float(np.log(share)), np.log(fractions), kd, logkd, cD,
                            tail, qe, dl, *mx))
    vout = []
    variance_tables = {}
    for kind, rungs, f, share in vdes:
        kd = np.ascontiguousarray(np.asarray(rungs, np.float64)[:, first].T)
        key = kd.shape, kd.tobytes()
        if key not in variance_tables:
            variance_tables[key] = kd, slope[np.searchsorted(rates, kd)]
        kd, slopes = variance_tables[key]
        vout.append(_VDesign(kind, float(share), np.array(f, np.float64), kd, slopes))
    return FinishTables(n_obj, M, u_max, steps, cls.astype(np.int32), site, t, logt, cN, slopeN, tuple(out), tuple(vout))


# ---------------------------------------------------------------------------------------------------------------------
# the finish of the log weight and its bounds: NumPy and jax.jit from one body
# ---------------------------------------------------------------------------------------------------------------------

class _NumpyOps:
    """The array operations of the finish in NumPy; ``segsum`` adds the entries of each segment in order (the segments'
    indices are non-decreasing: blocks are in walker order)."""
    xp = np

    @staticmethod
    def segsum(x, idx, n):
        x = np.asarray(x)
        if x.ndim == 1:
            return np.bincount(idx, x, n)
        if x.shape[1] <= 16:                                                # a few columns: any order of the indices
            return np.stack([np.bincount(idx, x[:, j], n) for j in range(x.shape[1])], 1)
        out = np.zeros((n,) + x.shape[1:], x.dtype)
        if len(idx):                                                        # many columns: the indices non-decreasing
            cnt = np.bincount(idx, minlength=n)
            has = cnt > 0
            starts = (np.cumsum(cnt) - cnt)[has]
            out[has] = np.add.reduceat(x, starts, axis=0)
        return out


def _logsumexp(xp, g, axis):
    """``(logsumexp over axis, alive)``: ``-inf`` and not alive where every entry is ``-inf``."""
    mx = xp.max(g, axis)
    alive = mx > -np.inf
    safe = xp.where(alive, mx, 0.0)
    return xp.where(alive, safe + xp.log(xp.sum(xp.exp(g - xp.expand_dims(safe, axis)), axis)), -np.inf), alive


def _object_log_density(xp, d, cls, ngf, pos, Um):
    """The log mixture per visited object, including sealed objects."""
    sealed = None
    if xp is np and "kd" in d:
        zero = (d["kd"] == 0).all(1)[cls] & np.isfinite(Um).all(1)
        if zero.any():
            sealed = zero
            value, alive = _logsumexp(np, d["logf"][None], 1)
            block = np.where(pos, -np.inf, value)
            live = ~pos & alive
            cls, ngf, pos, Um = cls[~zero], ngf[~zero], pos[~zero], Um[~zero]
    if xp is np and len(cls) and np.all(cls == cls[0]):
        # A class shares its coefficients across every visited object. Terms
        # without a crossing only need the coefficient dot product.
        coeff = d["cD"][cls[0]]
        exposure = np.sum(coeff * Um[:, None, :], -1)
        g = d["logf"] - exposure
        g[pos] = d["logf"] + ngf[pos, None] * d["logkd"][cls[0]] - exposure[pos]
    else:
        g = d["logf"][None, :] + xp.where(pos[:, None], ngf[:, None] * xp.where(pos[:, None], d["logkd"][cls], 0.0), 0.0) \
            - xp.sum(d["cD"][cls] * Um[:, None, :], -1)
    value, alive = _logsumexp(xp, g, 1)
    if sealed is not None:
        block[~sealed], live[~sealed] = value, alive
        return block, live
    return value, alive


def _finish_target_free(ops, n, walker, cls, ng, n_rows, U, present, tb):
    """The target-free part of :func:`_finish_core` for one horizon: ``(L, impossible, gone)`` ``L`` ``(n,)`` the log of
    the reference mixture's density per walker, ``impossible`` ``(n,)`` and ``gone`` ``(D, n)`` the densities' dead flags
    the bounds take. Everything here is a function of the block statistics and the rung tables alone, so it is the same
    for every target and is what a cache of it holds."""
    xp = ops.xp
    ngf = xp.where(present, ng, 0).astype(np.float64)
    pos = ngf > 0
    nrf = xp.where(present, n_rows, 0).astype(np.float64)
    Um = xp.where(present[:, None], U, 0.0)
    seg = n + 1                                                           # the last segment takes the padding
    has = ops.segsum(present.astype(np.float64), walker, seg)[:n] > 0
    C = tb["n_classes"]
    wc = walker * C + cls
    NGc = ops.segsum(ngf, wc, seg * C).reshape(seg, C)[:n]                # (n, C)
    Uc = ops.segsum(Um, wc, seg * C).reshape(seg, C, -1)[:n]              # (n, C, M)
    Gs, gones = [], []
    for d in tb["densities"]:
        if d["per_object"]:
            Gb, alive = _object_log_density(xp, d, cls, ngf, pos, Um)
            G = ops.segsum(xp.where(present & alive, Gb, 0.0), walker, seg)[:n]
            gone = ops.segsum((present & ~alive).astype(np.float64), walker, seg)[:n] > 0
        else:
            crossed = NGc > 0
            if xp is np:
                crossings = np.zeros((n, C, len(d["logf"])))
                np.multiply(NGc[:, :, None], d["logkd"][None], where=crossed[:, :, None], out=crossings)
            else:
                crossings = xp.where(crossed[:, :, None],
                                     NGc[:, :, None] * xp.where(crossed[:, :, None], d["logkd"][None], 0.0), 0.0)
            g = d["logf"][None, :] + xp.sum(crossings, 1) - xp.einsum("wcm,ckm->wk", Uc, d["cD"])       # (n, K)
            Gw, alive = _logsumexp(xp, g, 1)
            G = xp.where(has, Gw, 0.0)
            gone = has & ~alive
        Gs.append(xp.where(gone, -np.inf, G))
        gones.append(gone)
    Y = xp.stack(Gs)                                                      # (D, n): log m_d / q' + Q
    mx = xp.max(Y, 0)
    impossible = ~(mx > -np.inf)
    safe = xp.where(impossible, 0.0, mx)
    L = safe + xp.log(xp.sum(xp.exp(tb["log_shares"][:, None] + Y - safe[None, :]), 0))
    return L, impossible, xp.stack(gones)


def _finish_core(ops, n, walker, cls, site, ng, n_rows, U, present, tb, *, bounds=True, target_free=None):
    """The body of :func:`finish_log_weights` for one horizon: ``walker``, ``cls`` ``(B,)``, ``site`` ``(T, B)``, ``ng``,
    ``n_rows``, ``present`` ``(B,)``, ``U`` ``(B, M)``; ``tb`` the tables as a dict of arrays (:func:`_table_arrays`).
    Returns ``(log_w, bound, qexp, delta)`` ``(T, n)`` and ``impossible`` ``(n,)``. A block not ``present`` (padding, or
    no row within the horizon) adds nothing; its ``walker`` may be ``n`` (a segment that is dropped).

    ``bounds``: False skips the three bounds and returns NaN for them (no signal read uses them). ``target_free``:
    ``(L, impossible, gone)`` of :func:`_finish_target_free`, where the caller holds them (a cache); None they are
    computed here."""
    xp = ops.xp
    T = site.shape[0]
    ngf = xp.where(present, ng, 0).astype(np.float64)
    pos = ngf > 0
    nrf = xp.where(present, n_rows, 0).astype(np.float64)
    Um = xp.where(present[:, None], U, 0.0)
    seg = n + 1                                                           # the last segment takes the padding
    if target_free is None:
        L, impossible, gone = _finish_target_free(ops, n, walker, cls, ng, n_rows, U, present, tb)
    else:
        L, impossible, gone = target_free
    # the target's part: Q (T, n), -inf where a block of target 0 has a granted crossing
    tar = xp.arange(T)[:, None]
    lt = tb["logt"][tar, site]                                            # (T, B)
    q = xp.where(pos[None, :], ngf[None, :] * xp.where(pos[None, :], lt, 0.0), 0.0) \
        - xp.sum(tb["cN"][tar, site] * Um[None, :, :], -1)
    zero = pos[None, :] & (lt == -np.inf)
    Q = xp.stack([ops.segsum(xp.where(zero[i], 0.0, q[i]), walker, seg)[:n] for i in range(T)])
    Qz = xp.stack([ops.segsum(zero[i].astype(np.float64), walker, seg)[:n] > 0 for i in range(T)])
    log_w = xp.where(Qz, -np.inf, Q - L[None, :])
    if not bounds:
        return (log_w, xp.full((T, n), np.nan), xp.full((T, n), np.nan), xp.full((T, n), np.nan), impossible)
    C = tb["n_classes"]
    wc = walker * C + cls
    NGc = ops.segsum(ngf, wc, seg * C).reshape(seg, C)[:n]                # (n, C)
    w0 = xp.where(present, Um[:, 0] + nrf * tb["step0"], 0.0)
    rbs, ebs, lbs = [], [], []
    for k, d in enumerate(tb["densities"]):
        gk = gone[k]
        if d["per_object"]:
            live = pos.astype(np.int32)                                   # a crossing: only the rungs kd > 0 are live
            rb = xp.stack([ops.segsum(w0 * d["tail_max"][i][site[i], live], walker, seg)[:n] for i in range(T)])
            eb = xp.stack([ops.segsum(nrf * d["qe_max"][i][site[i], live], walker, seg)[:n] for i in range(T)])
            lb = xp.stack([ops.segsum(nrf * d["dl_max"][i][site[i], live], walker, seg)[:n] for i in range(T)])
        else:
            crossed = NGc > 0
            dead = xp.sum((crossed[:, :, None] & (d["kd"][None] == 0.0)).astype(np.float64), 1) > 0      # (n, K)

            def top(weight, table, at):
                if xp is np and table.shape[0] <= 8 and np.all(np.isfinite(table)):
                    # The same site uses the same bound at every block. Sum a
                    # walker's exposures at that site before applying its rungs.
                    S = table.shape[0]
                    totals = np.bincount(walker * S + at, weight, seg * S).reshape(seg, S)[:n]
                    R = totals @ table
                else:
                    R = ops.segsum(weight[:, None] * table[at], walker, seg)[:n]
                return xp.max(xp.where(dead, -np.inf, R), 1)
            rb = xp.stack([top(w0, d["tail"][i], site[i]) for i in range(T)])
            eb = xp.stack([top(nrf, d["qe"][i], site[i]) for i in range(T)])
            lb = xp.stack([top(nrf, d["dl"][i], site[i]) for i in range(T)])
        rbs.append(xp.where(gk[None, :], -np.inf, rb))
        ebs.append(xp.where(gk[None, :], -np.inf, eb))
        lbs.append(xp.where(gk[None, :], -np.inf, lb))
    return (log_w, xp.max(xp.stack(rbs), 0), xp.max(xp.stack(ebs), 0), xp.max(xp.stack(lbs), 0), impossible)


def _table_arrays(tables, asarray=np.asarray):
    """The tables of :func:`_finish_core` as a dict of arrays (``asarray``: NumPy's, or ``jnp.asarray``)."""
    return dict(
        n_classes=int(tables.densities[0].kd.shape[0]), step0=float(tables.steps[0]),
        logt=asarray(tables.logt), cN=asarray(tables.cN),
        log_shares=asarray(np.array([d.log_share for d in tables.densities])),
        densities=[dict(per_object=d.kind == "walker_object", logf=asarray(d.logf), kd=asarray(d.kd), logkd=asarray(d.logkd),
                        cD=asarray(d.cD), tail=asarray(d.tail), qe=asarray(d.qe), dl=asarray(d.dl),
                        tail_max=asarray(d.tail_max), qe_max=asarray(d.qe_max), dl_max=asarray(d.dl_max))
                   for d in tables.densities])


#: the shared in-memory cache of the target-free part of a finish (:func:`_finish_target_free`: ``L``, ``impossible``,
#: the densities' dead flags) of each (block statistics, horizon): keyed by the SHA-256 of the statistics' arrays and of
#: the rung tables (:func:`_horizon_key`), so a shard's horizon is finished target-free once per distinct statistics and
#: the cached arrays are reused bit for bit. Bounded to :data:`_TARGET_FREE_CACHE_MAX` entries (the oldest is dropped):
#: one whole shard's entries fit -- a one-target-after-another read of the same shard still hits (200 entries on the
#: kit's a2 shard: 100 walker chunks x 2 read ends; 160 on the big pack: 80 x 2). One entry of a 10,240-walker shard is
#: 112,640 bytes (``L`` (10240,) float64 = 81,920, ``impossible`` (10240,) bool = 10,240, ``gone`` (2, 10240) bool =
#: 20,480), so the bound holds 28,835,840 bytes (27.5 MiB) of a 10,240-walker shard's entries.
_TARGET_FREE_CACHE = {}
_TARGET_FREE_CACHE_MAX = 256


def _tables_digest(tables, arrays=None):
    """The SHA-256 of the target-free inputs of the rung part of a finish: the classes and, per density, its kind, log
    share and its rung tables (``logf``, ``kd``, ``logkd``, ``cD``)."""
    m = hashlib.sha256()
    m.update(np.ascontiguousarray(tables.cls, np.int32).tobytes())
    tb = _table_arrays(tables) if arrays is None else arrays
    m.update(_json_bytes(tb["n_classes"]))
    m.update(np.asarray(tb["log_shares"]).tobytes())
    for d in tb["densities"]:
        m.update(b"o" if d["per_object"] else b"w")
        for name in ("logf", "kd", "logkd", "cD"):
            a = np.asarray(d[name])
            m.update(_json_bytes((a.dtype.str, a.shape)))
            m.update(np.ascontiguousarray(a).reshape(-1))
    return m.digest()


def _horizon_key(tables_digest, stats, h):
    """The cache key of horizon ``h`` of ``stats``: the SHA-256 of the tables' digest and the horizon's block statistics
    (the walker keys, classes, counts and modes), which are all :func:`_finish_target_free` takes beside them."""
    m = hashlib.sha256(tables_digest)
    m.update(np.int64(stats.n_walkers).tobytes())
    for a in (stats.walker, stats.obj, stats.ng[h], stats.n_rows[h], stats.U[h]):
        m.update(np.ascontiguousarray(a).tobytes())
    return m.digest()


def _statistics_digest(stats, h):
    """Hash the horizon's blocks, dropping the empty blocks introduced by decoding a longer horizon."""
    m = hashlib.sha256(np.int64(stats.n_walkers).tobytes())
    present = stats.n_rows[h] > 0
    all_present = present.all()
    for a in (stats.walker, stats.obj, stats.ng[h], stats.n_rows[h], stats.U[h]):
        if not all_present:
            a = a[present]
        m.update(_json_bytes((a.dtype.str, a.shape)))
        m.update(np.ascontiguousarray(a).reshape(-1))
    return m.hexdigest()


def _store_dir(store, shard_sha256):
    if store is None:
        return None
    if not isinstance(shard_sha256, str) or re.fullmatch(r"[a-fA-F0-9]{64}", shard_sha256) is None:
        raise ValueError("weights_store_needs_shard_sha256: expected 64 hex characters")
    if store is True:
        from ..hub import cache_dir
        return Path(cache_dir()) / "target-free"
    return Path(store)


class _StoredHorizon:
    """One validated horizon, or an array buffer for its replacement after the read."""

    def __init__(self, directory, shard_sha256, inputs, last_segment, edges, statistics, n_densities):
        self.edges = edges
        self.inputs = dict(format="finish-target-free/1", code_sha256=_finish_source_digest(),
                           shard_sha256=shard_sha256.lower(), **inputs, last_segment=last_segment, chunk_edges=edges)
        key = hashlib.sha256(_json_bytes(list(self.inputs.items()))).hexdigest()
        self.path = directory / (key + ".npz")
        self.statistics = statistics
        self.hit = False
        self.stale = False
        n = edges[-1]
        layout = (("L", (n,), np.float64), ("impossible", (n,), np.bool_), ("gone", (n_densities, n), np.bool_))
        try:
            with np.load(self.path, allow_pickle=False) as archive:
                record = json.loads(archive["record"].item())
                for name, value in self.inputs.items():
                    if record["inputs"].get(name) != value:
                        raise ValueError(name)
                if record["inputs"] != self.inputs:
                    raise ValueError("inputs")
                if record["statistics_sha256"] != statistics:
                    raise ValueError("statistics_sha256")
                self.arrays = {}
                for name, shape, dtype in layout:
                    array = archive[name]
                    if array.shape != shape or array.dtype != dtype or record["array_sha256"][name] != _array_digest(array):
                        raise ValueError(name)
                    self.arrays[name] = array
            self.hit = True
        except FileNotFoundError:
            pass
        except (OSError, EOFError, ValueError, TypeError, AttributeError, KeyError, NotImplementedError,
                zipfile.BadZipFile, zlib.error) as exc:
            logging.getLogger(__name__).warning("weights_cache_stale: %s: %s", self.path, exc)
            self.stale = True
        if not self.hit:
            self.arrays = {name: np.empty(shape, dtype) for name, shape, dtype in layout}

    def chunk(self, i):
        return tuple(a[..., self.edges[i]:self.edges[i + 1]] for a in self.arrays.values())

    def write(self):
        if self.hit:
            return
        record = dict(inputs=self.inputs, statistics_sha256=self.statistics,
                      array_sha256={name: _array_digest(a) for name, a in self.arrays.items()})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False)
        try:
            with tmp:
                np.savez(tmp, record=_json_bytes(record), **self.arrays)
            os.replace(tmp.name, self.path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def finish_log_weights(stats, tables, arrays=None, *, bounds=True, cache=None, store=None, shard_sha256=None):
    """``(log_w, bound, qexp, delta)``, each ``(T, H, n_walkers)``, of the walkers of ``stats`` at the ``T`` targets of
    ``tables``, and ``impossible`` ``(H, n_walkers)``: a walker whose path has zero density under every design (the
    reader's ``weights_reference_path_impossible``; its entries are not numbers of the read). The caller raises
    (:func:`check_possible`). ``arrays``: :func:`_table_arrays` of ``tables``, where the caller holds them.

    ``bounds``: False computes no bound, ``qexp`` or ``delta`` (NaN in their place): no signal read uses them, and the
    target's own part of the finish is all a read of ``log_w`` needs. ``cache``: the in-memory cache of the target-free
    part of each horizon (:func:`_finish_target_free`): None the shared cache (:data:`_TARGET_FREE_CACHE`), a dict, or
    False for none. A horizon whose statistics and rung tables the cache already holds reuses the cached arrays (bit for
    bit the same computation); otherwise they are computed and stored (the shared cache is bounded to
    :data:`_TARGET_FREE_CACHE_MAX` entries, the oldest dropped). For a direct call, ``store`` keeps this single chunk
    across processes, with horizons numbered by their index in ``stats``. It requires the shard's ``shard_sha256``
    and works independently of ``cache``."""
    tb = _table_arrays(tables) if arrays is None else arrays
    directory = _store_dir(store, shard_sha256)
    tdig = _tables_digest(tables, tb) if cache is not False or directory is not None else None
    stored = ()
    if directory is not None:
        inputs = dict(tables._table_inputs or {}, target_free_tables_sha256=tdig.hex())
        stored = tuple(_StoredHorizon(directory, shard_sha256, inputs, h, [0, stats.n_walkers],
                                     [_statistics_digest(stats, h)], len(tb["densities"]))
                       for h in range(stats.ng.shape[0]))
    result = _finish_chunk(stats, tables, tb, bounds, cache, tdig, stored, 0)
    for entry in stored:
        entry.write()
    return result


def _finish_chunk(stats, tables, tb, bounds, cache, tdig, stored, c):
    walker = stats.walker.astype(np.int64)
    cls = tables.cls[stats.obj].astype(np.int64)
    site = tables.site[:, stats.obj].astype(np.int64)
    use = _TARGET_FREE_CACHE if cache is None else cache
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):       # -inf and inf are values here, as in the reader
        out = []
        for h in range(stats.ng.shape[0]):
            entry = stored[h] if stored else None
            key = _horizon_key(tdig, stats, h) if cache is not False else None
            tf = use.get(key) if key is not None and not (entry and entry.stale) else None
            if tf is None and (key is not None or entry is not None):
                if entry is not None and entry.hit:
                    tf = entry.chunk(c)
                else:
                    tf = _finish_target_free(_NumpyOps, stats.n_walkers, walker, cls, stats.ng[h], stats.n_rows[h], stats.U[h],
                                             stats.n_rows[h] > 0, tb)
                if key is not None:
                    if len(use) >= _TARGET_FREE_CACHE_MAX:
                        use.pop(next(iter(use)), None)
                    use[key] = tf
            if entry is not None and not entry.hit:
                for dest, array in zip(entry.chunk(c), tf):
                    dest[...] = array
            out.append(_finish_core(_NumpyOps, stats.n_walkers, walker, cls, site, stats.ng[h], stats.n_rows[h], stats.U[h],
                                    stats.n_rows[h] > 0, tb, bounds=bounds, target_free=tf))
        return tuple(np.stack([o[j] for o in out], 1) for j in range(4)) + (np.stack([o[4] for o in out]),)


def check_possible(impossible):
    """Raise the reader's refusal where a walker's path has zero density under every design."""
    if np.any(impossible):
        raise rd.WeightsRefusal("weights_reference_path_impossible",
                                f"{int(np.sum(np.any(impossible, 0)))} walkers' paths have zero density under every design")


# ---------------------------------------------------------------------------------------------------------------------
# the variance factor
# ---------------------------------------------------------------------------------------------------------------------

#: the counts ``N < POISSON_L`` of the one-group Poisson sum formed for every block (the reader's first length); a block
#: whose sum has not converged there is summed by the reader's own function, which goes on to longer sums
POISSON_L = 64


def mixture_log_pmf(a_rungs, fractions):
    """``log sum_k f_k Poisson(N; a_k)`` for ``N < POISSON_L``, ``(B, POISSON_L)``: the denominator of the one-group
    form (1) of each block, ``a_rungs`` ``(B, K)`` its loads at the rungs. TARGET-FREE: formed once for every target.
    The operations are those of :func:`~dmipy_replay.replay.weights.reader.poisson_mixture_second_moment` at its first
    length, row for row."""
    ak = np.asarray(a_rungs, np.float64)
    B, K = ak.shape
    L = POISSON_L
    n = np.arange(L)
    log_fact = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, L)))])
    lf = rd._log_fractions(np.asarray(fractions, np.float64))[:, None, None]
    out = np.empty((B, L))
    rb = max(1, min(4096, rd.POISSON_BATCH_ELEMENTS // (K * L)))
    for lo in range(0, B, rb):
        lm = rd._log_poisson(n, np.ascontiguousarray(ak[lo:lo + rb].T), log_fact) + lf                # (K, r, L)
        mx = np.max(lm, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            shift = np.where(np.isfinite(mx), mx, 0.0)
            out[lo:lo + rb] = np.where(np.isfinite(mx), mx + np.log(np.sum(rd._exp_shifted(lm, shift), 0)), -np.inf)
    return out


def second_moment_from_mixture(a_target, lmix):
    """``(H, converged)`` per block: ``H = sum_{N < POISSON_L} Poisson(N; a')^2 / mixture(N)`` from the block's
    :func:`mixture_log_pmf` ``lmix`` and the target's load ``a_target`` ``(B,)``, and whether the sum has converged by the
    reader's rule (the last term below ``1e-13`` of the largest, and falling). Where it has, ``H`` is the number
    :func:`~dmipy_replay.replay.weights.reader.poisson_mixture_second_moment` returns for the block's loads; where it
    has not (a longer sum, or a sum that is infinite), the entry is not the sum and the caller takes the reader's."""
    at = np.asarray(a_target, np.float64)
    L = lmix.shape[1]
    n = np.arange(L)
    log_fact = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, L)))])
    lt = rd._log_poisson(n, at, log_fact)
    with np.errstate(invalid="ignore", divide="ignore"):
        term = np.where(np.isfinite(lt), 2.0 * lt - lmix, -np.inf)
    term = np.where(np.isposinf(term), np.inf, term)
    tmx = np.max(term, 1)
    fin = np.isfinite(tmx)
    tot = np.full(len(at), np.inf)
    tot[fin] = np.exp(tmx[fin]) * np.sum(rd._exp_shifted(term[fin], tmx[fin][:, None]), 1)
    last = np.where(fin, np.exp(term[:, -1] - np.where(fin, tmx, 0.0)), 1.0)
    prev = np.where(fin, np.exp(term[:, -2] - np.where(fin, tmx, 0.0)), 1.0)
    return tot, fin & (last < 1e-13) & (last <= prev)


def finish_second_moments(stats, tables):
    """``(logv, info)``: ``logv`` ``(D, T, H, n_walkers)`` per design of the variance factor
    (:func:`~dmipy_replay.replay.weights.reader.canonical_designs`), target and horizon, each walker's log factor, as
    :class:`~dmipy_replay.replay.weights.reader.VFactor` holds it (``logv``). The blocks' compensators are formed from
    ``UV_b`` (``a' = t c'(t) . UV_b``, ``a_k = kd c'(kd) . UV_b``: the rungs' are target-free).

    * A design per (walker, object): with a target constant in time (what :func:`build_tables` holds), every block is
      ONE group, its factor the one-group form (1), whose denominator (:func:`mixture_log_pmf`) is target-free and formed
      once for the ``T`` targets; each target then costs ``POISSON_L`` terms per block
      (:func:`second_moment_from_mixture`). A block not converged at ``POISSON_L`` is summed by the reader's function.
    * A design per walker: one block holding a group per distinct target value, so the forms (2) and (3) and their
      denominators depend on the target; the blocks' loads go to the reader's own
      :func:`~dmipy_replay.replay.weights.reader.block_terms`, one row per block, target by target.

    A pack of one rung (:attr:`FinishTables.one_rung`) has the single-rung predictor, as the reader has: ``logv`` is its
    log, additive over the blocks' ``(t / kr - 1)^2 kr c'(kr) . U_b`` (every row's; refused by the reader's name
    ``weights_reference_zero_for_ratio`` where ``kr = 0``).

    ``info``: ``form1_blocks`` the (block, target, horizon) factors of the first kind and ``form1_reader`` those of
    them left to the reader's function."""
    n = stats.n_walkers
    T, H = tables.n_targets, stats.ng.shape[0]
    nu, UV = stats.used()
    out = np.zeros((len(tables.vdesigns), T, H, n))
    info = dict(form1_blocks=0, form1_reader=0)
    if tables.one_rung:
        # one rung: the single-rung predictor exp(sum (t / kr - 1)^2 A(kr)) over EVERY row, its log additive over blocks
        v = tables.vdesigns[0]
        w, cls = stats.walker.astype(np.int64), tables.cls[stats.obj]
        kr = v.kd[cls, 0]
        for h in range(H):
            live = stats.n_rows[h] > 0
            if np.any(kr[live] <= 0):
                raise rd.WeightsRefusal("weights_reference_zero_for_ratio")
            A = kr * np.sum(v.slope[cls, 0] * stats.U[h], -1)
            for i in range(T):
                with np.errstate(divide="ignore", invalid="ignore"):
                    x = np.where(live, (tables.t[i, tables.site[i, stats.obj]] / kr - 1.0) ** 2 * A, 0.0)
                out[0, i, h] = np.bincount(w, x, n)
        return out, info
    for h in range(H):
        use = nu[h] > 0
        w, obj, U = stats.walker[use].astype(np.int64), stats.obj[use], UV[h][use]
        uc, cell = np.unique(obj, return_inverse=True)
        cell = cell.reshape(-1)
        cls = tables.cls[obj]
        s = tables.site[:, obj]
        a_t = [tables.t[i, s[i]] * np.sum(tables.slopeN[i, s[i]] * U, -1) for i in range(T)]
        for d, v in enumerate(tables.vdesigns):
            a_k = v.kd[cls] * np.sum(v.slope[cls] * U[:, None, :], -1)                    # (B, K), target-free
            if v.kind == "walker_object":
                lmix = mixture_log_pmf(a_k, v.f)
                for i in range(T):
                    Hb, ok = second_moment_from_mixture(a_t[i], lmix)
                    if not ok.all():
                        Hb[~ok] = rd.poisson_mixture_second_moment(a_t[i][~ok], a_k[~ok], v.f)
                    with np.errstate(divide="ignore"):
                        np.add.at(out[d, i, h], w, np.log(Hb))
                    info["form1_blocks"] += len(w)
                    info["form1_reader"] += int(np.sum(~ok))
            else:
                for i in range(T):
                    out[d, i, h], _ = rd.block_terms(w, n, cell, a_t[i], a_k, tables.t[i, tables.site[i, uc]], v.f,
                                                     np.zeros(len(uc), np.int64))
    return out, info


def second_moments(logv, tables):
    """``v_w`` ``(T, H, n_walkers)``: each walker's predicted second moment, the designs' factors combined at the pack's
    shares (:func:`~dmipy_replay.replay.weights.reader.pooled_log_second_moment`; one rung: its own)."""
    with np.errstate(over="ignore"):
        if tables.one_rung:
            return np.exp(logv[0])
        return np.exp(rd.pooled_log_second_moment(logv, [v.share for v in tables.vdesigns]))


# ---------------------------------------------------------------------------------------------------------------------
# a read of a column, chunk by chunk
# ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class FinishedRead:
    """The finish of a column at ``T`` targets and ``H`` durations: ``log_w``, ``bound``, ``qexp``, ``delta`` and ``v_w``
    (each walker's predicted second moment) ``(T, H, n_walkers)``; ``level`` the level read; ``seconds`` the time spent
    in the tables, the decode, the reduction, the log weights' finish and the variance factor's; ``info`` the counts of
    the variance factor's finish and the statistics' bytes, blocks and rows. :func:`read_horizons` also reports
    ``tables_key`` (the disk key or None) and ``tables_source`` ("memory", "disk" or "built")."""
    log_w: np.ndarray
    bound: np.ndarray
    qexp: np.ndarray
    delta: np.ndarray
    v_w: np.ndarray
    level: str
    seconds: dict
    info: dict


def _target_level(column, targets, segments, reference):
    levels = [column._resolved_layout(t, segments, reference)[0].level for t in targets]
    if len(set(levels)) != 1:
        raise FinishRefusal("finish_targets_at_different_levels", f"{levels}")
    return levels[0]


def read_horizons(column, targets, durations_s, *, variance=True, reference=None, bounds=True, cache=None,
                  store=None, shard_sha256=None, tables_store=None):
    """:class:`FinishedRead` of the :class:`~dmipy_replay.replay.weights.read.WeightsColumn` ``column`` at the targets
    ``targets`` (each a table as :meth:`~dmipy_replay.replay.weights.read.WeightsColumn.read_horizons` takes it) and
    the strictly increasing ``durations_s``: the column decoded ONCE, one walker chunk at a time, each chunk reduced
    (:func:`reduce_rows`) and finished for every target. The level is the one the reader takes for each target
    (refused by name, ``finish_targets_at_different_levels``, where the targets do not share it); the reader's refusals of
    the header, the level and the horizon are the reader's own. ``variance``: True the fixed-shape kernels of
    :mod:`~dmipy_replay.replay.weights.finish_variance` in NumPy, a kernels object (its ``JaxKernels()``) the same
    jitted, ``"reader"`` the reader's own Poisson forms on the blocks' loads (:func:`finish_second_moments`), False
    leaves ``v_w`` NaN. With ``reference``, use that compatible layout header's designs and shares for the finish and
    the column's own header for decoding. ``bounds``: False computes no truncation bound, quantisation exponent or
    rounding interval (NaN in their place; no signal read uses them). ``cache``: the in-memory cache of the target-free
    part of the finish (the reference mixture's log density per walker and read end, :func:`finish_log_weights`): None
    the shared cache, a dict, or False for none; a shard's read end is finished target-free once and reused at every
    later call with the same statistics. ``store`` is an optional directory (True uses the replay cache's
    ``target-free`` directory) with one file per shard and horizon. Supply the shard file's ``shard_sha256`` when
    using it. ``tables_store`` separately keeps the FINISH tables across processes, as in :func:`build_tables`."""
    import time
    t0 = time.perf_counter()
    directory = _store_dir(store, shard_sha256)
    d = np.asarray(durations_s, np.float64)
    if d.ndim != 1 or d.size < 1 or np.any(np.diff(d) <= 0):
        raise ValueError("durations_s: a strictly increasing 1-D list of read durations")
    bands, segs = column._reach(d[-1])
    ref = column._read_reference(reference)
    level = _target_level(column, targets, segs, ref)
    needs = tuple(column._needs(level, x) for x in d)
    tables, tables_key, tables_source = _resolve_tables(ref, level, targets, bands, cache=cache, tables_store=tables_store)
    persisted = None if directory is None else (directory, shard_sha256)
    read = _read_with_tables(column, needs, tables, variance=variance, started=t0, bounds=bounds, cache=cache,
                             persisted=persisted)
    read.info.update(tables_key=tables_key, tables_source=tables_source)
    return read


def _read_with_tables(column, needs, tables, *, variance=True, started=None, bounds=True, cache=None, persisted=None):
    """Finish a column with the tables prepared for its layout and horizons."""
    import time
    from . import column as col_mod
    t0 = time.perf_counter() if started is None else started
    level = needs[-1].level
    n = column.n_walkers
    whole = check_header(column.encoded.header)
    arrays = _table_arrays(tables)
    tdig = _tables_digest(tables, arrays) if cache is not False else None
    sec = dict(tables=time.perf_counter() - t0, decode=0.0, reduce=0.0, log_weights=0.0, variance=0.0)
    edges = [int(edge) for edge in col_mod.walker_chunks(whole["n_walkers"], whole["chunk_walkers"]) if edge < n] + [n]
    T, H = tables.n_targets, len(needs)
    lw, bd, qe, dl = (np.empty((T, H, n)) for _ in range(4))
    logv = np.full((len(tables.vdesigns), T, H, n), np.nan)
    impossible = np.zeros((H, n), bool)
    info = dict(bytes=0, blocks=np.zeros((H, n), np.int64), rows=np.zeros((H, n), np.int64))
    if variance not in (True, False, "reader") and not hasattr(variance, "one"):
        raise ValueError("variance: True (the fixed-shape kernels in NumPy), kernels (finish_variance.JaxKernels()), "
                         "'reader' (the reader's Poisson forms on the blocks' loads) or False")
    def decode():
        for c, (first, last) in enumerate(zip(edges, edges[1:])):
            a = time.perf_counter()
            chunk = col_mod.chunk_column(whole, column.encoded.streams, level, needs[-1].segments, c, last - first)
            b = time.perf_counter()
            ends = [int(np.searchsorted(chunk.seg, nd.segments[-1], side="right")) for nd in needs]
            st = reduce_rows(chunk, ends, whole["n_objects"])
            for h, end in enumerate(ends):
                info["rows"][h, first:last] = np.bincount(chunk.walker[:end], minlength=last - first)
                info["blocks"][h, first:last] = np.bincount(st.walker[st.n_rows[h] > 0], minlength=last - first)
            info["bytes"] += st.nbytes
            sec["decode"] += b - a
            sec["reduce"] += time.perf_counter() - b
            yield st

    chunks = decode()
    stored = ()
    if persisted is not None:
        # Validate all of a horizon's statistics before using any of its stored arrays.
        chunks = list(chunks)
        a = time.perf_counter()
        directory, shard_sha256 = persisted
        stored = tuple(_StoredHorizon(directory, shard_sha256, dict(tables._table_inputs, bands=list(nd.bands)),
                                     nd.segments[-1], edges, [_statistics_digest(st, h) for st in chunks],
                                     len(tables.densities))
                       for h, nd in enumerate(needs))
        sec["store_read"] = time.perf_counter() - a
        info["store_hits"] = sum(entry.hit for entry in stored)
        info["store_misses"] = len(stored) - info["store_hits"]
    for c, st in enumerate(chunks):
        first, last = edges[c:c + 2]
        e = time.perf_counter()
        (lw[:, :, first:last], bd[:, :, first:last], qe[:, :, first:last], dl[:, :, first:last],
         impossible[:, first:last]) = _finish_chunk(st, tables, arrays, bounds, cache, tdig, stored, c)
        f = time.perf_counter()
        if isinstance(variance, str):                              # "reader": the reader's own Poisson forms on the loads
            logv[:, :, :, first:last], got = finish_second_moments(st, tables)
        elif variance:
            from . import finish_variance as fv
            logv[:, :, :, first:last], _, got = fv.finish_second_moments(st, tables, None if variance is True else variance)
        else:
            got = {}
        for key, x in got.items():
            info[key] = info.get(key, 0) + x
        g = time.perf_counter()
        sec["log_weights"] += f - e
        sec["variance"] += g - f
    if stored:
        a = time.perf_counter()
        for entry in stored:
            entry.write()
        sec["store_write"] = time.perf_counter() - a
    check_possible(impossible)
    return FinishedRead(lw, bd, qe, dl, second_moments(logv, tables), level, sec, info)


# ---------------------------------------------------------------------------------------------------------------------
# the jitted finish of the log weights
# ---------------------------------------------------------------------------------------------------------------------

def pad_statistics(stats, tables, h, capacity, n_walkers=None):
    """Horizon ``h`` of ``stats`` as the fixed-shape arrays of :func:`jax_finish`, padded to ``capacity`` blocks:
    ``(walker, cls, site (T, capacity), ng, n_rows, U, present)``. A padding block is not ``present`` and its walker is
    ``n_walkers`` (default: the statistics'), the segment the finish drops."""
    B = len(stats.walker)
    if B > capacity:
        raise ValueError(f"{B} blocks do not fit the capacity {capacity}")
    n = stats.n_walkers if n_walkers is None else int(n_walkers)
    pad = capacity - B

    def fill(x, value=0):
        return np.concatenate([x, np.full((pad,) + x.shape[1:], value, x.dtype)])
    return (fill(stats.walker.astype(np.int32), n), fill(tables.cls[stats.obj].astype(np.int32)),
            np.concatenate([tables.site[:, stats.obj], np.zeros((tables.n_targets, pad), np.int32)], 1).astype(np.int32),
            fill(stats.ng[h].astype(np.int32)), fill(stats.n_rows[h].astype(np.int32)), fill(stats.U[h]),
            fill(stats.n_rows[h] > 0, False))


def jax_finish(tables, n_walkers):
    """``f(walker, cls, site, ng, n_rows, U, present) -> (log_w, bound, qexp, delta (T, n_walkers), impossible
    (n_walkers,))``: :func:`finish_log_weights` of one horizon under ``jax.jit``, float64, on the padded arrays of
    :func:`pad_statistics` (one compilation per capacity). The tables are arguments of the compiled function, not
    constants in it. ``f`` enables float64 for its call and restores the setting."""
    import jax
    import jax.numpy as jnp

    class ops:
        xp = jnp

        @staticmethod
        def segsum(x, idx, n):
            return jax.ops.segment_sum(x, idx, num_segments=n)
    static = _table_arrays(tables, lambda x: None)
    host = _table_arrays(tables)

    def leaves(tb):
        return ([tb["logt"], tb["cN"], tb["log_shares"]]
                + [d[k] for d in tb["densities"] for k in sorted(d) if k != "per_object"])

    def rebuild(arr):
        keys = [k for k in sorted(static["densities"][0]) if k != "per_object"]
        it = iter(arr[3:])
        dens = [dict({k: next(it) for k in keys}, per_object=d["per_object"]) for d in static["densities"]]
        return dict(n_classes=static["n_classes"], step0=static["step0"], logt=arr[0], cN=arr[1], log_shares=arr[2],
                    densities=dens)

    @jax.jit
    def core(arr, walker, cls, site, ng, n_rows, U, present):
        return _finish_core(ops, int(n_walkers), walker, cls, site, ng, n_rows, U, present, rebuild(arr))
    held = {}

    def f(*args):
        was = bool(jax.config.read("jax_enable_x64"))
        jax.config.update("jax_enable_x64", True)
        try:
            if "arr" not in held:
                held["arr"] = [jnp.asarray(x) for x in leaves(host)]
            return tuple(np.asarray(x) for x in core(held["arr"], *(jnp.asarray(a) for a in args)))
        finally:
            jax.config.update("jax_enable_x64", was)
    return f


# ---------------------------------------------------------------------------------------------------------------------
# the derived bounds of the difference to the reader (the same sums in another order)
# ---------------------------------------------------------------------------------------------------------------------

def reorder_bounds(stats, abs_stats, tables, rows_per_walker):
    """Per target, horizon and walker, the bound ``2 (n - 1) u S`` on the difference between this finish and the reader
    for the outputs that are the same sum in another order (``u = 2^-53``):

    * ``log_w``: the reader adds, per rung, the rows' ``ng log(t / kd) + sum_j (c_j(kd) - c_j(t)) U_j`` and takes
      log-sum-exps (1-Lipschitz in the largest change of an entry); the finish adds ``NG log t``, ``NG log kd``, ``c(t) .
      U`` and ``c(kd) . U`` of the blocks. ``S`` is the sum of the absolute values of those summands, the rung part at
      its largest over the rungs, ``NG`` once more for the quotient inside the logarithm (an error ``u`` of the quotient
      moves its log by ``u``), and the log-sum-exps' own terms (``|L|``, ``|log s_d|`` and 1 per density and block);
      ``n`` their number, ``rows (2 + 2 M) + 2 K + 2 D + 2``.
    * ``bound``, ``qexp``, ``delta``: sums of non-negative terms (``(U_r0 + step_0) tail`` per row against ``(U_b0 + n_b
      step_0) tail`` per block; ``qe`` per row against ``n_b qe``): ``S`` is the value and ``n`` twice the rows plus 2,
      so these are relative bounds ``2 (2 rows + 1) u``, returned as ``rel`` ``(H, n_walkers)``.

    ``abs_stats``: :func:`absolute_statistics` of the same rows (``S`` takes the rows' ``|U_rj|``, which the blocks' sums
    do not hold). Returns ``(log_w_bound (T, H, n_walkers), rel (H, n_walkers))``. ``rows_per_walker`` ``(H, n_walkers)``."""
    u = 2.0 ** -53
    n = stats.n_walkers
    T, H, M = tables.n_targets, stats.ng.shape[0], tables.n_modes
    w = stats.walker.astype(np.int64)
    cls, site = tables.cls[stats.obj], tables.site[:, stats.obj]
    K = max(len(d.logf) for d in tables.densities)
    D = len(tables.densities)
    out = np.zeros((T, H, n))
    for h in range(H):
        ng, U = stats.ng[h].astype(np.float64), abs_stats.U[h]
        rung = np.zeros(len(w))
        for d in tables.densities:
            lk = np.where(np.isfinite(d.logkd), np.abs(d.logkd), 0.0).max(1)[cls]
            rung = np.maximum(rung, ng * lk + np.sum(np.abs(d.cD).max(1)[cls] * U, -1) + np.abs(d.logf).max() + 1.0)
        base = np.bincount(w, rung + ng, n) + sum(abs(d.log_share) + 1.0 for d in tables.densities)
        for i in range(T):
            lt = np.where(np.isfinite(tables.logt[i, site[i]]), np.abs(tables.logt[i, site[i]]), 0.0)
            S = base + np.bincount(w, ng * lt + np.sum(np.abs(tables.cN[i, site[i]]) * U, -1), n)
            terms = rows_per_walker[h] * (2 + 2 * M) + 2 * K + 2 * D + 2
            out[i, h] = 2.0 * (terms - 1) * u * S
    return out, 2.0 * (2.0 * np.asarray(rows_per_walker, np.float64) + 1.0) * u


def absolute_statistics(col, ends, n_objects):
    """:func:`reduce_rows` of ``col`` with every mode replaced by its absolute value: the blocks' ``sum_r |U_rj|``, what
    the derived bounds (:func:`reorder_bounds`, :func:`second_moment_bounds`) take for ``sum |x_i|``."""
    from dataclasses import replace
    return reduce_rows(replace(col, U=np.abs(col.U)), ends, n_objects)


def second_moment_bounds(stats, abs_stats, tables, rows_per_walker):
    """Per design, target, horizon and walker, a bound on the difference of ``logv`` between
    :func:`finish_second_moments` and the reader. The two routes call the same Poisson forms on loads that differ in
    substance in one respect only: a load is ``k c'(k) . (sum_r U_r)`` here and ``sum_r k c'(k) . U_r`` in the reader, the
    same ``n = rows x M`` products in another order, so each load moves by at most ``da = 2 (n - 1) u sum |x_i|``, a
    relative ``eps = da / a``. That moves ``log Poisson(N; a) = N log a - a - log N!`` by at most ``(N + a) eps`` (to first
    order in ``eps``), and every form is a log-sum-exp (1-Lipschitz in the largest change of an entry) of such terms over
    counts ``N < L``:

    * (1) one group: ``2 log P'(N) - log sum_k f_k P_k(N)`` moves by ``<= (3 L + 2 a' + max_k a_k) eps``;
    * (2) the joint sum: the same per group, added over the block's groups;
    * (3) the shared node: ``2 log P' - 2 log W + log sum_k f_k P_k s_k^n``, ``s_k = T_k Lambda_k / A'^2`` moving by ``6
      eps`` relative, moves by ``<= (11 L + 2 A' + 3 max_k Lambda_k) eps``.

    The bound returned is the largest of these with ``L`` the longest sum the forms take
    (:data:`~dmipy_replay.replay.weights.reader.POISSON_N_CAP`), ``eps`` the largest over the walker's used blocks, rungs
    and the target, times the walker's used blocks: generous by the factor ``L / (the sum's own length)``. It does not
    cover a sum that converges at another length in one route than in the other (a term of relative size ``1e-13``
    moved across the threshold) or a joint sum (2) left to the form (3) in one route only; either would show as a
    difference outside this bound."""
    u = 2.0 ** -53
    n = stats.n_walkers
    T, H, M = tables.n_targets, stats.ng.shape[0], tables.n_modes
    nu, UV = stats.used()
    _, aU = abs_stats.used()
    out = np.zeros((len(tables.vdesigns), T, H, n))
    for h in range(H):
        use = nu[h] > 0
        w, obj, U, A = stats.walker[use].astype(np.int64), stats.obj[use], UV[h][use], aU[h][use]
        cls = tables.cls[obj]
        nb = np.bincount(w, minlength=n)
        terms = 2.0 * np.maximum(np.asarray(rows_per_walker[h], np.float64) * M, 1.0) * u

        def worst(x, idx):
            m = np.zeros(n)
            np.maximum.at(m, idx, x)
            return m
        for d, v in enumerate(tables.vdesigns):
            a_k = v.kd[cls] * np.sum(v.slope[cls] * U[:, None, :], -1)
            s_k = v.kd[cls] * np.sum(np.abs(v.slope[cls]) * A[:, None, :], -1)
            with np.errstate(divide="ignore", invalid="ignore"):
                eps_k = np.where(s_k > 0, s_k / np.abs(a_k), 0.0).max(1)
            lam = np.max(_NumpyOps.segsum(np.abs(a_k), w, n), 1) if len(w) else np.zeros(n)
            for i in range(T):
                st = tables.site[i, obj]
                a_t = tables.t[i, st] * np.sum(tables.slopeN[i, st] * U, -1)
                s_t = tables.t[i, st] * np.sum(np.abs(tables.slopeN[i, st]) * A, -1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    eps = np.maximum(eps_k, np.where(s_t > 0, s_t / np.abs(a_t), 0.0))
                out[d, i, h] = nb * (11.0 * rd.POISSON_N_CAP + 2.0 * np.bincount(w, np.abs(a_t), n) + 3.0 * lam) \
                    * terms * worst(eps, w)
    return out
