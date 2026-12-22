"""A pack's host positions and field stored with SUBTRACTIVE dither (``host_dither/1``), and its linked field channels
(``linked_channels/1``): the reader's side.

**The dither.** A writer may store the position bands (``compression.dither``) and the field modes
(``compression.channels.susc_field_basis.dither``) as ``q = rint(c / step + u)`` instead of rounding to nearest, with
``u`` uniform on ``[-1/2, 1/2)`` from a counter-based stream. The reader regenerates ``u`` from the record and decodes
``(q - u) step``. The error is then uniform on ``[-step/2, step/2]`` and independent of the value. A reader that skipped
``u`` would read a plausible number with an error of variance up to ``step^2 / 4``, so this reader never reads such a
pack without the subtraction.

**The stream** (:data:`STREAM` at :data:`INDEX`) is the surface pool's construction
(:func:`~dmipy_replay.replay.surface_read.surface_dither`): ``u = (splitmix64(splitmix64(seed) ^ index) >> 11) 2^-53
- 1/2`` at ``index = (walker * n_ch + channel) * K + mode``, ``walker`` the walker's index in its walk, ``channel`` the
stored channel (the field) or the stored axis (the positions), ``K`` the stored modes or bands. The record's ``runs``
``[[seed, first_walker, count], ...]`` give each row's stream seed and walker index, in row order (a merged pack carries
one run per shard). A later storage window ``w`` takes ``splitmix64(splitmix64(seed) ^ splitmix64(w))`` (:data:`SEED_RULE`).

**Where it is read.** A pack's tensors carry, per window, one row key per walker (:data:`POSITION_KEY`,
:data:`FIELD_KEY`: ``(n, 2)`` uint64, the row's stream seed for that window and its walker index; :func:`attach_keys`).
They are walker-leading, so a walker slice (:func:`~dmipy_replay.replay.compression.walker_rows`) and a window
(``s{i}/`` tensors) carry their own rows' keys, and the regenerated dither of any slice, window or window prefix is the
whole pack's. The two decoders that undo the containers subtract it:
:func:`~dmipy_replay.replay.compression.read_position_coeffs` and :func:`~dmipy_replay.replay.field.susc_path_coeffs`.

**The attenuation.** A read that averages ``exp(i phi)`` over walkers of decoded coefficients sees the true phase factor
times ``A_w = prod sinc(w step / 2)`` over the dithered values it reads (:mod:`~dmipy_replay.replay.dither`), ``w`` the
read's weight of each value. The read divides by ``A_w`` (:func:`~dmipy_replay.replay.dither.correct`), and refuses it by
name below :data:`~dmipy_replay.replay.dither.ATTENUATION_FLOOR` (``dither_attenuation_too_strong``). Only a route that
divides by ``A_w`` may decode a dithered pack (:func:`serving`): :meth:`~dmipy_replay.replay.replay.ReplayPack.replay`
at one pose, :meth:`~dmipy_replay.replay.replay.ReplayPack.walker_signals` without the RF-aware route,
:meth:`~dmipy_replay.replay.replay.ReplayPack.replay_g_law_voxels`, the plan, and the decode-only reads of this module
(:func:`decode_positions`, :func:`decode_position_coeffs`, :func:`decode_field`).
Columnar images use the same walker signal read after resolving their rows to source shards.

**Linked channels.** A field descriptor may store ``iso_P_{xx,yy,xy}`` alone and declare
``aniso_G_{xx,yy,xy} = -1/6`` times the same-index source (``linked``; the factor an exact rational string). The decoded
linked channel is the factor times its DECODED source, after the source's dither is subtracted, in
:func:`~dmipy_replay.replay.field.susc_path_coeffs`, the one expansion point. A linked channel carries its source's
dither ``f`` times, so the attenuation weighs the source with the effective weight ``W_src + f W_link``
(:func:`effective_weights`). A declaration of any other pair or factor is refused by name (``linked_channel_invalid``).
"""
from __future__ import annotations

import contextvars
from contextlib import contextmanager
from fractions import Fraction
from hashlib import sha256

import numpy as np

__all__ = ["FEATURE_HOST_DITHER", "FEATURE_LINKED_CHANNELS", "FIELD_KEY", "POSITION_KEY", "REFUSALS",
           "HostCodingRefusal", "attach_keys", "decode_field", "decode_position_coeffs", "decode_positions",
           "effective_weights", "field_attenuation", "linked_pairs", "position_attenuation", "serving"]

#: the feature of a pack whose host positions or field are stored with subtractive dither
FEATURE_HOST_DITHER = "host_dither/1"
#: the feature of a pack whose field descriptor declares a linked channel
FEATURE_LINKED_CHANNELS = "linked_channels/1"

#: the dither's kind: the surface pool's construction
KIND = "subtractive_uniform_splitmix64"
#: the stream label of the field and of the positions: each record states its own
FIELD_LABEL = "host_field"
POSITION_LABEL = "host_pos"
#: the index of a stored value in its stream, as a record states it
INDEX = "((walker * n_ch + channel) * K + mode)"
#: the stream at that index, as a record states it
STREAM = "(splitmix64(splitmix64(seed) ^ index) >> 11) * 2^-53 - 1/2"
#: how a label's stream seed follows from the walk's seed and the storage window, as a record states it
SEED_RULE = ("seed = splitmix64(splitmix64(walk_seed) ^ label_key) for storage window 0, label_key the first 8 bytes "
             "of sha256(label) read little-endian; window w > 0: splitmix64(splitmix64(seed_0) ^ splitmix64(w))")

#: the pairs a field descriptor may link, ``(linked channel, source)``: the same index, read with :data:`LINK_FACTOR`
LINKED_PAIRS = (("aniso_G_xx", "iso_P_xx"), ("aniso_G_yy", "iso_P_yy"), ("aniso_G_xy", "iso_P_xy"))
#: the factor of every linked pair: ``c_link = LINK_FACTOR c_src``
LINK_FACTOR = Fraction(-1, 6)
#: the rule of the writer's check of a link, on the float coefficients (``linked_check.rule``)
LINK_RULE = "float/1"

#: the row key of the position bands' dither: ``(n, 2)`` uint64, the stream seed of the row's window and its walker
POSITION_KEY = "pos_dither_key"
#: the row key of the field modes' dither, as :data:`POSITION_KEY`
FIELD_KEY = "susc_path_dither_key"

# Columnar views preserve the source counter stride for a prefix of the position bands.
POSITION_STRIDE = "pos_dither_stride"
FIELD_ORIGIN = "susc_path_origin"
FIELD_BLOCK = "susc_path_origin_block"


def field_origin_scales(shard):
    return f"susc_path_origin_{shard}_band_scale"


REFUSALS = {
    "host_coding_field_absent": "the header requires host coding of a field it declares absent",
    "host_dither_record_unknown": "a host dither record this reader does not implement (its kind, label, index, stream "
                                  "or seed rule is not the one host_dither/1 names)",
    "host_dither_runs_invalid": "a host dither record whose runs do not give each of the pack's rows one stream seed "
                                "and walker index",
    "host_dither_route": "a route that does not divide its read by the dither's attenuation decodes a pack stored with "
                         "subtractive dither",
    "linked_channel_invalid": "a linked field channel that is not one of the pairs linked_channels/1 names, at its "
                              "factor, with its check",
}

_M64 = 0xFFFFFFFFFFFFFFFF


class HostCodingRefusal(ValueError):
    """A dithered or linked pack refused by name; ``name`` is a key of :data:`REFUSALS`."""

    def __init__(self, name, detail):
        if name not in REFUSALS:
            raise KeyError(name)
        self.name, self.detail = name, detail
        super().__init__(f"{name}: {detail} ({REFUSALS[name]})")

    def __reduce__(self):
        return type(self), (self.name, self.detail)


# ------------------------------------------------------------------------------------------------------------ records
def _splitmix64(x):
    from .weighted_field import _splitmix64 as m
    return m(np.asarray(x, np.uint64))


def label_key(label):
    """The 64-bit key of a stream label: the first 8 bytes of ``sha256(label)`` read little-endian."""
    return int.from_bytes(sha256(str(label).encode()).digest()[:8], "little")


def window_seeds(seeds, window):
    """The stream seeds of storage window ``window`` from window 0's ``seeds`` (uint64), by :data:`SEED_RULE`."""
    seeds = np.asarray(seeds, np.uint64)
    if int(window) == 0:
        return seeds
    return _splitmix64(_splitmix64(seeds) ^ _splitmix64(np.uint64(int(window))))


def stream(keys, n_ch, K, lo=0, hi=None):
    """The dither ``u`` ``(n, n_ch, hi - lo)`` float64 on ``[-1/2, 1/2)`` of rows whose keys are ``keys`` ``(n, 2)``
    (stream seed, walker index): :data:`STREAM` at :data:`INDEX` with ``K`` the stored modes, for modes ``lo .. hi - 1``."""
    keys = np.asarray(keys, np.uint64).reshape(-1, 2)
    hi = int(K) if hi is None else int(hi)
    w = keys[:, 1][:, None, None]
    c = np.arange(int(n_ch), dtype=np.uint64)[None, :, None]
    k = np.arange(int(lo), hi, dtype=np.uint64)[None, None, :]
    with np.errstate(over="ignore"):
        i = (w * np.uint64(n_ch) + c) * np.uint64(K) + k
    key = _splitmix64(keys[:, 0])[:, None, None]
    return (_splitmix64(i ^ key) >> np.uint64(11)).astype(np.float64) * 2.0 ** -53 - 0.5


def _is_uint64(v):
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool) and 0 <= int(v) <= _M64


def check_record(d, label, where):
    """Refuse, by name, a dither record ``d`` this reader does not implement for the channel of stream ``label``
    (``host_dither_record_unknown``), or whose runs are not ``[[seed, first_walker, count], ...]`` with a 64-bit seed,
    a first walker at least 0 and a count at least 1 (``host_dither_runs_invalid``)."""
    if not isinstance(d, dict):
        raise HostCodingRefusal("host_dither_record_unknown", f"{where}: the record is {type(d).__name__}, not a mapping")
    stated = {k: d.get(k) for k in ("kind", "label", "index", "stream", "seed_rule")}
    want = dict(kind=KIND, label=label, index=INDEX, stream=STREAM, seed_rule=SEED_RULE)
    off = [k for k in want if stated[k] != want[k]]
    if off:
        raise HostCodingRefusal("host_dither_record_unknown",
                                f"{where}: {', '.join(f'{k} = {stated[k]!r}' for k in off)}; host_dither/1 states "
                                f"{', '.join(f'{k} = {want[k]!r}' for k in off)}")
    runs = d.get("runs")
    if not isinstance(runs, list) or not runs or not all(
            isinstance(r, (list, tuple)) and len(r) == 3 and all(_is_uint64(x) for x in r) and int(r[2]) >= 1
            for r in runs):
        raise HostCodingRefusal("host_dither_runs_invalid", f"{where}: runs = {runs!r}")


def row_keys(d, n_rows, window, where):
    """``(n_rows, 2)`` uint64: the stream seed (of storage window ``window``) and walker index of each of a pack's
    ``n_rows`` rows, from its record ``d``'s runs; refused by name unless the runs cover exactly ``n_rows`` rows."""
    runs = d["runs"]
    covered = sum(int(r[2]) for r in runs)
    if covered != int(n_rows):
        raise HostCodingRefusal("host_dither_runs_invalid", f"{where}: the runs cover {covered} rows and the pack holds "
                                f"{int(n_rows)}; a slice of a dithered pack is taken by ReplayPack.walkers, which carries "
                                "its rows' keys")
    seeds = np.concatenate([np.full(int(c), int(s), np.uint64) for s, _, c in runs])
    walkers = np.concatenate([np.arange(int(f), int(f) + int(c), dtype=np.uint64) for _, f, c in runs])
    return np.ascontiguousarray(np.stack([window_seeds(seeds, window), walkers], axis=1))


def _field_meta(meta):
    from .replay import _stored_channel

    channels = (meta.get("compression") or {}).get("channels") or {}
    return _stored_channel(channels, "susc_field_basis")


def refuse_absent_field_requirement(meta, where):
    """Refuse a pack that requires host coding and explicitly declares its field absent."""
    from .replay import _channel_declared_absent

    requires = meta.get("requires") or ()
    for feature in (FEATURE_HOST_DITHER, FEATURE_LINKED_CHANNELS):
        if feature in requires:
            channels = (meta.get("compression") or {}).get("channels") or {}
            if _channel_declared_absent(channels.get("susc_field_basis")):
                raise HostCodingRefusal("host_coding_field_absent", f"{where}: requires {feature} but "
                                        "compression.channels.susc_field_basis is declared absent")


def records(meta):
    """``(positions, field)``: the dither records of a pack's header ``meta`` (each None when that channel is stored
    without dither)."""
    pm = _field_meta(meta) or {}
    return (meta.get("compression") or {}).get("dither"), pm.get("dither")


def has_dither(meta):
    return any(record is not None for record in records(meta)) or bool((_field_meta(meta) or {}).get("origin_dither"))


def shared_records(meta):
    """``{id: record}`` of the header's dither records and linked declaration, the ``memo`` of a deep copy of ``meta``
    that shares them (a window's header: :meth:`~dmipy_replay.replay.replay.ReplayPack.window`). They are read, never
    written, by the reader; sharing them keeps a window's copy of the header as cheap as a pack without them."""
    pm = _field_meta(meta) or {}
    parts = (*records(meta), pm.get("linked"), pm.get("linked_check"))
    return {id(r): r for r in parts if r is not None}


def is_host_coded(meta):
    """Whether a pack's header states a dithered channel or a linked field channel."""
    pos, fld = records(meta)
    return pos is not None or fld is not None or bool((_field_meta(meta) or {}).get("linked"))


# ------------------------------------------------------------------------------------------------------ linked channels
#: the linked declarations this reader has read, by content (a read reads its pack's declaration more than once; an
#: edited declaration is a new content); bounded
_CHECKED: dict[tuple[str, str], tuple[tuple[str, str, float], ...]] = {}
_CHECKED_MAX = 256


def _memo(key, check):
    """``check()``, held under ``key`` (a ``repr`` of what it reads) once it has passed; a refusal is never held."""
    hit = _CHECKED.get(key)
    if hit is None:
        hit = check()
        if len(_CHECKED) >= _CHECKED_MAX:
            _CHECKED.clear()
        _CHECKED[key] = hit
    return hit


def linked_pairs(pm, where="susc_field_basis"):
    """:func:`_linked_pairs`, once per content of the descriptor's ``channels``, ``linked`` and ``linked_check``."""
    if pm.get("linked") is None or pm.get("linked") == []:
        return []
    key = ("linked", repr((pm.get("channels"), pm.get("linked"), pm.get("linked_check"))))
    return list(_memo(key, lambda: tuple(_linked_pairs(pm, where))))


def _linked_pairs(pm, where="susc_field_basis"):
    """``[(channel, source, factor), ...]`` of a field descriptor ``pm``'s ``linked`` entries (empty without any): each
    one of :data:`LINKED_PAIRS` at :data:`LINK_FACTOR` (an exact rational string), its source stored, the linked channel
    not, each channel linked once, and the descriptor's ``linked_check`` the rule :data:`LINK_RULE` with a stated
    deviation within its tolerance. Anything else is refused by name (``linked_channel_invalid``)."""
    linked = pm.get("linked")
    if linked is None or linked == []:
        return []
    if not isinstance(linked, list):
        raise HostCodingRefusal("linked_channel_invalid", f"{where}.linked = {linked!r}: a list of links")
    stored = list(pm.get("channels") or [])
    out, seen = [], set()
    for e in linked:
        if not isinstance(e, dict) or set(e) != {"channel", "source", "factor"}:
            raise HostCodingRefusal("linked_channel_invalid", f"{where}.linked entry {e!r}: channel, source and factor")
        pair = (e["channel"], e["source"])
        try:
            factor = Fraction(e["factor"]) if isinstance(e["factor"], str) else None
        except (ValueError, ZeroDivisionError):
            factor = None
        if pair not in LINKED_PAIRS or factor != LINK_FACTOR:
            raise HostCodingRefusal("linked_channel_invalid", f"{where}.linked declares {e!r}; linked_channels/1 links "
                                    f"{', '.join(f'{c} = {LINK_FACTOR} {s}' for c, s in LINKED_PAIRS)} (the factor "
                                    "an exact rational string)")
        if pair[1] not in stored or pair[0] in stored or pair[0] in seen:
            raise HostCodingRefusal("linked_channel_invalid", f"{where}.linked declares {e!r} beside the stored "
                                    f"channels {stored}: a link reads a stored source into a channel neither stored "
                                    "nor linked twice")
        seen.add(pair[0])
        out.append((pair[0], pair[1], float(LINK_FACTOR)))
    chk = pm.get("linked_check")
    if not isinstance(chk, dict) or chk.get("rule") != LINK_RULE or not _number(chk.get("tol")) \
            or not _number(chk.get("max_abs_dev_over_step")) or float(chk["max_abs_dev_over_step"]) > float(chk["tol"]):
        raise HostCodingRefusal("linked_channel_invalid", f"{where}.linked_check = {chk!r}: the rule {LINK_RULE!r} with "
                                "its measured max_abs_dev_over_step within its tol")
    return out


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and bool(np.isfinite(float(v)))


def expanded_names(stored, pairs, full, iso):
    """The canonical channel list of a decoded field: ``full`` (the twelve) when a stored or linked channel is
    anisotropic, else ``iso`` (the six)."""
    names = list(stored) + [c for c, _, _ in pairs]
    return list(full if any(n.startswith("aniso_G") for n in names) else iso)


def effective_weights(W, names, stored, pairs):
    """The weights of the STORED channels ``stored`` of a linked layout: ``W`` the weights of the channels ``names``
    (``(..., len(names))``), each source taking ``W_src + f W_link`` for each pair ``(channel, source, f)``, since a
    linked channel is ``f`` times its decoded source and carries its dither ``f`` times."""
    W = np.asarray(W, np.float64)
    out = np.stack([W[..., names.index(s)] for s in stored], axis=-1)
    for c, s, f in pairs:
        out[..., stored.index(s)] += f * W[..., names.index(c)]
    return out


# ------------------------------------------------------------------------------------------------------- the row keys
def check_host_coding(meta, where):
    """Refuse, by name, a header whose dither records or linked declaration this reader does not implement: what
    every pack this module reads is checked against when it is opened."""
    pos, fld = records(meta)
    if pos is not None:
        check_record(pos, POSITION_LABEL, f"{where}: compression.dither")
    pm = _field_meta(meta)
    if fld is not None:
        check_record(fld, FIELD_LABEL, f"{where}: compression.channels.susc_field_basis.dither")
    if pm is not None:
        linked_pairs(pm, f"{where}: compression.channels.susc_field_basis")


def _window_prefixes(arrays):
    """The key prefix of every storage window whose tensors ``arrays`` hold, with its index: ``("", 0)`` first."""
    out = [("", 0)]
    for k in arrays:
        head = k.split("/", 1)[0] if "/" in k else None
        if head and head[0] == "s" and head[1:].isdigit() and (f"{head}/", int(head[1:])) not in out:
            out.append((f"{head}/", int(head[1:])))
    return sorted(out, key=lambda p: p[1])


#: set while a pack makes one of its windows from its own checked header (:func:`window_of_checked`)
_WINDOW_OF_CHECKED = contextvars.ContextVar("host_dither_window_of_checked", default=False)


@contextmanager
def window_of_checked():
    """Within it, :func:`attach_keys` does not check the header again: a pack's window
    (:meth:`~dmipy_replay.replay.replay.ReplayPack.window`) is made from a copy of the pack's own header, which was
    checked when the pack was opened, and its arrays carry the pack's row keys. A pack of one window is checked once, at
    open, likewise."""
    token = _WINDOW_OF_CHECKED.set(True)
    try:
        yield
    finally:
        _WINDOW_OF_CHECKED.reset(token)


def attach_keys(arrays, meta, where="the pack"):
    """``arrays`` with the row keys of its dithered channels (:data:`POSITION_KEY`, :data:`FIELD_KEY`), for window 0
    and every later window whose ``s{i}/`` tensors it holds, from the header ``meta``'s records; ``arrays`` itself when
    the header states no dither or the keys are already there (a slice or a window of a pack carries its own). The
    header is checked first (:func:`check_host_coding`), except for a window a checked pack makes of itself
    (:func:`window_of_checked`)."""
    if not is_host_coded(meta):
        return arrays
    if not _WINDOW_OF_CHECKED.get():
        check_host_coding(meta, where)
    pos, fld = records(meta)
    out = None
    for prefix, w in _window_prefixes(arrays):
        for rec, key, rows_of in ((pos, POSITION_KEY, _position_rows), (fld, FIELD_KEY, _field_rows)):
            if rec is None or prefix + key in arrays:
                continue
            n = rows_of(arrays, prefix)
            if n is None:
                continue
            out = dict(arrays) if out is None else out
            out[prefix + key] = row_keys(rec, n, w, f"{where}: window {w}")
    return arrays if out is None else out


def _position_rows(arrays, prefix):
    from .compression import POSITION_AXES
    for ax in POSITION_AXES:
        if prefix + f"{ax}_ends" in arrays:
            return int(np.shape(arrays[prefix + f"{ax}_ends"])[0])
    return None


def _field_rows(arrays, prefix):
    for k, v in arrays.items():
        if k.startswith(prefix + "susc_path_dct") and "/" not in k[len(prefix):]:
            return int(np.shape(v)[0])
    return None


# ------------------------------------------------------------------------------------------------- the decode's route
_SERVING: contextvars.ContextVar[str | None] = contextvars.ContextVar("host_dither_serving", default=None)


@contextmanager
def serving(route):
    """Within this block, the decoders read a dithered pack for ``route``: a route that divides its read by the dither's
    attenuation (or reads no exp(i phi) mean at all)."""
    token = _SERVING.set(str(route))
    try:
        yield
    finally:
        _SERVING.reset(token)


def require_serving(what):
    """Refuse, by name (``host_dither_route``), the decode of the dithered ``what`` outside :func:`serving`."""
    if _SERVING.get() is None:
        raise HostCodingRefusal("host_dither_route", f"{what} of this pack are stored with subtractive dither "
                                f"({FEATURE_HOST_DITHER}), and this route reads them without dividing by the dither's "
                                "attenuation. Use ReplayPack.replay at one pose, ReplayPack.walker_signals without the "
                                "RF-aware route, or ReplayPack.replay_g_law_voxels for the g-law layout")


def subtract(C, keys, steps, blocks, n_ch, K, lo, channel_index):
    """``C`` ``(n, n_sel, hi - lo)`` float64 (``q step``, modes or bands ``lo ..``) less ``u step`` in place, ``u`` the
    rows' dither (:func:`stream`) and ``step`` ``steps`` ``(n_blocks, n_ch, K)`` at each row's block ``blocks`` (None:
    one block); ``channel_index`` the stored channel of each of the ``n_sel`` entries."""
    hi = lo + C.shape[2]
    u = stream(keys, n_ch, K, lo, hi)[:, list(channel_index)]
    s = np.asarray(steps, np.float64)[:, list(channel_index), lo:hi]
    C -= u * (s[0][None] if blocks is None else s[np.asarray(blocks, np.int64)])
    return C


# ------------------------------------------------------------------------------------------------------ the attenuation
def _form(arrays, kind, selection, tensors, make):
    """The :class:`~dmipy_replay.replay.dither.SincForm` ``make()`` of the stored ``tensors``, held in the pack's decoded
    cache (shared by its windows; keyed on ``selection`` and the tensors' identity) so that it is made once per pack and
    pack weights, never per read; made afresh where ``arrays`` carries no cache."""
    cache = getattr(arrays, "decoded", None)
    return make() if cache is None else cache.get(kind, selection, tensors, make)


def field_form(arrays, M, W_eff):
    """The :class:`~dmipy_replay.replay.dither.SincForm` of the field's dithered modes at the stored channels' effective
    weights ``W_eff`` (T per unit coefficient) on the lowest ``M`` modes: ``half_{b,ch,k} = gamma W_eff,ch step_b,ch,k /
    2``, ``v_{b,k} = sum_ch half^2`` (``2 M`` numbers per block). Per pack and field direction (``W_eff``), held in the decoded cache."""
    from dmipy_analytic.constants import GAMMA
    from .dither import sinc_form
    W_eff = np.asarray(W_eff, np.float64)

    def make():
        step = arrays["susc_path_scale"]
        step = (step[None] if np.ndim(step) == 2 else step)[:, :, :M]                      # (n_blocks, n_stored, M)
        return sinc_form(step, GAMMA * W_eff)
    return _form(arrays, "host_dither_field_form", (int(M), W_eff.tobytes()),
                 {"susc_path_scale": arrays["susc_path_scale"]}, make)


def position_form(arrays, K, n_axes):
    """The :class:`~dmipy_replay.replay.dither.SincForm` of the position bands' dither on the lowest ``K`` bands of
    ``n_axes`` axes: ``half_{b,(a,k)} = step_b,a,k / 2``, the read's weight the whole of each term's. Per pack."""
    from .dither import sinc_form

    def make():
        step = np.asarray(arrays["pos_band_scale"])[:, :n_axes, :K]                        # (n_blocks, n_axes, K): a view
        return sinc_form(step.reshape(step.shape[0], -1))
    return _form(arrays, "host_dither_position_form", (int(K), int(n_axes)),
                 {"pos_band_scale": arrays["pos_band_scale"]}, make)


def _blocks(arrays):
    """Each walker's block (the stored ``band_block``), or None where the pack stores one block for every walker."""
    return arrays["band_block"] if "band_block" in arrays else None


def field_block_attenuation(arrays, pm, g, W, names):
    """``(A_b, blocks)``: the attenuation ``A_b`` ``(n_blocks,)`` of a read of the field modes by their subtractive dither
    per block, and each walker's block (None: one block), or None when the field is stored without dither. ``g``
    ``(M,)`` is the read's cosine projection on the lowest ``M`` modes (s^1/2) and ``W`` the weight (T per unit
    coefficient) of each decoded channel ``names`` (the canonical channels): ``prod_ch prod_k sinc(gamma g_k W_eff,ch
    step_b,ch,k / 2)`` over the stored channels, ``W_eff`` the stored channels' :func:`effective_weights`, read by
    :func:`~dmipy_replay.replay.dither.attenuation` from the pack's :func:`field_form`."""
    from .dither import attenuation
    if pm.get("dither") is None:
        return None
    g = np.asarray(g, np.float64)
    W_eff = effective_weights(W, list(names), list(pm["channels"]), linked_pairs(pm))      # (n_stored,)
    return attenuation(field_form(arrays, g.shape[0], W_eff), g), _blocks(arrays)


def origin_field_attenuation(arrays, descriptors, g, W, names):
    """Apply the shared field attenuation to the rows of each source codec."""
    origins = arrays[FIELD_ORIGIN]
    out = np.ones(len(origins), np.float64)
    for shard, pm in descriptors.items():
        key = field_origin_scales(shard)
        if key not in arrays:  # no selected rows from this shard
            continue
        selected = origins == int(shard)
        steps = arrays[key]
        source = {"susc_path_scale": steps}
        if steps.ndim == 3:
            source["band_block"] = arrays[FIELD_BLOCK][selected]
        a, blocks = field_block_attenuation(source, pm, g, W, names)
        out[selected] = a[0] if blocks is None else a[blocks]
    return out


def position_block_attenuation(arrays, Wp):
    """``(A_b, blocks)``: the attenuation ``A_b`` ``(n_blocks, n_meas)`` of a read of the position bands by their
    subtractive dither per block, and each walker's block (None: one block), or None when the bands are stored without
    it. ``Wp`` ``(n_meas, K + 2, n_axes)`` is the read's weight of each decoded entry (rad per unit: gamma times the band
    projection, the two endpoints first, which carry no dither): ``prod_k prod_a sinc(Wp_k,a step_b,a,k / 2)`` over the
    bands read, by :func:`~dmipy_replay.replay.dither.attenuation` from the pack's :func:`position_form`."""
    from .dither import attenuation
    if POSITION_KEY not in arrays:
        return None
    Wp = np.asarray(Wp, np.float64)
    K, n_axes = Wp.shape[1] - 2, Wp.shape[2]
    w = np.transpose(Wp[:, 2:, :], (0, 2, 1)).reshape(Wp.shape[0], -1)                    # (n_meas, n_axes * K)
    return attenuation(position_form(arrays, K, n_axes), w), _blocks(arrays)


def _per_walker(A_b, blocks, n):
    return A_b[np.zeros(int(n), np.int64) if blocks is None else np.asarray(blocks, np.int64)]


def field_attenuation(arrays, pm, g, W, names):
    """``A_w`` ``(n,)``: :func:`field_block_attenuation` given to each walker (its block's), or None when the field is
    stored without dither."""
    out = field_block_attenuation(arrays, pm, g, W, names)
    return None if out is None else _per_walker(out[0], out[1], np.shape(arrays[FIELD_KEY])[0])


def position_attenuation(arrays, Wp):
    """``A_w`` ``(n, n_meas)``: :func:`position_block_attenuation` given to each walker (its block's), or None when the
    bands are stored without dither."""
    out = position_block_attenuation(arrays, Wp)
    return None if out is None else _per_walker(out[0], out[1], np.shape(arrays[POSITION_KEY])[0])


# ------------------------------------------------------------------------------------------------- the decode routes
def decode_positions(pack, dtype=np.float64):
    """The position coefficients ``(n, K + 2, n_axes)`` of ``pack`` (a :class:`~dmipy_replay.replay.replay.ReplayPack`,
    one window) with their dither subtracted: a decode, no read of a signal."""
    return decode_position_coeffs(pack.arrays, dtype=dtype)


def decode_position_coeffs(arrays, record=None, *, window=0, rows=None, dtype=np.float64):
    """The position coefficients ``(n, K + 2, n_axes)`` of a pack's position tensors ``arrays`` (one window's), rows
    ``rows = (a, b)`` (all by default), with their dither subtracted: a decode, no read of a signal.

    It is :func:`~dmipy_replay.replay.compression.read_position_coeffs` itself, entered as a decode route
    (:func:`serving`): the same regenerated keys, the same ``(q - u) step`` and the same rounding to ``dtype``, so its
    result is the read's bit for bit. ``read_position_coeffs`` outside a route still refuses a dithered pack by name
    (``host_dither_route``); a caller that undoes the dither takes this read instead of subtracting it again.

    Given ``record`` (the header's ``compression.dither``), the rows' keys are the record's for storage ``window``
    (:func:`row_keys`; its runs cover every row of ``arrays``, ``host_dither_runs_invalid`` otherwise), whatever keys
    ``arrays`` carries: the header is the authority, as when ``read_rpk`` opens a pack, since a writer may serialize a
    later window's keys from before its windows were joined. Without it, the rows' keys are the ones ``arrays``
    carries (:data:`POSITION_KEY`: a pack ``read_rpk`` opened, a columnar view, a window or a walker slice of either),
    and with none the bands are stored without dither and this is the plain decode. ``rows`` are cut after the keys
    are found (:func:`~dmipy_replay.replay.compression.walker_rows`), so each row keeps its own."""
    from .compression import position_shape, read_position_coeffs, walker_rows
    if record is not None:
        where = f"the position bands (storage window {int(window)})"
        check_record(record, POSITION_LABEL, f"{where}: compression.dither")
        arrays = {**arrays, POSITION_KEY: row_keys(record, position_shape(arrays)[0], int(window), where)}
    if rows is not None:
        arrays = walker_rows(arrays, int(rows[0]), int(rows[1]))
    with serving("host_dither.decode_position_coeffs"):
        return read_position_coeffs(arrays, dtype=dtype, cached=False)


def decode_field(pack, modes=None):
    """``(C, names)``: the field modes ``(n, n_ch, K)`` of ``pack`` (one window) with their dither subtracted and the
    linked channels expanded from their decoded sources, in the canonical channels. ``modes`` selects a leading prefix."""
    from .field import susc_path_coeffs
    pm = _field_meta(pack.meta)
    if pm is None:
        raise ValueError("the pack stores no field channel (susc_field_basis)")
    with serving("host_dither.decode_field"):
        C, names = susc_path_coeffs(pack.arrays, pm, modes=modes)
    return np.array(C, np.float64), names
