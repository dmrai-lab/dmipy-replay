"""The weighted field channel of a replay pack, read on the reader's side: the grouped storage of selection groups
(``compression.channels.weighted_field``), decoded group by group.

A weighted field is per walker the cosine modes of ``C`` weighted sums over the field's sources, each a ``(2, K)`` pair
of the outside field's ``(Re S, Im S)`` components (:func:`host_components` lifts them into the 12 field channels).
Its columns are stored in ordered **selection groups** bound once in the descriptor:

* ``groups``: ``[{columns, selector, dense}]``; a selector is ``"all"`` (dense: every walker, ordinary row order, the
  dither counters from ``ordinary_counter_runs``) or ``{"g-subset/1": [threshold per voxel]}`` (sparse: the selected
  rows, their walker indices, seeds and two-word keys stored beside the codes as ``weighted_field_g<i>_{rows, indices,
  keys, seeds}``); ``selections_digest`` the sha256 of the layout (:func:`selections_digest`);
* ``steps`` ``(C, 2, K)`` float64, one quantisation step per column, component and mode, ``steps_sha256`` its digest,
  ``bits`` the host field's mode ranges and depths;
* ``weights``: the fixed (moment) columns' digest and shape, and with a salted sketch its columns and the canonical
  rule JSON (``sketch.spec``) with its sha256; a grouped sketch (``salted-hash/2``: one sketch of ``G_g`` buckets per
  outer-radius quartile, each block of columns carrying its group's 0/1 mask, so the digest covers the whole matrix)
  also its three quartile ``edges`` (float64 hex strings) and their ``edges_sha256``;
* per window and group the code record: ``C``, ``K``, ``T`` and the subtractive dither's counter.

Each window stores one code tensor per group (``weighted_field_g<i>_codes``, under ``s{w}/`` for window ``w > 0``):
offset-binary codes, MSB first, ordered by mode range, column, component and mode, decoded as ``(code - u) step`` with
``u`` the counter dither of the walker's seed, walker index and window (:func:`dither`).

Code ``0`` (the raw code, before the offset-binary subtraction) is the **escape sentinel**: that entry's exact float64
value is in the escape list stored beside the code tensor, ``<codes tensor>_escape_index`` ``(E, 4)`` int64 (rows
``[row, column, component, mode]`` in the code tensor's own coordinates, ascending in C order) and
``<codes tensor>_escape_value`` ``(E,)`` float64, with no step and no dither. The group's code record states ``E`` as
``escapes`` (absent: 0). Refused by name: a code ``0`` with no escape entry (``weighted_field_escape_missing``), an
escape entry at a code other than ``0`` (``weighted_field_escape_unused``), tensors whose length is not the stated
``escapes`` (``weighted_field_escape_count_mismatch``), keys that are not strictly ascending
(``weighted_field_escape_order``).

Every rule a decode relies on is verified against what the header states and refused by name, never decoded past: an
unknown selector (``weighted_field_selector_unknown``), a layout whose groups do not hash to ``selections_digest``
(``weighted_field_selections_digest``), a step table that does not hash to ``steps_sha256``
(``weighted_field_steps_digest``), a sketch spec that does not hash to its ``spec_sha256``
(``weighted_field_sketch_digest``) or grouped edges that do not hash to their ``edges_sha256`` (the same name), a
sketch rule other than ``salted-hash/1`` or ``salted-hash/2`` (``weighted_field_sketch_rule``), a spec that is not the
canonical spec of the stored layout or edges that are not three float64 hex strings (``weighted_field_layout_spec``),
and tensors that differ from the descriptor (``weighted_field_tensors``). The format is dmipy-sim's
(``replay/weighted_field.py``, ``fields/salted.py``, ``fields/selections.py``); this module reads it on its own.
"""

from __future__ import annotations

import json
from hashlib import sha256
from struct import pack as _pack

import numpy as np

from .features import FeatureRefusal, REQUIRES, WEIGHTED_FIELD_ESCAPE_CONTRACT, WEIGHTED_FIELD_ESCAPES

__all__ = ["CHANNEL", "SALTED_RULE", "SALTED_RULE_GROUPED", "WeightedFieldRefused", "descriptor", "group_columns",
           "decode_group", "is_weighted_tensor", "ordinary_tensors", "salted_bucket_sign", "selections_digest",
           "sketch_spec", "sketch_spec_grouped", "sketch_edges", "subset_selected", "host_components", "dither"]

CHANNEL = "weighted_field"
SALTED_RULE = "salted-hash/1"
SALTED_RULE_GROUPED = "salted-hash/2"
SUBSET = "g-subset/1"
ESCAPE_CODE = 0
_M64 = np.uint64(0xFFFFFFFFFFFFFFFF)
_DOMAINS = {rule: np.uint64(int.from_bytes(sha256(rule.encode()).digest()[:8], "little"))
            for rule in (SALTED_RULE, SALTED_RULE_GROUPED)}
_N_GROUPS = 4                                       # salted-hash/2: the outer-radius quartiles
_GROUP_RULE = "outer-radius quartile, q = #(b_i > e_k)"
_EDGES_RULE = ("np.quantile(b, [0.25, 0.5, 0.75]) (linear), float64; the values are the record's edges (float.hex) "
               "and edges_sha256 the sha256 of their little-endian float64 bytes")


class WeightedFieldRefused(ValueError):
    """A weighted field the reader does not decode; ``name`` is the refusal's name, the message's first word."""

    def __init__(self, name, message):
        super().__init__(f"{name}: {message}")
        self.name = name


def descriptor(meta):
    """The weighted field descriptor of a pack's header, or ``None`` for a pack without the channel."""
    return ((meta.get("compression") or {}).get("channels") or {}).get(CHANNEL)


def is_weighted_tensor(name):
    """Whether a pack tensor belongs to the weighted field channel, in any window."""
    return str(name).rsplit("/", 1)[-1].startswith(CHANNEL + "_")


def ordinary_tensors(arrays):
    """The pack's tensors without the weighted field's: what a reader whose row axis is every walker reads. A sparse
    group's tensors hold one row per SELECTED walker, so they are no walker-leading tensor."""
    if not any(is_weighted_tensor(k) for k in arrays):
        return arrays
    return {k: v for k, v in arrays.items() if not is_weighted_tensor(k)}


# ---- the hashes -------------------------------------------------------------------------------------------------

def _splitmix64(x):
    """SplitMix64's finaliser on uint64, wrapping, elementwise."""
    x = np.asarray(x, np.uint64)
    with np.errstate(over="ignore"):
        x = (x + np.uint64(0x9E3779B97F4A7C15)) & _M64
        x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & _M64
        x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & _M64
        return x ^ (x >> np.uint64(31))


def salted_bucket_sign(keys, sources, G, rule=SALTED_RULE):
    """The salted rule ``rule``: ``(buckets, signs)`` ``(walkers, sources)`` int8 of two-word uint32 walker ``keys``
    ``(walkers, 2)`` and source indices. ``K = k0 | k1 << 32``, ``D`` the first eight bytes of ``sha256(rule)``
    little-endian, ``z = sm64(K ^ D ^ sm64(i))``; bucket ``(z >> 32) % G``, sign ``+1`` when ``z & 1`` else ``-1``.
    Under ``salted-hash/1`` sketch column ``c`` of a walker is ``sum_{i: bucket = c} sign_i Phi_i`` over its sources'
    phases ``Phi_i``; under ``salted-hash/2`` (``G`` the buckets per group) column ``(q, j)`` is the same sum over the
    sources of group ``q`` whose bucket is ``j``."""
    if rule not in _DOMAINS:
        raise ValueError(f"the salted rules are {SALTED_RULE!r} and {SALTED_RULE_GROUPED!r}; got {rule!r}")
    keys = np.asarray(keys)
    if keys.ndim != 2 or keys.shape[1] != 2 or keys.dtype.kind != "u" or keys.dtype.itemsize != 4:
        raise ValueError(f"{rule} takes two uint32 key words per walker")
    keys = keys.astype(np.uint64)
    sources = np.atleast_1d(np.asarray(sources, np.uint64))
    key = keys[:, 0] | (keys[:, 1] << np.uint64(32))
    z = _splitmix64(key[:, None] ^ _DOMAINS[rule] ^ _splitmix64(sources)[None, :])
    buckets = ((z >> np.uint64(32)) % np.uint64(int(G))).astype(np.int8)
    signs = np.where((z & np.uint64(1)) == 1, np.int8(1), np.int8(-1))
    return buckets, signs


def subset_selected(keys, voxels, thresholds):
    """The ``g-subset/1`` draw: whether each walker of two-word uint32 ``keys`` ``(n, 2)`` starting in voxel ``voxels``
    ``(n,)`` (C order) is selected: the first eight bytes of ``sha256(b"g-subset/1|" + k0 + k1)`` (each word
    little-endian), read big-endian, strictly below the voxel's threshold."""
    keys = np.asarray(keys).astype("<u4", copy=False)
    voxels = np.asarray(voxels)
    return np.fromiter((int.from_bytes(sha256(b"g-subset/1|" + key.tobytes()).digest()[:8], "big") < int(thresholds[v])
                        for key, v in zip(keys, voxels)), dtype=bool, count=len(keys))


def dither(seed, walker_index, window, shape):
    """The subtractive dither ``(n, *shape)`` in ``[-1/2, 1/2)`` of walkers ``walker_index`` (their index in the walk's
    seed) in window ``window``: element ``e`` (row-major in ``shape`` = (column, component, mode)) of walker ``i`` is
    ``h / 2^53 - 1/2``, ``h`` the top 53 bits of ``m(m(m(seed) ^ i) ^ (window 2^32 + e))``, ``m`` SplitMix64's
    finaliser. ``seed`` is a scalar or one uint64 per walker."""
    n_el = int(np.prod(shape))
    seeds = np.asarray(seed)
    if seeds.ndim == 0:
        seeds = np.uint64(int(seeds) & int(_M64))
    hw = _splitmix64(_splitmix64(seeds) ^ np.asarray(walker_index, np.uint64))
    ctr = (np.uint64(int(window)) << np.uint64(32)) + np.arange(n_el, dtype=np.uint64)
    h = _splitmix64(hw[:, None] ^ ctr[None, :])
    u = (h >> np.uint64(11)).astype(np.float64) * 2.0 ** -53 - 0.5
    return u.reshape((-1,) + tuple(shape))


def _dither_seed(seed, generation):
    """The counter seed of a stored walk's ``generation``-th re-projection (0: the walk's own)."""
    if generation == 0:
        return seed
    return _splitmix64(_splitmix64(seed) ^ _splitmix64(np.uint64(generation)))


# ---- the descriptor's rules -------------------------------------------------------------------------------------

def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.timedelta64))


def _selector(selector):
    """``(kind, thresholds)`` of a stored selector, or the refusal of one this reader does not know."""
    if isinstance(selector, str) and selector == "all":
        return "all", ()
    if isinstance(selector, dict) and selector.keys() == {SUBSET}:
        thresholds = selector[SUBSET]
        if (not isinstance(thresholds, (list, tuple))
                or any(not _integer(t) or not 0 <= t <= 2 ** 64 for t in thresholds)):
            raise WeightedFieldRefused("weighted_field_selector_unknown",
                                       f"{SUBSET} takes integer thresholds in [0, 2**64], one per voxel")
        return SUBSET, tuple(int(t) for t in thresholds)
    raise WeightedFieldRefused("weighted_field_selector_unknown",
                               f"the selector {selector!r} is neither 'all' nor {{{SUBSET!r}: [...]}}")


def selections_digest(groups):
    """sha256 of the ordered groups: per group its column count and columns (little-endian uint32), its selector kind
    (UTF-8, preceded by its byte count as little-endian uint32) and its thresholds in voxel order, each a pair of
    little-endian uint64 words ``(t >> 64, t mod 2**64)``; ``all`` has none."""
    digest = sha256()
    for group in groups:
        kind, thresholds = _selector(group["selector"])
        name = kind.encode("utf-8")
        digest.update(_pack("<I", len(group["columns"])))
        digest.update(np.asarray(group["columns"], dtype="<u4").tobytes())
        digest.update(_pack("<I", len(name)))
        digest.update(name)
        for t in thresholds:
            digest.update(_pack("<QQ", t >> 64, t % 2 ** 64))
    return digest.hexdigest()


def sketch_spec(G, moments):
    """The canonical ``salted-hash/1`` spec JSON of ``G`` buckets and the fixed moment orders ``moments``: the string
    whose sha256 a pack's ``weights.sketch.spec_sha256`` states."""
    return json.dumps(dict(rule=SALTED_RULE, mix="splitmix64", domain="sha256('salted-hash/1')[:8] little-endian",
                           key="k0 | k1 << 32", z="sm64(K ^ D ^ sm64(i))", bucket="(z >> 32) % G",
                           sign="z & 1 -> +1 else -1", G=int(G), moments=[int(m) for m in moments],
                           moment_x="2 (b - b_min) / (b_max - b_min) - 1", p1_dense=True),
                      sort_keys=True, separators=(",", ":"))


def sketch_spec_grouped(G_g, moments, blocks):
    """The canonical ``salted-hash/2`` spec JSON of ``G_g`` buckets per group, the groups' column ``blocks`` (in group
    order) and the fixed moment orders ``moments``. It holds no edge values (one layout has one spec digest on every
    substrate); the record beside it carries the substrate's edges and their own digest."""
    return json.dumps(dict(rule=SALTED_RULE_GROUPED, mix="splitmix64",
                           domain="sha256('salted-hash/2')[:8] little-endian", key="k0 | k1 << 32",
                           z="sm64(K ^ D2 ^ sm64(i))", bucket="(z >> 32) % G_g", sign="z & 1 -> +1 else -1",
                           G_g=int(G_g), group_rule=_GROUP_RULE, edges=_EDGES_RULE,
                           group_columns=[[int(c) for c in block] for block in blocks],
                           mask="W[i, col] = [q(i) == q] on every column of group q's block",
                           column_value="sign_i * [bucket_i == j] * W[i, col]",
                           moments=[int(m) for m in moments], moment_x="2 (b - b_min) / (b_max - b_min) - 1",
                           p1_dense=True),
                      sort_keys=True, separators=(",", ":"))


def sketch_edges(weights):
    """The three outer-radius quartile edges a ``salted-hash/2`` sketch record states (float64), verified against their
    ``edges_sha256``; ``None`` for any other record."""
    sk = weights.get("sketch") if isinstance(weights, dict) else None
    if not isinstance(sk, dict) or "edges" not in sk:
        return None
    hexes = sk["edges"]
    try:
        edges = [float.fromhex(h) for h in hexes]
    except (TypeError, ValueError, AttributeError):
        edges = None
    if edges is None or len(edges) != _N_GROUPS - 1 or [float(e).hex() for e in edges] != list(hexes):
        raise WeightedFieldRefused("weighted_field_layout_spec",
                                   "the salted-hash/2 edges are not three float64 hex strings")
    edges = np.asarray(edges, dtype="<f8")
    digest = sha256(edges.tobytes()).hexdigest()
    if digest != sk.get("edges_sha256"):
        raise WeightedFieldRefused("weighted_field_sketch_digest",
                                   f"the salted-hash/2 edges hash to {digest}, the header states "
                                   f"{sk.get('edges_sha256')}")
    return edges.astype(np.float64)


def _steps(channel, C, K):
    """The ``(C, 2, K)`` step table, verified against ``steps_sha256``."""
    steps = np.asarray(channel.get("steps"), np.float64)
    if steps.shape != (C, 2, K) or not np.isfinite(steps).all() or np.any(steps <= 0):
        raise WeightedFieldRefused("weighted_field_steps_digest",
                                   f"the step table is not ({C}, 2, {K}) positive finite steps")
    digest = sha256(np.ascontiguousarray(steps, dtype="<f8").tobytes()).hexdigest()
    if digest != channel.get("steps_sha256"):
        raise WeightedFieldRefused("weighted_field_steps_digest",
                                   f"the step table hashes to {digest}, the header states "
                                   f"{channel.get('steps_sha256')}")
    end = 0
    for entry in channel.get("bits") or ():
        k0, k1 = entry["modes"]
        if k0 != end or not k0 < k1 <= K or not 3 <= int(entry["bits"]) <= 16:
            raise WeightedFieldRefused("weighted_field_steps_digest", "the bit ranges do not tile the stored modes")
        end = k1
    if end != K:
        raise WeightedFieldRefused("weighted_field_steps_digest", "the bit ranges do not cover the stored modes")
    return steps


def _sketch(weights):
    """The sketch columns of ``weights`` (empty without a sketch), every digest and the rule verified."""
    from .container import loads_header

    if "sketch" not in weights and "sketch_columns" not in weights:
        return ()
    sk = weights.get("sketch")
    if not isinstance(sk, dict) or not isinstance(sk.get("spec"), str):
        raise WeightedFieldRefused("weighted_field_sketch_digest", "the sketch carries no canonical spec")
    digest = sha256(sk["spec"].encode()).hexdigest()
    if digest != sk.get("spec_sha256"):
        raise WeightedFieldRefused("weighted_field_sketch_digest",
                                   f"the sketch spec hashes to {digest}, the header states {sk.get('spec_sha256')}")
    try:
        spec = loads_header(sk["spec"])
    except json.JSONDecodeError:
        spec = {}
    if not isinstance(spec, dict):
        spec = {}
    rule = spec.get("rule")
    if rule not in _DOMAINS:
        raise WeightedFieldRefused("weighted_field_sketch_rule",
                                   f"the sketch's rule is {rule!r}; this reader decodes {SALTED_RULE!r} and "
                                   f"{SALTED_RULE_GROUPED!r}")
    width = int(weights["shape"][1])
    columns = weights.get("sketch_columns")
    if (not isinstance(columns, list) or not 1 <= len(columns) <= 64 or len(set(columns)) != len(columns)
            or any(not _integer(c) or not 0 <= c < width for c in columns)):
        raise WeightedFieldRefused("weighted_field_layout_spec", "the sketch columns are not distinct column indices")
    moments = range(1, width - len(columns) + 1)
    if rule == SALTED_RULE:
        canonical = sketch_spec(len(columns), moments)
        what = f"{SALTED_RULE} spec of {len(columns)} buckets in {width} columns"
    else:
        G_g = spec.get("G_g")
        if G_g is None or not _integer(G_g) or G_g < 1 or len(columns) != _N_GROUPS * G_g:
            raise WeightedFieldRefused("weighted_field_layout_spec",
                                       f"the {SALTED_RULE_GROUPED} spec states G_g = {G_g!r} buckets per group for "
                                       f"{len(columns)} sketch columns in {_N_GROUPS} groups")
        blocks = [columns[q * G_g:(q + 1) * G_g] for q in range(_N_GROUPS)]
        canonical = sketch_spec_grouped(G_g, moments, blocks)
        what = f"{SALTED_RULE_GROUPED} spec of {_N_GROUPS} x {G_g} buckets in {width} columns"
        sketch_edges(weights)
    if sk["spec"] != canonical:
        raise WeightedFieldRefused("weighted_field_layout_spec",
                                   f"the stated spec (sha256 {sk.get('spec_sha256')}) is not the canonical {what} "
                                   f"(sha256 {sha256(canonical.encode()).hexdigest()})")
    return tuple(int(c) for c in columns)


def _groups(channel):
    """The verified group layout: every selector known, every column in exactly one group, the dense flag the
    selector's, the sketch inside one group, the layout hashing to ``selections_digest``."""
    if "groups" not in channel:
        raise WeightedFieldRefused("weighted_field_selector_unknown",
                                   "the pack stores one ungrouped selection (the single-group record); this reader "
                                   "decodes the grouped storage")
    weights = channel.get("weights") or {}
    width = int(weights["shape"][1])
    owners = {}
    for i, group in enumerate(channel["groups"]):
        kind, _ = _selector(group["selector"])
        if group.get("dense") is not (kind == "all"):
            raise WeightedFieldRefused("weighted_field_selector_unknown",
                                       f"group {i}: dense={group.get('dense')!r} is not its selector's")
        for c in group["columns"]:
            if not _integer(c) or not 0 <= c < width or c in owners:
                raise WeightedFieldRefused("weighted_field_selections_digest",
                                           f"group {i}: column {c!r} is out of range or in two groups")
            owners[c] = i
    if sorted(owners) != list(range(width)):
        raise WeightedFieldRefused("weighted_field_selections_digest", "the groups do not cover every column")
    digest = selections_digest(channel["groups"])
    if digest != channel.get("selections_digest"):
        raise WeightedFieldRefused("weighted_field_selections_digest",
                                   f"the groups hash to {digest}, the header states {channel.get('selections_digest')}")
    sketch = _sketch(weights)
    if sketch and len({owners[c] for c in sketch}) != 1:
        raise WeightedFieldRefused("weighted_field_layout_spec", "the sketch columns lie in more than one group")
    return channel["groups"]


def group_columns(meta):
    """``{column: (group, dense)}``: each column of the pack's weighted field, the index of the selection group that
    stores it and whether that group is dense (every walker); ``{}`` for a pack without the channel. The layout is
    verified (every refusal of the module docstring but the step table's)."""
    channel = descriptor(meta)
    if channel is None:
        return {}
    return {int(c): (i, bool(g["dense"])) for i, g in enumerate(_groups(channel)) for c in g["columns"]}


# ---- the decode -------------------------------------------------------------------------------------------------

def _counter_runs(channel):
    runs = channel.get("ordinary_counter_runs")
    if not isinstance(runs, list):
        raise WeightedFieldRefused("weighted_field_tensors", "a dense group needs ordinary_counter_runs")
    if any(len(r) != 3 or not all(type(v) is int for v in r) or not 0 <= r[0] <= int(_M64) or r[1] < 0 or r[2] <= 0
           or r[1] + r[2] > 2 ** 64 for r in runs):
        raise WeightedFieldRefused("weighted_field_tensors", "ordinary_counter_runs are not [seed, first, count] runs")
    return runs


def counter_rows(channel):
    """``(walker indices, seeds)`` uint64 of the dense rows in stored order, from ``ordinary_counter_runs`` (``[seed,
    first walker, count]`` runs)."""
    runs = _counter_runs(channel)
    if not runs:
        return np.empty(0, np.uint64), np.empty(0, np.uint64)
    seeds, first, counts = np.asarray(runs, np.uint64).T
    counts = counts.astype(np.intp)
    starts = np.cumsum(counts, dtype=np.uint64) - counts.astype(np.uint64)
    indices = np.arange(int(counts.sum()), dtype=np.uint64) + np.repeat(first - starts, counts)
    return indices, np.repeat(seeds, counts)


def _code_ranges(bits, C):
    """``(mode slice, depth, first bit)`` of each mode range in a walker's code payload."""
    offset = 0
    for entry in bits:
        k0, k1 = entry["modes"]
        yield slice(k0, k1), int(entry["bits"]), offset
        offset += 2 * C * (k1 - k0) * int(entry["bits"])


def _code_bytes(bits, C):
    return (sum(2 * C * (e["modes"][1] - e["modes"][0]) * int(e["bits"]) for e in bits) + 7) // 8


def _extract_codes(payload, offset, width):
    """``width`` bytes of every row starting at bit ``offset``, shifted to start on a byte."""
    byte, shift = divmod(offset, 8)
    packed = payload[:, byte:byte + width].copy()
    if shift:
        packed <<= np.uint8(shift)
        tail = payload[:, byte + 1:byte + width + 1]
        packed[:, :tail.shape[1]] |= tail >> np.uint8(8 - shift)
    return packed


def _name(group, field):
    return f"{CHANNEL}_g{int(group)}_{field}"


def group_rows(arrays, channel, group):
    """``(rows, walker indices, seeds, keys)`` of group ``group``: the ordinary row of each stored code row, the walker
    index and seed its dither counts from, and (a sparse group) its two-word uint32 keys, ``None`` for a dense group.
    ``n`` dense rows are the ordinary rows ``0..n-1``."""
    layout = _groups(channel)[group]
    if layout["dense"]:
        indices, seeds = counter_rows(channel)
        return np.arange(len(indices)), indices, seeds, None
    try:
        rows, indices, seeds, keys = (np.asarray(arrays[_name(group, f)]) for f in ("rows", "indices", "seeds", "keys"))
    except KeyError as missing:
        raise WeightedFieldRefused("weighted_field_tensors", f"group {group} stores no tensor {missing}") from None
    n = len(rows)
    if (rows.ndim != 1 or rows.dtype.kind not in "iu" or np.any(rows < 0) or np.any(np.diff(rows) <= 0)
            or indices.shape != (n,) or indices.dtype.kind not in "iu" or seeds.shape != (n,)
            or seeds.dtype.kind not in "iu" or keys.shape != (n, 2) or keys.dtype != np.uint32):
        raise WeightedFieldRefused("weighted_field_tensors",
                                   f"group {group}: rows, indices, seeds and keys are not one increasing row, one "
                                   "index, one seed and two uint32 key words per selected walker")
    return rows.astype(np.int64), indices.astype(np.uint64), seeds.astype(np.uint64), keys


def check_escape_requirement(meta, tensors, *, unsupported_route=None, window_view=False, columnar=False):
    """Check that the header and tensor directory agree about escape storage.

    Legacy packs have no contract marker. Their exact values are checked by the
    decoder. A route without sidecar support refuses their nonempty tensors.
    A column layout with nonempty sidecars always requires the feature.
    A one-window view of an admitted pack can omit escapes in other windows.
    """
    required = WEIGHTED_FIELD_ESCAPES in (meta.get(REQUIRES) or ())
    if WEIGHTED_FIELD_ESCAPE_CONTRACT in meta and not required:
        raise WeightedFieldRefused("weighted_field_escape_requirement_missing", f"requires must name {WEIGHTED_FIELD_ESCAPES}")
    if not required and unsupported_route is None and not columnar:
        return

    def names(suffix):
        return {name.removesuffix(suffix): name for name in tensors
                if is_weighted_tensor(name) and name.endswith("_codes" + suffix)}

    indices, values = names("_escape_index"), names("_escape_value")

    def nonempty(name):
        # Range preflight may provide only names. The local admission sees shapes.
        if isinstance(tensors, (list, tuple, set)):
            return True
        tensor = tensors[name]
        shape = tensor["shape"] if isinstance(tensor, dict) else np.shape(tensor)
        return bool(len(shape) and shape[0])

    positive = any(nonempty(name) for name in (*indices.values(), *values.values()))
    if columnar and positive and not required:
        raise WeightedFieldRefused("weighted_field_escape_requirement_missing", f"requires must name {WEIGHTED_FIELD_ESCAPES}")
    if required:
        channel = descriptor(meta)
        windows = channel["windows"] if channel is not None else []
        present = meta.get("windows_present")
        cut = ((meta.get("provenance") or {}).get("window") or {}) if window_view else {}
        if "index" in cut:
            omitted = [win for i, win in enumerate(windows) if i != cut["index"]]
        else:
            omitted = windows[present:] if isinstance(present, int) and present >= 0 else []
        escapes_elsewhere = any("escapes" in record and record["escapes"] > 0
                                for win in omitted for record in win.get("groups", [win]))
        if indices.keys() != values.keys() or (not positive and not escapes_elsewhere):
            raise WeightedFieldRefused("weighted_field_escape_tensors_missing",
                                       f"{WEIGHTED_FIELD_ESCAPES} requires nonempty, paired escape tensors")
    if unsupported_route is not None and positive:
        raise FeatureRefusal("feature_not_supported", unsupported_route,
                             f"the route cannot read {WEIGHTED_FIELD_ESCAPES}", (WEIGHTED_FIELD_ESCAPES,))


def clear_escape_requirement(meta):
    """Drop the stored-object requirement from an in-memory view with no exact values."""
    meta.pop(WEIGHTED_FIELD_ESCAPE_CONTRACT, None)
    if WEIGHTED_FIELD_ESCAPES in (meta.get(REQUIRES) or ()):
        meta[REQUIRES].remove(WEIGHTED_FIELD_ESCAPES)


def select_rows(arrays, meta, selected, n_walkers, read_codes):
    """Attach the weighted tensors of selected ordinary rows, rebased to the view's row order.

    Validate each original exact-value list before projecting it, including entries outside the selection.
    ``read_codes(name, count, rows)`` gathers only the requested group rows, in view order.
    """
    channel = descriptor(meta)
    out = {}
    counter_runs: list[list[int]] = []
    has_escapes = False
    windows = list(enumerate(channel["windows"][:meta.get("windows_present")]))
    cut = ((meta.get("provenance") or {}).get("window") or {})
    if "index" in cut:
        windows = [(0, channel["windows"][cut["index"]])]
    for group, layout in enumerate(_groups(channel)):
        if layout["dense"]:
            runs = _counter_runs(channel)
            edges = np.cumsum([0, *(count for _, _, count in runs)], dtype=np.int64)
            count = int(edges[-1])
            if count != n_walkers:
                raise WeightedFieldRefused("weighted_field_tensors",
                                           f"group {group}: {count} dense group rows for {n_walkers} walkers")
            pick = selected
            owners = np.searchsorted(edges[1:], pick, side="right")
            breaks = np.flatnonzero((np.diff(pick) != 1) | (np.diff(owners) != 0)) + 1
            counter_runs = []
            for part in np.split(np.arange(len(pick)), breaks):
                if part.size:
                    i = owners[part[0]]
                    seed, first, _ = runs[i]
                    counter_runs.append([seed, first + int(pick[part[0]] - edges[i]), len(part)])
        else:
            rows, indices, seeds, keys = group_rows(arrays, channel, group)
            count = len(rows)
            if count and rows[-1] >= n_walkers:
                raise WeightedFieldRefused("weighted_field_tensors",
                                           f"group {group}: a group row lies outside the {n_walkers} walkers")
            found = np.searchsorted(rows, selected)
            take = np.flatnonzero(found < count)
            take = take[rows[found[take]] == selected[take]]
            pick = found[take]
            for name, values in zip(("rows", "indices", "seeds", "keys"), (take, indices[pick], seeds[pick], keys[pick])):
                out[_name(group, name)] = values
        for window, win in windows:
            record = win["groups"][group]
            name = _name(group, "codes")
            name = f"s{window}/{name}" if window else name
            shape = (count, len(layout["columns"]), 2, win["K"])
            escape_index, escape_value = _escape_list(arrays, record, name, shape)
            out[name] = read_codes(name, count, pick)
            start = np.searchsorted(escape_index[:, 0], pick)
            stop = np.searchsorted(escape_index[:, 0], pick, side="right")
            matched = np.repeat(np.arange(len(pick)), stop - start)
            if matched.size or "escapes" in record:
                spans = [np.arange(a, b) for a, b in zip(start[stop > start], stop[stop > start])]
                exact = np.concatenate(spans) if spans else np.empty(0, dtype=np.intp)
                index = escape_index[exact]
                index[:, 0] = matched
                out[name + "_escape_index"] = index
                out[name + "_escape_value"] = escape_value[exact]
                has_escapes |= bool(matched.size)
            if "escapes" in record:
                record["escapes"] = len(matched)
    channel["ordinary_counter_runs"] = counter_runs
    if not has_escapes:
        clear_escape_requirement(meta)
    return out


def decode_group(arrays, meta, group, *, window=0):
    """``(rows, modes)``: group ``group`` of the pack's weighted field in window ``window``, decoded: ``modes``
    ``(n, C_g, 2, K)`` float64 (column order the group's ``columns``), ``rows`` ``(n,)`` the ordinary row of each.
    ``arrays`` the pack's tensors (every window's, or one window's view). Every rule is verified first and refused by
    name (the module docstring)."""
    from .compression import unpack_bits
    check_escape_requirement(meta, arrays, window_view=True)
    channel = descriptor(meta)
    if channel is None:
        raise WeightedFieldRefused("weighted_field_tensors", "the pack carries no weighted field channel")
    groups = _groups(channel)
    if not 0 <= int(group) < len(groups):
        raise IndexError(f"weighted_field: group {group} is outside the stored layout of {len(groups)}")
    win = channel["windows"][int(window)]
    C, K = int(win["C"]), int(win["K"])
    if C != int(channel["weights"]["shape"][1]):
        raise WeightedFieldRefused("weighted_field_tensors", f"window {window} records {C} columns, the weights "
                                   f"{channel['weights']['shape'][1]}")
    columns = list(groups[group]["columns"])
    steps = _steps(channel, C, K)[columns]
    record = win["groups"][int(group)]
    dither_rec = record["dither"]
    if dither_rec.get("kind") != "subtractive_rpdf" or dither_rec.get("hash") != "splitmix64":
        raise WeightedFieldRefused("weighted_field_tensors", f"group {group}: unsupported dither record {dither_rec!r}")
    rows, indices, seeds, _ = group_rows(arrays, channel, group)
    Cg = len(columns)
    if int(record["C"]) != Cg or int(record["K"]) != K:
        raise WeightedFieldRefused("weighted_field_tensors", f"group {group}: the code record is not ({Cg}, {K})")
    name = _name(group, "codes")
    prefixed = f"s{int(window)}/{name}"
    if window and prefixed in arrays:
        name = prefixed
    try:
        payload = np.asarray(arrays[name])
    except KeyError:
        raise WeightedFieldRefused("weighted_field_tensors",
                                   f"window {window} stores no codes of group {group}") from None
    bits = channel["bits"]
    if payload.shape != (len(rows), _code_bytes(bits, Cg)) or payload.dtype != np.uint8:
        raise WeightedFieldRefused("weighted_field_tensors",
                                   f"group {group}: codes {payload.shape} {payload.dtype} are not "
                                   f"({len(rows)}, {_code_bytes(bits, Cg)}) uint8")
    escape_index, escape_value = _escape_list(arrays, record, name, (len(rows), Cg, 2, K))
    out = np.empty((len(rows), Cg, 2, K), np.float64)
    sentinel = np.zeros((len(rows), Cg, 2, K), bool)
    for modes, depth, offset in _code_ranges(bits, Cg):
        count = 2 * Cg * (modes.stop - modes.start)
        packed = _extract_codes(payload, offset, (count * depth + 7) // 8)
        raw = unpack_bits(packed, depth, count).reshape(-1, Cg, 2, modes.stop - modes.start)
        sentinel[..., modes] = raw == ESCAPE_CODE            # the RAW code, before the offset-binary subtraction
        out[..., modes] = raw.astype(np.int32) - 2 ** (depth - 1)
    seed = dither_rec["seed"] if "seed" in dither_rec else seeds
    u = dither(_dither_seed(seed, int(dither_rec["generation"])), indices, int(dither_rec["window"]), (Cg, 2, K))
    decoded = (out - u) * steps
    if sentinel.any() or escape_value.size:
        _apply_escapes(decoded, sentinel, escape_index, escape_value)
    return rows, decoded


def _escape_list(arrays, record, name, shape):
    """``(index, value)`` of the escape list stored beside code tensor ``name``, checked
    against the record's ``escapes`` count and for ascending, duplicate-free keys inside ``shape`` (the code tensor's
    ``(n, C_g, 2, K)``). A record without ``escapes`` (an older shard) states 0 and stores no escape tensors."""
    stated = record["escapes"] if "escapes" in record else 0   # lab: fallback-ok an older shard has no escape list
    if not _integer(stated) or stated < 0:
        raise WeightedFieldRefused("weighted_field_tensors", f"{name}: escapes {stated!r} is not a count")
    index = arrays.get(name + "_escape_index")
    value = arrays.get(name + "_escape_value")
    if (index is None) != (value is None):
        raise WeightedFieldRefused("weighted_field_tensors",
                                   f"{name} stores one of the two escape tensors only")
    if index is None:
        index, value = np.empty((0, 4), np.int64), np.empty(0, np.float64)
    else:
        index, value = np.asarray(index), np.asarray(value)
    if index.ndim != 2 or index.shape[1:] != (4,) or index.dtype != np.int64 or value.shape != index.shape[:1] \
            or value.dtype != np.float64:
        raise WeightedFieldRefused("weighted_field_tensors",
                                   f"{name}: the escape tensors {index.shape} {index.dtype}, {value.shape} "
                                   f"{value.dtype} are not (E, 4) int64 and (E,) float64")
    if len(index) != stated:
        raise WeightedFieldRefused("weighted_field_escape_count_mismatch",
                                   f"{name}: the descriptor states {stated} escapes, the tensors hold "
                                   f"{len(index)}")
    if len(index) and (np.any(index < 0) or np.any(index >= np.asarray(shape))):
        raise WeightedFieldRefused("weighted_field_tensors",
                                   f"{name}: an escape key lies outside the code tensor {tuple(shape)}")
    if len(index) > 1:
        # lexicographic order of the keys == C order of the code tensor; a repeat is no increase
        step = np.diff(index, axis=0)
        first = np.argmax(step != 0, axis=1)
        lead = step[np.arange(len(step)), first]
        if np.any(np.all(step == 0, axis=1) | (lead < 0)):
            raise WeightedFieldRefused("weighted_field_escape_order",
                                       f"{name}: the escape keys are not strictly ascending")
    if not np.isfinite(value).all():
        raise WeightedFieldRefused("weighted_field_escape_nonfinite", f"{name}: escape values must be finite")
    return index, value


def _apply_escapes(decoded, sentinel, index, value):
    """Write each escape's exact value at its key; every key must be at a code ``0`` and every code ``0`` at a key."""
    keys = tuple(index.T)
    if not np.all(sentinel[keys]):
        raise WeightedFieldRefused("weighted_field_escape_unused",
                                   f"{int(np.count_nonzero(~sentinel[keys]))} escape entries sit at a code other than 0")
    covered = np.zeros(sentinel.shape, bool)
    covered[keys] = True
    if np.any(sentinel & ~covered):
        raise WeightedFieldRefused("weighted_field_escape_missing",
                                   f"{int(np.count_nonzero(sentinel & ~covered))} codes are 0 with no escape entry")
    decoded[keys] = value


def host_components(modes):
    """``(..., 12, K)`` field channels in the canonical order (:data:`~dmipy_replay.replay.field.CHANNEL_NAMES`) of
    stored ``(..., 2, K)`` outside-field components ``(Re S, Im S)``: ``iso_P_xx = -Re/2``, ``iso_P_yy = Re/2``,
    ``iso_P_xy = Im/2``, ``aniso_G_xx = Re/12``, ``aniso_G_yy = -Re/12``, ``aniso_G_xy = -Im/12``, the rest zero."""
    re, im = np.moveaxis(np.asarray(modes, np.float64), -2, 0)
    zero = np.zeros_like(re)
    return np.stack((zero, -re / 2, re / 2, im / 2, zero, zero, re / 12, -re / 12, zero, -im / 12, zero, zero),
                    axis=-2)
