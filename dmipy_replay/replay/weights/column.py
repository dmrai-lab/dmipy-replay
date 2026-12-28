"""Decode the four stored levels of the membrane-trial column.

**The cells.** The producer accumulates, per walker and per (object, band) cell it had a trial in, the crossings
granted ``ng`` and the trial **modes** ``S_j = sum u T_j(2 u / u_max - 1)``, ``j = 0 .. M - 1`` (``u`` the unit
overshoot; :mod:`~dmipy_replay.replay.weights.basis`; the arrays keep the name ``U``). A read needs the cells at the
resolution of its target only: the column stores each time **segment** (``bands_per_segment`` bands, the path columns'
segment) at four **levels** (:data:`LEVELS`), the sums of the cells over what the level does not resolve:

- ``walker``: one row per walker (objects and bands summed): a uniform read, and a time schedule that changes only at
  segment edges;
- ``object``: per walker, one entry per object met (bands summed): a per-object read;
- ``band``: per walker, one entry per band with a trial (objects summed): a schedule uniform over objects;
- ``cell``: per walker, one entry per object met with its band mask, one value per (object, band) cell: any schedule.

**The rounding.** ``S_j`` is stored as ``q = floor(S_j / step_j + xi)``, ``xi`` uniform on [0, 1) and independent of
everything else: ``E[q step_j | S] = S_j`` exactly, and the rounding error lies in an interval of width ``step_j``. A
read's log weight is linear in ``S`` per cell, so its error is bounded per read by Hoeffding's lemma
(:func:`~dmipy_replay.replay.weights.reader.cell_terms`): unbiased at first order, a deterministic second-order bound.
The modes ``j >= 1`` are stored as residuals against ``rho_j q_0 step_0 / step_j`` (:func:`predict_modes`).

**The header is self-describing** (:data:`HEADER_FIELDS`, :func:`check_header`; the keys are exactly those of the replay-pack
format's weight column, Sec. 9.5.15): beside the layout, the steps and the predictors it holds the pack's ``length_m`` and
``step_s`` (the units of ``u`` and of the band edges), the writer's declarations (``coin_bits``, ``p_rel_error``,
``bounce_budget``, ``stochastic_rounding`` ``{seed}``, ``sealed_objects``) and the ``reference``: per design the walkers it draws,
the nodes of its reference density ``rungs`` (K, n_objects) in ``kappa*`` (each walker walked at one node, so the marginal weight
over the nodes is an exact sum), their probabilities ``fractions`` (a fraction of 0 is allowed: a rung that was offered and never drawn; a negative one, or
fractions that do not sum to 1, are refused) and, for K > 1, the ``seed`` of the keyed hash rule
(weights-format Sec. 7.1: :func:`own_reference`). A design that draws per (walker, object) states its ``rule``
(:data:`OBJECT_NODE_RULE`: the simulator's integer node rule, its thresholds and the stable index of the design's first
walker), and its ``fractions`` are the realised node masses those thresholds define; a design per walker may state a
``rule`` (an object, the writer's account of the density), which is not read. The pack stores no table in the header: a stored
design states ``rungs_shape`` and ``rungs_sha256`` and the pack holds the table once as a tensor; the header a read holds,
the one checked here, carries each design's ``rungs`` taken from it (:func:`~dmipy_replay.replay.weights.pack.resolve_header`).
A read needs the column alone; a column missing a field, holding one that cannot be what it says,
or holding a key the format does not have, is refused by name (``weights_header_field_missing`` /
``weights_header_field_invalid``), never completed from a default. A segment the reference walk did not reach stores no byte (an
empty walker chunk) and decodes to no row.

NumPy and the client's codec (:mod:`dmipy_replay.replay.codec`) only.
"""
from __future__ import annotations

from dataclasses import dataclass

import math
from typing import Any, TYPE_CHECKING

import numpy as np

from .. import codec as lab
from .. import features
from .rung import rung_of

if TYPE_CHECKING:
    from .seeded import SeededReference

#: level -> (objects resolved, bands resolved)
LEVELS = {"walker": (False, False), "object": (True, False), "band": (False, True), "cell": (True, True)}

#: the refusals of a read against the column, by name (the reader's are in :data:`~dmipy_replay.replay.weights.reader.REFUSALS`)
REFUSALS = {
    "design_mask_mismatch": "the stored design selection disagrees with its declaration",
    "design_table_mismatch": "the seeded reference table or density disagrees with its declaration",
    "weights_level_too_coarse": "the target changes inside a cell of the level asked for (objects or bands it sums)",
    "weights_codec_lane_overflow": "an integer of the column does not fit the codec's 16-bit lane: a larger step or "
                                   "shorter segments",
    "weights_header_field_missing": "the column's header lacks a field a read needs (named): it is not completed from "
                                    "a default",
    "weights_header_field_invalid": "a field of the column's header cannot be what it states (named)",
    "weights_prefix_not_fair": "a read on a walker prefix is a fair sample only if the walkers are stored in random order, "
                               "which the pack does not declare (compression.precision_tiers.walkers_shuffled)",
    "weights_codec_stream_mismatch": "a stream holds bytes for a walker chunk that has no entry: the stream and the "
                                     "counts are not of the same column",
    "weights_epoch_design_not_read": "the header states a time-switched (epoch) reference design: the client reads "
                                     "designs that draw a rung per walker or per (walker, object) over the whole read "
                                     "only",
    "weights_horizon_beyond_column": "the read lasts longer than the steps the column's band edges cover (a reference "
                                     "walked to a shorter horizon states its edges cut at the walk's end)",
    "weights_column_absent": "the object read carries no weight column, so no permeability can be stated on it (a view of a "
                             "columnar pack carries none: state it on the pack itself)",
    "weights_column_inconsistent": "the replay pack's weight column, its channel block and its tier flag disagree, or "
                                   "the column is not of this walk (named)",
    "weights_reference_impermeable": "every rung of the column's reference is 0: no read at another permeability is "
                                     "defined on it (a crossing path has no reference weight)",
    "weights_rung_table_missing": "the column's designs state a rung table (rungs_shape, rungs_sha256) the replay pack "
                                  "does not carry as its tensor wref_rungs_d<i>",
    "weights_rung_table_mismatch": "a rung table tensor wref_rungs_d<i> is not the float64 table of the shape and "
                                   "SHA-256 its designs state",
    # the header-level refusals of every object header (:mod:`~dmipy_replay.replay.features`), the column's header among them
    **features.REFUSALS,
}

#: the header's fields, all required and no other (the format's weight column, Sec. 9.5.15); ``levels`` per level ``steps``
#: (M,) and ``rho`` (M - 1,); ``stochastic_rounding`` ``{seed}``; ``reference`` ``{designs}``, each design ``walkers``
#: ``[start, stop)``, ``kind``, ``rungs`` (K, n_objects), ``fractions`` (K,), ``seed`` for K > 1 (and never for K = 1) and
#: ``rule``: required for a design per (walker, object) (:data:`OBJECT_NODE_RULE`), optional and not read for one per walker
HEADER_FIELDS = ("n_walkers", "n_objects", "band_edges", "bands_per_segment", "n_segments", "n_modes", "u_max",
                 "length_m", "step_s", "chunk_walkers", "coin_bits", "p_rel_error", "bounce_budget", "stochastic_rounding",
                 "levels", "sealed_objects", "reference")
#: the header's optional fields: ``requires``, the features a reader must implement (absent or ``[]``: none;
#: :func:`~dmipy_replay.replay.features.refuse_unsupported_features`)
#: and ``rung_rule``, the name of the rule the writer formed the rung table by (:data:`RUNG_RULES`; required at 64 bits)
HEADER_OPTIONAL = (features.REQUIRES, "rung_rule")
#: per ``coin_bits`` the one rule a writer forms the rung table by. The read takes the stored table, never the rule
RUNG_RULES = {32: "rung_float32_kappa_factor_x_length_over_D/1", 64: "rung_float64_kappa_over_D_x_radius_x_factor/1"}
LEVEL_FIELDS = ("steps", "rho")
DESIGN_FIELDS = ("walkers", "kind", "rungs", "fractions")
#: a design's keys beside :data:`DESIGN_FIELDS`: the keyed hash rule's ``seed`` (required for K > 1) and the writer's ``rule``
#: (required for a design per (walker, object))
DESIGN_OPTIONAL = ("seed", "rule")
DESIGN_A_DIGEST = "design_a_mask_sha256"


def has_walker_sets(header):
    reference = header.get("reference") if isinstance(header, dict) else None
    designs = reference.get("designs") if isinstance(reference, dict) else None
    return isinstance(designs, list) and any(isinstance(d, dict) and isinstance(d.get("walkers"), dict)
                                             for d in designs)


def walker_set_spans(designs, n):
    """Validate the shard spans and return their designs in file order."""
    groups: list[list[dict[str, Any]]] = []
    edge = 0
    for d in designs:
        w = d["walkers"]
        if not isinstance(w, dict) or set(w) != {"domain", "span", "seed", "blocks", "n", "mask_sha256", DESIGN_A_DIGEST}:
            raise CodecRefusal("design_mask_mismatch", "each seeded design must state a walker set")
        span, blocks = w["span"], w["blocks"]
        digests = (w["mask_sha256"], w[DESIGN_A_DIGEST])
        if not (w["domain"] == "reference-design/1" and isinstance(span, list) and len(span) == 2
                and all(_is_int(x) for x in span) and 0 <= span[0] < span[1] <= n
                and _is_int(w["n"]) and 0 < w["n"] <= span[1] - span[0]
                and _is_int(w["seed"]) and 0 <= w["seed"] < 2 ** 64
                and all(isinstance(digest, str) and len(digest) == 64
                        and all(c in "0123456789abcdef" for c in digest) for digest in digests)
                and isinstance(blocks, list) and blocks):
            raise CodecRefusal("design_mask_mismatch", f"invalid walker set on span {span!r}")
        for b in blocks:
            if not (isinstance(b, dict) and set(b) == {"v", "pool", "n", "n_A", "total", "threshold"}
                    and all(_is_int(b[k]) for k in ("v", "n", "n_A", "total", "threshold"))
                    and isinstance(b["pool"], str) and b["pool"] and b["v"] >= 0
                    and 0 < b["n"] <= b["total"] and 0 <= b["n_A"] <= b["total"]
                    and 0 <= b["threshold"] <= 2 ** 64):
                raise CodecRefusal("design_table_mismatch", f"invalid block on span {span}")
        keys = [(b["pool"], b["v"]) for b in blocks]
        if keys != sorted(set(keys)) or sum(b["n"] for b in blocks) != span[1] - span[0]:
            raise CodecRefusal("design_table_mismatch", f"blocks do not partition span {span} in walk order")
        if groups and groups[-1][0]["walkers"]["span"] == span:
            group = groups[-1]
            first = group[0]["walkers"]
            if (len(group) != 1 or group[0]["kind"] != "walker" or d["kind"] != "walker_object"
                    or any(first[k] != w[k] for k in ("seed", "blocks"))):
                raise CodecRefusal("design_mask_mismatch", f"complementary designs disagree on span {span}")
            group.append(d)
        else:
            if span[0] != edge:
                raise CodecRefusal("design_mask_mismatch", f"walker sets do not tile the pack at {edge}")
            groups.append([d])
            edge = span[1]
    if edge != n:
        raise CodecRefusal("design_mask_mismatch", f"walker sets tile {edge} of {n} walkers")
    for group in groups:
        a, b = group[0]["walkers"]["span"]
        if sum(d["walkers"]["n"] for d in group) != b - a:
            raise CodecRefusal("design_mask_mismatch", f"walker sets do not partition span {[a, b]}")
    return groups
#: the ``rule`` of a design per (walker, object): exactly these keys. ``name`` ``"object_nodes/1"``: the simulator's object
#: nodes (node ``i`` of the hash's 53-bit ``m`` is ``#{j < K - 1 : tau_j <= m}``); ``index_first`` (integer >= 0) the
#: simulator's stable index of the design's first walker, the run's indices consecutive (walker ``w`` of the design is hashed
#: at ``index_first + (w - walkers[0])``); ``thresholds`` the ``K - 1`` integers ``tau_j``, non-decreasing in ``[0, 2^53]``.
#: The design's ``fractions`` are then exactly the realised masses ``(tau_i - tau_{i-1}) 2^-53`` (``tau_{-1} = 0``,
#: ``tau_{K-1} = 2^53``)
OBJECT_NODE_RULE = ("name", "index_first", "thresholds")
#: the ``rule.name`` of :data:`OBJECT_NODE_RULE`
OBJECT_NODE_RULE_NAME = "object_nodes/1"
#: what a design draws its rung per: one rung for the whole walker, or per (walker, object)
KINDS = ("walker", "walker_object")


class CodecRefusal(ValueError):
    def __init__(self, name, detail=""):
        if name not in REFUSALS:
            raise KeyError(name)
        self.name = name
        super().__init__(f"{name}: {REFUSALS[name]}" + (f" ({detail})" if detail else ""))


def _is_int(v):
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


def _is_number(v):
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) and _finite(v)


def _finite(value):
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _numeric_vector(value, length):
    return isinstance(value, (list, tuple, np.ndarray)) and (not isinstance(value, np.ndarray) or value.ndim == 1) and len(value) == length and all(
        _is_number(item) for item in value
    )


def reject_epoch_design(design, path):
    if "epoch" in str(design.get("kind", "")) or any("epoch" in key for key in design):
        raise CodecRefusal("weights_epoch_design_not_read", path)


def _no_other_keys(node, path, allowed):
    """Refused by name (``weights_header_field_invalid``): a key of ``node`` the format does not have (a header-level
    ``seed`` among them: the rounding's seed is ``stochastic_rounding.seed``)."""
    extra = [k for k in node if k not in allowed]
    if extra:
        raise CodecRefusal("weights_header_field_invalid",
                           ", ".join(f"{path}{k}" for k in extra) + ": not a field of the weight column")


def check_header(h):
    """The header ``h`` itself, unless it lacks a field a read needs, holds one that cannot be what it states or holds a key
    the format does not have: refused by name (``weights_header_field_missing`` names the absent fields, dotted as
    ``reference.designs[0].rungs``; ``weights_header_field_invalid`` the first field that cannot be right or is not the
    format's; ``weights_epoch_design_not_read`` a time-switched design; ``feature_not_supported`` a ``requires`` listing a
    feature this reader does not implement, ``requires_invalid`` one that is not a list of strings, checked first). A field
    is never completed from a default. The
    writer's declarations (``coin_bits``, ``p_rel_error``, ``bounce_budget``, ``stochastic_rounding``) are checked for their
    form only; the read does not use them."""
    if not isinstance(h, dict):
        raise CodecRefusal("weights_header_field_invalid", "header: an object")
    try:
        features.refuse_unsupported_features(h, "the weight column's header")
    except features.FeatureRefusal as refusal:          # refused as every other fault of the header is: a CodecRefusal
        raise CodecRefusal(refusal.name, refusal.detail) from refusal
    miss = [f for f in HEADER_FIELDS if f not in h]
    if miss:
        raise CodecRefusal("weights_header_field_missing", ", ".join(miss))
    _no_other_keys(h, "", HEADER_FIELDS + HEADER_OPTIONAL)
    n, n_obj, M = h["n_walkers"], h["n_objects"], h["n_modes"]
    for f in ("n_walkers", "n_objects", "bands_per_segment", "n_segments", "n_modes", "chunk_walkers", "bounce_budget"):
        if not _is_int(h[f]) or h[f] < 1:
            raise CodecRefusal("weights_header_field_invalid", f"{f} = {h[f]!r}: a positive integer")
    for f in ("u_max", "length_m", "step_s"):
        if not _is_number(h[f]) or h[f] <= 0:
            raise CodecRefusal("weights_header_field_invalid", f"{f} = {h[f]!r}: a positive number")
    if not _is_int(h["coin_bits"]) or not 32 <= h["coin_bits"] <= 64:
        raise CodecRefusal("weights_header_field_invalid", f"coin_bits = {h['coin_bits']!r}: an integer from 32 to 64")
    if h["coin_bits"] == 64 and "rung_rule" not in h:
        raise CodecRefusal("weights_header_field_missing", "rung_rule")
    if "rung_rule" in h and (h["coin_bits"] not in RUNG_RULES or h["rung_rule"] != RUNG_RULES[h["coin_bits"]]):
        raise CodecRefusal("weights_header_field_invalid",
                           f"rung_rule = {h['rung_rule']!r}: not the rule of coin_bits = {h['coin_bits']}")
    if not _is_number(h["p_rel_error"]) or not 0 < h["p_rel_error"] < 1:
        raise CodecRefusal("weights_header_field_invalid", f"p_rel_error = {h['p_rel_error']!r}: a number in (0, 1)")
    sr = h["stochastic_rounding"]
    if not isinstance(sr, dict):
        raise CodecRefusal("weights_header_field_invalid", f"stochastic_rounding = {sr!r}: an object {{seed}}")
    if "seed" not in sr:
        raise CodecRefusal("weights_header_field_missing", "stochastic_rounding.seed")
    _no_other_keys(sr, "stochastic_rounding.", ("seed",))
    if not _is_int(sr["seed"]) or sr["seed"] < 0:
        raise CodecRefusal("weights_header_field_invalid", f"stochastic_rounding.seed = {sr['seed']!r}: an integer >= 0")
    sealed = h["sealed_objects"]
    if not isinstance(sealed, list) or not all(_is_int(o) and 0 <= o < n_obj for o in sealed) \
            or len(set(sealed)) != len(sealed):
        raise CodecRefusal("weights_header_field_invalid",
                           f"sealed_objects = {sealed!r}: distinct integers in [0, n_objects = {n_obj})")
    e = h["band_edges"]
    if (not isinstance(e, (list, tuple, np.ndarray)) or (isinstance(e, np.ndarray) and e.ndim != 1)
            or len(e) < 2 or not all(_is_int(x) and x >= 0 for x in e)
            or any(b <= a for a, b in zip(e, e[1:]))):
        raise CodecRefusal("weights_header_field_invalid", "band_edges: strictly increasing step indices")
    if h["n_segments"] != -(-(len(e) - 1) // h["bands_per_segment"]):
        raise CodecRefusal("weights_header_field_invalid", "n_segments: not the bands' count over bands_per_segment")
    lv = h["levels"]
    if not isinstance(lv, dict):
        raise CodecRefusal("weights_header_field_invalid", f"levels: a dict over {tuple(LEVELS)}")
    if "walker" not in lv:
        raise CodecRefusal("weights_header_field_missing", "levels.walker (the walker level carries the trial counts)")
    _no_other_keys(lv, "levels.", LEVELS)
    for k, v in lv.items():
        if not isinstance(v, dict):
            raise CodecRefusal("weights_header_field_invalid", f"levels.{k}: an object")
        miss = [f"levels.{k}.{f}" for f in LEVEL_FIELDS if f not in v]
        if miss:
            raise CodecRefusal("weights_header_field_missing", ", ".join(miss))
        _no_other_keys(v, f"levels.{k}.", LEVEL_FIELDS)
        if not _numeric_vector(v["steps"], M) or any(x <= 0 for x in v["steps"]):
            raise CodecRefusal("weights_header_field_invalid", f"levels.{k}.steps: (n_modes,) positive")
        if not _numeric_vector(v["rho"], M - 1):
            raise CodecRefusal("weights_header_field_invalid", f"levels.{k}.rho: (n_modes - 1,)")
    ref = h["reference"]
    if not isinstance(ref, dict):
        raise CodecRefusal("weights_header_field_invalid", "reference: an object")
    if "designs" not in ref:
        raise CodecRefusal("weights_header_field_missing", "reference.designs")
    _no_other_keys(ref, "reference.", ("designs",))
    ds = ref["designs"]
    if not isinstance(ds, list) or not ds:
        raise CodecRefusal("weights_header_field_invalid", "reference.designs: a non-empty list")
    sets = has_walker_sets(h)
    tables: dict[int, np.ndarray] = {}
    checked_fractions: set[tuple] = set()
    checked_nodes: set[tuple] = set()
    edge = 0
    for i, d in enumerate(ds):
        path = f"reference.designs[{i}]"
        if not isinstance(d, dict):
            raise CodecRefusal("weights_header_field_invalid", f"{path}: an object")
        reject_epoch_design(d, path)
        miss = [f"reference.designs[{i}].{f}" for f in DESIGN_FIELDS if f not in d]
        if miss:
            raise CodecRefusal("weights_header_field_missing", ", ".join(miss))
        _no_other_keys(d, f"reference.designs[{i}].", DESIGN_FIELDS + DESIGN_OPTIONAL)
        if "rule" in d and not isinstance(d["rule"], dict):
            raise CodecRefusal("weights_header_field_invalid", f"reference.designs[{i}].rule = {d['rule']!r}: an object")
        span = d["walkers"]
        if not sets:
            if not isinstance(span, (list, tuple)) or len(span) != 2 or not all(_is_int(x) for x in span):
                raise CodecRefusal("weights_header_field_invalid", f"{path}.walkers: two integer endpoints")
            a, b = span
            if a != edge or b <= a:
                raise CodecRefusal("weights_header_field_invalid",
                                   f"reference.designs[{i}].walkers: the designs must tile the walkers in order")
            edge = b
        table_id = id(d["rungs"])
        first = table_id not in tables
        if first:
            try:
                rungs = np.asarray(d["rungs"], np.float64)
            except (ValueError, TypeError, OverflowError) as error:
                raise CodecRefusal("weights_header_field_invalid", f"{path}.rungs: a numeric table") from error
            if (rungs.ndim != 2 or rungs.shape[1] != n_obj or rungs.shape[0] < 1
                    or not np.all(np.isfinite(rungs)) or np.any(rungs < 0)):
                raise CodecRefusal("weights_header_field_invalid",
                                   f"{path}.rungs: (K, n_objects) non-negative")
            tables[table_id] = rungs
        else:
            rungs = tables[table_id]
        fractions = d["fractions"]
        # Designs in many shards can state the same probabilities. Cache
        # only plain numeric sequences, so equality cannot hide a type error.
        key = None
        if isinstance(fractions, (list, tuple)) and len(fractions) == rungs.shape[0] \
                and set(map(type, fractions)) <= {int, float}:
            key = tuple(fractions)
        if key is None or key not in checked_fractions:
            if (not _numeric_vector(fractions, rungs.shape[0]) or any(x < 0 for x in fractions)
                    or abs(np.asarray(fractions, np.float64).sum() - 1.0) > 1e-9):
                raise CodecRefusal("weights_header_field_invalid",
                                   f"{path}.fractions: (K,) non-negative, summing to 1 to 1e-9")
            if key is not None:
                checked_fractions.add(key)
        if d["kind"] not in KINDS or (rungs.shape[0] == 1 and d["kind"] != "walker"):
            raise CodecRefusal("weights_header_field_invalid",
                               f"reference.designs[{i}].kind: one of {KINDS}; 'walker' for one rung")
        if rungs.shape[0] > 1 and "seed" not in d:
            raise CodecRefusal("weights_header_field_missing", f"reference.designs[{i}].seed")
        if rungs.shape[0] == 1 and "seed" in d:
            raise CodecRefusal("weights_header_field_invalid", f"reference.designs[{i}].seed: stated for one rung")
        if "seed" in d and (not _is_int(d["seed"]) or d["seed"] < 0):
            raise CodecRefusal("weights_header_field_invalid", f"reference.designs[{i}].seed = {d['seed']!r}: an integer >= 0")
        if first and np.any(rungs[:, sealed] != 0):
            raise CodecRefusal("weights_header_field_invalid",
                               f"reference.designs[{i}].rungs: not 0 on the sealed objects {sealed}")
        if d["kind"] == "walker_object":
            check_object_node_rule(d, path, checked_nodes=checked_nodes, fraction_key=key)
    if sets:
        walker_set_spans(ds, n)
    elif edge != n:
        raise CodecRefusal("weights_header_field_invalid", f"reference.designs: tile {edge} walkers, the pack has {n}")
    return h


def check_object_node_rule(d, path, *, checked_nodes=None, fraction_key=None):
    """Refused by name (``weights_header_field_invalid``) unless the design ``d`` (per (walker, object), K > 1 nodes)
    states its ``rule`` exactly as :data:`OBJECT_NODE_RULE` and its ``fractions`` are the masses the rule's thresholds
    realise, bit for bit: ``fractions[i] == (tau_i - tau_{i-1}) 2^-53`` (``tau_{-1} = 0``, ``tau_{K-1} = 2^53``). The
    requested fractions the thresholds were formed from are never the header's masses."""
    rule = d.get("rule")
    if not isinstance(rule, dict) or sorted(rule) != sorted(OBJECT_NODE_RULE):
        raise CodecRefusal("weights_header_field_invalid",
                           f"{path}.rule = {rule!r}: a design per (walker, object) states its rule, exactly the keys "
                           f"{OBJECT_NODE_RULE}")
    if rule["name"] != OBJECT_NODE_RULE_NAME:
        raise CodecRefusal("weights_header_field_invalid", f"{path}.rule.name = {rule['name']!r}: {OBJECT_NODE_RULE_NAME!r}")
    if not _is_int(rule["index_first"]) or rule["index_first"] < 0:
        raise CodecRefusal("weights_header_field_invalid",
                           f"{path}.rule.index_first = {rule['index_first']!r}: an integer >= 0")
    K = len(d["fractions"])
    tau = rule["thresholds"]
    node_key = None
    if isinstance(tau, list) and len(tau) == K - 1 and set(map(type, tau)) <= {int} and fraction_key is not None:
        node_key = tuple(tau), fraction_key
        if checked_nodes is not None and node_key in checked_nodes:
            return
    if (not isinstance(tau, list) or len(tau) != K - 1 or not all(_is_int(t) and 0 <= t <= 2 ** 53 for t in tau)
            or any(b < a for a, b in zip(tau[:-1], tau[1:]))):
        raise CodecRefusal("weights_header_field_invalid",
                           f"{path}.rule.thresholds: K - 1 = {K - 1} non-decreasing integers in [0, 2^53]")
    edges = [0] + [int(t) for t in tau] + [2 ** 53]
    realised = np.ldexp(np.diff(np.asarray(edges, dtype=np.int64)).astype(np.float64), -53)
    if fraction_key is None:
        numeric = np.fromiter(map(_is_number, d["fractions"]), dtype=bool, count=K)
        values = np.asarray([float(f) if valid else np.nan for f, valid in zip(d["fractions"], numeric)])
    else:
        values = np.asarray(fraction_key, np.float64)
    wrong = np.flatnonzero(values != realised)
    if wrong.size:
        j = int(wrong[0])
        f = d["fractions"][j]
        raise CodecRefusal("weights_header_field_invalid",
                           f"{path}.fractions[{j}] = {f!r}: not the realised mass (tau_{j} - tau_{j - 1}) 2^-53 = "
                           f"{realised[j]!r} of rule.thresholds")
    if checked_nodes is not None and node_key is not None:
        checked_nodes.add(node_key)


def predict_modes(q1, rho, steps):
    """The integer predictor of ``q_m`` (m >= 2) from ``q_1``: ``floor(rho_m q_1 step_1 / step_m + 1/2)``."""
    c = np.asarray(rho, np.float64) * steps[0] / np.asarray(steps[1:], np.float64)
    return np.floor(q1[:, None].astype(np.float64) * c[None, :] + 0.5).astype(np.int64)



#: the lanes a stream of the column states: 8 or 16 bits, and 32 for a ``q1`` beyond 16 bits (a long segment at a fine step)
LANES = (8, 16, 32)


def check_lane(bits):
    if not _is_int(bits) or bits not in LANES:
        raise CodecRefusal("weights_codec_stream_mismatch", f"a stream states the lane {bits!r}; the column's lanes are {LANES}")


def unpack_chunk(rec, c, n):
    """The ``n`` entries of walker chunk ``c`` of the stream ``rec`` (``(bits, bytes, chunk byte offsets)``), int64: the
    bytes of that chunk only. A chunk without an entry holds no byte (a segment the reference walk does not reach)."""
    bits, stream, off = rec
    check_lane(bits)
    n = int(n)
    if n == 0:
        if off[c + 1] != off[c]:
            raise CodecRefusal("weights_codec_stream_mismatch", f"chunk {c} has no entry and {off[c + 1] - off[c]} bytes")
        return np.zeros(0, np.int64)
    width = 1 << max(0, (n - 1).bit_length())
    piece = np.frombuffer(stream, np.uint8)[off[c]:off[c + 1]]
    depth = min(bits, lab.MAX_BITS)        # the column states a stream's LANE; the codec takes a range's depth, and its 32-bit lane is the depths 17 to 24
    return lab.decode_chunks(piece, np.array([0, off[c + 1] - off[c]]), depth, width, n, (1,)).reshape(-1).astype(np.int64)


def unpack_stream(rec, row_bounds):
    """The whole stream ``rec``: every chunk through :func:`unpack_chunk` (``row_bounds``: the entry offsets at the chunk
    edges), joined."""
    parts = [unpack_chunk(rec, c, b - a) for c, (a, b) in enumerate(zip(row_bounds[:-1], row_bounds[1:]))]
    return np.concatenate(parts) if parts else np.zeros(0, np.int64)


@dataclass(frozen=True)
class Encoded:
    """An encoded column: ``header`` (the layout, the steps and predictors of each level) and ``streams``:
    ``(level, segment, field) -> (bits, bytes, chunk byte offsets)``."""
    header: dict
    streams: dict
    seeded_reference: SeededReference | None = None

    def nbytes(self, level=None, segments=None, fields=None):
        """Bytes stored (the streams and their chunk offset tables, int64) of a level, segments and fields."""
        t = 0
        for (lv, s, f), (_, b, off) in self.streams.items():
            if ((level is None or lv == level) and (segments is None or s in segments)
                    and (fields is None or f in fields)):
                t += len(b) + 8 * len(off)
        return t


def walker_chunks(n_walkers, chunk_walkers):
    """The walker chunks' edges ``0, cw, 2 cw, ..., n``: a stream holds one deflated chunk per walker chunk."""
    return np.unique(np.arange(0, n_walkers + chunk_walkers, chunk_walkers).clip(max=n_walkers))


def entry_bounds(enc, level, seg, field):
    """The entry offsets of a stream at the walker chunks' edges, from the level's ``count`` stream (and, for the
    cell level's values, the groups' band masks)."""
    h = enc.header
    n = h["n_walkers"]
    wb = walker_chunks(n, h["chunk_walkers"])
    if level == "walker" or field == "count":
        return wb
    cnt = unpack_stream(enc.streams[(level, seg, "count")], wb)
    if level == "cell" and field not in ("obj", "mask"):
        mask = unpack_stream(enc.streams[(level, seg, "mask")], np.r_[0, np.cumsum(cnt)][wb])
        cnt = np.bincount(np.repeat(np.arange(n), cnt), _popcount(mask), n).astype(np.int64)
    return np.r_[0, np.cumsum(cnt)][wb]


def _popcount(v):
    v = np.asarray(v, np.int64)
    return ((v[:, None] >> np.arange(16)[None, :]) & 1).sum(1) if v.size else np.zeros(0, np.int64)



def load(path):
    """The :class:`Encoded` of :func:`save`."""
    from ..container import loads_header

    z = np.load(path, allow_pickle=False)
    header = loads_header(bytes(z["header"]))
    streams = {}
    for k in z.files:
        parts = k.split("/")
        if len(parts) == 4:
            lv, s, f, bits = parts
            streams[(lv, int(s), f)] = (int(bits), z[k].tobytes(), z[k + "/off"])
    return Encoded(header, streams)


@dataclass(frozen=True)
class Column:
    """A decoded level over some segments, one row per stored cell: ``walker``, ``seg``, ``obj`` (None where the level
    sums objects), ``band`` (the global band index; None where it sums the segment's bands), ``ng``, ``U`` (n, M) the
    decoded modes, ``steps`` (M,) their rounding steps."""
    level: str
    n_walkers: int
    walker: np.ndarray
    seg: np.ndarray
    obj: np.ndarray | None
    band: np.ndarray | None
    ng: np.ndarray
    U: np.ndarray
    steps: np.ndarray
    u_max: float
    bands_per_segment: int


def prefix_header(header, n):
    """The header of the column's first ``n`` walkers: ``n_walkers = n`` and the reference's designs cut to them (a design
    that starts at or beyond ``n`` dropped, the last kept one ending at ``n``). A walker's rung is a function of the pack's
    seed and its own index (Sec. 7.1 of the format), so every kept walker's reference is unchanged."""
    h = check_header(header)
    n = int(n)
    if not 1 <= n <= h["n_walkers"]:
        raise ValueError(f"a prefix of 1..{h['n_walkers']} walkers; got {n}")
    if n == h["n_walkers"]:
        return h
    if has_walker_sets(h):
        # A prefix retains the full block mixture and its committed denominator.
        return h
    ds = [dict(d, walkers=[d["walkers"][0], min(d["walkers"][1], n)]) for d in h["reference"]["designs"] if d["walkers"][0] < n]
    return check_header(dict(h, n_walkers=n, reference=dict(h["reference"], designs=ds)))


def decode_chunk(enc, level, segments, c, n_keep):
    """The :class:`Column` of ``level`` over ``segments`` for walker chunk ``c`` alone, of its first ``n_keep`` walkers
    (the rows of the walkers of the chunk beyond are dropped): only that chunk's bytes of each stream are decoded, and the
    rows are in segment order. ``walker`` is the index **within the chunk** (the chunk's first walker is
    ``walker_chunks(...)[c]``) and the column's ``n_walkers`` is ``n_keep``. What a read holds of the column at one time:
    the rows of one chunk, never those of the others."""
    return chunk_column(check_header(enc.header), enc.streams, level, segments, c, n_keep)


def chunk_column(h, streams, level, segments, c, n_keep):
    """:func:`decode_chunk` of the streams ``streams`` under the header ``h`` as :func:`check_header` returned it: what
    a read that checks its header once calls for each walker chunk."""
    M, cw, bps = h["n_modes"], h["chunk_walkers"], h["bands_per_segment"]
    n_chunks = (h["n_walkers"] + cw - 1) // cw
    if not 0 <= c < n_chunks:
        raise ValueError(f"walker chunk {c}: the column has {n_chunks}")
    n = min(cw, h["n_walkers"] - c * cw)
    if not 1 <= int(n_keep) <= n:
        raise ValueError(f"walker chunk {c} holds {n} walkers; keeping {n_keep}")
    lv = h["levels"][level]
    st, rho = np.asarray(lv["steps"]), lv["rho"]
    parts = {k: [] for k in ("walker", "seg", "obj", "band", "ng", "q")}
    for s in segments:
        def read(field, entries):
            return unpack_chunk(streams[(level, s, field)], c, entries)
        obj = band = None
        if level == "walker":
            walker, rows = np.arange(n), n
        else:
            count = read("count", n)
            if level == "cell":
                groups = int(count.sum())
                g_obj, g_mask = read("obj", groups), read("mask", groups)
                g_walker = np.repeat(np.arange(n), count)
                bit = (g_mask[:, None] >> np.arange(bps)[None, :]) & 1
                gi, bi = np.nonzero(bit)
                walker, obj, band = g_walker[gi], g_obj[gi], bi + s * bps
                rows = len(gi)
            else:
                walker, rows = np.repeat(np.arange(n), count), int(count.sum())
                key = read("obj" if LEVELS[level][0] else "band", rows)
                obj, band = (key, None) if LEVELS[level][0] else (None, key + s * bps)
        q = [read("q1", rows)]
        if M > 1:
            guess = predict_modes(q[0], rho, st)
            q += [read(f"q{m + 1}", rows) + guess[:, m - 1] for m in range(1, M)]
        parts["walker"].append(walker)
        parts["seg"].append(np.full(len(walker), s))
        parts["ng"].append(read("ng", rows))
        parts["q"].append(np.stack(q, 1))
        parts["obj"].append(obj)
        parts["band"].append(band)
    join = lambda k: None if parts[k][0] is None else np.concatenate(parts[k])  # noqa: E731
    col = Column(level, int(n_keep), join("walker"), join("seg"), join("obj"), join("band"), join("ng"),
                 join("q") * st[None, :], st, h["u_max"], bps)
    if n_keep == n:
        return col
    keep = col.walker < n_keep                                               # rows stay in segment order
    pick = lambda a: None if a is None else a[keep]  # noqa: E731
    from dataclasses import replace
    return replace(col, walker=col.walker[keep], seg=col.seg[keep], obj=pick(col.obj), band=pick(col.band),
                   ng=col.ng[keep], U=col.U[keep])


def decode(enc, level, segments, n_walkers=None):
    """The :class:`Column` of ``level`` over ``segments`` of the first ``n_walkers`` walkers (all by default), every
    walker's rows: :func:`decode_chunk` of each segment and walker chunk, the walkers' indices made the column's (read it
    with :func:`prefix_header`). The reference a chunked read is compared to; a read never holds it
    (:meth:`~dmipy_replay.replay.weights.read.WeightsColumn.read_horizons`)."""
    h = check_header(enc.header)
    n_all = h["n_walkers"]
    n_keep = n_all if n_walkers is None else int(n_walkers)
    if not 1 <= n_keep <= n_all:
        raise ValueError(f"a prefix of 1..{n_all} walkers; got {n_keep}")
    edges = walker_chunks(n_all, h["chunk_walkers"])
    chunks = [(c, int(edges[c]), min(int(edges[c + 1]), n_keep) - int(edges[c]))
              for c in range(len(edges) - 1) if edges[c] < n_keep]
    got = [(decode_chunk(enc, level, [s], c, m), lo) for s in segments for c, lo, m in chunks]
    join = lambda k: None if getattr(got[0][0], k) is None else np.concatenate([getattr(p, k) for p, _ in got])  # noqa: E731
    first = got[0][0]
    return Column(level, n_keep, np.concatenate([p.walker + lo for p, lo in got]), join("seg"), join("obj"), join("band"),
                  join("ng"), join("U"), first.steps, first.u_max, first.bands_per_segment)


def _read_chunks(h, streams, level, segments, n, size):
    """Yield decoded walker batches in segment order, decoding each storage chunk once."""
    cw = h["chunk_walkers"]
    if size == cw:
        for first in range(0, n, cw):
            yield first, chunk_column(h, streams, level, segments, first // cw, min(cw, n - first))
        return

    from dataclasses import replace
    loaded_at = -1
    for first in range(0, n, size):
        last = min(first + size, n)
        parts = []
        start = first
        while start < last:
            storage_first = start // cw * cw
            storage_last = min(storage_first + cw, n)
            if storage_first != loaded_at:
                storage = chunk_column(h, streams, level, segments, start // cw, storage_last - storage_first)
                loaded_at = storage_first
            stop = min(storage_last, last)
            if start == storage_first and stop == storage_last:
                part = storage
            else:
                keep = (storage.walker >= start - storage_first) & (storage.walker < stop - storage_first)
                pick = lambda a: None if a is None else a[keep]  # noqa: E731
                part = replace(storage, walker=storage.walker[keep], seg=storage.seg[keep], obj=pick(storage.obj),
                               band=pick(storage.band), ng=storage.ng[keep], U=storage.U[keep])
            parts.append((part, storage_first - first))
            start = stop
        if len(parts) == 1:
            part, offset = parts[0]
            yield first, replace(part, n_walkers=last - first, walker=part.walker + offset)
            continue
        seg = np.concatenate([part.seg for part, _ in parts])
        order = seg.argsort(kind="stable")
        join = lambda name: None if getattr(storage, name) is None else np.concatenate(  # noqa: E731
            [getattr(part, name) for part, _ in parts])[order]
        walker = np.concatenate([part.walker + offset for part, offset in parts])[order]
        yield first, replace(storage, n_walkers=last - first, walker=walker, seg=seg[order], obj=join("obj"),
                             band=join("band"), ng=join("ng"), U=join("U"))


def cell_kappa(col, table, band_edges):
    """Per row of ``col``, the permeability of ``table`` ``(n_bands, n_objects)`` (per band and object; a scalar per
    band for a uniform table, broadcast). Refused by name (``weights_level_too_coarse``) where the table changes inside
    what a row sums: objects (object-summed levels) or the segment's bands (band-summed levels)."""
    tab = np.asarray(table, np.float64)
    n_bands = len(band_edges) - 1
    if tab.ndim == 1:
        tab = tab[:, None]
    if tab.shape[0] != n_bands:
        raise ValueError(f"table has {tab.shape[0]} bands, the column {n_bands}")
    bps = col.bands_per_segment
    segs = np.unique(col.seg)
    if col.obj is None and np.any(tab.max(1) != tab.min(1)):
        rows = np.nonzero(tab.max(1) != tab.min(1))[0]
        hit = np.intersect1d(rows // bps, segs) if col.band is None else np.intersect1d(rows, col.band)
        if hit.size:
            raise CodecRefusal("weights_level_too_coarse", f"{col.level}: the target differs between objects")
    if col.band is None:
        for s in segs:
            blk = tab[s * bps:(s + 1) * bps]
            if np.any(blk != blk[0]):
                raise CodecRefusal("weights_level_too_coarse", f"{col.level}: the target changes inside segment {s}")
    return table_at(col, tab)


def table_at(col, table):
    """Per row of ``col``, the entry of ``table`` ``(n_bands, n_objects)`` (or ``(n_bands, 1)``, uniform in objects) at
    the row's band (a band-summed row: its segment's first band) and object (an object-summed row: object 0): the value
    :func:`cell_kappa` returns, without its refusals, for rows already held to the table by it."""
    tab = np.asarray(table, np.float64)
    if tab.ndim == 1:
        tab = tab[:, None]
    band = col.band if col.band is not None else col.seg * col.bands_per_segment
    return tab[band, row_objects(col) if tab.shape[1] > 1 else 0]


def row_objects(col):
    """Per row of ``col``, its object; 0 for every row of a level that sums objects."""
    return col.obj if col.obj is not None else np.zeros(len(col.walker), np.int64)


def rung_table(rungs_k, n_bands):
    """The table ``(n_bands, n_objects)`` of one rung (constant in time) :func:`cell_kappa` maps onto a column's rows."""
    return np.tile(np.asarray(rungs_k, np.float64)[None, :], (n_bands, 1))


def own_reference(header, col):
    """Per row of ``col``, the kappa* its walker was walked at: the walker's design (``reference.designs``) and the keyed
    hash rule (weights-format Sec. 7.1: one rung, or :func:`~dmipy_replay.replay.weights.rung.rung_of` of the design's
    seed and fractions at the walker[, object]), read at the row's object. A design per (walker, object) hashes its
    walker ``w`` at the simulator's stable index ``rule.index_first + (w - walkers[0])``; on the realised masses its
    ``fractions`` are, :func:`~dmipy_replay.replay.weights.rung.rung_index` is the simulator's integer rule (``u = m
    2^-53`` and every cumulative mass a multiple of ``2^-53``, exact), so the node is the simulator's bit for bit. Refused by name
    (``weights_level_too_coarse``) where the level cannot serve it: a rung per (walker, object) at a level that sums
    objects, or a rung table that differs between objects at one."""
    check_header(header)
    out = np.full(len(col.walker), np.nan)
    for i, d in enumerate(header["reference"]["designs"]):
        span = d["walkers"]
        if not isinstance(span, (list, tuple)) or len(span) != 2 or not all(_is_int(x) for x in span):
            raise CodecRefusal("weights_header_field_invalid", f"reference.designs[{i}].walkers: two integer endpoints")
        a, b = span
        sel = (col.walker >= a) & (col.walker < b)
        rungs = np.asarray(d["rungs"], np.float64)
        f = np.asarray(d["fractions"], np.float64)
        w = col.walker[sel]
        if len(f) == 1:
            k = np.zeros(len(w), np.int64)
        elif d["kind"] == "walker":
            k = rung_of(d["seed"], f, w)
        else:
            if col.obj is None:
                raise CodecRefusal("weights_level_too_coarse",
                                   f"{col.level}: design {i} draws a rung per (walker, object)")
            # the simulator's stable index of the walker: the run's first plus the walker's place in the run
            k = rung_of(d["seed"], f, d["rule"]["index_first"] + (w - a), col.obj[sel])
        if col.obj is None and np.any(rungs.max(1) != rungs.min(1)):
            raise CodecRefusal("weights_level_too_coarse", f"{col.level}: design {i}'s rungs differ between objects")
        out[sel] = rungs[k, col.obj[sel] if col.obj is not None else 0]
    return out


def head(col, end):
    """The first ``end`` rows of a decoded column (rows are in segment order: the rows of the segments up to a horizon)."""
    from dataclasses import replace
    pick = lambda a: None if a is None else a[:end]  # noqa: E731
    return replace(col, walker=col.walker[:end], seg=col.seg[:end], obj=pick(col.obj), band=pick(col.band),
                   ng=col.ng[:end], U=col.U[:end])
