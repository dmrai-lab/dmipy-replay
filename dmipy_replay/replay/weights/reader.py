"""Permeability by likelihood weights on a permeable reference walk.

The engine's permeable step draws its directions and lengths independently of kappa. At every encounter it makes a
trial ``p = x / (1 + x)``, ``x = (kappa / D) u``, ``u = 2 d_perp`` (``d_perp``: the overshoot past the membrane); a
granted trial flies on, a refused one reflects. Given the draws, a path is a function of its decisions, so the law of a
path at a permeability ``kappa`` is, up to factors that do not depend on kappa,

    q_kappa(path) = prod_c kappa_c^{N_c} * prod_trials 1 / (1 + (kappa_c / D) u),

``N_c`` the granted crossings of cell ``c`` (object x time band). ``log prod_trials (1 + x)`` is
``sum_j c_j(kappa_c) S_{c,j}`` (exact; :mod:`~dmipy_replay.replay.weights.basis`) with the cell's **trial modes** ``S_j = sum u T_j(2 u / u_max
- 1)``, ``j = 0 .. M - 1``, the Chebyshev modes of the trial variable on its whole range ``[0, u_max]`` (the arrays keep
the name ``U``). A path walked at ``kappa_ref`` is read at ``kappa'`` with the weight ``W = q_kappa' / q_kappa_ref``
(:func:`log_weight`); ``E_ref[W F] = E_target[F]`` for every path functional ``F``. Several references read together by
the balance heuristic ``W = q' / sum_k f_k q_k`` (:func:`mixture_log_weight`) are exact as well.

**The column** (per walker, per cell): ``ng`` (crossings granted, integer) and ``U`` (``(C, M)`` modes), and the
column's ``u_max`` (the deterministic bound of ``u``). The modes are kappa-free: a reference at ``kappa_ref = 0`` (the
impermeable pack) is a rung like any other; ``kappa_ref`` is stated per walker and cell by the caller.

**What a read states** (:class:`WeightsReadPlan`): the value (the
control-variate estimate), the statistical error (the read's own standard error, carrying ``V``), the truncation bound
as the one deterministic term, flags, refusals. A read is served with its error or refused by name
(:data:`REFUSALS`); nothing stands in silently for a missing input.

This module imports numpy, :mod:`~dmipy_replay.replay.weights.basis` and the column (:mod:`~dmipy_replay.replay.weights.column`: the header and its checks) only. ``E[W^2]`` and the variance ``V`` are predicted from light-tailed statistics of the
read's own column (:func:`predicted_second_moment`, :func:`predicted_v`, :func:`predicted_v_blocks`), never from the sample ``E[W^2]``, which
under-reads where the tail is not sampled (memo A.3). The sample's tail is diagnosed beside it: the read's effective sample
size and the generalized-Pareto shape ``k-hat`` of its largest weights (:func:`pareto_khat`), flagged above
:data:`KHAT_FLAG` and refused at or above :func:`khat_threshold` of the read's size (the card: served only where k-hat < 0.7);
a read whose own floor (its standard error) exceeds the ``floor_max`` it is held to is refused by name. A read of a
certified columnar object is served iff (a) its ``v_raw``, the certificate's own predictor at the read's walker count,
is at most the certificate's line ``n_v x sd_limit^2`` (:func:`certificate_v_line`; above it
``weights_variance_exceeds_budget``), (b) ``k-hat`` is below its threshold and (c) its floor is at most ``floor_max``;
every other read's ``V`` is held to ``V_SAFETY x v_raw <= v_budget <= BUDGET_MAX``, as before. The limit is the
certificate's PROMISE (:func:`certified_floor_max`): a certified columnar object's reads are held to the per-voxel limit
its ``certificate.json`` states (``figures.sd_limit``, read when the layout is opened), which a caller may tighten and
never loosen. A certified ``.rpk`` header states no per-voxel limit (its floors are measurements, not a promise), so its
reads are held to the caller's ``floor_max`` alone; an uncertified pack's reads likewise. Every read states its floor.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import numpy as np

from . import basis as wb
from .column import CodecRefusal, _read_chunks, cell_kappa, check_header, has_walker_sets, head, row_objects

#: the refusals by name: the read is not served
REFUSALS = {
    "weights_variance_exceeds_budget": "the predicted variance factor V of the read exceeds the read's budget (a "
                                       "certified columnar object's: v_raw above its certificate's line n_v x "
                                       "sd_limit^2; any other read's: V_SAFETY x v_raw above v_budget)",
    "weights_reference_path_impossible": "a walker granted crossings at a reference permeability of 0",
    "weights_reference_zero_for_ratio": "the variance predictor divides by the reference permeability, which is 0",
    "weights_all_weights_zero": "every walker's weight is 0: no stored path has the target's law",
    "weights_reference_impermeable": "every reference rung is zero and the target has a positive permeability",
    "weights_mt_time_varying_not_read": "magnetization transfer with a time-varying permeability is outside this tier",
    "weights_every_wall_sealed": "one permeability above zero is asked of a pack in which no wall leaks",
    "weights_similarity_view_not_read": "a weighted read requires the walked time and length scales",
    "weights_band_straddled": "the target schedule changes inside a stored band",
    "weights_target_outside_declared_range": "the target is outside the column's declared permeability range; "
                                             "pass allow_uncertified=True to request an uncertified read",
    "weights_budget_beyond_validated_range": "the read asks for a variance budget above BUDGET_MAX: beyond it the "
                                             "predictor is not validated and the sample's own standard error is not "
                                             "trustworthy either",
    "weights_voxel_without_walkers": "a voxel of the read holds no walker: it has no estimate",
    "weights_voxel_too_few_walkers": "a voxel of the read holds one walker, or one walker of a start pool: its standard "
                                     "error has no estimate",
    "weights_walker_off_grid": "a walker of the read starts in no voxel of the partition",
    "weights_tail_too_heavy": "the generalized-Pareto shape k-hat of the read's largest weights exceeds the "
                              "threshold min(1 - 1/log10 S, KHAT_REFUSE) of its S weights: the weights' variance is "
                              "not finite in effect and the read's standard error is not trustworthy",
    "weights_tail_sample_too_small": "the read holds fewer than KHAT_MIN_SAMPLE weights: it has no tail diagnostic, "
                                     "and its standard error is not trusted without one",
    "weights_floor_exceeds_maximum": "the read's own floor (its statistical standard error) exceeds the floor_max it is "
                                     "held to (a certified columnar object's certificate.json figures.sd_limit, or the "
                                     "caller's): the read is not served at that floor, even inside its variance budget",
    "weights_floor_max_above_certificate": "the caller's floor_max is above the per-voxel limit the certified object's "
                                           "certificate states (certificate.json figures.sd_limit): a caller may "
                                           "tighten the certificate's limit, never loosen it",
    "weights_certificate_limit_absent": "the columnar object is certified but its certificate.json states no per-voxel "
                                        "limit (figures.sd_limit, for this object's manifest): the limit a weighted "
                                        "read is held to is the certificate's promise, and it is not guessed",
}
#: the flags a served read carries beside its stated error
FLAGS = {
    "weights_truncation_exceeds_limit": "the truncation bound exceeds tol x the read's statistical error: served "
                                        "with its stated bound",
    "weights_mean_inconsistent": "mean(W) differs from 1 by more than 4 of its own standard errors, or (standard "
                                 "error 0, weights not all exactly 1) differs from 1 at all",
    "weights_quantisation_exceeds_limit": "the quantisation bias bound exceeds tol x the read's statistical error: "
                                          "served with its stated bound",
    "weights_beta_in_sample": "the control variate's coefficient is fitted in sample: an O(1/N) bias, statistical "
                              "(cross-fit it for an exact estimator)",
    "weights_tail_heavy": "the generalized-Pareto shape k-hat of the read's largest weights exceeds KHAT_FLAG: the "
                          "weights' variance may not be finite, the standard error converges slowly (a served read's "
                          "heavy_tail states the coverage measured in this band: docs/research/psis.md)",
    "weights_tail_not_fitted": "the read's M + 1 largest weights are equal: the tail has no spread, no generalized-Pareto "
                               "shape is fitted (k-hat None) and the largest weight is the (M+1)-th largest",
}
#: the certificate's factor on the light-tailed predictor ``v_raw``: ``v_predicted = V_SAFETY x v_raw``. The largest
#: factor the data need among reads whose measured cost is <= 10 is 1.63 (3-D, one rung 0.5 on spread3.5) and 1.17 (slab);
#: 2.0 leaves a margin
V_SAFETY = 2.0
#: the largest variance budget a read may ask for: the predictor is validated against measured costs up to 10. It and
#: ``v_budget`` are the variance gate of a ``.rpk`` (certified or not) and of an uncertified pack's read; a certified
#: columnar object's read is gated by its certificate's own line instead (:func:`certificate_v_line`), and its
#: ``v_budget`` is still checked against ``BUDGET_MAX`` (refused above it, as before) and stated, but serves nothing
BUDGET_MAX = 10.0
#: where a certified columnar object's certificate states the per-voxel limit a weighted read of it is held to
#: (:func:`certified_floor_max`): ``certificate.json`` ``figures.sd_limit``, the PROMISE (not a measured floor such as
#: ``fidelity.per_voxel.floor_median``), read when the layout is opened (:class:`CertificateLimit`). The reader card: a
#: weighted read is served only where its own floor is within the limit and k-hat < 0.7; the limit is the certificate's
CERTIFICATE_LIMIT_KEY = "figures.sd_limit"
#: the source a plan states where a certified ``.rpk`` pack's read is held to no limit: its header states no per-voxel
#: limit (only measured floors), so 0.3.1 refuses none of its reads for the floor; the gap is ticketed for the spec
RPK_NO_LIMIT = ("none: a certified .rpk header states no per-voxel limit (its floors are measurements, not a promise); "
                "held to the caller's floor_max alone")
#: ``|mean(W) - 1| / se`` beyond which a read carries ``weights_mean_inconsistent``
MEAN_W_Z = 4.0
#: the tail shape ``k-hat`` (:func:`pareto_khat`, the regularised value) above which a served read carries
#: ``weights_tail_heavy``: above 1/2 the raw ratios' variance is infinite (PSIS, Sec. 3.2.3: the paper cited at
#: :func:`pareto_khat_fit`)
KHAT_FLAG = 0.5
#: the cap of the sample-size-dependent threshold :func:`khat_threshold` ``min(1 - 1 / log10 S, 0.7)`` (PSIS, Algorithm 1
#: and eq. 13), at or above which the read's statistical term is refused (``weights_tail_too_heavy``): the card serves
#: a read only where k-hat < 0.7
KHAT_REFUSE = 0.7
#: the fewest weights with a tail diagnostic: :func:`khat_threshold` is defined for ``S >= 10`` (PSIS, eq. 13); a
#: smaller read is refused ``weights_tail_sample_too_small``
KHAT_MIN_SAMPLE = 10
#: the weight, in tail observations, of the prior on ``k`` centred at :data:`KHAT_PRIOR_CENTRE` that regularises the
#: Zhang-Stephens estimate (PSIS, Appendix G): ``k = (M k_raw + 10 x 0.5) / (M + 10)``
KHAT_PRIOR_WEIGHT = 10
KHAT_PRIOR_CENTRE = 0.5


#: :attr:`WeightsReadPlan.heavy_tail`: the floor qualification of a served read with ``KHAT_FLAG <= k-hat <
#: KHAT_REFUSE``, with the measured coverage behind it (``docs/research/psis.md``, Sec. 3)
HEAVY_TAIL = ("the weights' tail shape k-hat is between 0.5 and 0.7, so their variance may not be finite and the stated "
              "floor is the sample's standard error, not a finite-variance SD; measured on 539 such reads of a 30-cell "
              "pack, 95 % intervals from this standard error covered a full-N reference in 0.974 / 0.953 of sub-reads "
              "at N/4 / N/16, against nominal 0.976 / 0.957 (docs/research/psis.md)")


class WeightsRefusal(ValueError):
    """A read refused by name; ``name`` is a key of :data:`REFUSALS`. ``tails``: the :class:`TailDiagnostic` of every
    read refused for its tail (``weights_tail_too_heavy``, ``weights_tail_sample_too_small``), each stated in the
    message as well; empty where no read is refused for its tail."""

    def __init__(self, name, detail="", *, tails=()):
        if name not in REFUSALS:
            raise KeyError(name)
        self.name = name
        self.detail = detail
        self.tails = tuple(tails)
        if not all(isinstance(t, TailDiagnostic) for t in self.tails):
            raise TypeError("tails: TailDiagnostic records")
        super().__init__(f"{name}: {REFUSALS[name]}" + (f" ({detail})" if detail else ""))

    def __reduce__(self):
        # Spawned reads transfer the constructor arguments and exception state.
        return type(self), (self.name, self.detail), self.__dict__


@dataclass(frozen=True)
class TailDiagnostic:
    """The tail diagnostic of a read refused for its tail: the read's ``observable``, its ``refusal``
    (``weights_tail_too_heavy`` or ``weights_tail_sample_too_small``), ``S`` its weights, and (None below
    :data:`KHAT_MIN_SAMPLE`, where a read has no tail diagnostic) ``M`` the tail size (:func:`pareto_tail_size`),
    ``khat_raw`` and ``khat`` the Zhang-Stephens and the regularised shape (:func:`pareto_khat_fit`) and ``threshold``
    (:func:`khat_threshold`) the ``k-hat`` from which a read of ``S`` weights is refused (served strictly below)."""
    observable: str
    refusal: str
    S: int
    M: int | None
    khat_raw: float | None
    khat: float | None
    threshold: float | None

    def __str__(self):
        if self.refusal == "weights_tail_sample_too_small":
            return (f"{self.observable}: S = {self.S} weights, fewer than KHAT_MIN_SAMPLE = {KHAT_MIN_SAMPLE}: no tail "
                    f"size M, no k-hat, no threshold")
        return (f"{self.observable}: S = {self.S}, M = {self.M}, k-hat {self.khat!r} (raw {self.khat_raw!r}) above the "
                f"threshold min(1 - 1/log10 S, {KHAT_REFUSE:g}) = {self.threshold!r}")


# ---------------------------------------------------------------------------------------------------------------------
# the log weight
# ---------------------------------------------------------------------------------------------------------------------

def _coefficient_gap(kn, kd, u_max, M):
    """``a_j = c_j(kappa_den) - c_j(kappa_num)`` per cell, ``kn.shape + (M,)``, and the distinct values and their indices
    ``(n_val, n_at, d_val, d_at)``. The coefficients are functions of the permeabilities alone, and a column takes a handful
    of distinct values (the target's table, the rungs): each is evaluated once per distinct value and indexed."""
    d_val, d_at = np.unique(kd, return_inverse=True)
    n_val, n_at = np.unique(kn, return_inverse=True)
    d_at, n_at = d_at.reshape(kd.shape), n_at.reshape(kn.shape)
    a = wb.coefficients(d_val, u_max, M)[d_at] - wb.coefficients(n_val, u_max, M)[n_at]          # (..., M)
    return a, (n_val, n_at, d_val, d_at)


def cell_interval(U, kappa_num, kappa_den, u_max, steps):
    """Per cell, the rounding's pointwise interval on ``log q_num / q_den``: ``sum_j |a_j| steps_j`` (``a_j`` as in
    :func:`cell_terms`). The decoded ``U_j`` is the unrounded sum plus an error in an interval of width ``steps_j``, and the
    log ratio is linear in ``U`` with the coefficients ``a_j``, so its rounding error is at most this, for every rounding
    (zero for a float column, or where ``kappa_num = kappa_den``)."""
    U = np.asarray(U, np.float64)
    M = U.shape[-1]
    st = np.asarray(steps, np.float64)
    if st.shape != (M,) or np.any(st < 0):
        raise ValueError(f"steps must be (M,) = ({M},) and non-negative")
    kn = np.broadcast_to(np.asarray(kappa_num, np.float64), U.shape[:-1])
    kd = np.broadcast_to(np.asarray(kappa_den, np.float64), U.shape[:-1])
    a, _ = _coefficient_gap(kn, kd, u_max, M)
    return np.sum(np.abs(a) * st, -1)


def cell_terms(ng, U, kappa_num, kappa_den, u_max, steps):
    """Per cell ``(log q_num / q_den, truncation remainder, quantisation exponent)``.

    ``ng`` (n,) crossings, ``U`` (n, M) trial modes (:mod:`~dmipy_replay.replay.weights.basis`), ``kappa_num``, ``kappa_den`` (broadcast to
    (n,)) in the units of ``1 / u``; ``steps`` (M,) the column's rounding steps (:mod:`~dmipy_replay.replay.weights.column`: ``U`` stochastically
    rounded, the error of ``U_j`` in an interval of width ``steps[j]``), zeros for a float column. The series is truncated
    at ``M`` modes; the remainder of a cell is at most ``(U_0 + steps[0])`` times ``basis.tail_bound`` (zero where
    ``kappa_num = kappa_den``). The quantisation exponent is Hoeffding's ``sum_j a_j^2 steps_j^2 / 8`` (``a_j = c_j(kappa_den)
    - c_j(kappa_num)`` the cell's coefficient of ``U_j`` in the log ratio): the rounding error ``e`` of the log ratio has
    ``1 <= E[exp(t e) | path] <= exp(t^2 B)``.

    Refused by name: ``weights_reference_path_impossible`` where ``kappa_den = 0`` and ``ng > 0``. ``log q_num / q_den =
    -inf`` where ``kappa_num = 0`` and ``ng > 0``."""
    ng = np.asarray(ng)
    U = np.asarray(U, np.float64)
    M = U.shape[-1]
    st = np.asarray(steps, np.float64)
    if st.shape != (M,) or np.any(st < 0):
        raise ValueError(f"steps must be (M,) = ({M},) and non-negative")
    kn = np.broadcast_to(np.asarray(kappa_num, np.float64), ng.shape)
    kd = np.broadcast_to(np.asarray(kappa_den, np.float64), ng.shape)
    if np.any(kn < 0) or np.any(kd < 0):
        raise ValueError("a negative permeability")
    made = ng > 0
    if np.any(made & (kd == 0)):
        raise WeightsRefusal("weights_reference_path_impossible")
    with np.errstate(divide="ignore", invalid="ignore"):
        lead = np.where(made, ng * np.log(np.where(kd > 0, kn / np.where(kd > 0, kd, 1.0), 1.0)), 0.0)
    a, (n_val, n_at, d_val, d_at) = _coefficient_gap(kn, kd, u_max, M)
    lr = lead + np.sum(a * U, -1)
    pair, at_pair = np.unique(n_at * len(d_val) + d_at, return_inverse=True)
    tail = wb.tail_bound(n_val[pair // len(d_val)], d_val[pair % len(d_val)], u_max, M)
    rem = (U[..., 0] + st[0]) * tail[at_pair.reshape(kn.shape)]
    qexp = np.sum(a * a * st * st, -1) / 8.0
    return lr, rem, qexp


#: the elements (rungs x rows x modes) of one block of :func:`rung_terms` and :func:`rung_compensators`: their working
#: arrays stay a few MB whatever the number of rungs
RUNG_BLOCK_ELEMENTS = 1 << 18


def _rung_blocks(K, n, M):
    """The rungs ``0 .. K - 1`` in blocks of at most :data:`RUNG_BLOCK_ELEMENTS` / (n M) (at least one rung)."""
    kb = max(1, RUNG_BLOCK_ELEMENTS // max(1, n * M))
    return [(a, min(a + kb, K)) for a in range(0, K, kb)]


#: the bytes a :class:`RungTable` holds per node and object: its float64 rungs and their int32 index (below 2^31 distinct
#: values)
RUNG_TABLE_BYTES = 12


class RungTable:
    """The rungs ``(K, n_objects)`` of a reference density (``rungs``) with their distinct values ``vals`` (sorted) and
    ``index`` ``(K, n_objects)``, each entry's position in ``vals``: formed once per read, so that the rows of a chunk
    index them without sorting."""

    def __init__(self, rungs):
        self.rungs = np.asarray(rungs, np.float64)
        self.vals, at = np.unique(self.rungs, return_inverse=True)
        self.index = at.reshape(self.rungs.shape).astype(np.int32 if len(self.vals) < 2 ** 31 else np.int64)


def _distinct(codes, size):
    """``(np.unique(codes), its inverse)`` of integer codes in ``[0, size)``, by a table of the codes present where that
    table is small beside them."""
    codes = np.asarray(codes, np.int64)
    if size <= 4 * codes.size + 65536:
        seen = np.zeros(int(size), bool)
        seen[codes] = True
        return np.flatnonzero(seen), (np.cumsum(seen) - 1)[codes]
    u, inv = np.unique(codes, return_inverse=True)
    return u, inv.reshape(codes.shape)


def rung_terms(ng, U, kappa_num, table, obj, u_max, steps):
    """:func:`cell_terms` and :func:`cell_interval` of every rung of ``table`` (:class:`RungTable`) at once, the rung's
    permeability of each row its entry at the row's object ``obj`` ``(n,)``: ``(log ratio, truncation remainder,
    quantisation exponent, rounding interval)``, each ``(K, n)``, row ``k`` that of ``(ng[k], U, kappa_num,
    table.rungs[k, obj])``. ``ng`` ``(K, n)``, ``U`` ``(n, M)``, ``kappa_num`` ``(n,)``. The coefficients and the tail
    bounds are evaluated once per distinct permeability (and pair) of the rows, as :func:`cell_terms` evaluates them per
    call; every entry is the number those functions return for its rung. Refused as :func:`cell_terms` is, at the first
    rung where it would be."""
    return _rung_terms(ng, U, kappa_num, table, obj, u_max, steps)


#: the shared in-memory cache of :class:`_ReadRungBasis`: the basis is a pure function of the target values, the
#: objects, the rung tables, ``u_max`` and the level's steps, so a read whose (target, header, level) another read
#: already prepared -- another shard of the same pack, or another horizon set -- reuses it bit for bit instead of
#: re-evaluating every (target, rung) pair. Keyed by the SHA-256 of those arguments (:func:`_basis_key`); bounded to
#: :data:`_BASIS_CACHE_MAX` entries (the oldest dropped). ``cache=False`` on :meth:`ReferenceTerms._prepare_basis`
#: builds without it.
_BASIS_CACHE = {}
_BASIS_CACHE_MAX = 64


def _basis_key(targets, objects, tables, u_max, steps):
    """The cache key of a :class:`_ReadRungBasis`: the SHA-256 of the target values, the objects, every rung table's
    ``vals``, ``rungs`` and ``index``, ``u_max`` and the steps -- the arguments alone."""
    m = hashlib.sha256()
    m.update(np.ascontiguousarray(targets, np.float64).tobytes())
    m.update(np.ascontiguousarray(objects, np.int64).tobytes())
    m.update(np.float64(u_max).tobytes())
    m.update(np.ascontiguousarray(steps, np.float64).tobytes())
    for t in tables:
        m.update(np.ascontiguousarray(t.vals, np.float64).tobytes())
        m.update(np.ascontiguousarray(t.rungs, np.float64).tobytes())
        m.update(np.ascontiguousarray(t.index).tobytes())
    return m.digest()


class _ReadRungBasis:
    """Basis terms for the (target, rung) pairs the read's level and segments can reach."""

    def __init__(self, targets, objects, tables, u_max, steps):
        self.targets, at = np.unique(targets, return_inverse=True)
        den = np.unique(np.concatenate([table.vals for table in tables]))
        self.coef_n = wb.coefficients(self.targets, u_max, len(steps))
        self.coef_d = wb.coefficients(den, u_max, len(steps))
        self.n_den = len(den)
        self.den = den
        self.den_index = {table: np.searchsorted(den, table.vals) for table in tables}
        # Only pair a target with the rungs at objects where that target is used.
        n_objects = tables[0].rungs.shape[1]
        sites = np.unique(at.reshape(-1) * n_objects + objects)
        target_at, obj = np.divmod(sites, n_objects)
        pairs = [np.unique(target_at * self.n_den + self.den_index[table][table.index[:, obj]]) for table in tables]
        self.pairs = np.unique(np.concatenate(pairs))
        self.tail, self.qexp, self.delta = (np.empty(len(self.pairs)) for _ in range(3))
        # The quadrature has a working array per pair and node.
        for first in range(0, len(self.pairs), 8192):
            part = slice(first, first + 8192)
            a, b = np.divmod(self.pairs[part], self.n_den)
            self.tail[part] = wb.tail_bound(self.targets[a], den[b], u_max, len(steps))
            gap = self.coef_d[b] - self.coef_n[a]
            self.qexp[part] = np.sum(gap * gap * steps * steps, -1) / 8.0
            self.delta[part] = np.sum(np.abs(gap) * steps, -1)


def _rung_terms(ng, U, kappa_num, table, obj, u_max, steps, basis=None):
    ng = np.asarray(ng)
    U = np.asarray(U, np.float64)
    M = U.shape[-1]
    st = np.asarray(steps, np.float64)
    if st.shape != (M,) or np.any(st < 0):
        raise ValueError(f"steps must be (M,) = ({M},) and non-negative")
    kd = table.rungs[:, obj]
    K, n = kd.shape
    kn = np.broadcast_to(np.asarray(kappa_num, np.float64), (n,))
    made = ng > 0
    neg = bool(np.any(kn < 0)) | np.any(kd < 0, 1)
    bad = neg | np.any(made & (kd == 0), 1)
    if np.any(bad):
        k = int(np.argmax(bad))
        if neg[k]:
            raise ValueError("a negative permeability")
        raise WeightsRefusal("weights_reference_path_impossible")
    if basis is None:
        du, d_at = _distinct(table.index[:, obj], len(table.vals))
        d_val = table.vals[du]
        n_val, n_at = np.unique(kn, return_inverse=True)
        n_at = n_at.reshape(-1)
        coef_d, coef_n = wb.coefficients(d_val, u_max, M), wb.coefficients(n_val, u_max, M)
        pair, at_pair = _distinct(n_at[None, :] * len(d_val) + d_at, len(n_val) * len(d_val))
        tail = wb.tail_bound(n_val[pair // len(d_val)], d_val[pair % len(d_val)], u_max, M)[at_pair]
        qexp, dl = (np.empty((K, n)) for _ in range(2))
    else:
        d_at = basis.den_index[table][table.index[:, obj]]
        n_at = np.searchsorted(basis.targets, kn)
        at_pair = np.searchsorted(basis.pairs, n_at[None, :] * basis.n_den + d_at)
        tail, qexp, dl = basis.tail[at_pair], basis.qexp[at_pair], basis.delta[at_pair]
        coef_d, coef_n = basis.coef_d, basis.coef_n
    with np.errstate(divide="ignore", invalid="ignore"):
        lead = np.where(made, ng * np.log(np.where(kd > 0, kn / np.where(kd > 0, kd, 1.0), 1.0)), 0.0)
    rem = (U[..., 0] + st[0]) * tail
    cn = coef_n[n_at][None, :, :]
    lr = np.empty((K, n))
    for a0, a1 in _rung_blocks(K, n, M):
        a = coef_d[d_at[a0:a1]] - cn                                            # (kb, n, M)
        lr[a0:a1] = lead[a0:a1] + np.sum(a * U, -1)
        if basis is None:
            qexp[a0:a1] = np.sum(a * a * st * st, -1) / 8.0
            dl[a0:a1] = np.sum(np.abs(a) * st, -1)
    return lr, rem, qexp, dl


def log_path_ratio(ng, U, kappa_num, kappa_den, u_max):
    """``(log q_num / q_den, bound)`` of each walker (the leading axes of ``ng``) from a float column: the cells'
    :func:`cell_terms` (last axis of ``ng``) summed. ``|log W(exact) - log W(returned)| <= bound`` for every walker (the
    truncation bound of :func:`cell_terms`). ``ng`` (..., C), ``U`` (..., C, M), the permeabilities broadcast
    to (..., C)."""
    ng = np.asarray(ng)
    lr, rem, _ = cell_terms(ng, U, kappa_num, kappa_den, u_max, np.zeros(np.shape(U)[-1]))
    return lr.sum(-1), rem.sum(-1)


def log_weight_cells(walker, n_walkers, ng, U, kappa_tgt, kappa_ref, u_max, steps):
    """``(log W, truncation bound, quantisation exponent)`` per walker (``(n_walkers,)``) from a sparse column, one row
    per cell (``walker`` (n,) its walker; the permeabilities per row): :func:`cell_terms` summed per walker. A walker
    without a row has ``log W = 0`` (no trial: its path has the same law at every permeability)."""
    lr, rem, qe = cell_terms(ng, U, kappa_tgt, kappa_ref, u_max, steps)
    w = np.asarray(walker, np.int64)
    lw = np.zeros(n_walkers)
    np.add.at(lw, w, lr)                                     # add.at: -inf propagates (bincount would give nan)
    return lw, np.bincount(w, rem, n_walkers), np.bincount(w, qe, n_walkers)


def log_weight(ng, U, kappa_tgt, kappa_ref, u_max):
    """``(log W, bound)`` of a read at ``kappa_tgt`` of paths walked at ``kappa_ref`` (one reference per walker and
    cell): ``log q_tgt / q_ref`` (:func:`log_path_ratio`). ``E_ref[W F] = E_target[F]``."""
    return log_path_ratio(ng, U, kappa_tgt, kappa_ref, u_max)


def mixture_log_weight(ng, U, kappa_tgt, kappa_ref, rung_kappa, fractions, u_max):
    """``(log W, bound)`` of the balance heuristic over references: ``W = q_tgt / sum_k f_k q_k``, every ``q`` on the
    walker's own path. ``rung_kappa`` ``(K, C)``: rung ``k``'s permeability per cell; ``fractions`` ``(K,)``: the share
    of the pooled walkers walked at each rung (positive, summing to 1); ``kappa_ref`` (N, C): each walker's own rung.
    The bound is the target's plus the largest rung's (a log-sum-exp of values each within their bound)."""
    rung_kappa = np.asarray(rung_kappa, np.float64)
    f = np.asarray(fractions, np.float64)
    if rung_kappa.ndim != 2 or len(f) != len(rung_kappa) or np.any(f <= 0) or not np.isclose(f.sum(), 1.0):
        raise ValueError("rung_kappa (K, C) with positive fractions (K,) summing to 1")
    lt, bt = log_path_ratio(ng, U, kappa_tgt, kappa_ref, u_max)
    lk, bk = [], []
    for k in range(len(f)):
        a, b = log_path_ratio(ng, U, rung_kappa[k][None, :], kappa_ref, u_max)
        lk.append(a)
        bk.append(b)
    lk = np.stack(lk, 1)                                                          # log q_k / q_ref(i), (N, K)
    mx = lk.max(1)
    if np.any(~np.isfinite(mx)):
        raise ValueError("a walker's own rung must be among the rungs (fractions and kappa_ref disagree)")
    lq = mx + np.log(np.sum(f[None, :] * np.exp(lk - mx[:, None]), 1))
    return lt - lq, bt + np.max(np.stack(bk, 1), 1)


def target_per_cell(kappa_table, band_edges, k_start, k_end):
    """The target permeability per (object, band) cell of bands ``k_start .. k_end - 1`` from a per-step table
    ``(n_steps, n_objects)``: ``(n_objects * (k_end - k_start),)`` in the column's cell order (object-major).
    Refused by name (``weights_band_straddled``) where the table changes inside a band."""
    tab = np.asarray(kappa_table, np.float64)
    e = np.asarray(band_edges)
    cols = []
    for b in range(k_start, k_end):
        seg = tab[e[b]:e[b + 1]]
        if not np.all(seg == seg[0]):
            raise WeightsRefusal("weights_band_straddled", f"band {b}")
        cols.append(seg[0])
    return np.stack(cols, 1).reshape(-1)                                          # (n_objects, k) -> object-major


# ---------------------------------------------------------------------------------------------------------------------
# the predicted variance
# ---------------------------------------------------------------------------------------------------------------------

def predicted_second_moment(U, kappa_tgt, kappa_ref, u_max):
    """Per walker, the light-tailed predictor of ``E_ref[W^2]``: ``exp(sum_c (r_c - 1)^2 A_c)``, ``r = kappa_tgt /
    kappa_ref`` and ``A_c = kappa_ref sum_j c_j'(kappa_ref) U_j`` the cell's crossing compensator (``sum over trials of
    x / (1 + x)``: the expected crossings given the path; memo A.3). ``U`` (..., C, M), the permeabilities broadcast to (..., C): the dense form of
    :func:`predicted_second_moment_cells`. Needs ``kappa_ref > 0`` (``weights_reference_zero_for_ratio``)."""
    U = np.asarray(U, np.float64)
    lead, C, M = U.shape[:-2], U.shape[-2], U.shape[-1]
    n = int(np.prod(lead, dtype=np.int64))
    kr = np.broadcast_to(np.asarray(kappa_ref, np.float64), U.shape[:-1]).reshape(-1)
    kt = np.broadcast_to(np.asarray(kappa_tgt, np.float64), U.shape[:-1]).reshape(-1)
    return predicted_second_moment_cells(np.repeat(np.arange(n), C), n, U.reshape(-1, M), kt, kr, u_max).reshape(lead)


def predicted_second_moment_cells(walker, n_walkers, U, kappa_tgt, kappa_ref, u_max):
    """:func:`predicted_second_moment` from a sparse column (one row per cell, ``walker`` its walker): per walker
    ``exp(sum_c (r_c - 1)^2 A_c)``; a walker without a row has 1."""
    U = np.asarray(U, np.float64)
    M = U.shape[-1]
    kr = np.broadcast_to(np.asarray(kappa_ref, np.float64), U.shape[:-1])
    kt = np.broadcast_to(np.asarray(kappa_tgt, np.float64), U.shape[:-1])
    if np.any(kr <= 0):
        raise WeightsRefusal("weights_reference_zero_for_ratio")
    A = kr * np.sum(wb.coefficient_slopes(kr, u_max, M) * U, -1)
    return np.exp(np.bincount(np.asarray(walker, np.int64), (kt / kr - 1.0) ** 2 * A, n_walkers))


def predicted_v(U, kappa_tgt, kappa_ref, u_max):
    """The read's tracked variance factor ``v_raw`` for a single reference: the walkers' mean of
    :func:`predicted_second_moment` (:func:`read_plan` applies :data:`V_SAFETY`)."""
    return float(np.mean(predicted_second_moment(U, kappa_tgt, kappa_ref, u_max)))


# ---------------------------------------------------------------------------------------------------------------------
# the predicted variance of a mixture read (a rung per walker, per (walker, object), both pooled)
# ---------------------------------------------------------------------------------------------------------------------
#
# Derivation.
#
# *The quantity.* The balance heuristic's weight is ``W = q' / m`` with ``m = sum over the pack's designs d of w_d m_d``
# the density of the pack's own paths, so ``E_pack[W^2] = integral q'^2 / m`` over path space: the same integral
# whoever draws the walkers. A design draws its rung independently per **block** ``b`` of the path's cells (a rung per
# walker: one block holding every cell; per (walker, object): one block per object; a time epoch splits a block
# further) and a path's density factorises over blocks, ``m_d = prod_b m_b``, ``m_b = sum_k f_k prod_{c in b} q_{k,c}``.
#
# *What carries from one rung.* For one rung the predictor is ``E[prod_trials (1 + (p' - p)^2 / (p (1 - p)))]`` with
# each trial's factor read as ``exp((r - 1)^2 p)``: the path's trials are summarised by their compensator ``A =
# sum p``, the crossings expected given the trials (:func:`cell_compensator`). That is the second moment of the
# likelihood ratio of two Poisson laws of the cell's granted crossings, ``N_c ~ Poisson(a)``: ``sum_N P'(N)^2 / P(N) =
# exp(a'^2 / a - 2 a' + a)``. The Poisson reading carries to a mixture unchanged: given the trials' loads, a cell's
# crossings under the pack are the *mixture* ``m_c(N) = sum_k f_k Poisson(N; a_k)`` over the rungs ``k`` (``a_k = A(kappa_k)``
# of the cell's trials) and the target's ``Poisson(N; a')`` (``a' = A(kappa')``), so a block of one **group** of cells
# (cells of one target permeability, whose crossings add) costs, per walker,
#
#     H = sum_N Poisson(N; a')^2 / sum_k f_k Poisson(N; a_k),                                   (1)
#
# a one-dimensional sum (:func:`poisson_mixture_second_moment`) over the group's total loads, and the walker's
# predicted second moment is the product of the blocks' ``H`` (blocks are independent draws; the loads are statistics
# of the path's trials, not of its rung). With one rung (1) is the single-rung predictor; with a rung 0 (a Poisson(0)
# mass at N = 0) and a target 0 it is ``1 / sum_k f_k exp(-a_k)``, at most ``1 / f_0``: the zero rung's bound.
#
# *Two or more groups in one block.* A rung per walker with a per-object target has one block and many groups ``g``;
# its ``N`` is a vector and ``m`` does not factorise. In the Poisson reading (each group's granted crossings Poisson at
# its compensator, independent across groups given the loads) the block's factor is the joint sum
#
#     H = sum_{N in Z^d} prod_g Poisson(N_g; a'_g)^2 / sum_k f_k prod_g Poisson(N_g; a_kg),                (2)
#
# summed on a grid of counts for up to :data:`GROUPS_EXACT` groups (:func:`poisson_mixture_second_moment_nd`). Above
# them, and where that sum has not converged, (2) is reduced to one dimension over the total ``n = |N|``. Given ``n``,
# the counts are multinomial: ``prod_g Poisson(N_g; a_g) = Poisson(n; A) Mult(N; n, pi)``, ``A = sum_g a_g`` and ``pi_g
# = a_g / A``; so with ``A' = sum_g a'_g``, ``Lambda_k = sum_g a_kg``, ``P'(n) = Poisson(n; A')``, ``P_k(n) =
# Poisson(n; Lambda_k)``, ``W(n) = sum_k f_k P_k(n)`` and ``w_k(n) = f_k P_k(n) / W(n)``, the denominator of (2) is
# ``W(n) sum_k w_k(n) M_k(N)`` (``M_k`` rung ``k``'s split law ``Mult(N; n, pi_k)``). ``1 / x`` is convex, so (Jensen)
# ``1 / sum_k w_k M_k <= sum_k w_k / M_k``, and ``sum_{|N| = n} Mult(N; n, pi')^2 / M_k(N) = s_k^n`` with
#
#     s_k = sum_g pi'_g^2 / pi_kg       (pi'_g = a'_g / A', pi_kg = a_kg / Lambda_k):
#
#     H <= sum_{n >= 0} P'(n)^2 / W(n)^2 sum_k f_k P_k(n) s_k^n                                            (3)
#
# (:func:`poisson_shared_node_second_moment`; the walker's factor of its block). (3) is an upper bound on (2), equal to
# it when every rung splits its load over the groups in the same proportions (``pi_k`` the same for every ``k``: loads
# linear in kappa, no saturation), and with one split ``s = 1 +`` the exposure-weighted squared coefficient of
# variation of the target over the groups. With saturation the rungs' splits differ and (3) is a looser bound (+52 %
# and +117 % in two strongly saturating three- and two-group cases; +0.2 % under mild saturation): never below (2). At ``n = 0`` every rung's factor is
# ``s_k^0 = 1``; for ``n >= 1`` a rung with load 0 on a group where the target's load is > 0 has ``s_k = inf`` and is
# dropped from the Jensen weights and from ``W(n)`` (a smaller denominator: still a bound), and a block where no rung
# is left has ``H = inf``. With one group, ``s_k = 1`` and (3) is (1). A walker with trials in one group of a block
# only has the exact factor (1).
#
# *Pooled designs.* ``m = sum_d s_d m_d`` (``s_d`` the design's share of the pack's walkers, its header count over the
# pack's) is not a product over blocks, but it is bounded walker by walker. For a fixed walker (its loads) the map
# ``m -> 1 / sum_N P'(N)^2 / m(N)`` is a weighted harmonic mean of the values ``m(N)``: concave and positively homogeneous
# of degree 1, hence superadditive, ``h(sum_d s_d m_d) >= sum_d s_d h(m_d)``. With ``H_{d,w} = sum_N P'(N)^2 / m_d(N)``
# design ``d``'s own factor on walker ``w``'s loads (the product of its blocks' factors, formed for EVERY walker whichever
# design walked it),
#
#     H_w = sum_N P'(N)^2 / sum_d s_d m_d(N)  <=  1 / sum_d (s_d / H_{d,w})                               (4)
#
# (:func:`pooled_log_second_moment`, in logs; the read's ``v_raw`` is the walkers' mean of it). The right side increases
# with each ``H_{d,w}``, so a design factor read by the bound (3) keeps (4) a bound. It is at most ``H_{d,w} / s_d`` for
# every ``d`` and with one design it is ``H_w``. The shares are the pack's (:attr:`Density.share`), those the weight ``W =
# q' / m`` is formed with: never a constant, never a group's. The combination is per walker, then averaged: the designs'
# means combined (or the least of ``C_d / s_d``) is a different, looser number (the harmonic mean is concave, so the mean
# of (4) is at most (4) of the means).
#
# *What it does not cover.* (i) The Poisson reading of a cell's crossings: a path recrosses a membrane (the crossings'
# variance over mean is 1.4 on a sample cell), so (1) is not an upper bound on the true ``E[W^2]`` and the certificate
# factor :data:`V_SAFETY` is an empirical margin; (ii) the loads are the walker's own trials' ``u`` and are taken
# independent of the rung that walked it; (iii) a block with more than :data:`GROUPS_EXACT` groups (or a joint sum
# not converged) is read by (3), whose premise is the Poisson reading of every group, independent across the groups
# given the loads, and which is exact only for proportional loads, an upper bound on (2) otherwise; (iv) a pack of
# designs is read by (4), the harmonic combination of the designs' per-walker factors, not by their joint sum.

def cell_compensator(U, kappa, u_max):
    """The compensator ``A(kappa) = kappa sum_j c_j'(kappa) S_j`` of cells with trial modes ``U`` (..., M): the sum
    over the cell's trials of ``x / (1 + x)``, the crossings expected at ``kappa`` given the trials (``kappa`` broadcast to
    ``U.shape[:-1]``; 0 where ``kappa`` is 0)."""
    U = np.asarray(U, np.float64)
    k = np.broadcast_to(np.asarray(kappa, np.float64), U.shape[:-1])
    return k * np.sum(wb.coefficient_slopes(k, u_max, U.shape[-1]) * U, -1)


def rung_compensators(U, table, obj, u_max):
    """:func:`cell_compensator` of every rung of ``table`` (:class:`RungTable`) at the rows' objects ``obj`` ``(n,)``:
    ``(K, n)``, row ``k`` that of ``table.rungs[k, obj]``, ``U`` ``(n, M)``; the slopes ``c_j'`` evaluated once per
    distinct permeability of the rows."""
    return _rung_compensators(U, table, obj, u_max)


def _rung_compensators(U, table, obj, u_max, slope=None):
    U = np.asarray(U, np.float64)
    k = table.rungs[:, obj]
    K, n = k.shape
    M = U.shape[-1]
    at = table.index[:, obj]
    if slope is None:
        du, at = _distinct(at, len(table.vals))
        slope = wb.coefficient_slopes(table.vals[du], u_max, M)                  # (V, M)
    out = np.empty((K, n))
    for a0, a1 in _rung_blocks(K, n, M):
        out[a0:a1] = k[a0:a1] * np.sum(slope[at[a0:a1]] * U, -1)
    return out


def bincount_columns(inv, w, size):
    """``(size, K)``: column ``k`` is ``np.bincount(inv, w[:, k], size)`` (each bin's entries added in row order), for
    ``w`` ``(n, K)``, in one pass."""
    K = w.shape[1]
    at = (np.arange(K)[:, None] * size + np.asarray(inv)[None, :]).reshape(-1)
    return np.bincount(at, np.ascontiguousarray(w.T, np.float64).reshape(-1), K * size).reshape(K, size).T


def _log_fractions(f):
    """``log f_k`` per rung, each a scalar ``np.log`` as the Poisson sums form it."""
    return np.array([np.log(f[k]) for k in range(len(f))])


#: the longest Poisson sum of :func:`poisson_mixture_second_moment`; a row not converged by then is returned ``inf``
POISSON_N_CAP = 4096


def _log_poisson(n, a, log_fact):
    """``log Poisson(n; a)`` for ``n`` (L,) and rates ``a`` (...,) -> (..., L); a rate of 0 is the point mass at 0."""
    a = np.asarray(a, np.float64)[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = n * np.log(a)
        lp -= a
        lp -= log_fact[n]
    np.copyto(lp, np.where(n == 0, 0.0, -np.inf), where=~(a > 0))
    return lp


@lru_cache(maxsize=16)
def _poisson_grid(length):
    # The count grid and the cumulative log factorial are independent of the loads.
    n = np.arange(length)
    log_fact = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, length)))])
    return n, log_fact


def _exp_shifted(x, shift):
    """``np.exp(x - shift)``, ``shift`` finite and broadcast to ``x``, with the exponential taken only where ``x`` is
    not ``-inf``: there it is ``exp(-inf) = 0``, which is what the empty counts of a Poisson sum (a rate of 0 beyond the
    count 0) contribute."""
    d = x - shift
    live = x != -np.inf
    if live.all():
        return np.exp(d)
    out = np.zeros(d.shape)
    out[live] = np.exp(d[live])
    return out


#: the elements (rungs x rows x counts) of one batch of :func:`poisson_mixture_second_moment`: its arrays stay in cache
POISSON_BATCH_ELEMENTS = 1 << 20


def poisson_mixture_second_moment(a_target, a_rungs, fractions):
    """``H = sum_N Poisson(N; a')^2 / sum_k f_k Poisson(N; a_k)``, per row: ``a_target`` (n,), ``a_rungs`` (n, K)
    (:func:`cell_compensator` of the rows' cells at the target's and each rung's permeability, summed over the cells
    of a group), ``fractions`` (K,) positive, summing to 1. ``inf`` where the sum does not converge by
    :data:`POISSON_N_CAP` or the target has crossings no rung has (every rung's rate 0, the target's not)."""
    at = np.asarray(a_target, np.float64)
    ak = np.asarray(a_rungs, np.float64)
    f = np.asarray(fractions, np.float64)
    if ak.ndim != 2 or at.shape != (ak.shape[0],) or len(f) != ak.shape[1] or np.any(f <= 0) or not np.isclose(f.sum(), 1.0):
        raise ValueError("a_target (n,), a_rungs (n, K), fractions (K,) positive summing to 1")
    zero = (at == 0) & np.all(ak == 0, 1)              # rows of no load (a sealed object's): one's sum is each one's
    if np.sum(zero) > 1:
        keep = ~zero
        keep[np.argmax(zero)] = True
        held = poisson_mixture_second_moment(at[keep], ak[keep], f)
        out = np.empty(len(at))
        out[keep] = held
        out[zero] = held[np.sum(keep[:np.argmax(zero)])]
        return out
    out = np.full(len(at), np.inf)
    todo = np.arange(len(at))
    lf = _log_fractions(f)[:, None, None]
    L = 64
    while todo.size and L <= POISSON_N_CAP:
        n, log_fact = _poisson_grid(L)
        done = []
        rb = max(1, min(4096, POISSON_BATCH_ELEMENTS // (len(f) * L)))           # a row's sum is its own: any batch
        for lo in range(0, todo.size, rb):
            idx = todo[lo:lo + rb]
            lt = _log_poisson(n, at[idx], log_fact)                                     # (r, L)
            lm = _log_poisson(n, np.ascontiguousarray(ak[idx].T), log_fact) + lf        # (K, r, L)
            mx = np.max(lm, 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                shift = np.where(np.isfinite(mx), mx, 0.0)
                lmix = np.where(np.isfinite(mx), mx + np.log(np.sum(_exp_shifted(lm, shift), 0)), -np.inf)
                term = np.where(np.isfinite(lt), 2.0 * lt - lmix, -np.inf)              # log of each term (a mixture
            term = np.where(np.isposinf(term), np.inf, term)                            # of 0 where the target has mass: inf)
            tmx = np.max(term, 1)
            fin = np.isfinite(tmx)
            tot = np.full(len(idx), np.inf)
            tot[fin] = np.exp(tmx[fin]) * np.sum(_exp_shifted(term[fin], tmx[fin][:, None]), 1)
            last = np.where(fin, np.exp(term[:, -1] - np.where(fin, tmx, 0.0)), 1.0)
            # converged: the last term is negligible against the largest and the tail is falling
            prev = np.where(fin, np.exp(term[:, -2] - np.where(fin, tmx, 0.0)), 1.0)
            ok = fin & (last < 1e-13) & (last <= prev)
            bad_inf = ~fin & np.all(np.isneginf(term), 1)                               # no mass at all: H = 0 is impossible
            gone = tmx == np.inf                       # a term inf at this L is inf at every longer L: the row stays inf
            out[idx[ok]] = tot[ok]
            done.append(idx[ok | bad_inf | gone])
            if np.any(bad_inf):
                out[idx[bad_inf]] = np.inf
        done = np.concatenate(done) if done else np.zeros(0, np.int64)
        todo = np.setdiff1d(todo, done)
        L *= 2
    return out


#: blocks with up to this many active groups are summed exactly (a grid of ``L ** d`` counts); more are read by the
#: shared-node form (3) (:func:`poisson_shared_node_second_moment`)
GROUPS_EXACT = 3
#: the grid side of :func:`poisson_mixture_second_moment_nd` at which a row not converged is left to the form (3)
POISSON_ND_CAP = {2: 192, 3: 64}


def poisson_mixture_second_moment_nd(a_target, a_rungs, fractions):
    """:func:`poisson_mixture_second_moment` for blocks with ``d`` (2 or 3) groups of cells, summed over the groups'
    counts jointly: ``H = sum_N prod_g Poisson(N_g; a'_g)^2 / sum_k f_k prod_g Poisson(N_g; a_kg)``. ``a_target`` (n, d),
    ``a_rungs`` (n, K, d). ``nan`` where the sum has not converged by :data:`POISSON_ND_CAP` (the caller reads those by
    :func:`poisson_shared_node_second_moment`)."""
    at = np.asarray(a_target, np.float64)
    ak = np.asarray(a_rungs, np.float64)
    f = np.asarray(fractions, np.float64)
    n, d = at.shape
    if d not in POISSON_ND_CAP or ak.shape != (n, len(f), d):
        raise ValueError("a_target (n, d), a_rungs (n, K, d) with d in 2, 3")
    out = np.full(n, np.nan)
    todo = np.arange(n)
    lf = _log_fractions(f)
    L = 24 if d == 2 else 16
    while todo.size and L <= POISSON_ND_CAP[d]:
        k, log_fact = _poisson_grid(L)
        step = max(1, int(2e6 // (L ** d * (len(f) + 1))))
        left = []
        for lo in range(0, todo.size, step):
            idx = todo[lo:lo + step]
            r = len(idx)
            lt = _log_poisson(k, at[idx], log_fact)                                                    # (r, d, L)
            lk = _log_poisson(k, ak[idx], log_fact).transpose(1, 0, 2, 3)                                 # (K, r, d, L)

            def outer(x, op=np.add):                         # x (..., r, d, L) -> (..., r, L, ..., L) over the groups
                lead = x.shape[:-2]
                t = x[..., 0, :].reshape(lead + (L,) + (1,) * (d - 1))
                for g in range(1, d):
                    t = op(t, x[..., g, :].reshape(lead + (1,) * g + (L,) + (1,) * (d - 1 - g)))
                return t
            with np.errstate(invalid="ignore", divide="ignore"):
                tt = 2.0 * outer(lt)
                # Evaluate the mixture only where the target and some rung have mass.
                live = np.nonzero(np.isfinite(tt) & outer(lk > -np.inf, np.logical_and).any(0))
                P = len(live[0])
                lmix = np.full(tt.shape, -np.inf)
                if P:
                    lm = lk[:, live[0], 0, live[1]]
                    for g in range(1, d):
                        lm = lm + lk[:, live[0], g, live[g + 1]]
                    # (K, P) in C order, two columns at least: summed over the rungs one rung after the other, as the
                    # grid's (K, r, L, ..., L) is (a sum along a contiguous rung axis would pair them differently)
                    lm = np.ascontiguousarray(lm + lf[:, None] if P > 1 else np.concatenate([lm, lm], 1) + lf[:, None])
                    mx = np.max(lm, 0)
                    shift = np.where(np.isfinite(mx), mx, 0.0)
                    lmix[live] = np.where(np.isfinite(mx), mx + np.log(np.sum(_exp_shifted(lm, shift), 0)), -np.inf)[:P]
                term = np.where(np.isfinite(tt), tt - lmix, -np.inf)
            flat = term.reshape(r, -1)
            tmx = np.max(flat, 1)
            fin = np.isfinite(tmx)
            tot = np.full(r, np.inf)
            tot[fin] = np.exp(tmx[fin]) * np.sum(_exp_shifted(flat[fin], tmx[fin][:, None]), 1)
            edge = np.full(term.shape, False)                 # the grid's last slice on any axis
            for g in range(d):
                sl = [slice(None)] * (d + 1)
                sl[g + 1] = L - 1
                edge[tuple(sl)] = True
            emx = np.max(np.where(edge, term, -np.inf).reshape(r, -1), 1)
            ok = fin & (emx - np.where(fin, tmx, 0.0) < np.log(1e-12))
            noterm = ~fin & np.all(np.isneginf(flat), 1)
            gone = tmx == np.inf                       # a term inf on this grid is one on every larger grid: stays nan
            out[idx[ok]] = tot[ok]
            out[idx[noterm]] = np.inf
            left.append(idx[~(ok | noterm | gone)])
        todo = np.concatenate(left) if left else np.zeros(0, np.int64)
        L *= 2
    return out


def shared_node_split(a_target, a_rungs):
    """``s_k = sum_g pi'_g^2 / pi_kg`` of the derivation's (3), per row and rung: ``a_target`` (n, d) the target's loads
    per group, ``a_rungs`` (n, K, d) each rung's. Only the groups with ``a'_g > 0`` enter; ``inf`` where the rung has
    load 0 on such a group (it has no support where the target has), 0 where the target's loads are all 0."""
    at = np.asarray(a_target, np.float64)
    ak = np.asarray(a_rungs, np.float64)
    if at.ndim != 2 or ak.ndim != 3 or ak.shape[0] != at.shape[0] or ak.shape[2] != at.shape[1]:
        raise ValueError("a_target (n, d), a_rungs (n, K, d)")
    pos = (at > 0)[:, None, :]
    A = at.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.sum(np.where(pos & (ak > 0), at[:, None, :] ** 2 / np.where(ak > 0, ak, 1.0), 0.0), 2)
        s = np.where(A[:, None] > 0, t * ak.sum(2) / np.where(A > 0, A, 1.0)[:, None] ** 2, 0.0)
    return np.where(np.any(pos & (ak == 0), 2), np.inf, s)


def _logsumexp(x, axis):
    mx = np.max(x, axis)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return np.where(mx == -np.inf, -np.inf,
                        mx + np.log(np.sum(np.exp(x - np.expand_dims(np.where(np.isfinite(mx), mx, 0.0), axis)), axis)))


def poisson_shared_node_second_moment(a_target, a_rungs, split, fractions):
    """The derivation's (3): ``H = sum_n P'(n)^2 / W(n)^2 sum_k f_k P_k(n) s_k^n`` per row, ``P'(n) = Poisson(n;
    a_target)``, ``P_k(n) = Poisson(n; a_rungs[:, k])`` (the block's total loads over its groups), ``s_k = split[:, k]``
    (:func:`shared_node_split`) and ``W(n) = sum_k f_k P_k(n)``. At ``n = 0`` every rung's factor is ``s_k^0 = 1``, also
    where ``s_k = inf``; for ``n >= 1`` the rungs with ``s_k = inf`` are dropped from the sum and from ``W(n)``. In the
    Poisson reading of the groups it is an upper bound on the joint sum (2), exact when every rung splits its load over
    the groups alike. ``a_target`` (n,), ``a_rungs`` and ``split`` (n, K), ``fractions`` (K,) positive summing to 1.
    Summed in logs by :func:`poisson_mixture_second_moment`'s rule; ``inf`` where the sum does not converge by
    :data:`POISSON_N_CAP` or no rung is left where the target has crossings."""
    at = np.asarray(a_target, np.float64)
    ak = np.asarray(a_rungs, np.float64)
    s = np.asarray(split, np.float64)
    f = np.asarray(fractions, np.float64)
    if (ak.ndim != 2 or at.shape != (ak.shape[0],) or s.shape != ak.shape or len(f) != ak.shape[1] or np.any(f <= 0)
            or not np.isclose(f.sum(), 1.0) or np.any(s < 0)):
        raise ValueError("a_target (n,), a_rungs and split (n, K) (split >= 0), fractions (K,) positive summing to 1")
    K = len(f)
    lf = np.log(f)[None, :, None]
    sup = np.isfinite(s)
    with np.errstate(divide="ignore"):
        ls = np.log(np.where(sup, s, 1.0))
    ls = np.where(sup, ls, np.inf)                                                    # log s_k; inf off the support
    out = np.full(len(at), np.inf)
    todo = np.arange(len(at))
    L = 64
    while todo.size and L <= POISSON_N_CAP:
        n, log_fact = _poisson_grid(L)
        step = max(1, int(2e6 // (L * (K + 1))))
        done = []
        for lo in range(0, todo.size, step):
            idx = todo[lo:lo + step]
            lt = _log_poisson(n, at[idx], log_fact)                                      # (r, L)
            lk = _log_poisson(n, ak[idx], log_fact) + lf                                 # (r, K, L): log f_k P_k(n)
            inc = (n == 0)[None, None, :] | sup[idx][:, :, None]                         # n = 0: every rung
            with np.errstate(invalid="ignore"):
                e = np.where(n == 0, 0.0, n * ls[idx][:, :, None])                       # log s_k^n; s_k^0 = 1
                lw = _logsumexp(np.where(inc, lk, -np.inf), 1)                           # log W(n)
                lin = _logsumexp(np.where(inc, lk + e, -np.inf), 1)                      # (-inf + inf off the support)
            with np.errstate(invalid="ignore"):
                term = np.where(lt == -np.inf, -np.inf, np.where(lw == -np.inf, np.inf, 2.0 * lt - 2.0 * lw + lin))
            tmx = np.max(term, 1)
            fin = np.isfinite(tmx)
            tot = np.full(len(idx), np.inf)
            tot[fin] = np.exp(tmx[fin]) * np.sum(_exp_shifted(term[fin], tmx[fin][:, None]), 1)
            last = np.where(fin, np.exp(term[:, -1] - np.where(fin, tmx, 0.0)), 1.0)
            prev = np.where(fin, np.exp(term[:, -2] - np.where(fin, tmx, 0.0)), 1.0)
            ok = fin & (last < 1e-13) & (last <= prev)
            gone = tmx == np.inf                                                         # no rung where the target has mass
            out[idx[ok]] = tot[ok]
            out[idx[gone]] = np.inf
            done.append(idx[ok | gone])
        done = np.concatenate(done) if done else np.zeros(0, np.int64)
        todo = np.setdiff1d(todo, done)
        L *= 2
    return out


def shared_node_second_moment(a_target, a_rungs, fractions):
    """:func:`poisson_shared_node_second_moment` from the groups' loads: ``a_target`` (n, d), ``a_rungs`` (n, K, d)
    (the shapes of :func:`poisson_mixture_second_moment_nd`), any ``d >= 1``."""
    at = np.asarray(a_target, np.float64)
    ak = np.asarray(a_rungs, np.float64)
    return poisson_shared_node_second_moment(at.sum(1), ak.sum(2), shared_node_split(at, ak), fractions)


def exact_block_terms(walker, n_walkers, cell, U, kappa_tgt, rungs, fractions, block_of_cell, u_max):
    """What :func:`predicted_second_moment_blocks` (which states the predictor) forms from the rows of walkers alone:
    ``(logv, info)`` -- ``logv`` (n_walkers,) the log second moment, the sum over the walker's blocks of the log of
    its factor: (1) for one group, the joint sum (2) for 2 .. :data:`GROUPS_EXACT` groups where it converges, the
    shared-node form (3) otherwise; ``info`` as :func:`predicted_second_moment_blocks` states it. A walker's number
    depends on its own rows only, which is what lets the rows be read by walker chunk."""
    U = np.asarray(U, np.float64)
    rungs = np.asarray(rungs, np.float64)
    f = np.asarray(fractions, np.float64)
    kt = np.asarray(kappa_tgt, np.float64)
    blk = np.asarray(block_of_cell, np.int64)
    cell = np.asarray(cell, np.int64)
    walker = np.asarray(walker, np.int64)
    if (kt.shape != blk.shape or len(rungs) != len(f) or rungs.ndim not in (1, 2) or np.any(kt < 0)
            or np.any(rungs < 0) or (rungs.ndim == 2 and rungs.shape[1] != len(kt))):
        raise ValueError("kappa_tgt and block_of_cell (C,); rungs (K,) or (K, C) and fractions (K,); "
                         "permeabilities non-negative")
    rk = rungs[:, None] * np.ones(len(kt))[None, :] if rungs.ndim == 1 else rungs                  # (K, C)
    a_t = cell_compensator(U, kt[cell], u_max)                                           # (n,)
    a_k = rung_compensators(U, RungTable(rk), cell, u_max).T                            # (n, K)
    return block_terms(walker, n_walkers, cell, a_t, a_k, kt, f, blk)


def block_terms(walker, n_walkers, cell, a_t, a_k, kappa_tgt, fractions, block_of_cell):
    """:func:`exact_block_terms` from the rows' compensators: ``a_t`` ``(n,)`` at the target and ``a_k`` ``(n, K)`` at
    each rung (:func:`cell_compensator`), the target ``kappa_tgt`` and ``block_of_cell`` ``(C,)`` per cell,
    ``fractions`` ``(K,)``; the inputs as :func:`exact_block_terms` has checked them."""
    walker, cell, blk = (np.asarray(x, np.int64) for x in (walker, cell, block_of_cell))
    kt, f = np.asarray(kappa_tgt, np.float64), np.asarray(fractions, np.float64)
    # a group is the cells of one (block, target permeability): their crossings add
    gkey = np.unique(np.stack([blk, kt], 1), axis=0, return_inverse=True)
    gid_of_cell = np.asarray(gkey[1]).reshape(-1)
    g_blk = gkey[0][:, 0].astype(np.int64)
    G = len(g_blk)
    wg = walker * G + gid_of_cell[cell]
    uw, inv = np.unique(wg, return_inverse=True)
    A_t = np.bincount(inv, a_t, len(uw))
    A_k = bincount_columns(inv, a_k, len(uw))
    w_of, g_of = uw // G, uw % G
    b_of = g_blk[g_of]
    # (walker, block) pairs and the number of groups in each
    # An empty horizon has no pairs and leaves logv at zero (unit second moment).
    stride = blk.max() + 1 if blk.size else 1
    wb_key, wb_inv = np.unique(w_of * stride + b_of, return_inverse=True)
    n_groups = np.bincount(wb_inv, minlength=len(wb_key))
    single = n_groups[wb_inv] == 1
    logv = np.zeros(n_walkers)
    H = poisson_mixture_second_moment(A_t[single], A_k[single], f)
    with np.errstate(divide="ignore"):
        np.add.at(logv, w_of[single], np.log(H))
    # blocks with 2 .. GROUPS_EXACT active groups: the exact joint sum where it converges
    multi = ~single
    exact_nd = 0
    for d in range(2, GROUPS_EXACT + 1):
        wbsel = np.nonzero(n_groups == d)[0]
        if not wbsel.size:
            continue
        rows_of = np.nonzero(np.isin(wb_inv, wbsel))[0]                      # rows of the (walker, block)s with d groups
        order = rows_of[np.argsort(wb_inv[rows_of], kind="stable")]
        ids = wb_inv[order].reshape(-1, d)[:, 0]
        at_d = A_t[order].reshape(-1, d)
        ak_d = A_k[order].reshape(-1, d, len(f)).transpose(0, 2, 1)
        Hd = poisson_mixture_second_moment_nd(at_d, ak_d, f)
        good = ~np.isnan(Hd)
        with np.errstate(divide="ignore"):
            np.add.at(logv, w_of[order].reshape(-1, d)[good, 0], np.log(Hd[good]))
        exact_nd += int(good.sum())
        done_rows = order.reshape(-1, d)[good].reshape(-1)
        multi[done_rows] = False
    # the rest (more than GROUPS_EXACT groups, or a joint sum not converged): the shared-node form (3) per (walker, block)
    shared = 0
    if np.any(multi):
        rows = np.nonzero(multi)[0]
        pk, pinv = np.unique(wb_inv[rows], return_inverse=True)
        pinv = pinv.reshape(-1)
        at_r, ak_r = A_t[rows], A_k[rows]
        pos = (at_r > 0)[:, None]
        At = np.bincount(pinv, at_r, len(pk))
        Lk = bincount_columns(pinv, ak_r, len(pk))
        with np.errstate(divide="ignore", invalid="ignore"):
            c = np.where(pos & (ak_r > 0), at_r[:, None] ** 2 / np.where(ak_r > 0, ak_r, 1.0), 0.0)
            T = bincount_columns(pinv, c, len(pk))
            s = np.where(At[:, None] > 0, T * Lk / np.where(At > 0, At, 1.0)[:, None] ** 2, 0.0)
        miss = bincount_columns(pinv, pos & (ak_r == 0), len(pk)) > 0
        Hs = poisson_shared_node_second_moment(At, Lk, np.where(miss, np.inf, s), f)
        w_pair = np.zeros(len(pk), np.int64)
        w_pair[pinv] = w_of[rows]
        with np.errstate(divide="ignore"):
            np.add.at(logv, w_pair, np.log(Hs))
        shared = int(len(pk))
    return logv, dict(shared_node=shared, exact_joint=exact_nd, groups=int(G), blocks=int(len(np.unique(blk))))


def predicted_second_moment_blocks(walker, n_walkers, cell, U, kappa_tgt, rungs, fractions, block_of_cell, u_max):
    """Per walker, the light-tailed predictor of ``E_pack[W^2]`` of a design that draws one rung of ``rungs`` (K,) or
    (K, C) (the rung's permeability per cell; shares ``fractions``) independently per block (the derivation above): ``prod_b H_b``. A sparse column: row ``i`` is the
    modes ``U[i]`` (M,) of cell ``cell[i]`` of walker ``walker[i]`` (a walker without a row has 1); ``kappa_tgt``
    (C,) the target's permeability per cell; ``block_of_cell`` (C,) the cells' blocks (a rung per walker: all 0; per
    object: the object; ...). A walker whose trials in a block lie in one group of cells of one target permeability has
    the exact factor (1); in 2 .. :data:`GROUPS_EXACT` groups the joint sum (2) where it converges; otherwise the
    shared-node form (3), exact for proportional loads and an upper bound on (2) with saturation. Returns
    ``(second_moment (n_walkers,), info)``: ``info['shared_node']`` counts the (walker, block) factors read by (3),
    ``info['exact_joint']`` those read by (2), ``info['groups']`` and ``info['blocks']`` the column's."""
    logv, info = exact_block_terms(walker, n_walkers, cell, U, kappa_tgt, rungs, fractions, block_of_cell, u_max)
    with np.errstate(over="ignore"):
        return np.exp(logv), info


def predicted_second_moment_blocks_dense(U, kappa_tgt, rungs, fractions, block_of_cell, u_max):
    """:func:`predicted_second_moment_blocks` from a dense column ``U`` (N, C, M): the cells with trials are the rows."""
    U = np.asarray(U, np.float64)
    w, c = np.nonzero(U[..., 0] > 0)
    return predicted_second_moment_blocks(w, U.shape[0], c, U[w, c], kappa_tgt, rungs, fractions, block_of_cell, u_max)


def predicted_v_blocks(U, kappa_tgt, rungs, fractions, block_of_cell, u_max):
    """The read's predicted ``V`` for one design of rungs drawn per block: the walkers' mean of
    :func:`predicted_second_moment_blocks_dense` (``v_raw``; :func:`read_plan` applies :data:`V_SAFETY`)."""
    m, _ = predicted_second_moment_blocks_dense(U, kappa_tgt, rungs, fractions, block_of_cell, u_max)
    return float(np.mean(m))


def pooled_log_second_moment(log_h, shares):
    """The derivation's (4) per walker, in logs: ``log v_w = -logsumexp_d (log s_d - log H_{d,w})``, i.e. ``v_w = 1 /
    sum_d (s_d / H_{d,w})``. ``log_h`` (D, ...) design ``d``'s log factor on each walker's loads (``-inf`` a factor 0,
    ``inf`` one that is infinite: that design adds nothing), ``shares`` (D,) the pack's shares of the designs (positive;
    the header's walker counts over the pack's, :attr:`Density.share`). Returns ``log_h``'s trailing shape; ``inf`` where
    every design's factor is infinite. One design of share 1: ``log_h[0]`` exactly."""
    lh = np.asarray(log_h, np.float64)
    s = np.asarray(shares, np.float64)
    if lh.ndim < 1 or s.shape != (lh.shape[0],) or np.any(~(s > 0)):
        raise ValueError("log_h (D, ...) and shares (D,) positive")
    with np.errstate(invalid="ignore"):
        x = np.log(s).reshape((-1,) + (1,) * (lh.ndim - 1)) - lh                    # log s_d / H_{d,w}
    top = np.max(x, 0)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        lse = np.where(top == np.inf, np.inf, _logsumexp(x, 0))                      # a factor 0: v_w = 0
    return -lse


# ---------------------------------------------------------------------------------------------------------------------
# the estimator
# ---------------------------------------------------------------------------------------------------------------------

def stratified_se(v, strata=None):
    """The standard error of the mean of ``v`` (N,) with the walkers stratified by ``strata`` (N,) labels at fixed
    counts (the start pool); None: one stratum."""
    v = np.asarray(v, np.float64)
    n = len(v)
    if strata is None:
        return float(np.sqrt(v.var(ddof=1) / n))
    strata = np.asarray(strata)
    return float(np.sqrt(sum((np.sum(strata == s) / n) ** 2 * v[strata == s].var(ddof=1) / np.sum(strata == s)
                             for s in np.unique(strata))))


def control_variate(F, W, strata=None):
    """``(estimate, standard error, beta)`` of ``E_target[F]`` from per-walker ``F`` and weights ``W``: the
    unnormalised weight's control variate ``mean(W F) - beta (mean(W) - 1)`` (``E[W] = 1`` exactly), ``beta = sum W F /
    sum W`` fitted in sample. The error is the read's own, of ``W (F - beta)``."""
    F = np.asarray(F, np.float64)
    W = np.asarray(W, np.float64)
    beta = float(np.sum(W * F) / np.sum(W))
    est = float(np.mean(W * F) - beta * (np.mean(W) - 1.0))
    return est, stratified_se(W * (F - beta), strata), beta


def mean_w_z(W, se_w):
    """The mean check ``(mean(W) - 1) / se(W)``: 0 where every weight is exactly 1 (a read at its own reference: ``W = 1``,
    ``se = 0``, passes); ``inf`` where ``se = 0`` and ``mean(W) != 1`` (fails); otherwise the ratio."""
    W = np.asarray(W, np.float64)
    if np.all(W == 1.0):
        return 0.0
    m = float(np.mean(W))
    if se_w > 0:
        return (m - 1.0) / se_w
    return 0.0 if m == 1.0 else float("inf")


def quantisation_term(F, W, beta, quant_exponent):
    """The bias bound of a read from a stochastically rounded column (:mod:`~dmipy_replay.replay.weights.column`): walker ``i``'s decoded weight
    is ``W_i e^{e_i}`` with ``1 <= E[e^{e_i} | path] <= e^{B_i}`` (``B_i`` its quantisation exponent,
    :func:`cell_terms`), so the self-normalised estimate moves in expectation by at most ``mean_i W_i (e^{B_i} - 1)
    |F_i - beta|`` (second order in the steps; the zero-mean first-order part is in the read's standard error)."""
    F = np.asarray(F, np.float64)
    W = np.asarray(W, np.float64)
    return float(np.mean(W * np.expm1(np.asarray(quant_exponent, np.float64)) * np.abs(F - beta)))


def truncation_term(F, W, beta, bound):
    """The deterministic error in the estimate from the moment truncation: with true weights ``W e^d``, ``|d_i| <=
    bound_i``, the estimate moves by at most ``mean_i W_i (e^bound_i - 1) |F_i - beta|``."""
    F = np.asarray(F, np.float64)
    W = np.asarray(W, np.float64)
    return float(np.mean(W * np.expm1(np.asarray(bound, np.float64)) * np.abs(F - beta)))


# ---------------------------------------------------------------------------------------------------------------------
# the tail of the read's own weights
# ---------------------------------------------------------------------------------------------------------------------

def pareto_tail_size(n):
    """``M = floor(min(0.2 S, 3 sqrt(S)))`` at ``S = n`` weights: the number of largest weights :func:`pareto_khat` fits
    (PSIS, Sec. 2.1 and Algorithm 1; 948 at ``S = 10^5``, 60 at 400, 2 at 10), in integers
    (``S // 5`` and ``isqrt(9 S)``: no rounding at a whole number). Needs ``S >= KHAT_MIN_SAMPLE``."""
    n = int(n)
    if n < KHAT_MIN_SAMPLE:
        raise ValueError(f"a tail diagnostic needs at least KHAT_MIN_SAMPLE = {KHAT_MIN_SAMPLE} weights; got {n}")
    return min(n // 5, math.isqrt(9 * n))


def khat_threshold(n):
    """The ``k-hat`` from which a read of ``S = n`` weights is refused (served strictly below it, as the card states
    ``k-hat < 0.7``): ``min(1 - 1 / log10 S, KHAT_REFUSE)``
    (PSIS, Algorithm 1 and Sec. 3.2.4 eq. 13): 0.5 at ``S = 100``, 0.616 at 400, 0.667 at 1000,
    0.7 from ``S = 10^(10/3) ~ 2154``. Defined for ``S >= KHAT_MIN_SAMPLE``."""
    n = int(n)
    if n < KHAT_MIN_SAMPLE:
        raise ValueError(f"a tail diagnostic needs at least KHAT_MIN_SAMPLE = {KHAT_MIN_SAMPLE} weights; got {n}")
    return float(min(1.0 - 1.0 / np.log10(n), KHAT_REFUSE))


def gpd_shape_zhang_stephens(x):
    """The generalized-Pareto shape ``k`` fitted to exceedances ``x`` (> 0) by Zhang and Stephens' (2009, Technometrics
    51, 316-325) empirical-Bayes estimator, as PSIS computes it (:func:`pareto_khat_fit`; the ``gpdfit``
    of its reference implementations): ``m = 30 + floor(sqrt(n))`` candidates ``theta_j = 1 / x_(n) + (1 -
    sqrt(m / (j - 1/2))) / (3 x_(q))`` (``x_(q)`` the first quartile, the order statistic ``floor(n / 4 + 1/2)``), each
    with the profile log likelihood ``n (log(theta / k(theta)) + k(theta) - 1)`` at ``k(theta) = -mean log(1 - theta x)``,
    the posterior-mean ``theta`` over them (weights below ``10 eps`` dropped), and ``k = mean log(1 - theta x)``: the raw
    estimate, before :func:`pareto_khat`'s regularisation. Convention ``P(X > x) = (1 + k x / sigma)^(-1/k)``: ``k > 0``
    a heavy tail of index ``1 / k``.

    A candidate ``theta = 0`` (the grid's ``1 / x_(n)`` and its second term cancel) is the generalized Pareto law's
    exponential member: ``k(0) = 0`` and the profile log likelihood is its limit ``n (-log mean x - 1)`` (``k(theta) =
    theta mean x + O(theta^2)``), where the formula reads ``0 / 0``. Every candidate's log likelihood is finite; a
    non-finite one raises."""
    return _zhang_stephens(x)[0]


def _zhang_stephens(x):
    """:func:`gpd_shape_zhang_stephens`, returning ``(k_raw, theta)``: the raw shape and the posterior-mean ``theta``
    from which the scale is ``sigma = -k_raw / theta`` (:func:`pareto_smooth`)."""
    x = np.sort(np.asarray(x, np.float64))
    n = len(x)
    if n < 1 or not np.all(np.isfinite(x)) or np.any(x <= 0):
        raise ValueError("exceedances: at least one, finite and positive")
    m = 30 + int(np.sqrt(n))
    theta = 1.0 / x[-1] + (1.0 - np.sqrt(m / (np.arange(1, m + 1) - 0.5))) / (3.0 * x[int(n / 4 + 0.5) - 1])
    k = -np.mean(np.log1p(-theta[:, None] * x[None, :]), axis=1)
    zero = theta == 0.0
    ll = np.empty(m)
    ll[~zero] = n * (np.log(theta[~zero] / k[~zero]) + k[~zero] - 1.0)
    ll[zero] = n * (-np.log(np.mean(x)) - 1.0)                     # the exponential member: k(0) = 0
    if not np.all(np.isfinite(ll)):
        raise ValueError(f"exceedances: a non-finite profile log likelihood at theta {theta[~np.isfinite(ll)].tolist()}")
    with np.errstate(over="ignore"):
        w = 1.0 / np.sum(np.exp(ll[None, :] - ll[:, None]), axis=1)
    keep = w >= 10 * np.finfo(np.float64).eps
    w, theta = w[keep] / np.sum(w[keep]), theta[keep]
    th = np.sum(theta * w)
    return float(np.mean(np.log1p(-th * x))), float(th)


def pareto_khat_fit(W):
    """The tail diagnostic of weights ``W`` (n,), ``n >= KHAT_MIN_SAMPLE``, finite and non-negative, as Pareto smoothed
    importance sampling (PSIS) computes it (Vehtari, Simpson, Gelman, Yao, Gabry, "Pareto Smoothed Importance Sampling",
    Journal of Machine Learning Research 25(72):1-58, 2024): the exceedances of the ``M`` largest weights (:func:`pareto_tail_size`) over the (M+1)-th largest,
    their generalized-Pareto shape by Zhang and Stephens (:func:`gpd_shape_zhang_stephens`, ``k_raw``), regularised by
    the paper's prior (Appendix G) ``k = (m k_raw + 10 x 0.5) / (m + 10)``, ``m`` the number of exceedances fitted. The
    paper applies the prior for ``S`` below about 1000; it is applied here at every ``S`` (one rule, no switch at an
    arbitrary size; at a pack's sizes ``m`` is in the hundreds and the term is small).

    Exceedances of 0 (ties at the threshold) carry no tail and are left out of the fit. A tail with zero spread (every
    exceedance 0: the ``M + 1`` largest weights equal, e.g. equal weights) has nothing to fit: ``k_raw = k = None``, and
    a read of it is served with the flag ``weights_tail_not_fitted`` (:func:`read_plan`). Returns ``(k_raw, k, M)``."""
    w = np.asarray(W, np.float64)
    if w.ndim != 1 or not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("W: (n,) finite and non-negative")
    M = pareto_tail_size(len(w))
    top = np.sort(w)[-(M + 1):]
    ex = top[1:] - top[0]
    ex = ex[ex > 0]
    if not ex.size:
        return None, None, M
    k_raw = gpd_shape_zhang_stephens(ex)
    m = ex.size
    return k_raw, float((m * k_raw + KHAT_PRIOR_WEIGHT * KHAT_PRIOR_CENTRE) / (m + KHAT_PRIOR_WEIGHT)), M


def pareto_khat(W):
    """The tail diagnostic ``k-hat`` of weights ``W``: the regularised shape of :func:`pareto_khat_fit`, None for a tail
    with zero spread (nothing fitted). ``k > 1/2``: the raw ratios' variance is infinite (:data:`KHAT_FLAG`); ``k`` above
    :func:`khat_threshold` of ``S``: the read is not trustworthy."""
    return pareto_khat_fit(W)[1]


def _gpd_quantile(q, k, sigma):
    """The inverse CDF of the generalized Pareto law ``P(X > x) = (1 + k x / sigma)^(-1/k)`` at ``q``."""
    if abs(k) < 1e-12:
        return -sigma * np.log1p(-q)
    return sigma / k * np.expm1(-k * np.log1p(-q))


def pareto_smooth(W):
    """Pareto-smoothed weights (PSIS, Sec. 3; the paper cited at :func:`pareto_khat_fit`), for the SENSITIVITY
    diagnostic of a heavy read only (:func:`read_plan`'s ``psis_sensitivity``): never served, never in a refusal rule.

    The ``M`` largest weights (:func:`pareto_tail_size`, in a stable sort's order) are replaced, in rank order, by
    ``u + F^-1((z - 1/2) / M)``, ``z = 1..M``, of the generalized Pareto law fitted to their positive exceedances over
    ``u`` (the (M+1)-th largest): the Zhang-Stephens fit of :func:`pareto_khat_fit`, with its regularised shape ``k``
    (the gate's k-hat) and the scale ``sigma = -k_raw / theta`` (``theta = 0``: the exponential member, ``sigma`` the
    mean exceedance), each capped at the largest raw weight (the PSIS reference implementations' truncation). This is
    the estimator of the method note ``docs/research/psis.md`` (Sec. 1.2) and its script
    ``tools/research/psis_validate.py`` (``psis``), bit for bit.

    Returns ``(W_s, info)``: ``info`` holds ``S``, ``M``, ``u``, ``k``, ``k_raw``, ``sigma``; a tail with zero spread is
    returned unsmoothed (a copy) with ``k``, ``k_raw`` and ``sigma`` None. Needs ``S >= KHAT_MIN_SAMPLE``."""
    W = np.asarray(W, np.float64)
    if W.ndim != 1 or not np.all(np.isfinite(W)) or np.any(W < 0):
        raise ValueError("W: (n,) finite and non-negative")
    S = W.size
    M = pareto_tail_size(S)
    order = np.argsort(W, kind="stable")
    tail = order[-M:]
    u = W[order[-M - 1]]
    ex = W[tail] - u
    pos = ex[ex > 0]
    info = dict(S=S, M=M, u=float(u), k=None, k_raw=None, sigma=None)
    if not pos.size:
        return W.copy(), info
    k_raw, th = _zhang_stephens(pos)
    sigma = -k_raw / th if th != 0.0 else float(np.mean(pos))
    m = pos.size
    k = (m * k_raw + KHAT_PRIOR_WEIGHT * KHAT_PRIOR_CENTRE) / (m + KHAT_PRIOR_WEIGHT)
    q = (np.arange(1, M + 1) - 0.5) / M
    Ws = W.copy()
    Ws[tail] = np.minimum(u + _gpd_quantile(q, k, sigma), W.max())    # the tail ascending, as the quantiles are
    info.update(k=float(k), k_raw=float(k_raw), sigma=float(sigma))
    return Ws, info


def self_normalised(F, W):
    """``sum W F / sum W``: the self-normalised estimate (the control variate's value, algebraically)."""
    return float((F @ W) / W.sum())


class WeightsTail:
    """The tail diagnostic of ONE weight vector, fitted once and shared by every observable read on it.

    Every observable of a read group (each measurement's real and imaginary part, at one duration) is read on the same
    weights ``W = exp(log_w)``; the tail fit (:func:`pareto_khat_fit`, a sort and a Zhang-Stephens fit: about 6 ms at
    ``S = 93 k``) depends on ``W`` alone. A caller that reads several observables on one weight vector builds one
    ``WeightsTail(log_w)`` and passes it as :func:`read_plan`'s ``tail=``; the fit then runs once, on the first read
    that needs it, and its result (or its error) is reused by every later read.

    The fit is LAZY: it runs exactly where :func:`read_plan` would have run it (after the budget, all-zero and
    small-sample checks), so a plan read with a shared tail is the plan read without one, bit for bit, refusals and
    errors included. ``weights`` is ``exp(log_w)``, computed as :func:`read_plan` computes it; :func:`read_plan` checks
    that its own ``exp(log_w)`` equals it element for element and refuses a tail of other weights (ValueError)."""

    __slots__ = ("weights", "_fit", "_smooth")

    def __init__(self, log_w):
        self.weights = np.exp(np.asarray(log_w, np.float64))
        self.weights.setflags(write=False)
        self._fit = self._smooth = None

    @classmethod
    def _of_weights(cls, W):
        """A tail of weights ``W`` already formed (a single read's own: no second ``exp``)."""
        t = cls.__new__(cls)
        t.weights, t._fit, t._smooth = W, None, None
        return t

    def fit(self):
        """``(k_raw, k, M)`` of :func:`pareto_khat_fit` on :attr:`weights`, fitted on the first call; an error of the fit
        is kept and raised again, as a fresh ValueError with the same message, on every later call."""
        if self._fit is None:
            try:
                self._fit = (True, pareto_khat_fit(self.weights))
            except ValueError as e:
                self._fit = (False, e.args)
        ok, value = self._fit
        if not ok:
            raise ValueError(*value)
        return value

    def smoothed(self):
        """``(W_s, info)``: :func:`pareto_smooth` of :attr:`weights`, smoothed on the first call (only a heavy read asks:
        the sensitivity diagnostic) and reused by every later read on these weights."""
        if self._smooth is None:
            Ws, info = pareto_smooth(self.weights)
            self._smooth = (Ws, info)
        return self._smooth

    def matches(self, W):
        """Whether ``W`` are this tail's weights, element for element (same shape, equal values)."""
        return W.shape == self.weights.shape and bool(np.array_equal(W, self.weights))


# ---------------------------------------------------------------------------------------------------------------------
# the per-read record
# ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Term:
    """One error term of a read, in the observable's units (the shape of ``read_certificate.Term``)."""
    name: str
    value: float | None
    kind: str                       #: "statistical" | "bound"
    source: str
    refused: str | None = None      #: the refusal's name (:data:`REFUSALS`) where no value can be stated

    def __post_init__(self):
        if (self.value is None) == (self.refused is None):
            raise ValueError(f"term {self.name}: a value or a refusal by name, exactly one")
        if self.refused is not None and self.refused not in REFUSALS:
            raise ValueError(f"term {self.name}: unknown refusal {self.refused!r}")


@dataclass(frozen=True)
class WeightsReadPlan:
    """What a weighted read of one observable states beside its value: the
    statistical term (carrying ``V``; ``v_predicted`` and ``v_budget`` are fields, for other tiers' terms), the truncation bound as the one deterministic term, the floor (the read's own
    statistical error), ``tol`` (the share of it the truncation may take), and the counts behind them."""
    observable: str
    cls: str
    value: float
    n_paths: int
    statistical: Term
    terms: tuple
    floor: float
    floor_source: str
    tol: float
    flags: tuple
    v_raw: float                      #: the tracker's variance factor of the read (x the rounding factor)
    v_predicted: float                #: ``V_SAFETY x v_raw``: what the budget is tested against
    v_budget: float
    counts: dict = field(default_factory=dict)
    uncertified: str | None = None
    #: the limit the read's floor was held to (``weights_floor_exceeds_maximum`` above it), and where it came from: a
    #: certified columnar object's ``certificate.json`` ``figures.sd_limit`` or the caller's; ``floor_max`` None where the
    #: read is held to no limit (an uncertified pack, or a certified ``.rpk``, read without ``floor_max``), its source
    #: then saying why (:data:`RPK_NO_LIMIT`) or None (uncertified)
    floor_max: float | None = None
    floor_max_source: str | None = None
    #: a certified columnar object's read: the certificate's line ``n_v x sd_limit^2`` its ``v_raw`` was held to (rule
    #: (a), ``weights_variance_exceeds_budget`` above it; :func:`certificate_v_line`), and where it came from. None: the
    #: read's ``V`` was held to ``V_SAFETY x v_raw <= v_budget`` (a ``.rpk`` or an uncertified pack)
    v_line: float | None = None
    v_line_source: str | None = None
    #: a served read with ``KHAT_FLAG <= k-hat < KHAT_REFUSE`` (:attr:`heavy_tail`): how far the value would move if its
    #: few largest weights were Pareto-smoothed (:func:`read_plan`). A DIAGNOSTIC: not in :attr:`value`, not in any term
    #: or refusal. None (absent from :meth:`as_dict`) on every other read
    psis_sensitivity: dict | None = None

    @property
    def bias(self):
        """The sum of the bias terms' bounds (None where one is refused)."""
        if any(t.value is None for t in self.terms):
            return None
        return float(sum(t.value for t in self.terms))

    @property
    def limit(self):
        return self.tol * self.floor

    @property
    def refusals(self):
        return tuple(dict.fromkeys(t.refused for t in (self.statistical,) + tuple(self.terms) if t.refused is not None))

    @property
    def served(self):
        return not self.refusals

    @property
    def certified(self):
        return self.uncertified is None

    @property
    def heavy_tail(self):
        """The floor qualification of a served observable whose weights' tail shape is ``KHAT_FLAG <= k-hat <
        KHAT_REFUSE`` (:data:`HEAVY_TAIL`), else None.

        In that band the weights' variance may not be finite, so the stated floor is the sample's standard error and
        not a finite-variance SD. What the qualification states beside that is measured, not assumed (the method note
        ``docs/research/psis.md``, Sec. 3): on 539 such reads of a 30-cell pack, 95 % intervals from the raw standard
        error covered a full-N reference of the same cell in 0.974 / 0.953 of stratified disjoint sub-reads at N/4 /
        N/16, against nominal 0.976 / 0.957 (the nominal corrected for the reference containing each sub-read). The
        read's :attr:`psis_sensitivity` states how far its own value would move under Pareto smoothing."""
        khat = self.counts.get("khat")
        if self.served and khat is not None and KHAT_FLAG <= khat < KHAT_REFUSE:
            return HEAVY_TAIL
        return None

    @property
    def tail(self):
        """The :class:`TailDiagnostic` of a read whose statistical term is refused for its tail, else None."""
        r = self.statistical.refused
        if r not in ("weights_tail_too_heavy", "weights_tail_sample_too_small"):
            return None
        c = self.counts
        return TailDiagnostic(self.observable, r, int(self.n_paths), c["khat_tail"], c["khat_raw"], c["khat"],
                              c["khat_threshold"])

    def check(self):
        """Raise by name if the read cannot be served: the refusal carries the read's :attr:`tail` (``tails``) and
        states it in its message; a read refused for its floor states its floor and the limit with its source."""
        if self.refusals:
            parts = [f"{r} ({REFUSALS[r]})" for r in self.refusals]
            if self.statistical.refused == "weights_floor_exceeds_maximum":
                parts.append(f"floor {self.floor:.4g} above floor_max = {self.floor_max:.4g} ({self.floor_max_source})")
            if self.statistical.refused == "weights_variance_exceeds_budget" and self.v_line is not None:
                parts.append(f"v_raw {self.v_raw:.4g} above the line {self.v_line:.4g} ({self.v_line_source})")
            tails = () if self.tail is None else (self.tail,)
            raise WeightsRefusal(self.refusals[0], f"{self.observable} -- " + "; ".join(parts + [str(t) for t in tails]),
                                 tails=tails)

    def as_dict(self):
        d = asdict(self)
        for k in ("uncertified", "floor_max", "floor_max_source", "v_line", "v_line_source", "psis_sensitivity"):
            if d[k] is None:
                del d[k]
        d.update(bias=self.bias, limit=self.limit, refusals=list(self.refusals), served=self.served,
                 flags=list(self.flags), certified=self.certified)
        if (heavy_tail := self.heavy_tail) is not None:
            d["heavy_tail"] = heavy_tail
        return d


def _positive_floor(value, what):
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what}={value!r}: a floor is a positive, finite number") from None
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"{what}={value!r}: a floor is a positive, finite number")
    return v


@dataclass(frozen=True)
class CertificateLimit:
    """The per-voxel limit a certified COLUMNAR object's certificate states, read when the layout is opened
    (:attr:`~dmipy_replay.replay.columnar.ColumnarPack.certificate_limit`, as its ``floor`` is): ``value`` its
    ``certificate.json`` :data:`CERTIFICATE_LIMIT_KEY` (positive, finite), or None where the certificate states none for
    this object, ``where`` the file and field it was read from, or why there is none. A weighted read of a certified
    columnar object whose ``value`` is None is refused by name (``weights_certificate_limit_absent``)."""
    value: float | None
    where: str


def certified_floor_max(meta, floor_max=None, certificate_limit=None):
    """``(floor_max, source)``: the limit a weighted read of the pack with header ``meta`` holds its floor to. The limit
    is the CERTIFICATE's PROMISE, never a measured floor.

    * A certified COLUMNAR object (``certificate_limit`` the :class:`CertificateLimit` its layout read at open; no
      ``"uncertified"`` label in ``meta``) is held to its ``certificate.json`` :data:`CERTIFICATE_LIMIT_KEY`; one whose
      certificate states none is refused by name (``weights_certificate_limit_absent``), never guessed. The caller's
      ``floor_max`` may TIGHTEN it (a smaller or equal value is the limit, its source the caller's) and never loosen
      it: a larger one is refused by name (``weights_floor_max_above_certificate``) rather than clamped, so a read is
      never held to a limit other than the one its caller asked for.
    * A certified ``.rpk`` pack (``certificate_limit`` None): its header states no per-voxel limit, so its reads are
      held to the caller's ``floor_max`` where one is stated, else to none, the source :data:`RPK_NO_LIMIT` saying so
      (0.3.1 refuses no published pack's read for the floor; the spec is ticketed).
    * An uncertified pack (read through ``allow_uncertified``) is held to the caller's ``floor_max`` where one is
      stated, else to none (``(None, None)``): its reads state their floor beside the ``"uncertified pack"`` label."""
    if floor_max is not None:
        floor_max = _positive_floor(floor_max, "floor_max")
    caller = "floor_max= (the caller's)"
    if (meta or {}).get("uncertified") is not None:
        return (None, None) if floor_max is None else (floor_max, caller)
    if certificate_limit is None:                                       # a certified .rpk: no stated per-voxel limit
        return (None, RPK_NO_LIMIT) if floor_max is None else (floor_max, caller + "; a certified .rpk header states "
                                                                                     "no per-voxel limit")
    cert = certificate_limit.value
    if type(cert) not in (int, float) or not math.isfinite(cert) or cert <= 0:
        raise WeightsRefusal("weights_certificate_limit_absent", f"{certificate_limit.where} (value {cert!r})")
    cert = float(cert)
    if floor_max is None:
        return cert, f"the certificate's {CERTIFICATE_LIMIT_KEY} ({certificate_limit.where})"
    if floor_max > cert:
        raise WeightsRefusal("weights_floor_max_above_certificate",
                             f"floor_max = {floor_max:.4g} above the certificate's {CERTIFICATE_LIMIT_KEY} = {cert:.4g}")
    return floor_max, caller + f", within the certificate's {CERTIFICATE_LIMIT_KEY} = {cert:.4g}"


def certificate_v_line(certificate_limit, n):
    """``(line, source)``: the certificate's own line on a read's variance factor, rule (a) of a certified columnar
    object's read: ``v_raw <= n_v x sd_limit^2``, ``n_v`` the read's walker count (a voxel's: its own walkers) and
    ``sd_limit`` its ``certificate.json`` :data:`CERTIFICATE_LIMIT_KEY` (``certificate_limit`` the
    :class:`CertificateLimit` its layout read at open). It is the certificate's hold (b), ``n_v >= V_v / sd^2``, with
    ``V_v`` the mean of the voxel's walkers' predicted second moments: the reader's ``v_raw``, the same estimator, with
    no factor. A limit the certificate does not state is refused by name (``weights_certificate_limit_absent``)."""
    sd = certificate_limit.value
    if type(sd) not in (int, float) or not math.isfinite(sd) or sd <= 0:
        raise WeightsRefusal("weights_certificate_limit_absent", f"{certificate_limit.where} (value {sd!r})")
    line = int(n) * float(sd) ** 2
    return line, (f"n_v x sd_limit^2 = {int(n)} x {float(sd):.4g}^2, the certificate's line on v_raw "
                  f"({certificate_limit.where}); v_raw includes the column's rounding factor v_q, so a rounded column "
                  f"is never looser than its certificate")


def read_plan(observable, cls, F, log_w, bound, v_raw, *, v_budget, tol, n_modes, quant_exponent, strata=None,
              uncertified=None, floor_max=None, floor_max_source=None, certificate_limit=None, tail=None,
              psis_sensitivity=True):
    """The :class:`WeightsReadPlan` of one observable.

    ``tail``: the :class:`WeightsTail` of ``log_w``, shared by every observable a caller reads on the same weights so
    that the tail is fitted once per weight vector, not once per observable; None (the default, for a single read) fits
    it here. A tail whose weights are not this read's ``exp(log_w)`` is refused (ValueError). The plan is the same
    either way, bit for bit.

    ``psis_sensitivity`` (default True): a SERVED read with ``KHAT_FLAG <= k-hat < KHAT_REFUSE`` (the reads that carry
    :attr:`WeightsReadPlan.heavy_tail`) states :attr:`WeightsReadPlan.psis_sensitivity`: ``psis_shift`` the
    Pareto-smoothed self-normalised estimate (:func:`pareto_smooth`, once per weight vector through ``tail``) minus the
    raw one (``sum W F / sum W``, the served value algebraically), ``psis_shift_over_se`` that shift over the read's
    stated standard error (its floor; None where it is 0) and ``psis_sigma`` the fitted generalized-Pareto scale. It is
    a diagnostic of how much the value rests on the few largest weights (``docs/research/psis.md``): the served value,
    every term, flag, count and refusal are the same with it and without it (False), bit for bit. Every other read
    states none.

    ``F`` (N,) per-walker values on the stored paths; ``log_w``, ``bound`` (N,) from :func:`log_weight` or
    :func:`mixture_log_weight`; ``v_raw`` from :func:`predicted_v` / :func:`predicted_v_blocks` /
    :func:`predicted_v_column` (the plan carries ``v_predicted = V_SAFETY x v_raw``); ``v_budget`` the read's
    budget on ``V`` (required: the caller's, no default; above :data:`BUDGET_MAX` the read is refused by name,
    ``weights_budget_beyond_validated_range``); ``n_modes`` the ``M`` of the column; ``tol`` the share of the statistical error the truncation
    bound may take before the flag ``weights_truncation_exceeds_limit`` (quantify, don't refuse). A read whose
    ``v_predicted`` exceeds ``v_budget`` has its statistical term refused by name (``weights_variance_exceeds_budget``): its
    standard error is not to be trusted, the sample's tail is not sampled.

    ``quant_exponent`` (N,): each walker's quantisation exponent ``B_i`` from a rounded column (:func:`log_weight_cells`),
    or None for a float column (required: stated, never assumed). With a rounded column the read carries the
    ``quantisation`` bound (:func:`quantisation_term`) and ``V`` is taken x ``exp(4 max B)`` (Hoeffding's bound on
    ``E[e^{2 e}]``) before the budget.

    The tail of the read's own weights is diagnosed beside ``V`` (:func:`pareto_khat_fit` of ``W``): ``counts['ess']``
    (``(sum W)^2 / sum W^2``), ``counts['khat']`` (the regularised ``k-hat``), ``counts['khat_raw']`` (the
    Zhang-Stephens estimate before the prior), ``counts['khat_tail']`` (``M``) and ``counts['khat_threshold']``
    (:func:`khat_threshold` of ``n``). Above :data:`KHAT_FLAG` the read carries ``weights_tail_heavy``; at or above its
    threshold (served strictly below it) its statistical term is refused by name, ``weights_tail_too_heavy``, the term's source naming ``k-hat``
    and the threshold. A tail with zero spread is not fitted (``khat`` and ``khat_raw`` None, ``M`` and the threshold
    stated): the read carries ``weights_tail_not_fitted`` and is neither flagged heavy nor refused for its tail. A read
    of fewer than :data:`KHAT_MIN_SAMPLE` weights has no tail diagnostic (the four counts None) and its statistical
    term is refused ``weights_tail_sample_too_small``. A read whose floor (``se``, the read's own standard error, the
    plan's ``floor``) exceeds ``floor_max`` has its statistical term refused by name, ``weights_floor_exceeds_maximum``,
    even inside its budget and below its tail threshold; ``floor_max`` None (the default: an uncertified pack's read,
    unless its caller states one) holds the floor to no limit, and the plan states the floor all the same.
    ``floor_max`` is the limit the caller resolved (:func:`certified_floor_max`), ``floor_max_source`` where it came
    from (where a limit is given without one, the caller's; a source with no limit says why there is none, e.g.
    :data:`RPK_NO_LIMIT`); both are stated on the plan (:attr:`WeightsReadPlan.floor_max`). One refused name per term: over its budget the ``V`` refusal is
    named, then the small sample, then the tail, then the floor. A refused read's :attr:`WeightsReadPlan.tail` states the tail.

    ``certificate_limit``: a certified COLUMNAR object's :class:`CertificateLimit` (its layout's, read at open; the
    caller passes it only for such an object). The read's ``V`` is then held to the CERTIFICATE's own line, not to
    ``v_budget``: served iff (a) ``v_raw <= n x sd_limit^2`` (:func:`certificate_v_line`, ``n`` the read's walkers;
    ``weights_variance_exceeds_budget`` above it, the plan stating :attr:`WeightsReadPlan.v_line`), (b) ``k-hat`` below
    its threshold, (c) the floor at most ``floor_max``. ``v_raw`` is the plan's (x the rounding factor of a rounded
    column, 1 for a float column, so never looser than the certificate's ``V``). ``v_budget`` is still refused above
    :data:`BUDGET_MAX` and stated, ``v_predicted`` still ``V_SAFETY x v_raw``; neither serves the read. None (the
    default): ``v_predicted <= v_budget``, as before."""
    if floor_max is not None:
        floor_max = _positive_floor(floor_max, "floor_max")
        if floor_max_source is None:
            floor_max_source = "floor_max= (the caller's)"
    F = np.asarray(F, np.float64)
    n = F.shape[0]
    log_w = np.asarray(log_w, np.float64)
    if log_w.shape != (n,):
        raise ValueError(f"{observable}: {log_w.shape[0]} weights for {n} paths")
    W = np.exp(log_w)
    if tail is None:
        tail = WeightsTail._of_weights(W)               # a single read: its own tail, fitted below if it is needed
    elif not isinstance(tail, WeightsTail) or not tail.matches(W):
        raise ValueError(f"{observable}: tail= is not the WeightsTail of this read's log_w")
    if quant_exponent is None:
        qe, v_q = None, 1.0
    else:
        qe = np.asarray(quant_exponent, np.float64)
        if qe.shape != (n,) or np.any(qe < 0):
            raise ValueError(f"{observable}: quant_exponent must be (N,) and non-negative")
        v_q = float(np.exp(4.0 * np.max(qe)))
    v_raw = float(v_raw) * v_q
    v_pred = V_SAFETY * v_raw
    if certificate_limit is None:                       # a .rpk or an uncertified pack: V_SAFETY x v_raw <= v_budget
        v_line = v_line_src = None
        over = v_pred > v_budget
        v_said = f"V predicted {v_pred:.4g}, budget {v_budget:.4g}"
    else:                                               # a certified columnar object: (a), the certificate's own line
        v_line, v_line_src = certificate_v_line(certificate_limit, n)
        over = v_raw > v_line
        v_said = f"v_raw {v_raw:.4g}, the certificate's line {v_line:.4g} ({v_line_src}); budget {v_budget:.4g} not used"
    if v_budget > BUDGET_MAX or not np.any(W > 0):
        # a budget beyond the validated range, or no stored path with the target's law: nothing is served
        name = ("weights_budget_beyond_validated_range" if v_budget > BUDGET_MAX else
                "weights_variance_exceeds_budget" if over else "weights_all_weights_zero")
        src = f"{int(np.sum(W == 0))} of {int(n)} weights are 0, {v_said}"
        return WeightsReadPlan(
            observable=observable, cls=cls, value=float("nan"), n_paths=n,
            statistical=Term("statistical", None, "statistical", src, name),
            terms=(Term("truncation", None, "bound", src, name),), floor=float("nan"),
            floor_source="no estimate", tol=float(tol), flags=(),
            v_raw=float(v_raw), v_predicted=float(v_pred), v_budget=float(v_budget), uncertified=uncertified,
            floor_max=floor_max, floor_max_source=floor_max_source, v_line=v_line, v_line_source=v_line_src,
            counts=dict(v_raw=float(v_raw), v_pred=float(v_pred), v_budget=float(v_budget), mean_w=0.0, ess=0.0,
                        ess_fraction=0.0, khat=None, khat_raw=None, khat_tail=None, khat_threshold=None,
                        zero_weight_paths=int(n)))
    est, se, beta = control_variate(F, W, strata)
    se_w = stratified_se(W, strata)
    z = mean_w_z(W, se_w)
    trunc = truncation_term(F, W, beta, bound)
    ess = float(W.sum() ** 2 / np.sum(W * W))
    if n >= KHAT_MIN_SAMPLE:
        khat_raw, khat, khat_tail = tail.fit()          # once per weight vector (WeightsTail), not per observable
        khat_thr = khat_threshold(n)
    else:
        khat_raw = khat = khat_tail = khat_thr = None
    if v_line is None:
        src = (f"the read's weighted paths: standard error of W (F - beta), V predicted {v_pred:.4g} "
               f"(light-tailed, x {V_SAFETY:g}), budget {v_budget:.4g}, sample E[W^2] {float(np.mean(W * W)):.4g}")
    else:
        src = (f"the read's weighted paths: standard error of W (F - beta), {v_said}, "
               f"sample E[W^2] {float(np.mean(W * W)):.4g}")
    if over:
        stat = Term("statistical", None, "statistical", src, "weights_variance_exceeds_budget")
    elif n < KHAT_MIN_SAMPLE:
        stat = Term("statistical", None, "statistical",
                    src + f"; {n} weights, fewer than KHAT_MIN_SAMPLE = {KHAT_MIN_SAMPLE}: no tail diagnostic",
                    "weights_tail_sample_too_small")
    elif khat is not None and khat >= khat_thr:                         # the card: served only where k-hat < 0.7
        stat = Term("statistical", None, "statistical",
                    src + f"; tail k-hat {khat:.4g} (raw {khat_raw:.4g}) of the {khat_tail} largest weights at or above "
                          f"the threshold min(1 - 1/log10 S, {KHAT_REFUSE:g}) = {khat_thr:.4g} at S = {n} (ESS {ess:.4g})",
                    "weights_tail_too_heavy")
    elif floor_max is not None and se > floor_max:
        stat = Term("statistical", None, "statistical",
                    src + f"; floor {se:.4g} (the read's own standard error) above floor_max = {floor_max:.4g} "
                          f"({floor_max_source})",
                    "weights_floor_exceeds_maximum")
    else:
        stat = Term("statistical", se, "statistical", src)
    terms = (Term("truncation", trunc, "bound",
                  f"the mode series truncated at M = {int(n_modes)}: remainder bound "
                  f"max {float(np.max(bound)):.3g} in log W, propagated through the control variate"),)
    flags = ["weights_beta_in_sample"]
    if stat.value is not None and trunc > tol * se:
        flags.append("weights_truncation_exceeds_limit")
    quant = None
    if qe is not None:
        quant = quantisation_term(F, W, beta, qe)
        terms += (Term("quantisation", quant, "bound",
                       f"the column's stochastic rounding: exponent max {float(np.max(qe)):.3g}, "
                       f"bias <= mean W (e^B - 1) |F - beta|; V x {v_q:.6g}"),)
        if stat.value is not None and quant > tol * se:
            flags.append("weights_quantisation_exceeds_limit")
    if abs(z) > MEAN_W_Z:
        flags.append("weights_mean_inconsistent")
    if khat is not None and khat > KHAT_FLAG:
        flags.append("weights_tail_heavy")
    if n >= KHAT_MIN_SAMPLE and khat is None:
        flags.append("weights_tail_not_fitted")
    sensitivity = None
    if psis_sensitivity and stat.value is not None and khat is not None and KHAT_FLAG <= khat < KHAT_REFUSE:
        # a diagnostic beside heavy_tail, computed on copies: nothing below reads it back into the served read
        Ws, smooth = tail.smoothed()
        shift = self_normalised(F, Ws) - self_normalised(F, W)
        sensitivity = dict(psis_shift=shift, psis_shift_over_se=shift / se if se > 0 else None,
                           psis_sigma=smooth["sigma"])
    return WeightsReadPlan(observable=observable, cls=cls, value=est, n_paths=n, statistical=stat, terms=terms,
                           floor=se, floor_source="the read's own statistical error", tol=float(tol),
                           flags=tuple(flags), v_raw=float(v_raw), v_predicted=float(v_pred),
                           v_budget=float(v_budget), uncertified=uncertified,
                           floor_max=floor_max, floor_max_source=floor_max_source, v_line=v_line,
                           v_line_source=v_line_src,
                           counts=dict(v_raw=float(v_raw), v_pred=float(v_pred), v_budget=float(v_budget), mean_w=float(np.mean(W)),
                                       se_mean_w=se_w, mean_w_z=z, w2_sample=float(np.mean(W * W)), ess=ess,
                                       ess_fraction=ess / n, khat=khat, khat_raw=khat_raw, khat_tail=khat_tail,
                                       khat_threshold=khat_thr, beta=beta,
                                       bound_max=float(np.max(bound)),
                                       v_quant_factor=v_q,
                                       quant_exponent_max=None if qe is None else float(np.max(qe)),
                                       zero_weight_paths=int(np.sum(W == 0))),
                           psis_sensitivity=sensitivity)


# ---------------------------------------------------------------------------------------------------------------------
# reads from a decoded column through its header alone: one rung, a rung per walker, a rung per (walker, object), or both
# pooled reference designs
# ---------------------------------------------------------------------------------------------------------------------
#
# *The reference the header states.* Designs ``d`` tile the pack's walkers; a design of share ``s_d`` (its walkers over the
# pack's) draws, per **block** ``b`` (the walker, or the (walker, object)), one rung ``k`` with probability ``f_k``. A path's
# density under the pack is the balance heuristic's denominator
#
#     m = sum_d s_d m_d,   m_d = prod_b m_{d,b},   m_{d,b} = sum_k f_k prod_{c in b} q_{k,c},
#
# and the read's weight is ``W = q' / m``: the walker's own rung does not enter (``E_pack[W F] = E_target[F]`` for every
# design, one rung included, where ``m = q_k``). Per (block, rung) the terms are those of :func:`cell_terms` of the pair
# (target, rung) summed over the block's rows: ``x_{b,k} = sum log q'_c / q_{k,c}`` and ``log (m_{d,b} / q'_b) = log sum_k
# f_k exp(-x_{b,k})``. A rung of permeability 0 on a row with a granted crossing has ``q_k = 0`` and drops out of its block;
# a walker whose path has zero density under every design contradicts the header and is refused
# (``weights_reference_path_impossible``).
#
# *The rounding's bound for a mixture.* The decoded modes are ``U + d``, ``d`` independent, zero mean, in an interval of
# width ``step_j``. With ``pi_a = w_a q_a / m`` the path's posterior over components ``a`` (a design and, per block, a
# rung), ``e^eps = 1 / sum_a pi_a e^{delta_a}`` for the error ``eps`` of the decoded ``log W`` and ``delta_a`` the error of
# ``log q_a / q'`` (linear in ``d``). Jensen and Hoeffding's lemma give, with ``B = max_a B_a`` over the components with
# ``q_a > 0`` and ``B_a`` the single-rung exponent of the component's (target, rungs) pair,
#
#     e^{-B} <= E[e^eps | path] <= e^B,       E[e^{2 eps} | path] <= e^{4 B}:
#
# the single rung's bracket with the worst component's exponent. A component of a product over blocks adds its blocks'
# exponents, so ``B = max_d sum_b max_k B_{d,b,k}``; the truncation bound follows the same way. One rung is the single-rung
# read exactly.

def check_resolves(col, header, kappa_table):
    """The target's permeability per row of ``col`` (:func:`~dmipy_replay.replay.weights.column.cell_kappa`), after the
    header's check, if the column's rows resolve everything the target and the header's reference resolve; refused by name
    otherwise (``weights_level_too_coarse``): a target or a rung table that changes inside a row's cell (objects or
    bands) and a rung per (walker, object) at a level that sums objects. Names, with the header's own fields, the
    refusals of :func:`~dmipy_replay.replay.weights.column.check_header`."""
    h = check_header(header)
    edges = h["band_edges"]
    kt = np.asarray(cell_kappa(col, kappa_table, edges), np.float64)
    nb = len(edges) - 1
    for i, d in enumerate(h["reference"]["designs"]):
        if d["kind"] == "walker_object" and col.obj is None:
            raise CodecRefusal("weights_level_too_coarse", f"{col.level}: design {i} draws a rung per (walker, object)")
    # Resolving a table depends on its rungs alone, regardless of which
    # walkers drew from it or the probabilities of drawing each rung.
    tables = {id(d["rungs"]): d["rungs"] for d in h["reference"]["designs"]}
    for rungs in tables.values():
        check_rungs_resolve(col, rungs, nb)
    return kt


def check_rungs_resolve(col, rungs, n_bands):
    """Refused by name (``weights_level_too_coarse``, as :func:`~dmipy_replay.replay.weights.column.cell_kappa` refuses
    a rung's table ``(n_bands, n_objects)``, constant in time) where a rung of ``rungs`` ``(K, n_objects)`` differs
    between objects and ``col``'s rows sum objects over a band or segment they hold: a rung table never changes inside a
    segment, so that is the one refusal its tables can draw, and every rung draws it with the same text."""
    r = np.asarray(rungs, np.float64)
    if col.obj is None and np.any(r.max(1) != r.min(1)):
        rows = np.arange(int(n_bands))                                          # a varying rung varies in every band
        hit = (np.intersect1d(rows // col.bands_per_segment, np.unique(col.seg)) if col.band is None
               else np.intersect1d(rows, col.band))
        if hit.size:
            raise CodecRefusal("weights_level_too_coarse", f"{col.level}: the target differs between objects")


#: The working memory (bytes) of the column's part of a read, bounded: ``ROW_BYTES`` per decoded row of the largest walker
#: chunk the read holds (one chunk's rows: decoded, their terms formed and folded into the walkers' sums) plus
#: ``WALKER_BYTES`` per walker and horizon (the walkers' log weights, bounds, exponents and variance terms), whatever the
#: number of walkers: ``peak <= ROW_BYTES rows_chunk + WALKER_BYTES H n_walkers`` (plus the interpreter's small objects;
#: a mixture's Poisson sums work in batches of at most 4 096 rows and :data:`POISSON_BATCH_ELEMENTS` elements, a fixed
#: working set beside it). Measured with tracemalloc on an end-to-end replay pack of one rung at 1x and 4x its walkers:
#: 270-370 and 33 bytes; the read held every decoded row, 2 430 bytes each, before. A reference of ``K`` nodes holds its
#: rows' terms per node, ``K`` times the rung part of a row's bytes, and its rung tables ``(K, n_objects)`` for the read
#: (:data:`RUNG_TABLE_BYTES` per node and object and design, not counted here): on the 201-node, 10^4-object column of
#: ``tests/test_weights_many_objects.py`` the peak is about 123 MB at 1 024 and at 2 048 walkers alike (chunks of 128
#: walkers).
ROW_BYTES = 400
WALKER_BYTES = 40


def _sum_weight_components(terms):
    """Accumulate float64 terms from first to last in reference order, in place."""
    return np.add.accumulate(terms, axis=0, out=terms)[-1]


class _DesignRows:
    """The per-(rung, row) terms of one :class:`Density` (a header design, or identical designs merged) on a decoded column's rows, formed once and folded over any prefix of
    the rows (a horizon): ``x`` (log q'/q_k), ``rem`` (truncation), ``qe`` (rounding exponent), ``dl`` (rounding interval,
    :func:`cell_interval`), ``dead`` (``q_k = 0``). The rungs are the nodes of the design's reference density, and the
    weight is the marginal over them (the balance heuristic, ``m = sum_k f_k q_k``): no walker's own node is read."""

    def __init__(self, col, h, kt, d, table, basis=None, *, absolute=False):
        self.rungs = d.rungs
        self.f = d.fractions
        self.per_obj = d.kind == "walker_object"
        self.share = d.share
        self.n_obj = h["n_objects"]
        obj = row_objects(col)
        kr = table.rungs[:, obj]                           # (K, rows): each rung at the rows (held by check_resolves)
        ng = np.asarray(col.ng)
        self.dead = (ng[None, :] > 0) & (kr == 0.0)
        crossings = 0 if absolute else np.where(self.dead, 0, ng[None, :])
        self.x, self.rem, self.qe, self.dl = _rung_terms(crossings, col.U, kt, table, obj, col.u_max, col.steps, basis)
        if absolute:
            with np.errstate(divide="ignore"):
                self.x -= ng[None, :] * np.log(np.where(kr > 0, kr, 1.0))
        self.walker = np.asarray(col.walker, np.int64)
        self.key = self.walker * self.n_obj + col.obj if self.per_obj else self.walker

    def fold(self, end, n):
        """``(log m_d / q', truncation, rounding exponent, rounding interval)`` per walker (``(n,)``) over rows ``[:end]``:
        -inf where the design has zero density on the path. The bounds of a block are the largest over its live rungs, and
        a walker's the sum over its blocks."""
        K = len(self.f)
        ub, binv = np.unique(self.key[:end], return_inverse=True)
        binv = binv.reshape(-1)
        nbk = len(ub)
        bw = ub // self.n_obj if self.per_obj else ub                                  # each block's walker
        at = (np.arange(K)[:, None] * nbk + binv[None, :]).reshape(-1)

        def bsum(v):                                       # (K, rows) -> (K, blocks): each block's rows added in order
            return np.bincount(at, np.ascontiguousarray(v, np.float64).reshape(-1), K * nbk).reshape(K, nbk)
        dead_rows = self.dead[:, :end]
        dead = bsum(dead_rows) > 0                                                     # (K, blocks)
        X, R, E, L = (bsum(np.where(dead_rows, 0.0, v[:, :end])) for v in (self.x, self.rem, self.qe, self.dl))
        with np.errstate(divide="ignore", invalid="ignore"):
            A = np.where(dead, -np.inf, np.log(self.f)[:, None] - X)                   # log f_k q_k / q'
        mx = A.max(0)
        alive = np.isfinite(mx) | (mx == np.inf)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            mass = np.exp(A - np.where(alive, mx, 0.0)[None, :])
            lse = np.where(mx == np.inf, np.inf, np.where(alive, mx + np.log(_sum_weight_components(mass)), -np.inf))
        y, rb, eb, lb = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        gone = np.zeros(n, bool)
        np.add.at(y, bw[alive], lse[alive])
        gone[bw[~alive]] = True
        np.add.at(rb, bw[alive], np.where(dead, -np.inf, R).max(0)[alive])
        np.add.at(eb, bw[alive], np.where(dead, -np.inf, E).max(0)[alive])
        np.add.at(lb, bw[alive], np.where(dead, -np.inf, L).max(0)[alive])
        return (np.where(gone, -np.inf, y), np.where(gone, -np.inf, rb), np.where(gone, -np.inf, eb),
                np.where(gone, -np.inf, lb))


def log_weight_horizons(col, header, kappa_table, ends):
    """``(log W, truncation bound, quantisation exponent, rounding interval)``, each ``(H, n_walkers)``, of the read at
    ``kappa_table``
    ``(n_bands, n_objects)`` (a ``(n_bands,)`` vector is uniform over objects) over the first ``ends[h]`` rows of the
    decoded (or float) column ``col`` for each horizon ``h`` (rows in segment order: a horizon's rows are those of the
    segments up to it): ``W = q' / m``, ``m`` the pack's density of the path the header's designs state (the
    derivation above; identical designs are one density, :func:`distinct_designs`, so their terms are formed once). The rows' terms are formed once; a horizon folds its prefix, so the horizon's entry is what
    :func:`log_weight_column` returns on that prefix. The truncation bound (``|log W - log W(exact)| <=`` it) and the
    rounding's Hoeffding exponent ``B`` (``e^{-B} <= E e^eps <= e^B``; zero for a float column) are those of
    :func:`read_plan`. The rounding interval ``Delta`` (``|eps| <= Delta`` for every rounding) is formed as ``B`` is: per
    component (a design and, per block, a node of its density) the sum of :func:`cell_interval` over the read's rows, the
    largest over a block's live nodes, summed over the blocks, the largest over the designs (``e^eps`` is a weighted mean of
    the components' ``e^{-delta_a}``, so ``|eps| <= max_a |delta_a|``).

    Refused by name: ``weights_level_too_coarse`` (a level that cannot resolve the target, a rung table or a rung per
    (walker, object)), ``weights_reference_path_impossible`` (a walker's path has zero density under every design) and the
    header's (:func:`~dmipy_replay.replay.weights.column.check_header`)."""
    terms = ReferenceTerms(header)
    target = check_resolves(col, terms.h, kappa_table)
    result = terms.log_weight_horizons(col, target, ends)
    if np.any(target[:max(ends)] > 0) and terms.impermeable:
        raise WeightsRefusal("weights_reference_impermeable")
    return result


def check_stored_mixture(header, streams, seeded):
    """Check all segment denominators against the block shares and the rounding interval."""
    densities = distinct_designs(header, seeded.mask)
    tables = [RungTable(d.rungs) for d in densities]
    segments = tuple(range(header["n_segments"]))
    level = "object" if "object" in header["levels"] else "cell"
    if level not in header["levels"]:
        raise CodecRefusal("design_table_mismatch", "reference density requires object-resolved trial modes")
    for first, col in _read_chunks(header, streams, level, segments, header["n_walkers"], header["chunk_walkers"]):
        part = slice(first, first + col.n_walkers)
        share = seeded.shares[part]
        rows = [_DesignRows(col, header, 0.0, d, t, absolute=True) for d, t in zip(densities, tables)]
        for segment in segments:
            end = np.searchsorted(col.seg, segment, side="right")
            folds = [r.fold(end, col.n_walkers) for r in rows]
            got = seeded.logs[segment, part]
            # Float64 log components are reconstructed from rounded modes.
            # Test the 1e-12 share interval widened by each component's
            # declared rounding bound, and allow for floating-point sums.
            limits = []
            for beta in (share * (1 - 1e-12), np.minimum(1, share * (1 + 1e-12))):
                low, high = [], []
                with np.errstate(divide="ignore"):
                    for d, (log_q, _, _, delta) in zip(densities, folds):
                        log_share = np.log(beta if d.kind == "walker" else 1 - beta)
                        delta = np.where(np.isfinite(log_q), delta, 0.0)
                        low.append(log_share + log_q - delta)
                        high.append(log_share + log_q + delta)
                limits.append((np.logaddexp.reduce(low, axis=0), np.logaddexp.reduce(high, axis=0)))
            lower = np.minimum(limits[0][0], limits[1][0])
            upper = np.maximum(limits[0][1], limits[1][1])
            slack = 32 * np.finfo(float).eps * np.maximum(1, np.abs(got))
            bad = (got < lower - slack) | (got > upper + slack)
            if np.any(bad):
                walker = first + int(np.flatnonzero(bad)[0])
                raise CodecRefusal("design_table_mismatch", f"segment {segment}: density disagrees at walker {walker}")


class ReferenceTerms:
    """The reference a header states, read from the header once for a whole read: ``h`` the checked header
    (:func:`~dmipy_replay.replay.weights.column.check_header`) and ``densities`` its :func:`distinct_designs`, the
    rung tables as arrays (``tables``, :class:`RungTable`). Built from the header it is given at each read; nothing is
    kept between reads."""

    def __init__(self, header, seeded=None):
        self.h = check_header(header)
        self.seeded = seeded is not None
        self.densities = distinct_designs(self.h, None if seeded is None else seeded.mask)
        self.tables = [RungTable(d.rungs) for d in self.densities]
        self.log_shares = np.log(np.array([d.share for d in self.densities]))[:, None]
        self._basis = None

    @property
    def impermeable(self):
        return all(not np.any(design.rungs) for design in self.densities)

    def _prepare_basis(self, layout, targets, cache=None):
        if self.seeded:
            return
        # Invalid target entries keep the per-row checks and evaluation of the decoded route.
        if targets.ndim != 1 or not np.all(np.isfinite(targets) & (targets >= 0)):
            return
        steps = np.asarray(self.h["levels"][layout.level]["steps"], np.float64)
        objects = row_objects(layout)
        # A layout includes sites with no decoded rows. If evaluating one of
        # those sites fails, leave the evaluation to the decoded rows.
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            try:
                use = _BASIS_CACHE if cache is None else cache
                if cache is False:
                    self._basis = _ReadRungBasis(targets, objects, self.tables, layout.u_max, steps)
                else:
                    key = _basis_key(targets, objects, self.tables, layout.u_max, steps)
                    hit = use.get(key)
                    if hit is None:
                        hit = _ReadRungBasis(targets, objects, self.tables, layout.u_max, steps)
                        if len(use) >= _BASIS_CACHE_MAX:
                            use.pop(next(iter(use)))
                        use[key] = hit
                    else:
                        # the cache is keyed by the tables' bytes, so this read's tables are the cached ones
                        # value for value; rebind the by-object index to this read's table objects (a shallow
                        # copy: the cached basis itself is not touched)
                        from copy import copy
                        hit = copy(hit)
                        hit.den_index = {table: np.searchsorted(hit.den, table.vals) for table in self.tables}
                    self._basis = hit
            except FloatingPointError:
                pass

    def log_weight_horizons(self, col, kt, ends, *, stored_log=None):
        """:func:`log_weight_horizons` of ``col`` whose rows :func:`check_resolves` has held to the target and this
        header: ``kt`` the target per row it returned (or its first rows' entries, for rows that are a head of those
        it judged)."""
        n = col.n_walkers
        ends = [int(e) for e in ends]
        if not ends or min(ends) < 0 or max(ends) > len(col.walker) or ends != sorted(ends):
            raise ValueError(f"ends: ascending row counts within the column's {len(col.walker)} rows; got {ends}")
        if self.seeded:
            return self._stored_weight_horizons(col, kt, ends, stored_log)
        rows = [_DesignRows(col, self.h, kt, d, t, self._basis) for d, t in zip(self.densities, self.tables)]
        shares = self.log_shares
        lw, bd, qx, dx = [], [], [], []
        for end in ends:
            folds = [r.fold(end, n) for r in rows]
            Y = np.stack([f[0] for f in folds])
            mx = Y.max(0)
            if not np.all(mx > -np.inf):
                raise WeightsRefusal("weights_reference_path_impossible",
                                     f"{int(np.sum(~(mx > -np.inf)))} walkers' paths have zero density under every "
                                     f"design")
            with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                mass = np.exp(shares + Y - np.where(np.isfinite(mx), mx, 0.0)[None, :])
                lm = np.where(mx == np.inf, np.inf, mx + np.log(_sum_weight_components(mass)))
            lw.append(-lm)
            bd.append(np.max(np.stack([f[1] for f in folds]), 0))
            qx.append(np.max(np.stack([f[2] for f in folds]), 0))
            dx.append(np.max(np.stack([f[3] for f in folds]), 0))
        return np.stack(lw), np.stack(bd), np.stack(qx), np.stack(dx)

    def _stored_weight_horizons(self, col, kt, ends, den):
        # Absolute target log density in the same base measure as the tensor.
        # The denominator was evaluated before quantisation, so only the
        # target's modes contribute rounding error.
        kt = np.asarray(kt)
        if np.any(~np.isfinite(kt) | (kt < 0)):
            raise ValueError("the target permeability must be finite and non-negative")
        k, inverse = np.unique(kt, return_inverse=True)
        M = col.U.shape[1]
        coeff = wb.coefficients(k, col.u_max, M)[inverse]
        with np.errstate(divide="ignore", invalid="ignore"):
            lead = np.where(col.ng > 0, col.ng * np.log(kt), 0.0)
        log_q = lead - np.sum(coeff * col.U, axis=1)
        interval = np.abs(coeff * col.steps)
        qe = np.sum(interval ** 2, axis=1) / 8.0
        dl = interval.sum(axis=1)
        # Bound truncation for both the target and the unrounded mixture.
        tail = wb.tail_bound(k, 0.0, col.u_max, M)[inverse]
        objects = row_objects(col)
        ref_tail = np.maximum.reduce([wb.tail_bound(t.vals, 0.0, col.u_max, M)[t.index].max(0)[objects]
                                      for t in self.tables])
        rem = (np.maximum(col.U[:, 0], 0) + col.steps[0]) * (tail + ref_tail)
        out = [np.stack([np.bincount(col.walker[:e], weights=x[:e], minlength=col.n_walkers) for e in ends])
               for x in (log_q, rem, qe, dl)]
        out[0] -= den
        return tuple(out)


def log_weight_column(col, header, kappa_table):
    """``(log W, truncation bound, quantisation exponent)`` per walker (``(n_walkers,)``) of the read at ``kappa_table``
    from the whole of the column ``col`` and the reference its header states: :func:`log_weight_horizons` at one horizon,
    the column's last row. One rung is :func:`log_weight_cells` exactly."""
    lw, b, q, _ = log_weight_horizons(col, header, kappa_table, [len(col.walker)])
    return lw[0], b[0], q[0]


@dataclass(frozen=True)
class Density:
    """One reference density of the pack: a design of the header, or several that state the same density. ``kind``
    ("walker" or "walker_object"), ``rungs`` (K, n_objects), ``fractions`` (K,), ``mask`` (n_walkers,) the walkers drawn
    from it, ``share`` = ``mask.sum() / n_walkers``."""
    kind: str
    rungs: np.ndarray
    fractions: np.ndarray
    mask: np.ndarray
    share: float


def _density_spans(header):
    """The distinct densities of a checked header, with their original spans."""
    out = []
    for d in header["reference"]["designs"]:
        rungs, f = np.asarray(d["rungs"], np.float64), np.asarray(d["fractions"], np.float64)
        same = [i for i, (kind, r, ff, _) in enumerate(out)
                if kind == d["kind"] and r.shape == rungs.shape and (r is rungs or np.array_equal(r, rungs)) and np.array_equal(ff, f)]
        if same:
            out[same[0]][3].append(d["walkers"])
        else:
            out.append((d["kind"], rungs, f, [d["walkers"]]))
    return out


def distinct_designs(header, design_a=None):
    """The header's designs with identical densities merged, in the order of their first design: designs that state the
    same ``kind``, the same ``rungs`` and the same ``fractions`` (exact equality; their ``seed`` may differ) draw from one
    density ``m_d``, and ``sum_d s_d m_d`` over them is that density at the sum of their shares, so they are ONE
    :class:`Density` whose walkers are the union of theirs. A header whose designs are all distinct gives one entry per
    design, its share ``(walkers[1] - walkers[0]) / n_walkers``. The weight is the same number; merged designs' log
    weight may differ from the per-design sum in the last bits (``log(s_1 + s_2)`` against the sum of two terms)."""
    h = check_header(header)
    if has_walker_sets(h) and design_a is None:
        raise CodecRefusal("design_mask_mismatch", "seeded reference requires its verified packed mask")
    n = h["n_walkers"]
    out = _density_spans(h)
    dens = []
    for kind, rungs, f, spans in out:
        mask = np.zeros(n, bool)
        for span in spans:
            if isinstance(span, dict):
                a, b = span["span"]
                mask[a:b] = design_a[a:b] if kind == "walker" else ~design_a[a:b]
            else:
                a, b = span
                mask[a:b] = True
        dens.append(Density(kind, rungs, f, mask, float(mask.sum() / n)))
    return dens


def _pooled_rungs(rungs, fractions, shares):
    """The walker density's nodes at the original design shares."""
    sh = np.asarray(shares, np.float64)
    share = sh.sum()
    return (np.concatenate(rungs), np.concatenate([s * f for s, f in zip(sh, fractions)]) / share, float(share))


def canonical_designs(header, design_a=None):
    """The pack's mixture in the form the variance predictor takes, over :func:`distinct_designs` (identical designs one
    density): the densities that draw a rung per walker are one reference density (its nodes the densities' ``rungs``,
    their probabilities ``s_d f_k``: the density ``sum_d s_d sum_k f_k q_k`` is the same), each density that draws per
    (walker, object) its own. ``[(kind, rungs (K, n_objects), fractions (K,), walkers mask, share)]``. A header of
    copies of one design (a merged pack's shards) is that design's rungs, at share 1."""
    h = check_header(header)
    n = h["n_walkers"]
    ds = distinct_designs(h, design_a)
    pw = [d for d in ds if d.kind == "walker"]
    out = []
    if pw:
        mask = np.zeros(n, bool)
        for d in pw:
            mask |= d.mask
        rungs, f, share = _pooled_rungs([d.rungs for d in pw], [d.fractions for d in pw], [d.share for d in pw])
        out.append(("walker", rungs, f, mask, share))
    for d in ds:
        if d.kind == "walker_object":
            out.append(("walker_object", d.rungs, d.fractions, d.mask.copy(), d.share))
    return out


class VFactor:
    """The read's tracked ``v_raw`` at ``n_horizons`` horizons, built over the walker chunks of a column: :meth:`add` takes
    one chunk's decoded rows (walkers indexed within the chunk; ``first`` its first walker's index) and the rows each
    horizon reaches, :meth:`values` is ``v_raw`` per horizon. Per walker only its predicted second moment (or its log) is
    kept, never rows; the walkers' mean and the pack's combination are over every walker and are formed once all chunks
    are in. A walker's number depends on its rows alone and the means run over
    the walkers in order, so :meth:`values` equals :func:`predicted_v_column` of the whole column bit for bit.

    Several designs: each walker's predicted second moment is the derivation's (4), :func:`pooled_log_second_moment`
    of every design's factor on that walker's loads (``logv[d, horizon, walker]``, formed by :meth:`add` for EVERY walker
    whatever design walked it) at the pack's shares; a mean over walkers is taken after the combination."""

    def __init__(self, header, kappa_table, n_horizons, n_walkers, seeded=None):
        self.h = check_header(header)
        self.table = kappa_table
        self.designs = canonical_designs(self.h, None if seeded is None else seeded.mask)
        self.shares = None if seeded is None else seeded.shares[:n_walkers]
        self.tables = []
        self._slopes = {}
        # Different block designs can use the same permeability table.
        for _, rungs, _, _, _ in self.designs:
            table = next((t for t in self._slopes if np.array_equal(rungs, t.rungs)), None)
            if table is None:
                table = RungTable(rungs)
                self._slopes[table] = wb.coefficient_slopes(table.vals, self.h["u_max"], self.h["n_modes"])
            self.tables.append(table)
        self._shared_tables = {t for t in self._slopes if self.tables.count(t) > 1}
        self.one_rung = (len(self.designs) == 1 and self.designs[0][0] == "walker" and len(self.designs[0][2]) == 1)
        shape = (int(n_horizons), int(n_walkers))
        if self.one_rung:
            self.second_moment = np.zeros(shape)
        else:
            self.logv = np.zeros((len(self.designs),) + shape)

    def add(self, first, col, ends):
        """Take the walkers ``first .. first + col.n_walkers`` of ``col`` (one chunk's rows, in segment order), the first
        ``ends[i]`` rows being horizon ``i``'s, each horizon's rows held to the target and the header by
        :func:`check_resolves`."""
        for i, end in enumerate(ends):
            rows = head(col, end)
            self.add_rows(i, first, rows, check_resolves(rows, self.h, self.table))

    def add_rows(self, i, first, rows, kt):
        """Horizon ``i``'s entries of the walkers ``first .. first + rows.n_walkers`` from ``rows`` (a chunk's rows up
        to the horizon) whose rows :func:`check_resolves` has held to the target and the header: ``kt`` the target per row
        (:func:`~dmipy_replay.replay.weights.column.table_at`)."""
        h, n = self.h, rows.n_walkers
        nb = len(h["band_edges"]) - 1
        span = nb + h["n_segments"]
        obj = row_objects(rows)
        if self.one_rung:
            kr = self.designs[0][1][0][obj]
            self.second_moment[i, first:first + n] = predicted_second_moment_cells(rows.walker, n, rows.U, kt, kr,
                                                                                   rows.u_max)
            return
        pos = rows.band if rows.band is not None else nb + rows.seg
        uc, cell = np.unique(obj * span + pos, return_inverse=True)
        cell = cell.reshape(-1)
        kt_c = np.zeros(len(uc))
        kt_c[cell] = kt
        used = rows.U[:, 0] > 0                                                          # a row with a trial
        if np.any(kt_c < 0):
            raise ValueError("kappa_tgt and block_of_cell (C,); rungs (K,) or (K, C) and fractions (K,); "
                             "permeabilities non-negative")
        U, w, c = rows.U[used], rows.walker[used], cell[used]
        a_t = cell_compensator(U, kt_c[c], rows.u_max)
        objects = obj[used]
        shared = {}
        use_slopes = (rows.u_max, U.shape[-1]) == (h["u_max"], h["n_modes"])
        for d, ((kind, _, f, _, _), table) in enumerate(zip(self.designs, self.tables)):
            blk = np.zeros(len(uc), np.int64) if kind == "walker" else uc // span
            a_k = shared.get(table)
            if a_k is None:
                slope = self._slopes[table] if use_slopes else None
                a_k = _rung_compensators(U, table, objects, rows.u_max, slope).T
                if table in self._shared_tables:
                    shared[table] = a_k
            lv, _ = block_terms(w, n, c, a_t, a_k, kt_c, f, blk)
            self.logv[d, i, first:first + n] = lv

    def log_second_moments(self):
        """Per horizon and walker, the log of the walker's predicted second moment, ``(n_horizons, n_walkers)``: one
        rung's single-rung predictor, or the per-walker pooled form (4) over the designs (:func:`pooled_log_second_moment`
        at the pack's shares; one design: its own factor exactly)."""
        if self.one_rung:
            with np.errstate(divide="ignore"):
                return np.log(self.second_moment)
        if self.shares is not None:
            shares = np.stack([self.shares if d[0] == "walker" else 1 - self.shares for d in self.designs])
            with np.errstate(divide="ignore", invalid="ignore"):
                terms = np.where(shares[:, None, :] > 0, np.log(shares[:, None, :]) - self.logv, -np.inf)
            return -np.logaddexp.reduce(terms, axis=0)
        return pooled_log_second_moment(self.logv, [d[4] for d in self.designs])

    def _second_moments(self):
        if self.one_rung:
            return self.second_moment
        with np.errstate(over="ignore"):
            return np.exp(self.log_second_moments())

    def values(self):
        """``v_raw`` per horizon, ``(n_horizons,)``: the walkers' mean of the per-walker predicted second moment."""
        return np.array([float(np.mean(m)) for m in self._second_moments()])

    def values_by_group(self, groups, n_groups):
        """``v_raw`` per horizon and group, ``(n_horizons, n_groups)``: :meth:`values` with the walkers' mean taken over
        one group's walkers (``groups`` (n_walkers,) ints in ``[0, n_groups)``; -1 a walker of no group). A walker's
        number is its own (its rows alone, and with several designs (4) at the PACK's shares), so a group holding every
        walker is :meth:`values` bit for bit. A group with no walker is NaN.

        Several designs: the mean over the group's walkers of (4), every design's factor on each walker's loads
        combined with ``s_d`` the design's share of the PACK's walkers, the share the read's weight ``W = q' / m``, ``m =
        sum_d s_d m_d``, is formed with (:func:`log_weight_horizons`). A group is chosen by where its walkers started and
        a design by walker index, so (starts i.i.d. whatever the design) a group's walkers are in law a sample of the
        pack's density ``m`` restricted to the group's starts, and (4) bounds each walker's term whichever design walked
        it. The group's realised design shares do not enter: they would be the shares of a weight formed with them,
        which this read does not form; a group holding one design's walkers alone still combines every design."""
        g = np.asarray(groups, np.int64)
        m = self._second_moments()
        out = np.full((m.shape[0], int(n_groups)), np.nan)
        for v in range(int(n_groups)):
            sel = g == v
            if sel.any():
                out[:, v] = [float(np.mean(mi[sel])) for mi in m]
        return out


def predicted_v_column(col, header, kappa_table):
    """The read's tracked ``v_raw`` from a column and its header: a pack of one rung is the single-rung predictor
    (:func:`predicted_second_moment_cells`); otherwise :func:`predicted_second_moment_blocks` per design of
    :func:`canonical_designs` on every walker's loads, combined per walker by :func:`pooled_log_second_moment` at the
    pack's shares (``1 / sum_d (s_d / H_{d,w})``) and averaged over the walkers.
    :func:`read_plan` applies :data:`V_SAFETY` and the rounding's factor. ``col`` holds the rows of every walker: the one
    chunk case of :class:`VFactor`, which is how a read forms it chunk by chunk."""
    v = VFactor(header, kappa_table, 1, col.n_walkers)
    v.add(0, col, [len(col.walker)])
    return float(v.values()[0])


def read_column(observable, cls, F, col, header, kappa_table, *, v_budget, tol, strata=None, floor_max=None):
    """The :class:`WeightsReadPlan` of one observable, or of several on the same weights, read from a decoded (or
    float) column through its header: :func:`log_weight_column`, :func:`predicted_v_column` and :func:`read_plan`
    (``quant_exponent`` from the column's rounding; None for a float column, whose steps are 0). ``F`` (n_walkers,) the
    per-walker values on the stored paths: one plan; or ``(n_obs, n_walkers)``: a tuple of ``n_obs`` plans, row by row,
    the column's weights formed and their tail fitted ONCE (:class:`WeightsTail`), each plan the one-row read's bit for
    bit. ``observable``: a label, or one per row. A column carries no certificate: its floor is held to ``floor_max``
    where the caller states one, else to none."""
    lw, bound, qe = log_weight_column(col, header, kappa_table)
    v = predicted_v_column(col, header, kappa_table)
    rounded = bool(np.any(np.asarray(col.steps) > 0))
    F = np.asarray(F)
    kw = dict(v_budget=v_budget, tol=tol, n_modes=col.U.shape[-1], quant_exponent=qe if rounded else None,
              strata=strata, floor_max=floor_max)
    if F.ndim < 2:
        return read_plan(observable, cls, F, lw, bound, v, **kw)
    labels = [observable] * F.shape[0] if isinstance(observable, str) else list(observable)
    if len(labels) != F.shape[0]:
        raise ValueError(f"observable: one label, or one per row of F ({F.shape[0]}); got {len(labels)}")
    tail = WeightsTail(lw)                                # one fit for every row: the rows share the weights
    return tuple(read_plan(o, cls, f, lw, bound, v, tail=tail, **kw) for o, f in zip(labels, F))
