"""The g-ratio MENU read: a position-free request over the sources' g-ratios, judged against the pack's promised limits
and read off the released grouped g-channel layout (``salted-hash/2``, 21 columns) of the pack's weighted field.

**The request** (:class:`GRequest`) is, per outer-radius QUARTILE ``q`` of the pack's sources (the layout record's
edges ``e = np.quantile(b, [0.25, 0.5, 0.75])``, ``q_i = #(b_i > e_k)``: a source on an edge goes to the lower group), a
histogram of g: bins ``(g_qk, w_qk)``, ``g`` in [0.4, 1], weights summing to 1, and an optional drift of the mean with
radius inside the quartile: source ``i`` of quartile ``q`` sees the bins at ``g_qk + drift_q (x_i - xbar_q)``,
``xbar_q`` the mean ``x`` of the quartile's sources (``x = 2 (b - b_min) / (b_max - b_min) - 1`` over the outer
radii). It names no position. A per-cylinder table (one g per source) is read only by CONVERTING it to each quartile's
equal-weight histogram of its values (:meth:`GRequest.from_table`; the result's ``conversion`` reports it). There is
no other form.

**The read** of all walked water, per field source ``i`` from its nodes (``u = 1 - g^2``): ``coef`` the least
squares of ``E[u_i]`` on the Legendre polynomials ``P0..P5(x_i)`` over the WHOLE radius range, ``k2_q`` the mean over
quartile ``q``'s sources of ``Var[u_i]``; per walker, under the gate, every phase per unit walked ``u``

    lead_w  = coef_0 M0 + coef_1 P1 + sum_{m=2..5} coef_m P_m      (M0 the host's total field phase)
    p2_wq   = sum_{j=1..4} Q_qj^2                                    (Q_qj quartile q's 4 sketch columns)
    log S_w = i lead_w - sum_q (k2_q / 2) p2_wq - sum_q (k2_q / 2)^2 p2_wq^2 / 4

(the last term the grouped sketch's Jensen correction, 4 buckets per group), and per voxel the two-level estimate of
:func:`~dmipy_replay.replay.g_read.two_level` (``P0 + P1`` on every walker, the subset correction) with its standard
error. A multi-echo acquisition is read echo by echo: echo ``k`` is the acquisition up to its ``k``-th readout.
The Legendre moments and quartile masks are over the field sources. The voxel estimator uses all the stored walkers
of each voxel, with uniform spin weights.

**The limits** (``g_promise``, rule ``g-promise/2``): levels ordered by ``max_dephasing``, each with the largest
request statistics it serves (``null``: no limit at that level; the last level's ``max_dephasing`` ``null``:
unbounded). The dephasing, in T x ppm x ms (:func:`dephasing_t_ppm_ms`), is ``B0 [T] x chi_eff [ppm] x sin^2(theta) x
TE_eff [ms]``: ``chi_eff = |chi_I + chi_A / 6|`` the REQUEST's susceptibility (the read's tissue, in the hollow-cylinder
basis's convention; :func:`chi_eff_ppm`), never the pack's envelope maximum or walked chi; ``theta`` the fibre-to-B0
angle of the read's stated orientation, ``sin^2(theta) = 1`` when none is stated (conservative); ``TE_eff`` the
sequence's (:func:`te_eff`: a gradient echo its longest echo, a single spin echo TE/2, a CPMG train its echo spacing).
A susceptibility above the envelope (``|chi_I| + |chi_A|`` beyond ``chi_max``) is refused by the replay before the menu
is consulted. The request is judged at the first level whose ``max_dephasing`` covers its dephasing. The
statistics (:func:`request_statistics`; per source ``i`` its nodes ``k``):

* ``max_shift`` [g]: ``max_i |sqrt(1 - mu_i) - sqrt(1 - proj_i)|``, ``mu_i = E_k u_ik``, ``proj`` the P0..P5 fit of mu;
* ``max_spread`` [g]: ``sqrt(mean_i Var_k g_ik)``;
* ``max_unevenness`` [u]: ``sqrt(mean_i (s_i - m_q(i))^2)``, ``s_i = Std_k u_ik``, ``m_q`` the mean of s over
  quartile q;
* ``max_skew_u`` [u^3]: ``max_i |E_k (u_ik - mu_i)^3|``.

Inside every limit the request is SERVED. Outside it is REFUSED by name (``g_request_outside_menu``) and the result
carries the NEAREST VALID request (:func:`nearest_valid`) and a report of what moved, by how much in g and which limit
was crossed; ``accept_nearest=True`` serves that nearest request and records so (``served == "nearest"``). A request is
never substituted silently.

**Host dither.** In :func:`menu_log_terms`, ``M0`` enters once, linearly as ``coef[0] * M0`` in the phase.
The quartile terms, the variance and its Jensen correction, depend on the sketch columns alone. Both the first
level and the full subset factor therefore carry the same host attenuation for a given walker, target and echo.
:func:`~dmipy_replay.replay.replay._dither_attenuation` uses that echo's host field weights scaled by
``coef[0] / u0`` (``u0`` is the walked ``u``) and folds linked channels onto their source. The independent
host and g-column factors (:func:`lead_attenuation`) multiply. Each phase factor is divided once by its product
before the two-level mean, including the first-level factor subtracted on the subset. A product below the floor
is refused as ``dither_attenuation_too_strong``. Played gradients are refused as ``g_read_gradient``, so the
menu reads no position bands.

The sealed-lumen and myelin water under a g request are decoded from the pack's pool members, never from walkers that
start there (:mod:`~dmipy_replay.replay.g_pools`: per (fibre, bin) from the pore and surface ladders, at the expected
pool shares, in the own and the neighbours' field with the neighbours' second moment). With ``pools=`` the read composes
these signals with the outside-water signal by their water shares for one voxel covering the whole walked cell.
A sub-cell total is refused (``g_pool_total_needs_whole_cell``). Composition also refuses cells with unwalked
plain axons (``g_pool_composition_incomplete``). A host-dithered pore ladder pack is read corrected
(:func:`~dmipy_replay.replay.reuse.read_lumens`).

The published limits were measured with impermeable walls and starts outside. The menu refuses exchanging water
(``g_limits_unmeasured``), including partial starts of the outside and plain-axon water
(``g_partial_exchange_start``), and starts inside impermeable walls (``g_pool_not_decoded``). Packs with a
permeability reference require a joint read (``g_read_needs_permeability``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import dither as _dither
from . import host_dither
from .dither import check_floor, correct
from .features import PACK_ROUTE, refuse_unsupported_features
from .g_read import (GRefusal, _columns_phase, _read_inputs, _refuse, _source_radii, _voxel_reads, _walked_u,
                     _weights_digest)
from .weighted_field import (SALTED_RULE_GROUPED, descriptor, group_columns, salted_bucket_sign, sketch_edges)

__all__ = ["LAYOUT_SPEC_SHA256_GROUPED", "PROMISE_RULE", "TE_EFF", "UNITS", "LIMITS", "GRequest", "GNodes",
           "GMenuVoxels", "quartile_edges", "quartile_groups", "realise", "request_statistics", "nearest_valid",
           "te_eff", "chi_eff_ppm", "dephasing_t_ppm_ms", "select_level", "menu_log_terms", "replay_g_menu_voxels"]

#: The canonical spec digest of the released grouped g-channel layout (P1 dense, 4 x 4 salted-hash/2 buckets, P2..P5).
LAYOUT_SPEC_SHA256_GROUPED = "23097c161360d5e4958499b921675141a52b22767518a49e343d91908419e5fe"
N_GROUPS = 4
LAYOUT_G_GROUP = 4
LAYOUT_MOMENT_ORDER = 5
QUARTILES = (0.25, 0.5, 0.75)
PROMISE_RULE = "g-promise/2"
PROMISE_SCOPE = "position-free"
#: The effective echo time of each sequence kind, as the promise states it.
TE_EFF = {"gre": "TE", "spin_echo": "TE/2", "cpmg": "ESP"}
#: The units of the promise's limits, part of the format.
UNITS = {"max_dephasing": "T x ppm x ms", "max_shift": "g", "max_spread": "g", "max_unevenness": "u",
         "max_skew_u": "u^3"}
LIMITS = ("max_shift", "max_spread", "max_unevenness", "max_skew_u")
PROVENANCE = ("fit_seed", "test_seed", "freeze_sha256", "miss_rule", "worst_cell", "scope")
G_MIN, G_MAX = 0.4, 1.0
_W_ATOL = 1e-12                  # a histogram's weights sum to 1 within this
_SAFE = 1e-12                    # a nearest-valid factor sits this far (relative) inside its bound, against rounding
_CYCLES = 8                      # nearest-valid passes over the limits before it gives up


def _malformed(message):
    _refuse("g_request_malformed", message)


# ---- the request ---------------------------------------------------------------------------------------------------

def _x(b):
    b = np.asarray(b, np.float64)
    return 2 * (b - b.min()) / (b.max() - b.min()) - 1


def quartile_edges(outer_radii):
    """The three outer-radius quartile edges ``np.quantile(b, [0.25, 0.5, 0.75])`` (numpy's default, linear)."""
    return np.quantile(np.asarray(outer_radii, np.float64), QUARTILES)


def quartile_groups(outer_radii, edges):
    """Each source's quartile ``q_i = #(b_i > e_k)`` in [0, 4): a source on an edge goes to the lower group."""
    b = np.asarray(outer_radii, np.float64)
    return np.sum(b[:, None] > np.asarray(edges, np.float64)[None, :], axis=1)


@dataclass(frozen=True, eq=False)
class GRequest:
    """A g request: per outer-radius quartile a histogram of g, ``bins[q] = (g, w)`` (``g`` in [0.4, 1], ``w >= 0``
    summing to 1), and ``drift[q]``, the slope of the mean g in ``x`` about the quartile's mean ``x`` (0: none). It
    names no position. ``conversion`` records how a per-cylinder table became this request (:meth:`from_table`)."""
    bins: tuple
    drift: tuple = (0.0,) * N_GROUPS
    conversion: dict | None = None

    def __post_init__(self):
        if not isinstance(self.bins, (list, tuple)) or len(self.bins) != N_GROUPS:
            _malformed(f"a request is {N_GROUPS} quartile histograms (g, w); got {type(self.bins).__name__}")
        bins = []
        for q, pair in enumerate(self.bins):
            try:
                g, w = pair
                g = np.array(g, np.float64).reshape(-1)
                w = np.array(w, np.float64).reshape(-1)
            except (TypeError, ValueError):
                _malformed(f"quartile {q}: a histogram is a pair (g, w) of equal-length number sequences")
            if (g.size < 1 or w.shape != g.shape or not np.isfinite(g).all() or not np.isfinite(w).all()
                    or np.any(w < 0) or abs(float(w.sum()) - 1.0) > _W_ATOL):
                _malformed(f"quartile {q}: bins need finite g and weights w >= 0 summing to 1")
            if np.any((g < G_MIN) | (g > G_MAX)):
                _malformed(f"quartile {q}: g lies in [{G_MIN}, {G_MAX}]")
            g.setflags(write=False)
            w.setflags(write=False)
            bins.append((g, w))
        try:
            drift = tuple(float(d) for d in self.drift)
        except (TypeError, ValueError):
            drift = ()
        if len(drift) != N_GROUPS or not all(math.isfinite(d) for d in drift):
            _malformed(f"drift is one finite slope per quartile ({N_GROUPS})")
        object.__setattr__(self, "bins", tuple(bins))
        object.__setattr__(self, "drift", drift)

    @classmethod
    def from_table(cls, g, outer_radii):
        """The request a per-cylinder table converts to: ``g`` one value per source (source order), each quartile of
        ``outer_radii`` read as the equal-weight histogram of its sources' values. Which cylinder had which value is
        dropped (the request is position-free); ``conversion`` reports it."""
        g = np.asarray(g, np.float64)
        b = np.asarray(outer_radii, np.float64)
        if g.ndim != 1 or g.shape != b.shape:
            _malformed(f"a per-cylinder table is one g per source ({b.shape[0]}); got {g.shape}")
        q = quartile_groups(b, quartile_edges(b))
        counts = [int(np.sum(q == k)) for k in range(N_GROUPS)]
        if min(counts) == 0:
            _malformed(f"the outer radii leave a quartile without a source ({counts}); a table has no histogram there")
        bins = [(g[q == k], np.full(counts[k], 1.0 / counts[k])) for k in range(N_GROUPS)]
        return cls(tuple(bins), conversion={"from": "per-cylinder table", "n_cylinders": int(g.size),
                                     "per_quartile": counts,
                                     "rule": "each quartile's cylinders read as the equal-weight histogram of their "
                                             "g values; which cylinder held which value is dropped"})


@dataclass(frozen=True, eq=False)
class GNodes:
    """A request as each source sees it: ``g`` ``(sources, K)`` nodes and their weights ``w`` (each row sums to 1)."""
    g: np.ndarray
    w: np.ndarray


def realise(request, outer_radii):
    """:class:`GNodes` of ``request`` over the sources of ``outer_radii``: source ``i`` of quartile ``q`` takes the bins
    ``g_qk + drift_q (x_i - xbar_q)`` with weights ``w_qk``. A drifted node outside [0.4, 1] is refused
    (``g_request_malformed``)."""
    b = np.asarray(outer_radii, np.float64)
    x = _x(b)
    q = quartile_groups(b, quartile_edges(b))
    K = max(len(g) for g, _ in request.bins)
    G = np.zeros((len(b), K))
    W = np.zeros((len(b), K))
    for k, ((g, w), d) in enumerate(zip(request.bins, request.drift)):
        idx = np.flatnonzero(q == k)
        if not idx.size:
            continue
        nodes = g[None, :] + d * (x[idx] - x[idx].mean())[:, None]
        G[idx, :len(g)] = nodes
        G[idx, len(g):] = nodes[:, :1]
        W[idx, :len(g)] = w
    held = W > 0
    if np.any(held & ((G < G_MIN) | (G > G_MAX))):
        _malformed(f"the drift carries a node outside [{G_MIN}, {G_MAX}] (from {G[held].min():.6g} to "
                   f"{G[held].max():.6g})")
    return GNodes(G, W)


def _moments_u(U, W):
    mu = np.sum(W * U, axis=1)
    c = U - mu[:, None]
    return mu, np.sum(W * c ** 2, axis=1), np.sum(W * c ** 3, axis=1)


def _projection(x, mu):
    basis = np.polynomial.legendre.legvander(x, LAYOUT_MOMENT_ORDER)
    coef = np.linalg.lstsq(basis, mu, rcond=None)[0]
    return coef, basis @ coef


def _group_mean(values, q):
    """Per source the mean of ``values`` over its quartile's sources."""
    sums = np.bincount(q, values, N_GROUPS)
    counts = np.maximum(np.bincount(q, minlength=N_GROUPS), 1)
    return (sums / counts)[q]


def _g_of(u):
    return np.sqrt(np.maximum(1.0 - u, 0.0))


def _stats(U, W, x, q):
    mu, var, k3 = _moments_u(U, W)
    _, proj = _projection(x, mu)
    G = _g_of(U)
    gm = np.sum(W * G, axis=1)
    s = np.sqrt(var)
    return {"max_shift": float(np.max(np.abs(_g_of(mu) - _g_of(proj)))),
            "max_spread": float(np.sqrt(np.mean(np.sum(W * (G - gm[:, None]) ** 2, axis=1)))),
            "max_unevenness": float(np.sqrt(np.mean((s - _group_mean(s, q)) ** 2))),
            "max_skew_u": float(np.max(np.abs(k3)))}


def request_statistics(nodes, outer_radii):
    """The menu's statistics of a request's :class:`GNodes` over ``outer_radii`` (the module docstring):
    ``{max_shift, max_spread, max_unevenness, max_skew_u}``."""
    b = np.asarray(outer_radii, np.float64)
    return _stats(1.0 - nodes.g ** 2, nodes.w, _x(b), quartile_groups(b, quartile_edges(b)))


def _crossed(stats, level):
    return [k for k in LIMITS if level[k] is not None and stats[k] > level[k]]


def _move_g(U0, U1, W):
    """The largest move in g of any held node."""
    held = W > 0
    return float(np.max(np.abs(_g_of(U1) - _g_of(U0))[held])) if held.any() else 0.0


def nearest_valid(nodes, outer_radii, level):
    """``(GNodes or None, report)``: the nearest request inside every limit of ``level`` (a promise level's dict) to
    ``nodes``, and what moved. Each move runs only while its limit is crossed, in this order, all in ``u = 1 - g^2``:

    * ``max_shift``: each source's mean u is replaced by its projection onto P0..P5 over the whole radius range (the
      nodes move together; the read's lead is unchanged, it reads the projection);
    * ``max_unevenness``: each source's u-spread is pulled toward its quartile's mean spread by the smallest common
      factor meeting the bound (the nodes scale about the source's mean; the means kept);
    * ``max_spread``: every source's u-deviations scale by the largest common factor whose g spread meets the bound (the
      means kept);
    * ``max_skew_u``: each offending source becomes the blend ``(1 - t) p + t p'`` of its nodes ``p`` and their mirror
      image ``p'`` about its mean, ``t`` the smallest meeting the bound (mean and u-variance kept: the third central
      moment scales by ``1 - 2 t``).

    The passes repeat while a later move pushes an earlier statistic back over its bound (a mirror blend moves the g
    spread a little). Every factor sits ``1e-12`` relative inside its bound against rounding. A move that would carry
    a held node outside [0.4, 1] leaves no nearest request (``None``; the report says why). Moves are reported in g:
    the largest node move of each."""
    b = np.asarray(outer_radii, np.float64)
    x = _x(b)
    q = quartile_groups(b, quartile_edges(b))
    U0 = 1.0 - np.asarray(nodes.g, np.float64) ** 2
    U, W = U0.copy(), np.asarray(nodes.w, np.float64).copy()
    before = _stats(U, W, x, q)
    report = {"level": level["name"], "stats": before, "crossed": _crossed(before, level), "moves": []}

    def record(limit, value, factor, U_old, U_new, W_new, what):
        report["moves"].append({"limit": limit, "value": value, "bound": level[limit], "what": what,
                                "factor": factor, "max_move_g": _move_g(U_old, U_new, W_new)})

    for _ in range(_CYCLES):
        st = _stats(U, W, x, q)
        crossed = _crossed(st, level)
        if not crossed:
            break
        if "max_shift" in crossed:
            mu = _moments_u(U, W)[0]
            new = U + (_projection(x, mu)[1] - mu)[:, None]
            record("max_shift", st["max_shift"], None, U, new, W, "each source's mean u projected onto P0..P5")
            U = new
        st = _stats(U, W, x, q)
        if level["max_unevenness"] is not None and st["max_unevenness"] > level["max_unevenness"]:
            mu, var, _ = _moments_u(U, W)
            s = np.sqrt(var)
            m = _group_mean(s, q)
            f = level["max_unevenness"] / st["max_unevenness"] * (1 - _SAFE)
            target = m + f * (s - m)
            if np.any((s == 0) & (target > 0)):
                report["no_nearest"] = "a source of no u-spread cannot be pulled to its quartile's mean spread"
                return None, report
            c = np.where(s > 0, target / np.where(s > 0, s, 1.0), 1.0)
            new = mu[:, None] + c[:, None] * (U - mu[:, None])
            record("max_unevenness", st["max_unevenness"], f, U, new, W,
                   "each source's u-spread pulled toward its quartile's mean spread")
            U = new
        st = _stats(U, W, x, q)
        if level["max_spread"] is not None and st["max_spread"] > level["max_spread"]:
            mu = _moments_u(U, W)[0]
            dev = U - mu[:, None]
            lo, hi = 0.0, 1.0
            for _ in range(80):                                  # the largest factor whose g spread meets the bound
                mid = 0.5 * (lo + hi)
                if _stats(mu[:, None] + mid * dev, W, x, q)["max_spread"] <= level["max_spread"] * (1 - _SAFE):
                    lo = mid
                else:
                    hi = mid
            new = mu[:, None] + lo * dev
            record("max_spread", st["max_spread"], lo, U, new, W, "every source's u-deviations scaled, means kept")
            U = new
        st = _stats(U, W, x, q)
        if level["max_skew_u"] is not None and st["max_skew_u"] > level["max_skew_u"]:
            mu, _, k3 = _moments_u(U, W)
            bound = level["max_skew_u"] * (1 - _SAFE)
            t = np.where(np.abs(k3) > level["max_skew_u"], 0.5 * (1 - bound / np.where(k3 != 0, np.abs(k3), 1.0)), 0.0)
            mirror = 2 * mu[:, None] - U
            U_new = np.concatenate([U, mirror], axis=1)
            W_new = np.concatenate([(1 - t)[:, None] * W, t[:, None] * W], axis=1)
            moved = t > 0
            report["moves"].append({"limit": "max_skew_u", "value": st["max_skew_u"], "bound": level["max_skew_u"],
                                    "what": "each offending source blended toward its nodes' mirror image about "
                                            "its mean", "factor": float(t.max()), "sources": int(moved.sum()),
                                    "max_move_g": _move_g(U, mirror, np.where(moved[:, None], W, 0.0))})
            U, W = U_new, W_new
    else:
        report["no_nearest"] = f"the limits are not met after {_CYCLES} passes"
        return None, report
    held = W > 0
    if np.any(held & ((U < 0.0) | (U > 1.0 - G_MIN ** 2))):
        report["no_nearest"] = f"a move carries a node outside g in [{G_MIN}, {G_MAX}]"
        return None, report
    report["nearest_stats"] = _stats(U, W, x, q)
    report["max_move_g"] = max([m["max_move_g"] for m in report["moves"]], default=0.0)
    keep = W.sum(axis=0) > 0                                     # drop the mirror columns no source took
    return GNodes(_g_of(U[:, keep]), W[:, keep]), report


# ---- the sequence and the level ------------------------------------------------------------------------------------

def te_eff(waveform):
    """``(kind, TE_eff in s)`` of a sequence, the promise's ``te_eff`` table: a gradient echo (no refocusing pulse)
    ``"gre"`` at its longest echo (its last readout); a single spin echo ``"spin_echo"`` at TE/2; a train of two or more
    evenly spaced refocused echoes ``"cpmg"`` at its echo spacing, whatever its TE. Any other (a stimulated echo, a
    pathway-gated waveform, an uneven train) is refused (``g_sequence_kind``)."""
    w = waveform.waveform if hasattr(waveform, "waveform") else waveform
    if w.gate is not None:
        _refuse("g_sequence_kind", "a pathway-gated waveform has no effective echo time in the promise's table")
    if w.stimulated_echo:
        _refuse("g_sequence_kind", "a stimulated echo has no effective echo time in the promise's table")
    echoes = tuple(float(t) for t in w.echoes)
    if not echoes:
        return "gre", float(w.readout[-1] * w.dt)
    if len(echoes) == 1:
        return "spin_echo", echoes[0] / 2.0
    spacing = np.diff((0.0,) + echoes)
    if not np.allclose(spacing, spacing[0], rtol=1e-9, atol=0.0):
        _refuse("g_sequence_kind", f"the echoes at {[round(t * 1e3, 6) for t in echoes]} ms are not an evenly spaced "
                "train")
    return "cpmg", float(spacing[0])


def chi_eff_ppm(chi_iso, chi_aniso=0.0):
    """The request's effective susceptibility in ppm: ``|chi_I + chi_A / 6| x 1e6`` (SI volume susceptibilities, the
    hollow-cylinder basis's convention). A missing value is refused by name, never read as zero: a zero would lower the
    dephasing and so the level."""
    if chi_iso is None or chi_aniso is None:
        _refuse("g_read_no_chi", f"the request states no susceptibility (chi_iso={chi_iso!r}, chi_aniso={chi_aniso!r}), so "
                "no dephasing level is chosen")
    return abs(float(chi_iso) + float(chi_aniso) / 6.0) * 1e6


def dephasing_t_ppm_ms(B0, chi_eff, sin2_theta, te_eff_s):
    """The dephasing a promise level is chosen by, in T x ppm x ms: ``|B0| [T] x chi_eff [ppm] x sin^2(theta) x TE_eff``
    with ``TE_eff`` given in s (:func:`te_eff`) and counted in ms."""
    return abs(float(B0)) * float(chi_eff) * float(sin2_theta) * float(te_eff_s) * 1e3


def _sin2_theta(meta, P, orientation):
    """``sin^2`` of the fibre-to-B0 angle of the read: 1 when no orientation is stated (conservative), else from the
    B0 direction in the substrate frame and the substrate's fibre axis (``substrate.frame.axis``, z when unstated)."""
    if orientation is None:
        return 1.0
    axis = np.asarray(((meta.get("substrate") or {}).get("frame") or {}).get("axis") or (0.0, 0.0, 1.0), np.float64)
    b0 = np.asarray(P["b0_dir"], np.float64)
    c = float(np.dot(axis, b0) / (np.linalg.norm(axis) * np.linalg.norm(b0)))
    return max(0.0, 1.0 - c * c)


def select_level(levels, dephasing):
    """The first level (in the promise's order, increasing ``max_dephasing``) whose ``max_dephasing`` covers
    ``dephasing`` (T x ppm x ms; ``None``: unbounded); refused by name when none does (``g_dephasing_outside_menu``)."""
    for level in levels:
        if level["max_dephasing"] is None or dephasing <= level["max_dephasing"]:
            return level
    _refuse("g_dephasing_outside_menu", f"the dephasing {dephasing:.6g} ({UNITS['max_dephasing']}) is above every "
            f"level's max_dephasing (the largest {levels[-1]['max_dephasing']})")


def _number(v, *, positive=False):
    return (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            and (v > 0 if positive else v >= 0))


def _promise(meta):
    promise = meta.get("g_promise")
    if not isinstance(promise, dict):
        _refuse("g_promise_absent", "the pack's certificate states no g_promise")

    def bad(why):
        _refuse("g_promise_rule", why)

    if promise.get("rule") != PROMISE_RULE:
        bad(f"the promise's rule is {promise.get('rule')!r}, this read reads {PROMISE_RULE!r}")
    if promise.get("scope") != PROMISE_SCOPE:
        bad(f"the promise's scope is {promise.get('scope')!r}, a menu read serves {PROMISE_SCOPE!r} requests")
    if promise.get("te_eff") != TE_EFF:
        bad(f"te_eff is {promise.get('te_eff')!r}, the format's {TE_EFF!r}")
    if promise.get("units") != UNITS:
        bad(f"units are {promise.get('units')!r}, the format's {UNITS!r}")
    levels = promise.get("levels")
    if not isinstance(levels, list) or not levels:
        bad("levels is a non-empty list")
    names, last = set(), 0.0
    for i, level in enumerate(levels):
        if not isinstance(level, dict) or set(level) != {"name", "max_dephasing", *LIMITS}:
            bad(f"level {i} is not {{name, max_dephasing, {', '.join(LIMITS)}}}")
        name, dephasing = level["name"], level["max_dephasing"]
        if not isinstance(name, str) or not name or name in names:
            bad(f"level {i}: its name {name!r} is not a distinct non-empty string")
        names.add(name)
        if dephasing is None:
            if i != len(levels) - 1:
                bad(f"level {name!r}: only the last level's max_dephasing may be null (unbounded)")
        elif not _number(dephasing, positive=True) or dephasing <= last:
            bad(f"level {name!r}: max_dephasing {dephasing!r} is not a number above the previous level's")
        else:
            last = dephasing
        for k in LIMITS:
            if level[k] is not None and not _number(level[k]):
                bad(f"level {name!r}: {k} {level[k]!r} is neither null nor a finite number >= 0")
    provenance = promise.get("provenance")
    if not isinstance(provenance, dict) or any(k not in provenance for k in PROVENANCE):
        bad(f"provenance states {', '.join(PROVENANCE)}")
    refused = promise.get("refused")
    if (not isinstance(refused, dict)
            or not all(isinstance(v, list) and all(n in names for n in v) for v in refused.values())):
        bad("refused is {voxel: [level name, ...]} over the promise's levels")
    return promise


# ---- the pack ------------------------------------------------------------------------------------------------------

def _layout(meta):
    """The released grouped layout's binding in a pack: ``(outer radii, x, u_walk, thresholds, quartile)``, every rule
    verified."""
    channel = descriptor(meta)
    if channel is None:
        _refuse("g_layout_absent", "the pack carries no weighted field channel")
    columns = group_columns(meta)                       # the group layout and the sketch record, edges included
    weights = channel["weights"]
    sketch = weights.get("sketch") or {}
    if sketch.get("spec_sha256") != LAYOUT_SPEC_SHA256_GROUPED:
        _refuse("g_layout_not_released", f"the layout's spec sha256 is {sketch.get('spec_sha256')}, the released "
                f"grouped g-channel layout's {LAYOUT_SPEC_SHA256_GROUPED}")
    n_sketch = N_GROUPS * LAYOUT_G_GROUP
    width = 1 + n_sketch + LAYOUT_MOMENT_ORDER - 1
    expect = {0: (0, True), **{c: (1, False) for c in range(1, width)}}
    if (columns != expect or weights.get("sketch_columns") != list(range(1, 1 + n_sketch))
            or channel["groups"][1]["columns"] != list(range(1, width))):
        _refuse("g_layout_not_released", "the columns are not the released grouped layout's: P1 dense in group 0, the "
                "4 x 4 salted-hash/2 buckets then P2..P5 in the g-subset/1 group 1")
    b, a, x = _source_radii(meta, weights, width)
    edges = sketch_edges(weights)
    if not np.array_equal(edges, quartile_edges(b)):
        _refuse("g_layout_edges", f"the record's edges {edges.tolist()} are not np.quantile(b, {list(QUARTILES)}) of "
                "the field source record's outer radii")
    q = quartile_groups(b, edges)
    P = np.polynomial.legendre.legvander(x, LAYOUT_MOMENT_ORDER)
    full = np.zeros((len(b), width))
    full[:, 0] = P[:, 1]
    for k in range(N_GROUPS):
        full[:, 1 + k * LAYOUT_G_GROUP:1 + (k + 1) * LAYOUT_G_GROUP] = (q == k)[:, None]
    full[:, 1 + n_sketch:] = P[:, 2:]
    _weights_digest(full, weights, "the moments and quartile masks of the source record's outer radii")
    u0 = _walked_u(b, a)
    return b, x, u0, channel["groups"][1]["selector"]["g-subset/1"], q


def _permeable(wall):
    """Whether any instance permits crossing, with a named refusal for a one-way opening."""
    directions = ("out_to_in", "in_to_out")
    rates = wall.get("permeability")
    where = f"wall between pools {wall['inside_pool']} and {wall['outside_pool']}"
    if not isinstance(rates, dict) or not all(_number(rates.get(k)) for k in directions):
        _refuse("g_pool_not_decoded", f"{where} requires permeability.in_to_out and permeability.out_to_in")
    table = wall.get("permeability_table")
    if table is None:
        inward, outward = (np.asarray(rates[k]) for k in directions)
    else:
        if not isinstance(table, dict) or any(k not in table for k in directions):
            _refuse("g_pool_not_decoded", f"{where} requires permeability_table.in_to_out and "
                    "permeability_table.out_to_in")
        inward, outward = (np.asarray(table[k]) for k in directions)
    if np.any((inward > 0) != (outward > 0)):
        _refuse("g_wall_one_way", f"{where} permits crossing in only one direction")
    return bool(np.any(inward > 0))


def _check_pools(meta, *, compose):
    """Check the menu's measurement scope against the walls and return the outside start pools."""
    sub = meta.get("substrate") or {}
    seeded = set((sub.get("seeding") or {}).get("pools") or ())
    walls = sub.get("walls") or ()
    for wall in walls:
        for key in ("inside_pool", "outside_pool"):
            if key not in wall:
                _refuse("g_wall_pool_missing", f"wall {wall.get('name')!r} is missing {key}")
    inside = {w["inside_pool"] for w in walls}
    enclosing = {w["outside_pool"] for w in walls}
    defined = {p["id"] for p in sub.get("pools") or ()}
    outside = (defined & enclosing) - inside
    if not seeded or not seeded <= outside | inside:
        _refuse("g_pool_not_decoded", f"the walls must identify the pack's start pools; got {sorted(seeded)}")

    plain = set()
    exchange = False
    partial = set()
    for wall in walls:
        inner, outer = wall["inside_pool"], wall["outside_pool"]
        is_plain = outer in outside and inner not in enclosing
        if is_plain:
            plain.add(inner)
        pair = {inner, outer}
        if _permeable(wall) and seeded & pair:
            exchange = True
            if is_plain and pair - seeded:
                partial.update(pair)
    if partial:
        _refuse("g_partial_exchange_start", f"start pools {sorted(seeded)} cover only part of the exchanging water "
                f"in pools {sorted(partial)}. The g menu limits were measured with impermeable walls and starts outside")
    if exchange:
        _refuse("g_limits_unmeasured", "the g menu limits were measured with impermeable walls and starts outside")
    if seeded & plain:
        _refuse("g_pool_not_decoded", f"plain-axon start pools {sorted(seeded & plain)} are outside the measured "
                "scope of the g menu limits, which used starts outside and impermeable walls")
    if seeded & inside:
        _refuse("g_pool_not_decoded", f"start pools {sorted(seeded & inside)} are enclosed by a sheath or are myelin")
    if compose and plain:
        _refuse("g_pool_composition_incomplete", f"unwalked plain-axon pools {sorted(plain)} contribute water that "
                "the voxel composition does not decode")
    return tuple(sorted(seeded))


def _check_whole_cell_total(pack, voxel, n_voxels, members):
    """Prove that the requested voxel covers the walk whose cell area weights the total."""
    from ..phantom.grid import Grid
    from ..phantom.partition import start_voxels, whole_cell_grid
    from ..spec.substrate import BOUNDARIES

    def refuse(detail):
        _refuse("g_pool_total_needs_whole_cell", f"the total requires one voxel covering the whole walked cell. {detail}")

    record = whole_cell_grid(pack.meta)
    if n_voxels != 1 or record is None:
        refuse("The read and the pack's fidelity grid must each specify one voxel.")
    if record.get("attach") != "substrate" or record.get("origin_m") is None or record.get("to_scanner") is not None:
        refuse("The grid must state its position in the substrate frame.")
    try:
        grid = Grid.from_meta(record)
        domain = pack.meta["substrate"]["domain"]
        lo, hi = (np.asarray(domain[key], np.float64) for key in ("box_min", "box_max"))
        boundary = domain["boundary"]
    except (KeyError, TypeError, ValueError, OverflowError):
        refuse("The walk's box and the voxel's bounds must be stated.")
    if (lo.shape != (3,) or hi.shape != (3,) or not np.isfinite([lo, hi]).all() or not np.all(hi > lo)
            or not isinstance(boundary, (tuple, list)) or len(boundary) != lo.size
            or any(kind not in BOUNDARIES for kind in boundary)):
        refuse("The walk must state a finite three-dimensional box and boundaries.")
    center, size = np.asarray(grid.origin_m), np.asarray(grid.voxel_size_m)
    lower, upper = center - size / 2, center + size / 2
    if (not np.isfinite([lower, upper]).all() or np.any((lower > lo) & ~np.isclose(lower, lo, rtol=1e-12, atol=0))
            or np.any((upper < hi) & ~np.isclose(upper, hi, rtol=1e-12, atol=0))):
        refuse("The voxel's bounds do not cover the walk's box.")
    starts = start_voxels(pack.r0, domain, grid)
    if np.any(starts != 0) or not np.array_equal(starts, voxel):
        refuse("Every walker must be assigned to that voxel from its stored start.")
    if not math.isclose(members.cell_area, math.prod((hi - lo)[:2]), rel_tol=1e-12):
        refuse("The pool members' area must match the walk's cross-sectional area.")


def _echo_sequences(waveform):
    """The acquisition read at each of its readouts: itself when it reads its last sample alone, else per readout the
    acquisition up to it (its gradient to that sample, the pulses before it)."""
    from ..acquisition.rf import RFSchedule
    from ..acquisition.scanner_sequence import ScannerSequence
    readout = tuple(int(i) for i in waveform.readout)
    if readout == (waveform.n_t - 1,):
        return [waveform]
    if waveform.split_echo or waveform.gate is not None:
        _refuse("g_read_measurements", "a split-echo or pathway-gated acquisition is not read echo by echo")
    out = []
    for r in readout:
        t_r = r * waveform.dt
        rf = RFSchedule([e for e in waveform.rf if e.t_s < t_r - 1e-12])
        out.append(ScannerSequence(G=waveform.G[:, :r + 1], dt=waveform.dt, rf=rf))
    return out


def menu_log_terms(M0, P, Q, coef, k2q):
    """``log S_w`` per walker: ``i lead - sum_q (k2_q/2) p2_q - sum_q (k2_q/2)^2 p2_q^2 / 4`` with ``lead = coef_0 M0 +
    sum_m coef_m P_m`` over ``P`` ``(n, 5)`` = P1..P5 and ``p2_q = sum_j Q_qj^2`` over ``Q`` ``(n, 4, 4)`` (quartile,
    bucket)."""
    lead = coef[0] * np.asarray(M0, np.float64) + np.asarray(P, np.float64) @ np.asarray(coef[1:], np.float64)
    p2 = np.sum(np.asarray(Q, np.float64) ** 2, axis=2)                         # (n, quartiles)
    a = np.asarray(k2q, np.float64)[None, :] / 2
    return 1j * lead - np.sum(a * p2, axis=1) - np.sum(a ** 2 * p2 ** 2, axis=1) / LAYOUT_G_GROUP


def lead_attenuation(pack, P, waveform, coef, u0):
    """``(A_base, A_lead)``: the subtractive dither's attenuation of the read's phase factors, the first level's
    ``exp(i coef_1 P1)`` and the whole lead ``exp(i (coef_1 P1 + sum_m coef_m P_m))``
    (:func:`~dmipy_replay.replay.dither.sinc_product`, the host read's quadratic form with its exact fallback,
    :func:`~dmipy_replay.replay.dither.attenuation`): the read weight of mode ``k`` of component ``c`` of a lead
    column is its coefficient times ``gamma g_k chi_c / u0`` (``g`` the gate's cosine projection on the window, ``chi_c``
    the contraction of the component's channels), its step the stored step; the windows' draws are independent (a
    product over them); a column the descriptor's ``linked`` declares a multiple of another is one term with its source.
    ``M0`` (the host field) is not a dithered g column and the sketch columns enter no phase."""
    from dmipy_analytic.constants import GAMMA
    from . import compression as _cx
    from .dither import links
    from .field import contract
    from .weighted_field import _steps, host_components
    channel = descriptor(pack.meta)
    C = int(channel["weights"]["shape"][1])
    lk = links(channel.get("linked"), C)
    aniso = P["chi_aniso"] if (P["chi_aniso"] and (P["ch"].get("susceptibility_grid") or {}).get("has_aniso")) else 0.0
    unit = host_components(np.eye(2)[:, :, None])[..., 0]                         # (2 components, 12 channels)
    chi_c = contract(unit, P["b0_dir"], B0=float(P["B0"]), chi_iso=float(P["chi_iso"]), chi_aniso=aniso)
    n_sk = N_GROUPS * LAYOUT_G_GROUP
    mult_base = np.zeros(C)
    mult_base[0] = coef[1]
    mult_lead = mult_base.copy()
    mult_lead[1 + n_sk:] = coef[2:]
    gate = waveform.effective_gate if waveform.gate is None else waveform.gate
    gate = np.asarray(gate, np.float64).reshape(-1)[:-1]
    out = np.ones(2)
    for j, (_, t0, T_s) in enumerate(P["windows"]):
        K = int(channel["windows"][j]["K"])
        steps = _steps(channel, C, K)
        g = _cx.cosine_projection(gate.reshape(1, -1, 1), float(waveform.dt), float(T_s), K, t0=t0)[0, :, 0]
        per = GAMMA * chi_c[:, None] * g[None, :] / u0                            # (2, K) per unit coefficient
        ex = tuple((jj * 2 * K + e, ii * 2 * K + e, c) for jj, ii, c in lk for e in range(2 * K))
        for n, mult in enumerate((mult_base, mult_lead)):
            w = mult[:, None, None] * per[None]
            out[n] *= _dither.sinc_product(steps.reshape(-1), w.reshape(-1), ex)
    return float(out[0]), float(out[1])


def _coefficients(nodes, x, q):
    U, W = 1.0 - nodes.g ** 2, nodes.w
    mu, var, _ = _moments_u(U, W)
    coef, _ = _projection(x, mu)
    k2q = np.array([var[q == k].mean() if np.any(q == k) else 0.0 for k in range(N_GROUPS)])
    return coef, k2q


@dataclass(frozen=True)
class GMenuVoxels:
    """The menu read of one request per voxel. ``value[v]`` and ``se[v]`` are complex and real arrays, one per echo
    (``echo_times``), of the served voxels; ``refused`` names every voxel not served, and reading one (``read[v]``)
    raises its refusal by name. ``level`` is the promise level the request was judged at, by
    ``dephasing_t_ppm_ms`` (T x ppm x ms) from ``chi_eff_ppm``, ``sin2_theta`` and ``te_eff`` (s); ``stats`` the
    request's statistics and ``crossed`` the limits it crosses there. ``served`` is ``"request"``, ``"nearest"`` (the
    nearest valid request was served, ``accept_nearest=True``) or ``None`` (refused); ``nearest`` and ``report`` are
    the nearest valid request and what moved, whenever a limit was crossed. ``conversion`` reports a per-cylinder
    table's conversion. ``value`` has the host and g columns' dither attenuation divided out. ``attenuation`` is
    ``(A_base, A_lead)`` per echo, scalars for g columns alone or arrays over walkers with host attenuation.
    ``uncorrected[v]`` is the ``(value, se)`` before the division. With
    the pool members, ``pools`` is the lumen and myelin-water decode (:class:`~dmipy_replay.replay.g_pools.GPoolRead`,
    one entry per echo) and ``total[v]`` the whole-cell voxel's three signals composed by their water: ``(A_w value[v] + lumen
    signal + myelin signal) / (A_w + lumen water + myelin water)``, ``A_w`` the area of the walked water.
    ``total_se[v]`` combines the water-weighted standard errors of the independent pools in quadrature.
    ``water`` names the outside water and ``start_pools`` gives its pool IDs."""
    level: str
    dephasing_t_ppm_ms: float
    chi_eff_ppm: float
    sin2_theta: float
    te_kind: str
    te_eff: float
    echo_times: tuple
    stats: dict
    crossed: tuple
    served: str | None
    nearest: GNodes | None
    report: dict | None
    conversion: dict | None
    coef: np.ndarray
    k2q: np.ndarray
    value: dict
    se: dict
    n_walkers: dict
    n_subset: dict
    water: str
    start_pools: tuple[int, ...]
    refused: tuple = field(default=())
    attenuation: tuple = ()
    uncorrected: dict = field(default_factory=dict)
    pools: object = None
    total: dict = field(default_factory=dict)
    total_se: dict = field(default_factory=dict)

    def __getitem__(self, voxel):
        voxel = int(voxel)
        if voxel in self.value:
            return self.value[voxel]
        for r in self.refused:
            if r.voxel == voxel:
                raise ValueError(f"{r.name}: voxel {voxel}: {r.message}")
        raise KeyError(f"voxel {voxel} was not read")


def replay_g_menu_voxels(pack, waveform, voxel, *, n_voxels, request, tissue, scanner, orientation=None,
                         accept_nearest=False, pools=None, D_lumen=None, D_water=None):
    """The menu read of ``request`` (a :class:`GRequest`, or a per-cylinder table of one g per source, converted by
    :meth:`GRequest.from_table`) on ``pack`` per voxel: :class:`GMenuVoxels`. ``waveform`` a gate (one measurement, no
    gradient; a multi-echo acquisition is read echo by echo), ``voxel`` ``(n_walkers,)`` each walker's start voxel,
    ``n_voxels`` the walk's voxel count, ``tissue`` its susceptibility alone, ``scanner`` its field, ``orientation``
    the pose. All walkers in each voxel contribute to its two-level estimate and standard error. The request is
    judged at the promise level of the acquisition's dephasing; outside a limit there it is
    refused by name (``g_request_outside_menu``) with the nearest valid request, which ``accept_nearest=True`` serves
    and records. A rule the read relies on that the pack does not keep is refused by name, raised. ``pools`` (a
    :class:`~dmipy_replay.replay.g_pools.GPoolMembers`, with the lumen and myelin water's diffusivities ``D_lumen``
    and ``D_water``) decodes the lumen and myelin-water pools of the served request from the pack's ladders and tables
    (:func:`~dmipy_replay.replay.g_pools.read_g_pools`) and composes the voxel (``total``)."""
    from .replay import _dither_attenuation

    meta = pack.meta
    refuse_unsupported_features(meta, "g menu", route=PACK_ROUTE)
    channels = (meta.get("compression") or {}).get("channels") or {}
    envelope = meta.get("replay_envelope") or {}
    if "permeability_weights" in channels or envelope.get("permeability_weights") is True:
        _refuse("g_read_needs_permeability", "an unweighted g read on this pack averages over permeabilities "
                "and is the signal of no tissue")
    if pools is not None:
        from .columnar import refuse_per_pool_read
        refuse_per_pool_read(meta)
    promise = _promise(meta)
    b, x, u0, thresholds, q = _layout(meta)
    start_pools = _check_pools(meta, compose=pools is not None)
    if pools is not None:
        _check_whole_cell_total(pack, voxel, n_voxels, pools)
    waveform, voxel, sub_rows, keys = _read_inputs(pack, waveform, voxel, n_voxels, tissue, thresholds)
    kind, t_eff = te_eff(waveform)

    def prepare(seq):
        P = pack._prepare(seq, tissue=tissue, scanner=scanner, orientation=orientation, compartment=None,
                          read=dict(tol=None, K=None, modes=None))
        if P["B0"] is None:
            _refuse("g_read_no_field", "this tissue and scanner give no field term, so no g-ratio is read")
        return P

    P_all = prepare(waveform)                       # the envelope refuses a chi above chi_max here, before the menu
    chi_eff = chi_eff_ppm(P_all["chi_iso"], P_all["chi_aniso"])                 # the request's, not the envelope's
    sin2 = _sin2_theta(pack.meta, P_all, orientation)
    dephasing = dephasing_t_ppm_ms(P_all["B0"], chi_eff, sin2, t_eff)
    level = select_level(promise["levels"], dephasing)

    if not isinstance(request, GRequest):
        request = GRequest.from_table(request, b)
    conversion = request.conversion
    nodes = realise(request, b)
    stats = request_statistics(nodes, b)
    crossed = tuple(_crossed(stats, level))
    nearest = report = None
    served: str | None = "request"
    if crossed:
        nearest, report = nearest_valid(nodes, b, level)
        served = "nearest" if (accept_nearest and nearest is not None) else None
    echoes = _echo_sequences(waveform)
    echo_times = tuple(float(r * waveform.dt) for r in waveform.readout)
    voxels = sorted(int(v) for v in np.unique(voxel))
    serve, refused = [], []
    for v in voxels:
        if served is None:
            why = "; ".join(f"{k} {stats[k]:.6g} > {level[k]:.6g}" for k in crossed)
            refused.append(GRefusal(v, "g_request_outside_menu", f"level {level['name']!r}: {why}; the result carries "
                                    "the nearest valid request (accept_nearest=True serves it)"
                                    + (f" -- none: {report.get('no_nearest')}" if nearest is None and report is not None else "")))
        elif level["name"] in promise["refused"].get(str(v), ()):
            refused.append(GRefusal(v, "g_level_refused", f"the certificate refuses level {level['name']!r} in voxel "
                                    f"{v}"))
        else:
            serve.append(v)
    coef, k2q = np.full(LAYOUT_MOMENT_ORDER + 1, np.nan), np.full(N_GROUPS, np.nan)
    value, se, n_all, n_sub, uncorrected, attenuation = {}, {}, {}, {}, {}, []
    total, total_se = {}, {}
    pool_read = None
    if serve:
        coef, k2q = _coefficients(nearest if served == "nearest" else nodes, x, q)
        buckets, _ = salted_bucket_sign(keys, np.arange(len(b)), LAYOUT_G_GROUP, rule=SALTED_RULE_GROUPED)
        slot = q[None, :] * LAYOUT_G_GROUP + buckets.astype(np.int64)            # (walker, source) -> (q, j)
        held = (slot[:, :, None] == np.arange(N_GROUPS * LAYOUT_G_GROUP)).any(axis=1)
        per_echo, raw_echo = [], []
        first_refused: list[GRefusal] = []
        for e, seq in enumerate(echoes):
            P = P_all if seq is waveform else prepare(seq)
            with host_dither.serving("ReplayPack.replay_g_menu_voxels"):
                M0 = np.asarray(pack._walker_phases(P, seq), np.float64)[:, 0] / u0
            _, dense = _columns_phase(pack, P, seq, 0, u0)
            _, sparse = _columns_phase(pack, P, seq, 1, u0)
            P1 = dense[:, 0]
            n_sk = N_GROUPS * LAYOUT_G_GROUP
            Q = np.where(held, sparse[:, :n_sk], 0.0).reshape(-1, N_GROUPS, LAYOUT_G_GROUP)
            a_base, a_lead = lead_attenuation(pack, P, seq, coef, u0)
            host = _dither_attenuation(P, seq, field_scale=coef[0] / u0)
            if host is not None:
                a_host = np.broadcast_to(check_floor(host[:, 0], what="the g menu's host field"), M0.shape)
                a_base, a_lead = a_base * a_host, a_lead * a_host
            raw_base = np.exp(1j * (coef[0] * M0 + coef[1] * P1))
            raw_log_s = menu_log_terms(M0[sub_rows], np.column_stack([P1[sub_rows], sparse[:, n_sk:]]), Q, coef, k2q)
            base = correct(raw_base, a_base, what="the g read's first level")
            inv_lead = correct(1.0, a_lead, what="the g read's lead")
            log_s = raw_log_s + np.log(inv_lead if host is None else inv_lead[sub_rows])
            attenuation.append((a_base, a_lead))
            per_echo.append(_voxel_reads(pack, voxel, sub_rows, serve, base, log_s, [] if e else first_refused))
            raw_echo.append(_voxel_reads(pack, voxel, sub_rows, serve, raw_base, raw_log_s, []))
        refused.extend(first_refused)                       # a voxel's refusal does not depend on the echo
        if pools is not None:
            pool_read, total_of = _pools(pools, pack.meta, P_all, echoes, nearest if served == "nearest" else nodes,
                                         coef, k2q, b, D_lumen, D_water)
        for v in per_echo[0][0]:
            value[v] = np.array([e[0][v] for e in per_echo], np.complex128)
            se[v] = np.array([e[1][v] for e in per_echo], np.float64)
            n_all[v], n_sub[v] = per_echo[0][2][v], per_echo[0][3][v]
            uncorrected[v] = (np.array([e[0][v] for e in raw_echo], np.complex128),
                              np.array([e[1][v] for e in raw_echo], np.float64))
            if pools is not None:
                total[v], total_se[v] = total_of(value[v], se[v])
    return GMenuVoxels(level=level["name"], dephasing_t_ppm_ms=float(dephasing), chi_eff_ppm=float(chi_eff),
                       sin2_theta=float(sin2), te_kind=kind, te_eff=float(t_eff),
                       echo_times=echo_times, stats=stats, crossed=crossed, served=served, nearest=nearest,
                       report=report, conversion=conversion, coef=coef, k2q=k2q, value=value, se=se, n_walkers=n_all,
                       n_subset=n_sub, refused=tuple(sorted(refused, key=lambda r: r.voxel)),
                       attenuation=tuple(attenuation), uncorrected=uncorrected, pools=pool_read, total=total,
                       total_se=total_se, water="extra-axonal", start_pools=start_pools)


def _pools(members, meta, P, echoes, nodes, coef, k2q, b, D_lumen, D_water):
    """``(GPoolRead, total_of)``: the pool decode of the served nodes at every echo and the voxel's composition of a
    per-echo walked-water value with it."""
    from .g_pools import GPoolRefusal, read_g_pools
    from .reuse import FieldSetting
    axis = ((meta.get("substrate") or {}).get("frame") or {}).get("axis") or (0.0, 0.0, 1.0)
    if list(np.asarray(axis, np.float64)) != [0.0, 0.0, 1.0]:
        raise GPoolRefusal("g_pool_members_invalid", f"the substrate's fibre axis is {list(axis)}; the pool decode "
                                                     "reads fibres along z")
    if D_lumen is None or D_water is None:
        raise GPoolRefusal("g_pool_members_invalid", "the pool decode needs the lumen and myelin water's diffusivities "
                                                     "(D_lumen, D_water)")
    if not np.allclose(members.tables.b, b, rtol=1e-12, atol=0.0):
        raise GPoolRefusal("g_pool_tables_invalid", "the pool tables' outer radii are not the field source record's")
    if P.get("chi_aniso") is None:
        raise GPoolRefusal("g_pool_members_invalid", "the pool decode needs the anisotropic susceptibility chi_aniso: it "
                                                     "sets the lumen's own offset (state 0 for an isotropic sheath)")
    h = np.asarray(P["b0_dir"], np.float64)
    field = FieldSetting(float(P["B0"]), tuple(h / np.linalg.norm(h)), float(P["chi_iso"]), float(P["chi_aniso"]))
    read = read_g_pools(members, echoes, nodes, coef=coef, k2q=k2q, field=field, D_lumen=D_lumen, D_water=D_water,
                        b=b)
    walked_area = members.cell_area - math.pi * float(np.sum(b ** 2))
    if not walked_area > 0:
        raise GPoolRefusal("g_pool_members_invalid", f"the cell's area {members.cell_area!r} m^2 leaves no "
                                                     "walked water")
    whole = read.pools

    def total_of(value, se):
        water = walked_area + whole.water
        return (walked_area * value + whole.signal) / water, np.hypot(walked_area * se, whole.signal_se) / water
    return read, total_of
