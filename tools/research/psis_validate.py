"""Pareto-smoothed importance sampling (PSIS) on the reader's heavy reads: the reference smoothing and its validation.

The reader serves a weighted read with tail shape 0.5 <= k-hat < 0.7 as the raw self-normalised estimate, labelled
``heavy_tail``, and refuses it at k-hat >= 0.7 (``dmipy_replay.replay.weights.reader.read_plan``). This script compares
that read with the same read Pareto-smoothed (Vehtari, Simpson, Gelman, Yao, Gabry, "Pareto smoothed importance
sampling", JMLR 25(72), 2024), with the PSIS standard error and per-read bias bounds (the method note:
``docs/research/psis.md``). ``psis`` is the reference of ``reader.pareto_smooth``, bit for bit.

Stages (each writes one small JSON file; nothing here changes the library):

    validate   on per-voxel cell files (--cells-dir: each cell's log W and the walkers' design labels) and per-voxel
               observables (--signals-dir): the full-N raw read is the reference; stratified disjoint splits at N/4
               and N/16 give R x K sub-reads per cell; raw vs smoothed bias, RMSE, coverage of the SE intervals, and
               the bias bounds' coverage. numpy and this tree's reader (the k-hat cross-check).
    synthetic  the same estimators on Pareto weights with a known answer (h = 1{W > c}), where the truth is exact:
               the bias bounds are checked against the true bias, not a reference that shares the data.
    timing     the read cost of the smoothing (sort + GPD fit + quantiles) at realistic S.

    python tools/research/psis_validate.py validate --cells-dir DIR --signals-dir DIR --out out.json
    python tools/research/psis_validate.py synthetic --out syn.json
    python tools/research/psis_validate.py timing --out timing.json
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(os.path.dirname(HERE))

KHAT_FLAG, KHAT_REFUSE = 0.5, 0.7          # the reader's band (reader.KHAT_FLAG, reader.KHAT_REFUSE)
PRIOR_WEIGHT, PRIOR_CENTRE = 10, 0.5       # the reader's regularisation of k (reader.KHAT_PRIOR_*)
Z95 = 1.959963984540054
F_MAX = {0: 1.0, 1: 0.5}                   # a-priori |F| bound per window: |x| = |ew E| <= ew (1 at 60 ms, 0.5 at 135 ms)


# ----------------------------------------------------------------------------------------------------------------------
# the estimator
# ----------------------------------------------------------------------------------------------------------------------

def tail_size(S):
    """M = min(0.2 S, 3 sqrt S), as reader.pareto_tail_size."""
    return min(S // 5, math.isqrt(9 * S))


def gpd_fit(x):
    """Zhang-Stephens (2009) GPD fit of exceedances ``x`` > 0, exactly as reader.gpd_shape_zhang_stephens, but also
    returning the scale: ``(k_raw, sigma)`` with ``sigma = -k_raw / theta`` (the gpdfit of the PSIS reference code)."""
    x = np.sort(np.asarray(x, np.float64))
    n = len(x)
    m = 30 + int(np.sqrt(n))
    theta = 1.0 / x[-1] + (1.0 - np.sqrt(m / (np.arange(1, m + 1) - 0.5))) / (3.0 * x[int(n / 4 + 0.5) - 1])
    k = -np.mean(np.log1p(-theta[:, None] * x[None, :]), axis=1)
    zero = theta == 0.0
    ll = np.empty(m)
    ll[~zero] = n * (np.log(theta[~zero] / k[~zero]) + k[~zero] - 1.0)
    ll[zero] = n * (-np.log(np.mean(x)) - 1.0)
    with np.errstate(over="ignore"):
        w = 1.0 / np.sum(np.exp(ll[None, :] - ll[:, None]), axis=1)
    keep = w >= 10 * np.finfo(np.float64).eps
    w, theta = w[keep] / np.sum(w[keep]), theta[keep]
    th = float(np.sum(theta * w))
    k_raw = float(np.mean(np.log1p(-th * x)))
    sigma = -k_raw / th if th != 0.0 else float(np.mean(x))      # theta = 0: the exponential member, sigma = mean
    return k_raw, sigma


def gpd_quantile(q, k, sigma):
    """Inverse CDF of the GPD with P(X > x) = (1 + k x / sigma)^(-1/k)."""
    if abs(k) < 1e-12:
        return -sigma * np.log1p(-q)
    return sigma / k * np.expm1(-k * np.log1p(-q))


def gpd_tail_mean(k, sigma):
    """E[X] of the GPD (finite for k < 1)."""
    return sigma / (1.0 - k)


def psis(W):
    """Pareto-smooth weights ``W`` (S,): the M largest are replaced by u + F^-1((z - 1/2) / M), z = 1..M, of the GPD
    fitted to their exceedances over u (the (M+1)-th largest), with the reader's regularised k, and truncated at the
    largest raw weight (the PSIS reference implementations' truncation). Returns ``(W_s, info)``; a tail with zero
    spread is returned unsmoothed (info['k'] None)."""
    W = np.asarray(W, np.float64)
    S = W.size
    M = tail_size(S)
    order = np.argsort(W, kind="stable")
    tail = order[-M:]
    u = W[order[-M - 1]]
    ex = W[tail] - u
    pos = ex[ex > 0]
    info = dict(S=S, M=M, u=float(u), k=None, k_raw=None, sigma=None, tail_raw=float(W[tail].sum()))
    if not pos.size:
        return W.copy(), info
    k_raw, sigma = gpd_fit(pos)
    m = pos.size
    k = (m * k_raw + PRIOR_WEIGHT * PRIOR_CENTRE) / (m + PRIOR_WEIGHT)
    q = (np.arange(1, M + 1) - 0.5) / M
    sm = np.minimum(u + gpd_quantile(q, k, sigma), W.max())
    Ws = W.copy()
    Ws[tail] = sm                                         # tail is sorted ascending, as are the quantiles
    info.update(k=float(k), k_raw=float(k_raw), sigma=float(sigma), tail_smoothed=float(sm.sum()))
    return Ws, info


def snis(F, W):
    """Self-normalised estimate and its delta-method standard error, per row of F (k, S) or for F (S,):
    est = sum W F / sum W, se = sqrt(sum wn^2 (F - est)^2), wn = W / sum W (PSIS paper, Sec. 3.2: the MCSE of the
    self-normalised estimate; equal to the reader's floor std(W (F - est)) / sqrt(S) at mean W = 1, up to S/(S-1))."""
    sw = W.sum()
    est = (F @ W) / sw
    wn = W / sw
    D = F - (est[..., None] if np.ndim(F) > 1 else est)
    se = np.sqrt((D * D) @ (wn * wn))
    return est, se


def bias_bound(W, Ws, info, est, F_max, h_top, z=Z95):
    """The bias of the smoothed estimate, per observable (method note, Sec. 4.2). The smoothed tail is a deterministic
    quadrature of the fitted GPD's quantile function on (0, 1 - 1/(2M)), truncated at the largest raw weight; under the
    model its expected tail mass is M (u + sigma / (1 - k)). The difference D is mass the smoothed read never carries;
    if the walkers behind it read h_bar on average, the read is off by

        bias ~= -eps (h_bar - est),   eps = D / (sum W_s + D)                       (first order, signed)

    plus the O(1/S) ratio bias of any self-normalised read, |.| <= L / ESS_s. Returned, per observable:

      bias_est     -eps(k-hat) (h_tail - est), h_tail the mean h over the read's top-M walkers (signed estimate)
      bound_tail   eps_hi |h_tail - est| + L / ESS_s       (A1 GPD tail, A2 k within k-hat +- z se_k,
                                                            A3 the unseen tail's mean h = the top-M walkers' mean h)
      bound_range  eps_hi max_top |h_i - est| + L / ESS_s  (A1, A2, A3' the unseen tail's h within the range of
                                                            the top-M walkers' h)
      bound_hard   eps_hi L + L / ESS_s, L = F_max + |est| (A1, A2; A3 replaced by the a-priori range of h)

    h_top (k, M): the observables of the read's top-M walkers.

    eps_hi maximises |eps| over k in [k-hat - z se_k, k-hat + z se_k], se_k = (1 + k) / sqrt(M) (the GPD MLE's
    asymptotic SE), k capped at 1 - 1e-3; sigma is held at its fit."""
    L = F_max + np.abs(est)
    inv_ess = float(np.sum((Ws / Ws.sum()) ** 2))
    dev = h_top.mean(axis=1) - est
    rng_dev = np.max(np.abs(h_top - est[:, None]), axis=1)
    if info["k"] is None:
        z0 = np.zeros_like(est)
        return dict(bias_est=z0, bound_tail=L * inv_ess, bound_range=L * inv_ess, bound_hard=L * inv_ess, eps=0.0,
                    eps_hi=0.0, inv_ess=inv_ess)
    k, sigma, M, u = info["k"], info["sigma"], info["M"], info["u"]
    se_k = (1.0 + k) / math.sqrt(M)
    smoothed, total = info["tail_smoothed"], Ws.sum()

    def eps_at(kk):
        D = M * (u + gpd_tail_mean(min(kk, 1 - 1e-3), sigma)) - smoothed
        return D / (total + max(D, 0.0))
    eps = eps_at(k)
    eps_hi = max((abs(eps_at(kk)) for kk in (k - z * se_k, k, k + z * se_k)))
    return dict(bias_est=-eps * dev, bound_tail=eps_hi * np.abs(dev) + L * inv_ess,
                bound_range=eps_hi * rng_dev + L * inv_ess,
                bound_hard=(eps_hi + inv_ess) * L, eps=float(eps), eps_hi=float(eps_hi), inv_ess=inv_ess)


# ----------------------------------------------------------------------------------------------------------------------
# validate
# ----------------------------------------------------------------------------------------------------------------------

def stratified_parts(design, K, rng):
    """K disjoint parts of the walkers, each with the same design-A / design-B proportions (so each part is a pack at
    the stored share, and the balance-heuristic weight is unchanged)."""
    parts = [[] for _ in range(K)]
    for d in np.unique(design):
        idx = rng.permutation(np.flatnonzero(design == d))
        for j, chunk in enumerate(np.array_split(idx, K)):
            parts[j].append(chunk)
    return [np.sort(np.concatenate(p)) for p in parts]


def family(t):
    if t.startswith("L"):
        return t.split("s")[0]
    if t.startswith("U"):
        return "uniform"
    return "damaged-ext" if "p" in t else "damaged"


def read_one(F, W, F_max):
    """Raw and smoothed estimates (per observable row of F) of one read, the smoothed read's bias estimate and bounds,
    and the bias-corrected smoothed estimate est_s - bias_est."""
    est_r, se_r = snis(F, W)
    Ws, info = psis(W)
    est_s, se_s = snis(F, Ws)
    top = np.argsort(W)[-info["M"]:]
    bb = bias_bound(W, Ws, info, est_s, F_max, F[:, top])
    return dict(est_r=est_r, se_r=se_r, est_s=est_s, se_s=se_s, k=info["k"], bound=bb["bound_hard"],
                bound_tailmean=bb["bound_tail"], bound_range=bb["bound_range"], bias_est=bb["bias_est"], est_c=est_s - bb["bias_est"],
                eps=bb["eps"], eps_hi=bb["eps_hi"])


def stage_validate(a):
    sys.path.insert(0, TREE)
    from dmipy_replay.replay.weights import reader as rd          # this tree's reader: the k-hat cross-check
    files = sorted(f for f in os.listdir(a.cells_dir) if f.endswith(".npz") and ".tmp" not in f)
    rng = np.random.default_rng(a.seed)
    recs = []          # one per (cell, observable, split K, part): the errors against the full-N reference
    cells_out = []
    t00 = time.time()
    for f in files:
        z = np.load(os.path.join(a.cells_dir, f))
        v = int(z["v"])
        sig = np.load(os.path.join(a.signals_dir, f"vox{v:03d}.npz"))
        design = z["design"]
        for lw, meta in zip(z["logw"], z["cells"]):
            t, h, k_scan = str(meta).split("|")
            h = int(h)
            F = sig["F60" if h == 0 else "F135"].astype(np.float64)
            W = np.exp(lw.astype(np.float64))
            W /= W.mean()                                          # the scale cancels in every self-normalised read
            k_reader = rd.pareto_khat(W)
            full = read_one(F, W, F_MAX[h])
            assert abs(full["k"] - k_reader) < 1e-9
            cell = dict(family=family(t), h=h, k_full=float(k_reader), S=int(W.size),
                        k_scan=float(k_scan),
                        full_shift_over_se=float(np.median(np.abs(full["est_s"] - full["est_r"]) / full["se_r"])),
                        full_shift_max=float(np.max(np.abs(full["est_s"] - full["est_r"]))),
                        full_se_r_max=float(full["se_r"].max()), full_se_s_max=float(full["se_s"].max()),
                        full_bound_max=float(full["bound"].max()), full_bound_tm_max=float(full["bound_tailmean"].max()))
            cells_out.append(cell)
            ref = full["est_r"]
            for K in a.splits:
                for r in range(a.reps):
                    for p in stratified_parts(design, K, rng):
                        sub = read_one(F[:, p], W[p], F_MAX[h])
                        recs.append(dict(c=len(cells_out) - 1, K=K, k=sub["k"], er=sub["est_r"] - ref,
                                         es=sub["est_s"] - ref, ec=sub["est_c"] - ref, ser=sub["se_r"],
                                         ses=sub["se_s"], bound=sub["bound"], btm=sub["bound_tailmean"],
                                         brg=sub["bound_range"]))
        print(f"{f}: {len(cells_out)} cells, {time.time() - t00:.0f} s", flush=True)
    out = dict(method=dict(reference="full-N raw self-normalised read of the same cell (all the voxel's walkers)",
                           splits=a.splits, reps=a.reps, seed=a.seed, F_max=F_MAX,
                           note="sub-reads are disjoint stratified parts; errors share data with the reference"),
               n_cells=len(cells_out), cells=cells_out, summary=summarise(recs, cells_out, a.splits),
               by_group=breakdown(recs, cells_out, a.splits))
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print(json.dumps(out["summary"], indent=1, default=float))


def summarise(recs, cells, splits):
    """Per split K: pooled over (cell, observable), the bias, RMSE and coverage of raw vs smoothed sub-reads.
    Domains: 'all' sub-reads; 'band' those whose own k-hat is in [0.5, 0.7), the domain of the method; 'rule' the
    proposed reader (smoothed in the band, raw below 0.5 with no bias term, k-hat >= 0.7 refused and left out).
    Errors are against the full-N raw read of the same cell. 'corr' is the smoothed read minus its bias estimate."""
    S = {}
    for K in splits:
        for dom in ("all", "band", "rule"):
            rs = [r for r in recs if r["K"] == K]
            if dom == "band":
                rs = [r for r in rs if r["k"] is not None and KHAT_FLAG <= r["k"] < KHAT_REFUSE]
            if dom == "rule":
                rs = [r if r["k"] >= KHAT_FLAG else
                      dict(r, es=r["er"], ec=r["er"], ses=r["ser"], bound=0 * r["bound"], btm=0 * r["btm"], brg=0 * r["brg"])
                      for r in rs if r["k"] is not None and r["k"] < KHAT_REFUSE]
            if not rs:
                continue
            cat = {x: np.concatenate([r[x] for r in rs]) for x in ("er", "es", "ec", "ser", "ses", "bound", "btm", "brg")}
            er, es, ec, ser, ses, bnd, btm, brg = (cat[x] for x in ("er", "es", "ec", "ser", "ses", "bound", "btm", "brg"))
            # per (cell, observable): the bias = the mean error over its sub-reads, its noise, and the mean bounds
            groups = {}
            for r in rs:
                groups.setdefault(r["c"], []).append(r)
            acc = {x: [] for x in ("br", "bs", "bc", "noise", "bnd", "btm", "brg", "sc", "better")}
            for g in groups.values():
                Er, Es, Ec = (np.vstack([x[y] for x in g]) for y in ("er", "es", "ec"))
                acc["br"].append(Er.mean(0))
                acc["bs"].append(Es.mean(0))
                acc["bc"].append(Ec.mean(0))
                acc["noise"].append(Es.std(0, ddof=1) / math.sqrt(len(g)) if len(g) > 1
                                    else np.full(Es.shape[1], np.inf))
                acc["bnd"].append(np.vstack([x["bound"] for x in g]).mean(0))
                acc["btm"].append(np.vstack([x["btm"] for x in g]).mean(0))
                acc["brg"].append(np.vstack([x["brg"] for x in g]).mean(0))
                acc["sc"].append(np.median(np.vstack([x["ser"] for x in g]), 0))
                acc["better"].append(np.mean(Es ** 2, 0) < np.mean(Er ** 2, 0))
            br, bs, bc, noise, bnd_m, btm_m, brg_m, sc, better = (
                np.concatenate(acc[x]) for x in ("br", "bs", "bc", "noise", "bnd", "btm", "brg", "sc", "better"))
            rmse = lambda e: float(np.sqrt(np.mean(e ** 2)))
            ks = np.array([r["k"] for r in rs if r["k"] is not None])
            S[f"K{K}_{dom}"] = dict(
                sub_reads=len(rs), cells=len(groups), observables=int(er.size),
                sub_khat_q05_q50_q95=np.quantile(ks, [0.05, 0.5, 0.95]).tolist() if ks.size else None,
                rmse_raw=rmse(er), rmse_psis=rmse(es), rmse_corr=rmse(ec),
                rmse_ratio_psis_raw=rmse(es) / rmse(er), rmse_ratio_corr_raw=rmse(ec) / rmse(er),
                psis_lower_rmse_share=float(np.mean(better)),
                mean_err_raw=float(er.mean()), mean_err_psis=float(es.mean()), mean_err_corr=float(ec.mean()),
                median_err_raw=float(np.median(er)), median_err_psis=float(np.median(es)),
                mean_abs_bias_raw=float(np.mean(np.abs(br))), mean_abs_bias_psis=float(np.mean(np.abs(bs))),
                mean_abs_bias_corr=float(np.mean(np.abs(bc))),
                max_abs_bias_raw=float(np.max(np.abs(br))), max_abs_bias_psis=float(np.max(np.abs(bs))),
                bias_over_subse_raw_q05_q50_q95=np.quantile(br / sc, [0.05, 0.5, 0.95]).tolist(),
                bias_over_subse_psis_q05_q50_q95=np.quantile(bs / sc, [0.05, 0.5, 0.95]).tolist(),
                se_ratio_psis_raw_median=float(np.median(ses / ser)),
                cover95_raw=float(np.mean(np.abs(er) <= Z95 * ser)),
                cover95_psis=float(np.mean(np.abs(es) <= Z95 * ses)),
                cover95_psis_tailbound=float(np.mean(np.abs(es) <= Z95 * ses + btm)),
                cover95_psis_rangebound=float(np.mean(np.abs(es) <= Z95 * ses + brg)),
                cover95_psis_hardbound=float(np.mean(np.abs(es) <= Z95 * ses + bnd)),
                cover95_corr=float(np.mean(np.abs(ec) <= Z95 * ses)),
                hardbound_median=float(np.median(bnd)), hardbound_over_se_median=float(np.median(bnd / ses)),
                tailbound_median=float(np.median(btm)), tailbound_over_se_median=float(np.median(btm / ses)),
                rangebound_median=float(np.median(brg)), rangebound_over_se_median=float(np.median(brg / ses)),
                # the per-(cell, observable) bias beyond the mean bound by more than 2 x the bias's own noise
                bias_exceeds_hardbound=float(np.mean(np.abs(bs) > bnd_m + 2 * noise)),
                bias_exceeds_tailbound=float(np.mean(np.abs(bs) > btm_m + 2 * noise)),
                bias_exceeds_rangebound=float(np.mean(np.abs(bs) > brg_m + 2 * noise)))
    return S


def breakdown(recs, cells, splits):
    """The rule-domain summary per family, per window and per full-N k-hat bin (a few headline keys only)."""
    keep = ("cells", "sub_reads", "rmse_ratio_psis_raw", "psis_lower_rmse_share", "mean_abs_bias_raw",
            "mean_abs_bias_psis", "cover95_raw", "cover95_psis", "rangebound_over_se_median", "tailbound_over_se_median",
            "bias_exceeds_tailbound", "bias_exceeds_rangebound")
    groups = {}
    for i, c in enumerate(cells):
        kb = "k[0.5,0.6)" if c["k_full"] < 0.6 else "k[0.6,0.7)"
        for g in (f"family={c['family']}", f"window={'60ms' if c['h'] == 0 else '135ms'}", kb):
            groups.setdefault(g, set()).add(i)
    out = {}
    for g, idx in sorted(groups.items()):
        S = summarise([r for r in recs if r["c"] in idx], cells, splits)
        out[g] = {k: {x: v[x] for x in keep} for k, v in S.items() if k.endswith(("_rule", "_band"))}
    return out


# ----------------------------------------------------------------------------------------------------------------------
# synthetic: exact truth
# ----------------------------------------------------------------------------------------------------------------------

def stage_synthetic(a):
    """W ~ Pareto(x_m = 1, alpha = 1/k) (P(W > w) = w^-alpha), h = 1{W > c}: the target expectation
    E[W h] / E[W] = c^(1 - alpha) exactly. h is a function of W itself, the worst case for a tail modification (the
    read's signal sits in the tail)."""
    rng = np.random.default_rng(a.seed)
    out = {}
    for k in (0.5, 0.55, 0.6, 0.65, 0.69):
        alpha = 1.0 / k
        for S in (5800, 23000, 93000):
            for c in (5.0, 50.0):
                truth = c ** (1.0 - alpha)
                cols = {x: [] for x in ("er", "es", "ec", "ser", "ses", "bnd", "btm", "brg", "best", "k")}
                for _ in range(a.synth_reps):
                    W = rng.pareto(alpha, S) + 1.0
                    r = read_one((W > c).astype(np.float64)[None, :], W, 1.0)
                    for x, y in (("er", r["est_r"][0] - truth), ("es", r["est_s"][0] - truth),
                                 ("ec", r["est_c"][0] - truth), ("ser", r["se_r"][0]), ("ses", r["se_s"][0]),
                                 ("bnd", r["bound"][0]), ("btm", r["bound_tailmean"][0]), ("brg", r["bound_range"][0]),
                                 ("best", r["bias_est"][0]), ("k", r["k"])):
                        cols[x].append(y)
                er, es, ec, ser, ses, bnd, btm, brg, best, kk = (np.array(cols[x]) for x in cols)
                n = len(er)
                bias_s = float(es.mean())
                out[f"k{k}_S{S}_c{c:g}"] = dict(
                    truth=truth, khat_median=float(np.median(kk)), se_psis_mean=float(ses.mean()),
                    bias_raw=float(er.mean()), bias_raw_se=float(er.std(ddof=1) / math.sqrt(n)),
                    bias_psis=bias_s, bias_psis_se=float(es.std(ddof=1) / math.sqrt(n)),
                    bias_corr=float(ec.mean()), bias_corr_se=float(ec.std(ddof=1) / math.sqrt(n)),
                    bias_est_mean=float(best.mean()),
                    rmse_raw=float(np.sqrt(np.mean(er ** 2))), rmse_psis=float(np.sqrt(np.mean(es ** 2))),
                    rmse_corr=float(np.sqrt(np.mean(ec ** 2))),
                    cover95_raw=float(np.mean(np.abs(er) <= Z95 * ser)),
                    cover95_psis=float(np.mean(np.abs(es) <= Z95 * ses)),
                    cover95_psis_tailbound=float(np.mean(np.abs(es) <= Z95 * ses + btm)),
                    cover95_psis_rangebound=float(np.mean(np.abs(es) <= Z95 * ses + brg)),
                    cover95_psis_hardbound=float(np.mean(np.abs(es) <= Z95 * ses + bnd)),
                    cover95_corr=float(np.mean(np.abs(ec) <= Z95 * ses)),
                    tailbound_mean=float(btm.mean()), rangebound_mean=float(brg.mean()), hardbound_mean=float(bnd.mean()),
                    tailbound_covers_bias=bool(abs(bias_s) <= btm.mean()),
                    rangebound_covers_bias=bool(abs(bias_s) <= brg.mean()),
                    hardbound_covers_bias=bool(abs(bias_s) <= bnd.mean()))
                print(f"k {k} S {S} c {c:g}:", {x: round(y, 5) if isinstance(y, float) else y
                                                for x, y in out[f"k{k}_S{S}_c{c:g}"].items()}, flush=True)
    json.dump(dict(reps=a.synth_reps, seed=a.seed, results=out), open(a.out, "w"), indent=1)


# ----------------------------------------------------------------------------------------------------------------------
# timing
# ----------------------------------------------------------------------------------------------------------------------

def stage_timing(a):
    """The read cost: the reader's k-hat today (sort + Zhang-Stephens fit) vs the full smoothing (the same + quantiles
    + the tail's re-assignment + the smoothed estimate over 40 observables), at realistic S."""
    sys.path.insert(0, TREE)
    from dmipy_replay.replay.weights import reader as rd
    rng = np.random.default_rng(a.seed)
    out = {}
    for S in (5800, 23000, 93000, 200000):
        W = rng.pareto(1 / 0.6, S) + 1.0
        F = rng.uniform(-1, 1, (40, S))
        def best(fn, n=a.timing_reps):
            ts = []
            for _ in range(n):
                t0 = time.perf_counter()
                fn()
                ts.append(time.perf_counter() - t0)
            return 1e3 * float(np.median(ts))
        t_khat = best(lambda W=W: rd.pareto_khat_fit(W))
        t_psis = best(lambda W=W: psis(W))
        t_read_raw = best(lambda F=F, W=W: snis(F, W))
        t_read_psis = best(lambda F=F, W=W: snis(F, psis(W)[0]))
        out[S] = dict(khat_ms=t_khat, psis_smooth_ms=t_psis, raw_read_40obs_ms=t_read_raw,
                      psis_read_40obs_ms=t_read_psis, extra_over_today_ms=t_read_psis - t_read_raw - t_khat)
        print(S, {k: round(v, 2) for k, v in out[S].items()}, flush=True)
    json.dump(dict(threads=os.environ.get("OMP_NUM_THREADS"), results=out), open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("validate", "synthetic", "timing"))
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=20261207)
    # validate
    ap.add_argument("--cells-dir", help="one .npz per voxel: logw (n_cells, S), cells ('target|h|k-hat'), design (S,), v")
    ap.add_argument("--signals-dir", help="one vox<v>.npz per voxel: F60, F135 (n_obs, S), the per-walker observables")
    ap.add_argument("--splits", type=int, nargs="+", default=[4, 16])
    ap.add_argument("--reps", type=int, default=2)
    # synthetic / timing
    ap.add_argument("--synth-reps", type=int, default=400)
    ap.add_argument("--timing-reps", type=int, default=15)
    a = ap.parse_args()
    {"validate": stage_validate, "synthetic": stage_synthetic, "timing": stage_timing}[a.stage](a)


if __name__ == "__main__":
    main()
