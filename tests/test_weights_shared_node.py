"""One density per distinct design, and the predicted second moment of a block whose trials fall in several target
groups under one node per walker (the shared-node form ``sum_N P'(N)^2 / W(N)^2 sum_k f_k P_k(N) s_k^N``).

The oracles are plain loops written here: the reader's exact joint sum over the groups' counts
(:func:`~dmipy_replay.replay.weights.reader.poisson_mixture_second_moment_nd`, d = 2, 3), a dense enumeration of the
count vectors (d = 4) and the one-group factor (1) at the same total loads. No reduction algebra is shared with the
reader."""
import copy
import json
from math import lgamma
from pathlib import Path

import numpy as np
import pytest

from dmipy_replay.replay.weights import column as wc
from dmipy_replay.replay.weights import reader as wr

DATA = Path(__file__).parent / "data" / "weights"


# ---------------------------------------------------------------------------------------------- identical designs (commit 1)


# ---------------------------------------------------------------------------------------------- the oracles (plain loops)
def _lpois(n, a):
    """``log Poisson(n; a)`` elementwise; a rate of 0 is the point mass at 0."""
    n = np.asarray(n, np.float64)
    a = np.broadcast_to(np.asarray(a, np.float64), n.shape)
    lg = np.vectorize(lgamma)(n + 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a > 0, n * np.log(np.where(a > 0, a, 1.0)) - a - lg, np.where(n == 0, 0.0, -np.inf))


def brute(at, ak, f, L):
    """``sum_N prod_g Pois(N_g; a'_g)^2 / sum_k f_k prod_g Pois(N_g; a_kg)`` over every count vector with counts < L,
    accumulated rung by rung on the dense grid (no reduction algebra)."""
    d = len(at)
    n = np.arange(L)
    grids = np.meshgrid(*([n] * d), indexing="ij")
    lt = sum(_lpois(grids[g], at[g]) for g in range(d))
    lp = [[_lpois(n, ak[k, g]) for g in range(d)] for k in range(len(f))]
    mix = np.zeros(grids[0].shape)
    for k in range(len(f)):
        mix += np.exp(np.log(f[k]) + sum(lp[k][g][grids[g]] for g in range(d)))
    return float(np.sum(np.exp(2 * lt - np.log(mix))))


def jensen(at, ak, f, L=400):
    """The shared-node form written out: ``sum_n P'(n)^2 / W(n)^2 sum_k f_k P_k(n) s_k^n``, ``s_k = sum_g pi'_g^2 /
    pi_kg``; at n = 0 every rung's factor is 1, for n >= 1 a rung with load 0 where the target has load is dropped.
    Each term in logs (``P'`` and ``W`` underflow together at large n); ``n < L``."""
    at, ak, f = (np.asarray(x, np.float64) for x in (at, ak, f))
    K = len(f)
    A, Lam = at.sum(), ak.sum(1)
    tg = at > 0
    sup = np.all(ak[:, tg] > 0, 1)
    s = np.array([np.sum((at[tg] / A) ** 2 / (ak[k, tg] / Lam[k])) if sup[k] and A > 0 else 0.0 for k in range(K)])
    n = np.arange(L)
    lpt = _lpois(n, A)
    lpk = _lpois(np.tile(n, (K, 1)), Lam[:, None]) + np.log(f)[:, None]
    keep = (n == 0)[None, :] | sup[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.where(n == 0, 0.0, n[None, :] * np.log(s)[:, None])
        lw = np.logaddexp.reduce(np.where(keep, lpk, -np.inf), 0)
        lin = np.logaddexp.reduce(np.where(keep, lpk + e, -np.inf), 0)
    live = lpt > -np.inf
    if np.any(live & (lw == -np.inf)):
        return np.inf
    return float(np.sum(np.exp(2 * lpt[live] - 2 * lw[live] + lin[live])))


def H(at, ak, f):
    """The reader's shared-node factor of one block: ``at`` (d,), ``ak`` (K, d)."""
    return float(wr.shared_node_second_moment(np.asarray(at)[None, :], np.asarray(ak)[None, :, :], f)[0])


def nd(at, ak, f):
    return float(wr.poisson_mixture_second_moment_nd(np.asarray(at)[None, :], np.asarray(ak)[None, :, :], f)[0])


# the 21-node reference of the cases: kap = geomspace(0.05, 5, 21), f = dirichlet(5 x 1) of seed 0, then that
# generator's draws in order: per d = 2, 3 the target (e ~ U(0.1, 0.6), kt = exp(N(0, 0.5))) and the saturation
# U(0.5, 2); then d = 4 (e ~ U(0.1, 0.4), kt = exp(N(0, 0.75)))
KAP = np.geomspace(0.05, 5, 21)


def _cases():
    rng = np.random.default_rng(0)
    f = rng.dirichlet(np.ones(21) * 5)
    out = {}
    for d in (2, 3):
        e = rng.uniform(0.1, 0.6, d)
        kt = np.exp(rng.normal(0, 0.5, d))
        ak = KAP[:, None] * e[None, :]
        out[d] = (kt * e, ak, ak / (1 + 0.3 * KAP[:, None] * rng.uniform(0.5, 2, d)[None, :]))
    e = rng.uniform(0.1, 0.4, 4)
    kt = np.exp(rng.normal(0, 0.75, 4))
    out[4] = (kt * e, KAP[:, None] * e[None, :], None)
    return f, out


F21, CASES = _cases()


def test_equals_the_joint_sum_where_loads_are_proportional():
    for d in (2, 3):
        at, ak, _ = CASES[d]
        assert abs(H(at, ak, F21) / nd(at, ak, F21) - 1) < 1e-12
    assert abs(H(*CASES[2][:2], F21) / 1.21626637109 - 1) < 1e-10
    assert abs(H(*CASES[3][:2], F21) / 1.63957482976 - 1) < 1e-10


def test_bounds_the_joint_sum_where_rungs_saturate():
    # (a) mild saturation: a bound, tight
    for d in (2, 3):
        at, _, ak2 = CASES[d]
        h, x = H(at, ak2, F21), nd(at, ak2, F21)
        assert h >= x and h / x - 1 < 1e-2
    # (b) strong saturation whose splits differ between rungs: a bound, loose by design
    rs = np.random.default_rng(31)
    e = rs.uniform(0.1, 0.6, 3)
    at = np.exp(rs.normal(0, 0.5, 3)) * e
    sat = np.geomspace(0.3, 3.0, 3)
    ak = KAP[:, None] * e[None, :] / (1 + 2.0 * KAP[:, None] * sat[None, :])
    h, x = H(at, ak, F21), nd(at, ak, F21)
    assert abs(x / 45.42560389 - 1) < 1e-9 and abs(h / 69.1146433 - 1) < 1e-9
    assert h >= x


def test_equals_brute_force_enumeration():
    # (a) 21 nodes, d = 4
    at, ak, _ = CASES[4]
    b = brute(at, ak, F21, 22)
    assert abs(H(at, ak, F21) / b - 1) < 1e-9 and abs(b / 3.750001564 - 1) < 1e-9
    # (b) the 10^4 reference's 201 nodes: cell midpoints in log t_ex over [1.45, 1160] ms, masses t^-0.15
    K = 201
    tk = np.exp(np.log(1.45) + (np.arange(K) + 0.5) * np.log(1160.0 / 1.45) / K)
    fk = tk ** -0.15 / np.sum(tk ** -0.15)
    assert abs(fk.max() - 0.007859769071) < 1e-12
    r3 = np.random.default_rng(3)
    e = r3.uniform(0.1, 0.4, 4)
    at = np.exp(r3.normal(0, 0.75, 4)) * e
    ak = (40.0 / tk)[:, None] * e[None, :]
    b = brute(at, ak, fk, 22)
    assert abs(H(at, ak, fk) / b - 1) < 1e-9 and abs(b / 2.0929332147 - 1) < 1e-9


def test_no_one_over_f_floor():
    r4 = np.random.default_rng(4)
    e = r4.uniform(0.1, 0.4, 5)
    at = KAP[10] * np.exp(r4.normal(0, 0.1, 5)) * e
    ak = KAP[:, None] * e[None, :]
    h = H(at, ak, F21)
    h1 = float(wr.poisson_mixture_second_moment(np.array([at.sum()]), ak.sum(1)[None, :], F21)[0])
    assert 1 <= h / h1 < 1.005
    assert abs(h / 1.32617925896 - 1) < 1e-10
    # the base's single-rung bound of this walker, min_k f_k^-1 exp(sum_g (a'_g - a_kg)^2 / a_kg), is 15.16
    assert h < 1 / F21.max() < np.exp(np.min(np.sum((at[None, :] - ak) ** 2 / ak, 1) - np.log(F21)))
    # through the column: one walker, five cells of five target permeabilities in its one block (a rung per walker)
    w, c = np.zeros(5, np.int64), np.arange(5)
    U = np.zeros((5, 4))
    U[:, 0] = 1.0
    m, info = wr.predicted_second_moment_blocks(w, 1, c, U, at, KAP[:3], F21[:3] / F21[:3].sum(), np.zeros(5, np.int64),
                                                1.0)
    assert info["shared_node"] == 1 and info["exact_joint"] == 0 and np.isfinite(m[0])
    a_t = wr.cell_compensator(U, at, 1.0)
    a_k = np.stack([wr.cell_compensator(U, np.full(5, k), 1.0) for k in KAP[:3]])
    assert abs(m[0] / jensen(a_t, a_k, F21[:3] / F21[:3].sum()) - 1) < 1e-12


def test_zero_count_and_unsupported_rungs():
    f = np.array([0.2, 0.3, 0.5])
    at = np.array([0.4, 0.7])
    ak = np.array([[0.0, 0.0], [0.3, 0.0], [0.5, 0.9]])       # rungs 0 and 1: load 0 where the target has load
    s = wr.shared_node_split(at[None, :], ak[None, :, :])[0]
    assert np.isinf(s[0]) and np.isinf(s[1]) and np.isfinite(s[2])
    h = H(at, ak, f)
    assert np.isfinite(h) and abs(h / jensen(at, ak, f) - 1) < 1e-12 and h >= nd(at, ak, f)
    # the n = 0 term alone (a target of no crossings): every rung, s_k^0 = 1 also where s_k is infinite
    at0 = np.zeros(2)
    h0 = float(wr.poisson_shared_node_second_moment(np.zeros(1), ak.sum(1)[None, :], s[None, :], f)[0])
    assert np.isfinite(h0) and abs(h0 * np.sum(f * np.exp(-ak.sum(1))) - 1) < 1e-14
    assert abs(H(at0, ak, f) / h0 - 1) < 1e-14
    # no rung supports the target: inf
    assert H(at, ak[:2], np.array([0.4, 0.6])) == np.inf
    # a rung of load 0 everywhere in a block of four groups is dropped: no 1 / f floor, no inf
    assert np.isfinite(H(np.array([0.3, 0.2, 0.5, 0.1]), np.array([[0.0] * 4, [0.2, 0.3, 0.4, 0.2]]), np.array([0.5, 0.5])))


# ---------------------------------------------------------------------------------------------- the moved records
