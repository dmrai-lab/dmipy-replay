"""The fixed-shape variance kernels (phase 1b) against the reader: each walker's log factor per design within
the bound derived for it (:func:`~dmipy_replay.replay.weights.finish_variance.variance_bounds`), the flags, and the
kernels against the reader's own Poisson forms."""
import numpy as np
import pytest

from dmipy_replay.replay.weights import finish as fin
from dmipy_replay.replay.weights import finish_variance as fv
from dmipy_replay.replay.weights import reader as wr

from test_weights_finish import _chunks, _column, _durations, _targets

U = 2.0 ** -53


def _reader_logv(column, table, durations, level):
    """The reader's ``logv`` ``(D, H, n)`` (or the log of its single-rung second moment), chunk by chunk."""
    v = wr.VFactor(column.header, table, len(durations), column.n_walkers)
    for first, chunk, ends in _chunks(column, level, durations):
        v.add(first, chunk, ends)
    with np.errstate(divide="ignore"):
        return np.log(v.second_moment)[None] if v.one_rung else v.logv


def _finish(column, targets, durations, level, kernels=None):
    """``(logv, host, bound, term error, info)`` of the fixed-shape finish over the column's chunks."""
    tables = fin.build_tables(column.header, level, targets, column._reach(durations[-1])[0])
    n = column.n_walkers
    shape = (len(tables.vdesigns), len(targets), len(durations), n)
    logv, bound, term, host = np.zeros(shape), np.zeros(shape), np.zeros(shape), np.zeros(shape, bool)
    info = {}
    for first, chunk, ends in _chunks(column, level, durations):
        st = fin.reduce_rows(chunk, ends, column.n_objects)
        ab = fin.absolute_statistics(chunk, ends, column.n_objects)
        rows = np.stack([np.bincount(chunk.walker[:e], minlength=chunk.n_walkers) for e in ends])
        sl = slice(first, first + chunk.n_walkers)
        logv[..., sl], host[..., sl], got = fv.finish_second_moments(st, tables, kernels)
        bound[..., sl], term[..., sl] = fv.variance_bounds(st, ab, tables, rows, host[..., sl])
        for key, x in got.items():
            info[key] = info.get(key, 0) + x
    return logv, host, bound, term, info


def _held(got, want, bound):
    f = np.isfinite(want)
    assert np.array_equal(f, np.isfinite(got)) and np.array_equal(got[~f], want[~f])
    assert np.all(np.abs(got[f] - want[f]) <= bound[f])


@pytest.mark.parametrize("name", ["one", "pw", "po", "pooled"])
def test_the_fixed_shape_factors_are_the_readers_within_the_derived_bound(name):
    column = _column(name)
    durations = _durations(column)
    per_object, _, tied = _targets(column, name)
    targets = [per_object, tied]                                   # injective, and one with a tie and a sealed object
    logv, host, bound, term, info = _finish(column, targets, durations, "object")
    assert term.max() < fv.MARGIN / 2                              # the routes take the same rule's decisions
    for i, t in enumerate(targets):
        _held(logv[:, i], _reader_logv(column, t, durations, "object"), bound[:, i])
    if name == "one":
        assert not host.any()
        return
    assert not host.all()
    kinds = [v.kind for v in fin.build_tables(column.header, "object", targets, column._reach(durations[-1])[0]).vdesigns]
    if "walker_object" in kinds:
        assert info["object_flagged"] < info["object"]
    if "walker" in kinds:
        assert info["ties"] > 0 and info["joint2"] + info["joint3"] > 0 and info["shared"] > 0
        assert host[kinds.index("walker"), 1].any()               # the tied target's walkers are the reader's own


def test_the_jitted_kernels_are_held_to_the_same_bound():
    pytest.importorskip("jax")
    column = _column("pooled")
    durations = _durations(column)
    targets = _targets(column, "pooled")[:1]
    logv, host, bound, term, info = _finish(column, targets, durations, "object", fv.JaxKernels())
    _held(logv[:, 0], _reader_logv(column, targets[0], durations, "object"), bound[:, 0])
    assert not host.all()


def _loads(rng, R, d, K, scale):
    a_k = scale * rng.uniform(0.2, 1.0, (R, d, 1)) * np.geomspace(0.05, 2.0, K)[None, None, :]
    a_t = scale * rng.uniform(0.1, 1.5, (1, R, d))
    f = rng.uniform(0.5, 1.5, K)
    return a_t, a_k, f / f.sum()


def _term_bound(a_t, a_k, f, L, cells):
    """Items 2 and 3 of :func:`variance_bounds` for loads that are the same numbers in both routes."""
    S = sum(fv._eval_sum(a_t[..., g], L) + np.maximum(fv._eval_sum(a_k[:, g].max(-1), L), fv._eval_sum(a_k[:, g].min(-1), L))
            for g in range(a_k.shape[1]))
    return 16 * U * (S + np.abs(np.log(f)).max() + len(f) + a_k.shape[1] * L) + 2 * (cells - 1) * U


def test_the_one_group_kernel_is_the_readers_sum_or_flags():
    rng = np.random.default_rng(814)
    a_t, a_k, f = _loads(rng, 40, 1, 7, 3.0)
    a_t[0, :5, 0] *= 40.0                                           # sums the reader takes beyond 64 counts
    logH, flag = fv.NumpyKernels().one(a_t[..., 0], a_k[:, 0], np.log(f))
    want = np.log(wr.poisson_mixture_second_moment(a_t[0, :, 0], a_k[:, 0], f))
    assert flag[0, :5].all() and not flag[0, 5:].any()
    assert np.all(np.abs(logH[0, 5:] - want[5:]) <= _term_bound(a_t[0], a_k, f, fv.L_ONE, fv.L_ONE)[5:])
    big = a_k[:, 0] * (2 * fv.LOAD_MAX / a_k[:, 0].max())
    assert fv.NumpyKernels().one(a_t[..., 0], big, np.log(f))[1].any()


@pytest.mark.parametrize("d", [2, 3])
def test_the_joint_kernel_is_the_readers_sum_on_the_readers_grid_or_flags(d):
    rng = np.random.default_rng(d)
    a_t, a_k, f = _loads(rng, 24, d, 5, 1.0)
    a_t[0, 8:16] *= 4.0                                             # converge at a later side
    a_k[8:16] *= 4.0
    a_t[0, 16:] *= 60.0                                             # beyond the kernel's last side
    a_k[16:] *= 60.0
    logH, flag = fv.NumpyKernels().joint(a_t, a_k, np.log(f))
    with np.errstate(divide="ignore", invalid="ignore"):
        want = np.log(wr.poisson_mixture_second_moment_nd(a_t[0], np.swapaxes(a_k, 1, 2), f))
    kept = ~flag[0]
    assert kept[:8].all() and flag[0, 16:].any() and kept.sum() > 8        # small loads summed, the largest flagged
    assert not np.isnan(want[kept]).any()                                 # what the reader leaves to the form (3) is flagged
    L = fv.L_JOINT[d][-1]
    assert np.all(np.abs(logH[0] - want)[kept] <= _term_bound(a_t[0], a_k, f, L, L ** d)[kept])


def test_the_shared_node_kernel_is_the_readers_sum_or_flags():
    rng = np.random.default_rng(3)
    R, G, K = 30, 5, 6
    a_k = rng.uniform(0.2, 1.0, (R, G, 1)) * np.geomspace(0.05, 1.5, K)[None, None, :]
    a_t = rng.uniform(0.05, 0.8, (R, G))
    f = rng.uniform(0.5, 1.5, K)
    f /= f.sum()
    At, Lk = a_t.sum(1), a_k.sum(1)
    Tk = np.sum(a_t[:, :, None] ** 2 / a_k, 1)
    miss = np.zeros((1, R, K), bool)
    logH, flag = fv.NumpyKernels().shared(At[None], Lk, Tk[None], miss, np.log(f))
    want = np.log(wr.poisson_shared_node_second_moment(At, Lk, Tk * Lk / At[:, None] ** 2, f))
    assert not flag.any()
    x = Lk * Tk * Lk / At[:, None] ** 2
    S = fv._eval_sum(At, 64) + np.maximum(fv._eval_sum(Lk.max(1), 64), fv._eval_sum(Lk.min(1), 64)) \
        + np.maximum(fv._eval_sum(x.max(1), 64), fv._eval_sum(x.min(1), 64))
    assert np.all(np.abs(logH[0] - want) <= 16 * U * (S + np.abs(np.log(f)).max() + K + 64) + 2 * 63 * U)
    # a target of no load, and a rung with no load where the target has one, are not the kernel's to sum
    assert fv.NumpyKernels().shared(0.0 * At[None], Lk, 0.0 * Tk[None], miss, np.log(f))[1].all()


def test_a_rule_within_the_margin_of_its_threshold_is_not_settled():
    L = fv.L_ONE
    base = -0.9 * np.arange(L, dtype=np.float64)
    assert fv._sum_one(np, base[None])[1][0]                         # far below the threshold and falling
    term = base.copy()
    term[-2] = np.log(1e-13) + 1.0
    for off, settled in ((-1e-3, True), (-1e-8, False), (1e-8, False), (1e-3, False)):
        term[-1] = np.log(1e-13) + off
        assert bool(fv._sum_one(np, term[None])[1][0]) is settled
    term[-1] = np.log(1e-13) - 5.0
    term[-2] = term[-1] + 1e-8                                       # falling by less than the margin: not settled
    assert not fv._sum_one(np, term[None])[1][0]
