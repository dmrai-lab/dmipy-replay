"""The CPU thread cap (dmipy_replay._blas, dmrai-lab/dmipy-sim#700) and its floor on the one BLAS build that hangs
(dmrai-lab/dmipy-sim#564, and the x86-64 segfault of the same OpenBLAS version): the cap is applied from the environment
and readable through threadpoolctl, an explicit setting wins over the environment variable and the default, a bad
value and the variable no package reads are refused by name, the faulty build never runs above its floor whatever was
asked, a default application lowers each pool and torch to the smaller of the default and what it has now, and
importing the package applies nothing."""
import os
import subprocess
import sys

import pytest

threadpoolctl = pytest.importorskip("threadpoolctl")

from dmipy_replay import _blas  # noqa: E402


def _pool(**kw):
    p = dict(user_api="blas", internal_api="openblas", version="0.3.28", architecture="neoversev1",
             num_threads=64, prefix="libopenblas", filepath="/usr/lib/libopenblas.so")
    p.update(kw)
    return p


def _blas_threads():
    return {int(p["num_threads"]) for p in threadpoolctl.threadpool_info() if p["user_api"] == "blas"}


def _python(code, **env):
    e = {k: v for k, v in os.environ.items() if k not in (_blas.ENV_VAR, _blas.REFUSED_ENV_VAR)}
    e.update(JAX_PLATFORMS="cpu", **env)
    r = subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


_THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
               "GOTO_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               _blas.ENV_VAR, _blas.REFUSED_ENV_VAR)


def _fresh(code, **env):
    """Run ``code`` in a fresh process with every thread-count variable cleared, then ``env`` set: the pool's
    starting count comes only from what the test states."""
    e = {k: v for k, v in os.environ.items() if k not in _THREAD_ENV}
    e.update(JAX_PLATFORMS="cpu", **env)
    r = subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


_POOLS = ("import threadpoolctl\n"
          "def pools():\n"
          "    return sorted({int(p['num_threads']) for p in threadpoolctl.threadpool_info()\n"
          "                   if p['user_api'] == 'blas'})\n")


_PROBE = ("import dmipy_replay, threadpoolctl\n"
          "dmipy_replay.cap_cpu_threads()\n"
          "print(sorted({p['num_threads'] for p in threadpoolctl.threadpool_info() if p['user_api']=='blas'}))")


def test_the_cap_applies_the_environment_variable():
    assert _python(_PROBE, **{_blas.ENV_VAR: "2"}) == "[2]"


def test_importing_the_package_applies_nothing():
    code = ("import sys, dmipy_replay\n"
            "print(dmipy_replay._blas._threads, 'threadpoolctl' in sys.modules)")
    assert _python(code, **{_blas.ENV_VAR: "2"}) == "None False"


def test_the_variable_no_package_reads_is_refused_by_name(monkeypatch):
    monkeypatch.setenv(_blas.REFUSED_ENV_VAR, "2")
    with pytest.raises(ValueError, match=_blas.REFUSED_ENV_VAR):
        _blas.cpu_threads()


def test_unset_environment_gives_the_stated_default():
    out = eval(_python(_PROBE))
    assert max(out) <= _blas.DEFAULT_CPU_THREADS


def test_an_explicit_setting_wins_over_the_environment():
    code = ("import dmipy_replay, threadpoolctl\n"
            "assert dmipy_replay.cap_cpu_threads(1) == 1\n"
            "print({p['num_threads'] for p in threadpoolctl.threadpool_info() if p['user_api']=='blas'})")
    assert _python(code, **{_blas.ENV_VAR: "3"}) == "{1}"


def test_the_cap_is_applied_and_readable_in_process():
    try:
        assert _blas.cap_cpu_threads(1) == 1
        assert _blas_threads() == {1}
    finally:
        _blas.cap_cpu_threads(_blas.cpu_threads())


@pytest.mark.parametrize("bad", [0, -1, 2.5, "3", True])
def test_a_bad_argument_is_refused_by_name(bad):
    with pytest.raises(ValueError, match="n="):
        _blas.cpu_threads(bad)


@pytest.mark.parametrize("bad", ["0", "-1", "3.5", "abc", " ", "1e3"])
def test_a_bad_environment_value_is_refused_by_name(monkeypatch, bad):
    monkeypatch.setenv(_blas.ENV_VAR, bad)
    with pytest.raises(ValueError, match=_blas.ENV_VAR):
        _blas.cpu_threads()


@pytest.mark.parametrize("pool", [_pool(version="0.3.27"), _pool(version="0.3.29", architecture="Haswell"),
                                  _pool(internal_api="mkl"), _pool(user_api="openmp")])
def test_an_unaffected_build_gets_exactly_what_was_asked(monkeypatch, pool):
    calls = []
    monkeypatch.setattr(threadpoolctl, "threadpool_info", lambda: [pool])
    monkeypatch.setattr(threadpoolctl, "threadpool_limits", lambda **k: calls.append(k))
    _blas._cap_blas(72)
    assert calls == [dict(limits=72, user_api="blas")]


@pytest.mark.parametrize("arch", ["neoversev1", "Haswell"])
@pytest.mark.parametrize("asked,held", [(72, _blas.SAFE_THREADS), (1, 1)])
def test_the_faulty_build_never_exceeds_its_floor(monkeypatch, arch, asked, held):
    calls = []
    monkeypatch.setattr(threadpoolctl, "threadpool_info", lambda: [_pool(architecture=arch)])
    monkeypatch.setattr(threadpoolctl, "threadpool_limits", lambda **k: calls.append(k))
    _blas._cap_blas(asked)
    assert calls == [dict(limits=held, user_api="blas")]


def test_reapplying_the_cap_never_raises_the_faulty_build_above_its_floor(monkeypatch):
    calls = []
    monkeypatch.setattr(threadpoolctl, "threadpool_info", lambda: [_pool(architecture="Haswell", num_threads=_blas.SAFE_THREADS)])
    monkeypatch.setattr(threadpoolctl, "threadpool_limits", lambda **k: calls.append(k))
    _blas._cap_blas(8)
    assert calls == [dict(limits=_blas.SAFE_THREADS, user_api="blas")]


def test_the_default_cap_follows_the_cpu_affinity_not_the_host(monkeypatch):
    """A CI runner pinned to 4 CPUs on a 12-CPU host gets a default cap of 4."""
    import os
    from dmipy_replay import _blas
    monkeypatch.delenv(_blas.ENV_VAR, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2, 3}, raising=False)
    assert _blas.usable_cpus() == 4
    assert _blas.cpu_threads() == 4


def test_the_default_cap_falls_back_to_the_cpu_count_without_affinity(monkeypatch):
    import os
    from dmipy_replay import _blas
    monkeypatch.delenv(_blas.ENV_VAR, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 6)
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    assert _blas.cpu_threads() == 6


def test_one_thread_asked_stays_one_through_the_import_and_the_read():
    """``OMP_NUM_THREADS=1`` on a host with many cores (the affinity is stated as 64, which is what the default
    reads): the import applies nothing and the first read — the pose expansion, through
    :func:`dmipy_replay.cap_cpu_threads` — leaves the pool at its one thread, and returns the count in force."""
    code = ("import os\n"
            "os.sched_getaffinity = lambda pid: set(range(64))\n"
            "import dmipy_replay\n" + _POOLS +
            "before = pools()\n"
            "n = dmipy_replay.cap_cpu_threads()\n"
            "print((before, pools(), n))\n")
    assert eval(_fresh(code, OMP_NUM_THREADS="1")) == ([1], [1], 1)


def test_the_variable_lowers_a_pool_above_it():
    """A pool at 4 — ``OMP_NUM_THREADS=4``, raised here so the count is the same on a host that clamps it — with
    ``DMIPY_REPLAY_CPU_THREADS=2`` comes down to 2: the variable states the count outright."""
    code = ("import dmipy_replay, threadpoolctl\n" + _POOLS +
            "threadpoolctl.threadpool_limits(limits=4, user_api='blas')\n"
            "before = pools()\n"
            "n = dmipy_replay.cap_cpu_threads()\n"
            "print((before, pools(), n))\n")
    assert eval(_fresh(code, OMP_NUM_THREADS="4", **{_blas.ENV_VAR: "2"})) == ([4], [2], 2)


_EACH_POOL = ("import dmipy_replay, threadpoolctl\n"
              "from dmipy_replay import _blas\n"
              "_blas._load_blas()\n"                    # numpy's and scipy's library, before the first count
              "def each():\n"
              "    return {p['filepath']: int(p['num_threads']) for p in threadpoolctl.threadpool_info()\n"
              "            if p['user_api'] == 'blas'}\n")


def test_the_variable_raises_a_pool_below_it():
    """Pools at 2 with ``DMIPY_REPLAY_CPU_THREADS=4`` go to where a direct limit of 4 puts them: an explicit count
    holds, up or down. With the faulty build loaded they stay at its floor."""
    code = (_EACH_POOL +
            "threadpoolctl.threadpool_limits(limits=4, user_api='blas')\n"
            "at_four = each()\n"
            "threadpoolctl.threadpool_limits(limits=2, user_api='blas')\n"
            "n = dmipy_replay.cap_cpu_threads()\n"
            "print((at_four, each(), n, bool(_blas._affected())))\n")
    at_four, after, n, faulty = eval(_fresh(code, OMP_NUM_THREADS="2", **{_blas.ENV_VAR: "4"}))
    assert at_four and n == 4
    assert after == ({path: _blas.SAFE_THREADS for path in at_four} if faulty else at_four)


def test_nothing_set_lowers_a_many_core_pool_to_the_default():
    """With no thread variable set and an affinity stated as 64, every pool is left at the smaller of the default
    and the count it had after a limit of 64 (a library may hold itself to the host's cores), or at the floor with
    the faulty build loaded; the returned count is the largest in force."""
    code = ("import os\n"
            "os.sched_getaffinity = lambda pid: set(range(64))\n" + _EACH_POOL +
            "threadpoolctl.threadpool_limits(limits=64, user_api='blas')\n"
            "before = each()\n"
            "n = dmipy_replay.cap_cpu_threads()\n"
            "print((before, each(), n, bool(_blas._affected())))\n")
    before, after, n, faulty = eval(_fresh(code))
    ceiling = _blas.SAFE_THREADS if faulty else _blas.DEFAULT_CPU_THREADS
    assert before and after == {path: min(ceiling, count) for path, count in before.items()}
    assert n == max(after.values())


def test_the_default_lowers_each_pool_to_the_smaller_of_the_default_and_its_count(monkeypatch):
    """Per pool: one below the default keeps its count, one above it comes down to the default."""
    pools = [_pool(num_threads=1, version="0.3.29", filepath="/a/libopenblas.so"),
             _pool(num_threads=64, version="0.3.29", filepath="/b/libopenblas.so")]
    calls = []
    monkeypatch.setattr(threadpoolctl, "threadpool_info", lambda: pools)
    monkeypatch.setattr(threadpoolctl, "threadpool_limits", lambda **k: calls.append(k))
    assert _blas._lower_blas(8) == [1, 8]
    assert calls == [{"limits": [{"prefix": "libopenblas", "num_threads": 1, "filepath": "/a/libopenblas.so"},
                                 {"prefix": "libopenblas", "num_threads": 8, "filepath": "/b/libopenblas.so"}]}]


@pytest.mark.parametrize("now,held", [(64, _blas.SAFE_THREADS), (1, 1)])
def test_the_default_holds_the_faulty_build_at_its_floor(monkeypatch, now, held):
    """The default lowers a faulty-build pool to the floor and never above it, and leaves a pool already below
    the floor where it is."""
    pools = [_pool(num_threads=now)]
    calls = []
    monkeypatch.setattr(threadpoolctl, "threadpool_info", lambda: pools)
    monkeypatch.setattr(threadpoolctl, "threadpool_limits", lambda **k: calls.append(k))
    assert _blas._lower_blas(8) == [held]
    assert calls == [{"limits": [{"prefix": "libopenblas", "num_threads": held,
                                  "filepath": "/usr/lib/libopenblas.so"}]}]


def test_the_default_lowers_torch_to_the_smaller_of_the_default_and_its_count(monkeypatch):
    """torch keeps the smaller of the default and what it has now, and is left alone below the default."""
    import types
    set_to = []
    fake = types.SimpleNamespace(get_num_threads=lambda: 64, set_num_threads=set_to.append)
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(_blas, "_torch_applied", None)
    assert _blas._lower_torch(8) == 8
    assert set_to == [8]
    fake.get_num_threads = lambda: 1
    assert _blas._lower_torch(8) == 1
    assert set_to == [8]


@pytest.mark.parametrize("stated,asked,held", [(None, 1, 1), (None, 16, 8), ("4", 1, 4), ("4", 16, 4)])
def test_torch_loaded_after_the_first_read_is_only_lowered_by_the_default(monkeypatch, stated, asked, held):
    """Torch arrives after the cap is in force and its user sets a count. The next read keeps a count below the
    default and lowers one above it; a stated cap holds up and down."""
    import types
    now = {"threads": asked}
    fake = types.SimpleNamespace(get_num_threads=lambda: now["threads"], set_num_threads=lambda n: now.update(threads=n))
    monkeypatch.setattr(_blas, "_threads", None)
    monkeypatch.setattr(_blas, "_default_ceiling", None)
    monkeypatch.setattr(_blas, "_torch_applied", None)
    monkeypatch.setattr(_blas, "usable_cpus", lambda: 64)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.delenv(_blas.ENV_VAR, raising=False)
    if stated is not None:
        monkeypatch.setenv(_blas.ENV_VAR, stated)
    monkeypatch.setattr(_blas, "_cap_blas", lambda n: None)
    monkeypatch.setattr(_blas, "_lower_blas", lambda n: [n])
    _blas.cap_cpu_threads()
    monkeypatch.setitem(sys.modules, "torch", fake)
    _blas.cap_cpu_threads()
    _blas.cap_cpu_threads()
    assert now["threads"] == held
