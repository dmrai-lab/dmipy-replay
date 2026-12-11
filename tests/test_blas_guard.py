"""The CPU thread cap (dmipy_replay._blas, dmrai-lab/dmipy-sim#700) and its floor on the one BLAS build that hangs
(dmrai-lab/dmipy-sim#564, and the x86-64 segfault of the same OpenBLAS version): the cap is applied from the environment
and readable through threadpoolctl, an explicit setting wins over the environment variable and the default, a bad
value and the variable no package reads are refused by name, the faulty build never runs above its floor whatever was
asked, and importing the package applies nothing."""
import os
import subprocess
import sys

import pytest

threadpoolctl = pytest.importorskip("threadpoolctl")

from dmipy_replay import _blas  # noqa: E402


def _pool(**kw):
    p = dict(user_api="blas", internal_api="openblas", version="0.3.28", architecture="neoversev1", num_threads=64)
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
