"""The decode-band harness reports how a subprocess ended, and skips a forced BLAS core the host cannot run."""
import importlib.util
import json
import os
import signal
import textwrap
from pathlib import Path

import numpy as np
import pytest

import decode_band_matrix as matrix
from decode_band_matrix import cannot_run_blas_core, cpu_flags, describe_exit, run

HERE = Path(__file__).resolve().parent


def _script(tmp_path, body):
    path = tmp_path / "case.py"
    path.write_text(textwrap.dedent(body))
    return path


def test_a_silent_nonzero_exit_names_its_exit_code(tmp_path):
    case = _script(tmp_path, "import sys\nsys.exit(3)\n")
    with pytest.raises(RuntimeError) as err:
        run({}, tmp_path, "silent", cases=case)
    assert "decode_band_run_failed: silent: exit code 3;" in str(err.value)
    assert "cpu=" in str(err.value) and "stderr tail=''" in str(err.value)


def test_a_process_ended_by_a_signal_names_the_signal(tmp_path):
    case = _script(tmp_path, "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n")
    with pytest.raises(RuntimeError, match=r"killed by SIGKILL \(-9\)"):
        run({}, tmp_path, "killed", cases=case)


def test_a_native_crash_leaves_a_traceback(tmp_path):
    """faulthandler is on in the child, so a SIGSEGV is not an empty stderr."""
    case = _script(tmp_path, "import faulthandler\nfaulthandler._sigsegv()\n")
    with pytest.raises(RuntimeError, match=r"killed by SIGSEGV .*Fatal Python error: Segmentation fault"):
        run({}, tmp_path, "segv", cases=case)


@pytest.mark.skipif(cannot_run_blas_core("Nehalem") is not None, reason="the host cannot run the forced Nehalem core")
def test_a_failure_message_carries_the_child_environment(tmp_path):
    """The message names the CPU counts, numpy and its bundled OpenBLAS, threadpoolctl's view and OpenBLAS's own log,
    read in a child under the forced environment."""
    case = _script(tmp_path, "import sys\nsys.exit(3)\n")
    with pytest.raises(RuntimeError) as err:
        run({"OPENBLAS_CORETYPE": "Nehalem"}, tmp_path, "fields", cases=case)
    message = str(err.value)
    child = json.loads(message.split("child=", 1)[1].split("; OPENBLAS_VERBOSE=2", 1)[0])
    assert child["cpu_count"] == os.cpu_count() and child["affinity_cpus"] == len(os.sched_getaffinity(0))
    assert child["numpy"] == np.__version__
    assert {"name", "version", "openblas configuration"} <= set(child["numpy_blas"])
    pool = child["threadpoolctl"]["pools"][0]
    assert child["threadpoolctl"]["version"] and pool["num_threads"] == 1 and pool["architecture"] == "Nehalem"
    assert pool["version"] and "DYNAMIC_ARCH" in pool["config"]
    assert "OPENBLAS_VERBOSE=2 stderr='Core: Nehalem'" in message


@pytest.mark.skipif(cannot_run_blas_core("Nehalem") is not None, reason="the host cannot run the forced Nehalem core")
def test_the_child_view_follows_the_forced_environment(tmp_path):
    """It is read under the failed run's environment, not the parent's."""
    child = matrix.probe_child({**matrix.os.environ, "OPENBLAS_CORETYPE": "Nehalem"}, tmp_path)
    assert '"architecture": "Nehalem"' in child and "Core: Nehalem" in child


def test_a_probe_that_cannot_run_is_reported_not_raised(tmp_path):
    assert "probe child did not run" in matrix.probe_child({}, tmp_path, python=str(tmp_path / "no-such-python"))


def test_describe_exit():
    assert describe_exit(1) == "exit code 1"
    assert describe_exit(-signal.SIGILL) == f"killed by SIGILL ({-signal.SIGILL})"


@pytest.mark.parametrize("core, features, expected", [
    ("Nehalem", {"SSE42": True, "AVX": True}, None),
    ("Sandybridge", {"SSE42": True, "AVX": True}, None),
    ("Sandybridge", {"SSE42": True, "AVX": False}, "numpy detects no avx on the host CPU"),
    ("Nehalem", {"SSE2": True}, "numpy detects no sse4.2 on the host CPU"),
    ("Nehalem", None, None),                        # numpy does not say: do not skip, the run decides
])
def test_the_forced_core_is_refused_by_name_where_the_flags_lack_it(core, features, expected):
    assert cannot_run_blas_core(core, features) == expected


def test_haswell_is_never_forced():
    """It crashed (SIGSEGV) on AVX-512 AMD hosts; no setting may force it again."""
    assert "Haswell" not in matrix.BLAS_CORES
    assert all(s.get("OPENBLAS_CORETYPE") != "Haswell" for s in matrix.settings(["X86_V4"]).values())


def test_empty_cpuinfo_flags_do_not_decide_the_skip(monkeypatch):
    """A container may mask /proc/cpuinfo; numpy's own detection decides."""
    monkeypatch.setattr(matrix, "cpu_flags", lambda *a, **k: set())
    monkeypatch.setattr(matrix, "cpu_features", lambda: {"SSE42": True, "AVX": True})
    assert cannot_run_blas_core("Nehalem") is None
    monkeypatch.setattr(matrix, "cpu_features", lambda: None)
    assert cannot_run_blas_core("Nehalem") is None


def _collect_forced_core_cases(monkeypatch, features):
    """Load a fresh copy of the real band module with numpy reporting ``features`` and return, per case name, the
    reason its ``skipif`` marks give (``None`` where the case would run)."""
    monkeypatch.setattr(matrix, "cpu_features", lambda: features)
    spec = importlib.util.spec_from_file_location("_band_under_test", HERE / "test_decode_cross_setting_band.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    marks = [m for m in module.test_the_decode_moves_within_the_stated_band.pytestmark if m.name == "parametrize"]
    assert len(marks) == 1
    reasons = {}
    for param in marks[0].args[1]:
        skips = [m for m in param.marks if m.name == "skipif" and m.args[0]]
        reasons[param.values[0]] = skips[0].kwargs["reason"] if skips else None
    return module, reasons


def test_the_real_parametrisation_runs_every_case_where_numpy_detects_the_features(monkeypatch):
    module, reasons = _collect_forced_core_cases(monkeypatch, {"SSE42": True, "AVX": True})
    assert set(reasons) == set(module.SETTINGS)
    skipped = {n for n, r in reasons.items() if r}
    assert skipped == ({"numpy_dispatch_off", "both"} if not module._avx512(module.ENABLED) else set())


def test_a_host_lacking_a_core_skips_only_that_case_by_name(monkeypatch):
    module, reasons = _collect_forced_core_cases(monkeypatch, {"SSE42": True, "AVX": False})
    assert reasons["openblas_sandybridge"].startswith("decode_band_blas_core_unsupported: openblas_sandybridge: ")
    assert "no avx " in reasons["openblas_sandybridge"] + " "
    assert reasons["openblas_nehalem"] is None


def test_every_host_keeps_at_least_two_cases_running(monkeypatch):
    """Even a host with no AVX-512 for numpy (nothing to disable) runs both forced-core cases."""
    monkeypatch.setattr(matrix, "cpu_features", lambda: {"SSE42": True, "AVX": True})
    spec = importlib.util.spec_from_file_location("_band_noavx512", HERE / "test_decode_cross_setting_band.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ENABLED", [])              # numpy enables no AVX-512 target
    running = [n for n in module.SETTINGS if module._skip_reason(n) is None]
    assert len(running) >= 2 and {"openblas_nehalem", "openblas_sandybridge"} <= set(running)
    assert module._skip_reason("numpy_dispatch_off").startswith("decode_band_no_avx512: numpy_dispatch_off: ")


def test_cpu_flags_reads_a_cpuinfo_file(tmp_path):
    info = tmp_path / "cpuinfo"
    info.write_text("processor\t: 0\nmodel name\t: Test\nflags\t\t: fpu avx2 fma\n\nprocessor\t: 1\nflags\t: fpu\n")
    assert cpu_flags(str(info)) == {"fpu", "avx2", "fma"}
    assert cpu_flags(str(tmp_path / "absent")) is None
