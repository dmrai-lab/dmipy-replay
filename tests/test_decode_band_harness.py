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


@pytest.mark.skipif(cannot_run_blas_core() is not None, reason="the host cannot run the forced Haswell core")
def test_a_failure_message_carries_the_child_environment(tmp_path):
    """The message names the CPU counts, numpy and its bundled OpenBLAS, threadpoolctl's view and OpenBLAS's own log,
    read in a child under the forced environment."""
    case = _script(tmp_path, "import sys\nsys.exit(3)\n")
    with pytest.raises(RuntimeError) as err:
        run({"OPENBLAS_CORETYPE": "Haswell"}, tmp_path, "fields", cases=case)
    message = str(err.value)
    child = json.loads(message.split("child=", 1)[1].split("; OPENBLAS_VERBOSE=2", 1)[0])
    assert child["cpu_count"] == os.cpu_count() and child["affinity_cpus"] == len(os.sched_getaffinity(0))
    assert child["numpy"] == np.__version__
    assert {"name", "version", "openblas configuration"} <= set(child["numpy_blas"])
    pool = child["threadpoolctl"]["pools"][0]
    assert child["threadpoolctl"]["version"] and pool["num_threads"] == 1 and pool["architecture"] == "Haswell"
    assert pool["version"] and "DYNAMIC_ARCH" in pool["config"]
    assert "OPENBLAS_VERBOSE=2 stderr='Core: Haswell'" in message


@pytest.mark.skipif(cannot_run_blas_core() is not None, reason="the host cannot run the forced Haswell core")
def test_the_child_view_follows_the_forced_environment(tmp_path):
    """It is read under the failed run's environment, not the parent's."""
    child = matrix.probe_child({**matrix.os.environ, "OPENBLAS_CORETYPE": "Haswell"}, tmp_path)
    assert '"architecture": "Haswell"' in child and "Core: Haswell" in child


def test_a_probe_that_cannot_run_is_reported_not_raised(tmp_path):
    assert "probe child did not run" in matrix.probe_child({}, tmp_path, python=str(tmp_path / "no-such-python"))


def test_describe_exit():
    assert describe_exit(1) == "exit code 1"
    assert describe_exit(-signal.SIGILL) == f"killed by SIGILL ({-signal.SIGILL})"


@pytest.mark.parametrize("features, expected", [
    ({"SSE2": True, "AVX2": True, "FMA3": True}, None),
    ({"SSE2": True, "AVX2": True, "FMA3": False}, "numpy detects no fma on the host CPU"),
    ({"SSE2": True}, "numpy detects no avx2, fma on the host CPU"),
    (None, None),                                   # numpy does not say: do not skip, the run decides
])
def test_the_forced_core_is_refused_by_name_where_the_flags_lack_it(features, expected):
    assert cannot_run_blas_core(features) == expected


def test_empty_cpuinfo_flags_do_not_decide_the_skip(monkeypatch):
    """A container may mask /proc/cpuinfo; numpy's own detection decides."""
    monkeypatch.setattr(matrix, "cpu_flags", lambda *a, **k: set())
    monkeypatch.setattr(matrix, "cpu_features", lambda: {"AVX2": True, "FMA3": True})
    assert cannot_run_blas_core() is None
    monkeypatch.setattr(matrix, "cpu_features", lambda: None)
    assert cannot_run_blas_core() is None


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


def test_the_real_parametrisation_runs_the_forced_cases_where_numpy_detects_avx2_and_fma(monkeypatch):
    module, reasons = _collect_forced_core_cases(monkeypatch, {"AVX2": True, "FMA3": True})
    assert set(reasons) == set(module.SETTINGS) and any("OPENBLAS_CORETYPE" in v for v in module.SETTINGS.values())
    assert all(r is None for r in reasons.values())


def test_the_real_parametrisation_skips_only_the_forced_cases_by_name_where_numpy_lacks_them(monkeypatch):
    module, reasons = _collect_forced_core_cases(monkeypatch, {"AVX2": False, "FMA3": False})
    forced = {n for n, s in module.SETTINGS.items() if "OPENBLAS_CORETYPE" in s}
    assert forced and forced != set(module.SETTINGS)
    for name, reason in reasons.items():
        if name in forced:
            assert reason.startswith(f"decode_band_blas_core_unsupported: {name}: ") and "avx2, fma" in reason
        else:
            assert reason is None


def test_cpu_flags_reads_a_cpuinfo_file(tmp_path):
    info = tmp_path / "cpuinfo"
    info.write_text("processor\t: 0\nmodel name\t: Test\nflags\t\t: fpu avx2 fma\n\nprocessor\t: 1\nflags\t: fpu\n")
    assert cpu_flags(str(info)) == {"fpu", "avx2", "fma"}
    assert cpu_flags(str(tmp_path / "absent")) is None
