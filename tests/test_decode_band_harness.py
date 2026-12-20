"""The decode-band harness reports how a subprocess ended, and skips a forced BLAS core the host cannot run."""
import signal
import textwrap

import pytest

from decode_band_matrix import cannot_run_blas_core, cpu_flags, describe_exit, run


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


def test_describe_exit():
    assert describe_exit(1) == "exit code 1"
    assert describe_exit(-signal.SIGILL) == f"killed by SIGILL ({-signal.SIGILL})"


@pytest.mark.parametrize("flags, expected", [
    ({"sse2", "avx", "avx2", "fma"}, None),
    ({"sse2", "avx", "fma"}, "the host CPU lacks avx2"),
    ({"sse2"}, "the host CPU lacks avx2, fma"),
])
def test_the_forced_core_is_refused_by_name_where_the_flags_lack_it(flags, expected):
    assert cannot_run_blas_core(flags) == expected


def test_cpu_flags_reads_a_cpuinfo_file(tmp_path):
    info = tmp_path / "cpuinfo"
    info.write_text("processor\t: 0\nmodel name\t: Test\nflags\t\t: fpu avx2 fma\n\nprocessor\t: 1\nflags\t: fpu\n")
    assert cpu_flags(str(info)) == {"fpu", "avx2", "fma"}
    assert cpu_flags(str(tmp_path / "absent")) is None
