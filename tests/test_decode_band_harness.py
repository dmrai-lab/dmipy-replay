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


TARGETS = ["SSE42", "AVX2", "X86_V4"]                       # a fixed dispatch list, so the tests do not follow the host
SKYLAKEX = "SkylakeX"                                       # a default core no forced case equals


def _load_band(monkeypatch, features, avx512):
    """A fresh copy of the real band module with numpy reporting ``features`` and (``avx512``) an enabled AVX-512 target."""
    monkeypatch.setattr(matrix, "cpu_features", lambda: features)
    monkeypatch.setattr(matrix, "dispatch_targets", lambda: (TARGETS, TARGETS if avx512 else TARGETS[:2]))
    spec = importlib.util.spec_from_file_location("_band_under_test", HERE / "test_decode_cross_setting_band.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _collect_forced_core_cases(monkeypatch, features, avx512=True):
    """Per case name, the reason the real collected ``skipif`` marks give (``None`` where the case would run)."""
    module = _load_band(monkeypatch, features, avx512)
    marks = [m for m in module.test_the_decode_moves_within_the_stated_band.pytestmark if m.name == "parametrize"]
    assert len(marks) == 1
    reasons = {}
    for param in marks[0].args[1]:
        skips = [m for m in param.marks if m.name == "skipif" and m.args[0]]
        reasons[param.values[0]] = skips[0].kwargs["reason"] if skips else None
    return module, reasons


def _skipped(reasons):
    return {n: r.split(":")[0] for n, r in reasons.items() if r}


def test_the_real_parametrisation_runs_every_case_where_numpy_detects_the_features(monkeypatch):
    module, reasons = _collect_forced_core_cases(monkeypatch, {"SSE42": True, "AVX": True})
    assert set(reasons) == set(module.SETTINGS) == {"openblas_nehalem", "openblas_sandybridge", "numpy_dispatch_off", "both"}
    assert _skipped(reasons) == {}
    _, no512 = _collect_forced_core_cases(monkeypatch, {"SSE42": True, "AVX": True}, avx512=False)
    assert _skipped(no512) == {"numpy_dispatch_off": "decode_band_no_avx512", "both": "decode_band_no_avx512"}


def test_the_real_parametrisation_skips_only_the_forced_cases_by_name_where_numpy_lacks_them(monkeypatch):
    """The missing-Nehalem path: every marked case is accounted for, the combined one included (it falls back to
    Sandybridge where there is AVX-512 to disable, and is skipped by name where there is not)."""
    features = {"SSE42": False, "AVX": True}
    _, reasons = _collect_forced_core_cases(monkeypatch, features)
    assert _skipped(reasons) == {"openblas_nehalem": "decode_band_blas_core_unsupported"}
    assert reasons["openblas_nehalem"].startswith("decode_band_blas_core_unsupported: openblas_nehalem: ")
    assert "no sse4.2 on the host CPU" in reasons["openblas_nehalem"]
    _, reasons = _collect_forced_core_cases(monkeypatch, features, avx512=False)
    assert _skipped(reasons) == {"openblas_nehalem": "decode_band_blas_core_unsupported",
                                 "numpy_dispatch_off": "decode_band_no_avx512", "both": "decode_band_no_avx512"}


def test_a_host_lacking_avx_skips_sandybridge_by_name_and_the_complete_skip_map_is_exact(monkeypatch):
    _, reasons = _collect_forced_core_cases(monkeypatch, {"SSE42": True, "AVX": False})
    assert _skipped(reasons) == {"openblas_sandybridge": "decode_band_blas_core_unsupported"}
    assert "no avx " in reasons["openblas_sandybridge"] + " "
    _, reasons = _collect_forced_core_cases(monkeypatch, {"SSE42": False, "AVX": False})
    assert _skipped(reasons) == {"openblas_nehalem": "decode_band_blas_core_unsupported",
                                 "openblas_sandybridge": "decode_band_blas_core_unsupported",
                                 "both": "decode_band_blas_core_unsupported"}


# --- the coverage contract, through a real pytest session -------------------------------------------------------------

pytest_plugins = ["pytester"]

INNER = """
import sys
import numpy as np
import pytest
import decode_band_matrix as matrix
from decode_band_matrix import cpu_features
import importlib.util
spec = importlib.util.spec_from_file_location("_band_inner", {band!r})
band = importlib.util.module_from_spec(spec)
spec.loader.exec_module(band)
DEFAULT = {default!r}

def fake_run(setting, workdir, name, **kw):
    # what a child would report: the forced core (else the default) and the enabled dispatch targets
    enabled = [t for t in band.ENABLED if t not in band.DISPATCH or "NPY_DISABLE_CPU_FEATURES" not in setting
               or not (t == "X86_V4" or t.startswith("AVX512"))]
    env = dict(enabled=enabled, blas=[dict(internal_api="openblas", num_threads=1,
                                           architecture=setting.get("OPENBLAS_CORETYPE", DEFAULT))])
    return dict(x=np.zeros(3)), env

band.run = fake_run
unset, workdir = band.unset, band.workdir
test_the_decode_moves_within_the_stated_band = band.test_the_decode_moves_within_the_stated_band
"""


def _session(pytester, monkeypatch, features, avx512, default=SKYLAKEX, *args):
    """Run the REAL band test (real marks, real body, real coverage hook) in an inner pytest session, with the
    child process replaced by a fake that reports what a child on such a host would."""
    _load_band(monkeypatch, features, avx512)                 # leaves the injected host in place for the inner session
    pytester.syspathinsert(str(HERE))
    pytester.makeini("[pytest]\nmarkers = decode_band\n")
    pytester.makeconftest("from decode_band_coverage import Coverage\n"
                          "def pytest_configure(config):\n    config.pluginmanager.register(Coverage(), 'cov')\n")
    band = HERE / "test_decode_cross_setting_band.py"
    pytester.makepyfile(test_inner=INNER.format(band=str(band), default=default))
    report = [] if "no:terminal" in args else ["-rs"]          # -rs belongs to the terminal reporter
    return pytester.runpytest_inprocess(*report, "-p", "no:cacheprovider", *args)


FULL = {"SSE42": True, "AVX": True}


@pytest.mark.parametrize("features, avx512, ran", [
    (FULL, True, 4),                                  # AVX-512 and both cores: four comparisons
    (FULL, False, 2),                                 # two comparisons: both forced cores, nothing to disable
    ({"SSE42": True, "AVX": False}, False, 1),        # one comparison: Nehalem alone
    ({"SSE42": False, "AVX": False}, False, 0),       # none: the zero-coverage host, formerly "16 passed, 6 skipped", exit 0
])
def test_a_session_fails_where_the_band_ran_fewer_comparisons_than_the_contract(pytester, monkeypatch, features, avx512, ran):
    result = _session(pytester, monkeypatch, features, avx512)
    result.assert_outcomes(passed=ran, skipped=4 - ran)
    if ran >= 2:
        assert result.ret == 0
        result.stdout.fnmatch_lines([f"decode band: {ran} comparison(s) ran, contract >= 2"])
    else:
        assert result.ret == 1
        result.stdout.fnmatch_lines([f"decode_band_coverage: the decode band ran {ran} comparison(s), the contract is at least 2*"])


def test_a_host_whose_default_core_is_nehalem_skips_that_forced_case_by_name_and_the_combined_one_takes_another(pytester, monkeypatch):
    result = _session(pytester, monkeypatch, FULL, True, default="Nehalem")
    result.assert_outcomes(passed=3, skipped=1)
    assert result.ret == 0
    result.stdout.fnmatch_lines(["*decode_band_default_core: openblas_nehalem: OPENBLAS_CORETYPE=Nehalem is this host's own*"])
    assert "decode_band_blas_core_not_switched" not in result.stdout.str()


def test_a_default_core_collision_that_leaves_one_comparison_fails_the_session(pytester, monkeypatch):
    result = _session(pytester, monkeypatch, FULL, False, default="Sandybridge")     # no AVX-512: only Nehalem remains
    result.assert_outcomes(passed=1, skipped=3)
    assert result.ret == 1
    result.stdout.fnmatch_lines(["*decode_band_default_core: openblas_sandybridge*"])


def test_a_partly_selected_band_is_not_held_to_the_contract(pytester, monkeypatch):
    result = _session(pytester, monkeypatch, FULL, True, SKYLAKEX, "-k", "nehalem and not both")
    result.assert_outcomes(passed=1)
    assert result.ret == 0


NODE = "test_inner.py::test_the_decode_moves_within_the_stated_band"
NO_SSE42 = {"SSE42": False, "AVX": False}


def test_a_single_selected_node_is_a_partial_selection_even_on_a_zero_comparison_host(pytester, monkeypatch):
    result = _session(pytester, monkeypatch, NO_SSE42, False, SKYLAKEX, f"{NODE}[openblas_nehalem]")
    assert result.ret == 0
    assert "the contract is at least" not in result.stdout.str()


def test_every_band_node_named_explicitly_is_the_whole_band(pytester, monkeypatch):
    nodes = [f"{NODE}[{n}]" for n in ("openblas_nehalem", "openblas_sandybridge", "numpy_dispatch_off", "both")]
    result = _session(pytester, monkeypatch, NO_SSE42, False, SKYLAKEX, *nodes)
    assert result.ret == 1
    result.stdout.fnmatch_lines(["decode_band_coverage: the decode band ran 0 comparison(s)*"])


def test_one_setting_run_twice_counts_as_one_comparison(pytester, monkeypatch):
    """Nehalem is the only runnable case here; the module plus its node under --keep-duplicates reports it twice."""
    result = _session(pytester, monkeypatch, {"SSE42": True, "AVX": False}, False, SKYLAKEX,
                      "--keep-duplicates", "test_inner.py", f"{NODE}[openblas_nehalem]")
    result.assert_outcomes(passed=2, skipped=3)
    assert result.ret == 1
    result.stdout.fnmatch_lines(["decode_band_coverage: the decode band ran 1 comparison(s)*"])


def test_the_combined_case_is_skipped_by_name_where_no_alternate_core_is_runnable(pytester, monkeypatch):
    """Default Sandybridge, AVX-512 enabled, no SSE4.2: Nehalem cannot run, so the combined case has no core to force."""
    result = _session(pytester, monkeypatch, {"SSE42": False, "AVX": True}, True, "Sandybridge")
    result.assert_outcomes(passed=1, skipped=3)             # only dispatch-off reached the comparison
    assert result.ret == 1
    out = result.stdout.str()
    assert "decode_band_no_alternate_core: both:" in out and "decode_band_blas_core_not_switched" not in out
    result.stdout.fnmatch_lines(["decode_band_coverage: the decode band ran 1 comparison(s)*"])


def test_a_shortfall_without_a_terminal_reporter_still_fails_the_session(pytester, monkeypatch):
    result = _session(pytester, monkeypatch, NO_SSE42, False, SKYLAKEX, "-p", "no:terminal")
    assert result.ret == 1
    assert "the decode band ran 0 comparison(s)" in result.stderr.str()


def test_the_resolver_never_falls_back_to_an_unsupported_core():
    from decode_band_matrix import resolve_setting, settings
    both = settings(["X86_V4"])["both"]
    setting, why = resolve_setting("both", both, "Sandybridge", features={"SSE42": False, "AVX": True})
    assert why.startswith("decode_band_no_alternate_core: both:")


def test_the_coverage_text_names_every_skip():
    from decode_band_coverage import shortfall
    assert shortfall(2, {}) is None
    text = shortfall(1, {"t::a": "decode_band_no_avx512: x", "t::b": "decode_band_default_core: y"})
    assert "ran 1 comparison(s)" in text and "t::a: decode_band_no_avx512" in text and "t::b: decode_band_default_core" in text


def test_cpu_flags_reads_a_cpuinfo_file(tmp_path):
    info = tmp_path / "cpuinfo"
    info.write_text("processor\t: 0\nmodel name\t: Test\nflags\t\t: fpu avx2 fma\n\nprocessor\t: 1\nflags\t: fpu\n")
    assert cpu_flags(str(info)) == {"fpu", "avx2", "fma"}
    assert cpu_flags(str(tmp_path / "absent")) is None
