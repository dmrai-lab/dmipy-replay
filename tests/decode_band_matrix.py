"""Run ``decode_band_cases.py`` in a fresh process per environment setting and compare its arrays against the unset
run (a helper of ``test_decode_cross_setting_band.py``).

Every run clears the variables any setting sets, then applies its own, so a run states exactly its setting. The BLAS
thread count is held at 1 in every run: the band is measured across the BLAS core and numpy's dispatch, the thread
count being one more coordinate a custody record pins.
"""
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CASES = HERE / "decode_band_cases.py"
CLEARED = ("OPENBLAS_CORETYPE", "NPY_DISABLE_CPU_FEATURES", "NPY_ENABLE_CPU_FEATURES", "OPENBLAS_NUM_THREADS",
           "DMIPY_REPLAY_CPU_THREADS", "OPENBLAS_VERBOSE", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
PINNED = {"OPENBLAS_NUM_THREADS": "1", "DMIPY_REPLAY_CPU_THREADS": "1"}
#: The OpenBLAS cores forced in place of the host's own, each with the numpy feature names it needs (what numpy
#: detects, name -> key). Each is a kernel path other than the host's AVX-512 one. ``Haswell`` is not among them:
#: forcing it crashed (SIGSEGV) in CI on AVX-512 AMD hosts (EPYC 9V74, 9V45) with numpy's bundled OpenBLAS, and
#: nothing upstream says it is fixed. ``Nehalem`` (SSE4.2) and ``Sandybridge`` (AVX) are older than every runner CPU.
BLAS_CORES = {"Nehalem": (("sse4.2", "SSE42"),), "Sandybridge": (("avx", "AVX"),)}
#: numpy >= 2.4 groups AVX512F/CD/SKX into X86_V4 and refuses the old names (an ImportWarning, nothing disabled)
GROUPED = ("X86_V4", "AVX512_ICL", "AVX512_SPR")
LEGACY = ("AVX512F", "AVX512CD", "AVX512_SKX")


def avx512_names(dispatch):
    """The AVX-512 dispatch targets to disable, in the names the installed numpy itself accepts (its
    ``__cpu_dispatch__``): ``X86_V4,AVX512_ICL,AVX512_SPR`` from numpy 2.4, the legacy ``AVX512*`` list before."""
    if "X86_V4" in dispatch:
        return [t for t in GROUPED if t in dispatch]
    return [t for t in dispatch if t.startswith("AVX512")] or list(LEGACY)


def settings(dispatch):
    """The settings compared against the unset run, for numpy's dispatch list ``dispatch``."""
    off = ",".join(avx512_names(dispatch))
    out = {f"openblas_{core.lower()}": {"OPENBLAS_CORETYPE": core} for core in BLAS_CORES}
    out["numpy_dispatch_off"] = {"NPY_DISABLE_CPU_FEATURES": off}
    out["both"] = {"OPENBLAS_CORETYPE": next(iter(BLAS_CORES)), "NPY_DISABLE_CPU_FEATURES": off}
    return out


def cpu_flags(cpuinfo="/proc/cpuinfo"):
    """Diagnostics only (a failure message): the CPU flags of the host's first logical CPU (a set), or ``None`` where the host does not list them (not Linux)."""
    try:
        with open(cpuinfo) as f:
            for line in f:
                if line.split(":")[0].strip() in ("flags", "Features"):
                    return set(line.split(":", 1)[1].split())
    except OSError:
        return None
    return None


def cpu_features():
    """The CPU features numpy itself detected (its ``__cpu_features__`` mapping, name -> bool), or ``None`` where this
    numpy does not expose it. These are what a forced OpenBLAS core depends on, not the host's ``/proc/cpuinfo``,
    which a container may empty or filter while numpy still sees the CPU."""
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as features
    except ImportError:
        try:
            from numpy.core._multiarray_umath import __cpu_features__ as features      # numpy < 2
        except ImportError:
            return None
    return dict(features)


def dispatch_targets():
    """``(all, enabled)``: numpy's dispatch targets and those this CPU enables."""
    try:
        from numpy._core._multiarray_umath import __cpu_dispatch__ as dispatch, __cpu_features__ as feats
    except ImportError:                                                     # numpy < 2
        from numpy.core._multiarray_umath import __cpu_dispatch__ as dispatch, __cpu_features__ as feats
    return list(dispatch), [t for t in dispatch if feats.get(t)]


_HOST = object()


def cannot_run_blas_core(core, features=_HOST):
    """Why this host cannot run OpenBLAS's forced ``core`` (one of ``BLAS_CORES``: it needs the CPU features listed
    there, as numpy names them), or ``None`` when it can, or when numpy does not say (then the run itself decides)."""
    features = cpu_features() if features is _HOST else features
    if features is None:
        return None
    missing = [name for name, key in BLAS_CORES[core] if not features.get(key)]
    return f"numpy detects no {', '.join(missing)} on the host CPU" if missing else None


def case_cores(setting):
    """The cores a case may force: the one it names, or (``both``, which names the first only as a default) any."""
    core = setting.get("OPENBLAS_CORETYPE")
    return [] if core is None else list(BLAS_CORES) if "NPY_DISABLE_CPU_FEATURES" in setting else [core]


def resolve_setting(name, setting, default_core, features=_HOST):
    """``(setting, reason)`` for case ``name`` on a host whose unset OpenBLAS default is ``default_core`` (what the
    unset child reports). A case forcing a core equal to the default switches nothing, so it is skipped by name
    (``reason``); the combined case picks another core the host can run instead, and is skipped only if none exists."""
    core = setting.get("OPENBLAS_CORETYPE")
    if core is not None and "NPY_DISABLE_CPU_FEATURES" in setting:          # the combined case: any core the host can run
        core = next((c for c in BLAS_CORES if c != default_core and not cannot_run_blas_core(c, features)), None)
        if core is None:                                                    # never force a core the host cannot run
            return setting, (f"decode_band_no_alternate_core: {name}: no OpenBLAS core other than this host's default "
                             f"({default_core}) is runnable here")
        setting = {**setting, "OPENBLAS_CORETYPE": core}
    if core is None or core != default_core:
        return setting, None
    return setting, (f"decode_band_default_core: {name}: OPENBLAS_CORETYPE={core} is this host's own OpenBLAS default "
                     f"core, so forcing it switches nothing")


def describe_exit(returncode):
    """``exit code N`` or, for a process a signal ended (a negative return code), ``killed by signal SIGSEGV (-11)``."""
    if returncode < 0:
        try:
            name = signal.Signals(-returncode).name
        except ValueError:
            name = f"signal {-returncode}"
        return f"killed by {name} ({returncode})"
    return f"exit code {returncode}"


def host_summary():
    """The host's CPU model and the flags that decide the kernels in play, for a failure message."""
    model, flags = "unknown", cpu_flags()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    shown = "unlisted" if flags is None else ",".join(sorted(f for f in flags if f.startswith(("avx", "fma"))))
    feats = cpu_features()
    seen = "unknown" if feats is None else ",".join(k for k in ("AVX2", "FMA3") if feats.get(k)) or "none"
    return f"cpu={model!r} cpuinfo_flags={shown} numpy_detects={seen}"


#: Run in a child under the same environment as the failed run (diagnostics only: ``probe_child``). Every read is
#: guarded, so one missing piece is reported by name instead of hiding the rest.
PROBE = r"""
import ctypes, json, os, sys
out = {"cpu_count": os.cpu_count()}
try:
    out["affinity_cpus"] = len(os.sched_getaffinity(0))
except AttributeError:
    out["affinity_cpus"] = "unavailable (no os.sched_getaffinity on this platform)"
import numpy as np
out["numpy"] = np.__version__
try:
    cfg = np.show_config(mode="dicts")
    blas = cfg.get("Build Dependencies", {}).get("blas", {})
    out["numpy_blas"] = {k: blas.get(k) for k in ("name", "version", "openblas configuration")}
except Exception as exc:
    out["numpy_blas"] = f"unavailable ({type(exc).__name__}: {exc})"
try:
    import threadpoolctl
except ImportError:
    out["threadpoolctl"] = "not importable"
else:
    pools = []
    for p in threadpoolctl.threadpool_info():
        pool = {k: p.get(k) for k in ("internal_api", "version", "architecture", "num_threads")}
        if p.get("internal_api") == "openblas":
            try:
                lib = ctypes.CDLL(p["filepath"])
                # numpy's bundled build prefixes its symbols (scipy_openblas_ / openblas_ ... 64_)
                names = ("openblas_get_config", "openblas_get_config64_", "scipy_openblas_get_config",
                         "scipy_openblas_get_config64_")
                get = next(getattr(lib, n) for n in names if hasattr(lib, n))
                get.restype = ctypes.c_char_p
                pool["config"] = get().decode()
            except Exception as exc:
                pool["config"] = f"unavailable ({type(exc).__name__}: {exc})"
        pools.append(pool)
    out["threadpoolctl"] = {"version": threadpoolctl.__version__, "pools": pools}
print(json.dumps(out))
"""


def probe_child(env, workdir, python=sys.executable):
    """What the forced environment looks like from inside a fresh child (CPU counts, numpy, its bundled OpenBLAS, and
    threadpoolctl's view), plus that child's ``OPENBLAS_VERBOSE=2`` output (OpenBLAS prints the core it picked on
    load). Run only after a failure, with the failed run's environment; it never raises."""
    try:
        p = subprocess.run([python, "-X", "faulthandler", "-I", "-c", PROBE], env={**env, "OPENBLAS_VERBOSE": "2"},
                           cwd=str(workdir), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"probe child did not run ({type(exc).__name__}: {exc})"
    if p.returncode:
        return f"probe child failed: {describe_exit(p.returncode)}; stderr tail={p.stderr[-1000:]!r}"
    return f"{p.stdout.strip()}; OPENBLAS_VERBOSE=2 stderr={p.stderr.strip()[-1000:]!r}"


def run(setting, workdir, name, python=sys.executable, cases=CASES):
    """Decode the fixtures in a fresh process under ``setting``; return ``(arrays, environment)``."""
    env = {k: v for k, v in os.environ.items() if k not in CLEARED}
    env.update(PINNED)
    env.update(setting)
    workdir = Path(workdir)
    out = workdir / f"{name}.npz"
    # faulthandler: a crash in native code (SIGSEGV, SIGILL, SIGBUS, SIGABRT) leaves a traceback on stderr, not nothing
    p = subprocess.run([python, "-X", "faulthandler", str(cases), str(out), str(workdir / "scratch")], env=env,
                       cwd=str(workdir), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode:
        raise RuntimeError(f"decode_band_run_failed: {name}: {describe_exit(p.returncode)}; "
                           f"{host_summary()}; setting={setting}; child={probe_child(env, workdir, python)}; stdout tail={p.stdout[-500:]!r}; "
                           f"stderr tail={p.stderr[-3000:]!r}")
    with np.load(out) as z:
        arrays = {k: z[k] for k in z.files}
    env_meta = json.loads(bytes(arrays.pop("_meta/env")).decode())
    return arrays, env_meta


def array_class(key):
    """``served`` for a value the user is handed, ``log_w`` for the log-weights, else ``other``."""
    parts = key.split("/")
    if "served" in parts:
        return "served"
    return "log_w" if parts[-1] == "log_w" else "other"


def abs_shift(x, y):
    """The largest absolute difference between two float arrays (the real and imaginary parts apart). Non-finite
    entries must sit at the same places with the same values; a difference there is ``inf``."""
    x, y = np.asarray(x), np.asarray(y)
    if x.shape != y.shape or x.dtype != y.dtype:
        return np.inf
    if x.dtype.kind not in "fc":
        return 0.0 if np.array_equal(x, y) else np.inf
    if x.dtype.kind == "c":
        return max(abs_shift(x.real, y.real), abs_shift(x.imag, y.imag))
    fx, fy = np.isfinite(x), np.isfinite(y)
    if not np.array_equal(fx, fy) or not np.array_equal(x[~fx], y[~fy], equal_nan=True):
        return np.inf
    return float(np.max(np.abs(x[fx] - y[fy]), initial=0.0))
