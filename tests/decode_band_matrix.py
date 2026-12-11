"""Run ``decode_band_cases.py`` in a fresh process per environment setting and compare its arrays against the unset
run (a helper of ``test_decode_cross_setting_band.py``).

Every run clears the variables any setting sets, then applies its own, so a run states exactly its setting. The BLAS
thread count is held at 1 in every run: the band is measured across the BLAS core and numpy's dispatch, the thread
count being one more coordinate a custody record pins.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CASES = HERE / "decode_band_cases.py"
CLEARED = ("OPENBLAS_CORETYPE", "NPY_DISABLE_CPU_FEATURES", "NPY_ENABLE_CPU_FEATURES", "OPENBLAS_NUM_THREADS",
           "DMIPY_REPLAY_CPU_THREADS", "OPENBLAS_VERBOSE", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
PINNED = {"OPENBLAS_NUM_THREADS": "1", "DMIPY_REPLAY_CPU_THREADS": "1"}
BLAS_CORE = "Haswell"                         # OpenBLAS's AVX2 kernels in place of the host's AVX-512 ones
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
    """The three settings compared against the unset run, for numpy's dispatch list ``dispatch``."""
    off = ",".join(avx512_names(dispatch))
    return {"openblas_haswell": {"OPENBLAS_CORETYPE": BLAS_CORE},
            "numpy_dispatch_off": {"NPY_DISABLE_CPU_FEATURES": off},
            "both": {"OPENBLAS_CORETYPE": BLAS_CORE, "NPY_DISABLE_CPU_FEATURES": off}}


def run(setting, workdir, name, python=sys.executable):
    """Decode the fixtures in a fresh process under ``setting``; return ``(arrays, environment)``."""
    env = {k: v for k, v in os.environ.items() if k not in CLEARED}
    env.update(PINNED)
    env.update(setting)
    workdir = Path(workdir)
    out = workdir / f"{name}.npz"
    p = subprocess.run([python, str(CASES), str(out), str(workdir / "scratch")], env=env, cwd=str(workdir),
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode:
        raise RuntimeError(f"decode_band_run_failed: {name}: {p.stderr[-3000:]}")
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
