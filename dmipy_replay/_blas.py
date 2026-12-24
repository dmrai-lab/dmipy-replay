"""The CPU thread count of the replay's host arithmetic: BLAS and torch at one cap (dmrai-lab/dmipy-sim#700), and the
floor that cap keeps on the one BLAS build that fails multithreaded (dmrai-lab/dmipy-sim#564).

The cap is taken from the first of: the ``n`` passed to :func:`cap_cpu_threads` and the environment variable
``DMIPY_REPLAY_CPU_THREADS``, either of which states the count outright, up or down; and, with neither, a default
that only lowers — each BLAS pool, and torch when loaded, keeps the smaller of :data:`DEFAULT_CPU_THREADS` bounded
by the host's core count and the threads it has now, so a process that asked for one core keeps one. A value that is
not a positive integer is refused by name, and so is ``DMIPY_SIM_CPU_THREADS``, which no package reads. Uncapped,
OpenBLAS takes one thread per core and spin-waits on a path of many small LAPACK calls: on a 72-core host a 23 s pose
response ran 300-2200 s.

The pose expansion applies the cap when it runs, and ``import dmipy_sim`` applies it; :func:`cap_cpu_threads` called
later re-applies it with a stated count. Importing this module loads nothing: numpy's BLAS, scipy's and threadpoolctl
(the ``pose`` extra) are loaded when the cap is applied, and torch is never imported here: it is capped when it is
already loaded, and again by the code that loads it. XLA's CPU client has no thread-count setting; its pool follows
the process's CPU affinity (``taskset``), which this module leaves alone.

OpenBLAS 0.3.28, as the scipy-openblas wheels ship it, fails in its multithreaded drivers on two architectures:
on aarch64 (``neoversen1`` build, Neoverse-V1 runtime core, a 72-core GH200) its LAPACK drivers never return (an
SVD of a 1455 x 1002 matrix, a symmetric eigensolve of its Gram and a column-pivoted QR: under a second on one
thread, unfinished after a minute on 64, 17 s a call at 16); on x86-64 (Haswell runtime core; scipy 1.15.3, the
last scipy for Python 3.10) scipy's L-BFGS-B segfaults from 4 threads on (dmipy-design's codesign test, 2 threads
pass). On that version, whatever its architecture, BLAS is held to :data:`SAFE_THREADS` whatever count was asked;
on every other build an explicit count holds exactly as asked.
"""
import os
import sys

ENV_VAR = "DMIPY_REPLAY_CPU_THREADS"
REFUSED_ENV_VAR = "DMIPY_SIM_CPU_THREADS"
"""A variable no package reads: the cap is :data:`ENV_VAR`'s, so a setting of this one is refused rather than ignored."""

DEFAULT_CPU_THREADS = 8
"""The ceiling of the cap when neither an argument nor :data:`ENV_VAR` states one, bounded by :func:`usable_cpus`:
a default application lowers each pool to the smaller of this and what the pool has now."""


def usable_cpus():
    """The CPUs this process may run on: its CPU affinity where the platform states one (a container, a cgroup cpuset
    or ``taskset`` narrows it), else ``os.cpu_count()``. On a CI runner pinned to 4 CPUs on a 12-CPU host,
    two 8-thread spin-waiting BLAS pools ran a LAPACK-heavy test 16x slower."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return os.cpu_count() or DEFAULT_CPU_THREADS

FAULTY_BUILD = dict(internal_api="openblas", version="0.3.28")
"""The BLAS build of #564 and of the L-BFGS-B segfault: OpenBLAS 0.3.28, on any architecture."""

SAFE_THREADS = 2
"""The threads BLAS keeps on that build: the x86-64 segfault begins at 4 threads, the aarch64 stall at 16."""

_threads = None          # the cap in force; None until the first application
_default_ceiling = None  # the ceiling of a default cap in force; None when the cap was stated
_torch_applied = None    # the count torch was last set to


def cpu_threads(n=None):
    """The stated CPU thread cap: ``n`` if given, else ``DMIPY_REPLAY_CPU_THREADS``, else
    ``min(DEFAULT_CPU_THREADS, usable_cpus())`` — with neither stated, the ceiling a default application only
    lowers from. Refuses a value that is not a positive integer, and a setting of :data:`REFUSED_ENV_VAR`."""
    if n is None:
        if REFUSED_ENV_VAR in os.environ:
            raise ValueError(f"{REFUSED_ENV_VAR} is set, and no package reads it: the CPU thread cap is {ENV_VAR}")
        raw = os.environ.get(ENV_VAR)
        if raw is None:
            return min(DEFAULT_CPU_THREADS, usable_cpus())
        src, val = f"{ENV_VAR}={raw!r}", raw.strip()
        try:
            n = int(val)
        except ValueError:
            n = 0
        if str(n) != val:
            n = 0
    else:
        src, val = f"n={n!r}", n
        if isinstance(n, bool) or not isinstance(n, int):
            n = 0
    if n <= 0:
        raise ValueError(f"{src} must be a positive integer.")
    return n


def _load_blas():
    """numpy's BLAS and scipy's own OpenBLAS copy, loaded so that threadpoolctl sees them; threadpoolctl itself."""
    import numpy  # noqa: F401
    try:
        import scipy.linalg  # noqa: F401
    except ImportError:                                      # no scipy: numpy's BLAS is the one to cap
        pass
    try:
        import threadpoolctl
    except ImportError as exc:
        raise ImportError("the CPU thread cap needs threadpoolctl: pip install 'dmipy-replay[pose]'") from exc
    return threadpoolctl


def _is_faulty(pool):
    """Whether one loaded pool is the build of :data:`FAULTY_BUILD`."""
    sig = FAULTY_BUILD
    return pool.get("internal_api") == sig["internal_api"] and pool.get("version") == sig["version"]


def _affected():
    """The loaded BLAS pools of :data:`FAULTY_BUILD`, whatever their current thread count: a pool already held to
    :data:`SAFE_THREADS` stays one, so that applying the cap again never raises it back."""
    threadpoolctl = _load_blas()
    return [p for p in threadpoolctl.threadpool_info() if p.get("user_api") == "blas" and _is_faulty(p)]


def _cap_blas(n):
    threadpoolctl = _load_blas()
    threadpoolctl.threadpool_limits(limits=min(n, SAFE_THREADS) if _affected() else n, user_api="blas")


def _cap_torch(n):
    global _torch_applied
    torch = sys.modules.get("torch")
    if torch is not None and _torch_applied != n:
        torch.set_num_threads(n)
        _torch_applied = n


def _pool_limit(pool, count):
    """One pool's entry for threadpoolctl's list form: the ``prefix`` keys it on every supported version, and the
    ``filepath``, when the pool states one, keys it to this pool alone on the versions that read it."""
    prefix = pool.get("prefix")
    if not prefix:
        raise ValueError(f"a loaded BLAS pool states no filename prefix to limit it by: {pool}")
    limit = {"prefix": prefix, "num_threads": count}
    filepath = pool.get("filepath")
    if filepath:
        limit["filepath"] = filepath
    return limit


def _lower_blas(default):
    """Lower each loaded BLAS pool to the smaller of ``default`` and what it has now — a default cap only lowers,
    it never raises a pool — and to :data:`SAFE_THREADS` while the faulty build is loaded. Returns the count each
    pool was left at."""
    threadpoolctl = _load_blas()
    pools = [p for p in threadpoolctl.threadpool_info() if p.get("user_api") == "blas"]
    faulty = any(_is_faulty(p) for p in pools)
    limits, counts = [], []
    for pool in pools:
        count = min(default, int(pool["num_threads"]))
        if faulty:
            count = min(count, SAFE_THREADS)
        limits.append(_pool_limit(pool, count))
        counts.append(count)
    if limits:
        threadpoolctl.threadpool_limits(limits=limits)
    return counts


def _lower_torch(default):
    """Lower torch, when it is loaded, to the smaller of ``default`` and what it has now: the count it was left
    at, or None when torch is not loaded."""
    global _torch_applied
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    current = torch.get_num_threads()
    count = min(default, current)
    if current != count:
        torch.set_num_threads(count)
    _torch_applied = count
    return count


def cap_cpu_threads(n=None):
    """Cap BLAS and torch (if loaded) and return the count in force.

    ``n``, or :data:`ENV_VAR`, states the count outright, and it holds as asked, up or down. With neither, the
    default (:func:`cpu_threads`) only lowers: each BLAS pool, and torch when loaded, keeps the smaller of the
    default and the threads it has now. The returned count is the one in force — the largest count a pool was
    left at, or the default when no pool was loaded to lower. Called with no argument once a cap is in force, it
    leaves BLAS alone, a pool loaded since included. Torch loaded since is set once to a stated cap; under
    the default it is only lowered, at every call."""
    global _threads, _default_ceiling
    if n is None and _threads is not None:
        if _default_ceiling is None:
            _cap_torch(_threads)
        else:
            _lower_torch(_default_ceiling)
        return _threads
    stated = cpu_threads(n)
    if n is None and ENV_VAR not in os.environ:
        counts = _lower_blas(stated)
        torch_count = _lower_torch(stated)
        if torch_count is not None:
            counts.append(torch_count)
        count = max(counts) if counts else stated
        _default_ceiling = stated
    else:
        _cap_blas(stated)
        _cap_torch(stated)
        count = stated
        _default_ceiling = None
    _threads = count
    return count
