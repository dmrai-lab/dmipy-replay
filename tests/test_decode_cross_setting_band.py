"""The reader's decode moves across CPUs only within the stated cross-CPU band.

The decode is not bit-for-bit the same on every CPU: numpy's dispatched ``exp``, ``log``, ``log1p``, ``expm1``, float
``**`` and complex ``abs``, and two OpenBLAS ``@`` products, pick per-CPU kernels (summation order is not a cause).
The stated band (README, "Plan before read") is what that moves, measured over 675 decoded arrays across OpenBLAS
core, numpy dispatch on/off and BLAS threads 1/2: ``log_w`` by at most 4.4e-16 absolute (<= 4.5e-12 of the codec
step ``delta``), a served value by at most 4.4e-16 (2**-51) absolute -- about 11 orders of magnitude below the codec step.
Bit-equality (custody) holds only within one pinned environment (numpy dispatch + BLAS core + thread count).

Each case decodes the fixtures in a fresh process -- unset; ``OPENBLAS_CORETYPE`` forced to ``Nehalem`` or to
``Sandybridge`` (kernel paths other than the host's own, and not ``Haswell``, which crashed on AVX-512 AMD hosts); numpy's
AVX-512 dispatch off (in the names the installed numpy accepts); a forced core and dispatch off together -- and asserts,
for every decoded array, that its absolute difference to the unset run lies within the stated band times ``MARGIN``. A
case first asserts its setting took effect (the dispatch targets gone, the BLAS core switched) and otherwise fails by
name: it never passes vacuously.
A case is skipped only by a named reason derived from the host: a dispatch-off case where numpy enables no AVX-512
target (nothing to disable), a forced core whose CPU features numpy does not detect, a forced core that is the host's
own OpenBLAS default (the unset child reports it; forcing it switches nothing; the combined case takes the other core).
Coverage contract: a supported host runs at least ``decode_band_coverage.MINIMUM`` (2) comparisons, and a session that
selected the whole band and ran fewer exits non-zero (``conftest.py``). A subprocess that dies is reported with its
exit code or signal.
"""
import pytest

from decode_band_matrix import abs_shift, array_class, cannot_run_blas_core, case_cores, dispatch_targets, resolve_setting, run, settings

#: the stated cross-CPU band, absolute: ``log_w``, and every served value. Every other decoded array (``bound``,
#: ``qexp``, ``delta``, the second moments) is held to the served figure, the band's widest.
STATED_BAND = {"log_w": 2.0**-51, "served": 2.0**-51}          # measured: both at most 2**-51 (numpy 2.5.5)
STATED_BAND["other"] = STATED_BAND["served"]
#: a stated margin of 4x over the measured band: a host's kernels may differ from the measuring host's by a few ulps
MARGIN = 4.0


def _avx512(targets):
    """The AVX-512-class dispatch targets among ``targets`` (``X86_V4`` and up from numpy 2.4, ``AVX512*`` before)."""
    return sorted(t for t in targets if t == "X86_V4" or t.startswith("AVX512"))


DISPATCH, ENABLED = dispatch_targets()
SETTINGS = settings(DISPATCH)

@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    return tmp_path_factory.mktemp("decode_band")


@pytest.fixture(scope="module")
def unset(workdir):
    arrays, env = run({}, workdir, "unset")
    assert env["blas"], "decode_band_no_blas: numpy reports no BLAS pool"
    return arrays, env


def _assert_took_effect(name, setting, env, base_env):
    """The setting changed what the process ran with, or the case refuses by name."""
    assert all(p["num_threads"] == 1 for p in env["blas"]), f"decode_band_threads_not_pinned: {name}: {env['blas']}"
    if "NPY_DISABLE_CPU_FEATURES" in setting:
        left = _avx512(env["enabled"])                                      # every AVX-512 target gone, not just named
        assert not left and set(env["enabled"]) < set(base_env["enabled"]), (
            f"decode_band_dispatch_not_disabled: {name}: NPY_DISABLE_CPU_FEATURES={setting['NPY_DISABLE_CPU_FEATURES']} "
            f"left {left} enabled (unset: {base_env['enabled']}, here: {env['enabled']})")
    if "OPENBLAS_CORETYPE" in setting:
        core = setting["OPENBLAS_CORETYPE"]
        base, got = base_env["blas"][0], env["blas"][0]
        assert base["internal_api"] == "openblas", f"decode_band_blas_not_openblas: {name}: {base}"
        assert got["architecture"] == core and base["architecture"] != core, (
            f"decode_band_blas_core_not_switched: {name}: unset ran {base['architecture']}, "
            f"OPENBLAS_CORETYPE={core} ran {got['architecture']}")


def _skip_reason(name):
    """The host-derived reason case ``name`` cannot run here, or ``None``. Never a blanket skip."""
    setting = SETTINGS[name]
    if "NPY_DISABLE_CPU_FEATURES" in setting and not _avx512(ENABLED):
        return (f"decode_band_no_avx512: {name}: this CPU enables none of numpy's AVX-512 targets "
                f"({_avx512(DISPATCH)}), so nothing can be disabled")
    reasons = {c: cannot_run_blas_core(c) for c in case_cores(setting)}      # the combined case needs one core only
    if reasons and all(reasons.values()):
        core, why = next(iter(reasons.items()))
        return f"decode_band_blas_core_unsupported: {name}: OPENBLAS_CORETYPE={core} cannot run here: {why}"
    return None


def _cases():
    return [pytest.param(n, marks=pytest.mark.skipif(bool(_skip_reason(n)), reason=_skip_reason(n) or "")) for n in SETTINGS]


@pytest.mark.decode_band
@pytest.mark.parametrize("name", _cases())
def test_the_decode_moves_within_the_stated_band(unset, workdir, name):
    base, base_env = unset
    setting, collision = resolve_setting(name, SETTINGS[name], base_env["blas"][0]["architecture"])
    if collision:
        pytest.skip(collision)
    got, env = run(setting, workdir, name)
    _assert_took_effect(name, setting, env, base_env)
    assert set(got) == set(base), f"{name}: arrays appeared {sorted(set(got) - set(base))[:8]} " \
                                  f"or vanished {sorted(set(base) - set(got))[:8]}"
    worst, outside = {}, []
    for key in sorted(base):
        cls = array_class(key)
        shift = abs_shift(base[key], got[key])
        worst[cls] = max(worst.get(cls, 0.0), shift)
        if not shift <= STATED_BAND[cls] * MARGIN:
            outside.append((key, shift))
    print(f"{name}: {len(base)} arrays, max |shift| by class {worst}, allowed {STATED_BAND} x {MARGIN}")
    assert not outside, (f"{name}: {len(outside)} of {len(base)} decoded arrays moved beyond the stated band x "
                         f"{MARGIN}: {outside[:10]}")
