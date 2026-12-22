"""The Miller recurrence for the spherical Bessel functions is written once (``so3.miller_step`` and
``so3.miller_normalise``, taking the array namespace) and every backend runs it: numpy, JAX and torch are
compared with the numpy result, and the recurrence's formula is checked to appear in the package once."""
from pathlib import Path

import numpy as np
import pytest

from jax_helpers import jax_x64

pytest.importorskip("scipy")                    # the pose extra

import dmipy_replay
from dmipy_replay.replay import pose_device, so3

X = np.array([0.0, 1e-13, 0.05, 0.9, 3.14159265358979, 6.2831853, 17.5, 40.0, 250.0, 1000.0])


def test_the_recurrence_is_written_once():
    """The ``(2 l + 3) / x`` update is in ``so3.miller_step`` alone: the host, JAX and torch loops call it."""
    root = Path(dmipy_replay.__file__).parent
    hits = [str(p.relative_to(root)) for p in root.rglob("*.py") if "(2 * l + 3)" in p.read_text()]
    assert hits == ["replay/so3.py"], hits


def _numpy_step(x, L, N, c):
    xs = np.where(np.abs(x) < c.small_x, 1.0, x)
    hi, lo = np.zeros_like(xs), np.full_like(xs, c.seed)
    for l in range(N, L, -1):
        hi, lo, _, _ = so3.miller_step(np, xs, hi, lo, l, c)
    return hi, lo


def test_the_step_is_the_same_on_jax_and_torch():
    jnp = pytest.importorskip("jax.numpy")
    torch = pytest.importorskip("torch")
    c = so3.MILLER_F64
    N = so3.miller_start_order(8, X.max())
    hi_np, lo_np = _numpy_step(X, 8, N, c)
    xs = np.where(np.abs(X) < c.small_x, 1.0, X)
    # torch in float64 is the numpy step to rounding (its division and fused multiply-add differ in the last digits)
    t = torch.as_tensor(xs)
    hi, lo = torch.zeros_like(t), torch.full_like(t, c.seed)
    for l in range(N, 8, -1):
        hi, lo, _, _ = so3.miller_step(torch, t, hi, lo, l, c)
    np.testing.assert_allclose(lo.numpy(), lo_np, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(hi.numpy(), hi_np, rtol=1e-12, atol=0.0)
    # jax in float32 is the numpy step in float32 (the device kernels' constants)
    c32 = so3.MILLER_F32
    x32 = xs.astype(np.float32)
    hi_n, lo_n = np.zeros_like(x32), np.full_like(x32, c32.seed)
    jh, jl = jnp.zeros_like(x32), jnp.full_like(x32, c32.seed)
    for l in range(N, 8, -1):
        hi_n, lo_n, _, _ = so3.miller_step(np, x32, hi_n, lo_n, l, c32)
        jh, jl, _, _ = so3.miller_step(jnp, jnp.asarray(x32), jh, jl, l, c32)
    np.testing.assert_allclose(np.asarray(jl), lo_n, rtol=1e-5, atol=0.0)


@pytest.mark.parametrize("L", [0, 1, 6, 16])
def test_the_jax_kernel_is_the_numpy_recurrence(L):
    pytest.importorskip("jax")
    ref = so3.spherical_jn_all(L, X)
    got = pose_device.spherical_jn_all(L, X, device="jax")
    assert np.abs(got - ref).max() <= 3e-6, np.abs(got - ref).max()
    # and the host route is the numpy one, bit for bit
    np.testing.assert_array_equal(pose_device.spherical_jn_all(L, X, device="numpy"), ref)


@pytest.mark.parametrize("L", [0, 1, 6, 16])
def test_the_torch_kernel_is_the_numpy_recurrence(L):
    torch = pytest.importorskip("torch")
    N = so3.miller_start_order(L, X.max())
    ref = so3.spherical_jn_all(L, X)
    got64 = pose_device.spherical_jn_torch(L, torch.as_tensor(X), N).numpy()
    np.testing.assert_allclose(got64, ref, rtol=0.0, atol=1e-13)                   # float64: the same recurrence
    got32 = pose_device.spherical_jn_torch(L, torch.as_tensor(X, dtype=torch.float32), N).numpy()
    assert np.abs(got32 - ref).max() <= 3e-6, np.abs(got32 - ref).max()


def test_the_normalisation_is_the_same_on_every_backend():
    """``miller_normalise`` at a zero of ``j_0`` (where it reads ``j_1``) and at the small-argument limit."""
    jnp = pytest.importorskip("jax.numpy")
    torch = pytest.importorskip("torch")
    x = np.array([1e-13, np.pi, 2 * np.pi, 4.0])
    small = np.abs(x) < so3.MILLER_F64.small_x
    xs = np.where(small, 1.0, x)
    out = np.stack([np.sin(xs) * (l + 1) + 0.3 for l in range(5)])                # arbitrary values at one scale
    c = so3.MILLER_F64
    want = so3.miller_normalise(np, out, xs, small, out[1], c)
    got_t = so3.miller_normalise(torch, torch.as_tensor(out), torch.as_tensor(xs), torch.as_tensor(small),
                                 torch.as_tensor(out[1]), c).numpy()
    np.testing.assert_allclose(got_t, want, rtol=1e-13, atol=1e-16)
    with jax_x64():
        got_j = np.asarray(so3.miller_normalise(jnp, jnp.asarray(out), jnp.asarray(xs), jnp.asarray(small),
                                                jnp.asarray(out[1]), c))
    assert got_j.dtype == np.float64
    np.testing.assert_allclose(got_j, want, rtol=1e-12, atol=1e-15)
    assert want[0, 0] == 1.0 and not want[1:, 0].any()                            # the limit at x ~ 0


def test_jax_x64_refuses_when_the_flag_cannot_be_enabled(monkeypatch):
    jax = pytest.importorskip("jax")
    monkeypatch.setattr(jax.config, "read", lambda flag: False)
    monkeypatch.setattr(jax.config, "update", lambda flag, value: None)
    with pytest.raises(RuntimeError, match="jax_enable_x64"), jax_x64():
        pytest.fail("the test ran with JAX x64 disabled")
