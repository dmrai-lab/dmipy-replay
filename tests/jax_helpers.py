"""Precision controls for tests that exercise JAX."""

from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def jax_x64() -> Iterator[None]:
    """Enable JAX float64 for a test and restore the previous setting."""
    import jax

    flag = "jax_enable_x64"
    message = f"JAX could not enable {flag}"
    try:
        previous = jax.config.read(flag)
        jax.config.update(flag, True)
    except (AttributeError, RuntimeError, ValueError) as exc:
        raise RuntimeError(message) from exc
    try:
        if not jax.config.read(flag):
            raise RuntimeError(message)
        yield
    finally:
        jax.config.update(flag, previous)
