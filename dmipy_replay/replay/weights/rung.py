"""Select a reference rung from a stable walker and, where specified, object and epoch index."""
from __future__ import annotations

import numpy as np

M64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15


def _mix(z):
    """splitmix64's finaliser on a uint64 array (wrapping arithmetic)."""
    z = np.asarray(z, np.uint64)
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def rung_hash(seed, walker, obj=None, epoch=None):
    """The reference rule's uniform in [0, 1): ``z = mix(seed)``; then for each given index in the order (walker,
    object, epoch): ``z = mix(z + GOLDEN (index + 1))``; the result is ``(z >> 11) 2^-53``. All arithmetic mod 2^64;
    ``walker`` and ``obj`` broadcast. ``obj`` / ``epoch`` None: that index is not hashed."""
    with np.errstate(over="ignore"):
        z = _mix(np.uint64(seed & M64))
        g = np.uint64(GOLDEN)
        z = _mix(z + g * (np.asarray(walker, np.uint64) + np.uint64(1)))
        if obj is not None:
            z = _mix(z + g * (np.asarray(obj, np.uint64) + np.uint64(1)))
        if epoch is not None:
            z = _mix(z + g * (np.asarray(epoch, np.uint64) + np.uint64(1)))
    return (z >> np.uint64(11)).astype(np.float64) * 2.0 ** -53


def rung_index(u, fractions):
    """The first rung whose cumulative probability exceeds ``u`` (``fractions`` sum to 1)."""
    cum = np.cumsum(np.asarray(fractions, np.float64))
    cum[-1] = 1.0 + 1e-12
    return np.searchsorted(cum, u, side="right")




def rung_of(seed, fractions, walker, obj=None, epoch=None):
    """The node index (into the design's ``rungs`` table, ``fractions`` its probabilities) of each (walker[, object][, epoch]):
    :func:`rung_index` of :func:`rung_hash`. ``walker`` and ``obj`` broadcast. A rung per walker omits ``obj``; per
    (walker, object) gives it. The composition of the two functions above as the rule states it (Sec. 7.1)."""
    return rung_index(rung_hash(seed, walker, obj, epoch), fractions)
