"""``bridge_at`` against the stored bridge's series written out band by band."""
import numpy as np
import pytest

from dmipy_replay.replay.compression import bridge_at


def _written_out(C, times, T):
    out = np.empty((C.shape[0], len(times), *C.shape[2:]))
    for j, t in enumerate(times):
        out[:, j] = C[:, 0] + C[:, 1] * t / T
        for k in range(1, C.shape[1] - 1):
            out[:, j] += C[:, k + 1] * np.sqrt(2 / T) * np.sin(np.pi * k * t / T)
    return out


@pytest.mark.parametrize("tail", [(), (1,), (3,), (2, 3)])
@pytest.mark.parametrize("bands", [0, 1, 7])
def test_the_bridge_is_its_series_for_every_walker_instant_and_axis(tail, bands):
    rng = np.random.default_rng(bands)
    T = 0.0137
    C = rng.normal(size=(5, bands + 2, *tail))                       # five walkers, eleven instants: no two sizes alike
    before = C.copy()
    times = np.r_[0.0, np.sort(rng.random(9)) * T, T]
    got = bridge_at(C, times, T)
    assert got.shape == (5, 11, *tail) and got.dtype == np.float64
    np.testing.assert_allclose(got, _written_out(C, times, T), rtol=0, atol=1e-13 * np.sqrt(2 / T))
    np.testing.assert_array_equal(C, before)


def test_no_walkers_and_no_instants_are_empty_reads():
    C = np.ones((4, 6, 3))
    assert bridge_at(C[:0], [0.001, 0.002], 0.01).shape == (0, 2, 3)
    assert bridge_at(C, [], 0.01).shape == (4, 0, 3)
