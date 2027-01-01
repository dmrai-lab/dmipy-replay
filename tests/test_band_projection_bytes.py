"""``band_projection`` contracts on a walker-contiguous copy (chunks of two or more bands); it must return the SAME BYTES as
the one-line einsum it replaced, which is kept below as the reference, on x86-64. On a
processor that multiplies and adds in one rounding (ARM) the two layouts may differ in the last bits; there the difference is held
to the rounding of the sum itself. A chunk of ONE band keeps the old layout (there the
two layouts differ in the last bits), so the K = 1 and last-chunk-of-one shapes are in the sweep on purpose."""
import itertools
import platform

import numpy as np
import pytest

from dmipy_replay.replay import compression as C


def _reference(G, dt_wf, T, K, *, t0=None):
    """The OLD band_projection body: the einsum on the waveform as laid out."""
    Gl, a, b, _ = C._window_pieces(G, dt_wf, T, t0)
    n_meas, _, n_c = Gl.shape
    out = np.zeros((n_meas, K + 2, n_c))
    out[:, 0, :] = np.einsum("mnc,n->mc", Gl, b - a)
    out[:, 1, :] = np.einsum("mnc,n->mc", Gl, (b * b - a * a) / (2.0 * T))
    if K > 0 and a.size > 0:
        step = max(1, int(C._PROJECTION_CHUNK // max(8 * a.size, 1)))
        for k0 in range(1, K + 1, step):
            k = np.arange(k0, min(k0 + step, K + 1))
            out[:, 1 + k0:1 + k0 + k.size, :] = np.einsum("mnc,nk->mkc", Gl, C._piece_weights(a, b, T, k))
    return out


def _waveform(rng, n_m, n_wf, n_c, kind, dtype, order):
    G = rng.standard_normal((n_m, n_wf, n_c)) * 10.0 ** rng.integers(-3, 4, size=(n_m, 1, 1))
    if kind == "zeros":
        G = np.zeros_like(G)
    elif kind == "negzero":
        G = np.where(rng.random(G.shape) < 0.5, -0.0, 0.0)
    elif kind == "spread":   # values of very different size, and exact zeros
        G = G * 10.0 ** rng.integers(-12, 13, size=G.shape) * (rng.random(G.shape) < 0.8)
    G = G.astype(dtype)
    if order == "F":
        return np.asfortranarray(G)
    if order == "sliced":    # non-contiguous: every other sample of a longer array, and a column step
        big = np.zeros((n_m, 2 * n_wf, n_c), dtype)
        big[:, ::2, :] = G
        return big[:, ::2, :]
    return G


def _cases():
    rng = np.random.default_rng(20250101)
    kinds = ["normal", "zeros", "negzero", "spread"]
    for K, n_m, n_wf in itertools.product((1, 2, 3, 63, 64, 65), (1, 2, 9), (1, 5, 97)):
        yield K, n_m, n_wf, 1 + (K + n_wf) % 3, kinds[(K + n_m) % 4], (np.float64, np.float32)[(K * n_wf) % 2], ("C", "F", "sliced")[(K + n_wf + n_m) % 3], 0
    # last chunk of one band, and exact chunk multiples, by a small chunk (set below)
    for K, n_m, n_wf in itertools.product((4, 5, 7, 8, 9), (1, 3), (6, 40)):
        yield K, n_m, n_wf, 3, kinds[(K + n_wf) % 4], np.float64, ("C", "F", "sliced")[K % 3], 4
    for i in range(140):
        yield (int(rng.integers(1, 80)), int(rng.integers(1, 40)), int(rng.integers(1, 300)), int(rng.integers(1, 4)),
               kinds[i % 4], (np.float64, np.float32)[i % 2], ("C", "F", "sliced")[i % 3], int(rng.choice([0, 3, 16])))


CASES = list(_cases())


def test_sweep_has_at_least_200_shapes():
    assert len(CASES) >= 200
    assert {1, 2, 3, 63, 64, 65} <= {c[0] for c in CASES}


@pytest.mark.parametrize("K,n_m,n_wf,n_c,kind,dtype,order,bands_per_chunk", CASES)
def test_same_bytes_as_the_old_line(monkeypatch, K, n_m, n_wf, n_c, kind, dtype, order, bands_per_chunk):
    rng = np.random.default_rng(K * 1009 + n_m * 101 + n_wf)
    G = _waveform(rng, n_m, n_wf, n_c, kind, dtype, order)
    dt, T = 1.0e-3, 1.0e-3 * n_wf * 0.9     # the window ends inside the grid: a clipped last piece
    if bands_per_chunk:   # force chunks of that many bands (8 bytes x pieces x bands = the chunk size)
        n_pieces = C._window_pieces(G, dt, T, 0.0)[1].size
        monkeypatch.setattr(C, "_PROJECTION_CHUNK", 8 * max(n_pieces, 1) * bands_per_chunk)
    new = C.band_projection(G, dt, T, K, t0=0.0)
    old = _reference(G, dt, T, K, t0=0.0)
    assert new.shape == old.shape and new.dtype == old.dtype
    assert np.all(np.abs(new - old) <= _rounding(G, dt, T, K))
    if platform.machine().lower() in ("x86_64", "amd64"):
        assert new.tobytes() == old.tobytes()


def _rounding(G, dt, T, K):
    """What the order of a sum can change: the spacing of doubles times its length times the sum of its terms' sizes."""
    Gl, a, b, _ = C._window_pieces(G, dt, T, 0.0)
    return np.finfo(np.float64).eps * max(a.size, 1) * _reference_of_sizes(Gl, a, b, T, K)


def _reference_of_sizes(Gl, a, b, T, K):
    sizes = np.zeros((Gl.shape[0], K + 2, Gl.shape[2]))
    if a.size:
        sizes[:, 2:, :] = np.einsum("mnc,nk->mkc", np.abs(Gl), np.abs(C._piece_weights(a, b, T, np.arange(1, K + 1))))
    return sizes


def test_the_reference_sees_a_wrong_layout():
    """What the test must NOT take for right: the contraction on the copy for a chunk of ONE band differs in bits."""
    rng = np.random.default_rng(5)
    diffs = 0
    for _ in range(51):
        G = rng.standard_normal((3, 200, 3))
        Gl, a, b, _w = C._window_pieces(G, 1e-3, 0.18, 0.0)
        W = C._piece_weights(a, b, 0.18, np.arange(1, 2))
        same = (np.einsum("cmn,nk->mkc", np.ascontiguousarray(Gl.transpose(2, 0, 1)), W).tobytes()
                == np.einsum("mnc,nk->mkc", Gl, W).tobytes())
        diffs += not same
    assert diffs > 0
