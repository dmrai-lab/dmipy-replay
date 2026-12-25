"""Small reflecting walks read as stored bands, and the closed forms they are measured against.

Used by ``test_band_moments.py``: a Brownian walk of uniformly seeded walkers
in a sphere, a cylinder across its axis or a slab (reflecting walls, Euler steps of ``sigma = sqrt(2 D dt)`` with the
overshoot mirrored), its two exact endpoints and its lowest ``K`` bridge bands on the pack's continuous basis (the cosine
projection of the increments, ``beta_k = sqrt(2 T) / (pi k) c_k``,
:func:`dmipy_replay.replay.compression.cosine_band_scale`), and the mean squared displacement per axis the geometry
has in closed form. Units are the caller's own: lengths in the unit ``D`` and ``T`` are given in.
"""

from types import SimpleNamespace

import numpy as np

from dmipy_replay.replay.compression import cosine_band_scale
from dmipy_replay.spec.substrate import SubstrateSpec

RESTRICTED = {"sphere": 3, "cylinder": 2, "slab": 1}      # the axes a reflecting wall restricts


def _reflect(x, kind, size):
    """Mirror the positions ``x`` (n, m) back into the geometry; ``size`` is the radius or the slab width."""
    if kind == "slab":
        y = np.mod(x, 2.0 * size)
        return np.where(y > size, 2.0 * size - y, y)
    r = np.linalg.norm(x, axis=1, keepdims=True)
    out = r > size
    scale = np.where(out, (2.0 * size - r) / np.where(r > 0, r, 1.0), 1.0)
    return x * scale


def _uniform_start(kind, size, n, rng):
    if kind == "slab":
        return rng.uniform(0.0, size, size=(n, 1))
    m = RESTRICTED[kind]
    x = rng.normal(size=(n, m))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x * size * rng.uniform(size=(n, 1)) ** (1.0 / m)


def walk_bands(kind, size, D, T, n_walkers, K, *, steps, seed, chunk=500, at=None):
    """``(C, positions)``: the stored form of the walk, ``C`` ``(n_walkers, K + 2, 3)`` float64 (start, displacement, ``K``
    bands per axis; the axes a wall does not restrict walk freely), and the true positions ``(n_walkers, 3)`` after
    step ``at`` (default the last) of ``steps`` equal steps, for a check of the bands against the path."""
    rng = np.random.default_rng(seed)
    dt = T / steps
    sigma = np.sqrt(2.0 * D * dt)
    m = RESTRICTED[kind]
    x = np.zeros((n_walkers, 3))
    x[:, :m] = _uniform_start(kind, size, n_walkers, rng)
    start = x.copy()
    k = np.arange(1, K + 1)
    c = np.zeros((n_walkers, K, 3))
    for s0 in range(0, steps, chunk):
        n = min(chunk, steps - s0)
        cos = np.cos(np.pi * np.outer(np.arange(s0, s0 + n) + 0.5, k) / steps)           # (n, K)
        inc = np.empty((n_walkers, n, 3))
        for j in range(n):
            new = x + sigma * rng.normal(size=x.shape)
            new[:, :m] = _reflect(new[:, :m], kind, size)
            inc[:, j] = new - x
            x = new
            if s0 + j + 1 == at:
                seen = x.copy()
        for axis in range(3):
            c[:, :, axis] += inc[:, :, axis] @ cos
    bands = c * cosine_band_scale(K, T)[None, :, None]
    C = np.concatenate([start[:, None], (x - start)[:, None], bands], axis=1)
    return C, x if at is None else seen


def _j01(x, n=512):
    """Bessel ``J0`` and ``J1`` at ``x`` by the periodic trapezoid rule on ``J_n(x) = (1 / pi) int cos(n t - x sin t) dt``."""
    t = (np.arange(n) + 0.5) * np.pi / n
    x = np.asarray(x, np.float64)[..., None]
    return np.mean(np.cos(x * np.sin(t)), axis=-1), np.mean(np.cos(t - x * np.sin(t)), axis=-1)


def _roots(f, count, step=0.05):
    """The first ``count`` positive roots of ``f`` by sign change and bisection."""
    out, x, fx = [], step, f(np.array(step))
    while len(out) < count:
        y = x + step
        fy = f(np.array(y))
        if fx * fy < 0:
            lo, hi, flo = x, y, fx
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                fm = f(np.array(mid))
                if flo * fm <= 0:
                    hi = mid
                else:
                    lo, flo = mid, fm
            out.append(0.5 * (lo + hi))
        x, fx = y, fy
    return np.array(out)


def msd_cylinder(R, D, t, modes=60):
    """Mean squared displacement along one axis across a cylinder of radius ``R`` from a uniform start:
    ``2 (R^2 / 4 - sum_m 2 R^2 / (a_m^2 (a_m^2 - 1)) exp(-a_m^2 D t / R^2))``, ``J_1'(a_m) = 0``."""
    a = _roots(lambda x: _j01(x)[0] - _j01(x)[1] / x, modes)
    t = np.asarray(t, np.float64)
    return 2.0 * (R ** 2 / 4.0 - np.sum(2.0 * R ** 2 / (a ** 2 * (a ** 2 - 1.0)) * np.exp(-np.outer(t, a ** 2) * D / R ** 2), axis=1))


def msd_slab(d, D, t, modes=200):
    """Mean squared displacement across a slab of width ``d`` from a uniform start: ``d^2 / 6 - (16 d^2 / pi^4) sum_{odd n}
    exp(-n^2 pi^2 D t / d^2) / n^4``."""
    n = np.arange(1, 2 * modes, 2)
    t = np.asarray(t, np.float64)
    return d ** 2 / 6.0 - 16.0 * d ** 2 / np.pi ** 4 * np.sum(np.exp(-np.outer(t, n ** 2) * np.pi ** 2 * D / d ** 2) / n ** 4, axis=1)


def msd_sphere(R, D, t, modes=120):
    """Mean squared displacement along one axis in a sphere of radius ``R`` from a uniform start: ``2 (R^2 / 5 - sum_m B_m
    exp(-a_m^2 D t / R^2))`` over the ``l = 1`` Neumann modes ``j_1'(a_m) = 0``, ``B_m = (int_0^R r^3 j_1(a_m r / R) dr)^2 /
    ((R^6 / 2) j_1(a_m)^2 (1 - 2 / a_m^2))`` (the weights sum to ``R^2 / 5``)."""
    def j1(x):
        x = np.asarray(x, np.float64)
        return np.sin(x) / x ** 2 - np.cos(x) / x

    def j1p(x):
        x = np.asarray(x, np.float64)
        return (np.sin(x) / x - 2.0 * j1(x) / x)
    a = _roots(j1p, modes)
    r = (np.arange(4000) + 0.5) / 4000.0
    integral = np.array([np.sum(r ** 3 * j1(am * r)) / 4000.0 for am in a])          # R^4 factored out
    B = R ** 2 * integral ** 2 / (0.5 * j1(a) ** 2 * (1.0 - 2.0 / a ** 2))
    t = np.asarray(t, np.float64)
    return 2.0 * (R ** 2 / 5.0 - np.sum(B * np.exp(-np.outer(t, a ** 2) * D / R ** 2), axis=1))


LONG_TIME_KURTOSIS = {"sphere": -3.0 / 7.0, "cylinder": -0.5, "slab": -0.6}


def fake_pack(C, T, D, spec=None, labels=None, weights=None):
    """The pack-shaped object the band read needs, of coefficients ``C`` held in the float container."""
    n = C.shape[0]
    arrays = {"pos_x": C[:, :, 0], "pos_y": C[:, :, 1], "pos_z": C[:, :, 2],
              "comp_static": np.ones(n, np.int8) if labels is None else labels}
    return SimpleNamespace(arrays=arrays, n_windows=1, windows_present=None, diffusivity=D, T_window=T,
                           substrate=spec, spin_weights=np.ones(n) if weights is None else weights)


def spec_of(kind, size, pools=(0, 1)):
    """The substrate spec of the pool ``1`` held by one wall of ``kind`` (``sphere`` or ``cylinder``) of radius ``size``."""
    surface = {"kind": kind, "center": [0.0, 0.0, 0.0], "radius": size}
    if kind == "cylinder":
        surface["axis"] = [0.0, 0.0, 1.0]
    return SubstrateSpec.from_dict({
        "substrate_spec_version": "0.1", "id": f"test/{kind}",
        "domain": {"box_min": [-4 * size] * 3, "box_max": [4 * size] * 3, "boundary": ["open"] * 3, "surface_relaxivity": 0.0},
        "pools": [{"id": 0, "name": "extra", "D": None, "water_fraction": 0.0},
                  {"id": 1, "name": "intra", "D": None, "water_fraction": 1.0}],
        "walls": [{"name": "membrane", "surface": surface, "inside_pool": 1, "outside_pool": None,
                   "permeability": {"in_to_out": 0.0, "out_to_in": 0.0}}],
        "seeding": {"pools": [1], "rule": "uniform_by_volume", "weights": "water_fraction", "positions": None},
        "validity": {"smallest_feature": size, "tiers": ["gradient"]},
    })
