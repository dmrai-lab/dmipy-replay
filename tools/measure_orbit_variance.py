"""Measure what the closed-form orbit averages (:mod:`dmipy_replay.replay.orbit`) save.

Over a b-ladder, on the walkers of an isolated sphere and an isolated cylinder, form the NAIVE estimator (the mean over
walkers of ``exp(i n . M)`` at one fixed direction ``n``) and the SYMMETRISED one (the mean over walkers of each
walker's orbit average) from the same walkers' phase vectors, and print the standard error of each and the variance
ratio ``SE_sym^2 / SE_naive^2`` per b. The standard error of an estimator ``sum(w z) / sum(w)`` over independent walkers
is ``sqrt(sum |w (z - zbar)|^2) / sum(w)`` (complex ``z``: the two components' variances added); the ratio is
therefore the ratio of the variances of the two estimators at the same walker count. The two means are printed
beside, which agree within the naive standard error (the orbit average keeps the expectation).

    python tools/measure_orbit_variance.py --sphere sphere.rpk --cylinder cylinder.rpk

The packs come from ``tools/make_orbit_packs.py`` (or any isolated sphere or cylinder pack: ``tests/data/cylinder.rpk``
is one). The cylinder's axis is read from the pack's substrate. Needs scipy (the ``pose`` extra: J0).
"""
import argparse
from pathlib import Path

import numpy as np

import dmipy_replay as dr
from dmipy_replay.replay import orbit

LADDER = (0.25e9, 0.5e9, 1e9, 2e9, 3e9, 5e9, 7.5e9, 10e9)
DELTA, BIG_DELTA = 0.006, 0.020


def _build(d, b):
    return dr.pgse(d, DELTA, BIG_DELTA, bvalues=b)


def se(w, z):
    """Standard error of ``sum(w z) / sum(w)`` over independent walkers, and the estimate."""
    w = np.asarray(w, float)
    zbar = (w * z).sum() / w.sum()
    return float(np.sqrt((np.abs(w * (z - zbar)) ** 2).sum()) / w.sum()), zbar


def table(title, rows):
    print(f"\n{title}")
    print("| b (s/mm^2) | mean naive | SE naive | mean sym | SE sym | variance ratio sym/naive |")
    print("|---:|---:|---:|---:|---:|---:|")
    for b, mn, sn, ms, ss in rows:
        print(f"| {b / 1e6:g} | {mn:.5f} | {sn:.2e} | {ms:.5f} | {ss:.2e} | {(ss / sn) ** 2:.4f} (1/{(sn / ss) ** 2:.1f}) |")


def measure(pack, make_naive, make_sym):
    w, ew, M, _phi = orbit.phase_vectors(pack, _build, LADDER, K=pack.K)
    rows = []
    for k, b in enumerate(LADDER):
        sn, mn = se(ew, make_naive(M[:, k, :]))
        ss, ms = se(ew, make_sym(M[:, k, :]))
        assert abs(mn - ms) < 5 * sn, "the two estimators disagree beyond the naive standard error"
        rows.append((b, mn.real, sn, ms.real, ss))
    return len(w), rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sphere", type=Path, required=True)
    ap.add_argument("--cylinder", type=Path, required=True)
    args = ap.parse_args(argv)

    pack = dr.read_rpk(args.sphere, allow_uncertified=True)
    n, rows = measure(pack, lambda M: np.exp(1j * M[:, 0]), orbit.full_orbit)
    table(f"sphere, {n} walkers, naive n = x, symmetrised over the sphere", rows)

    pack = dr.read_rpk(args.cylinder, allow_uncertified=True)
    axis = np.asarray(pack.meta["substrate"]["walls"][0]["surface"]["axis"], float)
    e1 = np.cross(axis, [1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.cross(axis, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    for deg in (90, 60, 45, 30):
        th = np.radians(deg)
        n_dir = np.cos(th) * axis + np.sin(th) * e1
        n, rows = measure(pack, lambda M, n_dir=n_dir: np.exp(1j * (M @ n_dir)),
                          lambda M, th=th: orbit.axial_orbit(M, th, axis=tuple(axis)))
        table(f"cylinder, {n} walkers, naive n at {deg} deg from the axis, symmetrised over the azimuth", rows)


if __name__ == "__main__":
    main()
