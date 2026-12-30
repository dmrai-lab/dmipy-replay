"""A Z-spectrum with magnetisation transfer, read from one cylinder walk that knows neither binding nor pulses."""

import argparse

import dmipy_sim as d
import numpy as np
from dmipy_analytic.constants import GAMMA
from dmipy_replay import Envelope
from dmipy_replay.acquisition.rf import B1Pulse, RFEvent
from scipy.linalg import expm

from mt_from_a_free_walk import D, R, disk, unit

LENGTH, NUTATION, WINDOW = 60e-3, 100.0, 30e-3               # s, Hz, s: the pulse, and where bound starts are drawn from
RELAXATION = dict(T1_free=1.0, T1_bound=1.0, T2_free=0.05, T2_bound=1e-4)       # s
OFFSETS = (0, 77, -219, 370, 610, 1030, -1730, 4870, 31000)  # Hz


def exact(kappa, tau, offset):
    """Total M_z at the pulse's end: diffusion, exchange and the Bloch equations of all volumes in one matrix exponential."""
    exchange, water = disk(kappa, tau, n=60)
    n = water.size
    x, y, z = np.arange(n), np.arange(n) + n, np.arange(n) + 2 * n
    r1, r2 = (np.where(x < n - 1, 1 / RELAXATION[f"{t}_free"], 1 / RELAXATION[f"{t}_bound"]) for t in ("T1", "T2"))
    turn, nutation = 2 * np.pi * offset, 2 * np.pi * NUTATION
    rate = np.zeros((3 * n + 1, 3 * n + 1))
    rate[:3 * n, :3 * n] = np.kron(np.eye(3), exchange)
    rate[x, x] -= r2
    rate[y, y] -= r2
    rate[z, z] -= r1
    rate[x, y] += turn
    rate[y, x] -= turn
    rate[y, z] -= nutation
    rate[z, y] += nutation
    rate[z, 3 * n] = r1 * water
    return (expm(rate * LENGTH) @ np.r_[np.zeros(2 * n), water, 1.0])[z].sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walkers", type=int, default=600)
    walkers = parser.parse_args().walkers
    span = WINDOW + LENGTH
    envelope = Envelope(name="z-spectrum", band_hz=2300.0, G_max=0.3, B0_list=(3.0,), chi_max=None, rho2_max=1e-4,
                        max_refocusing_pulses=None)
    walk = d.walk(d.Cylinder(R, (0, 0, 1)), walkers, T_max=span, envelope=envelope, diffusivity=D, seed=1,
                  require_gpu=False, window_T=span)
    pack = d.build_replay_pack(walk, id="example/cylinder", license="CC-BY-4.0", citation="the z-spectrum example")
    pulse = B1Pulse(np.full(60, 2 * np.pi * NUTATION / GAMMA), LENGTH / 60)
    for strength, dwell in ((0.2, 1.5), (1.0, 0.3)):             # kappa R / D and tau D / R^2: the same bound share, 3 in 8
        kappa, tau = strength * D / R, dwell * unit
        print(f"\nkappa R/D {strength}, dwell {dwell} R^2/D\n  offset    read M_z             exact")
        for offset in OFFSETS:
            read = pack.replay_binding(times=[0.0, LENGTH], kappa=kappa, tau=tau, seed=1, start="equilibrium", window=WINDOW,
                                       rf=[RFEvent(LENGTH / 2, envelope=pulse, offset_hz=float(offset))],
                                       longitudinal="recover", **RELAXATION)
            print(f"  {offset:6d}    {read.total.signal[-1, 2]:.4f} +/- {read.total.se[-1, 2]:.4f}    "
                  f"{exact(kappa, tau, offset):.4f}", flush=True)


if __name__ == "__main__":
    main()
