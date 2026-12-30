"""Compare binding replay on one free-walking cylinder with a radial diffusion solution."""

import argparse

import numpy as np
import dmipy_sim as d
from dmipy_analytic.constants import GAMMA
from dmipy_replay import Envelope
from dmipy_replay.acquisition.rf import B1Pulse, RFEvent
from scipy.linalg import expm

R, D = 2e-6, 2e-9                                         # m, m^2/s
unit = R ** 2 / D                                         # s: the time to diffuse one radius
PULSES, PULSE, PERIOD = 5, 1e-3, 6e-3                     # s
ANGLE, OFFSET = 300.0, 4000.0                             # degrees, Hz
RELAXATION = dict(T1_free=0.1, T1_bound=0.05, T2_free=0.03, T2_bound=1e-4)      # s
WINDOW, READ = 30e-3, PULSES * PERIOD                     # s: where bound starts are drawn from, and the acquisition


def disk(kappa, tau, n=120):
    """Diffusion in the disk by finite volumes and exchange with its wall: the rate matrix and the equilibrium water, bound water last."""
    edge = np.linspace(0, R, n + 1)
    h = edge[1]
    volume = (edge[1:] ** 2 - edge[:-1] ** 2) / 2
    exchange = np.zeros((n + 1, n + 1))
    for i in range(n - 1):
        flow = D * edge[i + 1] / h
        exchange[i, i] -= flow / volume[i]
        exchange[i + 1, i] += flow / volume[i]
        exchange[i, i + 1] += flow / volume[i + 1]
        exchange[i + 1, i + 1] -= flow / volume[i + 1]
    s = 1 / (1 + kappa * h / (2 * D))                     # the wall sits half a cell from the last centre
    exchange[n - 1, n - 1] -= kappa * R * s / volume[-1]
    exchange[n, n - 1] += kappa * R * s / volume[-1]
    exchange[n, n] -= s / tau
    exchange[n - 1, n] += s / tau
    water = np.r_[volume, kappa * tau * R]
    water /= water.sum()
    return exchange, water


def finite_volume(kappa, tau, n=120, steps=400):
    """The total M_z for equilibrium water in a radially discretised disk."""
    exchange, water = disk(kappa, tau, n)
    M = np.zeros((n + 1, 3))
    M[:, 2] = water
    out = [1.0]
    nutation = pulse_shape(steps)

    def advance(M, w1, duration):
        half = expm(exchange * duration / 2) if (duration, "h") not in cache else cache[duration, "h"]
        cache[duration, "h"] = half
        M = half @ M
        for pool, T1, T2 in ((slice(0, n), RELAXATION["T1_free"], RELAXATION["T2_free"]),
                             (slice(n, n + 1), RELAXATION["T1_bound"], RELAXATION["T2_bound"])):
            w = 2 * np.pi * OFFSET
            G = np.zeros((4, 4))
            G[:3, :3] = [[-1 / T2, w, 0], [-w, -1 / T2, w1], [0, -w1, -1 / T1]]
            G[2, 3] = 1 / T1
            P = expm(G * duration)
            M[pool] = M[pool] @ P[:3, :3].T + water[pool, None] * P[:3, 3]
        return half @ M

    cache = {}
    for _ in range(PULSES):
        for w1 in nutation:
            M = advance(M, w1, PULSE / steps)
        for _ in range(200):
            M = advance(M, 0.0, (PERIOD - PULSE) / 200)
        out.append(M[:, 2].sum())
    return np.array(out)


def pulse_shape(n):
    """rad/s on n samples: a sinc of three lobes a side under a cosine window, its signed area ANGLE."""
    x = 3 * (2 * (np.arange(n) + 0.5) / n - 1)
    shape = np.sinc(x) * (0.54 + 0.46 * np.cos(np.pi * x / 3))
    return np.radians(ANGLE) / (shape.mean() * PULSE) * shape


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walkers", type=int, default=4000)
    args = parser.parse_args()
    envelope = Envelope(name="binding example", band_hz=2300.0, G_max=0.3, B0_list=(3.0,),
                        chi_max=None, rho2_max=1e-4, max_refocusing_pulses=None)
    walk = d.walk(d.Cylinder(R, (0, 0, 1)), args.walkers, T_max=WINDOW + READ, envelope=envelope,
                  diffusivity=D, seed=0, require_gpu=False, window_T=WINDOW + READ)
    pack = d.build_replay_pack(walk, id="example/cylinder", license="CC-BY-4.0", citation="Binding from a free walk")
    print(f"Unbound walk: {pack.n_walkers} walkers, {pack.T_window * 1e3:.0f} ms, {pack.K} bands", flush=True)

    pulse = B1Pulse(pulse_shape(1000) / GAMMA, PULSE / 1000)
    train = [RFEvent(k * PERIOD + PULSE / 2, envelope=pulse, offset_hz=OFFSET, label="saturation")
             for k in range(PULSES)]
    times = np.round(np.arange(PULSES + 1) * PERIOD, 9)
    for strength, dwell in ((1.0, 0.3), (0.2, 1.5)):
        kappa, tau = strength * D / R, dwell * unit
        read = pack.replay_binding(times=times, kappa=kappa, tau=tau, seed=1, rf=train, start="equilibrium",
                                   window=WINDOW, longitudinal="recover", **RELAXATION)
        print(f"\nBinding {kappa * 1e3:.2f} mm/s, dwell {tau * 1e3:.1f} ms")
        print("  time (ms)      replay M_z         finite volume     resolved")
        for t, mz, se, reference, resolved in zip(times, read.total.signal[:, 2], read.total.se[:, 2],
                                                   finite_volume(kappa, tau), read.resolved):
            print(f"  {t * 1e3:8.2f}       {mz:.4f} +/- {se:.4f}     {reference:.4f}          {resolved}")
        print(read.contact_band_offset.measurement, flush=True)


if __name__ == "__main__":
    main()
