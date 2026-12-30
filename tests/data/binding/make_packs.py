"""Produce small sealed-cylinder packs with banded contact and walked binding."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from dmipy_replay import envelope_of
from dmipy_sim.engine.core import _walk_geometry
from dmipy_sim.geometry import Cylinder, PackedCylinders
from dmipy_sim.replay.bank import build_replay_pack
from dmipy_sim.replay.compression import battery_reach
from dmipy_sim.replay.container import save_pack


def assemble(walk, bands):
    envelope = envelope_of("connectom", rho2_max=1e-4).replace(
        band_hz=1e9, G_max=battery_reach(walk.T_window))
    return build_replay_pack(walk, id="test/binding", license="CC0", citation="Binding record fixture",
                             K=bands, envelope=envelope, position_container=None,
                             blt_container=None, field_container=None)


def write(walk, destination):
    save_pack(assemble(walk, 8), destination)
    print(destination.name, sha256(destination.read_bytes()).hexdigest(), flush=True)


def write_gap(destination):
    D, radius, bands = 2e-9, 1e-6, 160
    centers = np.array([[-1.025, 0], [1.025, 0]]) * radius
    geometry = PackedCylinders(np.array([radius, radius]), centers, 4.6 * radius, pool="extra")
    step = (0.035 * radius) ** 2 / (6 * D)
    walk = _walk_geometry(1800, D, geometry, 2 * radius ** 2 / D, K=bands, seed=5,
                          block_h=4 * step, sub_steps=4, require_gpu=False, raw_subset=1800)
    pack = assemble(walk, bands)
    channels = ("pos_x", "pos_y", "blt_start", "blt_endpoint", "blt_bridge_dst")
    np.savez_compressed(destination, **{name: pack.arrays[name][:768] for name in channels},
                        diffusivity=D, duration=walk.T_window, centers=centers, radius=radius)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--gap", action="store_true", help="write the outside-cylinder fixture")
    args = parser.parse_args()
    target = args.destination
    target.mkdir(parents=True, exist_ok=True)
    if args.gap:
        write_gap(target / "outside-two-cylinders.npz")
        return
    D, radius, block = 2e-9, 1e-6, 2e-6
    geometry = Cylinder(radius=radius, orientation=(0, 0, 1))
    window = 256 * block
    settings = dict(K=8, block_h=block, sub_steps=8, window_T=window, seed=3, require_gpu=False)
    walk = _walk_geometry(32, D, geometry, 2 * window, **settings, kappa_MT=D / radius,
                          dwell_time=0.00015, equilibrate_binding="off")
    write(walk, target / "binding-walked.rpk")


if __name__ == "__main__":
    main()
