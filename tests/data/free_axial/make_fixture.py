"""Write the straight-cylinder fixture using dmipy-sim's CPU walk and pack assembler.

Run this script with dmipy-sim and JAX installed, passing the output .rpk path.
The transverse walk is the writer's reflected cylinder walk. Its axial path is
replaced by independent Gaussian steps before assembly.
"""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np


def main(out):
    import dmipy_sim as sim
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_sim.replay.bank import build_replay_pack
    from dmipy_sim.replay.compression import certificate_settings

    from dmipy_replay import Envelope

    D, radius = 1.7e-9, 2e-6
    count, duration, step, bands = 4096, 0.14, 1e-5, 192
    geometry = sim.Cylinder(radius, (0, 0, 1))
    env = Envelope(name="straight cylinder test", band_hz=600, G_max=1.0, B0_list=(3.0,),
                   chi_max=1e-6, rho2_max=None, max_refocusing_pulses=1)
    walk = _walk_geometry(count, D, geometry, duration, block_h=10 * step, sub_steps=10,
                          window_T=duration, seed=4, tiers="all", K=bands, f_band=env.band_hz,
                          envelope=certificate_settings(env, None), require_gpu=False)
    assert np.isclose(walk.dt_sim, step, rtol=0, atol=1e-16)
    assert walk.position_coeffs.shape[1] == 1
    # The derivative of the piecewise-linear path gives the bridge's sine
    # coefficients by integration by parts on each interval.
    omega = np.arange(1, bands + 1) * (np.pi / duration)
    edges = np.arange(round(duration / step) + 1) * step
    weights = np.diff(np.sin(edges[:, None] * omega), axis=0) * (np.sqrt(2 / duration) / (step * omega**2))
    rng = np.random.default_rng(5503)
    positions = walk.position_coeffs.copy()
    qv = walk.qv_positions.copy()
    positions[:, 0, 0, 2] = 0.0
    for start in range(0, count, 256):
        block = slice(start, start + 256)
        dz = rng.normal(0.0, np.sqrt(2 * D * step), (256, len(edges) - 1))
        positions[block, 0, 1, 2] = dz.sum(axis=1)
        positions[block, 0, 2:, 2] = dz @ weights
        qv[block, 0, 2] = np.square(dz).sum(axis=1)
    walk = replace(walk, geometry=geometry, spec=geometry.spec, envelope=env,
                   position_coeffs=positions, qv_positions=qv)
    build_replay_pack(walk, id="fixture/free-axial-cylinder", license="CC0-1.0",
                      citation="dmipy-replay test fixture", envelope=env, diffusivity=D, out_path=str(out),
                      provenance={"axial_diffusion": {"step_s": step, "increment_law": "independent_gaussian"}})
    print(sha256(out.read_bytes()).hexdigest(), out.name)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
