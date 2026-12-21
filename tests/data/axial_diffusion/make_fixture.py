"""Assemble the isolated-cylinder Gaussian axial replay fixture with the writer.

Run with the writer's CPU dependencies and an output path. The writer walks
the transverse plane and accumulates the susceptibility field. Independent
Gaussian axial increments replace its bulk axial increments before assembly.
The magnetic sheath is impermeable and has no seeded water.
"""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np


def main(out):
    import dmipy_sim as sim
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from dmipy_sim.replay.bank import build_replay_pack
    from dmipy_sim.replay.compression import certificate_settings

    from dmipy_replay import Envelope

    D = np.array([0.6e-9, 2.4e-9, 0.0])
    geometry = sim.MyelinatedCylinder(
        12e-6, 18e-6, [0, 0, 1],
        compartments=sim.Compartments(
            extra=sim.Pool(D=D[0], water_fraction=1.0, T2=0.08),
            intra=sim.Pool(D=D[1], water_fraction=1.0, T2=0.05),
            myelin=sim.Pool(D=D[2], water_fraction=0.0, T2=0.01),
        ),
    )
    field = HollowCylinderField.of(geometry)
    env = Envelope(name="axial fixture", band_hz=750.0, G_max=0.6, B0_list=(7.0,),
                   chi_max=1e-6, rho2_max=None, max_refocusing_pulses=1)
    n, T, step, K = 1200, 0.008, 0.0005, 24
    rng = np.random.default_rng(5503)
    theta = rng.uniform(0, 2 * np.pi, n)
    radius = np.sqrt(np.r_[rng.uniform(0, geometry.inner_radius**2, n // 2),
                           rng.uniform(geometry.outer_radius**2, (2 * geometry.outer_radius)**2, n // 2)])
    starts = np.column_stack([radius * np.cos(theta), radius * np.sin(theta), np.zeros(n)])
    walk = _walk_geometry(n, D[1], geometry, T, block_h=2 * step, sub_steps=2, seed=0, r0=starts,
                          tiers="all", field_basis=field, K=K, K_c3=8,
                          envelope=certificate_settings(env, None), f_band=env.band_hz, require_gpu=False)
    assert walk.dt_sim == step
    assert np.array_equal(walk.compartment, np.r_[np.ones(n // 2), np.zeros(n // 2)])
    increments = rng.normal(size=(n, round(T / step))) * np.sqrt(2 * step * D[walk.compartment, None])
    # The sine coefficient of the bridge is its derivative's cosine
    # coefficient divided by angular frequency. The step slope is constant.
    k = np.arange(1, K + 1)
    omega = k * np.pi / T
    edges = np.arange(increments.shape[1] + 1) * step
    cosine_mean = np.diff(np.sin(edges[:, None] * omega), axis=0) / (step * omega)
    positions = walk.position_coeffs.copy()
    positions[:, 0, 0, 2] = 0.0
    positions[:, 0, 1, 2] = increments.sum(axis=1)
    positions[:, 0, 2:, 2] = (increments @ cosine_mean) * (np.sqrt(2 / T) / omega)
    qv = walk.qv_positions.copy()
    qv[:, 0, 2] = np.square(increments).sum(axis=1)
    block = dict(walk.block, field_read=dict(walk.block["field_read"]))
    block["field_read"].pop("pilot_seconds", None)
    walk = replace(walk, block=block, position_coeffs=positions, qv_positions=qv, spec=geometry.spec)
    build_replay_pack(
        walk, id="fixture/axial-diffusion", license="CC-BY-4.0", citation="dmipy-replay test fixture",
        envelope=env, diffusivity=D[1], out_path=str(out),
        provenance={"axial_diffusion": {"step_s": step, "increment_law": "independent_gaussian"}},
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
