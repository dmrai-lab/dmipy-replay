"""Write the small exchanging-water g-menu fixture with the normal CPU writer.

The grouped layout requires two distinct field-source radii, so the cell has two
sheathed axons and one permeable plain axon. The menu levels are test values.
Run with dmipy-sim at 1c1085bc and CPU JAX 0.6.2.
"""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np

from make_g_menu_fixture import B0, D0, DATA, FIELD_CONTAINER, H, K_FIELD, K_POSITION, PROMISE, SEED, T_MAX, WINDOW_T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA)
    out = parser.parse_args().out
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ["DMIPY_SIM_RUN_DIR"] = ""

    from jax import random

    from dmipy_replay import envelope_of
    from dmipy_replay.phantom import Grid
    from dmipy_sim import Compartments, PackedMyelinatedCylinders, Pool, walk
    from dmipy_sim.engine.accumulate import spec_chi_scale
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from dmipy_sim.fields.salted import g_channel_layout
    from dmipy_sim.replay.bank import build_replay_pack
    from dmipy_sim.replay.container import write_rpk
    from dmipy_sim.replay.weighted_field import plan_weighted_field
    from dmipy_sim.spec.build import spec_of
    from dmipy_sim.spec.seeding import DrawnSeeds

    side = 8e-6
    geometry = PackedMyelinatedCylinders(
        np.array([0.75, 0.9, 1.6]) * 1e-6, np.array([0.75, 0.75, 1.0]),
        np.array([[-2, -2], [2, -2], [0, 2]]) * 1e-6, side, N_max=4,
        compartments=Compartments(extra=Pool(D=D0), intra=Pool(D=D0), myelin=Pool(D=0.0)),
        kappa_outer=[0.0, 0.0, 2e-4], seed_pools=("extra", "intra_exchanging"),
    )
    spec = spec_of(geometry, id="g-menu-exchange-fixture", split_lumens=True)
    field = HollowCylinderField.of(geometry, read="exact")
    weights, selections, sketch = g_channel_layout(field.outer_radii, [2**64], groups="quartile")

    # Use the geometry's area-law draw and label all starts with the cell's one voxel.
    grid = Grid(shape=(1, 1, 1), voxel_size_m=(side, side, side))
    starts = np.asarray(geometry.init_positions(48, random.PRNGKey(SEED)))
    pools = np.asarray(geometry._init_compartments)
    positions = {"extra": starts[pools == 0], "intra_exchanging": starts[pools == 3]}
    if not all(len(p) for p in positions.values()):
        raise RuntimeError("both start pools must have walkers")
    seeds = DrawnSeeds(positions, {k: np.ones(len(p)) for k, p in positions.items()}, grid, SEED,
                       voxel_by_pool={k: np.zeros(len(p), np.int32) for k, p in positions.items()})
    env = envelope_of("connectom", B0_list=(B0,), chi_max=spec_chi_scale(spec), rho2_max=1e-4)
    coeff = walk(spec, T_max=T_MAX, block_h=H, K=K_POSITION, block_order=0, K_c3=K_FIELD, field_read_interval=H,
                 events_capacity=24, envelope=env, seed=SEED, window_T=WINDOW_T, seeding=seeds,
                 field_source_read="exact", field_weights=weights, field_selections=selections, field_sketch=sketch,
                 require_gpu=False)
    host = dict(K=K_FIELD, container=[dict(modes=[0, 2], bits=10), dict(modes=[2, K_FIELD], bits=16)])
    maxima = np.zeros((1, weights.shape[1], 2, K_FIELD))
    for group in coeff.weighted_groups:
        maxima[:, group["columns"]] = np.abs(group["coeffs"]).max(axis=(0, 1))
    plan = plan_weighted_field(maxima, host, seed=coeff.seed, headroom=2, a_max_source="pilot_max_abs_across_windows")
    built = build_replay_pack(coeff, id="g-menu-exchange-fixture", license="CC-BY-NC-SA-4.0 OR LicenseRef-Commercial",
                              citation="dmipy-replay test fixture",
                              envelope=env, voxel_grid=grid, position_container=((K_POSITION, 12),),
                              field_container=FIELD_CONTAINER, weighted_field_plan=plan, expected_field_weights=weights)
    levels = [dict(level, max_dephasing=bound) for level, bound in zip(PROMISE["levels"], (10.0, 20.0, None))]
    provenance = dict(PROMISE["provenance"], scope="test menu for exchanging water")
    promise = dict(PROMISE, levels=levels, refused={}, provenance=provenance)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "exchange.rpk"
    write_rpk(str(path), {k: v for k, v in built.arrays.items() if v is not None}, dict(built.meta, g_promise=promise))
    path.with_suffix(".rpk.sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest() + "\n")


if __name__ == "__main__":
    main()
