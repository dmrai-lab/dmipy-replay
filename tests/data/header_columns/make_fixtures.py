"""Generate the fixture using the corresponding writer checkout and its pinned simulator.

Run once with the inline writer, passing `inline.rpk`, and once with the
column writer, passing `columns.rpk`. Run with the JAX CPU backend.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def write(output, writer_module):
    from importlib import import_module
    from dmipy_replay import envelope_of
    from dmipy_sim import PackedCylinders, walk
    from dmipy_sim.replay.bank import build_replay_pack
    from dmipy_sim.spec import spec_of

    writer = import_module(writer_module)

    geometry = PackedCylinders(np.array([1.2e-6, 1.5e-6]), np.array([[-3e-6, 0.0], [3e-6, 0.0]]), 12e-6,
                               permeability=1e-5)
    spec = spec_of(geometry)
    envelope = envelope_of("connectom", B0_list=(3.0,), rho2_max=1e-4)
    seed = 41
    coefficients = walk(spec, 64, seed=seed, T_max=0.005, K=8, diffusivity=2e-9, backend="jax", envelope=envelope)
    with TemporaryDirectory(dir=output.parent) as directory:
        shard = Path(directory) / writer.shard_file_name("fixture-shard")
        build_replay_pack(coefficients, id="fixture-shard", envelope=envelope, K=8,
                          license="CC0-1.0", citation="Generated cylinder fixture", out_path=str(shard))
        row = dict(id="cylinders", walk={}, shards=[dict(id="fixture-shard")])
        writer.assemble_pack(row, [shard], output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("writer_module", help="Module exposing the family pack assembly entry point")
    args = parser.parse_args()
    write(args.output.resolve(), args.writer_module)
