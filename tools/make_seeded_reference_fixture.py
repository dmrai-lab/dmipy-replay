"""Generate the seeded reference fixture in the writer's CPU development environment.

Pass the writer checkout and a scratch directory. This tool uses the writer's
two-voxel recipe helper and normal plan, walk and assembly functions. Reader
tests use the committed pack and never call this tool.
"""
import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("writer_checkout", type=Path)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.writer_checkout.resolve() / "tests"))

    from dmipy_replay import ReplayPack
    from dmipy_replay.replay.container import read_safetensors
    from dmipy_sim.replay.bank import build_replay_pack
    from family_helpers import FLEET
    from test_voxel_seeding import _beta_recipe, _sizing, _spec, fam, vs

    # Relative recipe paths are preserved in pack provenance.
    os.chdir(args.scratch)
    recipe = _beta_recipe(Path("."), counts=(8, 9), shard_walkers=9, pack_id="seeded-reference")
    inline = recipe["packs"][0]["spec"]["inline"]
    inline["id"] = "analytic/seeded-reference-cell"
    inline["provenance"].pop("constructor", None)
    recipe = fam.load_recipe(recipe)
    plan = fam.plan_family(recipe, _sizing(), None, fleet=FLEET)
    fam.check_plan(plan, recipe)
    row, = plan["packs"]
    spec = _spec(recipe)
    grid = vs.partition_grid(row["partition"], spec.to_dict()["domain"])
    build = partial(build_replay_pack, voxel_grid=grid)
    shards = Path("shards")
    paths = []
    for shard in row["shards"]:
        record = fam.walk_shard(recipe, plan, shard["id"], spec, shards, backend="jax", build=build)
        paths.append(shards / record["file"])

    def load_shard(path):
        # The assembly inputs lack the merged beta table and certificate.
        # Let the writer verify the shard columns within assemble_pack.
        arrays, header = read_safetensors(path)
        return ReplayPack(arrays, json.loads(header["rpk"]))

    out = Path("seeded_reference.rpk")
    assembled = fam.assemble_pack(row, paths, out, load=load_shard)
    print(json.dumps(assembled, indent=2))
    for path in [Path("counts.json"), Path("beta.json"), *paths, out]:
        raw = path.read_bytes()
        print(f"{hashlib.sha256(raw).hexdigest()}  {len(raw):7d}  {path}")


if __name__ == "__main__":
    main()
