"""Build the coded and float columnar layouts from the same 64 source walkers.

Run `python make_fixture.py WRITER_CHECKOUT WORK_DIR OUTPUT_DIR` with the
writer installed. The archives, coded source shards and SHA256SUMS go in OUTPUT_DIR.
Each archive extracts to a complete layout with the manifest at its root.
"""
import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
import sys
from zipfile import ZipFile, ZipInfo

import numpy as np

PUBLIC_ID = "analytic/myelinated-cylinder-cell"


def build_shards(work, coding, source):
    """Write two shards of the committed walk, keeping its original walker indices."""
    from dmipy_sim.coefficient_walk import CoefficientWalk
    from dmipy_sim.replay.bank import FieldCodec, build_replay_pack
    from tests._envelope import walk_envelope

    assert sha256(source.read_bytes()).hexdigest() == "061895e5525e4e743ab080b5f29262a79e5f02913407fb151973bda4b4a5b899"
    walk = CoefficientWalk.load(str(source))
    spec = walk.spec
    provenance = {k: v for k, v in (spec.provenance or {}).items() if k != "constructor"}
    walk = replace(walk, spec=replace(spec, id=PUBLIC_ID, provenance=provenance))
    if coding == "plain":
        walk = walk.window(0)
    quantised = coding != "float"
    work.mkdir(parents=True, exist_ok=True)
    packs, paths = [], []
    for i, rows in enumerate(np.array_split(np.arange(walk.n_walkers), 2)):
        shard = replace(walk.take(rows), first_walker=walk.first_walker + int(rows[0]))
        path = work / f"shard-{i}.rpk"
        field = ((2, 10), (4, 16)) if quantised else None
        if coding == "coded" and i == 1:
            pm = packs[0].meta["compression"]["channels"]["susc_field_basis"]
            kept, *linked = pm["linked"]
            # Keep one of the first shard's linked channels as codes in this shard.
            field = FieldCodec(8, [*pm["channels"], kept["channel"]], linked, [kept])
        packs.append(build_replay_pack(
            shard, id=f"origin-runs-shard-{i}", license="CC0-1.0", citation="test fixture",
            envelope=walk_envelope(of=walk.spec), out_path=str(path), device="numpy",
            position_container=((3, 12),) if quantised else None,
            field_container=field,
            blt_container=None, host_dither=coding == "coded", link_field=coding == "coded",
        ))
        paths.append(path)
    return packs, paths


def grid_for(pack):
    """Split the fixture's periodic cell into four start voxels."""
    from dmipy_replay.phantom import Grid

    domain = pack.meta["substrate"]["domain"]
    from dmipy_sim.replay.bank import cell_grid

    cell = cell_grid(domain)
    size = np.asarray(cell.step_m) / [2, 2, 1]
    origin = np.asarray(cell.corner_m) + size / 2
    return Grid(shape=(2, 2, 1), voxel_size_m=tuple(size), origin_m=tuple(origin))


def layout_files(layout):
    """The published layout files, omitting the writer's resumable work state."""
    return [p for p in sorted(layout.rglob("*")) if p.is_file()
            and p.relative_to(layout).parts[0] not in ("state", "scratch", "state.json", "state.npz")]


def build_layout(work, coding, source):
    from dmipy_sim.replay.consolidate import consolidate_shard_set

    packs, paths = build_shards(work / "shards", coding, source)
    layout = work / "layout"
    consolidate_shard_set(paths, layout, grid=grid_for(packs[0]), id="origin-runs-fixture", sub=(2, 2, 1), cap_bytes=2048)
    return layout, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("writer_checkout", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.writer_checkout.resolve()))
    source = args.writer_checkout / "tests" / "data" / "host_dither" / "cell_walk.safetensors"
    args.output.mkdir(parents=True, exist_ok=True)
    sums = []
    for coding in ("coded", "float"):
        layout, shards = build_layout(args.work / coding, coding, source)
        archive = args.output / f"{coding}.zip"
        with ZipFile(archive, "w") as pack:
            for path in layout_files(layout):
                pack.writestr(ZipInfo(path.relative_to(layout).as_posix()), path.read_bytes())
        sums.append(f"{sha256(archive.read_bytes()).hexdigest()}  {archive.name}")
        if coding == "coded":
            for shard in shards:
                target = args.output / shard.name
                copyfile(shard, target)
                sums.append(f"{sha256(target.read_bytes()).hexdigest()}  {target.name}")
    (args.output / "SHA256SUMS").write_text("\n".join(sums) + "\n")


if __name__ == "__main__":
    main()
