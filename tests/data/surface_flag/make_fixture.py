"""Build the reflecting-slab fixture with the bank and columnar assembler.

With the writer and its dependencies installed, run this script with
``--scratch`` pointing to an empty working directory. The checked-in SHA-256
inventory covers the honest layout. Negative tests use copies of that layout.
"""
import argparse
import hashlib
from pathlib import Path


def build(scratch):
    from dmipy_replay import envelope_of
    from dmipy_replay.phantom import Grid
    from dmipy_sim import Box1D, build_replay_pack, walk
    from dmipy_sim.replay.consolidate import Consolidator

    destination = Path(__file__).resolve().parent
    layout = destination / "layout"
    scratch.mkdir(parents=True, exist_ok=True)
    env = envelope_of("connectom").replace(G_max=1.0, band_hz=2000.0)
    grid = Grid(shape=(1, 1, 1), voxel_size_m=(6e-6, 48e-6, 48e-6), origin_m=(3e-6, 0.0, 0.0))
    slab = Box1D(6e-6)
    cw = walk(slab, 32, T_max=0.004, block_h=0.00025, K=8, seed=3,
              envelope=env, diffusivity=2e-9, require_gpu=False)
    pack = build_replay_pack(cw, id="surface-fixture/slab", license="CC0-1.0", citation="Reflecting slab fixture",
                             envelope=env, K=8, voxel_grid=grid, blt_container=None, device="numpy",
                             out_path=str(scratch / "slab.rpk"))
    assert pack.has_surface and pack.replay_envelope["surface_relaxivity"] is False
    writer = Consolidator(str(layout), scratch=str(scratch), grid=grid)
    writer.add("slab.rpk", pack)
    writer.finish("surface-fixture")
    files = sorted(path for path in layout.rglob("*") if path.is_file())
    (destination / "SHA256SUMS").write_text(
        "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(destination).as_posix()}\n"
                for path in files), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    build(parser.parse_args().scratch)
