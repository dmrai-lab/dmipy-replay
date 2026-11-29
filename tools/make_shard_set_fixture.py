"""Write the shard-set fixture of ``tests/test_columnar_shard_set.py`` with dmipy-sim (CPU, seconds).

Three shards of one walk (seeds 11, 12, 13; 40, 40 and 32 walkers) of the periodic cell of four packed cylinders with
MT binding that dmipy-sim's ``tests/replay/test_consolidate_shard_set.py`` walks -- the binding an events stream,
``bound_events_*`` -- consolidated by ``dmipy_sim.replay.consolidate.consolidate_shard_set`` on its 2 x 2 x 1 grid with
a 2 x 2 x 1 sub-cell refinement, 600-byte parts and the default fidelity (no ``per_voxel.floor_median``, named under
``fidelity.absent``). The fixture is the layout (``layout/``: ``manifest.json``, ``index.json``, ``columns/``) and the
three shards (``shards/shard-<i>.rpk``) its rows came from; the writer's resumable state is kept outside it.

    PYTHONPATH=.:DMIPY_SIM python tools/make_shard_set_fixture.py DMIPY_SIM tests/data/shard_set

``DMIPY_SIM`` is a dmipy-sim checkout (its ``tests`` helpers state the walk's certificate and containers); the fixture
was written at dmipy-sim ``b5339259`` (the layout's ``meta.provenance.code.commit``).
"""
import os
import sys
import tempfile

WALKERS = (40, 40, 32)
SEEDS = (11, 12, 13)


def main(sim_root, out):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    sys.path.insert(0, os.path.abspath(sim_root))
    from tests.replay import test_consolidate_shard_set as T            # the cell, the grid and the sub-cells
    from tests._envelope import shard_containers, stated
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_sim.replay import consolidate as con
    from dmipy_sim.replay.bank import build_replay_pack

    shards_dir = os.path.join(out, "shards"); os.makedirs(shards_dir, exist_ok=True)
    geo, paths, packs = T._cell(), [], []
    for i, (n, seed) in enumerate(zip(WALKERS, SEEDS)):
        w = _walk_geometry(n, 2e-9, geo, 2e-3, 5e-5, seed=seed, require_gpu=False, K=8, kappa_MT=4e-5, dwell_time=1e-3,
                           equilibrate_binding="off")
        p = os.path.join(shards_dir, f"shard-{i}.rpk")
        packs.append(build_replay_pack(w, id=f"t/shard-{i}", license="x", citation="x", out_path=p, **stated(of=w),
                                       **shard_containers(packs[:1])))
        paths.append(p)
        if os.path.exists(p + ".run.json"):
            os.remove(p + ".run.json")                                   # the walk's run record: not read by the tests
    with tempfile.TemporaryDirectory() as state:
        con.consolidate_shard_set(paths, os.path.join(out, "layout"), grid=T.GRID, id="t/set", sub=T.SUB, cap_bytes=600,
                                  state_dir=state)
    print(con.verify_shard_set(os.path.join(out, "layout")))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
