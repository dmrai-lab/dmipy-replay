"""Walk an isolated sphere or cylinder with dmipy-sim on the CPU and write it as a replay pack.

Used for the orbit-average measurement (``tools/measure_orbit_variance.py``) and for the committed sphere fixture
``tests/data/sphere.rpk`` (2000 walkers; radius 5 um; D = 2e-9 m^2/s; T = 40 ms; seed 3). Reader tests use the
committed pack and never call this tool.

    python tools/make_orbit_packs.py sphere 2000 sphere.rpk
    python tools/make_orbit_packs.py cylinder 20000 cylinder.rpk --radius 5e-6

The cylinder's axis is z. Needs dmipy-sim and JAX on the CPU (``JAX_PLATFORMS=cpu``).
"""
import argparse
import dataclasses
import hashlib
from pathlib import Path

D0 = 2e-9
T = 0.04
BAND_HZ = 800.0
SEED = 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("sphere", "cylinder"))
    ap.add_argument("n_walkers", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--radius", type=float, default=5e-6)
    args = ap.parse_args(argv)

    import dmipy_sim as d
    from dmipy_replay import Envelope
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_sim.replay.bank import build_replay_pack
    from dmipy_sim.replay.compression import certificate_settings

    env = Envelope(name="orbit-average", band_hz=BAND_HZ, G_max=1.0, B0_list=(3.0,), chi_max=1e-6, rho2_max=None,
                   max_refocusing_pulses=1)
    geometry = d.Sphere(args.radius) if args.kind == "sphere" else d.Cylinder(args.radius, [0.0, 0.0, 1.0])
    walk = _walk_geometry(args.n_walkers, D0, geometry, T_max=T, seed=SEED, tiers="all", field_basis=None,
                          K=env.mode_count(T), envelope=certificate_settings(env, None), f_band=env.band_hz,
                          require_gpu=False)
    walk = dataclasses.replace(walk, geometry=geometry, spec=geometry.spec, envelope=env)
    build_replay_pack(walk, id=f"fixture/orbit-{args.kind}", license="CC-BY-4.0", citation="dmipy-replay test fixture",
                      envelope=env, diffusivity=D0, out_path=str(args.out))
    raw = args.out.read_bytes()
    print(f"{hashlib.sha256(raw).hexdigest()}  {len(raw):7d}  {args.out}")


if __name__ == "__main__":
    main()
