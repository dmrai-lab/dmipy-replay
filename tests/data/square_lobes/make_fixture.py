"""Regenerate the CPU fixtures with dmipy-sim's walk and replay pack builder."""
import hashlib
from pathlib import Path

from dmipy_sim import FreeDiffusion, PackedCylinders, walk
from dmipy_sim.engine.physics import sub_step_rules
from dmipy_sim.replay.bank import build_replay_pack
from dmipy_sim.spec import spec_of

ROOT = Path(__file__).parent
D = 2.3e-9
EDGES = [0.0, 0.0025, 0.010, 0.0125, 0.080, 0.0825]
BLOCK = 0.0025


def main():
    checks = []
    for case, radius in (("free", None), ("cylinder_1um", 1e-6), ("cylinder_3um", 3e-6)):
        geometry = FreeDiffusion() if radius is None else PackedCylinders(
            [radius], [[0.0, 0.0]], 4 * radius, pool="intra")
        spec = spec_of(geometry)
        spec = spec.replace(D={pool.name: D for pool in spec.pools})
        count = max(582, max(sub_step_rules(geometry, D, BLOCK, f_band=0.0).values()))
        plan = dict(edges_s=EDGES, step_s=BLOCK / count, block_s=BLOCK, sub_steps=count,
                    gradient_t_per_m_max=1.2, band_hz=None, pulse_shapes=["square"], rounding_budget=0.0002,
                    position_source="position_integrals", integral_storage="stretches",
                    sequence_notice="square lobes, not playable on a scanner")
        result = walk(spec, 256, 0.100, seed=2831, backend="jax", require_gpu=False, position_integrals=plan)
        file = ROOT / f"{case}.rpk"
        build_replay_pack(result, id=case, license="CC0-1.0", citation="", out_path=file)
        checks.append(f"{hashlib.sha256(file.read_bytes()).hexdigest()}  {file.name}")
    (ROOT / "SHA256SUMS").write_text("\n".join(checks) + "\n")


if __name__ == "__main__":
    main()
