"""Generate the sealed-cylinder fixture through the public simulator writer.

Water inside one cylinder of radius 3 um along z, D = 1.7e-9 m^2/s, 2048 walkers to 1/20 s, anchor at 1/200 s, instants at 0,
1/200, 3/200 and 9/200 s, stretches over [1/200, 3/200] and [7/200, 9/200] s. Along the axis the water is free, across it is
held, so a read that forgets the pack's orientation shows. Run with the simulator's own environment.
"""
from pathlib import Path
import hashlib
import sys

from dmipy_sim import walk
from dmipy_sim.geometry import Cylinder
from dmipy_sim.replay.bank import build_replay_pack

path = Path(sys.argv[1])
spec = Cylinder(radius=3e-6, orientation=(0, 0, 1)).spec
spec = spec.replace(D={pool.name: 1.7e-9 for pool in spec.pools})
entries = [dict(kind="instant", time_s=t) for t in ("0", "1/200", "3/200", "9/200")]
entries += [dict(kind="stretch", from_s=a, to_s=b) for a, b in (("1/200", "3/200"), ("7/200", "9/200"))]
result = walk(spec, 2048, "1/20", seed=4, require_gpu=False, position_integrals={
    "entries": entries, "anchor_s": "1/200", "q_rad_per_m_max": 2e6, "gradient_t_per_m_max": 1.0, "rounding_budget": 1e-3})
build_replay_pack(result, id="cylinder-example", license="CC0-1.0", citation="", out_path=str(path))
digest = hashlib.sha256(path.read_bytes()).hexdigest()
sums = path.parent / "SHA256SUMS"
lines = [line for line in sums.read_text().splitlines() if line.split()[-1] != path.name]
sums.write_text("\n".join([*lines, f"{digest}  {path.name}"]) + "\n")
print(digest, path.stat().st_size)
