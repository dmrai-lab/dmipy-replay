"""Generate an idealised-position fixture through the public simulator writer."""
from pathlib import Path
import hashlib
import sys

from dmipy_sim import FreeDiffusion, walk
from dmipy_sim.replay.bank import build_replay_pack

path = Path(sys.argv[1])
geometry = FreeDiffusion()
spec = geometry.spec.replace(D={"extra": 2e-9})
entries = [
    dict(kind="instant", time_s="0"),
    dict(kind="instant", time_s="1/100"),
    dict(kind="instant", time_s="1/10"),
    dict(kind="stretch", from_s="0", to_s="1/100"),
    dict(kind="stretch", from_s="9/100", to_s="1/10"),
]
result = walk(spec, 4096, "1/10", seed=2831, require_gpu=False, position_integrals={
    "entries": entries,
    "anchor_s": "1/100",
    "q_rad_per_m_max": 1e6,
    "gradient_t_per_m_max": 1.2,
    "rounding_budget": 3**0.5 * 1e-3,
})
pack = build_replay_pack(result, id="ideal-position-example", license="CC0-1.0", citation="", out_path=path)
path.with_suffix(".sha256").write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")

for entry in pack.meta["compression"]["channels"]["position_integrals"]["entries"]:
    stream, chunks = entry["stream"], entry["chunks"]
    size = 0 if stream is None else pack.arrays[stream].nbytes + pack.arrays[chunks].nbytes
    print(entry["kind"], entry.get("time_s", entry.get("from_s")), entry["bits"], size / result.n_walkers,
          entry["rounding_phase_max"], entry["rounding_max"])
