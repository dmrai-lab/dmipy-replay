"""Generate the column-and-bands fixture through the public simulator writer.

The pack stores the idealised column (feature ``position_integrals/2``) **and** the ordinary
position bands beside it — the walk was walked with a caller-supplied ``envelope``, so the
bands are stored when asked for, the form `docs/ideal-pulses.md` describes. Free diffusion,
D = 2e-9 m^2/s, 2048 walkers on a 1/4000 s grid to 1/50 s, anchor at 1/100 s, instants at
0, 1/200, 1/100, 3/200, 1/50 s and stretches over the four 1/200 s pieces between them;
16 bands per window at 400 Hz. Run with the simulator's own environment (``dmipy_sim``
importable); the reader's tests open the file and check it against its sha256.
"""
from pathlib import Path
import hashlib
import sys

from dmipy_replay import Envelope
from dmipy_sim import FreeDiffusion, walk
from dmipy_sim.replay.bank import build_replay_pack

path = Path(sys.argv[1])
geometry = FreeDiffusion()
spec = geometry.spec.replace(D={"extra": 2e-9})
entries = [
    dict(kind="instant", time_s="0"),
    dict(kind="instant", time_s="1/200"),
    dict(kind="instant", time_s="1/100"),
    dict(kind="instant", time_s="3/200"),
    dict(kind="instant", time_s="1/50"),
    dict(kind="stretch", from_s="0", to_s="1/200"),
    dict(kind="stretch", from_s="1/200", to_s="1/100"),
    dict(kind="stretch", from_s="1/100", to_s="3/200"),
    dict(kind="stretch", from_s="3/200", to_s="1/50"),
]
envelope = Envelope("requested band", 400.0, 1.2, (), None, None, None)
result = walk(spec, 2048, "1/50", seed=2831, require_gpu=False, envelope=envelope, position_integrals={
    "entries": entries,
    "anchor_s": "1/100",
    "step_s": "1/4000",
    "q_rad_per_m_max": 1e6,
    "gradient_t_per_m_max": 1.2,
    "rounding_budget": 3 ** 0.5 * 1e-3,
})
pack = build_replay_pack(result, id="column-and-bands-example", license="CC0-1.0", citation="",
                         out_path=str(path))
digest = hashlib.sha256(path.read_bytes()).hexdigest()
path.with_suffix(".sha256").write_text(f"{digest}  {path.name}\n")
sums = path.parent / "SHA256SUMS"
lines = [line for line in sums.read_text().splitlines() if line.split()[-1] != path.name] if sums.exists() else []
lines.append(f"{digest}  {path.name}")
sums.write_text("\n".join(lines) + "\n")

record = pack.meta["walk_params"]["position_integrals"]
print("walkers:", pack.n_walkers, "bytes:", path.stat().st_size)
print("band_hz:", record["band_hz"], "bands_per_window:", record["bands_per_window"],
      "start_position:", record.get("start_position"))
print("K:", pack.K, "windows:", pack.meta["walk_params"]["windows"])
for entry in record["entries"]:
    stream = entry["stream"]
    size = 0 if stream is None else pack.arrays[stream].nbytes + pack.arrays[entry["chunks"]].nbytes
    print(entry["kind"], entry.get("time_s", entry.get("from_s")), entry["bits"], size, entry["rounding_max"])
print(digest, path.name)
