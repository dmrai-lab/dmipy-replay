"""Write the checked-in measured cell pack from the simulator's coefficient-walk fixture.

Run with the simulator environment's Python and pass its checkout as the sole argument.
The assembled pack's substrate labels are anonymized before recording its checksum.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys


def publish_fixture(path):
    from dmipy_replay.replay.container import read_safetensors, write_safetensors

    arrays, header = read_safetensors(path)
    metadata = json.loads(header["rpk"])
    substrate = metadata["substrate"]
    substrate["id"] = "mixed_cell"
    substrate["provenance"]["constructor"] = "mixed_cell"
    header["rpk"] = json.dumps(metadata)
    write_safetensors(path, arrays, header)
    path.with_name("SHA256SUMS").write_text(f"{sha256(path.read_bytes()).hexdigest()}  {path.name}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.simulator.resolve()))

    from dmipy_replay import envelope_of
    from dmipy_sim.coefficient_walk import CoefficientWalk
    from dmipy_sim.engine.accumulate import spec_chi_scale
    from dmipy_sim.replay.bank import build_replay_pack

    source = args.simulator / "tests" / "data" / "host_dither" / "cell_walk.safetensors"
    assert sha256(source.read_bytes()).hexdigest() == "061895e5525e4e743ab080b5f29262a79e5f02913407fb151973bda4b4a5b899"
    walk = CoefficientWalk.load(str(source)).window(0)
    envelope = envelope_of("connectom", B0_list=(7.0,), rho2_max=1e-4, chi_max=spec_chi_scale(walk.spec))
    path = Path(__file__).with_name("measured_cell.rpk")
    build_replay_pack(walk, id="fixture/measured-cell", envelope=envelope, K=walk.K,
                      license="CC0-1.0", citation="test fixture", out_path=str(path))
    publish_fixture(path)
    path.with_suffix(".rpk.run.json").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
