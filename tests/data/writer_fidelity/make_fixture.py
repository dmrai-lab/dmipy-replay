"""Generate this fixture with the simulator's normal writer and test dependencies.

Run with the simulator environment's Python and pass the simulator checkout
as the positional argument.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sim_checkout", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.sim_checkout.resolve()))

    from dmipy_replay import envelope_of
    from dmipy_sim import PackedCylinders, walk
    from dmipy_sim.replay.bank import build_replay_pack

    here = Path(__file__).resolve().parent
    output = here / "whole-cell.rpk"
    geometry = PackedCylinders([2e-6], [[0.0, 0.0]], 8e-6)
    envelope = envelope_of("connectom", B0_list=(), chi_max=None, rho2_max=None)
    coefficients = walk(geometry.spec, 96, T_max=8e-3, block_h=2.5e-4, diffusivity=2e-9, seed=7,
                        envelope=envelope, require_gpu=False)
    build_replay_pack(coefficients, id="fixture/whole-cell", license="CC0-1.0", citation="test fixture",
                      out_path=str(output))
    (here / "SHA256SUMS").write_text(f"{sha256(output.read_bytes()).hexdigest()}  {output.name}\n")
    output.with_suffix(".rpk.run.json").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
