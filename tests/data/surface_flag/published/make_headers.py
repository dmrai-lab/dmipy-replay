"""Extract surface admission headers from a published converted and columnar manifest.

Pass the original manifest JSON files as positional arguments in that order.
The output preserves the contact metadata and endpoint shapes without the
column part tables or arrays.
"""
import argparse
import hashlib
import json
from pathlib import Path


def extract(path):
    manifest = json.loads(path.read_bytes())
    meta = manifest["meta"]
    envelope = meta["replay_envelope"]
    contact = meta["compression"]["channels"]["boundary_local_time"]
    return {
        "meta": {
            "replay_envelope": {
                "surface_relaxivity": envelope["surface_relaxivity"],
                "tissue": {"rho2_over_D_max": envelope["tissue"]["rho2_over_D_max"]},
            },
            "compression": {"channels": {"boundary_local_time": contact}},
        },
        "columns": {
            name: {"shape": manifest["columns"][name]["shape"]}
            for name in ("blt_start", "blt_endpoint")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("converted", type=Path)
    parser.add_argument("columnar", type=Path)
    args = parser.parse_args()
    destination = Path(__file__).resolve().parent
    checksums = []
    for kind, source in sorted(vars(args).items()):
        filename = f"{kind}.json"
        header = (json.dumps(extract(source), indent=2, sort_keys=True) + "\n").encode("utf-8")
        (destination / filename).write_bytes(header)
        checksums.append(f"{hashlib.sha256(header).hexdigest()}  {filename}\n")
    (destination / "SHA256SUMS").write_text("".join(checksums), encoding="utf-8")


if __name__ == "__main__":
    main()
