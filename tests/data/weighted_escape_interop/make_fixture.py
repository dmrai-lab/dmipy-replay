"""Build the exact-value fixture through the ordinary simulator pack writer."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from dmipy_replay import read_rpk
from dmipy_sim.replay.weighted_field import decode_weighted_field, descriptor, plan_weighted_field
from tests.replay.test_weighted_field import TEST_HOST, grouped_fixture, make_pack


def name_synthetic_substrate(path):
    """Use public fixture labels without changing any stored tensor byte."""
    data = path.read_bytes()
    header_end = 8 + int.from_bytes(data[:8], "little")
    header = json.loads(data[8:header_end])
    meta = json.loads(header["__metadata__"]["rpk"])
    meta["substrate"]["id"] = "weighted-escape-fixture"
    meta["substrate"]["provenance"]["constructor"] = "grouped_escape_fixture"
    header["__metadata__"]["rpk"] = json.dumps(meta)
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(len(encoded).to_bytes(8, "little") + encoded + data[header_end:])



def main(directory):
    directory.mkdir(parents=True, exist_ok=True)
    walk, envelope, weights, measured_plan, _ = grouped_fixture()
    group = walk.weighted_groups[1]
    coefficients = np.asarray(group["coeffs"])
    _, _, column, component, mode = np.unravel_index(np.abs(coefficients).argmax(), coefficients.shape)
    peaks = np.asarray(measured_plan["pilot"]["a_max"]).copy()
    peaks[group["columns"][column], component, mode] *= 0.05
    plan = plan_weighted_field(peaks[None], TEST_HOST, seed=walk.seed, headroom=1.)
    path = directory / "writer-escape-fixture.rpk"
    make_pack(walk, envelope, weighted_field_plan=plan, out_path=str(path))
    reference = directory / "writer-escape-decoded.npz"
    legacy = directory / "legacy-writer-escape-fixture.rpk"
    pack = read_rpk(path)
    channel = descriptor(pack.meta)
    decoded = {}
    count = 0
    for window in range(walk.n_windows):
        for group, original in enumerate(walk.weighted_groups):
            base = f"s{window}/" if window else ""
            base += f"weighted_field_g{group}_codes"
            keys = np.asarray(pack.arrays[base + "_escape_index"])
            values = decode_weighted_field(pack.arrays, channel, expected_weights=weights, window=window, group=group)
            escaped = np.asarray(original["coeffs"])[:, window][tuple(keys.T)]
            assert values[tuple(keys.T)].tobytes() == escaped.astype(np.float64).tobytes()
            count += len(keys)
            decoded[f"w{window}_g{group}"] = values.astype("<f8")
    assert count == 33
    if legacy.exists():
        original = read_rpk(legacy)
        for key in original.arrays:
            if key.endswith(("_codes", "_escape_index", "_escape_value")):
                assert pack.arrays[key].tobytes() == original.arrays[key].tobytes(), key
    np.savez(reference, **decoded)
    name_synthetic_substrate(path)
    if legacy.exists():
        name_synthetic_substrate(legacy)
    files = (path, reference, legacy) if legacy.exists() else (path, reference)
    (directory / "SHA256SUMS").write_text("".join(
        f"{sha256(file.read_bytes()).hexdigest()}  {file.name}\n" for file in files
    ))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
