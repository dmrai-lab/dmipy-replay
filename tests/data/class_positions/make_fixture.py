"""Rebuild the positions-only CLASS fixture with the writer's slab recipe.

With the writer and its simulation dependencies installed, run with the
writer's tests directory on PYTHONPATH and the output path as an argument:

    PYTHONPATH=/path/to/writer/tests python make_fixture.py positions.rpk

The writer revision is 0ae408c62bdae41b7f130f7b377739409ffdf828.
The fixture uses 64 walkers and the 4 ms window from the CLASS smoke test.
The sidecar stores the raw walk samples and the unquantised bridge coefficients
supplied to the writer, both widened to little-endian float64.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import test_pack_writer as writer_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output.resolve()
    walk_args = dict(n=64, T_max=writer_test.CELL_T, K=writer_test.CELL_K)
    with writer_test.x64():
        walk = writer_test._walk(**walk_args)
        double_walk = writer_test._walk(dtype="float64", **walk_args)
    sidecar = out.with_name("positions_float.npz")
    np.savez_compressed(sidecar, positions=np.asarray(walk.raw_positions, dtype="<f8"),
                        coefficients=np.asarray(walk.position_coeffs[:, 0], dtype="<f8"))
    writer_test.write(walk, out.parent, double_walk=double_walk, sequences=writer_test.CELL_SEQ, out_path=out)
    for path in (out, sidecar):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        path.with_suffix(path.suffix + ".sha256").write_text(f"{digest}  {path.name}\n", encoding="ascii")


if __name__ == "__main__":
    main()
