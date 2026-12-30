"""Make ``reference_readout_instant.npz``: this client's own numbers for the four parity scenarios whose readout is not
on a block end of the pack they read.

The frozen reference (``reference.npz``, dmipy-sim ``8d7b97f``) reads a readout at the nearest end of a stored block,
up to half a block early or late. ``replay_bloch`` reads it at its own instant, so for these scenarios the record is
this client's own, as for the scenarios under ``client_scenarios``. Run from the repository root::

    python tests/data/make_reference_readout_instant.py tests/data/reference_readout_instant.npz
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dmipy_replay as dr                                   # noqa: E402
from scenarios import SCENARIOS                              # noqa: E402

MOVED = ("bloch_b1", "bloch_train", "bloch_offresonance", "long_te_bloch")
NS = SimpleNamespace(pgse=dr.pgse, pgste=dr.pgste, ogse=dr.ogse, gre=dr.gre, cpmg=dr.cpmg, Tissue=dr.Tissue)


def main(out):
    packs, values = {}, {}
    for name, key, fn in SCENARIOS:
        if name in MOVED:
            if key not in packs:
                packs[key] = dr.read_rpk(Path(__file__).parent / f"{key}.rpk", allow_uncertified=True)
            values[name] = np.asarray(fn(NS, packs[key]))
    assert sorted(values) == sorted(MOVED)
    np.savez(out, **values)


if __name__ == "__main__":
    main(sys.argv[1])
