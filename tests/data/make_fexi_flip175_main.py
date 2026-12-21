"""Writes ``fexi_flip175_main.npz``: the physical gradient, the coherence sign and the effective gate of an existing FEXI
case, ``ste_flip_angles=(175, 90, 90)``, as the code before the variable-flip-angle builder computed them.

Run it from the repository root on the commit being recorded (the fixture was made on the merge base, 94433f4):
``python tests/data/make_fexi_flip175_main.py``. ``tests/test_t1_recovery.py`` rebuilds the case and requires the
same bytes, and checks the file's sha256.
"""
from pathlib import Path

import numpy as np

import dmipy_replay as dr

HERE = Path(__file__).parent


def case():
    seq = dr.fexi([1.0, 0.0, 0.0], 4e-3, 10e-3, 0.1, b_f=[1.0e9], bvalues=[0.8e9], dt=1e-5, slew_rate=np.inf,
                  ste_flip_angles=(175.0, 90.0, 90.0))
    sign = seq.rf.sign(np.arange(seq.n_t) * seq.dt)
    return dict(G=np.asarray(seq.G), sign=sign, effective_gate=np.asarray(seq.effective_gate),
                effective_G=np.asarray(seq.G) * sign[None, :, None])


if __name__ == "__main__":
    np.savez(HERE / "fexi_flip175_main.npz", **case())
