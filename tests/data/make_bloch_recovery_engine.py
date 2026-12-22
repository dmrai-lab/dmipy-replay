"""Writes ``bloch_recovery_engine.npz``: the values of the writer's forward vector-Bloch integrator on the
sealed-cylinder geometry of ``cylinder.rpk`` (radius 2 um, D 2e-9 m^2/s, reflecting wall), playing a
store-and-recall train with a finite T1 -- a schedule whose read sees the longitudinal regrowth during the
mixing time. Two measurement rows: an encoded row (gradient lobes either side of the store) and a b = 0
reference row.

The integrator's readout sits one step later than the replay's block-end readout, so the sequence is played
with one extra zero sample at the end and the readout on the last block: both sides then cover the same
interval ``[0, 251*dt]``. The replay side is ``tests/test_bloch_longitudinal.py``
(``test_the_forward_engine_recovers_on_a_sealed_cylinder``), which compares its walker mean with these
values inside three standard errors of the difference.

Run it from the repository root on the commit being recorded, with the writer's checkout importable (and its
jax) and this checkout on the path -- the sequence is built with this checkout's ``ScannerSequence``:

    JAX_PLATFORMS=cpu PYTHONPATH=<dmipy-sim checkout>:<this checkout> \\
        python tests/data/make_bloch_recovery_engine.py

writes ``tests/data/bloch_recovery_engine.npz`` and prints its sha256. Nothing here runs at test time; the
committed file is the fixture and its sha256 is the pin. Writer: dmipy-sim at commit
481d13f9f00ef537f2c28e1284042aabbc096fdb (public).
"""
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
T1, T2 = 0.8, 0.09
N_ENGINE = 4000
SEEDS = (0, 1)


def sequence(dt):
    """The store-and-recall train on the pack's own grid: excitation at block 0, a lobe, the store at block
    10, the mixing time, the recall at block 110, the second lobe, and one extra zero sample so the readout
    on the last block covers the same interval as the integrator's last step. Row 0 is encoded, row 1 is
    the b = 0 reference."""
    import dmipy_replay as dr
    from dmipy_replay.acquisition.rf import RFEvent

    n_t = 252
    G = np.zeros((2, n_t, 3))
    G[0, 2:10, 0] = 0.1
    G[0, 112:120, 0] = 0.1
    rf = [RFEvent(0.0, 90.0, "Mz→Mxy", axis_deg=90.0),
          RFEvent(10 * dt, 90.0, "store", axis_deg=90.0),
          RFEvent(110 * dt, 90.0, "recall", axis_deg=90.0)]
    seq = dr.ScannerSequence(G, dt, rf=rf, readout=(n_t - 1,))
    return seq, G, rf


def main():
    import dmipy_replay as dr
    from dmipy_sim import Cylinder
    from dmipy_sim.engine.bloch import _simulate_bloch

    pack = dr.read_rpk(HERE / "cylinder.rpk", allow_uncertified=True)
    dt = pack.dt
    seq, G, rf = sequence(dt)
    # the integrator reads its last step, one dt past the replay's block-end readout: play it one sample
    # shorter so both cover [0, 251*dt]
    seq_engine = dr.ScannerSequence(G[:, :-1], dt, rf=rf, readout=(G.shape[1] - 2,))
    geom = Cylinder(radius=2e-6, orientation=(0, 0, 1))
    engine = np.stack([np.asarray(_simulate_bloch(N_ENGINE, 2e-9, seq_engine, geom, T1=T1, T2=T2, M0=1.0,
                                                  seed=seed, require_gpu=False))
                       for seed in SEEDS])
    out = HERE / "bloch_recovery_engine.npz"
    np.savez(out, G=G, dt=dt, readout=np.int64(G.shape[1] - 1),
             rf=np.array([(e.t_s, e.flip_deg, e.axis_deg) for e in rf]),
             rf_label=np.array([e.label for e in rf]),
             engine=engine, n_engine=np.int64(N_ENGINE), seeds=np.array(SEEDS),
             T1=T1, T2=T2)
    print(sha256(out.read_bytes()).hexdigest(), out.name)


if __name__ == "__main__":
    main()
