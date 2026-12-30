"""``replay_bloch`` reads a readout at its own instant, not at the nearest end of a stored block.

The readout of a sequence is a sample of its own grid, at ``i dt_wf``; the pack's blocks are another grid. The
route used to round the readout to the nearest block end, so a readout up to half a block from it was read up to
half a block early or late, silently (0.6 per cent of the signal for a 28 ms train read 0.113 ms off). It now cuts
the piece the readout falls in at the readout and reads the state there.

The oracles are written here: a 90 degree pulse and no gradient leave ``|M_xy| = exp(-t / T2)`` of one spin, so
the signal at the readout instant ``t`` is a number written down, per walker, with no walk in it.
"""
import hashlib
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.acquisition.rf import RFEvent

DATA = Path(__file__).parent / "data"
SHA256 = {
    "cylinder.rpk": None,
    "windows.rpk": "402adfa5b655c6da2ec488874e734414074343ff02b9874e9e238402a591df6b",
}
T2, T1 = 0.05, 0.4


def _pack(name):
    path = DATA / name
    if SHA256[name] is not None:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA256[name]
    return dr.read_rpk(path, allow_uncertified=True)


def _read(pack, t_read, dt_wf, *, flip=90.0, t_pulse=0.0):
    k = int(round(t_read / dt_wf))
    seq = dr.ScannerSequence(np.zeros((1, k + 1, 3)), dt_wf, rf=[RFEvent(t_pulse, flip, "Mz→Mxy", axis_deg=90.0)],
                             readout=(k,))
    tissue = dr.Tissue(T2={p["name"]: T2 for p in pack.meta["substrate"]["pools"]},
                       T1={p["name"]: T1 for p in pack.meta["substrate"]["pools"]})
    return pack.replay_bloch(seq, tissue=tissue, complex_signal=True, per_walker=True)[:, 0], k * dt_wf


@pytest.mark.parametrize("name, dt_wf, blocks", [("cylinder.rpk", 1.0e-4, 30), ("windows.rpk", 5.0e-4, 150)])
@pytest.mark.parametrize("fraction", [0.0, 0.2, 0.5, 0.9])
def test_a_readout_between_block_ends_is_read_where_it_is(name, dt_wf, blocks, fraction):
    """The pack's block is not the sequence's sample: readouts at fractions of a block, in the first window and in
    the second of ``windows.rpk``, read ``exp(-t / T2)`` at their own instant for every walker."""
    pack = _pack(name)
    t_read = (blocks + fraction) * pack.dt
    got, t = _read(pack, t_read, dt_wf)

    np.testing.assert_allclose(np.abs(got), np.exp(-t / T2), rtol=0, atol=1e-12)


def test_the_old_nearest_block_end_would_have_been_wrong_by_what_the_shift_costs():
    """The shift the repair removes is real here: half a block at this T2 is a visible fraction of the signal, so a
    test that read at the nearest block end could not pass."""
    pack = _pack("cylinder.rpk")
    t_read = (30 + 0.45) * pack.dt
    got, t = _read(pack, t_read, 1.0e-5)
    nearest = round(t / pack.dt) * pack.dt
    assert abs(np.exp(-nearest / T2) - np.exp(-t / T2)) > 1e-4 * np.exp(-t / T2)
    np.testing.assert_allclose(np.abs(got), np.exp(-t / T2), rtol=0, atol=1e-12)


def test_a_readout_on_a_block_end_is_read_as_before():
    """A readout that falls on a block's end cuts nothing: the pieces are the block grid's own, and the signal is the
    decay to the end of that block."""
    pack = _pack("cylinder.rpk")
    got, t = _read(pack, 30 * pack.dt, pack.dt)
    np.testing.assert_allclose(np.abs(got), np.exp(-t / T2), rtol=0, atol=1e-12)


def test_a_readout_between_blocks_with_a_pulse_between_them_reads_both_in_place():
    """Two pulses and the readout inside one block. The first 90 (about y) leaves z = 0 and the transverse part along
    x; over ``d1`` the transverse part decays and z regrows to ``1 - exp(-d1 / T1)``. A second 90 about y swaps x
    and z, so the transverse part after it is that regrown z, decayed over ``d2`` to the readout instant."""
    pack = _pack("cylinder.rpk")
    dt_wf = 1.0e-5
    t1, t2, t_read = 10.2 * pack.dt, 10.6 * pack.dt, 10.8 * pack.dt
    k = int(round(t_read / dt_wf))
    rf = [RFEvent(t1, 90.0, "Mz→Mxy", axis_deg=90.0), RFEvent(t2, 90.0, "store", axis_deg=90.0)]
    seq = dr.ScannerSequence(np.zeros((1, k + 1, 3)), dt_wf, rf=rf, readout=(k,))
    tissue = dr.Tissue(T2={p["name"]: T2 for p in pack.meta["substrate"]["pools"]},
                       T1={p["name"]: T1 for p in pack.meta["substrate"]["pools"]})
    got = pack.replay_bloch(seq, tissue=tissue, complex_signal=True, per_walker=True)[:, 0]
    d1, d2 = t2 - t1, k * dt_wf - t2
    want = (1.0 - np.exp(-d1 / T1)) * np.exp(-d2 / T2)
    np.testing.assert_allclose(np.abs(got), want, rtol=0, atol=1e-12)
