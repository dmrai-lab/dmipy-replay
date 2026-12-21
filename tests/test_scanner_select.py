"""``ScannerSequence.select`` against full evaluation followed by slicing, for every kind of row-indexed
concomitant record the public accessors accept (an ndarray phase, a flat phase, an array of positions)."""
from dataclasses import replace

import numpy as np
import pytest

from dmipy_replay import sequences

DIRS = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def _seq():
    return sequences.pgse(DIRS.tolist(), 35e-3, 42e-3, bvalues=[0.5e9] * 3, n_t=200).with_concomitant(
        np.array([0.01, 0.02, 0.03]), 0.064)


@pytest.mark.parametrize("phase", [
    np.array([[0.1], [0.2], [0.3]]),                  # (3, 1) ndarray: the review's case
    np.array([0.1, 0.2, 0.3]),                        # flat ndarray
    (0.1, 0.2, 0.3),                                  # the (n,) tuple
    ((0.1,), (0.2,), (0.3,)),                         # what with_concomitant records
])
def test_select_of_an_array_backed_concomitant_phase_matches_the_full_evaluation(phase):
    seq = _seq()
    seq = replace(seq, concomitant=dict(seq.concomitant, phase_rad=phase))
    full = seq.concomitant_phase_rad
    for rows in ([2, 0], [1], [0, 0, 2]):
        got = seq.select(rows).concomitant_phase_rad
        np.testing.assert_array_equal(got, full[rows])
    np.testing.assert_array_equal(seq.select([2, 0]).concomitant_phase_rad.ravel(), [0.3, 0.1])


@pytest.mark.parametrize("pos", [np.array([[0.01, 0, 0], [0, 0.02, 0], [0, 0, 0.03]]),     # (3, 3) per measurement
                                 np.array([0.01, 0.02, 0.03]),                             # one point, n_meas == 3
                                 (0.01, 0.02, 0.03)])
def test_select_reads_a_position_array_as_the_accessor_does(pos):
    seq = _seq()
    seq = replace(seq, concomitant=dict(seq.concomitant, position_m=pos))
    full = np.asarray(seq.concomitant["position_m"], float).reshape(-1, 3)
    got = np.asarray(seq.select([2, 0]).concomitant["position_m"], float).reshape(-1, 3)
    want = full[[2, 0]] if full.shape[0] == 3 else full
    np.testing.assert_array_equal(got, want)


def test_select_of_the_regular_tuple_record_is_unchanged():
    seq = _seq()
    sub = seq.select([2, 0])
    np.testing.assert_array_equal(sub.concomitant_phase_rad, seq.concomitant_phase_rad[[2, 0]])
    assert sub.concomitant["B0_T"] == seq.concomitant["B0_T"]
