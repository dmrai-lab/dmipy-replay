"""Certified weighted reads of the two published myelin mosaic packs."""

import os

import numpy as np
import pytest

import dmipy_replay as dr

pytestmark = [
    pytest.mark.network,
    pytest.mark.skipif(os.environ.get("DMIPY_REPLAY_TEST_NETWORK") != "1",
                       reason="live HTTP check requires DMIPY_REPLAY_TEST_NETWORK=1"),
]


@pytest.mark.parametrize("pack_name, revision, signal, se, variance", [
    ("myelin-mosaic-10k-p16", "f8c22400ff42b50768cc1ff2c970a664f0ec5cd4", 0.539309146, 0.002025564, 1.4999225037641295),
    ("myelin-mosaic-10k-p30", "9e6c6a64732305c5934ae50379019ee22b0beb2f", 0.571816721, 0.003042453, 1.8391437554950387),
])
def test_certified_weighted_read_at_stated_permeability(pack_name, revision, signal, se, variance):
    pack = dr.ReplayPack.open(f"hf://SubstrateCommons/{pack_name}/columnar", revision=revision)
    seq = dr.pgse([[1, 0, 0], [0, 1, 0]], 0.009, 0.020, bvalues=7.5e9, slew_rate=229)
    result = pack.replay_weighted(seq, tissue=dr.Tissue(kappa_target=1e-6), voxels=(2, 7, 0),
                                  v_budget=8, weights_tol=0.25, K=pack.bands_for(seq)[0], complex_signal=True)
    plan = result.plans[0][0][0]
    np.testing.assert_allclose([result.signal[0, 0].real, plan.statistical.value], [signal, se], atol=5e-10, rtol=0)
    np.testing.assert_allclose(plan.v_raw, variance, atol=0, rtol=1e-12)
    for real, imag in result.plans[0]:
        assert real.v_line is not None and real.v_raw <= real.v_line
        assert real.v_raw == imag.v_raw == plan.v_raw
