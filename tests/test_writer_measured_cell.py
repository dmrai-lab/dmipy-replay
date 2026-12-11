"""Strict admission of a simulator-written, measured one-cell pack."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from dmipy_replay import pgse, read_rpk


def test_writer_measured_cell_opens_strictly():
    data = Path(__file__).parent / "data" / "measured_cell"
    checksum, name = (data / "SHA256SUMS").read_text().split()
    path = data / name
    assert sha256(path.read_bytes()).hexdigest() == checksum
    pack = read_rpk(path)
    fidelity = pack.fidelity
    summary = fidelity["per_voxel"]
    assert summary["grid"]["shape"] == [1, 1, 1]
    assert summary["pools"] == [0, 3]
    duration = pack.meta["walk_params"]["T_max"]
    waveform = pgse([[1, 0, 0]], duration / 8, duration / 3, gradient_strengths=0.0, TE=duration / 2)
    for pool in summary["pools"]:
        np.testing.assert_allclose(pack.replay(waveform, compartment=pool), [1.0])
    assert "scope" not in summary
    assert fidelity["certified"] == "measured"
    assert summary["floor_max"] >= fidelity["floor_max"]
    table = pack.arrays["voxel_certificate"]
    assert table.shape == (1, 2, 3)
    np.testing.assert_array_equal(pack.arrays["voxel_ijk"], [[0, 0, 0]])
    np.testing.assert_array_equal(table[0, :, 0], [52, 12])
    assert np.isfinite(table[0, :, 1]).all()
    assert np.isnan(table[0, :, 2]).all()
