"""Reproduce the sequence samples stored with the paper's reads."""

import json
from pathlib import Path
import struct

import numpy as np
import pytest

from dmipy_replay import sequences
from dmipy_replay.replay.columnar import open_columnar


DATA = Path(__file__).parent / "data"
READS = json.loads((DATA / "seq/paper_sequences.json").read_text())
VOXEL = (2, 7, 0)


def assert_exact(actual, expected, field):
    if isinstance(expected, list):
        for index, (value, stored) in enumerate(zip(actual, expected)):
            assert_exact(value, stored, f"{field}[{index}]")
        if len(actual) != len(expected):
            index = min(len(actual), len(expected))
            value = actual[index] if index < len(actual) else "<missing>"
            stored = expected[index] if index < len(expected) else "<missing>"
            pytest.fail(f"{field}[{index}]: built {value!r}, stored {stored!r}")
    elif isinstance(expected, float):
        assert actual is not None, f"{field}: built None, stored {expected!r} ({expected.hex()})"
        value = float(actual)
        assert struct.pack("<d", value) == struct.pack("<d", expected), (
            f"{field}: built {value!r} ({value.hex()}), "
            f"stored {expected!r} ({expected.hex()})"
        )
    else:
        assert actual == expected, f"{field}: built {actual!r}, stored {expected!r}"


def paper_sequence(family, point):
    direction = [[1.0, 0.0, 0.0]]
    if family == "nexi":
        return sequences.pgse(
            direction, delta=0.009, Delta=point, bvalues=7.5e9, slew_rate=229.0,
        )
    return sequences.fexi(
        direction, delta=0.008, Delta=0.016, t_m=point, b_f=2.13e9,
        bvalues=1.3e9, dt=1e-4, slew_rate=229.0,
    )


@pytest.mark.parametrize(("family", "point"), [
    ("nexi", 0.020), ("nexi", 0.049), ("fexi", 0.005), ("fexi", 0.050),
])
def test_paper_sequence_matches_stored_read(family, point):
    sequence = paper_sequence(family, point)
    encoding = sequence.encoding
    ramp = getattr(encoding, "ramp_time", None)
    actual = {
        "G_x": np.asarray(sequence.G, np.float64)[0, :, 0],
        "rf": [[rf.t_s, rf.flip_deg, str(rf.label)] for rf in sequence.rf],
        "TE": np.asarray(encoding.TE)[0],
        "b": np.asarray(encoding.bvalues)[0],
        "ramp_time": None if ramp is None else np.asarray(ramp)[0],
        "dt": sequence.dt,
    }
    for field in actual:
        assert_exact(actual[field], READS[family][f"{point:g}"][field],
                     f"{family}/{point:g}/{field}")


@pytest.fixture
def paper_layout(tmp_path):
    """Two walkers in one voxel over 135 ms, with a cheap variance budget and wider stored bands."""
    meta = json.loads((DATA / "columnar_float/manifest.json").read_text())["meta"]
    groups = [36, 68, 96, 128]
    K, T = groups[-1], 0.135
    meta["compression"].update(K=K, temporal_bandwidth_hz=K / (2 * T), channels={})
    meta["walk_params"].update(n_walkers=2, T_max=T)
    meta["walk_params"]["windows"]["T"] = T
    meta["walk_params"]["block"].update(h=1e-4, n_blocks=1350)
    fidelity = meta["fidelity"]
    fidelity.update(floor_max=0.000326693)
    fidelity["per_voxel"].update(floor_median=0.00547)
    fidelity["per_voxel"]["grid"]["shape"] = [3, 8, 1]
    meta["replay_envelope"]["acquisition"].update(band_hz=K / (2 * T), G_max=2.0)
    # positions only (channels={}): no contact channel is stored, so the layout promises no surface relaxivity
    meta["replay_envelope"]["tissue"]["rho2_over_D_max"] = 0.0
    meta["replay_envelope"]["surface_relaxivity"] = False
    meta["columnar"]["band_variance_max"] = [[1e-15] * K for _ in range(3)]
    columns = {}

    def store(name, array):
        file = f"{name}.bin"
        (tmp_path / file).write_bytes(array.tobytes())
        columns[name] = dict(file=file, dtype=array.dtype.str, shape=list(array.shape),
                             per_row=True, data_offset=0, nbytes=array.nbytes)

    for axis in "xyz":
        position = np.zeros((2, K + 2), dtype="<f8")
        if axis == "x":
            position[:, [2, 74, 81]] = [[4e-7, 8e-8, -8e-8], [-4e-7, -8e-8, 8e-8]]
        ends, *bands = np.split(position, [2] + [2 + g for g in groups[:-1]], axis=1)
        store(f"pos_{axis}_ends", ends)
        for i, band in enumerate(bands):
            store(f"pos_{axis}_b{i}", band)

    (tmp_path / "manifest.json").write_text(json.dumps(dict(meta=meta, columns=columns)))
    rows = [dict(ijk=VOXEL, start=0, end=2)]
    (tmp_path / "index.json").write_text(json.dumps(dict(n_rows=2, rows=rows, band_groups=groups)))
    return open_columnar(tmp_path)


@pytest.mark.parametrize(("family", "point", "need"), [("nexi", 0.020, 73), ("nexi", 0.049, 73), ("fexi", 0.005, 80)])
def test_paper_image_matches_full_voxel_read_bit_for_bit(paper_layout, family, point, need):
    seq = paper_sequence(family, point)
    voxels = [VOXEL]
    full = paper_layout.view(voxels=voxels)
    assert full.waveform_band(seq)[1] == need
    image, _, plan = paper_layout.image(seq, voxels=voxels)
    assert plan["K"] == paper_layout.bands_for(seq)[0] == 96 < full.K
    expected = full.replay(seq, tol=None)
    assert 0.0 < expected[0] < 1.0
    assert image[VOXEL].tobytes() == expected.tobytes()


def test_image_study_uses_the_same_band_plan(paper_layout):
    from dmipy_replay.replay.study import Acquisition, Study, StudyProtocol

    seq = paper_sequence("fexi", 0.005)
    study = Study(StudyProtocol([Acquisition(seq)]), tissues=(None,), scanners=(3.0,))
    image, _, plan = paper_layout.image_study(study)
    assert plan["K"] == paper_layout.plan(seq)["K"] == 96
    assert image[(0,) + VOXEL].tobytes() == paper_layout.view(voxels=[VOXEL]).replay(seq, tol=None).tobytes()


def test_image_refuses_a_waveform_beyond_stored_bands(paper_layout):
    seq = sequences.ogse([[1, 0, 0]], 1200.0, 0.0025, shape="cosine", gradient_strengths=1.0, slew_rate=np.inf)
    reads = paper_layout.src.requests
    with pytest.raises(ValueError, match=r"^replay_band_beyond_stored: .*needs .*the layout stores 128 bands"):
        paper_layout.image(seq, voxels=[VOXEL])
    assert paper_layout.src.requests == reads


@pytest.mark.parametrize("filename", ["foreign_arbitrary.seq", "foreign_block_se_150.seq", "foreign_sinc_se.seq"])
def test_foreign_pulseq_image_matches_voxel_read(paper_layout, filename):
    from dmipy_replay.sequences.pulseq import from_pulseq

    seq = from_pulseq(DATA / "seq" / filename)
    image, _, plan = paper_layout.image(seq, voxels=[VOXEL])
    expected = paper_layout.view(voxels=[VOXEL]).replay(seq, K=plan["K"])
    np.testing.assert_array_equal(image[VOXEL], expected)
