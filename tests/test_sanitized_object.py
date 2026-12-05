"""Cross-check the spec's single synthetic fixture when both trees are present."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from dmipy_replay import pgse
from dmipy_replay.replay.columnar import open_columnar


EXAMPLE = Path(__file__).resolve().parents[2] / "spec/examples/sanitized"


def assert_array_bits(arr, expected):
    little = np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("<"))
    assert hashlib.sha256(little.tobytes()).hexdigest() == expected["sha256"]
    if arr.dtype.kind == "f":
        hex_values = [float(value).hex() for value in arr.flat]
        assert np.asarray(hex_values).reshape(arr.shape).tolist() == expected["values"]
    else:
        assert arr.tolist() == expected["values"]


@pytest.mark.skipif(not EXAMPLE.is_dir(), reason="the spec example is in the companion checkout")
def test_reader_reproduces_the_sanitized_object_bits():
    expected = json.loads((EXAMPLE / "expected.json").read_bytes())
    layout = open_columnar(str(EXAMPLE))
    view = layout.view(ranges=[(0, 2)])
    for axis, record in expected["position_coefficients_first_two_rows"].items():
        assert_array_bits(view.arrays[f"pos_{axis}"], record)

    whole = layout.view()
    source = whole.arrays["row_source"]
    assert_array_bits(source, expected["row_source"])
    order = np.lexsort((source[:, 1], source[:, 0]))
    assert_array_bits(source[order], expected["row_source_in_source_order"])

    manifest_hash = hashlib.sha256((EXAMPLE / "manifest.json").read_bytes()).hexdigest()
    certificate = json.loads((EXAMPLE / "certificate.json").read_bytes())
    assert certificate["format"] == "certificate/1"
    assert certificate["rule"] == "voxel_se_Vv/1"
    assert certificate["holds"] is True
    assert certificate["object_manifest_sha256"] == manifest_hash
    assert layout.floor.hex() == certificate["figures"]["per_voxel"]["floor_median"].hex()

    members = {entry["file"]: entry for entry in certificate["members"]}
    partition_raw = read_member("partition.json", members)
    aggregate = read_member("voxel-bound.npz", members)
    partition = json.loads(partition_raw)
    assert partition["format"] == "partition/1"
    assert partition["object_manifest"] == "manifest.json"
    assert partition["object_manifest_sha256"] == manifest_hash
    assert partition["grid"] == layout.index["grid"]
    rows = layout.index["rows"]
    assert partition["n_voxels"] == len(rows)
    voxel_counts = [row["end"] - row["start"] for row in rows if row["end"] > row["start"]]

    with np.load(io.BytesIO(aggregate), allow_pickle=False) as archive:
        counts = archive["n_v"]
        assert counts.dtype.str == "<i8"
        np.testing.assert_array_equal(counts, voxel_counts)
        assert expected["voxel_bound"].keys() == certificate["read_groups"].keys()
        for group, records in expected["voxel_bound"].items():
            variance = archive[f"{group}/V"]
            assert variance.dtype.str == "<f8"
            assert variance.shape == (len(certificate["placements"]), len(counts))
            assert_array_bits(np.sqrt(variance / counts), records["sd_v"])
            for name in ("bound", "state"):
                assert_array_bits(archive[f"{group}/{name}"], records[name])

    if (EXAMPLE / "members.json").exists():
        published = json.loads((EXAMPLE / "members.json").read_bytes())
        assert published["format"] == "members/1"
        assert published["object_manifest_sha256"] == manifest_hash
        files = {entry["path"]: entry for entry in published["files"]}
        assert files["members.json"] == {"path": "members.json"}
        for name in ("certificate.json", "partition.json", "voxel-bound.npz"):
            read_member(name, files)

    waveform = pgse([[1, 0, 0]], 0.002, 0.012, bvalues=0.0)
    plan = layout.plan(waveform)
    signal = np.asarray(whole.replay(waveform, K=plan["K"]))[0]
    assert float(signal).hex() == expected["zero_gradient_signal"]


def read_member(name, members):
    raw = (EXAMPLE / name).read_bytes()
    assert len(raw) == members[name]["bytes"], name
    assert hashlib.sha256(raw).hexdigest() == members[name]["sha256"], name
    return raw
