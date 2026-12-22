"""Exercise surface envelope admission on assembled and published pack headers."""
import hashlib
import json
from pathlib import Path
import shutil

import pytest

from dmipy_replay import ReplayPack
from dmipy_replay.replay.replay import _refuse_predating, _refuse_surface_envelope


DATA = Path(__file__).parent / "data" / "surface_flag"


@pytest.fixture
def honest_layout():
    checksums = dict(line.split("  ", 1)[::-1] for line in (DATA / "SHA256SUMS").read_text().splitlines())
    files = {path.relative_to(DATA).as_posix() for path in (DATA / "layout").rglob("*") if path.is_file()}
    assert files and files == checksums.keys()
    for name, digest in checksums.items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name
    return DATA / "layout"


def test_writer_layout_opens_with_stored_unserved_contact(honest_layout):
    layout = ReplayPack.open(str(honest_layout))
    assert layout.meta["replay_envelope"]["surface_relaxivity"] is False
    assert layout.meta["replay_envelope"]["tissue"]["rho2_over_D_max"] == 0.0
    channel = layout.meta["compression"]["channels"]["boundary_local_time"]
    assert channel["declared"] == "present"
    assert layout.view(contact=True).has_surface


@pytest.mark.parametrize("name", ["converted", "columnar"])
def test_published_surface_header_is_admitted(name):
    root = DATA / "published"
    filename = f"{name}.json"
    checksums = dict(line.split("  ", 1)[::-1] for line in (root / "SHA256SUMS").read_text().splitlines())
    header = (root / filename).read_bytes()
    assert hashlib.sha256(header).hexdigest() == checksums[filename]
    manifest = json.loads(header)
    meta = manifest["meta"]
    assert meta["replay_envelope"]["surface_relaxivity"] is True
    assert meta["replay_envelope"]["tissue"]["rho2_over_D_max"] == 0.0
    contact = meta["compression"]["channels"]["boundary_local_time"]
    assert "declared" not in contact
    assert contact["dtype"] == "bands"

    _refuse_surface_envelope(meta, filename, manifest["columns"])
    with pytest.raises(ValueError, match=r"beyond this pack's contact envelope"):
        ReplayPack({}, meta)._check_rho2(1.0)


@pytest.fixture
def positive_surface_manifest(honest_layout, tmp_path):
    path = shutil.copytree(honest_layout, tmp_path / "layout")
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    envelope = manifest["meta"]["replay_envelope"]
    envelope["surface_relaxivity"] = True
    envelope["tissue"]["rho2_over_D_max"] = 1000.0
    return manifest_path, manifest


def test_positive_surface_bound_with_false_flag_is_refused(positive_surface_manifest):
    manifest_path, manifest = positive_surface_manifest
    manifest["meta"]["replay_envelope"]["surface_relaxivity"] = False
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=r"^surface_flag_mismatch:"):
        ReplayPack.open(str(manifest_path.parent))


def test_positive_surface_bound_with_stored_contact_is_admitted(positive_surface_manifest):
    manifest_path, manifest = positive_surface_manifest
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    layout = ReplayPack.open(str(manifest_path.parent))
    view = layout.view(contact=True)
    assert view.has_surface
    assert view.rho2_over_D_max == 1000.0


@pytest.mark.parametrize("omission", ["declaration", "columns"])
def test_surface_promise_without_channel_is_refused(positive_surface_manifest, omission):
    manifest_path, manifest = positive_surface_manifest
    if omission == "declaration":
        manifest["meta"]["compression"]["channels"]["boundary_local_time"]["declared"] = "absent"
    else:
        manifest["columns"] = {name: desc for name, desc in manifest["columns"].items() if not name.startswith("blt_")}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=r"^surface_promise_without_channel:"):
        ReplayPack.open(str(manifest_path.parent), allow_uncertified=True)


def test_header_only_check_admits_a_stored_contact_channel(positive_surface_manifest):
    """Tensor names that were not given are not tensors that are missing."""
    _, manifest = positive_surface_manifest
    _refuse_predating(manifest["meta"], "header only")
    _refuse_predating(manifest["meta"], "names given", tensors=list(manifest["columns"]))


def test_header_only_check_refuses_a_channel_declared_absent(positive_surface_manifest):
    _, manifest = positive_surface_manifest
    manifest["meta"]["compression"]["channels"]["boundary_local_time"]["declared"] = "absent"
    with pytest.raises(ValueError, match=r"^surface_promise_without_channel:"):
        _refuse_predating(manifest["meta"], "header only")


def test_an_empty_file_is_not_a_header_only_check(positive_surface_manifest):
    _, manifest = positive_surface_manifest
    with pytest.raises(ValueError, match=r"^surface_promise_without_channel:"):
        _refuse_predating(manifest["meta"], "no tensors", tensors=[])
