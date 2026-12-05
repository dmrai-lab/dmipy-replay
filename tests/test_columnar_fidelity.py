"""Columnar layouts require a certified floor and grid unless explicitly admitted."""
import json
import shutil
from pathlib import Path

import pytest

from dmipy_replay.replay.columnar import open_columnar

DATA = Path(__file__).parent / "data"


def _layout_with(tmp_path, change):
    """``columnar_quant``'s manifest and index in ``tmp_path`` with ``change(meta)`` applied (no column is read)."""
    m = json.loads((DATA / "columnar_quant" / "manifest.json").read_text())
    change(m["meta"])
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    shutil.copy(DATA / "columnar_quant" / "index.json", tmp_path / "index.json")
    return str(tmp_path)


def _drop(*path):
    def change(meta):
        d = meta
        for k in path[:-1]:
            d = d[k]
        del d[path[-1]]
    return change


def _set(value, *path):
    def change(meta):
        d = meta
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = value
    return change


ABSENT = {
    "absent": (_drop("fidelity"), "meta.fidelity absent"),
    "none": (_set(None, "fidelity"), "meta.fidelity is None"),
    "no_per_voxel": (_drop("fidelity", "per_voxel"), "meta.fidelity without per_voxel"),
    "no_floor_median": (_drop("fidelity", "per_voxel", "floor_median"), "meta.fidelity.per_voxel without floor_median"),
    "floor_median_none": (_set(None, "fidelity", "per_voxel", "floor_median"),
                          "meta.fidelity.per_voxel without floor_median"),
    "no_grid": (_drop("fidelity", "per_voxel", "grid"), "meta.fidelity.per_voxel without grid"),
}


@pytest.mark.parametrize("case", sorted(ABSENT))
def test_a_header_without_fidelity_is_refused_by_name(tmp_path, case):
    change, shape = ABSENT[case]
    where = _layout_with(tmp_path, change)
    with pytest.raises(ValueError, match=r"^columnar_fidelity_absent: ") as e:
        open_columnar(where)
    assert f"({shape})" in str(e.value) and where in str(e.value)


@pytest.mark.parametrize("route", ["local", "hub"])
def test_open_labels_columnar_plans_and_views_after_explicit_admission(server, monkeypatch, route):
    """The layout's advisory survives plan serialization and every public view shape."""
    from dmipy_replay import ReplayPack
    from dmipy_replay.replay import hub
    from dmipy_replay.replay.envelope import Envelope
    from dmipy_replay.replay.study import Acquisition, Study, StudyProtocol
    from test_columnar_shard_set import LAYOUT, _seq, _voxel_floor

    if route == "hub":
        monkeypatch.setattr(hub, "revision_of", lambda repo, revision: "pinned")
        monkeypatch.setattr(hub, "_resolve_url", lambda repo, path, revision: f"{server}/{path}")
        uri = "hf://fixture/local/shard_set/layout"
    else:
        uri = str(LAYOUT)
    with pytest.raises(ValueError, match=r"^columnar_fidelity_absent: "):
        ReplayPack.open(uri)

    layout = ReplayPack.open(uri, allow_uncertified=True)
    label = "uncertified pack"
    seq, floor = _seq(), _voxel_floor(layout)
    study = Study(StudyProtocol([Acquisition(seq)]), tissues=(None,), scanners=(3.0,))
    assert layout.certified is False
    plans = (layout.plan(seq, floor=floor), layout.plan_for_envelope(Envelope.from_header(layout.meta), floor=floor),
             layout.image(seq, floor=floor)[2], layout.image_study(study, floor=floor)[2],
             layout.image(study, floor=floor)[2])
    for plan in plans:
        assert json.loads(json.dumps(plan))["uncertified"] == label

    ijk = tuple(layout.index["rows"][0]["ijk"])
    assert layout.view().meta["uncertified"] == label
    assert layout.view(voxels=[ijk]).meta["uncertified"] == label
    assert all(view.meta["uncertified"] == label for view in layout.iter_views(chunk_rows=1))
