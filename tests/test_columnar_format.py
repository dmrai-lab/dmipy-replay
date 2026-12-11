"""A columnar layout's ``manifest.json`` ``format``: a value this reader does not implement (not in
``COLUMNAR_FORMATS``) is refused by name (``columnar_format_unsupported``) when the layout is opened, before anything
but ``manifest.json`` is read, on every route -- ``open_columnar`` and ``ReplayPack.open`` on a directory and on an
``hf://`` prefix, with and without ``allow_uncertified``, and ``open_weights`` on both -- and ahead of the checks only a
``shard_set/1`` layout runs, so an unknown format cannot switch them off. A known format, and the voxel-major layout
(which states no ``format``), read exactly as before. The time-segment layout's own format check refuses by name too
(``time_segments_format_unsupported``)."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay import columnar
from dmipy_replay.replay.columnar import COLUMNAR_FORMATS, SHARD_SET_FORMAT, refuse_unsupported_format
from dmipy_replay.replay.time_segments import TimeSegmentLayout
from dmipy_replay.replay.weights import columnar as wcol

from test_required_features import _record_files
from test_weights_columnar import pinned_hub  # noqa: F401  (the fixture: a Hub double serving a directory by range)

DATA = Path(__file__).parent / "data"
SHARD_SET = DATA / "shard_set" / "layout"
WEIGHTS = DATA / "weights_columnar" / "layout"
VOXEL_MAJOR = [DATA / "columnar_quant", DATA / "columnar_float"]       # no format: dmipy-sim's consolidate
REFUSED = r"^columnar_format_unsupported: "
UNKNOWN = ["12345", 12345]
ABSENT = object()


def _layout(src, root, value, name):
    """A copy of the fixture layout ``src`` (its sibling directories with it) under ``root/name`` whose manifest states
    ``format`` ``value`` (none for ``ABSENT``), and ``edit(manifest)`` applied where given."""
    dest = shutil.copytree(src.parent, root / name)
    manifest = dest / src.name / "manifest.json"
    doc = json.loads(manifest.read_bytes())
    doc.pop("format", None)
    if value is not ABSENT:
        doc["format"] = value
    manifest.write_text(json.dumps(doc))
    return dest / src.name


def _assert_refused(exc, where, value):
    msg = str(exc.value)
    assert isinstance(exc.value, ValueError)
    assert msg.startswith(f"columnar_format_unsupported: {where}: manifest.json states format {value!r}, ")
    assert f"dmipy-replay {dr.__version__} " in msg and SHARD_SET_FORMAT in msg


# ------------------------------------------------------------------------------------------------------------ the check
def test_the_formats_this_reader_implements():
    assert COLUMNAR_FORMATS == frozenset({"shard_set/1", "shard_set/2"}) and isinstance(COLUMNAR_FORMATS, frozenset)
    for manifest in ({"format": "shard_set/1", "meta": {}}, {"format": "shard_set/2", "meta": {}}, {"meta": {}}):
        before = json.dumps(manifest)                       # known, and absent (voxel-major)
        refuse_unsupported_format(manifest, "x")
        assert json.dumps(manifest) == before


@pytest.mark.parametrize("value", UNKNOWN + [None, "", "SHARD_SET/1", " shard_set/1", ["shard_set/1"], {"id": 1}],
                         ids=repr)
def test_any_other_format_value_is_refused_by_name(value):
    with pytest.raises(ValueError, match=REFUSED) as exc:
        refuse_unsupported_format({"format": value, "meta": {}}, "x")
    _assert_refused(exc, "x", value)


# ------------------------------------------------------------------------------------------------------------- routes
def _hf(name):
    return f"hf://fixture/local/{name}/layout"


@pytest.mark.parametrize("value", UNKNOWN, ids=repr)
@pytest.mark.parametrize("opener", [columnar.open_columnar, dr.ReplayPack.open], ids=["open_columnar", "ReplayPack.open"])
@pytest.mark.parametrize("allow_uncertified", [False, True])
@pytest.mark.parametrize("fixture", [SHARD_SET, WEIGHTS], ids=["shard_set", "weights_columnar"])
@pytest.mark.parametrize("remote", [False, True], ids=["dir", "hf"])
def test_a_columnar_layout_of_an_unknown_format_is_refused_on_every_route(tmp_path, monkeypatch, pinned_hub, remote,
                                                                         fixture, allow_uncertified, opener, value):
    path = _layout(fixture, tmp_path, value, "x")
    log = pinned_hub(tmp_path) if remote else None
    where = _hf("x") if remote else str(path)
    opened = _record_files(monkeypatch)                                 # a column read fails the test
    with pytest.raises(ValueError, match=REFUSED) as exc:
        opener(where, allow_uncertified=allow_uncertified)              # the opt-in admits a floorless header, not this
    _assert_refused(exc, where, value)
    assert opened == ["manifest.json"]
    if remote:
        assert [(p, r) for p, r, _ in log] == [("/pinned/x/layout/manifest.json", None)]


@pytest.mark.parametrize("value", UNKNOWN, ids=repr)
@pytest.mark.parametrize("remote", [False, True], ids=["dir", "hf"])
def test_a_weight_column_of_a_layout_of_an_unknown_format_is_refused(tmp_path, monkeypatch, pinned_hub, remote, value):
    path = _layout(WEIGHTS, tmp_path, value, "x")
    log = pinned_hub(tmp_path) if remote else None
    where = _hf("x") if remote else str(path)
    opened = _record_files(monkeypatch)
    with pytest.raises(ValueError, match=REFUSED) as exc:
        wcol.open_weights(where)
    _assert_refused(exc, where, value)
    assert opened == ["manifest.json"]                                  # weights.json not read
    if remote:
        assert [p for p, _, _ in log] == ["/pinned/x/layout/manifest.json"]


# ------------------------------------------------------------------------------- the shard_set/1 checks cannot be bypassed
@pytest.mark.parametrize("field", ["err_max", "floor_max"])
def test_an_unknown_format_cannot_switch_off_the_shard_set_checks(tmp_path, field):
    """``shard_set/1`` holds a certified layout to a valid ``fidelity.err_max`` and ``floor_max``; before this check a
    layout stating another format skipped that and opened CERTIFIED without them. It is now refused first, by name."""
    def drop(path):
        m = json.loads((path / "manifest.json").read_bytes())
        del m["meta"]["fidelity"][field]
        (path / "manifest.json").write_text(json.dumps(m))
        return path

    known = drop(_layout(WEIGHTS, tmp_path, SHARD_SET_FORMAT, "known"))           # a certified shard_set/1 layout
    with pytest.raises(ValueError, match=f"^columnar_fidelity_absent: .*fidelity.{field}"):
        columnar.open_columnar(str(known))
    for value in UNKNOWN:
        other = drop(_layout(WEIGHTS, tmp_path, value, f"other-{value!r}"))
        for allow_uncertified in (False, True):
            with pytest.raises(ValueError, match=REFUSED):
                columnar.open_columnar(str(other), allow_uncertified=allow_uncertified)


# ---------------------------------------------------------------------------------------------- known formats as before
def _read(where, **kw):
    lay = columnar.open_columnar(str(where), **kw)
    ijk = tuple(lay.index["rows"][0]["ijk"])
    view = lay.view(voxels=[ijk])
    return (lay.meta, lay.index, lay.columns, lay.certified, lay.floor,
            {k: np.asarray(v) for k, v in view.arrays.items()})


def _same(a, b):
    assert a[:5] == b[:5] and sorted(a[5]) == sorted(b[5])
    for k in a[5]:
        assert a[5][k].dtype == b[5][k].dtype and a[5][k].tobytes() == b[5][k].tobytes(), k


@pytest.mark.parametrize("fixture", [SHARD_SET, WEIGHTS] + VOXEL_MAJOR,
                         ids=["shard_set", "weights_columnar", "voxel_major_quant", "voxel_major_float"])
def test_a_known_format_reads_exactly_as_without_the_check(fixture, monkeypatch):
    """The fixtures as they are (``shard_set/1``, and the voxel-major layout with no ``format``): the check passes them
    and leaves every byte of the read as it was with the check switched off."""
    kw = {} if fixture == WEIGHTS else {"allow_uncertified": True}             # the others state no per-voxel floor
    with_check = _read(fixture, **kw)
    monkeypatch.setattr(columnar, "refuse_unsupported_format", lambda manifest, where: None)
    _same(with_check, _read(fixture, **kw))


def test_a_weight_column_of_a_known_format_reads_as_before(monkeypatch):
    got = []
    for _ in range(2):
        w = wcol.open_weights(WEIGHTS)
        got.append((w.doc, w.stored, w.voxel_start.tolist()))
        monkeypatch.setattr(columnar, "refuse_unsupported_format", lambda manifest, where: None)
    assert got[0] == got[1]


# ------------------------------------------------------------------------------------------------ time-segment layout
@pytest.mark.parametrize("value", ["time_segments/1", "time_segments/3", 2, None, ABSENT],
                         ids=lambda value: "absent" if value is ABSENT else repr(value))
def test_a_time_segment_layout_of_another_format_is_refused_by_name(tmp_path, value):
    root = shutil.copytree(DATA / "time_segments", tmp_path / "ts")
    doc = json.loads((root / "manifest.json").read_bytes())
    doc.pop("format")
    if value is not ABSENT:
        doc["format"] = value
    (root / "manifest.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match=r"^time_segments_format_unsupported: .* is not a time_segments/2 layout"):
        TimeSegmentLayout(str(root))
