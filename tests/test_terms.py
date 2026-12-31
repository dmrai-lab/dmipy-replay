"""The terms of a walk: what a pack says of its licence, the line at opening, and what ``repr`` shows."""
import json
import logging

import pytest

from dmipy_replay import ReplayPack
from dmipy_replay.replay import hub, terms

NC = "CC-BY-NC-SA-4.0 OR LicenseRef-Commercial"
URL = "https://huggingface.co/datasets/owner/walks/blob/main/LICENSING.md"


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(terms, "_SAID", set())
    monkeypatch.delenv(terms.SETTING, raising=False)


def line_of(where):
    return f"This walk is free for research and teaching (CC BY-NC-SA 4.0); use in a product or paid service needs a licence: {where}"


def said(caplog):
    return [r.getMessage() for r in caplog.records if r.name == "dmipy_replay.terms"]


def test_the_shape_s_licence_is_never_given_as_the_walk_s():
    import numpy as np

    arrays = {"pos_x": np.zeros((3, 4))}
    bare = ReplayPack(arrays, {"license": "CC-BY-4.0"})
    assert bare.license == terms.NOT_STATED and "CC-BY-4.0" not in bare.license
    assert bare.source_license == "CC-BY-4.0"
    both = ReplayPack(arrays, {"license": "MIT", "pack_license": NC})
    assert both.license == NC and both.source_license == "MIT"
    assert ReplayPack(arrays, {"pack_license": NC}).source_license is None
    new = ReplayPack(arrays, {"pack_license": NC, "source_license": "MIT"})
    assert new.license == NC and new.source_license == "MIT"
    assert ReplayPack(arrays, {"source_license": "CC-BY-4.0"}).license == terms.NOT_STATED
    own = ReplayPack(arrays, {"license": NC})                                    # as the published mosaics keep them
    assert own.license == NC and own.source_license is None


def test_the_line_names_the_terms_and_where_a_licence_is_had(caplog):
    terms.say({"pack_license": NC, "pack_license_url": URL}, "hf://owner/walks/packs/a.rpk")
    line, = said(caplog)
    assert line == line_of(URL)
    assert caplog.records[0].levelno == logging.WARNING                      # shown to a user who set nothing


@pytest.mark.parametrize("header, source, line", [
    ({"pack_license": "CC-BY-NC-4.0"}, "hf://somebody/walks/a.rpk",
     "This walk is not for commercial use (CC BY-NC 4.0); terms: https://huggingface.co/datasets/somebody/walks"),
    ({"license": "CC-BY-NC-ND-3.0"}, "/home/someone/a.rpk", "This walk is not for commercial use (CC BY-NC-ND 3.0); terms: in its header"),
    ({"pack_license": "LicenseRef-House-NC-Terms"}, "hf://somebody/walks/a.rpk",
     "This walk is not for commercial use (LicenseRef-House-NC-Terms); terms: https://huggingface.co/datasets/somebody/walks"),
    ({"pack_license": "LicenseRef-Commercial OR CC-BY-NC-4.0"}, "hf://somebody/walks/a.rpk",
     "This walk is free for research and teaching (CC BY-NC 4.0); use in a product or paid service needs a licence: "
     "https://huggingface.co/datasets/somebody/walks"),
])
def test_a_stranger_s_walk_is_told_of_in_its_own_terms(header, source, line, caplog):
    """Nobody's walk is offered for sale but by its own header."""
    terms.say(header, source)
    assert said(caplog) == [line]


def test_the_line_comes_once_for_each_dataset(caplog):
    for path in ("a", "b"):
        terms.say({"pack_license": NC}, f"hf://owner/walks@main/packs/{path}.rpk")
    terms.say({"pack_license": NC}, "hf://owner/others/packs/a.rpk")
    first, second = said(caplog)
    assert first.endswith("needs a licence: https://huggingface.co/datasets/owner/walks")
    assert second.endswith("needs a licence: https://huggingface.co/datasets/owner/others")


def test_one_dataset_is_one_line_whatever_its_headers_say(caplog):
    terms.say({"pack_license": NC, "pack_license_url": URL}, "hf://owner/walks/packs/a.rpk")
    terms.say({"license": "CC-BY-4.0"}, "hf://owner/walks/packs/b.rpk")
    assert len(said(caplog)) == 1


def test_a_file_on_disk_without_an_address_names_the_document(caplog):
    terms.say({"pack_license": NC}, "/home/someone/a.rpk")
    assert said(caplog)[0].endswith("needs a licence: LICENSING.md")


def test_a_pack_from_the_hub_without_terms_sends_to_its_dataset(caplog):
    terms.say({"license": "CC-BY-4.0"}, "hf://owner/walks/packs/a.rpk")
    assert said(caplog) == ["The terms of this walk are not in its file, but in its dataset: https://huggingface.co/datasets/owner/walks"]


@pytest.mark.parametrize("meta, source", [({"license": "CC-BY-4.0"}, "/tmp/mine.rpk"), ({}, "/tmp/mine.rpk"),
                                           ({"pack_license": "MIT"}, "hf://owner/walks/packs/a.rpk")])
def test_a_walk_of_one_s_own_and_open_terms_are_not_remarked_on(meta, source, caplog):
    terms.say(meta, source)
    assert not said(caplog)


def test_the_setting_leaves_the_line_out(caplog, monkeypatch):
    monkeypatch.setenv(terms.SETTING, "quiet")
    terms.say({"pack_license": NC}, "hf://owner/walks/packs/a.rpk")
    assert not said(caplog)


def test_opening_a_file_says_it_and_importing_does_not(tmp_path, caplog):
    import subprocess
    import sys
    from pathlib import Path

    from dmipy_replay.replay.container import read_safetensors, write_safetensors

    source = Path(__file__).parent / "data" / "binding" / "binding-walked.rpk"
    arrays, metadata = read_safetensors(source)
    header = json.loads(metadata["rpk"]) | {"pack_license": NC, "pack_license_url": URL}
    path = tmp_path / "walk.rpk"
    write_safetensors(path, {k: v.copy() for k, v in arrays.items()}, {"rpk": json.dumps(header)})
    pack = ReplayPack.load(path, allow_uncertified=True)
    assert pack.license == NC and len(said(caplog)) == 1
    done = subprocess.run([sys.executable, "-c", "import dmipy_replay"], capture_output=True, text=True, check=True)
    assert "licence" not in done.stderr + done.stdout


def test_a_pack_opened_by_reference_and_a_column_set_say_it_too(tmp_path, caplog, server):
    import shutil
    from pathlib import Path

    from dmipy_replay import RemotePack, open_columnar

    data = Path(__file__).parent / "data"
    remote = RemotePack("hf://owner/walks/walk.rpk", url=f"{server}/cylinder.rpk", allow_uncertified=True)
    line, = said(caplog)
    assert line.endswith("https://huggingface.co/datasets/owner/walks") and remote.license == terms.NOT_STATED
    assert repr(remote).startswith("<RemotePack ")

    layout = tmp_path / "layout"
    shutil.copytree(data / "columnar_float", layout)
    manifest = json.loads((layout / "manifest.json").read_text())
    manifest["meta"] |= {"pack_license": NC, "pack_license_url": URL}
    (layout / "manifest.json").write_text(json.dumps(manifest))
    columns = open_columnar(str(layout), allow_uncertified=True)
    assert said(caplog)[1:] == [line_of(URL)] and columns.license == NC
    assert repr(columns).startswith("<ColumnarPack ") and repr(columns).endswith(f"{NC}>")


def test_the_rows_of_a_dataset_give_the_walk_s_terms(monkeypatch):
    rows = [{"path": "a.rpk", "license": "CC-BY-4.0", "pack_license": NC}, {"path": "b.rpk", "license": "CC-BY-4.0"}]
    monkeypatch.setattr(hub, "_pin_repo", lambda repo, revision: ("owner/walks", "0" * 40))
    monkeypatch.setattr(hub, "_manifest_at", lambda repo, sha: {"packs": rows})
    a, b = hub.packs("owner/walks")
    assert (a["license"], a["source_license"]) == (NC, "CC-BY-4.0")
    assert (b["license"], b["source_license"]) == (terms.NOT_STATED, "CC-BY-4.0")


def test_repr_shows_size_shape_and_terms():
    import numpy as np

    cylinder = {"kind": "cylinder", "instances": {"centers": [[0, 0, 0], [1, 0, 0]], "radii": [1, 1]}}
    meta = {"id": "walks/two", "walk_params": {"T_max": 0.125}, "pack_license": NC,
            "substrate": {"walls": [{"surface": cylinder}, {"surface": cylinder}]}}
    pack = ReplayPack({"pos_x": np.zeros((1200, 4))}, meta)
    assert repr(pack) == f"<ReplayPack walks/two: 1,200 walkers, 125 ms; 2 cylinders; {NC}>"
    assert "terms not in this file" in repr(ReplayPack({"pos_x": np.zeros((3, 4))}, {}))
    assert terms.shape_of({"substrate": {"walls": [{"surface": {"kind": "sphere"}}]}}) == "sphere"
    assert terms.shape_of({"substrate": {"walls": []}}) == "no walls" and terms.shape_of({}) == "shape not stated"
