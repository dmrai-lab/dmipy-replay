"""The strict reader opens the simulator's whole-cell fidelity fixture."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from dmipy_replay import ReplayPack, pgse, read_rpk
from dmipy_replay.phantom import Grid, PackSubstrate, Phantom

DATA = Path(__file__).resolve().parent / "data" / "writer_fidelity"


@pytest.fixture(scope="module")
def path():
    checksum, name = (DATA / "SHA256SUMS").read_text().split()
    path = DATA / name
    assert sha256(path.read_bytes()).hexdigest() == checksum
    return path


@pytest.fixture
def pack(path):
    return read_rpk(path)


@pytest.fixture
def waveform(pack):
    duration = pack.meta["walk_params"]["T_max"]
    return pgse([[1, 0, 0]], duration / 8, duration / 3, gradient_strengths=0.0, TE=duration / 2)


def test_strict_reader_opens_writer_whole_cell_pack(path, pack):
    fid = pack.meta["fidelity"]
    per_voxel = fid["per_voxel"]
    assert per_voxel["scope"] == "whole_cell"
    assert per_voxel["pools"] == [0]
    assert fid["floor_max"] == per_voxel["floor_median"] == per_voxel["floor_max"] > 0
    assert per_voxel["err_max"] == fid["err_max"]
    assert pack.n_walkers == per_voxel["walkers_min"]
    assert "voxel_certificate" not in pack.arrays
    grid = Grid.from_meta(per_voxel["grid"])
    assert grid.shape == (1, 1, 1) and grid.attach == "substrate"
    domain = pack.meta["substrate"]["domain"]
    np.testing.assert_array_equal(grid.corner_m, domain["box_min"])
    np.testing.assert_array_equal(np.asarray(grid.corner_m) + grid.extent_m, domain["box_max"])
    assert ReplayPack.load(path).digest == pack.digest


def test_writer_whole_cell_pack_refuses_a_sub_cell_read(pack, waveform):
    cell = Grid.from_meta(pack.meta["fidelity"]["per_voxel"]["grid"])
    source = PackSubstrate(pack, m0=1.0)
    assert np.all(np.isfinite(Phantom.partition(source, cell).replay(waveform)))
    x, y, z = cell.voxel_size_m
    finer = Grid(shape=cell.shape, voxel_size_m=(x / 2, y, z), origin_m=cell.origin_m, attach=cell.attach)
    with pytest.raises(ValueError, match=r"^voxel_finer_than_certified:"):
        Phantom.partition(source, finer).replay(waveform)


@pytest.mark.parametrize(("method", "multiple"), [
    ("replay", False), ("replay_bloch", False), ("walker_signals", False), ("walker_phases", False),
    ("pose_response", False), ("pose_responses", True), ("pose_series", True),
])
def test_pool_selection_refuses_writer_whole_cell_pack(pack, waveform, method, multiple):
    acquisition = [waveform] if multiple else waveform
    with pytest.raises(ValueError, match=r"^per_pool_read_of_whole_cell:"):
        getattr(pack, method)(acquisition, compartment=0)


def test_g_menu_pool_selection_refuses_whole_cell(pack, waveform):
    with pytest.raises(ValueError, match=r"^per_pool_read_of_whole_cell:"):
        pack.replay_g_menu_voxels(waveform, np.zeros(pack.n_walkers, dtype=int), n_voxels=1,
                                  request=None, tissue=None, scanner=None, pools=object())


@pytest.mark.parametrize(("method", "kwargs"), [
    ("rows_of", {}), ("view", {}), ("view", {"ranges": [(0, 1)]}), ("iter_views", {}),
], ids=["rows", "view", "view-with-ranges", "iter-views"])
def test_columnar_pool_selection_refuses_whole_cell(pack, method, kwargs):
    from dmipy_replay.replay.columnar import open_columnar

    layout = open_columnar(str(DATA.parent / "columnar_quant"))
    layout.meta["fidelity"]["per_voxel"] = pack.meta["fidelity"]["per_voxel"]
    with pytest.raises(ValueError, match=r"^per_pool_read_of_whole_cell:"):
        result = getattr(layout, method)(pools=[0], **kwargs)
        if method == "iter_views":
            next(result)


def test_strict_remote_open_refuses_pool_selection_before_tensors(path, waveform, server, monkeypatch):
    from dmipy_replay.replay import hub

    monkeypatch.setattr(hub, "revision_of", lambda repo, revision: "pinned")
    monkeypatch.setattr(hub, "_resolve_url", lambda repo, member, revision: f"{server}/{member}")
    remote = ReplayPack.open(f"hf://fixture/local/writer_fidelity/{path.name}")
    assert remote.meta["fidelity"]["per_voxel"]["scope"] == "whole_cell"
    before = remote.bytes_fetched
    with pytest.raises(ValueError, match=r"^per_pool_read_of_whole_cell:"):
        remote.replay(waveform, compartment=0)
    assert remote.bytes_fetched == before
