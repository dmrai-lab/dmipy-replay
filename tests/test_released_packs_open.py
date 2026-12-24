"""Live release smoke test. Run with DMIPY_REPLAY_TEST_NETWORK=1 and pytest -m network."""

import hashlib
import os
from pathlib import Path
from urllib.request import Request, urlopen

import pytest

from dmipy_replay import read_rpk
from dmipy_replay.replay.container import parse_header

pytestmark = [
    pytest.mark.network,
    pytest.mark.skipif(os.environ.get("DMIPY_REPLAY_TEST_NETWORK") != "1",
                       reason="live HTTP check requires DMIPY_REPLAY_TEST_NETWORK=1"),
]

DATA = Path(__file__).parent / "data"
PUBLIC_FIXTURES = "https://raw.githubusercontent.com/dmrai-lab/dmipy-replay/main/tests/data"
MAX_BYTES = 64 * 1024  # per pack, including the 8-byte length prefix
PACKS = {
    "axial_diffusion/isolated.rpk": "d32642b31c36b045a8069176fbe308d79452cb8bbd051af0e2f4d7fca9d816b1",
    "class_positions/positions.rpk": "a0245131a693d9993c9533144666660c0306d4451f355f45d4691d5a8f7e9f0a",
    "g_menu/g_menu.rpk": "c7eac203af2e98c9209a61582bb089ec800b019002085cf6be535a3d8be308c6",
    "g_read/g_read.rpk": "eab570b50cf1eb16a5e5ca2c500cd9e0f2f24e6c83405c7284ca788cbfe7b14c",
    "header_columns/columns.rpk": "54c73edd8a879da7fa13a02678badf0d88246cee53656cb76209b88a0d9255a1",
    "header_columns/inline.rpk": "82553ef7f250ca06220cca5ed82a1f0a3ea4f43b45a0155216719cc55362b102",
    "isolated_lumen.rpk": "e6a1b0874fb154ed34f78b1cadc4cfd28dd41ff384c770b7910cecedcbd63e59",
    "measured_cell/measured_cell.rpk": "9fea1ed736e1bda466f0dfc7f9deaeeae8d1bcb86cc85cb3d61aac28edfe12ce",
    "origin_runs/shard-0.rpk": "fa3f62fc73704e4d2da232bb74949dc884af65d5503e84fcf1e9b053279235a4",
    "origin_runs/shard-1.rpk": "913a7e2b559ab140f4f08df9f67c0bad54f510de5824e2e801e6321a6c523ed4",
    "seeded_reference/seeded_reference.rpk": "6f0c0e963d0024bc0db22b2e1357c911c322b926309de0ef10e5efbb7069f410",
    "sphere.rpk": "1cd01944856a595d8d06f0129db1cfd701261200286dd0467b562abb1fd50d72",
    "writer_fidelity/whole-cell.rpk": "8bdd81140ed6975550fe663870f852aca90a2480f82d157c4ea472aaa0d841f8",
}


def _read_range(url, start, stop, total):
    span = f"{start}-{stop - 1}"
    # Give intermediaries a distinct cache key for each range.
    request = Request(f"{url}?range={span}", headers={"Range": f"bytes={span}"})
    try:
        with urlopen(request, timeout=15) as response:
            assert response.status == 206, f"{url}: expected HTTP 206 for bytes {span}, got {response.status}"
            expected = f"bytes {span}/{total}"
            assert response.headers["Content-Range"] == expected, f"{url}: expected Content-Range {expected}"
            return response.read(stop - start)
    except OSError as exc:
        pytest.fail(f"{url}: cannot read bytes {span}: {exc}")


@pytest.mark.parametrize("name", PACKS)
def test_released_pack_opens_and_serves_a_position_row(name):
    path = DATA / name
    expected = path.read_bytes()
    assert hashlib.sha256(expected).hexdigest() == PACKS[name]
    pack = read_rpk(path)

    url = f"{PUBLIC_FIXTURES}/{name}"
    budget = min(MAX_BYTES, len(expected) - 1)
    prefix = _read_range(url, 0, 8, len(expected))
    assert prefix == expected[:8]
    header_stop = 8 + int.from_bytes(prefix, "little")
    assert 8 < header_stop < budget, f"{name}: header exhausts the {budget}-byte budget"
    header_bytes = _read_range(url, 8, header_stop, len(expected))
    _, header = parse_header(prefix + header_bytes)
    assert header_bytes == expected[8:header_stop]

    # The first stored x endpoint row is common to all these packs.
    row = pack.arrays["pos_x_ends"][0].tobytes()
    start, stop = header["pos_x_ends"]["data_offsets"]
    assert 0 < len(row) <= stop - start and header_stop + len(row) <= budget
    start += header_stop
    assert _read_range(url, start, start + len(row), len(expected)) == row
