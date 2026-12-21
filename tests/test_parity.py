"""Every scenario of ``scenarios.py`` replayed here against its record (``data/reference.json``, ``data/reference.npz``).

The record is dmipy-sim's direct walker replay of the same pack, taken at dmipy-sim ``8d7b97f`` and frozen, for every scenario
except those listed under ``client_scenarios``: the code is the same code, so the numbers are the same to rounding. The
scenarios under ``client_scenarios`` build a ramped sequence whose samples this client's builders lay out differently
from the sim's at that commit (every sample whose mid-step lies inside a ramped lobe's span is kept, so no step exceeds
the slew); their record is this client's replay of its own sequences, so for them the test holds the client to itself,
not to the sim."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import dmipy_replay as dr
from scenarios import SCENARIOS

DATA = Path(__file__).parent / "data"
REF = np.load(DATA / "reference.npz")
INDEX = json.loads((DATA / "reference.json").read_text())
NS = SimpleNamespace(pgse=dr.pgse, pgste=dr.pgste, ogse=dr.ogse, gre=dr.gre, cpmg=dr.cpmg, Tissue=dr.Tissue)
_PACKS = {}


def _pack(key):
    if key not in _PACKS:
        _PACKS[key] = dr.read_rpk(DATA / f"{key}.rpk", allow_uncertified=True)
    return _PACKS[key]


@pytest.fixture
def naive_replay(monkeypatch):
    """Keep the shared scenarios on the estimator used by the frozen reference."""
    replay = dr.ReplayPack.replay

    def direct(pack, waveform, **read):
        read.setdefault("estimator", "naive")
        return replay(pack, waveform, **read)

    monkeypatch.setattr(dr.ReplayPack, "replay", direct)


@pytest.mark.parametrize("name,key,fn", SCENARIOS, ids=[s[0] for s in SCENARIOS])
def test_matches_sim(name, key, fn, naive_replay):
    if name in INDEX["failed"]:
        with pytest.raises(Exception) as e:
            fn(NS, _pack(key))
        assert f"{type(e.value).__name__}: {e.value}" == INDEX["failed"][name]
        return
    got = np.asarray(fn(NS, _pack(key)))
    want = REF[name]
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12)
