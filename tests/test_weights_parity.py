"""Reference rung selection, weight constants, and early refusal of unsupported targets."""
from pathlib import Path

import numpy as np
import pytest

from dmipy_replay.replay.weights import basis as wb
from dmipy_replay.replay.weights import column as wc
from dmipy_replay.replay.weights import reader as wr
from dmipy_replay.replay.weights import rung
from dmipy_replay.replay.weights.read import WeightsColumn

DATA = Path(__file__).parent / "data" / "weights"
ENC = wc.load(DATA / "sparse_trials.npz")
EDGES = np.asarray(ENC.header["band_edges"])


# --------------------------------------------------------------------------------------------------- the basis


# --------------------------------------------------------------------------------------------------- the rung rule


def test_rung_frequencies_follow_the_probabilities():
    k = rung.rung_of(77, np.full(5, 0.2), np.arange(12000)[:, None], np.arange(150)[None, :])
    n = k.size
    sig = np.sqrt(n * 0.2 * 0.8)
    assert all(abs(np.sum(k == r) - n / 5) < 4 * sig for r in range(5))


# --------------------------------------------------------------------------------------------------- the column


# --------------------------------------------------------------------------------------------------- the mixtures


# --------------------------------------------------------------------------------------------------- the client's read


def test_a_target_no_shipped_level_serves_is_refused_by_name_before_anything_is_decoded():
    wc_ = WeightsColumn(ENC)
    tab = np.tile(np.linspace(0.1, 0.5, 150)[None, :], (EDGES.size - 1, 1)) * np.linspace(1.0, 2.0, EDGES.size - 1)[:, None]
    with pytest.raises(wc.CodecRefusal, match="weights_level_too_coarse"):
        WeightsColumn(wc.Encoded({**ENC.header, "levels": {k: v for k, v in ENC.header["levels"].items()
                                                           if k in ("walker", "object")}}, ENC.streams)).needs(
            tab, float(EDGES[-1]) * wc_.step_s)


def test_the_constants_are_stated_once():
    src = Path(wr.__file__).parent.parent.parent
    hits = {c: [p.name for p in src.rglob("*.py") if any(ln.startswith(c + " =") for ln in p.read_text().splitlines())]
            for c in ("V_SAFETY", "BUDGET_MAX")}
    assert hits == {"V_SAFETY": ["reader.py"], "BUDGET_MAX": ["reader.py"]}
    assert wr.V_SAFETY == 2.0 and wr.BUDGET_MAX == 10.0
