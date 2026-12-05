"""Mixture reads of the stored weight column and named refusals for malformed headers and streams."""
import copy
from pathlib import Path

import numpy as np
import pytest

from dmipy_replay.replay.weights import column as wc
from dmipy_replay.replay.weights import reader as wr
from dmipy_replay.replay.weights.read import WeightsColumn

DATA = Path(__file__).parent / "data" / "weights"
LEVELS = ("walker", "object", "band", "cell")
SEGS = {"one": [0, 1], "pw": [0, 1], "po": [0, 1], "pooled": [0, 1], "short_full": [0, 1, 2, 3], "short_cut": [0, 1]}
COLUMNS = {t: wc.load(DATA / f"mix_{t}.npz") for t in SEGS}


# ---------------------------------------------------------------------------------------------------- through WeightsColumn


def test_a_rung_per_walker_and_object_needs_the_object_level_even_for_a_uniform_target():
    wcol = WeightsColumn(COLUMNS["pooled"])
    uniform = np.full((20, 5), 0.3)
    assert wcol.needs(uniform, 200 * wcol.step_s).level == "object"
    assert WeightsColumn(COLUMNS["pw"]).needs(uniform, 200 * wcol.step_s).level == "walker"
    assert WeightsColumn(COLUMNS["one"]).needs(uniform, 200 * wcol.step_s).level == "walker"


# ---------------------------------------------------------------------------------------------------- a walk that ends early


def test_an_empty_chunk_with_bytes_is_refused_by_name():
    enc = COLUMNS["short_full"]                                 # segment 2: the walk never reached it, every chunk is empty
    streams = dict(enc.streams)
    k = ("object", 2, "ng")
    bits, stream, off = streams[k]
    assert len(stream) == 0 and np.all(np.asarray(off) == 0)
    streams[k] = (bits, b"x", np.array([0] + [1] * (len(off) - 1)))
    with pytest.raises(wc.CodecRefusal, match="weights_codec_stream_mismatch"):
        wc.decode(wc.Encoded(enc.header, streams), "object", [2])


# ---------------------------------------------------------------------------------------------------- the header alone


@pytest.mark.parametrize("edit", ["kind", "field", "header"])
def test_a_time_switched_design_is_refused_by_name(edit):
    h = copy.deepcopy(COLUMNS["pooled"].header)
    d = h["reference"]["designs"][1]
    if edit == "kind":
        d["kind"] = "walker_epoch"
    elif edit == "field":
        d["epochs"] = [[0, 100], [100, 200]]
    else:
        d["epoch"] = 0
    with pytest.raises(wc.CodecRefusal, match="weights_epoch_design_not_read"):
        wc.check_header(h)
    with pytest.raises(wc.CodecRefusal, match="weights_epoch_design_not_read"):
        WeightsColumn(wc.Encoded(h, COLUMNS["pooled"].streams))


def test_a_column_needs_no_argument_beside_the_encoded_header():
    import inspect
    # beside the column only the walker prefix it is read on (a replay pack's walker view) and the pack's declaration that
    # its walkers are in random order (what makes a prefix a fair sample), never a reference value
    assert list(inspect.signature(WeightsColumn).parameters) == ["encoded", "n_held", "walkers_shuffled"]
    w = WeightsColumn(COLUMNS["pw"], walkers_shuffled=True)
    assert w.length_m == 2e-6 and w.step_s == 1.5e-6 and w.n_objects == 5 and w.n_walkers == 400
    assert w.prefix(100).n_walkers == 100 and w.prefix(100).header["n_walkers"] == 100


def test_the_hashed_rung_of_a_row_is_the_headers_own_design():
    """``own_reference`` per row: the walker's design, its hashed rung, read at the row's object (for the pooled column: the first 100 walkers' one rung 0.25, a ladder per walker, a ladder per object)."""
    enc = COLUMNS["pooled"]
    col = wc.decode(enc, "object", [0, 1])
    kr = wc.own_reference(enc.header, col)
    d0, d1, d2 = enc.header["reference"]["designs"]
    from dmipy_replay.replay.weights import rung
    w, o = col.walker, col.obj
    a = w < 100
    b = (w >= 100) & (w < 250)
    c = w >= 250
    assert np.all(kr[a] == 0.25)
    assert np.array_equal(kr[b], np.asarray(d1["rungs"])[rung.rung_of(d1["seed"], d1["fractions"], w[b]), 0])
    assert np.array_equal(kr[c], np.asarray(d2["rungs"])[rung.rung_of(d2["seed"], d2["fractions"], w[c], o[c]), o[c]])
    for lv in ("walker", "band"):
        with pytest.raises(wc.CodecRefusal, match="weights_level_too_coarse"):
            wc.own_reference(enc.header, wc.decode(enc, lv, [0, 1]))
