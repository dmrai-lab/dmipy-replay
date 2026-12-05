"""Read a sparse weight column with many distinct objects and validate the per-rung terms and read inputs."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from many_objects_cases import FIELDS, N_GROUPS, cases, load, run  # noqa: E402

from dmipy_replay.replay.weights import column as wc  # noqa: E402
from dmipy_replay.replay.weights import reader as wr  # noqa: E402
from dmipy_replay.replay.weights.read import WeightsColumn, target_table  # noqa: E402

ENC, KT = load()
CASES = cases(ENC, KT)


def test_the_fixture_is_a_production_cells_shape():
    h = ENC.header
    d = h["reference"]["designs"][0]
    assert h["n_objects"] == 10_000 and len(d["rungs"]) == 201 and len(h["sealed_objects"]) == 7_000
    col = wc.decode(ENC, "object", [0, 1])
    assert len(np.unique(col.obj)) > 5_000 and 8 < len(col.walker) / h["n_walkers"] < 12      # distinct objects


def _pooled_five():
    """A header of two 5-node designs, a rung per walker on the first half of the walkers and per (walker, object) on
    the second: the reads below are of it (a 201-node reference reads the same way, slower)."""
    h = copy.deepcopy(CASES["B5_uniform"][0])
    n = h["n_walkers"]
    a, b = (copy.deepcopy(h["reference"]["designs"][0]) for _ in range(2))
    a.update(kind="walker", walkers=[0, n // 2], seed=77)
    b.update(walkers=[n // 2, n])
    h["reference"]["designs"] = [a, b]
    return h


def _read(header, table, n_held=None):
    col = WeightsColumn(wc.Encoded(header, ENC.streams), n_held=n_held, walkers_shuffled=True if n_held else None)
    return col, col.read_horizons(table, CASES["A_obj"][2])


def test_a_header_changed_between_reads_is_read_anew():
    """A column whose header is changed in place after a read reads the changed header: the same numbers as a column
    built on a copy of it, not the first read's."""
    header, table = _pooled_five(), CASES["A_obj"][1]
    col, first = _read(header, table)
    d = header["reference"]["designs"][1]
    d["rungs"] = (np.asarray(d["rungs"]) * 0.5).tolist()                         # the second design's nodes halved
    again = col.read_horizons(table, CASES["A_obj"][2])
    fresh = _read(copy.deepcopy(header), table)[1]
    for f in FIELDS:
        assert np.array_equal(getattr(again, f), getattr(fresh, f)), f
    assert not np.array_equal(again.log_w, first.log_w)


def test_a_target_changed_between_reads_is_read_anew():
    header, table = _pooled_five(), CASES["A_obj"][1].copy()
    col, first = _read(header, table)
    table *= 1.25
    again = col.read_horizons(table, CASES["A_obj"][2])
    fresh = _read(header, table.copy())[1]
    assert np.array_equal(again.log_w, fresh.log_w) and not np.array_equal(again.log_w, first.log_w)


def test_a_second_different_header_is_checked():
    """The header's check is made for every header a read is given: after a read of a valid header, a different header
    that cannot be right is refused by name, through the column and through the reader's functions."""
    header, table = _pooled_five(), CASES["A_obj"][1]
    col, _ = _read(header, table)
    bad = copy.deepcopy(header)
    bad["reference"]["designs"][0]["rungs"][3][0] = 0.5                         # object 0 is sealed
    rows = wc.decode(wc.Encoded(header, ENC.streams), "object", [0, 1])
    wr.log_weight_horizons(rows, header, table, [len(rows.walker)])
    with pytest.raises(wc.CodecRefusal, match="^weights_header_field_invalid: .*sealed"):
        wr.log_weight_horizons(rows, bad, table, [len(rows.walker)])
    with pytest.raises(wc.CodecRefusal, match="^weights_header_field_invalid: .*sealed"):
        wr.ReferenceTerms(bad)
    header["reference"]["designs"][0]["rungs"][3][0] = 0.5                      # the column's own header, in place
    with pytest.raises(wc.CodecRefusal, match="^weights_header_field_invalid: .*sealed"):
        col.read_horizons(table, CASES["A_obj"][2])


def test_the_rung_terms_are_the_per_rung_terms():
    """:func:`rung_terms` row ``k`` is :func:`cell_terms` and :func:`cell_interval` of rung ``k``; the compensators and
    the column sums likewise, entry for entry."""
    col = wc.decode_chunk(ENC, "object", [0, 1], 3, 128)
    table = wr.RungTable(np.asarray(ENC.header["reference"]["designs"][0]["rungs"])[::7])
    kr = table.rungs[:, col.obj]
    kt = wc.table_at(col, CASES["A_obj"][1])
    ng = np.where((col.ng[None, :] > 0) & (kr == 0), 0, col.ng[None, :])
    x, rem, qe, dl = wr.rung_terms(ng, col.U, kt, table, col.obj, col.u_max, col.steps)
    comp = wr.rung_compensators(col.U, table, col.obj, col.u_max)
    for k in range(len(kr)):
        want = wr.cell_terms(ng[k], col.U, kt, kr[k], col.u_max, col.steps)
        assert all(np.array_equal(a, b) for a, b in zip((x[k], rem[k], qe[k]), want))
        assert np.array_equal(dl[k], wr.cell_interval(col.U, kt, kr[k], col.u_max, col.steps))
        assert np.array_equal(comp[k], wr.cell_compensator(col.U, kr[k], col.u_max))
    inv = col.walker
    assert np.array_equal(wr.bincount_columns(inv, comp.T, 128),
                          np.stack([np.bincount(inv, comp[k], 128) for k in range(len(kr))], 1))


def test_the_rung_check_refuses_where_the_rung_tables_are_refused():
    """:func:`check_rungs_resolve` refuses exactly where a rung's table, tiled over the bands, is refused by
    :func:`cell_kappa`, with its text; at a level that holds the objects, and on no row, nothing is refused."""
    h = ENC.header
    nb = len(h["band_edges"]) - 1
    varying = np.asarray(h["reference"]["designs"][0]["rungs"])[:4]
    uniform = np.full((2, h["n_objects"]), 0.03)
    for level, segs in (("walker", [0, 1]), ("walker", [1]), ("object", [0, 1])):
        col = wc.decode_chunk(ENC, level, segs, 0, 128)
        for rungs in (varying, uniform):
            for c in (col, wc.head(col, 0)):
                want = None
                try:
                    for r in rungs:
                        wc.cell_kappa(c, wc.rung_table(r, nb), h["band_edges"])
                except wc.CodecRefusal as e:
                    want = str(e)
                if want is None:
                    wr.check_rungs_resolve(c, rungs, nb)
                else:
                    with pytest.raises(wc.CodecRefusal) as got:
                        wr.check_rungs_resolve(c, rungs, nb)
                    assert str(got.value) == want


def test_the_rung_tables_hold_the_stated_bytes_and_the_read_stays_within_them():
    """The rung tables a read holds, beside what ``ROW_BYTES`` counts: ``RUNG_TABLE_BYTES`` per node and object for each
    density of the log weights and each design of the variance factor (24.1 MB per design at 201 x 10^4); the read's
    peak (tracemalloc) is the same at 1 536 and 2 048 walkers and within six tables per design (the tables, the header's
    rungs as arrays, and their sorting when the tables are formed)."""
    import tracemalloc
    header, table, durations = CASES["pooled_halved"][:3]
    terms, v = wr.ReferenceTerms(header), wr.VFactor(header, table, 2, header["n_walkers"])
    tables = terms.tables + v.tables
    assert len(tables) == 4
    for t in tables:
        assert t.rungs.nbytes + t.index.nbytes == wr.RUNG_TABLE_BYTES * t.rungs.size <= 24.2e6
    peaks = []
    for n in (1536, 2048):                                                       # both designs in either prefix
        col = WeightsColumn(wc.Encoded(header, ENC.streams), n_held=n, walkers_shuffled=True)
        col.read_horizons(table, durations)                                     # the streams pulled
        tracemalloc.start()
        col.read_horizons(table, durations)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    assert abs(peaks[1] - peaks[0]) < 5e6 and max(peaks) <= 6 * 2 * wr.RUNG_TABLE_BYTES * 201 * 10_000, peaks


def test_the_groups_variance_factor_is_per_group():
    got = run(ENC, CASES["pooled_obj"])
    assert got["v_raw_groups"].shape == (2, N_GROUPS) and np.all(np.isfinite(got["v_raw_groups"]))


def test_a_uniform_target_reads_the_object_level():
    """A uniform target over a reference whose rungs differ between objects reads the object level (the walker level
    sums objects): judged once, before the first chunk."""
    header = CASES["A5_sched"][0]
    col = WeightsColumn(wc.Encoded(header, ENC.streams))
    assert col.needs(target_table(0.03, 2, header["n_objects"]), CASES["A_obj"][2][1]).level == "object"


def test_a_row_of_zero_target_load_under_loaded_rungs_is_not_taken_for_a_row_of_no_load():
    # the shortcut for rows of no load (target and every rung 0) must not take a sealed TARGET on an object the reference crosses:
    # there H = 1 / sum_k f_k exp(-a_k), not 1 (the lead's planted fault, 24 Nov 2026, passed the suite before this test)
    import math

    import numpy as np

    from dmipy_replay.replay.weights import reader as rd
    at = np.zeros(4)
    ak = np.array([[0.0, 0.0], [0.5, 1.0], [0.0, 0.0], [0.25, 0.0]])
    f = np.array([0.5, 0.5])
    got = rd.poisson_mixture_second_moment(at, ak, f)
    want = [1.0, 1.0 / (0.5 * math.exp(-0.5) + 0.5 * math.exp(-1.0)), 1.0, 1.0 / (0.5 * math.exp(-0.25) + 0.5)]
    assert np.allclose(got, want, rtol=1e-13, atol=0)
