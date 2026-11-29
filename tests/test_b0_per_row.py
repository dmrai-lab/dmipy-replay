"""One B0 direction per measurement row: ``image(..., b0_direction=(n_rows, 3))`` on the committed time-segment
fixture (the layout the other time-segment tests read), a 36-row PGSE played at 36 directions.

(a) One call with the 36 directions equals 36 single-direction calls row by row -- bit-equal on every backend: the
per-row contraction writes the same float64 products (``channel * coef[m, c]``) in the same channel order as the
one-direction contraction of row ``m``'s direction, rounds to float32 at the same place and adds into the same phase,
so the arithmetic order allows it. (b) A planted fault -- one row's direction swapped in the per-row coefficients --
makes that equality fail at the swapped rows. (c) Refusals by name: a non-unit direction row, a row count that does
not match the sequence. (d) The measured wall time of one 36-direction call against 36 single calls on this CPU."""
import time
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay.time_segments import TimeSegmentLayout
from segment_scenarios import N_T, TISSUE_KW, TE

DATA = Path(__file__).parent / "data"
N_ROWS = 36                                                            # directions and rows of the rotation series


@pytest.fixture(scope="module")
def lay():
    return TimeSegmentLayout(str(DATA / "time_segments"))


@pytest.fixture(scope="module")
def dirs():
    """``(N_ROWS, 3)`` unit directions, one per measurement row of the sequence."""
    rng = np.random.default_rng(852)
    u = rng.normal(size=(N_ROWS, 3))
    return u / np.linalg.norm(u, axis=1)[:, None]


@pytest.fixture(scope="module")
def seq(dirs):
    """The 36-row PGSE the fixture's ``box`` partition stores: row ``m`` plays ``dirs[m]``."""
    b = np.tile([1e9, 3e9, 0.0], N_ROWS // 3)
    return dr.pgse(dirs.tolist(), 4e-3, 10e-3, bvalues=b, TE=TE, n_t=N_T, slew_rate=np.inf)


def _one_row(seq, m):
    """The one-row sequence playing row ``m`` of ``seq``."""
    return type(seq)(G=np.asarray(seq.G[m:m + 1]).copy(), dt=seq.dt, rf=seq.rf, readout=seq.readout)


def _tiered():
    return dict(tissue=dr.Tissue(**TISSUE_KW), scanner=3.0)


@pytest.mark.parametrize("backend,device", [("numpy", None), ("jax", None), ("torch", "cpu")])
def test_one_call_with_36_directions_equals_36_single_direction_calls(lay, dirs, seq, backend, device):
    if backend != "numpy":
        pytest.importorskip(backend)
    S, floor = lay.image(seq, b0_direction=dirs, backend=backend, device=device, **_tiered())
    assert S.shape == lay.grid.shape + (N_ROWS,)
    floors = []
    for m in range(N_ROWS):
        S1, floor1 = lay.image(_one_row(seq, m), b0_direction=dirs[m], backend=backend, device=device, **_tiered())
        np.testing.assert_array_equal(S[..., m], S1[..., 0])          # bit-equal: same products, order and rounding
        floors.append(floor1)
    np.testing.assert_array_equal(floor, np.maximum.reduce(floors))   # the floor is the max over the rows


def test_a_planted_fault_one_row_s_direction_swapped_fails_that_equality(lay, dirs, seq, monkeypatch):
    """The per-row coefficients with rows 0 and 1's directions swapped: the one-call image at row 0 is then the
    single-call image of row 1's direction, so the row-by-row equality of the test above fails at the swapped rows."""
    from dmipy_replay.replay import time_segments as ts
    orig = ts.TimeSegmentLayout._field_spec

    def swapped(self, g, b0_direction, a_iso, a_aniso, n_rows=None):
        b0 = np.asarray(b0_direction, np.float64)
        if b0.ndim == 2 and b0.shape[0] == N_ROWS:
            b0 = b0.copy()
            b0[[0, 1]] = b0[[1, 0]]                                   # the planted fault: two rows' directions swapped
        return orig(self, g, b0, a_iso, a_aniso, n_rows=n_rows)

    monkeypatch.setattr(ts.TimeSegmentLayout, "_field_spec", swapped)
    S, _ = lay.image(seq, b0_direction=dirs, **_tiered())
    monkeypatch.undo()
    S0, _ = lay.image(_one_row(seq, 0), b0_direction=dirs[0], **_tiered())    # the correct single call for row 0
    S1, _ = lay.image(_one_row(seq, 1), b0_direction=dirs[1], **_tiered())    # the correct single call for row 1
    S0f, _ = lay.image(_one_row(seq, 0), b0_direction=dirs[1], **_tiered())   # row 0 played at row 1's field direction
    S1f, _ = lay.image(_one_row(seq, 1), b0_direction=dirs[0], **_tiered())   # row 1 played at row 0's field direction
    S2, _ = lay.image(_one_row(seq, 2), b0_direction=dirs[2], **_tiered())
    np.testing.assert_array_equal(S[..., 0], S0f[..., 0])              # the fault: row 0 carries row 1's direction ...
    np.testing.assert_array_equal(S[..., 1], S1f[..., 0])              # ... and row 1 row 0's
    assert not np.array_equal(S[..., 0], S0[..., 0])                  # the equality fails at the swapped rows, by name
    assert not np.array_equal(S[..., 1], S1[..., 0])
    np.testing.assert_array_equal(S[..., 2], S2[..., 0])              # an untouched row still equals


def test_a_non_unit_direction_row_is_refused_by_name(lay, dirs, seq):
    bad = dirs.copy()
    bad[7] *= 2.0
    with pytest.raises(ValueError, match="every b0_direction row is a unit vector: row 7 has norm 2"):
        lay.image(seq, b0_direction=bad, **_tiered())


def test_a_row_count_that_does_not_match_the_sequence_is_refused_by_name(lay, dirs, seq):
    with pytest.raises(ValueError, match="b0_direction holds 35 directions, one per measurement row, "
                                         "but the sequence has 36 rows"):
        lay.image(seq, b0_direction=dirs[:N_ROWS - 1], **_tiered())
    with pytest.raises(ValueError, match="b0_direction holds 37 directions"):
        lay.image(seq, b0_direction=np.vstack([dirs, dirs[:1]]), **_tiered())
    with pytest.raises(ValueError, match="but the sequence has 36 rows"):      # checked whatever the tiers
        lay.image(seq, b0_direction=dirs[:N_ROWS - 1])


def test_a_non_unit_single_direction_is_still_refused_by_name(lay, seq):
    with pytest.raises(ValueError, match="b0_direction is a unit vector"):
        lay.image(seq, b0_direction=(0.6, 0.0, 0.0), **_tiered())


def test_tier_maps_takes_one_direction(lay, dirs):
    with pytest.raises(ValueError, match="one direction per measurement row"):
        lay.tier_maps("box", dr.Tissue(**TISSUE_KW), 3.0, b0_direction=dirs)


def test_the_measured_wall_time_of_one_36_direction_call_against_36_single_calls(lay, dirs, seq):
    lay.image(seq, b0_direction=dirs, **_tiered())                     # warm: the columns read, the kernels traced
    for m in range(N_ROWS):
        lay.image(_one_row(seq, m), b0_direction=dirs[m], **_tiered())
    t0 = time.perf_counter()
    lay.image(seq, b0_direction=dirs, **_tiered())
    t_one = time.perf_counter() - t0
    t_singles = 0.0
    for m in range(N_ROWS):
        t0 = time.perf_counter()
        lay.image(_one_row(seq, m), b0_direction=dirs[m], **_tiered())
        t_singles += time.perf_counter() - t0
    print(f"\none 36-direction call: {t_one:.3f} s; 36 single-direction calls: {t_singles:.3f} s "
          f"({t_singles / t_one:.1f}x, {t_singles / N_ROWS:.3f} s per single call)")
    assert t_one > 0.0 and t_singles > 0.0                             # both ran; the ratio is measured, not asserted
