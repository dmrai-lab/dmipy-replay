"""The numerical contract between the block-statistics FINISH and the row reader."""

import numpy as np
import pytest

from dmipy_replay.replay.weights import finish
from test_weights_finish import NAMES, _column, _durations, _targets


LIMITS = {"log_w": 1e-12, "bound": 1e-13, "qexp": 1e-13, "delta": 1e-13, "v_w": 1e-13}


def _assert_within_limit(name, error):
    limit = LIMITS[name]
    assert error <= limit, f"{name}: measured {error:.17g}, limit {limit:.17g}"


@pytest.mark.parametrize("name", NAMES)
def test_finish_and_reader_stay_within_the_stated_bounds(name):
    column = _column(name)
    durations = _durations(column)
    per_object, _, tied = _targets(column, name)
    targets = [per_object, tied]
    got = finish.read_horizons(column, targets, durations)
    refs = [column.read_horizons(t, durations, walker_moments=True) for t in targets]
    maxima = {}
    for quantity in LIMITS:
        values = getattr(got, quantity)
        reader_field = "v_walkers" if quantity == "v_w" else quantity
        expected = np.stack([getattr(r, reader_field) for r in refs])
        finite = np.isfinite(expected)
        np.testing.assert_array_equal(np.isfinite(values), finite, err_msg=quantity)
        np.testing.assert_array_equal(values[~finite], expected[~finite], err_msg=quantity)
        values, expected = values[finite], expected[finite]
        error = np.abs(values - expected)
        if quantity != "log_w":
            np.testing.assert_array_equal(values[expected == 0], 0, err_msg=quantity)
            error = error[expected != 0] / np.abs(expected[expected != 0])
        maxima[quantity] = float(error.max())
    print(f"{name}: {maxima}")
    for quantity, error in maxima.items():
        _assert_within_limit(quantity, error)


@pytest.mark.parametrize("quantity, limit", [
    ("log_w", 1e-12), ("bound", 1e-13), ("qexp", 1e-13), ("delta", 1e-13), ("v_w", 1e-13),
])
def test_the_stated_bound_rejects_the_next_float(quantity, limit):
    _assert_within_limit(quantity, limit)
    with pytest.raises(AssertionError, match=rf"^{quantity}: measured"):
        _assert_within_limit(quantity, np.nextafter(limit, np.inf))


def test_finish_subtracts_the_rounded_log_mixture():
    # Each log share rounds away when added to its large negative density,
    # leaving two unit terms after shifting. Adding log(2) back to the large
    # shift rounds it away too. Subtracting the shift first retains -log(2).
    scale = float(2**54)
    bounds = np.zeros((1, 1, 2))
    density = dict(per_object=True, logf=np.zeros(1), logkd=np.zeros((1, 1)),
                   cD=np.array([[[scale]]]), tail_max=bounds, qe_max=bounds, dl_max=bounds)
    tables = dict(n_classes=1, step0=0.0, logt=np.zeros((1, 1)), cN=np.array([[[scale]]]),
                  log_shares=np.log([0.5, 0.5]), densities=[density, density])
    key = np.zeros(1, dtype=np.int64)
    log_w, _, _, _, impossible = finish._finish_core(
        finish._NumpyOps, 1, key, key, key[None, :], key, np.ones(1, dtype=np.int16),
        np.ones((1, 1)), np.ones(1, dtype=bool), tables)
    assert not impossible.any()
    np.testing.assert_array_equal(log_w.view(np.uint64), [[0]])


def test_single_target_keeps_each_walkers_prediction_at_each_read_end():
    from hashlib import sha256

    from test_weights_finish import DATA
    from test_weights_read_basis import TABLES

    for path, digest in (
        (DATA / "mix_pooled.npz", "c044d9d0996ac5fd19b25ac1efe39f3578430f6359a7d1b869d430633c75887a"),
        (TABLES, "cc9a38ceb095962f9e6fdbee8d68cdd8c0863185ab893981d8f44de431a1d5b3"),
    ):
        assert sha256(path.read_bytes()).hexdigest() == digest
    column = _column("pooled")
    durations = _durations(column)
    _, _, tied = _targets(column, "pooled")
    expected = column.read_horizons(tied, durations, walker_moments=True)
    actual = finish.read_horizons(column, [tied], durations)
    assert np.any(expected.v_walkers[0] != expected.v_walkers[1])
    np.testing.assert_allclose(actual.v_w[0], expected.v_walkers, rtol=1e-12, atol=0)
    np.testing.assert_allclose(actual.log_w[0], expected.log_w, rtol=0, atol=1e-12)
    for name in ("bound", "qexp", "delta"):
        np.testing.assert_allclose(getattr(actual, name)[0], getattr(expected, name), rtol=1e-12, atol=0)
