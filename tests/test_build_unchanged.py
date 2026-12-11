"""Byte fingerprints of played waveforms recorded before built timings were stated."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.sequences import from_btensor_waveform, from_pgste_waveform, from_waveform
from dmipy_replay.sequences import instantaneous, to_gradient_array
from dmipy_replay.sequences.pulseq import from_pulseq
from test_built_timings import SCAN, _build

DATA = Path(__file__).parent / "data"
Z = [0.0, 0.0, 1.0]
X = [1.0, 0.0, 0.0]


def _waveform_cases():
    for index, (family, timings, te, n_t, slew) in enumerate(SCAN):
        yield f"{family}-grid-{index}", _build(family, *timings, te, n_t, slew)

    for slew in (np.inf, 200.0, 100_000.0):
        yield f"pgse-off-grid-{slew}", dr.pgse(Z, 0.012, 0.04, bvalues=1e9, TE=0.075, slew_rate=slew)
    yield "pgse-gradient-target", dr.pgse(X, 0.012, 0.04, gradient_strengths=0.04)
    yield "pgse-abutting", dr.pgse(Z, 0.012, 0.012, bvalues=1e9, n_t=101, slew_rate=np.inf)

    for slew in (200.0, np.inf):
        for shape in ("trapezoid", "cosine"):
            yield f"ogse-{shape}-{slew}", dr.ogse(Z, 50.0, 0.02, Delta=0.027, shape=shape, bvalues=1e8,
                                                 TE=0.061, n_t=300, slew_rate=slew)
        yield f"ste-{slew}", dr.ste(0.02, bvalues=1e8, n_t=500, slew_rate=slew)
        yield f"pte-{slew}", dr.pte(Z, 0.02, bvalues=1e8, n_t=500, slew_rate=slew)
        yield f"gre-weighted-{slew}", dr.gre(0.04, gradient_directions=Z, bvalues=1e8, delta=0.005, Delta=0.01,
                                            n_t=500, slew_rate=slew)
        yield f"cpmg-weighted-{slew}", dr.cpmg(2, 0.004, bvalues=1e7, slew_rate=slew)
        yield f"splice-{slew}", dr.splice(X, 0.015, 0.025, 3, 0.01, bvalues=1e9, TE_prep=0.08,
                                         beta_deg=150, n_t_per_echo=40, slew_rate=slew)
        yield f"fexi-{slew}", dr.fexi(X, 0.004, 0.01, 0.1, b_f=1e9, bvalues=0.8e9, dt=1e-5, slew_rate=slew)

    yield "gre-unweighted", dr.gre(0.04)
    yield "cpmg-unweighted", dr.cpmg(2, 0.004)
    yield "btable", dr.from_btable([0.0, 1000.0], [[0, 0, 0], Z], delta=0.012, Delta=0.04)

    for index, seq in enumerate(dr.fexi_protocol(X, 0.004, 0.01, [0.06, 0.1], b_f=1e9, bvalues=[0, 0.8e9], dt=1e-5)):
        yield f"fexi-protocol-{index}", seq

    G = np.zeros((1, 29, 3), dtype=np.float32)
    G[:, 2:6, 2] = G[:, 20:24, 2] = 0.03
    yield "from-btensor-waveform", from_btensor_waveform(G, 1e-3)
    yield "from-pgste-waveform", from_pgste_waveform(G, 1e-3, store_idx=8, recall_idx=19)
    G[:, 20:24] *= -1
    yield "from-waveform", from_waveform(G, 1e-3, [Z], delta=0.008, Delta=0.019)

    for path in sorted((DATA / "seq").glob("*.seq")):
        yield f"pulseq-{path.stem}", from_pulseq(path)

    seq = dr.pgse([Z, X], 0.005, 0.012, bvalues=[0, 1e9], n_t=500)
    yield "instantaneous", instantaneous(seq)
    yield "to-gradient-array", to_gradient_array(seq)


def _played_arrays(sequence):
    if isinstance(sequence, tuple):
        G_eff, dt = sequence
        return {"dt": np.asarray(dt), "G_eff": G_eff}
    return {
        "dt": np.asarray(sequence.dt),
        "G": sequence.G,
        "G_eff": sequence.G_eff,
        "readout": np.asarray(sequence.readout, dtype="<i8"),
        "rf_time": np.asarray([event.t_s for event in sequence.rf]),
    }


def _bytes(array):
    array = np.asarray(array, dtype=array.dtype.newbyteorder("<"))
    return f"{array.dtype.str} {array.shape!r}\n".encode() + array.tobytes()


def _fingerprint(arrays):
    digest = sha256()
    for field, array in arrays.items():
        digest.update(field.encode() + b"\n")
        digest.update(_bytes(array))
    return digest.hexdigest()


def _assert_matches(name, arrays, expected):
    assert _fingerprint(arrays) == expected[name], f"{name}: waveform bytes changed"


@pytest.fixture
def baseline_build():
    return json.loads((DATA / "waveform-build-sha256.json").read_text())


@pytest.mark.x64_exact
def test_build_unchanged(baseline_build):
    checked = set()
    for name, sequence in _waveform_cases():
        _assert_matches(name, _played_arrays(sequence), baseline_build)
        checked.add(name)
    assert checked == baseline_build.keys()


def test_build_unchanged_detects_a_moved_sample():
    name = "pgse-off-grid-inf"
    arrays = _played_arrays(next(seq for case, seq in _waveform_cases() if case == name))
    G = arrays["G"].copy()
    onset = np.flatnonzero(G[0, :, 2])[0]
    G[0, [onset - 1, onset], 2] = G[0, [onset, onset - 1], 2]
    with pytest.raises(AssertionError, match=f"{name}: waveform bytes changed"):
        _assert_matches(name, dict(arrays, G=G), {name: _fingerprint(arrays)})
