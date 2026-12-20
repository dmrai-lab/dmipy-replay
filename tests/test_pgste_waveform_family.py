"""An arbitrary designed stimulated-echo waveform is a waveform, not a PGSTE.

A consumer that routes rows by ``family`` (a PGSE closed form for ``pgse``/``pgste``, a waveform kernel otherwise)
must not send a designed waveform down the closed form. The oracle is the contract itself, stated independently of
the builder: the closed-form families are exactly those a caller specifies by (gradient strength or b, delta, Delta/TM);
``from_pgste_waveform`` is given sampled gradients only, so it cannot be one of them.
"""
import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.sequences import from_pgste_waveform

CLOSED_FORM_FAMILIES = ("pgse", "pgste")


def _designed(shape):
    """Two same-sign lobes of equal duration around a gradient-off mixing time, 1 ms steps."""
    G = np.zeros((28, 3))
    if shape == "square":
        lobe = np.full(4, 0.03)
    else:                                   # a half-sine lobe: no rectangular pulse, so no closed-form (g, delta)
        lobe = 0.05 * np.sin(np.pi * (np.arange(4) + 0.5) / 4)
    G[2:6, 2] = G[20:24, 2] = lobe
    return from_pgste_waveform(G, 1e-3, store_idx=8, recall_idx=19), G


def test_designed_waveform_is_not_labelled_as_a_closed_form_family():
    seq, _ = _designed("sine")
    assert seq.family not in CLOSED_FORM_FAMILIES, (
        f"a designed waveform carries family {seq.family!r}: a router would apply the PGSE closed form to it")


def test_square_lobes_from_the_waveform_reader_are_still_a_waveform():
    """Even lobes that happen to be square: the reader was given samples, not (g, delta, Delta, TM)."""
    seq, _ = _designed("square")
    assert seq.family not in CLOSED_FORM_FAMILIES


def test_the_canonical_builder_is_still_pgste():
    seq = dr.pgste([[0, 0, 1]], 4e-3, 20e-3, bvalues=[1e9])
    assert seq.family == "pgste" and seq.stimulated_echo


def test_the_designed_waveform_is_still_recorded_as_a_stimulated_echo():
    """The relabel loses nothing: the stimulated-echo structure stays readable from the sequence itself."""
    seq, _ = _designed("sine")
    assert seq.stimulated_echo and seq.TM == pytest.approx(0.011, abs=1e-12)
    assert seq.encoding.ste_flip_angles == (90.0, 90.0, 90.0)
