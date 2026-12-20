"""The call sweeps and the byte fingerprint of the pair builders (``pgse``, ``dde``, ``tde``).

The sweeps use only the signatures these builders had before they were unified on one pair plan, so the same
cases run on the code that recorded ``tests/data/pairs_identity/reference.json`` and on the code that is tested
against it. A fingerprint is the sha256 of the canonical bytes of each stored field of a built sequence: the played
gradient ``G`` (with its dtype and shape), ``dt``, the RF schedule, the timing budget, the ``Encoding``, the
``build_record`` and the ``build_spec``.
"""
from hashlib import sha256
import struct

import numpy as np

import dmipy_replay as dr

FIELDS = ("G", "dt", "rf", "timing", "encoding", "build_record", "build_spec", "family")


def canon(x):
    """Canonical bytes of a value: arrays by dtype, shape and buffer, floats by their IEEE bytes, containers by
    their canonical members, anything else by its type and repr."""
    if x is None:
        return b"N"
    if isinstance(x, np.ndarray):
        return b"A" + x.dtype.str.encode() + repr(x.shape).encode() + np.ascontiguousarray(x).tobytes()
    if isinstance(x, (bool, np.bool_)):
        return b"B1" if x else b"B0"
    if isinstance(x, (int, np.integer)):
        return b"I" + str(int(x)).encode()
    if isinstance(x, (float, np.floating)):
        return b"F" + struct.pack("<d", float(x))
    if isinstance(x, str):
        return b"S" + x.encode()
    if isinstance(x, dict):
        return b"D{" + b",".join(canon(k) + b":" + canon(x[k]) for k in sorted(x, key=repr)) + b"}"
    if isinstance(x, (list, tuple)):
        return b"L[" + b",".join(canon(v) for v in x) + b"]"
    if hasattr(x, "__dataclass_fields__"):
        return b"C" + type(x).__name__.encode() + canon({k: getattr(x, k) for k in x.__dataclass_fields__})
    if hasattr(x, "__dict__") and not callable(x):
        return b"O" + type(x).__name__.encode() + canon(vars(x))
    return b"R" + type(x).__name__.encode() + repr(x).encode()


def fingerprint(seq):
    """``{field: sha256 hex}`` of every stored field of ``seq``, and ``G_values``: the sha256 of ``G + 0.0``, the played
    gradient with the sign bit of every zero cleared (``-0.0 + 0.0 == +0.0``), which compares values only."""
    out = {name: sha256(canon(getattr(seq, name))).hexdigest() for name in FIELDS}
    out["G_values"] = sha256(canon(seq.G + np.float32(0.0))).hexdigest()
    return out


def _timing():
    return dr.SequenceTiming(t_excite=2e-3, t_refocus=4e-3, t_readout_pre_echo=3e-3)


def _pgse_cases():
    Z, X, D = [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [[1, 0, 0], [0, 1, 0], [0.6, 0.0, 0.8]]
    out = {}
    for slew in (np.inf, 200.0, 50.0):
        for tm_name, tm in (("free", None), ("budget", _timing())):
            tag = f"slew={slew}-timing={tm_name}"
            for TE in (None, 0.09):
                te_tag = f"TE={TE}"
                out[f"b-dirs-{tag}-{te_tag}"] = lambda slew=slew, tm=tm, TE=TE: dr.pgse(
                    D, 0.008, 0.03, bvalues=[0.0, 5e8, 1e9], TE=TE, n_t=400, slew_rate=slew, timing=tm)
                out[f"G-dirs-{tag}-{te_tag}"] = lambda slew=slew, tm=tm, TE=TE: dr.pgse(
                    D, [0.008, 0.01, 0.006], [0.03, 0.035, 0.025], gradient_strengths=[0.0, 0.03, 0.06], TE=TE,
                    n_t=300, slew_rate=slew, timing=tm)
                out[f"b-one-{tag}-{te_tag}"] = lambda slew=slew, tm=tm, TE=TE: dr.pgse(
                    Z, 0.012, 0.04, bvalues=2e9, TE=TE, slew_rate=slew, timing=tm)
                out[f"G-one-{tag}-{te_tag}"] = lambda slew=slew, tm=tm, TE=TE: dr.pgse(
                    X, 0.012, 0.04, gradient_strengths=0.04, TE=TE, n_t=640, slew_rate=slew, timing=tm)
    out["b-default-directions"] = lambda: dr.pgse(None, [0.01, 0.012], [0.03, 0.04], bvalues=[1e9, 2e9])
    out["abutting"] = lambda: dr.pgse(Z, 0.012, 0.012, bvalues=1e9, n_t=101, slew_rate=np.inf)
    return out


_N1, _N2, _N3 = [1.0, 0.0, 0.0], [0.6, 0.0, 0.8], [0.0, 1.0, 0.0]
_NS = ([[1, 0, 0], [0, 1, 0]], [[0, 1, 0], [0, 0, 1]])


def _dde_cases():
    out = {}
    for dt, delta, Delta, tau in ((1e-4, 8e-3, 20e-3, 10e-3), (2e-4, 4e-3, 4e-3, 2e-3), (1e-3, 5e-3, 20e-3, 10e-3)):
        t = f"dt={dt}-delta={delta}-Delta={Delta}-mix={tau}"
        out[f"scalar-G-{t}"] = lambda a=(dt, delta, Delta, tau): dr.dde(_N1, _N3, 0.04, a[1], a[2], a[3], dt=a[0])
        out[f"pair-G-{t}"] = lambda a=(dt, delta, Delta, tau): dr.dde(_N1, _N2, (0.04, 0.03), a[1], a[2], a[3], dt=a[0])
        out[f"signed-G-{t}"] = lambda a=(dt, delta, Delta, tau): dr.dde(_N1, _N2, (-0.04, 0.03), a[1], a[2], a[3], dt=a[0])
        out[f"batch-{t}"] = lambda a=(dt, delta, Delta, tau): dr.dde(
            _NS[0], _NS[1], [[0.04, 0.02], [0.0, 0.05]], a[1], a[2], a[3], dt=a[0])
    return out


def _tde_cases():
    out = {}
    for dt, delta, Delta, tau in ((1e-4, 8e-3, 20e-3, (10e-3, 6e-3)), (1e-4, 8e-3, 20e-3, 10e-3),
                                  (2e-4, 4e-3, 8e-3, (2e-3, 4e-3)), (1e-3, 5e-3, 21e-3, (10e-3, 12e-3))):
        t = f"dt={dt}-delta={delta}-Delta={Delta}-mix={tau}"
        a = (dt, delta, Delta, tau)
        out[f"scalar-G-{t}"] = lambda a=a: dr.tde(_N1, _N2, _N3, 0.04, a[1], a[2], a[3], dt=a[0])
        out[f"triple-G-{t}"] = lambda a=a: dr.tde(_N1, _N2, _N3, (0.04, -0.03, 0.05), a[1], a[2], a[3], dt=a[0])
        out[f"b-scalar-{t}"] = lambda a=a: dr.tde(_N1, _N2, _N3, None, a[1], a[2], a[3], dt=a[0], bvalues=3e8)
        out[f"b-triple-{t}"] = lambda a=a: dr.tde(_N1, _N2, _N3, None, a[1], a[2], a[3], dt=a[0],
                                                  bvalues=(1e8, 0.0, 4e8))
        out[f"batch-{t}"] = lambda a=a: dr.tde(
            _NS[0], _NS[1], [[0, 0, 1], [1, 0, 0]], [[0.04, 0.02, 0.01], [0.0, 0.05, 0.03]], a[1], a[2], a[3],
            dt=a[0])
    return out


def cases():
    """``{name: zero-argument builder}`` of every case of the identity sweep."""
    out = {}
    for family, group in (("pgse", _pgse_cases()), ("dde", _dde_cases()), ("tde", _tde_cases())):
        for name, make in group.items():
            out[f"{family}/{name}"] = make
    return out


def fingerprints():
    """``{name: fingerprint}`` for every case; a case that refuses records ``{"error": message}``."""
    out = {}
    for name, make in cases().items():
        try:
            out[name] = fingerprint(make())
        except ValueError as exc:
            out[name] = {"error": str(exc)}
    return out
