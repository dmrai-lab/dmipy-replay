"""A small NumPy encoder of wall contact as a running sum (``contact_sum``), written from the registry's text and not from
the reader, so the reader's tests have a second implementation to be held against.

``encode_entry`` takes a molecule's contact at the instants (metres, ``B(t_j) - B(0)``, ``(N, J + 1)`` with a zero first
column) and the unit, and returns what a writer stores: ``n_j = round(B_j / u)`` (the SUM is rounded, never the growth),
the growths ``g_j = n_j - n_(j-1)`` in ``bits`` bits, packed most significant bit first, the last byte padded with zeros.
``sine_bands`` makes the older form (two exact endpoints and ``K`` sine bands of the cumulative) from the same
contact, so a test can read both forms of one walk side by side.
"""
import math

import numpy as np


def pack_bits(values, bits):
    """``(N, ceil(J bits / 8))`` uint8 of the unsigned ``values`` ``(N, J)``, ``bits`` each, most significant bit first."""
    v = np.asarray(values, np.uint64)
    n, m = v.shape
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint64)
    flat = ((v[:, :, None] >> shifts[None, None, :]) & np.uint64(1)).astype(np.uint8).reshape(n, m * bits)
    return np.packbits(flat, axis=1)


def encode_entry(B, unit, *, bits=None, faces=("wall.inside",), D=2e-9, rho_max=1e-4, kappa_bind_max=None, start=None):
    """The stored form of one entry. ``B`` ``(N, J + 1)``: the contact at ``t_0 = 0 .. t_J`` from the window's start (first
    column zero). Returns ``(tensors, entry)``: ``{"blt_growth_e<e>": .., "blt_start_e<e>": ..}`` with the entry index left
    as ``{e}`` for :func:`assemble` to fill, and the header's entry dict. ``bits`` is taken from the largest growth when not
    given (1 to 32)."""
    B = np.asarray(B, np.float64)
    n = np.rint(B / unit).astype(np.int64)
    n[:, 0] = 0
    g = np.diff(n, axis=1)
    if (g < 0).any():
        raise ValueError("a contact never decreases: the growths must not be negative")
    largest = int(g.max()) if g.size else 0
    need = max(1, largest.bit_length())
    bits = need if bits is None else int(bits)
    if bits < need or not 1 <= bits <= 32:
        raise ValueError(f"{largest} does not fit in {bits} bits")
    start = np.zeros(B.shape[0]) if start is None else np.asarray(start, np.float64)
    tensors = {"blt_growth_e{e}": pack_bits(g, bits), "blt_start_e{e}": start.astype(np.float32)}
    entry = dict(faces=list(faces), D=float(D), unit=float(unit), bits=int(bits), largest_growth=largest,
                 rho_max=float(rho_max), kappa_bind_max=kappa_bind_max)
    return tensors, entry


def assemble(encoded, *, n_intervals, interval_s=None, instants_s=None, prefix=""):
    """``(arrays, channel)``: the tensors of the entries ``encoded`` (a list of :func:`encode_entry` results) under their
    names and the channel's metadata block ``boundary_local_time`` (mode, instants, ``n_intervals``, entries)."""
    arrays, entries = {}, []
    for e, (tensors, entry) in enumerate(encoded):
        for name, v in tensors.items():
            arrays[prefix + name.format(e=e)] = v
        entries.append(entry)
    chan = dict(mode="contact_sum", n_intervals=int(n_intervals), entries=entries)
    if interval_s is not None:
        chan["interval_s"] = float(interval_s)
    if instants_s is not None:
        chan["instants_s"] = [float(t) for t in instants_s]
    return arrays, chan


def sine_bands(B_fine, t_fine, K, T):
    """The older form of the same contact: ``(start, endpoint, bands)`` of the cumulative ``B`` (``(N, n)`` on the fine
    grid ``t_fine``) as a LOG-WEIGHT at ``rho / D = 1`` (minus the contact, as that form holds it): the chord
    ``a + (e - a) t / T`` plus ``K`` sine bands ``beta_k = int r s_k dt`` of the pinned residual, ``s_k = sqrt(2 / T)
    sin(pi k t / T)``."""
    L = -np.asarray(B_fine, np.float64)
    t = np.asarray(t_fine, np.float64)
    a, e = L[:, 0], L[:, -1]
    r = L - a[:, None] - (e - a)[:, None] * (t / T)[None, :]
    k = np.arange(1, K + 1)
    S = math.sqrt(2.0 / T) * np.sin(np.pi * np.outer(k, t) / T)
    w = np.gradient(t)
    beta = (r * w[None, :]) @ S.T
    return a, e, beta
