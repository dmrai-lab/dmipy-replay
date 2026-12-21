"""A surface rung: the pack of a walk on ONE cylinder surface (a lamella of a sheath's water), and its read.

A rung is two files: ``pack.npz`` (no pickles) and ``meta.json``. The arrays are

* ``pos_x``, ``pos_y``, ``pos_z`` ``(n_w, K + 2)`` float32: the position coefficients ``[x(0), x(T) - x(0), beta_1..beta_K]``
  of one storage window ``T`` (the bridge bands of every pack);
* ``susc_path_dct`` ``(n_w, 2 N_b, K_c)`` int16 and ``susc_path_scale`` ``(2 N_b, K_c)`` float32: the cosine modes over
  ``T`` of the path basis ``cos n phi(t), sin n phi(t)``, ``n = 1..N_b``, about the circle's centre (channel ``2 (n - 1)``
  the cosine, ``2 n - 1`` the sine), stored with a SUBTRACTIVE dither: the value is ``(q - u) step`` with ``step`` the
  scale of its channel and mode and ``u`` in ``[-1/2, 1/2)`` from the stated stream
  (``subtractive_uniform_splitmix64``: index ``(walker n_ch + channel) K_c + mode``, ``u = (m(m(seed) ^ index) >> 11)
  2^-53 - 1/2`` with ``m`` SplitMix64's finaliser);
* ``surface_instance`` ``(n_w,)`` int32: the instance each walker walks on (all 0: one circle).

``meta.json`` states the walk (``walk_params``: ``T``, ``K``, the diffusivity), the basis channel
(``compression.channels.susc_field_basis``), the circle (``provenance.walk.surface_pool``: ``radius``, ``center``), the
certificate (``fidelity``: ``err_max`` and ``surface_basis.rate_max``, the amplitude ``sqrt(a_n^2 + b_n^2)`` each order is
certified to, rad/s) and the envelope (``acquisition``: ``band_hz``, ``G_max``).

**The read** of a field ``w(phi) = A + sum_n (a_n cos n phi + b_n sin n phi)`` (rad/s) on the circle under a gradient
``G`` and a field gate: per walker ``gamma sum C W + A int gate dt + sum_k g_k sum_n (a_n cc_nk + b_n cs_nk)``, with ``W``
the band projection of ``G`` and ``g`` the cosine projection of the gate on the window; the signal is the mean of
``exp(i phase)`` and its standard error the COMPLEX one, ``sqrt((var Re + var Im) / n)`` (an early read's error is in
its imaginary part, which a real-part SE does not see). The basis' subtractive dither attenuates that mean by
``prod sinc(w_n g_k step / 2)`` over the modes it reads (:func:`basis_attenuation`); the read divides it out and refuses
by name below the floor (``dither_attenuation_too_strong``). A channel the header's ``linked`` declares a fixed multiple
of another (``{column, source, factor}``) shares its source's draw: one term per mode.

**The similarity view.** A rung walked at radius ``r_top`` and diffusivity ``D0`` reads a circle of radius ``s r_top``
at diffusivity ``D``: every position times ``s``, the clock divided by ``a = D / (D0 s^2)`` (the window ``T / a``, every
band and mode over it divided by ``sqrt a``, as :meth:`~dmipy_replay.replay.replay.ReplayPack.at_diffusivity` does). The
certificate holds over the rung's envelope moved with the view: the gradient per axis within ``G_max a / s``, the
band within ``band_hz a`` (the waveform's band need at the rung's certified truncation, :func:`~dmipy_replay.replay.
planning.waveform_band_need`), each order's amplitude within ``a rate_max`` and the acquisition within ``T / a``.

Every rule a read relies on is refused by name when it does not hold (:data:`REFUSALS`); nothing is read past one.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dmipy_analytic.constants import GAMMA

from .container import loads_header

#: the dither stream this reader decodes
DITHER_KIND = "subtractive_uniform_splitmix64"

#: the refusals of a surface read, by name
REFUSALS = {
    "surface_member_digest": "a rung file's sha256 is not the one its ladder states",
    "surface_rung_invalid": "a rung's arrays or header are not the surface pack this reader reads",
    "surface_dither_unknown": "the basis is stored under a dither this reader does not decode",
    "surface_basis_order": "the field has an order the rung's basis does not hold; its rest is the reader's to bound",
    "surface_basis_rate": "an order's amplitude is above the one the rung is certified for, on the view's clock",
    "surface_basis_coefficients": "the field's coefficients are not one (N,) pair a and b with N <= the basis order",
    "surface_scale": "a scale or diffusivity that is not a positive number",
    "surface_gradient_envelope": "a gradient beyond the rung's G_max moved with the view (G_max a / s per axis)",
    "surface_band": "a waveform whose band need is beyond the rung's band moved with the view",
    "surface_window": "an acquisition longer than the rung's window on the view's clock (T / a)",
    "surface_gradient_unbalanced": "an effective gradient with a net moment: a lamella's absolute position is not stored",
    "surface_waveform_invalid": "a gradient and a gate that are not one (n, 3) and one (n,) sample-and-hold course",
}


class SurfaceRefusal(ValueError):
    """A surface read refused by name; ``name`` is a key of :data:`REFUSALS`."""

    def __init__(self, name, detail):
        if name not in REFUSALS:
            raise KeyError(name)
        self.name, self.detail = name, detail
        super().__init__(f"{name}: {detail} ({REFUSALS[name]})")

    def __reduce__(self):
        return type(self), (self.name, self.detail)


def file_sha256(path):
    """The sha256 (hex) of a file, read in blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def verify_member(path, sha256, refusal, refusal_cls):
    """Refuse (``refusal`` of ``refusal_cls``) the file ``path`` unless its sha256 is ``sha256``."""
    got = file_sha256(path)
    if got != str(sha256).lower():
        raise refusal_cls(refusal, f"{path}: sha256 {got}, the ladder states {sha256}")


def _splitmix64(x):
    from .weighted_field import _splitmix64 as m
    return m(x)


def surface_dither(seed, walkers, n_ch, K):
    """The subtractive dither ``(len(walkers), n_ch, K)`` in ``[-1/2, 1/2)`` of the walkers ``walkers`` (their index in
    the walk): element ``(w, c, k)`` from the index ``(w n_ch + c) K + k`` (:data:`DITHER_KIND`)."""
    w = np.asarray(walkers, np.uint64)[:, None, None]
    idx = (w * np.uint64(n_ch) + np.arange(n_ch, dtype=np.uint64)[None, :, None]) * np.uint64(K) \
        + np.arange(K, dtype=np.uint64)[None, None, :]
    with np.errstate(over="ignore"):
        h = _splitmix64(_splitmix64(np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF)) ^ idx)
    return (h >> np.uint64(11)).astype(np.float64) * 2.0 ** -53 - 0.5


def _number(x, what, *, positive=True):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)) \
            or (positive and float(x) <= 0) or float(x) < 0:
        raise SurfaceRefusal("surface_rung_invalid", f"{what} = {x!r}: a finite {'positive' if positive else 'non-negative'} number")
    return float(x)


@dataclass
class SurfaceRung:
    """One rung of a surface ladder, loaded and checked: its arrays, its header and what the read takes from them."""
    arrays: dict
    meta: dict
    source: str

    def __post_init__(self):
        a, m = self.arrays, self.meta
        try:
            wp = m["walk_params"]
            self.T = _number(wp["T"], "walk_params.T")
            self.K = int(wp["K"])
            self.D0 = _number(wp["diffusivity"], "walk_params.diffusivity")
            pm = m["compression"]["channels"]["susc_field_basis"]
            self.order = int(pm["order"])
            self.basis = pm
            sp = m["provenance"]["walk"]["surface_pool"]
            self.radius = _number(sp["radius"], "provenance.walk.surface_pool.radius")
            self.n_instances = int(sp["n_instances"])
            fid = m["fidelity"]
            self.err_max = _number(fid["err_max"], "fidelity.err_max", positive=False)
            self.err_truncation = _number(fid["err_truncation"], "fidelity.err_truncation", positive=False)
            self.rate_max = np.asarray(fid["surface_basis"]["rate_max"], np.float64)
            acq = m["acquisition"]
            self.G_max = _number(acq["G_max"], "acquisition.G_max")
            self.band_hz = _number(acq["band_hz"], "acquisition.band_hz")
        except (KeyError, TypeError) as exc:
            raise SurfaceRefusal("surface_rung_invalid", f"{self.source}: the header lacks {exc}") from None
        if self.n_instances != 1:
            raise SurfaceRefusal("surface_rung_invalid", f"{self.source}: {self.n_instances} instances; a rung is one circle")
        if self.rate_max.shape != (self.order,) or not (np.isfinite(self.rate_max).all() and (self.rate_max >= 0).all()):
            raise SurfaceRefusal("surface_rung_invalid", f"{self.source}: rate_max is not one bound per order 1..{self.order}")
        need = {"pos_x", "pos_y", "pos_z", "susc_path_dct", "susc_path_scale", "surface_instance"}
        if need - set(a):
            raise SurfaceRefusal("surface_rung_invalid", f"{self.source}: arrays {sorted(need - set(a))} absent")
        n_w = a["pos_x"].shape[0]
        n_ch = 2 * self.order
        if any(a[k].shape != (n_w, self.K + 2) for k in ("pos_x", "pos_y", "pos_z")) \
                or a["susc_path_dct"].ndim != 3 or a["susc_path_dct"].shape[:2] != (n_w, n_ch) \
                or a["susc_path_scale"].shape != a["susc_path_dct"].shape[1:] or a["surface_instance"].shape != (n_w,) \
                or np.any(a["surface_instance"] != 0):
            raise SurfaceRefusal("surface_rung_invalid", f"{self.source}: array shapes do not agree with K = {self.K}, "
                                                         f"order = {self.order}")
        d = pm.get("dither")
        if not isinstance(d, dict) or d.get("kind") != DITHER_KIND \
                or d.get("index") != "((walker * n_ch + channel) * K + mode)" \
                or pm.get("K") != a["susc_path_dct"].shape[2] or pm.get("n_ch") != n_ch:
            raise SurfaceRefusal("surface_dither_unknown", f"{self.source}: dither {d!r} over K {pm.get('K')!r}, n_ch "
                                                           f"{pm.get('n_ch')!r}; this reader decodes {DITHER_KIND!r}")
        self.n_w = n_w
        self.dither_seed = int(d["seed"])
        self.first_walker = int(d["first_walker"])
        from .dither import DitherRefusal, links
        try:
            self.links = links(pm.get("linked"), n_ch)
        except DitherRefusal as exc:
            raise SurfaceRefusal("surface_dither_unknown", f"{self.source}: {exc}") from None

    @classmethod
    def load(cls, pack_path, meta_path, *, sha256, meta_sha256):
        """The rung at ``pack_path`` (``pack.npz``) and ``meta_path`` (``meta.json``), each verified against the sha256
        its ladder states before it is read (``surface_member_digest``)."""
        verify_member(pack_path, sha256, "surface_member_digest", SurfaceRefusal)
        verify_member(meta_path, meta_sha256, "surface_member_digest", SurfaceRefusal)
        with np.load(pack_path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        meta = loads_header(Path(meta_path).read_text())
        return cls(arrays, meta, str(pack_path))

    def positions(self):
        """``(n_w, K + 2, 3)`` float64: the stored position coefficients."""
        return np.stack([np.asarray(self.arrays[k], np.float64) for k in ("pos_x", "pos_y", "pos_z")], axis=2)

    def basis_projection(self, gates):
        """``(n_w, 2 N_b, L)``: the basis' cosine modes, dequantised with the dither subtracted (float64, in walker
        blocks, never held whole), projected on ``gates`` ``(L, K_c)`` -- each a gate's cosine projection on the window."""
        q = self.arrays["susc_path_dct"]
        step = np.asarray(self.arrays["susc_path_scale"], np.float64)
        gates = np.asarray(gates, np.float64)
        out = np.empty((q.shape[0], q.shape[1], gates.shape[0]))
        for w0 in range(0, q.shape[0], 1024):
            w1 = min(q.shape[0], w0 + 1024)
            u = surface_dither(self.dither_seed, np.arange(self.first_walker + w0, self.first_walker + w1),
                               q.shape[1], q.shape[2])
            out[w0:w1] = ((q[w0:w1].astype(np.float64) - u) * step[None]) @ gates.T
        return out


def _check_waveform(G, gate, dt_wf):
    G = np.asarray(G, np.float64)
    gate = np.asarray(gate, np.float64)
    if G.ndim != 2 or G.shape[1] != 3 or gate.shape != (G.shape[0],) or not np.all(np.isfinite(G)) \
            or not np.all(np.isfinite(gate)) or not (isinstance(dt_wf, (int, float)) and float(dt_wf) > 0):
        raise SurfaceRefusal("surface_waveform_invalid", f"G {G.shape}, gate {gate.shape}, dt_wf {dt_wf!r}")
    m0 = G.sum(axis=0) * float(dt_wf)
    scale = np.abs(G).sum(axis=0) * float(dt_wf)
    if np.any(np.abs(m0) > 1e-9 * np.maximum(scale, 1e-300)):
        raise SurfaceRefusal("surface_gradient_unbalanced", f"net moment {m0.tolist()} T s/m")
    return G, gate


def view_clock(rung, s, D):
    """``a = D / (D0 s^2)``: the view's clock factor, the scale ``s`` and diffusivity ``D`` checked."""
    for x, what in ((s, "s"), (D, "D")):
        if isinstance(x, bool) or not isinstance(x, (int, float, np.floating)) or not math.isfinite(float(x)) or float(x) <= 0:
            raise SurfaceRefusal("surface_scale", f"{what} = {x!r}")
    return float(D) / (rung.D0 * float(s) * float(s))


def check_envelope(rung, G, gate, dt_wf, *, s, D):
    """Refuse a waveform outside the rung's envelope moved with the view at ``(s, D)``; return ``a``."""
    from .planning import waveform_band_need
    G, gate = _check_waveform(G, gate, dt_wf)
    a = view_clock(rung, s, D)
    T_view = rung.T / a
    nz = np.flatnonzero(np.any(G != 0, axis=1) | (gate != 0))
    t_end = (nz[-1] + 1) * float(dt_wf) if nz.size else 0.0
    if t_end > T_view * (1 + 1e-9):
        raise SurfaceRefusal("surface_window", f"the acquisition runs {t_end:.6g} s; the view's window is {T_view:.6g} s "
                                               f"(T {rung.T:.6g} s / a {a:.6g})")
    g_lim = rung.G_max * a / float(s)
    if np.abs(G).max(initial=0.0) > g_lim * (1 + 1e-9):
        raise SurfaceRefusal("surface_gradient_envelope", f"|G| up to {np.abs(G).max():.6g} T/m per axis; the view "
                                                          f"admits {g_lim:.6g} (G_max {rung.G_max:.6g} x a {a:.6g} / s {float(s):.6g})")
    if np.any(G != 0):
        need, _ = waveform_band_need(G[None], float(dt_wf), T_view, rung.K, float(D), rung.err_truncation)
        admitted = min(rung.K, math.ceil(2.0 * rung.band_hz * a * T_view))
        if need > admitted:
            raise SurfaceRefusal("surface_band", f"the waveform needs {need} bands over {T_view:.6g} s; the view admits "
                                                 f"{admitted} (band_hz {rung.band_hz:.6g} x a {a:.6g})")
    return a


def _coefficients(rung, A, a, b, av):
    a_n, b_n = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a_n.ndim != 1 or a_n.shape != b_n.shape or not (np.all(np.isfinite(a_n)) and np.all(np.isfinite(b_n))) \
            or isinstance(A, bool) or not isinstance(A, (int, float, np.floating)) or not math.isfinite(float(A)):
        raise SurfaceRefusal("surface_basis_coefficients", f"A {A!r}, a {a_n.shape}, b {b_n.shape}")
    if a_n.size > rung.order:
        if np.any(a_n[rung.order:] != 0) or np.any(b_n[rung.order:] != 0):
            raise SurfaceRefusal("surface_basis_order", f"the field has orders up to {a_n.size}; the basis holds "
                                                        f"1..{rung.order}")
        a_n, b_n = a_n[:rung.order], b_n[:rung.order]
    amp = np.hypot(a_n, b_n)
    lim = av * rung.rate_max[:a_n.size]
    over = np.flatnonzero(amp > lim * (1 + 1e-12))
    if over.size:
        n = int(over[0]) + 1
        raise SurfaceRefusal("surface_basis_rate", f"order {n} has amplitude {amp[n - 1]:.6g} rad/s; the view admits "
                                                   f"{lim[n - 1]:.6g} (rate_max {rung.rate_max[n - 1]:.6g} x a {av:.6g})")
    w = np.zeros(2 * rung.order)
    w[0:2 * a_n.size:2], w[1:2 * a_n.size:2] = a_n, b_n
    return float(A), w


def surface_phases(rung, reads, gate, dt_wf, *, attenuation=False):
    """``(n_w, L)``: the phase of every walker of ``rung`` for each of the ``L`` reads ``(G, s, D, A, a, b)`` under the
    one field gate ``gate`` ``(n_wf,)`` on ``dt_wf``: the circle of radius ``s r_top`` at diffusivity ``D`` under the
    effective gradient ``G`` ``(n_wf, 3)`` (T/m, in the rung's frame, sample-and-hold from the window's start) in the field
    ``w(phi) = A + sum_n (a_n cos n phi + b_n sin n phi)`` (rad/s on the view's clock; ``a``, ``b`` ``(N,)``,
    ``N <= N_b``). Every read is checked against the envelope moved with its view before any is computed. With
    ``attenuation=True`` also ``(L,)``: each read's attenuation by the basis' subtractive dither
    (:func:`~dmipy_replay.replay.dither.sinc_product` over the dithered modes with read weights ``w_n g_k``, the
    rung's linked channels one term each), which the read's mean of ``exp(i phase)`` is divided by."""
    from . import compression as _r
    gate = np.asarray(gate, np.float64)
    prepared = []
    for G, s, D, A, a, b in reads:
        av = check_envelope(rung, G, gate, dt_wf, s=s, D=D)
        prepared.append((np.asarray(G, np.float64), float(s), av) + _coefficients(rung, A, a, b, av))
    C = rung.positions()
    Kc = rung.arrays["susc_path_dct"].shape[2]
    I_gate = float(gate.sum()) * float(dt_wf)
    out = np.empty((rung.n_w, len(prepared)))
    gates = np.zeros((len(prepared), Kc))
    for l, (G, s, av, A, w) in enumerate(prepared):
        T_view, root = rung.T / av, math.sqrt(av)
        W = _r.band_projection(G[None], float(dt_wf), T_view, rung.K)[0] * s
        W[2:, :] /= root
        out[:, l] = GAMMA * np.einsum("wkc,kc->w", C, W) + A * I_gate
        if np.any(w):
            gates[l] = _r.cosine_projection(gate[None, :, None], float(dt_wf), T_view, Kc)[0, :, 0] / root
    live = np.flatnonzero(np.any(gates != 0, axis=1))
    if live.size:
        proj = rung.basis_projection(gates[live])                                   # (n_w, 2 N_b, n_live)
        for j, l in enumerate(live):
            out[:, l] += proj[:, :, j] @ prepared[l][4]
    if not attenuation:
        return out
    return out, basis_attenuation(rung, gates, [p[4] for p in prepared])


def basis_attenuation(rung, gates, weights):
    """``(L,)``: the subtractive dither's attenuation of each read of the basis: the read weight of mode ``k`` of
    channel ``c`` is ``w_c g_k`` (``gates`` ``(L, K_c)`` the cosine projections, ``weights`` ``L`` vectors ``(2 N_b,)``),
    its step the stored scale; the rung's linked channels are one term per mode, read by the host read's quadratic form
    with its exact fallback (:func:`~dmipy_replay.replay.dither.sinc_product`)."""
    from . import dither as _dither
    step = np.asarray(rung.arrays["susc_path_scale"], np.float64)                  # (2 N_b, K_c)
    n_ch, Kc = step.shape
    lk = tuple((j * Kc + k, i * Kc + k, c) for j, i, c in rung.links for k in range(Kc))
    out = np.ones(len(weights))
    for l, w in enumerate(weights):
        if np.any(w) and np.any(gates[l]):
            out[l] = _dither.sinc_product(step.reshape(-1), np.outer(w, gates[l]).reshape(-1), lk)
    return out


def surface_walker_phases(rung, G, gate, dt_wf, *, s, D, A, a, b):
    """``(n_w,)``: :func:`surface_phases` of one read."""
    return surface_phases(rung, [(G, s, D, A, a, b)], gate, dt_wf)[:, 0]


@dataclass(frozen=True)
class SurfaceSignal:
    """A rung's read: the mean of ``exp(i phase)``, its real-part, imaginary-part and complex standard errors, the
    walker count and the rung's certified ``err_max``."""
    value: complex
    se_re: float
    se_im: float
    se: float
    n: int
    err_max: float


def surface_signal(rung, G, gate, dt_wf, *, s, D, A, a, b):
    """The signal of :func:`surface_walker_phases` with its COMPLEX standard error ``sqrt((var Re + var Im) / n)``, the
    basis' dither attenuation divided out (:func:`~dmipy_replay.replay.dither.correct`; refused by name below its
    floor, ``dither_attenuation_too_strong``)."""
    from .dither import correct
    ph, att = surface_phases(rung, [(G, s, D, A, a, b)], gate, dt_wf, attenuation=True)
    z = correct(np.exp(1j * ph[:, 0]), att[0], what=f"{rung.source}")
    n = z.size
    vr, vi = float(np.var(z.real)), float(np.var(z.imag))
    return SurfaceSignal(complex(z.mean()), math.sqrt(vr / n), math.sqrt(vi / n), math.sqrt((vr + vi) / n), n, rung.err_max)


__all__ = ["DITHER_KIND", "REFUSALS", "SurfaceRefusal", "SurfaceRung", "SurfaceSignal", "basis_attenuation",
           "check_envelope", "file_sha256",
           "surface_dither", "surface_phases", "surface_signal", "surface_walker_phases", "verify_member", "view_clock"]
