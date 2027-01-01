"""The codecs a replay pack stores its channels in, and the readers of each.

Every channel of a running integral is stored as bands on ONE basis, the continuous one of the storage window
(RPK.md 9.5), accumulated by the walk while it runs (dmipy-sim's ``engine.accumulate``); nothing is encoded from
samples on a grid:

  * positions (C0) -- ``bridge_dst``, the one representation: per axis the path's two exact endpoints and the lowest
    ``K`` sine bands of the residual pinned at both, ``beta_k = int u(t) s_k(t) dt`` with ``s_k = sqrt(2 / T) sin(pi
    k t / T)``; a deliverable gradient is band-limited, so the replay is exact for every acquisition inside the band.
    Any other codec name is refused generically (:func:`require_position_method`). The readers:
    :func:`band_projection` (the waveform side, exact per sample), :func:`bridge_at` / :func:`positions_at` (the
    stored function at instants a reader names), the free band variances (:func:`band_variances`), the block table the walk
    accumulates against (:func:`block_table`, :func:`cosine_band_scale`) and its quadrature (:func:`quadrature_rel`).
  * boundary local time (C2, rho2/D = 1) -- the cumulative local time ``B(t)`` in the same bridge form as the
    positions (:func:`encode_boundary_bands`): its two endpoints exact, its residual as sine bands; the gated
    contact read on the bridge itself (:func:`surface_logweight_bridge`), ``B(t)`` at instants by
    :func:`local_time_at`.
  * the field (C3) -- the cosine modes ``c_k = int e_k b dt`` of the field read along the path
    (:func:`cosine_mode_scale`, :func:`cosine_projection` the gate's side; the tensors in dmipy-sim's ``replay.bank``).
  * compartment occupancy (C1) -- named columns, piecewise constant per walker, stored EXACTLY IN TIME: one static
    label per walker, or the events ``(t, label)`` of every change (:func:`encode_events_occupancy`, RPK.md 9.5.7);
    relaxation is the sum over the runs between events of the rate times the gate's on-time, no grid
    (:func:`relaxation_logweight_runs`). The MT bound pool is one of these columns, not a channel of its own: the
    client reads both ``comp`` and ``bound`` as one joint occupancy (RPK.md 5.3, ``f_bound = b``, ``f_g = (1 - b)
    [comp = g]``) in the scalar relaxation routes (``replay``, ``walker_signals``, the study route) and in the vector-Bloch
    route, where it is read as the average over each piece of the walk (:func:`occupancy_pieces`); the bound pool's
    ``T2_b``, ``T1_b`` (and, in the Bloch route, ``delta_omega_b``) are explicit replay knobs.

The integer band containers (:func:`quantise_bands`, :func:`derive_container`) are a choice of bytes, not of meaning.
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

import re



import numpy as np


from dmipy_analytic.constants import GAMMA

POSITION_METHOD = "bridge_dst"          # the only C0 representation: start, displacement and sine bands (RPK.md 9.5.3)

ALL_METHODS = (POSITION_METHOD,)


def require_position_method(method):
    """Raise unless ``method`` is the one C0 representation this build reads.

    There is deliberately no fallback: any other codec stores different quantities under the same
    tensor names -- ``bridge_dst`` puts the two endpoints where a band codec puts its two lowest
    bands -- so decoding one as the other yields plausible numbers rather than an error. Refusing
    is the only safe response, by name, for whatever codec a pack declares; the pack must be
    re-encoded from its master with ``build_replay_pack()``.
    """
    if method == POSITION_METHOD:
        return method
    if method is None:
        raise ValueError(
            f"pack declares no position codec. It must declare "
            f"compression.method = {POSITION_METHOD!r}; refusing to assume it, since a pack "
            f"written by an older build stores different quantities under the same names.")
    raise ValueError(
        f"position codec {method!r} is not read by this build. Positions are stored as "
        f"{POSITION_METHOD!r}: two exact endpoints per axis followed by sine bands of the pinned "
        f"residual. Re-encode the pack from its master with build_replay_pack().")

_F16, _F32 = 2, 4


def cosine_band_scale(K, T):
    """Per band ``k = 1..K`` the factor taking the cosine projection of a path's increments, ``c_k = int cos(pi k t /
    T) dx(t)``, to the bridge's band on the continuous basis, ``beta_k = sqrt(2 T) / (pi k) c_k``, ``(K,)`` float64.

    The bridge of a path is ``u(t) = x(t) - x(0) - (t / T) (x(T) - x(0))``, pinned at both ends, so by parts
    ``int u s_k dt = -int S_k du`` with ``S_k = -sqrt(2 / T) (T / pi k) cos(pi k t / T)`` an antiderivative of ``s_k``,
    and ``du = dx - (x(T) - x(0)) dt / T`` adds nothing because the cosine integrates to zero over the window (the
    block table's midpoint sum of it is zero too, ``sum_b cos(pi k (2b + 1) / 2N) = 0``)."""
    k = np.arange(1, int(K) + 1, dtype=np.float64)
    return np.sqrt(2.0 * float(T)) / (np.pi * k)


def cosine_mode_scale(K, T):
    """Per mode ``k = 0..K`` the factor taking the accumulated projection ``sum cos(pi k t / T) b dt`` to the mode on the
    orthonormal cosine basis of the window, ``c_k = int e_k b dt`` with ``e_0 = T^-1/2`` and ``e_k = sqrt(2 / T)
    cos(pi k t / T)`` (RPK.md 9.5.3): ``(K + 1,)`` float64, ``[1 / sqrt(T), sqrt(2 / T), ...]``."""
    out = np.full(int(K) + 1, np.sqrt(2.0 / float(T)))
    out[0] = 1.0 / np.sqrt(float(T))
    return out


def cosine_projection(G, dt_wf, T, K, *, t0=None):
    """THE projection of a sample-and-hold course on a window's orthonormal cosine modes, ``(n_meas, K, n_c)``: ``g_k =
    int G(t) e_k(t - t0) dt`` over the window ``[t0, t0 + T]``, ``k = 0..K-1``, piece by piece in closed form (``int_a^b
    e_k dt = sqrt(2 / T) (sin(omega b) - sin(omega a)) / omega``, ``(b - a) / sqrt(T)`` at ``k = 0``). The field phase
    of a walk stored as the modes ``c_k`` of ``b(t)`` is then ``gamma sum_k g_k c_k`` (Parseval, RPK.md 9.5.4), the
    cosine twin of :func:`band_projection`."""
    T = float(T)
    Gl, a, b, _ = _window_pieces(G, dt_wf, T, t0)
    n_meas, _, n_c = Gl.shape
    out = np.zeros((n_meas, int(K), n_c))
    if int(K) == 0 or a.size == 0:
        return out
    out[:, 0, :] = np.einsum("mnc,n->mc", Gl, b - a) / np.sqrt(T)
    if int(K) > 1:
        k = np.arange(1, int(K))
        om = np.pi * k / T
        W = np.sqrt(2.0 / T) * (np.sin(np.outer(b, om)) - np.sin(np.outer(a, om))) / om[None, :]        # (n_pieces, K-1)
        out[:, 1:, :] = np.einsum("mnc,nk->mkc", Gl, W)
    return out


def band_variances(K, T, D):
    """The free bridge's band variances on the continuous basis, ``(K,)``: the eigenvalues of the bridge covariance
    ``2 D (min(s, t) - s t / T)`` per axis, ``2 D T^2 / (pi k)^2`` -- the limit as ``dt -> 0`` of the discrete
    sine transform's ``D dt / (2 sin^2(pi k / 2N))`` on ``N`` intervals of ``dt``, read in the continuous
    normalisation."""
    k = np.arange(1, int(K) + 1, dtype=np.float64)
    return 2.0 * float(D) * float(T) ** 2 / (np.pi * k) ** 2

_PROJECTION_CHUNK = 1 << 25


def _window_pieces(G, dt_wf, T, t0):
    """The sample-and-hold pieces of ``G`` ``(n_meas, n_wf, n_c)`` within the window ``[t0, t0 + T]``: ``(G_live,
    a, b, live)`` with the pieces' ends on the window's clock, clipped to it, the pieces outside dropped (``live`` the
    samples kept). Without ``t0`` a non-zero sample starting beyond ``T`` is refused (the stored path ends there)."""
    G = np.asarray(G, np.float64)
    e = np.arange(G.shape[1] + 1) * float(dt_wf)
    start = 0.0 if t0 is None else float(t0)
    if t0 is None:
        beyond = e[:-1] > float(T) * (1.0 + 1e-9)
        if beyond.any() and np.any(G[:, beyond, :] != 0.0):
            raise ValueError(f"the waveform has a non-zero gradient beyond the pack's T_max = {float(T):.6g} s "
                             f"(its own extent is {e[-1]:.6g} s); the stored path ends there")
    a = np.clip(e[:-1] - start, 0.0, float(T)); b = np.clip(e[1:] - start, 0.0, float(T))
    live = b > a
    return G[:, live, :], a[live], b[live], live


def _piece_weights(a, b, T, k):
    """``(n_pieces, len(k))``: the integral of ``s_k(t)`` over each piece ``[a, b]`` of the window, ``sqrt(2 / T) (cos(omega
    a) - cos(omega b)) / omega``, written ``2 sin(omega (a + b) / 2) sin(omega (b - a) / 2) / omega`` (no cancellation)."""
    om = np.pi * np.asarray(k, np.float64) / float(T)
    mid, half = 0.5 * (a + b), 0.5 * (b - a)
    return np.sqrt(2.0 / float(T)) * 2.0 * np.sin(np.outer(mid, om)) * np.sin(np.outer(half, om)) / om[None, :]


def band_projection(G, dt_wf, T, K, *, t0=None):
    """THE projection of a waveform on a pack's bands, ``(n_meas, K + 2, n_c)``: ``M0 = int G``, ``M1 =
    int G (t - t0) / T`` and ``W_k = int G(t) s_k(t - t0) dt`` over the window ``[t0, t0 + T]``, exactly for the
    sample-and-hold waveform ``G`` ``(n_meas, n_wf, n_c)`` on its own grid ``dt_wf`` (each sample held over its
    interval, as :func:`~dmipy_replay.replay._replay_kernel.effective_gradient` reads it), piece by piece
    (:func:`_piece_weights`). The gradient phase of a walk stored as ``C = [x(0), x(T) - x(0), beta_1..beta_K]`` is
    ``gamma sum C W``; :func:`band_projection_matrix` is the same map as a matrix on the samples."""
    T = float(T)
    Gl, a, b, _ = _window_pieces(G, dt_wf, T, t0)
    n_meas, _, n_c = Gl.shape
    out = np.zeros((n_meas, int(K) + 2, n_c))
    out[:, 0, :] = np.einsum("mnc,n->mc", Gl, b - a)
    out[:, 1, :] = np.einsum("mnc,n->mc", Gl, (b * b - a * a) / (2.0 * T))
    if int(K) == 0 or a.size == 0:
        return out
    step = max(1, int(_PROJECTION_CHUNK // max(8 * a.size, 1)))
    # A walker-contiguous copy is several times sooner: the same bits on x86-64, equal to rounding on a processor
    # that multiplies and adds in one rounding (ARM).
    Glc = np.ascontiguousarray(Gl.transpose(2, 0, 1))
    for k0 in range(1, int(K) + 1, step):
        k = np.arange(k0, min(k0 + step, int(K) + 1))
        W = _piece_weights(a, b, T, k)
        # a chunk of ONE band keeps the old layout: there the two layouts differ in the last bits
        out[:, 1 + k0:1 + k0 + k.size, :] = (np.einsum("cmn,nk->mkc", Glc, W) if k.size > 1
                                              else np.einsum("mnc,nk->mkc", Gl, W))
    return out


def segment_projection(segments, T, K, *, t0=None, shapes=None):
    """THE projection of time segments on a pack's bands, ``(n_seg, K + 2)``: per segment ``[a, b]`` (s, on the walk's
    clock) its indicator's ``M0``, ``M1`` and ``W_k`` over the window ``[t0, t0 + T]`` (the segment clipped to it), in
    the closed form :func:`band_projection` sums piece by piece (:func:`_piece_weights`) -- what that projection gives a
    waveform equal to 1 on the segment and 0 elsewhere, wherever the segment's edges fall. A walk stored as ``C =
    [x(0), x(T) - x(0), beta_1..beta_K]`` has ``int_a^b x dt = sum C W`` per axis.

    ``shapes`` (one entry per segment: ``None`` for the indicator, else a 1-D array of ``n`` values) weights the
    segment by a temporal shape ``psi`` held on ``n`` equal cells of ``[a, b]`` (the sample-and-hold waveform
    :func:`band_projection` reads): the row is ``sum_j psi_j`` times the cell ``j``'s indicator row, so the projection
    of ``psi 1_[a,b]`` is exact for any ``psi`` that is piecewise constant on the cells, with no quadrature error."""
    T = float(T)
    start = 0.0 if t0 is None else float(t0)
    S = np.asarray(segments, np.float64).reshape(-1, 2)
    a = np.clip(S[:, 0] - start, 0.0, T); b = np.clip(S[:, 1] - start, 0.0, T)
    b = np.maximum(a, b)
    out = np.zeros((S.shape[0], int(K) + 2))
    out[:, 0] = b - a
    out[:, 1] = (b * b - a * a) / (2.0 * T)
    if int(K):
        out[:, 2:] = _piece_weights(a, b, T, np.arange(1, int(K) + 1))
    if shapes is not None:
        if len(shapes) != S.shape[0]:
            raise ValueError(f"shapes is one entry per segment ({S.shape[0]}); got {len(shapes)}")
        for s, v in enumerate(shapes):
            if v is None:
                continue
            v = np.asarray(v, np.float64).ravel()
            edges = S[s, 0] + (S[s, 1] - S[s, 0]) * np.arange(v.size + 1) / v.size
            edges[-1] = S[s, 1]
            out[s] = v @ segment_projection(np.stack([edges[:-1], edges[1:]], axis=1), T, K, t0=t0)
    return out


def band_projection_matrix(n_wf, dt_wf, T, K, *, t0=None):
    """``(K + 2, n_wf)``: :func:`band_projection` as a matrix on a waveform's ``n_wf`` samples (one axis) -- column ``n``
    the projection of the unit sample ``n`` held over its interval, zero for a sample outside the window."""
    T = float(T)
    e = np.arange(int(n_wf) + 1) * float(dt_wf)
    start = 0.0 if t0 is None else float(t0)
    a = np.clip(e[:-1] - start, 0.0, T); b = np.clip(e[1:] - start, 0.0, T)
    out = np.zeros((int(K) + 2, int(n_wf)))
    out[0] = b - a
    out[1] = (b * b - a * a) / (2.0 * T)
    if int(K):
        out[2:] = _piece_weights(a, b, T, np.arange(1, int(K) + 1)).T
    return out


def bridge_phase_variance(G, dt_wf, T, D, *, t0=None):
    """``(n_meas,)``: the variance of ``int G . u dt`` over the window ``[t0, t0 + T]`` for the free bridge ``u`` of a
    walk at diffusivity ``D`` (``gamma^2`` not applied), every band at once -- what the continuous bands carry
    together, so that the phase the bands beyond ``K`` would carry is this less the retained bands' sum. With
    ``q(r) = int_r^T G`` and the bridge covariance ``2 D (min(s, t) - s t / T)`` per axis it is ``2 D (int q^2 - (int
    q)^2 / T)``, ``q`` piecewise linear for a sample-and-hold ``G``, so both integrals are exact."""
    from ._replay_kernel import _cumulative_at
    T = float(T)
    start = 0.0 if t0 is None else float(t0)
    G = np.asarray(G, np.float64)
    e = np.arange(G.shape[1] + 1) * float(dt_wf) - start
    p = np.unique(np.concatenate([[0.0, T], e[(e > 0.0) & (e < T)]]))
    Q0, _ = _cumulative_at(G, dt_wf, start + p)                                  # (n_meas, n_p, n_c)
    q = Q0[:, -1:, :] - Q0                                                        # int_r^T G at the breakpoints
    L = np.diff(p)[None, :, None]
    qa, qb = q[:, :-1, :], q[:, 1:, :]
    int_q2 = (L * (qa * qa + qa * qb + qb * qb) / 3.0).sum(axis=1)
    int_q = (L * (qa + qb) / 2.0).sum(axis=1)
    return 2.0 * float(D) * (int_q2 - int_q * int_q / T).sum(axis=1)


def band_phase_variances(G, dt_wf, T, K, D, *, t0=None):
    """``(per_band (n_meas, K), total (n_meas,))``: the phase variance (rad^2) each of the lowest ``K`` bands carries for
    the waveform ``G`` on a free walk at ``D`` over the window ``T`` -- ``gamma^2 sum_c W_kc^2 var_k`` with
    :func:`band_projection` and :func:`band_variances` -- and what every band of the bridge carries together, the
    closed form :func:`bridge_phase_variance`. The phase the bands beyond ``j`` would carry is ``total -
    per_band[:, :j].sum(1)``, which a dropped independent phase costs the signal half of: the truncation term of a
    pack's band, walk-free."""
    W = band_projection(G, dt_wf, T, int(K), t0=t0)[:, 2:, :]
    pb = GAMMA ** 2 * (W ** 2).sum(axis=2) * band_variances(int(K), T, D)[None, :]
    return pb, GAMMA ** 2 * bridge_phase_variance(G, dt_wf, T, D, t0=t0)


def rescale_bands(arrays, factor):
    """The arrays with every bridge band (positions and contact, any container, any window) multiplied by
    ``factor`` and the exact endpoints untouched: a float container's band columns, an integer container's scale
    table. The field channel's modes ``c_k = int e_k b dt`` carry the same ``sqrt(2 / T)`` and are scaled alike: the
    float tensor ``susc_path_dct``, or the integer ranges' ``susc_path_scale``. What a continuous-basis pack read on a
    grid divided by ``a`` takes (``factor = a^(-1/2)``: the basis's normalisation ``sqrt(2 / T)`` follows ``T / a``)."""
    out = {}
    pos = set(POSITION_AXES)
    for key, v in arrays.items():
        name = key.rsplit("/", 1)[-1]
        if v is None:
            out[key] = v
        elif name in pos:
            a = np.array(v, np.float64, copy=True); a[:, 2:] *= float(factor); out[key] = a
        elif name in ("pos_band_scale", "blt_band_scale", "blt_bridge_dst"):
            out[key] = np.asarray(v, np.float64) * float(factor)
        elif name == "susc_path_scale":
            out[key] = np.asarray(v, np.float64) * float(factor)
        elif name == "susc_path_dct" and np.asarray(v).dtype.kind == "f":      # the float container: no scale table
            out[key] = (np.asarray(v, np.float64) * float(factor)).astype(np.asarray(v).dtype)
        else:
            out[key] = v
    return out

NATIVE_BITS = (8, 16)

MIN_BITS = 3


def _band_ranges(container, K):
    """``[(k0, k1, bits), ...]`` covering bands ``0 .. K-1`` from a container: ``((upto, bits), ...)`` with ``upto``
    None the end, or the ``[{"bands": [k0, k1], "bits": b}, ...]`` a pack's metadata records and :func:`band_curve`
    returns (the path channel's ranges name ``"modes"`` for ``"bands"``). Refuses a gap, an overlap, or a depth outside ``MIN_BITS .. 16``."""
    out, k0 = [], 0
    for item in container:
        if isinstance(item, dict):
            upto, bits = int(item["bands"][1] if "bands" in item else item["modes"][1]), int(item["bits"])
        else:
            upto, bits = item
        k1 = int(K) if upto is None else min(int(upto), int(K))
        if not MIN_BITS <= int(bits) <= 16:
            raise ValueError(f"band container bits must be {MIN_BITS}..16 (got {bits})")
        if k1 > k0:
            out.append((k0, k1, int(bits)))
        k0 = max(k0, k1)
    if k0 < int(K):
        raise ValueError(f"band container covers bands up to {k0} of {K}; end it with (None, bits)")
    return out


def range_name(key, i, bits):
    """The tensor name of band range ``i`` at ``bits``: ``{key}_b{i}`` for a native depth, ``{key}_b{i}u{bits}`` for a
    bit-packed one -- the depth is part of the name so a reader without the metadata can unpack."""
    return f"{key}_b{i}" if int(bits) in NATIVE_BITS else f"{key}_b{i}u{int(bits)}"

_RANGE_RE = r"_b(\d+)(?:u(\d+))?"

_PACK_ROWS = 1 << 15


def unpack_bits(packed, bits, m):
    """The ``m`` unsigned integers of ``bits`` each per row of ``packed`` ``(N, nbytes)``: the inverse of
    :func:`pack_bits`, ``(N, m)`` ``uint32``. Eight values of ``bits`` bits fill exactly ``bits`` bytes, so value ``j`` of
    every group of eight sits at the same bytes and bit offset: it is read from at most four byte columns of the
    ``(N, groups, bits)`` view with a shift and a mask, one strided pass per ``j`` and no bit is expanded to a byte."""
    if not 1 <= bits <= 25:
        raise ValueError(f"unpack_bits reads depths of 1 to 25 bits; got {bits}")
    packed = np.asarray(packed)
    n_g = -(-m // 8)
    mask = np.uint32((1 << bits) - 1)
    out = np.empty((packed.shape[0], m), np.uint32)
    for i in range(0, packed.shape[0], _PACK_ROWS):
        rows = packed[i:i + _PACK_ROWS]
        pad = np.zeros((rows.shape[0], n_g * bits), np.uint8)
        pad[:, :min(rows.shape[1], pad.shape[1])] = rows[:, :pad.shape[1]]
        g = pad.reshape(rows.shape[0], n_g, bits)
        for j in range(min(8, m)):
            c0, off = (j * bits) >> 3, (j * bits) & 7
            n_b = (off + bits + 7) >> 3
            acc = g[:, :, c0].astype(np.uint32)
            for k in range(1, n_b):
                acc <<= 8
                acc |= g[:, :, c0 + k]
            acc >>= np.uint32(8 * n_b - off - bits)
            acc &= mask
            cols = out[i:i + _PACK_ROWS, j::8]
            cols[...] = acc[:, :cols.shape[1]]
    return out


def _unpack_from(t, bits, start, m):
    """The ``m`` unsigned integers of ``bits`` each that follow value ``start`` in every row of the bit-packed ``t``
    ``(N, nbytes)``, ``(N, m)`` ``uint32``. Eight values fill ``bits`` bytes exactly, so the read begins at the byte of the
    group that holds ``start``, and the ``start`` values before it are never unpacked."""
    s8 = start - start % 8
    first = (s8 // 8) * bits
    got = unpack_bits(np.asarray(t)[:, first:first + -(-(start - s8 + m) // 8) * bits], bits, start - s8 + m)
    return got[:, start - s8:]


def _load_range(t, bits, m, start=0):
    """The integer band values ``(N, m[, n_axes])`` of a stored tensor (values ``start .. start + m - 1`` of its range):
    :func:`_store_range` inverted."""
    t = np.asarray(t)
    if bits in NATIVE_BITS or t.dtype.kind == "i":                    # integers already: native, or decoded from a codec
        return t[:, start:start + m] if (start or m != t.shape[1]) else t
    off = 1 << (bits - 1)
    if t.ndim == 2:
        return _unpack_from(t, bits, start, m).astype(np.int32) - off
    return np.stack([_unpack_from(t[..., a], bits, start, m).astype(np.int32) - off for a in range(t.shape[2])], axis=2)


def _range_values(t, bits, m, start=0):
    """The integer band values of a stored range ``t`` (values ``start .. start + m - 1``) as float64 ``(N, m)`` (exact:
    every integer of at most 16 bits is a float64), from the native ``int8`` / ``int16`` tensor or the bit-packed ``uint8``
    rows -- :func:`_load_range` with the one conversion to float64 and the offset taken in place."""
    t = np.asarray(t)
    if bits in NATIVE_BITS or t.dtype.kind == "i":
        return t[:, start:start + m].astype(np.float64)
    q = _unpack_from(t, bits, start, m).astype(np.float64)
    q -= 1 << (bits - 1)
    return q


def band_scales(arrays, scale_key, n_w):
    """The per-walker scale of every band, ``(N_w, K)`` or ``(N_w, n_axes, K)``: the block table indexed by each
    walker's block (``band_block``, absent: one block)."""
    table = np.asarray(arrays[scale_key], np.float64)
    if "band_block" in arrays:
        return table[np.asarray(arrays["band_block"], np.int64)]
    if table.shape[0] != 1:
        raise KeyError(f"{scale_key} holds {table.shape[0]} blocks but the pack carries no band_block")
    return np.broadcast_to(table[0], (int(n_w),) + table.shape[1:])


def dequantise_bands(arrays, container, key, scale_key, dtype=np.float64):
    """The bands back as ``(N_w, K)`` or ``(N_w, K, n_axes)`` from :func:`quantise_bands`' tensors."""
    r0 = container[0]
    t0 = np.asarray(arrays[range_name(key, 0, r0["bits"])])
    scale = band_scales(arrays, scale_key, t0.shape[0])               # (N_w, K) or (N_w, n_axes, K)
    scale = np.swapaxes(scale, 1, 2) if scale.ndim == 3 else scale    # -> (N_w, K[, n_axes])
    parts = []
    for i, r in enumerate(container):
        k0, k1 = r["bands"]
        q = _load_range(arrays[range_name(key, i, r["bits"])], int(r["bits"]), int(k1 - k0))
        parts.append(np.asarray(q, np.float64) * scale[:, k0:k1])
    return np.concatenate(parts, axis=1).astype(dtype)

DEVICES = ("auto", "numpy", "jax")


def _jax_has_gpu():
    try:
        import jax
        return any(d.platform == "gpu" for d in jax.devices())
    except Exception:                                                # no jax, or no backend
        return False


def resolve_device(device):
    """``"numpy"`` or ``"jax"`` from a device word: ``"auto"`` is the JAX device when one is a GPU, else numpy
    (a CPU JAX transform is no faster than scipy's)."""
    if device not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}, not {device!r}")
    if device == "auto":
        return "jax" if _jax_has_gpu() else "numpy"
    return device


CHUNK_BYTES = 1 << 30


def bridge_basis(times, K, T):
    """The bridge's basis at the instants ``times`` (s from the window's start) of a window of ``T`` seconds:
    ``(S (K, n), tau (n,))``, ``S[k, n] = s_k(t_n) = sqrt(2 / T) sin(pi k t_n / T)`` and the chord's fraction ``tau =
    t / T``; ``s_k`` is zero at both ends of the window, where the bridge is pinned."""
    t = np.asarray(times, np.float64).reshape(-1)
    tau = t / float(T)
    k = np.arange(1, int(K) + 1, dtype=np.float64)
    return np.sqrt(2.0 / float(T)) * np.sin(np.pi * np.outer(k, tau)), tau


def bridge_at(C, times, T):
    """The function a stored bridge vector holds, at the instants ``times`` (s from the window's start): ``C`` is
    ``(n_w, K + 2, ...)``, the start, the displacement and the ``K`` bands of each walker (per axis for the positions,
    one channel for the contact), and the value is the chord plus the bands' series, ``(n_w, n, ...)`` float64."""
    C = np.asarray(C, np.float64)
    S, tau = bridge_basis(times, C.shape[1] - 2, T)
    tail = (1,) * (C.ndim - 2)
    out = C[:, None, 0] + C[:, None, 1] * tau.reshape((1, -1) + tail)
    if C.shape[1] > 2:
        # one matrix product over every walker and axis
        series = np.moveaxis(C[:, 2:], 1, -1)
        out += np.moveaxis((series.reshape(-1, S.shape[0]) @ S).reshape(*series.shape[:-1], S.shape[1]), -1, 1)
    return out


def _interior_times(times, T, smoothed, name):
    times = np.asarray(times, np.float64).reshape(-1)
    if np.any(~((times >= 0.0) & (times <= T))):
        raise ValueError(f"{name}: times must be within the window [0, {T}] s")
    interior = (times > 0.0) & (times < T)
    if not smoothed and interior.any():
        raise ValueError(f"{name}: an interior instant requires smoothed=True to read the stored bridge")
    return times, interior


def positions_at(arrays, meta, times, walkers=None, *, smoothed=False):
    """Read positions at seconds from the window start, as (n_w, n, 3) float64.

    The stored endpoints at 0 and meta["T"] are exact. Interior instants require smoothed=True
    and return the truncated bridge, an approximation of the walk. Walkers selects the rows.
    """
    T = float(meta["T"])
    times, interior = _interior_times(times, T, smoothed, "positions_at")
    C = read_position_coeffs(arrays, dtype=np.float64, bands=None if interior.any() else 0)
    if walkers is not None:
        C = C[walkers]
    out = np.empty((C.shape[0], times.size, C.shape[2]))
    out[:, times == 0.0] = C[:, None, 0]
    out[:, times == T] = C[:, None, 0] + C[:, None, 1]
    if interior.any():
        out[:, interior] = bridge_at(C, times[interior], T)
    return out


def local_time_at(arrays, meta, times, walkers=None, *, smoothed=False, rho=None, rho_over_D=None):
    """Read cumulative boundary local time at seconds from the window start, as (n_w, n) float64.

    The stored values at 0 and meta["T"] are exact. Interior instants require smoothed=True
    and return the truncated contact bridge, an approximation of the walk's cumulative local time.
    Walkers selects the rows. The difference gives the contact over an interval at rho2 / D = 1.

    Contact stored as a running sum (``meta["mode"] == "contact_sum"``) is read by
    :func:`~dmipy_replay.replay.contact_sum.local_time_at`: the same log-weight, at the relaxivity ``rho`` (m/s: a number, one per
    entry, or a mapping of faces) or ``rho_over_D``, each entry at its OWN ``D``; with neither, at weight one. An interior instant is
    read there on the straight line between two sums and needs no ``smoothed``. The sine bands take neither.
    """
    from . import contact_sum as _cs
    if contact_form(arrays, meta) == _cs.MODE:
        return _cs.local_time_at(arrays, meta, times, walkers, rho=rho, rho_over_D=rho_over_D)
    if rho is not None or rho_over_D is not None:
        raise ValueError("a relaxivity is read from the contact stored as a running sum; this pack stores sine bands, "
                         "whose B is at rho2 / D = 1")
    T = float(meta["T"])
    times, interior = _interior_times(times, T, smoothed, "local_time_at")
    sl = slice(None) if walkers is None else walkers
    a = np.asarray(arrays["blt_start"], np.float64)[sl, None]
    e = np.asarray(arrays["blt_endpoint"], np.float64)[sl, None]
    out = np.empty((a.shape[0], times.size))
    out[:, times == 0.0] = a
    out[:, times == T] = e
    if interior.any():
        vec = np.concatenate([a, e - a, bridge_bands(arrays, meta)[sl]], axis=1)
        out[:, interior] = bridge_at(vec, times[interior], T)
    return out


def contact_form(arrays, meta):
    """``"contact_sum"`` or ``"bridge_dst"``: the form the contact channel is stored in. The header's ``mode`` and the
    tensors must agree (``contact_header_mismatch``); a pack carrying both forms is refused (``contact_two_forms``)."""
    from . import contact_sum as _cs
    names = {str(k).rsplit("/", 1)[-1] for k in arrays}
    runs = "blt_growth_e0" in names
    bands = any(_cs.is_band_tensor(n) for n in names)
    _cs.refuse_unknown_mode(meta)
    if runs and bands:
        raise _cs.ContactRefused("contact_two_forms", "the pack stores the contact as a running sum (blt_growth_e*) and as sine "
                                 "bands: one form")
    if runs != _cs.is_contact_sum(meta) and (runs or _cs.is_contact_sum(meta)):
        raise _cs.ContactRefused("contact_header_mismatch", f"the contact tensors are of the {'running sum' if runs else 'sine bands'} "
                                 f"and the header's mode is {meta.get('mode') if isinstance(meta, dict) else None!r}")
    return _cs.MODE if runs else _cs.BRIDGE


def has_c2(arrays):
    """Whether the arrays carry the C2 bridge in either container, or the contact as a running sum."""
    return "blt_bridge_dst" in arrays or "blt_growth_e0" in arrays or any(k.startswith("blt_b0") for k in arrays)


def c2_bands_K(arrays, meta):
    """The number of C2 bands stored, from the metadata or the tensors (0 for the running sum, which has no bands)."""
    if isinstance(meta, dict) and meta.get("mode") == "contact_sum":
        return 0
    if meta and meta.get("K") is not None:
        return int(meta["K"])
    if "blt_bridge_dst" in arrays:
        return int(np.asarray(arrays["blt_bridge_dst"]).shape[1])
    return int(np.asarray(arrays["blt_band_scale"]).shape[-1])


def bridge_bands(arrays, meta, key="blt", scale_key="blt_band_scale", dtype=np.float64):
    """The C2 bands ``(N_w, K)`` from either container: the float tensor ``blt_bridge_dst`` or the integer ranges
    ``blt_b<i>`` with ``blt_band_scale`` (``meta["container"]``)."""
    if "blt_bridge_dst" in arrays:
        return np.asarray(arrays["blt_bridge_dst"], dtype)
    if meta.get("container") is None:
        raise KeyError("this pack's C2 channel is in the integer container but its metadata carries no 'container'")
    sel = (key, scale_key, np.dtype(dtype).str, repr(meta["container"]))
    return _decoded_once(arrays, "bridge_bands", sel, (key, scale_key),
                         lambda: dequantise_bands(arrays, meta["container"], key, scale_key, dtype))

_EXCLUSIVE_COLUMN = "comp"          # the geometric axis: mutually exclusive, an int label

OCCUPANCY_COLUMNS = ("comp", "bound")


def occupancy_events(arrays, column):
    """A column's stored events as ``(start (N_w,), EventList)``: the label every walker holds at its first event
    (the window's start) and its changes after it (dmipy-sim's ``coefficient_walk.EventList``); a static column
    as ``(labels, None)``. Of a pack's ``arrays`` (:class:`~dmipy_replay.replay.decoded.PackArrays`) the arrays are decoded
    once per column and returned read-only (:func:`read_position_coeffs`)."""
    name = column["name"]
    return _decoded_once(arrays, "occupancy_events", (name, column["kind"]), (f"{name}_",),
                         lambda: _occupancy_events(arrays, column))


def _occupancy_events(arrays, column):
    from .events import EventList
    name = column["name"]
    if column["kind"] == "static":
        return np.asarray(arrays[f"{name}_static"]).astype(np.int64), None
    if column["kind"] != "events":
        raise ValueError(f"C1 column {name!r} is stored as {column['kind']!r}, which this build does not read: a column is "
                         "'static' or 'events' (RPK.md 9.5.7)")
    off = np.asarray(arrays[f"{name}_events_offsets"], np.int64)
    t = np.asarray(arrays[f"{name}_events_t"], np.float64)
    lab = np.asarray(arrays[f"{name}_events_label"]).astype(np.int64)
    if np.any(np.diff(off) < 1):
        raise ValueError(f"C1 column {name!r}: every walker's list opens with its label at the window's start; a walker has none")
    heads = off[:-1]
    mask = np.ones(t.shape[0], bool); mask[heads] = False
    counts = np.diff(off) - 1
    return lab[heads], EventList(np.concatenate([[0], np.cumsum(counts)]), t[mask], lab[mask])


def decode_occupancy(arrays, meta):
    """-> ``{name: (start, events)}`` per column (:func:`occupancy_events`): the labels at the window's start and the
    changes after it; a static column's events are ``None``. A pack whose C1 metadata predates the column layout is
    refused by name."""
    if "columns" not in meta:
        raise ValueError(
            "this pack's C1 metadata predates the occupancy-column layout (no 'columns' key); the pack is read by no "
            "revision of this reader. A pack is never converted: re-walk it with a conformant producer.")
    return {d["name"]: occupancy_events(arrays, d) for d in meta["columns"]}


def occupancy_at(arrays, column, times, *, event_clock_offset: float):
    """The labels of every walker at each acquisition time, ``(N_w, len(times))``. Adding ``event_clock_offset`` (s)
    to the acquisition times puts them on the stored event clock. See :func:`occupancy_pieces` for interval averages."""
    from .events import events_at_instants
    start, ev = occupancy_events(arrays, column)
    if event_clock_offset != 0.0:
        times = np.asarray(times, np.float64) + event_clock_offset
    return events_at_instants(ev, start, times)


def is_current_c1(meta):
    """True if a pack's C1 channel metadata is in the occupancy-column layout."""
    return isinstance(meta, dict) and "columns" in meta


def has_c1(arrays):
    """Whether the arrays carry the C1 ``comp`` column in either form (events or the static label)."""
    return "comp_events_offsets" in arrays or "comp_static" in arrays

POSITION_AXES = ("pos_x", "pos_y", "pos_z")


def position_ranges(arrays, name):
    """``[(i, bits), ...]`` the band ranges stored under ``{name}_b<i>[u<bits>]``, in band order: the depth of a
    native tensor from its dtype, of a bit-packed one from its name."""
    out = []
    for k in arrays:
        m = re.fullmatch(re.escape(name) + _RANGE_RE, k)
        if m:
            out.append((int(m.group(1)), int(m.group(2)) if m.group(2) else 8 * arrays[k].dtype.itemsize))
    return sorted(out)


def position_container(arrays):
    """The container the position tensors are in: ``"float"`` (``pos_x`` ...) or ``"bands"`` (``pos_x_ends`` ...)."""
    if POSITION_AXES[0] in arrays:
        return "float"
    if f"{POSITION_AXES[0]}_ends" in arrays:
        return "bands"
    return None


def has_axis_layout(arrays):
    return position_container(arrays) is not None


def _no_position_axes(arrays):
    # No legacy (n_w, K, 3) fallback by design. A dataset with two position layouts forces every
    # consumer to carry a compatibility branch, and that branch is where silent errors live -- a reader
    # that guesses the wrong convention returns plausible numbers. Fail loudly instead; convert the pack.
    return KeyError(
        f"pack has no position axes {POSITION_AXES}; found {sorted(arrays)}. Packs written before the "
        f"axis-per-tensor layout store a single (n_walkers, K, 3) 'dct_coeffs'; re-encode them with "
        f"pack_position_arrays(). This reader does not accept mixed layouts -- a dataset with two "
        f"position layouts forces every consumer to carry a compatibility branch, and that branch is "
        f"where silent errors live.")


def _position_tensors(arrays):
    """``(kind, suffix, present)``: the position container, the suffix of its per-axis tensors and the axes stored."""
    kind = position_container(arrays)
    if kind is None:
        raise _no_position_axes(arrays)
    suffix = "" if kind == "float" else "_ends"
    return kind, suffix, [i for i, k in enumerate(POSITION_AXES) if f"{k}{suffix}" in arrays]


def position_shape(arrays):
    """``(n_walkers, K + 2, n_axes)`` of the position coefficients, from the stored tensors' shapes: nothing is decoded."""
    kind, suffix, present = _position_tensors(arrays)
    t = np.shape(arrays[f"{POSITION_AXES[present[0]]}{suffix}"])
    n_c = int(t[1]) if kind == "float" else 2 + int(np.shape(arrays["pos_band_scale"])[-1])
    return int(t[0]), n_c, len(present)


def position_starts(arrays):
    """``(n_walkers, n_axes)`` float64: every walker's exact start ``r(0)``, the first stored endpoint of each axis --
    no band is decoded."""
    _, suffix, present = _position_tensors(arrays)
    return np.stack([np.asarray(np.asarray(arrays[f"{POSITION_AXES[i]}{suffix}"])[:, 0], np.float64) for i in present], axis=1)


def _decoded_once(arrays, kind, selection, prefixes, decode):
    """``decode()`` through the decoded cache of ``arrays`` (:class:`~dmipy_replay.replay.decoded.PackArrays`) when it has
    one: keyed on ``kind``, ``selection`` and the stored tensors whose names start with ``prefixes`` (and the pack's
    ``band_block``), so the same stored tensors decode once per selection. The arrays of a plain ``dict`` decode on every
    call."""
    cache = getattr(arrays, "decoded", None)
    if cache is None:
        return decode()
    tensors = {k: v for k, v in arrays.items() if k == "band_block" or k.startswith(prefixes)}
    return cache.get(kind, selection, tensors, decode)


def _decoded_prefix(arrays, kind, selection, prefixes, n, decode, *, axis, offset=0):
    """The first ``offset + n`` entries along ``axis`` of a decode through the decoded cache of ``arrays``
    (:meth:`~dmipy_replay.replay.decoded.DecodedCache.get_prefix`), keyed as :func:`_decoded_once` is; the arrays of a plain
    ``dict`` decode the prefix on every call."""
    cache = getattr(arrays, "decoded", None)
    if cache is None:
        return decode(0, n)
    tensors = {k: v for k, v in arrays.items() if k == "band_block" or k.startswith(prefixes)}
    return cache.get_prefix(kind, selection, tensors, n, decode, axis=axis, offset=offset)


def read_position_coeffs(arrays, axes=None, dtype=np.float64, *, cached=True, bands=None):
    """Coefficients as (n_w, K, n_axes) from either layout.

    ``axes`` selects spatial components by index (default all present). Reading a subset is the point of
    the layout: pass e.g. ``axes=(0,)`` for a slab or ``(0, 1)`` for a cylinder's transverse plane. A band range is
    dequantised in float64 against its walkers' scales and rounded once to ``dtype`` in place, one axis and range
    at a time: the temporaries are one range of one axis, never the walkers' whole scale table.

    ``bands`` reads the two endpoints and the lowest ``bands`` bands only, ``(n_w, bands + 2, n_axes)``: bit for bit
    the leading entries of the full decode, and only those bands are dequantised. Of a pack's ``arrays``
    a prefix is a view of the full decode when that is held, else of the longest prefix held for the selection, extended by
    the bands beyond it when it is shorter (:meth:`~dmipy_replay.replay.decoded.DecodedCache.get_prefix`).

    Of a pack's ``arrays`` (:class:`~dmipy_replay.replay.decoded.PackArrays`) the result is decoded once per
    ``(axes, dtype)`` and the same read-only array returned by every later call, within the pack's decode budget
    (:class:`~dmipy_replay.replay.decoded.DecodedCache`); ``cached=False`` decodes afresh into a writable array. A plain
    ``dict`` decodes on every call.

    Bands stored with subtractive dither (``compression.dither``, ``host_dither/1``) carry their rows' keys
    (:data:`~dmipy_replay.replay.host_dither.POSITION_KEY`) and decode as ``(q - u) step``, and only within a route that
    divides its read by the dither's attenuation (``host_dither_route`` elsewhere; :mod:`~dmipy_replay.replay.host_dither`).
    """
    from .host_dither import POSITION_KEY, require_serving
    if POSITION_KEY in arrays:
        require_serving("the position bands")
    n_bands = position_shape(arrays)[1] - 2
    if bands is not None and not 0 <= int(bands) <= n_bands:
        raise ValueError(f"bands = {bands} is outside the {n_bands} bands the pack stores")
    if bands is not None and int(bands) == n_bands:
        bands = None
    sel = (None if axes is None else tuple(int(i) for i in axes), np.dtype(dtype).str)
    if not cached:
        return _read_position_coeffs(arrays, axes, dtype, 0, n_bands if bands is None else int(bands))
    if bands is None:
        return _decoded_once(arrays, "position_coeffs", sel, "pos_", lambda: _read_position_coeffs(arrays, axes, dtype))
    cache = getattr(arrays, "decoded", None)
    if cache is not None:
        full = cache.peek("position_coeffs", sel, {k: v for k, v in arrays.items() if k == "band_block" or k.startswith("pos_")})
        if full is not None:
            return full[:, :2 + int(bands)]
    return _decoded_prefix(arrays, "position_prefix", sel, "pos_", int(bands),
                           lambda lo, hi: _read_position_coeffs(arrays, axes, dtype, lo, hi), axis=1, offset=2)


def _read_position_coeffs(arrays, axes, dtype, lo=0, hi=None):
    """The decode of bands ``lo .. hi - 1`` (all of them by default), with the two endpoints in front when ``lo`` is 0."""
    kind, suffix, present = _position_tensors(arrays)
    want = list(present if axes is None else axes)
    missing = [i for i in want if i not in present]
    if missing:
        raise KeyError(f"pack does not carry position axes {missing} "
                       f"(has {[POSITION_AXES[i] for i in present]}); it was written with a reduced "
                       f"axis set and cannot serve this encoding")
    n_w, n_c, _ = position_shape(arrays)
    K_b = n_c - 2
    hi = K_b if hi is None else int(hi)
    lo = int(lo)
    from .host_dither import POSITION_KEY, POSITION_STRIDE, HostCodingRefusal, stream
    if kind == "float":
        if POSITION_KEY in arrays:
            raise HostCodingRefusal("host_dither_record_unknown", "a dither record on position bands stored in the float "
                                    "container: subtractive dither is stored on an integer container")
        cols = slice(0, 2 + hi) if lo == 0 else slice(2 + lo, 2 + hi)
        return np.stack([np.asarray(arrays[POSITION_AXES[i]][:, cols], dtype) for i in want], axis=2)
    table = np.asarray(arrays["pos_band_scale"], np.float64)                       # (n_blocks, n_axes, K)
    if "band_block" in arrays:
        blk = np.asarray(arrays["band_block"], np.int64)
    elif table.shape[0] != 1:
        raise KeyError(f"pos_band_scale holds {table.shape[0]} blocks but the pack carries no band_block")
    else:
        blk = None
    lead = 2 if lo == 0 else 0
    stride = int(arrays[POSITION_STRIDE]) if POSITION_STRIDE in arrays else K_b
    U = stream(arrays[POSITION_KEY], len(present), stride, lo, hi) if POSITION_KEY in arrays else None   # host_dither/1
    out = np.empty((n_w, lead + hi - lo, len(want)), dtype)
    for j, i in enumerate(want):
        if lo == 0:
            out[:, :2, j] = np.asarray(arrays[f"{POSITION_AXES[i]}_ends"], np.float64)
        k0 = 0
        for r, bits in position_ranges(arrays, POSITION_AXES[i]):
            t = arrays[range_name(POSITION_AXES[i], r, bits)]
            m = int(t.shape[1]) if (bits in NATIVE_BITS or t.dtype.kind == "i") else min(int(t.shape[1]) * 8 // bits, K_b - k0)
            a0, a1 = max(k0, lo), min(k0 + m, hi)
            if a1 > a0:
                s = table[:, i, a0:a1]
                q = _range_values(t, bits, a1 - a0, a0 - k0)
                q *= (s[0] if blk is None else s[blk])
                if U is not None:                                     # (q - u) step, u from the rows' keys
                    q -= U[:, present.index(i), a0 - lo:a1 - lo] * (s[0] if blk is None else s[blk])
                out[:, lead + a0 - lo:lead + a1 - lo, j] = q
            k0 += m
    return out


def _per_walker(key, arrays):
    """Whether tensor ``key`` holds one row per walker: everything but the band scale tables, the field grid and a
    per-voxel certificate (``voxel_ijk`` beside ``voxel_certificate`` is the certificate's rows)."""
    base = key.split("/")[-1]
    if base.endswith("_band_scale") or base in ("susc_path_scale", "pos_dither_stride") or base.startswith("susc_grid_"):
        return False
    return not (base == "voxel_certificate" or (base == "voxel_ijk" and "voxel_certificate" in arrays))


def walker_rows(arrays, start, stop, n_walkers=None):
    """The tensors of walkers ``start:stop`` of a pack (every window's, under its ``s{i}/`` prefix): each walker-leading
    tensor sliced, an events stream (RPK.md 9.5.7) cut to those walkers' records with its offsets rebased to them,
    and the tables -- the band scales, the field grid, a per-voxel certificate -- whole. A slice of a stored tensor
    is a view: nothing is decoded or copied. ``n_walkers`` states the row count when the pack carries no position
    axes to read it from (an idealised column)."""
    n_w = position_shape(arrays)[0] if n_walkers is None else int(n_walkers)
    start, stop = max(0, int(start)), min(n_w, int(stop))
    out = {}
    for k, v in arrays.items():
        base = k.split("/")[-1]
        if not _per_walker(k, arrays):
            out[k] = v
        elif base.endswith("_events_offsets"):
            off = np.asarray(v[start:stop + 1], np.int64)
            out[k] = off - off[0]
        elif base.endswith(("_events_t", "_events_label")):
            off = arrays[k[:len(k) - len(base)] + base.rsplit("_events_", 1)[0] + "_events_offsets"]
            out[k] = v[int(off[start]):int(off[stop])]
        elif np.shape(v)[0] != n_w:
            raise ValueError(f"tensor {k!r} holds {np.shape(v)[0]} rows for {n_w} walkers: it is neither walker-leading "
                             "nor a table a reader keeps whole")
        else:
            out[k] = v[start:stop]
    return out


def _rates(times):
    """Per-pool rates ``1 / T`` of a list of times by pool id: ``inf`` is no decay; a time that is not positive is
    refused, since a zero would be an infinite rate and an identically dark signal, not "no decay"."""
    T = np.asarray(times, np.float64).reshape(-1)
    if not (T > 0).all():
        raise ValueError(f"a relaxation time by pool must be positive, float('inf') for no decay; got {T.tolist()}")
    return 1.0 / T


class CumulativeGate:
    """A sample-and-hold gate on its own grid as its running integral: ``gate(t) = int_0^t chi(t') dt'`` for any ``t``
    (s), piecewise linear between the grid's knots, exact for the held samples, and flat beyond the gate's extent
    (its last sample is the readout, held over nothing, RPK.md 6.6) and before ``t = 0``. What a run between two
    events is weighed by: ``gate(t1) - gate(t0)`` is the gate's on-time over the run, with no grid of the pack in
    it."""
    __slots__ = ("knots", "C", "T")

    def __init__(self, chi, dt_wf):
        chi = np.asarray(chi, np.float64).reshape(-1)
        if chi.size < 2:
            raise ValueError(f"a gate needs at least two samples (the last is the readout, held over nothing); got {chi.size}")
        self.knots = np.arange(chi.size) * float(dt_wf)
        self.C = np.concatenate([[0.0], np.cumsum(chi[:-1]) * float(dt_wf)])
        self.T = float(self.knots[-1])

    def __call__(self, t):
        return np.interp(np.asarray(t, np.float64), self.knots, self.C, left=0.0, right=float(self.C[-1]))

    @property
    def total(self):
        return float(self.C[-1])


def _occupancy_runs(arrays, column):
    """A column's stored form as the runs :func:`relaxation_logweight_runs` weighs: a static column's labels ``(N_w,)``
    int64; an events column's ``(offsets, t, label, walker)`` -- the entries of every walker (the label held from each
    instant), ``walker`` the index of the walker each belongs to. Decoded once per column of a pack's ``arrays``
    (:func:`read_position_coeffs`) and returned read-only."""
    def decode():
        name = column["name"]
        if column["kind"] == "static":
            return np.array(arrays[f"{name}_static"], np.int64)
        off_ = np.array(arrays[f"{name}_events_offsets"], np.int64)
        return (off_, np.array(arrays[f"{name}_events_t"], np.float64), np.array(arrays[f"{name}_events_label"], np.int64),
                np.repeat(np.arange(off_.shape[0] - 1), np.diff(off_)))
    return _decoded_once(arrays, "occupancy_runs", (column["name"], column["kind"]), (f"{column['name']}_",), decode)


def _entries(arrays, column):
    """A column's runs as entries ``(walker, t, label)`` sorted by walker then time, with each walker's first entry (the
    label held from the window's start) at ``t = -inf``."""
    runs = _occupancy_runs(arrays, column)
    if column["kind"] == "static":
        return np.arange(runs.shape[0]), np.full(runs.shape[0], -np.inf), runs
    off, t, lab, w = runs
    t = np.array(t, copy=True)
    t[off[:-1]] = -np.inf
    return w, t, lab


def _joint_runs(arrays, comp_column, bound_column):
    """The runs of the JOINT occupancy of two columns: every instant at which either changes, per walker, with both
    labels held from it -- ``(walker, t, comp, bound)`` sorted by walker then time; a walker's entries before both
    columns have been stated (their heads, at ``t = -inf``) hold no time. Decoded once per pair of columns of a pack's
    ``arrays`` (:func:`_decoded_once`) and returned read-only."""
    def decode():
        wc, tc, lc = _entries(arrays, comp_column)
        wb, tb, lb = _entries(arrays, bound_column)
        w = np.concatenate([wc, wb]); t = np.concatenate([tc, tb]); lab = np.concatenate([lc, lb])
        is_bound = np.concatenate([np.zeros(wc.size, bool), np.ones(wb.size, bool)])
        order = np.lexsort((is_bound, t, w))
        w, t, lab, is_bound = w[order], t[order], lab[order], is_bound[order]
        idx = np.arange(w.size)
        new = np.r_[True, w[1:] != w[:-1]]
        first = np.flatnonzero(new)[np.cumsum(new) - 1]                  # the walker's first entry, per entry

        def held(mask):
            last = np.maximum.accumulate(np.where(mask, idx, first - 0.5))   # the latest entry of the column, in this walker
            ok = last >= first
            return np.where(ok, lab[np.where(ok, last, 0).astype(np.int64)], 0)
        return w, t, held(~is_bound), held(is_bound)
    return _decoded_once(arrays, "joint_runs", (comp_column["name"], comp_column["kind"], bound_column["name"],
                                                bound_column["kind"]),
                         (f"{comp_column['name']}_", f"{bound_column['name']}_"), decode)


def window_event_t0(meta, t0, T):
    """The instant on the parent walk's C1 event clock of the opening of the window whose header ``meta`` is read at
    ``t0`` (s, on the acquisition's own clock) over a window of ``T`` seconds.

    A pack's stored C1 event times are on the parent walk's clock. A whole pack reads its windows on that same clock
    -- ``t0`` is the window's opening on it -- but a standalone window (:meth:`ReplayPack.window`) begins its
    acquisition clock at zero while its tensors keep the parent's event times, so its opening sits at
    ``index * T`` on the event clock, ``index`` the window's index in the parent (``provenance.window``). A pack
    cut from a longer walk at a stated instant (the prefix packs of dmipy-sim 3.0) states that instant instead, as
    ``provenance.window.t0``, and opens there. A window record with neither is refused by name. A pack
    that carries no window record reads on one clock and its opening is ``t0``. Every reader that mixes stored event
    times with an acquisition clock converts through this map. The offset to add to acquisition times is the
    returned instant minus ``t0``. On a physics-step grid relative to the window opening, the offset is the
    returned instant itself."""
    window = (meta.get("provenance") or {}).get("window")
    if window is None:
        return float(t0)
    if "index" in window:
        return int(window["index"]) * float(T)
    if "t0" in window:
        return float(window["t0"]) + float(t0)
    raise ValueError("window_opening_missing: provenance.window states neither the window's index nor its opening t0 (s), so "
                     "the pack's stored event times cannot be placed on the acquisition's clock")


def relaxation_logweight_runs(arrays, column, T2_per_comp, T1_per_comp, chi, active, *, t0=0.0, t1,
                              event_clock_offset: float, bound_column=None, T2_b=None, T1_b=None):
    """The per-walker relaxation log-weight over the window ``[t0, t1]`` from a C1 column's stored form, exact in time
    (RPK.md 9.5.7): a static column is one run per walker, an events column a run per entry from its instant to the
    next entry's (the last to ``t1``), and the log-weight is ``-sum_runs (r2(label) [chi(t_b) - chi(t_a)] +
    r1(label) [lon(t_b) - lon(t_a)])`` with ``chi`` the transverse gate's running integral (:class:`CumulativeGate`)
    and ``lon = active - chi`` the longitudinal periods' (``active`` the acquisition's own extent: a stored period of
    a stimulated echo relaxes at T1, and the walk before excitation or past the echo carries no pathway).
    O(events), one run per walker
    when nothing crosses; no grid, no ``dt``.

    The bounds ``t0``/``t1`` and the gates are on the acquisition's own clock; the stored event times are on the
    parent walk's event clock. Subtract ``event_clock_offset`` (s), the opening from :func:`window_event_t0`
    minus ``t0``, to evaluate stored events on the acquisition clock. The offset is zero for whole-pack reads.

    With ``bound_column`` (the C1 ``bound`` occupancy, RPK.md 5.3) the runs are those of the joint occupancy -- an entry
    at every instant either column changes -- and the rate of a run with bound occupancy ``b`` and geometric label ``g``
    is ``(1 - b) r(g) + b r_b``, the pool occupancies ``f_g = (1 - b) [comp = g]`` and ``f_bound = b`` weighting the
    per-pool rates; ``T2_b`` and ``T1_b`` (s; ``inf`` for no decay) are the bound pool's times, required with the
    column."""
    name = column["name"]
    invT2, invT1 = _rates(T2_per_comp), _rates(T1_per_comp)
    lon = lambda t: active(t) - chi(t)
    if bound_column is not None:
        if T2_b is None or T1_b is None:
            raise ValueError("the bound column's runs need T2_b and T1_b")
        rb2, rb1 = float(_rates([T2_b])[0]), float(_rates([T1_b])[0])
        w, t, g, b = _joint_runs(arrays, column, bound_column)
        if event_clock_offset != 0.0:
            t = t - event_clock_offset
        if np.any((b != 0) & (b != 1)):
            raise ValueError("the bound column's occupancy is 0 or 1 (RPK.md 5.3)")
        n_w = int(w[-1]) + 1 if w.size else 0
        last = np.r_[w[1:] != w[:-1], True]
        t_a = np.maximum(t, float(t0))
        t_b = np.empty_like(t); t_b[:-1] = t[1:]
        t_b = np.where(last, float(t1), np.minimum(t_b, float(t1)))
        t_b = np.maximum(t_b, t_a)
        r2 = (1.0 - b) * invT2[g] + b * rb2
        r1 = (1.0 - b) * invT1[g] + b * rb1
        per = r2 * (chi(t_b) - chi(t_a)) + r1 * (lon(t_b) - lon(t_a))
        return -np.bincount(w, weights=per, minlength=n_w)
    if column["kind"] == "static":
        lab = _occupancy_runs(arrays, column)
        on = float(chi(t1) - chi(t0)); off = float(lon(t1) - lon(t0))
        return -(invT2[lab] * on + invT1[lab] * off)
    if column["kind"] != "events":
        raise ValueError(f"C1 column {name!r} is stored as {column['kind']!r}, which this build does not read")
    off_, t, lab, w = _occupancy_runs(arrays, column)
    if event_clock_offset != 0.0:
        t = t - event_clock_offset
    n_w = off_.shape[0] - 1
    t_a = np.maximum(t, float(t0))
    t_b = np.empty_like(t); t_b[:-1] = t[1:]; t_b[-1] = t1
    t_b[off_[1:] - 1] = float(t1)
    t_b = np.minimum(t_b, float(t1))
    per = invT2[lab] * (chi(t_b) - chi(t_a)) + invT1[lab] * (lon(t_b) - lon(t_a))
    return -np.bincount(w, weights=per, minlength=n_w)


def occupancy_pieces(arrays, comp_column, edges, n_comp, bound_column=None, *, event_clock_offset: float):
    """The pool occupancies of every walker over each piece ``[edges[i], edges[i + 1]]`` of a walk cut at ``edges`` (s,
    ascending; repeated edges are empty pieces), exact in time (RPK.md 5.3, 9.5.7): ``(f_comp, f_bound)``, ``f_comp``
    ``(N_w, n_pieces, n_comp)`` and ``f_bound`` ``(N_w, n_pieces)`` (``None`` without ``bound_column``).

    The edges are on the acquisition clock. Adding ``event_clock_offset`` (s), the opening from
    :func:`window_event_t0` minus the acquisition's window opening, puts them on the stored event clock.

    With the bound occupancy ``b`` and the geometric label ``g`` the pool occupancies at an instant are ``f_bound = b``
    and ``f_g = (1 - b) [comp = g]`` (they sum to 1); a piece's occupancy of a pool is the average over the piece of
    that pool's occupancy, the sum over the runs of the joint occupancy of ``overlap(run, piece) f_c(run) / length`` --
    the average of the product ``(1 - b) [comp = g]``, never the product of two averages. A piece in which no event
    falls STRICTLY inside holds one run and its occupancy is the label itself, one-hot (and ``f_bound`` 0 or 1): no
    quotient of overlap and length is formed for it. ``comp`` labels at or beyond ``n_comp`` are refused, and a
    ``bound`` label that is not 0 or 1."""
    from .events import events_at_instants
    edges = np.asarray(edges, np.float64).reshape(-1)
    if event_clock_offset != 0.0:
        edges = edges + event_clock_offset
    a, b_end = edges[:-1], edges[1:]
    n_p = a.size
    cstart, cev = occupancy_events(arrays, comp_column)
    comp = events_at_instants(cev, cstart, a)                                   # (N_w, n_p) label held at each piece's start
    n_w = comp.shape[0]
    evs = [(0, cev)]
    bnd = None
    if bound_column is not None:
        bstart, bev = occupancy_events(arrays, bound_column)
        bnd = events_at_instants(bev, bstart, a)
        evs.append((1, bev))
        labs = [np.asarray(bstart)] + ([np.asarray(bev.label)] if bev is not None else [])
        if any(np.any((x != 0) & (x != 1)) for x in labs):
            raise ValueError("the bound column's occupancy is 0 or 1 (RPK.md 5.3)")
    labs = [np.asarray(cstart)] + ([np.asarray(cev.label)] if cev is not None else [])
    if any(np.any((x < 0) | (x >= n_comp)) for x in labs):
        raise ValueError(f"the comp column holds a label outside the {n_comp} pools addressed")
    f_comp = np.zeros((n_w, n_p, n_comp))
    np.put_along_axis(f_comp, comp[:, :, None].astype(np.int64), 1.0, axis=2)
    f_bound = None
    if bnd is not None:
        f_bound = bnd.astype(np.float64)
        f_comp *= (1.0 - f_bound)[:, :, None]
    # the events strictly inside a piece, of either column
    ew, ei, et, ec, el = [], [], [], [], []
    for col, ev in evs:
        if ev is None or ev.n_events == 0:
            continue
        w = np.repeat(np.arange(n_w), ev.counts)
        i = np.searchsorted(edges, ev.t, side="left") - 1                       # edges[i] < t <= edges[i + 1]
        ok = (i >= 0) & (i < n_p)
        ok[ok] = ev.t[ok] < b_end[i[ok]]
        ew.append(w[ok]); ei.append(i[ok]); et.append(ev.t[ok]); ec.append(np.full(ok.sum(), col)); el.append(ev.label[ok])
    if not ew or sum(x.size for x in ew) == 0:
        return f_comp, f_bound
    ew, ei, et, ec, el = (np.concatenate(x) for x in (ew, ei, et, ec, el))
    order = np.lexsort((ec, et, ew * n_p + ei))
    ew, ei, et, ec, el = ew[order], ei[order], et[order], ec[order], el[order]
    key = ew * n_p + ei
    m = key.size
    idx = np.arange(m)
    new = np.r_[True, key[1:] != key[:-1]]
    gid = np.cumsum(new) - 1
    first = np.flatnonzero(new)[gid]                                            # first event of the event's piece
    nxt_in = np.r_[key[1:] == key[:-1], False]                                  # a later event in the same piece
    comp0 = comp[ew, ei]
    bnd0 = np.zeros(m) if bnd is None else bnd[ew, ei].astype(np.float64)

    def held(mask, init):
        last = np.maximum.accumulate(np.where(mask, idx, first - 0.5))
        ok = last >= first
        return np.where(ok, el[np.where(ok, last, 0).astype(np.int64)], init)
    comp_after = held(ec == 0, comp0).astype(np.int64)
    bnd_after = held(ec == 1, bnd0).astype(np.float64)
    end = np.where(nxt_in, np.r_[et[1:], 0.0], b_end[ei])                        # each event's run ends at the next event or the piece's end
    n_pair = int(gid[-1]) + 1
    acc = np.zeros((n_pair, n_comp + 1))
    pf = np.flatnonzero(new)
    # the run before each piece's first event: the label held at the piece's start, from its start
    dur0 = et[pf] - a[ei[pf]]
    np.add.at(acc, (np.arange(n_pair), comp0[pf]), (1.0 - bnd0[pf]) * dur0)
    np.add.at(acc[:, n_comp], np.arange(n_pair), bnd0[pf] * dur0)
    dur = end - et
    np.add.at(acc, (gid, comp_after), (1.0 - bnd_after) * dur)
    np.add.at(acc[:, n_comp], gid, bnd_after * dur)
    acc /= (b_end[ei[pf]] - a[ei[pf]])[:, None]
    f_comp[ew[pf], ei[pf], :] = acc[:, :n_comp]
    if f_bound is not None:
        f_bound[ew[pf], ei[pf]] = acc[:, n_comp]
    return f_comp, f_bound


def surface_logweight_bridge(arrays, meta, rho2_over_D, gate=None, dt_gate=None, *, t0=0.0):
    """The gated surface log-weight ``(rho2 / D) int chi(t) dB(t)`` over the window ``[t0, t0 + T]`` from the contact
    channel's continuous bridge ``B(t) = a + (e - a)(t - t0) / T + sum_k beta_k s_k(t - t0)``: the gate ``chi`` held
    sample by sample on its own grid ``dt_gate`` (its last sample the readout, held over nothing), so

        int chi dB = (e - a) <chi>_T + sum_k beta_k sqrt(2 / T) omega_k int chi cos(omega_k (t - t0)) dt,

    each piece's cosine integral in closed form, no series decoded. Without a gate the exact total ``(rho2 / D) (e -
    a)``."""
    a = np.asarray(arrays["blt_start"], np.float64); e = np.asarray(arrays["blt_endpoint"], np.float64)
    if gate is None:
        return float(rho2_over_D) * (e - a)
    T = float(meta["T"])
    chi = np.asarray(gate, np.float64).reshape(-1)
    if chi.size < 2:
        raise ValueError(f"a gate needs at least two samples (the last is the readout, held over nothing); got {chi.size}")
    Gc, lo, hi, _ = _window_pieces(chi[None, :-1, None], dt_gate, T, float(t0))
    g = Gc[0, :, 0]
    C = bridge_bands(arrays, meta); K = C.shape[1]
    om = np.pi * np.arange(1, K + 1) / T
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    Wc = np.sqrt(2.0 / T) * (g[:, None] * 2.0 * np.cos(np.outer(mid, om)) * np.sin(np.outer(half, om))).sum(axis=0)
    return float(rho2_over_D) * ((e - a) * float((g * (hi - lo)).sum()) / T + C @ Wc)
