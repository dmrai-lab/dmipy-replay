"""The attenuation of a read of coefficients stored with SUBTRACTIVE dither, and its correction.

A coefficient stored with subtractive dither decodes as ``(q - u) step``: its error is uniform on ``[-step/2, step/2)``
and independent of the value (``u`` the stored dither, uniform on ``[-1/2, 1/2)``). A read that takes the phase
``phi = sum_k w_k c_k`` of decoded coefficients ``c_k`` (``w_k`` its read weights) and averages ``exp(i phi)`` over its
walkers sees the true phase factor times

    A = prod_k sinc(w_k step_k / 2),      sinc(x) = sin(x) / x,  sinc(0) = 1,

the characteristic function of the independent uniform errors (the product over every dithered coefficient the phase
reads; a coefficient read with weight 0 contributes 1). The correction DIVIDES the decoded phase factor by ``A``
(:func:`correct`). Below :data:`ATTENUATION_FLOOR` the read is refused by name (``dither_attenuation_too_strong``):
the division would amplify the read's noise and its rest beyond what the read can state.

**Linked channels.** A channel stored as a fixed multiple ``c`` of a source channel shares the source's dither draw:
its error is ``c`` times the source's, the SAME draw. A linked pair is therefore ONE term,
``sinc((w_src + c w_linked) step_src / 2)``, never two independent sincs. A container declares a link as
``{"column": j, "source": i, "factor": c}`` (:func:`links`); :func:`dither_attenuation` takes the links as
``(linked, source, factor)`` triples over the last axis.

**The read's form** (:func:`attenuation`, the ONE function every dithered read divides by: the host field and positions
and the g columns). Every read here is in the small-argument regime (``A >= 0.95`` by the floor), where

    log A = sum_j log sinc(x_j) = -sum_j x_j^2 / 6 - R,     0 <= R <= sum_j x_j^2 / 6 * x_j^2 / (30 (1 - x_j^2 / pi^2)),

since ``-log sinc(x) = sum_n zeta(2n) / n (x / pi)^(2n)`` has positive coefficients whose ratio is below ``1 / pi^2``.
A read's terms are ``x_{b,r,j} = h_{b,r,j} w_j``: ``h`` the half steps of block ``b`` times a weight ``r`` fixed for the
pack (a stored channel's ``gamma W_eff``), ``w`` the read's own weight of index ``j`` (a mode's gate projection). So per
block ``log A_b = -(1/6) sum_j w_j^2 v_{b,j}`` with ``v_{b,j} = sum_r h_{b,r,j}^2``: :func:`sinc_form` computes ``v``
once per pack and pack weights, and a read costs one length-``J`` dot product per block. A block whose largest term
``x_max`` exceeds :data:`QUADRATIC_X_MAX` takes the exact product instead, so the form's relative error is at most
``expm1(QUADRATIC_BOUND |log A|)`` (``QUADRATIC_BOUND = X^2 / (30 (1 - X^2 / pi^2))`` = 1.33e-5 at ``X`` = 0.02):
below 6.9e-7 at any attenuation the floor admits, and the form is never below the exact product.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["ATTENUATION_FLOOR", "QUADRATIC_X_MAX", "QUADRATIC_BOUND", "DitherRefusal", "SincForm", "attenuation",
           "check_floor", "correct", "dither_attenuation", "links", "sinc_form", "sinc_product"]

#: the smallest attenuation a read is corrected for; below it the read is refused (``dither_attenuation_too_strong``)
ATTENUATION_FLOOR = 0.95

#: the largest term ``|x| = |w step / 2|`` of a block the quadratic form serves; a block with a larger term takes the
#: exact sinc product (:func:`attenuation`)
QUADRATIC_X_MAX = 0.02

#: the form's error per unit ``|log A|``: ``log A_quadratic - log A_exact`` lies in ``[0, QUADRATIC_BOUND |log A|]``
#: on a block whose terms are all within :data:`QUADRATIC_X_MAX` (the module's docstring derives it)
QUADRATIC_BOUND = QUADRATIC_X_MAX ** 2 / (30.0 * (1.0 - QUADRATIC_X_MAX ** 2 / math.pi ** 2))

REFUSALS = {
    "dither_attenuation_too_strong": "the dither's attenuation of the read is below the floor the correction is "
                                     "stated for",
    "dither_link_invalid": "a linked-channel declaration that is not a fixed multiple of another stored channel",
}


class DitherRefusal(ValueError):
    """A dithered read refused by name; ``name`` is a key of :data:`REFUSALS`."""

    def __init__(self, name, detail):
        if name not in REFUSALS:
            raise KeyError(name)
        self.name, self.detail = name, detail
        super().__init__(f"{name}: {detail} ({REFUSALS[name]})")

    def __reduce__(self):
        return type(self), (self.name, self.detail)


def links(declared, n_channels):
    """The ``(linked, source, factor)`` triples of a container's declaration ``declared`` (a list of ``{"column",
    "source", "factor"}``, or None for none) over ``n_channels`` stored channels. Refused by name
    (``dither_link_invalid``): an index outside the channels, a channel linked twice or linked to itself, a source that
    is itself linked, a factor that is not a finite non-zero number."""
    if declared is None:
        return ()
    if not isinstance(declared, (list, tuple)):
        raise DitherRefusal("dither_link_invalid", f"the declaration is a list of links; got {type(declared).__name__}")
    out, linked = [], set()
    for entry in declared:
        try:
            j, i, c = entry["column"], entry["source"], entry["factor"]
        except (KeyError, TypeError):
            raise DitherRefusal("dither_link_invalid", f"{entry!r}: a link states column, source and factor") from None
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or not 0 <= int(v) < n_channels
               for v in (j, i)):
            raise DitherRefusal("dither_link_invalid", f"{entry!r}: column and source index the {n_channels} channels")
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(float(c)) or float(c) == 0.0:
            raise DitherRefusal("dither_link_invalid", f"{entry!r}: the factor is a finite non-zero number")
        if int(j) == int(i) or int(j) in linked:
            raise DitherRefusal("dither_link_invalid", f"{entry!r}: a channel is linked once, to another channel")
        linked.add(int(j))
        out.append((int(j), int(i), float(c)))
    if any(i in linked for _, i, _ in out):
        raise DitherRefusal("dither_link_invalid", "a source channel is itself linked")
    return tuple(out)


def dither_attenuation(steps, weights, links=()):
    """The EXACT ``A = prod_k sinc(w_k step_k / 2)`` over the last axis of ``steps`` and ``weights`` (broadcast;
    float64), with each linked pair ``(linked, source, factor)`` read as ONE term ``sinc((w_source + factor w_linked)
    step_source / 2)`` and the linked channel's own term dropped (its error is the source's draw). The reference
    :func:`attenuation` is held to; a read divides by :func:`attenuation`."""
    steps, w, keep = _folded(steps, weights, links)
    half = w[..., keep] * steps[..., keep] / 2.0
    return np.prod(np.sinc(half / np.pi), axis=-1)


def _folded(steps, weights, links):
    """``(steps, w, keep)`` broadcast in float64, each linked channel's weight folded onto its source and dropped."""
    steps = np.asarray(steps, np.float64)
    weights = np.asarray(weights, np.float64)
    steps, weights = np.broadcast_arrays(steps, weights)
    w = np.array(weights, np.float64)
    keep = np.ones(w.shape[-1], bool)
    for j, i, c in links:
        w[..., i] = w[..., i] + c * w[..., j]
        keep[j] = False
    return steps, w, keep


class SincForm:
    """The quadratic form of a pack's dithered terms (:func:`sinc_form`): ``v`` ``(n_blocks, J)`` the sum over ``R`` of
    the squared half steps times the pack's weights, ``m`` ``(n_blocks, J)`` their largest square, ``m_max``
    ``(n_blocks,)`` the largest over ``J`` too, and :meth:`half` the half steps themselves of the blocks a read needs
    exactly, made from the stored steps when asked (the form holds ``2 J`` numbers per block, not ``R J``). Read-only
    once made."""

    __slots__ = ("v", "m", "m_max", "half_of")

    def __init__(self, v, m, m_max, half_of):
        self.v, self.m, self.m_max, self.half_of = v, m, m_max, half_of

    def half(self, blocks=None):
        """``(len(blocks), R, J)``: the half steps times the pack's weights of ``blocks`` (every block: None)."""
        return self.half_of(np.arange(self.v.shape[0]) if blocks is None else np.asarray(blocks, np.int64))


def sinc_form(steps, scale=None):
    """The :class:`SincForm` of the terms ``x_{b,r,j} = scale_r steps_{b,r,j} / 2 w_j``: ``steps`` ``(n_blocks, R, J)``
    (or ``(n_blocks, J)``, one ``r``) each block's steps, ``scale`` ``(R,)`` the weight the pack fixes per ``r``
    (``gamma W_eff`` of a stored channel; None: 1, where the read gives the whole weight). Computed once per pack and
    pack weights, never per read; ``steps`` is held by reference (a stored tensor or a view of one), not copied."""
    src = steps
    nd = np.ndim(src)
    R = 1 if nd == 2 else np.shape(src)[1]
    sc = np.ones(R) if scale is None else np.asarray(scale, np.float64).reshape(R)

    def half_of(blocks):
        h = np.asarray(src[blocks], np.float64)
        h = h[:, None, :] if nd == 2 else h
        return sc[None, :, None] * h / 2.0

    h = half_of(np.arange(np.shape(src)[0]))
    h2 = h * h
    m = h2.max(axis=1)
    return SincForm(h2.sum(axis=1), m, m.max(axis=1) if m.shape[1] else np.zeros(m.shape[0]), half_of)


def attenuation(form, w):
    """``A`` ``(n_blocks, n_reads)`` (``(n_blocks,)`` for one read ``w`` ``(J,)``) of the reads ``w`` ``(n_reads, J)``
    of the terms of ``form`` (:func:`sinc_form`): per block and read the quadratic form ``exp(-(1/6) v_b . w^2)``, one
    length-``J`` dot product, where every term is within :data:`QUADRATIC_X_MAX`, and the exact product ``prod_{r,j}
    sinc(half_{b,r,j} w_j)`` where one is not. The ONE attenuation a dithered read divides by (the module docstring
    states its error bound)."""
    w = np.asarray(w, np.float64)
    one = w.ndim == 1
    w = w[None] if one else w
    w2 = w * w                                                                     # (n_reads, J)
    A = np.exp(form.v @ (-w2.T / 6.0))                                             # (n_blocks, n_reads)
    X2 = QUADRATIC_X_MAX * QUADRATIC_X_MAX
    near = np.flatnonzero(form.m_max * w2.max(axis=1, initial=0.0).max(initial=0.0) > X2)   # a bound first: O(n_blocks)
    if near.size:
        x2 = np.max(form.m[near][:, None, :] * w2[None], axis=2, initial=0.0)     # (n_near, n_reads): the largest x^2
        i, n = np.nonzero(x2 > X2)
        b = near[i]
        step = max(1, EXACT_CHUNK_TERMS // max(1, form.half([0])[0].size)) if b.size else 1
        for lo in range(0, b.size, step):                                          # the exact product, blocks at once
            x = form.half(b[lo:lo + step]) * w[n[lo:lo + step]][:, None, :]
            A[b[lo:lo + step], n[lo:lo + step]] = np.prod(_sinc(x), axis=(1, 2))
    return A[:, 0] if one else A


#: the terms the exact fallback evaluates at once (a chunk of blocks; bounds its working memory to ~64 MB)
EXACT_CHUNK_TERMS = 1 << 23


def _sinc(x):
    """``sin(x) / x`` (1 at 0), elementwise."""
    out = np.ones_like(x)
    np.divide(np.sin(x), x, out=out, where=x != 0)
    return out


def sinc_product(steps, weights, links=()):
    """``A`` of ONE read of the terms ``steps`` / ``weights`` (the last axis; a linked pair one term, as
    :func:`dither_attenuation`) by :func:`attenuation`: the g columns' and the surface basis's read, a float."""
    steps, w, keep = _folded(np.reshape(steps, -1), np.reshape(weights, -1), links)
    return float(attenuation(sinc_form(steps[keep][None]), w[keep])[0])


def check_floor(attenuation, *, what="the read"):
    """``attenuation`` as float64, refused by name (``dither_attenuation_too_strong``) where it is below
    :data:`ATTENUATION_FLOOR` (or not finite)."""
    A = np.asarray(attenuation, np.float64)
    if not np.all(np.isfinite(A)) or np.any(A < ATTENUATION_FLOOR):
        low = float(np.min(np.where(np.isfinite(A), A, -np.inf))) if A.size else float("nan")
        raise DitherRefusal("dither_attenuation_too_strong", f"{what}: attenuation {low:.6g} < {ATTENUATION_FLOOR}")
    return A


def correct(value, attenuation, *, what="the read"):
    """``value / attenuation``: the decoded phase factor with the dither's attenuation divided out. Refused by name
    (``dither_attenuation_too_strong``) where the attenuation is below :data:`ATTENUATION_FLOOR` (or not finite)."""
    return np.asarray(value) / check_floor(attenuation, what=what)
