"""The lumen and myelin-water pools under a g request: each decoded per (fibre, bin), exact, no node compression.

A g request (:class:`~dmipy_replay.replay.g_menu.GRequest`) gives each fibre ``i`` (outer radius ``b_i``, fixed) a
discrete distribution of its g-ratio, nodes ``(g_ij, w_ij)`` with ``sum_j w_ij = 1`` (:func:`~dmipy_replay.replay.
g_menu.realise`; ``u = 1 - g^2``). The extra-axonal water does not change with g and is the menu read's. The lumen and
the myelin water change volume with g, so they are decoded bin by bin:

* **the pool shares** are the EXPECTED ones (:func:`expected_water`): the lumen water of fibre ``i`` is
  ``pi b_i^2 sum_j w_ij g_ij^2``, its myelin water ``WC pi b_i^2 sum_j w_ij (1 - g_ij^2)``, ``WC = d_w / d_s`` the
  pack's myelin water content (never ``(E g)^2``, never ``1 - (E g)^2``);
* **the lumen** ``S_lumen = sum_i b_i^2 sum_j w_ij g_ij^2 S_pore(a = g_ij b_i; field_ij)``, ``S_pore`` the pore ladder's
  read of a sealed lumen of radius ``a`` (:func:`~dmipy_replay.replay.reuse.read_lumens`) in its field: its own sheath's
  uniform offset, the channels of :func:`lumen_own_channels` at the lumen's centre (``0.5 gamma B0 chi_A sin^2 theta
  ln(1/g)``, the package's convention; zero under an isotropic chi), and the neighbours' mean;
* **the myelin water** ``S_myelin = WC sum_i b_i^2 sum_j w_ij (1 - g_ij^2) S_lam(g_ij, b_i; field_ij)``, ``S_lam`` the
  surface ladder's read of the sheath ``(g_ij b_i, b_i)`` on its lamellae (:func:`~dmipy_replay.replay.reuse.
  read_sheaths`: the sheath's own field and the neighbours' harmonics);
* **the neighbours' mean** at the request: the pack's C0 tables per Legendre degree contracted with the request's
  projected mean ``E[u_k] ~ sum_m coef_m P_m(x_k)`` (the menu read's ``coef``): ``c0_i = sum_m coef_m C0[i, m]``, the
  same for the in-plane gradient ``c1`` and the sheath's harmonics (:func:`neighbour_means`). Exact for the projected
  mean: the field is linear in each neighbour's ``u_k``;
* **the neighbours' spread**: the lumen's and the sheath's echo of fibre ``i`` are multiplied by
  ``exp(-1/2 (gamma t)^2 sum_q Var_q(u) chi^T S_iq chi)`` (:func:`spread_factor`), ``S_iq`` the pack's second-moment
  table (12 x 12, stored as its upper triangle, 78 values row-major; one table for the lumens, one for the sheaths),
  ``Var_q(u)`` the request's within-cylinder variance of u in outer-radius quartile ``q`` (the menu read's ``k2q``),
  ``chi`` the request's 12-channel contraction (T per unit channel; :func:`chi_vector`) and ``t`` the field gate's
  integral (the reader's field gate, :func:`~dmipy_replay.replay.reuse.field_gate`);
* **a demyelinated bin** (``g = 1``) is a lumen of radius ``b_i``: no sheath, no own field.

A bin outside the ladders' served range (``g`` outside [0.4, 1], or ``a = g b`` outside the pore ladder's ``(lo, top]``)
is refused by name (``g_bin_outside_ladder``). The cost is one ladder read per held (fibre, bin); nothing is walked at
read time. The pools are returned separately and summed (:class:`GPoolRead`).

**The members** (:class:`GPoolMembers`, the header's ``g_pools`` record, rule ``g-pools/1``): the pore and surface
ladders (as the reuse read's), the neighbours' mean table ``neighbour_mean`` (npz, no pickles: ``b`` ``(N,)`` the
fibres' outer radii in the field source record's order, ``c0`` ``(N, 6, 12)``, ``c1`` ``(N, 6, 12, 2)``, ``sheath_re``
and ``sheath_im`` ``(N, 6, 17)``, ``rest_bound`` and ``rest17`` ``(N, 2)``, ``chi`` ``(2,)``, ``channels`` the 12
channel names), the second-moment tables ``second_moment.lumen`` and ``second_moment.sheath`` (npz: ``S`` ``(N, 4, 78)``,
``channels``), each ``{file, sha256}``, the sheaths' gap grid ``{d_s, d_w}``, the cell's area ``cell_area_m2`` and the
committed rotation seed (:func:`~dmipy_replay.replay.reuse.pore_rotation_seed` of the neighbour-mean, pore-ladder and
surface-ladder digests; fibre ``i`` takes the draw of label ``i``). Each member is verified by its sha256 before it is
read; a pack without the neighbour-mean table is refused (``g_neighbour_mean_missing``), one without either
second-moment table (``g_second_moment_missing``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dmipy_analytic.constants import GAMMA

__all__ = ["POOL_RULE", "REFUSALS", "N_DEGREES", "GPoolRefusal", "PoolTables", "GPoolMembers", "PoolPart", "GPoolRead",
           "expected_water", "lumen_own_channels", "neighbour_means", "chi_vector", "sym12", "spread_exponent",
           "spread_factor", "check_bins", "decode_pools", "LadderReads", "BinReads", "read_g_pools"]

POOL_RULE = "g-pools/1"
N_DEGREES = 6                      # Legendre P0..P5 of the request's mean u
N_GROUPS = 4                       # outer-radius quartiles
N_SYM = 78                         # the upper triangle of a symmetric 12 x 12
G_MIN, G_MAX = 0.4, 1.0

REFUSALS = {
    "g_bin_outside_ladder": "a bin outside the ladders' served range: g outside [0.4, 1] or a = g b outside the pore "
                            "ladder's (lo, top]",
    "g_neighbour_mean_missing": "the pack carries no neighbours' mean table (C0 per Legendre degree)",
    "g_second_moment_missing": "the pack carries no neighbours' second-moment table for the lumens or the sheaths",
    "g_pool_tables_invalid": "a pool table that is not the table this reader reads",
    "g_pool_members_invalid": "the header's g_pools record is not the one this reader reads",
}


class GPoolRefusal(ValueError):
    """A pool decode refused by name; ``name`` is a key of :data:`REFUSALS`."""

    def __init__(self, name, detail):
        if name not in REFUSALS:
            raise KeyError(name)
        self.name, self.detail = name, detail
        super().__init__(f"{name}: {detail} ({REFUSALS[name]})")

    def __reduce__(self):
        return type(self), (self.name, self.detail)


# ---- the tables ------------------------------------------------------------------------------------------------------

def sym12(packed):
    """``(..., 12, 12)``: the symmetric matrices of their upper triangles ``(..., 78)`` (row-major)."""
    packed = np.asarray(packed, np.float64)
    iu = np.triu_indices(12)
    out = np.zeros(packed.shape[:-1] + (12, 12))
    out[..., iu[0], iu[1]] = packed
    out[..., iu[1], iu[0]] = packed
    return out


def _load_npz(path, sha256, refusal, where):
    from .surface_read import file_sha256
    if not isinstance(sha256, str) or len(sha256) != 64:
        raise GPoolRefusal("g_pool_members_invalid", f"{where}: the stated sha256 {sha256!r} is not 64 hex characters")
    got = file_sha256(path)
    if got != sha256.lower():
        raise GPoolRefusal("g_pool_members_invalid", f"{where}: {path} hashes to {got}, stated {sha256}")
    try:
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except (OSError, ValueError) as exc:
        raise GPoolRefusal(refusal, f"{where}: {path}: {exc}") from None


@dataclass(frozen=True, eq=False)
class PoolTables:
    """The pack's pool tables, in the field source record's order: ``b`` ``(N,)``, ``c0`` ``(N, 6, 12)``, ``c1``
    ``(N, 6, 12, 2)``, ``sheath`` ``(N, 6, 17)`` complex, ``s_lumen`` and ``s_sheath`` ``(N, 4, 78)``, ``rest_bound``
    and ``rest17`` ``(N, 2)``, ``chi`` ``(2,)`` (the rest bounds' columns)."""
    b: np.ndarray
    c0: np.ndarray
    c1: np.ndarray
    sheath: np.ndarray
    s_lumen: np.ndarray
    s_sheath: np.ndarray
    rest_bound: np.ndarray
    rest17: np.ndarray
    chi: np.ndarray

    def __post_init__(self):
        from .reuse import CHANNELS  # noqa: F401  (the channel order the tables are in)
        n = np.asarray(self.b).shape[0] if np.ndim(self.b) == 1 else -1
        want = {"c0": (n, N_DEGREES, 12), "c1": (n, N_DEGREES, 12, 2), "sheath": (n, N_DEGREES, 17),
                "s_lumen": (n, N_GROUPS, N_SYM), "s_sheath": (n, N_GROUPS, N_SYM), "rest_bound": (n, 2),
                "rest17": (n, 2), "chi": (2,)}
        for k, shape in want.items():
            v = np.asarray(getattr(self, k))
            if v.shape != shape or not np.all(np.isfinite(v)):
                raise GPoolRefusal("g_pool_tables_invalid", f"{k}: {v.shape}, not finite {shape}")
        if n < 1 or not np.all(np.asarray(self.b) > 0):
            raise GPoolRefusal("g_pool_tables_invalid", "b: one positive outer radius per fibre")

    @classmethod
    def load(cls, neighbour_mean, second_moment):
        """The tables of the members ``neighbour_mean`` ``(path, sha256)`` and ``second_moment`` ``{"lumen": (path,
        sha256), "sheath": (path, sha256)}``, each verified by its sha256; a member absent (None) is refused by name."""
        from .reuse import CHANNELS
        if neighbour_mean is None:
            raise GPoolRefusal("g_neighbour_mean_missing", "the pool decode needs the neighbours' mean per degree")
        sm = second_moment if isinstance(second_moment, dict) else {}
        for pool in ("lumen", "sheath"):
            if sm.get(pool) is None:
                raise GPoolRefusal("g_second_moment_missing", f"no second-moment table for the {pool}s")
        path, digest = neighbour_mean
        z = _load_npz(path, digest, "g_pool_tables_invalid", "neighbour_mean")
        need = ("b", "c0", "c1", "sheath_re", "sheath_im", "rest_bound", "rest17", "chi", "channels")
        if any(k not in z for k in need) or tuple(str(c) for c in z["channels"]) != CHANNELS:
            raise GPoolRefusal("g_pool_tables_invalid", f"neighbour_mean: arrays {list(need)} with the channels "
                                                        f"{CHANNELS}")
        S = {}
        for pool in ("lumen", "sheath"):
            path, digest = sm[pool]
            t = _load_npz(path, digest, "g_pool_tables_invalid", f"second_moment.{pool}")
            if "S" not in t or tuple(str(c) for c in t.get("channels", ())) != CHANNELS:
                raise GPoolRefusal("g_pool_tables_invalid", f"second_moment.{pool}: S with the channels {CHANNELS}")
            S[pool] = np.asarray(t["S"], np.float64)
        return cls(b=np.asarray(z["b"], np.float64), c0=np.asarray(z["c0"], np.float64),
                   c1=np.asarray(z["c1"], np.float64),
                   sheath=np.asarray(z["sheath_re"], np.float64) + 1j * np.asarray(z["sheath_im"], np.float64),
                   s_lumen=S["lumen"], s_sheath=S["sheath"], rest_bound=np.asarray(z["rest_bound"], np.float64),
                   rest17=np.asarray(z["rest17"], np.float64), chi=np.asarray(z["chi"], np.float64))


# ---- the decode's pieces ---------------------------------------------------------------------------------------------

def expected_water(g, w, b, wc):
    """``(lumen, myelin)`` ``(N,)`` water (m^2 per unit length) of each fibre under nodes ``g``, ``w`` ``(N, K)`` and
    outer radii ``b`` ``(N,)``: ``pi b^2 sum_j w_j g_j^2`` and ``WC pi b^2 sum_j w_j (1 - g_j^2)``."""
    g, w, b = (np.asarray(v, np.float64) for v in (g, w, b))
    lumen = math.pi * b ** 2 * np.sum(w * g ** 2, axis=1)
    myelin = float(wc) * math.pi * b ** 2 * np.sum(w * (1.0 - g ** 2), axis=1)
    return lumen, myelin


def lumen_own_channels(g, b):
    """``(..., 12)``: the channels of the own sheath's field at the lumen's centre, the hollow cylinder ``(g b, b)``
    about z (:func:`dmipy_analytic.fields.hollow_cylinder_basis`, the package's convention: ``1/2 ln(1/g)`` on
    ``aniso_G_xx`` and ``aniso_G_yy``, so ``0.5 gamma B0 chi_A sin^2 theta ln(1/g)`` contracted); zero at ``g = 1``."""
    from dmipy_analytic.fields import hollow_cylinder_basis
    g = np.asarray(g, np.float64)
    b = np.broadcast_to(np.asarray(b, np.float64), g.shape)
    out = np.zeros(g.shape + (12,))
    m = g < 1.0
    if np.any(m):
        n = int(m.sum())
        out[m] = hollow_cylinder_basis(np.zeros((n, 3)), np.tile([0.0, 0.0, 1.0], (n, 1)), g[m] * b[m], b[m])
    return out


def neighbour_means(tables, coef):
    """``(c0 (N, 12), c1 (N, 12, 2), s (N, 17))``: the neighbours' mean field at the request, each table contracted
    with the request's Legendre coefficients ``coef`` ``(6,)`` of its mean u."""
    coef = np.asarray(coef, np.float64)
    return (np.einsum("m,imc->ic", coef, tables.c0), np.einsum("m,imcd->icd", coef, tables.c1),
            np.einsum("m,imn->in", coef, tables.sheath))


def chi_vector(field):
    """``(12,)``: the request's contraction, T per unit of each channel (:meth:`~dmipy_replay.replay.reuse.FieldSetting.
    tesla`), zero without a field."""
    if not field.active:
        return np.zeros(12)
    return np.asarray(field.tesla(np.eye(12)), np.float64)


def spread_exponent(S, k2q, chi):
    """``(N,)``: ``sum_q Var_q(u) chi^T S_iq chi`` (T^2) of a second-moment table ``S`` ``(N, 4, 78)``."""
    chi = np.asarray(chi, np.float64)
    quad = np.einsum("a,iqab,b->iq", chi, sym12(S), chi)
    return quad @ np.asarray(k2q, np.float64)


def spread_factor(exponent, t):
    """``(N, n)``: ``exp(-1/2 (gamma t)^2 exponent)`` per fibre at the field-gate integrals ``t`` ``(n,)`` (s)."""
    t = np.atleast_1d(np.asarray(t, np.float64))
    return np.exp(-0.5 * (GAMMA * t[None, :]) ** 2 * np.asarray(exponent, np.float64)[:, None])


def check_bins(g, w, b, served):
    """Refuse (``g_bin_outside_ladder``) a held bin with ``g`` outside [0.4, 1] or ``a = g b`` outside ``served``
    ``(lo, top]`` (m)."""
    g, w = np.asarray(g, np.float64), np.asarray(w, np.float64)
    a = g * np.asarray(b, np.float64)[:, None]
    held = w > 0
    lo, top = float(served[0]), float(served[1])
    bad = held & ((g < G_MIN) | (g > G_MAX) | (a <= lo) | (a > top))
    if np.any(bad):
        i, j = (int(v[0]) for v in np.nonzero(bad))
        raise GPoolRefusal("g_bin_outside_ladder", f"fibre {i} bin {j}: g {g[i, j]:.6g}, a {a[i, j]:.6g} m; served g "
                                                   f"[{G_MIN}, {G_MAX}], a ({lo:.6g}, {top:.6g}] m")


@dataclass(frozen=True)
class PoolPart:
    """One pool's decode: ``water`` (m^2 per unit length, the expected water), ``signal`` ``(n,)`` complex (the water
    times the echo), ``signal_se`` in the same units, and the water-normalised ``value`` and ``se``."""
    water: float
    signal: np.ndarray
    signal_se: np.ndarray | float = 0.0

    @property
    def value(self):
        return self.signal / self.water if self.water > 0 else np.zeros_like(self.signal)

    @property
    def se(self):
        """Monte Carlo standard error of the water-normalised signal."""
        return np.broadcast_to(self.signal_se, self.signal.shape) / self.water if self.water > 0 else np.zeros(self.signal.shape)


@dataclass(frozen=True)
class GPoolRead:
    """The decoded pools at each echo time ``t`` (the field gates' integrals): ``lumen`` and ``myelin_water``
    (:class:`PoolPart`) and their sum ``pools`` (water and signal added, independent errors in quadrature)."""
    t: np.ndarray
    lumen: PoolPart
    myelin_water: PoolPart

    @property
    def pools(self):
        return PoolPart(self.lumen.water + self.myelin_water.water, self.lumen.signal + self.myelin_water.signal,
                        np.hypot(self.lumen.signal_se, self.myelin_water.signal_se))


def _per_fibre(fibre, values, n):
    """``(n, t)``: the sum of the rows of ``values`` ``(M, t)`` complex per ``fibre`` ``(M,)``."""
    return np.stack([np.bincount(fibre, values[:, k].real, n) + 1j * np.bincount(fibre, values[:, k].imag, n)
                     for k in range(values.shape[1])], axis=1)


@dataclass(frozen=True)
class BinReads:
    """Complex values and Monte Carlo standard errors per bin and echo."""
    value: np.ndarray
    se: np.ndarray


def _sum_bins(read, water, spread, fibre, n_echoes):
    if isinstance(read, BinReads):
        value, se = read.value, read.se.reshape(len(fibre), n_echoes)
    else:
        value, se = read, 0.0
    z = np.asarray(value, np.complex128).reshape(len(fibre), n_echoes)
    signal = _per_fibre(fibre, water[:, None] * z, len(spread)) * spread
    # Bins can reuse the same ladder walkers. Sum their errors linearly
    # within each pool, as in the reuse read's pool reduction.
    signal_se = np.sum(water[:, None] * spread[fibre] * se, axis=0) if isinstance(read, BinReads) else np.zeros(n_echoes)
    return signal.sum(axis=0), signal_se


def decode_pools(nodes, b, *, wc, coef, k2q, tables, field, t, lumens, sheaths, served):
    """The pool decode (the module docstring) of :class:`~dmipy_replay.replay.g_menu.GNodes` ``nodes`` over outer radii
    ``b``: :class:`GPoolRead`. ``coef`` ``(6,)`` and ``k2q`` ``(4,)`` the menu read's projected mean and per-quartile
    u-variance of the request, ``tables`` the :class:`PoolTables`, ``field`` the request's
    :class:`~dmipy_replay.replay.reuse.FieldSetting`, ``t`` ``(n,)`` the echoes' field-gate integrals, ``served`` the
    pore ladder's ``(lo, top]``. ``lumens(spec)`` and ``sheaths(spec)`` return :class:`BinReads` or deterministic
    complex arrays ``(M, n)``, normalised to 1 at no field, for the held bins ``spec``: ``(M,)`` arrays
    ``fibre``, ``g``, ``a``, ``b``
    (and for a lumen ``own`` ``(M, 12)``, its own sheath's channels) and the per-FIBRE neighbours' mean, indexed by
    ``fibre``: ``c0`` ``(N, 12)`` and ``c1`` ``(N, 12, 2)`` (a lumen's), ``s`` ``(N, 17)`` (a sheath's harmonics)."""
    g = np.asarray(nodes.g, np.float64)
    w = np.asarray(nodes.w, np.float64)
    b = np.asarray(b, np.float64)
    if g.shape != w.shape or g.ndim != 2 or g.shape[0] != b.shape[0] or tables.b.shape != b.shape \
            or not np.allclose(tables.b, b, rtol=1e-12, atol=0.0):
        raise GPoolRefusal("g_pool_tables_invalid", f"the tables' {tables.b.shape[0]} fibres are not the request's "
                                                    f"{b.shape[0]} sources (their outer radii)")
    check_bins(g, w, b, served)
    t = np.atleast_1d(np.asarray(t, np.float64))
    c0, c1, s = neighbour_means(tables, coef)
    chi = chi_vector(field)
    F_l = spread_factor(spread_exponent(tables.s_lumen, k2q, chi), t)              # (N, n)
    F_s = spread_factor(spread_exponent(tables.s_sheath, k2q, chi), t)
    fib, col = np.nonzero(w > 0)
    gi, wi, bi = g[fib, col], w[fib, col], b[fib]
    lumen_w, myelin_w = expected_water(g, w, b, wc)
    L = lumens(dict(fibre=fib, g=gi, a=gi * bi, b=bi, own=lumen_own_channels(gi, bi), c0=c0, c1=c1))
    lumen, lumen_se = _sum_bins(L, math.pi * bi ** 2 * wi * gi ** 2, F_l, fib, t.size)
    sh = gi < 1.0                                                                  # a demyelinated bin has no sheath
    myelin, myelin_se = np.zeros(t.size, np.complex128), np.zeros(t.size)
    if np.any(sh):
        f2 = fib[sh]
        M = sheaths(dict(fibre=f2, g=gi[sh], a=gi[sh] * bi[sh], b=bi[sh], s=s))
        myelin, myelin_se = _sum_bins(M, float(wc) * math.pi * bi[sh] ** 2 * wi[sh] * (1.0 - gi[sh] ** 2),
                                      F_s, f2, t.size)
    return GPoolRead(t, PoolPart(float(lumen_w.sum()), lumen, lumen_se),
                     PoolPart(float(myelin_w.sum()), myelin, myelin_se))


# ---- the members and the ladder reads -------------------------------------------------------------------------------

class LadderReads:
    """The per-object reads of :func:`decode_pools` from the pore and surface ladders (the reuse read's
    :func:`~dmipy_replay.replay.reuse.read_lumens` and :func:`~dmipy_replay.replay.reuse.read_sheaths`) under one
    sequence ``seq`` (one measurement): each held bin read at its radius in its field, rotated by its fibre's committed
    draw ``rotations[i]``. With ``with_se=True`` the reads include their Monte Carlo standard errors."""

    def __init__(self, members, seq, *, field, D_lumen, D_water, with_se=False):
        self.m, self.seq, self.field, self.D_lumen, self.D_water = members, seq, field, D_lumen, D_water
        self.with_se = with_se

    def _values(self, reads):
        value = np.array([r.value for r in reads], np.complex128)
        return BinReads(value, np.array([r.se for r in reads])) if self.with_se else value

    def lumens(self, spec):
        from .host_dither import HostCodingRefusal
        from .reuse import read_lumens
        T = self.m.tables
        objs = [dict(a=float(spec["a"][k]), c0=spec["c0"][i], c1=spec["c1"][i], own=spec["own"][k],
                     rest_bound=T.rest_bound[int(i)], rotation=self.m.rotation(int(i)), chi=T.chi)
                for k, i in enumerate(spec["fibre"])]
        try:
            reads = read_lumens(self.m.pore_ladder, self.seq, objs, D=self.D_lumen, field=self.field)
        except HostCodingRefusal as exc:
            if exc.name != "host_dither_route":
                raise
            raise HostCodingRefusal(exc.name, "the g menu lumen composition cannot correct host dither in a "
                                    "pore ladder pack") from exc
        return self._values(reads)

    def sheaths(self, spec):
        from .reuse import read_sheaths
        T = self.m.tables
        objs = [dict(a=float(spec["a"][k]), b=float(spec["b"][k]), d_s=self.m.d_s, d_w=self.m.d_w, s=spec["s"][i],
                     rest17=T.rest17[int(i)], rotation=self.m.rotation(int(i)), chi=T.chi)
                for k, i in enumerate(spec["fibre"])]
        reads = read_sheaths(self.m.surface_ladder, self.seq, objs, D=self.D_water, field=self.field)
        return self._values(reads)


class GPoolMembers:
    """A pack's pool members, checked (the module docstring): ``meta`` its header (the ``g_pools`` record), ``root``
    the local directory the record's files are relative to, ``pore_rungs`` and ``surface_rungs`` the ladders' rung
    directories."""

    def __init__(self, meta, *, root, pore_rungs, surface_rungs, where="the pack"):
        from .reuse import PoreLadder, SurfaceLadder, pore_rotation_seed, rotation_draws
        rec = meta.get("g_pools") if isinstance(meta, dict) else None
        if not isinstance(rec, dict) or rec.get("rule") != POOL_RULE:
            raise GPoolRefusal("g_pool_members_invalid", f"{where}: the header states no g_pools record of rule "
                                                         f"{POOL_RULE!r}")
        root = Path(root)

        def member(r, name):
            f = r.get("file") if isinstance(r, dict) else None
            if not isinstance(f, str) or f.startswith(("/", ".")) or ".." in f.split("/"):
                raise GPoolRefusal("g_pool_members_invalid", f"{where}: {name}.file {f!r}: a path in the pack")
            return root / f, r.get("sha256")

        nm = rec.get("neighbour_mean")
        if nm is None:
            raise GPoolRefusal("g_neighbour_mean_missing", "the pool decode needs the neighbours' mean per degree")
        sm = rec.get("second_moment")
        sm = sm if isinstance(sm, dict) else {}
        self.tables = PoolTables.load(member(nm, "neighbour_mean"),
                                      {p: (None if sm.get(p) is None else member(sm[p], f"second_moment.{p}"))
                                       for p in ("lumen", "sheath")})
        try:
            pl, sl, grid = rec["pore_ladder"], rec["surface_ladder"], rec["sheath_grid"]
            self.d_s, self.d_w = float(grid["d_s"]), float(grid["d_w"])
            self.cell_area = float(rec["cell_area_m2"])
            seed = rec["rotation_seed"]
        except (KeyError, TypeError, ValueError) as exc:
            raise GPoolRefusal("g_pool_members_invalid", f"{where}: the g_pools record lacks {exc}") from None
        if not (0 < self.d_w <= self.d_s and math.isfinite(self.d_s)) or not (self.cell_area > 0
                                                                               and math.isfinite(self.cell_area)):
            raise GPoolRefusal("g_pool_members_invalid", f"{where}: d_s {self.d_s!r}, d_w {self.d_w!r}, cell area "
                                                         f"{self.cell_area!r}")
        self.wc = self.d_w / self.d_s
        path, digest = member(pl, "pore_ladder")
        self.pore_ladder = PoreLadder.load(path, digest, pore_rungs)
        path, digest = member(sl, "surface_ladder")
        self.surface_ladder = SurfaceLadder.load(path, digest, surface_rungs)
        want = pore_rotation_seed(nm["sha256"], pl["sha256"], sl["sha256"])
        if seed != want:
            raise GPoolRefusal("g_pool_members_invalid", f"{where}: the rotation seed is {seed!r}; the members give "
                                                         f"{want!r}")
        self._draws = rotation_draws(want, range(self.tables.b.size))
        self.served = (self.pore_ladder.rungs[0]["lo"], self.pore_ladder.rungs[-1]["top"])

    def rotation(self, i):
        from .reuse import rotation_matrix
        return rotation_matrix(*self._draws[int(i)])


def read_g_pools(members, sequences, nodes, *, coef, k2q, field, D_lumen, D_water, b=None):
    """The pools of ``nodes`` (the request as each source sees it) on ``members`` (:class:`GPoolMembers`), one
    :class:`GPoolRead` entry per sequence of ``sequences`` (one measurement each: the echoes of an acquisition), read
    from the ladders. ``b`` the field source record's outer radii (the tables' ``b`` when None)."""
    from .reuse import field_gate
    b = members.tables.b if b is None else np.asarray(b, np.float64)
    reads = []
    for seq in sequences:
        t = float(field_gate(seq).sum()) * float(seq.dt)
        lr = LadderReads(members, seq, field=field, D_lumen=D_lumen, D_water=D_water, with_se=True)
        reads.append(decode_pools(nodes, b, wc=members.wc, coef=coef, k2q=k2q, tables=members.tables, field=field,
                                  t=[t], lumens=lr.lumens, sheaths=lr.sheaths, served=members.served))
    return GPoolRead(np.concatenate([r.t for r in reads]),
                     PoolPart(reads[0].lumen.water, np.concatenate([r.lumen.signal for r in reads]),
                              np.concatenate([r.lumen.signal_se for r in reads])),
                     PoolPart(reads[0].myelin_water.water, np.concatenate([r.myelin_water.signal for r in reads]),
                              np.concatenate([r.myelin_water.signal_se for r in reads])))
