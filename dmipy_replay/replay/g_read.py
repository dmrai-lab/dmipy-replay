"""The g-ratio read: a law over the sources' g-ratios read off the released g-channel layout of a pack's weighted field
(:mod:`~dmipy_replay.replay.weighted_field`), per voxel: 8 salted buckets, moments to order 5, the Jensen term.

**The layout** (``salted-hash/1``, 8 buckets, moment order 5; its canonical spec hashes to :data:`LAYOUT_SPEC_SHA256`):
13 columns over the field's sources -- column 0 the Legendre moment P1 of the source outer radius on every walker
(group ``all``, dense), columns 1..8 the per-walker salted sketch and 9..12 the moments P2..P5 on the ``g-subset/1``
walkers (sparse). Moments are of ``x_i = 2 (b_i - b_min) / (b_max - b_min) - 1`` over the outer radii ``b_i`` of the
pack's field source record.

**The read**, for a law ``L`` over each source's ``g`` (``u = 1 - g^2``; the certificate states per source the mean and
the variance of ``u``): ``coef`` the least squares of ``E[u_i]`` on ``P0..P5(x_i)``, ``k2`` the mean over the sources of
``Var[u_i]``; per walker, under the gate, with every phase the walk's per unit ``u`` (below)

    lead_w  = coef_0 M0 + coef_1 P1 + sum_{m=2..5} coef_m P_m      (M0 the host's total field phase)
    p2hat_w = sum_{c=1..8} Q_c^2                                     (Q_c the sketch columns)
    log S_w = i lead_w - (k2 / 2) p2hat_w - (k2 / 2)^2 p2hat_w^2 / 8 (the last term the sketch's Jensen correction)

and per voxel the two-level estimate ``S = mean_all exp(i (coef_0 M0 + coef_1 P1)) + mean_subset [exp(log S_w) -
exp(i (coef_0 M0 + coef_1 P1))]``, its standard error from both levels and their covariance (the subset is a hash
draw of the voxel's walkers): ``SE^2 = s_A^2 / N + s_D^2 / n + 2 c_AD / N``, population moments.

**Host dither.** Let ``u0`` be the walked value of ``u``, and let ``w_{jck}`` be the host field's contraction weight
for window ``j``, channel ``c`` and mode ``k``, including the gate and field direction. A linked channel with factor
``f`` shares its source's error, so its contribution ``f w_link`` is added to ``w_src`` before computing attenuation.
With independent uniform errors on ``[-step/2, step/2]`` in the stored coefficients, the host dither adds
``sum(w_eff * error) / u0`` to ``M0``. Both levels contain ``M0`` only through ``i coef_0 M0``. The second moment
``p2hat = sum Q_c^2`` and the Jensen term ``p2hat^2`` depend only on the separately stored sketch, so neither changes
the host weights. Thus the expectation of either phase factor is its float-host value times the walker's attenuation
``A = product sinc(coef_0 * w_eff * step / (2 u0))`` (here ``sinc(x) = sin(x) / x``). Divide both phase factors
by their respective walkers' ``A`` before taking the subset difference or computing the standard error. The one gate
has zero gradient, so no position bands are decoded.

**Per unit u.** A sheath's outside field is proportional to ``b^2 - a^2 = b^2 u``, so every stored phase is the walked
``u`` times the phase the law weighs. The pack's walked ``u_i = 1 - (a_i / b_i)^2`` (its field source record) must be
one number, which every phase is divided by; a pack walked at several g-ratios has no exact read and is refused
(``g_walked_u_not_uniform``).

**A sketch bucket no source hashes into** for a walker is exactly zero; its stored code decodes to the codec's dither
alone, so it is read as zero (the walker's keys and the source count give the buckets, :func:`salted_bucket_sign`).

**The promise.** The pack's ``g_promise`` (rule ``g-promise/1``) lists the promised ``"<gate> | <chi> | <law>"`` cells,
the cells refused per voxel and each law's parameters (``u_mean``, ``u_var``: one per source, in source order). A
(voxel, cell) is served only when the cell is promised and not refused in that voxel; otherwise it is refused by name
(``g_cell_not_promised``, ``g_cell_refused``) and never computed. The cell's gate and chi are the caller's statement of
which promised cell the acquisition is; the reader reads the law's name from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256

import numpy as np

from . import host_dither
from .dither import check_floor
from .weighted_field import (WeightedFieldRefused, decode_group, descriptor, group_columns, group_rows,
                             host_components, salted_bucket_sign, subset_selected)

__all__ = ["LAYOUT_SPEC_SHA256", "PROMISE_RULE", "GRefusal", "GLawVoxels", "law_coefficients", "law_log_terms",
           "two_level", "layout_projections", "replay_g_law_voxels"]

#: The canonical spec digest of the released g-channel layout (8 salted buckets, moments P1..P5, P1 dense).
LAYOUT_SPEC_SHA256 = "c87f172b1ee3fca8a0c3b982da977ae269200d49f23561470bfa46df78a5b46e"
LAYOUT_G = 8
LAYOUT_MOMENT_ORDER = 5
PROMISE_RULE = "g-promise/1"
_U_UNIFORM_RTOL = 1e-9


@dataclass(frozen=True)
class GRefusal:
    """A voxel the read does not serve: its index, the refusal's name and why."""
    voxel: int
    name: str
    message: str


@dataclass(frozen=True)
class GLawVoxels:
    """The g read of one cell per voxel. ``value[v]`` (complex) and ``se[v]`` are the served voxels'; ``refused`` names
    every voxel that is not served, and reading one (``read[v]``) raises its refusal by name."""
    cell: str
    law: str
    coef: np.ndarray
    k2: float
    value: dict
    se: dict
    n_walkers: dict
    n_subset: dict
    refused: tuple = field(default=())

    def __getitem__(self, voxel):
        voxel = int(voxel)
        if voxel in self.value:
            return self.value[voxel]
        for r in self.refused:
            if r.voxel == voxel:
                raise ValueError(f"{r.name}: voxel {voxel}: {r.message}")
        raise KeyError(f"voxel {voxel} was not read")


def _refuse(name, message):
    raise WeightedFieldRefused(name, message)


# ---- the law -----------------------------------------------------------------------------------------------------

def law_coefficients(x, u_mean, u_var):
    """``(coef, k2)``: the least squares of the sources' ``E[u_i]`` on the Legendre polynomials ``P0..P5(x_i)`` and the
    mean over the sources of ``Var[u_i]``."""
    basis = np.polynomial.legendre.legvander(np.asarray(x, np.float64), LAYOUT_MOMENT_ORDER)
    coef = np.linalg.lstsq(basis, np.asarray(u_mean, np.float64), rcond=None)[0]
    return coef, float(np.mean(np.asarray(u_var, np.float64)))


def law_log_terms(M0, P, Q, coef, k2, *, G=LAYOUT_G):
    """``log S_w`` per walker: ``i lead - (k2/2) p2hat - (k2/2)^2 p2hat^2 / G`` with ``lead = coef_0 M0 + sum_m coef_m
    P_m`` over ``P`` ``(n, 5)`` = P1..P5 and ``p2hat = sum_c Q_c^2`` over ``Q`` ``(n, G)``."""
    lead = coef[0] * np.asarray(M0, np.float64) + np.asarray(P, np.float64) @ np.asarray(coef[1:], np.float64)
    p2 = np.sum(np.asarray(Q, np.float64) ** 2, axis=1)
    a = k2 / 2
    return 1j * lead - a * p2 - a ** 2 * p2 ** 2 / G


def two_level(base, log_s, sub):
    """``(S, SE)`` of one voxel: ``base`` ``(N,)`` the first level on every walker, ``log_s`` ``(n,)`` the read on the
    subset walkers, ``sub`` ``(n,)`` their positions in ``base``. ``S = mean(base) + mean(exp(log_s) - base[sub])``;
    ``SE^2 = s_A^2 / N + s_D^2 / n + 2 c_AD / N`` with population variances and the covariance of the two levels."""
    A = np.asarray(base)
    D = np.exp(np.asarray(log_s)) - A[sub]
    N, n = len(A), len(D)
    s_a = np.mean(np.abs(A - A.mean()) ** 2)
    s_d = np.mean(np.abs(D - D.mean()) ** 2)
    As = A[sub]
    c_ad = np.mean(((As - As.mean()) * np.conj(D - D.mean())).real)
    return A.mean() + D.mean(), float(np.sqrt(max(s_a / N + s_d / n + 2 * c_ad / N, 0.0)))


def layout_projections(phases, radii, keys=None):
    """The layout's columns of per-source phases ``phases`` ``(n, sources)`` (the dense oracle of a pack's columns):
    ``(M0, P, Q)`` with ``M0`` the source sum, ``P`` ``(n, 5)`` the moments P1..P5 of the outer ``radii`` and, given the
    walkers' two-word uint32 ``keys``, ``Q`` ``(n, 8)`` the ``salted-hash/1`` sketch (else ``None``)."""
    phases = np.asarray(phases, np.float64)
    b = np.asarray(radii, np.float64)
    x = 2 * (b - b.min()) / (b.max() - b.min()) - 1
    P = phases @ np.polynomial.legendre.legvander(x, LAYOUT_MOMENT_ORDER)[:, 1:]
    Q = None
    if keys is not None:
        buckets, signs = salted_bucket_sign(keys, np.arange(phases.shape[1]), LAYOUT_G)
        Q = np.zeros((phases.shape[0], LAYOUT_G))
        for c in range(LAYOUT_G):
            Q[:, c] = np.sum(np.where(buckets == c, signs * phases, 0.0), axis=1)
    return phases.sum(1), P, Q


# ---- the pack's layout and promise -------------------------------------------------------------------------------

def _layout(meta):
    """The released layout's binding in a pack: ``(outer radii, x, u_walk, thresholds)``, every rule verified."""
    channel = descriptor(meta)
    if channel is None:
        _refuse("g_layout_absent", "the pack carries no weighted field channel")
    columns = group_columns(meta)                                   # the group layout and the sketch rules
    weights = channel["weights"]
    sketch = weights.get("sketch") or {}
    if sketch.get("spec_sha256") != LAYOUT_SPEC_SHA256:
        _refuse("g_layout_not_released", f"the layout's spec sha256 is {sketch.get('spec_sha256')}, the released "
                f"g-channel layout's {LAYOUT_SPEC_SHA256}")
    width = 1 + LAYOUT_G + LAYOUT_MOMENT_ORDER - 1
    expect = {0: (0, True), **{c: (1, False) for c in range(1, width)}}
    groups = channel["groups"]
    if (columns != expect or weights.get("sketch_columns") != list(range(1, 1 + LAYOUT_G))
            or groups[1]["columns"] != list(range(1, width))):
        _refuse("g_layout_not_released", "the columns are not the released layout's: P1 dense in group 0, the 8 sketch "
                "buckets then P2..P5 in the g-subset/1 group 1")
    b, a, x = _source_radii(meta, weights, width)
    fixed = np.polynomial.legendre.legvander(x, LAYOUT_MOMENT_ORDER)[:, 1:]             # the moment columns P1..P5
    _weights_digest(fixed, weights, "the moments of the source record's outer radii")
    u0 = _walked_u(b, a)
    thresholds = groups[1]["selector"]["g-subset/1"]
    return b, x, u0, thresholds


def _source_radii(meta, weights, width):
    """``(outer radii, inner radii, x)`` of the pack's field source record, bound to ``width`` weight columns."""
    source = ((meta.get("compression") or {}).get("channels") or {}).get("susceptibility_grid", {}).get("source") or {}
    if source.get("kind") != "hollow_cylinder" or "outer_radii" not in source or "inner_radii" not in source:
        _refuse("g_source_record", "the pack's field source record (compression.channels.susceptibility_grid.source) "
                "states no hollow-cylinder radii")
    b = np.asarray(source["outer_radii"], np.float64)
    a = np.asarray(source["inner_radii"], np.float64)
    if (b.ndim != 1 or a.shape != b.shape or list(weights["shape"]) != [len(b), width] or not np.isfinite(b).all()
            or b.max() <= b.min()):
        _refuse("g_source_record", f"the field source record's {len(b)} radii do not bind the weights "
                f"{weights['shape']}")
    return b, a, 2 * (b - b.min()) / (b.max() - b.min()) - 1


def _weights_digest(matrix, weights, what):
    """Refuse ``g_weights_digest`` unless ``matrix`` hashes (its two little-endian uint64 dimensions, then its
    little-endian float64 bytes) to the weights record's ``sha256``."""
    matrix = np.ascontiguousarray(matrix, dtype="<f8")
    digest = sha256(np.asarray(matrix.shape, dtype="<u8").tobytes() + matrix.tobytes()).hexdigest()
    if digest != weights.get("sha256"):
        _refuse("g_weights_digest", f"{what} hash to {digest}, the weights record {weights.get('sha256')}")


def _walked_u(b, a):
    """The one walked ``u = 1 - (a / b)^2`` of every source, or the refusal of several."""
    u = 1 - (a / b) ** 2
    u0 = float(u.mean())
    if not np.all(np.abs(u - u0) <= _U_UNIFORM_RTOL * u0):
        _refuse("g_walked_u_not_uniform", f"the sources were walked at u = 1 - g^2 from {u.min():.6g} to "
                f"{u.max():.6g}; a stored column is a sum of each source's phase times its walked u, which no read "
                "per unit u undoes")
    return u0


def _promise(meta):
    promise = meta.get("g_promise")
    if not isinstance(promise, dict):
        _refuse("g_promise_absent", "the pack's certificate states no g_promise")
    if promise.get("rule") != PROMISE_RULE:
        _refuse("g_promise_rule", f"the promise's rule is {promise.get('rule')!r}, this reader reads {PROMISE_RULE!r}")
    cells, refused, laws = promise.get("cells"), promise.get("refused"), promise.get("laws")
    if (not isinstance(cells, list) or not all(isinstance(c, str) for c in cells) or not isinstance(refused, dict)
            or not all(isinstance(v, list) and all(isinstance(c, str) for c in v) for v in refused.values())
            or not isinstance(laws, dict)):
        _refuse("g_promise_rule", "g_promise is not {rule, cells: [str], refused: {voxel: [str]}, laws: {name: {...}}}")
    return promise


def _law(promise, law, n_sources):
    params = promise["laws"].get(law)
    try:
        u_mean = np.asarray(params["u_mean"], np.float64)
        u_var = np.asarray(params["u_var"], np.float64)
    except (TypeError, KeyError, ValueError):
        _refuse("g_law_parameters", f"law {law!r}: the promise states no u_mean and u_var")
    if (u_mean.shape != (n_sources,) or u_var.shape != (n_sources,) or not np.isfinite(u_mean).all()
            or not np.isfinite(u_var).all() or np.any(u_var < 0)):
        _refuse("g_law_parameters", f"law {law!r}: u_mean and u_var are not {n_sources} finite values (u_var >= 0), "
                "one per source")
    return u_mean, u_var


def _cell_law(cell):
    parts = cell.split(" | ") if isinstance(cell, str) else []
    if len(parts) != 3 or not all(p.strip() == p and p for p in parts):
        _refuse("g_cell_malformed", f"a cell is '<gate> | <chi> | <law>'; got {cell!r}")
    return parts[2]


# ---- the read ------------------------------------------------------------------------------------------------------

def _columns_phase(pack, P, waveform, group, u0):
    """``(rows, phases (n, C_g))``: group ``group``'s columns contracted under the gate of ``waveform`` and the field
    resolved in ``P`` (:meth:`~dmipy_replay.replay.replay.ReplayPack._prepare`), summed over the windows the acquisition
    reaches, per unit walked ``u``."""
    from dmipy_analytic.constants import GAMMA
    from . import compression as _cx
    from .field import contract
    gate = waveform.effective_gate if waveform.gate is None else waveform.gate
    gate = np.asarray(gate, np.float64).reshape(-1)[:-1]                       # the readout sample is held over nothing
    psi = rows = None
    for j, (_, t0, T_s) in enumerate(P["windows"]):
        rows, modes = decode_group(pack.arrays, pack.meta, group, window=j)
        g = _cx.cosine_projection(gate.reshape(1, -1, 1), float(waveform.dt), float(T_s), modes.shape[-1],
                                  t0=t0)[0, :, 0]
        term = GAMMA * np.einsum("k,wcik->wci", g, host_components(modes))
        psi = term if psi is None else psi + term
    aniso = P["chi_aniso"] if (P["chi_aniso"] and (P["ch"].get("susceptibility_grid") or {}).get("has_aniso")) else 0.0
    return rows, contract(psi, P["b0_dir"], B0=float(P["B0"]), chi_iso=float(P["chi_iso"]), chi_aniso=aniso) / u0


def _read_inputs(pack, waveform, voxel, n_voxels, tissue, thresholds):
    """``(waveform, voxel, subset rows, subset keys)``: the gate, the start voxels and the stored ``g-subset/1`` rows of
    a g read, each verified (one measurement, no gradient, a susceptibility alone; one integer voxel per walker on the
    walk's grid; every walker in the dense group; the subset the draw of its keys in the voxels given)."""
    waveform = waveform.waveform if hasattr(waveform, "waveform") else waveform
    G = np.asarray(waveform.G, np.float64)
    if G.ndim != 3 or G.shape[0] != 1:
        _refuse("g_read_measurements", f"the g read takes one gate; the sequence has {G.shape[0]} measurements")
    if np.any(G != 0):
        _refuse("g_read_gradient", "the g read is the field term of a gate; this sequence plays a gradient")
    if tissue is None or any(getattr(tissue, k) is not None for k in ("T2", "T1", "rho2", "rho1", "kappa_target")):
        _refuse("g_read_tissue", "the g read takes a tissue's susceptibility alone (no T2, T1, rho2, rho1 or "
                "kappa_target): relaxation and surface weights are not part of its estimator")
    voxel = np.asarray(voxel)
    n_w = pack.n_walkers
    if voxel.shape != (n_w,) or voxel.dtype.kind not in "iu":
        raise ValueError(f"voxel is one integer start voxel per walker, ({n_w},); got {voxel.shape} {voxel.dtype}")
    if len(thresholds) != int(n_voxels):
        _refuse("g_voxel_grid", f"the g-subset/1 group states {len(thresholds)} voxel thresholds, the read "
                f"n_voxels={n_voxels}")
    if np.any(voxel < 0) or np.any(voxel >= n_voxels):
        _refuse("g_walker_off_grid", f"{int(np.sum((voxel < 0) | (voxel >= n_voxels)))} walkers start in no voxel of "
                f"the {n_voxels}")

    channel = descriptor(pack.meta)
    dense_rows = group_rows(pack.arrays, channel, 0)[0]
    if len(dense_rows) != n_w:
        _refuse("weighted_field_tensors", f"the dense group holds {len(dense_rows)} rows for {n_w} walkers")
    sub_rows, _, _, keys = group_rows(pack.arrays, channel, 1)
    if np.any(sub_rows >= n_w) or not np.all(subset_selected(keys, voxel[sub_rows], thresholds)):
        _refuse("g_subset_rows", "the stored subset rows are not the g-subset/1 draw of their keys in the voxels given")
    return waveform, voxel, sub_rows, keys


def _voxel_reads(pack, voxel, sub_rows, serve, base, log_s, refused):
    """The two-level read of every voxel in ``serve``: ``(value, se, n_walkers, n_subset)`` dicts; a voxel with no
    subset walker or unequal spin weights is appended to ``refused`` by name instead."""
    value, se, n_all, n_sub = {}, {}, {}, {}
    w = np.asarray(pack.spin_weights, np.float64)
    for v in serve:
        members = np.flatnonzero(voxel == v)
        in_sub = voxel[sub_rows] == v
        if not in_sub.any():
            refused.append(GRefusal(v, "g_subset_empty", "no walker of the voxel is in the g-subset/1 draw"))
            continue
        if np.any(w[members] != w[members[0]]):
            refused.append(GRefusal(v, "g_weights_not_uniform", "the voxel's walkers carry unequal spin weights, "
                                    "which the two-level mean does not weigh"))
            continue
        sub_local = np.searchsorted(members, sub_rows[in_sub])
        value[v], se[v] = two_level(base[members], log_s[in_sub], sub_local)
        n_all[v], n_sub[v] = int(len(members)), int(in_sub.sum())
    return value, se, n_all, n_sub


def replay_g_law_voxels(pack, waveform, voxel, *, n_voxels, cell, tissue, scanner, orientation=None):
    """The g read of ``cell`` on ``pack`` per voxel: :class:`GLawVoxels`. ``waveform`` a gate (a
    :class:`~dmipy_replay.acquisition.scanner_sequence.ScannerSequence` of one measurement and no gradient), ``voxel``
    ``(n_walkers,)`` the voxel each walker started in (:func:`~dmipy_replay.phantom.partition.start_voxels`),
    ``n_voxels`` the walk's voxel count (the ``g-subset/1`` thresholds'), ``tissue`` its susceptibility (no relaxation
    or surface term: the read is the field term of the gate), ``scanner`` its field, ``orientation`` the pose. The
    read is the module docstring's; a rule it relies on that the pack does not keep is refused by name, raised; a voxel
    the certificate does not serve the cell in is listed in ``refused`` and never computed."""
    from .replay import _dither_attenuation

    law = _cell_law(cell)
    promise = _promise(pack.meta)
    b, x, u0, thresholds = _layout(pack.meta)
    waveform, voxel, sub_rows, keys = _read_inputs(pack, waveform, voxel, n_voxels, tissue, thresholds)
    promised = cell in promise["cells"]
    voxels = sorted(int(v) for v in np.unique(voxel))
    serve, refused = [], []
    for v in voxels:
        if not promised:
            refused.append(GRefusal(v, "g_cell_not_promised", f"the certificate does not promise {cell!r}"))
        elif cell in promise["refused"].get(str(v), ()):
            refused.append(GRefusal(v, "g_cell_refused", f"the certificate refuses {cell!r} in voxel {v}"))
        else:
            serve.append(v)
    coef, k2 = (np.full(LAYOUT_MOMENT_ORDER + 1, np.nan), float("nan"))
    value, se, n_all, n_sub = {}, {}, {}, {}
    if serve:
        u_mean, u_var = _law(promise, law, len(b))
        coef, k2 = law_coefficients(x, u_mean, u_var)
        P = pack._prepare(waveform, tissue=tissue, scanner=scanner, orientation=orientation, compartment=None,
                          read=dict(tol=None, K=None, modes=None))
        if P["B0"] is None:
            _refuse("g_read_no_field", "this tissue and scanner give no field term, so no g-ratio is read")
        with host_dither.serving("ReplayPack.replay_g_law_voxels"):
            M0 = np.asarray(pack._walker_phases(P, waveform), np.float64)[:, 0] / u0
        attenuation = _dither_attenuation(P, waveform, field_scale=coef[0] / u0)
        _, dense = _columns_phase(pack, P, waveform, 0, u0)
        _, sparse = _columns_phase(pack, P, waveform, 1, u0)
        P1 = dense[:, 0]
        Q, Pk = sparse[:, :LAYOUT_G], sparse[:, LAYOUT_G:]
        buckets, _ = salted_bucket_sign(keys, np.arange(len(b)), LAYOUT_G)
        held = (buckets[:, :, None] == np.arange(LAYOUT_G)).any(axis=1)           # a bucket no source hashes into
        Q = np.where(held, Q, 0.0)
        base = np.exp(1j * (coef[0] * M0 + coef[1] * P1))
        log_s = law_log_terms(M0[sub_rows], np.column_stack([P1[sub_rows], Pk]), Q, coef, k2)
        if attenuation is not None:
            A = check_floor(attenuation[:, 0], what="the g read's host field")
            base = base / A
            log_s = log_s - np.log(np.broadcast_to(A, M0.shape)[sub_rows])
        value, se, n_all, n_sub = _voxel_reads(pack, voxel, sub_rows, serve, base, log_s, refused)
    return GLawVoxels(cell=cell, law=law, coef=coef, k2=k2, value=value, se=se, n_walkers=n_all, n_subset=n_sub,
                      refused=tuple(sorted(refused, key=lambda r: r.voxel)))
