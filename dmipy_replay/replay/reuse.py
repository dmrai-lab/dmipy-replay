"""The reuse read: a converted host's sealed lumens (``sealed_pore_reuse/1``) and its sheaths' water
(``myelin_water_reuse/1``), read from ladders of reference packs at the geometry the host was walked at.

**The converted host.** A host whose sealed lumens' walkers were removed (they never leave their lumen, so no other
walker is affected) states ``requires`` and ``meta.reuse``:

* ``pore_ladder``: ``{file, sha256, n_rungs}``, the file (``format`` ``pore_ladder/1``) listing per rung its ``id``,
  ``top_m`` (the walked radius), ``lo_m`` (the served range is ``(lo_m, top_m]``) and its shards ``{file, sha256}``;
* ``field_table``: ``{file, sha256}``, the per-cylinder field table (npz, no pickles; one row per sealed lumen, by
  ``label``): ``centre``, ``a``, ``b``, ``c0`` ``(12,)``, ``c1`` ``(12, 2)``, ``own`` ``(12,)``, ``rest_bound`` ``(2,)``
  and ``chi`` ``(2,)``; with the sheaths filled also ``s_re``, ``s_im`` ``(17,)`` (the neighbours' kernel
  ``S(c + zeta) = sum_n s_n zeta^n``, its channels ``iso_P_xx = -Re S / 2``, ``iso_P_yy = Re S / 2``,
  ``iso_P_xy = Im S / 2``, ``aniso_G_xx = Re S / 12``, ``aniso_G_yy = -Re S / 12``, ``aniso_G_xy = -Im S / 12``) and
  ``rest17`` ``(2,)``;
* ``surface_ladder`` (with ``myelin_water_reuse/1``): ``{file, sha256, n_rungs}``, the file (``format``
  ``surface_ladder/1``) listing per rung ``rung``, ``r_lo_m``, ``r_top_m``, ``walk_r_m``, ``T_s``, ``path`` with its
  ``sha256`` and the rung's ``meta.json`` beside it with its ``meta_sha256`` (:mod:`~dmipy_replay.replay.surface_read`);
* ``rotation_seed``: 16 lowercase hex characters, the first 8 bytes of ``sha256(bytes.fromhex(source manifest sha256) +
  bytes.fromhex(pore ladder sha256) [+ bytes.fromhex(surface ladder sha256)])``, the source manifest's sha256 stated as
  ``meta.provenance.converted_from.source_manifest_sha256``; the reader recomputes it (:func:`pore_rotation_seed`).

``meta.start_pools.pools`` holds a ``sealed_pore_reused`` record per lumen (``label``, ``centre``, ``area`` = pi a^2,
``n`` = 0) and, filled, a ``sheath_water_reused`` record per sheath (``centre``, ``a``, ``b``, ``d_s``, ``d_w``, ``n`` =
0). Every member is verified by its sha256 before it is read.

**A lumen** of radius ``a`` is read from the rung with ``lo < a <= top`` at the scale ``s = a / top``, by the similarity
view ``at_length_scale(s).at_diffusivity(D)`` (its envelope and band checks on), its walkers rotated by the pore's
committed rotation (:func:`rotation_draws`), in its field: the constant ``c0 + own`` and the in-plane gradient ``c1`` of
the outside sources about its centre, contracted at the request's field (:class:`FieldSetting`), on the reader's field
gate (the effective gate, the readout sample and the grid's tail past it held over nothing). The view is read on
its OWN clock, where a rung can be walked shorter than the acquisition's echo (a small lumen at a long echo): the
read is then the walk's prefix, which the field term completes on the full gate -- the user-facing echo guard does
not apply to the view's clock, and the view's own envelope and band checks still run. The rest is bounded by
``rest_bound`` at the table's
stated premises (7 T, ``T`` 0.135 s, ``D`` 2e-9 m^2/s); a read outside them is refused, never served with a bound it
does not have.

**A sheath** ``(a, b, d_s, d_w)`` holds ``N = round((b - a) / d_s)`` lamellae at ``r_k = a + (k + 1/2) (b - a) / N``,
water ``2 pi r_k d_w`` each. Each lamella is read from the surface rung with ``r_lo < r_k <= r_top`` at ``s = r_k /
r_top`` in its field ``w(phi) = A + sum_n (a_n cos n phi + b_n sin n phi)``: the sheath's own field (closed form from
``a``, ``b``) and the neighbours' harmonics ``s_0 .. s_16``, the orders beyond bounded by ``rest17`` (7 T, ``T`` 0.135 s,
``D`` 0.8e-9 m^2/s). A sheath's lamellae share their rung's walkers, so its standard error is formed per walker over
them; it is COMPLEX, ``sqrt((var Re + var Im) / n)``. Each lamella's phase factor has the rung basis' dither
attenuation divided out (:func:`~dmipy_replay.replay.surface_read.basis_attenuation`, refused by name below its floor:
``dither_attenuation_too_strong``).

**The voxel** composes the host walkers' read with the lumen pool and the myelin-water pool by their geometric
shares: the host's area (its seeded area less the reused areas), each lumen's ``pi a^2``, each sheath's water
(:func:`compose_voxel`). Each read is a pure function of the object's radii, its field terms, its rotation and the
sequence (:func:`read_lumens`, :func:`read_sheaths`), so a read under a requested g distribution can call it per
(cylinder, g bin).
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from dmipy_analytic.constants import GAMMA

from .dither import correct
from .features import REUSE_ROUTE, refuse_unsupported_features
from .surface_read import SurfaceRung, file_sha256, surface_phases

SEALED_PORE = "sealed_pore_reuse/1"
MYELIN_WATER = "myelin_water_reuse/1"

#: the field table's channel order (RPK 5.3)
CHANNELS = ("iso_local", "iso_P_xx", "iso_P_yy", "iso_P_xy", "iso_P_xz", "iso_P_yz",
            "aniso_G_xx", "aniso_G_yy", "aniso_G_zz", "aniso_G_xy", "aniso_G_xz", "aniso_G_yz")

#: the premises the table's rest bounds are stated at: the field strength (T), the longest acquisition (s), the slowest
#: diffusivity (m^2/s); ``rest_bound`` (lumens) and ``rest17`` (sheaths)
PORE_REST_PREMISES = dict(B0=7.0, T=0.135, D=2e-9)
SHEATH_REST_PREMISES = dict(B0=7.0, T=0.135, D=0.8e-9)

#: the angular samples a lamella's field is resolved on (more than twice the basis' highest order)
FIELD_SAMPLES = 64

#: the refusals of the reuse read, by name
REFUSALS = {
    "reuse_meta_invalid": "the header's meta.reuse or start pools are not the converted host this reader reads",
    "reuse_member_digest": "a member's sha256 is not the one the header or its ladder states",
    "reuse_member_remote": "the reuse members are read from a local directory in this revision",
    "reuse_ladder_invalid": "a ladder file is not the ladder this reader reads",
    "reuse_rung_invalid": "a rung is not the single sealed cylinder or circle its ladder states",
    "reuse_rung_uncertified": "a rung states no certified err_max",
    "reuse_table_invalid": "the field table is not the per-cylinder table this reader reads",
    "reuse_row_absent": "a reused pool has no row in the field table",
    "pore_rotation_seed": "the header's rotation seed is not the one its members' sha256 give",
    "pore_outside_ladder": "a lumen's radius is outside the pore ladder's served range",
    "lamella_outside_ladder": "a lamella's radius is outside the surface ladder's served range",
    "sheath_gap_grid": "a sheath's gap grid is empty or its spacing invalid",
    "sheath_field_order": "a lamella's field has orders beyond the basis that the table does not bound",
    "reuse_field_invalid": "a field setting that is not B0 > 0, a unit direction and two susceptibilities",
    "reuse_rest_unbounded": "a field read outside the premises the table's rest bound is stated at",
    "reuse_sequence_invalid": "a sequence the reuse read does not take",
    "reuse_compose_invalid": "voxel shares that are not positive finite areas",
    "reuse_rung_above_bound": "a rung's certified err_max is above the bound it states (fidelity.target_floor)",
    "reuse_rung_too_short": "a lumen's view of its rung ends before the echo and the bound on the omitted part exceeds "
                            "the rung's own error cap (fidelity.target_floor)",
    "pore_split_lumen": "a lumen the voxel is read with crosses the voxel's boundary; a split lumen is not read",
    "pore_not_in_voxel": "a lumen the voxel is read with lies outside the voxel",
    "sheath_split": "a sheath the voxel is read with crosses the voxel's boundary; a split sheath is not read",
    "sheath_not_in_voxel": "a sheath the voxel is read with lies outside the voxel",
}


class ReuseRefusal(ValueError):
    """A reuse read refused by name; ``name`` is a key of :data:`REFUSALS`."""

    def __init__(self, name, detail):
        if name not in REFUSALS:
            raise KeyError(name)
        self.name, self.detail = name, detail
        super().__init__(f"{name}: {detail} ({REFUSALS[name]})")

    def __reduce__(self):
        return type(self), (self.name, self.detail)


def _finite(x, what, refusal, *, positive=False):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)) or not math.isfinite(float(x)) \
            or (positive and float(x) <= 0):
        raise ReuseRefusal(refusal, f"{what} = {x!r}: a finite{' positive' if positive else ''} number")
    return float(x)


def _verify(path, sha256):
    if not isinstance(sha256, str) or len(sha256) != 64:
        raise ReuseRefusal("reuse_member_digest", f"{path}: the stated sha256 {sha256!r} is not 64 hex characters")
    got = file_sha256(path)
    if got != sha256.lower():
        raise ReuseRefusal("reuse_member_digest", f"{path}: sha256 {got}, stated {sha256}")


# ---- the field ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class FieldSetting:
    """The request's field: ``B0`` (T), the unit field direction ``b0_dir`` in the host frame (the cylinders along z)
    and the sheath susceptibilities ``chi_iso``, ``chi_aniso`` (the basis convention of the table). Every value is
    stated; a read with no field states ``chi_iso = chi_aniso = 0``."""
    B0: float
    b0_dir: tuple
    chi_iso: float
    chi_aniso: float

    def __post_init__(self):
        _finite(self.B0, "B0", "reuse_field_invalid", positive=True)
        _finite(self.chi_iso, "chi_iso", "reuse_field_invalid")
        _finite(self.chi_aniso, "chi_aniso", "reuse_field_invalid")
        h = np.asarray(self.b0_dir, np.float64)
        if h.shape != (3,) or not np.all(np.isfinite(h)) or abs(float(np.linalg.norm(h)) - 1.0) > 1e-9:
            raise ReuseRefusal("reuse_field_invalid", f"b0_dir = {self.b0_dir!r}: a unit 3-vector")
        object.__setattr__(self, "b0_dir", tuple(float(x) for x in h))

    @property
    def active(self):
        return self.chi_iso != 0.0 or self.chi_aniso != 0.0

    def tesla(self, channels):
        """``dB`` (T) of channel rows ``(..., 12)``: the reader's contraction (:func:`~dmipy_replay.replay.field.contract`)."""
        from .field import contract
        return contract(np.asarray(channels, np.float64), self.b0_dir, B0=self.B0, chi_iso=self.chi_iso,
                        chi_aniso=self.chi_aniso)

    def rest_column(self, chi_columns, premises, *, T_acq, D):
        """The index of the table's rest column covering this field, or None without a field: the first column at or
        above ``|chi_iso + chi_aniso / 6| sin^2 theta B0 / B0_stated`` (theta from the cylinders' axis z). Refused by name
        (``reuse_rest_unbounded``) beyond the last column, or with the acquisition longer or the diffusivity slower than
        the bound's premises."""
        if not self.active:
            return None
        sin2 = 1.0 - self.b0_dir[2] ** 2
        x = abs(self.chi_iso + self.chi_aniso / 6.0) * sin2 * self.B0 / premises["B0"]
        cols = np.asarray(chi_columns, np.float64)
        ok = np.flatnonzero(cols >= x * (1 - 1e-12))
        if not ok.size:
            raise ReuseRefusal("reuse_rest_unbounded", f"|chi_eff| sin^2 theta at {premises['B0']} T is {x:.4g}; the "
                                                       f"table bounds up to {cols.max():.4g}")
        if T_acq > premises["T"] * (1 + 1e-9):
            raise ReuseRefusal("reuse_rest_unbounded", f"the acquisition runs {T_acq:.6g} s; the bound holds to "
                                                       f"{premises['T']} s")
        if D < premises["D"] * (1 - 1e-12):
            raise ReuseRefusal("reuse_rest_unbounded", f"D = {D:.4g} m^2/s; the bound holds from {premises['D']:.4g}")
        return int(ok[0])


def sheath_channels(S):
    """``(..., 12)`` channels of the complex kernel ``S`` of the neighbours' outside field."""
    S = np.asarray(S, np.complex128)
    out = np.zeros(S.shape + (12,))
    out[..., 1] = -S.real / 2
    out[..., 2] = S.real / 2
    out[..., 3] = S.imag / 2
    out[..., 6] = S.real / 12
    out[..., 7] = -S.real / 12
    out[..., 9] = -S.imag / 12
    return out


# ---- the seed and the rotations ----------------------------------------------------------------------------------

def pore_rotation_seed(source_manifest_sha256, pore_ladder_sha256, surface_ladder_sha256=None):
    """The rotation seed: the first 8 bytes of ``sha256`` over the digests' bytes (in that order), as 16 lowercase hex
    characters."""
    parts = [source_manifest_sha256, pore_ladder_sha256] + ([surface_ladder_sha256] if surface_ladder_sha256 else [])
    try:
        raw = b"".join(bytes.fromhex(p) for p in parts)
    except (TypeError, ValueError):
        raise ReuseRefusal("reuse_meta_invalid", f"seed inputs {parts!r}: sha256 hex digests") from None
    if len(raw) != 32 * len(parts):
        raise ReuseRefusal("reuse_meta_invalid", f"seed inputs {parts!r}: sha256 hex digests")
    return hashlib.sha256(raw).digest()[:8].hex()


def rotation_draws(seed, labels):
    """``{label: (theta, mirror)}``: the committed rotation of every reused pool, drawn from ``seed`` (hex; the integer
    ``int.from_bytes(bytes.fromhex(seed), "big")`` seeds numpy's default generator) in label order: every angle
    ``2 pi U``, then every mirror (``-1`` when ``U < 1/2``)."""
    labels = [int(x) for x in labels]
    rng = np.random.default_rng(int.from_bytes(bytes.fromhex(seed), "big"))
    order = np.argsort(np.asarray(labels))
    th = np.empty(len(labels))
    mi = np.empty(len(labels))
    th[order] = rng.random(len(labels)) * 2 * np.pi
    mi[order] = np.where(rng.random(len(labels)) < 0.5, 1.0, -1.0)
    return {lab: (float(th[k]), float(mi[k])) for k, lab in enumerate(labels)}


def rotation_matrix(theta, mirror):
    """``R`` ``(2, 2)``: a pool's in-plane rotation with mirror, the host displacement ``R`` times the reference one
    (``R^T = [[c, -s], [m s, m c]]``)."""
    c, s, m = math.cos(theta), math.sin(theta), float(mirror)
    if m not in (1.0, -1.0):
        raise ReuseRefusal("reuse_meta_invalid", f"mirror = {mirror!r}: +1 or -1")
    return np.array([[c, m * s], [-s, m * c]])


def _rotate_G(G, R):
    """``G`` ``(..., 3)`` (host frame) in the reference frame: ``R^T g`` in-plane, z unchanged."""
    R3 = np.eye(3)
    R3[:2, :2] = R
    return np.asarray(G, np.float64) @ R3


# ---- the sequence ------------------------------------------------------------------------------------------------

def _sequence(waveform):
    from ..acquisition.scanner_sequence import ScannerSequence
    seq = waveform.waveform if hasattr(waveform, "waveform") else waveform
    if not isinstance(seq, ScannerSequence):
        raise ReuseRefusal("reuse_sequence_invalid", f"a ScannerSequence; got {type(seq).__name__}")
    return seq


def field_gate(seq):
    """The reader's field gate on the sequence's grid ``(n_t,)``: the effective gate, its readout sample and
    everything the grid plays past it held over nothing (set to 0 -- nothing after the echo counts); its
    integral is ``gate.sum() dt``. On a grid that ends at its readout this is the last sample alone."""
    g = np.asarray(seq.effective_gate, np.float64).copy()
    g[int(seq.echo_idx):] = 0.0
    return g


def _duration(seq):
    """The acquisition's duration from the walk's start: its readout's time (nothing after the echo counts)."""
    return int(seq.echo_idx) * float(seq.dt)


# ---- the ladders ---------------------------------------------------------------------------------------------------

def _load_json(path, sha256, refusal):
    from .container import loads_header

    _verify(path, sha256)
    try:
        return loads_header(Path(path).read_text())
    except ValueError as exc:
        raise ReuseRefusal(refusal, f"{path}: {exc}") from None


def _contiguous(lo, top, where):
    if np.any(~np.isfinite(lo)) or np.any(lo <= 0) or np.any(top <= lo) or np.any(lo[1:] != top[:-1]):
        raise ReuseRefusal("reuse_ladder_invalid", f"{where}: rungs (lo, top] {list(zip(lo.tolist(), top.tolist()))} "
                                                   "are not contiguous increasing ranges")


class PoreLadder:
    """The pore ladder: per rung its served range ``(lo, top]`` and its shards, each loaded (and verified by its
    sha256) on first use from ``rungs_dir``."""

    def __init__(self, doc, rungs_dir, where):
        try:
            if doc["format"] != "pore_ladder/1":
                raise ReuseRefusal("reuse_ladder_invalid", f"{where}: format {doc['format']!r}, not 'pore_ladder/1'")
            rungs = [dict(id=str(r["id"]), top=_finite(r["top_m"], "top_m", "reuse_ladder_invalid", positive=True),
                          lo=_finite(r["lo_m"], "lo_m", "reuse_ladder_invalid", positive=True),
                          shards=[(str(s["file"]), str(s["sha256"])) for s in r["shards"]]) for r in doc["rungs"]]
        except (KeyError, TypeError) as exc:
            raise ReuseRefusal("reuse_ladder_invalid", f"{where}: {exc!r}") from None
        if not rungs or any(not r["shards"] or any("/" in f or f.startswith(".") for f, _ in r["shards"]) for r in rungs):
            raise ReuseRefusal("reuse_ladder_invalid", f"{where}: a rung with no shard or a shard path that is not a name")
        rungs.sort(key=lambda r: r["top"])
        _contiguous(np.array([r["lo"] for r in rungs]), np.array([r["top"] for r in rungs]), where)
        self.rungs, self.dir, self.where, self._packs = rungs, Path(rungs_dir), where, {}

    @classmethod
    def load(cls, path, sha256, rungs_dir):
        return cls(_load_json(path, sha256, "reuse_ladder_invalid"), rungs_dir, str(path))

    def rung_of(self, a):
        """The index of the rung serving radius ``a`` (``lo < a <= top``); ``pore_outside_ladder`` otherwise."""
        for i, r in enumerate(self.rungs):
            if r["lo"] < a <= r["top"]:
                return i
        raise ReuseRefusal("pore_outside_ladder", f"a = {a:.6g} m; the ladder serves ({self.rungs[0]['lo']:.6g}, "
                                                  f"{self.rungs[-1]['top']:.6g}] m")

    def packs(self, i):
        """The shards of rung ``i`` as :class:`~dmipy_replay.replay.replay.ReplayPack`, each verified by its sha256, its
        single sealed cylinder at the rung's top radius and its certified ``err_max`` checked."""
        if i not in self._packs:
            from .replay import read_rpk
            out = []
            for f, sha in self.rungs[i]["shards"]:
                path = self.dir / f
                _verify(path, sha)
                p = read_rpk(path, allow_uncertified=True)          # a rung's certificate is its err_max, checked below
                out.append(p)
            self._packs[i] = (out,) + _rung_facts(out, self.rungs[i])      # (shards, err_max, centre, cap)
        return self._packs[i]


def _rung_facts(packs, rung):
    """``(err_max, centre_xy, cap)`` of a pore rung's shards: one sealed cylinder of the rung's top radius, one window, each
    shard's certified ``err_max`` within the bound it states, its numerical cap ``fidelity.target_floor`` (the error
    budget the pack was built to, the cap the reader's truncation budget holds every pack to)."""
    errs, centres, caps = [], [], []
    for p in packs:
        fid = p.meta.get("fidelity")
        e, cap = (fid.get("err_max"), fid.get("target_floor")) if isinstance(fid, dict) else (None, None)
        checked = []
        for x, what in ((e, "err_max"), (cap, "target_floor")):
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)) or float(x) < 0 \
                    or (what == "target_floor" and float(x) == 0):
                raise ReuseRefusal("reuse_rung_uncertified", f"{p.source}: fidelity.{what} = {x!r}")
            checked.append(float(x))
        err, floor = checked
        if err > floor:
            raise ReuseRefusal("reuse_rung_above_bound", f"{p.source}: fidelity.err_max {err!r} > its "
                                                         f"fidelity.target_floor {floor!r}")
        errs.append(err)
        caps.append(floor)
        sub = p.meta.get("substrate")
        walls = sub.get("walls") if isinstance(sub, dict) else None
        walls = walls if isinstance(walls, list) else []
        surf = walls[0].get("surface") if len(walls) == 1 and isinstance(walls[0], dict) else None
        if not isinstance(surf, dict) or surf.get("kind") != "cylinder":
            raise ReuseRefusal("reuse_rung_invalid", f"{p.source}: not one cylinder wall")
        inst = surf["instances"] if "instances" in surf else {"centers": [surf.get("center")], "radii": [surf.get("radius")]}
        if not isinstance(inst, dict) or not isinstance(inst.get("radii"), list) or len(inst["radii"]) != 1 \
                or not isinstance(inst.get("centers"), list) or len(inst["centers"]) != 1 or inst["centers"][0] is None \
                or inst["radii"][0] is None:
            raise ReuseRefusal("reuse_rung_invalid", f"{p.source}: not one cylinder instance")
        r = float(inst["radii"][0])
        if abs(r - rung["top"]) > 1e-12 * rung["top"]:
            raise ReuseRefusal("reuse_rung_invalid", f"{p.source}: radius {r!r}, the ladder states top {rung['top']!r}")
        if list(surf.get("axis", ())) != [0.0, 0.0, 1.0]:
            raise ReuseRefusal("reuse_rung_invalid", f"{p.source}: the cylinder's axis is not z")
        if p.windows.get("n") != 1 or p.diffusivity is None:
            raise ReuseRefusal("reuse_rung_invalid", f"{p.source}: one storage window and a stated diffusivity")
        w = np.asarray(p.spin_weights, np.float64)
        if np.any(w != w[0]):
            raise ReuseRefusal("reuse_rung_invalid", f"{p.source}: walkers of unequal weight")
        centres.append(np.asarray(inst["centers"][0], np.float64)[:2])
    if any(np.any(c != centres[0]) for c in centres):
        raise ReuseRefusal("reuse_rung_invalid", f"rung {rung['id']}: shards about different centres")
    return max(errs), centres[0], min(caps)


class SurfaceLadder:
    """The surface ladder: per rung its served range ``(r_lo, r_top]`` and its pack, loaded (and verified by the
    sha256 of ``pack.npz`` and of ``meta.json``) on first use from ``rungs_dir``."""

    def __init__(self, doc, rungs_dir, where):
        try:
            if doc["format"] != "surface_ladder/1":
                raise ReuseRefusal("reuse_ladder_invalid", f"{where}: format {doc['format']!r}, not 'surface_ladder/1'")
            rungs = [dict(rung=int(r["rung"]), lo=_finite(r["r_lo_m"], "r_lo_m", "reuse_ladder_invalid", positive=True),
                          top=_finite(r["r_top_m"], "r_top_m", "reuse_ladder_invalid", positive=True),
                          walk_r=_finite(r["walk_r_m"], "walk_r_m", "reuse_ladder_invalid", positive=True),
                          T=_finite(r["T_s"], "T_s", "reuse_ladder_invalid", positive=True),
                          path=str(r["path"]), sha256=str(r["sha256"]), meta_sha256=str(r["meta_sha256"]))
                     for r in doc["rungs"]]
            n_b = int(doc["basis"]["N_b"])
        except (KeyError, TypeError) as exc:
            raise ReuseRefusal("reuse_ladder_invalid", f"{where}: {exc!r}") from None
        if not rungs or any(r["path"].startswith(("/", ".")) or ".." in r["path"].split("/")
                            or not r["path"].endswith(".npz") or r["walk_r"] != r["top"] for r in rungs):
            raise ReuseRefusal("reuse_ladder_invalid", f"{where}: a rung's path is not relative or its walk radius is "
                                                       "not its top")
        rungs.sort(key=lambda r: r["top"])
        _contiguous(np.array([r["lo"] for r in rungs]), np.array([r["top"] for r in rungs]), where)
        self.rungs, self.dir, self.where, self.n_b, self._packs = rungs, Path(rungs_dir), where, n_b, {}

    @classmethod
    def load(cls, path, sha256, rungs_dir):
        return cls(_load_json(path, sha256, "reuse_ladder_invalid"), rungs_dir, str(path))

    def rung_of(self, r):
        for i, x in enumerate(self.rungs):
            if x["lo"] < r <= x["top"]:
                return i
        raise ReuseRefusal("lamella_outside_ladder", f"r = {r:.6g} m; the ladder serves ({self.rungs[0]['lo']:.6g}, "
                                                     f"{self.rungs[-1]['top']:.6g}] m")

    def pack(self, i):
        if i not in self._packs:
            x = self.rungs[i]
            npz = self.dir / x["path"]
            rung = SurfaceRung.load(npz, npz.with_name("meta.json"), sha256=x["sha256"], meta_sha256=x["meta_sha256"])
            if abs(rung.radius - x["walk_r"]) > 1e-12 * x["walk_r"] or abs(rung.T - x["T"]) > 1e-12 * x["T"] \
                    or rung.order != self.n_b:
                raise ReuseRefusal("reuse_rung_invalid", f"{npz}: radius {rung.radius!r}, T {rung.T!r}, order "
                                                         f"{rung.order}; the ladder states {x['walk_r']!r}, {x['T']!r}, "
                                                         f"{self.n_b}")
            self._packs[i] = rung
        return self._packs[i]

    def release(self, i):
        """Drop rung ``i``'s arrays (a voxel's read holds one rung at a time)."""
        self._packs.pop(i, None)


# ---- the field table -----------------------------------------------------------------------------------------------

class FieldTable:
    """The per-cylinder field table, verified by its sha256; ``sheaths`` requires the sheath columns."""

    LUMEN = {"label": (None,), "centre": (None, 3), "a": (None,), "b": (None,), "c0": (None, 12), "c1": (None, 12, 2),
             "own": (None, 12), "rest_bound": (None, 2)}
    SHEATH = {"s_re": (None, 17), "s_im": (None, 17), "rest17": (None, 2)}

    def __init__(self, path, sha256, *, sheaths):
        _verify(path, sha256)
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        need = dict(self.LUMEN, **(self.SHEATH if sheaths else {}))
        n = arrays["label"].shape[0] if "label" in arrays else -1
        for k, shape in need.items():
            if k not in arrays or arrays[k].shape != (n,) + shape[1:] or (k != "label" and not np.all(np.isfinite(arrays[k]))):
                raise ReuseRefusal("reuse_table_invalid", f"{path}: {k} absent, not finite or not {(n,) + shape[1:]}")
        if "chi" not in arrays or arrays["chi"].shape != (2,) or tuple(str(c) for c in arrays.get("channels", ())) != CHANNELS:
            raise ReuseRefusal("reuse_table_invalid", f"{path}: chi (2,) and the channels {CHANNELS} are required")
        if len(set(arrays["label"].tolist())) != n:
            raise ReuseRefusal("reuse_table_invalid", f"{path}: labels repeat")
        self.arrays, self.path = arrays, str(path)
        self.chi = np.asarray(arrays["chi"], np.float64)
        self._row = {int(l): i for i, l in enumerate(arrays["label"])}
        self._centre = {tuple(c[:2].tolist()): i for i, c in enumerate(arrays["centre"])}

    def row_of_label(self, label):
        if int(label) not in self._row:
            raise ReuseRefusal("reuse_row_absent", f"label {label} in {self.path}")
        return self._row[int(label)]

    def row_of_centre(self, centre):
        key = tuple(float(x) for x in np.asarray(centre, np.float64)[:2])
        if key not in self._centre:
            raise ReuseRefusal("reuse_row_absent", f"centre {key} in {self.path}")
        return self._centre[key]

    def lumen(self, i):
        z = self.arrays
        return dict(a=float(z["a"][i]), b=float(z["b"][i]), c0=z["c0"][i], c1=z["c1"][i], own=z["own"][i],
                    rest_bound=z["rest_bound"][i])

    def sheath(self, i):
        z = self.arrays
        return dict(a=float(z["a"][i]), b=float(z["b"][i]), s=z["s_re"][i] + 1j * z["s_im"][i], rest17=z["rest17"][i])


# ---- the reads -------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ObjectRead:
    """One reused object's read, per measurement: ``value`` (complex), its standard errors (real part, imaginary part,
    complex), its water ``weight``, the rung's certified ``err_max`` (water-weighted over a sheath's lamellae), the
    field rest's bound ``rest`` (0 without a field) and ``dropped`` ``(n_meas,)``, the bound on what the view's walk
    did not reach (:func:`dropped_phase_bound`; exactly 0 where the walk covers the echo, and for a sheath). It has no
    default: a caller that builds a read states it, and every sum carrying ``err_max + rest`` carries it
    (:func:`pool`, :func:`compose_voxel`)."""
    value: np.ndarray
    se_re: np.ndarray
    se_im: np.ndarray
    se: np.ndarray
    weight: float
    err_max: float
    rest: float
    dropped: np.ndarray

    @property
    def bound(self):
        """The object's whole stated error per measurement: ``err_max + rest + dropped``."""
        return self.err_max + self.rest + self.dropped


def _dropped_spans(seq, T_view):
    """The part of the acquisition a view whose walk lasts ``T_view`` (s) does not reach: ``(j, lo, hi)``, per sample
    ``j`` of the sequence's grid (sample ``j`` is held over ``[j dt, (j + 1) dt)``, nothing from the echo sample on) the
    span ``[lo, hi]`` of it after ``T_view``. Empty where the echo is within ``T_view`` (to a relative 1e-12, the
    tolerance of the echo guard, so an echo AT the walk's end never reads as dropped by rounding); a sample the view
    ends inside counts for its part after the view's end alone."""
    dt = float(seq.dt)
    echo = int(seq.echo_idx)
    if echo * dt <= T_view * (1.0 + 1e-12):
        return np.zeros(0, int), np.zeros(0), np.zeros(0)
    j = np.arange(echo)
    lo = np.maximum(j * dt, T_view)
    hi = (j + 1) * dt
    keep = hi > lo
    return j[keep], lo[keep], hi[keep]


def dropped_phase_bound(seq, T_view, *, a, centre_m, D, z2, g_field=0.0):
    """The phase a lumen's read drops where the view of its rung ends at ``T_view`` (s) before the echo, bounded per
    measurement, ``(n_meas,)`` rad (0 exactly where nothing is dropped). With ``G`` the sequence's effective gradient
    (the pulses folded in) and the dropped span ``(T_view, T_echo]``, take the magnitude at each instant. A
    refocusing pulse within a step leaves the magnitude unchanged on both sides.

        p = gamma (a + |c|) int |G_perp| dt  +  gamma a |g1| int |gate| dt  +  gamma int |G_z| sqrt(z2 + 2 D t) dt.

    **The transverse term.** A walker's phase from the gradient is ``gamma int G(t) . x(t) dt``. Its transverse position
    ``x`` is measured from the lumen's CENTRE and the walker stays inside the wall, ``|x_perp| <= a``, so the dropped
    transverse phase is at most ``gamma a int |G_perp| dt``: the RADIUS ``a`` is right, and the diameter ``2 a`` would
    state twice the bound. The diameter bounds the phase of a position taken from a point of the wall, or the phase
    DIFFERENCE of two walkers, which is not what the read refers to: the rung's cylinder is read about its centre.
    Where the rung's cylinder is not centred on the origin of its frame, ``centre_m`` ``(2,)`` (its centre in the
    view's lengths) is added to the radius: the prefix's kept gradient then carries ``gamma c . int_0^T G``, equal in
    size to the dropped moment because the whole sequence is balanced (a net moment is refused by the walker route).
    The field's in-plane gradient ``g1`` (T/m, ``g_field`` its norm) acts as one more gradient over the field gate
    ``gate`` (the constant field term is completed on the full gate; only its position-dependent part is dropped),
    referred to the centre as it is read: ``gamma a |g1| int |gate| dt``.

    **The axial term.** Write the free axial position at time ``t`` as ``z(T_view) + [z(t) - z(T_view)]``.
    The first term contributes the position at the view's end times the remaining gradient moment. Its second
    moment is ``z2 + 2 D T_view``, where ``z2`` is the mean square of the stored start positions. Adding the free
    increments after the view gives ``E[z(t)^2] = z2 + 2 D t``. By Minkowski the rms of the omitted axial phase is at
    most ``gamma int |G_z| sqrt(z2 + 2 D t) dt``. The pointwise transverse and field bounds also bound their L2 norms.
    Adding all three bounds by the triangle inequality gives ``p`` for the rms of the whole omitted phase.

    **From phase to signal.** For omitted phase ``d``, prefix phase ``phi``, and weight ``0 <= W <= 1``,
    ``|E[W exp(i phi) (exp(i d) - 1)]| <= E|d| <= sqrt(E[d^2]) <= p``. The error also cannot exceed 2 since
    ``|exp(i d) - 1| <= 2``. Thus ``min(p, 2)`` is a bound on the read's mean, not on a single walker.
    This function returns ``p`` (:func:`lumen_dropped` applies the cap of 2)."""
    j, lo, hi = _dropped_spans(seq, T_view)
    G = np.asarray(seq.G, np.float64)
    n_meas = G.shape[0]
    if j.size == 0:
        return np.zeros(n_meas)
    active = np.abs(np.asarray(seq.gate_signs, np.float64))[j]
    Gp = np.hypot(G[:, j, 0], G[:, j, 1]) * active
    Gz = np.abs(G[:, j, 2]) * active
    span = hi - lo
    out = GAMMA * (a + float(np.hypot(*np.asarray(centre_m, np.float64)))) * (Gp @ span)
    if g_field != 0.0:
        out = out + GAMMA * a * abs(float(g_field)) * float(active @ span)
    if np.any(Gz != 0.0):
        c = float(z2)
        r_int = ((c + 2.0 * D * hi) ** 1.5 - (c + 2.0 * D * lo) ** 1.5) / (3.0 * D)      # int sqrt(c + 2 D t) dt
        out = out + GAMMA * (Gz @ r_int)
    return out


def _prefix_gradient(seq, T_view):
    """``seq`` with its gradient zeroed from the first sample that starts after ``T_view`` (the same sequence when none
    does, or its gradient there is zero): the gradient the view's walk reads. The band check judges this one."""
    dt = float(seq.dt)
    G = np.asarray(seq.G)
    after = np.arange(G.shape[1]) * dt > T_view * (1.0 + 1e-9)
    if not after.any() or not np.any(G[:, after, :] != 0.0):
        return seq
    G = G.copy()
    G[:, after, :] = 0.0
    return dataclasses.replace(seq, G=G)


def lumen_dropped(seq, T_view, **kw):
    """The stated error of a lumen read whose view ends at ``T_view`` before the echo: ``min(p, 2)`` per measurement
    (:func:`dropped_phase_bound`)."""
    return np.minimum(dropped_phase_bound(seq, T_view, **kw), 2.0)


def completion_exponents(seq, T_view):
    """``(x_chi, x_par)``: the dropped span's integrals of the coherence gate ``chi`` and of its complement (the
    longitudinal gate, ``1 - chi`` over the acquisition's extent), in s. Relaxation and contact accrue at their rates
    over these (``T2`` and ``rho2`` on ``chi``, ``T1`` and ``rho1`` on the complement)."""
    j, lo, hi = _dropped_spans(seq, T_view)
    if j.size == 0:
        return 0.0, 0.0
    chi = np.ones(int(seq.echo_idx)) if seq.chi_perp is None else np.asarray(seq.chi_perp, np.float64).reshape(-1)
    span = hi - lo
    x = float(chi[j] @ span)
    return x, float(span.sum()) - x


def _moments(Z, n):
    """``(mean, var_re, var_im)`` over axis 0 of per-walker sums ``Z`` ``(n_w, n_meas)``."""
    return Z.mean(axis=0), Z.real.var(axis=0), Z.imag.var(axis=0)


def _lumen_tissue(pack, T2, T1, rho2, rho1):
    """The :class:`~dmipy_replay.spec.tissue.Tissue` of a lumen's water on a rung's view (every pool of the pack the
    given ``T2`` / ``T1``), or None where nothing relaxes."""
    if T2 is None and T1 is None and rho2 is None and rho1 is None:
        return None
    from ..spec.tissue import Tissue
    names = [pl["name"] for pl in pack.meta["substrate"]["pools"]]
    return Tissue(T2=None if T2 is None else {n: T2 for n in names}, T1=None if T1 is None else {n: T1 for n in names},
                  rho2=rho2, rho1=rho1)


def read_lumens(ladder, waveform, lumens, *, D, field, T2=None, T1=None, rho2=None, rho1=None):
    """Each lumen's read: ``lumens`` a list of dicts ``a``, ``c0``, ``c1``, ``own``, ``rest_bound``, ``rotation`` (the
    ``(2, 2)`` ``R``), ``chi`` (the table's rest columns); ``D`` the lumen water's diffusivity; ``field`` a
    :class:`FieldSetting`. ``T2`` / ``T1`` (s) and ``rho2`` / ``rho1`` (m/s) are the lumen water's relaxation and its
    wall's relaxivity, ``None`` for none. A list of :class:`ObjectRead`.

    **Where the view ends before the echo.** The view reads the walk's prefix, so what happens after its end is
    COMPLETED or BOUNDED, never dropped without a word. Completed on the full gate, as the constant field term is: the
    relaxation (``exp(-int chi dt / T2 - int (1 - chi) dt / T1)`` over the dropped span, exact) and the contact (the
    wall's mean rate ``2 rho / a`` of a cylinder, over the same gates). For a uniform equilibrium the mean contact
    exponent is ``x = 2 (rho2 int chi dt + rho1 int (1 - chi) dt) / a`` over the omitted span. The completion uses
    ``m = exp(-x)``. The true walker factor ``f`` is in ``[0, 1]`` and Jensen gives ``E[f] >= m``. Thus
    ``E|f - m| <= E[1 - f] + (1 - m) <= 2 (1 - m)``. The prefix weights and phase factors have modulus at most 1,
    so the same bound holds for the mean even when contact and phase are correlated. This error is added to the
    bound from :func:`dropped_phase_bound` and carried as ``ObjectRead.dropped``. Above the rung's error cap,
    ``fidelity.target_floor``, the read raises ``reuse_rung_too_short`` with the view's duration and the echo time.
    The rung's walk length is its header's (``windows.T`` times the number of windows, on the view's clock), to
    a relative 1e-12 against the echo."""
    from .compression import band_projection, read_position_coeffs
    seq = _sequence(waveform)
    D = _finite(D, "D", "reuse_sequence_invalid", positive=True)
    gate = field_gate(seq)
    dt = float(seq.dt)
    I_gate = float(gate.sum()) * dt
    T_acq = _duration(seq)
    n_meas = np.asarray(seq.G_eff).shape[0]
    out = []
    for lum in lumens:
        a = _finite(lum["a"], "a", "reuse_table_invalid", positive=True)
        i = ladder.rung_of(a)
        packs, err_max, c_ref, cap = ladder.packs(i)
        s = a / ladder.rungs[i]["top"]
        R = np.asarray(lum["rotation"], np.float64)
        seq_r = seq if np.array_equal(R, np.eye(2)) else dataclasses.replace(seq, G=_rotate_G(seq.G, R).astype(np.float32))
        col = field.rest_column(lum["chi"], PORE_REST_PREMISES, T_acq=T_acq, D=D)
        g_norm = 0.0
        if col is not None:
            omega = GAMMA * float(field.tesla(np.asarray(lum["c0"]) + np.asarray(lum["own"])))
            g1 = R.T @ np.array([field.tesla(np.asarray(lum["c1"])[:, d]) for d in range(2)])      # T/m, reference frame
            g_norm = float(np.hypot(*g1))
        # The view is read on its own clock, where a rung can be walked shorter than the acquisition's echo (a
        # small lumen at a long echo): the read is then the walk's prefix. The views are built first and what
        # they leave out is bounded before any walker is read.
        views = [p.at_length_scale(s).at_diffusivity(D) for p in packs]
        dropped = np.zeros(n_meas)
        # lab: fallback-ok an explicitly disabled relaxation or contact term contributes no rate.
        rate_T2 = 0.0 if T2 is None else 1.0 / T2
        rate_T1 = 0.0 if T1 is None else 1.0 / T1
        rate_rho2 = 0.0 if rho2 is None else 2.0 * rho2 / a
        rate_rho1 = 0.0 if rho1 is None else 2.0 * rho1 / a
        completions = []
        for v in views:
            T_v = float(v.T_window) * int(v.n_windows)               # the header's walk, on the view's clock
            C0 = read_position_coeffs(v.arrays, axes=(2,), dtype=np.float64)[:, 0, 0]
            phase = lumen_dropped(seq, T_v, a=a, centre_m=s * np.asarray(c_ref), D=D,
                                  z2=float(np.mean(C0 * C0)), g_field=g_norm)
            x_chi, x_par = completion_exponents(seq, T_v)
            wall = rate_rho2 * x_chi + rate_rho1 * x_par
            done = math.exp(-((rate_T2 + rate_rho2) * x_chi + (rate_T1 + rate_rho1) * x_par))
            completions.append((T_v, done))
            bound = phase - 2.0 * math.expm1(-wall)
            if bound.max() > cap:
                raise ReuseRefusal("reuse_rung_too_short", f"rung {ladder.rungs[i]['id']}: the view of a lumen of radius "
                                                           f"{a!r} m walks {T_v!r} s, the echo is at {T_acq!r} s; the "
                                                           f"omitted part is bounded by {float(bound.max()):.4g}, above "
                                                           f"the rung's cap fidelity.target_floor {cap!r}")
            dropped = np.maximum(dropped, bound)
        Z = []
        for p, v, (T_v, done) in zip(packs, views, completions):
            # the user-facing echo guard does not apply to the view's clock; the view's own envelope and band
            # checks still run. A gradient that starts after the view's end is refused by the band check ("the
            # stored path ends there"): the band is judged on the gradient the view reads, the walk's prefix, and
            # the rest is bounded above (``dropped``).
            seq_v = _prefix_gradient(seq_r, T_v)
            if seq_v is not seq_r:
                v._check_band(seq_v, _echo_guard=False)
            wt, ew, phi = v.walker_phases(seq_r, tissue=_lumen_tissue(p, T2, T1, rho2, rho1), _echo_guard=False,
                                          _band_checked=seq_v is not seq_r)
            phi = np.asarray(phi, np.float64)
            if col is not None:
                # the position-dependent part is the walk's prefix: the gate past the view's end is the bounded
                # ``dropped`` (its constant part is completed on the full gate just below)
                gate_v = np.where(np.arange(gate.size) * dt > T_v * (1.0 + 1e-9), 0.0, gate)
                Gc = np.zeros((1, gate.size, 3))
                Gc[0, :, 0], Gc[0, :, 1] = gate_v * g1[0], gate_v * g1[1]
                W = band_projection(Gc, dt, v.T_window, v.K)[0][:, :2]
                C = read_position_coeffs(v.arrays, axes=(0, 1), dtype=np.float64)
                phi_f = GAMMA * np.einsum("wkc,kc->w", C, W) - GAMMA * s * float(g1 @ c_ref) * I_gate + omega * I_gate
                phi = phi + phi_f[:, None]
            signal = np.asarray(ew, np.float64).reshape(-1, 1) * np.exp(1j * phi)
            Z.append(signal if done == 1.0 else signal * done)
        Z = np.concatenate(Z, axis=0)
        n = Z.shape[0]
        m, vr, vi = _moments(Z, n)
        rest = 0.0 if col is None else float(lum["rest_bound"][col])
        out.append(ObjectRead(m, np.sqrt(vr / n), np.sqrt(vi / n), np.sqrt((vr + vi) / n), math.pi * a * a, err_max, rest,
                              dropped))
    return out


def lamellae(a, b, d_s, d_w):
    """A sheath's gap grid: ``(r_k, water_k)``, ``N = round((b - a) / d_s)`` lamellae at ``r_k = a + (k + 1/2) (b - a) / N``
    with water ``2 pi r_k d_w``."""
    a, b = _finite(a, "a", "sheath_gap_grid", positive=True), _finite(b, "b", "sheath_gap_grid", positive=True)
    d_s, d_w = _finite(d_s, "d_s", "sheath_gap_grid", positive=True), _finite(d_w, "d_w", "sheath_gap_grid", positive=True)
    N = int(round((b - a) / d_s))
    if b <= a or N < 1 or d_w > d_s:
        raise ReuseRefusal("sheath_gap_grid", f"a {a!r}, b {b!r}, d_s {d_s!r}, d_w {d_w!r}: N = {N}")
    r = a + (np.arange(N) + 0.5) * (b - a) / N
    return r, 2 * np.pi * r * d_w


def lamella_field(r, a, b, s_n, R, field):
    """``(A, a_n, b_n)`` (rad/s; ``a_n``, ``b_n`` ``(16,)``) of the field on the lamella of radius ``r`` of the sheath
    ``(a, b)`` in the reference frame (angle ``phi`` about the centre, host displacement ``R`` times the reference one):
    the sheath's own field (closed form) and the neighbours' ``S = sum_n s_n zeta^n``, contracted at ``field``."""
    from dmipy_analytic.fields import hollow_cylinder_basis
    if not field.active:
        return 0.0, np.zeros(16), np.zeros(16)
    phi = 2 * np.pi * np.arange(FIELD_SAMPLES) / FIELD_SAMPLES
    host = (R @ np.stack([np.cos(phi), np.sin(phi)])).T * r                                     # (F, 2)
    pts = np.concatenate([host, np.zeros((FIELD_SAMPLES, 1))], axis=1)
    own = hollow_cylinder_basis(pts, np.tile([0.0, 0.0, 1.0], (FIELD_SAMPLES, 1)), np.full(FIELD_SAMPLES, a),
                                np.full(FIELD_SAMPLES, b))
    zeta = host[:, 0] + 1j * host[:, 1]
    S = np.polyval(np.asarray(s_n, np.complex128)[::-1], zeta)
    w = GAMMA * field.tesla(own + sheath_channels(S))
    F = np.fft.rfft(w) / FIELD_SAMPLES
    A = float(F[0].real)
    an, bn = 2 * F[1:17].real, -2 * F[1:17].imag
    n = np.arange(1, 17)
    back = A + np.cos(np.outer(phi, n)) @ an + np.sin(np.outer(phi, n)) @ bn
    if np.max(np.abs(back - w)) > 1e-9 * max(1.0, float(np.max(np.abs(w)))):
        raise ReuseRefusal("sheath_field_order", f"the field on r = {r:.6g} m has orders beyond 16: "
                                                 f"{np.max(np.abs(back - w)):.3g} rad/s unresolved")
    return A, an, bn


def read_sheaths(ladder, waveform, sheaths, *, D, field):
    """Each sheath's read: ``sheaths`` a list of dicts ``a``, ``b``, ``d_s``, ``d_w``, ``s`` (``(17,)`` complex),
    ``rest17``, ``rotation`` (``R``), ``chi`` (the table's rest columns); ``D`` the myelin water's diffusivity. Its
    lamellae's walkers are its rungs' (rotated by ``R``); the sheath's value is their water-weighted mean, its standard
    error per walker over them, complex. A list of :class:`ObjectRead`.

    The surface envelope checks each lamella on its own scaled clock and refuses an active gradient or field gate
    extending past the walk as ``surface_window`` before projecting either. This route has no relaxation or contact
    inputs. Served reads have zero omitted-tail error."""
    seq = _sequence(waveform)
    D = _finite(D, "D", "reuse_sequence_invalid", positive=True)
    gate = field_gate(seq)
    dt = float(seq.dt)
    T_acq = _duration(seq)
    G_eff = np.asarray(seq.G_eff, np.float64)
    n_meas = G_eff.shape[0]
    items: dict[int, list[tuple[int, float, float, float, Any, Any, Any]]] = {}
    meta = []
    for j, sh in enumerate(sheaths):
        r, water = lamellae(sh["a"], sh["b"], sh["d_s"], sh["d_w"])
        R = np.asarray(sh["rotation"], np.float64)
        col = field.rest_column(sh["chi"], SHEATH_REST_PREMISES, T_acq=T_acq, D=D)
        Gr = _rotate_G(G_eff, R)
        for rk, wk in zip(r, water):
            i = ladder.rung_of(rk)
            A, an, bn = lamella_field(rk, sh["a"], sh["b"], sh["s"], R, field)
            items.setdefault(i, []).append((j, wk, rk / ladder.rungs[i]["top"], A, an, bn, Gr))
        meta.append(dict(W=float(water.sum()), rest=0.0 if col is None else float(sh["rest17"][col])))
    num = np.zeros((len(sheaths), n_meas), complex)
    var_re = np.zeros((len(sheaths), n_meas))
    var_im = np.zeros((len(sheaths), n_meas))
    err = np.zeros(len(sheaths))
    for i in sorted(items):
        rung = ladder.pack(i)
        its = items[i]
        owner = np.array([x[0] for x in its])
        wk = np.array([x[1] for x in its])
        for m in range(n_meas):
            ph, att = surface_phases(rung, [(x[6][m], x[2], D, x[3], x[4], x[5]) for x in its], gate, dt,
                                     attenuation=True)
            z = correct(np.exp(1j * ph), att[None, :], what=f"surface rung {i}") * wk[None, :]   # (n_w, L)
            for j in np.unique(owner):
                zj = z[:, owner == j].sum(axis=1)
                num[j, m] += zj.mean()
                var_re[j, m] += zj.real.var() / zj.size
                var_im[j, m] += zj.imag.var() / zj.size
        for j in np.unique(owner):
            err[j] += rung.err_max * wk[owner == j].sum()
        ladder.release(i)
    out = []
    for j, mt in enumerate(meta):
        W = mt["W"]
        out.append(ObjectRead(num[j] / W, np.sqrt(var_re[j]) / W, np.sqrt(var_im[j]) / W,
                              np.sqrt(var_re[j] + var_im[j]) / W, W, float(err[j] / W), mt["rest"],
                              np.zeros(n_meas)))
    return out


# ---- the voxel ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class PoolRead:
    """A pool of reused objects: the water-weighted ``value``, its standard error (the objects share their rungs'
    walkers, so their errors add linearly: a bound, not an estimate), its ``weight`` (total water) and the
    water-weighted ``err_max``, ``rest`` and ``dropped`` (per measurement; the view-end bound, :func:`dropped_phase_bound`)."""
    value: np.ndarray
    se: np.ndarray
    weight: float
    err_max: float
    rest: float
    dropped: np.ndarray
    n_objects: int


def pool(reads):
    """The :class:`PoolRead` of a list of :class:`ObjectRead`."""
    if not reads:
        raise ReuseRefusal("reuse_compose_invalid", "a pool of no object")
    W = sum(r.weight for r in reads)
    return PoolRead(sum(r.weight * r.value for r in reads) / W, sum(r.weight * r.se for r in reads) / W, W,
                    sum(r.weight * r.err_max for r in reads) / W, sum(r.weight * r.rest for r in reads) / W,
                    sum(r.weight * r.dropped for r in reads) / W, len(reads))


@dataclass(frozen=True)
class VoxelRead:
    """A voxel's read: ``value`` and ``se`` (complex SE; the host and the pools independent), ``bound`` the pools'
    share-weighted ``err_max + rest + dropped`` (the host's own certificate is the host read's) at its worst
    measurement, ``bound_by_measurement`` ``(n_meas,)`` the same per measurement (the view-end bound,
    :func:`dropped_phase_bound`, differs between them), and per part (``"host"``, ``"lumen"``, ``"myelin_water"``) its
    ``share``, ``value`` and ``se``."""
    value: np.ndarray
    se: np.ndarray
    bound: float
    bound_by_measurement: np.ndarray
    parts: dict


def compose_voxel(host, host_area, lumens=None, sheaths=None):
    """The voxel's signal from the host walkers' read ``host`` (``(value, se)`` per measurement) at its geometric area
    ``host_area`` (the voxel's seeded area less the reused areas) and the pools ``lumens`` and ``sheaths``
    (:class:`PoolRead` or None), each at its water."""
    parts = {"host": (_finite(host_area, "host_area", "reuse_compose_invalid", positive=True),
                      np.asarray(host[0], np.complex128), np.asarray(host[1], np.float64), 0.0)}
    for name, p in (("lumen", lumens), ("myelin_water", sheaths)):
        if p is not None:
            parts[name] = (_finite(p.weight, f"{name} water", "reuse_compose_invalid", positive=True), p.value, p.se,
                           p.err_max + p.rest + p.dropped)
    total = sum(x[0] for x in parts.values())
    value = sum(x[0] / total * x[1] for x in parts.values())
    se = np.sqrt(sum((x[0] / total * x[2]) ** 2 for x in parts.values()))
    per_m = np.broadcast_to(sum(x[0] / total * x[3] for x in parts.values()), value.shape)
    return VoxelRead(value, se, float(per_m.max()), np.array(per_m), {k: dict(share=x[0] / total, value=x[1], se=x[2]) for k, x in parts.items()})


# ---- the host -----------------------------------------------------------------------------------------------------

class ReuseHost:
    """A converted host's reuse members, checked: ``meta`` its header, ``root`` the local directory its
    ``meta.reuse`` files are relative to, ``pore_rungs`` and ``surface_rungs`` the local directories of the ladders'
    rungs (``surface_rungs`` None for a host without filled sheaths)."""

    def __init__(self, meta, *, root, pore_rungs, surface_rungs, where):
        refuse_unsupported_features(meta, where, route=REUSE_ROUTE)
        requires = meta["requires"] if isinstance(meta.get("requires"), list) else []
        if SEALED_PORE not in requires:
            raise ReuseRefusal("reuse_meta_invalid", f"{where}: requires {requires}: the reuse read reads a host that "
                                                     f"requires {SEALED_PORE}")
        self.myelin = MYELIN_WATER in requires
        try:
            reuse = meta["reuse"]
            pl, ft = reuse["pore_ladder"], reuse["field_table"]
            seed = reuse["rotation_seed"]
            src_sha = meta["provenance"]["converted_from"]["source_manifest_sha256"]
            pools = meta["start_pools"]["pools"]
            sl = reuse["surface_ladder"] if self.myelin else None
        except (KeyError, TypeError) as exc:
            raise ReuseRefusal("reuse_meta_invalid", f"{where}: the header lacks {exc}") from None
        if not self.myelin and "surface_ladder" in reuse:
            raise ReuseRefusal("reuse_meta_invalid", f"{where}: a surface ladder without {MYELIN_WATER}")
        if self.myelin and surface_rungs is None:
            raise ReuseRefusal("reuse_meta_invalid", f"{where}: {MYELIN_WATER} needs the surface rungs' directory")
        root = Path(root)

        def member(rec, name):
            f = rec.get("file") if isinstance(rec, dict) else None
            if not isinstance(f, str) or f.startswith(("/", ".")) or ".." in f.split("/"):
                raise ReuseRefusal("reuse_meta_invalid", f"{where}: {name}.file {f!r}: a path in the host")
            return root / f, rec.get("sha256")

        path, digest = member(pl, "pore_ladder")
        self.pore_ladder = PoreLadder.load(path, digest, pore_rungs)
        if pl.get("n_rungs") != len(self.pore_ladder.rungs):
            raise ReuseRefusal("reuse_meta_invalid", f"{where}: pore_ladder.n_rungs {pl.get('n_rungs')!r}, the file "
                                                     f"lists {len(self.pore_ladder.rungs)}")
        self.surface_ladder = None
        surface_digest = None
        if self.myelin:
            surface_record = sl if isinstance(sl, dict) else {}
            path, digest = member(surface_record, "surface_ladder")
            self.surface_ladder = SurfaceLadder.load(path, digest, surface_rungs)
            if surface_record.get("n_rungs") != len(self.surface_ladder.rungs):
                raise ReuseRefusal("reuse_meta_invalid", f"{where}: surface_ladder.n_rungs {surface_record.get('n_rungs')!r}")
            surface_digest = surface_record["sha256"]
        self.table = FieldTable(*member(ft, "field_table"), sheaths=self.myelin)
        want = pore_rotation_seed(src_sha, pl["sha256"], surface_digest)
        if seed != want:
            raise ReuseRefusal("pore_rotation_seed", f"{where}: the header states {seed!r}; its members give {want!r}")
        self.seed = want
        self.lumens, self.sheaths = {}, {}
        for rec in pools:
            role = rec.get("role") if isinstance(rec, dict) else None
            if role not in ("sealed_pore_reused", "sheath_water_reused"):
                continue
            if role == "sheath_water_reused" and not self.myelin:
                raise ReuseRefusal("reuse_meta_invalid", f"{where}: a sheath_water_reused pool without {MYELIN_WATER}")
            if rec.get("n") != 0:
                raise ReuseRefusal("reuse_meta_invalid", f"{where}: reused pool {rec.get('label')!r} states n = "
                                                         f"{rec.get('n')!r}; its walkers are removed (n = 0)")
            try:
                label, area = int(rec["label"]), float(Fraction(rec["area"]))
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                raise ReuseRefusal("reuse_meta_invalid", f"{where}: pool {rec!r}: label and area (exact)") from None
            if role == "sealed_pore_reused":
                i = self.table.row_of_label(label)
                a = float(self.table.arrays["a"][i])
                if np.any(np.asarray(rec.get("centre"), np.float64)[:2] != self.table.arrays["centre"][i][:2]) \
                        or abs(area - math.pi * a * a) > 1e-9 * area:
                    raise ReuseRefusal("reuse_meta_invalid", f"{where}: lumen {label}: centre or area pi a^2 differs "
                                                             "from the field table's row")
                self.lumens[label] = i
            else:
                i = self.table.row_of_centre(rec.get("centre"))
                try:
                    geo = {k: _finite(rec[k], k, "reuse_meta_invalid", positive=True) for k in ("a", "b", "d_s", "d_w")}
                except KeyError as exc:
                    raise ReuseRefusal("reuse_meta_invalid", f"{where}: sheath {label} lacks {exc}") from None
                if geo["a"] != float(self.table.arrays["a"][i]) or geo["b"] != float(self.table.arrays["b"][i]):
                    raise ReuseRefusal("reuse_meta_invalid", f"{where}: sheath {label}: a, b differ from the table's row")
                self.sheaths[label] = dict(geo, row=i)
        self.rotations = rotation_draws(self.seed, sorted(self.lumens) + sorted(self.sheaths))
        from ..phantom.grid import Grid
        try:
            g = meta["fidelity"]["per_voxel"]["grid"]
            self.grid = Grid.from_meta(g)
        except (KeyError, TypeError, ValueError) as exc:
            raise ReuseRefusal("reuse_meta_invalid", f"{where}: the voxel grid (fidelity.per_voxel.grid): {exc}") from None
        if self.grid.attach != "substrate":
            raise ReuseRefusal("reuse_meta_invalid", f"{where}: the grid is attached to {self.grid.attach!r}; the reuse "
                                                     "read places its pools in the substrate's frame")

    def voxel_box(self, voxel):
        """``((x0, x1), (y0, y1))``: the in-plane extent of voxel ``(i, j, k)`` in the host frame (the grid's origin the
        centre of voxel 0, each voxel one step wide)."""
        ijk = tuple(int(v) for v in voxel)
        if len(ijk) != 3 or any(not 0 <= v < n for v, n in zip(ijk, self.grid.shape)):
            raise ReuseRefusal("reuse_meta_invalid", f"voxel {voxel!r} is not on the grid {tuple(self.grid.shape)}")
        c = np.asarray(self.grid.origin_m, np.float64) + np.asarray(ijk) * np.asarray(self.grid.step_m, np.float64)
        h = 0.5 * np.abs(np.asarray(self.grid.step_m, np.float64))
        return (c[0] - h[0], c[0] + h[0]), (c[1] - h[1], c[1] + h[1])

    def _members(self, voxel, labels, radius_of, split, outside):
        """Refuse (``split``, ``outside``) any pool of ``labels`` whose disc of radius ``radius_of(label)`` about its
        centre is not wholly inside the voxel: membership is whole, never a share of an object."""
        (x0, x1), (y0, y1) = self.voxel_box(voxel)
        for lab in labels:
            cx, cy, r = radius_of(int(lab))
            if cx - r >= x0 and cx + r <= x1 and cy - r >= y0 and cy + r <= y1:
                continue
            if cx + r <= x0 or cx - r >= x1 or cy + r <= y0 or cy - r >= y1:
                raise ReuseRefusal(outside, f"pool {lab} (centre {cx:.6g}, {cy:.6g} m, radius {r:.6g} m) is outside voxel "
                                            f"{tuple(voxel)} [{x0:.6g}, {x1:.6g}] x [{y0:.6g}, {y1:.6g}] m")
            raise ReuseRefusal(split, f"pool {lab} (centre {cx:.6g}, {cy:.6g} m, radius {r:.6g} m) crosses voxel "
                                      f"{tuple(voxel)} [{x0:.6g}, {x1:.6g}] x [{y0:.6g}, {y1:.6g}] m")

    def lumen_specs(self, labels):
        out = []
        for lab in labels:
            if int(lab) not in self.lumens:
                raise ReuseRefusal("reuse_row_absent", f"lumen {lab} is not a sealed_pore_reused pool of the host")
            d = self.table.lumen(self.lumens[int(lab)])
            d.update(rotation=rotation_matrix(*self.rotations[int(lab)]), chi=self.table.chi)
            out.append(d)
        return out

    def sheath_specs(self, labels):
        out = []
        for lab in labels:
            if int(lab) not in self.sheaths:
                raise ReuseRefusal("reuse_row_absent", f"sheath {lab} is not a sheath_water_reused pool of the host")
            g = self.sheaths[int(lab)]
            d = self.table.sheath(g["row"])
            d.update(d_s=g["d_s"], d_w=g["d_w"], rotation=rotation_matrix(*self.rotations[int(lab)]), chi=self.table.chi)
            out.append(d)
        return out

    def read_voxel(self, waveform, host, host_area, *, voxel, lumens, sheaths, D_lumen, D_water, field):
        """Voxel ``voxel`` ``(i, j, k)`` of the host walkers' read ``host`` (``(value, se)``) at ``host_area``, with its
        reused lumens and sheaths (labels): a :class:`VoxelRead`. Each must lie wholly inside the voxel; one that crosses
        its boundary is refused by name (``pore_split_lumen``, ``sheath_split``), as is one outside it, before any read."""
        z = self.table.arrays

        def lumen_disc(lab):
            if lab not in self.lumens:
                raise ReuseRefusal("reuse_row_absent", f"lumen {lab} is not a sealed_pore_reused pool of the host")
            i = self.lumens[lab]
            return float(z["centre"][i][0]), float(z["centre"][i][1]), float(z["a"][i])

        def sheath_disc(lab):
            if lab not in self.sheaths:
                raise ReuseRefusal("reuse_row_absent", f"sheath {lab} is not a sheath_water_reused pool of the host")
            i = self.sheaths[lab]["row"]
            return float(z["centre"][i][0]), float(z["centre"][i][1]), float(self.sheaths[lab]["b"])

        self._members(voxel, lumens, lumen_disc, "pore_split_lumen", "pore_not_in_voxel")
        self._members(voxel, sheaths, sheath_disc, "sheath_split", "sheath_not_in_voxel")
        lp = pool(read_lumens(self.pore_ladder, waveform, self.lumen_specs(lumens), D=D_lumen, field=field)) \
            if lumens else None
        sp = None
        if sheaths:
            if not self.myelin:
                raise ReuseRefusal("reuse_meta_invalid", f"sheaths read on a host without {MYELIN_WATER}")
            sp = pool(read_sheaths(self.surface_ladder, waveform, self.sheath_specs(sheaths), D=D_water, field=field))
        return compose_voxel(host, host_area, lp, sp)


def open_reuse(uri, *, pore_rungs, surface_rungs, allow_uncertified=False):
    """A converted host's columnar layout at the local directory ``uri``, opened on the reuse route, and its
    :class:`ReuseHost`: ``(layout, host)``. The host walkers are read from ``layout`` as from any layout."""
    from .columnar import open_columnar
    from .hub import is_hub_uri
    if is_hub_uri(uri):
        raise ReuseRefusal("reuse_member_remote", f"{uri}: give the host's local directory")
    lay = open_columnar(uri, allow_uncertified=allow_uncertified, route=REUSE_ROUTE)
    return lay, ReuseHost(lay.meta, root=uri, pore_rungs=pore_rungs, surface_rungs=surface_rungs, where=str(uri))


__all__ = ["CHANNELS", "FIELD_SAMPLES", "MYELIN_WATER", "PORE_REST_PREMISES", "REFUSALS", "SEALED_PORE",
           "SHEATH_REST_PREMISES", "FieldSetting", "FieldTable", "ObjectRead", "PoolRead", "PoreLadder", "ReuseHost",
           "ReuseRefusal", "SurfaceLadder", "VoxelRead", "compose_voxel", "field_gate", "lamella_field", "lamellae",
           "open_reuse", "pool", "pore_rotation_seed", "read_lumens", "read_sheaths", "rotation_draws",
           "rotation_matrix", "sheath_channels"]
