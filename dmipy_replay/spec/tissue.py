"""`Tissue`: the material a replay applies to a pack -- T2 and T1 per pool, the walls' surface relaxivity, the
bulk diffusivity, the field source's susceptibility. A pack carries channels and its substrate spec, never these
numbers; `ReplayPack.nominal` (:meth:`Tissue.from_spec`) reads the spec's NOMINAL values when the caller asks
for them, explicitly. The scanner's field is not tissue and is the replay's ``scanner=``; the field's direction
is the pose's (``orientation=``).
"""
import dataclasses
import functools
from dataclasses import dataclass
from typing import Any, NoReturn, Optional

import numpy as np


PER_POOL = ("T2", "T1")
KNOBS = ("T2", "T1", "rho2", "rho1", "D", "kappa", "kappa_target", "chi_iso", "chi_aniso")


def _check_time(what, v):
    """``v`` as a relaxation time in seconds: positive, ``inf`` for no decay; ``0`` is refused since the kernels
    read a rate and a zero time is not "no decay in this pool"."""
    if isinstance(v, bool) or np.ndim(v) != 0:
        raise TypeError(f"{what} is a time in seconds; got {v!r}")
    v = float(v)
    if not v > 0.0:
        raise ValueError(f"{what} is a relaxation time in seconds and must be positive; got {v!r}. "
                         f"No decay in a pool is float('inf'), never 0")
    return v


def _check_per_pool(what, v):
    """``T2`` / ``T1`` as given: ``None``, one positive number (a closed form's one pool) or a ``{pool name:
    seconds}`` mapping (a pack's pools). A list by pool id is the ``.rph`` file form, resolved through the pack's
    spec by :class:`~dmipy_replay.phantom.PackSubstrate`, and is refused here."""
    if v is None:
        return None
    if isinstance(v, dict):
        out = {}
        for k, t in v.items():
            if not isinstance(k, str):
                raise TypeError(f"{what} maps pool NAMES to seconds; got the key {k!r}")
            out[k] = _check_time(f"{what}[{k!r}]", t)
        return out
    if isinstance(v, (list, tuple)) or np.ndim(v) != 0:
        raise TypeError(f"{what} is {{pool name: seconds}} on a pack, or one number on a closed form; a list by "
                        f"pool id is the .rph file form and is read through PackSubstrate, not given here (got {v!r})")
    return _check_time(what, v)


@dataclass(frozen=True)
class Tissue:
    """The physical values of a material. Every field is optional: a value that is ``None`` switches its tier off.

    * ``T2`` / ``T1`` (s): on a pack, a ``{pool name: seconds}`` mapping over EVERY pool of the pack's embedded
      spec (the replay refuses a missing pool, an unknown name, a scalar or a list); ``float("inf")`` is no decay
      in that pool, and ``0`` is refused. On a closed form (one unnamed pool) one number.
    * ``rho2`` (m/s): the walls' TRANSVERSE surface relaxivity (C2), gated by the acquisition's coherence
      (``chi_perp``: on while the magnetisation is transverse) and scaled by ``D``.
    * ``rho1`` (m/s): the walls' LONGITUDINAL surface relaxivity (C2), gated by the complement
      (``chi_parallel = active - chi_perp``: on while the magnetisation is stored along B0, e.g. a stimulated
      echo's mixing time) and scaled by ``D``. The replay equation's contact channel is then ``rho2 * chi_perp +
      rho1 * chi_parallel`` against the same boundary local time ``rho2`` already reads -- no new walk, exactly
      as ``T1`` is a second gate beside ``T2`` on the occupancy (C1).
    * ``D`` (m^2/s): the bulk diffusivity -- the walk's recorded value unless given, for a pack; a closed form's
      diffusion coefficient. Given on a pack, the pack is READ at that diffusivity
      (:meth:`~dmipy_replay.replay.ReplayPack.at_diffusivity`): the block and the window divided by ``a = D / D_walk``,
      every channel following in its own space, which is what a change of temperature does, and the envelope moved by
      ``a`` (its band and ``G_max`` times ``a``; a slower view's ``chi_max`` too).
    * ``kappa`` (m/s): the walls' permeability the pack is READ at (:meth:`~dmipy_replay.replay.ReplayPack.at_permeability`).
      A walk realised one ratio ``kappa / D``, and the same path is the walk at ``(a D, a kappa)`` for any
      ``a > 0``: stating ``kappa`` picks ``a``, stating ``D`` too must agree, and a pair off the walk's line is
      refused. One walk serves every setting on its line, a slower one within ``a`` times its band.
    * ``kappa_target`` (m/s): the walls' permeability a PERMEABLE REFERENCE pack is read at by likelihood weights
      (:meth:`~dmipy_replay.replay.replay.ReplayPack.replay_weighted`), with the pack's weight column: a number, one
      per object ``(n_objects,)``, or a (band x object) table ``(n_bands, n_objects)``, each >= 0 and finite. It is not
      ``kappa``: that one rescales the walk along its ``kappa / D`` line (a view), this one reweights the stored paths
      to another permeability at the same ``D``; a plain ``replay`` given a ``kappa_target`` refuses it.
    * ``chi_iso`` / ``chi_aniso``: the field source's susceptibility (C3), evaluated at the scanner's field.
    """
    T2: Optional[object] = None
    T1: Optional[object] = None
    rho2: Optional[float] = None
    rho1: Optional[float] = None
    D: Optional[float] = None
    kappa: Optional[float] = None
    kappa_target: Optional[object] = None
    chi_iso: Optional[float] = None
    chi_aniso: float = 0.0

    def __post_init__(self):
        for k in PER_POOL:
            object.__setattr__(self, k, _check_per_pool(k, getattr(self, k)))
        if self.kappa_target is not None:
            kt = np.asarray(self.kappa_target, np.float64)
            if kt.ndim > 2 or kt.size == 0 or not np.all(np.isfinite(kt)) or np.any(kt < 0):
                raise ValueError(f"kappa_target is a finite permeability >= 0 (m/s): a number, one per object or a "
                                 f"(band x object) table; got {self.kappa_target!r}")
            object.__setattr__(self, "kappa_target", float(kt) if kt.ndim == 0 else
                               tuple(tuple(r) for r in kt.tolist()) if kt.ndim == 2 else tuple(kt.tolist()))   # hashable, like the rest

    @classmethod
    def from_spec(cls, spec, **overrides):
        """The spec's nominal values: pool T2 / T1 by pool name (the pools that declare one; ``None`` when none
        does, so a spec that declares a T2 in some pools gives a mapping the replay refuses by naming the rest),
        the walls' common TRANSVERSE relaxivity, the field-source pool's susceptibility. Walls with different
        relaxivities leave ``rho2`` None: give it. The spec carries no longitudinal (``rho1``) nominal -- a
        wall states one relaxivity, baked into the forward walk's transverse channel (#574) -- so ``rho1`` is
        always ``None`` here; give it explicitly as an override. Any keyword overrides."""
        pools = sorted(spec.pools, key=lambda p: p.id)
        T2 = {p.name: p.T2 for p in pools if p.T2 is not None} or None
        T1 = {p.name: p.T1 for p in pools if p.T1 is not None} or None
        rhos = {r for w in spec.walls for r in (w.surface_relaxivity.inside, w.surface_relaxivity.outside) if r > 0}
        rhos |= ({spec.domain.surface_relaxivity} if spec.domain.surface_relaxivity else set())
        src = spec.field_source_pools
        kw = dict(T2=T2, T1=T1, rho2=(rhos.pop() if len(rhos) == 1 else None),
                  chi_iso=(src[0].susceptibility.chi_iso if src else None),
                  chi_aniso=(0.0 if not src or src[0].susceptibility.chi_aniso is None else src[0].susceptibility.chi_aniso))   # a source that states no anisotropy is isotropic
        kw.update(overrides)
        return cls(**kw)

    def replace(self, **changes):
        """This tissue with some values changed. A per-pool mapping merges pool by pool onto the one held, so
        ``pack.nominal.replace(T2={"intra": 0.08})`` changes one pool and keeps the others."""
        for k in PER_POOL:
            new, old = changes.get(k), getattr(self, k)
            if isinstance(new, dict) and isinstance(old, dict):
                changes[k] = {**old, **new}
        return dataclasses.replace(self, **changes)

    @property
    def relaxes(self):
        """Whether a bulk relaxation time is declared (the tier that a readout at an echo time applies)."""
        return self.T2 is not None or self.T1 is not None

    def to_meta(self, spec=None):
        """The declared values as a JSON-ready dict, only what is set. With the pack's ``spec`` (a
        :class:`~dmipy_replay.phantom.PackSubstrate` writing a ``.rph``), a per-pool mapping is written in the file
        form: a list by pool id, one entry per spec pool, ``null`` for no decay (RPH.md 3.2); a missing or unknown
        pool is refused. Without a spec (a study's record) the mapping is written by name, ``null`` for ``inf``."""
        out = {}
        for k in KNOBS:
            v = getattr(self, k)
            if v is None or (k == "chi_aniso" and v == 0.0):
                continue
            if k in PER_POOL and isinstance(v, dict):
                if spec is not None:
                    v = [None if np.isinf(t) else float(t) for t in _by_pool_id(spec, v, k)]
                else:
                    v = {name: (None if np.isinf(t) else float(t)) for name, t in v.items()}
            elif k in PER_POOL and spec is not None:
                raise ValueError(f"{k} on a pack is {{pool name: seconds}} over the pack's pools "
                                 f"{[p.name for p in spec.pools]}; got the one number {v!r}")
            elif k == "kappa_target":
                v = np.asarray(v, np.float64).tolist()
            else:
                v = float(v)
            out[k] = v
        return out

    @classmethod
    def from_meta(cls, meta, spec=None):
        """A tissue back from :meth:`to_meta`; ``None`` for an empty or absent entry. With the pack's ``spec`` the
        per-pool values MUST be the file form, a list by pool id of the spec's length (``null`` for no decay),
        and come back as the mapping by name; a dict, a scalar or a list of another length is refused. Without
        a spec a list is refused (it needs the pack to be read) and a mapping or a number is taken as given.

        An entry naming a key outside :data:`KNOBS` is refused, naming both the key and what is accepted:
        there is no migration or version-gated acceptance of any other spelling."""
        m = dict(meta or {})
        unknown = set(m) - set(KNOBS)
        if unknown:
            raise ValueError(f"a tissue entry declares {sorted(unknown)}; it takes {', '.join(KNOBS)}")
        for k in PER_POOL:
            v = m.get(k)
            if v is None:
                continue
            if spec is not None:
                if not isinstance(v, list):
                    raise ValueError(f"a .rph substrate's {k} is a list by pool id, one entry per pool of the pack's "
                                     f"spec ({len(spec.pools)}), null for no decay (RPH.md 3.2); got {v!r}")
                pools = sorted(spec.pools, key=lambda p: p.id)
                if len(v) != len(pools):
                    raise ValueError(f"a .rph substrate's {k} lists {len(v)} value(s) and the pack's spec has "
                                     f"{len(pools)} pools {[p.name for p in pools]}: one entry per pool, by id")
                m[k] = {p.name: (np.inf if t is None else t) for p, t in zip(pools, v)}
            elif isinstance(v, list):
                raise ValueError(f"{k} is a list by pool id, the .rph file form, which only the pack's spec can read; "
                                 f"read it through PackSubstrate, or give {{pool name: seconds}}")
            elif isinstance(v, dict):
                m[k] = {name: (np.inf if t is None else t) for name, t in v.items()}
        return cls(**m) if m else None


def _by_pool_id(spec, values, what):
    """A ``{pool name: value}`` mapping as the list by pool id over EVERY pool of ``spec``: an unknown name or a
    missing pool is refused, naming it. The one resolver of a per-pool value on a pack."""
    pools = sorted(spec.pools, key=lambda p: p.id)
    names = [p.name for p in pools]
    unknown = sorted(set(values) - set(names))
    if unknown:
        raise ValueError(f"{what} names the pool(s) {unknown}, which the pack's spec does not have; its pools are {names}")
    missing = [n for n in names if n not in values]
    if missing:
        raise ValueError(f"{what} gives no value for the pool(s) {missing}; on a pack it covers every pool of the "
                         f"embedded spec {names} (float('inf') for no decay in a pool). A pool the walk never "
                         f"seeds still takes one, since the mapping is judged on the spec, not on the walkers")
    return [values[n] for n in names]


# ---- the solver's tissue dictionary: one tissue for the walk and for a solver (dmipy_analytic.substrate) ---------------------
_DICT_KEYS = {"D", "T1", "T2", "susceptibility", "surface_relaxivity", "nominal_field_T", "pools", "walls"}
_OWN_KEYS = {"pools": {"D", "T1", "T2", "susceptibility"}, "walls": {"surface_relaxivity", "permeability"}}
_SIDES = ("inside", "outside")
_DIRECTIONS = ("in_to_out", "out_to_in")
SAME_VALUE = 1e-6             # two values are the same within this relative difference: a file's single-precision
                              # 3.000000026e-9 is the 3e-9 a person writes, a column's unit conversion is the m/s it came from


def _refuse(key, reason) -> NoReturn:
    raise ValueError(f"{key}: {reason}")


def _number(x, key, *, positive=False, nonnegative=False):
    """The solver's own checks and texts, so one tissue is refused by one sentence on both sides."""
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)) or not np.isfinite(x):
        _refuse(key, f"a finite number is wanted, not {x!r}")
    if positive and not x > 0:
        _refuse(key, f"a positive number is wanted, not {x!r}")
    if nonnegative and not x >= 0:
        _refuse(key, f"a non-negative number is wanted, not {x!r}")
    return float(x)


def _same(a, b):
    """Whether two numbers are the same value within :data:`SAME_VALUE` (zero only equals zero)."""
    return abs(float(a) - float(b)) <= SAME_VALUE * abs(float(b))


def _only(d, allowed, key, what):
    if not isinstance(d, dict):
        _refuse(key, f"an object is wanted, not {type(d).__name__}")
    unknown = sorted(set(d) - allowed)
    if unknown:
        _refuse(f"{key}.{unknown[0]}", f"a key this reader does not know ({what}; known: {sorted(allowed)})")


def _values(d, key):
    """One level of the dictionary as validated numbers (a relaxivity as ``{"inside", "outside"}``)."""
    out = {}
    for name, v in d.items():
        if name in ("D", "T1", "T2"):
            out[name] = _number(v, f"{key}.{name}", positive=True)
        elif name == "susceptibility":
            _only(v, {"chi_iso", "chi_aniso"}, f"{key}.{name}", "susceptibility of tissue")
            out[name] = {n: _number(x, f"{key}.{name}.{n}") for n, x in v.items()}
        elif name == "permeability":
            if isinstance(v, dict):
                _only(v, set(_DIRECTIONS), f"{key}.{name}", "directional values")
                for s in _DIRECTIONS:
                    if s not in v:
                        _refuse(f"{key}.{name}.{s}", "the file leaves out a value that is required")
                out[name] = {s: _number(v[s], f"{key}.{name}.{s}", nonnegative=True) for s in _DIRECTIONS}
            else:
                if isinstance(v, (list, tuple)) and len(v) == 2:
                    _refuse(f"{key}.{name}", "a pair is written as {in_to_out, out_to_in}")
                r = _number(v, f"{key}.{name}", nonnegative=True)
                out[name] = {s: r for s in _DIRECTIONS}
        elif name == "surface_relaxivity":
            if isinstance(v, dict):
                _only(v, set(_SIDES), f"{key}.{name}", "sided values")
                for s in _SIDES:
                    if s not in v:
                        _refuse(f"{key}.{name}.{s}", "the file leaves out a value that is required")
                out[name] = {s: _number(v[s], f"{key}.{name}.{s}", nonnegative=True) for s in _SIDES}
            else:
                r = _number(v, f"{key}.{name}", nonnegative=True)
                out[name] = {s: r for s in _SIDES}
    return out


def _permeability_table_summary(table):
    """Summarize the values across all instances and time rows, in m/s, for each crossing direction."""
    summary = {}
    for direction in _DIRECTIONS:
        values = np.asarray(getattr(table, direction), dtype=float)
        summary[direction] = dict(count=int(values.size), lowest=float(values.min()),
                                  median=float(np.median(values)), highest=float(values.max()))
    return {"table": summary}


def tissue_from_dictionary(spec, doc, *, scanner=None, walk_D=None, other_permeability=None, walked_permeabilities=None):
    """The solver's tissue dictionary (``dmipy_analytic.substrate``: ``D``, ``T1``, ``T2``, ``surface_relaxivity``,
    ``susceptibility``, ``nominal_field_T``, ``pools``, ``walls``, the file's own names) translated into this reader's
    settings, against the pack's substrate ``spec``: ``(tissue, scanner, overrides)``.

    The spec's nominal values (:meth:`Tissue.from_spec`) are the file's; the dictionary overrides them as it does in the
    solver, and ``overrides`` lists what it replaced, in the solver's form and order (``Substrate.overrides``). No value is
    computed: ``T1`` / ``T2`` go to the pools, a relaxivity to ``rho2``, ``chi`` to the field source, ``nominal_field_T`` to the
    scanner's field (its direction stays the scanner's). What the walk fixed -- ``D`` -- is refused unless equal to the
    pool's own (``walk_D`` for a pool whose spec leaves it open) within ``SAME_VALUE``; one ``D`` for all pools passes by a pool the
    walk held still (``D = 0``). The contact channel carries ONE relaxivity for every wall
    face, so unequal faces are refused. A name the spec lacks, an unknown key, a value beyond ``spec.limits``, and a field
    given by both ``nominal_field_T`` and ``scanner`` (unless equal) are refused, by the solver's key.

    A wall's ``permeability`` (m/s; one number, or ``{"in_to_out", "out_to_in"}``) is the walked pair unless the read can serve
    another: a read gives ``other_permeability``, a function called only when the dictionary asks for a permeability, returning
    ``(lowest, highest)`` (m/s), the targets the pack's weights hold, or the sentence saying why it holds none. Where it can,
    one number for every permeable wall (the walls not named keep their walked value, which must be that number) becomes
    ``kappa_target``, within the range and within ``limits.wall_exchange_time_s``; where it cannot, a permeability is
    refused unless it is the walked pair. A closed wall is never made to leak. A wall with a permeability table
    keeps its file values, summarized by direction in ``overrides``, and refuses a dictionary permeability.
    A pack walked at SEVERAL permeabilities (its weights reach the targets between them) has no walked pair: a read without weights
    averages over them, and the one number its file states is a reference. Such a read gives ``walked_permeabilities``, a function
    called only when the dictionary asks for a permeability, returning ``(lowest, highest)`` (m/s) walked, the sentence saying why
    they are not known, or ``None`` for a pack walked at one; but for ``None``, every permeability of a wall that leaks is then refused, the file's own number too.
    A weighted target for another wall cannot move a permeable table wall."""
    _only(doc, _DICT_KEYS, "tissue", "tissue")
    top = _values({k: v for k, v in doc.items() if k not in ("pools", "walls", "nominal_field_T")}, "tissue")
    own: dict[str, dict] = {"pools": {}, "walls": {}}
    walls = {w.name: w for w in spec.walls}
    for group, known in (("pools", {p.name for p in spec.pools}), ("walls", set(walls))):
        if group in doc and not isinstance(doc[group], dict):
            _refuse(f"tissue.{group}", "an object by name is wanted")
        for name, d in doc.get(group, {}).items():
            _only(d, _OWN_KEYS[group], f"tissue.{group}.{name}", "tissue")
            if group == "walls" and name in walls and "permeability" in d:
                table = walls[name].permeability_table
                if table is not None:
                    _refuse(f"tissue.walls.{name}.permeability", "this file holds one value per cylinder "
                            f"in a permeability table (m/s): {_permeability_table_summary(table)['table']}")
            own[group][name] = _values(d, f"tissue.{group}.{name}")
            if name not in known:
                _refuse(f"tissue.{group}.{name}", f"the pack's substrate has no {group[:-1]} of this name")
    sources = [p for p in spec.pools if p.susceptibility is not None]
    if any("susceptibility" in d for d in (top, *own["pools"].values())) and not sources:
        _refuse("tissue.susceptibility", "the pack's substrate has no pool that is a field source")
    for name, d in own["pools"].items():
        if "susceptibility" in d and spec.pool(name).susceptibility is None:
            _refuse(f"tissue.pools.{name}.susceptibility", "this pool is not a field source")
    base = Tissue.from_spec(spec)
    overrides: list = []
    times: dict[str, dict] = {"T1": {}, "T2": {}}
    chi: dict[str, dict] = {}

    def resolve(key, name, file_value, layers):
        for source, d in layers:
            if name in d:
                overrides.append({"key": key, "file": file_value, "tissue": dict(d[name]) if isinstance(d[name], dict) else d[name], "from": source})
                return d[name]
        return None
    for p in spec.pools:
        mine = (f"tissue.pools.{p.name}", own["pools"].get(p.name, {}))
        layers = [mine] + ([("tissue", top)] if p.water_fraction is not None else [])      # the top level: pools with a volume
        for n in ("D", "T1", "T2"):
            stuck = n == "D" and p.D == 0                    # one D for all is for the water that moves
            v = resolve(f"pools[{p.id}] {p.name!r}.{n}", n, getattr(p, n), layers[:1] if stuck else layers)
            if v is None:
                continue
            if n == "D":
                fixed = walk_D if p.D is None else p.D
                if fixed is None or not _same(v, fixed):
                    where = "tissue.D" if n not in mine[1] else f"{mine[0]}.D"
                    _refuse(where, f"the walk fixed the diffusivity of pool {p.name!r} at {fixed!r} m^2/s, not {v!r}")
            else:
                times[n][p.name] = v
        if p.susceptibility is not None:
            kept = {}
            for n in ("chi_iso", "chi_aniso"):
                kept[n] = getattr(p.susceptibility, n)
                v = resolve(f"pools[{p.id}] {p.name!r}.susceptibility.{n}", n, kept[n],
                            [(s, {n: d["susceptibility"][n]}) for s, d in (mine, ("tissue", top)) if n in d.get("susceptibility", {})])
                kept[n] = kept[n] if v is None else v
            chi[p.name] = kept
    faces = []
    asked: dict[int, tuple] = {}
    for i, w in enumerate(spec.walls):
        mine = own["walls"].get(w.name, {})
        file_rho = {s: float(getattr(w.surface_relaxivity, s)) for s in _SIDES}
        v = resolve(f"walls[{i}] {w.name!r}.surface_relaxivity", "surface_relaxivity", dict(file_rho),
                    [(f"tissue.walls.{w.name}", mine), ("tissue", top)])
        rho = file_rho if v is None else dict(v)
        faces += [(f"walls[{i}] {w.name!r}.surface_relaxivity.{s}", rho[s]) for s in _SIDES]
        cap = None if spec.limits is None else spec.limits.max_surface_relaxivity_m_per_s
        if cap is not None and max(rho.values()) > 0:
            own_cap: float | None = cap.get(w.name) if isinstance(cap, dict) else cap
            if own_cap is None:
                _refuse(f"walls[{i}] {w.name!r}.surface_relaxivity", "limits.max_surface_relaxivity_m_per_s has no entry for this wall")
            if max(rho.values()) > own_cap:
                _refuse(f"walls[{i}] {w.name!r}.surface_relaxivity", f"{max(rho.values())!r} m/s is above the limit of {own_cap!r} m/s")
        if "permeability" in mine:
            walked = {d: float(getattr(w.permeability, d)) for d in _DIRECTIONS}
            if not any(walked.values()) and any(mine["permeability"].values()):
                _refuse(f"tissue.walls.{w.name}.permeability", "this wall is closed in the pack's substrate, and a read does not "
                                                                  "make a closed wall leak")
            overrides.append({"key": f"walls[{i}] {w.name!r}.permeability", "file": walked, "tissue": dict(mine["permeability"]),
                              "from": f"tissue.walls.{w.name}"})
            asked[i] = (mine["permeability"], walked)
        elif w.permeability_table is not None:
            overrides.append({"key": f"walls[{i}] {w.name!r}.permeability",
                              "file": _permeability_table_summary(w.permeability_table), "tissue": None, "from": "file"})
    changes: dict[str, Any] = {n: {**(getattr(base, n) or {}), **t} for n, t in times.items() if t}
    if any(o["key"].endswith(".surface_relaxivity") for o in overrides):
        if spec.domain.surface_relaxivity:
            faces.append(("domain.surface_relaxivity", float(spec.domain.surface_relaxivity)))
        for key, v in faces:
            if v != faces[0][1]:
                _refuse(key, f"the pack's contact channel carries one relaxivity for every wall face ({faces[0][1]!r} m/s at "
                             f"{faces[0][0]}), not {v!r}")
        changes["rho2"] = faces[0][1]
    if any("susceptibility" in o["key"] for o in overrides):
        first = next(iter(chi.items()))
        for name, kept in chi.items():
            if kept != first[1]:
                _refuse("tissue.susceptibility", f"pools {first[0]!r} and {name!r} are field sources of different susceptibility: "
                                                  "the pack's field has one")
        changes["chi_iso"] = first[1]["chi_iso"]
        changes["chi_aniso"] = 0.0 if first[1]["chi_aniso"] is None else first[1]["chi_aniso"]   # lab: fallback-ok a source that states no anisotropy is isotropic (as from_spec)
    leaking = [i for i, (_, walked) in asked.items() if any(walked.values())]
    several = walked_permeabilities() if leaking and walked_permeabilities is not None else None
    if several is not None:
        why = several if isinstance(several, str) else (f"this pack was walked at permeabilities from {several[0]:.4g} to "
                                                        f"{several[1]:.4g} m/s, and a read without weights averages over them")
        _refuse(f"walls[{leaking[0]}] {spec.walls[leaking[0]].name!r}.permeability",
                f"{why}: it serves no single one, the file's own number included; replay_weighted reads one permeability")
    if asked:
        target = _permeability_target(spec, asked, other_permeability)
        if target is not None:
            changes["kappa_target"] = target
    if "nominal_field_T" in doc:
        B0 = _number(doc["nominal_field_T"], "tissue.nominal_field_T", positive=True)
        top_field = None if spec.limits is None else spec.limits.max_field_T
        if top_field is not None and B0 > top_field:
            _refuse("tissue.nominal_field_T", f"{B0!r} T is above limits.max_field_T = {top_field!r}")
        overrides.append({"key": "nominal_field_T", "file": spec.nominal_field_T, "tissue": B0, "from": "tissue"})
        if scanner is None:
            scanner = B0
        else:
            from ..replay.replay import scanner_field
            if float(scanner_field(scanner).B0) != B0:
                _refuse("tissue.nominal_field_T", f"{B0!r} T, and scanner= gives {scanner_field(scanner).B0!r} T: a setting is "
                                                  "given once, or both ways equal")
    return base.replace(**changes), scanner, overrides


def _permeability_target(spec, asked, other_permeability):
    """The ``kappa_target`` (m/s) the permeabilities asked for come to, or ``None`` where every one is the walked pair that
    cannot be a single number. ``asked`` is ``{wall index: (asked pair, walked pair)}``. Refused by the wall's key."""
    def key(i):
        return f"walls[{i}] {spec.walls[i].name!r}.permeability"

    def pair(p):
        return f"in_to_out {p['in_to_out']!r} and out_to_in {p['out_to_in']!r} m/s"

    def walked_pair(a, b):
        return all(_same(a[d], b[d]) for d in _DIRECTIONS)
    moved = {i: (a, b) for i, (a, b) in asked.items() if not walked_pair(a, b)}
    reach = None if other_permeability is None else other_permeability()
    for i, (a, b) in moved.items():
        if not isinstance(reach, tuple):
            why = "this read serves the permeability the walk realised" if reach is None else reach
            _refuse(key(i), f"{pair(a)} is not the walked pair ({pair(b)}): {why}; another permeability is read by "
                            "replay_weighted, on a pack that holds the weights for it")
        if a["in_to_out"] != a["out_to_in"]:
            _refuse(key(i), f"{pair(a)}: the weights read one permeability both ways; unequal directions are refused unless "
                            f"they are the walked pair ({pair(b)})")
    if not isinstance(reach, tuple):
        return None
    numbers = {i: a["in_to_out"] for i, (a, b) in asked.items() if a["in_to_out"] == a["out_to_in"] and any(b.values())}   # a closed wall stays closed
    if not numbers:
        return None
    first = next(iter(numbers))
    target = numbers[first]
    for i, v in numbers.items():
        if not _same(v, target):
            _refuse(key(i), f"{v!r} m/s, and {key(first)} asks {target!r} m/s: a weighted read has one permeability for every "
                            "permeable wall")
    for i, w in enumerate(spec.walls):
        walked = {d: float(getattr(w.permeability, d)) for d in _DIRECTIONS}
        if not any(walked.values()):
            continue
        if w.permeability_table is not None:
            _refuse(key(i), "this file holds one value per cylinder in a permeability table; "
                            "a weighted read would change the permeability of this wall")
        sides = asked[i][0] if i in asked else walked
        if not all(_same(sides[d], target) for d in _DIRECTIONS):
            _refuse(key(i), f"{pair(sides)}, and the weighted read moves every permeable wall to {target!r} m/s: give it the "
                            "same permeability")
    lowest, highest = reach
    if not (lowest * (1 - SAME_VALUE) <= target <= highest * (1 + SAME_VALUE)):
        _refuse(key(first), f"{target!r} m/s is outside the permeabilities the pack's weights hold, {lowest!r} to {highest!r} m/s")
    for i in numbers:
        why = _exchange_time_refusal(spec, spec.walls[i], target)
        if why is not None and not walked_pair({d: target for d in _DIRECTIONS}, asked[i][1]):
            _refuse(key(i), why)
    return float(target)


def _exchange_time_refusal(spec, wall, kappa):
    """Why the exchange time of ``wall``'s objects at ``kappa`` is outside ``limits.wall_exchange_time_s``, or ``None``."""
    stated = None if spec.limits is None else spec.limits.wall_exchange_time_s
    pair = stated.get(wall.name) if isinstance(stated, dict) else stated
    if pair is None:
        return None
    shape = {"cylinder": 2.0, "sphere": 3.0}.get(wall.surface.kind)
    if shape is None:
        return f"limits.wall_exchange_time_s is stated, and volume over surface area cannot be read from a {wall.surface.kind!r} surface"
    inst = wall.surface.instances
    radii = [float(r) for r in inst["radii"]] if inst and inst.get("radii") else [float(wall.surface.radius)]
    shortest, longest = float(pair[0]), float(pair[1])
    for r in radii:
        t = r / (shape * kappa) if kappa > 0 else float("inf")
        if not shortest <= t <= longest:
            return (f"{kappa!r} m/s is an exchange time of {t!r} s for an object of radius {r!r} m, outside "
                    f"limits.wall_exchange_time_s [{shortest!r}, {longest!r}] s")
    return None


def takes_tissue_dictionary(read=None, *, weighted=False):
    """A read of a pack that takes ``tissue=`` also as the solver's dictionary (:func:`tissue_from_dictionary`): translated
    once, here, against the pack's substrate; the read itself sees a :class:`Tissue` and the scanner. The overrides are on the
    pack afterwards (``pack.overrides``). A pack is a :class:`~dmipy_replay.replay.replay.ReplayPack` or a
    :class:`~dmipy_replay.replay.remote.RemotePack`: all it is asked is ``substrate``, ``diffusivity`` and, for ``weighted``,
    ``weights``, none of which reads a channel.

    ``weighted=True`` is for the weighted read (``replay_weighted``): a wall's permeability becomes its ``kappa_target``."""
    def decorate(read, weighted=False):
        @functools.wraps(read)
        def wrapper(pack, *args, **kw):
            if isinstance(kw.get("tissue"), dict):
                if pack.substrate is None:
                    _refuse("tissue", "a dictionary is read against the pack's substrate description, and this pack embeds none")
                kw["tissue"], kw["scanner"], pack.overrides = tissue_from_dictionary(
                    pack.substrate, kw["tissue"], scanner=kw.get("scanner"), walk_D=pack.diffusivity,
                    other_permeability=(lambda: _weighted_range(pack)) if weighted else None,
                    walked_permeabilities=None if weighted else (lambda: _walked_range(pack)))
            return read(pack, *args, **kw)
        return wrapper
    if read is None:
        return lambda r: decorate(r, weighted)
    return decorate(read)


def _weighted_range(pack):
    """``(lowest, highest)`` (m/s) of the permeability targets the pack's weights hold, or the sentence for why it holds none."""
    from ..replay.weights.read import declared_permeability
    return declared_permeability(pack)


def _walked_range(pack):
    """``(lowest, highest)`` (m/s) of the permeabilities the pack's walkers were walked at, the sentence for why they are not
    known, or ``None`` where it was one."""
    from ..replay.weights.read import walked_permeabilities
    return walked_permeabilities(pack)
