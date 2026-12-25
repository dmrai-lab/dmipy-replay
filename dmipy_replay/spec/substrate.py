"""Substrate specification 0.1: dataclasses, JSON round trip and the validator.

The document is normative (replay-pack-spec/SUBSTRATE.md); ``substrate.schema.json`` beside this
module is the type schema; :func:`validate` checks the schema's constraints (without needing the
``jsonschema`` package) and the invariants the schema cannot express: dense pool ids with 0 the free
pool, walls between existing pools, void outside a wall implying an impermeable wall, seeded pools
that exist, a box with positive extent, tiers consistent with the content, the susceptibility field's
equivalence (:func:`susceptibility_field_of`: some pool magnetic <=> ``"field"`` in ``validity.tiers``), and the
optional ``limits`` block (:class:`Limits`): every bound a positive finite number, the spec's own values within
their limits, and every limit attached to the physics it limits.
"""
from __future__ import annotations

import dataclasses
import math
import json
from dataclasses import dataclass, field, asdict, fields, is_dataclass
from pathlib import Path
from typing import Optional, Union

SPEC_VERSION = "0.1"
SCHEMA_PATH = Path(__file__).with_name("substrate.schema.json")
BOUNDARIES = ("periodic", "reflect", "open")
SURFACE_KINDS = ("sphere", "cylinder", "ellipsoid", "plane", "swept_polyline", "sphere_union", "mesh",
                 "label_volume")
DIRECTORS = ("none", "radial", "file")
FRAME_SOURCES = ("structural",)
SEEDING_RULES = ("uniform_by_volume", "explicit", "uniform_by_area")
#: The seeding rule of a pool that lives on a wall's surface (:attr:`PoolSpec.on_surface`), and of no other pool.
SURFACE_SEEDING_RULE = "uniform_by_area"
#: The surface kinds a pool may live on.
SURFACE_POOL_KINDS = ("cylinder",)
#: ``on_surface.instance`` of a pool that lives on every instance of its wall.
ALL_INSTANCES = "all"
WEIGHT_RULES = ("water_fraction", "thin")
TIERS = ("gradient", "relaxation", "surface", "field", "exchange")
#: The values of :func:`susceptibility_field_of`: the substrate's susceptibility field is present (some pool is
#: magnetic) or absent (nothing in the substrate is magnetic, so the field is identically zero).
SUSCEPTIBILITY_FIELD = ("present", "absent")
#: The numbers a :class:`PoolSpec` carries, which :meth:`SubstrateSpec.replace` takes per pool.
POOL_VALUES = ("D", "T1", "T2", "water_fraction", "susceptibility")
#: The per-instance arrays a :class:`Surface`'s ``instances`` may hold, all lengths (metres), which
#: :meth:`SubstrateSpec.scaled` multiplies by the size scale.
INSTANCE_LENGTHS = ("centers", "radii", "centerlines")


class SpecError(ValueError):
    """A substrate spec that does not describe a walkable situation; the message names the field."""


@dataclass(frozen=True)
class Directional:
    """A per-crossing-direction wall property (m/s): crossing from inside to outside and back."""
    in_to_out: float = 0.0
    out_to_in: float = 0.0


@dataclass(frozen=True)
class Sided:
    """A per-side wall property (m/s), as seen by a spin hitting the wall from that side."""
    inside: float = 0.0
    outside: float = 0.0


@dataclass(frozen=True)
class Susceptibility:
    """A pool's susceptibility: the director rule that shapes the field basis, plus nominal values -- ``None``
    when the producer knows the pool is a field source but not its chi (a replay knob either way)."""
    chi_iso: Optional[float] = None
    chi_aniso: Optional[float] = None
    director: str = "none"
    file: Optional[str] = None


@dataclass(frozen=True)
class PoolSpec:
    """A pool of a substrate spec: its dense ``id`` (0 is the free pool), ``name``, free diffusivity ``D`` (m^2/s;
    ``None``: the diffusivity the walk is driven with), ``water_fraction``, nominal ``T2`` / ``T1`` and, for a
    magnetic pool, its :class:`Susceptibility`.

    A pool may live on a wall's surface instead of in a volume (water between two myelin lamellae): ``on_surface`` is
    then ``{"wall": <wall name>, "instance": <index> or "all"}``. Such a pool holds no volume, so it states no
    ``water_fraction`` (``None``; its water per area is the reader's), it states its own ``D``, no wall names it as a
    side, and it is seeded alone by :data:`SURFACE_SEEDING_RULE`."""
    id: int
    name: str
    D: Optional[float]           # None: the free diffusivity the walk is driven with
    water_fraction: Optional[float] = 1.0      # None on a surface pool, which holds no volume
    T2: Optional[float] = None
    T1: Optional[float] = None
    susceptibility: Optional[Susceptibility] = None
    on_surface: Optional[dict] = None


#: Containers a ``label_volume`` surface's ``format`` may name (dmipy-sim's ``io.label_volume``).
LABEL_VOLUME_FORMATS = ("nrrd", "mhd", "nifti", "tiff", "hdf5", "amira")


@dataclass(frozen=True)
class Surface:
    """An analytic surface, a sphere union, a mesh file or a segmented label volume; ``instances`` holds
    per-instance parameter arrays. A ``sphere_union`` is inline (``instances.centers`` / ``radii``) or a
    CATERPillar table (``file``, ``format: caterpillar``, ``column`` = which radius, ``cell_type`` = which
    rows). A ``label_volume`` is the ``file`` of a segmented image with its ``format``, ``voxel_size``,
    ``origin``, the ``labels`` map from label value to pool name and the ``crop`` of it that is the
    substrate: the wall is every face between two pools of that grid. ``origin`` is the lower corner of
    the CROPPED grid's first voxel, so a reader applies the crop and then takes ``origin`` as it
    stands; adding ``crop * voxel_size`` to it reads the crop twice."""
    kind: str
    center: Optional[list] = None
    radius: Optional[float] = None
    axis: Optional[list] = None
    length: Optional[float] = None
    semiaxes: Optional[list] = None
    rotation: Optional[list] = None
    point: Optional[list] = None
    column: Optional[str] = None        # sphere_union from a table: which radius column
    cell_type: Optional[str] = None     # sphere_union from a table: which rows (axon | glial_cell | blood_vessel)
    normal: Optional[list] = None
    centerline: Optional[list] = None
    file: Optional[str] = None
    format: Optional[str] = None
    scale: Optional[float] = None
    sha256: Optional[str] = None
    voxel_size: Optional[list] = None   # label_volume: the voxel's extent per index axis, metres
    origin: Optional[list] = None       # label_volume: the lower corner of the CROPPED grid's voxel (0,0,0), m
    labels: Optional[dict] = None       # label_volume: {label value: pool name}, insertion order = pool id
    crop: Optional[list] = None         # label_volume: (i0, j0, k0, i1, j1, k1), half-open, in voxels
    instances: Optional[dict] = None


@dataclass(frozen=True)
class PermeabilityTable:
    """A wall's permeability per instance and over the walk's time (m/s), piecewise constant in time: row ``j`` of
    each direction holds from ``breakpoints[j - 1]`` (the start of the walk for the first row) to ``breakpoints[j]``
    (the end of the walk for the last), and each row gives one value per instance of the wall's surface, in the order
    of ``surface.instances`` (one value for a surface without instances). ``breakpoints`` are times in seconds from the
    start of the walk, positive and strictly increasing, and may be empty (a permeability per instance, constant in
    time). The wall's ``permeability`` is the largest value of each direction's table: the bound a reader that walks
    the wall sizes its step and its events by."""
    breakpoints: list = field(default_factory=list)
    in_to_out: list = field(default_factory=list)
    out_to_in: list = field(default_factory=list)


@dataclass(frozen=True)
class Dwell:
    """The MT bound pool's mean dwell (s) on each side of a wall: how long a spin that binds there stays bound before
    its release, on average (the release rate ``1 / dwell``). Positive exactly on the sides whose ``mt_reactivity`` is,
    0 on a side that binds nothing."""
    inside: float = 0.0
    outside: float = 0.0


@dataclass(frozen=True)
class Wall:
    """A wall between two pools: its surface, the pools inside and outside it, and its physics -- the permeability
    per crossing direction (``permeability``; with ``permeability_table``, the largest of a permeability per
    instance and over time), the surface relaxivity and the MT reactivity per side, and, on a wall that binds, the
    bound pool's mean dwell per side (``mt_dwell``; ``None`` exactly when neither side is MT-reactive)."""
    name: str
    surface: Surface
    inside_pool: int
    outside_pool: Optional[int]
    permeability: Directional = Directional()
    surface_relaxivity: Sided = Sided()
    mt_reactivity: Sided = Sided()
    permeability_table: Optional[PermeabilityTable] = None
    mt_dwell: Optional[Dwell] = None


@dataclass(frozen=True)
class Domain:
    box_min: list
    box_max: list
    boundary: list
    surface_relaxivity: float = 0.0


@dataclass(frozen=True)
class Frame:
    axis: list = field(default_factory=lambda: [0.0, 0.0, 1.0])
    in_plane: Optional[list] = None
    #: ``"structural"`` when dmipy-sim's ``spec.build.spec_of`` derived ``axis`` from the substrate's own
    #: shape (a cylinder/curved-tube centerline, a strand/sphere-chain chord); absent/``None`` for a frame
    #: declared by hand. The bank checks the two differently (dmipy-replay#538): a structural frame against the
    #: shape it came from, a hand-declared one against the walk's own principal displacement axis (#194).
    source: Optional[str] = None


@dataclass(frozen=True)
class Seeding:
    pools: list
    rule: str = "uniform_by_volume"
    weights: Optional[str] = "water_fraction"       # None for uniform_by_area: equal areas hold equal water, every walker counts alike
    #: Where the start positions come from when ``rule`` is ``"explicit"``: ``{file, format, scale, sha256,
    #: count, read}`` -- cited the way a ``swept_polyline`` wall cites its track file, because a spec that says
    #: ``explicit`` and carries no positions cannot be re-walked as it was walked.
    positions: Optional[dict] = None


@dataclass(frozen=True)
class Validity:
    smallest_feature: float
    tiers: list
    min_gap: Optional[float] = None
    mesh_edge_feature_ratio: Optional[float] = None
    thinnest_shell: Optional[float] = None        # the thickness of the thinnest shell pool (a sheath), metres


@dataclass(frozen=True)
class Limits:
    """The supported limits of the spec's physics, beside ``validity``: how far the physics stated has to be
    supported. ``max_field_T`` (T) is the largest field at which the substrate's susceptibility is to be read -- it
    has a meaning only where a pool states a ``susceptibility``, and the largest susceptibility is read from the
    pools themselves. ``max_surface_relaxivity_m_per_s`` (m/s) is the largest surface relaxivity to be read on any
    wall: one number, or one per wall by the wall's name. ``wall_exchange_time_s`` is the inclusive pair
    ``[shortest, longest]`` in seconds for every permeable wall, or a pair per permeable wall by name.
    The exchange time of a wall for each object inside it is ``V / (S * kappa)``, with volume ``V``,
    surface area ``S`` and inside-to-outside permeability ``kappa``: ``r / (2 * kappa)`` for a cylinder,
    ``r / (3 * kappa)`` for a sphere. Every instance and every interval of a permeability table must
    fit the range. Zero inside-to-outside permeability gives no finite exchange time.

    Under a length scale ``s``, both ``V / S`` and ``kappa`` scale by ``s``, so the pair stays fixed.
    At ``a`` times the diffusivity at fixed size, ``kappa`` scales by ``a`` and the pair divides by ``a``.
    An omitted pair makes no statement. The spec's own values must lie within its limits, and a
    limit without the physics it limits is refused by name (:func:`validate`). The limits are not part of the
    walk's identity -- the same tissue with another limit has the same walkers at the same seeds; they change what
    is recorded and certified (:func:`~dmipy_replay.replay.envelope.envelope_part_of`)."""
    max_field_T: Optional[float] = None
    max_surface_relaxivity_m_per_s: Optional[Union[float, dict]] = None   # a number (m/s), or {wall name: number}
    wall_exchange_time_s: Optional[Union[list[float], dict[str, list[float]]]] = None


@dataclass(frozen=True)
class SubstrateSpec:
    id: str
    domain: Domain
    pools: list
    walls: list
    seeding: Seeding
    validity: Validity
    limits: Optional[Limits] = None               # the supported limits of the spec's physics, beside validity
    frame: Frame = field(default_factory=Frame)
    description: str = ""
    nominal_field_T: Optional[float] = None    # the B0 the pools' nominal T2 / T1 were calibrated at
    request: Optional[dict] = None
    realisation: Optional[dict] = None
    provenance: Optional[dict] = None
    substrate_spec_version: str = SPEC_VERSION

    # ---- pools and walls by name ----
    def pool(self, name_or_id):
        for p in self.pools:
            if p.id == name_or_id or p.name == name_or_id:
                return p
        raise KeyError(f"no pool {name_or_id!r}; pools are {[p.name for p in self.pools]}")

    def wall(self, name):
        for w in self.walls:
            if w.name == name:
                return w
        raise KeyError(f"no wall {name!r}; walls are {[w.name for w in self.walls]}")

    @property
    def field_source_pools(self):
        """The magnetic pools: those that carry a ``susceptibility`` block, and so generate the substrate's
        susceptibility field (:func:`susceptibility_field_of`)."""
        return [p for p in self.pools if p.susceptibility is not None]

    # ---- changing values ----
    def replace(self, **changes):
        """This spec with some values changed, re-validated.

        A value a pool carries (:data:`POOL_VALUES`) is given as a ``{pool name: value}`` mapping and merges
        pool by pool onto the pools held, so ``spec.replace(D={"intra": 0.6e-9})`` sets one pool's diffusivity
        and keeps every other pool, and every other field, as it stands; a pool name the spec does not have,
        one value where a mapping belongs, and a key that is no field of a spec are refused, naming it. Any
        other field of the spec is replaced as given. Each replaced value is recorded in
        ``provenance.transformations`` with the value it replaced, so a walk of this spec -- and a pack built
        from that walk -- says what was set and from what.
        """
        names = [p.name for p in self.pools]
        per_pool = {k: changes.pop(k) for k in POOL_VALUES if k in changes}
        not_fields = sorted(set(changes) - {f.name for f in fields(self)})
        if not_fields:
            raise SpecError(f"replace: {not_fields} is no field of a substrate spec; the per-pool values are "
                            f"{list(POOL_VALUES)} and the spec's own fields are {[f.name for f in fields(self)]}")
        for k, given in per_pool.items():
            if not isinstance(given, dict):
                raise TypeError(f"{k} is a value each pool carries: replace takes {{pool name: {k}}} over the pools "
                                f"it changes (this spec's are {names}), not the one value {given!r}")
            unknown = [n for n in given if n not in names]
            if unknown:
                raise SpecError(f"replace: {k} names the pool(s) {unknown}, which this spec does not have; its pools "
                                f"are {names}")
            if k == "susceptibility":
                per_pool[k] = {n: (_build(Susceptibility, dict(su)) if isinstance(su, dict) else su)
                               for n, su in given.items()}
        pools, notes = [], []
        for p in self.pools:
            vals = {k: given[p.name] for k, given in per_pool.items() if p.name in given}
            notes += [f"pool {p.name!r} {k} replaced: {getattr(p, k)!r} -> {val!r} (SubstrateSpec.replace)"
                      for k, val in vals.items()]
            pools.append(dataclasses.replace(p, **vals) if vals else p)
        prov = changes.pop("provenance", self.provenance)
        if notes:
            prov = dict(prov or {})
            prov["transformations"] = list(prov.get("transformations") or []) + notes
        return dataclasses.replace(self, pools=pools, provenance=prov, **changes).validate()

    # ---- the same shape at another size ----
    def scaled(self, s):
        """This substrate at ``s`` times its size: the same shape with every length multiplied by ``s`` -- the
        domain's box, each surface's centre, radius, length, semiaxes, point, centerline, voxel size and origin,
        the unit scale a surface read from a file is read at (so the file stands as it is), the per-instance
        :data:`INSTANCE_LENGTHS`, the explicit seeding positions' scale, and the validity lengths
        (``smallest_feature``, ``min_gap``, ``thinnest_shell``) -- with each pool's stated diffusivity multiplied
        by ``s^2`` and every rate on a wall (permeability, the values of a permeability table, surface relaxivity, MT
        reactivity, the domain's surface relaxivity, the relaxivity limit of ``limits``; m/s) by ``s``; the field
        limit ``limits.max_field_T`` (T) stays -- a dipole field depends on shape, not size. A permeability table's
        breakpoints, the MT dwell and the exchange-time range stay as they are (see :class:`Limits`).

        Those are the scalings under which diffusion is similar (dmipy-replay#542): the dimensionless walk --
        ``sqrt(D dt) / L``, ``kappa L / D``, ``rho L / D``, ``D T / L^2`` -- is the original's, so a walk of the
        scaled spec is the original's walk with every position multiplied by ``s`` at the same times, and the
        susceptibility field at corresponding points is unchanged (a dipole field depends on shape, not size).
        A pool whose ``D`` is ``None`` keeps it: that is the diffusivity the walk is driven with, which a pack
        read at another size scales itself (:meth:`~dmipy_replay.replay.ReplayPack.at_length_scale`). A
        per-instance array this method does not know as a length is refused by name, since its unit is unknown
        to it. The scaling is recorded in ``provenance.transformations``; the result is re-validated."""
        import math
        s = float(s)
        if not math.isfinite(s) or s <= 0.0:
            raise SpecError(f"a size scale is a positive number; got {s!r}")

        def L(x):
            if x is None:
                return None
            if hasattr(x, "tolist"):
                x = x.tolist()
            if isinstance(x, (list, tuple)):
                return [L(v) for v in x]
            return float(x) * s

        dom = self.domain
        domain = dataclasses.replace(dom, box_min=L(dom.box_min), box_max=L(dom.box_max),
                                     surface_relaxivity=float(dom.surface_relaxivity) * s)
        walls = []
        for w in self.walls:
            sf = w.surface
            kw = {k: L(getattr(sf, k)) for k in ("center", "radius", "length", "semiaxes", "point", "centerline",
                                                 "voxel_size", "origin") if getattr(sf, k) is not None}
            if sf.file is not None or sf.scale is not None:
                kw["scale"] = float(sf.scale if sf.scale is not None else 1.0) * s
            if sf.instances:
                unknown = sorted(set(sf.instances) - set(INSTANCE_LENGTHS))
                if unknown:
                    raise SpecError(f"wall {w.name!r}: the per-instance arrays {unknown} are not known as lengths "
                                    f"({list(INSTANCE_LENGTHS)} are), so their unit under a size scale is unknown")
                kw["instances"] = {k: L(v) for k, v in sf.instances.items()}
            table = w.permeability_table
            if table is not None:
                table = PermeabilityTable(list(table.breakpoints),
                                          [[float(v) * s for v in row] for row in table.in_to_out],
                                          [[float(v) * s for v in row] for row in table.out_to_in])
            walls.append(dataclasses.replace(
                w, surface=dataclasses.replace(sf, **kw), permeability_table=table,
                permeability=Directional(float(w.permeability.in_to_out) * s, float(w.permeability.out_to_in) * s),
                surface_relaxivity=Sided(float(w.surface_relaxivity.inside) * s, float(w.surface_relaxivity.outside) * s),
                mt_reactivity=Sided(float(w.mt_reactivity.inside) * s, float(w.mt_reactivity.outside) * s)))
        pools = [dataclasses.replace(p, D=None if p.D is None else float(p.D) * s * s) for p in self.pools]
        seeding = self.seeding
        if seeding.positions:
            pos = dict(seeding.positions)
            pos["scale"] = float(pos.get("scale") or 1.0) * s
            seeding = dataclasses.replace(seeding, positions=pos)
        val = self.validity
        validity = dataclasses.replace(val, smallest_feature=float(val.smallest_feature) * s,
                                       min_gap=L(val.min_gap), thinnest_shell=L(val.thinnest_shell))
        lim = self.limits
        if lim is not None:
            # the relaxivity limit is a rate on a wall and scales by s like every wall rate; the field limit (T)
            # does not -- a dipole field depends on shape, not size
            rho = lim.max_surface_relaxivity_m_per_s
            if isinstance(rho, dict):
                rho = {name: float(v) * s for name, v in rho.items()}
            elif rho is not None:
                rho = float(rho) * s
            lim = dataclasses.replace(lim, max_surface_relaxivity_m_per_s=rho)
        prov = dict(self.provenance or {})
        prov["transformations"] = list(prov.get("transformations") or []) + [
            f"scaled by {s!r}: every length x {s!r}, each pool's D x {s * s!r}, every wall rate x {s!r} (SubstrateSpec.scaled)"]
        return dataclasses.replace(self, domain=domain, pools=pools, walls=walls, seeding=seeding, validity=validity,
                                   limits=lim, provenance=prov).validate()

    # ---- JSON ----
    def to_dict(self):
        return _strip(asdict(self))

    def to_json(self, indent=2):
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, d):
        return _build(cls, dict(d))

    @classmethod
    def from_json(cls, text):
        return cls.from_dict(json.loads(text))

    def save(self, path):
        Path(path).write_text(self.to_json())
        return path

    def validate(self):
        validate(self.to_dict())
        return self


def load_spec(path):
    """Read and validate a ``.sub.json`` file."""
    spec = SubstrateSpec.from_json(Path(path).read_text())
    spec.validate()
    return spec


_NESTED = {"domain": Domain, "frame": Frame, "seeding": Seeding, "validity": Validity, "limits": Limits,
           "surface": Surface, "permeability": Directional, "surface_relaxivity": Sided,
           "mt_reactivity": Sided, "susceptibility": Susceptibility, "permeability_table": PermeabilityTable,
           "mt_dwell": Dwell}


def _build(cls, d):
    kw = {}
    names = {f.name for f in fields(cls)}
    unknown = set(d) - names
    if unknown:
        raise SpecError(f"{cls.__name__}: unknown keys {sorted(unknown)}")
    if cls is Limits and "wall_exchange_time_s" in d and d["wall_exchange_time_s"] is None:
        raise SpecError("limits.wall_exchange_time_s must be [shortest, longest] or a pair per permeable wall")
    for f in fields(cls):
        if f.name not in d:
            continue
        v = d[f.name]
        if cls is SubstrateSpec and f.name == "pools":
            v = [_build(PoolSpec, dict(x)) if isinstance(x, dict) else x for x in v]
        elif cls is SubstrateSpec and f.name == "walls":
            v = [_build(Wall, dict(x)) if isinstance(x, dict) else x for x in v]
        elif f.name in _NESTED and isinstance(v, dict) and not (cls is Domain and f.name == "surface_relaxivity"):
            v = _build(_NESTED[f.name], dict(v))
        kw[f.name] = v
    if cls is PoolSpec and kw.get("on_surface") is not None and "water_fraction" not in kw:
        kw["water_fraction"] = None                       # the default is a volume pool's
    if cls is Seeding and kw.get("rule") == SURFACE_SEEDING_RULE and "weights" not in kw:
        kw["weights"] = None                              # both words speak of a water fraction, which such a pool has not
    return cls(**kw)


def _strip(x):
    """Drop None-valued optional keys of nested objects so the JSON stays as the schema shows it."""
    if isinstance(x, dict):
        # what a pool on a surface, and its seeding rule, do not have; null on any other pool or rule, and refused there
        absent = (("water_fraction",) if x.get("on_surface") is not None else
                  ("weights",) if x.get("rule") == SURFACE_SEEDING_RULE else ())
        return {k: _strip(v) for k, v in x.items()
                if not (v is None and (k in absent or k in ("on_surface",
                                            "center", "radius", "axis", "length", "semiaxes", "rotation", "point",
                                            "normal", "centerline", "file", "format", "scale", "sha256", "instances",
                                            "column", "cell_type", "voxel_size", "origin", "labels", "crop",
                                            "permeability_table", "mt_dwell", "limits", "max_field_T",
                                            "max_surface_relaxivity_m_per_s", "wall_exchange_time_s")))}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


# ---------------------------------------------------------------------------------- validation
def susceptibility_field_of(spec, *, stores_field=None, name=None):
    """The susceptibility field of the substrate ``spec`` (a :class:`SubstrateSpec` or its dict): ``"present"``
    when some pool is magnetic -- it carries a ``susceptibility`` block, whatever its chi and whatever the
    surface kinds around it -- and ``"absent"`` when no pool is, the field then being identically zero.

    The one statement of the equivalence every spec, pack and layout holds:

        some pool magnetic  <=>  ``"field"`` in ``validity.tiers``  <=>  the field channel (C3) is stored

    ``stores_field`` is whether the pack or layout under check stores C3 (``None`` for a spec on its own, which
    stores nothing). Each disagreement is refused by name, and so is ``spec`` None: a pack or layout without an
    embedded spec declares nothing. ``name`` (a pack or layout id) goes into the messages. Every producer, writer
    and reader decides the field through this function."""
    where = f"{name!r}" if name is not None else "this substrate"
    if spec is None:
        raise ValueError(f"{where} embeds no substrate spec, so nothing declares its susceptibility field: a pack or "
                         "layout carries the spec it was walked from (its pools say which are magnetic). Rebuild it "
                         "from its walk with build_replay_pack")
    if is_dataclass(spec):
        sid, tiers = spec.id, list(spec.validity.tiers)
        magnetic = [p.name for p in spec.pools if p.susceptibility is not None]
    else:
        sid, tiers = spec.get("id"), list((spec.get("validity") or {}).get("tiers") or [])
        magnetic = [p.get("name") for p in spec.get("pools") or [] if p.get("susceptibility") is not None]
    where = f"{where} (substrate {sid!r})" if name is not None else f"substrate {sid!r}"
    if magnetic and "field" not in tiers:
        raise SpecError(f"{where}: the pool(s) {magnetic} are magnetic (a susceptibility block) and validity.tiers "
                        f"{tiers} lists no 'field'")
    if not magnetic and "field" in tiers:
        raise SpecError(f"{where}: validity.tiers lists 'field' and no pool is magnetic (no pool carries a "
                        "susceptibility block)")
    if stores_field is not None and bool(stores_field) != bool(magnetic):
        if magnetic:
            raise SpecError(f"{where}: the pool(s) {magnetic} are magnetic and the field tier is listed, and the field "
                            "channel (C3) is not stored")
        raise SpecError(f"{where}: the field channel (C3) is stored and no pool is magnetic (no pool carries a "
                        "susceptibility block)")
    return "present" if magnetic else "absent"



def _req(d, key, where):
    if key not in d:
        raise SpecError(f"{where}: missing required key {key!r}")
    return d[key]


def _vec3(v, where):
    if not (isinstance(v, (list, tuple)) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v)):
        raise SpecError(f"{where}: expected three numbers, got {v!r}")


def _nonneg(v, where):
    if not isinstance(v, (int, float)) or v < 0:
        raise SpecError(f"{where}: expected a number >= 0, got {v!r}")


def _label_volume_surface(s, where, pool_names):
    """Validate a ``label_volume`` surface: the image it cites, its scale, and its label -> pool map.

    A label volume's geometry IS the file, so the spec cannot describe the substrate without the file's
    path, container and voxel size; the ``labels`` map is what makes a label value a pool, and a value
    mapped to a pool the spec does not declare is refused rather than dropped.
    """
    if not s.get("file"):
        raise SpecError(f"{where}.surface: a label_volume needs 'file', the segmented image it cites")
    if s.get("format") not in LABEL_VOLUME_FORMATS:
        raise SpecError(f"{where}.surface: a label_volume needs 'format' in {LABEL_VOLUME_FORMATS}, "
                        f"got {s.get('format')!r}")
    vox = s.get("voxel_size")
    if vox is None:
        raise SpecError(f"{where}.surface: a label_volume needs 'voxel_size', three lengths in metres")
    _vec3(vox, f"{where}.surface.voxel_size")
    if any(v <= 0 for v in vox):
        raise SpecError(f"{where}.surface.voxel_size must be positive on every axis, got {vox}")
    if s.get("origin") is not None:
        _vec3(s["origin"], f"{where}.surface.origin")
    lab = s.get("labels")
    if not isinstance(lab, dict) or not lab:
        raise SpecError(f"{where}.surface: a label_volume needs 'labels', a map of label value to pool name")
    for k, v in lab.items():
        if not str(k).lstrip("-").isdigit() or not (0 <= int(k) <= 255):
            raise SpecError(f"{where}.surface.labels: {k!r} is not a label value (0..255)")
        if v not in pool_names:
            raise SpecError(f"{where}.surface.labels: label {k} is pool {v!r}, which the spec does not declare "
                            f"(pools are {pool_names})")
    if len(set(lab.values())) != len(lab):
        raise SpecError(f"{where}.surface.labels maps two label values to one pool: {lab}")
    crop = s.get("crop")
    if crop is not None:
        if not (isinstance(crop, (list, tuple)) and len(crop) == 6 and all(isinstance(x, int) for x in crop)):
            raise SpecError(f"{where}.surface.crop is six voxel indices (i0, j0, k0, i1, j1, k1), got {crop!r}")
        if any(a < 0 for a in crop[:3]) or any(b <= a for a, b in zip(crop[:3], crop[3:])):
            raise SpecError(f"{where}.surface.crop must be a non-empty half-open box, got {crop!r}")


def _permeability_table(t, perm, where, n_instances):
    """Validate a wall's ``permeability_table``: breakpoints positive and strictly increasing, one row per interval of
    time in each direction, one non-negative value per instance in each row, and the wall's ``permeability`` the
    largest value of each direction's table."""
    w = f"{where}.permeability_table"
    if not isinstance(t, dict):
        raise SpecError(f"{w} is an object with breakpoints, in_to_out and out_to_in, got {t!r}")
    b = t.get("breakpoints", [])
    if not isinstance(b, list) or any(not isinstance(x, (int, float)) or isinstance(x, bool) or not x > 0 for x in b) \
            or any(y <= x for x, y in zip(b, b[1:])):
        raise SpecError(f"{w}.breakpoints are positive, strictly increasing times in seconds, got {b!r}")
    for k in ("in_to_out", "out_to_in"):
        rows = _req(t, k, w)
        if not isinstance(rows, list) or len(rows) != len(b) + 1:
            raise SpecError(f"{w}.{k} holds one row per interval of time ({len(b) + 1}), got {rows!r}")
        for j, row in enumerate(rows):
            if not isinstance(row, list) or len(row) != n_instances:
                raise SpecError(f"{w}.{k}[{j}] holds one value per instance of the surface ({n_instances}), got {row!r}")
            for v in row:
                _nonneg(v, f"{w}.{k}[{j}]")
        largest = max(max(row) for row in rows)
        if perm[k] != largest:
            raise SpecError(f"{where}.permeability.{k} is {perm[k]!r} and the largest value of its permeability_table "
                            f"is {largest!r}; the wall's permeability is that largest value")


def _mt_dwell(w, where):
    """A wall's ``mt_dwell`` against its ``mt_reactivity``: stated exactly when a side binds, positive on each side that
    binds and 0 on each side that does not."""
    react = w["mt_reactivity"]
    binds = {side: float(react[side]) > 0.0 for side in ("inside", "outside")}
    dw = w.get("mt_dwell")
    if dw is None:
        if any(binds.values()):
            raise SpecError(f"{where}: mt_reactivity binds on the {' and '.join(s for s, b in binds.items() if b)} side but "
                            f"the wall states no mt_dwell: a wall that binds states its bound pool's mean dwell (s) per side")
        return
    if not any(binds.values()):
        raise SpecError(f"{where}: mt_dwell is stated on a wall whose mt_reactivity is 0 on both sides; a wall that binds "
                        f"nothing has no bound pool (leave mt_dwell out)")
    for side in ("inside", "outside"):
        v = _req(dw, side, f"{where}.mt_dwell")
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
            raise SpecError(f"{where}.mt_dwell.{side} must be a finite number of seconds, got {v!r}")
        if binds[side] and not v > 0.0:
            raise SpecError(f"{where}.mt_dwell.{side} is {v!r}: the {side} side binds (mt_reactivity "
                            f"{react[side]!r} m/s), so its bound pool's dwell is positive")
        if not binds[side] and v != 0.0:
            raise SpecError(f"{where}.mt_dwell.{side} is {v!r} on a side that binds nothing (mt_reactivity 0): 0")
    extra = sorted(set(dw) - {"inside", "outside"})
    if extra:
        raise SpecError(f"{where}.mt_dwell: unknown keys {extra}")


def _positive_finite(v, where):
    """A limit is a positive finite number; anything else (a bool, a non-number, 0, a negative, inf, nan) is refused
    by name."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not v > 0.0:
        raise SpecError(f"{where} must be a positive finite number, got {v!r}")


def _surface_refusal(code, message):
    raise SpecError(f"surface_pool_{code}: {message}")


def _surface_pool(p, d):
    """Validate a pool that lives on a wall's surface (:attr:`PoolSpec.on_surface`) against the spec ``d``; each refusal
    opens with its name, ``surface_pool_<rule>``."""
    name, where = p.get("name"), f"pool {p.get('name')!r}.on_surface"
    decl = p["on_surface"]
    if not isinstance(decl, dict) or set(decl) != {"wall", "instance"}:
        _surface_refusal("declaration", f"{where} must hold exactly 'wall' and 'instance', got {decl!r}")
    D = p.get("D")
    if isinstance(D, bool) or not isinstance(D, (int, float)) or not math.isfinite(D) or not D > 0:
        _surface_refusal("declaration", f"pool {name!r}.D must be a positive diffusivity (m^2/s): a surface pool is not "
                                        f"walked at the free diffusivity; got {D!r}")
    if p.get("water_fraction") is not None:
        _surface_refusal("volume", f"pool {name!r} states water_fraction {p['water_fraction']!r}: a pool on a surface holds "
                                   "no volume (its water per area is the reader's); state none")
    for w in d["walls"]:
        if p["id"] in (w.get("inside_pool"), w.get("outside_pool")):
            _surface_refusal("volume", f"wall {w.get('name')!r} names pool {name!r} as a side: a pool on a surface is "
                                       "sealed and no wall bounds it")
    walls = {w.get("name"): w for w in d["walls"]}
    if not isinstance(decl["wall"], str) or decl["wall"] not in walls:
        _surface_refusal("wall", f"{where} names wall {decl['wall']!r}; the spec's walls are {sorted(walls)}")
    s = walls[decl["wall"]]["surface"]
    if s["kind"] not in SURFACE_POOL_KINDS:
        _surface_refusal("kind", f"{where}: wall {decl['wall']!r} is a {s['kind']!r} surface; a pool may live on "
                                 f"{list(SURFACE_POOL_KINDS)} only")
    inst = s.get("instances") or {}
    if inst and inst.get("radii") is None:
        _surface_refusal("instance", f"{where}: the wall's surface has instances but no instances.radii")
    radii = [float(r) for r in inst["radii"]] if inst else [float(s["radius"])]
    centers = inst.get("centers") or [s.get("center") or [0.0, 0.0, 0.0]] * len(radii)
    i = decl["instance"]
    if i != ALL_INSTANCES and (isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(radii)):
        _surface_refusal("instance", f"{where}.instance {i!r} is neither {ALL_INSTANCES!r} nor one of the surface's "
                                     f"{len(radii)} instance(s), 0..{len(radii) - 1}")
    axis = [float(v) for v in (s.get("axis") or [0.0, 0.0, 1.0])]
    norm = math.sqrt(sum(v * v for v in axis))
    along = max(range(3), key=lambda k: abs(axis[k]))
    if not norm > 0 or abs(abs(axis[along]) / norm - 1.0) > 1e-12:
        _surface_refusal("axis", f"{where}: the cylinder's axis {axis} is not along a box axis")
    dom = d["domain"]
    if dom["boundary"][along] == "reflect":
        _surface_refusal("domain", f"the domain reflects along the cylinder's axis (boundary[{along}]), a wall the surface "
                                   "walk does not meet: 'periodic' or 'open'")
    for k in (range(len(radii)) if i == ALL_INSTANCES else (i,)):
        R, c = radii[k], [float(v) for v in centers[k]] + [0.0] * (3 - len(centers[k]))
        if not (math.isfinite(R) and R > 0 and len(c) == 3 and all(map(math.isfinite, c))):
            _surface_refusal("instance", f"{where}: instance {k} has radius {R!r} and centre {c!r}, not a positive length "
                                         "and a point")
        for a in range(3):
            reach = 0.0 if dom["boundary"][a] == "periodic" else R      # across a periodic face the instance wraps
            if a != along and not dom["box_min"][a] <= c[a] - reach <= c[a] + reach <= dom["box_max"][a]:
                _surface_refusal("domain", f"{where}: instance {k} (centre {c}, radius {R!r}) leaves the domain's box along "
                                           f"axis {a} (boundary {dom['boundary'][a]!r})")


def _exchange_time_pair(pair, where):
    if not isinstance(pair, list) or len(pair) != 2:
        raise SpecError(f"{where} must be [shortest, longest] in seconds, got {pair!r}")
    shortest, longest = pair
    _positive_finite(shortest, f"{where}[0]")
    _positive_finite(longest, f"{where}[1]")
    if shortest > longest:
        raise SpecError(f"{where}: shortest must be at most longest, got {pair!r}")
    return shortest, longest


def _exchange_time_limits(value, walls):
    """Check the exchange time of every object and time interval against its wall's range."""
    where = "limits.wall_exchange_time_s"
    permeable = [w for w in walls if any(w["permeability"][side] > 0 for side in ("in_to_out", "out_to_in"))]
    if not permeable:
        raise SpecError(f"{where} needs a permeable wall")
    if isinstance(value, dict):
        names = {w["name"] for w in permeable}
        for name in value:
            if name not in names:
                raise SpecError(f"{where}[{name!r}] names a closed or unknown wall")
        for name in sorted(names - value.keys()):
            raise SpecError(f"{where} does not name permeable wall {name!r}")
    shared = None if isinstance(value, dict) else _exchange_time_pair(value, where)

    for wall in permeable:
        name = wall["name"]
        pair = value[name] if isinstance(value, dict) else value
        location = f"{where}[{name!r}]" if isinstance(value, dict) else f"{where} for wall {name!r}"
        shortest, longest = _exchange_time_pair(pair, location) if shared is None else shared
        surface = wall["surface"]
        kind = surface["kind"]
        if kind not in ("cylinder", "sphere"):
            raise SpecError(f"{location}: volume over surface area cannot be read from a {kind!r} surface")
        instances = surface.get("instances") or {}
        radii = instances.get("radii")
        if radii is None:
            count = len(next(iter(instances.values()))) if instances else 1
            radii = [surface.get("radius")] * count
        if not radii:
            raise SpecError(f"{location}: the surface has no object radius")
        volume_over_area = []
        for i, radius in enumerate(radii):
            _positive_finite(radius, f"{location}: radius of instance {i}")
            volume_over_area.append(radius / (2 if kind == "cylinder" else 3))

        table = wall.get("permeability_table")
        rows = table["in_to_out"] if table is not None else [[wall["permeability"]["in_to_out"]] * len(radii)]
        for j, row in enumerate(rows):
            for i, (ratio, kappa) in enumerate(zip(volume_over_area, row)):
                obj = f"{location}: instance {i}, interval {j}"
                _positive_finite(kappa, f"{obj} inside-to-outside permeability")
                time = ratio / kappa
                # The similarities rescale the radius, permeability and bounds separately in floating point.
                if not math.isfinite(time) or not (
                    (shortest <= time or math.isclose(shortest, time, rel_tol=1e-15))
                    and (time <= longest or math.isclose(time, longest, rel_tol=1e-15))
                ):
                    raise SpecError(f"{obj} has exchange time {time!r} s outside {pair!r} s")


def _scale_permeability_for_diffusivity(spec, factor):
    """Move the embedded spec's wall permeability and exchange-time bounds to the new clock, in place."""
    limits = spec.get("limits") or {}
    exchange = limits.get("wall_exchange_time_s")
    changes = {}
    for i, wall in enumerate(spec.get("walls") or []):
        perm = wall.get("permeability") if isinstance(wall, dict) else None
        if isinstance(perm, dict):
            for side in ("in_to_out", "out_to_in"):
                value = perm.get(side)
                if value:
                    walked = float(value)
                    perm[side] = walked * factor
                    changes[f"wall_{i}.{side}"] = {"walked": walked, "replayed": perm[side]}
        if isinstance(wall, dict) and wall.get("permeability_table") is not None:
            table = wall["permeability_table"]
            if "breakpoints" in table:
                table["breakpoints"] = [t / factor for t in table["breakpoints"]]
            for side in ("in_to_out", "out_to_in"):
                table[side] = [[v * factor for v in row] for row in table[side]]
    if isinstance(exchange, dict):
        limits["wall_exchange_time_s"] = {name: [t / factor for t in pair] for name, pair in exchange.items()}
    elif exchange is not None:
        limits["wall_exchange_time_s"] = [t / factor for t in exchange]
    return changes


def _limits(lim, d, pools, walls, dom):
    """Validate a spec's ``limits`` block against the spec's own physics (:class:`Limits`): every value a positive
    finite number, the spec's own values within their limits, and every limit attached to the physics it limits --
    each disagreement refused by name."""
    keys = ("max_field_T", "max_surface_relaxivity_m_per_s", "wall_exchange_time_s")
    if not isinstance(lim, dict):
        raise SpecError(f"limits must be an object with keys from {keys}, got {lim!r}")
    unknown = sorted(set(lim) - set(keys))
    if unknown:
        raise SpecError(f"limits: unknown keys {unknown}; the block knows {keys}")
    if not lim:
        raise SpecError(f"limits states no limit: give at least one of {keys}")
    B0 = lim.get("max_field_T")
    if B0 is not None:
        _positive_finite(B0, "limits.max_field_T")
        magnetic = [p.get("name") for p in pools if p.get("susceptibility") is not None]
        if not magnetic:
            raise SpecError(f"limits.max_field_T is {B0!r} and no pool states a susceptibility: a field limit has a "
                            "meaning only where a pool is magnetic (the largest susceptibility is read from the "
                            "pools themselves)")
        nom = d.get("nominal_field_T")
        if nom is not None and not float(nom) <= float(B0):
            raise SpecError(f"nominal_field_T {nom!r} is above limits.max_field_T {B0!r}: the spec's own field may "
                            "not exceed its limit")
    if "wall_exchange_time_s" in lim:
        _exchange_time_limits(lim["wall_exchange_time_s"], walls)
    rho = lim.get("max_surface_relaxivity_m_per_s")
    if rho is None:
        return
    dom_rho = (float(dom["surface_relaxivity"]) if "surface_relaxivity" in dom else 0.0
               )  # lab: fallback-ok Domain.surface_relaxivity is an optional field whose dataclass default is 0.0
    if isinstance(rho, dict):
        if not rho:
            raise SpecError("limits.max_surface_relaxivity_m_per_s names no wall: one number, or one per wall by name")
        wnames = [w.get("name") for w in walls]
        unknown_w = sorted(set(rho) - set(wnames))
        if unknown_w:
            raise SpecError(f"limits.max_surface_relaxivity_m_per_s names the wall(s) {unknown_w}, which the spec "
                            f"does not have; its walls are {wnames}")
        for name, v in rho.items():
            _positive_finite(v, f"limits.max_surface_relaxivity_m_per_s[{name!r}]")
        for w in walls:
            sd = w["surface_relaxivity"]
            own = max(float(sd["inside"]), float(sd["outside"]))
            if own > 0.0 and w.get("name") not in rho:
                raise SpecError(f"wall {w.get('name')!r} states a surface relaxivity of {own!r} m/s that "
                                "limits.max_surface_relaxivity_m_per_s does not name")
            if w.get("name") in rho and not own <= float(rho[w["name"]]):
                raise SpecError(f"wall {w.get('name')!r} states a surface relaxivity of {own!r} m/s, above its limit "
                                f"limits.max_surface_relaxivity_m_per_s[{w.get('name')!r}] = {rho[w['name']]!r}")
        if dom_rho > 0.0:
            raise SpecError(f"the domain states a surface relaxivity of {dom_rho!r} m/s and "
                            "limits.max_surface_relaxivity_m_per_s names walls: no wall name covers the domain's face")
        return
    _positive_finite(rho, "limits.max_surface_relaxivity_m_per_s")
    top = float(rho)
    if not walls and "reflect" not in dom["boundary"]:   # a wall's own value may be 0: relaxivity is set at the read
        raise SpecError(f"limits.max_surface_relaxivity_m_per_s is {rho!r} and the spec has no wall and no reflecting "
                        "face: a limit without the physics it limits")
    for w in walls:
        sd = w["surface_relaxivity"]
        for side in ("inside", "outside"):
            if not float(sd[side]) <= top:
                raise SpecError(f"wall {w.get('name')!r} states a surface relaxivity of {sd[side]!r} m/s on the "
                                f"{side} side, above limits.max_surface_relaxivity_m_per_s = {rho!r}")
    if not dom_rho <= top:
        raise SpecError(f"the domain states a surface relaxivity of {dom_rho!r} m/s, above "
                        f"limits.max_surface_relaxivity_m_per_s = {rho!r}")


def validate(d):
    """Validate a spec dict; raises :class:`SpecError` naming the offending field, returns the dict."""
    if is_dataclass(d):
        d = d.to_dict()
    for k in ("substrate_spec_version", "id", "domain", "frame", "pools", "walls", "seeding", "validity"):
        _req(d, k, "spec")
    if not str(d["substrate_spec_version"]).startswith("0."):
        raise SpecError(f"substrate_spec_version {d['substrate_spec_version']!r}: this validator reads 0.x")
    if not isinstance(d["id"], str) or not d["id"]:
        raise SpecError("id must be a non-empty string")
    if d.get("nominal_field_T") is not None and not (isinstance(d["nominal_field_T"], (int, float)) and d["nominal_field_T"] > 0):
        raise SpecError(f"nominal_field_T must be a positive field strength in tesla or null, got {d['nominal_field_T']!r}")
    dom = d["domain"]
    lo, hi = _req(dom, "box_min", "domain"), _req(dom, "box_max", "domain")
    _vec3(lo, "domain.box_min"); _vec3(hi, "domain.box_max")
    if not all(a < b for a, b in zip(lo, hi)):
        raise SpecError(f"domain: box_min {lo} must be below box_max {hi} on every axis")
    bc = _req(dom, "boundary", "domain")
    if not (isinstance(bc, list) and len(bc) == 3 and all(b in BOUNDARIES for b in bc)):
        raise SpecError(f"domain.boundary must be three of {BOUNDARIES}, got {bc!r}")
    _vec3(_req(d["frame"], "axis", "frame"), "frame.axis")
    if d["frame"].get("in_plane") is not None:
        _vec3(d["frame"]["in_plane"], "frame.in_plane")
        a = [float(v) for v in d["frame"]["axis"]]; b = [float(v) for v in d["frame"]["in_plane"]]
        cross = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
        if sum(c * c for c in cross) ** 0.5 < 1e-6 * sum(v * v for v in a) ** 0.5 * sum(v * v for v in b) ** 0.5:
            raise SpecError("frame.in_plane is parallel to frame.axis: it must span the plane with it")
    src = d["frame"].get("source")
    if src is not None and src not in FRAME_SOURCES:
        raise SpecError(f"frame.source must be one of {FRAME_SOURCES} or null, got {src!r}")
    pools = d["pools"]
    if not pools:
        raise SpecError("pools: at least the free pool (id 0) is required")
    ids = [p.get("id") for p in pools]
    if ids != list(range(len(pools))):
        raise SpecError(f"pools: ids must be dense 0..{len(pools) - 1} in order, got {ids}")
    if pools[0].get("name") not in ("extra", "free"):
        raise SpecError(f"pools[0] is the free / extra-cellular pool and must be named 'extra' or 'free', got {pools[0].get('name')!r}")
    names = [p.get("name") for p in pools]
    if len(set(names)) != len(names):
        raise SpecError(f"pools: names must be unique, got {names}")
    for p in pools:
        w = f"pool {p.get('name')!r}"
        if p.get("D") is not None:
            _nonneg(p["D"], f"{w}.D")
        surface = p.get("on_surface") is not None               # judged by _surface_pool, once the walls are
        wf = None if surface else _req(p, "water_fraction", w)
        if not surface and not (isinstance(wf, (int, float)) and 0.0 <= wf <= 1.0):
            raise SpecError(f"{w}.water_fraction must be in [0, 1], got {wf!r}")
        for k in ("T2", "T1"):
            if p.get(k) is not None and not (isinstance(p[k], (int, float)) and p[k] > 0):
                raise SpecError(f"{w}.{k} must be a positive time or null, got {p[k]!r}")
        su = p.get("susceptibility")
        if su is not None:
            for k in ("chi_iso", "chi_aniso", "director"):
                _req(su, k, f"{w}.susceptibility")
            for k in ("chi_iso", "chi_aniso"):
                if su[k] is not None and not isinstance(su[k], (int, float)):
                    raise SpecError(f"{w}.susceptibility.{k} must be a number or null, got {su[k]!r}")
            if su["director"] not in DIRECTORS:
                raise SpecError(f"{w}.susceptibility.director must be one of {DIRECTORS}, got {su['director']!r}")
            if su["director"] == "file" and not su.get("file"):
                raise SpecError(f"{w}.susceptibility: director 'file' needs 'file'")
    n_pools = len(pools)
    walls = d["walls"]
    wnames = [w.get("name") for w in walls]
    if len(set(wnames)) != len(wnames):
        raise SpecError(f"walls: names must be unique, got {wnames}")
    for w in walls:
        where = f"wall {w.get('name')!r}"
        s = _req(w, "surface", where)
        if s.get("kind") not in SURFACE_KINDS:
            raise SpecError(f"{where}.surface.kind must be one of {SURFACE_KINDS}, got {s.get('kind')!r}")
        if s["kind"] == "mesh" and not s.get("file"):
            raise SpecError(f"{where}.surface: a mesh surface needs 'file'")
        if s["kind"] == "sphere_union":
            inst = s.get("instances") or {}
            if s.get("file"):
                if s.get("format") != "caterpillar" or s.get("column") not in ("inner_radius", "outer_radius"):
                    raise SpecError(f"{where}.surface: a sphere_union file needs format 'caterpillar' and column "
                                    f"'inner_radius' or 'outer_radius'")
            elif not (inst.get("centers") and inst.get("radii")):
                raise SpecError(f"{where}.surface: a sphere_union needs 'file' or instances.centers and instances.radii")
        if s["kind"] == "label_volume":
            _label_volume_surface(s, where, names)
        if s["kind"] in ("sphere", "cylinder") and s.get("radius") is None and not (s.get("instances") or {}).get("radii"):
            raise SpecError(f"{where}.surface: a {s['kind']} needs 'radius' or instances.radii")
        inst = s.get("instances")
        if inst:
            lens = {k: len(v) for k, v in inst.items()}
            if len(set(lens.values())) != 1:
                raise SpecError(f"{where}.surface.instances arrays must have one length, got {lens}")
        ip = _req(w, "inside_pool", where)
        if not (isinstance(ip, int) and 0 <= ip < n_pools):
            raise SpecError(f"{where}.inside_pool {ip!r} is not a pool id (0..{n_pools - 1})")
        op = _req(w, "outside_pool", where)
        if op is not None and not (isinstance(op, int) and 0 <= op < n_pools):
            raise SpecError(f"{where}.outside_pool {op!r} is not a pool id or null")
        if op == ip:
            raise SpecError(f"{where}: inside_pool and outside_pool are both {ip}; a wall separates two pools")
        perm = _req(w, "permeability", where)
        for k in ("in_to_out", "out_to_in"):
            _nonneg(_req(perm, k, f"{where}.permeability"), f"{where}.permeability.{k}")
        if op is None and (perm["in_to_out"] > 0 or perm["out_to_in"] > 0):
            raise SpecError(f"{where}: outside_pool is void, so the wall must be impermeable (permeability 0)")
        if w.get("permeability_table") is not None:
            _permeability_table(w["permeability_table"], perm, where, len(next(iter(inst.values()))) if inst else 1)
        for k in ("surface_relaxivity", "mt_reactivity"):
            sd = _req(w, k, where)
            for side in ("inside", "outside"):
                _nonneg(_req(sd, side, f"{where}.{k}"), f"{where}.{k}.{side}")
        _mt_dwell(w, where)
    seed = d["seeding"]
    sp = _req(seed, "pools", "seeding")
    if not sp or any(not (isinstance(i, int) and 0 <= i < n_pools) for i in sp):
        raise SpecError(f"seeding.pools {sp!r} must be non-empty pool ids (0..{n_pools - 1})")
    if _req(seed, "rule", "seeding") not in SEEDING_RULES:
        raise SpecError(f"seeding.rule must be one of {SEEDING_RULES}")
    if seed["rule"] == "explicit":
        pos = seed.get("positions")
        if not isinstance(pos, dict) or not pos.get("file") or not pos.get("sha256"):
            raise SpecError("seeding.rule 'explicit' needs seeding.positions with at least a `file` and its "
                            "`sha256`: a spec that says the walkers started somewhere particular and does not "
                            "say where cannot be re-walked as it was walked")
    elif seed.get("positions") is not None:
        raise SpecError(f"seeding.positions is given but seeding.rule is {seed['rule']!r}; positions belong to "
                        f"the 'explicit' rule only")
    if seed["rule"] == SURFACE_SEEDING_RULE:
        if seed.get("weights") is not None:
            _surface_refusal("seeding", f"seeding.weights {seed['weights']!r} speaks of a water fraction, which a pool on a surface "
                                        "has not: equal areas hold equal water and every walker counts alike; state none")
    elif _req(seed, "weights", "seeding") not in WEIGHT_RULES:
        raise SpecError(f"seeding.weights must be one of {WEIGHT_RULES}")
    for p in pools:
        if p.get("on_surface") is not None:
            _surface_pool(p, d)
    seeded_surface = [pools[i]["name"] for i in sp if pools[i].get("on_surface") is not None]
    if (seed["rule"] == SURFACE_SEEDING_RULE or seeded_surface) and not (
            seed["rule"] == SURFACE_SEEDING_RULE and seeded_surface and len(sp) == 1):
        _surface_refusal("seeding", f"a pool on a wall's surface is seeded alone by {SURFACE_SEEDING_RULE!r}, and that rule seeds "
                                    f"no other pool; seeding states pools {[pools[i]['name'] for i in sp]} by {seed['rule']!r}, "
                                    f"on a surface {seeded_surface}")
    for i in sp:
        if pools[i].get("on_surface") is None and pools[i]["water_fraction"] == 0.0:
            raise SpecError(f"seeding: pool {pools[i]['name']!r} is seeded but has water_fraction 0")
    val = d["validity"]
    sf = _req(val, "smallest_feature", "validity")
    if not (isinstance(sf, (int, float)) and sf > 0):
        raise SpecError(f"validity.smallest_feature must be > 0, got {sf!r}")
    ts = val.get("thinnest_shell")
    if ts is not None and not (isinstance(ts, (int, float)) and ts > 0):
        raise SpecError(f"validity.thinnest_shell must be > 0 or null, got {ts!r}")
    tiers = _req(val, "tiers", "validity")
    if any(t not in TIERS for t in tiers) or len(set(tiers)) != len(tiers):
        raise SpecError(f"validity.tiers must be distinct entries of {TIERS}, got {tiers!r}")
    has_wall = bool(walls) or (float(dom.get("surface_relaxivity", 0.0) or 0.0) > 0 and "reflect" in bc)
    if "surface" in tiers and not has_wall:
        raise SpecError("validity.tiers lists 'surface' but the substrate has no wall (and no relaxing reflect face)")
    susceptibility_field_of(d)
    if "relaxation" in tiers and not (n_pools > 1 or any(p.get("T2") for p in pools)):
        raise SpecError("validity.tiers lists 'relaxation' but there is one pool and no T2")
    if "exchange" in tiers and not any(w["permeability"]["in_to_out"] > 0 or w["permeability"]["out_to_in"] > 0
                                       or w["mt_reactivity"]["inside"] > 0 or w["mt_reactivity"]["outside"] > 0
                                       for w in walls):
        raise SpecError("validity.tiers lists 'exchange' but no wall is permeable or MT-reactive")
    if d.get("limits") is not None:
        _limits(d["limits"], d, pools, walls, dom)
    return d


def __getattr__(name):
    from .._moved import refuse
    raise refuse(__name__, name)
