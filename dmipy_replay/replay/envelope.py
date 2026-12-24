"""A replay pack's guarantee, :class:`Envelope`: the region of acquisitions and tissues its certificate covers, in
physical terms.

The certificate of a pack is a set of bounded terms (the band truncation, the block quadrature, the codec's
quantisation, the float32 rounding, the field's quadrature and read, the contact's) plus the Monte-Carlo floor. Read
term by term, each depends on the acquisition through a waveform's temporal band and its per-axis amplitude alone,
and on the field and tissue through the field strengths, the susceptibility scale, the refocusing depth and the
surface relaxivity. Those are the fields of an :class:`Envelope`; nothing else enters. A scanner name is a preset
that produces one (:func:`envelope_of`), recorded as its :attr:`~Envelope.name`.

A pack's header states its envelope in ``replay_envelope`` (RPK.md 11): ``acquisition.bound = "envelope"`` with
``name``, ``band_hz``, ``G_max``, ``B0_list`` and, for a field channel, ``max_refocusing_pulses``; ``tissue`` with
``rho2_over_D_max`` (the contact bound over the walk's diffusivity) and ``chi_max``. :meth:`Envelope.from_header` reads
it, and also reads a header that states a scanner class (``bound = "scanner_class"`` with ``scanner``, ``G_max``,
``slew_max``) by the rule :data:`CLASS_HEADER_RULE`.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Optional

import numpy as np

__all__ = ["Envelope", "envelope_of", "ENVELOPE_BOUND", "CLASS_HEADER_BOUND", "CLASS_HEADER_RULE",
           "EnvelopePart", "envelope_part_of"]

#: ``replay_envelope.acquisition.bound`` of a header that states its :class:`Envelope`.
ENVELOPE_BOUND = "envelope"

#: ``replay_envelope.acquisition.bound`` of a header that states a scanner class: ``scanner``, ``G_max`` (T/m, per
#: axis) and ``slew_max`` (T/m/s), the stored band in ``compression.temporal_bandwidth_hz``.
CLASS_HEADER_BOUND = "scanner_class"

#: The rule an :class:`Envelope` is read by from a scanner-class header, version 1:
#:
#: * ``band_hz`` is the pack's stored band, ``compression.temporal_bandwidth_hz`` (``K / (2 T)`` per window). The
#:   truncation term of such a pack is bounded per waveform at its stored bands, so the stored band is the band the
#:   certificate covers; the catalogue is not read, so the envelope does not move when the catalogue does.
#: * ``G_max`` is ``acquisition.G_max``, the bound the quadrature, quantisation and rounding terms were read at.
#: * ``name`` is ``acquisition.scanner``; ``B0_list``, ``max_refocusing_pulses``, ``tissue.chi_max`` and
#:   ``tissue.rho2_over_D_max`` are read as stated.
#: * ``slew_max`` is not read by the certificate: no term of it depends on the slew. A waveform's slew enters only
#:   through the band its ramps need, which the band check holds directly. The time-segment read path refuses a
#:   waveform that steps faster than a stated slew (:meth:`~dmipy_replay.replay.time_segments.TimeSegmentLayout.fit`).
CLASS_HEADER_RULE = "scanner_class/1"


CLASS_KEYS = ("G_max", "slew_max", "refocusing_pulses", "edges_on", "raster", "D_max")


def _finite(x, what, *, positive=False):
    v = float(x)
    if not np.isfinite(v) or v < 0.0 or (positive and v == 0.0):
        raise ValueError(f"an envelope's {what} is a finite {'positive' if positive else 'non-negative'} number; got {x!r}")
    return v


@dataclass(frozen=True)
class Envelope:
    """The acquisitions and tissues a replay pack is certified for, in physical terms. Every field is stated; ``None``
    states that the pack certifies no such term (no field channel, no contact channel), never a value to be filled in.

    * ``name``: provenance only -- the preset the envelope came from (:func:`envelope_of`) or a label the producer
      gives. No check reads it.
    * ``band_hz`` (Hz): the temporal band. A waveform is inside when the band it needs on the pack
      (:meth:`~dmipy_replay.replay.replay.ReplayPack.waveform_band`, at the pack's truncation budget) is at most this.
      A pack stores ``K = ceil(2 band_hz T)`` bands per window of ``T`` seconds (:meth:`mode_count`) or more.
    * ``G_max`` (T/m): the largest gradient per axis, played by the coils.
    * ``B0_list`` (T): the field strengths the field tier is read at; the certificate covers ``[0, max(B0_list)]``
      (the field term is linear in ``B0 chi``). Empty when no field term is certified.
    * ``chi_max``: the largest ``|chi_iso| + |chi_aniso|`` the field tier is certified at.
    * ``rho2_max`` (m/s): the largest surface relaxivity the contact tier is certified at. A header states it over the
      walk's diffusivity, ``rho2_over_D_max``.
    * ``max_refocusing_pulses``: the refocusing depth the field channel is certified for (a request with a field term
      and more refocusing pulses is outside).
    """
    name: str
    band_hz: float
    G_max: float
    B0_list: tuple
    chi_max: Optional[float]
    rho2_max: Optional[float]
    max_refocusing_pulses: Optional[int]

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"an envelope's name is a non-empty string (its provenance); got {self.name!r}")
        object.__setattr__(self, "band_hz", _finite(self.band_hz, "band_hz (Hz)", positive=True))
        object.__setattr__(self, "G_max", _finite(self.G_max, "G_max (T/m per axis)"))
        if self.B0_list is None or isinstance(self.B0_list, (str, bytes)) or np.ndim(self.B0_list) != 1:
            raise ValueError(f"an envelope's B0_list is a sequence of field strengths in tesla (empty for none); got "
                             f"{self.B0_list!r}")
        object.__setattr__(self, "B0_list", tuple(_finite(b, "B0_list entry (T)") for b in self.B0_list))
        if self.chi_max is not None:
            object.__setattr__(self, "chi_max", _finite(self.chi_max, "chi_max", positive=True))
        if self.rho2_max is not None:
            object.__setattr__(self, "rho2_max", _finite(self.rho2_max, "rho2_max (m/s)"))
        if self.max_refocusing_pulses is not None:
            n = self.max_refocusing_pulses
            if isinstance(n, bool) or int(n) != n or int(n) < 0:
                raise ValueError(f"an envelope's max_refocusing_pulses is a non-negative integer; got {n!r}")
            object.__setattr__(self, "max_refocusing_pulses", int(n))

    @property
    def B0_max(self):
        """The largest field strength (T) the field tier is certified up to, or None when ``B0_list`` is empty."""
        return max(self.B0_list) if self.B0_list else None

    def mode_count(self, T):
        """The bands ``K = ceil(2 band_hz T)`` a window of ``T`` seconds needs to hold this envelope's band
        (:func:`~dmipy_replay.replay.storage.mode_count`)."""
        from .storage import mode_count
        return mode_count(T, self.band_hz)

    def replace(self, **changes):
        """This envelope with ``changes`` (field names) stated in place of its own."""
        return type(self)(**{**self.to_dict(), **changes})

    def to_dict(self):
        """Every field, JSON-ready (``B0_list`` a list)."""
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        d["B0_list"] = list(d["B0_list"])
        return d

    @classmethod
    def from_dict(cls, d):
        """The envelope :meth:`to_dict` wrote. Every field must be present: a missing one is refused by name."""
        if isinstance(d, cls):
            return d
        names = [f.name for f in fields(cls)]
        missing = [n for n in names if n not in d]
        extra = sorted(set(d) - set(names))
        if missing or extra:
            raise ValueError(f"an envelope states exactly {names}; "
                             + (f"missing {missing}" if missing else "") + (f" unknown {extra}" if extra else ""))
        return cls(**{n: d[n] for n in names})

    def header_acquisition(self):
        """The envelope's part of ``replay_envelope.acquisition``: ``bound`` :data:`ENVELOPE_BOUND`, ``name``, ``band_hz``,
        ``G_max`` and ``B0_list``. A producer adds what the pack realised beside it (``max_refocusing_pulses`` of the
        field channel it stored, ``b_max``)."""
        return dict(bound=ENVELOPE_BOUND, name=self.name, band_hz=float(self.band_hz), G_max=float(self.G_max),
                    B0_list=[float(b) for b in self.B0_list])

    @classmethod
    def from_header(cls, meta):
        """The envelope a pack or layout header ``meta`` states (``replay_envelope``). A header with ``bound``
        :data:`ENVELOPE_BOUND` is read as stated; one with ``bound`` :data:`CLASS_HEADER_BOUND` by
        :data:`CLASS_HEADER_RULE`. Any other header -- no bound, or a battery of b values, which is no guarantee for a
        waveform -- is refused by name, as is one missing a field."""
        env = meta.get("replay_envelope") or {}
        acq = env.get("acquisition") or {}
        tissue = env.get("tissue") or {}
        ident = meta.get("id")
        bound = acq.get("bound")
        if bound == ENVELOPE_BOUND:
            missing = [k for k in ("name", "band_hz", "G_max", "B0_list") if acq.get(k) is None]
            if missing:
                raise ValueError(f"pack {ident!r} states an envelope without replay_envelope.acquisition."
                                 f"{', '.join(missing)}")
            name, band = acq["name"], acq["band_hz"]
        elif bound == CLASS_HEADER_BOUND:
            missing = [k for k in ("scanner", "G_max") if acq.get(k) is None]
            if missing:
                raise ValueError(f"pack {ident!r} declares the scanner class {acq.get('scanner')!r} without "
                                 f"replay_envelope.acquisition.{', '.join(missing)}")
            band = (meta.get("compression") or {}).get("temporal_bandwidth_hz")
            if band is None:
                raise ValueError(f"pack {ident!r} states the scanner class {acq['scanner']!r} and no stored band "
                                 f"(compression.temporal_bandwidth_hz), which the {CLASS_HEADER_RULE} rule reads as its "
                                 "envelope's band")
            name = str(acq["scanner"])
        else:
            raise ValueError(f"pack {ident!r} states no envelope (replay_envelope.acquisition.bound = {bound!r}): its "
                             "certificate is a battery of b values, which is no guarantee for a waveform. Walk the "
                             "substrate again with an envelope (walk(spec, ..., envelope=envelope_of(scanner, ...)))")
        rho = tissue.get("rho2_over_D_max")
        rho2_max = None
        if rho is not None:
            D = (meta.get("walk_params") or {}).get("diffusivity")
            if D is None:
                raise ValueError(f"pack {ident!r} states a contact bound rho2_over_D_max and no diffusivity "
                                 "(walk_params.diffusivity) to read it in m/s by")
            rho2_max = float(rho) * float(D)
        return cls(name=name, band_hz=band, G_max=acq["G_max"], B0_list=tuple(acq.get("B0_list") or ()),
                   chi_max=tissue.get("chi_max"), rho2_max=rho2_max,
                   max_refocusing_pulses=acq.get("max_refocusing_pulses"))


_AXES = "xyz"


def _class_number(v, *, positive):
    """``v`` as a float when it is a finite number (positive, or non-negative), else ``None``."""
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        return None
    v = float(v)
    return v if np.isfinite(v) and (v > 0.0 if positive else v >= 0.0) else None

def _class_moves(meta):
    """``(a, s)``: the time scale of a time-scaled view (``provenance.diffusivity_scaled.a``) and the size scale of a
    length-scaled view (``provenance.length_scaled.s``), each 1 for a header that is not such a view."""
    prov = meta.get("provenance") or {}
    ts, ls = prov.get("diffusivity_scaled"), prov.get("length_scaled")
    return (float(ts["a"]) if ts else 1.0), (float(ls["s"]) if ls else 1.0)

@dataclass(frozen=True)
class AcquisitionClass:
    """The acquisition class a class pack is certified for, ``replay_envelope.class`` as stated (the walk's, never moved
    by a view; a view's limits are the class's moved by :meth:`limits`). A request outside the class is refused by name
    as a known limit (RPK.md 11: surfaced, never extrapolated), on every waveform route, by four guards:

    * **G1, amplitude**: per axis ``a``, ``max |G_a| <= G_max[a]`` over the played gradient.
    * **G2, slew**: per axis, ``max |G_a[i + 1] - G_a[i]| / dt <= slew_max[a]``, measured on the waveform as built. The
      built waveform's samples are rounded to their storage type (float32), so a ramp built at exactly the limit reads back
      above it by the rounding of two samples: the guard admits ``slew_max[a]`` plus :meth:`slew_allowance`, two spacings
      of the storage type at the axis's largest sample over the sample step. No chosen tolerance enters.
    * **G3, refocusing**: the refocusing pulses of the waveform's whole RF schedule ``<= refocusing_pulses`` (the
      count is a property of the sequence; storage windows are segments of one walk).
    * **G4, diffusivity**: the diffusivity of the read (the pack's ``walk_params.diffusivity``, or the one a view is
      asked at, :meth:`~dmipy_replay.replay.replay.ReplayPack.at_diffusivity`) ``<= D_max``.

    The amplitude's allowance is one spacing of the storage type at the limit (a sample built at the limit rounds to
    within half a spacing of it). ``edges_on`` and ``raster`` are read and validated as numbers, and not guarded: the
    certificate's rows are the producer's, and the client holds the four limits above. Every comparison is written so
    that a NaN fails it."""
    G_max: tuple
    slew_max: tuple
    refocusing_pulses: int
    edges_on: int
    raster: float
    D_max: float

    @classmethod
    def from_header(cls, meta):
        """The class ``replay_envelope.class`` of a header ``meta`` states, or ``None`` when it states none: no
        ``replay_envelope.class``, or one carrying none of :data:`CLASS_KEYS` (a block of the field channel's inputs
        alone, beside an acquisition envelope, is read as that envelope). Any of the six keys makes the header a class
        pack's, and then each of them is required: a missing one (the first, in that order), or a value not of its kind
        (a non-finite number among them), is refused by name; other keys of the class are not read here."""
        klass = (meta.get("replay_envelope") or {}).get("class")
        if not isinstance(klass, dict) or not any(k in klass for k in CLASS_KEYS):
            return None
        for k in CLASS_KEYS:
            if k not in klass:
                raise ValueError(f"pack {meta.get('id')!r} states an acquisition class (replay_envelope.class) without "
                                 f"replay_envelope.class.{k}")
        out = {}
        for key in ("G_max", "slew_max"):
            v = klass[key]
            vals = [_class_number(x, positive=True) for x in v] if isinstance(v, (list, tuple)) and len(v) == 3 else None
            if vals is None or any(x is None for x in vals):
                raise ValueError(f"replay_envelope.class.{key}: {v!r} is not three positive finite numbers (one per axis)")
            out[key] = tuple(vals)
        for key, ok, what in (("refocusing_pulses", lambda n: n >= 0, "an integer at least 0"),
                              ("edges_on", lambda n: n in (0, 1, 2), "0, 1 or 2")):
            v = klass[key]
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or not ok(int(v)):
                raise ValueError(f"replay_envelope.class.{key}: {v!r} is not {what}")
            out[key] = int(v)
        for key in ("raster", "D_max"):
            v = _class_number(klass[key], positive=True)
            if v is None:
                raise ValueError(f"replay_envelope.class.{key}: {klass[key]!r} is not a positive finite number")
            out[key] = v
        return cls(**out)

    def limits(self, meta):
        """``(G_max, slew_max)``, each ``(3,)`` float64, the per-axis limits of the header ``meta`` read at: the class's
        own, moved by a view as every amplitude and frequency moves -- ``a`` and ``a^2`` on a time-scaled view (the
        waveform ``G(t)`` on the view is ``G(t' / a) / a`` on the walk), ``1 / s`` both on a length-scaled one (the view
        at ``G`` is the walk at ``s G``)."""
        a, s = _class_moves(meta)
        return np.asarray(self.G_max, np.float64) * a / s, np.asarray(self.slew_max, np.float64) * (a * a) / s

    @staticmethod
    def amplitude_allowance(limit, dtype):
        """One spacing of ``dtype`` at ``limit``: a sample built at the limit and stored in ``dtype`` reads back within
        half a spacing of it."""
        return float(np.spacing(np.asarray(limit, dtype)))

    @staticmethod
    def slew_allowance(G_peak, dt, dtype):
        """Two spacings of ``dtype`` at the axis's largest sample ``G_peak`` over the sample step ``dt``: the rounding of
        the two samples of a difference, each within half a spacing at most that of the largest one, divided by the
        step (a bound with a factor two to spare)."""
        return 2.0 * float(np.spacing(np.asarray(G_peak, dtype))) / float(dt)

    def check_gradient(self, G, dt, meta=None, *, via="", every_pose=False, dtype=None, scale=None, turned=False,
                       arrays=1):
        """Refuse, by name, a gradient ``G`` (``(..., n_t, 3)`` float64, T/m, sampled every ``dt`` seconds, in the
        SPECIMEN frame: the waveform as it acts on the stored coordinates) beyond the class's per-axis amplitude (G1) or
        slew (G2), at the limits of ``meta`` (:meth:`limits`; the class's own when ``None``). ``via`` is appended to a
        message (the view a header is). :func:`~dmipy_replay.replay.replay.check_class` forms ``G``, one way for every
        route, and states how it was formed:

        * ``dtype`` the built samples' type and ``scale`` (``(3,)``) the largest built sample whose rounding enters each
          specimen axis; ``arrays`` the built arrays a sample is formed from (2 for the total gradient less a magnet's
          own); ``turned`` when a rotation mixes the three built components into one axis.
        * The rounding of one specimen-frame sample is then at most ``arrays * k * spacing(scale) / 2`` with ``k =
          sqrt(3)`` for ``turned`` (a unit column has L1 norm at most ``sqrt(3)``) and 1 otherwise. The amplitude's
          allowance is twice that at ``max(limit, scale)``, one spacing per array and component; the slew's is twice that
          per sample difference over ``dt``: two spacings per array and component. No chosen tolerance enters.

        ``every_pose``: the read serves every rotation of the specimen (a pose expansion, a pose distribution). Over all
        rotations the largest component of ``R^T g(t)`` on an axis is ``|g(t)|``, exactly, so the waveform is held by the
        Euclidean norm of its gradient and of its slew against the SMALLEST per-axis limit, with ``turned`` allowances:
        a class with unequal per-axis limits serves a pose expansion only through its smallest limit. For a distribution
        of finitely many poses the criterion is sufficient (conservative), not exact."""
        G64 = np.asarray(G, np.float64)
        if dtype is None:
            dtype = G64.dtype
        dtype = np.dtype(dtype) if np.issubdtype(np.dtype(dtype), np.floating) else np.dtype(np.float64)
        G_lim, slew_lim = self.limits(meta or {})
        dt = float(dt)
        scale = np.abs(G64).reshape(-1, 3).max(axis=0, initial=0.0) if scale is None else np.asarray(scale, np.float64)
        k = arrays * (float(np.sqrt(3.0)) if (turned or every_pose) else 1.0)
        if every_pose:
            peak = float(scale.max())
            i = int(np.argmin(G_lim))
            g = float(np.linalg.norm(G64, axis=-1).max(initial=0.0))
            allow = k * self.amplitude_allowance(max(G_lim[i], peak), dtype)
            if not g <= G_lim[i] + allow:
                raise ValueError(f"G1 amplitude, every pose: the waveform's gradient reaches {g:.9g} T/m in norm, beyond the "
                                 f"smallest replay_envelope.class.G_max, [{i}] = {G_lim[i]:.9g} T/m (allowance {allow:.3g} "
                                 f"T/m): a pose expansion turns it onto every axis{via}")
            if G64.shape[-2] >= 2:
                r = float(np.linalg.norm(np.diff(G64, axis=-2), axis=-1).max(initial=0.0)) / dt
                j = int(np.argmin(slew_lim))
                allow = k * self.slew_allowance(peak, dt, dtype)
                if not r <= slew_lim[j] + allow:
                    raise ValueError(f"G2 slew, every pose: the waveform's gradient slews {r:.9g} T/m/s in norm, beyond the "
                                     f"smallest replay_envelope.class.slew_max, [{j}] = {slew_lim[j]:.9g} T/m/s (allowance "
                                     f"{allow:.3g} T/m/s): a pose expansion turns it onto every axis{via}")
            return
        for i, ax in enumerate(_AXES):
            g_ax = G64[..., i]
            g = float(np.abs(g_ax).max(initial=0.0))
            allow = k * self.amplitude_allowance(max(G_lim[i], float(scale[i])), dtype)
            if not g <= G_lim[i] + allow:
                raise ValueError(f"G1 amplitude: the waveform plays {g:.9g} T/m on axis {ax}, beyond "
                                 f"replay_envelope.class.G_max[{i}] = {G_lim[i]:.9g} T/m (allowance {allow:.3g} T/m: the "
                                 f"{dtype.name} rounding of its built samples){via}")
            if g_ax.shape[-1] < 2:
                continue
            r = float(np.abs(np.diff(g_ax, axis=-1)).max(initial=0.0)) / dt
            allow = k * self.slew_allowance(float(scale[i]), dt, dtype)
            if not r <= slew_lim[i] + allow:
                raise ValueError(f"G2 slew: the waveform slews {r:.9g} T/m/s on axis {ax}, beyond "
                                 f"replay_envelope.class.slew_max[{i}] = {slew_lim[i]:.9g} T/m/s (allowance {allow:.3g} "
                                 f"T/m/s: two {dtype.name} spacings at its largest built sample {float(scale[i]):.6g} T/m "
                                 f"over its step {dt:.6g} s){via}")

    def check_refocusing(self, n):
        """Refuse ``n`` refocusing pulses, the waveform's whole schedule, beyond the class's (G3)."""
        if not n <= self.refocusing_pulses:
            raise ValueError(f"G3 refocusing: the waveform plays {n} refocusing pulses, beyond "
                             f"replay_envelope.class.refocusing_pulses = {self.refocusing_pulses}")

    def check_diffusivity(self, D):
        """Refuse a read at the diffusivity ``D`` (m^2/s) beyond the class's ``D_max`` (G4)."""
        if not float(D) <= self.D_max:
            raise ValueError(f"G4 diffusivity: the read is at D = {float(D)!r} m^2/s, beyond "
                             f"replay_envelope.class.D_max = {self.D_max!r} m^2/s")


def envelope_of(scanner, *, B0_list=(), chi_max=None, rho2_max=None, max_refocusing_pulses=None):
    """The :class:`Envelope` of a scanner class from the catalogue (``acquisition/scanner_constants.json``):
    ``band_hz`` the class's certified band (``band.certified_band_hz``: the band every waveform the class can deliver
    needs, the closed-form certificate at the class's amplitude and slew) times
    :data:`~dmipy_replay.replay.storage.STORAGE_BAND_MARGIN`, ``G_max`` its gradient amplitude, ``name`` the name it was
    asked by (any of the catalogue's names for it). This is the one place a scanner's band rule is applied.

    The field and tissue bounds are not a scanner's: ``B0_list``, ``chi_max``, ``rho2_max`` and
    ``max_refocusing_pulses`` are stated here, and their defaults state that no such term is certified (an empty
    ``B0_list``, ``None``). A producer refuses a walk whose channels need a bound the envelope does not state.

    A class the catalogue holds no certified band for is refused by name: the band is a measured property of the class,
    never a guess from its amplitude or slew; state an :class:`Envelope` with its band instead."""
    from ..acquisition.scanners import ScannerLimits
    from .storage import STORAGE_BAND_MARGIN
    lim = ScannerLimits.of(scanner)
    if lim.certified_band_hz is None:
        raise ValueError(f"the catalogue holds no certified band for scanner class {lim.name!r}: its envelope's band is "
                         "measured and cited before a pack is stored for it (band.certified_band_hz); state an "
                         "Envelope(band_hz=...) for a band of your own")
    return Envelope(name=(scanner if isinstance(scanner, str) else str(lim.name)), band_hz=float(STORAGE_BAND_MARGIN) * float(lim.certified_band_hz),
                    G_max=float(lim.G_max), B0_list=tuple(B0_list), chi_max=chi_max, rho2_max=rho2_max,
                    max_refocusing_pulses=max_refocusing_pulses)


@dataclass(frozen=True)
class EnvelopePart:
    """The part of an :class:`Envelope` that follows from a substrate spec alone (:func:`envelope_part_of`): the
    field strengths ``B0_list``, the susceptibility scale ``chi_max`` and the surface relaxivity bound ``rho2_max``,
    each empty/``None`` where the spec states none. A walk built from a spec that states ``limits`` takes this part
    of its envelope from the spec; an envelope given separately must agree in it."""
    B0_list: tuple = ()
    chi_max: Optional[float] = None
    rho2_max: Optional[float] = None


def envelope_part_of(spec):
    """The part of an :class:`Envelope` that follows from a substrate spec (a
    :class:`~dmipy_replay.spec.substrate.SubstrateSpec` or its dict) -- what a walk built from the spec takes its
    envelope from when the spec states a ``limits`` block
    (:class:`~dmipy_replay.spec.substrate.Limits`):

    * ``B0_list`` is ``(max_field_T,)`` when the limits state ``max_field_T`` -- ONE entry, the largest field: a
      pack states one maximum field strength, and the certificate covers ``[0, max(B0_list)]`` because the field
      term is linear in ``B0 chi`` (:class:`Envelope`). Empty when the spec states no field limit.
    * ``chi_max`` is the largest ``|chi_iso| + |chi_aniso|`` over the spec's magnetic pools when the limits state
      ``max_field_T`` -- the largest susceptibility is read from the pools themselves; an unstated chi (null) is a
      replay knob and contributes nothing to the stated scale. Refused by name when that largest is not positive:
      the field limit then has no susceptibility scale to certify at. ``None`` when the spec states no field limit.
    * ``rho2_max`` is the relaxivity limit when the limits state ``max_surface_relaxivity_m_per_s``: the number
      itself, or the largest of a per-wall map (the envelope states one number for the whole pack; each wall's own
      limit is the finer statement in the spec). ``None`` when the spec states no relaxivity limit.

    A spec without a ``limits`` block gives the empty part: its envelope is given separately, as before. The spec is
    validated first (:func:`~dmipy_replay.spec.substrate.validate`), so an unknown key, a value that is not a
    positive finite number, a spec's own value above its limit, and a limit without the physics it limits are
    already refused by name."""
    from ..spec.substrate import SpecError, SubstrateSpec, validate
    d = spec.to_dict() if isinstance(spec, SubstrateSpec) else dict(spec)
    validate(d)
    lim = d.get("limits")
    if lim is None:
        return EnvelopePart()
    B0 = lim.get("max_field_T")
    B0_list: tuple = ()
    chi_max: Optional[float] = None
    if B0 is not None:
        B0_list = (float(B0),)
        scales = [sum(abs(float(c)) for c in (su.get("chi_iso"), su.get("chi_aniso")) if c is not None)
                  for su in (p.get("susceptibility") for p in d["pools"]) if su is not None]
        top = max(scales) if scales else 0.0
        if not top > 0.0:
            raise SpecError(f"limits.max_field_T is {B0!r} and no pool states a susceptibility value (every chi is "
                            f"null or 0): the field limit has no susceptibility scale to certify at")
        chi_max = float(top)
    rho = lim.get("max_surface_relaxivity_m_per_s")
    rho2_max = None
    if rho is not None:
        rho2_max = max(float(v) for v in rho.values()) if isinstance(rho, dict) else float(rho)
    return EnvelopePart(B0_list=B0_list, chi_max=chi_max, rho2_max=rho2_max)
