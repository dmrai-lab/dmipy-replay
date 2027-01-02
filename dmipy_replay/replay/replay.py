"""Replay packs (``.rpk``) and the compiled-scheme forward — the shared replay primitive.

A **replay pack** stores the state of one converged Monte-Carlo walk (walker trajectories in the bridge form:
per axis the two endpoints and the lowest ``K`` sine bands of the path pinned at both, plus a spin weight and
optional channels) so the
diffusion-weighted signal for *any* gradient waveform can be reconstructed without re-simulating. It is a
single ``safetensors`` file: the arrays are the tensors, the JSON metadata sits in the ``"rpk"`` header
key. Producers (e.g. the substrate generator) write them; consumers (dmipy-fit compartments, dmipy-design
waveform optimization) replay them.

The forward is exact and cheap. The signal is

    E = < w_i exp(i phi_i) > / < w_i > ,   phi_i(m) = gamma * dt * sum_t G_m(t) . r_i(t)

and because the phase is linear in position it is a contraction of the stored coefficients ``C_i`` (the two
endpoints and the ``K`` bands the walk accumulated, dmipy-sim's ``engine.accumulate``) with the waveform's
projection on the same basis,

    phi_i(m) = sum_{k,c} C_{i,k,c} * W_{m,k,c},

exact for every waveform inside the stored band. The projection ``W`` (= :func:`compile_scheme`) is independent of the walkers; each forward is
then one dense matmul ``C @ W`` + a weighted complex mean (:func:`replay_signal`). This is the SAME math
whether the acquisition is fixed and the substrate varies (fitting) or the substrate is fixed and the
waveform varies (design) — in the latter it is differentiable in ``G``, so it drives gradient-based
waveform/B1 optimization.

Surface relaxivity is exact, via the stored boundary local time (the C2 channel, bridge form): a
per-walker reweight by ``exp((rho2/D) * sum_t chi(t) ell_i(t))``, optionally coherence-gated by an
occupancy schedule ``chi`` (:func:`surface_logweight`). A tissue's ``rho1`` adds the longitudinal
term on the same channel, gated by the complement ``chi_parallel = active - chi`` (on while the
magnetisation is stored along B0, e.g. a stimulated echo's mixing time): the full contact weight is
``exp((rho2/D) * <chi, ell> + (rho1/D) * <chi_parallel, ell>)``, two calls of the same bridge
contraction summed -- no new channel, no new walk (dmipy-sim#574).
"""

import functools
import json
import warnings

from dataclasses import dataclass, fields, replace as _replace_dataclass

from functools import cached_property
from typing import Any, Callable

import numpy as np

import dmipy_replay.replay.contact_sum as _contact_sum
from .compression import c2_bands_K as _cx_bands_K
from .decoded import PackArrays
import dmipy_replay.replay.band_moments as _band_moments
import dmipy_replay.replay.position_integrals as _integrals
import dmipy_replay.replay.host_dither as _host_dither
import dmipy_replay.replay.terms as _terms
from .planning import CONTINUOUS_BAND_CAP, PLAN_TOL, ReadPlan, planned, waveform_band_need

from dmipy_analytic.constants import GAMMA

from ..acquisition.rf import RFSchedule
from .asked import counted
from ..spec.tissue import takes_tissue_dictionary, Tissue
from ..acquisition.scanner_sequence import Protocol, ScannerSequence, _gradient_profiles, collinearity_rtol

__all__ = ["ReplayPack", "read_rpk", "compile_scheme", "replay_signal", "replay_coefficients", "surface_logweight"]


def _admit_fidelity(meta, where, *, allow_uncertified):
    """Apply the shared fidelity check and attach its advisory to an opted-in header."""
    from .columnar import _UNCERTIFIED, refuse_fidelity_absent
    try:
        refuse_fidelity_absent(meta, where)
    except ValueError as exc:
        if not allow_uncertified or not str(exc).startswith("columnar_fidelity_absent: "):
            raise
        return dict(meta, uncertified=_UNCERTIFIED)
    return meta

def read_rpk(path, *, allow_uncertified=False, revision=None):
    """Read a replay pack: a local path, or ``hf://owner/name[@revision]/path.rpk`` on the Hub (``ReplayPack.load``;
    ``revision=`` beside an address that states another one is refused, and a local path has no revision to give).
    A header missing its per-voxel floor or grid is refused by name
    (``columnar_fidelity_absent``) unless ``allow_uncertified=True`` admits it with the advisory ``"uncertified pack"``.
    The pack's substrate spec and its declared and stored channels must still agree."""
    from .hub import is_hub_uri
    if is_hub_uri(path):
        return ReplayPack.load(path, allow_uncertified=allow_uncertified, revision=revision)
    if revision is not None:
        raise ValueError(f"{path}: revision={revision!r} names a revision of a dataset on the Hub; a local file has none")
    return _read_rpk(path, path, allow_uncertified=allow_uncertified)

def _read_rpk(path, source, *, allow_uncertified, manifest=None):
    from .header_columns import read_pack_container
    from .features import PACK_ROUTE, refuse_unsupported_features
    from .weights.pack import check_column_declaration, has_seeded_column

    def admit(meta, descriptors):
        refuse_unsupported_features(meta, source, route=PACK_ROUTE)
        from .weighted_field import check_escape_requirement
        check_escape_requirement(meta, descriptors)
        _host_dither.refuse_absent_field_requirement(meta, source)
        _refuse_predating(meta, source, tensors=descriptors)    # before the accuracy: no option opens such a pack
        meta = _admit_fidelity(meta, source, allow_uncertified=allow_uncertified)
        check_column_declaration(meta, descriptors)
        return meta

    arrays, meta = read_pack_container(path, admit=admit)
    # Writers can serialize the in-memory keys from before their windows were
    # joined. Derive the keys from the file's dither descriptors and window indices.
    arrays = {name: tensor for name, tensor in arrays.items()
              if name.rsplit("/", 1)[-1] not in (_host_dither.POSITION_KEY, _host_dither.FIELD_KEY)}
    pack = ReplayPack(arrays, meta, source=str(source))
    _terms.say(meta, source)
    if _integrals.only(meta):
        return pack
    if has_seeded_column(meta):
        from .weights.seeded import local_documents
        pack._seeded_documents = local_documents(path, manifest)
        _ = pack.weights
    pack.susceptibility_field
    return pack

REFUSED_KEYS = (("walk_params", "n_t"), ("walk_params", "dt_traj"), ("walk_params", "cell_size"), ("compression", "n_t"),
                ("compression", "dt_traj"), ("compression", "basis"))

REFUSED_CHANNEL_KEYS = ("susceptibility_path",)

REFUSED_COLUMN_KINDS = ("label", "fraction")

REFUSED_TENSORS = ("positions", "compartment", "boundary_local_time", "susc_field_basis", "dlog_boundary_unit",
                   "blt_counts", "blt_cols", "blt_qvals", "blt_dense_q", "susc_field_0", "susc_field_C", "susc_field_S",
                   "dct_coeffs", "modes", "blt_dct_coeffs")

REFUSED_TENSOR_INFIX = "_rle_"


def _channel_declared_absent(block):
    return isinstance(block, dict) and block.get("declared") == "absent"


def _stored_channel(channels, name):
    """Return a channel's metadata, including legacy blocks with no declaration."""
    block = channels.get(name)
    return None if _channel_declared_absent(block) else block


def _refuse_channel_mismatch(meta, where, channels, tensors, *, columnar):
    field = channels.get("susc_field_basis") or {}
    flag = (meta.get("replay_envelope") or {}).get("field")
    if flag is True and _channel_declared_absent(field):
        raise ValueError(f"{where}: field_flag_mismatch: replay_envelope.field is true but "
                         "compression.channels.susc_field_basis is declared absent")
    for channel, prefixes in (("susc_field_basis", ("susc_path_", "susc_grid_")),
                              ("boundary_local_time", ("blt_",))):
        tensor = next((name for name in tensors or () if str(name).rsplit("/", 1)[-1].startswith(prefixes)), None)
        if tensor is not None and _channel_declared_absent(channels.get(channel)):
            raise ValueError(f"{where}: channel_storage_mismatch: compression.channels.{channel} "
                             f"is declared absent but tensor {tensor} is stored")
        # Older columnar layouts use the flag for playback availability and can store unserved field rows.
        stored_field = field.get("declared") == "present" or (tensor is not None and not columnar)
        if channel == "susc_field_basis" and flag is False and stored_field:
            raise ValueError(f"{where}: field_flag_mismatch: replay_envelope.field is false but "
                             "compression.channels.susc_field_basis is present")


def _stores_running_sum(tensors):
    """Whether the stored names hold the contact as a running sum (a growth and a start for the first entry)."""
    bases = {str(t).rsplit("/", 1)[-1] for t in tensors}
    return {"blt_growth_e0", "blt_start_e0"}.issubset(bases)


def _refuse_surface_envelope(meta, where, tensors):
    """Admit a surface envelope according to its relaxivity bound.

    ``tensors`` holds the stored tensor names, or is ``None`` when the caller read the header alone. Then only what
    the header declares is judged; an empty collection means a file without tensors.

    A positive bound with a false flag raises ``surface_flag_mismatch``.
    A positive bound with a true flag requires stored contact columns, else
    admission raises ``surface_promise_without_channel``.
    A zero bound admits either boolean flag. Older packs used true for stored,
    unserved contact, and the zero bound already refuses positive relaxivity reads.
    """
    env = meta.get("replay_envelope") or {}
    flag = env.get("surface_relaxivity")
    tissue = env.get("tissue") or {}
    bound = tissue.get("rho2_over_D_max")
    path = "replay_envelope.tissue.rho2_over_D_max"
    channels = (meta.get("compression") or {}).get("channels") or {}
    contact = channels.get("boundary_local_time") or {}
    names_known = tensors is not None
    has_endpoints = names_known and ({"blt_start", "blt_endpoint"}.issubset(tensors) or _stores_running_sum(tensors))
    if ("rho2_over_D_max" not in tissue and (flag is None or flag is False)
            and contact.get("declared") != "present" and not has_endpoints):
        return
    if (not isinstance(bound, (int, float)) or isinstance(bound, bool)
            or not np.isfinite(bound) or bound < 0):
        raise ValueError(f"surface_flag_mismatch: {where}: {path} must be a finite nonnegative number, got {bound!r}")
    served = bound > 0
    if not isinstance(flag, bool) or (served and flag is False):
        raise ValueError(f"surface_flag_mismatch: {where}: replay_envelope.surface_relaxivity is {flag!r} "
                         f"with {path} = {bound!r}; expected {'True' if served else 'a boolean'}")
    if served:
        declared_absent = "declared" in contact and contact["declared"] != "present"
        if declared_absent or (names_known and not has_endpoints):
            raise ValueError(f"surface_promise_without_channel: {where}: {path} is positive and "
                             "compression.channels.boundary_local_time is not stored")
    if flag is True and _channel_declared_absent(contact):
        raise ValueError(f"surface_flag_mismatch: {where}: replay_envelope.surface_relaxivity is true but "
                         "compression.channels.boundary_local_time is declared absent")


def _refuse_predating(meta, where, tensors=None, *, columnar=False):
    """Refuse, by name, a pack this revision does not read (RPK.md 9.5.1): a header with ``n_t`` or ``dt_traj`` (in
    ``walk_params``, its window table or ``compression``), ``compression.basis``, ``walk_params.cell_size``, the
    channel ``susceptibility_path``, a field channel carrying ``iso_P_zz`` (the thirteenth component is never stored), the codec ``identity``, no ``walk_params.block``, or a field channel without
    ``walk_params.qv.field_increments`` (its field read charged by a retired rule); a tensor of the registry's
    refused forms among ``tensors`` (their names; a window's ``s{i}/`` prefix is read through). Its tensors are not
    decoded: a coefficient read against the wrong basis is a plausible number, not an error. A pack is never
    converted; it is walked again. ``tensors=None`` is a header-only check: the rules that need the stored names are
    left to the call that has them."""
    wp = meta.get("walk_params") or {}
    cx = meta.get("compression") or {}
    found = [f"{a}.{b}" for a, b in REFUSED_KEYS if b in (wp if a == "walk_params" else cx)]
    found += [f"walk_params.windows.{k}" for k in ("n_t", "dt_traj") if k in (wp.get("windows") or {})]
    chans = cx.get("channels") or {}
    found += [f"compression.channels.{k}" for k in REFUSED_CHANNEL_KEYS
              if k in chans and not _channel_declared_absent(chans[k])]
    field = _stored_channel(chans, "susc_field_basis")
    sfb = field or {}
    found += [f"compression.channels.susc_field_basis.{k}" for k in ("n_t", "dt") if k in sfb]
    if sfb.get("iso_P_zz") == "stored" or "iso_P_zz" in (sfb.get("channels") or []):       # RPK.md 5.3: iso_P_zz is never stored
        found.append("compression.channels.susc_field_basis carrying iso_P_zz")
    for col in (chans.get("compartment") or {}).get("columns") or []:
        if col.get("kind") in REFUSED_COLUMN_KINDS:
            found.append(f"compression.channels.compartment.columns[{col.get('name')}].kind = {col['kind']}")
    if cx.get("method") == "identity":
        found.append("compression.method = identity")
    for key in tensors or ():
        base = str(key).split("/")[-1]
        if base in REFUSED_TENSORS or REFUSED_TENSOR_INFIX in base:
            found.append(f"the tensor {key}")
    if not found and "block" not in wp:
        found.append("no walk_params.block")
    if not found and field is not None and "field_increments" not in (wp.get("qv") or {}):
        found.append("no walk_params.qv.field_increments")
    if found:
        raise ValueError(f"{where}: This pack carries `{found[0]}`, which this revision does not read; re-walk the pack "
                         "with a conformant producer. A pack is never converted."
                         + (f" (Also: {', '.join(found[1:])}.)" if found[1:] else ""))
    _contact_sum.admit(meta, where, tensors)
    _refuse_surface_envelope(meta, where, tensors)
    _refuse_channel_mismatch(meta, where, chans, tensors, columnar=columnar)


@dataclass(frozen=True)
class ScannerField:
    """What a replay reads from its one ``scanner=`` knob: the static field's strength in tesla (``None``
    for no field) and the patient-frame unit vector it points along, plus the machine's name for provenance.

    The direction is not a labelling detail. A susceptibility field is not isotropic and neither is the
    phase it produces: an anisotropic susceptibility depends on the angle between the source and B0, so the
    field's direction enters every contraction. A bare strength carries no direction and keeps the
    conventional bore geometry -- B0 along the bore, the patient's head-foot axis -- which is right for every
    cylindrical magnet and wrong for a bi-planar one, where B0 runs across the patient; such a machine is
    given as a :class:`~dmipy_replay.acquisition.scanners.ScannerLimits` and declares ``b0_axis``.
    """
    B0: object = None
    axis: tuple = (0.0, 0.0, 1.0)
    name: str = None


def scanner_field(scanner):
    """Resolve ``scanner=`` -- ``None``, a field strength in tesla, or a
    :class:`~dmipy_replay.acquisition.scanners.ScannerLimits` -- into a :class:`ScannerField`. A name is refused:
    resolving it is the catalogue's job (``ScannerLimits.of``), not a replay's."""
    if scanner is None:
        return ScannerField()
    from ..acquisition.scanners import ScannerLimits
    if isinstance(scanner, ScannerLimits):
        if scanner.field_T is None:
            raise ValueError(f"the catalogue knows no field strength for {scanner.name!r}; give the field in tesla")
        axis = (0.0, 0.0, 1.0)
        if scanner.b0_axis is not None:
            v = np.asarray(scanner.b0_axis, dtype=np.float64)
            axis = tuple(float(x) for x in v / np.linalg.norm(v))
        return ScannerField(B0=float(scanner.field_T), axis=axis, name=scanner.name)
    if isinstance(scanner, str):
        raise TypeError("scanner is a ScannerLimits (ScannerLimits.of('connectom')) or a field strength in tesla, not a name")
    return ScannerField(B0=float(scanner))


def declared_susceptibility_field(meta, *, has_field):
    """The susceptibility field (``"present"`` / ``"absent"``) a pack's (or a layout's) metadata ``meta`` declares
    through its embedded substrate spec's pools, with ``has_field`` whether it stores the field channel (C3):
    :func:`~dmipy_replay.spec.substrate.susceptibility_field_of`, which refuses a pack without an embedded spec and
    every disagreement between magnetic pools, the ``"field"`` tier and the stored channel.
    A CLASS pack can explicitly omit field playback for a magnetic substrate."""
    from ..spec.substrate import susceptibility_field_of
    from .envelope import AcquisitionClass
    channels = (meta.get("compression") or {}).get("channels") or {}
    class_absent = (not has_field and _channel_declared_absent(channels.get("susc_field_basis"))
                    and AcquisitionClass.from_header(meta) is not None)
    field = susceptibility_field_of(meta.get("substrate"), stores_field=None if class_absent else has_field,
                                    name=meta.get("id"))
    return "absent" if class_absent else field


@dataclass(frozen=True)
class FieldTerm:
    """The susceptibility term of one replay, as :func:`field_term` resolves it: the static field ``B0`` (tesla) and
    its direction ``axis`` in the machine's frame, with the tissue's ``chi_iso`` / ``chi_aniso``. ``B0`` is
    ``None`` when the term is identically zero -- a substrate with nothing magnetic, a tissue with no
    susceptibility, or a field of zero tesla -- and every route then reads no field channel at all."""
    B0: object = None
    axis: tuple = (0.0, 0.0, 1.0)
    chi_iso: float = 0.0
    chi_aniso: float = 0.0

    @property
    def active(self):
        return self.B0 is not None


def field_term(declared, tissue, scanner, envelope=None):
    """The susceptibility term a substrate's field, a tissue and a scanner give together: the one place a tissue's
    ``chi_iso`` / ``chi_aniso`` meets a substrate's susceptibility field ``declared`` (``"present"`` / ``"absent"``:
    a pack's from its spec's pools, :func:`declared_susceptibility_field`; an analytic or inert phantom substrate's
    ``"absent"`` by kind, :data:`~dmipy_replay.phantom.substrates.FIELD_BY_KIND`) and a scanner's ``B0``. Every replay
    route resolves its field here -- :meth:`ReplayPack._prepare` for the routes that read a tissue with the walk,
    :meth:`~dmipy_replay.replay.study.Primitives.reduction_terms` for those that apply it to contracted primitives (the
    study, the columnar image, the time-segment layout) -- so the rule holds on all of them:

    * ``"absent"``: susceptibility playback is unavailable. A non-zero tissue
      ``chi_iso`` or ``chi_aniso`` is refused by name; any ``B0``, of any strength along any axis, is accepted
      and has no effect.
    * ``"present"``: a non-zero tissue chi needs a field to act in, so one given with ``scanner=None`` is refused.
      A zero or absent chi at any ``B0`` is a field term of zero. With a field ``envelope`` (``{"B0_max",
      "B0_chi_max"}``, a pack's :attr:`ReplayPack.field_envelope`), a term at a ``B0`` above ``B0_max`` or a
      ``|B0| (|chi_iso| + |chi_aniso|)`` above the certified ``B0_chi_max`` is refused, naming both.

    Returns a :class:`FieldTerm`, inactive (``B0`` None) whenever the term is zero."""
    from ..spec.substrate import SUSCEPTIBILITY_FIELD
    if declared not in SUSCEPTIBILITY_FIELD:
        raise ValueError(f"a substrate's susceptibility field is one of {SUSCEPTIBILITY_FIELD}; got {declared!r}")
    f = scanner_field(scanner)
    chi = {k: getattr(tissue, k, None) for k in ("chi_iso", "chi_aniso")}
    given = {k: float(v) for k, v in chi.items() if v is not None and float(v) != 0.0}
    if declared == "absent":
        if given:
            raise ValueError(
                f"the tissue gives {', '.join(f'{k} = {v:.4g}' for k, v in given.items())}, and this replay "
                "declares its susceptibility field absent. Replay it with a tissue without chi_iso / chi_aniso "
                "(a B0 is accepted and has no effect)")
        return FieldTerm(axis=f.axis)
    if not given:
        return FieldTerm(axis=f.axis)
    if f.B0 is None:
        raise ValueError(
            f"the tissue gives {', '.join(f'{k} = {v:.4g}' for k, v in given.items())} and no scanner field "
            "(scanner=None): a susceptibility acts only in a B0, and replaying it without one drops the substrate's "
            "field from the signal. Give scanner= (a ScannerLimits or a field strength in tesla), or a tissue without "
            "chi_iso / chi_aniso for the field-free signal")
    if float(f.B0) == 0.0:
        return FieldTerm(axis=f.axis)
    term = FieldTerm(B0=float(f.B0), axis=f.axis, chi_iso=given.get("chi_iso", 0.0), chi_aniso=given.get("chi_aniso", 0.0))
    if envelope is not None:
        B0, top = abs(term.B0), float(envelope["B0_max"])
        if B0 > top * (1.0 + 1e-9):
            raise ValueError(f"B0 = {B0:.4g} T is beyond the {top:.4g} T this pack's field tier is certified at "
                             "(replay_envelope.acquisition.B0_list): replay within it")
        scale, cert = B0 * (abs(term.chi_iso) + abs(term.chi_aniso)), float(envelope["B0_chi_max"])
        if scale > cert * (1.0 + 1e-9):
            raise ValueError(f"B0 (|chi_iso| + |chi_aniso|) = {scale:.4g} T is beyond the certified field scale "
                             f"{cert:.4g} T (the largest B0_list entry times replay_envelope.tissue.chi_max): replay "
                             "a smaller susceptibility or field")
    return term


#: Relative tolerance on a waveform's per-axis gradient amplitude against ``G_max``: the waveform's samples are
#: float32, so a lobe built at exactly ``G_max`` reads back to float32's rounding.
GRADIENT_RTOL = 1e-6


def _views(meta):
    """The views a header ``meta`` is, as a refusal names them: a length-scaled view (:meth:`ReplayPack.at_length_scale`,
    its limits over ``s``), a time-scaled view (:meth:`ReplayPack.at_diffusivity`, the band and the amplitude times
    ``a``), both, or none (an empty list)."""
    prov = meta.get("provenance") or {}
    ls, ts = prov.get("length_scaled"), prov.get("diffusivity_scaled")
    views = []
    if ls:
        views.append(f"length-scaled view, s = {float(ls['s']):.4g}: the pack's limits over s")
    if ts:
        views.append(f"time-scaled view, a = {float(ts['a']):.4g}: the pack's band and G_max times a")
    return views


def _view_of(meta):
    """How a refusal names the header's envelope: the pack's, or a view's moved one (:func:`_views`)."""
    views = _views(meta)
    return f" ({'; '.join(views)}, replay_envelope.acquisition)" if views else " (replay_envelope.acquisition)"


def check_acquisition_envelope(meta, waveform, *, field_active=False):
    """Refuse, by name, a waveform outside the :class:`~dmipy_replay.replay.envelope.Envelope` a pack states (RPK.md 11:
    a request inside the envelope is guaranteed, one outside is surfaced, never extrapolated). The envelope is
    :meth:`Envelope.from_header` of ``meta``; a header that states none (no ``bound``, or a battery of b values) is
    refused.

    * ``G_max``: the largest played gradient (:attr:`ScannerSequence.played_gradient`, the coils' own) on any axis,
      within :data:`GRADIENT_RTOL`; or, where the file states what it carries in any one direction (``acquisition.G_length`` of
      ``fidelity.carries``, :mod:`~dmipy_replay.replay.gradient_limit`), the length of the gradient's vector at every instant.
    * ``max_refocusing_pulses``: where the pack stores a field channel and the request has a field term
      (``field_active``), the schedule's refocusing pulses within any one storage window
      before or at the last readout (binned by ``walk_params.windows.T``) must fit the certified depth
      of each storage window.

    The waveform's band is held to ``band_hz`` where the band is measured, against the pack's bands
    (:meth:`ReplayPack._check_band`, :meth:`~dmipy_replay.replay.columnar.ColumnarPack.bands_for`). The field strength and
    the susceptibility are held to the envelope by :func:`field_term`, where they act: a ``B0`` is certified over the
    range up to the largest ``B0_list`` entry (:attr:`ReplayPack.field_envelope`). No slew is checked: no term of the
    certificate depends on a waveform's slew except through the band its ramps need.

    A view (:meth:`ReplayPack.at_length_scale`, :meth:`ReplayPack.at_diffusivity`) carries its moved ``G_max`` and
    ``band_hz`` in the same header keys and is held to them by this function; its refusals name the view. Returns the
    :class:`Envelope`."""
    from .envelope import Envelope
    env = Envelope.from_header(meta)
    via = _view_of(meta)
    played = np.asarray(getattr(waveform, "played_gradient", waveform.G), np.float64)
    g = float(np.abs(played).max(initial=0.0))
    if g > env.G_max * (1.0 + GRADIENT_RTOL):
        longest = _gradient_length(meta)
        length = float(np.sqrt((played ** 2).sum(axis=-1)).max(initial=0.0))
        if longest is None or length > longest * (1.0 + GRADIENT_RTOL):
            beside = "" if longest is None else f", and {length:.4g} T/m in all, beyond the {longest:.4g} T/m it carries in any one direction"
            raise ValueError(f"the waveform plays {g:.4g} T/m on one axis, beyond the G_max = {env.G_max:.4g} T/m per axis of "
                             f"the envelope {env.name!r} this pack is certified for{beside}{via}")
    if field_active and env.max_refocusing_pulses is not None:
        t = _refocusing_to_readout(waveform)
        win = (meta.get("walk_params") or {}).get("windows") or {}
        per_window = win.get("n") is not None and int(win["n"]) > 1      # a header with no windows is one window
        n = int(np.bincount(np.floor(t / float(win["T"]) * (1.0 + 1e-12)).astype(np.int64)).max(initial=0)) if per_window and t.size \
            else int(t.size)
        if n > env.max_refocusing_pulses:
            where = f" within one {float(win['T']) * 1e3:.4g} ms storage window" if per_window else ""
            raise ValueError(f"the waveform plays {n} refocusing pulses{where} with a field term, beyond the "
                             f"{env.max_refocusing_pulses} this pack's field channel is certified for "
                             "(replay_envelope.acquisition.max_refocusing_pulses)")
    return env



def _gradient_length(meta):
    """The longest gradient vector (T/m) the file carries in any direction, the ``value`` of ``fidelity.carries["acquisition.G_length"]``, or None."""
    stated = ((meta.get("fidelity") or {}).get("carries") or {}).get("acquisition.G_length")
    return None if stated is None else float(stated["value"])


def _move_gradient_length(meta, factor):
    """The header ``meta`` of a view, its longest gradient vector times ``factor`` as its ``G_max`` is."""
    if _gradient_length(meta) is not None:
        carried = dict(meta["fidelity"]["carries"])
        carried["acquisition.G_length"] = dict(carried["acquisition.G_length"], value=_gradient_length(meta) * factor)
        meta["fidelity"] = dict(meta["fidelity"], carries=carried)


def check_class(meta, waveform=None, *, rotation=None, every_pose=False):
    """THE one hold of a read of a class pack (header ``meta``) to its class
    (:class:`~dmipy_replay.replay.envelope.AcquisitionClass`): the read's diffusivity (G4) always, and with a
    ``waveform`` the amplitude (G1) and slew (G2) of its played gradient as built and the refocusing pulses through its last
    readout (G3), each at the limits of the view the header is.

    The class's per-axis limits are held in the SPECIMEN frame -- the waveform as it acts on the stored coordinates --
    because the class's rows bound the error of coefficients stored per specimen axis: ``rotation`` (a pose, as
    :meth:`ReplayPack.pose_rotation` gives it) takes the waveform there, ``G @ R`` per sample. A read that serves every
    rotation (a pose expansion or distribution) gives ``every_pose``: the rotation-invariant hold of
    :meth:`~dmipy_replay.replay.envelope.AcquisitionClass.check_gradient`, exact over all rotations and sufficient
    (conservative) for a distribution of finitely many poses (``Distribution.pose(I)`` is held over every pose, the
    matrix ``I`` at that pose). Returns whether ``meta`` is a class pack's (``False``, and nothing checked, otherwise).

    ONE ARITHMETIC: every route hands this function the waveform as built, and it alone forms the held quantity -- the
    built total gradient less the magnet's own (``imposed_gradient``), in float64 from the stored samples, then turned
    by ``rotation`` in float64 -- and states that formation to the guard, whose allowances are derived for it."""
    from .envelope import AcquisitionClass
    klass = AcquisitionClass.from_header(meta)
    if klass is None:
        return False
    if waveform is not None:
        views = _views(meta)
        G, imposed = _built_gradient(waveform)
        dtype = G.dtype
        played = np.asarray(G, np.float64)                   # one formation for every route: float64 from the built
        arrays = 1                                           # samples, the magnet's own taken out, then turned
        if imposed is not None:
            played = played - np.asarray(imposed, np.float64)
            arrays = 2
        built = [np.abs(np.asarray(a, np.float64)).reshape(-1, 3) for a in (G, imposed) if a is not None]
        turned = rotation is not None and not every_pose
        if turned or every_pose:
            scale = np.full(3, max(float(b.max(initial=0.0)) for b in built))
        else:
            scale = np.max([b.max(axis=0, initial=0.0) for b in built], axis=0)
        if turned:
            played = played @ np.asarray(rotation, np.float64)
        klass.check_gradient(played, waveform.dt, meta, via=f" ({'; '.join(views)})" if views else "",
                             every_pose=every_pose, dtype=dtype, scale=scale, turned=turned, arrays=arrays)
        rf = getattr(waveform, "rf", None)
        klass.check_refocusing(0 if rf is None else int(_refocusing_to_readout(waveform).size))
    klass.check_diffusivity((meta.get("walk_params") or {}).get("diffusivity"))
    return True

def _built_gradient(waveform):
    """``(G, imposed)``: a waveform's built samples, its total gradient and the magnet's own part of it (``None`` when
    there is none), as stored; the coils' gradient is their difference."""
    G = np.asarray(waveform.G)
    if not np.issubdtype(G.dtype, np.floating):
        G = G.astype(np.float64)
    imposed = getattr(waveform, "imposed_gradient", None)
    return G, (None if imposed is None else np.asarray(imposed))

def refuse_class_route(meta, route):
    """Refuse, by name, a class pack (header ``meta``, :class:`~dmipy_replay.replay.envelope.AcquisitionClass`) on a
    ``route`` that does not hold a read to the class; a header that is not a class pack's passes."""
    from .envelope import AcquisitionClass
    if AcquisitionClass.from_header(meta) is not None:
        raise ValueError(f"class: {route} does not serve a class pack (replay_envelope.class); read it as a ReplayPack, "
                         "whose reads are held to its class")


def field_envelope_of(meta):
    """:attr:`ReplayPack.field_envelope` of a header ``meta`` (a pack's, or a columnar layout's)."""
    env = meta.get("replay_envelope") or {}
    tissue = env.get("tissue") or {}
    unknown = set(tissue) - {"rho2_over_D_max", "chi_max"}
    if unknown:
        raise ValueError(f"this pack's replay_envelope.tissue declares {sorted(unknown)}; it takes only "
                         "rho2_over_D_max and chi_max")
    chi, B0s = tissue.get("chi_max"), (env.get("acquisition") or {}).get("B0_list")
    if chi is None or not B0s:
        return None
    return dict(B0_max=float(max(B0s)), chi_max=float(chi), B0_chi_max=float(max(B0s)) * float(chi))


def _numpy_bloch():
    """The numpy vector-Bloch propagator, the reference (:func:`~dmipy_replay.replay.bloch.replay_bloch`)."""
    from .bloch import replay_bloch
    return replay_bloch


def _jax_bloch():
    """The JAX vector-Bloch propagator (:func:`~dmipy_replay.replay.bloch_jax.replay_bloch_jax`), the ``jax`` extra."""
    from .bloch_jax import replay_bloch_jax
    return replay_bloch_jax


def _pose_matrix(pose):
    """A specimen pose as a 3x3 rotation, from a matrix or an object with ``.rotation``; ``None`` stays ``None``."""
    if pose is None:
        return None
    R = getattr(pose, "rotation", pose)
    return np.asarray(R, np.float64).reshape(3, 3)


class ReplayPack:
    """A replay pack: the channel ``arrays`` plus ``meta``, with ``load`` / ``save`` and the one
    consume path, :meth:`replay`. Accessors mirror the walk parameters (``n_t``, ``dt``, ``K``,
    ``n_walkers``) and the tiers carried (``has_relaxation``, ``has_surface``, ``has_field``)."""

    _seeded_documents: dict[str, Any]
    _column_prefix: int | tuple[str, int]
    overrides: list = []        # what the last read given a tissue DICTIONARY overrode, as Substrate.overrides (assigned, never mutated)

    @staticmethod
    def open(uri, workers=8, *, allow_uncertified=False, revision=None):
        """A pack open by reference. ``hf://owner/name[@revision]/path.rpk`` (the revision a commit sha, a tag or a branch,
        percent-encoded where it has a slash; ``revision=`` may give it instead, and two that differ are refused; main
        without either) is a single pack on the Hub, a
        :class:`~dmipy_replay.replay.remote.RemotePack`: it plans an acquisition from the file's header and fetches by HTTP
        range only the tensors the plan names (``load()`` downloads the whole file). Any other ``uri`` is the columnar layout
        (a directory, or ``hf://owner/name[@revision]/prefix`` on the Hub), open by reference:
        a :class:`~dmipy_replay.replay.columnar.ColumnarPack`, whose ``view`` gives a :class:`ReplayPack` of the rows
        and bands an acquisition needs and whose ``image`` replays a whole grid in one pass over the rows. A pack whose
        header states no certified per-voxel floor is refused by name (``columnar_fidelity_absent``) unless
        ``allow_uncertified`` is stated; its plans and views are then labelled ``"uncertified pack"``
        (:class:`~dmipy_replay.replay.columnar.ColumnarPack`)."""
        from .hub import is_hub_uri
        if is_hub_uri(uri) and uri.endswith(".rpk"):
            from .remote import RemotePack
            return RemotePack(uri, allow_uncertified=allow_uncertified, revision=revision)
        from .columnar import open_columnar
        from .features import COLUMNAR_REFERENCE_ROUTE
        return open_columnar(uri, workers=workers, allow_uncertified=allow_uncertified,
                             route=COLUMNAR_REFERENCE_ROUTE, revision=revision)

    #: the per-voxel limit the certificate PROMISES for this pack's weighted reads
    #: (:class:`~dmipy_replay.replay.weights.reader.CertificateLimit`): a view of a certified columnar object carries
    #: its layout's, read from ``certificate.json`` ``figures.sd_limit`` when the layout was opened
    #: (:attr:`~dmipy_replay.replay.columnar.ColumnarPack.certificate_limit`); None for an ``.rpk`` pack, whose header
    #: states no per-voxel limit (:func:`~dmipy_replay.replay.weights.reader.certified_floor_max`). A pack derived from
    #: this one (its walkers, a window, a scaled view) keeps it: a derived read is never held to a looser limit
    certificate_limit = None

    #: what a pack read from the Hub was read at (:class:`~dmipy_replay.replay.hub.Pinned`: repository, path and the FULL
    #: commit sha; ``pinned.uri`` is the address that reopens exactly it); None for a local file
    pinned = None

    #: the vector-Bloch propagators by name: a factory returning the function (``bloch.replay_bloch``'s arguments)
    BLOCH_BACKENDS = {"numpy": lambda: _numpy_bloch(), "jax": lambda: _jax_bloch()}

    @staticmethod
    def _as_distribution(orientation):
        """``orientation=`` as a distribution of poses (a :class:`~dmipy_replay.replay.so3.Distribution`, or an
        :class:`~dmipy_replay.replay.fod.FOD` read as an axis density), or None when it names a single pose."""
        return _as_distribution(orientation)

    _can_read_start_rows = True
    _reference_loader: Callable[[], dict | None] | None = None
    _plain_start_pools: tuple[int, ...]

    def __init__(self, arrays, meta, source=None):
        self.meta = dict(meta)
        self.source = source
        _integrals.check(self.meta, arrays)
        self.arrays = arrays
        chan = ((self.meta.get("compression") or {}).get("channels") or {}).get("boundary_local_time")
        if _contact_sum.is_contact_sum(chan):
            _contact_sum.check_arrays(chan, arrays)

    @property
    def arrays(self):
        """The pack's tensors by name, a :class:`~dmipy_replay.replay.decoded.PackArrays`: assigning a mapping gives the
        pack its tensors with an empty decoded cache. The weight column has independent storage and is read by
        :attr:`weights`. A pack whose positions or field are stored with subtractive dither gets its rows' dither keys
        here (:func:`~dmipy_replay.replay.host_dither.attach_keys`), its header's records checked first."""
        return self._arrays

    @arrays.setter
    def arrays(self, arrays):
        from .codec import expand
        from .host_dither import attach_keys
        from .weights.pack import is_column_tensor
        self._column_tensors = {k: v for k, v in arrays.items() if is_column_tensor(k)}
        self._column = None
        self._arrays = PackArrays(attach_keys(expand({k: v for k, v in arrays.items() if not is_column_tensor(k)}, self.meta),
                                              self.meta, str(self.source or self.meta.get("id"))))

    _columnar_view = False

    @property
    def weights(self):
        """The replay pack's weight column (:class:`~dmipy_replay.replay.weights.read.WeightsColumn`), its streams pulled
        only when a weighted read needs them, or ``None`` where the replay pack carries none (it serves the permeability
        it was walked at only). Refused by name (``weights_column_inconsistent``) where the tier flag
        ``replay_envelope.permeability_weights``, the channel block and the tensors disagree, or the column is of
        another walker count."""
        if self._column is None:
            from .weights.pack import ArraySource, column_block, pack_column
            from .weights.column import CodecRefusal
            if column_block(self.meta, self._column_tensors) is None:
                return None
            n_col = int(self.meta["compression"]["channels"]["permeability_weights"]["header"]["n_walkers"])
            held = getattr(self, "_column_prefix", None)
            if isinstance(held, tuple):
                raise CodecRefusal("weights_column_inconsistent", f"walkers {held[1]}.. are not a walker prefix: the "
                                   "column is read on its first walkers only")
            n = n_col if held is None else held
            if n != self.n_walkers:
                raise CodecRefusal("weights_column_inconsistent", f"the column reads {n} walkers, the replay pack holds "
                                   f"{self.n_walkers}")
            self._column = pack_column(self.meta, ArraySource(self._column_tensors), n,
                                       **getattr(self, "_seeded_documents", {}))
        return self._column

    def _carry_reference(self, view):
        from .weights.pack import ArraySource, CHANNEL, FLAG, resolve_header

        if (self.meta.get("replay_envelope") or {}).get(FLAG) is not True:
            return
        view._reference_loader = self._reference_loader
        view._columnar_view = self._columnar_view
        if hasattr(self, "_plain_start_pools"):
            view._plain_start_pools = self._plain_start_pools
        block = ((self.meta.get("compression") or {}).get("channels") or {}).get(CHANNEL)
        if view._reference_loader is None and block is not None:
            tables = self._column_tensors
            view._reference_loader = lambda: resolve_header(block["header"], ArraySource(tables))

    @property
    def decoded_bytes(self):
        """Bytes of decoded coefficient arrays this pack holds (:meth:`release_decoded`)."""
        return self.arrays.decoded.nbytes

    @property
    def decode_budget(self):
        """Bytes of decoded arrays this pack may hold, settable (``None`` gives the choice back to the machine). Unless set:
        :data:`~dmipy_replay.replay.decoded.DECODE_BUDGET_BYTES` (1 GiB), and more while as much memory as all packs hold together stays free. The readers (:func:`~dmipy_replay.replay.compression.read_position_coeffs`,
        dmipy-sim's ``replay.bank.susc_path_coeffs``, :func:`~dmipy_replay.replay.compression.bridge_bands`,
        :func:`~dmipy_replay.replay.compression.occupancy_events`) decode each selection of the pack's stored tensors once
        and every later call of :meth:`replay`, :meth:`walker_signals`, :meth:`walker_phases` and the rest reads the
        held read-only array; an array that does not fit beside what is held is decoded on every call, as
        without the cache, and the pack says so once (:class:`~dmipy_replay.replay.decoded.UnpackedAgain`). The windows of a pack share its budget, and a view, prefix or any other pack built from this
        one holds its own."""
        return self.arrays.decoded.allowed()

    @decode_budget.setter
    def decode_budget(self, nbytes):
        self.arrays.decoded.budget = None if nbytes is None else int(nbytes)

    def release_decoded(self):
        """Drop every decoded array this pack (and its windows) holds; the next read decodes again."""
        self.arrays.decoded.clear()

    @classmethod
    def load(cls, path, *, windows=None, allow_uncertified=False, revision=None, **kw):
        """Read a ``.rpk`` file: a local path, or ``hf://owner/name[@revision]/path/to/file.rpk`` fetched from the hub into
        the local cache (keyed by the commit) and checked against the dataset's ``manifest.json`` at that commit
        (:func:`~dmipy_replay.replay.hub.fetch`). The revision is a commit sha, a tag or a branch, in the address or as
        ``revision=`` (two that differ are refused; main without either); the pack's :attr:`pinned` states the full
        commit it was read at, also for a branch or main.

        ``windows`` reads only the pack's leading windows (RPK.md 4.3: a prefix ``range(k)`` of window indices)
        from the hub, by HTTP byte range, through :func:`~dmipy_replay.replay.hub.fetch_windows` -- only ``hf://``
        URIs take it, since a local file is already whole and cheap to read entire. The pack this returns carries
        :attr:`windows_present`; :meth:`_windows` serves only what it holds, and a replay that reaches further is
        refused by name. ``url=`` (the windowed read's test seam) is :func:`~dmipy_replay.replay.hub.fetch_windows`'s.
        ``allow_uncertified`` has the same meaning as in :func:`read_rpk`."""
        from .hub import fetch_pinned, fetch_windows, fetch_windows_pinned, is_hub_uri, parse_address, pin, window_prefix
        if windows is not None:
            if not is_hub_uri(path):
                raise ValueError(f"windows= reads a pack's leading windows from the hub by byte range; "
                                 f"{path!r} is not an hf:// URI")
            def check_header(meta, names):
                from .codec import refuse_unknown
                from .features import PACK_ROUTE, refuse_unsupported_features
                refuse_unsupported_features(meta, path, route=PACK_ROUTE)
                from .weighted_field import check_escape_requirement
                check_escape_requirement(meta, names)
                _refuse_predating(meta, path, tensors=names)
                refuse_unknown(meta)
                _admit_fidelity(meta, path, allow_uncertified=allow_uncertified)

            if "url" in kw:                       # a plain HTTP server instead of the Hub: nothing is pinned
                local = fetch_windows(path, windows, _check_header=check_header, revision=revision, **kw)
                return _read_rpk(local, path, allow_uncertified=allow_uncertified)
            if kw:
                raise TypeError(f"load() takes {sorted(kw)} only together with windows= and as fetch_windows reads them")
            if not parse_address(path)[2].endswith(".rpk"):
                raise ValueError(f"{path}: a pack is a .rpk file; the manifest and the card are not packs")
            pinned = pin(path, revision)
            local = fetch_windows_pinned(pinned, window_prefix(windows), _check_header=check_header)
            pack = _read_rpk(local, path, allow_uncertified=allow_uncertified)
            pack.pinned = pinned
            return pack
        if kw:
            raise TypeError(f"load() takes {sorted(kw)} only together with windows=")
        if is_hub_uri(path):
            from .hub import manifest
            from .weights.seeded import manifest_row
            if not parse_address(path)[2].endswith(".rpk"):
                raise ValueError(f"{path}: a pack is a .rpk file; the manifest and the card are not packs")
            pinned = pin(path, revision)
            pack = _read_rpk(fetch_pinned(pinned), path, allow_uncertified=allow_uncertified,
                             manifest=lambda: manifest_row(manifest(pinned.repo, revision=pinned.sha), pinned.path))
            pack.pinned = pinned
            return pack
        if revision is not None:
            raise ValueError(f"{path}: revision={revision!r} names a revision of a dataset on the Hub; a local file has none")
        return read_rpk(path, allow_uncertified=allow_uncertified)

    @property
    def windows(self):
        """The window table ``walk_params.windows``, ``{n, T, walks}``: the walk is stored in ``n`` windows of ``T``
        seconds each, consecutive windows sharing their boundary instant; window 0's tensors
        sit under the channel names and window ``i`` under the key prefix ``s{i}/``; ``walks`` lists the walks
        that produced them, ``{first, last, seed}`` in windows. Every pack declares it, a walk within one window as
        ``n = 1``."""
        wp = self.meta.get("walk_params") or {}
        seg = wp.get("windows")
        if not seg:
            raise ValueError("this pack declares no walk_params.windows (RPK.md 4.3): a pack is its walk in windows of "
                             "one duration, one window for a walk within that duration. It was written before the "
                             "table existed; rebuild it with build_replay_pack, which declares the table for every pack")
        return seg

    @property
    def n_windows(self):
        return int(self.windows["n"])

    @property
    def windows_present(self):
        """How many of this walk's leading windows (``0..k-1``) this pack's arrays actually hold -- ``None`` for
        a whole pack, an ``int`` ``k`` for one built by :meth:`load`'s ``windows=range(k)`` (RPK.md 4.3). The
        walk's own window count, :attr:`n_windows`, stays the parent's regardless: it says how long the walk
        IS, not how much of it this pack was fetched to hold."""
        k = self.meta.get("windows_present")
        return None if k is None else int(k)

    def _window_arrays(self, i):
        """The tensors of window ``i`` under the channel names: window 0's are the unprefixed ones; a later
        window's are its ``s{i}/`` tensors beside what every window shares -- the weights, a static label, the
        field grid, the voxel tables, whatever has no per-window counterpart."""
        arrays = self.arrays
        if int(i) == 0:
            return {k: v for k, v in arrays.items() if "/" not in k}
        p = f"s{int(i)}/"
        own = {k[len(p):]: v for k, v in arrays.items() if k.startswith(p)}
        if not own:
            raise IndexError(f"window {i}: the pack stores no tensors under {p!r}")
        per_window = {k[3:] for k in arrays if k.startswith("s1/")}
        from .weighted_field import is_weighted_tensor
        per_window.update(name + suffix for name in tuple(per_window) if is_weighted_tensor(name) and name.endswith("_codes")
                          for suffix in ("_escape_index", "_escape_value"))
        shared = {k: v for k, v in arrays.items() if "/" not in k and k not in per_window}
        return dict(shared, **own)

    def window(self, i):
        """Window ``i`` of the walk as a pack of its own: its bands over the window from the window's start, its own
        certificate (``fidelity.windows[i]``), the same walkers, weights and spec."""
        import copy
        seg = self.windows; n = int(seg["n"]); i = int(i)
        if i < 0 or i >= n:
            raise IndexError(f"window {i} of a pack that stores {n}")
        if n == 1:
            return self
        cut = (self.meta.get("provenance") or {}).get("window") or {}
        if "index" not in cut and "t0" in cut and float(cut["t0"]) != 0.0:
            raise ValueError(f"window_clocks_mixed: this pack was cut from a longer walk at {float(cut['t0']):g} s and then continued: "
                             "the event times of its first windows are on that walk's clock and those of the continuation on this "
                             "pack's, and the header does not say where one ends")
        meta = copy.deepcopy(self.meta, _host_dither.shared_records(self.meta))   # the read-only dither records shared
        wp = meta["walk_params"]
        T_seg = float(seg["T"])
        walk = next((w for w in seg.get("walks") or [] if int(w["first"]) <= i <= int(w["last"])), None)
        seed = walk["seed"] if walk is not None else wp.get("seed")
        wp.update(T_max=T_seg, seed=seed, windows=dict(n=1, T=T_seg, walks=[dict(first=0, last=0, seed=seed)]))
        fid = dict(meta.get("fidelity") or {})
        per = fid.pop("windows", None)
        meta["fidelity"] = dict(per[i]) if per else fid
        meta.setdefault("provenance", {})["window"] = dict(index=i, of=n, parent_id=self.meta.get("id"))
        with _host_dither.window_of_checked():                    # this pack's header was checked when it was opened
            out = type(self)(self._window_arrays(i), meta, source=self.source)
        if self._has_walked_binding() and not out._has_walked_binding():
            meta["provenance"]["binding_already_walked"] = True
        out.arrays.decoded = self.arrays.decoded                  # one budget, and a window decoded once, for all of them
        out.certificate_limit = self.certificate_limit
        self._carry_reference(out)
        return out

    def _windows(self):
        """``[(pack, t0, T), ...]``: the windows of the walk this pack actually holds, each as a pack, the instant it
        opens on the walk's clock and its duration (the interval its bands are on); ``[(self, 0.0, T)]`` for a
        single-window pack. Bounded by :attr:`windows_present` for a pack loaded with ``windows=`` -- a caller that
        needs a window beyond it is refused by name before it is asked for here (:meth:`_assert_windows_reach`)."""
        n = self.n_windows
        T_w = self.T_window
        if n == 1:
            return [(self, 0.0, T_w)]
        present = self.windows_present
        upto = n if present is None else min(int(present), n)
        return [(self.window(i), i * T_w, T_w) for i in range(upto)]

    def _block_ends(self, T_w):
        """The block ends of a window of ``T_w`` seconds from its opening instant, ``(n,)`` s: where a reader samples
        the stored functions on the walk's own block (``walk_params.block.h``)."""
        ends = np.arange(int(round(float(T_w) / self.dt)) + 1) * self.dt
        ends[-1] = T_w
        return ends

    def _assert_windows_reach(self, T_acq):
        """Refuse, by name, an acquisition of duration ``T_acq`` (s, from the walk's start) that needs a window
        this pack was not loaded with (:attr:`windows_present`)."""
        present = self.windows_present
        if present is None or self.n_windows <= present:
            return
        reach = self._span(T_acq)[1]
        if reach > present:
            raise ValueError(f"this acquisition reaches window {reach - 1}; load windows=range({reach})")

    def _assert_echo_within_walk(self, waveform):
        """Check that the walk reaches the readout, or the full grid of an acquisition with preparation.

        The acquisition and walk durations are printed at full precision (``repr``), so the two times in
        the message always differ: a small overrun that nine significant figures would round to the same
        string still names both times exactly.
        """
        if isinstance(waveform, ScannerSequence):
            duration = self.T_window * self.n_windows
            end = waveform.walk_duration
            if end > duration * (1.0 + 1e-12):
                what = (f"the full sequence grid including preparation ({end!r} s)"
                        if waveform.timing is not None and waveform.timing.t_prep > 0.0 else f"echo time {end!r} s")
                raise ValueError(f"echo_beyond_walk: {what} exceeds the walk's duration {duration!r} s")

    @property
    def rho2_over_D_max(self):
        """The largest ``rho2 / D`` the contact tier serves (``replay_envelope.tissue.rho2_over_D_max``, RPK.md 8.7), or
        ``None`` when the pack states no bound. ``replay_envelope.tissue`` knows only this one key; any other
        key there is refused by name, naming what is accepted."""
        return self._envelope_tissue().get("rho2_over_D_max")

    @property
    def limits(self):
        """What the file carries and what it was ordered for, limit by limit: ``{name: {"carries": value, "error": e, "by": rule, "ordered_for": value}}``.

        ``carries`` is the limit of ``replay_envelope`` every read goes by; ``error`` and ``by`` say at which error of the signal it is meant and how it was
        computed (``fidelity.carries``), or ``"not stated"``. ``ordered_for`` is the order's own number (``provenance.ordered_for``), which no read
        goes by, or ``"not stated"``."""
        unsaid = "not stated"
        envelope = self.meta.get("replay_envelope") or {}
        acquisition, tissue = envelope.get("acquisition") or {}, envelope.get("tissue") or {}
        carried = (self.meta.get("fidelity") or {}).get("carries") or {}
        ordered = (self.meta.get("provenance") or {}).get("ordered_for") or {}
        named = {"acquisition.G_max": "max_gradient_t_per_m", "acquisition.slew_max": "max_slew_t_per_m_per_s", "acquisition.band_hz": None,
                 "acquisition.b_max": None, "tissue.rho2_over_D_max": "max_surface_relaxivity_m_per_s", "tissue.chi_max": None}
        out = {}
        for name, asked in named.items():
            part, key = name.split(".")
            value = (acquisition if part == "acquisition" else tissue).get(key)
            entry = carried.get(name) or {}
            out[name] = {"carries": unsaid if value is None else value, "error": entry.get("error", unsaid), "by": entry.get("by", unsaid),
                         "ordered_for": ordered.get(asked, unsaid)}
        if "acquisition.G_length" in carried:                          # in any one direction; the envelope has no key for it, and no order asks it
            entry = carried["acquisition.G_length"]
            out["acquisition.G_length"] = {"carries": entry["value"], "error": entry.get("error", unsaid), "by": entry.get("by", unsaid), "ordered_for": unsaid}
        known = {asked for asked in named.values() if asked is not None}
        for asked, value in ordered.items():
            if asked not in known:
                out[asked] = {"carries": unsaid, "error": unsaid, "by": unsaid, "ordered_for": value}
        return out

    def _envelope_tissue(self):
        """``replay_envelope.tissue``: it knows ``rho2_over_D_max`` and ``chi_max``; any other key is refused by name."""
        tissue = (self.meta.get("replay_envelope") or {}).get("tissue") or {}
        unknown = set(tissue) - {"rho2_over_D_max", "chi_max"}
        if unknown:
            raise ValueError(f"this pack's replay_envelope.tissue declares {sorted(unknown)}; it takes only "
                             "rho2_over_D_max and chi_max")
        return tissue

    @property
    def field_envelope(self):
        """The field tier's envelope, ``{"B0_max", "chi_max", "B0_chi_max"}``: the largest field strength
        (``replay_envelope.acquisition.B0_list``), the susceptibility scale (``replay_envelope.tissue.chi_max``) and
        their product, the one certified field scale every field term was read at; ``None`` when the pack stores no
        field or states neither. ``B0_list`` lists the strengths the certificate was measured at, and what it covers is
        the range up to the largest: the field term is linear in ``B0 chi`` and the codec, the field read and the mode
        count are all certified at that one largest product, so any ``B0`` in ``[0, max(B0_list)]`` is served. A replay
        beyond it is refused (:func:`field_term`)."""
        return field_envelope_of(self.meta)

    def _check_rho2(self, rho2_over_D):
        """Refuse a relaxivity beyond the contact tier's envelope (:attr:`rho2_over_D_max`), naming both, or the file's own sentence where it
        kept no wall's contact whole (:func:`~dmipy_replay.replay.features.refuse_unkept_contact`)."""
        from .features import refuse_unkept_contact
        if float(rho2_over_D) != 0.0:
            refuse_unkept_contact(self.meta)
        top = self.rho2_over_D_max
        if top is not None and float(rho2_over_D) > float(top) * (1.0 + 1e-12):
            D = self.diffusivity
            at = "" if D is None else f" (rho2 = {float(top) * float(D):.3g} m/s at the walk's D = {float(D):.3g} m^2/s)"
            raise ValueError(f"rho2 / D = {float(rho2_over_D):.4g} 1/m is beyond this pack's contact envelope, rho2 / D <= "
                             f"{float(top):.4g} 1/m{at}: past it the stored contact band no longer gives a physical "
                             "attenuation within its certificate (replay_envelope.tissue.rho2_over_D_max)")

    @property
    def has_relaxation(self):
        """C1: a compartment channel, so per-pool T2 / T1 given at replay can be applied."""
        from .compression import has_c1
        return has_c1(self.arrays)

    @property
    def substrate(self):
        """The :class:`~dmipy_replay.spec.substrate.SubstrateSpec` the walk was driven by, when the pack embeds one."""
        d = self.meta.get("substrate")
        if d is None:
            return None
        from ..spec.substrate import SubstrateSpec
        return SubstrateSpec.from_dict(d)

    @property
    def has_surface(self):
        """C2: the boundary local time in the bridge form."""
        from .compression import has_c2
        ch = (self.meta.get("compression") or {}).get("channels") or {}
        return not _channel_declared_absent(ch.get("boundary_local_time")) and has_c2(self.arrays)

    @property
    def has_field(self):
        """C3: the field channel (the field's modes along the path)."""
        ch = (self.meta.get("compression") or {}).get("channels") or {}
        return _stored_channel(ch, "susc_field_basis") is not None

    @property
    def susceptibility_field(self):
        """The pack's susceptibility field: ``"present"`` -- some pool of its embedded spec is magnetic, the spec
        lists the ``"field"`` tier and the pack carries the field channel (C3) -- or ``"absent"`` -- the substrate has
        no magnetic pool or the CLASS pack explicitly omits field playback. Read through :func:`declared_susceptibility_field`,
        which refuses a pack without an embedded spec and every disagreement; it is the first thing every replay
        route reads. A view of a layout (:meth:`~dmipy_replay.replay.columnar.ColumnarPack.view`) that leaves the
        layout's field rows unread holds the channel all the same (``meta["view"]["field"] == "unread"``); a
        replay that needs the rows then refuses by name."""
        unread = (self.meta.get("view") or {}).get("field") == "unread"
        return declared_susceptibility_field(self.meta, has_field=self.has_field or unread)

    @property
    def diffusivity(self):
        """The walk's diffusivity (m^2/s) when the producer recorded it."""
        return self.meta.get("walk_params", {}).get("diffusivity")

    @property
    def permeability(self):
        """The permeability (m/s) the walk realised across its walls, from the embedded spec: one number when
        every permeable wall and direction shares it, ``None`` when no wall is permeable, and a dict
        ``{"wall_i.side": kappa}`` when they differ."""
        spec = self.substrate
        if spec is None:
            return None
        found = {}
        for i, w in enumerate(getattr(spec, "walls", ()) or ()):
            perm = getattr(w, "permeability", None)
            for side in ("in_to_out", "out_to_in"):
                v = getattr(perm, side, None) if perm is not None else None
                if v:
                    found[f"wall_{i}.{side}"] = float(v)
        if not found:
            return None
        vals = set(found.values())
        return found[next(iter(found))] if len(vals) == 1 else found

    def at_permeability(self, kappa):
        """This pack read at the wall permeability ``kappa`` (m/s): the view at ``a = kappa / permeability``,
        which is also the view at ``a`` times the walked diffusivity, since the same path is the walk at
        ``(a D, a kappa)`` and at no other pair (:meth:`at_diffusivity`). Needs a walk whose permeable walls
        share one permeability; a spec with several is read by its diffusivity instead."""
        k0 = self.permeability
        if k0 is None:
            raise ValueError("this pack's walls are impermeable (or it embeds no spec), so a permeability has no "
                             "walked value to be read against; give the diffusivity instead")
        if isinstance(k0, dict):
            raise ValueError(f"this pack's walls have different permeabilities, {k0}, which one number cannot "
                             f"rescale; read it by diffusivity (at_diffusivity), which scales them all together")
        return self.at_diffusivity(float(self.diffusivity) * float(kappa) / float(k0))

    def at_diffusivity(self, D):
        """This pack read at the bulk diffusivity ``D``: the same arrays on the block grid divided by
        ``a = D / diffusivity`` (dmipy-sim#289).

        THE PAIR, AND THE COMPUTE IT SAVES. Across a permeable wall the walk realised a crossing probability
        per encounter of about ``kappa sqrt(dt / D)``, which the rescale leaves unchanged only when the
        permeability scales with the diffusivity: the view is the walk at ``(a D, a kappa)`` -- the pair with
        the walked ratio ``kappa / D`` -- and at no other. So one walk serves every setting on that line as a view,
        and a setting off the line needs its own walk. :attr:`~dmipy_replay.spec.tissue.Tissue.kappa` states the
        permeability wanted and :attr:`~dmipy_replay.spec.tissue.Tissue.D` the diffusivity; given both, they must sit on
        the line.

        A path walked at ``D0`` and read on a clock divided by ``a`` IS a path walked at ``a D0``: the stored bands
        carry the window's normalisation ``sqrt(2 / T)``, which the view divides by ``sqrt(a)``
        (:func:`~dmipy_replay.replay.compression.rescale_bands`), so nothing is decoded and every channel follows on the
        new clock in its own space -- the gradient's projection, the relaxation gates, the surface term (whose weight
        divides by the new ``D``), the field's gate. This is what a change of the substrate's temperature does,
        about 2.5 per cent per kelvin for water. The same path is the walk at ``(a D0, a kappa)`` across a
        permeable wall and at no other pair, and the pair is recorded in ``provenance.diffusivity_scaled``.
        An embedded spec's exchange-time range divides by ``a`` with the exchange time of a wall
        (:class:`~dmipy_replay.spec.substrate.Limits`).

        THE ENVELOPE MOVES WITH THE CLOCK. With ``t' = a t`` the walk's clock, a waveform ``G(t)`` on the view is the
        waveform ``G(t' / a) / a`` on the walk, a field scale ``B0 chi`` on the view the walk's ``B0 chi / a``, and a
        surface relaxivity ``rho2`` the walk's ``rho2 / a``. So the view's envelope is the walk's moved by ``a``: its
        ``band_hz`` and its ``G_max`` times ``a`` (``rho2_over_D_max`` is a ratio to the diffusivity and moves with it),
        its ``chi_max`` times ``a`` on a slower view -- a faster one keeps the walk's, inside the ``a chi_max`` it
        could state, so that its field modes are planned as the walk's are -- and a request inside the view's
        envelope IS a request inside the walk's: every term of the certificate (the band truncation, the block
        quadrature, the codec, the rounding, the step, the field's read, the Monte-Carlo floor) is the walk's own,
        evaluated at the walk's request. This holds in both directions. A faster view (``a > 1``) serves a wider band
        and a stronger gradient over a shorter walk, ``T / a``; a slower one (``a < 1``) a longer walk at a narrower
        band, a weaker gradient and a smaller field scale: a waveform beyond ``a`` times the walked band is refused by
        the band check (:meth:`_check_band`), one beyond ``a`` times the walked ``G_max`` by the envelope check
        (:func:`check_acquisition_envelope`), each naming the view, and a field scale beyond the moved one by
        :func:`field_term`. The band in hertz is what a slower view gives up: the walk stores ``K`` bands over ``T``,
        and the view spreads them over ``T / a``.

        The result is an ordinary :class:`ReplayPack` sharing this one's arrays, so :meth:`prefix`, the pose
        cache and every route read it as they read any pack; :attr:`~dmipy_replay.spec.tissue.Tissue.D` on a replay
        resolves to it. ``provenance.diffusivity_scaled`` records ``a`` cumulative over repeated views. The two
        similarities, what each keeps, moves and refuses, side by side: ``docs/replay-guide/views.md``.

        A contact stored as a running sum (``mode: "contact_sum"``) keeps its ``B``, ``blt_start_e*`` and ``unit``, divides
        every instant (``interval_s`` / ``instants_s``) by ``a`` and multiplies ``rho_max``, ``kappa_bind_max`` and each
        entry's ``D`` by ``a``.
        """
        import copy
        D0 = self.diffusivity
        if D0 is None:
            raise ValueError("this pack records no diffusivity (walk_params.diffusivity), so a replay at another "
                             "one has no ratio to read the grid by")
        if _integrals.only(self.meta):
            if not np.isfinite(D) or D <= 0:
                raise ValueError("diffusivity must be finite and positive")
            return _integrals.scaled_view(self, length=1.0, clock=self.diffusivity / D, diffusivity=D)
        a = float(D) / float(D0)
        if not np.isfinite(a) or a <= 0.0:
            raise ValueError(f"a diffusivity is a positive number; got {D!r} against the walk's {D0!r}")
        if a == 1.0:
            return self
        meta = copy.deepcopy(self.meta)
        wp = meta.setdefault("walk_params", {})
        wp["diffusivity"] = float(D)
        wp["T_max"] = float(wp["T_max"]) / a
        wp["block"] = dict(wp["block"], h=float(wp["block"]["h"]) / a)
        if wp.get("windows"):
            wp["windows"] = dict(wp["windows"], T=float(wp["windows"]["T"]) / a)
        cx = meta.get("compression") or {}
        if cx.get("temporal_bandwidth_hz") is not None:
            cx["temporal_bandwidth_hz"] = float(cx["temporal_bandwidth_hz"]) * a
        env = meta.get("replay_envelope") or {}
        acq = env.get("acquisition") or {}
        for key in ("band_hz", "G_max", "slew_max"):         # G(t) on the view is G(t' / a) / a on the walk: every frequency
            if acq.get(key) is not None:                     # and the amplitude move by a (slew_max, a class header's, by a^2)
                acq[key] = float(acq[key]) * (a * a if key == "slew_max" else a)
        _move_gradient_length(meta, a)
        tis = env.get("tissue") or {}
        if tis.get("chi_max") is not None and a < 1.0:       # B0 chi on the view is B0 chi / a on the walk: a slower view
            tis["chi_max"] = float(tis["chi_max"]) * a       # holds a times the walk's scale, a faster one keeps the walk's
        pm = _stored_channel(cx.get("channels") or {}, "susc_field_basis")
        if pm is not None:
            pm["T"] = float(pm["T"]) / a                     # the field's modes are read over the shorter window
            if pm.get("read_interval") is not None:
                pm["read_interval"] = float(pm["read_interval"]) / a
        # the view's situation IS the walk at (a D, a kappa): the embedded spec says so, wall by wall and pool by
        # pool, so that the view's own permeability and diffusivity read as what it realises
        kappa = {}
        sd = meta.get("substrate")
        if isinstance(sd, dict):
            from ..spec.substrate import _scale_permeability_for_diffusivity
            kappa = _scale_permeability_for_diffusivity(sd, a)
            for pool in sd.get("pools") or []:
                if isinstance(pool, dict):
                    for key in ("diffusivity", "D"):
                        if isinstance(pool.get(key), (int, float)) and pool[key]:
                            pool[key] = float(pool[key]) * a
        prov = meta.setdefault("provenance", {})
        before = prov.get("diffusivity_scaled")
        if before is None:
            D_walk, dt_walk, a_total = float(D0), float(self.dt), a
        else:                                                # a view of a view: the walk's values, a cumulative
            D_walk, dt_walk, a_total = float(before["walked"]), float(before["grid_dt"]["walked"]), float(before["a"]) * a
            for key, k in kappa.items():
                k["walked"] = float(before["permeability"][key]["walked"])
        prov["diffusivity_scaled"] = dict(walked=D_walk, replayed=float(D), a=a_total,
                                          grid_dt=dict(walked=dt_walk, replayed=float(self.dt) / a),
                                          permeability=kappa,
                                          certificate="the walk's, over its envelope moved by a: band_hz and G_max "
                                                      "times a, chi_max times min(a, 1)")
        from .compression import rescale_bands
        # the bands are normalised by sqrt(2 / T): read over T / a they are the stored ones / sqrt(a)
        arrays = rescale_bands(self.arrays, 1.0 / np.sqrt(a))
        c2 = _stored_channel(cx.get("channels") or {}, "boundary_local_time")
        if c2 is not None and _contact_sum.is_contact_sum(c2):
            # the running sum at c = a times the diffusivity, the same length: B and u unchanged, every instant over a,
            # rho_max and kappa_bind_max times a, each entry's D times a (the growths are integers and stay)
            _contact_sum.scale_header(c2, length=1.0, diffusivity=a)
        elif c2 is not None and c2.get("T") is not None:
            c2["T"] = float(c2["T"]) / a
        # the events' instants on the shorter clock
        for k in list(arrays):
            if k.split("/")[-1].endswith("_events_t"):
                arrays[k] = np.asarray(arrays[k], np.float64) / a
        out = type(self)(arrays, meta, source=self.source)
        out.certificate_limit = self.certificate_limit
        self._carry_reference(out)
        if _integrals.FEATURE in (self.meta.get("requires") or []):
            # the column moves with the bands: every time to t D / D' on the view's clock
            out = _integrals.scaled_record_view(out, length=1.0, clock=self.diffusivity / D)
        return out

    def at_length_scale(self, s):
        """This pack read as the walk in its substrate at ``s`` times the size (dmipy-sim#542): every stored
        length multiplied by ``s`` -- the position coefficients, the contact channel's boundary local time, the
        field grid's origin and voxel size -- with the diffusivity at ``s^2`` and every wall rate at ``s`` times
        the walked ones. The second similarity of diffusion, in space, beside :meth:`at_diffusivity`'s in time.

        Scaling every length by ``s`` at fixed times leaves the dimensionless walk as it was: the step relative to
        the smallest feature ``sqrt(D dt) / L``, ``kappa L / D``, ``rho L / D`` and ``D T / L^2`` are the walked
        values. So the stored path with every position multiplied by ``s`` IS a walk of the scaled substrate
        (:meth:`~dmipy_replay.spec.substrate.SubstrateSpec.scaled`, the view's embedded spec) at ``s^2 D``, with
        permeability and reactivity ``s kappa``, and the susceptibility field at corresponding points is the
        walked one (a dipole field depends on shape, not size). Nothing is decoded: the coefficients are linear
        in the positions, so the view's length-carrying arrays are the coded ones times ``s`` (float64; an
        integer container's scales), and every other array is shared.

        Each channel then follows in its own space. The gradient channel of the view at ``G`` is this pack at
        ``s G`` (``gamma G . s x``). The surface term at a tissue's ``rho2`` is this pack's at ``rho2 / s``, since
        ``rho2 s ell / (s^2 D) = (rho2 / s) ell / D``. The relaxation gates and the compartment labels are
        unchanged, and so is the field path channel; the grid route reads the scaled positions against the
        scaled grid. :attr:`~dmipy_replay.spec.tissue.Tissue.D` on a replay resolves against the view's diffusivity.

        Both directions are exact in the physics; what bounds ``s`` is the certificate. The view at ``G`` is the
        walk at ``s G``, so the envelope the pack is certified for (``replay_envelope.acquisition``) moves to
        ``G_max / s`` -- more than the pack states for ``s < 1``, less for ``s > 1``; its band, a frequency, stays -- and
        :meth:`_check_envelope` holds every replay to the moved limits, the view carrying no rule of its own; the
        contact tier's ``rho2_over_D_max`` moves to ``rho2_over_D_max / s`` the same way. The pair is recorded in
        ``provenance.length_scaled`` (``s`` cumulative over repeated views), with the battery's ``b_max`` over
        ``s^2`` beside it.

        With :meth:`at_diffusivity` a target ``(L, D, T)`` is reached from a walk ``(L0, D0, T0)`` by ``s = L / L0``
        then ``a = D / (s^2 D0)`` when ``D T / L^2 <= D0 T0 / L0^2``, the walk reaching as far across the structure as
        the target; the view's band and ``G_max`` are then ``a`` and ``a / s`` times the walk's. So one walk per shape
        over the longest ``D T / L^2`` serves every size and diffusivity, read with :meth:`prefix` where it is longer
        than needed, and the targets slower than the walk in ``D / L^2`` (``a < 1``) are served for the waveforms within
        ``a`` times its band. The result is an ordinary :class:`ReplayPack`: :meth:`prefix`, the pose cache and every
        route read it as they read any pack. The two similarities, what each keeps, moves and refuses, side by side:
        ``docs/replay-guide/views.md``.

        A contact stored as a running sum (``mode: "contact_sum"``) is moved by BOTH laws of its form at once, since this
        view keeps the time: the length by ``s`` at the same ``D`` (``B`` and ``u`` times ``s``, every instant times
        ``s^2``, ``rho_max`` and ``kappa_bind_max`` over ``s``), then the diffusivity by ``c = s^2`` at the same length
        (``B`` and ``u`` unchanged, every instant over ``c``, ``rho_max`` and ``kappa_bind_max`` times ``c``). Together:
        ``blt_start_e*``, ``B`` and each entry's ``unit`` times ``s``; ``interval_s`` / ``instants_s`` UNCHANGED (``s^2 / c =
        1``); ``rho_max`` and ``kappa_bind_max`` times ``s`` (``c / s``); each entry's ``D`` times ``s^2``; the stored growths,
        integers, untouched. The refusal ``contact_wall_above_promise`` compares ``rho / rho_max`` with the view's own
        ``rho_max``: the pure number ``rho u / D`` it was at the writing (``rho u / D`` of the view is ``(rho / s) u / D``). Read
        the long way (the arrays decoded, ``-(rho / (s^2 D)) s u n_J`` by hand) this is what the tests hold it to.
        """
        import copy
        if _integrals.only(self.meta):
            if not np.isfinite(s) or s <= 0:
                raise ValueError("length scale must be finite and positive")
            return _integrals.scaled_view(self, length=s, clock=1.0, diffusivity=self.diffusivity * s**2)
        from .compression import POSITION_AXES
        from ..spec.substrate import SubstrateSpec
        s = float(s)
        if not np.isfinite(s) or s <= 0.0:
            raise ValueError(f"a size scale is a positive number; got {s!r}")
        if s == 1.0:
            return self
        lengths = (set(POSITION_AXES) | {f"{ax}_ends" for ax in POSITION_AXES}
                   | {"pos_band_scale", "blt_start", "blt_endpoint", "blt_bridge_dst", "blt_band_scale", "susc_grid_origin"})
        arrays = {k: (np.asarray(v, np.float64) * s if v is not None and k.rsplit("/", 1)[-1] in lengths else v)
                  for k, v in self.arrays.items()}
        arrays = _contact_sum.scale_starts(arrays, s) if any(
            k.rsplit("/", 1)[-1].startswith("blt_start_e") for k in arrays) else arrays
        meta = copy.deepcopy(self.meta)
        c2 = _stored_channel(((meta.get("compression") or {}).get("channels")) or {}, "boundary_local_time")
        if c2 is not None and _contact_sum.is_contact_sum(c2):
            # THIS view keeps the time and so changes the length (x s) AND the diffusivity (x s^2) of the form's two laws:
            # u and B x s, the instants x s^2 / s^2 = 1 (the clock is the walk's), rho_max and kappa_bind_max x s^2 / s = s,
            # each entry's D x s^2. rho u / D is the pure number the refusal compares, and it keeps its meaning.
            _contact_sum.scale_header(c2, length=s, diffusivity=s * s)
        wp = meta.setdefault("walk_params", {})
        D0 = wp.get("diffusivity")
        if D0 is not None:
            wp["diffusivity"] = float(D0) * s * s
        if isinstance(wp.get("qv"), dict):                                       # every length x s: QV of a length x s^2
            q = wp["qv"]
            if q.get("positions") is not None:
                q["positions"] = [float(x) * s * s for x in q["positions"]]
            if q.get("local_time") is not None:
                q["local_time"] = float(q["local_time"]) * s * s
        gm = ((meta.get("compression") or {}).get("channels") or {}).get("susceptibility_grid")
        if isinstance(gm, dict):
            for key in ("origin", "voxel_size"):
                if gm.get(key) is not None:
                    gm[key] = (np.asarray(gm[key], np.float64) * s).tolist()
        env = meta.get("replay_envelope") or {}
        acq = env.get("acquisition") or {}
        b_max = acq.get("b_max")
        if b_max is not None:
            acq["b_max"] = float(b_max) / (s * s)
        for key in ("G_max", "slew_max"):                                        # the view at G is this pack at s G
            if acq.get(key) is not None:                                         # (slew_max: a scanner-class header's)
                acq[key] = float(acq[key]) / s
        _move_gradient_length(meta, 1.0 / s)
        tis = env.get("tissue") or {}
        if tis.get("rho2_over_D_max") is not None:
            tis["rho2_over_D_max"] = float(tis["rho2_over_D_max"]) / s
        if isinstance(meta.get("substrate"), dict):
            meta["substrate"] = SubstrateSpec.from_dict(meta["substrate"]).scaled(s).to_dict()
        prov = meta.setdefault("provenance", {})
        before = prov.get("length_scaled") or {}
        s_total = float(before.get("s", 1.0)) * s
        prov["length_scaled"] = dict(
            s=s_total,
            diffusivity=dict(walked=before.get("diffusivity", {}).get("walked", D0), replayed=wp.get("diffusivity")),
            b_max=dict(walked=before.get("b_max", {}).get("walked", b_max), served=acq.get("b_max")),
            certificate="measured at the walked lengths; the view at G is the walk at s G, served up to G_max / s")
        out = type(self)(arrays, meta, source=self.source)
        out.certificate_limit = self.certificate_limit
        self._carry_reference(out)
        if _integrals.FEATURE in (self.meta.get("requires") or []):
            # the column scales with the lengths: every displacement by s, the limits down
            out = _integrals.scaled_record_view(out, length=s, clock=1.0)
        return out

    def prefix(self, t):
        """This pack cut at time ``t``: the stored column's entries past ``t`` are dropped (the anchor, the zero
        row, is kept), and a read at a dropped instant or edge is refused, naming the nearest stored one that
        remains. A view of the idealised column (:mod:`dmipy_replay.replay.position_integrals`); a pack without
        the column is refused by name, and so is a pack that stores bands beside the column when the cut would
        shorten the walk — the reader never cuts stored bands, and a shorter duration is read from the pack as
        it is, with an echo within the walk."""
        return _integrals.prefix_view(self, t)

    @property
    def instants(self):
        """The stored instants as exact text in seconds, ready to state as a pulse's ``time_s`` or in
        :meth:`displacements` and :meth:`displacement_moments`. A view at another diffusivity gives its moved times."""
        return _integrals.stored_times(self)[0]

    @property
    def stretches(self):
        """The stored stretches as pairs of exact text in seconds, ready to state as a lobe's interval."""
        return _integrals.stored_times(self)[1]

    def displacements(self, t1, t2, *, compartment=None):
        """Every walker's displacement between two stored instants, ``(n, 3)`` in metres in the pack's own frame.

        One row per walker, or per walker of ``compartment``. The array's ``plan`` states the two times and, where the
        read contains water outside packed objects, the pack's step error of it (see
        :func:`dmipy_replay.replay.position_integrals.displacements`). A pack without the column is refused by name."""
        return _integrals.displacements(self, t1, t2, compartment=compartment)

    def displacement_moments(self, t1, t2, *, direction=None, compartment=None,
                             max_a_over_sqrt_k=_band_moments.A_OVER_SQRT_K_LIMIT, kurtosis=True):
        """MSD, D(t) and K(t) between two instants, with a standard error for each, the added term and its share.

        The difference is formed per walker, before averaging, so each error counts each walker once.
        ``direction`` projects onto a unit vector of the pack's own frame; with no direction the three axes are read as three directions
        and their moments averaged. ``compartment`` restricts the read to one water. K is a ratio; its error is
        formed by the delta method on the ratio of means (see
        :func:`dmipy_replay.replay.position_integrals.displacement_moments`).

        Where the pack stores both instants in its column of exact positions they are read as they are and add no
        term (``source`` ``"column"``). Otherwise the stored position bands answer (``source`` ``"bands"``): the position
        lacks the bands above ``K``, whose variance is read off the pack (``1 - a / sqrt(k)`` of the free value, ``a`` from
        the spec's wall where it declares one and from the stored bands otherwise) and added; the result carries the
        term ``added_msd``, its ``added_share`` and the two values of ``a`` (:mod:`dmipy_replay.replay.band_moments`).
        A read whose ``a / sqrt(K)`` is above ``max_a_over_sqrt_k`` is refused by name (``band_moments_wall_near``). K with the term is served only where the term is at most 6 % of the mean squared
        displacement, else refused by name (``band_moments_kurtosis_term``) or, with ``kurtosis=False``, left out. A pack
        with neither the column nor the bands is refused by name."""
        from .weights.read import check_plain_permeability
        check_plain_permeability(self, compartment)
        return _band_moments.displacement_moments(self, t1, t2, direction=direction, compartment=compartment,
                                                  max_a_over_sqrt_k=max_a_over_sqrt_k, kurtosis=kurtosis)

    def _check_envelope(self, waveform, field):
        """The one check every replay route applies to a waveform against the pack's stated envelope
        (:func:`check_acquisition_envelope`): the per-axis gradient and the refocusing depth of the field channel where
        ``field`` (the request's :class:`FieldTerm`) is active; the band is :meth:`_check_band`'s. A length-scaled view is held to
        its moved limits by the same call. The field strength and the susceptibility reach their envelope in
        :func:`field_term`, which the routes call with :attr:`field_envelope`."""
        check_acquisition_envelope(self.meta, waveform, field_active=bool(field.active))

    def _at_tissue(self, tissue):
        """The pack a replay with ``tissue`` reads: this one, or its view at the tissue's diffusivity and
        permeability. Both stated, they must sit on the walk's line ``kappa / D = kappa_walk / D_walk``."""
        D = getattr(tissue, "D", None)
        kappa = getattr(tissue, "kappa", None)
        if kappa is None and (D is None or self.diffusivity is None or float(D) == float(self.diffusivity)):
            return self
        if kappa is None:
            return self.at_diffusivity(D)
        k0 = self.permeability
        if k0 is None or isinstance(k0, dict):
            raise ValueError(
                "a tissue states a wall permeability, and this pack "
                + ("has no permeable wall to read it against" if k0 is None else f"has walls of different permeabilities {k0}")
                + ": a replay cannot make a wall permeable or change one wall alone; walk the spec wanted (dmipy-sim#289)")
        a_k = float(kappa) / float(k0)
        if D is not None and self.diffusivity is not None:
            a_d = float(D) / float(self.diffusivity)
            if abs(a_d - a_k) > 1e-9 * max(a_d, a_k):
                raise ValueError(
                    f"the pair (D = {float(D):.3g} m^2/s, kappa = {float(kappa):.3g} m/s) is not on this walk's line: "
                    f"the walk realised kappa / D = {float(k0) / float(self.diffusivity):.3g} s/m^2 and a rescale "
                    f"keeps that ratio, so it serves (a D_walk, a kappa_walk) for any a > 0 and no other pair. "
                    f"D asks for a = {a_d:.4g}, kappa for a = {a_k:.4g}; a setting off the line needs its own "
                    f"walk (dmipy-sim#289)")
        return self.at_permeability(kappa)

    @property
    def nominal(self):
        """The embedded spec's values as a :class:`~dmipy_replay.spec.tissue.Tissue`: what a paper's replay applies,
        ``replay(seq, tissue=pack.nominal, scanner=pack.nominal_field_T)``; ``None`` for a pack without a spec.
        Its ``T2`` / ``T1`` map the pools that declare one by name (``None`` when none does), so a spec that
        declares a T2 in some pools only gives a tissue the replay refuses, naming the rest."""
        spec = self.substrate
        if spec is None:
            return None
        from ..spec.tissue import Tissue
        return Tissue.from_spec(spec)

    @property
    def nominal_field_T(self):
        """The spec's calibration field (T), the ``scanner`` of the nominal replay; ``None`` when it names none."""
        spec = self.substrate
        return None if spec is None else spec.nominal_field_T

    def positions(self):
        """Every walker's position at the walk's block ends, ``(n_walkers, n_t, 3)`` float64: the stored function (the
        exact endpoints and the smoothed interior of each window) evaluated there, the windows joined on their shared instant --
        what the vector-Bloch route propagates through. A reader's sampling, never a stored form."""
        from .compression import positions_at, require_position_method
        require_position_method(self.method)
        parts = [positions_at(w.arrays, dict(T=T_w), self._block_ends(T_w), smoothed=True)
                 for w, _, T_w in self._windows()]
        return np.concatenate([p if j == 0 else p[:, 1:] for j, p in enumerate(parts)], axis=1)

    def _by_pool(self, values, what):
        """A tissue's per-pool ``T2`` / ``T1`` as the list by pool id over every pool of the embedded spec:
        ``None`` for none, else the ``{pool name: seconds}`` mapping resolved through the spec, which refuses a
        missing pool, an unknown name, a number for every pool, and any per-pool value on a pack without a spec
        (RPK.md 8.5: such a pack replays the gradient alone)."""
        if values is None:
            return None
        spec = self.substrate
        if spec is None:
            raise ValueError(f"{what} was given by pool but this pack embeds no substrate spec, so it has no pool "
                             f"names: it replays the gradient alone (RPK.md 8.5)")
        if not isinstance(values, dict):
            raise ValueError(f"{what} on a pack is {{pool name: seconds}} over every pool of its spec "
                             f"{[p.name for p in spec.pools]}; one number is the closed form's (got {values!r})")
        from ..spec.tissue import _by_pool_id
        return [float(v) for v in _by_pool_id(spec, values, what)]

    @counted
    @takes_tissue_dictionary
    def replay(self, waveform, *, tissue=None, scanner=None, orientation=None, compartment=None, complex_signal=False,
               tol=None, K=None, modes=None, T2_b=None, T1_b=None, delta_omega_b=None, estimator="auto",
               axial_diffusion=False, _prepared=None):
        """The signal of ``waveform`` on this pack: the gradient always, and every other tier whose inputs are given
        and which the pack carries.

        **Estimator.** The default chooses a conditional axial or orientation average where the walk and field
        declarations allow it. Use estimator="naive" for the original read, or request "axial", "axial-orbit",
        "full-orbit" or "odf" explicitly to require that estimator (refused by name where the read does not allow it).
        With "axial-orbit" or "odf", ``axial_diffusion="free"`` averages over the orbit with the free-diffusion
        attenuation along the fibre at each angle: the true part along the fibre -- free diffusion in continuous
        time at each walker's starting-pool diffusivity, integrated exactly over the held gradient -- REPLACES
        the walk's own motion along the axis, so no step law is asked of the header. The pack must declare
        straight, infinite cylinders along the open stored z axis, sealed non-binding walls and no field term;
        a binding wall, a permeable or finite or curved wall, a wall across the fibre, an unstated axis and the
        bound-pool arguments ``T2_b``/``T1_b``/``delta_omega_b`` are refused by name. The result's plan names the
        choice in ``.plan.estimator_note``. The "axial" estimator keeps its own demand: it sums the walk's motion
        on its physics step grid and requires the declared independent Gaussian increments and their step.
        The result names the estimator in ``.estimator``: one name; a tuple with one name per measurement where the rows
        of one sequence were read by different estimators (each row is judged alone: an encoding row that is not
        collinear at the waveform's float32 precision takes no average from, and gives none to, the others); and one
        entry per sequence for a multi-TE read. The orbit averages keep the expectation only where the pack's spin
        weights are constant within each selected pool: weights that vary within a pool are read as the plain weighted
        mean, and ``.plan.estimator_note`` says why. ``.se`` is one standard error of the normalised complex signal,
        estimated from this read's own walkers even for magnitude output. It is undefined (NaN) for a single
        positive-weight walker, signed statistical weights, a nonpositive normaliser, or the pose expansion.
        Values read from one pack share walkers, so their errors can be correlated. The sampling error in
        ``.se`` is separate from the per-measurement ``.unstored_phase_error``, the estimated signal error from
        gradient phase beyond the stored position bands. The latter uses the free-bridge model of
        :meth:`waveform_band`, is NaN when the pack records no diffusivity, and is zero for a stored position
        integral read, which uses no position bands.

        **Plan before read.** By default (``tol=None``) every stored position band and field mode is read. A stated ``tol=``
        (:data:`~dmipy_replay.replay.planning.PLAN_TOL`, 0.25, is the usual one) asks the planner for the fewest bands and
        modes whose truncation error estimate meets ``tol`` times the pack's Monte-Carlo floor (:meth:`plan`); that read
        saves bytes on a strong gradient but can leave out every band of a weak one, and its stated error is an estimate
        that can be smaller than the true one. The signal returned is a
        :class:`~dmipy_replay.replay.planning.Planned` array (an ``ndarray``) whose ``.plan`` is the
        :class:`~dmipy_replay.replay.planning.ReadPlan` of this call: the bands and modes read, their error estimates and the
        source of the variances. ``K=`` and ``modes=`` read that many instead (the estimate for that read is stated the same
        way); the default, ``tol=None``, reads every stored band and mode. The naive result is bit for bit the replay of a full decode cut at
        the same ``K`` and ``modes``. A pose distribution (``orientation=``) is the pose expansion's and reads every band.

        ``.cutoff_error`` estimates the change from omitting stored position bands and field modes for each
        measurement. It uses half the projected phase variance under the plan's independent-phase model.
        Restricted motion can correlate kept and dropped phases. In a transverse PGSE replay of restricted
        cylinders, the observed change exceeded the estimate by roughly a tenth. For comparisons with
        exact solutions, read all stored bands and modes with ``tol=None`` and no explicit count limits.
        This gives zero cutoff error. The pack's certificate also addresses bands beyond storage.

        ``waveform`` is a :class:`~dmipy_replay.acquisition.scanner_sequence.ScannerSequence`: its ``G_eff``, the
        effective gradient, is what this route integrates, and its RF schedule says where the 180 is (a schedule
        without one is a gradient echo). It is read on the pack grid (``n_t`` samples of ``dt``, zero outside
        the waveform).

        Three things describe a replay setting, each stated once:

        * ``tissue`` -- **what the material is**: a :class:`~dmipy_replay.spec.tissue.Tissue` (pool T2 / T1, the walls'
          transverse ``rho2`` and longitudinal ``rho1``, the bulk D, the field source's chi) or ``None``, the
          bare diffusion signal. T2 / T1 are
          ``{pool name: seconds}`` over every pool of the embedded spec, ``inf`` for no decay. ``pack.nominal``
          is the embedded spec's values, so a paper's replay is ``replay(seq, tissue=pack.nominal,
          scanner=pack.nominal_field_T)``; ``pack.nominal.replace(T2={"intra": 0.08})`` changes one pool.
          ``tissue`` may also be the tissue dictionary, in the file's own names, over the
          spec's values: translated once (:func:`~dmipy_replay.spec.tissue.tissue_from_dictionary`), its ``nominal_field_T``
          the scanner's field, what it overrode in ``pack.overrides``.
          Plain replay requires the drawable reference permeabilities of reachable walls to match their declared values.
          :meth:`replay_weighted` reads a wall's dictionary permeability as ``kappa_target``. A pack open on the Hub (:class:`~dmipy_replay.replay.remote.RemotePack`) takes the same dictionary.
        * ``orientation`` -- **where the substrate sits**: its pose. **One pose** -- a 3x3 rotation (substrate
          frame -> lab), or the lab direction its axis (``spec.frame.axis``, default z) points along -- is exact by
          pose covariance: the gradient and the field are rotated into the substrate frame together, and no
          expansion is involved. **A distribution of poses** -- a :class:`~dmipy_replay.replay.so3.Distribution`
          (one pose, an axis density, a Watson cone, a Bingham fan) or an :class:`~dmipy_replay.replay.fod.FOD`,
          which is read as an axis density with no statement about the substrate's own azimuth -- goes through
          :meth:`pose_response` and is composed on SO(3). An FOD's basis must be declared (``FOD.from_sh``,
          ``FOD.native``); a bare coefficient array is refused, since the convention cannot be inferred.
        * ``scanner`` -- **what the scanner is**: its static field, as a
          :class:`~dmipy_replay.acquisition.scanners.ScannerLimits` (the catalogue's ``field_T``) or a number in
          tesla, or ``None`` for no field. Its DIRECTION comes from the machine too -- a bi-planar
          magnet's field runs across the patient, not along the bore -- and the pose turns it.

        The tiers follow from those: **gradient** (C0) always, in mode space from the position coefficients;
        **bulk relaxation** (C1) with a T2 / T1 in the tissue, under the waveform's coherence gate, on the
        occupancy channel; **surface relaxivity** (C2) with a rho2 and/or a rho1, scaled by the walk's D (the
        tissue's, else the pack's recorded one), on the boundary local time -- rho2 gated by the coherence
        (transverse) and rho1 by its complement (stored along B0, e.g. a stimulated echo's mixing time); **field** (C3) with a chi in the tissue and a field on
        the scanner, on the path channel (or the stored basis sampled along the decoded path), the 180 the
        waveform's own. A tier whose inputs are given but which the pack does not carry raises rather than
        returning a plausible number.

        ``compartment`` restricts the ensemble mean to one pool id (or a boolean walker mask).
        For stored position integrals it also accepts a pool name. A list of idealised
        waveform dicts returns one signal and its complex standard error per dict.

        **The bound pool.** A pack that carries the C1 ``bound`` occupancy column (RPK.md 5.3) is read with the joint
        occupancy ``f_bound = b``, ``f_g = (1 - b) [comp = g]``: the rate of a walker is ``R(t) = sum_c f_c(t) R_c``, exact
        over the runs of both columns (RPK.md 8.8, 9.5.7). The bound pool's relaxation times ``T2_b`` and ``T1_b`` (s,
        ``inf`` for no decay) are required with a tissue that relaxes and are refused on a pack without the column;
        ``delta_omega_b`` (rad/s), the bound pool's offset, is read by :meth:`replay_bloch` only. No default exists for any.
        """
        if estimator not in ("auto", "naive", "axial", "axial-orbit", "full-orbit", "odf"):
            raise ValueError(f"unknown replay estimator {estimator!r}")
        if axial_diffusion and axial_diffusion != "free":
            raise ValueError("axial_diffusion: pass 'free' for the free-diffusion read along the fibre; True asked "
                             "for the walk's own step grid, which the orbit estimators no longer read (the 'axial' "
                             "estimator keeps its declaration)")
        if axial_diffusion == "free" and estimator not in ("axial-orbit", "odf"):
            raise ValueError("axial_diffusion='free': use estimator='axial-orbit' or estimator='odf' for the joint "
                             "average")
        if axial_diffusion == "free" and any(x is not None for x in (T2_b, T1_b, delta_omega_b)):
            raise ValueError("axial_diffusion='free' refuses the bound-pool arguments T2_b, T1_b and delta_omega_b: "
                             "bound water does not move along the fibre, and how long it stays bound depends on "
                             "the walk across it")
        if isinstance(waveform, list) and all(isinstance(wave, dict) for wave in waveform):
            parts = [self.replay(wave, tissue=tissue, scanner=scanner, orientation=orientation,
                                 compartment=compartment, complex_signal=complex_signal, tol=tol, K=K, modes=modes,
                                 T2_b=T2_b, T1_b=T1_b, delta_omega_b=delta_omega_b, estimator=estimator,
                                 axial_diffusion=axial_diffusion) for wave in waveform]
            dtype = np.complex128 if complex_signal else np.float64
            return planned(np.asarray([p[0] for p in parts], dtype=dtype), tuple(p.plan for p in parts),
                           se=np.asarray([p.se[0] for p in parts]),
                           unstored_phase_error=np.asarray([p.unstored_phase_error[0] for p in parts]))
        if isinstance(waveform, dict) and "pulse_shape" in waveform:
            from .orbit import walker_estimate

            if estimator not in ("auto", "naive") or axial_diffusion:
                raise ValueError(f"position_integral_estimator: an idealised sequence is read walker by walker along the "
                                 f"stated directions; estimator={estimator!r} with axial_diffusion={axial_diffusion!r} "
                                 "averages over orientations and needs the stored bands")
            view = self._at_tissue(tissue) if isinstance(tissue, Tissue) else self
            if view is not self:
                return view.replay(waveform, tissue=tissue, scanner=scanner, orientation=orientation, compartment=compartment,
                                   complex_signal=complex_signal, tol=tol, K=K, modes=modes, T2_b=T2_b, T1_b=T1_b,
                                   delta_omega_b=delta_omega_b, estimator=estimator, axial_diffusion=axial_diffusion)
            w, ew, rows = self.walker_signals(
                waveform, tissue=tissue, scanner=scanner, orientation=orientation, compartment=compartment,
                K=K, modes=modes, T2_b=T2_b, T1_b=T1_b, delta_omega_b=delta_omega_b)
            total = w.sum()
            if total <= 0:
                raise ValueError("position_integrals: the requested compartment has no walkers")
            signal = (ew[:, None] * rows).sum(axis=0) / total
            if _integrals.FEATURE in self.meta.get("requires", []):
                source_plan = {"position_source": _integrals.SOURCE,
                               "rounding_phase_max": _integrals.phase_rounding(self, waveform)}
                carried = _integrals.exterior_step_error(self, compartment)
                if carried is not None:
                    source_plan["exterior_step_error"] = carried
            else:
                from . import window_ends
                source_plan = window_ends.walker_signals(self, waveform, orientation=orientation, compartment=compartment,
                                                         rho2=getattr(tissue, "rho2", None))[3]
            se = walker_estimate(w, ew, rows).se
            return planned(signal if complex_signal else np.abs(signal), source_plan, se=se,
                           unstored_phase_error=np.zeros(signal.shape))
        if _integrals.only(self.meta):
            raise ValueError("position_integral_lobe_shape: allowed shape is square; this pack stores no sine bands")
        waveform = waveform.waveform if hasattr(waveform, "waveform") else waveform
        view = self._at_tissue(tissue)
        if view is not self:
            return view.replay(waveform, tissue=tissue, scanner=scanner, orientation=orientation,
                               compartment=compartment, complex_signal=complex_signal, tol=tol, K=K, modes=modes,
                               T2_b=T2_b, T1_b=T1_b, delta_omega_b=delta_omega_b, estimator=estimator,
                               axial_diffusion=axial_diffusion)
        if isinstance(waveform, Protocol):                # a multi-TE scheme: each sequence replayed, placed at its rows
            kw = dict(tissue=tissue, scanner=scanner, orientation=orientation, compartment=compartment,
                      complex_signal=complex_signal, tol=tol, K=K, modes=modes, T2_b=T2_b, T1_b=T1_b,
                      delta_omega_b=delta_omega_b, estimator=estimator, axial_diffusion=axial_diffusion)
            parts = []
            for together in _some_at_a_time(waveform):
                prepared = [None] * len(together)
                if len(together) > 1 and self._as_distribution(orientation) is None:
                    for seq in together:
                        self._assert_echo_within_walk(seq)
                    with _host_dither.serving("ReplayPack.replay"):
                        prepared = self._prepare_together(
                            together, read=dict(tol=tol, K=K, modes=modes), axial_diffusion=axial_diffusion == "free" and estimator == "axial-orbit", tissue=tissue,
                            scanner=scanner, orientation=orientation, compartment=compartment, T2_b=T2_b, T1_b=T1_b, delta_omega_b=delta_omega_b)
                parts += [self.replay(seq, _prepared=P, **kw) for seq, P in zip(together, prepared, strict=True)]
                _part_company(prepared)
            return _side_by_side(waveform, parts)
        self._assert_echo_within_walk(waveform)
        from .fod import FOD

        dist = self._as_distribution(orientation)
        fod = orientation if isinstance(orientation, FOD) else None
        if dist is not None and any(x is not None for x in (T2_b, T1_b, delta_omega_b)):
            raise ValueError("the pose expansion does not read the bound pool: T2_b, T1_b and delta_omega_b are given "
                             "to a replay at one pose")
        scalar = dict(tissue=tissue, scanner=scanner, orientation=orientation if dist is None else None,
                      compartment=compartment, T2_b=T2_b, T1_b=T1_b, delta_omega_b=delta_omega_b)
        plan_args = dict(tol=tol, K=K, modes=modes)
        kw_rows = dict(tissue=tissue, scanner=scanner, orientation=orientation, compartment=compartment,
                       complex_signal=complex_signal, tol=tol, K=K, modes=modes, T2_b=T2_b, T1_b=T1_b,
                       delta_omega_b=delta_omega_b)
        with _host_dither.serving("ReplayPack.replay"):
            if dist is None or (fod is not None and estimator in ("auto", "odf")):
                P = _prepared if _prepared is not None else self._prepare(
                    waveform, read=plan_args, axial_diffusion=axial_diffusion == "free" and estimator == "axial-orbit", **scalar)
                chosen = None if estimator == "naive" else self._symmetry_read(
                    waveform, P, estimator, fod, scalar, plan_args, axial_diffusion=axial_diffusion)
                if chosen is not None and chosen[0] == "rows":
                    return self._replay_by_rows(waveform, chosen[1], estimator, **kw_rows)
                if chosen is not None:
                    name, P, E = chosen
                elif dist is None:
                    name = "naive"
                    E = _signal_columns(self._walker_phases(P, waveform), P, waveform)
                if chosen is not None or dist is None:
                    from .orbit import WalkerEstimate, walker_estimate

                    if isinstance(E, WalkerEstimate):
                        S, se, _ = E
                    else:
                        ew = P["pathway"] * P["ew"]
                        w, _ = self._select(compartment, P["w"], P["norm"], P["w"], P["ch"], P["n_w"])
                        held = P["norm"] > 0 and np.all(w >= 0)
                        means = [((ew[:, None] * part).sum(0) / P["norm"], walker_estimate(w, ew, part).se if held else np.full(part.shape[1], np.nan))
                                 for part in (_column_blocks(E) if isinstance(E, np.ndarray) else E)]
                        S, se = (np.concatenate(column) for column in zip(*means))
                    plan = P["plan"]
                    if P.get("not_averaged") is not None and isinstance(plan, ReadPlan):
                        plan = _replace_dataclass(plan, estimator_note=P["not_averaged"])
                    if P.get("free_axial_note") is not None and isinstance(plan, ReadPlan):
                        plan = _replace_dataclass(plan, estimator_note=P["free_axial_note"])
                    return planned(S.astype(np.complex128) if complex_signal else np.abs(S), plan, estimator=name, se=se,
                                   unstored_phase_error=self._unstored_phase_error(waveform))
        if estimator not in ("auto", "naive"):
            raise ValueError(f"{estimator}: this pose distribution needs the pose expansion")
        S = self.pose_response(waveform, tissue=tissue, scanner=scanner, compartment=compartment).compose(dist)
        return planned(S if complex_signal else np.abs(S), self._full_plan("the pose expansion reads every band and mode"),
                       estimator="pose", se=np.full(S.shape, np.nan),
                       unstored_phase_error=self._unstored_phase_error(waveform))

    @takes_tissue_dictionary
    def replay_as_it_comes(self, waveform, *, error=None, tissue=None, scanner=None, orientation=None, compartment=None, complex_signal=False,
                           tol=None, K=None, modes=None, estimator="auto", axial_diffusion=False):
        """:meth:`replay` from the first molecules on: a generator of answers, each the signal of all molecules read so far with their standard error ``se`` and ``so_far``, how many
        they are, the bytes fetched and the seconds. The molecules lie in no order in a file, so a portion of them is a fair draw of the whole. It ends when every measurement's ``se`` is at most ``error`` (one
        number, or one a measurement; after two portions at the earliest), or with the walk, where the answer is :meth:`replay`'s but for the contact's rounding, which is reckoned portion by portion::

            for S in pack.replay_as_it_comes(sequence, error=0.002):
                draw(S, S.se)

        Of a file on the Hub opened by reference (:meth:`open`) the next portion is fetched meanwhile, and what is not needed is not fetched."""
        from . import as_it_comes
        if compartment is not None and np.ndim(compartment):
            raise ValueError("as_it_comes_compartment: give a pool by its id; a mask is of the whole walk")
        as_it_comes.refuse_weighted(self.meta, self._column_tensors)
        rows = as_it_comes.edges(self.n_walkers, as_it_comes.PORTION)
        portions = ((self.walkers(a, b), b - a, None, "the pack as it was opened") for a, b in rows)
        return as_it_comes.answers(portions, self.n_walkers, waveform, error=error, complex_signal=complex_signal, compartment=compartment, read=dict(
            tissue=tissue, scanner=scanner, orientation=orientation, tol=tol, K=K, modes=modes, estimator=estimator, axial_diffusion=axial_diffusion))

    def _symmetry_read(self, waveform, P, requested, fod, read, plan_args, *, axial_diffusion):
        """Try the existing scope and symmetry contracts on the prepared scalar read."""
        from . import orbit

        automatic = requested == "auto"
        what = "automatic symmetry read" if automatic else requested
        compartment = read["compartment"]
        free = axial_diffusion == "free"
        if axial_diffusion and not free:
            raise ValueError(f"{what}: axial_diffusion takes 'free' for these estimators (True asked the walk's own "
                             "step grid, which they no longer read)")
        if free:
            if _field_term_active(P):
                raise ValueError(f"{what}: axial_diffusion='free' requires an inactive susceptibility-field term")
            orbit._free_axial_header(self.meta)
            P["free_axial_note"] = ("axial_diffusion='free': the motion along the fibre is read as free diffusion in "
                                    "continuous time at each walker's starting-pool diffusivity; the walk's own "
                                    "axial motion and its step law are not used")
        try:
            orbit._check_orbit_selection(compartment, read, what)
            sym = orbit.symmetry(self, compartment)
            if sym is None:
                raise ValueError(f"{what}: the pack declares no rotational symmetry for this selection")
            if _host_dither.has_dither(self.meta):
                raise ValueError(f"{what}: orbit averaging does not support subtractive dither")
            if waveform.unbalanced:
                raise ValueError(f"{what}: an unbalanced encoding retains phase from the substrate's position")
            scopes = orbit.check_field_scope(self, waveform, compartment=compartment, what=what, _prepared=P)
        except ValueError:
            if automatic:
                return None
            raise

        G = P["G_eff_wf"]
        axis = orbit.read_axis(self, sym[1]) if sym[0] == "axial" else None
        if free and (axis is None or not np.allclose(np.abs(axis), [0, 0, 1], rtol=0, atol=1e-12)):
            raise ValueError(f"{what}: axial_diffusion='free' requires axial symmetry parallel to stored z")
        if fod is None and axis is not None and requested in ("auto", "axial"):
            provenance = self.meta.get("provenance") or {}
            try_axial = requested == "axial" or (provenance.get("axial_diffusion") is not None and np.any(G[..., 2]))
            if try_axial:
                try:
                    if not np.allclose(np.abs(axis), [0, 0, 1], rtol=0, atol=1e-12):
                        raise ValueError("axial_diffusion: the cylinder must be parallel to stored z")
                    axial_P = self._prepare(waveform, read=plan_args, axial_diffusion=True, **read)
                    factor = orbit._axial_factor(self.meta, axial_P, waveform, field_active=_field_term_active(axial_P))
                except ValueError as exc:
                    if not automatic:
                        raise ValueError(f"axial: {exc}") from exc
                    if not str(exc).startswith("axial_diffusion:"):
                        raise
                else:
                    return "axial", axial_P, _dither_corrected_signal(self._walker_phases(axial_P, waveform),
                                                                    axial_P, waveform) * factor
        # the three averages below replace each walker's read by one over its orbit: they keep the expectation only
        # where the weights are themselves invariant, which a weight that varies within a pool is not
        weights_note = self._weights_vary_within_a_pool(P, compartment)
        if weights_note is not None:
            if not automatic:
                raise ValueError(f"{requested}: {weights_note}")
            P["not_averaged"] = weights_note
            return None
        rtol = collinearity_rtol(np.asarray(waveform.G).dtype, G.shape[1])
        if fod is not None and requested in ("auto", "odf"):
            if scopes is None and axis is not None:
                directions, profile, collinear = _gradient_profiles(G, rtol=rtol)
                if automatic and collinear.any() and not collinear.all():
                    return "rows", collinear
                if collinear.all():
                    from .odf_read import _odf_factors

                    exponent = None
                    phase_read = P
                    if free:
                        exponent = orbit._free_axial_exponent(self.meta, P, waveform, profile[..., None])
                        phase_read = dict(P, position_axes=(0, 1))
                    M = _directional_phases(phase_read, profile)
                    w, _ = self._select(compartment, P["w"], P["norm"], P["w"], P["ch"], P["n_w"])
                    factors, _, _, _ = _odf_factors(M, axis, directions, fod.coeffs, fod.lmax, w, P["ew"],
                                                     1e-9, pairwise=True, axial_exponent=exponent)
                    return "odf", P, factors * P["voxel"]
            if not automatic:
                raise ValueError("odf: this read requires a collinear encoding, axial symmetry and no field term")
            return None

        if fod is None and axis is not None and requested in ("auto", "axial-orbit"):
            estimate = self._estimate_by_multiples(P, waveform, compartment, axis=axis, free=free)
            if estimate is not None:
                return "axial-orbit", P, estimate
            exponent = None
            if free:
                exponent = orbit._free_axial_exponent(self.meta, P, waveform, P["G_eff_full"][..., 2:3])
            parallel = (G @ axis)[..., None] * axis
            contrasts = np.concatenate((parallel, G - parallel, np.cross(axis, G)), axis=0)
            fixed, cosine, sine = np.split(_band_phase(dict(P, G_eff_wf=contrasts, projections={}), parts=3), 3, axis=1)
            field = self._walker_field_phase(P, waveform)
            averaged = orbit._axial_average_blocked(fixed, cosine, sine, field)
            if exponent is not None:
                averaged *= np.exp(-exponent)
            averaged *= P["voxel"]
            return "axial-orbit", P, averaged
        if fod is None and sym[0] == "full" and requested in ("auto", "full-orbit"):
            _, profile, collinear = _gradient_profiles(G, rtol=rtol)
            if automatic and collinear.any() and not collinear.all():
                return "rows", collinear
            if collinear.all():
                estimate = self._estimate_by_multiples(P, waveform, compartment, profile=profile)
                if estimate is not None:
                    return "full-orbit", P, estimate
                field = self._walker_field_phase(P, waveform)
                averaged = orbit.full_orbit(_directional_phases(P, profile))
                return "full-orbit", P, averaged * _signal_factor(0.0 if field is None else field, P["voxel"])
        if not automatic:
            raise ValueError(f"{requested}: the waveform and declared symmetry do not support this estimator")
        return None

    def _estimate_by_multiples(self, P, waveform, compartment, *, axis=None, profile=None, free=False):
        """The orbit average of many waveforms that are multiples of a few, as one :class:`~dmipy_replay.replay.orbit.WalkerEstimate`, or
        None where the read is to go walker by walker: too few multiples, a field phase, a gradient along the ``axis``, a diffusivity
        along it that differs between walkers.

        What an average needs of a walker is one radius, ``|M_perp|`` or ``|M|``, and the radius of a multiple is that multiple of it. So
        the walkers are multiplied with the few alone, and no phase is held for every walker and waveform. About an ``axis``
        the two gradient components across it are one complex number: a waveform turned about the axis is a multiple too. ``profile`` is the
        scalar waveform of each row for the average over every direction."""
        from . import orbit

        if _field_term_active(P):
            return None
        G = P["G_eff_wf"]
        w, _ = self._select(compartment, P["w"], P["norm"], P["w"], P["ch"], P["n_w"])
        w, ew = np.asarray(w, np.float64), np.asarray(P["pathway"] * P["ew"], np.float64)
        if not P["norm"] > 0 or np.any(w < 0):
            return None
        if axis is not None:
            along, size = np.linalg.norm(G @ axis, axis=1), np.linalg.norm(G, axis=(1, 2))
            if not free and np.any(along > _SAMPLE_ROUNDING * size):
                return None
            one = np.cross(axis, np.eye(3)[np.abs(axis).argmin()])
            one /= np.linalg.norm(one)
            profile = G @ (one + 1j * np.cross(axis, one))
        groups = _multiples_of_few(profile)
        if groups is None:
            return None
        factor = np.asarray(P["voxel"], np.float64) * (w.sum() / P["norm"])
        if free:
            D_w, b = orbit._free_axial_factors(self.meta, P, waveform, P["G_eff_full"][..., 2:3])
            D = np.unique(D_w[ew != 0])
            if D.size > 1:
                return None
            factor = factor * np.exp(-D.sum() * b)
        few = [row for row, _, _ in groups]
        if axis is not None:
            across = G[few] - (G[few] @ axis)[..., None] * axis
            both = _band_phase(dict(P, G_eff_wf=np.concatenate((across, np.cross(axis, across))), projections={}), parts=2)
            radius, function = np.hypot(*np.split(both, 2, axis=1)), orbit.j0
        else:
            M = orbit._vectors(_directional_phases(P, profile[few]), "full_orbit")
            radius, function = np.linalg.norm(M, axis=-1), orbit._sinc
        value, se = np.empty(len(G)), np.empty(len(G))
        for x, (_, rows, factors) in zip(radius.T, groups):
            value[rows], se[rows], _ = orbit.estimate_of_multiples(function, x, np.abs(factors), w, ew)
        return orbit.WalkerEstimate(value * factor, se * np.abs(factor), None)

    def _weights_vary_within_a_pool(self, P, compartment):
        """``None`` when the pack's spin weights are constant within every selected pool (so the weighted ensemble is
        invariant under the declared symmetry, each pool being a union of orbits), else the reason they are not.
        Constant means equal to a relative 1e-12 of their size. A pack with no compartment channel is one pool."""
        from .compression import occupancy_events

        w, ch = np.asarray(P["w"], np.float64), P["ch"]
        pools = np.zeros(w.shape[0], int)
        if "compartment" in ch:
            col = next(d for d in ch["compartment"]["columns"] if d["name"] == "comp")
            pools = occupancy_events(self.arrays, col)[0].astype(int)
        keep = np.ones(w.shape[0], bool) if compartment is None else pools == int(compartment)
        for pool in np.unique(pools[keep]):
            wp = w[keep & (pools == pool)]
            if np.ptp(wp) > 1e-12 * np.abs(wp).max():
                return (f"the pack's spin weights vary within pool {int(pool)} (from {wp.min():.6g} to {wp.max():.6g}), "
                        "so its weighted ensemble is not invariant under the declared symmetry and an orbit average "
                        "would estimate a different quantity than the weighted plain mean; read with the plain mean")
        return None

    def _replay_by_rows(self, waveform, collinear, estimator, **kw):
        """A sequence some of whose rows allow the orbit average and some do not: the two groups of rows are read
        as the two sequences of one :class:`Protocol` (each at its own rows, each with its own plan, ``se`` and
        estimator), so one row that does not allow an average takes it from no other. ``estimator`` of the result is
        one name per measurement in acquisition order and ``plan`` the tuple (averaged rows, other rows); the other rows
        are read by the estimator the form falls back to, the plain mean (the pose expansion for an orientation distribution)."""
        n = waveform.n_meas
        rows = (np.flatnonzero(collinear), np.flatnonzero(~collinear))
        parts = Protocol([waveform.select(r) for r in rows], rows=rows)
        out = _side_by_side(parts, [self.replay(part, estimator=estimator, **kw) for part in parts])
        names = np.empty(n, object)
        for r, name in zip(rows, out.estimator):
            names[r] = name
        plans = list(out.plan)
        if isinstance(plans[1], ReadPlan):
            plans[1] = _replace_dataclass(plans[1], estimator_note=(
                f"{rows[1].size} of {n} rows are not collinear within the waveform's own precision (rows "
                f"{rows[1].tolist()}), so they are read by the fallback ({out.estimator[1]}), not averaged; the other "
                "rows took the average"))
        out.estimator, out.plan = tuple(names.tolist()), tuple(plans)
        return out

    @counted
    @takes_tissue_dictionary(weighted=True)
    def replay_weighted(self, waveform, *, tissue, v_budget, weights_tol, scanner=None, orientation=None,
                        complex_signal=False, strata=None, tol=None, K=None, modes=None, floor_max=None,
                        allow_uncertified=False):
        """The signal of ``waveform`` on this PERMEABLE REFERENCE pack read at ``tissue.kappa_target`` by likelihood
        weights: the plain replay of the stored paths with one weight per walker at the mean (control variate), every
        tier the pack carries unchanged. Returns a :class:`~dmipy_replay.replay.weights.read.WeightedReplay` whose plans
        state each observable's value, standard error, the truncation and quantisation bounds and the flags; a read the
        plan refuses raises by name. The weights are the replay pack's own column (:attr:`weights`); a replay pack without
        one is refused by name (``weights_column_absent``). Each plan's floor is held to the per-voxel limit the certificate
        promises (a view of a certified columnar object: its ``certificate.json`` ``figures.sd_limit``,
        :attr:`certificate_limit`), which ``floor_max`` may tighten and never loosen; a certified ``.rpk`` pack's (its
        header states no per-voxel limit) and an uncertified pack's to ``floor_max`` alone (none by default).
        A target outside a certified pack's declared permeability range requires ``allow_uncertified=True``.
        See :func:`~dmipy_replay.replay.weights.read.replay_weighted`."""
        from .weights.read import replay_weighted
        return replay_weighted(self, waveform, tissue=tissue, v_budget=v_budget, weights_tol=weights_tol,
                               scanner=scanner, orientation=orientation, complex_signal=complex_signal, strata=strata,
                               tol=tol, K=K, modes=modes, floor_max=floor_max, allow_uncertified=allow_uncertified)

    def replay_weighted_voxels(self, waveform, voxel, *, n_voxels, tissue, v_budget, weights_tol, scanner=None,
                               orientation=None, complex_signal=False, strata=None, tol=None, K=None, modes=None,
                               floor_max=None, allow_uncertified=False):
        """The weighted read of :meth:`replay_weighted` per voxel of the walk: ``voxel`` ``(n_walkers,)`` the voxel each
        walker STARTED in (:func:`~dmipy_replay.phantom.partition.start_voxels`), ``n_voxels`` the partition's voxel
        count (required), each voxel the weighted read of its own
        walkers, self-normalised over them, with its own standard error, effective-sample floor, variance factor and
        refusal; a read with any refused voxel raises naming every one. Returns a
        :class:`~dmipy_replay.replay.weights.read.WeightedVoxels`. See
        :func:`~dmipy_replay.replay.weights.read.replay_weighted_voxels`."""
        from .weights.read import replay_weighted_voxels
        return replay_weighted_voxels(self, waveform, voxel, n_voxels=n_voxels, tissue=tissue, v_budget=v_budget,
                                      weights_tol=weights_tol, scanner=scanner, orientation=orientation,
                                      complex_signal=complex_signal, strata=strata, tol=tol, K=K, modes=modes,
                                      floor_max=floor_max, allow_uncertified=allow_uncertified)

    def replay_g_law_voxels(self, waveform, voxel, *, n_voxels, cell, tissue, scanner, orientation=None):
        """The g-ratio read of the certificate's ``cell`` (``"<gate> | <chi> | <law>"``) per voxel of the walk, off the
        released g-channel layout of the pack's weighted field: per walker the law's moment lead and the salted sketch's
        Gaussian read with its Jensen term, per voxel the two-level mean over every walker and the ``g-subset/1``
        walkers with its standard error. ``waveform`` is the gate (one measurement, no gradient), ``voxel``
        ``(n_walkers,)`` each walker's start voxel (:func:`~dmipy_replay.phantom.partition.start_voxels`), ``n_voxels``
        the walk's voxel count, ``tissue`` the susceptibility alone. A voxel the pack's ``g_promise`` does not serve the
        cell in is refused by name and never computed. Returns a :class:`~dmipy_replay.replay.g_read.GLawVoxels`. See
        :mod:`~dmipy_replay.replay.g_read`."""
        from .g_read import replay_g_law_voxels
        return replay_g_law_voxels(self, waveform, voxel, n_voxels=n_voxels, cell=cell, tissue=tissue, scanner=scanner,
                                   orientation=orientation)

    def replay_g_menu_voxels(self, waveform, voxel, *, n_voxels, request, tissue, scanner, orientation=None,
                             accept_nearest=False, pools=None, D_lumen=None, D_water=None):
        """The g-ratio MENU read of a position-free ``request`` per voxel of the walk, off the released grouped
        g-channel layout of the pack's weighted field: per walker the request's Legendre lead and the four quartile
        sketches' Gaussian read with their Jensen term, per voxel the two-level mean with its standard error, one per
        echo. The limits were measured with impermeable walls and starts outside. The result names the outside water
        and lists the start pools. ``request`` is a
        :class:`~dmipy_replay.replay.g_menu.GRequest` (per outer-radius quartile a histogram of
        g, an optional drift) or a per-cylinder table, read only as its quartiles' histograms. The request is judged
        at the level of the pack's ``g_promise`` its dephasing selects; outside a limit it is refused by name with the
        nearest valid request, which ``accept_nearest=True`` serves and records. Returns a
        :class:`~dmipy_replay.replay.g_menu.GMenuVoxels`. With ``pools`` and both diffusivities, the result also
        carries the lumen and myelin-water reads and the total signal with its standard error for a single voxel
        covering the whole walked cell."""
        from .g_menu import replay_g_menu_voxels
        return replay_g_menu_voxels(self, waveform, voxel, n_voxels=n_voxels, request=request, tissue=tissue,
                                    scanner=scanner, orientation=orientation, accept_nearest=accept_nearest,
                                    pools=pools, D_lumen=D_lumen, D_water=D_water)

    @counted
    @takes_tissue_dictionary
    def walker_signals(self, waveform, *, tissue=None, scanner=None, orientation=None, compartment=None,
                       b1_scale=None, off_resonance_T=None, tol=None, K=None, modes=None,
                       T2_b=None, T1_b=None, delta_omega_b=None, axial_diffusion=False, _band_checked=False):
        """The replay **before the ensemble mean**: ``(w, ew, E)`` with ``w`` the walkers' statistical weights
        ``(n_w,)``, ``ew`` those weights with the relaxation and surface terms applied, and ``E`` the complex
        signal factor of every walker at every measurement, ``(n_w, n_meas)``.

        The naive :meth:`replay` is ``(ew[:, None] * E).sum(0) / w.sum()``; any other grouping of the walkers -- by the
        voxel they started in, which is what partitions one walk into a phantom (RPH.md) -- is the same sum
        over its members with its own normaliser. Knobs resolve as in :meth:`replay`. An unbalanced encoding's
        voxel factor (:meth:`ScannerSequence.voxel_factor`) is carried in ``E`` as a per-measurement scale,
        so the sum above is the voxel's signal. Only the bands and modes the plan names are decoded (``tol=``, ``K=``,
        ``modes=`` as in :meth:`replay`); ``E`` is a :class:`~dmipy_replay.replay.planning.Planned` array whose ``.plan`` is the
        read's :class:`~dmipy_replay.replay.planning.ReadPlan`. With ``b1_scale`` (a scalar or per walker) or
        ``off_resonance_T`` (a scalar or per walker) given, ``E`` comes from the RF-aware route
        (:meth:`replay_bloch`): the transverse magnetisation of each walker at the readout, with the relaxation
        the route applied itself, so ``ew`` is then ``w``. A pack's bound pool is read as :meth:`replay` reads it
        (``T2_b``, ``T1_b``); ``delta_omega_b`` is the RF-aware route's.

        ``axial_diffusion=True`` replaces the stochastic z phase with its conditional Gaussian
        factor on the pack's physics step grid. It uses the C1 history and the walk's pool
        diffusivities. The pack must declare the step in ``provenance.axial_diffusion.step_s``
        and ``increment_law="independent_gaussian"``, certifying free Gaussian z increments
        independent of the transverse path given the history. An active transverse-only
        susceptibility field stays in the phase through the ordinary field contraction.
        The position part of the read plan covers the transverse gradient in the stored frame: its band count
        follows the waveform's whole gradient, as the ordinary read's plan of the same waveform does, while the
        stated band error and the bytes read cover the transverse axes alone (a pure axial gradient reads no
        position band at all).
        For a compartment selection the returned weights outside the selection are zero.

        Of a :class:`~dmipy_replay.acquisition.scanner_sequence.Protocol` (sequences of several echo times) the walk is gone through once for all of them, and ``ew`` is
        ``(n_w, n_meas)`` as ``E`` is: each measurement's own.
        """
        return self._walker_signals_for_read(
            waveform, tissue=tissue, scanner=scanner, orientation=orientation, compartment=compartment,
            b1_scale=b1_scale, off_resonance_T=off_resonance_T, tol=tol, K=K, modes=modes, T2_b=T2_b,
            T1_b=T1_b, delta_omega_b=delta_omega_b, axial_diffusion=axial_diffusion, _band_checked=_band_checked)

    def _walker_signals_for_read(self, waveform, *, tissue=None, scanner=None, orientation=None, compartment=None,
                                 b1_scale=None, off_resonance_T=None, tol=None, K=None, modes=None, T2_b=None,
                                 T1_b=None, delta_omega_b=None, axial_diffusion=False, _band_checked=False, _prepared=None):
        if isinstance(waveform, dict) and "pulse_shape" in waveform:
            stated = [f.name for f in fields(tissue) if getattr(tissue, f.name) not in (None, 0.0)] if isinstance(tissue, Tissue) else None
            if any(value is not None for value in (scanner, b1_scale, off_resonance_T, K, modes, T2_b, T1_b, delta_omega_b)) or (
                    tissue is not None and (stated is None or not set(stated) <= {"rho2", "D"})):
                raise ValueError("position_integrals: scanner, T1, T2, field and band operations are unavailable, and of a tissue only "
                                 "the walls' rho2 and the diffusivity D are read, the wall from contact stored as a running sum "
                                 "(the reserved column local_time_instants is not used); a magnetic field would need the "
                                 "reserved field_instants column")
            view = self._at_tissue(tissue)
            read = dict(orientation=orientation, compartment=compartment, rho2=getattr(tissue, "rho2", None))
            if _integrals.FEATURE not in self.meta.get("requires", []):
                from . import window_ends
                w, ew, E, _ = window_ends.walker_signals(view, waveform, **read)
                return w, ew, E
            return _integrals.walker_signals(view, waveform, **read)
        if _integrals.only(self.meta):
            raise ValueError("position_integral_lobe_shape: allowed shape is square; this pack stores no sine bands")
        waveform = waveform.waveform if hasattr(waveform, "waveform") else waveform
        if not isinstance(waveform, Protocol):
            _assert_single_readout(waveform)
        view = self._at_tissue(tissue)
        if view is not self:
            return view.walker_signals(waveform, tissue=tissue, scanner=scanner, orientation=orientation,
                                       compartment=compartment, b1_scale=b1_scale, off_resonance_T=off_resonance_T,
                                       tol=tol, K=K, modes=modes, T2_b=T2_b, T1_b=T1_b, delta_omega_b=delta_omega_b,
                                       axial_diffusion=axial_diffusion, _band_checked=_band_checked)
        if axial_diffusion and (b1_scale is not None or off_resonance_T is not None):
            raise ValueError("axial_diffusion: the conditional phase needs the scalar replay route")
        prepare = dict(tissue=tissue, scanner=scanner, orientation=orientation, compartment=compartment, read=dict(tol=tol, K=K, modes=modes), T2_b=T2_b, T1_b=T1_b,
                       delta_omega_b=delta_omega_b, axial_diffusion=axial_diffusion, _band_checked=_band_checked)
        scalar = b1_scale is None and off_resonance_T is None
        if isinstance(waveform, Protocol):
            read = dict(prepare, b1_scale=b1_scale, off_resonance_T=off_resonance_T, tol=tol, K=K, modes=modes)
            del read["read"]
            parts = []
            for together in _some_at_a_time(waveform):
                with _host_dither.serving("ReplayPack.walker_signals"):
                    prepared = self._prepare_together(together, **prepare) if scalar else [None] * len(together)
                parts += [self._walker_signals_for_read(seq, _prepared=P, **read) for seq, P in zip(together, prepared, strict=True)]
                _part_company(prepared)
            return (parts[0][0], waveform.scatter([np.broadcast_to(ew[:, None], E.shape) for _, ew, E in parts]),
                    planned(waveform.scatter([E for _, _, E in parts]), tuple(E.plan for _, _, E in parts)))
        if scalar:
            with _host_dither.serving("ReplayPack.walker_signals"):
                P = _prepared if _prepared is not None else self._prepare(waveform, **prepare)
                w = P["w"]
                if axial_diffusion:
                    from .orbit import _axial_factor

                    axial = _axial_factor(self.meta, P, waveform, field_active=_field_term_active(P))
                    w, _ = self._select(compartment, w, P["norm"], w, P["ch"], P["n_w"])
                E = _dither_corrected_signal(self._walker_phases(P, waveform), P, waveform)
                if axial_diffusion:
                    E = E * axial
            return w, P["pathway"] * P["ew"], planned(E, P["plan"])
        E = self.replay_bloch(waveform, b1_scale=b1_scale, off_resonance_T=off_resonance_T, tissue=tissue, scanner=scanner,
                              orientation=orientation, compartment=compartment, complex_signal=True, per_walker=True,
                              T2_b=T2_b, T1_b=T1_b, delta_omega_b=delta_omega_b)
        w = np.asarray(self.spin_weights, np.float64)
        return w, w, planned(E, self._full_plan("the vector-Bloch route reads every band and mode"))

    @counted
    @takes_tissue_dictionary
    def walker_phases(self, waveform, *, tissue=None, scanner=None, orientation=None, compartment=None,
                      weights=None, tol=None, K=None, modes=None, T2_b=None, T1_b=None, delta_omega_b=None,
                      _band_checked=False, _echo_guard=True):
        """:meth:`walker_signals` before the complex exponential: ``(w, ew, phi)`` with ``phi`` the accumulated
        phase of every walker at every measurement, ``(n_w, n_meas)`` real, so that ``E = exp(1j * phi)``. A
        consumer that reduces many walkers over its own groups (an image: the walkers of each voxel) takes the
        phase and forms the exponential and the sums where it accumulates them, on its device; the exponential
        over ``(n_w, n_meas)`` is the one host operation of a replay that does not amortise. Knobs resolve as in
        :meth:`replay` (the plan, ``tol=`` / ``K=`` / ``modes=``, is :meth:`replay`'s, on ``phi.plan``); the RF-aware route has no phase (its signal is the magnetisation vector itself) and is
        :meth:`walker_signals` with ``b1_scale`` or ``off_resonance_T``. An unbalanced encoding is refused
        here: its voxel factor is an amplitude per measurement, which a phase cannot carry, and a consumer
        that formed its own sums would silently omit it -- :meth:`walker_signals` carries it in ``E``.
        ``_echo_guard`` (private) skips the echo check for a route reading a similarity view on the view's own
        clock; see :meth:`_prepare`."""
        waveform = waveform.waveform if hasattr(waveform, "waveform") else waveform
        if _host_dither.has_dither(self.meta):
            raise _host_dither.HostCodingRefusal(
                "host_dither_route", "ReplayPack.walker_phases: a phase cannot carry the division by the dither's "
                "attenuation, and a consumer forming its own sums from it would omit it; use walker_signals, whose E "
                "carries it, or replay")
        view = self._at_tissue(tissue)
        if view is not self:
            return view.walker_phases(waveform, tissue=tissue, scanner=scanner, orientation=orientation,
                                      compartment=compartment, weights=weights, tol=tol, K=K, modes=modes,
                                      T2_b=T2_b, T1_b=T1_b, delta_omega_b=delta_omega_b, _echo_guard=_echo_guard)
        read = dict(tol=tol, K=K, modes=modes) if weights is None else dict(tol=None, K=None, modes=None)   # a caller's weights are on every band
        P = self._prepare(waveform, tissue=tissue, scanner=scanner, orientation=orientation, compartment=compartment, read=read,
                          T2_b=T2_b, T1_b=T1_b, delta_omega_b=delta_omega_b, _band_checked=_band_checked,
                          _echo_guard=_echo_guard)
        if np.any(P["voxel"] != 1.0):
            raise ValueError(
                "this encoding leaves a net moment at the readout, so the voxel's extent multiplies the signal by "
                "a factor per measurement (ScannerSequence.voxel_factor). A phase cannot carry an amplitude, and a "
                "consumer forming its own sums from these phases would omit it silently; use walker_signals, "
                "whose E carries it, or replay")
        if weights is not None:
            P["W"] = self._check_weights(weights, P, orientation)
        w = np.asarray(self.spin_weights, np.float64)
        return w, P["pathway"] * P["ew"], planned(self._walker_phases(P, waveform), P["plan"])

    @takes_tissue_dictionary
    def field_term_active(self, waveform, *, tissue=None, scanner=None, orientation=None, compartment=None,
                          tol=None, K=None, modes=None, T2_b=None, T1_b=None, delta_omega_b=None):
        """Whether :meth:`walker_phases` of ``waveform`` carries a susceptibility-field term: the pack's declared
        field, the tissue's chi and the scanner's B0 resolve to a nonzero term (:func:`field_term`) AND the plan reads
        a mode of it, so it answers for the plan the read resolves to: a stated plan (``tol=0.25``) drops a spin echo's residual only when
        it falls below ``tol`` for THAT read (all 16 modes of the committed short spin echo; but 9 of 128 modes are
        kept for a PGSE of 0.5 ms pulses 4 ms apart at b = 1e5 s/m^2, 3 T, chi_iso = -1e-6), and ``tol=None`` keeps
        every mode. That term does not scale with the gradient, so a phase read that assumes ``phi`` linear in the
        gradient (:func:`~dmipy_replay.replay.orbit.phase_vectors`) refuses when this is True; the orientation-average
        reads (:func:`~dmipy_replay.replay.orbit.phase_split`, ``axial_read``, ``full_read``) serve it only for
        compartments declared uniform (:func:`~dmipy_replay.replay.orbit.field_scopes`). A refocused read answers False only if its plan
        keeps no field mode; one that keeps a residual answers True. Arguments as :meth:`walker_phases`."""
        waveform = waveform.waveform if hasattr(waveform, "waveform") else waveform
        view = self._at_tissue(tissue)
        if view is not self:
            return view.field_term_active(waveform, tissue=tissue, scanner=scanner, orientation=orientation,
                                          compartment=compartment, tol=tol, K=K, modes=modes,
                                          T2_b=T2_b, T1_b=T1_b, delta_omega_b=delta_omega_b)
        P = self._prepare(waveform, tissue=tissue, scanner=scanner, orientation=orientation, compartment=compartment,
                          read=dict(tol=tol, K=K, modes=modes), T2_b=T2_b, T1_b=T1_b, delta_omega_b=delta_omega_b)
        return _field_term_active(P)

    def _check_weights(self, weights, P, orientation):
        """Validate a caller's per-position replay weights, and refuse the cases this route cannot serve.

        Shape alone is not enough to make weights the right ones. It is identical for every window once
        ``K`` and ``n_meas`` match, so weights built on the SEQUENCE's grid rather than the pack's pass a
        shape test and encode a 45 per cent error in b. The dtype matters too: an integer array is silently
        truncated and a complex one silently loses its imaginary part.
        """
        if len(P["windows"]) > 1:
            raise ValueError("weights= are the per-position replay weights of ONE window, and this pack stores its walk in "
                             f"{len(P['windows'])} windows; give the waveform and let the replay read every window")
        W = np.asarray(weights)
        if not np.issubdtype(W.dtype, np.floating):
            raise ValueError(
                f"weights must be real floating point; got {W.dtype}. An integer array is truncated and a "
                f"complex one loses its imaginary part, both silently")
        W = W.astype(np.float64)
        want = (self.n_coeffs * 3, P["G_eff_wf"].shape[0])
        if W.shape != want:
            raise ValueError(
                f"weights are this pack's replay weights for ONE position, {want} -- (n_coeffs * 3, "
                f"n_meas). Got {W.shape}. dmipy_replay.phantom.bore.delivered_weights builds them per voxel, "
                f"and must be given THIS pack's window: K={self.K}, T={self.T_window!r}")
        if not np.all(np.isfinite(W)):
            raise ValueError("weights are not finite, so the phase they produce is not a signal")
        if orientation is not None:
            raise ValueError(
                "weights= and orientation= cannot both be given. A pose is carried by ROTATING the gradient "
                "before it is projected, and supplied weights replace that projection wholesale -- so the "
                "pose would be silently discarded (measured: 48 per cent of the signal). Build the weights "
                "for the posed gradient instead, which reproduces the pose exactly")
        if P["B0"] is not None:
            raise ValueError(
                "weights= cannot be combined with an active susceptibility field yet. The field branches of "
                "this contraction rebuild the gradient from the nominal sequence and do not read supplied "
                "weights, so the result would be bit-identical to passing none -- including for weights of "
                "zero. That is silently wrong in exactly the low-field case this exists for (dmipy-sim#369)")
        return W

    def _prepare_together(self, sequences, **prepare):
        """:meth:`_prepare` of several sequences that will form what they leave of the stored bands and of the field's modes in one product for all: when the first of
        them asks, and not where none does (a read by a pore's symmetry has its own way)."""
        prepared = [self._prepare(sequence, **prepare) for sequence in sequences]
        in_field: dict[tuple, list] = {}
        in_gradient: dict[tuple, list] = {}
        for P, sequence in zip(prepared, sequences, strict=True):
            if _field_term_active(P) and _stored_channel(P["ch"], "susc_field_basis") is not None:
                P["field_lot"] = lot = in_field.setdefault((P.get("M_use"), tuple(P["b0_dir"])), [])
                lot.append((P, sequence))
            if np.any(P["G_eff_wf"]) and len(P["G_eff_wf"]) <= _MANY_COLUMNS:
                P["band_lot"] = lot = in_gradient.setdefault(_bands_of(P)[1:], [])
                lot.append(P)
        return prepared

    def _walker_phases(self, P, waveform):
        """``(n_w, n_meas)`` accumulated phase of every walker under the prepared acquisition ``P``: the gradient
        from :func:`_band_phase`, and with a field the path channel contracted under the pose's field direction
        (the grid route, a pack without the path channel, samples the stored basis along the decoded path).

        The gradient term is :func:`_band_phase` and nothing else, so it is the same number
        :func:`~dmipy_replay.replay.study.walker_primitives` contracts, on every route and at every ``b``
        (dmipy-sim#484)."""
        phi = _band_phase(P, W=P.get("W"))
        field = self._walker_field_phase(P, waveform)
        return phi if field is None else phi + field

    def _walker_field_phase(self, P, waveform):
        """The prepared acquisition's susceptibility phase, shared by scalar and orbit reads."""
        if not _field_term_active(P):
            return None
        ch, B0, chi_aniso = P["ch"], P["B0"], P["chi_aniso"]
        gm = ch.get("susceptibility_grid")
        chi_i = float(P["chi_iso"])
        if _stored_channel(ch, "susc_field_basis") is None:
            raise ValueError("this replay has a field term and the pack carries no field channel (C3)")
        iso, aniso, names = _path_field_terms(P, waveform)
        phase = chi_i * iso
        if chi_aniso and _has_aniso(gm, names):
            phase = phase + float(chi_aniso) * aniso
        return (float(B0) * phase)[:, None]

    def _has_walked_binding(self):
        channels = (self.meta.get("compression") or {}).get("channels") or {}
        compartment = channels.get("compartment") or {}
        provenance = self.meta.get("provenance") or {}
        return (provenance.get("binding_already_walked") is True
                or any(column["name"] == "bound" and column["kind"] == "events"
                       for column in compartment.get("columns") or ())
                or any(key.rsplit("/", 1)[-1].startswith("bound_events_") for key in self.arrays))

    def _assert_binding_read(self, tissue=None, rows=None):
        if self._has_walked_binding():
            raise ValueError("binding_already_walked: the walk already carries bound events")
        weights = self.arrays.get("spin_weights")
        if weights is not None:
            weights = np.asarray(weights) if rows is None else np.asarray(weights)[rows]
            if weights.size and not np.all(weights == weights.flat[0]):
                raise ValueError("binding_geometry_unproven: varying spin weights; nearest served case: "
                                 "uniform volume water in one sealed cylinder")
        provenance = self.meta.get("provenance") or {}
        scaling = provenance.get("diffusivity_scaled") or {}
        permeability = scaling.get("permeability") or {}
        if any(pair["walked"] != pair["replayed"] for pair in permeability.values()):
            raise ValueError("binding_with_changed_permeability: the permeability view changes the walked value")
        if tissue is not None and tissue.kappa_target is not None:
            target = np.asarray(tissue.kappa_target)
            spec = self.substrate
            if spec is None:
                raise ValueError("binding_with_changed_permeability: the walked permeability is absent")
            actual: list[float | list] = []
            for wall in spec.walls:
                if wall.outside_pool is not None:
                    permeability = wall.permeability if wall.permeability_table is None else wall.permeability_table
                    actual.extend((permeability.in_to_out, permeability.out_to_in))
            if not actual:
                actual = [0.0]  # lab: fallback-ok no crossing is possible through an impermeable boundary
            try:
                unchanged = all(bool(np.all(target == np.asarray(value))) for value in actual)
            except ValueError:
                unchanged = False
            if not unchanged:
                raise ValueError("binding_with_changed_permeability: kappa_target differs from the walked value")

        if tissue is not None:
            unsupported = [field.name for field in fields(tissue)
                           if field.name != "kappa_target" and getattr(tissue, field.name) is not None
                           and not (field.name == "chi_aniso" and tissue.chi_aniso == 0)]
            if unsupported:
                raise ValueError(f"binding_tissue_unsupported: {', '.join(unsupported)}")

    def _binding_diffusivity(self, compartment=None):
        """The diffusivity of the water read (m^2/s): of pool ``compartment``, else the one all the pack's waters share."""
        spec = self.substrate
        D = self.diffusivity
        if spec is not None:
            water = [D if pool.D is None else pool.D for pool in spec.pools
                     if pool.water_fraction is not None and pool.water_fraction > 0 and compartment in (None, pool.id)]
            if any(abs(d - water[0]) > 1e-9 * water[0] for d in water) or (water and compartment is None and abs(D - water[0]) > 1e-9 * D):
                raise ValueError("binding_diffusivity_ambiguous: contact curve needs one stored water diffusivity")
            D = water[0] if water and compartment is not None else D
        return D

    def _binding_contact_band(self, *windows):
        from .compression import c2_bands_K, has_c2

        band = 0.0  # lab: fallback-ok accumulator before visiting the stored windows
        for pack, _, duration in windows:
            channels = (pack.meta.get("compression") or {}).get("channels") or {}
            channel = channels.get("boundary_local_time")
            if not has_c2(pack.arrays):
                from .features import refuse_unkept_contact
                refuse_unkept_contact(self.meta)                              # the file's own sentence, where it has one
                raise ValueError("binding_contact_absent: binding requires banded wall contact")
            count = c2_bands_K(pack.arrays, channel)
            if count <= 0:
                raise ValueError("binding_contact_absent: the contact is stored without sine bands, which the binding read takes")
            band = max(band, duration / count)
        return band

    def _binding_walkers(self, compartment):
        """The rows that started in pool ``compartment`` and stay there; None for a read of every walker."""
        if compartment is None:
            return None
        labels = self.arrays.get("comp_static")
        if labels is None:
            raise ValueError("binding_compartment_unstated: the pack does not store which water each walker belongs to for the whole walk")
        rows = np.flatnonzero(np.asarray(labels) == compartment)
        if not rows.size:
            raise ValueError(f"binding_compartment_empty: no walker belongs to pool {compartment!r}")
        return rows

    def _binding_events(self, *, kappa, tau, seed, acquisition_end, rows=None, compartment=None):
        from .binding_contact import contact_bridges, binding_events, of_walkers
        from .features import refuse_unkept_contact

        D = self._binding_diffusivity(compartment)
        end = float(acquisition_end)
        horizon = self.T_window * self.n_windows
        if not np.isfinite(end) or not 0 <= end <= np.nextafter(horizon, np.inf):
            raise ValueError("binding_acquisition_invalid: acquisition_end lies outside the stored walk")
        end = min(end, horizon)
        self._assert_windows_reach(end)
        n_walkers = self.n_walkers if rows is None else rows.size
        windows = self._windows()
        self._binding_contact_band(*windows[:1])
        if kappa != 0:
            refuse_unkept_contact(self.meta)
        bridges = [] if kappa == 0 else contact_bridges(windows, self.n_walkers, end)
        bridges = bridges if rows is None else of_walkers(bridges, rows)
        return binding_events(bridges, n_walkers, kappa=kappa, tau=tau, D=D,
                              seed=seed, acquisition_end=end, places=rows)

    def replay_binding(self, *, times, kappa, tau, seed, T1_free, T2_free, T1_bound, T2_bound,
                       rf=(), initial_mz=1.0, route="contact", recover_longitudinal=False,
                       longitudinal=None, rf_step_s=None, start="free", window=None,
                       K=None, error_floor=None, walker_block_size=None, tissue=None, rf_step_error=None, delta_omega_b=None, compartment=None):
        """Read free, bound and total magnetisation without gradients.

        ``compartment`` reads one water of a tissue whose walls let nothing through, by its pool id: the axons, the sheaths or the
        water between. ``kappa`` holds at every wall it touches. Loss at those walls goes in as this water's ``T2_free``.

        This vector read carries no surface relaxation or susceptibility field phase.
        Times increase from zero in seconds. Set longitudinal="recover" to include regrowth
        in both pools. A bound or equilibrium start samples the stored local time of a
        window (seconds) that leaves room for the acquisition. For an exchange-free start
        pass kappa=0 and the equilibrium length K (metres). The error floor, when supplied,
        is the maximum componentwise standard error in any reported signal. Finite RF
        chooses a step from the train-wide M_z error estimate, with an absolute
        tolerance of rf_step_error (default 1e-4). An explicit rf_step_s sets the step limit.
        If both are supplied, the step must meet the specified tolerance.
        The signed M_z offset estimate is coarse minus refined, mixed by the
        reported free and bound water shares at each sample. Walker blocks limit
        intermediate memory; they leave every draw as it is and move a binding time by rounding at most.

        ``seed`` draws who binds and for how long, by a walker's place in the pack: two packs read with one seed share
        their draws. Give each water, and each pack whose errors are to be independent, a seed of its own.
        """
        from .binding import (BINDING_EFFECTIVE_WALKERS_LIMIT, BindingRead, _CYLINDER, _SHARE, _PULSES,
                              _STARTS, _unproven, binding_coverage, binding_parameters, binding_rf_accuracy,
                              binding_signal, contact_band_offset, contact_resolution, read_binding_bloch)
        from .binding_contact import bound_start, contact_bridges, binding_events, of_walkers
        from .features import refuse_unkept_contact

        rows = self._binding_walkers(compartment)
        self._assert_binding_read(tissue, rows)
        if route == "candidates":
            raise ValueError("binding_record_unsupported: nearest served route is banded wall contact")
        if route != "contact":
            _unproven(f"route {route!r}", "banded wall contact on " + _CYLINDER)
        if delta_omega_b is not None and delta_omega_b != 0:
            raise ValueError("binding_bound_offset_unsupported: the bound pool must have zero frequency offset")
        kappa, tau = binding_parameters(kappa, tau)
        times = np.asarray(times, np.float64)
        if (times.ndim != 1 or not times.size or not np.all(np.isfinite(times))
                or times[0] != 0 or np.any(times[1:] <= times[:-1])):
            raise ValueError("binding_acquisition_invalid: times must increase from zero")
        horizon = self.T_window * self.n_windows
        if times[-1] > np.nextafter(horizon, np.inf):
            raise ValueError("binding_acquisition_invalid: requested times exceed the stored walk")
        read_times = np.minimum(times, horizon)
        end = float(read_times[-1])
        self._assert_windows_reach(end)
        if start not in _STARTS:
            _unproven(f"start {start!r}", _CYLINDER + ", free start")
        if start == "free" and (window is not None or K is not None):
            unused = ", ".join(name for name, value in (("window", window), ("K", K)) if value is not None)
            raise ValueError(f"binding_start_unsupported: {unused} requires a bound or equilibrium start")
        if error_floor is not None and (not np.isfinite(error_floor) or error_floor <= 0):
            raise ValueError("binding_error_floor_invalid: expected a positive finite standard error")

        rf = tuple(rf)
        D = self._binding_diffusivity(compartment)
        evidence, diffusion_s = binding_coverage(self.substrate, D, kappa, start, _PULSES if rf else _SHARE, compartment)
        windows = self._windows()
        through = end
        if start != "free":
            available = horizon - end
            if (window is None or not np.isfinite(window) or window <= 0 or available <= 0
                    or window + end > np.nextafter(horizon, np.inf)):
                raise ValueError(f"binding_window_invalid: window must be in (0, {available:g}] s")
            window = min(window, available)
            through += window
            self._assert_windows_reach(through)
        band_s = self._binding_contact_band(*(item for item in windows if item[1] < through or item[1] == 0))
        if recover_longitudinal and longitudinal is not None and longitudinal != "recover":
            raise ValueError("binding_longitudinal_conflict: longitudinal and recover_longitudinal disagree")
        if longitudinal is None:
            longitudinal = "recover" if recover_longitudinal else "decay"
        if not np.isfinite(initial_mz):
            raise ValueError("binding_initial_mz_invalid: initial_mz must be finite")
        step, pool_offsets, rf_error = binding_rf_accuracy(
            rf, read_times, self.dt, relaxation=(T1_free, T2_free, T1_bound, T2_bound),
            initial_mz=initial_mz, longitudinal=longitudinal, rf_step_s=rf_step_s,
            rf_step_error=1e-4 if rf_step_error is None else rf_step_error,
        )
        if rf_step_s is not None:
            if step is None:
                raise ValueError("binding_rf_step_unused: rf_step_s requires a finite pulse")
            if rf_step_error is not None and rf_error > rf_step_error:
                raise ValueError("binding_rf_error_above_budget: rf_step_s exceeds rf_step_error")

        def propagate(events):
            return read_binding_bloch(events, read_times, rf, self.dt, T1_free=T1_free,
                                      T2_free=T2_free, T1_bound=T1_bound, T2_bound=T2_bound,
                                      initial_mz=initial_mz,
                                      longitudinal=longitudinal, rf_step_s=step, walker_block_size=walker_block_size)

        free_events = None
        if start != "bound":
            free_events = self._binding_events(kappa=kappa, tau=tau, seed=seed, acquisition_end=end, rows=rows, compartment=compartment)

        walkers = self.n_walkers if rows is None else rows.size
        unit = np.ones(walkers)
        if free_events is not None:
            free_vectors, free_mask = propagate(free_events)

        def summarize(vectors, mask, weights):
            return (binding_signal(vectors * ~mask[:, :, None], weights),
                    binding_signal(vectors * mask[:, :, None], weights),
                    binding_signal(vectors, weights),
                    binding_signal(mask, weights))

        variance = window_lt = normalization = None
        if start == "free":
            window = None
            results = summarize(free_vectors, free_mask, unit)
        else:
            if kappa == 0:
                if tau != np.inf:
                    raise ValueError("binding_dwell_invalid: an exchange-free bound start requires tau=inf")
                if K is None or not np.isfinite(K) or K <= 0:
                    raise ValueError("binding_equilibrium_length_missing: kappa=0 requires positive finite K")
            elif K is None:
                K = kappa * tau
            else:
                raise ValueError("binding_equilibrium_length_invalid: supply K only with kappa=0")
            if not np.isfinite(K) or K <= 0:
                raise ValueError("binding_equilibrium_length_invalid: kappa * tau must be positive and finite")
            surface_to_volume = None if rows is not None else self.meta["walk_params"].get("surface_to_volume_m_inv")
            normalization = "ensemble" if surface_to_volume is None else "surface_to_volume"
            refuse_unkept_contact(self.meta)
            bridges = contact_bridges(windows, self.n_walkers, end + window)
            bridges = bridges if rows is None else of_walkers(bridges, rows)

            def read_window(length, contacts):
                origins, levels, weights, var, mean = bound_start(contacts, walkers, length, D=D, K=K, seed=seed, places=rows)
                events = binding_events(contacts, walkers, kappa=kappa, tau=tau, D=D, seed=seed,
                                        acquisition_end=end, bound_origins=origins, bound_levels=levels, places=rows)
                vectors, mask = propagate(events)
                values = (vectors * ~mask[:, :, None], vectors * mask[:, :, None], vectors, mask)
                combined = [v * weights.reshape((walkers,) + (1,) * (v.ndim - 1)) for v in values]
                if start == "equilibrium":
                    combined[0] += free_vectors * ~free_mask[:, :, None]
                    combined[1] += free_vectors * free_mask[:, :, None]
                    combined[2] += free_vectors
                    combined[3] += free_mask
                    weights = weights + 1
                return tuple(binding_signal(v, weights) for v in combined), var, mean

            results, variance, mean_lt = read_window(window, bridges)
            window_lt = mean_lt if surface_to_volume is None else D * float(surface_to_volume) * window

        if error_floor is not None and any(not np.all(s.se <= error_floor) for s in results[:3]):
            suggestion = "no longer window is available on this walk"
            if window is not None:
                length = window
                while length < available:
                    length = min(2 * length, available)
                    self._assert_windows_reach(end + length)
                    tested, _, _ = read_window(length, [b if rows is None else of_walkers([b], rows)[0]
                                                     for b in contact_bridges(windows, self.n_walkers, end + length)])
                    if all(np.all(s.se <= error_floor) for s in tested[:3]):
                        suggestion = f"window {length} s meets the requested floor"
                        break
                    suggestion = f"no tested window through {length:g} s meets the requested floor"
            raise ValueError(f"binding_error_above_floor: {suggestion}")

        free, bound, total, share = results
        resolved, cohort_error = contact_resolution(
            times, rf, band_s=band_s, diffusion_s=diffusion_s,
            early_error=evidence.geometry == _CYLINDER and evidence.strength <= 1,
        )
        pool_offset_difference = pool_offsets[:, 1] - pool_offsets[:, 0]
        rf_offset = pool_offsets[:, 0] + share.signal * pool_offset_difference
        rf_offset_se = share.se * np.abs(pool_offset_difference)
        return BindingRead(times, free, bound, total, share.signal, seed, kappa, tau,
                           share.se, start, window, variance, window_lt, normalization, resolved, cohort_error,
                           step, rf_offset, rf_offset_se, rf_error, BINDING_EFFECTIVE_WALKERS_LIMIT,
                           contact_band_offset(band_s / diffusion_s), evidence.measurement)

    @counted
    @takes_tissue_dictionary
    def replay_bloch(self, waveform, *, b1_scale=None, off_resonance_T=None, tissue=None, scanner=None,
                     orientation=None, compartment=None, complex_signal=False, per_walker=False,
                     crusher_seed=0, backend="numpy", T2_b=None, T1_b=None, delta_omega_b=None):
        """The RF-aware replay: each walker's magnetisation vector propagated through the actual sequence
        operators on this pack's walk (:func:`~dmipy_replay.replay.bloch.replay_bloch`).

        This route reads the waveform's PHYSICAL ``G`` and applies its pulses; :meth:`replay` reads ``G_eff``
        with the pulses folded in. The magnitude route of :meth:`replay` assumes ideal pulses and reads the
        signal as a phase sum, so it cannot carry anything that acts on the magnetisation vector: a flip angle that is not nominal
        (``b1_scale``), a finite pulse, a pulse train's coherence pathways. Those are what this route is for,
        and it costs a propagation per piece instead of a projection.

        Knobs are the same as :meth:`replay` and resolve the same way; the pose rotates the
        acquisition and the field direction as it does there. ``b1_scale`` scales every flip angle, as a scalar
        or per walker. ``off_resonance_T`` is a **uniform** static field offset (a field-map value, in T) every
        walker precesses in through the actual pulses -- what a macroscopic layer of a phantom is (RPH.md 5.1).
        ``per_walker`` returns every walker's transverse magnetisation at the readout, ``(n_w, n_meas)`` complex,
        unweighted, instead of the ensemble mean (single-readout sequences).

        A sequence's ``crusher`` is applied here (dmipy-sim#305), and so is the voxel itself for an encoding
        that leaves a net moment at the readout (dmipy-sim#375), or for a train of pulses with a moment between any two of
        them, though the lobes cancel at the readout: each walker is placed at its own drawn
        offset in the prescribed voxel, which is what a played spoiler winds across; a declared ``crusher`` is
        for a winding the waveform does not play in ``G``. The declared one is the voxel-scale spoiler, which a
        micron cell cannot produce geometrically -- a gradient cannot wind much beyond 2 pi across it -- so it
        is modelled as the forward engine models it (dmipy-sim's ``engine.bloch._build_crusher``): each
        walker carries a macroscopic coordinate ``u`` in [0, 1) and accrues ``2 pi n_cycles u`` over each
        crusher window, so the ensemble dephases over ``n_cycles`` turns. Without it every coherence pathway
        of a pulse train stays degenerate and recombines, and the echo barely depends on the refocusing flip
        angle, which is not what a train does. ``crusher_seed`` draws those coordinates, so a replay of one
        pack and one sequence is reproducible.

        ``backend`` names the propagator, one of :attr:`BLOCH_BACKENDS`: ``"numpy"``, the reference and the default, or
        ``"jax"`` (the ``jax`` extra) where it is stated; both take the same arguments.

        A readout is read at its own instant: the piece of the walk it falls in is cut there, so a readout that is not
        on a block's end (the sequence's grid is not the pack's) is neither early nor late by up to half a block.

        Each piece of the walk (the block grid cut at every RF instant and every readout) reads the exact occupancy runs of its own
        interval (RPK.md 9.5.7): a walker that changes pool inside a block spends each side of the change in its pool,
        and a block that a pulse splits is split at the pulse. Over each piece the longitudinal magnetisation
        recovers toward 1, ``M_z <- 1 + (M_z - 1) exp(-ell / T1)``, the rate blended by the piece's occupancies; the
        equilibrium is 1 per walker for every pool, a pool's water weight being counted once, in the ensemble
        mean's spin weights. A walker starts the first window at ``M = (0, 0, 1)``. A pack that carries
        the ``bound`` column
        (RPK.md 5.3, 6.5) is read with the joint occupancy and needs the bound pool's ``T2_b``, ``T1_b`` (s) and
        ``delta_omega_b`` (rad/s, its offset from the free pools), all required and without a default; a pack without
        the column refuses all three.
        """
        view = self._at_tissue(tissue)
        if view is not self:
            return view.replay_bloch(waveform, b1_scale=b1_scale, off_resonance_T=off_resonance_T, tissue=tissue, scanner=scanner, orientation=orientation, compartment=compartment, complex_signal=complex_signal, per_walker=per_walker, crusher_seed=crusher_seed, backend=backend, T2_b=T2_b, T1_b=T1_b, delta_omega_b=delta_omega_b)
        self._assert_echo_within_walk(waveform)
        if backend not in self.BLOCH_BACKENDS:
            raise ValueError(f"backend={backend!r}: this pack's propagators are {sorted(self.BLOCH_BACKENDS)}")
        _rb = self.BLOCH_BACKENDS[backend]()
        from .bloch import _bloch_timeline
        from .compression import occupancy_pieces, local_time_at, positions_at, window_event_t0
        from ._replay_kernel import gate_weights
        P = self._prepare(waveform, tissue=tissue, scanner=scanner, orientation=orientation, compartment=compartment,
                          relaxation=False, surface=False, pathway=False, echoes="each")
        if not waveform.rf:
            raise ValueError("the Bloch route replays an RF schedule and this sequence carries none. Without a "
                             "pulse there is nothing this route adds over replay().")
        end = _duration(waveform)
        tol = min(1e-12, 1e-6 * float(waveform.dt))
        rf = RFSchedule(e for e in waveform.rf if e.window[0] <= end + tol)
        if not waveform.voxel_declared and np.any(waveform.G):       # the voxel's winding is judged from the roles
            rf.refuse_unknown_roles()
        ch, dt = P["ch"], P["dt"]
        n_t = int(self.n_t)
        # A finite pulse can start before readout with its centre outside the propagated interval.
        # The window timelines include the part played before the echo.
        _bloch_timeline([e for e in rf if e.t_s <= end + tol], n_t, dt)
        # the readouts, at their own instants: the sequence's echoes, else its last sample -- the acquisition's own end,
        # never the walk's, so a shorter acquisition on a longer pack is read at its readout
        echoes = _readout_times(waveform)
        single = len(echoes) == 1
        if per_walker and not single:
            raise ValueError("per_walker reads each walker at the readout of a single-echo sequence")
        T2v, T1v = P["T2"], P["T1"]
        bcol = self._bound_pool(ch, T2_b, T1_b, delta_omega_b, bloch=True, reads_relaxation=True)
        relax = None
        if T2v is not None or T1v is not None or bcol is not None:
            col = next(d for d in ch["compartment"]["columns"] if d["name"] == "comp")
            n_ids = 2 if col["kind"] == "fraction" else self._n_pool_ids(col)   # a fractional occupancy is two pools

            # the Bloch route reads a rate as 1/T: "no decay in this pool" is an infinite time
            def per_pool(v, what):
                out = self._by_pool(v, what)
                if out is None:
                    return [np.inf] * n_ids
                if len(out) < n_ids:
                    raise ValueError(f"the compartment channel addresses pool id {n_ids - 1} and the embedded spec "
                                     f"declares {len(out)} pools: the pack is inconsistent")
                return out[:n_ids]                                      # the spec may name more pools than the channel labels
            relax = dict(T2_per_comp=per_pool(T2v, "T2"), T1_per_comp=per_pool(T1v, "T1"))
        if P["rho1"] is not None and float(P["rho1"]) != 0.0:
            # the vector-Bloch route propagates the actual M = (Mx, My, Mz) through the real pulses, so Mxy and
            # Mz are already separate at every step; this route's `surface_relaxivity` (below) attenuates Mxy
            # only, the same transverse-only mechanism the forward engine uses (engine/bloch.py). Extending it to
            # a longitudinal wall term means a parallel attenuation on the Mz deviation, a distinct forward-style
            # mechanism from the C2 scalar/closed-form routes this knob otherwise reaches -- refused rather than
            # silently dropped (dmipy-sim#574).
            raise ValueError("replay_bloch does not apply rho1 (longitudinal surface relaxivity): it propagates "
                             "the magnetisation vector through the real pulses and attenuates Mxy only, like the "
                             "forward engine; use replay() for the C2 scalar route, which applies rho1")
        surface = None
        if P["rho2"] is not None and float(P["rho2"]) != 0.0:
            D_walk = self.diffusivity if P["D"] is None else P["D"]
            summed = _contact_sum.is_contact_sum(ch.get("boundary_local_time"))
            if D_walk is None and not summed:                  # a running sum states each entry's own D
                raise ValueError("rho2 needs the walk's diffusivity: the pack did not record it, pass D=")
            if not self.has_surface:
                from .features import refuse_unkept_contact
                refuse_unkept_contact(self.meta)                              # the file's own sentence, where it has one
                raise ValueError("surface relaxivity was requested but this pack carries no C2 channel")
            if D_walk is not None:
                self._check_rho2(float(P["rho2"]) / float(D_walk))
            surface = dict(surface_relaxivity=float(P["rho2"]), D=None if D_walk is None else float(D_walk), rho=float(P["rho2"]))
        n_w = P["n_w"]
        off = None
        if off_resonance_T is not None and np.any(np.asarray(off_resonance_T, np.float64) != 0.0):
            off = np.asarray(off_resonance_T, np.float64).reshape(-1)
            if off.size not in (1, n_w):
                raise ValueError(f"off_resonance_T is a scalar or one value per walker ({n_w}); got {off.shape}")
        per_block_all = None
        if getattr(waveform, "crusher", None) is not None:
            from .bloch import _build_crusher
            rate, has = _build_crusher(waveform.crusher, P["dt_wf"], P["G"].shape[1])   # rad/step, waveform grid
            if has and np.any(rate):
                # the macroscopic coordinate is STRATIFIED over the ensemble, (i + 1/2) / n_w dealt to the walkers
                # by the seed: a declared winding of a whole number of turns then cancels the crushed pathways
                # exactly, where n_w uniform draws leave them at 1/sqrt(n_w) (dmipy-sim#393: a 0.2 % offset on a
                # crushed spin echo against the enumeration)
                # the rate as a density (rad/s) carried onto the walk's block ends, then back to radians per block: the
                # phase of each window is preserved however the two grids differ. The propagator reads these as SAMPLES
                # at the block ends (a sampled rate, integrated with the path interpolant), so a window takes the whole
                # walk's samples sliced, never a window's own weights, whose shared block end would be halved
                per_block_all = np.asarray(gate_weights(rate / P["dt_wf"], P["dt_wf"], n_t, dt), np.float64).reshape(-1, n_t)[0] * dt
                u = np.random.default_rng(int(crusher_seed)).permutation((np.arange(n_w) + 0.5) / n_w)
        r_v = None
        wound = waveform.unbalanced
        if not wound and rf.splitting_pulse is not None and not waveform.voxel_declared:
            # a train is a sum over pathways: one whose lobes cancel at the readout is still wound between its pulses
            between = waveform.wound_between_pulses(rf)
            wound = bool(np.any(between))
            if wound:
                waveform._require_voxel(between, "the gradient leaves a moment between two pulses of a train")
        selects = False
        if not wound and waveform.voxel_scale != "substrate":
            # a pulse of finite length under a gradient selects a slice, also where the gradient balances at the readout: the
            # walkers stand across the stated voxel, not all in the slice's middle
            h = P["dt_wf"]
            for e in rf:
                if not e.is_hard:
                    a, b = e.window
                    first, last = max(0, int(np.floor(a / h + 1e-9))), min(waveform.echo_idx, int(np.ceil(b / h - 1e-9)))
                    selects = selects or (last > first and bool(np.any(P["G"][:, first:last])))
        if selects and (waveform.prescription is None or waveform.voxel_declared):
            warnings.warn("slice_read_at_its_middle: a pulse of finite length plays under a gradient, and the molecules are not placed in a voxel, so "
                          "every one is read at the slice's middle and the slice comes back whole. State the voxel's size (with_prescription) "
                          "without a declared crusher, or voxel_scale='substrate' where the substrate is all there is.", UserWarning,
                          stacklevel=3)
            selects = False
        if (wound or selects) and not waveform.voxel_declared:
            # dmipy-sim#375: an encoding that leaves a net moment at the readout winds across the VOXEL, and a
            # micron-scale substrate cannot. Each walker is put at its own drawn place in the voxel -- the walk
            # translated by r_v, which adds exactly gamma int G . r_v dt to its phase, per measurement, with the
            # RF applied by the propagator as to every other phase. The scalar routes take the same average
            # analytically (ScannerSequence.voxel_factor); this is it per walker. The voxel is the scanner's, so
            # r_v is drawn in the lab and turned into the stored frame with the gradient.
            L = np.asarray(waveform.prescription.voxel_size_m, np.float64)     # _prepare refused without one
            r_v = (np.random.default_rng(int(crusher_seed) + 1).random((n_w, 3)) - 0.5) * L
            if orientation is not None:
                r_v = r_v @ np.asarray(self.pose_rotation(orientation), np.float64)
        # the windows of the walk in turn (RPK.md 4.3): each propagated from the state the previous one left every
        # walker in, its own positions decoded and its own channels read, the readouts it holds recorded
        M = None; recs = []
        for seg, t0, T_s in P["windows"]:
            k0 = int(round(t0 / dt))
            ends = self._block_ends(T_s)
            n_s = ends.shape[0]
            pos = positions_at(seg.arrays, dict(T=T_s), ends, smoothed=True)
            # each readout at its own instant: the piece it falls in is cut there (not read at the nearest block end)
            tol_e = 1e-9 * dt
            local = [t for t in echoes if (t0 + tol_e < t <= t0 + (n_s - 1) * dt + tol_e) or (t0 == 0.0 and t <= tol_e)]
            kw = dict(weights=P["ew"] / P["norm"], t0=t0, M_init=M, return_state=True,
                      echo_times=(local or None), echo_per_walker=bool(per_walker and local))
            if b1_scale is not None:
                kw["b1_scale"] = b1_scale
            if relax is not None:
                # each piece reads the exact occupancy runs of its own interval (RPK.md 9.5.7), the pieces the
                # propagator will cut: the block grid and every RF instant
                edges = _bloch_timeline(rf, n_s, dt, t0=t0, read_times=local)[0]
                f_comp, f_bound = occupancy_pieces(seg.arrays, col, edges, n_ids, bound_column=bcol,
                                                   event_clock_offset=window_event_t0(seg.meta, t0, T_s) - t0)
                kw.update(comp_traj=f_comp, **relax)
                if bcol is not None:
                    kw.update(bound_frac=f_bound, T2_bound=float(T2_b), T1_bound=float(T1_b),
                              off_resonance_bound=float(delta_omega_b) / (2.0 * np.pi))
            if surface is not None:
                meta = dict(ch["boundary_local_time"], T=T_s)
                if _contact_sum.is_contact_sum(meta):
                    # each entry at its own D: the log-weight itself, so the propagator's rho / D is one
                    B = local_time_at(seg.arrays, meta, ends, rho=surface["rho"])
                    kw.update(dlog_boundary_unit=np.diff(B, axis=1, prepend=B[:, :1]), surface_relaxivity=1.0, D=1.0)
                else:
                    meta.setdefault("K", _cx_bands_K(seg.arrays, meta))
                    B = local_time_at(seg.arrays, meta, ends, smoothed=True)
                    kw.update(dlog_boundary_unit=np.diff(B, axis=1, prepend=B[:, :1]),
                              surface_relaxivity=surface["surface_relaxivity"], D=surface["D"])
            extra = None
            if P["B0"] is not None:
                extra = GAMMA * dt * seg._field_along_walk(P, n_s)
            if off is not None:
                uniform = GAMMA * dt * np.broadcast_to(off[:, None], (n_w, n_s))
                extra = uniform if extra is None else extra + uniform
            if per_block_all is not None:
                crush = u[:, None] * np.broadcast_to(per_block_all[k0:k0 + n_s], (n_w, n_s))
                extra = crush if extra is None else extra + crush
            if extra is not None:
                kw["extra_phase_per_step"] = extra
            if r_v is not None:
                pos = pos + r_v[:, None, :]
            M, out = _rb(pos, dt, P["G"], P["dt_wf"], rf, **kw)
            if local:
                recs.append(np.asarray(out))
        E = np.concatenate(recs, axis=1)                                          # (n_meas, n_echo[, n_w])
        if per_walker:
            E = E[:, 0, :].T                                                     # (n_w, n_meas)
            return E if complex_signal else np.abs(E)
        S = E[:, 0] if single else E
        return S if complex_signal else np.abs(S)

    def walker_primitives(self, acquisition, *, tol=None, K=None, modes=None, _band_checked=False):
        """What ``acquisition`` (a :class:`~dmipy_replay.replay.study.Acquisition`, or a sequence) leaves of every
        walker before any tissue or scanner is applied -- the bands and the path channel contracted once, the
        exposures and the contact read once: a :class:`~dmipy_replay.replay.study.Primitives`, whose ``signals(tissue,
        scanner)`` is :meth:`walker_signals` for every pair without touching the bands again (dmipy-sim#297). The bands and
        modes read are the plan's (``tol=``, ``K=``, ``modes=`` as in :meth:`replay`), recorded as ``Primitives.plan``. The
        plan weighs the acquisition's gradient and gate; the tissue and the scanner are not yet known, so a field is
        planned at the pack's certified envelope (its largest ``B0`` and ``chi``). :meth:`replay` uses that mode count too."""
        from .study import walker_primitives
        return walker_primitives(self, acquisition, tol=tol, K=K, modes=modes, _band_checked=_band_checked)

    def study(self, study, *, estimator="auto"):
        """The signal for every pair of a :class:`~dmipy_replay.replay.study.Study`, ``(pairs, n_meas)``: the
        acquisitions read with the pair's tissue and scanner. ``estimator`` has the same meaning as in :meth:`replay`.
        The result carries ``.se``, ``.cutoff_error`` and ``.unstored_phase_error`` in the same shape as the signal, and ``.plan`` and
        ``.estimator`` have one entry per acquisition within each pair."""
        from .study import study_signals
        return study_signals(self, study, estimator=estimator)

    def pose_response(self, waveform, *, tissue=None, scanner=None, pose=None, compartment=None,
                      method="auto", keep=None, cache=None, backend="numpy", device=None):
        """The pack's response over every pose of its substrate, for one acquisition: a :class:`~dmipy_replay.replay.pose.PoseResponse` whose
        coefficients a voxel's orientation distribution contracts against (RPH.md 6).

        **Closed form, by default (#197).** For a single-direction encoding the response is a sum of plane waves in
        each walker's rotated vector, and its harmonics are the Rayleigh expansion, computed per walker with no
        rotation ever evaluated; with a field the response is that expansion times the field factor's, coupled
        with the real Clebsch-Gordan tables. The band follows the walkers' phase amplitudes by construction and
        nothing is chosen. ``keep = (lmax, nmax)`` restricts what is computed to what the composition retains: an
        ODF or peaks composition keeps ``n = 0``, a frame keeps everything; ``None`` in either slot means the
        response's own band.

        **A magnet's own gradient** (``ScannerSequence.with_background_gradient``) is a second plane wave in each
        walker's background vector, coupled to the first as the field factor is; the encoding beside it is what
        must be one direction (dmrai-lab/dmipy-sim#565).

        **The quadrature, by name.** An encoding whose moment matrix is not rank one -- a b-tensor or multi-axis
        waveform -- has no plane-wave expansion, and takes the sampled route: the response evaluated on an SO(3)
        quadrature sized to its phase amplitude, projected, and certified off the grid (``misfit``, a worst case).
        ``method="quadrature"`` asks for it explicitly; ``method="closed"`` refuses what the closed form cannot
        take rather than falling back. :attr:`PoseResponse.route` says which was used.

        ``tissue`` and ``scanner`` are :meth:`replay`'s. The substrate's pose is not a knob here, since every pose
        of it is what is being expanded; ``pose`` is the SPECIMEN's rigid rotation in the bore (a
        :class:`~dmipy_replay.phantom.partition.Pose`; a bare matrix is ``Pose(R)``): the acquisition and the field turn into that
        frame and the expansion runs there.

        ``cache`` -- a directory (or ``True`` for ``$DMIPY_REPLAY_CACHE``, else ``~/.cache/dmipy-replay/pose``): the
        expansion is written there under a key of the pack's digest, the acquisition on the pack's grid, the
        resolved knobs, the frame, the method and the band, and read back instead of recomputed the next time
        the same pack meets the same acquisition. Off unless asked for.

        ``backend`` -- where the closed form's walker work runs: ``"numpy"`` on the host, ``"jax"`` on JAX's default
        device, or ``"torch"`` on ``device`` (a torch device; CUDA when torch sees one, else its CPU), for a host that
        has PyTorch and no JAX device (dmrai-lab/dmipy-sim#603). All compute the same expansion, its band and its
        misfit, to float32 rounding; the quadrature route is the same on each. JAX and torch run only where they are
        stated (the ``jax`` and ``torch`` extras); the expansion needs the ``pose`` extra (scipy).
        """
        return self.pose_responses([waveform], tissue=tissue, scanner=scanner, pose=pose, compartment=compartment,
                                   method=method, keep=keep, cache=cache, backend=backend, device=device)[0]

    def pose_responses(self, waveforms, *, tissue=None, scanner=None, pose=None, compartment=None,
                       method="auto", keep=None, cache=None, backend="numpy", device=None):
        """:meth:`pose_response` for a batch of acquisitions on this pack -- the encoding classes of a machine pass,
        or one per voxel -- as one pass over the walkers per field factor: the closed form takes the single-direction
        acquisitions of the batch that share a gate together (:func:`~dmipy_replay.replay.pose._pose_coeffs_closed_many`), the others take the
        quadrature one by one. The knobs, the pose, the cache and the backend are as for :meth:`pose_response`;
        returns one :class:`PoseResponse` per acquisition, in order (dmrai-lab/dmipy-sim#449)."""
        from .pose import pose_responses
        return pose_responses(self, waveforms, tissue=tissue, scanner=scanner, pose=pose, compartment=compartment,
                              method=method, keep=keep, cache=cache, backend=backend, device=device)

    def pose_series(self, waveforms, *, tissue=None, scanner=None, pose=None, compartment=None, keep=None, tol=1e-8,
                    direction_tol=None, backend="numpy", device=None):
        """The pose responses of a machine's encoding classes as one series (dmrai-lab/dmipy-sim#610): ONE pass over the
        walkers for the whole set, then every class an evaluation. Returns a :class:`~dmipy_replay.replay.pose_series.PoseSeries`
        whose :meth:`~dmipy_replay.replay.pose_series.PoseSeries.responses` are each class's :class:`PoseResponse`.

        The classes of one timing class differ only in each row's amplitude and direction, the magnet's own gradient's
        magnitude and direction, and each row's small departure from its commanded shape; the bodies of the closed form
        depend on the amplitude and ``|g0|`` alone, so they are a Chebyshev series in both whose coefficients come from
        the bodies at the series' nodes, and a class is that series at its own ``(amplitude, |g0|)`` with its exact lab
        side. Every truncation and each row's departure is bounded and added to its misfit
        (:mod:`~dmipy_replay.replay.pose_series` derives each bound).

        ``waveforms`` -- the classes, an iterable read once (a generator keeps one composed class in memory at a time):
        one timing class, refused by name otherwise. ``tissue``, ``scanner``, ``pose``, ``compartment``, ``keep``,
        ``backend`` and ``device`` are :meth:`pose_responses`'; ``tol`` is each series' and band's truncation target,
        ``direction_tol`` the largest departure a row may have from its shape (a tenth of the floor by default)."""
        from .pose_series import pose_series
        return pose_series(self, waveforms, tissue=tissue, scanner=scanner, pose=pose, compartment=compartment, keep=keep,
                           tol=tol, direction_tol=direction_tol, backend=backend, device=device)

    def _field_along_walk(self, P, n_s):
        """The susceptibility off-resonance each walker sees on this window's ``n_s`` block ends, the field's stored
        modes read there (sample 0 the field at the window's start, sample ``j`` its mean over block ``j``)."""
        from .field import _susc_path_expanded_names, susc_path_decode, susc_path_field
        if P["B0"] is None:
            return np.zeros((P["n_w"], int(n_s)))                                     # a field term of zero (field_term)
        gm = P["ch"].get("susceptibility_grid")
        pm = _stored_channel(P["ch"], "susc_field_basis")
        if pm is None:
            raise ValueError("this replay has a field term and the pack carries no field channel (C3)")
        b, _ = susc_path_decode(self.arrays, pm, n_t=int(n_s), n_w=P["n_w"])
        return susc_path_field(b, P["b0_dir"], B0=float(P["B0"]), chi_iso=float(P["chi_iso"]),
                               chi_aniso=P["chi_aniso"], has_aniso=_has_aniso(gm, _susc_path_expanded_names(pm)))

    def _prepare(self, waveform, *, tissue, scanner, orientation, compartment, relaxation=True, surface=True,
                 pathway=True, read=None, any_field=False, T2_b=None, T1_b=None, delta_omega_b=None,
                 bound_route=None, axial_diffusion=False, _band_checked=False, echoes="one", _echo_guard=True):
        """Everything a replay resolves before it reads the bands: the waveform (its physical and its effective gradient,
        rotated into the substrate frame when a pose is given), the tissue's values (none for ``None``), the susceptibility
        term :func:`field_term` resolves from the pack's declared field, the tissue's chi and the scanner's B0 (``B0``
        None when that term is zero; its direction the machine's B0 axis turned by the pose), the per-walker weights
        with the relaxation and surface terms applied, and the compartment selection.

``read`` (``dict(tol=, K=, modes=)``, as :meth:`replay` takes them) plans the read (:meth:`plan`): ``plan``
        is then the :class:`~dmipy_replay.replay.planning.ReadPlan` and ``K_use`` / ``M_use`` the bands and modes the
        contraction decodes; without it ``plan`` is ``None`` and the contraction reads every stored band and mode.
        ``any_field`` plans the modes for a field term to come (the primitives of an acquisition, whose tissue and
        scanner are applied later).

        ``pathway`` asks for the amplitude of the coherence pathway the sequence's readout IS
        (:func:`~dmipy_replay.acquisition.epg.pathway_weight`): 1 for a refocused echo, and a stimulated echo's
        ``0.5 sin a1 sin a2 sin a3`` for a store-and-recall schedule. It is returned BESIDE the weights and
        not folded into them, because ``ew`` means the relaxation and surface terms and a codec oracle checks
        it means only that; each route that forms a signal applies it once. The vector-Bloch route does not:
        it propagates the magnetisation through the actual pulses, so that amplitude is already in its
        answer, and it passes ``pathway=False``. That is not only to avoid applying the factor twice: a
        readout no SINGLE amplitude describes -- a train at any flip but 180 -- is refused by
        :func:`~dmipy_replay.acquisition.epg.pathway_weight`, and the vector route is precisely the one that
        does not need one, since it carries every pathway itself.

        ``echoes`` says how the route reads a multi-echo acquisition: ``"one"`` (the default) refuses it by
        name (``multi_echo_read``) -- the route forms ONE value per measurement, and which of the echoes that
        value would be is not the caller's to guess; ``"each"`` serves it, for a route that reads every echo
        at its own time (the vector-Bloch route, the g-menu read). Either way the acquisition ENDS at its
        last readout for relaxation, surface contact, gradient and field phase. A prepared acquisition
        also requires the walk to cover its full grid.

        ``_echo_guard`` (private) skips the user-facing echo check for a route that reads a similarity view on
        the view's own clock (the reuse read's ladder rungs): a rung can be walked shorter, in that clock, than
        the acquisition's echo, and the route serves the walk's prefix. Every other check -- the view's own
        envelope and band, the multi-echo refusal, the truncation at the echo -- still applies.
        """
        if compartment is not None:
            from .columnar import refuse_per_pool_read
            refuse_per_pool_read(self.meta)
        from .compression import require_position_method, CumulativeGate
        require_position_method(self.method)
        # two gradients: the PHYSICAL one (``G``, for the vector-Bloch route, which applies the pulses itself)
        # and the EFFECTIVE one (``G_eff``, for the scalar routes, the pulses folded in)
        waveform = waveform.waveform if hasattr(waveform, "waveform") else waveform
        if not isinstance(waveform, ScannerSequence):
            raise TypeError(f"a replay takes a ScannerSequence (a bare gradient array says nothing about its pulses); "
                            f"got {type(waveform).__name__}")
        if _echo_guard:
            self._assert_echo_within_walk(waveform)
        if echoes != "each":
            _assert_single_readout(waveform)
        echo = int(waveform.echo_idx)
        R = self.pose_rotation(orientation) if orientation is not None else None
        if bound_route == "pose_series":
            refuse_class_route(self.meta, bound_route)
        certified_class = check_class(self.meta, waveform, rotation=R, every_pose=bound_route == "pose_responses")
        if not certified_class and not _band_checked:
            self._check_band(waveform, _echo_guard=_echo_guard)
        G = np.asarray(waveform.G, np.float64)
        G_eff = np.asarray(waveform.G_eff, np.float64)
        dt_wf = float(waveform.dt)
        n_wf = G.shape[1]
        if echo < n_wf - 1:
            # Nothing after the readout counts: the acquisition ends at its echo, so no gradient phase
            # accrues over a tail the grid plays past it (a sequence that ends at its echo is untouched).
            G_eff = G_eff.copy()
            G_eff[:, echo:, :] = 0.0
        dt = self.dt
        ch = (self.meta.get("compression", {}).get("channels", {}) or {})
        n_w = self.n_walkers
        w = np.asarray(self.spin_weights, np.float64)
        from ..spec.tissue import Tissue
        if tissue is not None and not isinstance(tissue, Tissue):
            raise TypeError(f"tissue is a Tissue (pack.nominal, Tissue(...)) or None for the bare diffusion signal; "
                            f"got {type(tissue).__name__}")
        t = tissue if tissue is not None else Tissue()
        if t.kappa_target is not None:
            raise ValueError("a tissue's kappa_target is read from the replay pack's weight column by replay_weighted(); a "
                             "plain replay has no weights to read it with and would silently return the reference's signal")
        T2, T1, rho2, rho1, D = t.T2, t.T1, t.rho2, t.rho1, t.D
        field = field_term(self.susceptibility_field, tissue, scanner, self.field_envelope)   # the one rule of tissue chi x pack field x B0
        if not certified_class:
            self._check_envelope(waveform, field)
        if field.active and not self.has_field:
            raise ValueError(f"pack {self.meta.get('id')!r} declares its susceptibility field present and this replay "
                             "has a field term, but the pack holds no field channel (C3) here: read it with its field "
                             "modes (ColumnarPack.view(modes=...)) or replay the pack whole")
        B0, b0_dir = field.B0, field.axis                            # the MACHINE's field; the pose turns it
        chi_iso, chi_aniso = field.chi_iso, field.chi_aniso
        if R is not None:
            G, G_eff = G @ R, G_eff @ R                                   # R^T g per sample: stored coordinates
            b0_dir = tuple(np.asarray(R, float).T @ np.asarray(b0_dir, float))
        # the windows of the walk (RPK.md 4.3): every tier is a sum over them, each window reading the acquisition
        # from where it sits on the walk's clock; a single window is the walk itself
        # only the windows the acquisition reaches are read: a window that opens at or beyond the readout
        # contributes nothing, and is not touched -- a short acquisition on a long pack reads its first windows alone
        T_acq = _duration(waveform)
        self._assert_windows_reach(T_acq)
        windows = self._windows()[:self._span(T_acq)[1]]
        # the gate on the occupancy / contact channels, on the waveform's own grid: the sequence's coherence gate, or 1
        # over the sequence -- and 0 after its echo, so a short acquisition relaxes to ITS echo, never to the end of a
        # longer walk (the TE-prefix property, #199)
        chi_wf = np.asarray(waveform.chi_perp if waveform.chi_perp is not None else np.ones(G.shape[1]), np.float64).reshape(-1)
        if chi_wf.shape[0] != G.shape[1]:
            raise ValueError(f"the sequence's coherence gate has {chi_wf.shape[0]} samples and its gradient {G.shape[1]}: "
                             "a gate is read on the waveform's own grid")
        active_wf = np.ones(chi_wf.shape[0], np.float64)
        if (waveform.timing is not None and waveform.timing.t_prep > 0.0
                and (waveform.rf or waveform.gate is not None)):
            # There is no stored coherence before excitation. A hard pulse uses the
            # same sample as its transverse gate; a finite pulse starts at its leading edge.
            start = waveform.timing.sequence_time(0.0)
            if waveform.rf:
                excite = waveform.rf[0]
                start = round(excite.t_s / dt_wf) * dt_wf if excite.is_hard else excite.window[0]
            ends = np.arange(1, n_wf + 1) * dt_wf
            active_wf = np.clip((ends - start) / dt_wf, 0.0, 1.0)
        read_gate = np.asarray(waveform.effective_gate if waveform.gate is None else waveform.gate, np.float64).reshape(-1)
        if echo < n_wf - 1:
            # the same truncation on the gates: no T1/T2, no surface contact and no field phase past the echo
            chi_wf = chi_wf.copy()
            chi_wf[echo:] = 0.0
            active_wf[echo:] = 0.0
            read_gate = read_gate.copy()
            read_gate[echo:] = 0.0
        gate_wf = (chi_wf, active_wf, dt_wf)                  # the gates on their own grid, which every tier reads
        # the gates' running integrals, what the occupancy's runs between events are weighed by (no grid, RPK.md 9.5.7)
        gate_cum = (CumulativeGate(chi_wf, dt_wf), CumulativeGate(active_wf, dt_wf))
        logw = np.zeros(n_w)
        if relaxation:
            bcol = self._bound_pool(ch, T2_b, T1_b, delta_omega_b, bloch=False,
                                    reads_relaxation=T2 is not None or T1 is not None, route=bound_route)
        if (T2 is not None or T1 is not None) and relaxation:
            if not self.has_relaxation:
                raise ValueError("T2 / T1 were given but the pack carries no compartment channel (C1); build it "
                                 "from a walk with tiers='all'")
            from .compression import relaxation_logweight_runs, is_current_c1, decode_occupancy, window_event_t0
            if not is_current_c1(ch["compartment"]):
                decode_occupancy(self.arrays, ch["compartment"])              # raises with the re-encode message
            col = next(d for d in ch["compartment"]["columns"] if d["name"] == "comp")
            n_ids = self._n_pool_ids(col)
            T2v = self._by_pool(T2, "T2"); T1v = self._by_pool(T1, "T1")
            if T2v is None:
                T2v = [np.inf] * n_ids                                # no T2 decay, T1 only
            if T1v is None:
                T1v = [np.inf] * n_ids                                # no T1 term
            if len(T2v) < n_ids or len(T1v) < n_ids:
                raise ValueError(f"the compartment channel addresses pool id {n_ids - 1} and the embedded spec "
                                 f"declares {min(len(T2v), len(T1v))} pools: the pack is inconsistent")
            for seg, t0, T_s in windows:                                   # on the runs between events, never a track
                logw = logw + relaxation_logweight_runs(seg.arrays, col, T2v, T1v, gate_cum[0], gate_cum[1],
                                                        t0=t0, t1=t0 + T_s, bound_column=bcol, T2_b=T2_b, T1_b=T1_b,
                                                        event_clock_offset=window_event_t0(seg.meta, t0, T_s) - t0)
        reads_rho2 = surface and rho2 is not None and float(rho2) != 0.0
        reads_rho1 = surface and rho1 is not None and float(rho1) != 0.0
        if (reads_rho2 or reads_rho1) and any(not seg.has_surface for seg, _, _ in windows):
            from .features import refuse_unkept_contact
            refuse_unkept_contact(self.meta)                              # the file's own sentence, where it has one
            raise ValueError("surface relaxivity was requested but this pack carries no C2 channel")
        summed = _contact_sum.is_contact_sum(ch.get("boundary_local_time"))
        if surface and rho2 is not None and float(rho2) != 0.0:
            D_walk = self.diffusivity if D is None else D
            if D_walk is None and not summed:                   # a running sum states each entry's own D
                raise ValueError("rho2 needs the walk's diffusivity: the pack did not record it, pass D=")
            if D_walk is not None:
                self._check_rho2(float(rho2) / float(D_walk))
            for j in range(len(windows)):
                logw = logw + _gated_contact(windows, gate_wf, j, None if D_walk is None else float(rho2) / float(D_walk),
                                             ch.get("boundary_local_time"), rho=float(rho2))
        if surface and rho1 is not None and float(rho1) != 0.0:
            # the SAME bridge contraction (surface_logweight), gated by the complement chi_parallel = active - chi:
            # the contact channel is one series, and the C2 gate rho2 * chi + rho1 * chi_parallel is linear in it, so
            # the longitudinal term is a second call summed in rather than a second channel (dmipy-sim#574).
            D_walk = self.diffusivity if D is None else D
            if D_walk is None and not summed:
                raise ValueError("rho1 needs the walk's diffusivity: the pack did not record it, pass D=")
            if D_walk is not None:
                self._check_rho2(float(rho1) / float(D_walk))
            for j in range(len(windows)):
                logw = logw + _gated_contact(windows, gate_wf, j, None if D_walk is None else float(rho1) / float(D_walk),
                                             ch.get("boundary_local_time"), parallel=True, rho=float(rho1))
        contact_error = None
        if reads_rho2 or reads_rho1:
            from . import contact_rounding
            D_walk = self.diffusivity if D is None else D
            stored = contact_rounding.of_acquisition(windows, ch.get("boundary_local_time"), gate_wf, n_w, D_walk, self.meta["walk_params"])
            if stored is not None:
                rate2, rate1 = (0.0 if rho is None else float(rho) / stored.D for rho in (rho2, rho1))
                contact_error = stored.read(rate2, rate1, self._select(compartment, w, w.sum(), w, ch, n_w)[0], logw)
                logw = logw - contact_error.exponent
        ew = w * np.exp(logw)
        norm = w.sum()
        ew, norm = self._select(compartment, ew, norm, w, ch, n_w)
        G_eff_full = position_axes = None
        if axial_diffusion:
            G_eff_full = G_eff
            G_eff = G_eff.copy()
            G_eff[..., 2] = 0.0
            position_axes = (0, 1)
        plan = K_use = M_use = None
        if read is not None:
            gate = read_gate
            # the band count follows the waveform's whole gradient (the plan the ordinary read of the same
            # waveform makes); the stated error and the bytes cover the transverse axes this route decodes
            plan = self._read_plan(G_eff, dt_wf, gate, windows, field, any_field=any_field, position_axes=position_axes,
                                   select_G=G_eff_full, **read)
            if contact_error is not None:
                plan = _replace_dataclass(plan, contact_taken_out=contact_error.taken_out, contact_error=contact_error.error, contact_step=stored.step_note)
            K_use, M_use = plan.K, plan.modes
        from ..acquisition.epg import pathway_weight
        # the voxel's factor for an unbalanced encoding (dmipy-sim#375), or the refusal without a voxel size;
        # read on the LAB waveform, since the voxel is the scanner's and the dot product k . r_v is the same in
        # every frame. The vector-Bloch route does not apply this scale: it places each walker in the voxel.
        voxel = np.asarray(waveform.voxel_factor(), np.float64)
        return dict(G=G, dt=dt, dt_wf=dt_wf, ch=ch, n_w=n_w, w=w, ew=ew, norm=norm, B0=B0,
                    pathway=(pathway_weight(waveform) if pathway else 1.0), voxel=voxel,
                    b0_dir=b0_dir, chi_iso=chi_iso, chi_aniso=chi_aniso, T2=T2, T1=T1, rho2=rho2, rho1=rho1, D=D,
                    G_eff_wf=G_eff, windows=windows, gate_wf=gate_wf, gate_cum=gate_cum, read_gate=read_gate,
                    plan=plan, K_use=K_use, M_use=M_use,
                    G_eff_full=G_eff_full, position_axes=position_axes)

    @staticmethod
    def _bound_pool(ch, T2_b, T1_b, delta_omega_b, *, bloch, reads_relaxation, route=None):
        """The pack's C1 ``bound`` column (``None`` when it carries none), after holding the bound pool's replay knobs
        to what the pack and the route need: ``T2_b`` and ``T1_b`` with any relaxation or Bloch read of a pack that
        carries the column, ``delta_omega_b`` with the Bloch route alone, and none of the three without the column
        (RPK.md 5.3, 6.5, 8.8)."""
        cols = (ch.get("compartment") or {}).get("columns") or []
        col = next((d for d in cols if d["name"] == "bound"), None)
        if col is None:
            if T2_b is not None or T1_b is not None or delta_omega_b is not None:
                raise ValueError("this pack carries no bound column: T2_b, T1_b and delta_omega_b are not read")
            return None
        if route is not None and reads_relaxation:
            raise ValueError(f"{route} does not read the bound pool of a pack that carries the bound column (RPK.md 5.3, 8.8): "
                             "replay, walker_signals, walker_phases and replay_bloch do")
        if delta_omega_b is not None and not bloch:
            raise ValueError("delta_omega_b is read by replay_bloch only")
        if not bloch and not reads_relaxation and (T2_b is not None or T1_b is not None):
            raise ValueError("T2_b and T1_b are read with a tissue that declares a T2 or T1, and this read has none")
        if bloch and delta_omega_b is None:
            raise ValueError("a pack carrying the bound column needs delta_omega_b for replay_bloch (RPK.md 6.5)")
        if (bloch or reads_relaxation) and (T2_b is None or T1_b is None):
            raise ValueError("a pack carrying the bound column needs T2_b and T1_b for a relaxation read (RPK.md 5.3, 8.8)")
        return col if (bloch or reads_relaxation) else None

    def _n_pool_ids(self, col):
        """How many pool ids the ``comp`` column addresses, read over every window."""
        key = "comp_static" if col["kind"] == "static" else "comp_events_label"
        return int(max(int(np.max(w.arrays[key])) for w, _, _ in self._windows())) + 1

    @takes_tissue_dictionary
    def plan(self, waveform, *, tissue=None, scanner=None, orientation=None, tol=None, K=None, modes=None):
        """What a replay of ``waveform`` reads of this pack, before it reads: a :class:`~dmipy_replay.replay.planning.ReadPlan`
        with the position bands ``K`` and field modes ``modes`` the acquisition needs, their estimated truncation errors and
        the source of the variances it was weighed with.

        With the default, ``tol=None``, the plan is the full read: every stored band and mode, an error of zero against
        the stored pack. A stated ``tol=`` (:data:`~dmipy_replay.replay.planning.PLAN_TOL`, 0.25, is the usual one) plans
        the fewest bands, and the fewest modes, whose estimated error is at most ``tol`` times the pack's
        Monte-Carlo floor (``fidelity.floor_max``): the rule of the columnar layout's planner
        (:meth:`~dmipy_replay.replay.columnar.ColumnarPack.plan`), in :mod:`~dmipy_replay.replay.planning`. The band variances are
        the header's measured record where it holds one, else the free bridge's at the pack's diffusivity -- no band is
        decoded to plan; the mode variances are the header's record, else measured on a pilot of the pack's walkers and
        held in the pack's decoded cache. The modes are weighed at the pack's certified field scale (``field_envelope``: the largest
        ``B0`` and ``chi``) when it states one, else at the term's own, so the replay, its per-walker depth and the primitives
        read the same modes. A pack with neither is refused by name. The bands are planned for the
        acquisition as the pose turns it (``orientation=``, one pose); a field is planned only when ``tissue`` and
        ``scanner`` resolve to a field term. ``K=`` / ``modes=`` state the counts instead (the plan then carries their
        estimate); ``tol=None`` (the default) without explicit counts reads every stored band and mode.
        A replay called with the same arguments reads exactly this plan."""
        return self._plan_for_read(waveform, tissue=tissue, scanner=scanner, orientation=orientation,
                                   tol=tol, K=K, modes=modes)

    def _plan_for_read(self, waveform, *, tissue=None, scanner=None, orientation=None, tol=None, K=None, modes=None):
        waveform = waveform.waveform if hasattr(waveform, "waveform") else waveform
        self._assert_echo_within_walk(waveform)
        _assert_single_readout(waveform)
        view = self._at_tissue(tissue)
        if view is not self:
            return view._plan_for_read(waveform, tissue=tissue, scanner=scanner, orientation=orientation, tol=tol, K=K, modes=modes)
        field = field_term(self.susceptibility_field, tissue, scanner, self.field_envelope)
        if self._as_distribution(orientation) is not None:
            if not check_class(self.meta, waveform, every_pose=True):
                self._check_envelope(waveform, field)
            return self._full_plan("a pose distribution is the pose expansion's, which reads every band and mode")
        G_eff = np.asarray(waveform.G_eff, np.float64)
        R = self.pose_rotation(orientation) if orientation is not None else None
        if R is not None:
            G_eff = G_eff @ R
        echo = int(waveform.echo_idx)
        if echo < G_eff.shape[1] - 1:                 # the plan weighs what the read reads: nothing past the echo
            G_eff = G_eff.copy()
            G_eff[:, echo:, :] = 0.0
        T_acq = _duration(waveform)
        self._assert_windows_reach(T_acq)
        windows = self._windows()[:self._span(T_acq)[1]]
        if not check_class(self.meta, waveform, rotation=R):
            self._check_envelope(waveform, field)
        gate = np.asarray(waveform.effective_gate if waveform.gate is None else waveform.gate, np.float64).reshape(-1)
        if echo < gate.shape[0] - 1:
            gate = gate.copy()
            gate[echo:] = 0.0
        with _host_dither.serving("ReplayPack.plan"):                 # a pilot's mode variance: a decode, no signal
            return self._read_plan(G_eff, float(waveform.dt), gate, windows, field, tol=tol, K=K, modes=modes)

    def _full_plan(self, why):
        """The plan of a read of every stored band and mode, an error of zero against the stored pack; ``why`` is its source."""
        K_st = self.K
        pm = _stored_channel((self.meta.get("compression") or {}).get("channels") or {}, "susc_field_basis")
        M_st = self._mode_count(pm) if pm is not None else 0
        return self._make_plan(self._windows(), K_st, 0.0, why, "full", M_st, M_st, 0.0, why if M_st else "no field channel", "full",
                               PLAN_TOL, float("nan"))

    def _mode_count(self, pm):
        from .field import path_mode_count
        return path_mode_count(self.arrays if self.n_windows == 1 else self._windows()[0][0].arrays, pm)

    def _make_plan(self, windows, K, eK, src_K, how_K, M, M_st, eM, src_M, how_M, tol, floor,
                   floor_source="none: a full read has no truncation to bound", *, position_axes=None, cutoff_error=()):
        from .planning import planned_bytes
        read = stored = 0
        for seg, _, _ in windows:
            table = {k: (((v.stored_nbytes,), 1) if hasattr(v, "stored_nbytes") else (np.shape(v), np.dtype(v.dtype).itemsize))
                     for k, v in seg.arrays.items() if k.startswith(("pos_", "susc_path"))}
            r, st = planned_bytes(table, seg.meta, K, M, position_axes=position_axes)
            read += r; stored += st
        return ReadPlan(K=int(K), K_stored=int(self.K), band_error=float(eK), band_variance=src_K, bands_chosen=how_K,
                        modes=int(M), modes_stored=int(M_st), mode_error=float(eM), mode_variance=src_M, modes_chosen=how_M,
                        tol=float(tol), floor=float(floor), bytes_read=int(read), bytes_stored=int(stored),
                        floor_source=floor_source, uncertified=self.meta.get("uncertified"), cutoff_error=cutoff_error,
                        position_source=("bands" if _integrals.FEATURE in (self.meta.get("requires") or []) else None))

    def _read_plan(self, G_eff, dt_wf, gate, windows, field, *, tol, K, modes, any_field=False, position_axes=None,
                   select_G=None):
        """The :class:`~dmipy_replay.replay.planning.ReadPlan` for the effective gradient ``G_eff`` (in the pack's frame) and
        ``gate`` on their grid ``dt_wf``, over ``windows`` (``[(pack, t0, T), ...]``) and the resolved ``field`` term
        (:meth:`plan`). ``any_field`` plans the modes for a field term that is not resolved yet (the primitives of an
        acquisition, whose tissue and scanner come later).

        The modes are planned at the pack's certified field scale (``field_envelope``: the largest ``B0`` and ``chi``) when it
        states one, so the count depends on the acquisition's gate and the pack alone: a replay, its per-walker depth and the
        primitives read the same modes, and the error estimate uses the envelope's largest field scale. A pack that states
        no envelope is planned at the term's own scale; for primitives, which have none, every mode is read.

        ``position_axes`` restricts the position tensors the read decodes (the axial route reads the transverse axes
        alone, its axial phase coming from the closed-form factor), and the stated band error and the bytes cover
        those axes. ``select_G`` is the gradient the band COUNT is selected on, defaulting to ``G_eff``: the axial
        route passes the waveform's whole effective gradient, so its adaptive read keeps the band count the ordinary
        read of the same waveform plans -- the count the route had before the axial phase left the band contraction --
        while a zero transverse gradient still reads no position band at all."""
        from .planning import band_tail, mode_tail, band_variance, fewest, floor_of
        K_st = self.K
        pm = _stored_channel((self.meta.get("compression") or {}).get("channels") or {}, "susc_field_basis")
        M_st = self._mode_count(pm) if pm is not None else 0
        if tol is None and K is None and modes is None and position_axes is None:
            return self._full_plan("a full read: every stored band and mode (tol=None)")
        floor, floor_source = floor_of(self.meta, self.n_walkers)
        tol_eff = PLAN_TOL if tol is None else float(tol)
        limit = tol_eff * floor
        wins = [(T_s, t0) for _, t0, T_s in windows]
        # ---- the bands
        band_cutoff = np.zeros(G_eff.shape[0])
        if K is not None and not 0 <= int(K) <= K_st:
            raise ValueError(f"K = {K} is outside 0 .. {K_st}, the bands this pack stores")
        if position_axes is not None and not np.any(G_eff):
            position_axes = ()
            Kp, eK, src_K, how_K = 0, 0.0, "no transverse gradient: no position bands are read", "planned"
        elif K is not None and int(K) == K_st or (K is None and tol is None):
            Kp, eK, src_K, how_K = K_st, 0.0, "all stored bands: a full read of them", ("explicit" if K is not None else "full")
        else:
            var, src_K = band_variance(self.meta, K_st, self.T_window, self.diffusivity)
            from .compression import band_phase_variances

            def tails_of(G):
                beyond = 0.0                           # the bands never stored, at the free bridge's variance (closed form)
                for T_w, t0_w in wins:
                    pb, total = band_phase_variances(np.asarray(G, np.float64), float(dt_wf), float(T_w), K_st,
                                                     float(self.diffusivity), t0=t0_w)
                    beyond = beyond + 0.5 * np.clip(total - pb.sum(axis=1), 0.0, None)
                stored = band_tail(G, dt_wf, wins, var)
                total = (stored + np.asarray(beyond).reshape(-1, 1)).max(axis=0)
                return stored, total

            stored_tail, tail = tails_of(G_eff)         # the axes the read decodes
            select = tail if select_G is None else tails_of(select_G)[1]
            if K is None:
                Kp = fewest(select, range(K_st + 1), limit)[0]; how_K = "planned"
                eK = float(tail[Kp])
            else:
                Kp, eK, how_K = int(K), float(tail[int(K)]), "explicit"
            band_cutoff = stored_tail[:, Kp]
        # ---- the modes
        env = self.field_envelope
        if not (field.active or any_field):
            scale = None
        elif env is not None:
            scale = (env["B0_max"], env["chi_max"])
        elif field.active:
            scale = (field.B0, abs(field.chi_iso) + abs(field.chi_aniso))
        else:
            scale = False
        if M_st == 0:
            if field.active:
                raise ValueError(f"pack {self.meta.get('id')!r} declares its susceptibility field present and this replay has a "
                                 "field term, but the pack holds no field channel (C3) here")
            Mp, eM, src_M, how_M = 0, 0.0, "no field channel", "planned"
        elif scale is None:
            Mp, eM, src_M, how_M = 0, 0.0, "no field term: no mode is read", "planned"
        elif scale is False:
            Mp, eM, src_M, how_M = M_st, 0.0, "no certified field scale stated: every stored mode", "full"
        elif (modes is not None and int(modes) == M_st) or (modes is None and tol is None):
            Mp, eM, src_M, how_M = M_st, 0.0, "all stored modes: a full read of them", ("explicit" if modes is not None else "full")
        else:
            if modes is not None and not 0 <= int(modes) <= M_st:
                raise ValueError(f"modes = {modes} is outside 0 .. {M_st}, the field modes this pack stores")
            var, src_M = self._mode_variance(windows[0][0], pm)
            tail = mode_tail(gate, dt_wf, wins, M_st, var, scale[0], scale[1])
            if modes is None:
                Mp, eM = fewest(tail, range(M_st + 1), limit); how_M = "planned"
            else:
                Mp, eM, how_M = int(modes), float(tail[int(modes)]), "explicit"
        return self._make_plan(windows, Kp, eK, src_K, how_K, Mp, M_st, eM, src_M, how_M, tol_eff, floor, floor_source,
                               position_axes=position_axes, cutoff_error=tuple(map(float, band_cutoff + eM)))

    def _mode_variance(self, seg, pm):
        """``((K_f,) variance summed over the channels, source)`` of the field modes a plan weighs: the header's record, else
        measured on a pilot of ``seg``'s walkers (:func:`~dmipy_replay.replay.planning.pilot_size`) and held in the pack's decoded
        cache beside the modes it was measured on. A pack that stores no mode is refused by name."""
        from .planning import stored_mode_variance, pilot_size
        from .compression import walker_rows
        stored = stored_mode_variance(self.meta)
        if stored is not None:
            return stored
        n_p, why = pilot_size(self.meta, self.n_walkers)

        def measure():                                    # the walker rows: a sparse weighted group holds selected rows
            from .weighted_field import ordinary_tensors
            return _measured_mode_variance(walker_rows(ordinary_tensors(seg.arrays), 0, n_p), pm)
        cache = self.arrays.decoded
        tensors = {k: v for k, v in seg.arrays.items() if k.startswith("susc_path")}
        return cache.get("mode_variance", (n_p, json.dumps(pm, sort_keys=True, default=str)), tensors, measure), why

    def _select(self, compartment, ew, norm, w, ch, n_w):
        """Restrict the ensemble mean to ``compartment`` (a pool id or a walker mask)."""
        from .compression import occupancy_events
        if compartment is None:
            return ew, norm
        sel = np.asarray(compartment)
        if sel.dtype != bool:
            if "compartment" not in ch:
                raise ValueError("compartment= by id needs the pack's compartment channel")
            col = next(d for d in ch["compartment"]["columns"] if d["name"] == "comp")
            ids = occupancy_events(self.arrays, col)[0]                   # the pool at the walk's start
            sel = ids.astype(int) == int(sel)
        if sel.shape[0] != n_w:
            raise ValueError(f"compartment mask has {sel.shape[0]} entries for {n_w} walkers")
        if not sel.any():
            raise ValueError("compartment selection matched no walkers")
        return np.where(sel, ew, 0.0), w[sel].sum()

    @property
    def temporal_bandwidth_hz(self):
        """The highest frequency the position bands resolve, ``K / (2 T)`` with ``T`` a window's duration (#199; a
        one-window pack's walk): the pack's temporal band stated as a frequency, which is what a scanner envelope is
        checked against and what a prefix and a rewindowed pack keep."""
        return float(self.K) / (2.0 * float(self.windows["T"]))

    @property
    def truncation_budget(self):
        """What a waveform may cost this pack in band truncation (:func:`truncation_budget`): ``dict(cap, cap_source,
        other_terms, budget)``. The cap is the pack's ``fidelity.target_floor``; a pack that states none is held to its
        Monte-Carlo floor, ``fidelity.floor_max`` or ``1 / sqrt(n_walkers)`` where the certificate states none."""
        fid = self.meta.get("fidelity") or {}
        if fid.get("floor_max"):
            floor, src = float(fid["floor_max"]), "fidelity.floor_max"
        else:
            floor, src = 1.0 / np.sqrt(float(self.n_walkers)), "1/sqrt(n_walkers)"
        return truncation_budget(self.meta, floor=floor, floor_source=src)

    def waveform_band(self, waveform, *, tol=None, _echo_guard=True):
        """The temporal band ``waveform`` needs on this pack, as ``(hz, bands, err)``: the fewest sine bands whose
        estimated error from dropped phase is within ``tol`` on every measurement, stated as the frequency
        ``bands / (2 T)`` beside the pack's :attr:`temporal_bandwidth_hz` (#277).

        The gradient phase of a walker is the waveform's projection on the bridge basis contracted with the
        walker's bands (:func:`~dmipy_replay.replay.compression.band_projection`); the bands beyond the pack's
        ``K`` are unstored. For a symmetric dropped phase independent of the retained phase, the signal change
        is at most half the dropped variance when the retained signal has magnitude at most one. The planner uses
        ``err[j] = max over measurements of gamma^2 sum_{k > j} sum_d W_{m,k,d}^2 var_k / 2`` as its estimate.
        ``var_k`` is the free bridge's band variance at the pack's
        diffusivity, ``2 D T^2 / (pi k)^2`` (:func:`~dmipy_replay.replay.compression.band_variances`), and the sum over
        ``k > j`` is the whole bridge's closed form less the retained bands
        (:func:`~dmipy_replay.replay.compression.band_phase_variances`), so it runs to infinity. Restricted walks
        can correlate the retained and omitted phases, which adds a first-order contribution to the signal change.

        ``tol`` defaults to the pack's truncation budget (:func:`truncation_budget`): its stated numerical cap
        (``fidelity.target_floor``) less its other certified terms, so a waveform within the band costs the pack no more
        than its cap in the planning model. A pack that states no cap uses its Monte-Carlo floor (``fidelity.floor_max``,
        ``1 / sqrt(n_walkers)`` where the certificate states none). The band is judged over the stretch the waveform
        spans (:meth:`_span`): the windows its duration reaches on a pack stored in windows (RPK.md 4.3), the window on
        a one-window pack, so a short acquisition on a long walk costs the projection of its own duration, not the
        walk's. The bands are sought up to :data:`CONTINUOUS_BAND_CAP` times the pack's; a waveform beyond that returns
        ``inf``.
        """
        waveform = waveform.waveform if hasattr(waveform, "waveform") else waveform
        if _echo_guard:
            self._assert_echo_within_walk(waveform)
        D = self.diffusivity
        if D is None:
            raise ValueError("the pack records no diffusivity, so the band a waveform needs cannot be judged")
        if tol is None:
            tol = self.truncation_budget["budget"]
        G, T, stored = self._waveform_band_inputs(waveform)
        bands, error = waveform_band_need(G, float(waveform.dt), T, stored, D, float(tol))
        return bands / (2.0 * T), bands, float(error.max())

    def _waveform_band_inputs(self, waveform):
        T, windows = self._span(_duration(waveform))
        G = np.asarray(waveform.G_eff, np.float64)
        echo = int(waveform.echo_idx)
        if echo < G.shape[1] - 1:                 # nothing past the echo counts
            G = G.copy()
            G[:, echo:, :] = 0.0
        return G, T, self.K * windows

    def _unstored_phase_error(self, waveform):
        """The per-measurement signal error estimate at the stored band count."""
        from .compression import band_phase_variances

        D = self.diffusivity
        if D is None:
            return np.full(waveform.n_meas, np.nan)
        G, T, stored = self._waveform_band_inputs(waveform)
        per_band, total = band_phase_variances(G, float(waveform.dt), T, stored, D)
        return 0.5 * np.maximum(total - per_band.sum(axis=1), 0.0)

    def _span(self, T_acq):
        """``(T, windows)``: the stretch of this walk an acquisition of duration ``T_acq`` (s, from the walk's start)
        spans and the windows it makes -- on a pack stored in windows (RPK.md 4.3) the whole windows that open
        before ``T_acq``, whether loaded or not; on a one-window pack the window, ``(T_window, 1)``. An acquisition
        longer than the walk spans the walk."""
        T_w = self.T_window
        if self.n_windows == 1:
            return T_w, 1
        windows = max(1, sum(1 for i in range(int(self.n_windows)) if i * T_w < float(T_acq) * (1.0 - 1e-12)))   # a read has at least window 0
        return windows * T_w, windows

    def _check_band(self, waveform, _echo_guard=True):
        """Refuse a waveform whose gradient needs more temporal band than this pack's envelope admits over the stretch
        it spans (#277; :meth:`waveform_band`): the fewer of the bands it stores and ``ceil(2 band_hz T)`` of its
        :attr:`envelope`. Return the minimum count per storage window. A pack that records no diffusivity
        (a synthetic master) cannot be judged and returns zero."""
        if self.diffusivity is None:
            return 0
        hz, bands, err = self.waveform_band(waveform, _echo_guard=_echo_guard)
        T, windows = self._span(_duration(waveform))
        env = self.envelope
        stored = self.K * windows
        admitted = min(stored, env.mode_count(T))
        if bands <= admitted:
            return -(-bands // windows)
        b = self.truncation_budget
        if b["budget"] == 0.0:
            raise ValueError(zero_budget_message(b))
        need = (f"more than {CONTINUOUS_BAND_CAP * self.K * windows / (2.0 * T):.4g} Hz over the {T * 1e3:.4g} ms it spans"
                if not np.isfinite(hz) else f"{hz:.4g} Hz ({bands} bands over the {T * 1e3:.4g} ms it spans)")
        if admitted < stored:
            raise ValueError(f"the waveform's gradient reaches beyond the band of the envelope {env.name!r} this pack is "
                             f"certified for: it needs {need} and the envelope admits band_hz = {env.band_hz:.4g} Hz "
                             f"({admitted} bands){_view_of(self.meta)}. Replay a waveform within it")
        views = "".join(f"; {v}" for v in _views(self.meta))
        raise ValueError(f"the waveform's gradient reaches beyond this pack's temporal band: it needs {need} and the "
                         f"pack resolves {self.temporal_bandwidth_hz:.4g} Hz (K = {self.K} bands over {float(self.windows['T']) * 1e3:.4g} ms{views}), "
                         f"with an estimated signal error of {err:.2e} from unstored phase, against the "
                         f"{b['budget']:.2e} it may cost (its cap {b['cap']:.2e} from {b['cap_source']} less {b['other_terms']:.2e} "
                         f"of other certified terms). Walk a pack whose envelope holds this band, or replay a waveform "
                         f"within this one")

    @property
    def envelope(self):
        """The :class:`~dmipy_replay.replay.envelope.Envelope` this pack is certified for
        (:meth:`~dmipy_replay.replay.envelope.Envelope.from_header` of its header): what every replay is held to."""
        from .envelope import Envelope
        return Envelope.from_header(self.meta)

    @property
    def digest(self):
        """A sha256 of the pack's arrays and metadata: its identity for a cache. Computed once per instance."""
        d = getattr(self, "_digest", None)
        if d is None:
            import hashlib, json
            h = hashlib.sha256()
            for k in sorted(self.arrays):
                h.update(k.encode()); h.update(np.ascontiguousarray(self.arrays[k]).tobytes())
            h.update(json.dumps(self.meta, sort_keys=True, default=str).encode())
            d = self._digest = h.hexdigest()
        return d

    @property
    def substrate_frame(self):
        """The substrate's intrinsic frame (RPK.md 4.2): a ``(3, 3)`` right-handed basis in stored coordinates, column
        3 the primary structural axis, ``d_stored = F d_canonical``. From ``walk_params.substrate_frame`` when the
        producer declared it, else from the embedded spec's ``frame`` (axis, optional in-plane), else the identity --
        the pack's positions are then taken to be in the canonical frame already."""
        from .field import frame_from_axis
        wp = self.meta.get("walk_params", {}) or {}
        F = wp.get("substrate_frame")
        if F is None:
            F = self.meta.get("substrate_frame")
        if F is not None:
            F = np.asarray(F, np.float64).reshape(3, 3)
        else:
            spec = self.substrate
            fr = getattr(spec, "frame", None) if spec is not None else None
            if fr is None:
                return np.eye(3)
            F = np.asarray(frame_from_axis(fr.axis, in_plane=getattr(fr, "in_plane", None)), np.float64).reshape(3, 3)
        if not np.allclose(F @ F.T, np.eye(3), atol=1e-6) or np.linalg.det(F) < 0:
            raise ValueError("the pack's substrate_frame is not a proper rotation")
        return F

    @property
    def frame_axis(self):
        """The substrate's own axis in stored coordinates: column 3 of :attr:`substrate_frame`."""
        return self.substrate_frame[:, 2].copy()

    def pose_rotation(self, orientation):
        """The rotation taking STORED coordinates to the lab for one pose: from a 3x3 pose of the canonical
        substrate frame (``R``, so stored -> lab is ``R F^T`` with ``F`` the pack's :attr:`substrate_frame`), or
        from the lab direction the substrate's axis points along (the azimuth left as the frame's). A lab
        waveform reads in stored coordinates as ``G @ pose_rotation(orientation)``: what a consumer compiling
        its own scheme (a fit's compartment model) rotates by."""
        from .so3 import rotation_of
        o = np.asarray(orientation, float)
        if o.shape == (3, 3):
            if not np.allclose(o @ o.T, np.eye(3), atol=1e-6) or np.linalg.det(o) < 0:
                raise ValueError("orientation must be a proper rotation matrix (R R^T = I, det +1)")
            return o @ self.substrate_frame.T
        if o.shape == (3,):
            return rotation_of(o, self.frame_axis)
        raise ValueError("orientation is a (3, 3) rotation, a (3,) axis direction, or a distribution of poses "
                         "(dmipy_replay.replay.so3.Distribution, or an FOD read as an axis density)")

    @cached_property
    def position_coeffs(self):
        """``(n_walkers, K+2, n_axes)``: two exact endpoints, then ``K`` sine bands per axis.

        The leading two entries are NOT bands -- they are ``r(0)`` and ``r(T)-r(0)`` -- so this
        array must never be handed to a band-basis contraction.  Raises on a pre-layout pack
        rather than guessing: see compression.read_position_coeffs.

        Decoded from the per-axis tensors once for the whole pack (a pack's arrays do not change after loading);
        a reader bounded in memory decodes walker ranges instead (:meth:`walkers`). ``K``, ``n_walkers`` and
        ``n_coeffs`` read the stored shapes, not this block.
        """
        from .compression import read_position_coeffs, require_position_method
        require_position_method(self.method)
        return read_position_coeffs(self.arrays, dtype=np.float32, cached=False)

    @property
    def r0(self):
        """``(n_walkers, 3)``: where every walker **started**, in metres, read from the stored coefficients.

        The position codec keeps ``r(0)`` as an exact entry rather than a reconstructed band, so this is the
        stored value to float32 (of order 0.1 nm on a millimetre coordinate), identical at every ``K``, and it
        costs the first column of the endpoint tensors -- no band is decoded. It is what partitions a walk into
        voxels (RPH.md: ``voxel = floor((r0 - origin) / voxel_size)``), which is why it must not depend on the band.
        """
        if _integrals.only(self.meta):
            return _integrals.start_positions(self)
        from .compression import position_starts, require_position_method
        require_position_method(self.method)
        return np.ascontiguousarray(position_starts(self.arrays))

    @property
    def spin_weights(self):
        w = self.arrays.get("spin_weights")
        return np.ones(self.n_walkers) if w is None else w

    @property
    def boundary_local_time(self):
        """The C2 channel's exact cumulative total per walker, or None if the pack has no C2."""
        ch = (self.meta.get("compression") or {}).get("channels") or {}
        if _channel_declared_absent(ch.get("boundary_local_time")):
            return None
        if _contact_sum.is_contact_sum(ch.get("boundary_local_time")):
            # no end value is stored beside the sum: the contact at the end is its last sum (the entries at weight one)
            cm = dict(ch["boundary_local_time"], T=self.T_window)
            return _contact_sum.local_time_at(self.arrays, cm, [self.T_window])[:, 0]
        return self.arrays.get("blt_endpoint")

    def contact(self):
        """The C2 channel read on the walk's block ends, ``(n_walkers, n_t)``: the wall contact (at ``rho2 / D = 1``)
        each block accrued, the first entry 0 (the walk's start ends no block). Each window's cumulative local time is
        its stored function (the exact endpoints and the smoothed interior) evaluated at the window's block ends
        (:func:`~dmipy_replay.replay.compression.local_time_at`), and the windows are joined on their shared instant. Its
        ``cumsum`` along the block ends is the boundary local time ``L(t)`` a surface relaxivity weights, ``S(t) =
        <exp((rho2/D) L(t))>``. ``None`` when the pack carries no C2 channel."""
        from .compression import local_time_at
        if not self.has_surface:
            return None
        cm = dict((self.meta["compression"].get("channels") or {})["boundary_local_time"])
        parts = []
        for j, (w, _, T_w) in enumerate(self._windows()):
            m = dict(cm, T=T_w); m.setdefault("K", _cx_bands_K(w.arrays, m))
            B = local_time_at(w.arrays, m, self._block_ends(T_w), smoothed=True)
            ell = np.diff(B, axis=1, prepend=B[:, :1])
            parts.append(ell if j == 0 else ell[:, 1:])
        return np.concatenate(parts, axis=1).astype(np.float32)

    @property
    def K(self):
        """Retained sine bands -- NOT the stored coefficient count, which is ``K + 2``.

        Reading the width off the array instead would hand ``K + 2`` to compile_scheme, whose
        output would then be the right shape to multiply and the wrong thing to multiply by.
        Declared and stored are cross-checked so they cannot drift apart.
        """
        if _integrals.only(self.meta):
            return 0
        k = int(self.meta.get("compression", {}).get("K", -1))
        stored = self.n_coeffs
        if k < 0:
            raise ValueError("pack declares no compression.K; refusing to infer it from the "
                             "array width, which counts the two endpoints as well")
        if stored != k + 2:
            raise ValueError(f"pack declares K={k} but stores {stored} coefficients per axis; "
                             f"expected {k + 2} (two endpoints + K bands)")
        return k

    @property
    def n_coeffs(self):
        """Stored coefficients per axis, ``K + 2``, from the stored shapes."""
        if _integrals.only(self.meta):
            return 0
        from .compression import position_shape
        return position_shape(self.arrays)[1]

    @property
    def n_walkers(self):
        """The walkers the pack holds, from the stored shapes."""
        if _integrals.FEATURE in self.meta.get("requires", []):
            record = self.meta["walk_params"][_integrals.SOURCE]
            return self.arrays[record["pool_at_start"]].shape[0]
        from .compression import position_shape
        return position_shape(self.arrays)[0]

    def walkers(self, start, stop):
        """Walkers ``start:stop`` as a pack of their own (:func:`~dmipy_replay.replay.compression.walker_rows`): the same
        metadata, ``walk_params.n_walkers`` theirs, every walker-leading tensor a view of this pack's rows and the
        tables whole. A per-walker quantity read from it is that of the same walkers read from the whole pack."""
        from copy import deepcopy

        from .compression import position_shape, walker_rows
        from .weighted_field import CHANNEL, WeightedFieldRefused, descriptor, ordinary_tensors, select_rows

        if _integrals.FEATURE in self.meta.get("requires", []):
            return _integrals.walker_prefix(self, start, stop)
        ordinary = ordinary_tensors(self.arrays)
        n_w = self.n_walkers
        arrays = walker_rows(ordinary, start, stop, n_walkers=n_w)
        count = max(0, min(n_w, int(stop)) - max(0, int(start)))
        wp = dict(self.meta.get("walk_params") or {}, n_walkers=count)
        meta = dict(self.meta, walk_params=wp)
        if ordinary is not self.arrays:
            meta["compression"] = dict(meta["compression"], channels=dict(meta["compression"]["channels"]))
            meta["compression"]["channels"][CHANNEL] = deepcopy(descriptor(meta))
            if "requires" in meta:
                meta["requires"] = list(meta["requires"])

            def read_codes(name, count, rows):
                payload = np.asarray(self.arrays.get(name))
                if payload.ndim == 0 or payload.shape[0] != count:
                    raise WeightedFieldRefused("weighted_field_tensors", f"{name} must hold {count} group rows")
                return payload[rows]

            selected = np.arange(max(0, int(start)), min(self.n_walkers, int(stop)))
            arrays.update(select_rows(self.arrays, meta, selected, self.n_walkers, read_codes))
        out = type(self)(arrays, meta, source=self.source)
        out.certificate_limit = self.certificate_limit
        self._carry_reference(out)
        if self._column_tensors:                                       # a walker prefix carries the column's prefix
            out._column_tensors = self._column_tensors
            out._column_prefix = position_shape(arrays)[0] if int(start) <= 0 else ("rows", int(start))
            if self._column is not None and self._column.encoded.seeded_reference is not None and int(start) <= 0:
                # The verified mixture still describes the full block. Keep it
                # when the paths are cut to a prefix.
                if self._column.walkers_shuffled is True or out._column_prefix == self.n_walkers:
                    out._column = self._column.prefix(out._column_prefix)
        return out

    @property
    def block(self):
        """The walk's block record ``walk_params.block``: ``h`` (s, the block a walk accumulated its bands over), the
        table's order ``m`` and how they were set."""
        return (self.meta.get("walk_params") or {})["block"]

    @property
    def dt(self):
        """The block length ``h`` (s): the grid the occupancy, a gate's per-block reading and a decoded series are on."""
        return float(self.block["h"])

    @property
    def n_t(self):
        """The block ends of the whole walk, ``T_max / h + 1``."""
        return int(round(float(self.meta["walk_params"]["T_max"]) / self.dt)) + 1

    @property
    def T_window(self):
        """One storage window's duration (s), ``walk_params.windows.T``: the interval the bands are on."""
        return float(self.windows["T"])

    @property
    def id(self):
        return self.meta.get("id")

    @property
    def method(self):
        return self.meta.get("compression", {}).get("method")

    @property
    def license(self):
        """The terms the walk may be used under, or that its file does not state them."""
        return _terms.walk_license(self.meta)

    @property
    def source_license(self):
        """The licence of the shape that was walked, or None."""
        return _terms.source_license(self.meta)

    def __repr__(self):
        return _terms.in_words(type(self).__name__, self.meta, self.n_walkers)

    citation = property(lambda self: self.meta.get("citation"))
    fidelity = property(lambda self: self.meta.get("fidelity"))
    replay_envelope = property(lambda self: self.meta.get("replay_envelope"))
    provenance = property(lambda self: self.meta.get("provenance"))


def _measured_mode_variance(arrays, pm):
    """``(K_f,)``: the mean square of each field mode over the walkers of ``arrays`` (a pack's tensors, or a pilot's rows of
    them), summed over the channels -- the variance a plan weighs the modes with when the header states none."""
    from .field import susc_path_coeffs
    C = np.asarray(susc_path_coeffs(arrays, pm)[0], np.float64)                                   # (n, n_ch, K_f)
    return (C ** 2).mean(axis=0).sum(axis=0)


def _as_distribution(orientation):
    """``orientation=`` as a distribution of poses, or None when it names a single pose.

    An :class:`~dmipy_replay.replay.fod.FOD` is read as an axis density with no statement about the substrate's own
    azimuth, which is what an ODF says.
    """
    from .fod import FOD
    from .so3 import Distribution
    if isinstance(orientation, Distribution):
        return orientation
    if isinstance(orientation, FOD):
        return Distribution.axis_density(orientation)
    return None


def _duration(waveform):
    """An acquisition's duration in seconds from the walk's start: its readout's time.

    The acquisition ends at its readout -- nothing after the echo counts -- so the duration is the last
    readout sample's time, not the grid's last sample: a tail played past the echo neither extends the
    acquisition nor demands a window of the walk it does not reach.
    """
    waveform = waveform.waveform if hasattr(waveform, "waveform") else waveform
    return int(waveform.echo_idx) * float(waveform.dt)


def _readout_times(waveform):
    """The stated readouts as instants (s) on the walk's clock: sample ``i`` of the waveform's grid is at ``i dt``,
    wherever that falls against the pack's blocks."""
    return [int(i) * float(waveform.dt) for i in waveform.readout]


def _refocusing_to_readout(waveform):
    """Refocusing instants whose phase can contribute at or before the last readout."""
    t = waveform.rf.refocusing_times
    end = _duration(waveform)
    tol = min(1e-12, 1e-6 * float(waveform.dt))
    return t[t <= end + tol]


def _assert_single_readout(waveform):
    readout = getattr(waveform, "readout", ())
    if len(readout) > 1:
        raise ValueError(f"multi_echo_read: this route reads one value per measurement, and the acquisition states "
                         f"{len(readout)} readouts at samples {list(readout)}; read one sequence per echo "
                         "or use replay_bloch to read all stated echoes.")


def compile_scheme(G, dt, K, gyromagnetic_ratio=GAMMA, *, T=None, method=None):
    """Compile an acquisition into its temporal-basis projection ``W``: the exact integral of the waveform
    against the stored path, in mode space.

    ``G`` is the gradient waveform ``(n_meas, n_wf, 3)`` [T/m] on ITS OWN grid ``dt`` [s]; ``T`` the pack's window
    (``pack.T_window``; default the waveform's own extent, ``(G.shape[1] - 1) dt``); ``K`` the pack's retained-mode count; ``method`` the pack's
    position codec, accepted only to let a caller assert it. Shape is ``(n_c (K+2), n_meas)`` for a waveform of
    ``n_c`` components (three for a pack's positions; fewer when a consumer reads only some stored axes and
    supplies the waveform's matching components, in the same order): per component the two gradient moments
    ``M0`` and ``M1``, which a motion-compensated waveform makes vanish, then the sine bands.
    Nothing is resampled: the waveform enters through :func:`~dmipy_replay.replay.compression.band_projection`, exact
    for the stored bands, so an edge anywhere carries exactly its b. Reusable across every pack on one grid (fitting) and every fit
    iteration; in design it is recomputed per candidate."""
    from .compression import require_position_method, band_projection
    require_position_method(method or "bridge_dst")
    G = np.asarray(G, np.float64)
    T = (G.shape[1] - 1) * float(dt) if T is None else float(T)
    W = band_projection(G, dt, T, int(K))
    return (gyromagnetic_ratio * W).reshape(W.shape[0], (int(K) + 2) * W.shape[2]).T



NUMERICAL_TERMS = ("err_quadrature", "err_quantisation", "err_quadrature_surface", "err_rounding", "err_quadrature_field",
                   "err_field_read", "err_quantisation_field", "err_surface", "err_reprojection")


def truncation_budget(meta, *, floor, floor_source):
    """The truncation error a waveform may cost this pack, as ``dict(cap, cap_source, other_terms, budget)``.

    A pack that states its numerical cap (``fidelity.target_floor``, the error budget it was built to) is held to it:
    ``budget = cap - other_terms``, with ``other_terms`` the sum of its certified non-truncation rows
    (:data:`NUMERICAL_TERMS`) or ``err_max - err_truncation`` where that is larger, so a waveform the check admits
    costs the pack at most its cap in total. A pack that states none is held to ``floor`` (named by ``floor_source``),
    the Monte-Carlo noise it is read through; its ``other_terms`` are then 0 and ``budget = floor``."""
    fid = meta.get("fidelity") or {}
    if fid.get("target_floor") is None:
        return dict(cap=float(floor), cap_source=str(floor_source), other_terms=0.0, budget=float(floor))
    cap = float(fid["target_floor"])
    named = sum(float(fid[k]) for k in NUMERICAL_TERMS if fid.get(k) is not None)
    if fid.get("err_max") is not None and fid.get("err_truncation") is None:
        raise ValueError("the certificate states fidelity.err_max but not fidelity.err_truncation: the truncation budget "
                         "cannot split the error into the truncation and the other terms; re-certify the pack")
    left_over = (float(fid["err_max"]) - float(fid["err_truncation"])) if fid.get("err_max") is not None else 0.0
    other = max(named, left_over)
    return dict(cap=cap, cap_source="fidelity.target_floor", other_terms=other, budget=max(cap - other, 0.0))

def zero_budget_message(b):
    """The refusal of a waveform whose gradient a pack cannot carry because its certified non-truncation terms already
    reach its cap: ``b`` is :func:`truncation_budget`'s record, whose ``budget`` is zero."""
    return (f"this pack's cap {b['cap']:.2e} (from {b['cap_source']}) is spent by {b['other_terms']:.2e} of other certified "
            f"terms: they exhaust the cap and leave zero allowance for truncation error, so no waveform with a gradient "
            f"can be replayed on it. Replay on a pack certified with a larger cap or smaller numerical terms")


def _container_of(ranges):
    """The builder's band-container knob (``((upto, bits), ...)``, or ``None`` for the float container) from the
    ranges a pack's metadata records (``[{"bands": [k0, k1], "bits": b}, ...]``)."""
    if not ranges:
        return None
    return tuple((None if i == len(ranges) - 1 else int(r["bands"][1]), int(r["bits"])) for i, r in enumerate(ranges))


def _compile_continuous(X, dt_wf, K, T, t0, gyromagnetic_ratio=GAMMA):
    """``(K + 2, n)``: ``gamma`` times the projection (:func:`~dmipy_replay.replay.compression.band_projection`) of each of
    the ``n`` courses ``X`` ``(n, n_wf, 1)`` on its own grid ``dt_wf`` onto the bands of the window of ``T`` seconds
    starting at ``t0`` -- what the pose routes contract one axis of the coefficients against."""
    from .compression import band_projection
    return gyromagnetic_ratio * band_projection(np.asarray(X, np.float64), float(dt_wf), float(T), int(K), t0=t0)[:, :, 0].T


def _field_term_active(P):
    """The one rule for a nonzero susceptibility-field term in a prepared read: B0 resolved (not zero, :func:`field_term`)
    and a plan that reads at least one mode."""
    return P["B0"] is not None and P["M_use"] != 0


def _directional_phases(P, profile):
    """The three coordinate phases of each collinear row, at the prepared band count."""
    basis = (profile[:, None, :, None] * np.eye(3)[None, :, None, :]).reshape(-1, profile.shape[1], 3)
    return _band_phase(dict(P, G_eff_wf=basis, projections={})).reshape(P["n_w"], profile.shape[0], 3)


#: a call of at least this many columns is looked at for a few whose sums they all are; the few are used when they are at most this share
_MANY_COLUMNS, _FEW_SHARE = 16, 0.25
#: the search ends at one of the few per this many molecules: one that finds nothing then costs about a tenth of the product it might have saved
_MOLECULES_PER_COLUMN = 500
#: how far a waveform may lie from the span of the few, of its own size: the rounding it already has, for a sequence holds its samples in
#: single precision. Waveforms that are exact sums on paper lie this far apart once they are built
_SAMPLE_ROUNDING = 2.0 ** -24


def _multiples_of_few(profiles):
    """``[(row, rows, factors), ...]``: the waveforms ``profiles`` ``(n, n_t)`` in groups of multiples of one another, each group by its
    strongest ``row``, or None where more than half of them stand alone. ``profiles[rows]`` is ``factors``
    times ``profiles[row]``; the factors of complex profiles (two axes as one number) are complex, and turn as well. Two waveforms are multiples of one where
    they lie no further from it than the rounding of both (:data:`_SAMPLE_ROUNDING`)."""
    n = len(profiles)
    if n < _MANY_COLUMNS:
        return None
    profiles = np.asarray(profiles, np.result_type(profiles, np.float64))
    size = np.linalg.norm(profiles, axis=1)
    if not np.isfinite(size).all():
        return None
    unit = profiles / np.where(size > 0, size, 1.0)[:, None]
    probe = np.random.default_rng(0).standard_normal(unit.shape[1])
    mark = np.abs(unit @ (probe / np.linalg.norm(probe)))            # alike for multiples, whatever their sign or turn
    order = np.argsort(mark, kind="stable")
    alike = np.split(order, np.flatnonzero(np.diff(mark[order]) > 4 * _SAMPLE_ROUNDING) + 1)
    groups: list[tuple] = []
    while alike:
        if 2 * (len(groups) + len(alike)) > n:
            return None
        rows = alike.pop()
        row = rows[size[rows].argmax()]
        turn = unit[rows] @ unit[row].conj()
        same = np.linalg.norm(unit[rows] - turn[:, None] * unit[row], axis=1) <= 2 * _SAMPLE_ROUNDING
        groups.append((row, rows[same], turn[same] * (size[rows[same]] / size[row] if size[row] > 0 else 0.0)))
        if not same.all():
            alike.append(rows[~same])
    return groups


def _few_columns(W, molecules, parts=1):
    """``(Q, R)`` with every waveform of ``W = Q R`` to :data:`_SAMPLE_ROUNDING` of its own size and ``Q`` a few orthonormal columns, or None
    where that takes too many to gain. Strengths of one pulse, angles between two blocks or directions in a plane are sums of a few
    waveforms, and what a molecule turns is linear in the waveform. Gram and Schmidt's way, the column furthest from the span next.

    ``parts``: the columns are that many parts of each waveform, one part of all waveforms after the other (along an axis and across it). A
    part is held to the size of its waveform, for a part that should be zero is nothing but the waveform's rounding."""
    columns = W.shape[1]
    most = min(_FEW_SHARE * columns, molecules / _MOLECULES_PER_COLUMN)
    if columns < _MANY_COLUMNS or most < 1:
        return None
    square = np.einsum("ij,ij->j", W, W).reshape(parts, -1)
    own = np.tile(np.sqrt(square.sum(axis=0)), parts)
    if not np.isfinite(own).all():
        return None
    left = W / np.where(own > 0, own, 1.0)
    basis: list[np.ndarray] = []
    sums: list[np.ndarray] = []
    while True:
        size = np.einsum("ij,ij->j", left, left)
        k = int(size.argmax())
        if size[k] <= _SAMPLE_ROUNDING ** 2:
            break
        if len(basis) + 1 > most:
            return None
        q = left[:, k] / np.sqrt(size[k])
        for p in basis:                                              # once more against the others: rounding has crept in
            q -= p * (p @ q)
        q /= np.linalg.norm(q)
        row = q @ left
        left -= np.outer(q, row)
        basis.append(q)
        sums.append(row)
    return (np.stack(basis, axis=1), np.stack(sums) * own) if basis else None


def _band_phase(P, W=None, *, parts=1):
    """``(n_w, n_meas)`` gradient phase of every walker under the prepared acquisition ``P``: each window's stored
    coefficients against the waveform's projection on that window's bands (:func:`~dmipy_replay.replay.compression.
    band_projection`), summed (RPK.md 4.3).

    The ONE band contraction of a replay. :meth:`ReplayPack._walker_phases` -- and with it
    :meth:`ReplayPack.replay`, :meth:`ReplayPack.walker_signals` and :meth:`ReplayPack.walker_phases` -- and
    :func:`~dmipy_replay.replay.study.walker_primitives` read it, so the per-walker depth and the ensemble depth are
    the same number by construction rather than by agreement (dmipy-sim#484). ``W`` replaces the projection with a
    caller's own per-position weights (:meth:`ReplayPack._check_weights`, single-window only). An acquisition whose
    effective gradient is zero throughout (a free-induction decay, a gradient-free echo) has the phase zero and reads no
    coefficient. With a plan (``P["K_use"]``) only the lowest ``K_use`` bands of each window are decoded and projected:
    bit for bit the contraction of the full decode cut at ``K_use``.

    Many waveforms that are multiples of a few (:func:`_multiples_of_few`) or sums of a few (:func:`_few_columns`) cost the molecules the few:
    their phases are formed once, and multiplied or added up.
    ``parts``: the rows of ``G_eff_wf`` are that many parts of each waveform.
    """
    n_w = P["n_w"]
    if W is None and not np.any(P["G_eff_wf"]):
        return np.zeros((n_w, P["G_eff_wf"].shape[0]))            # no gradient: every walker's phase is zero, no band is read
    if W is None and parts == 1 and len(P.get("band_lot", ())) > 1 and any(P is one for one in P["band_lot"]):
        _band_phase_together(P["band_lot"])
        P["band_lot"].clear()
    if W is None and "band_phase" in P and _same_read(P["band_phase"][0], _bands_of(P)):
        return P["band_phase"][1]
    phi = None
    K_use = P.get("K_use")
    axes = P.get("position_axes")
    for seg, t0, T_s in P["windows"]:
        if W is not None:
            phi_s = _molecules_times(seg, W)
        else:
            K_s = seg.K if K_use is None else K_use
            Wp = _band_projection(P, T_s, K_s, t0)
            if axes is not None:
                Wp = Wp[..., axes]
            W_s = (GAMMA * Wp).reshape(Wp.shape[0], -1).T
            groups = _multiples_of_few(W_s.T) if parts == 1 else None
            if groups is not None:
                W_s = W_s[:, [row for row, _, _ in groups]]
            few = _few_columns(W_s, n_w, parts)
            if few is None:
                phi_s = _molecules_times(seg, W_s, axes=axes, bands=K_use)
            else:
                phi_s = _molecules_times(seg, few[0], axes=axes, bands=K_use) @ few[1]
            if groups is not None:
                group, factor = np.empty(sum(len(rows) for _, rows, _ in groups), int), np.empty(sum(len(rows) for _, rows, _ in groups))
                for k, (_, rows, factors) in enumerate(groups):
                    group[rows], factor[rows] = k, factors
                phi_s = phi_s[:, group] * factor
        phi = phi_s if phi is None else phi + phi_s
    return phi


def _molecules_times(seg, weights, **read):
    """A window's stored coefficients of every molecule times the columns of ``weights``."""
    from .compression import read_position_coeffs

    C = read_position_coeffs(seg.arrays, dtype=np.float64, **read)
    return C.reshape(C.shape[0], C.shape[1] * C.shape[2]) @ weights


def _band_projection(P, T_s, K_s, t0):
    """The prepared read ``P``'s waveform projected on a window's lowest ``K_s`` bands
    (:func:`~dmipy_replay.replay.compression.band_projection`), computed once per read: held in ``P["projections"]``, so
    that the band contraction and the dither's attenuation read one projection."""
    from .compression import band_projection
    memo = P.setdefault("projections", {})
    key = ("band", float(T_s), int(K_s), float(t0))
    if key not in memo:
        memo[key] = band_projection(P["G_eff_wf"], P["dt_wf"], T_s, K_s, t0=t0)
    return memo[key]


def _path_field_channels(P, waveform):
    """``(Psi, names)``: the C3 path channel's gated field integrals per walker under the prepared acquisition,
    summed over the windows -- the ONE read of that channel, which
    dmipy-sim's ``fields.hollow_cylinder.field_terms`` turns into the isotropic and anisotropic terms for
    :meth:`ReplayPack._walker_phases` and :func:`~dmipy_replay.replay.study.walker_primitives` alike. The gate is
    the prepared read's own (``P["read_gate"]``), truncated at the readout, so no field phase accrues past the echo.
    """
    from .field import path_field_integral
    pm = P["ch"]["susc_field_basis"]
    Psi = names = None
    for seg, t0, T_s in P["windows"]:
        Psi_s, names = path_field_integral(seg.arrays, pm, waveform, T_s, t0=t0, n_w=P["n_w"], modes=P.get("M_use"),
                                           projections=P.setdefault("projections", {}), gate=P["read_gate"])
        Psi = Psi_s if Psi is None else Psi + Psi_s
    return Psi, names


def _path_field_terms(P, waveform):
    """``(iso, aniso, names)``: :func:`_path_field_channels` at the prepared read's own direction of the main field, per walker and unit ``B0 chi``; ``aniso`` None where the
    pack carries no anisotropic basis."""
    from .field import _susc_path_expanded_names
    if "field_path" not in P or not _same_read(P["field_path"][0], _modes_of(P)):
        lot = P.get("field_lot", ())
        _path_field_together(lot if any(P is one for one, _ in lot) else [(P, waveform)])
    both = P["field_path"][1]
    return both[:, 0], both[:, 1] if both.shape[1] > 1 else None, _susc_path_expanded_names(P["ch"]["susc_field_basis"])


def _path_field_together(reads):
    """Set ``field_path`` ``(n_w, 2)`` of prepared reads at one direction and mode count: the gated integrals of the field's terms, summed over the windows each read reaches."""
    from .field import path_field_terms
    first = reads[0][0]
    for j in range(max(len(P["windows"]) for P, _ in reads)):
        here = [(P, waveform) for P, waveform in reads if len(P["windows"]) > j]
        seg, t0, T_s = here[0][0]["windows"][j]
        terms = path_field_terms(seg.arrays, first["ch"]["susc_field_basis"], T_s, first["b0_dir"], t0=t0, modes=first.get("M_use"),
                                 reads=[(waveform, P["read_gate"], P.setdefault("projections", {})) for P, waveform in here])
        for (P, _), part in zip(here, terms, strict=True):
            P["field_path"] = (_modes_of(P), P["field_path"][1] + part if j else part)


def _modes_of(P):
    """What a prepared read's field terms were formed from."""
    return P["read_gate"], P.get("M_use"), tuple(P["b0_dir"])


def _same_read(one, other):
    """Whether two records of :func:`_bands_of` or :func:`_modes_of` are of the same array, and of the same bands or modes of it."""
    return one[0] is other[0] and one[1:] == other[1:]


def _part_company(prepared):
    """Prepared reads that were to share a product hold each other; let them go, so that their memory does."""
    for P in prepared:
        for lot in ("band_lot", "field_lot"):
            if P is not None and lot in P:
                P[lot].clear()


def _side_by_side(protocol, parts):
    """The reads of a protocol's sequences at their rows, each with what it says of itself."""
    return planned(protocol.scatter(parts), tuple(p.plan for p in parts),
                   estimator=tuple(p.estimator for p in parts), se=protocol.scatter([p.se for p in parts]),
                   cutoff_error=protocol.scatter([p.cutoff_error for p in parts]),
                   unstored_phase_error=protocol.scatter([p.unstored_phase_error for p in parts]))


def _band_phase_together(prepared):
    """Set ``band_phase`` of prepared reads of the same bands and axes: :func:`_band_phase` of each, from one product with the stored coefficients."""
    axes, K_use = prepared[0].get("position_axes"), prepared[0].get("K_use")
    for j in range(max(len(P["windows"]) for P in prepared)):
        here = [P for P in prepared if len(P["windows"]) > j]
        seg, t0, T_s = here[0]["windows"][j]
        columns = []
        for P in here:
            Wp = _band_projection(P, T_s, seg.K if K_use is None else K_use, t0)
            columns.append((GAMMA * (Wp if axes is None else Wp[..., axes])).reshape(len(Wp), -1).T)
        phases = np.split(_molecules_times(seg, np.concatenate(columns, axis=1), axes=axes, bands=K_use), np.cumsum([c.shape[1] for c in columns])[:-1], axis=1)
        for P, part in zip(here, phases, strict=True):
            P["band_phase"] = (_bands_of(P), P["band_phase"][1] + part if j else part)


def _bands_of(P):
    """What a prepared read's phase was formed from: a route that reads another gradient or other bands copies the read and forms its own."""
    axes = P.get("position_axes")
    return P["G_eff_wf"], P.get("K_use"), None if axes is None else tuple(axes)


#: sequences of a protocol read together: their phases stand in memory at once
_TOGETHER = 32


def _some_at_a_time(protocol):
    return [protocol[i:i + _TOGETHER] for i in range(0, len(protocol), _TOGETHER)]


def _has_aniso(grid_meta, names):
    """Whether the pack's field channels carry the anisotropic basis: the channel names hold it, and the field
    record, where the pack carries one, says so too."""
    held = names is not None and "aniso_G_xx" in names
    return held and (grid_meta is None or bool(grid_meta.get("has_aniso")))


def _signal_factor(phi, voxel):
    """``E`` of a replay from the walkers' phases: ``exp(i phi)`` times the voxel's factor per measurement
    (:meth:`~dmipy_replay.acquisition.scanner_sequence.ScannerSequence.voxel_factor`, 1 for a refocused encoding and
    the spoiler for an unbalanced one, dmipy-sim#375). Every per-walker route forms ``E`` here, so the weighted
    ensemble mean of any of them is :meth:`ReplayPack.replay`."""
    return np.exp(1j * np.asarray(phi)) * np.asarray(voxel, np.float64)[None, :]


@functools.lru_cache(maxsize=64)
def _channel_weights(n_names, b0_dir, B0, chi_iso, chi_aniso):
    """``(n_names,)`` read-only: the weight (T per unit coefficient) of each decoded field channel in ``dB`` at one field
    direction, strength and susceptibility (:func:`~dmipy_replay.replay.field.contract` of the unit channels), once per
    configuration."""
    from .field import contract
    W = contract(np.eye(n_names), np.asarray(b0_dir, np.float64), B0=B0, chi_iso=chi_iso, chi_aniso=chi_aniso)
    W.flags.writeable = False
    return W


def _dither_attenuation(P, waveform):
    """``A`` ``(n_w, n_meas)``, or ``(1, n_meas)`` where every walker is in one block: the attenuation of the prepared
    read ``P`` by the subtractive dither of the host positions and field it decodes
    (:mod:`~dmipy_replay.replay.host_dither`), or None when it decodes no dithered value. Per window, the position bands
    :func:`_band_phase` contracts, each at its weight ``gamma`` times the band projection, and the field modes
    :func:`_path_field_channels` contracts, each stored channel at its effective weight in ``dB`` (the contraction's
    weight of each channel, a linked channel's folded onto its source). The projections are the read's own
    (``P["projections"]``); each attenuation is the pack's form read once per block
    (:func:`~dmipy_replay.replay.dither.attenuation`), the windows' factors multiplied per block and each walker given
    its block's product once."""
    from .field import _susc_path_expanded_names, gate_projection, path_mode_count
    factors = []                                                       # (A_b (n_blocks, n_meas or 1), blocks or None)
    if P.get("W") is None and np.any(P["G_eff_wf"]):                               # the bands _band_phase reads
        for seg, t0, T_s in P["windows"]:
            if _host_dither.POSITION_KEY not in seg.arrays:
                continue
            K_s = seg.K if P.get("K_use") is None else P["K_use"]
            factors.append(_host_dither.position_block_attenuation(seg.arrays, GAMMA * _band_projection(P, T_s, K_s, t0)))
    pm = _stored_channel(P["ch"], "susc_field_basis")
    if P["B0"] is not None and P["M_use"] != 0 and pm is not None and (pm.get("dither") or pm.get("origin_dither")):
        names = _susc_path_expanded_names(pm)
        aniso = P["chi_aniso"] if (_has_aniso(P["ch"].get("susceptibility_grid"), names) and P["chi_aniso"]) else 0.0
        W = _channel_weights(len(names), tuple(np.asarray(P["b0_dir"], np.float64).reshape(-1)), float(P["B0"]),
                             float(P["chi_iso"]), float(aniso))
        for seg, t0, T_s in P["windows"]:
            M = path_mode_count(seg.arrays, pm) if P.get("M_use") is None else int(P["M_use"])
            g = gate_projection(P.setdefault("projections", {}), waveform, T_s, M, t0=t0, gate=P["read_gate"])
            if pm.get("origin_dither"):
                a = _host_dither.origin_field_attenuation(seg.arrays, pm["origin_dither"], g, W, names)
                factors.append((a[:, None], None))
            else:
                a, blocks = _host_dither.field_block_attenuation(seg.arrays, pm, g, W, names)
                factors.append((a[:, None], blocks))
    if not factors:
        return None
    groups: dict[int | None, tuple[np.ndarray, np.ndarray | None]] = {}
    for a, blocks in factors:
        key = None if blocks is None else id(blocks)
        held = groups.get(key)
        groups[key] = (a, blocks) if held is None else (held[0] * a, blocks)
    A = None
    for a, blocks in groups.values():
        a = a if blocks is None else a[blocks]                         # one block: (1, n_meas), broadcast over walkers
        A = a if A is None else A * a
    return A


def _column_blocks(factors):
    """The walkers' factors ``(n_w, n_meas)`` a few waveforms at a time: blocks of about :data:`~dmipy_replay.replay.orbit.AXIAL_BLOCK` values.
    No block but a whole array is ONE column wide: numpy adds up a single column in another order than the same column beside others, and the
    last bits would hang on the company it is asked in."""
    from .orbit import AXIAL_BLOCK

    n_w, n = factors.shape
    parts = max(1, n // max(2, AXIAL_BLOCK // max(1, n_w)))
    return np.array_split(factors, parts, axis=1)


def _signal_columns(phi, P, waveform):
    """:func:`_dither_corrected_signal` a few waveforms at a time (:func:`_column_blocks`), one block held at once."""
    A, voxel = _checked_attenuation(P, waveform), np.asarray(P["voxel"], np.float64)
    at = 0
    for part in _column_blocks(phi):
        columns = slice(at, at + part.shape[1])
        at = columns.stop
        yield _corrected(part, voxel[columns], None if A is None else A[:, columns])


def _dither_corrected_signal(phi, P, waveform):
    """``E`` ``(n_w, n_meas)`` of the walkers' phases ``phi`` under the prepared read ``P`` (:func:`_signal_factor`)
    divided by its attenuation by the host dither (:func:`_dither_attenuation`; ``E`` itself without one), refused by
    name where it is below the floor (``dither_attenuation_too_strong``,
    :func:`~dmipy_replay.replay.dither.check_floor`). Where every walker is in one block the division is the voxel
    factor's, per measurement, rather than a pass over the walkers."""
    return _corrected(phi, P["voxel"], _checked_attenuation(P, waveform))


def _checked_attenuation(P, waveform):
    A = _dither_attenuation(P, waveform)
    if A is None:
        return None
    from .dither import check_floor
    return check_floor(A, what="the read of the positions and field stored with subtractive dither")


def _corrected(phi, voxel, A):
    if A is None:
        return _signal_factor(phi, voxel)
    if A.shape[0] == 1:
        return _signal_factor(phi, np.asarray(voxel, np.float64) / A[0])
    return _signal_factor(phi, voxel) / A


def _gated_contact(windows, gate_wf, j, rho_over_D, chan_meta, *, parallel=False, rho=None):
    """The gated contact term ``(rho / D) int chi dB`` of window ``j`` of a prepared replay: the gate on its own grid
    (``gate_wf``: the transverse gate, the acquisition's extent and their grid; with ``parallel`` the complement of
    the transverse gate WITHIN the acquisition -- the stored periods -- so no contact accrues past the echo either)
    against the contact channel's bridge (:func:`surface_logweight`). A contact stored as a running sum is read at the
    relaxivity ``rho`` (m/s), each entry against its own diffusivity; ``rho_over_D`` is then not used."""
    seg, t0, T_s = windows[j]
    chi, active, dt_chi = gate_wf
    gate = np.clip(active - chi, 0.0, None) if parallel else chi
    if _contact_sum.is_contact_sum(chan_meta):
        return surface_logweight(seg.arrays, rho_over_D, dict(chan_meta, T=T_s), gate, dt_chi, t0=t0, rho=rho)
    return surface_logweight(seg.arrays, rho_over_D, chan_meta, gate, dt_chi, t0=t0)


def surface_logweight(arrays, rho2_over_D, chan_meta=None, gate=None, dt_gate=None, *, t0=0.0, rho=None):
    """Per-walker surface log-weight ``(rho2/D) int chi(t) dB(t)`` from the C2 channel, ``chi`` the ``gate`` on its own
    grid ``dt_gate`` (from ``t0``, a window's start).

    A contact stored as a running sum (``chan_meta["mode"] == "contact_sum"``, which the call then needs) is read by
    :func:`~dmipy_replay.replay.contact_sum.surface_logweight`: ``-sum_e (rho_e / D_e) int chi dB_e`` over the entries,
    each against ITS OWN diffusivity, never the walk's. ``rho`` (m/s; a number, one per entry or a mapping of faces) states
    the relaxivity; without it ``rho2_over_D`` is the ratio ``rho / D`` of every entry at its own ``D``. The sum of
    the window ends at ``chan_meta["T"]`` when that is given. A gate may change anywhere inside an interval and is
    integrated against the straight line between the sums exactly, up to ``rho sqrt(h / D) = 0.1`` of that interval
    (``contact_between_instants`` above it).

    C2 is stored in the bridge form (``blt_bridge_dst`` + the two exact endpoints), so the
    UNGATED total contact is ``blt_endpoint`` read directly -- it is the exact cumulative
    ``L(T)``, not something reconstructed from bands, which is the whole reason the endpoint is
    held exactly. A gate contracts the bridge with the gate's cosine integrals
    (:func:`~dmipy_replay.replay.compression.surface_logweight_bridge`): no series is built.

    Takes the pack's ``arrays`` rather than one tensor: the channel is three tensors now, and a
    signature that accepted just the coefficient block invited passing the wrong one.
    """
    from .compression import surface_logweight_bridge, has_c2, contact_form
    if _channel_declared_absent(chan_meta) or not has_c2(arrays):
        raise ValueError(
            "surface relaxivity was requested but this pack carries no C2 channel "
            "(no 'blt_bridge_dst'). Returning the signal without the requested attenuation would be a "
            "plausible wrong number.")
    if contact_form(arrays, chan_meta or {}) == _contact_sum.MODE:
        return _contact_sum.surface_logweight(arrays, chan_meta, gate, dt_gate, t0=t0, rho=rho,
                                              rho_over_D=None if rho is not None else rho2_over_D)
    if gate is None:
        return float(rho2_over_D) * np.asarray(arrays["blt_endpoint"], np.float64)
    meta = dict(chan_meta or {})
    meta.setdefault("K", _cx_bands_K(arrays, meta))
    return surface_logweight_bridge(arrays, meta, rho2_over_D, gate, dt_gate, t0=t0)   # the bridge contracted, never decoded


def replay_signal(pack, W, *, rho2_over_D=0.0, gate=None, dt_gate=None, complex_signal=False):
    """Replay a compiled scheme ``W`` (from :func:`compile_scheme`) against ``pack`` (a :class:`ReplayPack`
    or a plain arrays dict). Returns ``E`` per measurement (magnitude unless ``complex_signal``).

    A plain arrays dict has no header. It skips the check of the declared position compression method and
    uses the presence of stored C2 tensors alone to check boundary local time availability. The compiled
    scheme's row count is still checked.

    ``rho2_over_D`` > 0 activates the exact surface-relaxivity replay via the pack's boundary local time
    (a per-walker signal loss decaying the whole signal, including ``b=0``); ``gate`` (on its own grid ``dt_gate``)
    coherence-gates it. Gated surface relaxivity requires a ``ReplayPack`` for the boundary local time
    window duration.
    """
    a = pack.arrays if isinstance(pack, ReplayPack) else pack
    from .compression import read_position_coeffs
    from .compression import require_position_method
    if isinstance(pack, ReplayPack):
        from .weights.read import check_plain_permeability
        check_plain_permeability(pack)
        require_position_method(pack.method)
    C = read_position_coeffs(a, dtype=np.float64)
    N_w = C.shape[0]
    w0 = np.asarray(a.get("spin_weights", np.ones(N_w)), np.float64)
    surface_logw = None
    if rho2_over_D:
        if gate is not None and not isinstance(pack, ReplayPack):
            raise ValueError("gated surface relaxivity requires a ReplayPack with the boundary local time window duration")
        # asked for, so it must happen: a missing C2 channel raises inside surface_logweight
        # rather than being skipped, so a caller never gets a silently unattenuated signal
        # when rho2_over_D was asked for and the pack carries no boundary channel.
        cm = ((pack.meta.get("compression", {}).get("channels", {}) or {}).get("boundary_local_time")
              if isinstance(pack, ReplayPack) else None)
        surface_logw = surface_logweight(a, rho2_over_D, cm, gate, dt_gate)
    return replay_coefficients(C, w0, W, surface_logw=surface_logw, complex_signal=complex_signal)


def replay_coefficients(position_coeffs, spin_weights, W, *, surface_logw=None, complex_signal=False):
    """The compiled replay on host arrays: ``E = <w_eff exp(i C W)> / <w>`` for the position coefficients
    ``C`` ``(n_w, K+2, n_c)`` (:func:`compression.read_position_coeffs`, any subset of the stored axes so long
    as ``W`` was compiled from the matching waveform components), the walkers' weights ``w`` and the compiled
    scheme ``W`` ``(n_c (K+2), n_meas)`` from :func:`compile_scheme`. ``surface_logw`` is the per-walker
    surface-relaxivity log-weight from :func:`surface_logweight`: a signal LOSS, so it weights the numerator
    while the denominator stays ``<w>`` (``E(b=0) < 1``). The one host kernel every consumer -- the pack's
    ``replay``, a fit's per-voxel forward, a lookup-table build -- evaluates; :func:`replay_signal_jax` is its
    traced twin."""
    C = np.asarray(position_coeffs, np.float64)
    N_w, K, n_c = C.shape
    W = np.asarray(W)
    if W.shape[0] != K * n_c:
        raise ValueError(
            f"compiled scheme has {W.shape[0]} rows for {K * n_c} stored coefficients "
            f"({K} per axis = 2 endpoints + {K - 2} bands, {n_c} axes). Compile with "
            f"compile_scheme(G, dt, pack.K, T=pack.T_window) from the same components -- passing the stored "
            f"width instead of pack.K produces a scheme that multiplies cleanly and means nothing.")
    w0 = np.asarray(spin_weights, np.float64)
    phi = C.reshape(N_w, K * n_c) @ W                          # (N_w, n_meas)
    w_eff = w0 if surface_logw is None else w0 * np.exp(np.asarray(surface_logw, np.float64))
    S = (w_eff[:, None] * np.exp(1j * phi)).sum(0) / w0.sum()
    return S if complex_signal else np.abs(S)
