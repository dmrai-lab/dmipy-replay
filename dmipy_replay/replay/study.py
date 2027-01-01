"""A study: a protocol replayed for each selected (tissue, scanner) pair.

The knobs of a replay touch the contraction at different depths. For a walker with bridge coefficients ``C`` an
acquisition contributes a gradient phase ``phi = C . W(sequence, orientation)``, the matmul over the bands, a
function of the sequence and the pose only. The field tier adds ``B0 (chi_iso A + chi_aniso B)``, where ``A`` and
``B`` are the walker's gated path integrals contracted with the field direction, then linear in the scanner's
field and the tissue's susceptibilities. Relaxation is a weight from the walker's transverse and longitudinal
exposure per pool, contact a weight from its boundary local time under the gate. So per acquisition there is one
set of walker primitives, :class:`Primitives`, and every tissue and scanner is arithmetic on them.

    acq = Acquisition(sequences.pgse(...))                        # a sequence in a pose (orientation=None: the pack's frame)
    protocol = StudyProtocol([acq, ...])                          # ordered; its measurements side by side
    study = Study(protocol, tissues=[wm], scanners=[3.0, 7.0])     # the cross product by default, pairs= to pick
    S = pack.study(study)                                          # signal and S.se, both (pairs, measurements)
    S, floor, plan = ReplayPack.open(uri).image(study)             # (pairs, *grid, measurements): one pass over the rows

The tissue is the sample and the scanner the machine; they are not merged. A tissue may be given as a callable
``scanner -> Tissue`` (the catalogue's values at the scanner's field), resolved once per pair and recorded.
"""
from __future__ import annotations
import functools
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from dmipy_replay.replay import contact_rounding
from dmipy_replay.replay.features import refuse_unkept_contact
from dmipy_replay.replay.planning import planned
from dmipy_replay.replay.primitives import Primitives


@dataclass(frozen=True)
class Acquisition:
    """A sequence in a pose: ``sequence`` a :class:`~dmipy_replay.acquisition.scanner_sequence.ScannerSequence` (or an
    object carrying one as ``.waveform``), ``orientation`` the substrate's pose as :meth:`ReplayPack.replay` takes
    it (``None``: the pack's own frame), ``name`` for the record."""
    sequence: object
    orientation: object = None
    name: Optional[str] = None

    @property
    def waveform(self):
        s = self.sequence
        return s.waveform if hasattr(s, "waveform") else s

    @property
    def n_meas(self):
        return self.waveform.n_meas


class StudyProtocol:
    """An ordered list of acquisitions; ``n_meas`` their measurements side by side, ``slices`` where each sits."""

    def __init__(self, acquisitions, name=None):
        acqs = []
        for a in acquisitions:
            acqs.append(a if isinstance(a, Acquisition) else Acquisition(a))
        self.acquisitions = tuple(acqs); self.name = name
        counts = [a.n_meas for a in self.acquisitions]; ends = np.cumsum([0] + counts)
        self.slices = [slice(int(ends[i]), int(ends[i + 1])) for i in range(len(counts))]
        self.n_meas = int(ends[-1])

    def __iter__(self):
        return iter(self.acquisitions)

    def __len__(self):
        return len(self.acquisitions)

    def to_meta(self):
        return dict(name=self.name, acquisitions=[dict(name=a.name, n_meas=a.n_meas, oriented=a.orientation is not None) for a in self.acquisitions])


class Study:
    """``protocol`` on ``tissues`` on ``scanners``: every pair of the two lists unless ``pairs`` (a list of
    ``(i_tissue, i_scanner)``) picks. A tissue is a :class:`~dmipy_replay.spec.tissue.Tissue`, ``None`` (bare diffusion)
    or a callable ``scanner -> Tissue``; ``resolved(k)`` is the ``k``-th pair as ``(tissue, scanner)`` with the
    callable applied. ``to_meta`` is the record of what was replayed."""

    def __init__(self, protocol, tissues=(None,), scanners=(None,), pairs=None, name=None):
        self.protocol = protocol if isinstance(protocol, StudyProtocol) else StudyProtocol(protocol)
        self.tissues = list(tissues); self.scanners = list(scanners); self.name = name
        self.pairs = list(pairs) if pairs is not None else [(i, j) for i in range(len(self.tissues)) for j in range(len(self.scanners))]
        for i, j in self.pairs:
            if not (0 <= i < len(self.tissues) and 0 <= j < len(self.scanners)):
                raise IndexError(f"pair ({i}, {j}) names a tissue or scanner the study does not have")

    def __len__(self):
        return len(self.pairs)

    def resolved(self, k):
        i, j = self.pairs[k]; t, s = self.tissues[i], self.scanners[j]
        return (t(s) if callable(t) else t), s

    @property
    def needs_field(self):
        from dmipy_replay.replay.replay import scanner_field
        def magnetised(t):
            return t is not None and any(v is not None and float(v) != 0.0 for v in (t.chi_iso, t.chi_aniso))
        return any(scanner_field(s).B0 not in (None, 0.0) and magnetised(t) for t, s in (self.resolved(k) for k in range(len(self))))

    @property
    def needs_contact(self):
        def wants(t):
            return t is not None and ((t.rho2 is not None and float(t.rho2) != 0.0)
                                       or (t.rho1 is not None and float(t.rho1) != 0.0))
        return any(wants(t) for t, _ in (self.resolved(k) for k in range(len(self))))

    @property
    def needs_relaxation(self):
        return any(t is not None and t.relaxes for t, _ in (self.resolved(k) for k in range(len(self))))

    def to_meta(self):
        from dmipy_replay.replay.replay import scanner_field
        out = []
        for k in range(len(self)):
            t, s = self.resolved(k)
            f = scanner_field(s)
            out.append(dict(tissue=(None if t is None else t.to_meta()), scanner=(None if s is None else dict(field_T=f.B0, name=f.name))))
        return dict(name=self.name, protocol=self.protocol.to_meta(), pairs=out)




def walker_primitives(pack, acquisition, *, tol=None, K=None, modes=None, _band_checked=False):
    """The :class:`Primitives` of ``pack`` under ``acquisition``: the bands contracted once, the path channel
    contracted once under the pose's field direction, the exposures and the contact read once -- each a sum over
    the windows the walk is stored in (RPK.md 4.3). By default every stored band and mode is read; a stated ``tol=``, ``K=`` or ``modes=`` gives the plan's (as in
    :meth:`~dmipy_replay.replay.replay.ReplayPack.replay`); the tissue and the scanner are not known here, and the field modes are planned at the pack's certified
    field scale (``field_envelope``: the largest ``B0`` and ``chi``) for every replay depth, so they are the modes
    :meth:`~dmipy_replay.replay.replay.ReplayPack.replay` reads; every mode when the pack states no envelope."""
    from dmipy_replay.replay import contact_sum as _contact_sum
    from dmipy_replay.replay.compression import relaxation_logweight_runs, window_event_t0
    from dmipy_replay.replay.replay import _band_phase, _path_field_channels, _gated_contact, _has_aniso, _stored_channel
    acq = acquisition if isinstance(acquisition, Acquisition) else Acquisition(acquisition)
    from .weights.read import check_plain_permeability
    check_plain_permeability(pack)
    P = pack._prepare(acq.waveform, tissue=None, scanner=None, orientation=acq.orientation, compartment=None,
                      read=dict(tol=tol, K=K, modes=modes), any_field=True, _band_checked=_band_checked)
    n_w, ch = P["n_w"], P["ch"]
    col = bcol = n_ids = None
    if pack.has_relaxation:
        from dmipy_replay.replay.compression import is_current_c1, decode_occupancy
        if not is_current_c1(ch["compartment"]):
            decode_occupancy(pack.arrays, ch["compartment"])
        col = next(d for d in ch["compartment"]["columns"] if d["name"] == "comp")
        n_ids = pack._n_pool_ids(col)
        bcol = next((d for d in ch["compartment"]["columns"] if d["name"] == "bound"), None)
        # exposure per pool: a unit rate in one pool and none (an infinite time) in the others
        unit = np.where(np.eye(n_ids) > 0, 1.0, np.inf); zero = [np.inf] * n_ids
    pm = _stored_channel(ch, "susc_field_basis")
    phi = _band_phase(P)                                        # the one band contraction, windows summed
    exposure_t2 = exposure_t1 = contact = contact_t1 = None
    contact_limits: list[_contact_sum.ContactLimit] = []
    contact_t1_limits: list[_contact_sum.ContactLimit] = []
    contact_meta = ch.get("boundary_local_time")
    D_walk = pack.diffusivity
    chi_c, act_c = P["gate_cum"]
    for j, (seg, t0, T_s) in enumerate(P["windows"]):
        t1 = t0 + T_s
        event_clock_offset = window_event_t0(seg.meta, t0, T_s) - t0
        if col is not None:
            if bcol is None:
                e2 = np.stack([-relaxation_logweight_runs(seg.arrays, col, unit[p].tolist(), zero, chi_c, act_c,
                                                         t0=t0, t1=t1, event_clock_offset=event_clock_offset)
                               for p in range(n_ids)], axis=1)
                e1 = np.stack([-relaxation_logweight_runs(seg.arrays, col, zero, unit[p].tolist(), chi_c, act_c,
                                                         t0=t0, t1=t1, event_clock_offset=event_clock_offset)
                               for p in range(n_ids)], axis=1)
            else:
                # the joint occupancy's exposure of each free pool (f_g = (1 - b) [comp = g]) and, as the last column,
                # of the bound pool (f_bound = b): a unit rate in one pool and none in the others
                inf = np.inf
                def expo(T2g, T1g, T2b, T1b, event_clock_offset=event_clock_offset):
                    return -relaxation_logweight_runs(seg.arrays, col, T2g, T1g, chi_c, act_c, t0=t0, t1=t1,
                                                      bound_column=bcol, T2_b=T2b, T1_b=T1b,
                                                      event_clock_offset=event_clock_offset)
                e2 = np.stack([expo(unit[p].tolist(), zero, inf, inf) for p in range(n_ids)] + [expo(zero, zero, 1.0, inf)], axis=1)
                e1 = np.stack([expo(zero, unit[p].tolist(), inf, inf) for p in range(n_ids)] + [expo(zero, zero, inf, 1.0)], axis=1)
            exposure_t2 = e2 if exposure_t2 is None else exposure_t2 + e2
            exposure_t1 = e1 if exposure_t1 is None else exposure_t1 + e1
        if seg.has_surface:
            if _contact_sum.is_contact_sum(contact_meta):
                _contact_sum.require_walk_diffusivity(contact_meta, D_walk)
                chi, active, dt_chi = P["gate_wf"]
                chan = dict(contact_meta, T=T_s)
                c_s, limits = _contact_sum.contract_primitive(seg.arrays, chan, chi, dt_chi, t0, D_walk)
                c1_s, limits_t1 = _contact_sum.contract_primitive(
                    seg.arrays, chan, np.clip(active - chi, 0.0, None), dt_chi, t0, D_walk)
                contact_limits.extend(limits)
                contact_t1_limits.extend(limits_t1)
            else:
                c_s = np.asarray(_gated_contact(P["windows"], P["gate_wf"], j, 1.0, contact_meta), np.float64)
                c1_s = np.asarray(_gated_contact(P["windows"], P["gate_wf"], j, 1.0, contact_meta,
                                                 parallel=True), np.float64)
            contact = c_s if contact is None else contact + c_s
            contact_t1 = c1_s if contact_t1 is None else contact_t1 + c1_s
    field_iso = field_aniso = None
    if pm is not None and P["M_use"] == 0:                      # a plan that reads no mode: the field scalars exist and are zero
        field_iso, field_aniso = np.zeros(n_w), np.zeros(n_w)
    elif pm is not None:
        from dmipy_replay.replay.field import field_terms
        Psi, names = _path_field_channels(P, acq.waveform)       # the one read of C3, windows summed
        field_iso, aniso = field_terms(Psi, P["b0_dir"])
        field_aniso = aniso if _has_aniso(ch.get("susceptibility_grid"), names) else np.zeros(n_w)
    from dmipy_replay.acquisition.epg import pathway_weight
    return Primitives(w=P["w"], phi=phi, field_iso=field_iso, field_aniso=field_aniso, exposure_t2=exposure_t2, exposure_t1=exposure_t1, has_bound=bcol is not None,
                      contact=contact, contact_t1=contact_t1, D_walk=D_walk, pathway=pathway_weight(acq.waveform),
                      contact_limits=tuple(contact_limits), contact_t1_limits=tuple(contact_t1_limits),
                      refuse_wall=functools.partial(refuse_unkept_contact, pack.meta),
                      contact_rounding=functools.cache(functools.partial(contact_rounding.of_acquisition, P["windows"], contact_meta,
                                                                         P["gate_wf"], len(P["w"]), D_walk, pack.meta["walk_params"])),
                      rho2_over_D_max=pack.rho2_over_D_max, field_envelope=pack.field_envelope, voxel=P["voxel"], by_pool=pack._by_pool,
                      susceptibility_field=pack.susceptibility_field, plan=P["plan"])


def study_signals(pack, study, *, estimator="auto"):
    """Replay the acquisitions for every pair, in pair and acquisition order."""
    study = study if isinstance(study, Study) else Study(study)
    pairs = [study.resolved(k) for k in range(len(study))]
    if len(study.protocol):
        channels = (pack.meta.get("compression") or {}).get("channels") or {}
        pack._bound_pool(channels, None, None, None, bloch=False, route="study",
                         reads_relaxation=any(t is not None and (t.T2 is not None or t.T1 is not None)
                                              for t, _ in pairs))
    signal = np.empty((len(study), study.protocol.n_meas))
    se = np.empty_like(signal)
    cutoff_error = np.empty_like(signal)
    unstored_phase_error = np.empty_like(signal)
    plans, estimators = [], []
    for k, (tissue, scanner) in enumerate(pairs):
        parts = [pack.replay(a.waveform, tissue=tissue, scanner=scanner, orientation=a.orientation,
                             estimator=estimator) for a in study.protocol]
        for sl, part in zip(study.protocol.slices, parts):
            signal[k, sl], se[k, sl], cutoff_error[k, sl] = part, part.se, part.cutoff_error
            unstored_phase_error[k, sl] = part.unstored_phase_error
        plans.append(tuple(part.plan for part in parts))
        estimators.append(tuple(part.estimator for part in parts))
    return planned(signal, tuple(plans), estimator=tuple(estimators), se=se, cutoff_error=cutoff_error,
                   unstored_phase_error=unstored_phase_error)
