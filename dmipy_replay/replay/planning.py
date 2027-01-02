"""The plan of a read: how many position bands and field modes a replay of one acquisition needs, and what the rest costs.

A pack stores ``K`` position bands and ``K_f`` field modes per walker; an acquisition's gradient projects on the bands
(:func:`~dmipy_replay.replay.compression.band_projection`) and its gate on the modes
(:func:`~dmipy_replay.replay.compression.cosine_projection`), and a band or mode the projection leaves almost empty
contributes nothing. The rule, stated once here and read by every layout (:meth:`~dmipy_replay.replay.replay.ReplayPack.plan`
on a pack, :meth:`~dmipy_replay.replay.remote.RemotePack.plan` on a pack on the Hub,
:meth:`~dmipy_replay.replay.columnar.ColumnarPack.plan` on the columnar layout):

* the bands beyond ``K'`` carry the phase variance ``gamma^2 sum_{k>K'} sum_d var_{k,d} W_{m,k,d}^2`` under the
  waveform's projection ``W`` in the planner's independent-phase model. The plan's band error estimate is
  the largest half-variance over the measurements;
* the field modes beyond ``M`` carry ``(gamma B0 (|chi_iso| + |chi_aniso|))^2 sum_{k>M} gate_k^2 sum_ch var_{ch,k}``,
  halved, the channel sum being the worst case over field directions;
* the plan is the fewest bands and the fewest modes whose estimated error is at most ``tol`` times the pack's Monte-Carlo
  floor.

The variances come from a stated source, named in the plan. The bands': the header's measured per-band record where the
pack carries one (a view of the columnar layout does), else the free bridge's ``2 D T^2 / (pi k)^2`` at the pack's
recorded diffusivity (:func:`~dmipy_replay.replay.compression.band_variances`). The modes': the header's record, else
measured on a pilot of the pack's walkers (:func:`pilot_size`). A pack with neither is refused by name. Restricted
walks can correlate the kept and dropped phases, leaving a first-order contribution to the signal change that the
half-variance estimate omits. A transverse PGSE read of restricted cylinders exceeded the estimate by roughly a tenth.
"""
from dataclasses import dataclass, asdict

import numpy as np

from dmipy_analytic.constants import GAMMA

#: The plan's tolerance: the dropped bands and modes may cost this fraction of the pack's Monte-Carlo floor.
PLAN_TOL = 0.25
CONTINUOUS_BAND_CAP = 64

#: Walkers a measured variance reads: the first this many of a pack whose walkers are declared shuffled
#: (``compression.precision_tiers.walkers_shuffled``, so a prefix is an unbiased sample), else all of them.
PILOT_WALKERS = 4096


FLOOR_CERTIFICATE = "fidelity.floor_max"
FLOOR_N_WALKERS = "1 / sqrt(n_walkers) (the certificate states no floor)"


def floor_of(meta, n_walkers):
    """``(floor, source)``: the Monte-Carlo floor a plan is measured against and where it came from. The certificate's
    ``fidelity.floor_max`` when it states a positive one (:data:`FLOOR_CERTIFICATE`); a pack whose certificate states none
    (walkers that never moved) is held to the largest floor its walkers could have, ``1 / sqrt(n_walkers)``
    (:data:`FLOOR_N_WALKERS`), and the plan records that."""
    stated = (meta.get("fidelity") or {}).get("floor_max")
    if stated is not None and float(stated) > 0.0:
        return float(stated), FLOOR_CERTIFICATE
    return 1.0 / float(np.sqrt(float(n_walkers))), FLOOR_N_WALKERS


def pilot_size(meta, n_walkers):
    """``(n, why)``: the walkers a measured variance reads and the sentence the plan states for it."""
    shuffled = bool(((meta.get("compression") or {}).get("precision_tiers") or {}).get("walkers_shuffled", False))
    if shuffled and n_walkers > PILOT_WALKERS:
        return PILOT_WALKERS, f"measured on the first {PILOT_WALKERS} of {n_walkers} walkers (declared shuffled)"
    return int(n_walkers), f"measured on all {n_walkers} walkers"


def stored_band_variance(meta, K):
    """``((K, 3) variance, source)`` from the header's per-band record (the columnar layout's ``columnar.band_variance_max``,
    the worst populated voxel's, else ``band_variance``), or ``None`` when the header carries none."""
    rec = meta.get("columnar") or {}
    for key, what in (("band_variance_max", "worst populated voxel"), ("band_variance", "walker mean")):
        if rec.get(key):
            return np.asarray(rec[key], np.float64).T[:K], f"stored: header columnar.{key} ({what})"
    return None


def stored_mode_variance(meta):
    """``((K_f,) variance summed over channels, source)`` from the header's ``columnar.path_mode_variance``, or ``None``."""
    rec = (meta.get("columnar") or {}).get("path_mode_variance")
    if not rec:
        return None
    return np.asarray(rec, np.float64).sum(axis=0), "stored: header columnar.path_mode_variance (worst case over channels)"


def band_variance(meta, K, T, D):
    """``((K, 3) variance, source)`` of the position bands a plan weighs: the header's record, else the free bridge at the
    pack's diffusivity ``D`` on the window ``T``; refused by name when the pack has neither."""
    stored = stored_band_variance(meta, K)
    if stored is not None:
        return stored
    if D is None:
        raise ValueError("this pack stores no per-band variance and records no diffusivity, so the bands an acquisition "
                         "needs cannot be planned: pass K= to read a stated number of bands")
    from .compression import band_variances
    var = band_variances(K, T, D)
    return np.repeat(var[:, None], 3, axis=1), f"free bridge 2 D T^2 / (pi k)^2 at D = {float(D):.4g} m^2/s, T = {float(T):.4g} s"


def band_tail(G_eff, dt_wf, windows, var):
    """``(n_meas, K + 1)``: column ``j`` estimates the band error of keeping the lowest ``j`` bands -- half the phase variance of
    bands ``j .. K - 1`` under ``G_eff`` ``(n_meas, n_wf, n_c)`` (on its grid ``dt_wf``), summed over the walk's windows
    ``[(T, t0), ...]`` under the independent-phase model. ``var`` is ``(K, n_c)`` and column ``K`` is 0."""
    from .compression import band_projection
    G = np.asarray(G_eff, np.float64)
    K, n_c = var.shape[0], G.shape[2]
    out = np.zeros((G.shape[0], K + 1))
    for T, t0 in windows:
        W = band_projection(G, float(dt_wf), float(T), K, t0=t0)[:, 2:, :]
        per_band = GAMMA ** 2 * (W ** 2 * var[None, :, :n_c]).sum(axis=2)
        out[:, :K] += 0.5 * np.cumsum(per_band[:, ::-1], axis=1)[:, ::-1]
    return out


def waveform_band_need(G, dt, T, stored, diffusivity, tolerance, *, windows=None):
    """Return the fewest bands meeting the target and the per-measurement error estimate at the stored count.

    The free bridge's closed-form variance includes the tail to infinity. Search beyond storage for a
    diagnostic count, up to CONTINUOUS_BAND_CAP times the stored count, then report an infinite need.
    With multiple storage windows, sum their phase variances at each band depth.
    """
    from .compression import band_phase_variances

    count = stored
    cap = CONTINUOUS_BAND_CAP * max(stored, 1)
    while True:
        if windows is None:
            per_band, total = band_phase_variances(G, dt, T, count, diffusivity)
        else:
            per_band = np.zeros((len(G), count))
            total = np.zeros(len(G))
            for duration, start in windows:
                bands, variance = band_phase_variances(G, dt, duration, count, diffusivity, t0=start)
                per_band += bands
                total += variance
        kept = np.concatenate([np.zeros((per_band.shape[0], 1)), np.cumsum(per_band, axis=1)], axis=1)
        error = 0.5 * np.clip(total[:, None] - kept, 0.0, None)
        enough = np.flatnonzero(error.max(axis=0) <= tolerance)
        if enough.size:
            return int(enough[0]), error[:, stored]
        if count >= cap:
            return np.inf, error[:, stored]
        count = min(max(64, 2 * count), cap)


def mode_tail(gate, dt_wf, windows, K_f, var, B0, chi):
    """``(K_f + 1,)``: entry ``j`` estimates the field error of keeping the lowest ``j`` modes -- half the phase variance of modes
    ``j .. K_f - 1`` for the gate ``gate`` (on its grid ``dt_wf``) at the field ``B0`` and the susceptibility scale
    ``chi = |chi_iso| + |chi_aniso|``. ``var`` is the ``(K_f,)`` variance summed over the channels; windows as in
    :func:`band_tail`."""
    from .compression import cosine_projection
    g = np.asarray(gate, np.float64).reshape(1, -1, 1)
    out = np.zeros(K_f + 1)
    for T, t0 in windows:
        proj = cosine_projection(g, float(dt_wf), float(T), K_f, t0=t0)[0, :, 0]
        per_mode = (GAMMA * float(B0) * float(chi)) ** 2 * proj ** 2 * var[:K_f]
        out[:K_f] += 0.5 * np.cumsum(per_mode[::-1])[::-1]
    return out


def fewest(err, candidates, limit):
    """``(n, err[n])`` for the first of ``candidates`` (ascending counts) whose error is at most ``limit``; the last
    candidate, the whole stored set, when none is."""
    for n in candidates:
        if err[n] <= limit:
            return int(n), float(err[n])
    n = candidates[-1]
    return int(n), float(err[n])


@dataclass(frozen=True)
class ReadPlan:
    """What a replay of one acquisition reads of a pack, stated before it reads: ``K`` of the ``K_stored`` position bands
    and ``modes`` of the ``modes_stored`` field modes, their estimated truncation errors (signal units, the largest over
    the measurements) against ``limit = tol * floor``, where the variances came from, and the stored bytes of the
    position and field tensors read against all of them.

    ``bands_chosen`` / ``modes_chosen`` say whether the count is the plan's (``"planned"``) or the caller's
    (``"explicit"``, ``K=`` / ``modes=``); each count carries its estimate. ``modes_stored`` is 0 and ``modes``
    is 0 when the replay reads no field. The independent-phase estimates add, so :attr:`error` is the sum and can
    include an unstored tail. ``cutoff_error`` estimates the effect of omitting stored bands and modes per measurement.
    A full stored read with ``tol=None`` and no explicit count limits has zero cutoff error, represented by an empty
    tuple when the plan has no measurement grid."""
    K: int
    K_stored: int
    band_error: float
    band_variance: str
    bands_chosen: str
    modes: int
    modes_stored: int
    mode_error: float
    mode_variance: str
    modes_chosen: str
    tol: float
    floor: float
    bytes_read: int
    bytes_stored: int
    floor_source: str = FLOOR_CERTIFICATE         #: where :attr:`floor` came from (:func:`floor_of`)

    uncertified: str | None = None               #: advisory inherited from an admitted pack
    cutoff_error: tuple[float, ...] = ()
    estimator_note: str | None = None            #: why an automatic read took the plain mean where an average was possible in form
    position_source: str | None = None           #: which position source answered where the pack carries both the column and the bands ("bands"); None where the choice did not exist
    contact_taken_out: float | None = None       #: how much too bright the rounding of the stored contact made the signal, taken out (0.0: nothing was); None without a wall
    contact_error: float | None = None           #: what the storage of the contact and the walk's step may still cost the signal; None without a wall
    contact_step: str | None = None              #: said where the file does not settle the step of its walk and the longest is charged for

    @property
    def limit(self):
        """The target for the error estimate: ``tol`` times the floor."""
        return self.tol * self.floor

    @property
    def error(self):
        """The truncation error estimate of the read, equal to the sum of the band and mode estimates."""
        return self.band_error + self.mode_error

    def as_dict(self):
        out = dict(asdict(self), error=self.error, limit=self.limit)
        del out["cutoff_error"]  # Keep the summary schema for consumers of the scalar plan.
        for key in ("uncertified", "estimator_note", "position_source", "contact_taken_out", "contact_error", "contact_step"):   # stated only where there is one
            if out[key] is None:
                del out[key]
        return out

    def __str__(self):
        s = (f"K = {self.K}/{self.K_stored} bands ({self.bands_chosen}, error estimate {self.band_error:.2e}; variance {self.band_variance})")
        if self.modes_stored:
            s += f"; {self.modes}/{self.modes_stored} modes ({self.modes_chosen}, error estimate {self.mode_error:.2e}; variance {self.mode_variance})"
        s += f"; limit {self.limit:.2e} = {self.tol:g} x floor {self.floor:.2e} ({self.floor_source}); reads {self.bytes_read} of {self.bytes_stored} bytes"

        if self.uncertified is not None:
            s += f"; {self.uncertified}"
        if self.contact_error is not None:
            s += f"; the stored wall contact may cost {self.contact_error:.2e}, {self.contact_taken_out:.2e} of its rounding taken out"
        if self.contact_step is not None:
            s += f"; {self.contact_step}"
        return s


class Planned(np.ndarray):
    """An array that carries the :class:`ReadPlan` of the replay that made it as :attr:`plan`: a replay's signal, and the
    per-walker factors of :meth:`~dmipy_replay.replay.replay.ReplayPack.walker_signals`. It is an ``ndarray`` in every other
    respect; slicing, arithmetic and reductions keep the plan, and the array a plan-free reader makes has ``plan = None``."""
    plan = None
    estimator = None
    se = None  #: Walker sampling standard error, separate from the unstored phase estimate.
    unstored_phase_error = None  #: Per-measurement signal error estimate from phase beyond stored bands.
    cutoff_error = None  #: Per-measurement error estimate from omitting stored bands and modes.

    def __array_finalize__(self, obj):
        self.plan = getattr(obj, "plan", None)
        self.estimator = getattr(obj, "estimator", None)
        self.se = getattr(obj, "se", None)
        self.unstored_phase_error = getattr(obj, "unstored_phase_error", None)
        self.cutoff_error = getattr(obj, "cutoff_error", None)

    def __repr__(self):
        array = super().__repr__()
        if self.estimator is None:
            return array
        se = "None" if self.se is None else np.array2string(self.se, threshold=8)
        cutoff = "None" if self.cutoff_error is None else np.array2string(self.cutoff_error, threshold=8)
        phase = "None" if self.unstored_phase_error is None else np.array2string(self.unstored_phase_error, threshold=8)
        return (f"{array[:-1]}, estimator={self.estimator!r}, se={se}, cutoff_error={cutoff} (estimate), "
                f"unstored_phase_error={phase} (estimate))")

    def __getitem__(self, key):
        out = super().__getitem__(key)
        if isinstance(out, Planned):
            if self.se is not None and self.se.shape == self.shape:
                out.se = self.se[key]
            if self.unstored_phase_error is not None and self.unstored_phase_error.shape == self.shape:
                out.unstored_phase_error = self.unstored_phase_error[key]
            if self.cutoff_error is not None and self.cutoff_error.shape == self.shape:
                out.cutoff_error = self.cutoff_error[key]
        return out

    def __reduce__(self):
        fn, args, state = super().__reduce__()
        return fn, args, (state, self.plan, self.estimator, self.se, self.cutoff_error, self.unstored_phase_error)

    def __setstate__(self, state):
        super().__setstate__(state[0])
        self.plan = state[1]
        if len(state) >= 4:
            self.estimator, self.se = state[2:4]
        if len(state) >= 5:
            self.cutoff_error = state[4]
        if len(state) >= 6:
            self.unstored_phase_error = state[5]


def planned(array, plan, *, estimator=None, se=None, cutoff_error=None, unstored_phase_error=None):
    """``array`` as a :class:`Planned` carrying ``plan`` (no copy)."""
    out = np.asarray(array).view(Planned)
    out.plan = plan
    out.estimator = estimator
    out.se = se
    out.unstored_phase_error = unstored_phase_error
    if cutoff_error is None and estimator is not None and isinstance(plan, ReadPlan):
        cutoff_error = np.asarray(plan.cutoff_error) if plan.cutoff_error else np.zeros(out.shape)
    out.cutoff_error = cutoff_error
    return out


# ------------------------------------------------------------------ the bytes a plan reads
_RANGE = r"_b(\d+)(?:u\d+)?$"


def planned_bytes(table, meta, K, modes, *, position_axes=None):
    """``(read, stored)``: the stored bytes of the position and field tensors a read of ``K`` bands and ``modes`` modes
    touches, and of all of them. ``table`` maps a tensor name to ``(shape, itemsize)``. A band range or mode range is
    read whole when it holds a band or mode of the prefix; a tensor of one piece (the float container's ``pos_x``, an
    unbanded field tensor) is read whole. A tuple of ``position_axes`` restricts the position tensors read, with an
    empty tuple for a read without position data."""
    import re
    from .compression import POSITION_AXES
    from .replay import _stored_channel

    axes = POSITION_AXES if position_axes is None else tuple(POSITION_AXES[i] for i in position_axes)
    cx = meta.get("compression") or {}
    container = cx.get("container")
    one_step = isinstance(container, dict)
    band_ranges = dict(zip(("pos_x", "pos_y", "pos_z"), container["ranges"])) if isinstance(container, dict) else {}
    band_starts = [] if one_step else [int(r["bands"][0]) for r in container or []]
    field = _stored_channel(cx.get("channels") or {}, "susc_field_basis") or {}
    mode_starts = [int(r["modes"][0]) for r in field.get("container") or []]
    read = stored = 0
    for name, (shape, itemsize) in table.items():
        base = name.split("/")[-1]
        n = int(np.prod(shape, dtype=np.int64)) * int(itemsize)
        m = re.search(_RANGE, base)
        if base.startswith("pos_") and base != "pos_band_scale":
            if m and one_step:
                band = band_ranges[base[:m.start()]][int(m.group(1))]
                if band["bits"] == 0:
                    continue
                keep = band["bands"][0] < K
            else:
                keep = True if not m else int(m.group(1)) < len(band_starts) and band_starts[int(m.group(1))] < K
            if position_axes is not None:
                keep = keep and base.startswith(axes)
        elif base.startswith("susc_path_dct"):
            keep = True if not m else int(m.group(1)) < len(mode_starts) and mode_starts[int(m.group(1))] < modes
            if modes == 0:
                keep = False
        elif base in ("pos_band_scale", "susc_path_scale"):
            keep = bool(axes) if base == "pos_band_scale" else modes > 0
            if one_step and base == "pos_band_scale":
                n = np.dtype(np.float64).itemsize  # the shared step stored in the file
        else:
            continue
        stored += n
        read += n if keep else 0
    return read, stored
