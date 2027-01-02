"""The one acquisition object: what the scanner does from t = 0 to the echo.

A :class:`ScannerSequence` is the gradient the scanner plays, the pulses it fires, the budget it was built to
and the samples it reads -- and nothing about tissue, walkers or packs. Everything a consumer once asked of
three containers is one field or one derivation here:

* ``G`` -- the PHYSICAL gradient ``(n_meas, n_t, 3)`` in T/m on ``dt``; a spin echo's lobes share a sign.
  :attr:`G_eff` is the effective gradient the phase integral walks, ``G`` through :attr:`effective_gate` (the
  coherence sign times the transverse gate, RPK.md 6.6), derived.
* ``gate`` -- a pathway's signed phase weights in [-1, 1], paired with ``transverse_gate`` (1 for T2, 0 for T1)
  in place of an RF schedule. With both gates, ``G`` is the physical gradient and the phase weight folds it.
  A lone binary signed gate takes an already signed gradient and masks its stored steps.
* ``rf`` -- the :class:`~dmipy_replay.acquisition.rf.RFSchedule`. :attr:`chi_perp`, :attr:`TM`,
  :attr:`stimulated_echo`, :attr:`echoes` and :attr:`refocus_gap` are derived from it and ``G``.
* ``scanner`` -- the optional scanner name supplied for walk planning.
* ``readout`` -- the sample indices read; :attr:`echo_idx` is the last. Defaults to the grid's last sample (the
  grid ends at the readout), or to every echo of a multi-echo train. A stated readout can select those echoes.
* ``timing`` -- the :class:`~dmipy_replay.acquisition.timing.SequenceTiming` budget, when built to one.
* ``encoding`` -- the per-measurement :class:`Encoding` an analytical layer reads (b, directions, delta, ...).
* ``crusher`` -- a DECLARED voxel-scale winding over windows, for a spoiler the waveform does not play in ``G``
  (a split readout's, a train's crusher pair); a spoiler that IS played in ``G`` is not declared, its winding
  following from the waveform and the prescription (:meth:`ScannerSequence.voxel_factor`).
* ``voxel_scale`` -- who carries the voxel-scale winding of an encoding that leaves a net moment at the readout:
  ``"derived"`` (the default) from the waveform and the prescription; ``"declared"`` elsewhere -- by a
  ``crusher``, or by the coherence orders of a pathway sum, whose gated waveforms carry a pathway's MICROSCOPIC
  gradient alone (:func:`dmipy_replay.replay.pathways.train_response`); or ``"substrate"`` -- no voxel is claimed
  at all, and the response is the substrate's own to that gradient, which is what a probe of a pack's response
  function or of its expansion measures and what NO image is made of. :attr:`ScannerSequence.voxel_declared`
  is the one reading of the last two.
* ``prescription`` -- optionally, where in the bore and on what voxels (:class:`~dmipy_replay.acquisition.prescription.Prescription`):
  the acquisition in space, as the rest of the object is the acquisition in time. One thing is derived from
  it: for an encoding that leaves a net moment at the readout, the voxel's extent is what that winding is
  averaged over (:meth:`ScannerSequence.voxel_factor`, dmipy-replay#375).
* ``background_gradient`` -- optionally, how much of ``G`` is the MAGNET's rather than the builder's: the
  constant a non-uniform static field contributes at this position (:meth:`ScannerSequence.with_background_gradient`).
  It is already folded into ``G``, so every derived quantity carries it; it is recorded separately because a
  builder's guarantees are about what the builder laid out, which is :attr:`ScannerSequence.designed_gradient`.
* ``concomitant`` -- optionally, the position and static field at which the gradient coils' own Maxwell term
  was evaluated (:meth:`ScannerSequence.with_concomitant`); like the background, already folded into ``G``.
* ``imposed_gradient`` -- what those two transforms added, ``(n_meas, n_t, 3)``: the part of ``G`` no builder
  designed. ``designed_gradient`` is ``G`` minus this and minus the readout.
* ``readout_window`` -- optionally, ``(t0, t1)`` in seconds: the span over which the coils' gradient is the
  READOUT's, played to read the echo rather than to encode (:meth:`ScannerSequence.with_readout_window`). A
  timing budget's dead windows constrain ENCODING, so a readout gradient inside the budget's readout window is
  what a scanner plays and is accepted; a gradient on a finite pulse is refused whoever placed it. The extent
  is declared, never inferred from the ADC: a diffusion lobe still ramping down when the ADC opens is not a
  readout (dmipy-replay#374). Balanced about the echo, a readout leaves no net moment there; what it leaves at any
  other sample is the imaging kernel, outside a pack (dmipy-replay#375).

The scalar engine, the b integrals and the pack's replay read ``G_eff``; the vector-Bloch routes read ``G`` and
apply ``rf`` themselves. A :class:`Protocol` is a tuple of these -- one echo time each -- for a multi-TE scheme.
"""
from dataclasses import dataclass, field, fields, replace

import numpy as np

from dmipy_analytic.constants import GAMMA
from .prescription import Prescription
from .rf import RFSchedule
from .timing import SequenceTiming

__all__ = ["Encoding", "ScannerSequence", "Protocol", "Prescription", "ECHO_TOL", "concomitant_terms"]

#: samples: the rounding freedom of placing a pulse at a lobe midpoint
ECHO_TOL = 2

#: relative net gradient moment |q(TE)| / max|q| above which an echo is not refocused
REFOCUS_ATOL = 1e-3


def concomitant_terms(G, position_m, B0_T, b0_axis=(0.0, 0.0, 1.0)):
    """``(gc, Bc)``: the gradient coils' concomitant (Maxwell) field at ``position_m`` while they play ``G``, exactly
    -- the extra encoding gradient ``gc`` (T/m, ``(..., 3)``) and the field's value ``Bc`` (T, ``(...)``).

    ``G`` is the coils' own gradient (``(..., 3)``, T/m) and ``position_m`` a displacement from isocentre
    (``(..., 3)``, m), broadcast against each other and both in one frame, in which the static field ``B0_T`` points
    along ``b0_axis``. For B0 along that frame's third axis and the symmetric transverse sharing the ideal linear coil
    makes ``B_n = G . r`` along the field and ``B_x = Gx z - Gz x / 2``, ``B_y = Gy z - Gz y / 2`` across it; a spin
    precesses at ``|B| = sqrt((B0 + B_n)^2 + B_x^2 + B_y^2)``, so ``Bc = |B| - B0 - B_n`` and
    ``gc = grad |B| - grad B_n = [(B0 + B_n) G + B_x grad B_x + B_y grad B_y] / |B| - G``. Any other ``b0_axis`` is
    evaluated in the magnet's frame and turned back. A pointwise function of ``G``: whatever time course ``G`` has,
    ``gc`` follows it sample by sample (:meth:`ScannerSequence.with_concomitant` is this along a waveform)."""
    n = np.asarray(b0_axis, dtype=np.float64).ravel()
    if n.shape != (3,) or not np.isfinite(n).all() or np.linalg.norm(n) == 0.0:
        raise ValueError(f"b0_axis is the field's direction in this frame, a non-zero 3-vector; got {b0_axis!r}")
    n = n / np.linalg.norm(n)
    B0 = float(B0_T)
    if B0 <= 0.0:
        raise ValueError(f"B0_T must be positive; got {B0}")
    G = np.asarray(G, dtype=np.float64)
    r = np.asarray(position_m, dtype=np.float64)
    Rm = None
    if abs(n[2]) < 1.0 - 1e-12:                          # work in the magnet's frame and come back
        e1 = np.cross(n, (1.0, 0.0, 0.0) if abs(n[0]) < 0.9 else (0.0, 1.0, 0.0))
        e1 /= np.linalg.norm(e1)
        Rm = np.stack([e1, np.cross(n, e1), n])          # rows: the magnet's axes in this frame
        G, r = G @ Rm.T, r @ Rm.T
    Gx, Gy, Gz = G[..., 0], G[..., 1], G[..., 2]
    x, y, z = r[..., 0], r[..., 1], r[..., 2]
    Bn = Gx * x + Gy * y + Gz * z
    Bx = Gx * z - 0.5 * Gz * x
    By = Gy * z - 0.5 * Gz * y
    mag = np.sqrt((B0 + Bn) ** 2 + Bx ** 2 + By ** 2)
    # grad|B| - grad B_n, with grad B_n = G, grad B_x = (-Gz/2, 0, Gx), grad B_y = (0, -Gz/2, Gy)
    w = (B0 + Bn) / mag - 1.0                                              # the coefficient of grad B_n
    gc = np.stack([w * Gx - 0.5 * Gz * Bx / mag,
                   w * Gy - 0.5 * Gz * By / mag,
                   w * Gz + (Gx * Bx + Gy * By) / mag], axis=-1)
    if Rm is not None:
        gc = gc @ Rm
    return gc, mag - B0 - Bn


@dataclass(frozen=True)
class Encoding:
    """The per-measurement encoding an analytical layer reads: what the gradient means, not what it is.

    ``bvalues`` (s/m^2), ``gradient_directions`` (unit vectors), ``TE`` (s) per measurement; ``qvalues`` (1/m), on a
    built sequence the largest ``|q(t)|`` its effective gradient reaches along the measurement's direction (a pulsed
    pair's lobe area, one lobe's of an oscillating train, a quarter period's of a cosine, as built), on
    :func:`~dmipy_replay.sequences.builders.from_waveform` the square PGSE's at the stated b and declared timings;
    ``gradient_strengths``, ``delta``, ``Delta`` where the family defines them; the family's own parameters
    (``oscillation_frequency`` ... ``cpmg_n_echoes``); and ``minimum_te`` / ``te_auto``, the echo time floor
    the gradient schedule sets (in continuous time) and whether ``TE`` was left to it; a ``TE`` left to a builder at a
    finite slew is that floor extended by the fewest whole steps of its grid at which every block fits whole.

    For a pulsed pair, ``delta`` is the first lobe's half-amplitude width and ``Delta`` the separation of the two
    half-amplitude onsets, in seconds per measurement. ``delta_built`` and ``Delta_built`` carry the same
    values for pair builders. A row with no pair has undefined timings (NaN). OGSE measures its
    block separation at the first lobe's half-amplitude onset in each block. Declared timings
    and their differences from the build are available in ``ScannerSequence.build_record``.
    """
    bvalues: np.ndarray
    gradient_directions: np.ndarray
    TE: np.ndarray = None
    qvalues: np.ndarray = None
    gradient_strengths: np.ndarray = None
    delta: np.ndarray = None
    Delta: np.ndarray = None
    delta_built: np.ndarray = None
    Delta_built: np.ndarray = None
    minimum_te: float = None
    te_auto: bool = False
    tau_perp_SE: np.ndarray = None
    ste_flip_angles: tuple = None
    ramp_time: np.ndarray = None
    oscillation_frequency: np.ndarray = None
    gradient_rise_time: np.ndarray = None
    n_oscillation_cycles: np.ndarray = None
    gradient_duration: np.ndarray = None
    cpmg_n_echoes: int = None
    cpmg_TE: float = None
    cpmg_beta_deg: float = None
    cpmg_refocus_axis_deg: float = None
    splice_n_echoes: int = None
    splice_TE_echo: float = None
    splice_TE_prep: float = None
    splice_beta_deg: float = None
    splice_refocus_axis_deg: float = None
    n_t_per_echo: int = None
    refocused: bool = None

    def __post_init__(self):
        object.__setattr__(self, "bvalues", np.asarray(self.bvalues, dtype=np.float64))
        object.__setattr__(self, "gradient_directions", np.asarray(self.gradient_directions, dtype=np.float64))
        for k in ("TE", "qvalues", "gradient_strengths", "delta", "Delta", "delta_built", "Delta_built", "tau_perp_SE", "ramp_time",
                  "oscillation_frequency", "gradient_rise_time", "n_oscillation_cycles", "gradient_duration"):
            v = getattr(self, k)
            if v is not None:
                object.__setattr__(self, k, np.asarray(v, dtype=np.float64))

    @property
    def number_of_measurements(self):
        return int(self.gradient_directions.shape[0])


#: The :class:`Encoding` fields that carry one value per measurement (the rest are the family's scalars).
ENCODING_PER_MEASUREMENT = ("bvalues", "gradient_directions", "TE", "qvalues", "gradient_strengths", "delta",
                            "Delta", "delta_built", "Delta_built", "tau_perp_SE", "ramp_time",
                            "oscillation_frequency", "gradient_rise_time", "n_oscillation_cycles",
                            "gradient_duration")


def _select_encoding(enc, rows, n):
    """The :class:`Encoding` restricted to the measurement ``rows``: its per-measurement fields sliced, its
    scalars unchanged (:meth:`ScannerSequence.select`)."""
    kw = {}
    for name in ENCODING_PER_MEASUREMENT:
        v = getattr(enc, name)
        if v is not None and np.ndim(v) >= 1 and np.shape(v)[0] == n:
            kw[name] = np.asarray(v)[rows]
    return replace(enc, **kw)


@dataclass(frozen=True, eq=False)
class ScannerSequence:
    """What the scanner does from t = 0 to the echo. See the module docstring for the fields."""
    G: np.ndarray
    dt: float
    rf: RFSchedule = None
    readout: tuple = None
    timing: SequenceTiming | None = None
    encoding: Encoding = None
    crusher: dict = None
    family: str = "waveform"
    notes: str = ""
    build_spec: tuple = None
    prescription: Prescription = None
    voxel_scale: str = "derived"
    readout_window: tuple = None
    split_echo: bool = False
    background_gradient: tuple = None
    concomitant: dict = None
    gradient_nonlinearity: tuple = None
    imposed_gradient: np.ndarray = None
    gate: np.ndarray = None
    build_record: dict = None
    transverse_gate: np.ndarray | None = None
    scanner: str | None = None

    def __getstate__(self) -> dict[str, object]:
        """Omit optional fields added since the original pickle state."""
        state = self.__dict__.copy()
        if self.transverse_gate is None:
            state.pop("transverse_gate", None)
        if self.scanner is None:
            state.pop("scanner", None)
        return state

    def __post_init__(self):
        _set = lambda k, v: object.__setattr__(self, k, v)
        if self.scanner is not None and (not isinstance(self.scanner, str) or not self.scanner.strip()):
            raise ValueError(f"scanner: expected a name, got {self.scanner!r}")
        if self.prescription is not None and not isinstance(self.prescription, Prescription):
            raise TypeError(f"prescription is a Prescription; got {type(self.prescription).__name__}")
        if self.readout_window is not None:
            rw = tuple(float(v) for v in self.readout_window)
            if len(rw) != 2 or not rw[0] < rw[1]:
                raise ValueError(f"readout_window is (t0, t1) in seconds with t0 < t1; got {self.readout_window!r}")
            _set("readout_window", rw)
        if self.voxel_scale not in ("derived", "declared", "substrate"):
            raise ValueError(f"voxel_scale is 'derived' (from the waveform and the prescription), 'declared' "
                             f"(carried by a crusher or by a pathway sum's coherence orders) or 'substrate' (the "
                             f"substrate's own response, no voxel claimed); got {self.voxel_scale!r}")
        G = np.asarray(self.G, dtype=np.float32)
        if G.ndim == 2:
            G = G[None]
        if G.ndim != 3 or G.shape[2] != 3:
            raise ValueError(f"G must be (n_meas, n_t, 3), got {G.shape}")
        _set("G", G); _set("dt", float(self.dt)); _set("rf", RFSchedule(self.rf))
        if self.imposed_gradient is not None:
            imp = np.asarray(self.imposed_gradient, dtype=np.float32)
            if imp.shape != G.shape:
                raise ValueError(f"imposed_gradient must match G {G.shape}; got {imp.shape}")
            _set("imposed_gradient", imp)
        if self.background_gradient is not None:
            bg = np.asarray(self.background_gradient, dtype=np.float64).reshape(-1, 3)
            if bg.shape[0] not in (1, G.shape[0]):
                raise ValueError(f"background_gradient is one vector or one per measurement "
                                 f"({G.shape[0]}); got {bg.shape}")
            _set("background_gradient", tuple(tuple(float(v) for v in row) for row in bg))
        n_t = G.shape[1]
        chi, TM, ste, echo_times = self.rf.coherence(n_t, self.dt)
        transverse = self.rf.transverse_gate(n_t, self.dt)
        echo_samples = np.rint(np.asarray(echo_times) / self.dt).astype(int)
        idx = tuple(int(i) for i in np.clip(echo_samples, 0, n_t - 1))
        if self.readout is None:                       # the grid ends at the readout; a train reads every echo
            ro = idx if len(idx) >= 2 else (n_t - 1,)
        else:
            ro = tuple(int(i) for i in (self.readout if np.ndim(self.readout) else (self.readout,)))
        if not ro or any(i < 0 or i >= n_t for i in ro):
            raise ValueError(f"readout samples {ro} must lie in [0, {n_t})")
        if self.split_echo:
            # A split-echo family reads TWO echoes per refocusing interval, a quarter of an interval either
            # side of where the schedule refocuses -- so each pair straddles its own echo.
            if not idx or len(ro) != 2 * (len(idx) - 1):
                raise ValueError(f"a split-echo family reads two echoes per refocusing interval: expected "
                                 f"{2 * (len(idx) - 1)} readout samples, got {len(ro)}")
            mids = [0.5 * (ro[2 * k] + ro[2 * k + 1]) for k in range(len(idx) - 1)]
            if max(abs(m - i) for m, i in zip(mids, idx[1:])) > ECHO_TOL:
                raise ValueError(f"the split pairs are centred at {mids} but the schedule forms its echoes "
                                 f"at {list(idx[1:])}: each pair must straddle its own echo")
        elif self.readout is not None and (idx or self.rf.n_refocusing):
            # Match in acquisition order, using each real echo at most once.
            candidates = iter(echo_samples)
            if not all(any(abs(r - i) <= ECHO_TOL for i in candidates) for r in ro):
                raise ValueError(f"readout {list(ro)} disagrees with the schedule's echoes {echo_samples.tolist()}")
        elif len(idx) == 1 and abs(ro[-1] - idx[0]) > ECHO_TOL:
            raise ValueError(f"the readout is at sample {ro[-1]} but the RF schedule forms its echo at sample {idx[0]}")
        _set("readout", ro)
        _set("_schedule_echo_idx", idx)
        if self.transverse_gate is not None and self.gate is None:
            raise ValueError("transverse_gate requires a signed phase gate")
        if self.gate is not None:
            gate = np.asarray(self.gate, dtype=np.float32 if self.transverse_gate is None else np.float64).reshape(-1)
            if gate.size != n_t or not np.all((-1.0 <= gate) & (gate <= 1.0)):
                raise ValueError(f"gate is one phase weight per sample of the waveform's grid ({n_t}), between -1 and 1")
            if self.transverse_gate is None and not np.all(np.isin(gate, (-1.0, 0.0, 1.0))):
                raise ValueError(f"gate is one coherence sign per sample of the waveform's grid ({n_t}), each -1, 0 or 1")
            if len(self.rf):
                raise ValueError("a pathway-gated waveform carries its pathway's sign in place of an RF schedule; give one or the other")
            _set("gate", gate.astype(np.float32))
            if self.transverse_gate is None:
                transverse = np.abs(self.gate)
            else:
                transverse = np.asarray(self.transverse_gate).reshape(-1)
                if transverse.size != n_t or not np.all(np.isin(transverse, (0.0, 1.0))):
                    raise ValueError(f"transverse_gate is one value per sample of the waveform's grid ({n_t}), each 0 or 1")
                if np.any(gate[transverse == 0] != 0):
                    raise ValueError("gate must be zero where transverse_gate marks storage")
                transverse = transverse.astype(np.float32)
                _set("transverse_gate", transverse)
            chi = transverse
            stored_steps = int(np.count_nonzero(transverse[:-1] == 0.0))
            TM = stored_steps * self.dt if stored_steps else None
        _set("_chi", None if np.all(chi == 1) else chi)
        _set("_transverse", None if np.all(transverse == 1) else transverse)
        _set("_TM", TM); _set("_ste", bool(ste)); _set("_echoes", tuple(echo_times))
        if self.encoding is not None and self.encoding.number_of_measurements != G.shape[0]:
            raise ValueError(f"encoding has {self.encoding.number_of_measurements} measurements, G has {G.shape[0]}")

    # ── shape ──────────────────────────────────────────────────────────────────────────────────────
    @property
    def n_meas(self):
        return int(self.G.shape[0])

    @property
    def n_t(self):
        return int(self.G.shape[1])

    @property
    def number_of_measurements(self):
        return self.n_meas

    @property
    def T(self):
        """The span of the grid (s), including time before the excitation centre."""
        return (self.n_t - 1) * self.dt

    @property
    def walk_duration(self) -> float:
        """Walk horizon in seconds, including the full grid when there is preparation."""
        if self.timing is not None and self.timing.t_prep > 0.0:
            return float(self.T)
        return float(max(self.readout) * self.dt)

    @property
    def echo_idx(self):
        """The sample the signal is read at: the last of :attr:`readout`."""
        return int(self.readout[-1])

    @property
    def echoes(self):
        """The echo times the schedule forms (s), in order."""
        return self._echoes

    # ── derived from G and rf ──────────────────────────────────────────────────────────────────────
    @property
    def effective_gate(self):
        """The gate every phase of the acquisition accrues through, ``(n_t,)`` float32: the coherence sign
        ``rf.step_sign(t)`` (RPK.md 6.6; a step that holds a refocusing pulse counts its time on each side, so
        the gate's integral is exact for any number of samples) times the schedule's transverse gate
        (:meth:`~dmipy_replay.acquisition.rf.RFSchedule.transverse_gate`: 1 transverse, 0 stored, every pulse acting
        at its centre). It is zero while the magnetisation is stored along B0, where nothing played or imposed adds
        phase (a magnet's own gradient, a gradient's Maxwell field or a tissue's susceptibility field, through a
        stimulated echo's mixing time). :attr:`G_eff`, the Maxwell field's order-0 phase (:meth:`with_concomitant`)
        the replay's field tier (:func:`~dmipy_replay.replay._replay_kernel.field_gate`) and a uniform off-resonance
        (:meth:`~dmipy_replay.acquisition.rf.RFSchedule.gate_integral`) all accrue through it.
        Binary across a finite pulse too, where :attr:`chi_perp` is the transverse fraction relaxation reads: a
        field is on through a pulse, and to first order a symmetric pulse acts on its phase at its centre.
        For a waveform with both pathway gates, this is its explicit signed phase gate."""
        if self.transverse_gate is not None:
            return self.gate
        s = self.rf.step_sign(np.arange(self.n_t) * self.dt)
        if self._transverse is not None:
            s = s * np.asarray(self._transverse, np.float32)
        return s

    @property
    def gate_signs(self):
        """The :attr:`effective_gate` read as one sign per sample, ``(n_t,)`` of +1, -1 or 0: a pulse acts AT the sample
        that follows it (:meth:`~dmipy_replay.acquisition.rf.RFSchedule.sign`), with no share of a step. For a reader
        that sorts a span of time by the sign it holds -- a segment of one sign, the sign a plateau is played at --
        rather than integrating through it."""
        s = self.rf.sign(np.arange(self.n_t) * self.dt)
        transverse = getattr(self, "_transverse")
        if transverse is not None:
            s = s * np.asarray(transverse, np.float32)
        return s

    @property
    def G_eff(self):
        """The EFFECTIVE gradient the phase integral walks: ``G`` through :attr:`effective_gate`. Derived, never
        stored. ``(n_meas, n_t, 3)`` float32."""
        return self.G * self.effective_gate[None, :, None]

    @property
    def chi_perp(self):
        """The transverse-coherence mask over the grid, or ``None`` when transverse throughout (a spin echo);
        a float profile across any finite pulse (:meth:`RFSchedule.coherence`)."""
        return self._chi

    @property
    def TM(self):
        """The longitudinal-storage (mixing) time of a stimulated echo (s), or ``None``."""
        return self._TM

    @property
    def stimulated_echo(self):
        """Whether the readout is a stimulated echo (the schedule stores and recalls)."""
        return self._ste

    @property
    def refocus_gap(self):
        """The gradient-free span around the first 180, the shortest over measurements (s): what a finite
        refocusing pulse (and its crushers) can occupy without lengthening the echo. ``None`` without a 180;
        0 when the gradient is on at the pulse (Carr-Purcell)."""
        t180 = self.rf.refocus_time
        if t180 is None:
            return None
        k = int(np.clip(round(t180 / self.dt), 0, self.n_t - 1))
        gaps = []
        for m in range(self.n_meas):
            on = np.abs(self.G[m]).sum(1) > 0.0
            if on[k]:
                return 0.0
            lo = k
            while lo > 0 and not on[lo - 1]:
                lo -= 1
            hi = k
            while hi < on.shape[0] - 1 and not on[hi + 1]:
                hi += 1
            gaps.append((hi - lo + 1) * self.dt)
        return float(min(gaps))

    def b(self):
        """The b-value of each measurement (s/m^2) at the last stated readout."""
        from .waveforms import b_from_gradient                  # the integrals live beside the builders
        return b_from_gradient(self.G_eff[:, :self.echo_idx + 1], self.dt)

    def btensor(self):
        """b-tensor per measurement, ``(n_meas, 3, 3)``, at the last stated readout."""
        from .waveforms import btensor_from_gradient
        return btensor_from_gradient(self.G_eff[:, :self.echo_idx + 1], self.dt)

    def _moment_at_readout(self, G):
        """``(q_echo, qmax)`` of an effective gradient ``G`` ``(n_meas, n_t, 3)``: the net moment at the readout,
        ``(n_meas, 3)``, and the largest moment reached, ``(n_meas,)``. ``q`` at sample ``i`` is what the walk
        has accumulated by then: ``G[k]`` acts over ``[k dt, (k + 1) dt)``, so the samples before ``i`` count
        and the one at the readout does not."""
        q = np.cumsum(np.asarray(G, dtype=np.float64) * self.dt, axis=1)
        qmax = np.max(np.abs(q), axis=(1, 2))
        q_echo = q[:, self.echo_idx - 1, :] if self.echo_idx > 0 else np.zeros_like(q[:, 0, :])
        return q_echo, qmax

    @staticmethod
    def _relative_residual(q_echo, qmax):
        res = np.where(qmax > 0, np.max(np.abs(q_echo), axis=1) / np.where(qmax > 0, qmax, 1.0), 0.0)
        return float(np.max(res))

    @property
    def refocusing_residual(self):
        """max over measurements of the relative net gradient moment |q(TE)| / max|q| of the effective gradient,
        the magnet's own included (:meth:`_moment_at_readout`)."""
        return self._relative_residual(*self._moment_at_readout(self.G_eff))

    @property
    def _imposed_sample(self):
        """One sample's worth of the imposed gradient per change of the :attr:`effective_gate`, ``(n_meas,)`` in
        T s/m: the moment this grid cannot resolve. A pulse between two samples -- a 180, or a stimulated echo's
        store and recall -- leaves a magnet's constant gradient one sample out of balance in the effective integral
        at each change it makes to the gate, which is the grid's rounding and not a winding. A refocusing pulse inside a
        step is counted once, as a change of :attr:`gate_signs`, though that step now holds both sides."""
        if self.imposed_gradient is None:
            return np.zeros(self.n_meas)
        edges = max(1, int(np.count_nonzero(np.diff(self.gate_signs))))
        return edges * float(self.dt) * np.max(np.abs(np.asarray(self.imposed_gradient, dtype=np.float64)), axis=(1, 2))

    @property
    def net_moment(self):
        """``gamma q`` at the readout, ``(n_meas, 3)`` in rad/m: the winding per metre the effective gradient
        leaves at the echo, read as :attr:`refocusing_residual` reads it. Zero for a refocused encoding. For
        anything else it is the part of the encoding a micron-scale substrate cannot carry -- a winding of
        ``L |k| / 2 pi`` turns across a voxel of edge ``L`` -- which is what :meth:`voxel_factor` averages
        over (dmipy-replay#375)."""
        G_eff = np.asarray(self.G_eff, dtype=np.float64)
        q = np.cumsum(G_eff * self.dt, axis=1)
        q_echo = q[:, self.echo_idx - 1, :] if self.echo_idx > 0 else np.zeros_like(q[:, 0, :])
        return GAMMA * q_echo

    @property
    def unbalanced(self):
        """Whether the effective gradient -- the magnet's own included -- leaves a net moment at the readout
        beyond what the grid can resolve: ``REFOCUS_ATOL`` of the largest moment reached, plus one sample of
        the imposed gradient (:attr:`_imposed_sample`). This is the reading a replay takes to decide whether
        the voxel enters; :meth:`validate` reads the played gradient's residual, which is the builder's."""
        if float(np.abs(self.G).max()) == 0.0:
            return False
        q_echo, qmax = self._moment_at_readout(self.G_eff)
        return bool(np.any(np.max(np.abs(q_echo), axis=1) > REFOCUS_ATOL * qmax + self._imposed_sample))

    def wound_between_pulses(self, rf):
        """``(n_meas, n_pulses + 1, 3)`` in rad/m: the winding the played gradient leaves over each interval between the pulses
        of ``rf``, from the start to the first pulse and from the last one to the readout included. A train that keeps several
        coherence pathways is wound by each of them, whatever they add up to at the readout. Zero where the grid cannot tell
        the interval's moment from zero (as :attr:`unbalanced` reads it)."""
        G, end = np.asarray(self.G, dtype=np.float64), self.echo_idx
        q = np.concatenate([np.zeros_like(G[:, :1]), np.cumsum(G[:, :end] * self.dt, axis=1)], axis=1)
        at = np.clip([0.0, *(e.t_s / self.dt for e in rf), end], 0.0, end)
        low = np.minimum(at.astype(int), max(end - 1, 0))
        moment = np.diff(q[:, low] + (at - low)[None, :, None] * (q[:, np.minimum(low + 1, end)] - q[:, low]), axis=1)
        floor = REFOCUS_ATOL * np.max(np.abs(q), axis=(1, 2)) + self._imposed_sample
        return GAMMA * np.where(np.abs(moment) > floor[:, None, None], moment, 0.0)

    @property
    def voxel_declared(self):
        """Whether the voxel-scale winding is carried outside the contraction -- a declared ``crusher``, or
        ``voxel_scale="declared"`` -- so that :meth:`voxel_factor` is 1 and the vector-Bloch route places no
        walker in the voxel; the crusher or the coherence orders do that."""
        return self.crusher is not None or self.voxel_scale in ("declared", "substrate")

    def voxel_factor(self):
        """``(n_meas,)``: what the voxel's extent multiplies the substrate's signal by at the readout.

        Position enters a walker's phase linearly -- ``phi = r_v . k + gamma int G . u dt``, with ``r_v`` the
        walker's place in the voxel and ``u`` its own micron-scale excursion -- so the voxel's signal is the
        substrate's times the voxel's average of ``exp(i r_v . k)``: for a box of edges ``L`` that is
        ``prod_i sinc(k_i L_i / 2)`` with ``k`` the :attr:`net_moment` (dmipy-replay#375). Exactly 1 for a
        refocused encoding, whatever the voxel. For an unbalanced one this IS the spoiler, derived from the
        waveform and the prescription rather than declared as a number of turns.

        REFUSED without a prescription. The un-crushed substrate signal is not an approximation of the
        crushed one but a different number, tens of times larger for a spoiler of a few turns, and a voxel
        size that was never stated cannot be guessed. The scalar routes apply this factor to the ensemble,
        the pose expansion to each measurement's coefficients, and the vector-Bloch route puts each walker at
        its own drawn place in the voxel (:meth:`~dmipy_replay.replay.ReplayPack.replay_bloch`): the same average,
        taken analytically where the ensemble is formed and per walker where walkers are propagated. Exactly
        1 as well when the winding is :attr:`voxel_declared` -- a crusher, or a pathway sum's orders.
        """
        if self.voxel_declared or not self.unbalanced:
            return np.ones(self.n_meas)
        k = self.net_moment
        self._require_voxel(k, "the effective gradient leaves a net moment at the readout")
        L = np.asarray(self.prescription.voxel_size_m, dtype=np.float64)
        return np.prod(np.sinc(k * L[None, :] / (2.0 * np.pi)), axis=1)

    def _require_voxel(self, k, what):
        """Raise where the winding ``k`` (rad/m) needs the voxel's extent and none is stated; ``what`` says where it stands."""
        if self.prescription is None:
            k_max = float(np.abs(k).max())
            raise ValueError(
                f"{what} ({k_max:.3g} rad/m, "
                f"{k_max * 1e-3 / (2.0 * np.pi):.2f} turns per millimetre) and no voxel size is declared. A pack's "
                f"substrate is microns across and cannot wind that geometrically; the voxel can, and the voxel's "
                f"signal is the substrate's times its average of exp(i k . r), which needs the voxel's extent. "
                f"Give with_prescription(Prescription(voxel_size_m=..., matrix=...)), or balance the encoding")

    # ── validity ───────────────────────────────────────────────────────────────────────────────────
    def validate(self):
        """What every builder guarantees: the gradient is OFF across every finite pulse (a hard pulse occupies an
        instant and constrains nothing -- a constant gradient through an ideal 180 train is Carr-Purcell), off
        in the lead-in and the readout tail before every readout sample of the budget it was built to, and the
        effective gradient refocuses at the echo. Raises naming the failure; returns ``self``."""
        t = np.arange(self.n_t) * self.dt
        # what the coils play is the encoding plus the readout, less the magnet's own; the two checks below read
        # different parts of it, and both to float32's rounding rather than to zero, since G, the imposed part
        # and the readout are stored in float32 and their difference cancels inexactly
        played = np.asarray(self.played_gradient, dtype=np.float64)
        designed = np.asarray(self.designed_gradient, dtype=np.float64)
        floor = 1e-6 * max(float(np.abs(np.asarray(self.G)).max()), 1e-30)
        for e in self.rf:
            if e.duration_s > 0.0:
                t0, t1 = e.window
                # A sample's step is [t, t + dt) (the engine's rule). The violation is OVERLAP of that step
                # with the pulse's OPEN window (t0, t1) by a positive amount -- not containment (a step that
                # starts inside the window and runs past it is still on during part of the pulse, even though
                # the whole step is not contained) and not the single instant `t` (which flagged a step merely
                # TOUCHING an edge -- a block placed to start the instant a window ends, dmipy-replay#584 -- as a
                # violation, when it sits entirely on the far side of it). `eps` makes an exact touch read as
                # touching rather than as overlap, so both directions agree with the markers that intentionally
                # place a block flush against a pulse's edge.
                eps = 1e-9 * self.dt
                inside = (t < t1 - eps) & (t + self.dt > t0 + eps)
                if np.any(np.abs(played[:, inside, :]) > floor):
                    raise ValueError(f"the gradient is on during the {e.flip_deg:g} pulse at {e.t_s*1e3:.3f} ms "
                                     f"(window {t0*1e3:.3f}-{t1*1e3:.3f} ms): a finite pulse needs zero gradient, "
                                     f"whether the encoding's or a readout's")
        if self.timing is not None:                    # the budget's dead times: the lead-in and the readout tails
            elapsed = self.timing.echo_elapsed(self.T)
            if elapsed < self.timing.min_TE() - 1e-9:
                raise ValueError(f"TE = {elapsed*1e3:.3f} ms is below min_TE = {self.timing.min_TE()*1e3:.3f} ms of the "
                                 f"timing budget: an encoding window would vanish")
            windows = [(0.0, self.timing.t_lead, "lead-in")]
            windows += [(i * self.dt - self.timing.t_readout_pre_echo, i * self.dt, "readout") for i in self.readout]
            # Same rule as the pulse-window check above: a sample's step is [t, t + dt), and the violation is
            # OVERLAP of that step with the dead window's OPEN interval (t0, t1) -- a step that starts inside
            # the window and runs past it is still on during part of the dead time, a real violation, even
            # though containment of the whole step misses it (dmipy-replay#616, the straddling counterpart of
            # #613's fix above, for this looser budget-level check). `eps` makes an exact touch (a step placed
            # flush against the window's edge) read as touching rather than as overlap.
            eps = 1e-9 * self.dt
            for t0, t1, what in windows:
                inside = (t < t1 - eps) & (t + self.dt > t0 + eps)
                if np.any(np.abs(designed[:, inside, :]) > floor):
                    raise ValueError(f"the encoding gradient is on in the {what} window {t0*1e3:.3f}-{t1*1e3:.3f} ms "
                                     f"of the timing budget. A budget's dead windows constrain the ENCODING; a "
                                     f"readout gradient played there is accepted once its span is declared "
                                     f"(with_readout_window, or from_pulseq(readout_s=))")
        # the builder's promise is about what the coils play; the magnet's own gradient refocuses or not by
        # physics, and by the grid's rounding of where the 180 falls, neither of which is the builder's
        s = self.rf.step_sign(t) if self.transverse_gate is None else self.gate
        res = self._relative_residual(*self._moment_at_readout(played * s[None, :, None]))
        if res > REFOCUS_ATOL and float(np.abs(self.G).max()) > 0.0:
            raise ValueError(f"the played gradient is not refocused at the echo (|q(TE)|/max|q| = {res:.2e} > "
                             f"{REFOCUS_ATOL:.0e})")
        return self

    def peak_gradient(self):
        """Largest magnitude played on each axis, per measurement, in T/m."""
        return np.abs(np.asarray(self.played_gradient, dtype=np.float32)).max(axis=1)

    def peak_slew(self):
        """``(n_meas, 3)`` T/m/s: each measurement's largest step of the played gradient per axis,
        ``max_k |G_a[k+1] - G_a[k]| / dt``, the gradient taken as off before the first sample and after the last."""
        G = np.asarray(self.played_gradient, dtype=np.float64)
        pad = np.zeros_like(G[:, :1])
        return np.abs(np.diff(np.concatenate([pad, G, pad], axis=1), axis=1)).max(axis=1) / self.dt

    def check_slew(self, slew_max):
        """Refuse a played gradient that steps faster than ``slew_max`` (T/m/s, one value or one per axis): on
        every measurement and axis, ``max |diff G_a| <= slew_max_a dt + 2 spacing(float32(max |G_a|))`` (the
        steps of :meth:`peak_slew`; the spacing term is the float32 rounding of the two samples of a step).
        Raises naming the measurement, the axis, the step and the limit; returns ``self``."""
        lim = np.broadcast_to(np.asarray(slew_max, dtype=np.float64), (3,))
        top = self.peak_gradient()                                          # (n_meas, 3), float32
        allowed = lim[None, :] * self.dt + 2.0 * np.spacing(top).astype(np.float64)
        step = self.peak_slew() * self.dt
        over = step > allowed
        if np.any(over):
            m, a = (int(i) for i in np.argwhere(over)[0])
            raise ValueError(f"measurement {m}, axis {'xyz'[a]}: the played gradient steps at "
                             f"{step[m, a] / self.dt:.6g} T/m/s, above the slew limit {lim[a]:.6g} T/m/s")
        return self

    # ── the measurement axis ───────────────────────────────────────────────────────────────────────
    def with_prescription(self, prescription):
        """The same acquisition, prescribed in the bore: isocenter, axes, voxel size and matrix
        (:class:`~dmipy_replay.acquisition.prescription.Prescription`). Nothing about the waveform changes."""
        if not isinstance(prescription, Prescription):
            raise TypeError(f"prescription is a Prescription; got {type(prescription).__name__}")
        return replace(self, prescription=prescription)

    @property
    def played_gradient(self):
        """The gradient the COILS play: ``G`` with the magnet's own contribution taken back out -- the encoding
        and the readout together. A finite pulse needs this to be zero across it, whoever placed what."""
        if self.imposed_gradient is None:
            return self.G
        return self.G - self.imposed_gradient

    @property
    def readout_gradient(self):
        """The part of the played gradient inside :attr:`readout_window`, ``(n_meas, n_t, 3)``, zero elsewhere
        and everywhere when no window is declared."""
        out = np.zeros_like(np.asarray(self.G))
        if self.readout_window is None:
            return out
        t = np.arange(self.n_t) * self.dt
        t0, t1 = self.readout_window
        inside = (t >= t0 - 1e-9 * self.dt) & (t <= t1 + 1e-9 * self.dt)
        out[:, inside, :] = np.asarray(self.played_gradient)[:, inside, :]
        return out

    @property
    def designed_gradient(self):
        """The ENCODING the builder laid out: ``G`` with the magnet's own contribution and the readout taken
        back out. This is what a timing budget's guarantees are about -- off in the lead-in, off in the readout
        tail -- because a background gradient is imposed by the magnet and a readout is played to read, and
        neither is encoding."""
        return self.played_gradient - self.readout_gradient

    def with_readout_window(self, t0_s, t1_s):
        """The same acquisition with the coils' gradient over ``[t0_s, t1_s]`` declared the READOUT's: played
        to read the echo, not to encode, so a timing budget's readout window does not refuse it. Declared by
        whoever knows the sequence -- the builder, or the caller importing a file -- and never inferred from
        the ADC, since a gradient under an ADC is not thereby a readout."""
        return replace(self, readout_window=(float(t0_s), float(t1_s)))

    def with_background_gradient(self, g):
        """The same acquisition in a magnet whose own field is not uniform: a constant ``g`` (T/m, the field's
        spatial gradient at this position, in the gradient's frame) added to the PHYSICAL gradient over the
        whole grid -- through the pulses and the dead times alike, because a magnet does not switch off.

        One vector, or one per measurement. The effective gradient carries it through the RF sign like
        anything else, so a symmetric spin echo refocuses the background's zeroth MOMENT -- and that is as
        far as the refocusing goes. Its contribution to b does NOT vanish. Stejskal and Tanner say so in one
        line of their 1965 paper: with the pulsed gradient off, "only the term in g0^2 remains", and that
        term is ``gamma^2 g0^2 (2/3) tau^3`` with ``tau = TE/2``. For this magnet at TE = 84 ms it is about
        7 s/mm^2, so even the b = 0 image is diffusion-weighted -- roughly 0.7 % of S0 at a typical brain
        ADC -- and it grows as TE^3.

        TWO TERMS, AND THEY BEHAVE DIFFERENTLY. The CROSS term with the pulsed gradient is linear in the
        background and so flips sign with the diffusion direction; it is the large one, up to 16 % of ADC at
        the edge of this magnet's DSV, and it is what a directional mean hides. The SELF term is quadratic,
        unsigned, present in every measurement including the unweighted one, and much smaller. Reporting
        only the first is the usual simplification and it is not quite true.

        A REFOCUSING TRAIN IS NOT ONE LONG SPIN ECHO. The TE^3 above is a single echo. A train re-refocuses
        the background at every pulse, so its self-term accrues per ECHO -- ``gamma^2 g0^2 esp^3 / 12`` each,
        or ``gamma^2 g0^2 T esp^2 / 12`` over a readout of duration ``T`` -- which is ``(esp/T)^2`` of the
        single-echo value. Treating a seventy-echo train as one spin echo of the same duration overestimates
        it by a factor of about five thousand.

        WHAT THIS DOES NOT MODEL. The background is taken as constant over a voxel, which is the standard
        treatment, and two channels are neglected with it: intravoxel dephasing, which is a signal loss
        rather than a b change, and intravoxel b dispersion, since a voxel's signal is the average of
        ``exp(-b(r) D)`` and not ``exp(-b_mean D)`` -- by Jensen's inequality an ADC fitted from the average
        is biased low. Both are small at 3 mm over this magnet's law and neither is included.

        The cure, worth knowing because it says the effect belongs to the scheme rather than to low field:
        a bipolar sensitising pair nulls the cross term exactly (Neeman 1991). The Swoop's monopolar
        preparation does not.

        ``encoding`` is left alone: it records what was PRESCRIBED at isocentre, and :meth:`b` reports what is
        played here. The difference between them is the effect.
        """
        g = np.asarray(g, dtype=np.float64).reshape(-1, 3)
        if g.shape[0] not in (1, self.n_meas):
            raise ValueError(f"a background gradient is one vector or one per measurement ({self.n_meas}); "
                             f"got {g.shape}")
        if self.background_gradient is not None:
            raise ValueError("this acquisition already carries a background gradient; apply it to the "
                             "acquisition the builder returned, not on top of one that has it")
        add = np.broadcast_to(g.astype(np.float32).reshape(-1, 1, 3), self.G.shape)
        # a background's imposed_gradient is constant over time and (for one magnet position) over direction, so
        # `add` is a zero-stride BROADCAST VIEW of the few bytes of `g` -- sharing it rather than forcing it into
        # a dense (n_meas, n_t, 3) float32 copy saves exactly the ~6 MB per class that `encoding_classes` (#563)
        # would otherwise pay for every one of a permanent magnet's classes over a head. `imposed_gradient + add`
        # (a prior transform already recorded one) is an ordinary addition and materialises on its own; nothing
        # here forces contiguity where the array need not be dense.
        imposed = add if self.imposed_gradient is None else self.imposed_gradient + add
        return replace(self, G=(self.G + add), imposed_gradient=imposed,
                       background_gradient=tuple(tuple(float(v) for v in row) for row in g))

    def with_split_readout(self, cycles_per_quarter=16.0):
        """The same refocusing train played as a SPLIT acquisition: two echoes read in every interval rather
        than one, which is what SPLICE does (Schick 1997; Rahbek et al. 2023 for the flip-angle schemes).

        What splits them is an **unbalanced** readout. An ordinary fast spin echo pre-phases by half the area
        its readout then plays, so every pathway returns to coherence order zero at the same instant and
        there is one echo. SPLICE pre-phases by a QUARTER, so the interval winds three orders instead of two
        and two echoes form -- a quarter-interval either side of where the balanced train would put its one.

        The two are not spin echoes against stimulated echoes; each carries both. They are the two
        conjugation parities, and that is the point: a diffusion preparation leaves every spin an arbitrary
        phase, that phase enters the families as ``+phi`` and ``-phi``, constant within each, so each
        family's MAGNITUDE survives it. The two are reconstructed separately and their magnitude images
        summed, which is how this sequence tolerates violating the CPMG condition.

        The winding is voxel-scale -- a micron cell cannot wind an order geometrically -- so it is declared
        on ``crusher`` rather than played into ``G``, one block per quarter-interval running continuously
        from the preparation's echo. ``cycles_per_quarter`` must be a WHOLE number of turns: a fractional
        winding leaves the family that should be empty partly in phase with itself, and the split blurs.

        At ``beta = 180`` the split degenerates, one pathway landing alternately in one family and the other,
        so a real train runs below it.
        """
        C = float(cycles_per_quarter)
        if abs(C - round(C)) > 1e-9 or C < 1:
            raise ValueError(f"cycles_per_quarter is a whole number of turns (a fraction leaves the empty "
                             f"family partly in phase with itself); got {cycles_per_quarter}")
        idx = self._schedule_echo_idx
        if len(idx) < 2 or self.split_echo:
            raise ValueError("a split readout needs a refocusing train that is not already split")
        esp = int(round(np.mean(np.diff(idx))))
        q = esp // 4
        if q < 1:
            raise ValueError(f"{esp} samples an interval is too few to place a split readout")
        win, cyc, k = [], [], idx[0] + q
        while k + q <= idx[-1] + q:
            win.append((k * self.dt, (k + q) * self.dt)); cyc.append(C); k += q
        ro = tuple(int(v) for e in idx[1:] for v in (e - q, e + q))
        n_t = max(self.n_t, ro[-1] + 1)          # the last family is read past the builder's last echo
        G = np.zeros((self.n_meas, n_t, 3), np.float32)
        G[:, :self.n_t, :] = np.asarray(self.G, np.float32)
        return replace(self, G=G, readout=ro, split_echo=True,
                       crusher={"windows_s": win, "n_cycles": cyc},
                       family=(self.family if self.family.endswith("split") else self.family + "-split"))

    def with_concomitant(self, position_m, B0_T, b0_axis=(0.0, 0.0, 1.0)):
        """The same acquisition as it is actually played at ``position_m``, with the gradient coils' own
        concomitant (Maxwell) field included -- the term that makes a gradient system produce a field whose
        magnitude, not just whose z component, varies.

        A gradient coil cannot make a field along B0 alone: ``div B = 0`` and ``curl B = 0`` force transverse
        components, and for a coil with the symmetric transverse sharing (``alpha = 1/2``) and ``B0`` along
        the frame's z they are ``B_x = Gx z - Gz x / 2`` and ``B_y = Gy z - Gz y / 2``, beside
        ``B_n = Gx x + Gy y + Gz z`` along the field. What a spin precesses at is the MAGNITUDE,
        ``|B| = sqrt((B0 + B_n)^2 + B_x^2 + B_y^2)``, and the concomitant field is everything in it beyond
        ``B0 + B_n``: ``B_c = |B| - B0 - B_n``, exactly. The extra encoding gradient a spin at ``position_m``
        sees is its spatial derivative there, ``[(B0 + B_n) grad B_n + B_x grad B_x + B_y grad B_y] / |B|
        - grad B_n``.

        The usual statement of this term is its first order in ``|B_perp| / B0``,
        ``B_c = (Gx^2 + Gy^2) z^2 / 2B0 + Gz^2 (x^2 + y^2) / 8B0 - (Gx Gz x z + Gy Gz y z) / 2B0``, which is
        what this reduces to as ``B_n / B0 -> 0``. That form is not used here because at 64 mT the field the
        gradient itself makes is percent of ``B0`` across a head, and the next order -- ``-B_n |B_perp|^2 /
        2 B0^2`` and its derivative -- is then percent of the term (four per cent of it at 8 cm and 67 mT/m,
        eight per cent of its effect on a signal; ``tests/test_concomitant_oracle.py`` holds both forms
        against the Biot-Savart field of a wire). Nothing at 3 T; at a permanent magnet it is the accuracy
        the term is stated to.

        The derivative is **quadratic in G(t)** to leading order, so unlike a background gradient it varies
        through the sequence, and unlike the pulsed gradient it does not change sign when the coils reverse:
        a symmetric pair therefore leaves it almost intact where the pulsed gradient refocuses, and an
        unbalanced train does not refocus it at all (dmipy-replay#285). It scales as ``1 / B0`` to leading
        order, which is why it is a low-field problem: at 64 mT it is some 47 times what the same gradient
        produces at 3 T. Zero at isocentre, by construction.

        ``position_m`` is ``(3,)`` or one per measurement, in the gradient's frame; ``B0_T`` is the static
        field in tesla.

        ``b0_axis`` is which way the field points IN THAT FRAME, and it is not decoration. The formula above
        is written for B0 along the third component, which is right for every cylindrical magnet and wrong
        for a bi-planar one: the Hyperfine Swoop declares ``b0_axis = (0, 1, 0)``, so computing its Maxwell
        term as though the field ran along the bore puts the whole quadratic form 90 degrees out. Measured
        on that machine over a 10 cm grid it moves the concomitant contribution to b by 1.7 per cent and
        gets its SIGN wrong in 31 per cent of (voxel, direction) pairs. The default is the convention the
        formula assumes; a caller that knows better says so.
        """
        r = np.asarray(position_m, dtype=np.float64).reshape(-1, 3)
        if r.shape[0] not in (1, self.n_meas):
            raise ValueError(f"position_m is one point or one per measurement ({self.n_meas}); got {r.shape}")
        B0 = float(B0_T)
        if self.concomitant is not None:
            raise ValueError("this acquisition already carries a concomitant term; apply it once, at the "
                             "position the measurement is made")
        G = np.asarray(self.designed_gradient, dtype=np.float64)          # the coils' own, not the magnet's
        gc, Bc = concomitant_terms(G, r[:, None, :], B0, b0_axis)
        gc = np.broadcast_to(gc.astype(np.float32), self.G.shape)
        imposed = gc if self.imposed_gradient is None else self.imposed_gradient + gc
        # the term's VALUE at the position, B_c = |B| - B0 - B_n, is the order-0 part: one phase per measurement
        # and readout, gamma int s(t) B_c(t) dt through the effective gate, the same for every spin of the voxel.
        # It is quadratic in G(t), so a spin echo with identical lobes cancels it and a gradient echo keeps it
        # (dmipy-replay#394); the phantom multiplies each voxel's signal by it
        Bc = np.broadcast_to(Bc, (self.n_meas, self.n_t))
        cum = np.cumsum(self.effective_gate[None, :] * Bc, axis=1) * (GAMMA * float(self.dt))
        reads = tuple(int(i) for i in self.readout) if self.readout else (self.n_t - 1,)
        phase = tuple(tuple(float(cum[m, i]) for i in reads) for m in range(self.n_meas))
        return replace(self, G=(self.G + gc), imposed_gradient=np.ascontiguousarray(imposed),
                       concomitant={"position_m": tuple(tuple(float(v) for v in p) for p in r), "B0_T": B0,
                                    "phase_rad": phase})

    @property
    def concomitant_phase_rad(self):
        """The order-0 concomitant phase per measurement and readout, ``(n_meas, n_readouts)`` in radians: what
        :meth:`with_concomitant` recorded, zeros when no concomitant term has been applied."""
        n_read = len(self.readout) if self.readout else 1
        if self.concomitant is None or "phase_rad" not in self.concomitant:
            return np.zeros((self.n_meas, n_read))
        return np.asarray(self.concomitant["phase_rad"], np.float64).reshape(self.n_meas, n_read)

    def with_gradient_nonlinearity(self, L):
        """The same acquisition as the COILS actually deliver it at one position: every commanded gradient
        vector replaced by ``L @ g``, with ``L`` the gradient-nonlinearity tensor there
        (:meth:`~dmipy_replay.acquisition.scanners.ScannerLimits.gradient_tensor`).

        Unlike a background gradient this ADDS nothing -- it rescales and tilts what was already asked for,
        so it vanishes wherever the commanded gradient does and cannot encode during a dead time. That is the
        signature separating the two: a magnet's own gradient is on when nothing is played, a coil's
        nonlinearity is not.

        The consequence is an encoding error rather than a shading. The delivered b along a commanded unit
        direction ``u`` is ``|L u|^2`` times the one asked for, along the rotated direction ``L u / |L u|``,
        so a diffusivity fitted against the nominal b is wrong by that factor -- doubled, because b enters
        the exponent through the square of the gradient.

        ``L`` is one ``(3, 3)`` tensor or one per measurement.
        """
        L = np.asarray(L, dtype=np.float64)
        if L.shape == (3, 3):
            L = L[None]
        if L.shape[1:] != (3, 3) or L.shape[0] not in (1, self.n_meas):
            raise ValueError(f"L is one 3x3 tensor or one per measurement ({self.n_meas}); got {L.shape}")
        if self.gradient_nonlinearity is not None:
            raise ValueError("this acquisition already carries a gradient-nonlinearity tensor; apply it "
                             "once, at the position the measurement is made")
        G = np.asarray(self.G, dtype=np.float64)
        new = np.einsum("mij,mtj->mti", np.broadcast_to(L, (self.n_meas, 3, 3)), G)
        # NOT recorded in imposed_gradient. That field means what the MAGNET imposes, which designed_gradient
        # subtracts back out so the builder's guarantees (off through a pulse, off in a dead time) still
        # read true. A coil's nonlinearity obeys those guarantees -- it vanishes wherever the commanded
        # gradient does -- and it IS the gradient the coils design, which is what the concomitant term must
        # be a quadratic form in. Booking it as the magnet's left designed_gradient at the NOMINAL G, so the
        # Maxwell term silently dropped every cross term with the nonlinearity: 1.5e-4 in b.
        return replace(self, G=new.astype(np.float32),
                       gradient_nonlinearity=tuple(tuple(float(v) for v in row.ravel()) for row in L))

    def with_gradient(self, G):
        """The same acquisition with another physical gradient of the same shape (a rescale, a rotation)."""
        G = np.asarray(G, dtype=np.float32)
        if G.shape != self.G.shape:
            raise ValueError(f"G must keep the shape {self.G.shape}, got {G.shape}")
        return replace(self, G=G)

    def select(self, rows):
        """The acquisition restricted to the measurements ``rows`` (an index array into ``range(n_meas)``).

        Every per-measurement field is sliced to them -- ``G``, ``imposed_gradient``, a per-measurement
        ``background_gradient``, ``encoding``, the concomitant's per-measurement entries and a
        per-measurement ``gradient_nonlinearity`` -- so each derived quantity of the result (``G_eff``,
        ``btensor``, ``b``) is the subset's own; the global fields (the RF schedule, the readout, the timing,
        the gate, the prescription) are unchanged. ``build_spec`` and ``build_record`` record the FULL
        acquisition's build and are carried unchanged, as provenance rather than an input to a response. What
        a consumer needs when it reads only some measurements' response -- the analytic pose projection
        (:func:`~dmipy_replay.replay.pose.analytic_pose_response`), which would otherwise evaluate the whole
        acquisition once per node and direction and then slice."""
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        n = self.n_meas
        if rows.size == 0 or int(rows.min()) < 0 or int(rows.max()) >= n:
            raise ValueError(f"rows are indices into range({n}), got {rows!r}")
        if rows.size == n and np.array_equal(rows, np.arange(n)):
            return self
        kw = {"G": self.G[rows]}
        if self.imposed_gradient is not None:
            kw["imposed_gradient"] = self.imposed_gradient[rows]
        if self.background_gradient is not None:
            bg = self.background_gradient
            kw["background_gradient"] = tuple(bg[int(i)] for i in rows) if len(bg) == n else bg
        if self.encoding is not None:
            kw["encoding"] = _select_encoding(self.encoding, rows, n)
        if self.concomitant is not None:
            n_read = len(self.readout) if self.readout else 1
            kw["concomitant"] = {k: _select_concomitant(k, v, rows, n, n_read) for k, v in self.concomitant.items()}
        if self.gradient_nonlinearity is not None:
            gn = self.gradient_nonlinearity
            kw["gradient_nonlinearity"] = tuple(gn[int(i)] for i in rows) if len(gn) == n else gn
        return replace(self, **kw)

    @classmethod
    def stack(cls, sequences):
        """One acquisition of the measurements of several, in their order: what :meth:`select` takes apart put together. A pack asked for it decodes its walk once, where the
        sequences one by one decode it each time.

        They share one clock and everything that is no measurement's own: ``dt``, the number of samples, the pulses, the readout, the gates, the prescription and the voxel. One
        that differs is refused by name; sequences of several echo times are a :class:`Protocol`. The records of how each was built are kept where they agree."""
        sequences = list(sequences)
        if not sequences:
            raise ValueError("stack: no sequence")
        first = sequences[0]
        for number, other in enumerate(sequences[1:], 1):
            if other.G.shape[1] != first.G.shape[1] or other.dt != first.dt:
                raise ValueError(f"stack: sequence {number} has {other.G.shape[1]} samples of {other.dt:g} s, the first {first.G.shape[1]} of {first.dt:g} s. Sequences "
                                 "of several lengths are read as a Protocol")
            for name in _SHARED:
                if not _alike(getattr(first, name), getattr(other, name)):
                    raise ValueError(f"stack: sequence {number} differs from the first in {name}, which one acquisition has once")
        for name in ("concomitant", "gradient_nonlinearity"):
            if any(getattr(one, name) is not None for one in sequences):
                raise ValueError(f"stack: a sequence carries {name}; stack the sequences first and add it to the whole")
        rows: dict[str, object] = dict(G=np.concatenate([one.G for one in sequences]))
        if any(one.imposed_gradient is not None for one in sequences):
            rows["imposed_gradient"] = np.concatenate([one.imposed_gradient if one.imposed_gradient is not None else np.zeros_like(one.G) for one in sequences])
        if any(one.background_gradient is not None for one in sequences):
            rows["background_gradient"] = tuple(row for one in sequences for row in
                                                (lambda bg: bg if len(bg) == one.n_meas else bg * one.n_meas)(one.background_gradient or ((0.0, 0.0, 0.0),)))
        kept = {name: getattr(first, name) if all(_alike(getattr(first, name), getattr(one, name)) for one in sequences) else empty
                for name, empty in (("family", "waveform"), ("notes", ""), ("timing", None), ("build_spec", None), ("build_record", None))}
        return replace(first, **rows, **kept, encoding=_stack_encodings([one.encoding for one in sequences], [one.n_meas for one in sequences]))

    def __repr__(self):
        enc = f", b={np.array2string(self.encoding.bvalues, precision=3)}" if self.encoding is not None else ""
        return (f"ScannerSequence({self.family!r}, n_meas={self.n_meas}, n_t={self.n_t}, dt={self.dt:g}, "
                f"rf={self.rf!r}, readout={self.readout}{enc})")


#: what an acquisition has once, whatever its measurements (:meth:`ScannerSequence.stack`)
_SHARED = ("rf", "readout", "crusher", "prescription", "voxel_scale", "readout_window", "split_echo", "gate", "transverse_gate", "scanner")


def _alike(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return a is not None and b is not None and np.array_equal(np.asarray(a), np.asarray(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_alike(a[key], b[key]) for key in a)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_alike(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def _stack_encodings(encodings, counts):
    """The measurements' encodings one after another, or None where one has none or a family's own scalar differs."""
    if any(one is None for one in encodings):
        return None
    first = encodings[0]
    rows: dict[str, object] = {}
    for name in (one.name for one in fields(Encoding)):
        values = [getattr(one, name) for one in encodings]
        if name in ENCODING_PER_MEASUREMENT and all(np.ndim(v) >= 1 and len(v) == n for v, n in zip(values, counts, strict=True)):
            rows[name] = np.concatenate(values)
        elif not all(_alike(values[0], v) for v in values):
            if name not in ("minimum_te", "te_auto") and name not in ENCODING_PER_MEASUREMENT:
                return None
            rows[name] = False if name == "te_auto" else None
    return None if rows.get("bvalues", first.bvalues) is None or rows.get("gradient_directions", first.gradient_directions) is None else replace(first, **rows)


def _select_concomitant(key, value, rows, n, n_read):
    """One entry of a concomitant record restricted to the measurements ``rows`` of ``n``, in the kinds the public
    accessors accept. ``position_m`` is one point or one per measurement, read as ``reshape(-1, 3)``; ``phase_rad`` is
    ``n * n_read`` values read as ``reshape(n, n_read)`` (a ``(n,)`` tuple, a ``(n, 1)`` array, a flat array ...).
    An ndarray stays an ndarray (``(len(rows), width)``) and a sequence stays nested tuples, so what the accessors read
    from the subset is what they read from the full record at those rows. Any other entry is sliced only when it is
    a sequence or array of length ``n``; a scalar (``B0_T``) is global."""
    width = {"position_m": 3, "phase_rad": n_read}.get(key)
    if width is None:
        if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == n:
            return value[rows]
        if isinstance(value, (list, tuple)) and len(value) == n:
            return tuple(value[int(i)] for i in rows)
        return value
    a = np.asarray(value, dtype=np.float64)
    if a.size % width or (key == "position_m" and a.size // width not in (1, n)) \
            or (key == "phase_rad" and a.size // width != n):
        return value                                  # not a shape the accessor reads as per-row; left as it was
    a = a.reshape(-1, width)
    if a.shape[0] != n:                               # one point for every measurement
        return value
    a = a[rows]
    if isinstance(value, np.ndarray):
        return a
    if key == "phase_rad" and width == 1 and np.ndim(value) == 1:
        return tuple(float(v) for v in a[:, 0])       # the (n,) tuple stays (m,)
    return tuple(tuple(float(v) for v in row) for row in a)


def collinearity_rtol(dtype, n_t):
    """The relative residual up to which a gradient row stored in ``dtype`` on ``n_t`` samples is collinear.

    A row along one axis, stored in floating point, differs from its best-fit line by the rounding of its three
    components (each at most half the spacing, ``eps / 2``, of the dtype) and of the axis taken from its largest
    sample: about ``2 eps`` of the sample's norm. Rows are built sample by sample (ramps, plateaus, gates), so the
    rounding of a long waveform adds up as the square root of its length. ``4 eps sqrt(n_t)`` bounds both. For a
    float32 waveform of 200 samples this is 6.7e-6, a direction wobble of that many radians; a float64 one is 6e-14.
    A non-floating ``dtype`` is judged at float64."""
    dtype = np.dtype(dtype)
    eps = np.finfo(dtype if np.issubdtype(dtype, np.floating) else np.float64).eps
    return 4.0 * float(eps) * float(np.sqrt(max(int(n_t), 1)))


def balance_rtol(dtype, n_t):
    """The relative net moment up to which a gradient row stored in ``dtype`` on ``n_t`` samples still balances
    at the readout: ``|sum G| <= balance_rtol * sum |G|``.

    A row that balances in exact arithmetic keeps a net moment only from the rounding of its stored samples,
    each at most half the spacing (``eps / 2``) of the dtype, and from the arithmetic that built it; over a long
    row those roundings add up as the square root of its length, so ``4 eps sqrt(n_t)`` of the summed magnitude
    bounds them -- the same derivation as :func:`collinearity_rtol`. For a float32 row of 200 samples this is
    6.7e-6, against a worst-case storage rounding of ``eps / 2`` = 6e-8 per sample; a float64 row of 200 samples is held to 1.2e-14. A genuinely unbalanced encoding leaves
    a net moment of order the summed magnitude itself, orders above either limit. A non-floating ``dtype`` is
    judged at float64."""
    dtype = np.dtype(dtype)
    eps = np.finfo(dtype if np.issubdtype(dtype, np.floating) else np.float64).eps
    return 4.0 * float(eps) * float(np.sqrt(max(int(n_t), 1)))


def _gradient_profiles(G, *, rtol):
    """Return each gradient row's direction, signed time profile and collinearity mask.

    A row is collinear when its largest departure from the line of its strongest sample is at most ``rtol`` of that
    sample's norm; ``rtol`` has no default (see :func:`collinearity_rtol` for a stored waveform)."""
    axis = G[np.arange(G.shape[0]), np.argmax(np.linalg.norm(G, axis=-1), axis=1)]
    norm = np.linalg.norm(axis, axis=1)
    axis[norm == 0] = (0.0, 0.0, 1.0)  # zero gradient has the same phase along every direction
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    profile = np.einsum("mtj,mj->mt", G, axis)
    residual = G - profile[..., None] * axis[:, None, :]
    return axis, profile, np.linalg.norm(residual, axis=-1).max(axis=1) <= rtol * norm


class Protocol(tuple):
    """A multi-TE scheme: a tuple of :class:`ScannerSequence`\\ s, one echo time each, and how their measurements
    interleave in the acquisition. A single ``ScannerSequence`` has one schedule and one TE, so a scheme with
    several TEs is several of them; an analytical layer groups its measurements into these.

    ``rows`` says which measurement of the whole acquisition each sequence's rows are (``rows[i]`` the indices
    of sequence ``i``'s rows in acquisition order); by default the sequences follow one another. A consumer that
    returns one value per measurement (``simulate``, a pack's ``replay``) places each sequence's results at its
    rows, so the output is in acquisition order whatever the grouping.
    """

    def __new__(cls, sequences, rows=None):
        seqs = tuple(sequences)
        for s in seqs:
            if not isinstance(s, ScannerSequence):
                raise TypeError(f"a Protocol holds ScannerSequences, got {type(s).__name__}")
        self = super().__new__(cls, seqs)
        n = sum(s.n_meas for s in seqs)
        if rows is None:
            offs = np.cumsum([0] + [s.n_meas for s in seqs])
            rows = tuple(np.arange(offs[i], offs[i + 1]) for i in range(len(seqs)))
        else:
            rows = tuple(np.asarray(r, dtype=int).reshape(-1) for r in rows)
            if len(rows) != len(seqs) or any(len(r) != s.n_meas for r, s in zip(rows, seqs)):
                raise ValueError("rows must give one index array per sequence, of that sequence's n_meas")
            if sorted(np.concatenate(rows).tolist()) != list(range(n)):
                raise ValueError(f"rows must be a partition of range({n})")
        self._rows = rows
        return self

    @property
    def rows(self):
        """One index array per sequence: its rows' positions in the acquisition."""
        return self._rows

    @property
    def echo_times(self):
        return tuple(s.T for s in self)

    @property
    def n_meas(self):
        return sum(s.n_meas for s in self)

    def scatter(self, parts, axis=-1):
        """Place per-sequence results (each with its sequence's ``n_meas`` along ``axis``) at their rows: the
        acquisition-ordered result."""
        parts = [np.asarray(p) for p in parts]
        out = np.empty(parts[0].shape[:axis % parts[0].ndim] + (self.n_meas,) + parts[0].shape[axis % parts[0].ndim + 1:],
                       dtype=np.result_type(*parts))
        for p, r in zip(parts, self.rows):
            idx = [slice(None)] * out.ndim
            idx[axis % out.ndim] = r
            out[tuple(idx)] = p
        return out
