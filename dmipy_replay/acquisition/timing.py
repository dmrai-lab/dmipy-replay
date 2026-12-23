"""The timing budget of a spin echo: where the gradient may not be on.

The timing budget describes intervals from the centre of excitation. The sequence grid starts
``t_prep`` seconds before that centre. Preparing a sequence moves the excitation, refocusing pulse,
encoding windows and readout together.
"""
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from .rf import RFEvent, RFSchedule

if TYPE_CHECKING:
    from .scanner_sequence import ScannerSequence

__all__ = ["SequenceTiming"]


@dataclass(frozen=True)
class SequenceTiming:
    """The spin-echo timing budget: the windows the gradient must stay out of.

    ``t_excite`` is the 90's duration (encoding starts after it), ``t_refocus`` the gradient-off window
    around the 180 at ``TE/2`` (the RF and any crusher time), ``t_readout_pre_echo`` the readout's start
    to the echo (post-180 encoding must end before it), ``t_prep`` the time from the start of the sequence to the
    excitation centre, ``TE`` the native echo time when the budget came from a real sequence (``None`` = whatever
    a builder chooses at or above :meth:`min_TE`).
    """
    t_excite: float
    t_refocus: float
    t_readout_pre_echo: float
    t_prep: float = 0.0
    TE: float | None = None

    def __post_init__(self):
        for k in ("t_excite", "t_refocus", "t_readout_pre_echo", "t_prep"):
            v = float(getattr(self, k))
            if v < 0.0:
                raise ValueError(f"{k} must be >= 0, got {v}")
            object.__setattr__(self, k, v)
        if self.TE is not None:
            object.__setattr__(self, "TE", float(self.TE))
            if self.TE < self.min_TE() - 1e-12:
                raise ValueError(f"TE = {self.TE*1e3:.3f} ms is below min_TE = {self.min_TE()*1e3:.3f} ms for "
                                 f"this budget: an encoding window would vanish")

    @property
    def t_lead(self):
        """Time on the sequence grid when encoding may begin."""
        return self.sequence_time(self.t_excite)

    def min_TE(self):
        """The smallest echo time for which both the pre- and the post-180 encoding windows exist."""
        return max(2.0 * (self.t_excite + self.t_refocus / 2.0),
                   2.0 * (self.t_readout_pre_echo + self.t_refocus / 2.0))

    def resolve_TE(self, TE=None):
        """The echo time to build to: ``TE`` if given, else the budget's own, else :meth:`min_TE`; refused below
        :meth:`min_TE`."""
        te = float(TE if TE is not None else (self.TE if self.TE is not None else self.min_TE()))
        if te < self.min_TE() - 1e-12:
            raise ValueError(f"TE = {te*1e3:.3f} ms is below min_TE = {self.min_TE()*1e3:.3f} ms for this budget: "
                             f"an encoding window would vanish")
        return te

    def sequence_time(self, elapsed_s: float) -> float:
        """Map seconds since excitation to seconds since the start of the sequence."""
        return self.t_prep + elapsed_s

    def echo_elapsed(self, sequence_s: float) -> float:
        """The interval from excitation to a time on the sequence grid."""
        return sequence_s - self.t_prep

    def relative(self) -> "SequenceTiming":
        """The same budget on a grid whose origin is the excitation centre."""
        return replace(self, t_prep=0.0) if self.t_prep else self

    def windows(self, TE=None):
        """The gradient-off windows on the sequence grid, as ``(start, stop, role)``."""
        te = self.resolve_TE(TE)
        half_refocus = self.t_refocus / 2.0
        return [(0.0, self.t_lead, "excitation"),
                (self.sequence_time(te / 2.0 - half_refocus), self.sequence_time(te / 2.0 + half_refocus), "refocus"),
                (self.sequence_time(te - self.t_readout_pre_echo), self.sequence_time(te), "readout")]

    def encoding_windows(self, TE=None):
        """The two windows the gradient may be on: ``((pre0, pre1), (post0, post1))``."""
        (_, lead, _), (refocus_start, refocus_stop, _), (readout_start, _, _) = self.windows(TE)
        return ((lead, refocus_start), (refocus_stop, readout_start))

    def on_mask(self, t, TE=None):
        """``1.0`` where the gradient may be on at the times ``t``, ``0.0`` in an off window."""
        t = np.asarray(t, dtype=np.float64)
        on = np.ones_like(t)
        for t0, t1, _ in self.windows(TE):
            on[(t >= t0 - 1e-12) & (t <= t1 + 1e-12)] = 0.0
        return on

    def rf_events(self, TE=None):
        """The finite 90 at excitation and 180 half an echo time later."""
        te = self.resolve_TE(TE)
        return RFSchedule([RFEvent(self.sequence_time(0.0), 90, 'Mz→Mxy', duration_s=self.t_excite),
                           RFEvent(self.sequence_time(te / 2.0), 180, 'refocus', duration_s=self.t_refocus)])

    def place(self, sequence: "ScannerSequence", *, whole_steps: bool = False) -> "ScannerSequence":
        """Place an excitation-relative build on the sequence grid.

        Preserve the step and the gradient samples. RF centres and crusher windows move by the exact
        preparation time. The gradient and readout move to the nearest sample.
        """
        if self.t_prep == 0.0:
            return sequence
        steps = self.t_prep / sequence.dt
        prefix = round(steps)
        if whole_steps and abs(steps - prefix) > 1e-6 * max(1.0, steps):
            raise ValueError(f"t_prep = {self.t_prep:.6g} s must be a whole multiple of dt = {sequence.dt:.6g} s")
        crusher = sequence.crusher
        if crusher is not None:
            crusher = dict(crusher, windows_s=[(self.sequence_time(start), self.sequence_time(stop))
                                               for start, stop in crusher["windows_s"]])
        record = sequence.build_record
        if record is not None and "pair_starts_s" in record:
            record = dict(record, pair_starts_s=record["pair_starts_s"] + prefix * sequence.dt)
        return replace(sequence, timing=self, rf=sequence.rf.shifted(self.t_prep),
                       G=np.pad(sequence.G, ((0, 0), (prefix, 0), (0, 0))),
                       readout=tuple(i + prefix for i in sequence.readout), crusher=crusher, build_record=record)

    @classmethod
    def from_readout(cls, *, t_excite, t_refocus, readout_duration, partial_fourier, t_prep=0.0, TE=None):
        """From a readout description: the echo (k-space centre) sits ``(pf - 0.5) / pf`` into the readout, so
        partial Fourier (``pf < 1``) shortens the post-180 window -- the mechanism that makes an optimum
        asymmetric."""
        pf = float(partial_fourier)
        if not (0.5 <= pf <= 1.0):
            raise ValueError(f"partial_fourier must be in [0.5, 1.0]; got {pf}")
        return cls(float(t_excite), float(t_refocus), float(readout_duration) * (pf - 0.5) / pf, float(t_prep), TE)

    @classmethod
    def from_pulseq(cls, src):
        """Read the budget (and the native ``TE``) from a Pulseq ``.seq`` -- the first RF block the 90, the second
        the 180, one ADC -- through :func:`dmipy_replay.sequences.pulseq.pulseq_timing`."""
        from ..sequences.pulseq import pulseq_timing
        d = pulseq_timing(src)
        return cls(t_excite=d['t_excite'], t_refocus=d['t_refocus'], t_readout_pre_echo=d['t_readout_pre_echo'],
                   TE=d['TE'])

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)
