"""Plan the duration, played gradient limits and idealised cut points of one walk."""
from collections.abc import Iterable
from dataclasses import dataclass, replace
from fractions import Fraction
from math import gcd, hypot, isfinite, lcm, sqrt
from typing import Any

import numpy as np

from ..acquisition.rf import RFSchedule
from ..acquisition.scanner_sequence import ScannerSequence
from .position_integrals import NOTICE, _time, _waveform_end, _waveform_lobes, _waveform_pulses, _waveform_time

IdealWaveform = dict[str, Any]
Sequence = ScannerSequence | IdealWaveform
Time = float | str | Fraction


@dataclass(frozen=True)
class PlayedLimits:
    """The maximum played gradient and slew on any axis, in T/m and T/m/s."""
    G_max: float
    slew_max: float


@dataclass(frozen=True)
class CutPoints:
    """Exact seconds, with a zero-time anchor and the common tick through the echo."""
    edges_s: tuple[Fraction, ...]
    instants_s: tuple[Fraction, ...]
    common_interval_s: Fraction
    gradient_t_per_m_max: float | None
    q_rad_per_m_max: float | None


@dataclass(frozen=True)
class WalkNeeds:
    length_s: float | Fraction
    scanner: str | PlayedLimits | None
    cut_points: CutPoints | None


def _sequences(sequences: Iterable[Sequence]) -> tuple[Sequence, ...]:
    result = tuple(sequences)
    if not result:
        raise ValueError("sequences: expected at least one sequence")
    for i, sequence in enumerate(result):
        if not isinstance(sequence, ScannerSequence) and not (
            isinstance(sequence, dict) and "pulse_shape" in sequence
        ):
            raise TypeError(f"sequences[{i}]: expected a ScannerSequence or an idealised waveform")
    return result


def _ideal_parts(sequence: IdealWaveform):
    if sequence.get("notice") != NOTICE:
        raise ValueError(f"position_integrals_notice: the waveform must carry {NOTICE!r}")
    end = _waveform_end(sequence, strict=True)
    if end <= 0 or not isfinite(float(end)):
        raise ValueError("position_integral_window: echo_s must be positive and finite")
    return end, _waveform_pulses(sequence, end, strict=True), _waveform_lobes(sequence, end, strict=True)


def walk_needs(sequences: Iterable[Sequence]) -> WalkNeeds:
    """Describe a walk that reaches every read in an iterable of acquisitions.

    A common scanner name takes precedence over measured limits. For idealised
    waveforms, the common interval is the largest exact tick that divides every
    cut time and the walk's duration. Even very small intervals are reported.
    """
    sequences = _sequences(sequences)
    played = [(i, s) for i, s in enumerate(sequences) if isinstance(s, ScannerSequence)]
    ideal = [(i, s) for i, s in enumerate(sequences) if isinstance(s, dict)]
    if played and ideal:
        raise ValueError(f"walk_needs_mixed_pulses: idealised {[(i, s['pulse_shape']) for i, s in ideal]}, "
                         f"played {[(i, s.family) for i, s in played]} (indices in sequences)")
    if played:
        names = {s.scanner for _, s in played}
        for i, s in played:
            if not isfinite(s.dt) or s.dt <= 0:
                raise ValueError(f"sequences[{i}].dt: expected positive finite seconds")
        scanner: str | PlayedLimits | None
        if len(names) == 1 and None not in names:
            scanner, = names
        else:
            scanner = PlayedLimits(max(float(s.peak_gradient().max()) for _, s in played),
                                   max(float(s.peak_slew().max()) for _, s in played))
            if not isfinite(scanner.G_max) or not isfinite(scanner.slew_max):
                raise ValueError("sequences: played gradient and slew must be finite")
        return WalkNeeds(max(s.walk_duration for _, s in played), scanner, None)

    duration = Fraction(0)
    instants = {Fraction(0)}
    edges: set[Fraction] = set()
    gradients: list[float] = []
    moments: list[float] = []
    for i, waveform in ideal:
        try:
            end, pulses, (intervals, lobes) = _ideal_parts(waveform)
        except ValueError as exc:
            raise ValueError(f"sequences[{i}]: {exc}") from exc
        duration = max(duration, end)
        instants.update(t for t, _ in pulses)
        edges.update(t for interval in intervals for t in interval)
        gradients.extend(hypot(*g) for g in lobes)
        moments.extend(hypot(*q) for _, q in pulses)
    cuts = instants | edges | {duration}
    denominator = lcm(*(t.denominator for t in cuts))
    interval = Fraction(gcd(*(int(t * denominator) for t in cuts)), denominator)
    return WalkNeeds(duration, None, CutPoints(tuple(sorted(edges)), tuple(sorted(instants)), interval,
                                             max(gradients, default=None), max(moments, default=None)))


def _direction(direction):
    vector = np.asarray(direction, dtype=np.float64)
    if vector.shape != (3,) or not np.isclose(hypot(*vector), 1.0, rtol=1e-12, atol=0):
        raise ValueError("direction: expected a unit 3-vector")
    return vector


def ideal_pgse(direction, Delta: Time, *, bvalue: float) -> IdealWaveform:
    """Build two instantaneous pulses `Delta` seconds apart, with b in s/m²."""
    gap = _waveform_time(Delta, "Delta", strict=True)
    if gap <= 0:
        raise ValueError("Delta: expected positive seconds")
    if not isfinite(bvalue) or bvalue < 0:
        raise ValueError("bvalue: expected a finite nonnegative value")
    q = _direction(direction) * sqrt(bvalue / float(gap))
    return {"pulse_shape": "ideal", "notice": NOTICE, "echo_s": str(gap),
            "pulses": [{"time_s": "0", "moment_rad_per_m": q.tolist()},
                       {"time_s": str(gap), "moment_rad_per_m": (-q).tolist()}]}


def square_pgse(direction, delta: Time, Delta: Time, *, gradient_strength: float, TE: Time) -> IdealWaveform:
    """Build two square lobes of width `delta` and onset separation `Delta`, in seconds."""
    width = _waveform_time(delta, "delta", strict=True)
    gap = _waveform_time(Delta, "Delta", strict=True)
    end = _waveform_time(TE, "TE", strict=True)
    if not 0 < width <= gap or gap + width > end:
        raise ValueError("square_pgse_timing: require 0 < delta <= Delta and Delta + delta <= TE")
    if not isfinite(gradient_strength) or gradient_strength < 0:
        raise ValueError("gradient_strength: expected a finite nonnegative value in T/m")
    g = _direction(direction) * gradient_strength
    return {"pulse_shape": "square", "notice": NOTICE, "echo_s": str(end),
            "intervals_s": [["0", str(width)], [str(gap), str(gap + width)]],
            "gradients_t_per_m": [g.tolist(), (-g).tolist()]}


def _scale_ideal(sequence: IdealWaveform, ratio: Fraction) -> IdealWaveform:
    end, pulses, (edges, gradients) = _ideal_parts(sequence)
    clock = 1 / ratio**2
    result = {**sequence, "echo_s": str(end * clock)}
    if pulses:
        result["pulses"] = [{"time_s": str(t * clock), "moment_rad_per_m": (q * float(ratio)).tolist()}
                            for t, q in pulses]
    if edges:
        result["intervals_s"] = [[str(t * clock) for t in pair] for pair in edges]
        result["gradients_t_per_m"] = (gradients * float(ratio**3)).tolist()
    return result


def _scale_played(sequence: ScannerSequence, ratio: Fraction) -> ScannerSequence:
    if ratio == 1:
        return sequence
    if sequence.concomitant is not None:
        raise ValueError("scaled_sequences_concomitant: scale the acquisition before applying concomitant fields")
    clock, gradient = float(1 / ratio**2), float(ratio**3)
    rf = []
    for event in sequence.rf:
        env = event.envelope
        if env is not None:
            env = replace(env, dt=env.dt * clock, b1=env.b1 / clock)
        rf.append(replace(event, t_s=event.t_s * clock, duration_s=event.duration_s * clock,
                          offset_hz=event.offset_hz / clock, envelope=env))
    timing = sequence.timing
    if timing is not None:
        timing = replace(timing, **{k: t * clock for k, t in timing.to_dict().items() if t is not None})
    encoding = sequence.encoding
    if encoding is not None:
        times = ("TE", "delta", "Delta", "delta_built", "Delta_built", "minimum_te", "tau_perp_SE", "ramp_time",
                 "gradient_rise_time", "gradient_duration", "cpmg_TE", "splice_TE_echo", "splice_TE_prep")
        factors = dict.fromkeys(times, clock)
        factors.update(gradient_strengths=gradient, qvalues=float(ratio), oscillation_frequency=1 / clock)
        encoding = replace(encoding, **{k: getattr(encoding, k) * scale for k, scale in factors.items()
                                        if getattr(encoding, k) is not None})
    crusher = sequence.crusher
    if crusher is not None and "windows_s" in crusher:
        crusher = {**crusher, "windows_s": [(a * clock, b * clock) for a, b in crusher["windows_s"]]}
    window = sequence.readout_window
    background = sequence.background_gradient
    imposed = sequence.imposed_gradient
    return replace(sequence, G=sequence.G * gradient, dt=sequence.dt * clock, rf=RFSchedule(rf), timing=timing,
                   encoding=encoding, crusher=crusher, scanner=None, build_spec=None,
                   readout_window=None if window is None else tuple(t * clock for t in window),
                   background_gradient=None if background is None else tuple(tuple(g * gradient for g in row)
                                                                             for row in background),
                   imposed_gradient=None if imposed is None else imposed * gradient)


def _diameter(value, name):
    diameter = _time(value, name)
    if diameter <= 0:
        raise ValueError(f"{name}: expected a positive diameter in metres")
    return diameter


def scaled_sequences(sequences: Iterable[Sequence], diameters_m: Iterable[Time],
                     reference_diameter_m: Time) -> tuple[tuple[Sequence, ...], ...]:
    """Return one tuple of sequences per diameter, in the input order.

    At fixed diffusivity, a diameter ratio d/r maps time by (r/d)²,
    gradient by (d/r)³ and instantaneous pulse moment by d/r. A changed played
    waveform uses measured limits, and its original build record remains provenance.

    The scaled read equals the read at the other size for diffusion between sealed walls
    only: T1, T2, a surface relaxivity, a permeability and a susceptibility do not follow
    the changed clock. With any of them, read the pack itself at the other size and play
    the sequence unchanged (:meth:`~dmipy_replay.replay.replay.ReplayPack.at_length_scale`,
    then ``at_diffusivity``). That view moves the walls' permeability with the size, to
    r/d times the walked one at the walked diffusivity; any other permeability needs its own walk.
    """
    original = _sequences(sequences)
    reference = _diameter(reference_diameter_m, "reference_diameter_m")
    result = []
    for i, value in enumerate(diameters_m):
        ratio = _diameter(value, f"diameters_m[{i}]") / reference
        result.append(tuple(_scale_played(s, ratio) if isinstance(s, ScannerSequence) else _scale_ideal(s, ratio)
                            for s in original))
    return tuple(result)
