"""Idealised pulses read from an ordinary pack at the ends of its stored windows.

A pack of sine bands keeps three things of a walker exactly, window by window: where it starts, how far it has moved at the end, and how much contact
with a wall it has met. So a pulse without width may stand at the start of the walk or at the end of any stored window, and a wall may take signal
for as long as the walk lasted until then. No band is read, and the limits that belong to the bands (the band in hertz, the wall the stored contact
was certified for) do not bear on such a read. What does is the walk's own step at the wall, and it is stated.

One walk of water in a pore of radius ``a`` gives the echo at ``D t / a^2`` of its window ends; views at another size give others."""
from math import isclose

import numpy as np

from . import contact_rounding, contact_sum
from .features import refuse_unkept_contact
from .position_integrals import NOTICE, _waveform_end, _waveform_lobes, _waveform_pulses

SOURCE = "window_ends"


def _ends(pack):
    """``[(time, seg)]`` of the stored windows, by their ends on the walk's clock."""
    return [(t0 + T, seg) for seg, t0, T in pack._windows()]


def _reached(pack, t, what):
    """How many windows end by ``t``, which must be the start of the walk or the end of a stored window."""
    times = [0.0] + [end for end, _ in _ends(pack)]
    nearest = min(range(len(times)), key=lambda i: abs(times[i] - t))
    if not (t == 0.0 or isclose(times[nearest], t, rel_tol=1e-9, abs_tol=0.0)):
        raise ValueError(f"position_integrals_missing: {what} at {t:g} s; this pack stores bands, and of them places and contact are exact only at the "
                         f"start and at the ends of its windows, the nearest at {times[nearest]:g} s")
    return nearest


def places(pack):
    """``(places (n_windows + 1, n_w, 3), rounding)``: where every walker is at the start and at the end of each window, and the largest rounding of one of them, metres."""
    from .compression import position_starts

    out: list[np.ndarray] = []
    off = 0.0
    for _, seg in _ends(pack):
        moved = np.stack([np.asarray(seg.arrays[name if name in seg.arrays else f"{name}_ends"])[:, 1] for name in ("pos_x", "pos_y", "pos_z")], axis=1)
        if not out:
            out.append(position_starts(seg.arrays))
            off = float(np.finfo(np.float32).eps) / 2 * float(np.abs(out[0]).max())
        off += float(np.finfo(np.float32).eps) / 2 * float(np.abs(moved).max())
        out.append(out[-1] + np.asarray(moved, np.float64))
    return np.stack(out), off


def contact(pack, upto, rho):
    """``rho l / D`` ``(n_w,)`` of every walker from the start of the walk to the end of window ``upto``."""
    chan = ((pack.meta.get("compression") or {}).get("channels") or {}).get("boundary_local_time")
    if chan is None or not pack.has_surface:
        raise ValueError("surface relaxivity was requested but this pack carries no C2 channel")
    refuse_unkept_contact(pack.meta)
    total = np.zeros(pack.n_walkers)
    for i, (seg, t0, T) in enumerate(pack._windows()):
        if i == upto:
            break
        if contact_sum.is_contact_sum(chan):
            at = contact_sum.local_time_at(seg.arrays, dict(chan, T=T), [0.0, T], rho=rho)
            total += at[:, 0] - at[:, 1]
        else:
            total += float(rho) / pack.diffusivity * (np.asarray(seg.arrays["blt_start"], np.float64) - np.asarray(seg.arrays["blt_endpoint"], np.float64))
    return total


def walker_signals(pack, waveform, *, orientation, compartment, rho2=None):
    """``(w, ew, E, plan)`` of an idealised waveform whose pulses and echo stand at the start of the walk or at ends of stored windows."""
    from .compression import occupancy_events

    if waveform.get("notice") != NOTICE:
        raise ValueError(f"position_integrals_notice: the waveform must carry the notice {NOTICE!r}")
    end = _waveform_end(waveform)
    if waveform["pulse_shape"] != "ideal" or len(_waveform_lobes(waveform, end)[0]):
        raise ValueError("position_integrals_missing: a lobe of finite length reads the stored stretches; this pack stores bands")
    if orientation is not None and pack._as_distribution(orientation) is not None:
        raise ValueError("position_integral_orientation: an idealised sequence is read at one pose; read a distribution of orientations pose by pose and "
                         "average the signals")
    turn = np.eye(3) if orientation is None else np.asarray(pack.pose_rotation(orientation), np.float64)
    last = _reached(pack, float(end), "the echo")
    at, off = places(pack)
    phase, scale = np.zeros(pack.n_walkers), 0.0
    for t, q in _waveform_pulses(waveform, end):
        phase += at[_reached(pack, float(t), "a pulse")] @ (q @ turn)
        scale += float(np.linalg.norm(q))
    w = np.asarray(pack.spin_weights, np.float64)
    if compartment is not None:
        columns = (((pack.meta.get("compression") or {}).get("channels") or {}).get("compartment") or {}).get("columns") or []
        column = next((c for c in columns if c["name"] == "comp"), None)
        mask = np.asarray(compartment)
        if mask.dtype != bool:
            if column is None:
                raise ValueError("compartment= by id needs the pack's compartment channel")
            ids = {pool.get("name"): pool["id"] for pool in (pack.meta.get("substrate") or {}).get("pools") or []}
            mask = occupancy_events(pack.arrays, column)[0].astype(int) == int(ids[compartment] if compartment in ids else compartment)
        w = np.where(mask, w, 0.0)
    plan = {"position_source": SOURCE, "rounding_phase_max": off * scale}
    ew = w
    if rho2:
        if pack.diffusivity is None:
            raise ValueError("rho2 needs the walk's diffusivity: the pack did not record it")
        lost, total = contact(pack, last, rho2), w.sum()
        ew = w * np.exp(-lost)
        met_in_all = float(contact(pack, pack.n_windows, rho2).mean()) * pack.diffusivity / float(rho2)
        step, note = contact_rounding.walk_step(pack.meta["walk_params"], met_in_all / sum(T for _, _, T in pack._windows()), pack.diffusivity)
        plan["contact_error"] = "not stated: the pack records no step of its walk"
        if note is not None:
            plan["contact_step"] = note
        if step is not None:
            wall = float(rho2) / pack.diffusivity
            met, signal = (float(x / total) if total > 0 else 0.0 for x in (w @ lost, ew.sum()))
            plan["contact_error"] = contact_rounding.FLOOR + contact_rounding.left_by_the_step(wall, met / wall / float(end), float(end), signal, step, pack.diffusivity)
    return w, ew, np.exp(1j * phase[:, None]), plan
