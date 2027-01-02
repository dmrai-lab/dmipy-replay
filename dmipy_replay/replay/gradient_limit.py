"""The strongest gradient a pack carries, from the file itself: :func:`largest_gradient`.

A header's ``G_max`` is often the scanner a walk was ordered for. What the file carries is another number: the gradient up to which a pulse pair
reads within an error. It is the LENGTH of the gradient's vector, in whatever direction it points: what the storage costs goes by the square of that
length, and a wall is never met by more than the whole of it. A header's ``G_max`` is stated per axis, and three axes may play it at once: a vector
sqrt(3) longer for the storage, and for the walls as much of it as can meet one, one axis between plates, two in a tube, three in a ball.
:func:`largest_per_axis` is the number for it. Three things grow with the gradient, all three known from the file:

* the bands that are not stored: half the phase variance they would carry on a free walk, the estimate a read's band is judged by;
* the rounding of the stored places: each stored number is off by up to half its step, and the phase by the steps weighed with the gradient's own
  bands, ``sigma^2``; the signal loses ``sigma^2 / 2``;
* the walk's own step. Steps that end at a wall make a closed pore read as a little narrower than it is, ``c (h / a)^2 S |ln S|`` too bright with ``h``
  the whole step and ``a`` the pore's radius (half the distance between plates), so never by more than ``c (h / a)^2 / e``.

The third is known for single closed pores only; any other pack is refused by name. A read beyond the band is refused by itself, whatever the header says.
"""
import copy

import numpy as np

#: the step's share ``c``: the part of the loss that goes missing over ``(h / a)^2``, for a long weak gradient, where it is largest, up to ``h = 0.8 a``. By the
#: exact operator of one mirrored step of the lengths our walks take: two, which together have the second, fourth and sixth moment of a Gaussian step. (Steps of
#: one length cost more: 0.084, 0.144 and 0.207. No header says which a walk took.) Between plates hardly anything is left, of either sign
STEP_SHARE = {"plane": 0.01, "cylinder": 0.051, "sphere": 0.106}
#: the axes along which a wall can be met
MEETING = {"plane": 1, "cylinder": 2, "sphere": 3}
#: the pulse pairs looked at: the pulse and the time between the two starts, in shares of the walk's length
PAIRS = ((0.02, 0.2), (0.1, 0.3), (0.3, 0.6), (0.48, 0.5))
_SAMPLES, _HALVINGS = 2000, 10


def _closed_pore(pack):
    """``(shape, half width)`` of the one closed pore a pack was walked in, refused by name when it is anything else."""
    spec = pack.meta.get("substrate") or {}
    walls, domain = spec.get("walls") or [], spec.get("domain") or {}
    water = set((spec.get("seeding") or {}).get("pools") or [])
    if not walls and list(domain.get("boundary") or []) == ["reflect", "open", "open"]:
        return "plane", (domain["box_max"][0] - domain["box_min"][0]) / 2.0
    if len(walls) == 1 and water == {walls[0].get("inside_pool")} and not any((walls[0].get("permeability") or {"unstated": 1}).values()):
        surface = walls[0].get("surface") or {}
        if surface.get("kind") in ("cylinder", "sphere"):
            return surface["kind"], float(surface["radius"])
    raise ValueError("gradient_limit_shape: the step's share of the error is known inside one closed pore (plates, tube or ball), and this pack's "
                     f"substrate {spec.get('id')!r} is not one")


def _step(pack, shape, half):
    """The length of the walk's step (m): :func:`~.contact_rounding.walk_step`, or for a pack without stored contact from the sum of the squared displacements
    alone; the whole block where the header settles neither."""
    from .contact_rounding import STEP_CUBED, walk_step, whole_steps

    walk, D = pack.meta["walk_params"], pack.diffusivity
    block, sums = walk.get("block") or {}, walk.get("qv") or {}
    if "h" not in block:
        raise ValueError("gradient_limit_step: the pack does not state how its walk was added up (walk_params.block)")
    surface = MEETING[shape] / half                                       # of the walls, over the volume
    if sums.get("local_time") and walk.get("contact") != "exact":
        seconds = walk_step(walk, D * surface, D)[0]
    else:
        seconds, along = None, 2.0 * D * pack.T_window * pack.n_windows
        taken = 3.0 * along - float(np.sum(sums["positions"])) if sums.get("positions") else 0.0
        if taken > 0:
            seconds = whole_steps(float(block["h"]), (taken / (STEP_CUBED / 4.0 * along * surface)) ** 2 / (6.0 * D))
        seconds = float(block["h"]) if seconds is None else seconds
    return float(np.sqrt(6.0 * D * seconds))


def _storage(pack, G, dt):
    """Half the phase variance (rad^2) that the bands not stored and the steps of the stored places leave under each waveform of ``G`` ``(n_meas, n_t)``,
    in any direction: the first is the same in all, the second is taken along the axis stored most coarsely."""
    from dmipy_analytic.constants import GAMMA
    from .compression import band_phase_variances, band_projection

    missing, along = np.zeros(len(G)), np.zeros((len(G), 3))
    waves = np.zeros(G.shape + (3,))
    waves[..., 0] = G
    for seg, t0, T in pack._windows():
        stored, whole = band_phase_variances(waves, dt, T, seg.K, pack.diffusivity, t0=t0)
        missing += np.maximum(whole - stored.sum(axis=1), 0.0)
        if "pos_band_scale" in seg.arrays:                            # places stored as floats have no step
            steps = np.asarray(seg.arrays["pos_band_scale"], np.float64)
            steps = ((steps if steps.ndim == 3 else steps[None]) ** 2).mean(axis=0) / 12.0
            along += GAMMA ** 2 * band_projection(waves, dt, T, steps.shape[1], t0=t0)[:, 2:, 0] ** 2 @ steps.T
    return (missing + along.max(axis=1)) / 2.0


def gradient_error(pack, strengths, *, per_axis=False, enough=0.0):
    """What a pulse pair of each of these strengths (T/m, the length of the gradient's vector) may be off by, in any direction, ``(len(strengths),)``: the worst over :data:`PAIRS`. ``inf``
    where the pack's own band refuses one of them. ``per_axis``: each strength is played by all three axes at once. Where a bound that needs no signal
    is at most ``enough`` the bound is returned."""
    return np.array([max(stored + step for stored, step in parts) for parts in _parts(pack, strengths, per_axis, enough)])


def step_error(pack, strength):
    """The most the walk's own step can cost a read inside a gradient of ``strength`` per axis (T/m): what a header's ``err_max`` does not count."""
    return max(step for _, step in next(_parts(pack, [strength], True, 0.0)))


def _parts(pack, strengths, per_axis, enough):
    """For each strength, what the storage and what the step cost each of :data:`PAIRS`; a pair the band refuses costs ``inf`` and ends the list."""
    from ..acquisition.scanner_sequence import ScannerSequence
    from .host_dither import has_dither
    from .replay import ReplayPack, _views

    if _views(pack.meta) or has_dither(pack.meta):
        raise ValueError("gradient_limit_view: the number belongs to a stored pack; a view at another size or diffusivity moves it with the gradient, "
                         "and places stored with dither have an error of their own")
    if (pack.meta.get("replay_envelope") or {}).get("class") is not None:
        raise ValueError("gradient_limit_class: this pack is bound by its class (replay_envelope.class), not by one number")
    shape, half = _closed_pore(pack)
    share = STEP_SHARE[shape] * (_step(pack, shape, half) / half) ** 2
    meta = copy.deepcopy(pack.meta)
    meta["replay_envelope"]["acquisition"]["G_max"] = float(np.max(strengths)) * 2.0
    opened = ReplayPack(pack.arrays, meta)
    length = pack.T_window * pack.n_windows
    dt = length / _SAMPLES
    unit = np.zeros((len(PAIRS), _SAMPLES))
    for wave, (pulse, apart) in zip(unit, PAIRS):
        n, second = round(pulse * _SAMPLES), round(apart * _SAMPLES)
        wave[1:n + 1], wave[second + 1:second + n + 1] = 1.0, -1.0              # the first sample of a waveform counts half, so it stays nought
    playing, meeting = (3, MEETING[shape]) if per_axis else (1, 1)     # how many axes the storage pays for, and how many can meet a wall
    storage = playing * _storage(pack, unit, dt)
    for strength in np.asarray(strengths, np.float64):
        parts = []
        for wave, stored in zip(unit, storage):
            G = np.zeros((1, wave.size, 3))
            G[0, :, :playing] = strength * wave[:, None]
            sequence = ScannerSequence(G=G, dt=dt)
            try:
                opened._check_band(sequence)
            except ValueError as refusal:
                if "temporal band" not in str(refusal):
                    raise
                parts.append((np.inf, share * np.exp(-1.0)))
                break
            loss = np.exp(-1.0)                                       # the largest S |ln S| there is
            if stored * strength ** 2 + share * loss > enough:
                across = np.zeros_like(G)
                across[0, :, 0] = np.sqrt(meeting) * strength * wave  # along one axis of the section: a tube and a ball have no better
                S = float(opened.replay(ScannerSequence(G=across, dt=dt))[0])
                if S > np.exp(-1.0):                                  # beyond that loss a weaker gradient has met the largest value already
                    loss = -S * np.log(min(S, 1.0))
            parts.append((stored * strength ** 2, share * loss))
        yield parts


def largest_gradient(pack, error):
    """The longest gradient vector (T/m), in any direction, at which every pulse pair reads within ``error``. It may lie above or below the header's
    ``G_max``, which is stated per axis: :func:`largest_per_axis`. Each of the three parts only grows with the gradient, so the first strength that fails
    ends the search."""
    return _search(pack, error, False)


def largest_per_axis(pack, error):
    """The number for a header's ``G_max`` (T/m per axis), with ``error`` beside it in ``fidelity.carries``: all three axes may play it at once and every
    pulse pair reads within ``error`` still. Shorter than :func:`largest_gradient`, by sqrt(3) where the storage decides."""
    return _search(pack, error, True)


def _search(pack, error, per_axis):
    if not 0 < error < 1:
        raise ValueError("error is between 0 and 1, a share of the signal at no gradient")
    low, high = 0.0, 1.0
    while gradient_error(pack, [high], per_axis=per_axis, enough=error)[0] <= error:
        low, high = high, 2.0 * high
    for _ in range(_HALVINGS):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if gradient_error(pack, [middle], per_axis=per_axis, enough=error)[0] <= error else (low, middle)
    return low
