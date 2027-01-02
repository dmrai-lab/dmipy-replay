"""Wall contact stored as a running sum (``boundary_local_time`` mode ``contact_sum``, CODEC_REGISTRY, section
"``contact_sum``").

A pack of this form keeps, for each ENTRY (one or several faces of walls, one diffusivity ``D``), the contact ``B(t)``
(metres: the log-weight of a relaxivity ``rho`` is MINUS ``rho B / D``) as whole units ``u`` summed up to each of
``J`` instants: ``n_j = round((B(t_j) - B(0)) / u)``, ``n_0 = 0``, stored as the growths ``g_j = n_j - n_(j-1)`` in
``bits`` bits, ``blt_growth_e<e>`` ``(N_w, ceil(J bits / 8))`` uint8, most significant bit first (the rule of the
position bands), and ``blt_start_e<e>`` ``(N_w,)`` float32, the contact at the window's start. Between two instants
``B`` is the straight line of the form. This module reads that form and nothing else:

* :func:`parse` / :func:`admit` / :func:`check_arrays`: the header and tensors, refused by name where they do not fit;
* :func:`local_time_at`: ``B`` (as a log-weight) at any instants, :func:`surface_logweight`: ``int chi dB`` against a
  gate, exact for a gate that changes anywhere inside an interval;
* :func:`scale_header`: the two similarities, for the views of :class:`~dmipy_replay.replay.replay.ReplayPack`.

SIGN. Every array of the older form holds a log-weight, MINUS the contact (``B <= 0``, the weight ``exp((rho/D) B)``).
This form stores the growth, which is positive. :func:`to_log_weight` is the one place that turns the sign; every read
(plain, gated, parallel, per instant, Bloch) goes through it.

Refusals are ``ValueError``\\ s whose message begins with the name (:class:`ContactRefused` ``.name``).
"""
import math
from dataclasses import dataclass

import numpy as np

MODE = "contact_sum"
BRIDGE = "bridge_dst"
INTERVAL_BOUND = 0.1            # rho sqrt(h / D): the line between two instants stands for the contact below it
_RTOL = 1e-9                    # of an instant, or of a promise, in a comparison
_PACK_ROWS = 1 << 14

_OLD_FORM_TENSORS = ("blt_bridge_dst", "blt_endpoint", "blt_band_scale", "blt_start")


class ContactRefused(ValueError):
    """A read or a header this reader refuses by name; ``name`` is the registry's word, the message begins with it."""

    def __init__(self, name, text):
        super().__init__(f"{name}: {text}")
        self.name = name


# ---- the header -------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Entry:
    """One entry of the list of faces: ``faces`` (names of the walls' sides it joins), their common ``D``, the ``unit``
    ``u`` (m), ``bits``, the largest growth stored, and the promises ``rho_max`` and ``kappa_bind_max`` (``None``
    where binding is not promised)."""
    index: int
    faces: tuple
    D: float
    unit: float
    bits: int
    largest_growth: int
    rho_max: float
    kappa_bind_max: float | None

    @property
    def strength_max(self):
        """The larger of the promised relaxivity and (where promised) the binding strength."""
        return self.rho_max if self.kappa_bind_max is None else max(self.rho_max, self.kappa_bind_max)


@dataclass(frozen=True)
class Header:
    """The parsed header: the ``entries`` and the instants ``grid`` ``(J + 1,)`` (``grid[0] = 0``, then ``t_1 .. t_J``,
    seconds from the window's start). ``interval`` is ``h`` for equal intervals and ``None`` for a list."""
    entries: tuple
    grid: np.ndarray
    interval: float | None

    @property
    def n_intervals(self):
        return int(self.grid.shape[0] - 1)

    @property
    def widths(self):
        return np.diff(self.grid)


def is_contact_sum(chan):
    """Whether a contact channel's metadata states this mode."""
    return isinstance(chan, dict) and chan.get("mode") == MODE


def refuse_unknown_mode(chan, where="compression.channels.boundary_local_time"):
    """An unknown ``mode`` of the contact channel is refused (an absent one is the older bridge form's header)."""
    mode = chan.get("mode") if isinstance(chan, dict) else None
    if mode is not None and mode not in (BRIDGE, MODE):
        raise ContactRefused("contact_mode_unknown", f"{where}.mode is {mode!r}; this reader reads {BRIDGE!r} and {MODE!r}")


def _number(block, key, where, *, positive=True, nullable=False):
    if key not in block:
        raise ContactRefused("contact_header_mismatch", f"{where}.{key} is missing: a stored value is never read as zero")
    v = block[key]
    if v is None and nullable:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or (v <= 0 if positive else v < 0):
        raise ContactRefused("contact_header_mismatch",
                             f"{where}.{key} must be a finite {'positive' if positive else 'nonnegative'} number, got {v!r}")
    return float(v)


def _integer(block, key, where, low):
    if key not in block:
        raise ContactRefused("contact_header_mismatch", f"{where}.{key} is missing")
    v = block[key]
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < low:
        raise ContactRefused("contact_header_mismatch", f"{where}.{key} must be an integer of at least {low}, got {v!r}")
    return int(v)


def parse(chan, *, where="compression.channels.boundary_local_time"):
    """The :class:`Header` of a ``contact_sum`` channel's metadata, refused by name where it does not hold together:
    ``contact_header_mismatch`` (a value missing or of the wrong kind; ``bits`` not 1 to 32 or too few for
    ``largest_growth``; ``n_intervals`` not the instants stated; a face in two entries; ``T`` not the last instant),
    ``contact_instants`` (both ``interval_s`` and ``instants_s``, or neither; a list not increasing) and
    ``contact_interval_too_coarse`` (equal intervals with ``max(rho_max, kappa_bind_max) sqrt(h / D) > 0.1`` for an
    entry)."""
    if not is_contact_sum(chan):
        raise ContactRefused("contact_mode_unknown", f"{where}.mode is {chan.get('mode')!r} here, not {MODE!r}")
    if ("interval_s" in chan) == ("instants_s" in chan):
        raise ContactRefused("contact_instants", f"{where} must state the instants either as equal intervals (interval_s) "
                             "or as a list (instants_s): " + ("both are given" if "interval_s" in chan else "neither is given"))
    n = _integer(chan, "n_intervals", where, 1)
    if "interval_s" in chan:
        h = _number(chan, "interval_s", where)
        grid = np.concatenate([[0.0], h * np.arange(1, n + 1)])
    else:
        h = None
        listed = chan["instants_s"]
        if not isinstance(listed, (list, tuple, np.ndarray)) or len(listed) == 0:
            raise ContactRefused("contact_header_mismatch", f"{where}.instants_s must be a nonempty list")
        t = np.asarray(listed, np.float64).reshape(-1)
        if len(t) != n:
            raise ContactRefused("contact_header_mismatch", f"{where}: n_intervals is {n} and instants_s lists {len(t)}")
        grid = np.concatenate([[0.0], t])
        if not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0.0):
            raise ContactRefused("contact_instants", f"{where}.instants_s must be finite, positive and strictly increasing")
    if chan.get("T") is not None:
        T = float(chan["T"])
        if abs(grid[-1] - T) > _RTOL * T:
            raise ContactRefused("contact_header_mismatch", f"{where}: the last instant is {grid[-1]:.9g} s and the window "
                                 f"lasts {T!r} s")
    listed_entries = chan.get("entries")
    if not isinstance(listed_entries, (list, tuple)) or not listed_entries:
        raise ContactRefused("contact_header_mismatch", f"{where}.entries must be a nonempty list of faces' entries")
    entries: list[Entry] = []
    seen: dict[str, int] = {}
    for e, raw in enumerate(listed_entries):
        here = f"{where}.entries[{e}]"
        if not isinstance(raw, dict):
            raise ContactRefused("contact_header_mismatch", f"{here} must be a mapping")
        faces = raw.get("faces")
        if not isinstance(faces, (list, tuple)) or not faces or any(not isinstance(f, str) for f in faces):
            raise ContactRefused("contact_header_mismatch", f"{here}.faces must be a nonempty list of face names")
        for f in faces:
            if f in seen:
                raise ContactRefused("contact_header_mismatch", f"face {f!r} is in entries {seen[f]} and {e}: a contact "
                                     "counted on two entries would be counted twice")
            seen[f] = e
        bits = _integer(raw, "bits", here, 1)
        if bits > 32:
            raise ContactRefused("contact_header_mismatch", f"{here}.bits is {bits}; the form stores 1 to 32 bits")
        largest = _integer(raw, "largest_growth", here, 0)
        if largest > (1 << bits) - 1:
            raise ContactRefused("contact_header_mismatch", f"{here}: largest_growth {largest} does not fit in {bits} bits")
        entry = Entry(e, tuple(faces), _number(raw, "D", here), _number(raw, "unit", here), bits, largest,
                      _number(raw, "rho_max", here, positive=False),
                      _number(raw, "kappa_bind_max", here, positive=False, nullable=True))
        if h is not None and entry.strength_max * math.sqrt(h / entry.D) > INTERVAL_BOUND * (1.0 + _RTOL):
            raise ContactRefused("contact_interval_too_coarse",
                                 f"{here}: max(rho_max, kappa_bind_max) sqrt(h / D) = "
                                 f"{entry.strength_max * math.sqrt(h / entry.D):.4g} is above {INTERVAL_BOUND} for equal "
                                 f"intervals of h = {h!r} s")
        entries.append(entry)
    return Header(tuple(entries), grid, h)


def is_band_tensor(name):
    """Whether a stored name belongs to the sine-band form of the contact."""
    return name in _OLD_FORM_TENSORS or (name.startswith("blt_b") and name[5:6].isdigit())


def _walked_leak(meta):
    """Where the pack says a wall lets water through: the walked permeability of its substrate, a table, or the column
    of permeability weights (a read at another permeability); ``None`` when it says nothing of the kind."""
    sub = meta.get("substrate")
    for wall in (sub.get("walls") or []) if isinstance(sub, dict) else []:
        if not isinstance(wall, dict):
            continue
        perm = wall.get("permeability")
        values = list(perm.values()) if isinstance(perm, dict) else ([perm] if isinstance(perm, (int, float)) else [])
        if any(isinstance(v, (int, float)) and v > 0 for v in values) or wall.get("permeability_table") is not None:
            return f"the wall {wall.get('name')!r} has a permeability"
    channels = (meta.get("compression") or {}).get("channels") or {}
    weights = channels.get("permeability_weights")
    if isinstance(weights, dict) and weights.get("declared") != "absent":
        return "the pack carries permeability weights"
    if (meta.get("replay_envelope") or {}).get("permeability_weights") is True:
        return "replay_envelope.permeability_weights is true"
    return None


def admit(meta, where, tensors=None):
    """The header-level admission of a pack's contact channel (:func:`parse`, then the rules that need the whole
    header): the mode is known; a pack of this form does not also carry the older one; every wall is closed
    (``contact_wall_not_closed``). ``tensors`` are the stored names, or ``None`` for
    a header alone."""
    chan = ((meta.get("compression") or {}).get("channels") or {}).get("boundary_local_time")
    if not isinstance(chan, dict) or chan.get("declared") == "absent":
        return
    refuse_unknown_mode(chan, f"{where}: compression.channels.boundary_local_time")
    names_known = tensors is not None
    bases = {str(t).rsplit("/", 1)[-1] for t in tensors or ()}
    new = any(b.startswith("blt_growth_e") for b in bases)
    if new and any(is_band_tensor(b) for b in bases):
        raise ContactRefused("contact_two_forms", f"{where}: the pack carries the contact as a running sum "
                             "(blt_growth_e*) and as sine bands (blt_bridge_dst / blt_b*, blt_start, blt_endpoint): one form")
    if new and not is_contact_sum(chan):
        raise ContactRefused("contact_header_mismatch", f"{where}: blt_growth_e* tensors are stored and the header's mode is "
                             f"{chan.get('mode')!r}")
    if not is_contact_sum(chan):
        return
    if any(is_band_tensor(b) for b in bases):
        raise ContactRefused("contact_two_forms", f"{where}: the header is of the running sum and sine-band tensors are stored")
    hdr = parse(chan, where=f"{where}: compression.channels.boundary_local_time")
    leak = _walked_leak(meta)
    if leak is not None:
        raise ContactRefused("contact_wall_not_closed", f"{where}: {leak}; the running sum is defined for walls that let no water through")
    if names_known:
        for en in hdr.entries:
            for name in (f"blt_growth_e{en.index}", f"blt_start_e{en.index}"):
                if name not in bases:
                    raise ContactRefused("contact_header_mismatch", f"{where}: the header lists entry {en.index} and the "
                                         f"tensor {name} is not stored")
        extra = sorted(b for b in bases if b.startswith(("blt_growth_e", "blt_start_e"))
                       and int(b.rsplit("_e", 1)[1]) >= len(hdr.entries))
        if extra:
            raise ContactRefused("contact_header_mismatch", f"{where}: the tensor {extra[0]} is stored for an entry the header "
                                 "does not list")


def contact_prefixes(arrays):
    """The window prefixes (``""``, ``"s0/"``, ...) under which ``arrays`` holds ``blt_growth_e0``."""
    return sorted({k[:len(k) - len("blt_growth_e0")] for k in arrays if k.rsplit("/", 1)[-1] == "blt_growth_e0"})


def check_arrays(chan, arrays):
    """The shapes of the stored tensors against the header: ``(N_w, ceil(J bits / 8))`` uint8 growths and
    ``(N_w,)`` starts for every entry, one walker count throughout (``contact_header_mismatch``). Reads shapes only; arrays
    without the contact tensors (a read that does not take them) pass."""
    hdr = parse(chan)
    for prefix in contact_prefixes(arrays):
        n_w = None
        for en in hdr.entries:
            g, s = arrays.get(f"{prefix}blt_growth_e{en.index}"), arrays.get(f"{prefix}blt_start_e{en.index}")
            if g is None or s is None:
                raise ContactRefused("contact_header_mismatch", f"entry {en.index}: blt_growth_e{en.index} and "
                                     f"blt_start_e{en.index} are both required")
            gs, ss = tuple(np.shape(g)), tuple(np.shape(s))
            want = -(-hdr.n_intervals * en.bits // 8)
            if len(gs) != 2 or gs[1] != want:
                raise ContactRefused("contact_header_mismatch", f"entry {en.index}: {hdr.n_intervals} growths of {en.bits} bits "
                                     f"take {want} bytes a walker and the tensor is shaped {gs}")
            if len(ss) != 1 or ss[0] != gs[0]:
                raise ContactRefused("contact_header_mismatch", f"entry {en.index}: blt_start_e{en.index} is shaped {ss} for "
                                     f"{gs[0]} walkers")
            if np.dtype(getattr(g, "dtype", np.uint8)) != np.uint8:
                raise ContactRefused("contact_header_mismatch", f"entry {en.index}: the growths are bit-packed uint8, not "
                                     f"{np.dtype(g.dtype)}")
            if n_w not in (None, gs[0]):
                raise ContactRefused("contact_header_mismatch", f"entries hold {n_w} and {gs[0]} walkers")
            n_w = gs[0]


# ---- decoding ---------------------------------------------------------------------------------------------------

def _unpack(packed, m, bits):
    """``(N, m)`` ``uint64`` growths of ``bits`` bits (1 to 32), most significant bit first."""
    packed = np.asarray(packed)
    if bits <= 25:
        from .compression import unpack_bits
        return unpack_bits(packed, bits, m).astype(np.uint64)
    out = np.empty((packed.shape[0], m), np.uint64)
    weights = (np.uint64(1) << np.arange(bits - 1, -1, -1, dtype=np.uint64))
    for i in range(0, packed.shape[0], 4096):
        flat = np.unpackbits(packed[i:i + 4096], axis=1)[:, :m * bits].reshape(-1, m, bits)
        out[i:i + 4096] = (flat.astype(np.uint64) * weights).sum(axis=2)
    return out


def _n_walkers(arrays, walkers, prefix):
    t = np.asarray(arrays[f"{prefix}blt_start_e0"])
    return t.shape[0] if walkers is None else t[walkers].shape[0]


def growths(arrays, hdr, e, walkers=None, *, prefix=""):
    """The growths ``g_j`` ``(N, J)`` of entry ``e`` (``int64``), of every walker or of ``walkers`` (a slice or an index array)."""
    en = hdr.entries[e]
    t = arrays[f"{prefix}blt_growth_e{e}"]
    if walkers is not None:
        t = np.asarray(t)[walkers]
    return _unpack(t, hdr.n_intervals, en.bits).astype(np.int64)


def sums(arrays, hdr, e, walkers=None, *, prefix=""):
    """The sums ``n_j`` ``(N, J + 1)`` (``int64``), ``n_0 = 0``: the cumulative growths, nothing else."""
    from .compression import _decoded_once

    def decode():
        g = growths(arrays, hdr, e, walkers, prefix=prefix)
        return np.concatenate([np.zeros((g.shape[0], 1), np.int64), np.cumsum(g, axis=1)], axis=1)
    if walkers is not None:
        return decode()
    return _decoded_once(arrays, "contact_sums", (prefix, e, hdr.entries[e].bits, hdr.n_intervals),
                         (f"{prefix}blt_growth_e{e}",), decode)


def starts(arrays, e, walkers=None, *, prefix=""):
    """``blt_start_e<e>`` ``(N,)`` float64: the contact (m) at the window's start."""
    t = np.asarray(arrays[f"{prefix}blt_start_e{e}"])
    return np.asarray(t if walkers is None else t[walkers], np.float64)


def contact_at(arrays, hdr, e, times, walkers=None, *, prefix=""):
    """``B_e(t) - B_e(0)`` of entry ``e`` at ``times`` (s from the window's start), ``(N, len(times))`` float64, positive and
    non-decreasing: the stored sum at an instant and the straight line between two. An instant beyond the last is refused
    (``contact_beyond_instants``)."""
    t = np.asarray(times, np.float64).reshape(-1)
    grid = hdr.grid
    tol = _RTOL * grid[-1]
    if t.size and (t.min() < -tol or t.max() > grid[-1] + tol):
        raise ContactRefused("contact_beyond_instants", f"the read at {float(t.min() if t.min() < -tol else t.max())!r} s is "
                             f"outside the stored instants, 0 to {grid[-1]:.9g} s")
    t = np.clip(t, 0.0, grid[-1])
    j = np.clip(np.searchsorted(grid, t, side="right") - 1, 0, hdr.n_intervals - 1)
    frac = (t - grid[j]) / (grid[j + 1] - grid[j])
    n = sums(arrays, hdr, e, walkers, prefix=prefix)
    return hdr.entries[e].unit * (n[:, j] + (n[:, j + 1] - n[:, j]) * frac[None, :])


def to_log_weight(growth_term):
    """THE sign: the log-weight of a relaxivity is MINUS the weighted contact. ``growth_term`` is
    ``sum_e (rho_e / D_e) * contact_e`` of the positive stored growth; what the older form stored (and every consumer
    here multiplies) is the log-weight."""
    return -np.asarray(growth_term, np.float64)


# ---- relaxivity of the entries ----------------------------------------------------------------------------------

def entry_relaxivities(hdr, rho=None, rho_over_D=None):
    """The relaxivity ``rho_e`` (m/s) each entry is read at, ``(n_entries,)``, refused by name where it does not hold:
    ``rho`` a number (every face), a sequence of one number per entry, or a mapping of face name to relaxivity (every
    face named, none unknown); two different relaxivities on the faces of one joined entry are refused
    (``contact_faces_joined``). ``rho_over_D`` (1/m) instead reads every entry at ``rho_e = rho_over_D D_e``, its OWN
    diffusivity. No ``rho``: the relaxivity of weight one, ``rho_e = D_e`` (the contact itself). Above the promise of
    the entry (``rho_e > rho_max``, the view's own) is refused (``contact_wall_above_promise``)."""
    n = len(hdr.entries)
    if rho is not None and rho_over_D is not None:
        raise ValueError("a read states its relaxivity either as rho or as rho / D, not both")
    if rho is None:
        ratio = 1.0 if rho_over_D is None else float(rho_over_D)
        out = np.array([ratio * en.D for en in hdr.entries], np.float64)
    elif isinstance(rho, dict):
        known = {f: en.index for en in hdr.entries for f in en.faces}
        unknown = sorted(set(rho) - set(known))
        if unknown:
            raise ContactRefused("contact_face_unknown", f"the pack has no face {unknown[0]!r}; its faces are {sorted(known)}")
        out = np.empty(n)
        for en in hdr.entries:
            asked = []
            for f in en.faces:
                if f not in rho:
                    raise ContactRefused("contact_face_unknown", f"no relaxivity is given for the face {f!r}: a missing "
                                         "value is not read as zero")
                asked.append(float(rho[f]))
            if any(a != asked[0] for a in asked):
                raise ContactRefused("contact_faces_joined", f"entry {en.index} joins the faces {list(en.faces)} (one "
                                     f"diffusivity, one sum) and the read asks {asked} m/s of them: one entry has one "
                                     "relaxivity")
            out[en.index] = asked[0]
    else:
        v = np.asarray(rho, np.float64)
        if v.ndim == 0:
            out = np.full(n, float(v))
        elif v.shape == (n,):
            out = v.copy()
        else:
            raise ValueError(f"rho is a number or one number per entry ({n}); got shape {v.shape}")
    if not np.all(np.isfinite(out)) or np.any(out < 0):
        raise ValueError("a relaxivity is finite and nonnegative")
    for en in hdr.entries:
        if rho is not None or rho_over_D is not None:
            if out[en.index] > en.rho_max * (1.0 + _RTOL) and out[en.index] > 0:
                raise ContactWall(en, out[en.index])
    return out


def _refuse_between(hdr, en, rho_e, j, what):
    if rho_e * math.sqrt(hdr.widths[j] / en.D) > INTERVAL_BOUND * (1.0 + _RTOL):
        raise ContactBetween(hdr, en, rho_e, j, what)


class ContactWall(ContactRefused):
    def __init__(self, en, rho_e):
        super().__init__("contact_wall_above_promise",
                         f"entry {en.index}: rho = {rho_e:.4g} m/s is above the promise rho_max = "
                         f"{en.rho_max:.4g} m/s (rho u / D = {rho_e * en.unit / en.D:.4g} against "
                         f"{en.rho_max * en.unit / en.D:.4g} at the writing)")


class ContactBetween(ContactRefused):
    def __init__(self, hdr, en, rho_e, j, what):
        super().__init__("contact_between_instants",
                         f"{what} falls between the instants {hdr.grid[j]:.6g} s and {hdr.grid[j + 1]:.6g} s of entry {en.index} "
                         f"and rho sqrt(h / D) = {rho_e * math.sqrt(hdr.widths[j] / en.D):.4g} is above {INTERVAL_BOUND}: the "
                         "straight line between two sums does not stand for the contact there")


@dataclass(frozen=True)
class ContactLimit:
    """A limit on the walk's rho / D and the entry and interval that determine its refusal."""

    max_over_D: float
    entry: Entry
    between: tuple[Header, int] | None = None

    def check(self, rho_over_D, rho):
        if rho_over_D > self.max_over_D * (1.0 + _RTOL):
            if self.between is None:
                raise ContactWall(self.entry, rho)
            hdr, j = self.between
            raise ContactBetween(hdr, self.entry, rho, j, "a gate that changes inside an interval, read here,")


# ---- reads ------------------------------------------------------------------------------------------------------

def local_time_at(arrays, chan, times, walkers=None, *, rho=None, rho_over_D=None, prefix=""):
    """The cumulative contact as a LOG-WEIGHT at ``times`` (s from the window's start), ``(N, len(times))``: MINUS
    ``sum_e (rho_e / D_e) (blt_start_e + u_e n_e(t))``, each entry at its own ``D``. Without ``rho`` the weight of every
    entry is one (``rho_e = D_e``): for one entry that is the older form's ``B`` at ``rho2 / D = 1``. A time between two
    instants is read on the straight line and is refused where ``rho_e sqrt(h / D_e) > 0.1`` for the interval holding it
    (``rho_max`` where no ``rho`` is given)."""
    hdr = parse(chan)
    rho_e = entry_relaxivities(hdr, rho, rho_over_D)
    t = np.asarray(times, np.float64).reshape(-1)
    at_instant = np.abs(t[:, None] - hdr.grid[None, :]).min(axis=1) <= _RTOL * hdr.grid[-1]
    if not at_instant.all():
        j = np.clip(np.searchsorted(hdr.grid, t, side="right") - 1, 0, hdr.n_intervals - 1)
        for en in hdr.entries:
            promised = rho_e[en.index] if (rho is not None or rho_over_D is not None) else en.rho_max
            for jj in np.unique(j[~at_instant]):
                _refuse_between(hdr, en, promised, int(jj), "a read between two instants")
    total = np.zeros((_n_walkers(arrays, walkers, prefix), t.size))
    for en in hdr.entries:
        w = rho_e[en.index] / en.D
        if w != 0.0:
            total = total + w * (starts(arrays, en.index, walkers, prefix=prefix)[:, None]
                                 + contact_at(arrays, hdr, en.index, t, walkers, prefix=prefix))
    return to_log_weight(total)


def interval_gate(chi, dt_gate, t0, grid):
    """The gate ``chi`` (samples held on their own grid ``dt_gate``, the last the readout, held over nothing; the window
    begins at ``t0`` on that clock) against the intervals of ``grid``: ``(mean, varies)``, each ``(J,)``: the mean of the
    gate over every interval (zero where it has no sample) and whether it changes inside it."""
    from .compression import _window_pieces
    chi = np.asarray(chi, np.float64).reshape(-1)
    if chi.size < 2:
        raise ValueError(f"a gate needs at least two samples (the last is the readout, held over nothing); got {chi.size}")
    T = float(grid[-1])
    c, lo, hi, _ = _window_pieces(chi[None, :-1, None], dt_gate, T, float(t0))
    c = c[0, :, 0]
    a, b = grid[:-1], grid[1:]
    overlap = np.clip(np.minimum(hi[:, None], b[None, :]) - np.maximum(lo[:, None], a[None, :]), 0.0, None)    # (pieces, J)
    width = b - a
    mean = (c[:, None] * overlap).sum(axis=0) / width
    mean2 = ((c ** 2)[:, None] * overlap).sum(axis=0) / width
    top = max(float(np.max(c ** 2)), 1e-300)
    return mean, (mean2 - mean ** 2) > 1e-12 * top


def _gated_growth(arrays, hdr, en, mean, walkers=None, *, prefix=""):
    g = growths(arrays, hdr, en.index, walkers, prefix=prefix).astype(np.float64)
    return en.unit * (g @ mean)


def contract_primitive(arrays, chan, gate, dt_gate, t0, D_walk):
    """Contract a gate at weight one and retain the bounds for applying a tissue's scalar relaxivity later.

    The caller has verified that each entry's diffusivity matches the walk's. The smallest wall promise
    and the tightest bound among the intervals where this gate changes both apply to the deferred read.
    """
    hdr = parse(chan)
    mean, varies = interval_gate(gate, dt_gate, t0, hdr.grid)
    wall = min(hdr.entries, key=lambda en: en.rho_max)
    limits: tuple[ContactLimit, ...] = (ContactLimit(wall.rho_max / D_walk, wall),)
    changed = np.flatnonzero(varies)
    if changed.size:
        widths = hdr.widths
        j = int(changed[np.argmax(widths[changed])])
        entry = min(hdr.entries, key=lambda en: en.D)
        ratio = INTERVAL_BOUND / (D_walk * math.sqrt(widths[j] / entry.D))
        limits += (ContactLimit(ratio, entry, (hdr, j)),)
    total = np.zeros(_n_walkers(arrays, None, ""))
    for en in hdr.entries:
        total = total + _gated_growth(arrays, hdr, en, mean)
    return to_log_weight(total), limits


def surface_logweight(arrays, chan, gate=None, dt_gate=None, *, t0=0.0, rho=None, rho_over_D=None, walkers=None, prefix=""):
    """The per-walker log-weight ``-sum_e (rho_e / D_e) int chi dB_e`` ``(N,)`` over a window (the whole window without a
    ``gate``). ``chi`` is integrated against the straight lines between the sums, EXACTLY, for a gate that changes anywhere
    inside an interval: ``int chi dB_e = u_e sum_j g_ej <chi>_j``, ``<chi>_j`` its mean over interval ``j``. A gate that
    changes inside an interval where ``rho_e sqrt(h / D_e) > 0.1`` is refused (``contact_between_instants``); a gate
    constant over each such interval is exact however long it is. ``rho`` / ``rho_over_D``: :func:`entry_relaxivities`."""
    hdr = parse(chan)
    rho_e = entry_relaxivities(hdr, rho, rho_over_D)
    total = np.zeros(_n_walkers(arrays, walkers, prefix))
    if gate is not None:
        mean, varies = interval_gate(gate, dt_gate, t0, hdr.grid)
    for en in hdr.entries:
        if rho_e[en.index] == 0.0:
            continue
        if gate is None:
            term = en.unit * sums(arrays, hdr, en.index, walkers, prefix=prefix)[:, -1].astype(np.float64)
        else:
            for j in np.flatnonzero(varies):
                _refuse_between(hdr, en, rho_e[en.index], int(j), "a gate that changes inside an interval, read here,")
            term = _gated_growth(arrays, hdr, en, mean, walkers, prefix=prefix)
        total = total + (rho_e[en.index] / en.D) * term
    return to_log_weight(total)


def require_walk_diffusivity(chan, D_walk):
    """A read that holds the contact once, at ``rho / D`` of the walk (:mod:`~dmipy_replay.replay.study` forms the contact at
    weight one and multiplies by ``rho / D_walk`` later), is right only where every entry's own ``D`` is the walk's; any
    other is refused (``contact_entry_diffusivity``). A contact of the older form passes."""
    if not is_contact_sum(chan):
        return
    if D_walk is None:
        raise ContactRefused("contact_entry_diffusivity", "this read multiplies the contact by rho / D of the walk and the pack "
                             "records no walk diffusivity to compare each entry's D with")
    for en in parse(chan).entries:
        if abs(en.D - float(D_walk)) > _RTOL * float(D_walk):
            raise ContactRefused("contact_entry_diffusivity", f"entry {en.index} has D = {en.D!r} and the walk's is "
                                 f"{float(D_walk)!r} m^2/s: this read weighs every entry by the walk's D")


# ---- views ------------------------------------------------------------------------------------------------------

def scale_header(chan, *, length=1.0, diffusivity=1.0):
    """``chan`` (a contact channel's metadata, changed in place) read at ``length`` times the size and ``diffusivity``
    times the diffusivity, by the two laws of the form: a view at ``s`` times the length and the same ``D`` has ``B`` and
    ``u`` times ``s``, every instant times ``s^2``, ``rho_max`` and ``kappa_bind_max`` divided by ``s``; a view at ``c``
    times the diffusivity and the same length has ``B`` and ``u`` unchanged, every instant divided by ``c``, ``rho_max``
    and ``kappa_bind_max`` times ``c``. Together (length ``s``, diffusivity ``c``): ``u`` and ``B`` times ``s``, instants times
    ``s^2 / c``, the maxima times ``c / s``, and each entry's ``D`` times ``c`` (a wall's relaxivity is read against the water's
    own ``D``). The stored ``blt_start_e*`` are metres of contact and are multiplied by ``length`` by the caller
    (:func:`scale_starts`); the growths are integers and do not move. Returns ``chan``."""
    s, c = float(length), float(diffusivity)
    clock = s * s / c
    if "interval_s" in chan:
        chan["interval_s"] = float(chan["interval_s"]) * clock
    else:
        chan["instants_s"] = [float(t) * clock for t in chan["instants_s"]]
    if chan.get("T") is not None:
        chan["T"] = float(chan["T"]) * clock
    for entry in chan["entries"]:
        entry["unit"] = float(entry["unit"]) * s
        entry["D"] = float(entry["D"]) * c
        entry["rho_max"] = float(entry["rho_max"]) * c / s
        if entry.get("kappa_bind_max") is not None:
            entry["kappa_bind_max"] = float(entry["kappa_bind_max"]) * c / s
    return chan


def scale_starts(arrays, length):
    """``arrays`` with every ``blt_start_e*`` multiplied by ``length`` (float64); every other tensor shared."""
    return {k: (np.asarray(v, np.float64) * float(length) if k.rsplit("/", 1)[-1].startswith("blt_start_e") else v)
            for k, v in arrays.items()}
