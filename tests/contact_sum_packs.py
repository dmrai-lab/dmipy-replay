"""The real pack of the contact-sum tests, re-encoded by the test encoder: the trajectories of 600 walkers of the
published cylinder-surface pack (``data/contact_sum/cylinder_subset.rpk``, cut by ``make_cylinder_subset.py``), a wall
contact derived from them, and that one contact stored in each form: sine bands (the older one) and a running sum.

The published pack stores no contact. The contact here is the local time of the stored trajectory at a ring of radius
``WALL_R`` (``D / eps`` times the time spent within ``eps / 2`` of it, from the walk's block ends): a real trajectory, an
invented contact, the same in both forms, which is what a read of the two forms side by side needs."""
import copy
import hashlib
from pathlib import Path

import numpy as np

from contact_sum_encoder import assemble, encode_entry, sine_bands
from dmipy_replay import read_rpk
from dmipy_replay.replay.compression import positions_at
from dmipy_replay.replay.replay import ReplayPack

DATA = Path(__file__).parent / "data" / "contact_sum"
SUBSET_SHA256 = "0afc9fedc390391f298a58288a6b2693907b9e38df715a7d148dbf8a68abbcfc"
D_WALK = 8e-10
T = 0.125
WALL_R, EPS = 2.83e-6, 2e-8


def subset():
    path = DATA / "cylinder_subset.rpk"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SUBSET_SHA256
    return read_rpk(path, allow_uncertified=True)


def derived_contact(pack, n_blocks=1512):
    """``(t, B)``: the contact (m) of every walker at the walk's block ends, ``B(0) = 0``."""
    t = np.linspace(0.0, T, n_blocks + 1)
    pos = positions_at(pack.arrays, dict(T=T), t, smoothed=True)
    r = np.hypot(pos[..., 0], pos[..., 1])
    inside = (np.abs(r - WALL_R) < EPS / 2).astype(np.float64)
    dt = np.diff(t)
    B = np.concatenate([np.zeros((r.shape[0], 1)), np.cumsum(D_WALK / EPS * inside[:, :-1] * dt[None, :], axis=1)], axis=1)
    return t, B


def _meta(pack, chan, rho_max):
    meta = copy.deepcopy(pack.meta)
    meta["compression"]["channels"]["boundary_local_time"] = chan
    env = meta["replay_envelope"]
    env.pop("class", None)               # a class pack is read as a ReplayPack only; this one is a made pack, certified by no one
    env["surface_relaxivity"] = True
    env["tissue"] = {"rho2_over_D_max": rho_max / D_WALK}
    return meta


def with_running_sum(pack, t, B, *, J=8, rho_max=2e-6, bits=None, unit=None):
    """``pack`` with its contact stored as a running sum at ``J`` equal intervals of the window."""
    idx = np.rint(np.arange(J + 1) * (len(t) - 1) / J).astype(int)
    unit = 0.0049 * D_WALK / rho_max if unit is None else unit
    arrays, chan = assemble([encode_entry(B[:, idx], unit, bits=bits, faces=("cylinder.inside",), D=D_WALK, rho_max=rho_max)],
                            n_intervals=J, interval_s=T / J)
    return ReplayPack({**pack.arrays, **arrays}, _meta(pack, chan, rho_max), source=str(pack.source))


def with_bands(pack, t, B, *, K=300, rho_max=2e-6):
    """``pack`` with the same contact stored as float sine bands (the older form), at depth ``K``."""
    a, e, beta = sine_bands(B, t, K, T)
    arrays = dict(blt_start=a.astype(np.float32), blt_endpoint=e.astype(np.float32), blt_bridge_dst=beta.astype(np.float32))
    chan = dict(mode="bridge_dst", K=K, T=T, dtype="float32")
    return ReplayPack({**pack.arrays, **arrays}, _meta(pack, chan, rho_max), source=str(pack.source))
