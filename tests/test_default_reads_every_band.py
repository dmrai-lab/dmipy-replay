"""A read without a stated tolerance reads every stored band and mode (``tol=None``).

The plan's fixed measure (``PLAN_TOL``, 0.25 of the pack's Monte-Carlo floor) can keep no band at all for a weak
read, and its stated error can then be smaller than the true one. The default of every public call is therefore the
full read; a caller who states ``tol=`` is read exactly as before.
"""
import hashlib
import importlib
import inspect
import pkgutil
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay.planning import PLAN_TOL

DATA = Path(__file__).parent / "data"
SHA256 = {
    "windows.rpk": "402adfa5b655c6da2ec488874e734414074343ff02b9874e9e238402a591df6b",
    "cylinder.rpk": "c7370ac806261324db3601d6e4622eb87b78a7761f5581ae50446a344f4508a4",
}
WEAK_B = 4e7          # s/m^2 = 0.04 ms/um^2


def _pack(name):
    assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == SHA256[name], name
    return dr.read_rpk(DATA / name, allow_uncertified=True)


def _weak_pgse():
    return dr.pgse([[1, 0, 0]], 2e-3, 20e-3, bvalues=[WEAK_B], n_t=400)


@pytest.mark.parametrize("name", ["windows.rpk", "cylinder.rpk"])
def test_a_weak_read_by_default_is_the_full_read_bit_for_bit(name):
    pack = _pack(name)
    seq = _weak_pgse()
    default = pack.replay(seq)
    full = pack.replay(seq, tol=None)
    planned = pack.replay(seq, tol=PLAN_TOL)
    assert np.array_equal(default, full)                       # bit for bit
    assert not np.array_equal(default, planned)                # the plan's read leaves bands out
    assert default.shape == planned.shape
    assert default.plan.bands_chosen == "full" and default.plan.K == pack.K
    assert planned.plan.K < pack.K                             # the old default kept fewer bands
    assert pack.plan(seq).K == pack.K                          # the plan names what the read does


def test_a_stated_tolerance_reads_as_it_did():
    """tol=0.25 is the plan's own read, equal to the one the old default gave; any other stated value reads its plan."""
    pack = _pack("windows.rpk")
    seq = _weak_pgse()
    a = pack.replay(seq, tol=0.25)
    assert a.plan.K == 2 and a.plan.tol == 0.25
    assert float(a.item()) == pytest.approx(0.99924279, abs=1e-8)     # pinned on the old default
    assert pack.plan(seq, tol=0.25).K == 2
    assert pack.plan(seq, tol=0.25).tol == 0.25


# Calls with a parameter called ``tol`` whose number is not the plan's tolerance: a harmonic truncation, or the columnar
# layout's own planner (it plans rows and bytes against its per-voxel floor and has no full-read form of ``tol``).
NOT_THE_PLANS_TOL = {
    "dmipy_replay.replay.pose_series.pose_series",
    "dmipy_replay.replay.replay.ReplayPack.pose_series",
    "dmipy_replay.replay.pose.analytic_pose_response",
    "dmipy_replay.replay.columnar.ColumnarPack.bands_for",
    "dmipy_replay.replay.columnar.ColumnarPack.modes_for",
    "dmipy_replay.replay.columnar.ColumnarPack.plan",
    "dmipy_replay.replay.columnar.ColumnarPack.image",
    "dmipy_replay.replay.columnar.ColumnarPack.image_study",
}


def _tol_signatures():
    out = {}
    for info in pkgutil.walk_packages(dr.__path__, "dmipy_replay."):
        if not info.name.startswith(("dmipy_replay.replay", "dmipy_replay.phantom")):   # the calls that read a pack
            continue
        try:
            mod = importlib.import_module(info.name)
        except ImportError:
            continue
        for name, obj in vars(mod).items():
            if name.startswith("_") or getattr(obj, "__module__", None) != mod.__name__:
                continue
            members = [(f"{mod.__name__}.{name}", obj)] if inspect.isfunction(obj) else []
            if inspect.isclass(obj):
                members += [(f"{mod.__name__}.{name}.{m}", f) for m, f in vars(obj).items()
                            if inspect.isfunction(f) and not m.startswith("_")]
            for qual, fn in members:
                p = inspect.signature(fn).parameters.get("tol")
                if p is not None and p.default is not inspect.Parameter.empty:
                    out[qual] = p.default
    return out


def test_every_public_signature_defaults_tol_to_none():
    found = _tol_signatures()
    wrong = {q: d for q, d in found.items() if d is not None and q not in NOT_THE_PLANS_TOL}
    assert not wrong, f"a public call defaults tol to something but None: {wrong}"
    # the guard sees the calls it is meant to guard
    assert found["dmipy_replay.replay.replay.ReplayPack.replay"] is None
    assert found["dmipy_replay.replay.remote.RemotePack.replay"] is None
    assert found["dmipy_replay.replay.study.walker_primitives"] is None
    assert found["dmipy_replay.phantom.partition.PartitionPhantom.replay_weighted"] is None
    assert not (NOT_THE_PLANS_TOL - set(found))             # the exceptions still exist: a stale entry fails


def test_plan_tol_is_still_the_number_for_a_plan():
    assert PLAN_TOL == 0.25
