"""A file that says itself that it kept no wall's contact whole: the user reads the writer's sentence, on every road to that contact."""
import copy
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay.contact_rounding import largest_wall
from dmipy_replay.replay.replay import ReplayPack

WHY = "the contact of this ring was kept at its inner wall only, so no read of wall contact is served"


@pytest.fixture(scope="module")
def pack():
    return dr.read_rpk(Path(__file__).parent / "data" / "cylinder.rpk", allow_uncertified=True)


def saying(pack, limit=0.0, why=WHY):
    meta = copy.deepcopy(pack.meta)
    meta["replay_envelope"].setdefault("tissue", {})["rho2_over_D_max"] = limit
    meta.setdefault("provenance", {})["wall_contact"] = why
    return ReplayPack(dict(pack.arrays), meta)


def without_columns(pack, channel, why=WHY):
    """The same file with the partial contact left out altogether, as it is published."""
    told = saying(pack, why=why)
    channels = told.meta["compression"]["channels"]
    channels.pop("boundary_local_time")
    if channel is not None:
        channels["boundary_local_time"] = channel
    return ReplayPack({k: v for k, v in told.arrays.items() if not k.startswith("blt_")}, told.meta)


def echo():
    return dr.pgse([[1, 0, 0]], 0.005, 0.02, bvalues=[1e9])


WALL = dr.Tissue(rho2=1e-6)


@pytest.mark.parametrize("read", [
    lambda p: p.replay(echo(), tissue=WALL),
    lambda p: p.replay(dr.pgste([[1, 0, 0]], 0.004, 0.012, bvalues=[1e9]), tissue=dr.Tissue(rho1=1e-6)),
    lambda p: p.walker_signals(echo(), tissue=WALL),
    lambda p: p.replay_bloch(echo(), tissue=WALL),
    lambda p: p.walker_primitives(echo()).signals(tissue=WALL),
], ids=["replay", "stored period", "walkers", "bloch", "study"])
def test_a_wall_read_gives_the_files_own_sentence(pack, read):
    with pytest.raises(ValueError, match="wall_contact_not_kept: " + WHY):
        read(saying(pack))


@pytest.mark.parametrize("channel", [None, {"declared": "absent"}], ids=["no channel", "declared absent"])
def test_the_sentence_stands_where_the_columns_were_left_out(pack, channel):
    bare = without_columns(pack, channel)
    np.testing.assert_array_equal(bare.replay(echo()), pack.replay(echo()))
    binding = dict(times=np.array([0.0, 0.01]), kappa=1e-6, tau=0.01, seed=1, T1_free=1.0, T2_free=0.1, T1_bound=1.0, T2_bound=1e-3)
    for read in (lambda p: p.replay(echo(), tissue=WALL), lambda p: p.walker_signals(echo(), tissue=WALL), lambda p: p.replay_bloch(echo(), tissue=WALL),
                 lambda p: p.walker_primitives(echo()).signals(tissue=WALL), lambda p: p.replay_binding(**binding)):
        with pytest.raises(ValueError, match="wall_contact_not_kept: " + WHY):
            read(bare)
        with pytest.raises(ValueError, match="no C2 channel|binding_contact_absent"):
            read(without_columns(pack, channel, why=None))


def test_binding_reads_that_contact_too(pack):
    times = dict(times=np.array([0.0, 0.01]), tau=0.01, seed=1, T1_free=1.0, T2_free=0.1, T1_bound=1.0, T2_bound=1e-3)
    with pytest.raises(ValueError, match="wall_contact_not_kept: " + WHY):
        saying(pack).replay_binding(kappa=1e-6, **times)
    saying(pack).replay_binding(kappa=0.0, **times)                          # nothing binds, no contact is read
    bound = dict(times, start="equilibrium", kappa=0.0, K=1e-8, window=0.01, tau=np.inf)        # nothing binds anew, but the start is drawn from the contact
    pack.replay_binding(**bound)
    with pytest.raises(ValueError, match="wall_contact_not_kept: " + WHY):
        saying(pack).replay_binding(**bound)


def test_what_reads_no_wall_is_served_as_before(pack):
    plain = pack.replay(echo())
    np.testing.assert_array_equal(saying(pack).replay(echo()), plain)
    np.testing.assert_array_equal(saying(pack).replay(echo(), tissue=dr.Tissue(rho2=0.0)), plain)


def test_the_sentence_counts_only_with_a_limit_of_nought(pack):
    """A file that serves walls and says something about them, and one of nought that says nothing."""
    limit = pack.rho2_over_D_max
    np.testing.assert_array_equal(saying(pack, limit, "both walls were counted").replay(echo(), tissue=WALL), pack.replay(echo(), tissue=WALL))
    for silent in (None, "", "  "):
        with pytest.raises(ValueError, match="beyond this pack's contact envelope"):
            saying(pack, why=silent).replay(echo(), tissue=WALL)


def test_no_wall_is_reckoned_for_such_a_file(pack):
    assert largest_wall(pack, 0.0025) > 0 and largest_wall(saying(pack), 0.0025) == 0.0


def test_short_pulses_and_the_running_sum(pack):
    """The roads that do not ask the header's limit: an idealised pair at window ends, one at listed instants, and contact kept as a running sum."""
    from test_ideal_pulses_at_a_wall import made, pair

    pulses = {"pulse_shape": "ideal", "notice": "Idealised pulses, not playable on a scanner", "echo_s": pack.T_window,
              "pulses": [{"time_s": t, "moment_rad_per_m": [q, 0.0, 0.0]} for t, q in ((0.0, 2e5), (pack.T_window, -2e5))]}
    with pytest.raises(ValueError, match="wall_contact_not_kept"):
        saying(pack).replay(pulses, tissue=WALL)
    assert saying(pack).replay(pulses)[0] > 0
    plates = saying(made()[0])
    with pytest.raises(ValueError, match="wall_contact_not_kept"):
        plates.replay(pair(2e5), tissue=dr.Tissue(rho2=1e-9))
    assert plates.replay(pair(2e5))[0] > 0
    summed = dr.read_rpk(Path(__file__).parent / "data" / "contact_sum" / "two_windows.rpk", allow_uncertified=True)
    with pytest.raises(ValueError, match="wall_contact_not_kept"):
        saying(summed).replay(dr.ScannerSequence(G=np.zeros((1, 401, 3)), dt=summed.T_window / 400), tissue=dr.Tissue(rho2=1e-9))