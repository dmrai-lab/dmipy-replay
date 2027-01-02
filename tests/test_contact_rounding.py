"""What the storage of wall contact does to a read: foretold from the file, taken out where that gains, and stated.

The walks are made here and their contact is known at every step, so a read of the stored bands is held against the same molecules."""
import copy
import functools
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay import contact_rounding as cr
from dmipy_replay.replay.compression import bridge_bands, surface_logweight_bridge
from dmipy_replay.replay.replay import ReplayPack
from mirrored_steps import TWO_LENGTHS, flights, mean_over_the_pore

D, R, T, N, STEPS = 2e-9, 5e-6, 0.025, 5000, 2048                          # D T / R^2 = 2
SHAPES = {"plates": 1, "tube": 2, "ball": 3}


@functools.cache
def walk(shape):
    """``(N, STEPS + 1)``: the contact (m) of water inside the shape, 2 d for every step that ends d beyond the wall."""
    d, fine = SHAPES[shape], 8
    rng, s = np.random.default_rng(d), np.sqrt(2 * D * T / STEPS / fine) / R
    x = rng.normal(size=(N, d))
    x *= (rng.random(N) ** (1 / d) / np.linalg.norm(x, axis=1))[:, None]
    met, out = np.zeros(N), np.zeros((N, STEPS + 1))
    for i in range(1, STEPS + 1):
        for _ in range(fine):
            x += s * rng.standard_normal((N, d))
            r = np.linalg.norm(x, axis=1)
            o = np.flatnonzero(r > 1)
            x[o] *= ((2 - r[o]) / r[o])[:, None]
            met[o] += 2 * (r[o] - 1)
        out[:, i] = met * R
    return out


def stored(contact, K, bits):
    """The writer's sine bands of a contact in two blocks of walkers: ``(arrays, channel)``. ``bits=None`` keeps floats."""
    n, M = contact.shape[0], contact.shape[1] - 1
    t = np.arange(M + 1) * T / M
    end = contact[:, -1]
    rest = contact - end[:, None] * t / T
    k = np.arange(1, K + 1)
    beta = -(rest @ (np.sqrt(2 / T) * np.sin(np.pi * np.outer(t, k) / T))) * T / M              # a log-weight: minus the contact
    arrays = {"blt_start": np.zeros(n, np.float32), "blt_endpoint": -end}
    if bits is None:
        return arrays | {"blt_bridge_dst": beta}, {"T": T, "K": K}
    block = (np.arange(n) >= n // 2).astype(np.int32)
    scale = np.stack([np.abs(beta[block == b]).max(axis=0) for b in (0, 1)]) / (2 ** (bits - 1) - 1)
    q = np.rint(beta / scale[block]).astype(np.int8)
    return arrays | {"blt_b0": q, "blt_band_scale": scale.astype(np.float32), "band_block": block}, \
        {"T": T, "K": K, "container": [{"bands": [0, K], "bits": 8}]}


GATES = {"from the start": [(0, 0.3)], "late": [(0.5, 1)], "twice": [(0, 0.2), (0.7, 0.9)]}


def gate(pieces, n=1000):
    on = np.zeros(n + 1)
    for a, b in pieces:
        on[int(a * n):int(b * n)] = 1
    return on, T / n


def reading(shape, K, bits, pieces, rho2_over_D, rho1_over_D=0.0, step_s=0.0):
    """``(signal of the same molecules, as read, the ContactError)``."""
    contact = walk(shape)
    arrays, chan = stored(contact, K, bits)
    on, dt = gate(pieces)
    other = 1.0 - on
    other[-1] = 0.0
    at = [int(round(x * STEPS)) for piece in pieces for x in piece]
    during = sum(contact[:, b] - contact[:, a] for a, b in zip(at[::2], at[1::2]))
    exact = np.exp(-rho2_over_D * during - rho1_over_D * (contact[:, -1] - during)).mean()
    logw = sum(surface_logweight_bridge(arrays, chan, rate, g, dt) for rate, g in ((rho2_over_D, on), (rho1_over_D, other)))
    found = cr.ContactRounding(N, D, step_s)
    found.add_window(arrays, chan, T, 0.0, (on, other), dt)
    return exact, logw, found.read(rho2_over_D, rho1_over_D, np.ones(N), logw)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("which", GATES)
@pytest.mark.parametrize("K, bits", [(80, 3), (200, 3), (200, 4), (200, 6), (80, None)])
def test_what_is_left_is_within_what_is_stated(shape, which, K, bits):
    for strength in (0.3, 1.0, 3.0, 6.0):
        exact, logw, error = reading(shape, K, bits, GATES[which], strength / R)
        signal = np.exp(logw - error.exponent).mean()
        assert abs(signal - exact) < error.error + 1e-3 * strength * 0.1                     # the made walk's own 2,048 instants
        assert error.taken_out == pytest.approx(np.exp(logw).mean() - signal, abs=1e-12)
        if error.taken_out > 0:
            assert error.error < error.taken_out
            assert abs(signal - exact) < abs(np.exp(logw).mean() - exact) + 0.002             # never worse for it
        else:
            np.testing.assert_array_equal(error.exponent, 0.0)


def test_the_taking_out_gains_where_the_bits_are_few():
    exact, logw, error = reading("ball", 200, 3, GATES["from the start"], 3.0 / R)
    signal = np.exp(logw - error.exponent).mean()
    as_read = np.exp(logw).mean() - exact
    assert as_read > 0.01 and abs(signal - exact) < 0.35 * as_read
    _, _, deep = reading("ball", 200, 8, GATES["from the start"], 0.3 / R)
    assert deep.taken_out == 0 and deep.error < 5e-4


def test_a_stored_zero_is_not_a_round_number():
    """Between plates most molecules meet no wall for long: their bands round to nothing, and less than step^2 / 12 is taken out for them."""
    contact = walk("plates")
    arrays, chan = stored(contact, 200, 3)
    on, dt = gate(GATES["late"])
    found = cr.ContactRounding(N, D, 0.0)
    found.add_window(arrays, chan, T, 0.0, (on, 0 * on), dt)
    assert (arrays["blt_b0"] == 0).mean() > 0.5
    assert np.all(found.taken[0] <= found.plain[0] * (1 + 1e-12)) and found.taken[0].mean() < 0.95 * found.plain[0].mean()
    during = contact[:, -1] - contact[:, STEPS // 2]
    true = ((surface_logweight_bridge(arrays, chan, 1.0, on, dt) + during) ** 2).mean()
    assert abs(found.taken[0].mean() + found.missing[0] - true) < abs(found.plain[0].mean() + found.missing[0] - true)


def test_the_missing_bands_follow_from_the_surface():
    """``(S / V) D^1.5 sqrt(2) w^-2.5`` for band after band, the surface read from the mean contact."""
    for shape in SHAPES:
        beta = stored(walk(shape), 400, None)[0]["blt_bridge_dst"]
        k = np.arange(60, 401)
        law = SHAPES[shape] / R * D ** 1.5 * np.sqrt(2) * (np.pi * k / T) ** -2.5
        assert (beta[:, k - 1] ** 2).mean(axis=0).sum() / law.sum() == pytest.approx(1.0, abs=0.12)


def test_the_shares_of_a_gate_are_those_of_the_read():
    on, dt = gate([(0.1, 0.35), (0.35, 0.5), (0.72, 0.9)])
    k = np.arange(1, 90)
    unit = {"blt_start": np.zeros(89), "blt_endpoint": np.zeros(89), "blt_bridge_dst": np.eye(89)}
    want = surface_logweight_bridge(unit, {"T": T, "K": 89}, 1.0, on, dt)
    np.testing.assert_allclose(cr._shares(cr._gate_edges(on, dt, T, 0.0), T, k), want, rtol=0, atol=1e-10 * np.abs(want).max())


def test_two_relaxivities_share_the_edges_of_their_gates():
    """``rho1 = rho2`` is one gate that never closes: at the window's ends nothing is rounded and nothing missing."""
    exact, logw, error = reading("tube", 80, 3, GATES["twice"], 1.0 / R, 1.0 / R)
    np.testing.assert_allclose(error.exponent, 0.0, atol=1e-9)
    assert error.taken_out == pytest.approx(0.0, abs=1e-9) and error.error < 3e-4
    assert np.exp(logw).mean() == pytest.approx(exact, rel=1e-6)
    exact, logw, error = reading("tube", 200, 3, GATES["twice"], 3.0 / R, 1.0 / R)
    assert abs(np.exp(logw - error.exponent).mean() - exact) < error.error


def decay(dims, rho, times, terms=60):
    """The water left between plates, in a tube or in a ball of half width 1 whose wall takes signal at ``rho`` (D = 1): the series of its modes."""
    from scipy.optimize import brentq
    from scipy.special import j0, j1

    at = {1: lambda k: k * np.sin(k) - rho * np.cos(k), 2: lambda k: k * j1(k) - rho * j0(k), 3: lambda k: (1 - rho) * np.sin(k) - k * np.cos(k)}[dims]
    grid = np.linspace(1e-6, terms * np.pi, 100001)
    values = at(grid)
    k = np.array([brentq(at, grid[i], grid[i + 1]) for i in np.flatnonzero(values[:-1] * values[1:] < 0)])
    share = {1: 2 * np.sin(k) ** 2 / k ** 2 / (1 + np.sin(2 * k) / 2 / k), 2: 4 * rho ** 2 / (k ** 2 * (k ** 2 + rho ** 2)),
             3: 6 * rho ** 2 / (k ** 2 * (k ** 2 + rho * (rho - 1)))}[dims]
    return (share * np.exp(-np.outer(times, k ** 2))).sum(1)


@pytest.mark.parametrize("dims", [1, 2, 3])
@pytest.mark.parametrize("h", [0.2, 0.4])
def test_what_the_walk_s_own_step_leaves_at_a_wall(dims, h):
    """At every moment, for weak walls and strong: too bright, by less than is stated, and for a weak wall not by much less."""
    pytest.importorskip("scipy", reason="the exact values need scipy")
    nodes, dt = 50, h ** 2 / 6
    made = [(chance, *flights(dims, h * length, nodes, 50)) for length, chance in TWO_LENGTHS]
    for rho in (0.1, 1.0, 5.0):
        hop = sum(chance * np.array([(weights * np.exp(-rho * met)) @ values for weights, met, _, values in found]) for chance, _, found in made)
        left, water, r = [], np.ones(nodes), made[0][1]
        for _ in range(int(2.0 / min(dims * rho, dims ** 2) / dt) + 1):
            water = hop @ water
            left.append(mean_over_the_pore(dims, r, water))
        times = dt * np.arange(1, len(left) + 1)
        exact = decay(dims, rho, times)
        stated = np.array([cr.left_by_the_step(rho, dims, t, S, dt, 1.0) for t, S in zip(times, exact)])
        used = (left - exact) / stated
        assert 0 < used.min() and used.max() < 1
        if rho == 0.1:
            assert used[np.argmin(abs(exact - np.exp(-1)))] > 0.5 / dims


def test_the_walk_s_own_step_is_stated():
    """By hand from the file: the mean contact, the time the gate is open and the signal the wall left. Only the gate whose relaxivity is not nought counts."""
    for rho2, rho1, seconds in ((2.0 / R, 0.0, T / 2), (2.0 / R, 1.0 / R, T), (0.0, 2.0 / R, T / 2)):
        (_, logw, without), (_, _, found) = (reading("ball", 200, None, GATES["late"], rho2, rho1, step_s=s) for s in (0.0, 1e-5))
        S = np.exp(logw).mean()                                                                            # floats: nothing is rounded
        surface = walk("ball")[:, -1].mean() / T / D
        by_hand = 2.0 / R * D * 1e-5 * -S * np.log(S) * (1.6 * surface + 0.75 / np.sqrt(D * seconds))
        assert found.error - without.error == pytest.approx(by_hand, rel=1e-5)


@pytest.mark.parametrize("nothing", [dict(seconds=0.0), dict(signal=1.0), dict(signal=0.0), dict(step_s=0.0), dict(rho_over_D=0.0)])
def test_no_step_no_time_or_no_loss_leaves_nothing(nothing):
    usual = dict(rho_over_D=1.0 / R, rate=3 * D / R, seconds=T, signal=0.5, step_s=1e-5, D=D)
    assert cr.left_by_the_step(**usual) == cr.left_by_the_step(**usual | {"rho_over_D": -1.0 / R}) > 0
    assert cr.left_by_the_step(**usual | nothing) == 0.0


@pytest.fixture(scope="module")
def pack():
    return dr.read_rpk(Path(__file__).parent / "data" / "cylinder.rpk", allow_uncertified=True)


def coarse(pack, limit=1e7):
    """The pack with the bands of its contact rounded once more, to numbers of 3 bits."""
    chan = pack.meta["compression"]["channels"]["boundary_local_time"]
    bands = bridge_bands(pack.arrays, chan)
    scale = np.abs(bands).max(axis=0) / 3
    meta = copy.deepcopy(pack.meta)
    meta["replay_envelope"]["tissue"]["rho2_over_D_max"] = limit
    meta["compression"]["channels"]["boundary_local_time"]["container"] = [{"bands": [0, bands.shape[1]], "bits": 8}]
    arrays = {k: v for k, v in pack.arrays.items() if not k.startswith(("blt_b", "band_block"))}
    return ReplayPack(arrays | {"blt_b0": np.rint(bands / scale).astype(np.int8), "blt_band_scale": scale[None].astype(np.float32)}, meta)


def test_every_route_takes_the_same_out_and_says_so(pack, monkeypatch):
    """The small pack has few bands and wide steps, so its statement is made smaller here than it is; the routes are what is looked at."""
    for name, small in (("LEFT_SHARE", 0.01), ("NOISE", 0.01), ("STEP_SHARES", (0.01, 0.01))):
        monkeypatch.setattr(cr, name, small)
    sequence, loose = dr.pgse([[1, 0, 0], [0, 0, 1]], 0.006, 0.02, bvalues=[5e8, 2e9]), coarse(pack)
    wall = dr.Tissue(rho2=2e-4)
    S = loose.replay(sequence, tissue=wall, complex_signal=True, tol=None)
    assert S.plan.contact_taken_out > S.plan.contact_error > 0
    assert "rounding taken out" in str(S.plan) and S.plan.as_dict()["contact_error"] == S.plan.contact_error
    w, ew, E = loose.walker_signals(sequence, tissue=wall, tol=None)
    prim = loose.walker_primitives(sequence)
    np.testing.assert_allclose(prim.signals(tissue=wall)[1], ew, rtol=1e-12)
    assert np.all(ew <= w * np.exp(float(wall.rho2) / loose.diffusivity * prim.contact) * (1 + 1e-12))


@pytest.mark.parametrize("one_water", [False, True])
def test_both_relaxivities_and_the_water_asked_for_are_counted(pack, monkeypatch, one_water):
    """A stimulated echo, whose stored period has a relaxivity of its own: what the plan says was taken out is the difference of the two means, over the walkers read."""
    for name, small in (("LEFT_SHARE", 0.01), ("NOISE", 0.01), ("STEP_SHARES", (0.01, 0.01))):
        monkeypatch.setattr(cr, name, small)
    loose, wall = coarse(pack), dr.Tissue(rho2=1e-4, rho1=3e-4)
    sequence = dr.pgste([[1, 0, 0]], 0.004, 0.012, bvalues=[1e9])
    met = loose.walker_primitives(sequence)
    w, read, _ = loose.walker_signals(sequence, tissue=wall, tol=None)
    plain = w * np.exp((wall.rho2 * met.contact + wall.rho1 * met.contact_t1) / loose.diffusivity)
    asked = met.contact_t1 < np.median(met.contact_t1) if one_water else np.ones(len(w), bool)            # the half that met the wall most, or all
    read = read / met.pathway                                                                             # a stimulated echo is half of the water; the plan speaks of the contact alone
    S = loose.replay(sequence, tissue=wall, tol=None, **({"compartment": asked} if one_water else {}))
    assert S.plan.contact_taken_out == pytest.approx((plain - read)[asked].sum() / w[asked].sum(), rel=1e-9)
    np.testing.assert_allclose(met.signals(tissue=wall)[1] / met.pathway, read, rtol=1e-12)


def test_a_read_without_a_wall_or_with_a_weak_one_keeps_its_bits(pack, monkeypatch):
    sequence = dr.pgse([[1, 0, 0], [0, 0, 1]], 0.006, 0.02, bvalues=[5e8, 2e9])
    still, weak = pack.replay(sequence), pack.replay(sequence, tissue=dr.Tissue(rho2=1e-6))
    assert still.plan.contact_error is None and "contact_error" not in still.plan.as_dict()
    assert weak.plan.contact_taken_out == 0 and 0 < weak.plan.contact_error < 1e-3
    monkeypatch.setattr(cr, "of_acquisition", lambda *a: None)
    np.testing.assert_array_equal(weak, pack.replay(sequence, tissue=dr.Tissue(rho2=1e-6)))


def test_a_wall_beyond_the_stored_numbers_is_refused_by_name(pack, monkeypatch):
    with pytest.raises(ValueError, match="contact_rounding_too_coarse: at rho / D = 2e\\+06 1/m .* may cost the signal"):
        reading("plates", 4, 2, GATES["from the start"], 10.0 / R)
    sequence = dr.pgse([[1, 0, 0]], 0.006, 0.02, bvalues=[5e8])
    monkeypatch.setattr(cr, "NOISE", 1e5)                                                                 # and a read of a pack says it too
    with pytest.raises(ValueError, match="contact_rounding_too_coarse: at rho / D = 5e\\+04 1/m .* may cost the signal"):
        coarse(pack).replay(sequence, tissue=dr.Tissue(rho2=1e-4))


def test_the_largest_wall_without_the_taking_out(pack):
    """The number for the header: at it a read is off by the error asked, above it by more, and a smaller error gives a smaller wall."""
    walls = [cr.largest_wall(pack, error) for error in (0.0005, 0.002, 0.01)]
    assert 0 < walls[0] < walls[1] < walls[2]
    assert cr.largest_wall(coarse(pack), 0.002) < 0.8 * walls[1]
    wide = coarse(pack)
    wide.meta["replay_envelope"]["tissue"]["rho2_over_D_max"] = 1e9
    limit = cr.largest_wall(wide, 0.01)
    still = [dr.ScannerSequence(G=np.zeros((1, 401, 3)), dt=end / 400) for end in 0.04 * np.arange(1, 13) / 12]
    errors = [wide.replay(s, tissue=dr.Tissue(rho2=f * limit * 2e-9), tol=None).plan.contact_error for f in (1.0, 1.5) for s in still]
    assert max(errors[:12]) <= 0.0101 and max(errors[12:]) > 0.01


def test_what_a_file_carries_and_what_it_was_ordered_for(pack):
    told = pack.limits["tissue.rho2_over_D_max"]
    assert told == {"carries": pack.rho2_over_D_max, "error": "not stated", "by": "not stated", "ordered_for": "not stated"}
    meta = copy.deepcopy(pack.meta)
    meta["fidelity"]["carries"] = {"tissue.rho2_over_D_max": {"error": 0.0025, "by": "contact_rounding/1"}}
    meta["provenance"]["ordered_for"] = {"max_surface_relaxivity_m_per_s": 1e-5, "length_s": 0.04}
    said = ReplayPack(pack.arrays, meta)
    assert said.limits["tissue.rho2_over_D_max"] == {"carries": pack.rho2_over_D_max, "error": 0.0025, "by": "contact_rounding/1", "ordered_for": 1e-5}
    assert said.limits["length_s"]["ordered_for"] == 0.04 and said.limits["acquisition.G_max"]["ordered_for"] == "not stated"
    sequence = dr.pgse([[1, 0, 0]], 0.006, 0.02, bvalues=[5e8])
    np.testing.assert_array_equal(said.replay(sequence, tissue=dr.Tissue(rho2=1e-6)), pack.replay(sequence, tissue=dr.Tissue(rho2=1e-6)))


def test_a_narrow_hump_is_not_stepped_over(pack):
    """At one moment the error rises with the wall and falls again when little signal is left. An error asked just below the top of that hump must end the
    search at its foot, and not at the rise of another moment beyond it."""
    wide = coarse(pack)
    wide.meta["walk_params"]["contact"] = "exact"                              # no step of the walk: its error rises for good
    stated = cr.stated_over_walks(wide, moments=4)                             # half the walk, where the hump is, its start and its end
    walls = np.geomspace(3e2, 3e6, 600)
    errors = np.array([stated(x) for x in walls])
    top = next(i for i in range(1, len(walls) - 1) if errors[i - 1] < errors[i] >= errors[i + 1])
    asked = (1 - 1e-4) * errors[top]
    above = np.flatnonzero(errors > asked)
    assert walls[above[above <= top + 5][-1]] / walls[above[0]] < 1.1 and errors[top + 20] < asked          # narrow, and walls behind it are read well
    assert cr.largest_wall(wide, asked, moments=4) == pytest.approx(walls[above[0]], rel=0.03)


def test_the_search_ends_at_the_first_failure():
    """A hump of a tenth, far below where the error rises for good."""
    def stated(x):
        return 0.3 if 7.0 < x < 7.7 else 1e-3 * x
    assert cr._first_failure(stated, 0.05, 1e-3) == pytest.approx(7.0, rel=1e-5)
    assert cr._first_failure(lambda x: 1e-3 * x, 0.05, 1e-3) == pytest.approx(50.0, rel=1e-5)
    assert cr._first_failure(lambda x: 1.0, 0.05, 1e-3) == 0.0


def test_the_step_of_a_walk_from_its_squared_contact():
    """One step of our two lengths from an even start before a flat wall, by quadrature: the mean squared contact over the mean, and what the wall takes from the squared displacement."""
    h, lengths = 0.3, ((0.7826711399286463, 0.8162277660168379), (1.6494724065761532, 0.18377223398316214))
    contact = squared = taken = 0.0
    nodes, weights = np.polynomial.legendre.leggauss(40)
    for length, chance in lengths:
        for c, wc in zip((nodes + 1) / 2, weights / 4):                            # the share of the step towards the wall: even from -1 to 1, and half of them go there
            u = length * h * c
            z, wz = u * (nodes + 1) / 2, u * weights / 2
            contact += chance * wc * (wz * 2 * (u - z)).sum()
            squared += chance * wc * (wz * (2 * (u - z)) ** 2).sum()
            taken += chance * wc * (wz * (u ** 2 - (u - 2 * z) ** 2)).sum()
    assert squared / contact == pytest.approx(cr.STEP_CUBED * h, rel=1e-4)
    assert contact == pytest.approx(h ** 2 / 6, rel=1e-4)                          # D dt, for a surface of one over a volume of one
    assert taken == pytest.approx(cr.STEP_CUBED / 4 * h * h ** 2 / 3, rel=1e-4)


def header(steps, blocks=50, duration=0.1, D=2e-9, rate=3e-3, n=40000):
    """The header of a walk of ``steps`` steps in all between walls that only reflect, its two sums without noise."""
    squared = cr.STEP_CUBED * np.sqrt(6 * D * duration / steps) * rate * duration
    return {"block": {"h": duration / blocks, "m": 3}, "T_max": duration, "n_walkers": n, "qv": {"local_time": squared, "positions": [2 * D * duration - squared / 2, 2 * D * duration, 2 * D * duration]}}


def test_the_step_is_believed_where_the_two_sums_agree():
    rate, D, block = 3e-3, 2e-9, 0.1 / 50
    for steps in (50, 100, 150, 200, 1000, 12345):
        assert cr.walk_step(header(steps), rate, D) == (pytest.approx(0.1 / steps, rel=1e-9), None)
    longest = block, cr.LONGEST_STEP
    for steps in (100, 200, 1000):
        for off in (0.95, 1.05):                                                   # one of the sums five per cent off
            for key in ("local_time", "positions"):
                changed = header(steps)
                if key == "local_time":
                    changed["qv"][key] *= off
                else:
                    changed["qv"][key][0] += (1 - off) * changed["qv"]["local_time"] / 2
                assert cr.walk_step(changed, rate, D) == longest
    assert cr.walk_step(header(125), rate, D) == longest                           # two and a half steps in a block
    assert cr.walk_step(header(253), rate, D)[0] == pytest.approx(0.1 / 253, rel=1e-9)
    leaking = header(1000)
    leaking["qv"]["positions"][0] += leaking["qv"]["local_time"] / 4                 # half of the water went through
    bare = header(1000)
    del bare["qv"]["positions"]
    for other in (leaking, bare, dict(header(1000), qv={})):
        assert cr.walk_step(other, rate, D) == longest
    assert cr.walk_step(header(1000), 0.0, D) == longest
    few = header(1000, n=20)                                                       # the noise of twenty walkers hides the same fault
    few["qv"]["local_time"] *= 1.05
    assert cr.walk_step(few, rate, D)[1] is None
    assert cr.walk_step(dict(header(1000), contact="exact"), rate, D) == (0.0, None) and cr.walk_step({}, rate, D) == (None, None)


def test_a_wall_that_leaks_is_charged_the_longest_step_and_the_read_says_so():
    sequence = dr.pgse([[1, 0, 0]], 2e-3, 1e-2, gradient_strengths=[0.01], slew_rate=1e4)
    data = Path(__file__).parent / "data"
    for name, said in (("slab_exchange.rpk", cr.LONGEST_STEP), ("sphere.rpk", None)):
        pack = dr.read_rpk(data / name, allow_uncertified=True)
        pack.meta["replay_envelope"]["tissue"]["rho2_over_D_max"] = 1e3
        plan = pack.replay(sequence, tissue=dr.Tissue(rho2=1e-7)).plan
        assert plan.contact_step == said and (said is None or said in str(plan)) and ("contact_step" in plan.as_dict()) == (said is not None)


@pytest.mark.parametrize("name", ["cylinder.rpk", "windows.rpk"])
def test_a_read_pays_for_the_step_the_file_s_sums_give(name):
    """The same file with and without its sums: what the error gains is the longer step's share, and nothing else."""
    pack = dr.read_rpk(Path(__file__).parent / "data" / name, allow_uncertified=True)
    chan, walk, D = pack.meta["compression"]["channels"]["boundary_local_time"], pack.meta["walk_params"], pack.diffusivity
    windows, w = list(pack._windows()), np.ones(pack.n_walkers)
    end = windows[-1][1] + windows[-1][2]
    gates = np.array([1.0, 0.0]), np.array([1.0, 0.0]), end
    known, unknown = (cr.of_acquisition(windows, chan, gates, len(w), D, header) for header in (walk, {**walk, "qv": {}}))
    met = sum(np.asarray(seg.arrays["blt_start"], float) - np.asarray(seg.arrays["blt_endpoint"], float) for seg, _, _ in windows)
    length = walk["qv"]["local_time"] / met.mean() / cr.STEP_CUBED
    assert known.step_s == pytest.approx(length ** 2 / 6 / D, rel=1e-9) and 0 < known.step_s < unknown.step_s == walk["block"]["h"]
    rate = 0.5 / met.mean()
    fewer, more = (found.as_it_is(rate, w, -rate * met) for found in (known, unknown))
    signal = float(np.exp(-rate * met - known.taken[0] * rate ** 2 / 2).mean())
    shares = [cr.left_by_the_step(rate, met.mean() / end, end, signal, step, D) for step in (known.step_s, unknown.step_s)]
    assert known.step_note is None and unknown.step_note == cr.LONGEST_STEP
    assert more - fewer == pytest.approx(shares[1] - shares[0], rel=1e-6)
