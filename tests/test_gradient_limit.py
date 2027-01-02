"""The gradient a file carries, from its own bands, steps and walk (:mod:`dmipy_replay.replay.gradient_limit`)."""
import copy
import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest
from dmipy_analytic.constants import GAMMA
from dmipy_analytic.restricted.matrix_method import MatrixPore

import dmipy_replay as dr
from dmipy_replay.replay import contact_rounding as cr, gradient_limit as gl
from dmipy_replay.replay.compression import band_phase_variances, band_projection
from dmipy_replay.replay.replay import ReplayPack
from mirrored_steps import ONE_LENGTH, TWO_LENGTHS, flights, mean_over_the_pore

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def pack():
    return dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)


def changed(pack, arrays=(), **parts):
    meta = copy.deepcopy(pack.meta)
    for path, value in parts.items():
        *where, last = path.split("__")
        block = meta
        for key in where:
            block = block[int(key) if isinstance(block, list) else key]
        block[last] = value
    return ReplayPack(dict(pack.arrays) | dict(arrays), meta)


def carried_density(width, strength, pulse, apart, dt, D, cells, lengths=TWO_LENGTHS):
    """Water between two plates, steps even over all directions: the density is carried, no molecule is drawn, and the step is the only fault."""
    x, edges = (np.arange(cells) + 0.5) * width / cells, np.arange(cells + 1) * width / cells
    hop = np.zeros((cells, cells))
    for length, chance in lengths:
        reach = length * np.sqrt(6.0 * D * dt)
        for image in range(-2, 3):
            for side in (1, -1):
                hop += chance * np.abs(np.diff(np.clip(((side * edges[None] + 2 * image * width - x[:, None]) / reach + 1) / 2, 0, 1), axis=1))
    hop = (hop + hop.T) / 2
    hop /= hop.sum(1, keepdims=True)
    half = np.exp(0.5j * GAMMA * strength * (x - width / 2) * dt)
    turn = half[:, None] * hop * half[None]
    water = np.ones(cells, complex) / cells
    for _ in range(round(pulse / dt)):
        water = water @ turn
    water = water @ np.linalg.matrix_power(hop, round((apart - pulse) / dt))
    for _ in range(round(pulse / dt)):
        water = water @ turn.conj()
    return abs(water.sum())


@pytest.mark.parametrize("width, strength, pulse", [(2e-6, 1.0, 0.01), (2e-6, 4.0, 0.01), (3e-6, 1.0, 0.01), (3e-6, 4.0, 0.002)])
def test_the_step_costs_what_is_stated(width, strength, pulse):
    """Plates of 2 and 3 um, a loss of a tenth to four fifths: hardly anything, and a twelfth of ``(h / a)^2 S |ln S|`` for steps of one length."""
    pytest.importorskip("scipy", reason="the exact values need scipy")
    D, dt, apart = 2e-9, 2.5e-5, 0.02
    n = round((apart + pulse) / dt)
    G = np.where(np.arange(n) * dt < pulse - 1e-9, strength, np.where(np.arange(n) * dt > apart - 1e-9, -strength, 0.0))
    exact = float(np.ravel(MatrixPore("plane", width, D, n_modes=60).signal(G, dt)).real[0])
    two, one = (carried_density(width, strength, pulse, apart, dt, D, 400, lengths) - exact for lengths in (TWO_LENGTHS, ONE_LENGTH))
    unit = 6 * D * dt / (width / 2) ** 2 * exact * -np.log(exact)
    assert abs(two) < gl.STEP_SHARE["plane"] * unit
    assert 0.75 < one / unit / 0.0835 < 1.01


def missing_loss(dims, h, lengths, nodes=40, angles=70):
    """The part of the loss per time that steps leave out under a long weak gradient, in a tube (2) or a ball (3) of radius 1, over ``h^2``: one mirrored step
    carries ``f(r) cos`` to ``(K f)(r) cos``, and the loss is the sum of the place's memory. Exact limits 7/96 and 8/175."""
    hop = 0.0
    for length, chance in lengths:
        r, found = flights(dims, h * length, nodes, angles)
        hop = hop + chance * np.array([(weights * cosine) @ values for weights, _, cosine, values in found])
    memory = np.linalg.solve(np.eye(nodes) - hop, r)
    loss = h ** 2 / 6 / dims * (mean_over_the_pore(dims, r, r * memory) - dims / (dims + 2) / 2)
    return (1 - loss / {2: 7 / 96, 3: 8 / 175}[dims]) / h ** 2


@pytest.mark.parametrize("dims, shape", [(2, "cylinder"), (3, "sphere")])
def test_the_share_of_tube_and_ball_by_the_operator_of_one_step(dims, shape):
    pytest.importorskip("scipy", reason="the exact values need scipy")
    shares = [missing_loss(dims, h, TWO_LENGTHS) for h in (0.3, 0.6)]
    assert 0.95 * gl.STEP_SHARE[shape] < max(shares) <= gl.STEP_SHARE[shape]
    assert missing_loss(dims, 0.3, ONE_LENGTH) == pytest.approx({2: 0.144, 3: 0.207}[dims], rel=0.02)              # what the numbers were while one length was taken


def test_the_two_lengths_are_the_simulator_s():
    for power, moment in ((2, 1), (4, 5 / 3), (6, 35 / 9)):
        assert sum(chance * length ** power for length, chance in TWO_LENGTHS) == pytest.approx(moment, rel=1e-12)
    simulator = importlib.util.find_spec("dmipy_sim")
    if simulator is None:
        pytest.skip("the walk's own lengths stand in the simulator")
    text = (Path(simulator.origin).parent / "math" / "step_law.py").read_text()
    law = {}                                                                                                       # the three lines alone: any version of the package will do
    exec("\n".join(re.findall(r"^PAIR_(?:SHORT|LONG|P_LONG) = .*$", text, re.MULTILINE)), {"np": np}, law)
    assert [law["PAIR_SHORT"], law["PAIR_LONG"], law["PAIR_P_LONG"]] == pytest.approx([TWO_LENGTHS[0][0], TWO_LENGTHS[1][0], TWO_LENGTHS[1][1]], rel=1e-12)


def test_the_three_parts_are_what_the_file_says(pack):
    """At a gradient so weak that hardly any signal is lost, and by hand from the stored steps, the bands' closed form and the loss."""
    strength = 0.3
    found = gl.gradient_error(pack, [strength])[0]
    n, T, D = gl._SAMPLES, pack.T_window, pack.diffusivity
    block = pack.meta["walk_params"]["block"]
    contact = float(np.mean(pack.arrays["blt_start"]) - np.mean(pack.arrays["blt_endpoint"]))
    h2 = (pack.meta["walk_params"]["qv"]["local_time"] / contact / cr.STEP_CUBED) ** 2                 # the mean squared contact of a step over the mean
    assert 6 * D * block["h"] / h2 == pytest.approx(31, abs=0.5)
    steps = np.asarray(pack.arrays["pos_band_scale"], float)
    steps = steps if steps.ndim == 3 else steps[None]
    by_hand = []
    for pulse, apart in gl.PAIRS:
        G = np.zeros((1, n, 3))
        G[0, 1:round(pulse * n) + 1, 0] = strength
        G[0, round(apart * n) + 1:round(apart * n) + round(pulse * n) + 1, 0] = -strength
        sequence = dr.ScannerSequence(G=G, dt=T / n)
        K, far = steps.shape[2], 4000
        W = GAMMA * band_projection(G, T / n, T, far)[0, 2:, 0]
        k = np.arange(1, far + 1)
        beyond = (W ** 2 * 2 * D * T ** 2 / (np.pi * k) ** 2)[K:].sum() / 2
        rounding = max((W[:K] ** 2 @ (steps[:, axis] ** 2).mean(0)) / 24 for axis in range(3))
        S = float(pack.replay(sequence)[0])
        by_hand.append(beyond + rounding - gl.STEP_SHARE["cylinder"] * h2 / (pore_radius(pack)) ** 2 * S * np.log(S))
    assert found == pytest.approx(max(by_hand), rel=0.02)


def pore_radius(pack):
    return pack.meta["substrate"]["walls"][0]["surface"]["radius"]


def test_the_largest_gradient_is_where_the_error_is_reached(pack):
    limits = [gl.largest_gradient(pack, error) for error in (0.001, 0.0025, 0.01)]
    assert 0 < limits[0] < limits[1] < limits[2]
    below, above = gl.gradient_error(pack, [0.995 * limits[1], 1.01 * limits[1]])
    assert below <= 0.0025 < above
    assert gl.largest_gradient(changed(pack, replay_envelope__acquisition__G_max=0.01), 0.0025) == limits[1]           # the header's own number has no say
    assert pack.meta["replay_envelope"]["acquisition"]["G_max"] != 0.01


def test_coarser_places_and_longer_steps_carry_less(pack):
    limit = gl.largest_gradient(pack, 0.0025)
    coarse = changed(pack, {"pos_band_scale": 8 * np.asarray(pack.arrays["pos_band_scale"])})
    assert gl._storage(coarse, *ones())[0] > gl._storage(pack, *ones())[0]
    assert gl.largest_gradient(changed(pack, walk_params__qv={}), 0.0025) < limit                 # the whole block for a step


def ones():
    G = np.zeros((1, 400))
    G[0, 1:101], G[0, 201:301] = 1.0, -1.0
    return G, 1e-4


@pytest.mark.parametrize("name, word", [("permeable.rpk", "gradient_limit_shape"), ("isolated_lumen.rpk", None), ("field.rpk", "gradient_limit_shape")])
def test_only_a_single_closed_pore_has_the_number(name, word):
    other = dr.read_rpk(DATA / name, allow_uncertified=True)
    if word is None:
        with pytest.raises(ValueError, match="gradient_limit_"):
            gl.largest_gradient(changed(other, substrate=None), 0.0025)
        return
    with pytest.raises(ValueError, match=word):
        gl.largest_gradient(other, 0.0025)


def test_what_moves_the_number_is_refused(pack):
    with pytest.raises(ValueError, match="gradient_limit_view"):
        gl.largest_gradient(pack.at_length_scale(2.0), 0.0025)
    with pytest.raises(ValueError, match="gradient_limit_step"):
        gl.largest_gradient(changed(pack, walk_params__block={}), 0.0025)
    with pytest.raises(ValueError, match="gradient_limit_shape"):
        gl.largest_gradient(changed(pack, substrate__walls__0__permeability={"in_to_out": 1e-5, "out_to_in": 1e-5}), 0.0025)
    with pytest.raises(ValueError, match="gradient_limit_class"):
        gl.largest_gradient(changed(pack, replay_envelope__class={"G_max": [1, 1, 1]}), 0.0025)
    with pytest.raises(ValueError, match="between 0 and 1"):
        gl.largest_gradient(pack, 0.0)


def test_a_stronger_gradient_is_never_told_to_cost_less(pack):
    """Where the signal is gone the step costs it nothing, but a weaker gradient the number also promises meets the full cost."""
    slow = changed(pack, walk_params__qv={})                                                     # the whole block for a step
    strengths = np.geomspace(0.05, 2.0, 12)
    errors = gl.gradient_error(slow, strengths)
    assert np.all(np.isfinite(errors)) and np.all(np.diff(errors) >= 0)


def test_what_the_band_refuses_has_no_finite_error(pack):
    assert gl.gradient_error(pack, [1e4])[0] == np.inf


def test_the_half_width_of_each_shape(pack):
    assert gl._closed_pore(pack) == ("cylinder", pore_radius(pack))
    plates = {"id": "analytic/box1d", "walls": [], "seeding": {"pools": [1]},
              "domain": {"box_min": [0.0, -1e-4, -1e-4], "box_max": [2e-5, 1e-4, 1e-4], "boundary": ["reflect", "open", "open"]}}
    assert gl._closed_pore(changed(pack, substrate=plates)) == ("plane", 1e-5)


@pytest.mark.parametrize("name", ["plane_linear_field.rpk", "cylinder.rpk", "sphere.rpk"])
@pytest.mark.parametrize("axes", [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 1, 1), (-1, 0.3, 2)])
def test_the_number_is_a_length_and_holds_in_every_direction(name, axes):
    """Plates, a tube and a ball, the gradient of one length turned: bands, rounding and step by hand along that direction, never more than is stated."""
    pore = dr.read_rpk(DATA / name, allow_uncertified=True)
    length = 0.3
    stated = gl.gradient_error(pore, [length])[0]
    shape, half = gl._closed_pore(pore)
    n, T, D = gl._SAMPLES, pore.T_window, pore.diffusivity
    u = np.array(axes) / np.linalg.norm(axes)
    steps = np.asarray(pore.arrays["pos_band_scale"], float)
    steps = (steps if steps.ndim == 3 else steps[None])
    for pulse, apart in gl.PAIRS:
        wave = np.zeros(n)
        wave[1:round(pulse * n) + 1] = length
        wave[round(apart * n) + 1:round(apart * n) + round(pulse * n) + 1] = -length
        G = (wave[:, None] * u)[None]
        per_band, whole = band_phase_variances(G, T / n, T, steps.shape[2], D)
        W = GAMMA * band_projection(G, T / n, T, steps.shape[2])[0, 2:]
        met = G * {"plane": [1, 0, 0], "cylinder": [1, 1, 0], "sphere": [1, 1, 1]}[shape]                       # the part that meets a wall; the rest is free water's loss
        S = min(float(pore.replay(dr.ScannerSequence(G=met, dt=T / n))[0]), 1.0)
        cost = -S * np.log(S) if S > np.exp(-1) else np.exp(-1)
        here = (whole[0] - per_band.sum()) / 2 + (W ** 2 * (steps ** 2).mean(0).T).sum() / 24 + gl.STEP_SHARE[shape] * (gl._step(pore, shape, half) / half) ** 2 * cost
        assert here <= stated * (1 + 1e-6) + 2e-5


@pytest.mark.parametrize("name, meeting", [("plane_linear_field.rpk", 1), ("cylinder.rpk", 2), ("sphere.rpk", 3)])
def test_three_axes_at_once_are_what_the_per_axis_number_pays_for(name, meeting):
    """Three times the storage of one axis, and the walls met by one, two or three of them: by hand from the two parts told apart by a walk without a step."""
    pore = dr.read_rpk(DATA / name, allow_uncertified=True)
    tiny = changed(pore, walk_params__block__h=1e-25, walk_params__qv={})                                               # no step to speak of: the storage alone
    G = 0.2
    storage = gl.gradient_error(tiny, [G])[0]
    assert gl.gradient_error(tiny, [G], per_axis=True)[0] == pytest.approx(3 * storage, rel=1e-6)
    wall = gl.gradient_error(pore, [G], per_axis=True)[0] - 3 * storage
    assert gl.step_error(pore, G) == pytest.approx(wall, rel=0.02)
    at_length = gl.gradient_error(pore, [np.sqrt(meeting) * G])[0] - meeting * storage
    assert wall == pytest.approx(at_length, rel=0.02)
    per_axis, length = gl.largest_per_axis(pore, 0.0025), gl.largest_gradient(pore, 0.0025)
    assert length / np.sqrt(3) * 0.995 <= per_axis < length / (0.995 if meeting == 1 else 1.2)
    assert gl.gradient_error(pore, [per_axis], per_axis=True)[0] <= 0.0025 < gl.gradient_error(pore, [1.01 * per_axis], per_axis=True)[0]


def carrying(pack, per_axis, length):
    """``pack`` as the stamp leaves it: the number for each axis in the envelope, the vector's length beside it."""
    fidelity = dict(pack.meta["fidelity"], carries={"acquisition.G_max": {"error": 0.0025, "by": "gradient_limit/1"},
                                                    "acquisition.G_length": {"value": length, "error": 0.0025, "by": "gradient_limit/1"}})
    return changed(pack, replay_envelope__acquisition__G_max=per_axis, fidelity=fidelity)


def turned(strength, axes, slew=50.0):
    """A pulse pair whose vector is ``strength`` long along ``axes``, in the 40 ms of the small pack."""
    u = np.array(axes, float)
    return dr.pgse([u / np.linalg.norm(u)], 0.005, 0.02, gradient_strengths=[strength], slew_rate=slew)


def test_a_gradient_passes_by_its_axes_or_by_its_length(pack):
    """0.1 T/m per axis, 0.18 in any one direction."""
    stamped = carrying(pack, 0.1, 0.18)
    for strength, axes in ((0.099, (1, 0, 0)), (0.17, (1, 1, 1)), (0.17, (1, 0, 0)), (0.179, (1, 2, 0))):                # within the axes; within both; by the length alone, twice
        np.testing.assert_array_equal(stamped.replay(turned(strength, axes)), pack.replay(turned(strength, axes)))
    with pytest.raises(ValueError, match=r"0\.19 T/m on one axis, beyond the G_max = 0\.1 T/m per axis .* 0\.19 T/m in all, beyond the 0\.18 T/m it carries in any one direction"):
        stamped.replay(turned(0.19, (1, 0, 0)))
    with pytest.raises(ValueError, match=r"0\.115\d* T/m on one axis.* 0\.2 T/m in all"):
        stamped.replay(turned(0.2, (1, 1, 1)))                                                                                    # no axis beyond the length, the vector is
    with pytest.raises(ValueError, match="beyond the G_max = 0.1 T/m per axis"):
        changed(pack, replay_envelope__acquisition__G_max=0.1).replay(turned(0.17, (1, 0, 0)))                                       # a file that states no length goes by its axes
    wide = carrying(pack, 0.12, 0.18)
    wide.replay(turned(0.205, (1, 1, 1)))                                                                                          # longer than the length, and every axis within its own
    assert stamped.limits["acquisition.G_length"] == {"carries": 0.18, "error": 0.0025, "by": "gradient_limit/1", "ordered_for": "not stated"}
    assert "acquisition.G_length" not in pack.limits


def test_a_view_moves_the_length_as_it_moves_the_axes(pack):
    stamped = carrying(pack, 0.1, 0.18)
    for view, factor in ((stamped.at_length_scale(2.0), 0.5), (stamped.at_length_scale(0.5), 2.0), (stamped.at_diffusivity(0.8 * pack.diffusivity), 0.8)):
        assert view.envelope.G_max == pytest.approx(0.1 * factor)
        assert view.limits["acquisition.G_length"]["carries"] == pytest.approx(0.18 * factor)
    assert stamped.limits["acquisition.G_length"]["carries"] == 0.18
    half = stamped.at_length_scale(0.5)
    half.replay(turned(0.35, (1, 0, 0), slew=200.0))
    with pytest.raises(ValueError, match="in any one direction"):
        half.replay(turned(0.37, (1, 0, 0), slew=200.0))


@pytest.mark.parametrize("name, steps, near", [("plane_linear_field.rpk", 2, 1e-9), ("cylinder.rpk", 31, 0.03), ("sphere.rpk", 10, 0.05)])
def test_the_step_is_read_from_the_sums_of_the_walk(name, steps, near):
    """Both sums of the header give it, the order of the stored moments has no say, and a header that does not settle it is charged the whole block."""
    pore = dr.read_rpk(DATA / name, allow_uncertified=True)
    shape, half = gl._closed_pore(pore)
    block, D = pore.meta["walk_params"]["block"], pore.diffusivity

    def in_a_block(**change):
        return 6 * D * block["h"] / gl._step(changed(pore, **change), shape, half) ** 2

    assert in_a_block() == in_a_block(walk_params__block__m=0) == pytest.approx(steps, rel=near)
    for alone in (dict(walk_params__qv__local_time=None), dict(walk_params__contact="exact")):                        # the displacements alone
        assert in_a_block(**alone) == pytest.approx(steps, rel=near)
    assert in_a_block(walk_params__qv={}) == in_a_block(walk_params__qv__local_time=1.0) == pytest.approx(1)
