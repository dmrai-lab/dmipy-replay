"""A lumen read on a rung whose view ends before the echo states what it leaves out: the dropped phase is bounded
(``ObjectRead.dropped``, radius not diameter, along the axis by the rms of the free axial walk), the relaxation and contact
are completed on the full gate, a bound above the rung's own cap is refused by name (``reuse_rung_too_short``), and a bound
of exactly 0 (a gradient that is zero after the view's end, an echo within the walk) leaves every number as it was.

Rungs are the committed one-cylinder fixture (``cylinder.rpk``, r = 2 um, T = 40 ms, D = 2e-9) and a synthetic header-only
variant of it with the length of a real rung (walk 0.2209 s, top radius 1.797 um). The 'longer walk' of the containment test
is an independent numpy walk of the same disc with the same sequence (fixed seed): the fixture walks only 40 ms."""
import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest

from dmipy_analytic.constants import GAMMA

from dmipy_replay import sequences
from dmipy_replay.replay import reuse as ru, surface_read as sr
from dmipy_replay.replay.container import read_safetensors, write_safetensors

DATA = Path(__file__).parent / "data"
CYL = DATA / "cylinder.rpk"                        # r = 2 um, T = 40 ms, D = 2e-9, err_max 2.03e-3
OFF = ru.FieldSetting(7.0, (1.0, 0.0, 0.0), 0.0, 0.0)
CYL_SHA256 = "c7370ac806261324db3601d6e4622eb87b78a7761f5581ae50446a344f4508a4"
CHI_COLS = np.array([1.2e-7, 2.5e-7])
A, D, TE = 1.6e-6, 2e-9, 0.04                      # at s = 0.8 the view walks 40 ms * 0.64 = 25.6 ms: the prefix of 0.64 TE
T_VIEW = 0.04 * 0.8 ** 2


def _refused(name):
    return pytest.raises(ru.ReuseRefusal, match=rf"^{name}: ")


def _ladder(tmp_path, *, cap=3.0, shard=CYL, top=2e-6, lo=1.5e-6):
    """A one-rung ladder of ``shard`` stating the numerical cap ``cap`` (``fidelity.target_floor``)."""
    rungs = tmp_path / "rungs"
    rungs.mkdir(exist_ok=True)
    if shard == CYL:
        assert sr.file_sha256(shard) == CYL_SHA256
    arrays, header = read_safetensors(shard)
    meta = json.loads(header["rpk"])
    meta["fidelity"]["target_floor"] = cap
    dest = rungs / "rung.rpk"
    write_safetensors(dest, arrays, dict(header, rpk=json.dumps(meta)))
    doc = dict(format="pore_ladder/1", rungs=[dict(id="r", top_m=top, lo_m=lo, shards=[
        dict(file="rung.rpk", sha256=sr.file_sha256(dest))])])
    path = tmp_path / "pore_ladder.json"
    path.write_text(json.dumps(doc))
    return ru.PoreLadder.load(path, sr.file_sha256(path), rungs)


def _lumen(a, *, c1=None, c0=None, rotation=np.eye(2)):
    own = np.zeros(12)
    own[6] = own[7] = 0.5 * np.log(1 / 0.7)
    return dict(a=a, c0=np.zeros(12) if c0 is None else c0, c1=np.zeros((12, 2)) if c1 is None else c1, own=own,
                rest_bound=np.array([1e-3, 2e-3]), rotation=rotation, chi=CHI_COLS)


def _seq(lobes, *, TE=TE, n_meas=1):
    """A balanced spin-echo-like sequence on the pgse grid with the gradient set by hand: ``lobes`` is a list of
    ``(axis, t0, t1, g)`` (s, T/m) written to every measurement's ``G`` (the 180 pulse at TE/2 folds the sign of the
    second half into ``G_eff``)."""
    q = sequences.pgse([[1.0, 0.0, 0.0]] * n_meas, 0.005, 0.03, gradient_strengths=[0.0] * n_meas, TE=TE)
    G = np.zeros(np.asarray(q.G).shape, np.float32)
    dt = float(q.dt)
    for axis, t0, t1, g in lobes:
        G[:, int(round(t0 / dt)):int(round(t1 / dt)), axis] = g
    return dataclasses.replace(q, G=G)


# ---- the bound, in closed form --------------------------------------------------------------------------------------

def test_the_transverse_bound_is_gamma_radius_times_the_integral_of_the_dropped_gradient():
    """The dropped phase of a walker at most gamma |x| int |G_perp|, |x| <= a from the lumen's CENTRE: the RADIUS, not the
    diameter (the diameter bounds a position from a wall point or the difference of two walkers). Piecewise-constant
    gradient, so the integral is exact: the view's end falls inside a sample and counts for its part after the end."""
    seq = _seq([(0, 0.002, 0.010, 0.3), (0, 0.030, 0.038, 0.3), (1, 0.034, 0.036, 0.1)])
    dt = float(seq.dt)
    G = np.asarray(seq.G_eff, np.float64)[0]
    j = np.arange(int(seq.echo_idx))
    span = np.clip((j + 1) * dt - np.maximum(j * dt, T_VIEW), 0.0, None)          # each sample's part after T_VIEW
    want = GAMMA * A * float(np.hypot(G[j, 0], G[j, 1]) @ span)
    got = ru.dropped_phase_bound(seq, T_VIEW, a=A, centre_m=[0.0, 0.0], D=D, z2=0.0)
    assert want > 0 and got[0] == pytest.approx(want, rel=1e-12)
    assert got[0] == pytest.approx(GAMMA * A * (0.3 * 0.006 + math.hypot(0.3, 0.1) * 0.002), rel=4 * dt / 0.008)   # by hand, to a sample
    # a rung's cylinder off the frame's origin adds its offset to the radius; the field's in-plane gradient adds its own
    off = ru.dropped_phase_bound(seq, T_VIEW, a=A, centre_m=[3e-7, 4e-7], D=D, z2=0.0)
    assert off[0] == pytest.approx(want * (A + 5e-7) / A, rel=1e-12)
    gate = np.abs(np.asarray(seq.effective_gate, np.float64))
    fld = ru.dropped_phase_bound(seq, T_VIEW, a=A, centre_m=[0.0, 0.0], D=D, z2=0.0, g_field=2e3)
    assert fld[0] == pytest.approx(want + GAMMA * A * 2e3 * float(gate[j] @ span), rel=1e-12)


def test_the_axial_bound_is_the_rms_of_the_free_walk_not_the_radius():
    """Along the axis a walker is not held by the wall: gamma int |G_z| sqrt(z2 + 2 D t) dt, far above the radius' bound."""
    seq = _seq([(2, 0.030, 0.038, 0.01)])
    got = ru.dropped_phase_bound(seq, T_VIEW, a=A, centre_m=[0.0, 0.0], D=D, z2=0.0)[0]
    dt = float(seq.dt)
    t = np.linspace(0.030, 0.038, 200001)
    want = GAMMA * 0.01 * np.trapezoid(np.sqrt(2 * D * t), t)
    assert got == pytest.approx(want, rel=3 * dt / 0.008)
    assert got > 5 * GAMMA * A * 0.01 * 0.008                                    # the radius' formula is not this
    z2 = ru.dropped_phase_bound(seq, T_VIEW, a=A, centre_m=[0.0, 0.0], D=D, z2=1e-9)[0]
    assert z2 > got                                                              # the stored start positions count


def test_the_axial_bound_is_documented_for_the_reads_mean():
    assert "a bound on the read's mean, not on a single walker" in ru.dropped_phase_bound.__doc__


@pytest.mark.parametrize("view_offset", [-0.5, 0.25, 0.75, 1.5], ids=["before", "inside-before-pulse", "inside-after-pulse", "after"])
def test_dropped_bound_integrates_the_size_on_both_sides_of_refocusing(view_offset):
    seq = sequences.pgse([[1.0, 0.0, 0.0]], 0.004, 0.01, gradient_strengths=[0.0], TE=0.06, n_t=100)
    gradient = np.array([0.03, -0.04, 0.02], np.float32)
    seq = seq.with_gradient(np.broadcast_to(gradient, seq.G.shape))
    k = (seq.n_t - 1) // 2
    assert seq.effective_gate[k] == 0.0
    view = (k + view_offset) * seq.dt
    g_field, z2 = 0.05, 2e-10
    g_x, g_y, g_z = gradient.astype(np.float64)
    # There is no storage and the gradient is constant, so its signed magnitude is constant through the pulse.
    field = GAMMA * A * g_field * (seq.T - view)
    transverse = GAMMA * A * math.hypot(g_x, g_y) * (seq.T - view)
    axial = GAMMA * abs(g_z) * ((z2 + 2 * D * seq.T) ** 1.5 - (z2 + 2 * D * view) ** 1.5) / (3 * D)
    zero = seq.with_gradient(np.zeros_like(seq.G))
    for waveform, field_strength, exact in ((zero, g_field, field), (seq, 0.0, transverse + axial),
                                            (seq, g_field, transverse + axial + field)):
        got = ru.dropped_phase_bound(waveform, view, a=A, centre_m=[0.0, 0.0], D=D, z2=z2, g_field=field_strength)
        assert got[0] >= exact * (1 - 2e-14)
        assert got[0] == pytest.approx(exact, rel=2e-14)


def test_nothing_is_dropped_where_the_walk_covers_the_echo():
    seq = _seq([(0, 0.002, 0.010, 0.3), (0, 0.030, 0.038, 0.3), (2, 0.030, 0.038, 0.3)])
    for T_v in (TE, TE * (1 + 1e-13), 1.0):
        assert not np.any(ru.dropped_phase_bound(seq, T_v, a=A, centre_m=[0.0, 0.0], D=D, z2=0.0))


# ---- against a longer walk of the same lumen -------------------------------------------------------------------------

def _walk_signal(seq, a, D, *, n=20000, sub=2, seed=1602):
    """The lumen's signal from an independent numpy walk of the whole echo: ``n`` walkers uniform in a disc of radius ``a``,
    reflecting at the wall, free along the axis, ``sub`` Gaussian steps per sample of ``seq``'s grid, the phase
    gamma int G_eff . x dt on the sample-and-hold grid (the trapezoid of the walker's positions over each sample)."""
    rng = np.random.default_rng(seed)
    dt, e = float(seq.dt), int(seq.echo_idx)
    G = np.asarray(seq.G_eff, np.float64)[:, :e]
    r, th = a * np.sqrt(rng.random(n)), rng.random(n) * 2 * np.pi
    x = np.stack([r * np.cos(th), r * np.sin(th), np.zeros(n)], axis=1)
    phase = np.zeros((G.shape[0], n))
    h = dt / sub
    for j in range(e):
        acc = np.zeros_like(x)
        for _ in range(sub):
            x = x + rng.normal(size=x.shape) * math.sqrt(2 * D * h)
            rr = np.hypot(x[:, 0], x[:, 1])
            f = np.where(rr > a, (2 * a - rr) / np.maximum(rr, 1e-30), 1.0)
            x[:, 0] *= f
            x[:, 1] *= f
            acc += x
        phase += GAMMA * np.einsum("mc,wc->mw", G[:, j], acc / sub) * dt
    z = np.exp(1j * phase)
    return z.mean(axis=1), z.std(axis=1) / math.sqrt(n)


@pytest.fixture(scope="module")
def contained():
    """One sequence of two measurements, a gradient ACROSS the axis and one ALONG it, each a lobe inside the view's walk
    (2-10 ms) and its balancing lobe in the dropped 30-38 ms; read on the 25.6 ms view and walked in full."""
    seq = _seq([(0, 0.002, 0.010, 0.0), (0, 0.030, 0.038, 0.0)], n_meas=2)
    G = np.zeros(np.asarray(seq.G).shape, np.float32)
    dt = float(seq.dt)
    for m, (axis, g) in enumerate(((0, 0.5), (2, 0.05))):
        for t0, t1 in ((0.002, 0.010), (0.030, 0.038)):
            G[m, int(round(t0 / dt)):int(round(t1 / dt)), axis] = g
    seq = dataclasses.replace(seq, G=G)
    return seq, _walk_signal(seq, A, D)


def test_the_prefix_read_differs_from_the_full_walk_by_less_than_its_bound(tmp_path, contained):
    """Gradient across and along the axis: |prefix - full| lies inside ``dropped`` (plus the pack's own err_max and the two
    Monte Carlo errors), and the bound is not vacuous: across it is above the difference and below 2 (the signal's range)."""
    seq, (full, se_full) = contained
    r = ru.read_lumens(_ladder(tmp_path), seq, [_lumen(A)], D=D, field=OFF)[0]
    diff = np.abs(r.value - full)
    slack = r.err_max + 4 * np.hypot(r.se, se_full)
    assert r.dropped.shape == (2,) and np.all(r.dropped > 0)
    assert np.all(diff <= r.dropped + slack)
    assert diff[0] > slack[0] and diff[1] > slack[1] and r.dropped[1] >= diff[1]   # the dropped lobe is felt, in both
    assert np.all(r.dropped <= 2.0) and r.dropped[0] == pytest.approx(
        ru.dropped_phase_bound(seq, T_VIEW, a=A, centre_m=[0.0, 0.0], D=D, z2=0.0)[0], rel=1e-9)
    assert r.dropped[1] > GAMMA * A * 0.05 * 0.008 * 1.5                       # along: not the radius' formula


def test_the_in_plane_field_gradient_over_the_dropped_time_is_part_of_the_bound(tmp_path):
    """The constant field term is completed on the full gate; the in-plane gradient's part after the view's end is bounded:
    gamma a |g1| int |gate|, added to the gradient's own."""
    seq = _seq([(0, 0.002, 0.010, 0.0)])
    lad = _ladder(tmp_path)
    field = ru.FieldSetting(3.0, (1.0, 0.0, 0.0), -1e-7, 0.0)
    c1 = np.zeros((12, 2))
    c1[1, 0], c1[1, 1] = 2e4, -1e4
    r0 = ru.read_lumens(lad, _seq([(0, 0.002, 0.010, 0.0)]), [_lumen(A)], D=D, field=field)[0]
    r1 = ru.read_lumens(lad, seq, [_lumen(A, c1=c1)], D=D, field=field)[0]
    g1 = np.hypot(*[field.tesla(c1[:, d]) for d in range(2)])
    gate = np.abs(np.asarray(seq.effective_gate, np.float64))
    j = np.arange(int(seq.echo_idx))
    span = np.clip((j + 1) * float(seq.dt) - np.maximum(j * float(seq.dt), T_VIEW), 0.0, None)
    assert np.all(r0.dropped == 0.0)                                          # no gradient, no c1: nothing to bound
    assert r1.dropped[0] == pytest.approx(GAMMA * A * g1 * float(gate[j] @ span), rel=1e-9) and r1.dropped[0] > 0


# ---- exactly 0: the present numbers, bit for bit -----------------------------------------------------------------------

def test_a_gradient_that_is_zero_after_the_views_end_leaves_every_number_as_it_was(tmp_path):
    """Both lobes inside the 25.6 ms walk: the stated bound is exactly 0 and the value, the standard errors are those of
    the walk's prefix as the read formed them before (the mean of ew exp(i phi) of the view's walkers), bit for bit."""
    # balanced before the 180 at 20 ms: 199 steps each, the second ending on the step before the pulse (which lies in the
    # middle of step 499; a lobe played through that step would be half past the 180, which the gate now counts)
    seq = _seq([(0, 0.002, 0.00997, 0.4), (0, 0.012, 0.01998, -0.4)])
    lad = _ladder(tmp_path)
    r = ru.read_lumens(lad, seq, [_lumen(A)], D=D, field=OFF)[0]
    assert np.array_equal(r.dropped, np.zeros(1)) and r.dropped.dtype == np.float64
    v = lad.packs(0)[0][0].at_length_scale(A / 2e-6).at_diffusivity(D)
    wt, ew, phi = v.walker_phases(seq, _echo_guard=False)
    Z = np.asarray(ew, np.float64).reshape(-1, 1) * np.exp(1j * np.asarray(phi, np.float64))
    assert np.array_equal(r.value, Z.mean(axis=0))
    assert np.array_equal(r.se_re, np.sqrt(Z.real.var(axis=0) / Z.shape[0]))
    assert np.array_equal(r.bound, r.err_max + r.rest + np.zeros(1))


# ---- the cap: refused above, served below ---------------------------------------------------------------------------

def test_the_read_is_refused_just_above_the_rungs_cap_and_served_just_below(tmp_path):
    seq = _seq([(0, 0.002, 0.010, 0.4), (0, 0.030, 0.038, 0.4)])
    b = ru.read_lumens(_ladder(tmp_path), seq, [_lumen(A)], D=D, field=OFF)[0].dropped[0]
    assert 0.1 < b < 2.0
    (tmp_path / "below").mkdir()
    (tmp_path / "above").mkdir()
    served = ru.read_lumens(_ladder(tmp_path / "below", cap=b * (1 + 1e-9)), seq, [_lumen(A)], D=D, field=OFF)[0]
    assert served.dropped[0] == b
    with _refused("reuse_rung_too_short") as e:
        ru.read_lumens(_ladder(tmp_path / "above", cap=b * (1 - 1e-9)), seq, [_lumen(A)], D=D, field=OFF)
    msg = str(e.value)
    assert repr(T_VIEW) in msg or f"{0.025600000000000005!r}" in msg           # the rung's time ...
    assert repr(float(seq.echo_idx) * float(seq.dt)) in msg                    # ... and the echo, in full


# ---- relaxation and contact, completed on the full gate ----------------------------------------------------------------

def test_relaxation_is_completed_on_the_full_gate_against_the_closed_form(tmp_path):
    """A gradient-free echo of a lumen of the rung's own size at D = 4e-9: the view walks half the echo (20 ms of 40) and the
    read is exp(-TE / T2) all the same (T1 is not gated by the coherence: none for a spin echo's chi = 1 here)."""
    lad = _ladder(tmp_path)
    gre = sequences.gre(TE)
    T_e = float(gre.echo_idx) * float(gre.dt)
    for T2 in (0.03, 0.1):
        r = ru.read_lumens(lad, gre, [_lumen(2e-6)], D=4e-9, field=OFF, T2=T2)[0]
        assert abs(r.value[0] - math.exp(-T_e / T2)) < 1e-12, (T2, r.value[0], math.exp(-T_e / T2))
        assert np.all(r.dropped == 0.0)                                       # no gradient: the bound is exactly 0
    r = ru.read_lumens(lad, gre, [_lumen(2e-6)], D=4e-9, field=OFF, T1=0.5)[0]
    assert abs(r.value[0] - 1.0) < 1e-12                                      # chi = 1 throughout: T1 is not read


def test_contact_is_completed_by_the_walls_mean_rate_over_the_dropped_half(tmp_path):
    """rho2 over the walk's half is the pack's own contact; the other half is completed at the cylinder's mean wall rate
    2 rho / a, and twice the factor's distance from 1 is part of the stated bound."""
    lad = _ladder(tmp_path)
    rho = 3e-6
    half = sequences.gre(0.02)                                                  # the echo at the view's end: a full read
    full = sequences.gre(TE)
    T_half, T_e = (float(q.echo_idx) * float(q.dt) for q in (half, full))
    assert T_half == pytest.approx(0.02, rel=1e-12)
    ref = ru.read_lumens(lad, half, [_lumen(2e-6)], D=4e-9, field=OFF, rho2=rho)[0]
    assert np.all(ref.dropped == 0.0) and 0.9 < abs(ref.value[0]) < 0.999
    r = ru.read_lumens(lad, full, [_lumen(2e-6)], D=4e-9, field=OFF, rho2=rho)[0]
    wall = 2 * rho / 2e-6 * (T_e - T_half)
    assert abs(r.value[0] - ref.value[0] * math.exp(-wall)) < 1e-12 * abs(ref.value[0])
    assert r.dropped[0] == pytest.approx(2 * (1 - math.exp(-wall)), rel=1e-9)


def test_concentrated_wall_contact_can_exceed_the_single_factor_error(tmp_path, monkeypatch):
    """One walker accrues all the missing contact and its prefix phase is opposite to the other walkers'."""
    lad = _ladder(tmp_path)
    seq = sequences.gre(TE)
    radius, rho = 2e-6, 3e-6
    D_fast = 4e-9
    view = lad.packs(0)[0][0].at_length_scale(1.0).at_diffusivity(D_fast)
    t = float(seq.echo_idx) * float(seq.dt) - view.T_window
    x = 2 * rho * t / radius
    m = math.exp(-x)
    contact = np.zeros(20)
    contact[-1] = contact.size * x
    phi = np.zeros((contact.size, 1))
    phi[-1] = math.pi

    def prefix_phases(self, waveform, **kwargs):
        return np.ones(contact.size), np.ones(contact.size), phi

    monkeypatch.setattr(type(view), "walker_phases", prefix_phases)
    read = ru.read_lumens(lad, seq, [_lumen(radius)], D=D_fast, field=OFF, rho2=rho)[0]
    prefix = np.exp(1j * phi[:, 0])
    full = np.mean(prefix * np.exp(-contact))
    error = abs(full - read.value[0])
    assert read.value[0] == pytest.approx(m * prefix.mean())
    assert error > 1 - m
    assert error <= read.dropped[0]

    tight = _ladder(tmp_path, cap=error)
    with _refused("reuse_rung_too_short"):
        ru.read_lumens(tight, seq, [_lumen(radius)], D=D_fast, field=OFF, rho2=rho)


# ---- the rung's length is its header's: an echo at the walk's end ------------------------------------------------------

def _synthetic_rung(dest, *, T=0.2209, top=1.797e-6, D0=1.99936e-9):
    """The fixture re-headed as a rung of a real ladder's length: walk ``T``, top radius ``top``, header diffusivity ``D0``
    (the walk's header states 0.2209 s though its file name says 221 ms). Only the header and the length scale of the
    arrays change; the tests read what the header says, not the walkers."""
    assert sr.file_sha256(CYL) == CYL_SHA256
    arrays, header = read_safetensors(CYL)
    meta = json.loads(header["rpk"])
    f = top / 2e-6
    arrays = {k: (np.asarray(v, np.float64) * f if k.startswith(("pos_", "blt_")) and not k.startswith("blt_b") else v)
              for k, v in arrays.items()}
    wp = meta["walk_params"]
    wp["T_max"], wp["diffusivity"] = T, D0
    wp["windows"]["T"] = T
    wp["block"]["h"] = T / 250
    meta["substrate"]["walls"][0]["surface"]["radius"] = top
    meta["fidelity"]["target_floor"] = 5e-3
    write_safetensors(dest, arrays, dict(header, rpk=json.dumps(meta)))
    return dest


def _tail_seq(TE, g=0.1, n=40):
    """A balanced sequence with a gradient lobe that runs up to the echo sample (the last ``n`` samples)."""
    q = sequences.pgse([[1.0, 0.0, 0.0]], 0.005, 0.1, gradient_strengths=[0.0], TE=TE)
    G = np.zeros(np.asarray(q.G).shape, np.float32)
    e = int(q.echo_idx)
    G[:, 10:10 + n, 0] = g
    G[:, e - n:e, 0] = g
    return dataclasses.replace(q, G=G)


@pytest.fixture(scope="module")
def real_length_ladder(tmp_path_factory):
    d = tmp_path_factory.mktemp("rung221")
    shard = _synthetic_rung(d / "synthetic.rpk")
    return _ladder(d, shard=shard, cap=5e-3, top=1.797e-6, lo=1.405e-6)


def test_an_echo_at_the_end_of_a_rungs_header_walk_is_served_with_a_bound_of_exactly_0(real_length_ladder):
    """1.40505 um at D = 2e-9 on the rung whose header states 0.2209 s: the view walks 135.0032 ms. An echo at 135.0 ms is
    covered by 3.2 us, with a gradient running to its last sample: served, the bound exactly 0 (not a refusal on rounding
    or on the width of the last sample). The walk's length is the header's."""
    lad, a = real_length_ladder, 1.40505e-6
    seq = _tail_seq(0.135)
    r = ru.read_lumens(lad, seq, [_lumen(a)], D=2e-9, field=OFF)[0]
    assert np.array_equal(r.dropped, np.zeros(1))
    v = lad.packs(0)[0][0].at_length_scale(a / 1.797e-6).at_diffusivity(2e-9)
    assert v.meta["walk_params"]["T_max"] == pytest.approx(0.2209 * (a / 1.797e-6) ** 2 * 1.99936e-9 / 2e-9, rel=1e-12)
    assert 0.135 < v.T_window < 0.135005                                       # not 0.221's 135.06 ms


def test_an_echo_a_few_microseconds_past_the_walk_gives_a_tiny_stated_bound(real_length_ladder):
    lad, a = real_length_ladder, 1.40505e-6
    seq = _tail_seq(0.135005)                                                  # the echo 1.8 us past the walk's end
    r = ru.read_lumens(lad, seq, [_lumen(a)], D=2e-9, field=OFF)[0]
    T_v = 0.2209 * (a / 1.797e-6) ** 2 * 1.99936e-9 / 2e-9
    want = GAMMA * a * 0.1 * (float(seq.echo_idx) * float(seq.dt) - T_v)
    assert 0 < r.dropped[0] < 1e-4 and r.dropped[0] == pytest.approx(want, rel=1e-9)
    # an echo at the walk's end to the last digit is covered whatever the rounding
    a_end = math.sqrt(0.135 / 0.2209 * 2e-9 / 1.99936e-9) * 1.797e-6
    assert np.array_equal(ru.read_lumens(lad, _tail_seq(0.135), [_lumen(a_end)], D=2e-9, field=OFF)[0].dropped, np.zeros(1))


def test_a_slower_walk_whose_missing_piece_is_large_is_refused_by_name(real_length_ladder):
    lad, a = real_length_ladder, 1.40505e-6
    for TE in (0.135, 0.135005):
        with _refused("reuse_rung_too_short") as e:
            ru.read_lumens(lad, _tail_seq(TE), [_lumen(a)], D=3e-9, field=OFF)       # walks 90 ms of the 135
        assert "0.0900" in str(e.value) and str(TE) in str(e.value)


# ---- the sums carry it -----------------------------------------------------------------------------------------------

def test_every_sum_carrying_err_max_and_rest_carries_the_dropped_bound(tmp_path):
    """A read cannot be built without it, a pool weights it by water, and a voxel's bound adds it per measurement."""
    with pytest.raises(TypeError):
        ru.ObjectRead(np.zeros(1, complex), np.zeros(1), np.zeros(1), np.zeros(1), 1.0, 1e-3, 1e-3)   # no `dropped`
    z = np.zeros(2)
    mk = lambda w, d: ru.ObjectRead(np.zeros(2, complex), z, z, z, w, 1e-3, 2e-3, np.array(d))
    p = ru.pool([mk(1.0, [0.2, 0.0]), mk(3.0, [0.0, 0.4])])
    assert np.allclose(p.dropped, [0.05, 0.3])
    v = ru.compose_voxel((np.zeros(2, complex), z), 6.0, p)
    assert np.allclose(v.bound_by_measurement, 0.4 * (p.err_max + p.rest + p.dropped))
    assert v.bound == pytest.approx(float(v.bound_by_measurement.max()))
    assert np.array_equal(mk(1.0, [0.2, 0.0]).bound, 3e-3 + np.array([0.2, 0.0]))


def test_a_lumen_read_states_its_bound_into_the_pool(tmp_path):
    seq = _seq([(0, 0.002, 0.010, 0.4), (0, 0.030, 0.038, 0.4)])
    reads = ru.read_lumens(_ladder(tmp_path), seq, [_lumen(1.6e-6), _lumen(1.8e-6)], D=D, field=OFF)
    assert reads[0].dropped[0] > reads[1].dropped[0] > 0                         # the larger lumen's walk is longer
    p = ru.pool(reads)
    w = reads[0].weight + reads[1].weight
    assert p.dropped[0] == pytest.approx((reads[0].weight * reads[0].dropped[0] + reads[1].weight * reads[1].dropped[0]) / w)
