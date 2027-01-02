"""Wall contact stored as a running sum (``contact_sum``): the decode, the gate, the entries, the refusals and the sign,
held against a second implementation (``contact_sum_encoder``) and against hand-worked values, with relaxation in a closed
circle against its exact series.

The functions under test take a pack's arrays and the channel's header; the same reads through a whole
:class:`~dmipy_replay.replay.replay.ReplayPack`, its views and an HTTP range server are in ``test_contact_sum_pack``."""
import copy
import math
from pathlib import Path

import numpy as np
import pytest

from contact_sum_encoder import assemble, encode_entry, sine_bands
from dmipy_replay.replay import contact_sum as cs
from dmipy_replay.replay.compression import has_c2, local_time_at
from dmipy_replay.replay.contact_sum import ContactRefused
from dmipy_replay.replay.replay import surface_logweight

D0, R0, T0 = 2e-9, 5e-6, 5e-3


def _one_entry(B, instants=None, interval=None, **kw):
    """The arrays and header of one entry from ``B`` ``(N, J + 1)``, at equal intervals or a list of instants."""
    enc = [encode_entry(B, kw.pop("unit"), **kw)]
    return assemble(enc, n_intervals=B.shape[1] - 1, interval_s=interval, instants_s=instants)


# ---- the decode, by hand ----------------------------------------------------------------------------------------

def _hand_contact():
    """Three molecules over 8 intervals (m): stairs, a long rest (nothing but a late touch) and one large growth."""
    u = 1e-8
    stairs = np.arange(9) * 5 * u
    rest = np.zeros(9); rest[6:] = [0.0, 2 * u, 2 * u]
    big = np.zeros(9); big[4:] = 3000 * u
    rest[6] = 0.0
    B = np.stack([stairs, rest, big]) + 0.31 * u * np.array([[0, 1, -1, 1, 0, 0, 1, -1, 1]] * 3)   # off the whole units
    B[:, 0] = 0.0
    return np.maximum.accumulate(B, axis=1), u


@pytest.mark.parametrize("bits", [None, 13, 24, 25, 26, 32])
def test_a_hand_given_contact_is_decoded_within_half_a_unit_and_never_decreases(bits):
    B, u = _hand_contact()
    arrays, chan = _one_entry(B, interval=1e-3, unit=u, bits=bits, rho_max=1e-4)
    hdr = cs.parse(chan)
    t = hdr.grid
    got = cs.contact_at(arrays, hdr, 0, t)
    assert np.abs(got - B).max() <= 0.5 * u * (1 + 1e-12)               # every interval's end, within half a unit
    assert (np.diff(got, axis=1) >= 0).all()                              # never decreasing, whatever the rest
    mid = cs.contact_at(arrays, hdr, 0, 0.5 * (t[1:] + t[:-1]))
    assert (mid >= got[:, :-1]).all() and (mid <= got[:, 1:]).all()      # and between two instants, on the line
    np.testing.assert_allclose(mid, 0.5 * (got[:, 1:] + got[:, :-1]), rtol=0, atol=1e-18)


def test_the_stored_integers_are_the_rounded_sum_not_the_rounded_growth():
    u = 1.0
    B = np.array([[0.0, 0.4, 0.8, 1.2, 1.6, 2.0]])       # growths of 0.4: rounded one by one they would all be 0
    arrays, chan = _one_entry(B, interval=1e-3, unit=u, rho_max=1e-9, D=2e-9)
    n = cs.sums(arrays, cs.parse(chan), 0)
    np.testing.assert_array_equal(n, np.rint(B).astype(np.int64))
    assert n[0, -1] == 2


# ---- the sign, in one place --------------------------------------------------------------------------------------

def test_the_stored_growth_is_positive_and_every_read_returns_a_log_weight():
    B, u = _hand_contact()
    arrays, chan = _one_entry(B, interval=1e-3, unit=u, rho_max=1e-4)
    hdr = cs.parse(chan)
    n = np.rint(B / u)
    assert (n[:, -1] > 0).all()                                            # the file's growth is the contact: positive
    rho = 5e-5
    plain = cs.surface_logweight(arrays, chan, rho=rho)
    np.testing.assert_allclose(plain, -(rho / D0) * u * n[:, -1], rtol=1e-12)
    assert (plain < 0).all()                                                # a loss: weight exp(-rho B / D) <= 1
    at = cs.local_time_at(arrays, chan, hdr.grid, rho=rho)
    np.testing.assert_allclose(at, -(rho / D0) * u * n, rtol=1e-12, atol=1e-18)
    # one place: the older form's array of the same contact holds the same log-weight, and reads to the same number
    t_fine = np.linspace(0, hdr.grid[-1], 801)
    Bf = np.stack([np.interp(t_fine, hdr.grid, row) for row in u * n])
    a, e, beta = sine_bands(Bf, t_fine, 40, hdr.grid[-1])
    old = dict(blt_start=a.astype(np.float32), blt_endpoint=e.astype(np.float32), blt_bridge_dst=beta.astype(np.float32))
    old_w = surface_logweight(old, rho / D0, dict(mode="bridge_dst", K=40, T=hdr.grid[-1]))
    np.testing.assert_allclose(old_w, plain, rtol=2e-6)


def test_every_read_turns_the_sign_through_the_one_function(monkeypatch):
    B, u = _hand_contact()
    arrays, chan = _one_entry(B, interval=1e-3, unit=u, rho_max=1e-4)
    seen = []
    monkeypatch.setattr(cs, "to_log_weight", lambda x: seen.append(1) or np.asarray(x, np.float64))
    gate = np.ones(41)
    reads = [cs.surface_logweight(arrays, chan, rho=5e-5), cs.surface_logweight(arrays, chan, gate, 2e-4, rho=5e-5),
             cs.local_time_at(arrays, chan, [1e-3, 3e-3], rho=5e-5)]
    assert len(seen) == 3 and all((r >= 0).all() for r in reads)          # with the one function neutral, nothing else turned it


# ---- the entries ------------------------------------------------------------------------------------------------

def _two_faces(rng, J=8, D1=2e-9, D2=0.7e-9, u1=2e-8, u2=1e-8):
    B1 = np.concatenate([np.zeros((20, 1)), np.cumsum(rng.uniform(0, 4e-7, (20, J)), axis=1)], axis=1)
    B2 = np.concatenate([np.zeros((20, 1)), np.cumsum(rng.uniform(0, 4e-7, (20, J)) * (rng.random((20, J)) < 0.5), axis=1)], axis=1)
    enc = [encode_entry(B1, u1, faces=("w.inside",), D=D1, rho_max=2e-4),
           encode_entry(B2, u2, faces=("w.outside",), D=D2, rho_max=2e-4)]
    arrays, chan = assemble(enc, n_intervals=J, interval_s=1e-4)
    return arrays, chan, np.rint(B1 / u1), np.rint(B2 / u2), (u1, u2, D1, D2)


def test_two_faces_with_different_diffusivities_and_relaxivities_against_the_sum_by_hand():
    arrays, chan, n1, n2, (u1, u2, D1, D2) = _two_faces(np.random.default_rng(3))
    r1, r2 = 3e-5, 1e-4
    got = cs.surface_logweight(arrays, chan, rho={"w.inside": r1, "w.outside": r2})
    by_hand = -(r1 / D1 * u1 * n1[:, -1] + r2 / D2 * u2 * n2[:, -1])         # each face against ITS OWN D
    np.testing.assert_allclose(got, by_hand, rtol=1e-12)
    assert np.abs(by_hand - -(r1 / D1 * u1 * n1[:, -1] + r2 / D1 * u2 * n2[:, -1])).max() > 1e-3   # the walk's D would show
    swapped = cs.surface_logweight(arrays, chan, rho={"w.inside": r2, "w.outside": r1})      # the faces exchanged
    assert np.abs(swapped - got).max() > 1e-3
    # rho on one side alone (the other face's relaxivity zero)
    only = cs.surface_logweight(arrays, chan, rho={"w.inside": 0.0, "w.outside": r2})
    np.testing.assert_allclose(only, -(r2 / D2 * u2 * n2[:, -1]), rtol=1e-12)
    # per entry as a sequence, and gated over intervals 3 .. 5 (aligned with the gate's own grid)
    gate = np.zeros(9); gate[3:6] = 1.0
    g1 = np.diff(n1, axis=1)[:, 3:6].sum(axis=1); g2 = np.diff(n2, axis=1)[:, 3:6].sum(axis=1)
    gated = cs.surface_logweight(arrays, chan, gate, 1e-4, rho=[r1, r2])
    np.testing.assert_allclose(gated, -(r1 / D1 * u1 * g1 + r2 / D2 * u2 * g2), rtol=1e-12)


def test_two_faces_of_equal_diffusivity_and_relaxivity_read_as_one_joined_entry():
    rng = np.random.default_rng(4)
    arrays, chan, n1, n2, (u1, u2, D1, _) = _two_faces(rng, D2=2e-9, u2=2e-8)
    joined_arrays, joined = assemble([encode_entry((n1 + n2) * u1, u1, faces=("w.inside", "w.outside"), D=D1, rho_max=2e-4)],
                                     n_intervals=8, interval_s=1e-4)
    gate = np.array([0, 1, 1, 0.5, 0.5, 0, 1, 1, 0.0])
    for g in (None, gate):
        two = cs.surface_logweight(arrays, chan, g, 1e-4, rho=7e-5)
        one = cs.surface_logweight(joined_arrays, joined, g, 1e-4, rho=7e-5)
        np.testing.assert_allclose(two, one, rtol=1e-12)


def test_a_read_at_one_relaxivity_over_diffusivity_is_the_sum_of_the_two_faces():
    arrays, chan, n1, n2, (u1, u2, D1, D2) = _two_faces(np.random.default_rng(5))
    both = cs.surface_logweight(arrays, chan, rho_over_D=1000.0)
    np.testing.assert_allclose(both, -1000.0 * (u1 * n1[:, -1] + u2 * n2[:, -1]), rtol=1e-12)


# ---- the gate between two instants -------------------------------------------------------------------------------

def test_a_gate_that_changes_inside_an_interval_is_integrated_against_the_line_exactly():
    rng = np.random.default_rng(6)
    arrays, chan, n1, n2, (u1, u2, D1, D2) = _two_faces(rng)
    h = 1e-4
    dt = h / 4
    chi = np.zeros(33)
    chi[5:11] = 1.0                       # [1.25 h, 2.75 h): begins and ends inside an interval
    chi[11] = 0.5
    hdr = cs.parse(chan)
    # by hand, interval by interval: the gate's mean over interval j times the growth
    mean = np.array([chi[4 * j:4 * j + 4].mean() for j in range(8)])
    r = 6e-5
    got = cs.surface_logweight(arrays, chan, chi, dt, rho=r)
    g1, g2 = np.diff(n1, axis=1), np.diff(n2, axis=1)
    np.testing.assert_allclose(got, -(r / D1 * u1 * (g1 @ mean) + r / D2 * u2 * (g2 @ mean)), rtol=1e-12)
    np.testing.assert_allclose(mean, [0, 0.75, 0.875, 0, 0, 0, 0, 0], atol=1e-15)       # the gate changes inside 1 and 2
    # a gate cut to whole intervals would be a different number
    whole = np.array([chi[4 * j:4 * j + 4].mean() > 0.5 for j in range(8)], float)
    cut = -(r / D1 * u1 * (g1 @ whole) + r / D2 * u2 * (g2 @ whole))
    assert np.abs(cut - got).max() > 1e-3
    # a gate that starts and ends inside one interval
    chi2 = np.zeros(33); chi2[9:11] = 1.0
    inside = cs.surface_logweight(arrays, chan, chi2, dt, rho=r)
    np.testing.assert_allclose(inside, -(r / D1 * u1 * g1[:, 2] * 0.5 + r / D2 * u2 * g2[:, 2] * 0.5), rtol=1e-12)
    assert hdr.n_intervals == 8


def test_a_gate_is_laid_on_the_window_by_its_own_clock():
    arrays, chan, n1, n2, (u1, u2, D1, D2) = _two_faces(np.random.default_rng(7))
    h = 1e-4
    chi = np.ones(13)                        # 12 samples of h / 4: the gate's own clock runs [0, 3 h)
    g1, g2 = np.diff(n1, axis=1), np.diff(n2, axis=1)
    for t0, live in ((-2 * h, [0, 0, 1, 1, 1, 0, 0, 0]), (2 * h, [1, 0, 0, 0, 0, 0, 0, 0]), (0.0, [1, 1, 1, 0, 0, 0, 0, 0])):
        got = cs.surface_logweight(arrays, chan, chi, h / 4, t0=t0, rho=5e-5)
        live = np.array(live, float)
        np.testing.assert_allclose(got, -(5e-5 / D1 * u1 * (g1 @ live) + 5e-5 / D2 * u2 * (g2 @ live)), rtol=1e-12, atol=1e-15)


def test_above_the_interval_bound_a_gate_inside_an_interval_is_refused_and_one_on_the_instants_is_not():
    B = np.concatenate([np.zeros((4, 1)), np.cumsum(np.full((4, 5), 1e-6), axis=1)], axis=1)
    inst = [1e-3, 2e-3, 3e-3, 4e-3, 5e-3]
    arrays, chan = _one_entry(B, instants=inst, unit=1e-8, rho_max=8e-4)
    # rho sqrt(h / D) = 8e-4 sqrt(1e-3 / 2e-9) = 0.57: above 0.1
    gate_inside = np.zeros(51); gate_inside[19:21] = 1.0              # 1.9 .. 2.1 ms, 0.1 ms samples
    with pytest.raises(ContactRefused, match="contact_between_instants") as caught:
        cs.surface_logweight(arrays, chan, gate_inside, 1e-4, rho=8e-4)
    assert "0.001" in str(caught.value) and "0.002" in str(caught.value)       # names the two instants
    gate_on = np.zeros(51); gate_on[10:20] = 1.0                       # 1 .. 2 ms: on the instants
    got = cs.surface_logweight(arrays, chan, gate_on, 1e-4, rho=8e-4)
    np.testing.assert_allclose(got, np.full(4, -(8e-4 / D0) * 1e-8 * 100), rtol=1e-12)
    with pytest.raises(ContactRefused, match="contact_between_instants"):
        cs.local_time_at(arrays, chan, [1.5e-3], rho=8e-4)
    cs.local_time_at(arrays, chan, [1e-3, 2e-3], rho=8e-4)            # at the instants: fine
    cs.local_time_at(arrays, chan, [1.5e-3], rho=1e-5)                # a weak wall: 1e-5 sqrt(500000) = 0.007


def test_a_list_of_unequal_instants_is_read_at_its_own_times_not_as_equal_intervals():
    inst = np.array([0.4e-3, 1.0e-3, 3.0e-3, 3.5e-3, 5.0e-3])
    grid = np.concatenate([[0.0], inst])
    rng = np.random.default_rng(11)
    B = np.concatenate([np.zeros((6, 1)), np.cumsum(rng.uniform(0, 3e-7, (6, 5)), axis=1)], axis=1)
    arrays, chan = _one_entry(B, instants=inst, unit=1e-9, rho_max=1e-5)
    n = np.rint(B / 1e-9) * 1e-9
    got = cs.contact_at(arrays, cs.parse(chan), 0, grid)
    np.testing.assert_allclose(got, n, atol=1e-18)                                  # each sum stands at ITS instant
    mid = 0.5 * (grid[2] + grid[3])                                                  # the middle of the long interval
    np.testing.assert_allclose(cs.contact_at(arrays, cs.parse(chan), 0, [mid])[:, 0], 0.5 * (n[:, 2] + n[:, 3]), atol=1e-18)
    q = grid[1] + 0.25 * (grid[2] - grid[1])
    np.testing.assert_allclose(cs.contact_at(arrays, cs.parse(chan), 0, [q])[:, 0], n[:, 1] + 0.25 * (n[:, 2] - n[:, 1]), atol=1e-18)
    gate = np.zeros(51); gate[10:30] = 1.0                                           # 1 ms .. 3 ms: exactly the third interval
    got_w = cs.surface_logweight(arrays, chan, gate, 1e-4, rho=1e-6)
    np.testing.assert_allclose(got_w, -(1e-6 / D0) * (n[:, 3] - n[:, 2]), rtol=1e-12)


def test_between_instants_uses_the_width_of_the_interval_being_read():
    # At rho = 1e-4, the short interval gives 0.071 and the long one gives 0.14.
    u, rho = 1e-8, 1e-4
    B = u * np.array([[0, 20, 50]])
    short_first, chan = _one_entry(B, instants=[1e-3, 5e-3], unit=u, rho_max=rho)
    with pytest.raises(ContactRefused, match=r"contact_between_instants:.*0\.001.* and .*0\.005"):
        cs.local_time_at(short_first, chan, [3e-3], rho=rho)
    with pytest.raises(ContactRefused, match="contact_between_instants"):
        cs.surface_logweight(short_first, chan, np.ones(7), 5e-4, rho=rho)

    long_first, chan = _one_entry(B, instants=[4e-3, 5e-3], unit=u, rho_max=rho)
    np.testing.assert_allclose(cs.local_time_at(long_first, chan, [4.5e-3], rho=rho),
                               [[-rho / D0 * 35 * u]], rtol=1e-12)
    np.testing.assert_allclose(cs.surface_logweight(long_first, chan, np.ones(10), 5e-4, rho=rho),
                               [-rho / D0 * 35 * u], rtol=1e-12)


def test_local_time_at_includes_each_walkers_nonzero_window_start():
    u, rho = 2.0 ** -26, 2e-5
    B = u * np.array([[16, 20, 32], [8, 10, 14]])
    arrays, chan = _one_entry(B - B[:, :1], instants=[1e-3, 3e-3], unit=u, rho_max=rho, start=B[:, 0])
    want = -(rho / D0) * u * np.array([[16, 20, 26, 32], [8, 10, 12, 14]])
    np.testing.assert_allclose(cs.local_time_at(arrays, chan, [0.0, 1e-3, 2e-3, 3e-3], rho=rho),
                               want, rtol=1e-12)

# ---- relaxation in a closed circle against its exact series -----------------------------------------------------

def _series(kappa, t, R=R0, D=D0, n_roots=80):
    """Mean magnetisation of water filling a disc, wall relaxivity ``rho`` with ``kappa = rho R / D``, from the Robin
    eigenfunctions ``J0(alpha r / R)``, ``alpha J1(alpha) = kappa J0(alpha)``: ``sum 4 J1^2 / (alpha^2 (J0^2 + J1^2))
    exp(-alpha^2 D t / R^2)``."""
    special, optimize = pytest.importorskip("scipy.special"), pytest.importorskip("scipy.optimize")
    f = lambda a: a * special.j1(a) - kappa * special.j0(a)
    roots, a = [], 1e-6
    while len(roots) < n_roots:
        b = a + 0.25
        if f(a) * f(b) < 0:
            roots.append(optimize.brentq(f, a, b, xtol=1e-14))
        a = b
    al = np.array(roots)
    w = 4 * special.j1(al) ** 2 / (al ** 2 * (special.j0(al) ** 2 + special.j1(al) ** 2))
    return (w[:, None] * np.exp(-al[:, None] ** 2 * D * np.asarray(t)[None, :] / R ** 2)).sum(axis=0)


@pytest.fixture(scope="module")
def circle():
    """Water in a closed circle walked finely: ``n`` molecules from the uniform start, a Gaussian step 1/200 of the radius,
    the push of a reflection added to the contact (twice the depth), kept every 20 steps."""
    rng = np.random.default_rng(20240501)
    n, steps, keep = 2500, 32000, 20
    dt = T0 / steps
    sigma = math.sqrt(2 * D0 * dt)
    r = R0 * np.sqrt(rng.random(n)); th = 2 * np.pi * rng.random(n)
    x, y = r * np.cos(th), r * np.sin(th)
    B = np.zeros(n)
    fine = np.zeros((n, steps // keep + 1))
    for k in range(1, steps + 1):
        x += sigma * rng.standard_normal(n); y += sigma * rng.standard_normal(n)
        rr = np.hypot(x, y)
        out = rr > R0
        if out.any():
            d = rr[out] - R0
            s = (R0 - d) / rr[out]
            x[out] *= s; y[out] *= s
            B[out] += 2 * d
        if k % keep == 0:
            fine[:, k // keep] = B
    return dict(fine=fine, t=np.arange(fine.shape[1]) * keep * dt, n=n)


def _on_instants(circle, instants):
    idx = [int(np.argmin(np.abs(circle["t"] - t))) for t in instants]
    assert np.allclose(circle["t"][idx], instants, rtol=0, atol=1e-12)
    B = circle["fine"][:, idx]
    return B - B[:, :1]


@pytest.mark.parametrize("kappa", [0.03, 0.35])
def test_relaxing_water_in_a_circle_against_its_exact_series_whole_and_over_a_window(circle, kappa):
    rho = kappa * D0 / R0
    rho_max = 0.35 * D0 / R0                    # the promise of the pack: h = 1 ms, rho_max sqrt(h / D) = 0.099
    unit = 0.0049 * D0 / rho_max
    h = 1e-3
    grid = h * np.arange(6)
    arrays, chan = _one_entry(_on_instants(circle, grid), interval=h, unit=unit, rho_max=rho_max, D=D0)
    hdr = cs.parse(chan)
    fine, tf = circle["fine"], circle["t"]
    logw = cs.local_time_at(arrays, chan, grid[1:], rho=rho)
    stored = np.exp(logw).mean(axis=0)
    kept = np.exp(-(rho / D0) * fine[:, [int(np.argmin(abs(tf - t))) for t in grid[1:]]]).mean(axis=0)
    assert np.abs(stored - kept).max() < 3e-4                         # the stored sum against the same walk kept finely
    assert np.abs(kept - _series(kappa, grid[1:])).max() < 0.03       # that walk against the series, within its own error
    # a window of 0.2 ms from 1.9 to 2.1 ms: begins and ends inside an interval
    gate = np.zeros(51); gate[19:21] = 1.0
    win = np.exp(cs.surface_logweight(arrays, chan, gate, 1e-4, rho=rho)).mean()
    i0, i1 = int(np.argmin(abs(tf - 1.9e-3))), int(np.argmin(abs(tf - 2.1e-3)))
    ref = np.exp(-(rho / D0) * (fine[:, i1] - fine[:, i0])).mean()
    assert abs(win - ref) < 1e-3
    inside = np.zeros(51); inside[14:16] = 1.0                        # 1.4 .. 1.6 ms, inside one interval
    i0, i1 = int(np.argmin(abs(tf - 1.4e-3))), int(np.argmin(abs(tf - 1.6e-3)))
    win2 = np.exp(cs.surface_logweight(arrays, chan, inside, 1e-4, rho=rho)).mean()
    assert abs(win2 - np.exp(-(rho / D0) * (fine[:, i1] - fine[:, i0])).mean()) < 1e-3
    assert hdr.interval == h


def test_a_strong_wall_in_a_circle_read_at_five_instants_against_its_series(circle):
    kappa = 2.0                                                        # rho R / D
    rho = kappa * D0 / R0
    unit = 0.0049 * D0 / rho
    inst = 1e-3 * np.arange(1, 6)
    arrays, chan = _one_entry(_on_instants(circle, np.concatenate([[0.0], inst])), instants=inst, unit=unit, rho_max=rho, D=D0)
    fine, tf = circle["fine"], circle["t"]
    stored = np.exp(cs.local_time_at(arrays, chan, inst, rho=rho)).mean(axis=0)
    kept = np.exp(-(rho / D0) * fine[:, [int(np.argmin(abs(tf - t))) for t in inst]]).mean(axis=0)
    assert np.abs(stored - kept).max() < 6e-5 * 10                  # the form's own figure for a strong wall, at the unit of the rule
    assert np.abs(kept - _series(kappa, inst)).max() < 0.03
    with pytest.raises(ContactRefused, match="contact_between_instants"):        # a list promises its instants only
        cs.local_time_at(arrays, chan, [2.2e-3], rho=rho)
    gate = np.zeros(51); gate[19:21] = 1.0
    with pytest.raises(ContactRefused, match="contact_between_instants"):
        cs.surface_logweight(arrays, chan, gate, 1e-4, rho=rho)


# ---- the header and the refusals ---------------------------------------------------------------------------------

def _simple(J=5, **kw):
    B = np.concatenate([np.zeros((6, 1)), np.cumsum(np.full((6, J), 2e-7), axis=1)], axis=1)
    kw.setdefault("unit", 1e-8); kw.setdefault("rho_max", 1e-4)
    return _one_entry(B, interval=1e-3, **kw)


def test_a_wall_above_the_promise_is_refused_with_the_views_own_maximum():
    arrays, chan = _simple(rho_max=1e-4)
    cs.surface_logweight(arrays, chan, rho=1e-4)
    with pytest.raises(ContactRefused, match="contact_wall_above_promise"):
        cs.surface_logweight(arrays, chan, rho=1.01e-4)
    with pytest.raises(ContactRefused, match="contact_wall_above_promise"):
        cs.local_time_at(arrays, chan, [1e-3], rho=2e-4)
    with pytest.raises(ContactRefused, match="contact_wall_above_promise"):
        cs.surface_logweight(arrays, chan, rho_over_D=1.01e-4 / D0)


def test_face_mapping_checks_the_second_entrys_own_wall_promise():
    u = 1e-8
    arrays, chan = assemble([
        encode_entry(u * np.array([[0, 20], [0, 15]]), u, faces=("a.in",), D=D0, rho_max=1e-4),
        encode_entry(u * np.array([[0, 30], [0, 40]]), u, faces=("b.out",), D=D0, rho_max=2e-5),
    ], n_intervals=1, interval_s=1e-3)
    with pytest.raises(ContactRefused, match="contact_wall_above_promise: entry 1"):
        cs.surface_logweight(arrays, chan, rho={"a.in": 1e-5, "b.out": 5e-5})
    allowed = cs.surface_logweight(arrays, chan, rho={"a.in": 5e-5, "b.out": 1e-5})
    np.testing.assert_allclose(allowed, -u / D0 * np.array([20 * 5e-5 + 30 * 1e-5, 15 * 5e-5 + 40 * 1e-5]),
                               rtol=1e-12)


def test_two_relaxivities_asked_of_a_joined_entry_are_refused():
    B = np.concatenate([np.zeros((3, 1)), np.cumsum(np.full((3, 4), 2e-7), axis=1)], axis=1)
    arrays, chan = assemble([encode_entry(B, 1e-8, faces=("a.in", "b.out"), rho_max=1e-4)], n_intervals=4, interval_s=1e-3)
    cs.surface_logweight(arrays, chan, rho={"a.in": 5e-5, "b.out": 5e-5})
    with pytest.raises(ContactRefused, match="contact_faces_joined"):
        cs.surface_logweight(arrays, chan, rho={"a.in": 5e-5, "b.out": 6e-5})
    with pytest.raises(ContactRefused, match="contact_face_unknown"):
        cs.surface_logweight(arrays, chan, rho={"a.in": 5e-5})
    with pytest.raises(ContactRefused, match="contact_face_unknown"):
        cs.surface_logweight(arrays, chan, rho={"a.in": 5e-5, "b.out": 5e-5, "c.in": 1e-5})


def test_a_wall_that_lets_water_through_is_refused():
    """The form is defined for closed walls: a walked permeability, a table, a column of permeability weights are each refused."""
    arrays, chan = _simple(kappa_bind_max=5e-5)
    closed = dict(compression=dict(channels=dict(boundary_local_time=chan)),
                  substrate=dict(walls=[dict(name="m", permeability=dict(in_to_out=0.0, out_to_in=0.0), permeability_table=None)]))
    cs.admit(closed, "pack", list(arrays))
    one_way, table, weights, promised = (copy.deepcopy(closed) for _ in range(4))
    one_way["substrate"]["walls"][0]["permeability"]["out_to_in"] = 1e-9
    table["substrate"]["walls"][0]["permeability_table"] = dict(in_to_out=[1e-6], out_to_in=[1e-6])
    weights["compression"]["channels"]["permeability_weights"] = dict(declared="present")
    promised["replay_envelope"] = dict(permeability_weights=True)
    for leaking in (one_way, table, weights, promised):
        with pytest.raises(ContactRefused, match="contact_wall_not_closed"):
            cs.admit(leaking, "pack", list(arrays))


def test_an_unknown_mode_is_refused_and_the_two_known_ones_are_not():
    arrays, chan = _simple()
    for mode in ("contact_runs", "Contact_Sum", ""):
        meta = dict(compression=dict(channels=dict(boundary_local_time=dict(chan, mode=mode))))
        with pytest.raises(ContactRefused, match="contact_mode_unknown"):
            cs.admit(meta, "pack", list(arrays))
    with pytest.raises(ContactRefused, match="contact_mode_unknown"):
        local_time_at(arrays, dict(chan, mode="contact_runs"), [1e-3])
    cs.admit(dict(compression=dict(channels=dict(boundary_local_time=chan))), "pack", list(arrays))
    cs.admit(dict(compression=dict(channels=dict(boundary_local_time=dict(mode="bridge_dst", K=3)))), "pack", ["blt_bridge_dst"])


@pytest.mark.parametrize("change, name", [
    (lambda c, a: c.update(n_intervals=9), "contact_header_mismatch"),                                 # J not the tensor's
    (lambda c, a: c["entries"][0].update(bits=7), "contact_header_mismatch"),                          # bits not the tensor's
    (lambda c, a: c["entries"][0].update(bits=33), "contact_header_mismatch"),
    (lambda c, a: c["entries"][0].update(bits=0), "contact_header_mismatch"),
    (lambda c, a: c["entries"][0].update(largest_growth=10 ** 9), "contact_header_mismatch"),
    (lambda c, a: a.update(blt_growth_e0=a["blt_growth_e0"][:, :-1]), "contact_header_mismatch"),      # tensor length
    (lambda c, a: a.update(blt_start_e0=a["blt_start_e0"][:-1]), "contact_header_mismatch"),
    (lambda c, a: a.update(blt_growth_e0=a["blt_growth_e0"].astype(np.int16)), "contact_header_mismatch"),
    (lambda c, a: c.update(instants_s=[1e-3] * 5), "contact_instants"),                                # both ways of stating
    (lambda c, a: c.pop("interval_s"), "contact_instants"),                                            # neither
    (lambda c, a: (c.pop("interval_s"), c.update(instants_s=[3e-3, 1e-3, 2e-3, 4e-3, 5e-3])), "contact_instants"),
    (lambda c, a: (c.pop("interval_s"), c.update(instants_s=[1e-3, 2e-3])), "contact_header_mismatch"),
    (lambda c, a: c["entries"][0].pop("rho_max"), "contact_header_mismatch"),
    (lambda c, a: c["entries"][0].update(D=0.0), "contact_header_mismatch"),
    (lambda c, a: c["entries"][0].update(unit=-1e-8), "contact_header_mismatch"),
    (lambda c, a: c["entries"][0].pop("kappa_bind_max"), "contact_header_mismatch"),
    (lambda c, a: c.update(T=9e-3), "contact_header_mismatch"),                                        # not the last instant
    (lambda c, a: c["entries"].append(dict(c["entries"][0])), "contact_header_mismatch"),              # a face twice
])
def test_a_header_that_does_not_fit_its_tensors_is_refused_by_name(change, name):
    arrays, chan = _simple()
    arrays = dict(arrays); chan = copy.deepcopy(chan)
    change(chan, arrays)
    with pytest.raises(ContactRefused, match=name):
        cs.check_arrays(chan, arrays)
        cs.admit(dict(compression=dict(channels=dict(boundary_local_time=chan))), "pack", list(arrays))


def test_equal_intervals_that_break_the_bound_are_refused_but_a_list_has_none():
    arrays, chan = _simple(rho_max=1e-4)
    cs.parse(chan)                                              # 1e-4 sqrt(1e-3 / 2e-9) = 0.0707
    coarse = dict(chan, interval_s=2.1e-3, T=None)
    with pytest.raises(ContactRefused, match="contact_interval_too_coarse"):
        cs.parse(dict(coarse, T=None))
    # binding's strength counts where it is the larger
    arrays, chan = _simple(rho_max=1e-5, kappa_bind_max=1.5e-4)
    with pytest.raises(ContactRefused, match="contact_interval_too_coarse"):
        cs.parse(chan)
    # the same header as a list of instants has no such bound
    chan2 = dict(chan); chan2.pop("interval_s"); chan2["instants_s"] = [1e-3 * k for k in range(1, 6)]
    cs.parse(chan2)


def test_a_pack_that_carries_both_forms_is_refused():
    arrays, chan = _simple()
    both = dict(arrays, blt_start=np.zeros(6, np.float32), blt_endpoint=np.zeros(6, np.float32),
                blt_bridge_dst=np.zeros((6, 3), np.float32))
    meta = dict(compression=dict(channels=dict(boundary_local_time=chan)))
    with pytest.raises(ContactRefused, match="contact_two_forms"):
        cs.admit(meta, "pack", list(both))
    with pytest.raises(ContactRefused, match="contact_two_forms"):
        local_time_at(both, chan, [1e-3])
    with pytest.raises(ContactRefused, match="contact_header_mismatch"):               # the tensors of one form, the header of the other
        local_time_at(arrays, dict(mode="bridge_dst", K=3, T=5e-3), [1e-3])
    assert has_c2(arrays) and not has_c2({})


def test_an_old_form_array_is_read_as_before():
    B, u = _hand_contact()
    t_fine = np.linspace(0, 5e-3, 401)
    Bf = np.stack([np.interp(t_fine, np.linspace(0, 5e-3, 9), row) for row in B])
    a, e, beta = sine_bands(Bf, t_fine, 12, 5e-3)
    old = dict(blt_start=a.astype(np.float32), blt_endpoint=e.astype(np.float32), blt_bridge_dst=beta.astype(np.float32))
    meta = dict(mode="bridge_dst", K=12, T=5e-3)
    np.testing.assert_allclose(local_time_at(old, meta, [5e-3])[:, 0], e.astype(np.float32).astype(np.float64), rtol=1e-6)
    with pytest.raises(ValueError, match="running sum"):
        local_time_at(old, meta, [1e-3], rho=1e-5)
    np.testing.assert_array_equal(surface_logweight(old, 2.0, meta), 2.0 * np.asarray(old["blt_endpoint"], np.float64))


# ---- the committed fixtures -----------------------------------------------------------------------------------------

FIXTURE = Path(__file__).parent / "data" / "contact_sum" / "contact_sum_small.safetensors"
FIXTURE_SHA256 = "c5fa3d19a1f08a8c8f5857ec64fde87da1157e3ccd17c9adcb8d2178fa4b9073"


def test_the_committed_fixture_decodes_to_its_stored_sums_and_is_what_its_maker_writes(tmp_path):
    import importlib.util
    import json
    from hashlib import sha256
    from dmipy_replay.replay.container import read_safetensors
    assert sha256(FIXTURE.read_bytes()).hexdigest() == FIXTURE_SHA256
    spec = importlib.util.spec_from_file_location("make_contact_sum_small", FIXTURE.with_name("make_contact_sum_small.py"))
    maker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(maker)
    maker.main(tmp_path / "again.safetensors")
    assert (tmp_path / "again.safetensors").read_bytes() == FIXTURE.read_bytes()          # the maker writes these very bytes
    arrays, meta = read_safetensors(FIXTURE)
    chan = json.loads(meta["boundary_local_time"])
    hdr = cs.parse(chan)
    cs.check_arrays(chan, arrays)
    assert [en.D for en in hdr.entries] == [2e-9, 0.7e-9] and hdr.n_intervals == 10 and hdr.interval == 1e-3
    for e in (0, 1):
        np.testing.assert_array_equal(cs.sums(arrays, hdr, e), arrays[f"expected_n_e{e}"])
        assert hdr.entries[e].largest_growth == int(np.diff(arrays[f"expected_n_e{e}"], axis=1).max())


def test_a_contracted_gate_keeps_the_smallest_promise_and_the_widest_changed_interval():
    """Two entries of one D and unequal promises, three unequal intervals with the gate changing in the first two only: the
    limits a later read is held to are the smaller promise and the bound of the wider CHANGED interval (3 ms), not of the
    narrower one (1 ms) and not of the widest, unchanged one (6 ms)."""
    D, T = 2e-9, 0.010
    B = np.cumsum(np.concatenate([np.zeros((4, 1)), np.full((4, 3), 2e-7)], axis=1), axis=1)
    arrays, chan = assemble([encode_entry(B, 1e-9, faces=("a.inside",), D=D, rho_max=3e-5),
                             encode_entry(B, 1e-9, faces=("b.inside",), D=D, rho_max=1e-5)],
                            n_intervals=3, instants_s=[0.001, 0.004, T])
    dt = 1e-4
    gate = np.zeros(102)
    gate[5:20] = 1.0                                                    # on at 0.5 ms, off at 2 ms
    _, limits = cs.contract_primitive(arrays, dict(chan, T=T), gate, dt, 0.0, D)
    wall, between = limits
    assert wall.max_over_D == pytest.approx(1e-5 / D) and wall.entry.index == 1
    assert between.max_over_D == pytest.approx(0.1 / np.sqrt(D * 0.003)) and between.between[1] == 1
    with pytest.raises(ContactRefused, match="contact_between_instants"):
        between.check(0.1 / np.sqrt(D * 0.003) * 1.01, 1.0)
    between.check(0.1 / np.sqrt(D * 0.003) * 0.99, 1.0)


def test_two_windows_are_read_whole_and_each_by_itself(tmp_path):
    import runpy

    from dmipy_replay import read_rpk

    path = FIXTURE.with_name("two_windows.rpk")
    maker = runpy.run_path(str(path.with_name("make_two_windows.py")))
    maker["main"](tmp_path / "again.rpk")
    assert (tmp_path / "again.rpk").read_bytes() == path.read_bytes()
    pack, want = read_rpk(path, allow_uncertified=True), maker["SUMS"]
    chan = pack.meta["compression"]["channels"]["boundary_local_time"]
    hdr = cs.parse(chan)
    assert pack.n_windows == 2
    assert [en.faces for en in hdr.entries] == [("membrane.inside",), ("box.low",)]
    blocks = []
    for index, prefix in enumerate(("", "s1/")):
        window = pack.window(index)
        for e, entry in enumerate(hdr.entries):
            np.testing.assert_array_equal(cs.sums(pack.arrays, hdr, e, prefix=prefix), want[index][e])
            np.testing.assert_array_equal(cs.sums(window.arrays, hdr, e), want[index][e])
            start = np.asarray(want[0][e])[:, -1] * entry.unit if index else np.zeros(3)
            np.testing.assert_array_equal(cs.starts(window.arrays, e), start)
        expected = -sum(np.interp(window._block_ends(window.T_window), hdr.grid, row)
                        for row in np.asarray(want[index]).sum(axis=0)) * hdr.entries[0].unit
        at = cs.local_time_at(window.arrays, chan, window._block_ends(window.T_window))
        np.testing.assert_array_equal(at.sum(axis=0) - at[:, 0].sum(), expected)
        blocks.append(np.diff(at, axis=1))
    np.testing.assert_array_equal(pack.contact(), np.concatenate([np.zeros((3, 1)), *blocks], axis=1))
