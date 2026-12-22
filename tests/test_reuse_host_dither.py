"""``read_lumens`` of a pore pack stored with subtractive dither (``host_dither/1``): each walker's phase factor is divided
once by the attenuation of the phase AS READ.

That phase is the walker's host phase under the lumen's rotated gradient plus the lumen's own field phase, and both are
linear in the SAME decoded position bands of a view at the lumen's radius (``at_length_scale``: every stored length, the
dither's steps with them, times ``s = a / top``). A band's dither therefore enters the phase once, at the SUM of the
two weights, so the attenuation is ``prod sinc((W_host + W_field) s step / 2)`` over the bands read: of neither read
alone, of the lumen's weights and its scaled steps, not of the stored walk's. The packs are the committed fixtures of
``test_host_dither.py`` (their sha256 are checked there), each handed to ``read_lumens`` by a one-rung ladder that
serves it at the stated top radius.
"""
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from dmipy_analytic.constants import GAMMA

import dmipy_replay as dr
from dmipy_replay import sequences
from dmipy_replay.replay import replay as rp, reuse as ru
from dmipy_replay.replay.compression import band_projection
from dmipy_replay.replay.dither import DitherRefusal

DATA = Path(__file__).parent / "data" / "host_dither"
TOP = 2e-6
D = 2e-9
CHI_COLS = np.array([1.2e-7, 2.5e-7])
FIELD = ru.FieldSetting(7.0, (1.0, 0.0, 0.0), -1e-7, -0.5e-7)
OFF = ru.FieldSetting(7.0, (1.0, 0.0, 0.0), 0.0, 0.0)
PACKS = ("lumen_dither_linked", "cell_dither_linked", "cell_dither_6ch", "t3_cell", "pos_strong")
GRADIENT_PACKS = ("pos_strong",)


def load(name):
    return dr.read_rpk(str(DATA / f"{name}.rpk"), allow_uncertified=True)


class OneRung:
    """A ladder of one rung serving ``pack`` for the radii in ``(0, TOP]``: ``read_lumens`` reads only these three."""

    def __init__(self, pack):
        self.pack, self.rungs = pack, [dict(top=TOP)]

    def rung_of(self, a):
        return 0

    def packs(self, i):
        return [self.pack], 0.0, np.zeros(2)


def lumen(a, R=None, c1=None, c0=None):
    own = np.zeros(12)
    own[6] = own[7] = 0.2
    return dict(a=a, c0=np.zeros(12) if c0 is None else c0, c1=np.zeros((12, 2)) if c1 is None else c1, own=own,
                rest_bound=np.array([1e-3, 2e-3]), rotation=np.eye(2) if R is None else R, chi=CHI_COLS)


def rotation(theta):
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


def c1_of(x, y):
    c1 = np.zeros((12, 2))
    c1[1, 0], c1[1, 1] = x, y                       # iso_P_xx's gradient, per metre
    return c1


def window_time(pack):
    """The shortest total walk time (s) a lumen of radius in ``[0.8, 1] TOP`` is read over: the view's windows shrink
    with ``s^2`` at the lumen's own diffusivity."""
    return 0.64 * pack.n_windows * pack.T_window


def grad_seq(pack, G, direction=(1.0, 0.0, 0.0), within_first=False):
    """A PGSE over the views' walks; ``within_first``: inside the first window alone (a lumen's field is read there)."""
    T = window_time(pack) / (pack.n_windows if within_first else 1) / (1.6 if within_first else 1)
    return sequences.pgse([list(direction)], 0.3 * T, 0.5 * T, gradient_strengths=[G], slew_rate=1e7)


def gre_seq(pack):
    return sequences.gre(0.12 * 0.64 * pack.T_window)                  # inside the first window of every view


def view(pack, a):
    return pack.at_length_scale(a / TOP).at_diffusivity(D)


def lumen_weights(pack, a, lum, seq, field):
    """``(n_windows)`` list of ``(K + 2, 3)`` rad per unit: the weight of each decoded band entry in the lumen's read,
    written here from the closed forms: gamma times the band projection of the lumen's ROTATED gradient (``R^T g``,
    in-plane) on the bands the read's plan decodes (``K_use``, :meth:`~dmipy_replay.replay.replay.ReplayPack.plan` of
    the rotated sequence) in every window, and in the first the lumen's own field gradient ``g1`` on the reader's gate on
    all the bands."""
    v = view(pack, a)
    R = np.asarray(lum["rotation"], np.float64)
    R3 = np.eye(3)
    R3[:2, :2] = R
    seq_r = dataclasses.replace(seq, G=(np.asarray(seq.G, np.float64) @ R3).astype(np.float32))
    K_use = v.plan(seq_r).K
    out = []
    for j in range(v.n_windows):
        W = GAMMA * band_projection(np.asarray(seq_r.G_eff, np.float64), float(seq.dt), v.T_window, v.K,
                                    t0=j * v.T_window)[0]
        W[2 + K_use:] = 0.0                                           # the bands the plan does not read
        out.append(W)
    if field.active:
        gate = np.asarray(seq.effective_gate, np.float64).copy()
        gate[-1] = 0.0
        g1 = R.T @ np.array([field.tesla(np.asarray(lum["c1"])[:, d]) for d in range(2)])
        Gc = np.zeros((1, gate.size, 3))
        Gc[0, :, 0], Gc[0, :, 1] = gate * g1[0], gate * g1[1]
        out[0][:, :2] += GAMMA * band_projection(Gc, float(seq.dt), v.T_window, v.K)[0][:, :2]
    return out


def sinc_product(pack, a, weights):
    """``prod_windows prod_{k, axis} sinc(W step / 2)`` with the steps of the view at the lumen's radius ``a``, written
    out with ``np.sinc``, no helper of the reader. The view is the walk at ``s = a / TOP`` times the size (every length,
    the steps with it) and at the diffusivity ``D``, the time rescale ``a_t = D / (s^2 D_0)`` of which divides the bands'
    normalisation by ``sqrt(a_t)``: the stored steps times ``s / sqrt(a_t)``, not the stored steps."""
    s = a / TOP
    a_t = D / (s * s * pack.diffusivity)
    A = 1.0
    for j, W in enumerate(weights):
        stored = np.asarray(pack.window(j).arrays["pos_band_scale"], np.float64)
        assert stored.shape[0] == 1                                                              # one block
        A *= float(np.prod(np.sinc(W[2:].T * (s / np.sqrt(a_t) * stored[0]) / 2 / np.pi)))
    return A


def read(pack, seq, lum, field):
    return ru.read_lumens(OneRung(pack), seq, [lum], D=D, field=field)[0]


def uncorrected(monkeypatch, pack, seq, lum, field):
    """The read of the decoded values, no division."""
    with monkeypatch.context() as m:
        m.setattr(rp, "_dither_attenuation", lambda *a, **k: None)
        return read(pack, seq, lum, field)


def calibrated(pack, make, a, R, field, target=None):
    """``(seq, lumen)`` of ``make(x)`` at the ``x`` where the sinc product written here is ``target`` (it falls with
    ``x``): a read strong enough for the dither to show and above the floor."""
    target = target or (0.985 if pack.K > 2 else 0.995)            # a 2-band pack resolves only a weak read (its band cap)
    lo, hi = 0.0, 1.0
    while sinc_product(pack, a, lumen_weights(pack, a, make(hi)[1], make(hi)[0], field)) > target:
        lo, hi = hi, 2 * hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        seq, lum = make(mid)
        if sinc_product(pack, a, lumen_weights(pack, a, lum, seq, field)) > target:
            lo = mid
        else:
            hi = mid
    return make(0.5 * (lo + hi))


def make_case(pack, kind, a, R):
    """``make(x)`` of a case: the gradient ``x`` T/m (field off), the field gradient ``x`` per metre (gradient-free), or
    both at once (``x`` scales both)."""
    if kind.startswith("gradient"):
        return OFF, lambda x: (grad_seq(pack, 1.0 * x), lumen(a, R))
    if kind == "field_only":
        return FIELD, lambda x: (gre_seq(pack), lumen(a, R, c1_of(1e5 * x, -0.6e5 * x)))
    return FIELD, lambda x: (grad_seq(pack, 0.1 * x, within_first=True), lumen(a, R, c1_of(-4e6 * x, 7e6 * x)))


CASES = [("gradient", 1.75e-6, rotation(0.7)), ("gradient_turned", 1.9e-6, rotation(0.9)),
         ("gradient_unrotated", 1.6e-6, None), ("field_only", 1.8e-6, rotation(2.0)),
         ("both", 1.7e-6, rotation(0.4))]


#: a two-band pack's envelope admits no pulsed gradient: those packs are read by the lumen's field alone
READS = [(n, c) for n in PACKS for c in CASES if n in GRADIENT_PACKS or c[0] == "field_only"]


@pytest.mark.parametrize("name,case", READS, ids=[f"{n}-{c[0]}" for n, c in READS])
def test_the_corrected_read_is_the_decoded_read_over_the_sinc_product_of_the_read_phase(name, case, monkeypatch):
    """The corrected read equals the read of the decoded values (no division) divided by the product written here from
    the lumen's radius, rotation and field. The attenuation is that of the sum of the host and field weights on the lumen's
    scaled steps (several radii, rotations, field off and on, dither in the positions and the field, linked
    channels in ``lumen_dither_linked``, ``cell_dither_linked`` and ``t3_cell``)."""
    kind, a, R = case
    pack = load(name)
    field, make = make_case(pack, kind, a, R)
    seq, lum = calibrated(pack, make, a, R, field)
    A = sinc_product(pack, a, lumen_weights(pack, a, lum, seq, field))
    assert 0.95 < A < 1.0, A
    got = read(pack, seq, lum, field)
    plain = uncorrected(monkeypatch, pack, seq, lum, field)
    assert np.allclose(got.value, plain.value / A, rtol=1e-12, atol=0), (got.value, plain.value / A, A)
    assert np.allclose(got.se, plain.se / A, rtol=1e-12, atol=0)          # the standard error is the corrected read's
    assert abs(got.value[0] - plain.value[0]) > 1e-4                      # the division is not a no-op here


@pytest.mark.parametrize("sign", [1, -1])
def test_the_pulse_and_own_field_gradients_share_one_draw_of_each_band(sign, monkeypatch):
    """The pulse gradient is strong enough here for the plan to read its bands (a weaker one reads none, and only the
    field's weight is left). Then the attenuation of the summed weights differs from the product of the two reads', to the
    one side or the other with the sign of the lumen's own field gradient."""
    pack, a = load("pos_strong"), 1.63e-6
    seq, lum = grad_seq(pack, 9.0, within_first=True), lumen(a, rotation(0.37), c1_of(sign * 3e7, 0.0))
    W = lumen_weights(pack, a, lum, seq, FIELD)
    pulse = lumen_weights(pack, a, lum, seq, OFF)
    A = sinc_product(pack, a, W)
    product = sinc_product(pack, a, pulse) * sinc_product(pack, a, [w - g for w, g in zip(W, pulse)])
    assert sign * (product - A) > 0.005
    got = read(pack, seq, lum, FIELD)
    plain = uncorrected(monkeypatch, pack, seq, lum, FIELD)
    assert np.allclose(got.value, plain.value / A, rtol=1e-12, atol=0)
    assert np.allclose(got.se, plain.se / A, rtol=1e-12, atol=0)


# ---- the mean against the float read ------------------------------------------------------------------------------------
def walker_factors(pack, floats, a, lum, seq, field):
    """``(E_decoded, E_float, A)``: each walker's phase factor of the read from the DECODED bands (the dither's values
    for the same walkers), and from the walk's FLOAT bands, with the weights written here: the lumen's own field adds its
    constant phase ``omega I_gate`` to both. ``A`` the sinc product written here."""
    from dmipy_replay.replay import host_dither as hd
    from dmipy_replay.replay.compression import read_position_coeffs
    s = a / TOP
    a_t = D / (s * s * pack.diffusivity)
    v = view(pack, a)
    W = lumen_weights(pack, a, lum, seq, field)
    phi_dec = phi_flt = 0.0
    with hd.serving("test"):
        for j, Wj in enumerate(W):
            C = read_position_coeffs(v.window(j).arrays, dtype=np.float64)                       # (n, K + 2, 3), decoded
            F = floats[:, j, :v.K + 2, :].astype(np.float64) * s                                  # the view's lengths
            F[:, 2:] /= np.sqrt(a_t)                                                              # and its band scale
            phi_dec = phi_dec + np.einsum("nka,ka->n", C, Wj)
            phi_flt = phi_flt + np.einsum("nka,ka->n", F, Wj)
    if field.active:
        gate = np.asarray(seq.effective_gate, np.float64).copy()
        gate[-1] = 0.0
        omega = GAMMA * float(field.tesla(np.asarray(lum["c0"]) + np.asarray(lum["own"])))
        const = omega * float(gate.sum()) * float(seq.dt)
        phi_dec, phi_flt = phi_dec + const, phi_flt + const
    return np.exp(1j * phi_dec), np.exp(1j * phi_flt), sinc_product(pack, a, W)


def test_the_mean_over_the_walkers_is_the_float_read_within_four_standard_errors(monkeypatch):
    """``pos_strong``'s 4,096 walkers (a fixed dither seed) at several lumens, in a gradient and a field strong enough
    that the dither's attenuation is 0.96: the division makes the mean the float read's, within four standard errors of
    the walker-paired difference; without it the same mean misses by more than ten. The per-walker factors are formed here
    from the decoded and the float bands; the read of the function is their corrected mean."""
    pack = load("pos_strong")
    floats = np.load(DATA / "pos_strong_float.npz")["pos"]
    lumens = [("gradient", 1.75e-6, rotation(0.7), 0.975), ("both", 1.9e-6, rotation(-0.4), 0.953)]
    lumens += [("field_only", 1.6e-6 + 0.05e-6 * i, rotation(0.45 * i + 0.2), 0.953) for i in range(8)]
    steps = []
    for kind, a, R, target in lumens:
        field, make = make_case(pack, kind, a, R)
        seq, lum = calibrated(pack, make, a, R, field, target)
        Ed, Ef, A = walker_factors(pack, floats, a, lum, seq, field)
        got = read(pack, seq, lum, field)
        assert np.allclose(got.value, np.mean(Ed) / A * float(pack.spin_weights[0]), rtol=1e-12), (got.value, Ed.mean() / A)
        steps.append((Ed / Ef / A, Ed / Ef))                          # e^{i eps} / A per walker: 1 on average once divided
    n = Ef.size
    ok = np.mean([x[0] for x in steps], axis=0)                       # per walker, pooled over the lumens
    omit = np.mean([x[1] for x in steps], axis=0)
    se = np.sqrt(np.mean(np.abs(ok - ok.mean()) ** 2) / n)           # of the walker-paired factors
    assert abs(ok.mean() - 1) < 4 * se, (ok.mean(), se)
    assert abs(omit.mean() - 1) > 10 * se, (omit.mean(), se)


def test_a_read_below_the_attenuation_floor_is_refused_by_name():
    """The lumen's own field gradient alone takes the product below the floor: refused, never served."""
    pack = load("pos_strong")
    a = 1.8e-6
    field, make = make_case(pack, "field_only", a, rotation(0.3))
    seq, lum = calibrated(pack, make, a, rotation(0.3), field, target=0.93)
    assert sinc_product(pack, a, lumen_weights(pack, a, lum, seq, field)) < 0.95
    with pytest.raises(DitherRefusal, match="^dither_attenuation_too_strong: ") as exc:
        read(pack, seq, lum, field)
    assert exc.value.name == "dither_attenuation_too_strong"


def test_a_pack_without_dither_is_read_by_the_phases_alone(monkeypatch):
    """No dithered pack, no new path: ``_walker_signals_band_phase`` is never entered for the plain cylinder."""
    plain = dr.read_rpk(str(DATA.parent / "cylinder.rpk"), allow_uncertified=True)
    monkeypatch.setattr(rp.ReplayPack, "_walker_signals_band_phase", lambda *a, **k: pytest.fail("the dithered route"))
    seq = sequences.pgse([[1.0, 0.0, 0.0]], 0.005, 0.01, gradient_strengths=[0.1])
    ru.read_lumens(OneRung(plain), seq, [lumen(1.8e-6)], D=D, field=OFF)
