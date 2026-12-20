"""The constant-gradient builder against the free-diffusion closed forms.

The oracle is written out here, independent of the builder and of the package's b integral. A spin diffusing freely
(coefficient ``D``) in a gradient ``G`` held constant between the 90 and the echo, the 180 at the middle, loses

    E = exp(-gamma^2 G^2 D T^3 / 12)           T = the echo time (90 at 0, 180 at T/2, echo at T)

Hahn EL (1950), Phys. Rev. 80:580-594, writes it for a 180 at ``tau`` and the echo at ``2 tau``:
``exp(-(2/3) gamma^2 G^2 D tau^3)``, the same number at ``T = 2 tau``. Carr HY, Purcell EM (1954), Phys. Rev.
94:630-638, carry it to a train of ``n`` echoes at ``T / n`` apart: every echo refocuses the moment on its own, so
the intervals add their attenuation,

    E_n = exp(-n gamma^2 G^2 D (T / n)^3 / 12) = exp(-gamma^2 G^2 D T^3 / (12 n^2)),

the reduction by ``n^2`` in the exponent at a fixed total time. Without the 180 the moment is never rewound and the
same integral reads ``exp(-gamma^2 G^2 D T^3 / 3)`` (the free-induction decay in a steady gradient, Hahn 1950).

The b the closed forms imply, ``b = gamma^2 G^2 T^3 / 12``, is compared with the builder's numeric ``seq.b()``;
the signal is ``exp(-b D)``. The package's b integral is a rule on a grid, so the comparison carries its truncation:
a refocused echo agrees to ``2 / n_t_per_echo^2`` (relative), the unrefocused decay -- whose moment is anchored at the
readout sample, one step short -- to ``3 / n_t_per_echo``; ``FINE`` samples per echo make both below the tolerances
used, and a convergence test holds the orders.
"""
import numpy as np
import pytest
from dmipy_analytic.constants import GAMMA

FINE = 1000               # samples per echo interval: truncation 2e-6 (refocused), 3e-3 (unrefocused)
D_WATER = 2.3e-9          # m^2/s, free water at 25 C: only the size of the exponent, any D follows E = exp(-b D)


def exponent(E):
    """-ln E: the comparison is made on the exponent, since a relative error in b is multiplied by b D in E itself
    (E of 1e-6 at the larger G T^3 here)."""
    return -np.log(E)


def _cg(*args, **kw):
    from dmipy_replay.sequences import constant_gradient
    return constant_gradient(*args, **kw)


# ── the oracle: independent closed forms ─────────────────────────────────────────────────────────────────────────

def hahn_attenuation(G, T, D):
    """Hahn's form at ``tau = T / 2``: exp(-(2/3) gamma^2 G^2 D tau^3)."""
    tau = T / 2.0
    return np.exp(-(2.0 / 3.0) * GAMMA ** 2 * G ** 2 * D * tau ** 3)


def spin_echo_attenuation(G, T, D):
    return np.exp(-GAMMA ** 2 * G ** 2 * D * T ** 3 / 12.0)


def carr_purcell_attenuation(G, T, D, n):
    """``n`` echoes over the total time ``T``."""
    return np.exp(-GAMMA ** 2 * G ** 2 * D * T ** 3 / (12.0 * n ** 2))


def fid_attenuation(G, T, D):
    return np.exp(-GAMMA ** 2 * G ** 2 * D * T ** 3 / 3.0)


# ── the spin echo ────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("G, T", [(0.05, 0.04), (1.0, 0.01), (10.0, 0.002), (0.2, 0.1)])
def test_the_hahn_spin_echo_in_a_constant_gradient_matches_the_closed_form(G, T):
    seq = _cg(G, T, n_t_per_echo=FINE)
    E = np.exp(-seq.b() * D_WATER)
    assert exponent(E) == pytest.approx(exponent(spin_echo_attenuation(G, T, D_WATER)), rel=1e-5)
    assert exponent(E) == pytest.approx(exponent(hahn_attenuation(G, T, D_WATER)), rel=1e-5)
    assert seq.encoding.bvalues == pytest.approx(GAMMA ** 2 * G ** 2 * T ** 3 / 12.0, rel=1e-5)


def test_the_gradient_is_held_constant_with_the_180_midway_and_the_echo_at_T():
    G, T = 0.3, 0.02
    seq = _cg(G, T)
    assert seq.T == pytest.approx(T, rel=1e-12)
    assert [(e.flip_deg, e.t_s) for e in seq.rf] == [(90, 0.0), (180, pytest.approx(T / 2))]
    g = np.asarray(seq.G, np.float64)[0, :, 2]
    assert np.all(g[:-1] == np.float32(G)) and g[-1] == 0.0          # the readout sample acts over nothing
    assert seq.echoes == (pytest.approx(T),) and seq.encoding.TE == pytest.approx([T])
    assert seq.refocusing_residual < 1e-6 and not seq.unbalanced


def test_the_direction_carries_the_sign_and_the_axis():
    seq = _cg([0.1, 0.2], 0.01, gradient_directions=[[1, 0, 0], [0, 1, 0]], n_t_per_echo=FINE)
    assert np.asarray(seq.G)[0, 0].tolist() == pytest.approx([0.1, 0.0, 0.0]) and np.asarray(seq.G)[1, 0, 1] == pytest.approx(0.2)
    assert seq.b() == pytest.approx(GAMMA ** 2 * np.array([0.1, 0.2]) ** 2 * 0.01 ** 3 / 12.0, rel=1e-5)
    assert np.asarray(_cg(0.1, 0.01).G)[0, 0].tolist() == pytest.approx([0.0, 0.0, 0.1])     # the stated default axis, z


# ── the Carr-Purcell / CPMG train ────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("n", [1, 2, 3, 4, 8])
def test_the_echo_train_reduces_the_attenuation_by_n_squared_at_a_fixed_total_time(n):
    G, T = 0.5, 0.032
    seq = _cg(G, T, n_echoes=n, n_t_per_echo=FINE)
    assert seq.b()[0] == pytest.approx(GAMMA ** 2 * G ** 2 * T ** 3 / (12.0 * n ** 2), rel=1e-5)
    E = np.exp(-seq.b() * D_WATER)
    assert exponent(E) == pytest.approx(exponent(carr_purcell_attenuation(G, T, D_WATER, n)), rel=1e-5)
    assert exponent(E) == pytest.approx(exponent(spin_echo_attenuation(G, T, D_WATER)) / n ** 2, rel=1e-5)


def test_the_train_has_n_refocusing_pulses_and_n_echoes_and_agrees_with_cpmg():
    from dmipy_replay.sequences import cpmg
    G, T, n = 0.4, 0.024, 4
    seq = _cg(G, T, n_echoes=n, n_t_per_echo=FINE)
    assert [e.t_s for e in seq.rf if e.flip_deg == 180] == pytest.approx([(k + 0.5) * T / n for k in range(n)])
    assert seq.echoes == pytest.approx(tuple(k * T / n for k in range(1, n + 1)))
    ref = cpmg(n, T / n, gradient_strengths=G, slew_rate=np.inf)         # the existing train, constant polarity, square
    assert seq.b() == pytest.approx(ref.b(), rel=1e-3)
    assert seq.refocusing_residual < 1e-6


@pytest.mark.filterwarnings("ignore:constant_gradient:UserWarning")      # the unrefocused builds warn by design
def test_the_grid_truncation_has_the_stated_order():
    G, T = 0.5, 0.032
    exact = GAMMA ** 2 * G ** 2 * T ** 3 / 12.0
    err = [abs(_cg(G, T, n_t_per_echo=n).b()[0] / exact - 1) for n in (100, 200, 400)]
    assert err[0] == pytest.approx(2e-4, rel=0.05) and err[0] / err[1] == pytest.approx(4.0, rel=0.05)       # O(1 / n^2)
    assert err[1] / err[2] == pytest.approx(4.0, rel=0.05)
    free = GAMMA ** 2 * G ** 2 * T ** 3 / 3.0
    fid = [abs(_cg(G, T, refocus=False, allow_unrefocused=True, n_t_per_echo=n).b()[0] / free - 1) for n in (100, 200)]
    assert fid[0] == pytest.approx(3e-2, rel=0.05) and fid[0] / fid[1] == pytest.approx(2.0, rel=0.05)        # O(1 / n)


# ── without the 180 ──────────────────────────────────────────────────────────────────────────────────────────────

def test_a_steady_gradient_with_no_180_reads_the_free_induction_closed_form():
    G, T = 0.1, 0.01
    with pytest.warns(UserWarning, match="not refocused"):
        seq = _cg(G, T, refocus=False, allow_unrefocused=True, n_t_per_echo=FINE)
    assert [e.flip_deg for e in seq.rf] == [90]
    assert seq.encoding.bvalues == pytest.approx(GAMMA ** 2 * G ** 2 * T ** 3 / 3.0, rel=5e-3)
    assert exponent(np.exp(-seq.b() * D_WATER)) == pytest.approx(exponent(fid_attenuation(G, T, D_WATER)), rel=5e-3)
    assert seq.encoding.refocused is False


# ── refusals, by name ────────────────────────────────────────────────────────────────────────────────────────────

def test_the_refusals_name_the_argument():
    with pytest.raises(ValueError, match="constant_gradient: T must be positive"):
        _cg(0.1, 0.0)
    with pytest.raises(ValueError, match="constant_gradient: T must be finite"):
        _cg(0.1, np.nan)
    with pytest.raises(ValueError, match="constant_gradient: G must be finite and non-negative"):
        _cg(-0.1, 0.01)
    with pytest.raises(ValueError, match="constant_gradient: G must be finite and non-negative"):
        _cg(np.inf, 0.01)
    with pytest.raises(ValueError, match="constant_gradient: n_echoes must be a whole number"):
        _cg(0.1, 0.01, n_echoes=2.5)
    with pytest.raises(ValueError, match="constant_gradient: n_echoes must be at least 1"):
        _cg(0.1, 0.01, n_echoes=0)
    with pytest.raises(ValueError, match="constant_gradient: n_t_per_echo must be an even whole number"):
        _cg(0.1, 0.01, n_t_per_echo=101)
    with pytest.raises(ValueError, match="constant_gradient: n_echoes=3 needs refocus=True"):
        _cg(0.1, 0.01, n_echoes=3, refocus=False, allow_unrefocused=True)
    with pytest.raises(ValueError, match="constant_gradient: refocus=False leaves the gradient unrefocused"):
        _cg(0.1, 0.01, refocus=False)
    with pytest.raises(TypeError):
        _cg(0.1)                                                        # T has no default
    with pytest.raises(TypeError):
        _cg(T=0.01)                                                     # nor G


def test_instantaneous_rebuilds_the_same_sequence():
    from dmipy_replay.sequences import instantaneous
    seq = _cg(0.2, 0.02, n_echoes=2)
    assert seq.family == 'constant_gradient'
    assert np.array_equal(instantaneous(seq).G, seq.G)
