"""An idealised pulse pair in water between plates that take signal: the places and the contact of the same molecules at listed instants."""
import copy
import importlib.util
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from contact_sum_encoder import assemble, encode_entry
from dmipy_replay.replay import contact_sum
from dmipy_replay.replay.replay import ReplayPack

DATA = Path(__file__).parent / "data" / "ideal_pulses"
NOTICE = "Idealised pulses, not playable on a scanner"
A, D, T, N = 5e-6, 2e-9, 0.0125, 6000                                       # half the distance of the plates; D T / A^2 = 1
INSTANTS = [F(0), F(1, 400), F(1, 160), F(1, 80)]
RHO_MAX = 2.5 * D / A


def maker():
    spec = importlib.util.spec_from_file_location("ideal_pulses_maker", DATA / "make_fixture.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def made(contact=True, rho_max=RHO_MAX):
    """Water between reflecting plates at 0 and 2 A; the contact is 2 d of every step that ends d beyond a plate."""
    m, rng = maker(), np.random.default_rng(7)
    steps = 2000
    h = T / steps
    x = np.column_stack([rng.uniform(0, 2 * A, N), np.zeros((N, 2))])
    start, met, places, sums = x.copy(), np.zeros(N), {F(0): x.copy()}, [np.zeros(N)]
    at = {int(round(float(t) / h)): t for t in INSTANTS}
    for k in range(1, steps + 1):
        x[:, 0] += rng.normal(0, np.sqrt(2 * D * h), N)
        beyond = np.maximum(-x[:, 0], 0) + np.maximum(x[:, 0] - 2 * A, 0)
        met += 2 * beyond
        x[:, 0] = np.abs(x[:, 0])
        x[:, 0] = np.where(x[:, 0] > 2 * A, 4 * A - x[:, 0], x[:, 0])
        if k in at:
            places[at[k]] = x.copy()
            sums.append(met.copy())
    declared = m._declare([("instant", t, None) for t in INSTANTS])
    metas, arrays = [], {"comp_static": np.ones(N, np.int8), "position_start": start.astype(np.float32)}
    for e in declared:
        t = F(e["time_s"])
        item, coded = m._entry_meta(e, None if t == 0 else places[t] - places[F(0)], "0", 7)
        metas.append(item)
        arrays.update(coded)
    record, roundoff = m._record(metas, F(0), F(1, 80), m._frac(h), steps, m._frac(D), declared)
    walk = {"T_max": T, "diffusivity": D, "seed": 7, "first_walker": 0, "n_walkers": N, "block": {"h": h, "n_blocks": steps},
            "position_integrals": record}
    meta = m._meta("plates", m._substrate(m._pools([(0, "extra", D, 0.0), (1, "intra", D, 1.0)]), 2 * A, "water between plates"),
                   walk, record, roundoff, {1: N}, "2 d of every step beyond a plate")
    meta["substrate"]["domain"].update(box_min=[0.0, -2 * A, -2 * A], box_max=[2 * A, 2 * A, 2 * A], boundary=["reflect", "open", "open"])
    meta["substrate"]["seeding"]["pools"] = [1]
    if contact:
        B = np.stack(sums, axis=1)
        tensors, chan = assemble([encode_entry(B, 0.002 * D / rho_max, faces=("box.low", "box.high"), D=D, rho_max=rho_max)],
                                 n_intervals=len(INSTANTS) - 1, instants_s=[float(t) for t in INSTANTS[1:]])
        arrays.update(tensors)
        meta["compression"]["channels"]["boundary_local_time"] = chan
        meta["replay_envelope"] = {"gradient": True, "bulk_relaxation": False, "surface_relaxivity": True, "field": False,
                                   "magnetization_transfer": False, "diffusivity_fixed": True, "tissue": {"rho2_over_D_max": rho_max / D}}
    return ReplayPack(arrays, meta), places, sums


@pytest.fixture(scope="module")
def plates():
    return made()


def pair(q, echo=T, first=0.0):
    return {"pulse_shape": "ideal", "notice": NOTICE, "echo_s": echo,
            "pulses": [{"time_s": first, "moment_rad_per_m": [q, 0.0, 0.0]}, {"time_s": echo, "moment_rad_per_m": [-q, 0.0, 0.0]}]}


def exact(q, rho, t, n=400):
    """The echo of two short pulses between relaxing plates, by a finite-volume generator, its error of second order taken out."""
    def on(n):
        w = 2 * A / n
        L = (np.diag(np.full(n - 1, 1.0), 1) + np.diag(np.full(n - 1, 1.0), -1)) * D / w ** 2
        L -= np.diag(L.sum(axis=1))
        leak = rho / (1 + rho * w / (2 * D)) / w                              # the wall stands half a cell from the first centre
        L[0, 0] -= leak
        L[-1, -1] -= leak
        lam, V = np.linalg.eigh(L)
        f = np.exp(1j * q * (np.arange(n) + 0.5) * w)
        return float(((V.T @ f) * np.exp(lam * t) * (V.T @ f.conj())).sum().real / n)
    coarse, fine = on(n), on(2 * n)
    return fine + (fine - coarse) / 3


@pytest.mark.parametrize("strength", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("echo", [0.0025, 0.00625, 0.0125])
def test_the_echo_between_relaxing_plates_is_the_exact_one(plates, strength, echo):
    rho = strength * D / A
    for qa in (0.0, 1.0, 2.2):
        S = plates[0].replay(pair(qa / A, echo), tissue=dr.Tissue(rho2=rho), complex_signal=True)
        want = exact(qa / A, rho, echo)
        assert abs(S[0].real - want) < 4 * S.se[0] + 0.002 and S.se[0] < 0.011
    still = plates[0].replay(pair(0.0, echo), tissue=dr.Tissue(rho2=rho))
    assert still[0] < 0.96                                                    # the wall takes signal also without a gradient


def test_signal_and_error_are_those_of_the_same_molecules(plates):
    pack, places, sums = plates
    rho, q = 1.7 * D / A, 1.3 / A
    weight = np.exp(-rho / D * sums[3])
    rows = weight * np.exp(1j * q * (places[F(0)] - places[F(1, 80)])[:, 0])
    S = pack.replay(pair(q), tissue=dr.Tissue(rho2=rho), complex_signal=True)
    assert abs(S[0] - rows.mean()) < 2e-4                                      # the rounding of places and contact
    assert S.se[0] == pytest.approx(np.sqrt((np.abs(rows - rows.mean()) ** 2).sum() / (N * (N - 1))), rel=1e-3)
    w, ew, E = pack.walker_signals(pair(q), tissue=dr.Tissue(rho2=rho))
    np.testing.assert_array_equal(w, 1.0)
    np.testing.assert_allclose(ew, weight, rtol=0, atol=2e-3)
    np.testing.assert_allclose(np.abs(E), 1.0, rtol=1e-12)


def test_without_a_wall_every_bit_is_as_before(plates):
    bare = made(contact=False)[0]
    for tissue in (None, dr.Tissue(), dr.Tissue(rho2=0.0), dr.Tissue(D=D)):
        np.testing.assert_array_equal(plates[0].replay(pair(1e5), tissue=tissue, complex_signal=True), bare.replay(pair(1e5), complex_signal=True))


def test_views_at_another_size_and_diffusivity(plates):
    """The same molecules: a pore s times as wide at the same clock has D s^2; the old q is q / s there and the old rho is rho s."""
    pack, rho, q = plates[0], 1.1 * D / A, 0.9 / A
    want = pack.replay(pair(q), tissue=dr.Tissue(rho2=rho), complex_signal=True)
    for s in (0.6, 1.7):
        view = pack.at_length_scale(s)
        got = view.replay(pair(q / s), tissue=dr.Tissue(rho2=rho * s), complex_signal=True)
        np.testing.assert_allclose(got, want, rtol=1e-12)
        assert 0 < view.replay(pair(q / s), tissue=dr.Tissue(rho2=0.99 * RHO_MAX * s))[0] < 1      # the limit has moved with the pore
        with pytest.raises(ValueError, match="envelope|contact_wall_above_promise"):
            view.replay(pair(q / s), tissue=dr.Tissue(rho2=1.01 * RHO_MAX * s))
    colder = pack.replay(pair(q, echo=2 * T), tissue=dr.Tissue(rho2=rho / 2, D=D / 2), complex_signal=True)
    np.testing.assert_allclose(colder, want, rtol=1e-12)


def test_some_molecules_only(plates):
    pack, rho = plates[0], 1.1 * D / A
    part = pack.walkers(1000, 2500)
    _, whole, _ = pack.walker_signals(pair(1e5), tissue=dr.Tissue(rho2=rho))
    _, some, _ = part.walker_signals(pair(1e5), tissue=dr.Tissue(rho2=rho))
    np.testing.assert_array_equal(some, whole[1000:2500])


def test_what_cannot_be_read_is_refused_by_name(plates):
    pack, wall = plates[0], dr.Tissue(rho2=D / A)
    with pytest.raises(ValueError, match="stored as a running sum"):
        made(contact=False)[0].replay(pair(1e5), tissue=wall)
    with pytest.raises(ValueError, match="nearest is 0.0125 s"):
        pack.replay(dict(pair(1e5, echo=0.0125), echo_s=0.0110, pulses=pair(1e5, echo=0.00625)["pulses"]), tissue=wall)
    with pytest.raises(ValueError, match="only the walls' rho2"):
        pack.replay(pair(1e5), tissue=dr.Tissue(rho1=D / A))
    with pytest.raises(ValueError, match="only the walls' rho2"):
        pack.replay(pair(1e5), tissue=dr.Tissue(rho2=D / A, T2={"extra": 0.1, "intra": 0.1}))
    with pytest.raises(ValueError, match="envelope"):
        pack.replay(pair(1e5), tissue=dr.Tissue(rho2=1.01 * RHO_MAX))
    with pytest.raises(ValueError, match="position_integrals_prefix: the contact"):
        pack.prefix(0.00625)
    meta = copy.deepcopy(pack.meta)
    meta["compression"]["channels"]["boundary_local_time"]["instants_s"][0] = 0.0024
    other = ReplayPack(pack.arrays, meta)
    with pytest.raises(ValueError, match="position_integral_contact_instant: the echo at 0.0025 s .* nearest is 0.0024 s"):
        other.replay(pair(1e5, echo=0.0025), tissue=wall)
    assert contact_sum.parse(meta["compression"]["channels"]["boundary_local_time"]).n_intervals == 3
    meta = copy.deepcopy(pack.meta)
    meta["walk_params"]["windows"] = {"n": 2, "T": T / 2}
    with pytest.raises(ValueError, match="window by window"):
        from dmipy_replay.replay.position_integrals import wall_weight
        wall_weight(type("P", (), {"meta": meta, "arrays": pack.arrays, "diffusivity": D})(), pair(1e5), D / A)
