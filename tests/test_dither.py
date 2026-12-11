"""The subtractive dither's attenuation of a read and its correction (``replay.dither``): the formula against frozen
oracle values (the writer's reference formula, frozen here; the reader does not import the writer), against
quantise-decode draws (Monte Carlo, within 4 standard errors), with a LINKED pair as one term, the division (never a
multiplication) on the surface read and the g read, and the floor."""
import json
import math

import numpy as np
import pytest

from dmipy_analytic.constants import GAMMA

from dmipy_replay.replay import surface_read as sr
from dmipy_replay.replay.dither import ATTENUATION_FLOOR, DitherRefusal, correct, dither_attenuation, links

# the writer's reference formula (prod sinc(w step / 2)) on step and weight vectors, frozen as float64
ORACLE = json.loads("""[
 {"steps": [0.36000000000000004, 0.27, 0.49500000000000005, 0.36000000000000004], "weights": [1.25, -0.75, 0.0, 0.5],
  "A": 0.9885546749264791},
 {"steps": [0.7200000000000001, 0.54, 0.9900000000000001, 0.7200000000000001], "weights": [1.25, -0.75, 0.0, 0.5],
  "A": 0.9548219726974503},
 {"steps": [0.8, 0.6, 1.1, 0.8], "weights": [1.25, -0.75, 0.0, 0.5], "A": 0.9444553486799644},
 {"steps": [1.2000000000000002, 0.8999999999999999, 1.6500000000000001, 1.2000000000000002],
  "weights": [1.25, -0.75, 0.0, 0.5], "A": 0.8783803247973206},
 {"steps": [0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02], "weights": [3.0, -1.0, 2.0, 0.5, 0.25, -4.0, 1.0, 0.0],
  "A": 0.9994782414357277},
 {"steps": [0.001, 0.002, 0.0005], "weights": [100.0, -50.0, 400.0], "A": 0.997502498595089},
 {"steps": [0.3, 0.3], "weights": [2.0, 2.0], "A": 0.9703576949462316}
]""")


def _refused(name):
    return pytest.raises(DitherRefusal, match=rf"^{name}: ")


@pytest.mark.parametrize("case", ORACLE)
def test_the_attenuation_is_the_frozen_oracle(case):
    got = dither_attenuation(case["steps"], case["weights"])
    assert abs(got - case["A"]) <= 1e-15, (got, case["A"])


def _mc(coefficients, steps, weights, *, linked=(), n=65_536, seed=42):
    """``(mean, se)`` of ``cos(sum_k w_k (decoded_k - c_k))`` over quantise-decode draws with subtractive dither; a
    linked channel ``(j, i, c)`` is stored as ``c`` times channel ``i`` with ITS draw (the same dither)."""
    rng = np.random.default_rng(seed)
    c, steps, w = (np.asarray(v, np.float64) for v in (coefficients, steps, weights))
    u = rng.uniform(-0.5, 0.5, size=(n, c.size))
    decoded = (np.rint(c / steps + u) - u) * steps
    for j, i, f in linked:
        decoded[:, j] = f * decoded[:, i]                     # the same draw: c times the source's decoded value
    x = np.cos(((decoded - c) * w).sum(axis=1))
    return x.mean(), x.std(ddof=1) / math.sqrt(n)


@pytest.mark.parametrize("scale", [0.45, 0.9, 1.5])
def test_the_attenuation_matches_quantise_decode_draws(scale):
    c = np.array([0.61, -0.37, 0.14, 0.53])
    w = np.array([1.25, -0.75, 0.0, 0.5])
    steps = scale * np.array([0.8, 0.6, 1.1, 0.8])
    mc, se = _mc(c, steps, w)
    assert abs(mc - dither_attenuation(steps, w)) <= 4 * se, (mc, se)


def test_a_linked_pair_is_one_term_of_its_source():
    """Channel 1 stored as 1.5 x channel 0 (its draw): the pair attenuates as sinc((w0 + 1.5 w1) step0 / 2), never as two
    independent sincs (which this draw's mean refutes by far more than 4 SE)."""
    c = np.array([0.37, 0.555, -0.2])
    steps = np.array([0.9, 1.35, 0.5])
    w = np.array([1.1, 0.8, 0.7])
    lk = ((1, 0, 1.5),)
    mc, se = _mc(c, steps, w, linked=lk)
    one = dither_attenuation(steps, w, lk)
    assert abs(mc - one) <= 4 * se, (mc, se, one)                # the draws' mean: the pair is one term
    assert one == pytest.approx(np.sinc((1.1 + 1.5 * 0.8) * 0.9 / 2 / np.pi) * np.sinc(0.7 * 0.5 / 2 / np.pi), rel=1e-15)
    two = dither_attenuation(steps, w)                          # the pair read as two independent draws
    assert abs(mc - two) > 20 * se


def test_link_declarations_are_read_and_refused_by_name():
    assert links(None, 4) == ()
    assert links([{"column": 3, "source": 1, "factor": -2.0}], 4) == ((3, 1, -2.0),)
    for bad in ([{"column": 4, "source": 1, "factor": 1.0}], [{"column": 1, "source": 1, "factor": 1.0}],
                [{"column": 2, "source": 1, "factor": 0.0}], [{"column": 2, "source": 1, "factor": float("nan")}],
                [{"column": 2, "source": 1, "factor": 1.0}, {"column": 1, "source": 0, "factor": 1.0}],
                [{"column": 2, "source": 1}], {"column": 2}):
        with _refused("dither_link_invalid"):
            links(bad, 4)


def test_the_correction_divides_and_refuses_below_the_floor():
    assert correct(0.9 + 0.1j, 0.96) == pytest.approx((0.9 + 0.1j) / 0.96, rel=1e-15)
    assert ATTENUATION_FLOOR == 0.95
    for A in (0.9499999, float("nan")):
        with _refused("dither_attenuation_too_strong"):
            correct(1.0, A)


# ---- the surface read ------------------------------------------------------------------------------------------------

def _rung(step, n_w=4000, order=2, Kc=9, linked=None, seed=11):
    rng = np.random.default_rng(seed)
    n_ch = 2 * order
    x = rng.normal(size=(n_w, n_ch, Kc)) * 3e-3
    if linked:
        for e in linked:
            x[:, e["column"]] = e["factor"] * x[:, e["source"]]
    steps = np.full((n_ch, Kc), step, np.float32)
    q = np.round(x / steps + sr.surface_dither(seed, np.arange(n_w), n_ch, Kc)).astype(np.int16)
    pos = {k: np.zeros((n_w, 10), np.float32) for k in ("pos_x", "pos_y", "pos_z")}
    basis = dict(order=order, K=Kc, n_ch=n_ch, dither=dict(kind=sr.DITHER_KIND, seed=seed, first_walker=0,
                                                         index="((walker * n_ch + channel) * K + mode)"))
    if linked:
        basis["linked"] = linked
    meta = dict(walk_params=dict(T=0.02, K=8, diffusivity=2e-9), compression=dict(channels=dict(susc_field_basis=basis)),
                provenance=dict(walk=dict(surface_pool=dict(radius=1e-6, n_instances=1))),
                fidelity=dict(err_max=5e-4, err_truncation=3e-4, surface_basis=dict(rate_max=[1e4] * order)),
                acquisition=dict(G_max=0.5, band_hz=800.0))
    return sr.SurfaceRung(dict(pos, susc_path_dct=q, susc_path_scale=steps, surface_instance=np.zeros(n_w, np.int32)),
                          meta, "synthetic"), x


def _independent_attenuation(rung, w, gate, dt, linked=()):
    """The attenuation from the rung's steps and the read weights w_c g_k, g the gate's cosine projection on the
    window computed here (cosine basis sqrt(2/T) cos(k pi t / T), k >= 1 ... as the reader's projection)."""
    from dmipy_replay.replay import compression
    Kc = rung.arrays["susc_path_scale"].shape[1]
    g = compression.cosine_projection(gate[None, :, None], dt, rung.T, Kc)[0, :, 0]
    step = np.asarray(rung.arrays["susc_path_scale"], np.float64)
    terms = []
    for c in range(step.shape[0]):
        if any(c == j for j, _, _ in linked):
            continue
        wc = w[c] + sum(f * w[j] for j, i, f in linked if i == c)
        terms.append(np.sinc(wc * g * step[c] / 2 / np.pi))
    return float(np.prod(terms))


def test_the_surface_read_divides_out_its_dither_attenuation():
    """A coarse step (attenuation about 0.98): the read is the mean of exp(i phase) DIVIDED by the attenuation of the
    rung's steps at the read weights; the corrected read matches the walkers' undithered phases' mean within 4 SE, the
    uncorrected (or a multiplied) one does not."""
    rung, x = _rung(2.5e-3, n_w=20000)
    n = 400
    gate, dt = np.ones(n), 5e-5
    G = np.zeros((n, 3))
    a, b = np.array([900.0, 600.0]), np.array([-700.0, 800.0])
    w = np.array([a[0], b[0], a[1], b[1]])
    ph, att = sr.surface_phases(rung, [(G, 1.0, 2e-9, 0.0, a, b)], gate, dt, attenuation=True)
    assert att[0] == pytest.approx(_independent_attenuation(rung, w, gate, dt), rel=1e-13) and 0.95 < att[0] < 0.995, att
    got = sr.surface_signal(rung, G, gate, dt, s=1.0, D=2e-9, A=0.0, a=a, b=b)
    z = np.exp(1j * ph[:, 0])
    assert got.value == pytest.approx(z.mean() / att[0], rel=1e-14)
    from dmipy_replay.replay import compression
    g = compression.cosine_projection(gate[None, :, None], dt, rung.T, x.shape[2])[0, :, 0]
    true = np.exp(1j * np.einsum("wck,k,c->w", x, g, w))          # the undithered coefficients' phases

    def bias_over_se(est):
        d = est - true                                            # per walker: the walkers' own spread cancels
        return abs(d.mean()) / math.sqrt((np.var(d.real) + np.var(d.imag)) / d.size)
    assert bias_over_se(z / att[0]) <= 4.0
    assert bias_over_se(z) > 6.0 and bias_over_se(z * att[0]) > 6.0          # uncorrected, or multiplied: biased


def test_a_surface_read_below_the_floor_is_refused_and_a_linked_channel_is_one_term():
    rung, _ = _rung(1.2e-2)
    n = 400
    with _refused("dither_attenuation_too_strong"):
        sr.surface_signal(rung, np.zeros((n, 3)), np.ones(n), 5e-5, s=1.0, D=2e-9, A=0.0, a=np.array([900.0, 600.0]),
                          b=np.array([-700.0, 800.0]))
    lk = [{"column": 2, "source": 0, "factor": 0.5}]
    rung, _ = _rung(1.2e-3, linked=lk)
    assert rung.links == ((2, 0, 0.5),)
    gate, dt = np.ones(n), 5e-5
    w = np.array([900.0, -700.0, 600.0, 800.0])
    _, att = sr.surface_phases(rung, [(np.zeros((n, 3)), 1.0, 2e-9, 0.0, w[[0, 2]], w[[1, 3]])], gate, dt,
                               attenuation=True)
    assert att[0] == pytest.approx(_independent_attenuation(rung, w, gate, dt, ((2, 0, 0.5),)), rel=1e-13)
    assert att[0] != pytest.approx(_independent_attenuation(rung, w, gate, dt), rel=1e-6)


# ---- the g read --------------------------------------------------------------------------------------------------------

def test_the_g_menu_read_divides_its_lead_attenuation_out_exactly():
    """On the menu fixture: the attenuation of the first level (P1) and of the whole lead (P1..P5) from the step table
    and the read weights coef_m gamma g_k chi_c / u0, recomputed here; the served value is the two-level mean of the
    first level divided by A_base and the subset read divided by A_lead, to 1e-12 (multiplied fails)."""
    from pathlib import Path
    from dmipy_replay import Tissue, read_rpk, pgse
    from dmipy_replay.replay import compression, g_menu
    from dmipy_replay.replay.field import contract
    from dmipy_replay.replay.g_read import two_level
    from dmipy_replay.replay.weighted_field import _steps, descriptor, host_components
    data = Path(__file__).parent / "data" / "g_menu"
    ref = json.loads((data / "reference.json").read_text())
    with np.load(data / "reference.npz") as z:
        arrays = {k: z[k] for k in z.files}
    pack = read_rpk(data / "g_menu.rpk")
    n = ref["n_t_per_ms"]
    seq = pgse([[1.0, 0.0, 0.0]], 1e-3, 2e-3, bvalues=[0.0], TE=4e-3, n_t=4 * n + 1)
    r = ref["requests"]["steps"]
    req = g_menu.GRequest([tuple(p) for p in r["bins"]], tuple(r["drift"]))
    got = pack.replay_g_menu_voxels(seq, arrays["voxel"], n_voxels=2, request=req, tissue=Tissue(chi_iso=ref["chi_iso"]),
                                    scanner=ref["scanner_B0"], orientation=np.asarray(ref["rotation"]))
    (a_base, a_lead), = got.attenuation
    ch = descriptor(pack.meta)
    steps = _steps(ch, 21, 8)
    P = pack._prepare(seq, tissue=Tissue(chi_iso=ref["chi_iso"]), scanner=ref["scanner_B0"],
                      orientation=np.asarray(ref["rotation"]), compartment=None, read=dict(tol=None, K=None, modes=None))
    gate = np.asarray(seq.effective_gate, np.float64)[:-1]
    _, t0, T = P["windows"][0]
    g = compression.cosine_projection(gate.reshape(1, -1, 1), float(seq.dt), float(T), 8, t0=t0)[0, :, 0]
    chi_c = np.array([contract(host_components(np.eye(2)[c][:, None])[:, 0], P["b0_dir"], B0=float(P["B0"]),
                               chi_iso=float(P["chi_iso"]), chi_aniso=0.0) for c in range(2)])
    u0 = 1 - 0.7 ** 2
    radii = np.asarray(pack.meta["compression"]["channels"]["susceptibility_grid"]["source"]["outer_radii"])
    assert np.allclose(1 - np.asarray(pack.meta["compression"]["channels"]["susceptibility_grid"]["source"]
                                      ["inner_radii"]) ** 2 / radii ** 2, u0, rtol=1e-12)
    coef = got.coef

    def A(cols):
        out = 1.0
        for c, m in cols:
            out *= np.prod(np.sinc(m * GAMMA * chi_c[:, None] * g[None, :] / u0 * steps[c] / 2 / np.pi))
        return out
    want_base = A([(0, coef[1])])
    want_lead = A([(0, coef[1])] + [(17 + k, coef[2 + k]) for k in range(4)])
    assert a_base == pytest.approx(want_base, rel=1e-13) and a_lead == pytest.approx(want_lead, rel=1e-13)
    assert 1 - a_lead > 1e-9                                       # a real attenuation, far above the test's 1e-12
    for v, (raw, raw_se) in got.uncorrected.items():
        assert abs(got.value[v][0] - raw[0]) > 1e-9 * abs(raw[0])
    # the division, exactly: the two levels rebuilt from the module's own pieces and divided here
    from dmipy_replay.replay.g_read import _columns_phase
    M0 = np.asarray(pack._walker_phases(P, seq), np.float64)[:, 0] / u0
    _, dense = _columns_phase(pack, P, seq, 0, u0)
    sub_rows, sparse = _columns_phase(pack, P, seq, 1, u0)
    base = np.exp(1j * (coef[0] * M0 + coef[1] * dense[:, 0]))
    from dmipy_replay.replay.weighted_field import SALTED_RULE_GROUPED, salted_bucket_sign
    from dmipy_replay.replay.g_menu import menu_log_terms, quartile_edges, quartile_groups
    q = quartile_groups(radii, quartile_edges(radii))
    keys = np.asarray(pack.arrays["weighted_field_g1_keys"])
    buckets, _ = salted_bucket_sign(keys, np.arange(len(radii)), 4, rule=SALTED_RULE_GROUPED)
    slot = q[None, :] * 4 + buckets.astype(np.int64)
    held = (slot[:, :, None] == np.arange(16)).any(axis=1)
    Q = np.where(held, sparse[:, :16], 0.0).reshape(-1, 4, 4)
    log_s = menu_log_terms(M0[sub_rows], np.column_stack([dense[sub_rows, 0], sparse[:, 16:]]), Q, coef, got.k2q)
    voxel = arrays["voxel"]
    for v in got.value:
        members = np.flatnonzero(voxel == v)
        in_sub = voxel[sub_rows] == v
        loc = np.searchsorted(members, sub_rows[in_sub])
        raw, _ = two_level(base[members], log_s[in_sub], loc)
        assert abs(got.uncorrected[v][0][0] - raw) <= 1e-12 * abs(raw)
        val, se = two_level(base[members] / want_base, log_s[in_sub] - np.log(want_lead), loc)
        assert abs(got.value[v][0] - val) <= 1e-12 * abs(val) and abs(got.se[v][0] - se) <= 1e-12 * se


def test_a_linked_g_column_is_one_term_with_its_source():
    """A hand-made declaration on the menu fixture (the writer adopts the form with the host change): column 17 (P2)
    stored as 2 x column 0 (P1). The lead's attenuation then takes, per component and mode, ONE term
    sinc((w_P1 + 2 w_P2) step_P1 / 2) and none for P2; the first level (P1 alone) is unchanged by the link."""
    import copy
    from pathlib import Path
    from dmipy_replay import Tissue, read_rpk, pgse
    from dmipy_replay.replay import g_menu
    from dmipy_replay.replay.weighted_field import descriptor
    data = Path(__file__).parent / "data" / "g_menu"
    ref = json.loads((data / "reference.json").read_text())
    pack = read_rpk(data / "g_menu.rpk")
    n = ref["n_t_per_ms"]
    seq = pgse([[1.0, 0.0, 0.0]], 1e-3, 2e-3, bvalues=[0.0], TE=4e-3, n_t=4 * n + 1)
    P = pack._prepare(seq, tissue=Tissue(chi_iso=ref["chi_iso"]), scanner=ref["scanner_B0"],
                      orientation=np.asarray(ref["rotation"]), compartment=None, read=dict(tol=None, K=None, modes=None))
    coef = np.array([0.5, 0.3, 0.2, 0.1, 0.05, 0.02])
    u0 = 1 - 0.7 ** 2
    plain = g_menu.lead_attenuation(pack, P, seq, coef, u0)
    linked = copy.copy(pack)
    linked.meta = copy.deepcopy(pack.meta)
    descriptor(linked.meta)["linked"] = [{"column": 17, "source": 0, "factor": 2.0}]
    got = g_menu.lead_attenuation(linked, P, seq, coef, u0)
    assert got[0] == plain[0]
    # from the unlinked terms: remove P1's and P2's, put back the merged one
    from dmipy_analytic.constants import GAMMA
    from dmipy_replay.replay import compression
    from dmipy_replay.replay.field import contract
    from dmipy_replay.replay.weighted_field import _steps, host_components
    steps = _steps(descriptor(pack.meta), 21, 8)
    gate = np.asarray(seq.effective_gate, np.float64)[:-1]
    _, t0, T = P["windows"][0]
    g = compression.cosine_projection(gate.reshape(1, -1, 1), float(seq.dt), float(T), 8, t0=t0)[0, :, 0]
    chi_c = np.array([contract(host_components(np.eye(2)[c][:, None])[:, 0], P["b0_dir"], B0=float(P["B0"]),
                               chi_iso=float(P["chi_iso"]), chi_aniso=0.0) for c in range(2)])
    per = GAMMA * chi_c[:, None] * g[None, :] / u0
    term = lambda w, s: np.prod(np.sinc(w * s / 2 / np.pi))                       # noqa: E731
    want = plain[1] / term(coef[1] * per, steps[0]) / term(coef[2] * per, steps[17]) \
        * term((coef[1] + 2.0 * coef[2]) * per, steps[0])
    assert got[1] == pytest.approx(want, rel=1e-12) and got[1] != pytest.approx(plain[1], rel=1e-12)
    descriptor(linked.meta)["linked"] = [{"column": 17, "source": 17, "factor": 2.0}]
    with _refused("dither_link_invalid"):
        g_menu.lead_attenuation(linked, P, seq, coef, u0)
