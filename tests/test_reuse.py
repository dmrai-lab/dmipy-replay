"""The reuse read on synthetic members: the feature route, the seed and the rotations, the gap grid, a lumen read from a
one-rung ladder (the fixture cylinder), the constant field of a gradient-free echo, a surface rung's dither, its
complex standard error and its refusals, a sheath's water weights, the voxel's shares and a converted host's checks.
The reads against the real ladders and their frozen values are ``test_reuse_inputs.py``."""
import json
import math
import shutil
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from dmipy_analytic.constants import GAMMA

import dmipy_replay as dr
from dmipy_replay import sequences
from dmipy_replay.replay import columnar, features, reuse as ru, surface_read as sr
from dmipy_replay.replay.features import FeatureRefusal

DATA = Path(__file__).parent / "data"
CYL = DATA / "cylinder.rpk"                      # one sealed cylinder, r = 2 um, T = 40 ms, D = 2e-9: a one-rung ladder
CHI_COLS = np.array([1.2e-7, 2.5e-7])
OFF = ru.FieldSetting(7.0, (1.0, 0.0, 0.0), 0.0, 0.0)


def _refused(name):
    return pytest.raises((ru.ReuseRefusal, sr.SurfaceRefusal), match=rf"^{name}: ")


# ---- the seed, the rotations, the gap grid --------------------------------------------------------------------------

def test_the_rotation_seed_is_the_first_eight_bytes_of_the_digests_sha256():
    import hashlib
    h, p, s = "11" * 32, "ab" * 32, "0f" * 32
    assert ru.pore_rotation_seed(h, p) == hashlib.sha256(bytes.fromhex(h + p)).digest()[:8].hex()
    assert ru.pore_rotation_seed(h, p, s) == hashlib.sha256(bytes.fromhex(h + p + s)).digest()[:8].hex()
    assert len({ru.pore_rotation_seed(h, p), ru.pore_rotation_seed(p, h), ru.pore_rotation_seed(h, p, s)}) == 3
    with _refused("reuse_meta_invalid"):
        ru.pore_rotation_seed("xyz", p)


def test_the_rotations_are_drawn_in_label_order_from_the_seed():
    seed = "db3257edd4b074a5"
    a = ru.rotation_draws(seed, [5, 2, 9])
    assert a == ru.rotation_draws(seed, [9, 5, 2])                   # the order given does not matter
    rng = np.random.default_rng(int.from_bytes(bytes.fromhex(seed), "big"))
    th, m = rng.random(3) * 2 * np.pi, np.where(rng.random(3) < 0.5, 1.0, -1.0)
    assert [a[k] for k in (2, 5, 9)] == list(zip(th.tolist(), m.tolist()))
    assert a != ru.rotation_draws("00" * 8, [5, 2, 9])
    for t, mi in a.values():
        R = ru.rotation_matrix(t, mi)
        c, s = math.cos(t), math.sin(t)
        assert np.allclose(R.T, [[c, -s], [mi * s, mi * c]]) and np.allclose(R @ R.T, np.eye(2))
        assert np.isclose(np.linalg.det(R), mi)


def test_a_lamella_holds_water_two_pi_r_d_w_on_the_gap_grid():
    a, b, d_s, d_w = 1.0e-6, 1.43e-6, 7.5e-9, 3e-9
    r, w = ru.lamellae(a, b, d_s, d_w)
    N = round((b - a) / d_s)
    assert r.size == w.size == N == 57
    assert np.allclose(r, a + (np.arange(N) + 0.5) * (b - a) / N, rtol=0, atol=1e-21)
    assert np.array_equal(w, 2 * np.pi * r * d_w)                    # proportional to r_k, not r_k^2
    assert np.isclose(w.sum(), np.pi * (b * b - a * a) * d_w / ((b - a) / N), rtol=1e-12)
    for bad in ((b, a, d_s, d_w), (a, a + 1e-9, d_s, d_w), (a, b, 0.0, d_w), (a, b, d_s, 2 * d_s)):
        with _refused("sheath_gap_grid"):
            ru.lamellae(*bad)


# ---- a lumen from the one-rung ladder -------------------------------------------------------------------------------

def _rung(dest, target_floor):
    """The fixture cylinder as a rung shard stating its numerical cap ``fidelity.target_floor`` (removed if None)."""
    from dmipy_replay.replay.container import read_safetensors, write_safetensors
    arrays, header = read_safetensors(CYL)
    meta = json.loads(header["rpk"])
    meta["fidelity"].pop("target_floor", None)
    if target_floor is not None:
        meta["fidelity"]["target_floor"] = target_floor
    write_safetensors(dest, arrays, dict(header, rpk=json.dumps(meta)))
    return dest


def _ladder(tmp_path, *, sha=None, lo=1.5e-6, target_floor=5e-3):
    rungs = tmp_path / "rungs"
    rungs.mkdir(exist_ok=True)
    shard = _rung(rungs / "cylinder.rpk", target_floor)                  # err_max 2.03e-3 within its 5e-3 cap
    doc = dict(format="pore_ladder/1", rungs=[dict(id="c", top_m=2e-6, lo_m=lo, shards=[
        dict(file="cylinder.rpk", sha256=sha or sr.file_sha256(shard))])])
    path = tmp_path / "pore_ladder.json"
    path.write_text(json.dumps(doc))
    return path, rungs


def _lumen(a, *, b=None, c0=None, c1=None, rotation=np.eye(2)):
    b = a / 0.7 if b is None else b
    own = np.zeros(12)
    own[6] = own[7] = 0.5 * np.log(b / a)
    return dict(a=a, c0=np.zeros(12) if c0 is None else c0, c1=np.zeros((12, 2)) if c1 is None else c1, own=own,
                rest_bound=np.array([1e-3, 2e-3]), rotation=rotation, chi=CHI_COLS)


def test_a_lumen_is_read_at_its_radius_over_the_rung_top(tmp_path, monkeypatch):
    path, rungs = _ladder(tmp_path)
    lad = ru.PoreLadder.load(path, sr.file_sha256(path), rungs)
    seen = []
    scale = dr.ReplayPack.at_length_scale

    def spy(self, s):
        seen.append(s)
        return scale(self, s)
    monkeypatch.setattr(dr.ReplayPack, "at_length_scale", spy)
    seq = sequences.pgse([[1.0, 0.0, 0.0]], 0.005, 0.01, gradient_strengths=[0.1])
    for a in (1.6e-6, 1.85e-6, 2e-6):
        seen.clear()
        r = ru.read_lumens(lad, seq, [_lumen(a)], D=2e-9, field=OFF)[0]
        assert seen == [a / 2e-6]                                     # s = a / r_top: not s^2, not the rung's ratio
        assert r.weight == math.pi * a * a and r.err_max == float(dr.ReplayPack.load(CYL, allow_uncertified=True).meta["fidelity"]["err_max"])


def test_a_lumen_outside_the_ladder_or_a_rung_of_another_digest_is_refused(tmp_path):
    path, rungs = _ladder(tmp_path)
    lad = ru.PoreLadder.load(path, sr.file_sha256(path), rungs)
    seq = sequences.gre(0.01)
    for a in (1.5e-6, 1.2e-6, 2.0000001e-6):
        with _refused("pore_outside_ladder"):
            ru.read_lumens(lad, seq, [_lumen(a)], D=2e-9, field=OFF)
    with _refused("reuse_member_digest"):
        ru.PoreLadder.load(path, "0" * 64, rungs)
    (tmp_path / "x").mkdir()
    path2, rungs2 = _ladder(tmp_path / "x", sha="1" * 64)                     # the ladder states another shard digest
    lad2 = ru.PoreLadder.load(path2, sr.file_sha256(path2), rungs2)
    with _refused("reuse_member_digest"):
        ru.read_lumens(lad2, seq, [_lumen(1.8e-6)], D=2e-9, field=OFF)


@pytest.mark.parametrize("cap,name", [(1e-3, "reuse_rung_above_bound"), (None, "reuse_rung_uncertified"),
                                      (0.0, "reuse_rung_uncertified")])
def test_a_rung_whose_err_max_is_above_its_stated_bound_is_refused(tmp_path, cap, name):
    """The rung's err_max (2.03e-3) is held to the bound it states, its numerical cap fidelity.target_floor: a cap
    below it, none, or none positive is refused by name before any walker is read."""
    path, rungs = _ladder(tmp_path, target_floor=cap)
    lad = ru.PoreLadder.load(path, sr.file_sha256(path), rungs)
    with _refused(name):
        ru.read_lumens(lad, sequences.gre(0.01), [_lumen(1.8e-6)], D=2e-9, field=OFF)
    (tmp_path / "ok").mkdir()
    path, rungs = _ladder(tmp_path / "ok", target_floor=2.1e-3)        # a cap just above its err_max: read
    assert ru.read_lumens(ru.PoreLadder.load(path, sr.file_sha256(path), rungs), sequences.gre(0.01), [_lumen(1.8e-6)],
                          D=2e-9, field=OFF)[0].err_max < 2.1e-3


def test_a_gradient_free_echo_of_a_lumen_is_the_constant_field_phase(tmp_path):
    """GRE: exp(i (omega_c0 + omega_own) TE) exactly without c1; a spin echo refocuses it (to the gate's one sample at
    its pulse). omega is formed here
    from the closed forms: H along x, iso = iso_local - P_xx, aniso = G_xx."""
    path, rungs = _ladder(tmp_path)
    lad = ru.PoreLadder.load(path, sr.file_sha256(path), rungs)
    a, b = 1.8e-6, 1.8e-6 / 0.65
    c0 = np.zeros(12)
    c0[0], c0[1], c0[6] = 2e-3, -3e-3, 1.5e-3
    chi_i, chi_a, B0 = -1e-7, -0.5e-7, 3.0
    field = ru.FieldSetting(B0, (1.0, 0.0, 0.0), chi_i, chi_a)
    omega = GAMMA * B0 * (chi_i * (c0[0] - c0[1]) + chi_a * (c0[6] + 0.5 * np.log(b / a)))
    R = ru.rotation_matrix(0.9, -1.0)
    for TE in (0.01, 0.03):
        r = ru.read_lumens(lad, sequences.gre(TE), [_lumen(a, b=b, c0=c0, rotation=R)], D=2e-9, field=field)[0]
        assert abs(r.value[0] - np.exp(1j * omega * TE)) < 1e-12, (TE, r.value[0], np.exp(1j * omega * TE))
        assert r.rest == 1e-3                                         # |chi_eff| sin^2 x 3 / 7 is inside the 1.2e-7 column
    se = sequences.pgse([[1.0, 0.0, 0.0]], 0.005, 0.01, gradient_strengths=[0.0], TE=0.03)
    r = ru.read_lumens(lad, se, [_lumen(a, b=b, c0=c0, rotation=R)], D=2e-9, field=field)[0]
    I = float(np.asarray(se.effective_gate, np.float64)[:-1].sum()) * float(se.dt)  # the reader's gate: +-1, readout dropped
    assert abs(I) <= 1.0001 * float(se.dt)                            # refocused to within the one sample at the pulse
    assert abs(r.value[0] - np.exp(1j * omega * I)) < 1e-12
    # with c1 the walkers' positions enter: a GRE is no longer the constant phase alone, and it stays a phase
    c1 = np.zeros((12, 2))
    c1[1, 0], c1[1, 1] = 2e4, -1e4                                    # iso_P_xx gradient, per metre
    r1 = ru.read_lumens(lad, sequences.gre(0.03), [_lumen(a, b=b, c0=c0, c1=c1, rotation=R)], D=2e-9, field=field)[0]
    assert 1e-9 < abs(r1.value[0] - np.exp(1j * omega * 0.03)) < 0.05 and abs(r1.value[0]) <= 1.0


def test_a_field_read_outside_the_rest_bounds_premises_is_refused(tmp_path):
    path, rungs = _ladder(tmp_path)
    lad = ru.PoreLadder.load(path, sr.file_sha256(path), rungs)
    seq = sequences.gre(0.01)
    for field, D in ((ru.FieldSetting(7.0, (1.0, 0.0, 0.0), -3e-7, 0.0), 2e-9),       # beyond the 2.5e-7 column
                     (ru.FieldSetting(7.0, (1.0, 0.0, 0.0), -1e-7, 0.0), 1.5e-9)):    # slower than the bound's D
        with _refused("reuse_rest_unbounded"):
            ru.read_lumens(lad, seq, [_lumen(1.8e-6)], D=D, field=field)
    along = ru.FieldSetting(7.0, (0.0, 0.0, 1.0), -3e-7, 0.0)        # B0 along the axis: sin^2 theta = 0, column 0
    assert ru.read_lumens(lad, seq, [_lumen(1.8e-6)], D=2e-9, field=along)[0].rest == 1e-3
    for bad in (dict(B0=0.0), dict(b0_dir=(1.0, 1.0, 0.0)), dict(chi_iso=float("nan"))):
        with _refused("reuse_field_invalid"):
            ru.FieldSetting(**dict(dict(B0=7.0, b0_dir=(1.0, 0.0, 0.0), chi_iso=0.0, chi_aniso=0.0), **bad))


# ---- a surface rung ---------------------------------------------------------------------------------------------------

def _surface(n_w=96, K=8, Kc=9, order=2, T=0.02, D=2e-9, rate=(40.0, 80.0), seed=1029, kind=sr.DITHER_KIND, r=1e-6):
    rng = np.random.default_rng(7)
    n_ch = 2 * order
    x = rng.normal(size=(n_w, n_ch, Kc)) * 3e-3
    step = np.full((n_ch, Kc), 2e-5, np.float32)
    q = np.round(x / step + sr.surface_dither(seed, np.arange(n_w), n_ch, Kc)).astype(np.int16)
    pos = {k: (rng.normal(size=(n_w, K + 2)) * 2e-7).astype(np.float32) for k in ("pos_x", "pos_y", "pos_z")}
    arrays = dict(pos, susc_path_dct=q, susc_path_scale=step, surface_instance=np.zeros(n_w, np.int32))
    meta = dict(walk_params=dict(T=T, K=K, diffusivity=D),
                compression=dict(channels=dict(susc_field_basis=dict(
                    order=order, K=Kc, n_ch=n_ch,
                    dither=dict(kind=kind, seed=seed, first_walker=0, index="((walker * n_ch + channel) * K + mode)")))),
                provenance=dict(walk=dict(surface_pool=dict(radius=r, n_instances=1))),
                fidelity=dict(err_max=5e-4, err_truncation=3e-4, surface_basis=dict(rate_max=list(rate))),
                acquisition=dict(G_max=0.5, band_hz=800.0))
    return sr.SurfaceRung(arrays, meta, "synthetic"), x, step, q


def test_a_surface_rungs_basis_is_decoded_with_its_dither_subtracted():
    rung, x, step, q = _surface()
    got = rung.basis_projection(np.eye(q.shape[2]))                  # each mode projected on itself: the decoded value
    u = sr.surface_dither(1029, np.arange(q.shape[0]), q.shape[1], q.shape[2])
    assert np.array_equal(got, (q.astype(np.float64) - u) * step.astype(np.float64)[None])
    assert np.abs(got - x).max() <= 0.5 * float(step[0, 0]) * (1 + 1e-9)       # within half a step of the value
    with _refused("surface_dither_unknown"):
        _surface(kind="uniform")


def _gre(T, dt=1e-4):
    n = int(round(T / dt))
    return np.zeros((n, 3)), np.ones(n), dt


def test_a_surface_reads_standard_error_is_the_complex_one():
    rung, *_ = _surface()
    G, gate, dt = _gre(0.01)
    a, b = np.array([30.0, 60.0]), np.array([10.0, -20.0])
    ph, att = sr.surface_phases(rung, [(G, 1.0, 2e-9, 5.0, a, b)], gate, dt, attenuation=True)
    assert 1 - 1e-6 < att[0] < 1.0                                   # the basis' dither, divided out of the read
    z = np.exp(1j * ph[:, 0]) / att[0]
    got = sr.surface_signal(rung, G, gate, dt, s=1.0, D=2e-9, A=5.0, a=a, b=b)
    n = z.size
    assert got.value == z.mean() and got.n == n
    assert got.se == math.sqrt((np.var(z.real) + np.var(z.imag)) / n)
    assert got.se_re == math.sqrt(np.var(z.real) / n) and got.se_im == math.sqrt(np.var(z.imag) / n)
    assert got.se > got.se_re


def test_a_surface_read_outside_its_rungs_certificate_is_refused():
    rung, *_ = _surface()
    G, gate, dt = _gre(0.01)
    ok = dict(s=1.0, D=2e-9, A=0.0, a=np.array([1.0, 1.0]), b=np.zeros(2))
    sr.surface_walker_phases(rung, G, gate, dt, **ok)
    cases = [
        ("surface_basis_order", {}, dict(a=np.array([1.0, 1.0, 1.0]), b=np.zeros(3))),
        ("surface_basis_rate", {}, dict(a=np.array([0.0, 81.0]), b=np.zeros(2))),
        ("surface_basis_rate", {}, dict(D=1e-9, a=np.array([0.0, 41.0]), b=np.zeros(2))),   # a = 1/2 halves the rates
        ("surface_basis_coefficients", {}, dict(a=np.ones(2), b=np.zeros(3))),
        ("surface_scale", {}, dict(s=0.0)),
        ("surface_window", dict(T=0.025), {}),                        # 25 ms on a 20 ms window
        ("surface_window", dict(T=0.015), dict(D=1e-9)),              # 15 ms on the 40 ms window of a = 1/2: served ...
    ]
    for name, gate_kw, kw in cases:
        g_ = _gre(gate_kw["T"]) if gate_kw else (G, gate, dt)
        if name == "surface_window" and kw.get("D") == 1e-9:
            sr.surface_walker_phases(rung, *g_, **dict(ok, **kw))   # ... so this one is not refused
            continue
        with _refused(name):
            sr.surface_walker_phases(rung, *g_, **dict(ok, **kw))
    Gp = np.zeros((40, 3))
    Gp[5:15, 0], Gp[25:35, 0] = 0.6, -0.6                             # balanced, beyond G_max 0.5 at s = 1
    with _refused("surface_gradient_envelope"):
        sr.surface_walker_phases(rung, Gp, np.ones(40), 1e-4, **ok)
    sr.surface_walker_phases(rung, Gp, np.ones(40), 1e-4, **dict(ok, s=0.5))   # G_max a / s = 0.5 x 4 / 0.5 at s = 1/2
    with _refused("surface_band"):                                    # 1 ms lobes need more than 8 bands over 20 ms
        sr.surface_walker_phases(rung, Gp * 0.8, np.ones(40), 1e-4, **ok)
    Gu = np.zeros((100, 3))
    Gu[10:30, 0] = 0.1
    with _refused("surface_gradient_unbalanced"):
        sr.surface_walker_phases(rung, Gu, np.ones(100), 1e-4, **ok)


def test_a_surface_rung_of_another_digest_is_refused(tmp_path):
    rung, *_ = _surface()
    np.savez(tmp_path / "pack.npz", **rung.arrays)
    (tmp_path / "meta.json").write_text(json.dumps(rung.meta))
    p, m = sr.file_sha256(tmp_path / "pack.npz"), sr.file_sha256(tmp_path / "meta.json")
    got = sr.SurfaceRung.load(tmp_path / "pack.npz", tmp_path / "meta.json", sha256=p, meta_sha256=m)
    assert got.n_w == rung.n_w and got.order == 2
    for kw in (dict(sha256="0" * 64, meta_sha256=m), dict(sha256=p, meta_sha256="0" * 64)):
        with _refused("surface_member_digest"):
            sr.SurfaceRung.load(tmp_path / "pack.npz", tmp_path / "meta.json", **kw)


@pytest.fixture
def surface_ladder(tmp_path):
    rung, *_ = _surface(r=1.4e-6, order=16, rate=(1e3,) * 16)
    np.savez(tmp_path / "pack.npz", **rung.arrays)
    (tmp_path / "meta.json").write_text(json.dumps(rung.meta))
    doc = dict(format="surface_ladder/1", basis=dict(N_b=16), rungs=[dict(
        rung=0, r_lo_m=1.0e-6, r_top_m=1.4e-6, walk_r_m=1.4e-6, T_s=0.02, path="pack.npz",
        sha256=sr.file_sha256(tmp_path / "pack.npz"), meta_sha256=sr.file_sha256(tmp_path / "meta.json"))])
    return ru.SurfaceLadder(doc, tmp_path, "synthetic"), rung


def test_a_sheath_refuses_an_active_field_past_the_scaled_surface_window(surface_ladder):
    lad, rung = surface_ladder
    sh = dict(a=1.19e-6, b=1.21e-6, d_s=2e-8, d_w=3e-9, s=np.zeros(17, complex),
              rest17=np.zeros(2), rotation=np.eye(2), chi=CHI_COLS)
    field = ru.FieldSetting(7.0, (1.0, 0.0, 0.0), 0.0, -2e-8)
    D = 2e-9
    T_view = rung.T * (1.2e-6 / rung.radius) ** 2 * rung.D0 / D
    short, long = sequences.gre(0.010, n_t=201), sequences.gre(0.018, n_t=201)
    assert float(short.echo_idx) * float(short.dt) < T_view < float(long.echo_idx) * float(long.dt) < rung.T
    assert np.array_equal(ru.read_sheaths(lad, short, [sh], D=D, field=field)[0].dropped, np.zeros(1))
    with _refused("surface_window"):
        ru.read_sheaths(lad, long, [sh], D=D, field=field)


def test_a_sheath_is_its_lamellae_weighted_by_their_water(surface_ladder):
    """A sheath of one rung in a weak field (its own n = 2 and the neighbours' n <= 2): its value is
    sum_k w_k mean_m exp(i phi_km) / sum_k w_k with w_k = 2 pi r_k d_w, and its SE the walkers' complex SE of the
    per-walker sum over its lamellae."""
    lad, rung = surface_ladder
    a, b, d_s, d_w = 1.05e-6, 1.35e-6, 7.5e-9, 3e-9
    seq = sequences.gre(0.01, n_t=201)
    field = ru.FieldSetting(7.0, (1.0, 0.0, 0.0), 0.0, -2e-8)
    s_n = np.zeros(17, complex)
    s_n[0], s_n[1], s_n[2] = 3e-3, 2e3 - 1e3j, 4e8j                  # orders 0..2 only: inside the rung's basis
    R = ru.rotation_matrix(0.4, -1.0)
    sh = dict(a=a, b=b, d_s=d_s, d_w=d_w, s=s_n, rest17=np.zeros(2), rotation=R, chi=CHI_COLS)
    got = ru.read_sheaths(lad, seq, [sh], D=2e-9, field=field)[0]
    N = round((b - a) / d_s)
    r = a + (np.arange(N) + 0.5) * (b - a) / N
    w = 2 * np.pi * r * d_w
    G, gate = np.asarray(seq.G_eff, np.float64)[0], ru.field_gate(seq)
    Z = []
    for rk in r:
        ph, att = sr.surface_phases(rung, [(G, rk / 1.4e-6, 2e-9) + ru.lamella_field(rk, a, b, s_n, R, field)], gate,
                                    float(seq.dt), attenuation=True)
        Z.append(np.exp(1j * ph[:, 0]) / att[0])                     # each lamella's dither attenuation divided out
    Z = np.stack(Z, axis=1)
    zw = Z @ w
    assert zw.imag.var() > zw.real.var() > 0                          # an early read: its error is in the imaginary part
    assert np.isclose(got.value[0], zw.mean() / w.sum(), rtol=0, atol=1e-14)
    assert np.isclose(got.se[0], math.sqrt((zw.real.var() + zw.imag.var()) / zw.size) / w.sum(), rtol=1e-12)
    assert np.isclose(got.weight, w.sum(), rtol=1e-14) and got.err_max == 5e-4 and got.rest == 0.0
    for bad in (dict(a=0.9e-6), dict(b=1.45e-6)):
        with _refused("lamella_outside_ladder"):
            ru.read_sheaths(lad, seq, [dict(sh, **bad)], D=2e-9, field=field)


def test_a_lamellas_field_is_its_sheaths_own_and_its_neighbours_in_the_reference_frame():
    from dmipy_analytic.fields import hollow_cylinder_basis
    a, b, r = 1.0e-6, 1.4e-6, 1.2e-6
    rng = np.random.default_rng(3)
    s = (rng.normal(size=17) + 1j * rng.normal(size=17)) * 1e-12 / (1e-6 ** np.arange(17))
    field = ru.FieldSetting(7.0, (0.6, 0.0, 0.8), -1e-7, -0.8e-7)
    R = ru.rotation_matrix(2.1, -1.0)
    A, an, bn = ru.lamella_field(r, a, b, s, R, field)
    phi = rng.uniform(0, 2 * np.pi, 9)                                # reference-frame angles
    host = (R @ np.stack([np.cos(phi), np.sin(phi)])).T * r
    pts = np.concatenate([host, np.zeros((9, 1))], axis=1)
    own = hollow_cylinder_basis(pts, np.tile([0.0, 0.0, 1.0], (9, 1)), np.full(9, a), np.full(9, b))
    S = sum(s[n] * (host[:, 0] + 1j * host[:, 1]) ** n for n in range(17))
    want = GAMMA * field.tesla(own + ru.sheath_channels(S))
    n = np.arange(1, 17)
    got = A + np.cos(np.outer(phi, n)) @ an + np.sin(np.outer(phi, n)) @ bn
    assert np.allclose(got, want, rtol=0, atol=1e-9 * np.abs(want).max())
    A0, an0, bn0 = ru.lamella_field(r, a, b, s, R, OFF)                # no field: no term
    assert A0 == 0.0 and not np.any(an0) and not np.any(bn0)


# ---- the voxel and the host -----------------------------------------------------------------------------------------

def test_a_voxel_composes_its_parts_by_their_geometric_shares():
    lum = ru.pool([ru.ObjectRead(np.array([0.5 + 0.1j]), *(np.array([x]) for x in (1e-3, 2e-3, 3e-3)), 2.0, 1e-4, 2e-4, np.zeros(1)),
                   ru.ObjectRead(np.array([0.7 + 0.0j]), *(np.array([x]) for x in (1e-3, 1e-3, 1e-3)), 1.0, 4e-4, 0.0, np.zeros(1))])
    assert np.allclose(lum.value, (2 * (0.5 + 0.1j) + 0.7) / 3) and np.allclose(lum.se, (2 * 3e-3 + 1e-3) / 3)
    assert lum.weight == 3.0 and np.isclose(lum.err_max, 2e-4) and np.isclose(lum.rest, 4e-4 / 3)
    mw = ru.pool([ru.ObjectRead(np.array([0.2 - 0.3j]), *(np.array([x]) for x in (1e-3, 1e-3, 5e-3)), 1.0, 1e-3, 1e-3, np.zeros(1))])
    v = ru.compose_voxel((np.array([0.9 + 0.0j]), np.array([2e-3])), 6.0, lum, mw)
    assert np.allclose(v.value, (6 * 0.9 + 3 * lum.value + 1 * mw.value) / 10)
    assert np.allclose(v.se, np.sqrt((0.6 * 2e-3) ** 2 + (0.3 * lum.se) ** 2 + (0.1 * 5e-3) ** 2))
    assert np.isclose(v.bound, 0.3 * (lum.err_max + lum.rest) + 0.1 * 2e-3)
    assert {k: round(p["share"], 12) for k, p in v.parts.items()} == {"host": 0.6, "lumen": 0.3, "myelin_water": 0.1}
    with _refused("reuse_compose_invalid"):
        ru.compose_voxel((np.array([1.0]), np.array([0.0])), 0.0, lum)


def _host(tmp_path, *, seed=None, area_scale=1.0, n=0):
    """A converted host's header and members: three lumens on the one-rung ladder, on a 2 x 2 grid of 50 um voxels
    centred on the origin: lumen 3 inside voxel (1, 1), lumen 1 inside voxel (0, 1), lumen 5 across x = 0."""
    root = tmp_path / "host"
    (root / "reuse").mkdir(parents=True)
    path, rungs = _ladder(tmp_path)
    shutil.copy(path, root / "reuse" / "pore_ladder.json")
    labels, a = np.array([3, 1, 5]), np.array([1.9e-6, 1.6e-6, 1.7e-6])
    centre = np.array([[1e-5, 2e-5, 0.0], [-3e-5, 4e-6, 0.0], [0.5e-6, 2e-5, 0.0]])
    own = np.zeros((3, 12))
    own[:, 6] = own[:, 7] = 0.5 * np.log(1 / 0.7)
    np.savez(root / "reuse" / "pore_field.npz", label=labels, centre=centre, a=a, b=a / 0.7, c0=np.full((3, 12), 1e-3),
             c1=np.zeros((3, 12, 2)), own=own, rest_bound=np.full((3, 2), 1e-3), chi=CHI_COLS, channels=np.array(ru.CHANNELS),
             cell_side=1e-4, revision="r")
    pl, ft = sr.file_sha256(root / "reuse" / "pore_ladder.json"), sr.file_sha256(root / "reuse" / "pore_field.npz")
    src = "5e" * 32
    pools = [dict(label=int(l), role="sealed_pore_reused", centre=c.tolist(), n=n,
                  area=str(Fraction(math.pi * x * x * area_scale))) for l, c, x in zip(labels, centre, a)]
    pools.append(dict(label=7, role="unseeded", centre=[0.0, 0.0, 0.0], n=0, area="1/1000000000000"))
    meta = dict(requires=["sealed_pore_reuse/1"], provenance=dict(converted_from=dict(source_manifest_sha256=src)),
                reuse=dict(pore_ladder=dict(file="reuse/pore_ladder.json", sha256=pl, n_rungs=1),
                           field_table=dict(file="reuse/pore_field.npz", sha256=ft),
                           rotation_seed=seed or ru.pore_rotation_seed(src, pl)),
                start_pools=dict(pools=pools),
                fidelity=dict(per_voxel=dict(grid=dict(shape=[2, 2, 1], voxel_size_m=[5e-5, 5e-5, 1e-4],
                                                       origin_m=[-2.5e-5, -2.5e-5, 0.0], attach="substrate"))))
    return meta, root, rungs


def test_a_converted_host_is_opened_on_the_reuse_route_with_its_members_checked(tmp_path):
    meta, root, rungs = _host(tmp_path)
    host = ru.ReuseHost(meta, root=root, pore_rungs=rungs, surface_rungs=None, where="h")
    assert sorted(host.lumens) == [1, 3, 5] and not host.sheaths and not host.myelin
    assert host.rotations == ru.rotation_draws(host.seed, [1, 3, 5])
    assert np.allclose(host.voxel_box((1, 1, 0)), ((0.0, 5e-5), (0.0, 5e-5)), rtol=0, atol=1e-18)
    seq = sequences.gre(0.02)
    field = ru.FieldSetting(7.0, (1.0, 0.0, 0.0), -1e-7, -1e-7)
    hostread = (np.array([0.8 + 0.1j]), np.array([1e-3]))
    kw = dict(sheaths=[], D_lumen=2e-9, D_water=1e-9, field=field)
    v = host.read_voxel(seq, hostread, 1e-10, voxel=(1, 1, 0), lumens=[3], **kw)
    W = math.pi * 1.9e-6 ** 2
    assert np.isclose(v.parts["lumen"]["share"], W / (W + 1e-10)) and "myelin_water" not in v.parts
    host.read_voxel(seq, hostread, 1e-10, voxel=(0, 1, 0), lumens=[1], **kw)
    with _refused("reuse_row_absent"):
        host.lumen_specs([2])
    with pytest.raises(FeatureRefusal, match="^feature_not_supported: "):          # the feature on another route
        from dmipy_replay.replay.features import refuse_unsupported_features
        refuse_unsupported_features(meta, "h")


def test_a_split_lumen_is_refused_where_the_voxel_is_read(tmp_path, monkeypatch):
    """Membership is whole: a lumen across the voxel's boundary is refused by name (pore_split_lumen), one outside it
    too (pore_not_in_voxel), before any walker is read."""
    meta, root, rungs = _host(tmp_path)
    host = ru.ReuseHost(meta, root=root, pore_rungs=rungs, surface_rungs=None, where="h")
    monkeypatch.setattr(ru, "read_lumens", lambda *a, **k: pytest.fail("a walker was read"))
    kw = dict(sheaths=[], D_lumen=2e-9, D_water=1e-9, field=OFF)
    hostread = (np.array([0.8 + 0.1j]), np.array([1e-3]))
    for voxel, lumens in (((1, 1, 0), [3, 5]), ((0, 1, 0), [5])):       # lumen 5 crosses x = 0, the boundary of both
        with _refused("pore_split_lumen"):
            host.read_voxel(sequences.gre(0.02), hostread, 1e-10, voxel=voxel, lumens=lumens, **kw)
    with _refused("pore_not_in_voxel"):
        host.read_voxel(sequences.gre(0.02), hostread, 1e-10, voxel=(1, 1, 0), lumens=[1], **kw)
    with _refused("reuse_meta_invalid"):
        host.read_voxel(sequences.gre(0.02), hostread, 1e-10, voxel=(2, 0, 0), lumens=[3], **kw)
    with _refused("reuse_row_absent"):
        host.lumen_specs([2])
    with pytest.raises(FeatureRefusal, match="^feature_not_supported: "):          # the feature on another route
        from dmipy_replay.replay.features import refuse_unsupported_features
        refuse_unsupported_features(meta, "h")


@pytest.mark.parametrize("case,name", [
    ("seed", "pore_rotation_seed"), ("area", "reuse_meta_invalid"), ("walked", "reuse_meta_invalid"),
    ("table", "reuse_member_digest"), ("ladder", "reuse_member_digest"), ("no_feature", "reuse_meta_invalid"),
    ("sheath", "reuse_meta_invalid"), ("unknown", "feature_not_supported"), ("grid", "reuse_meta_invalid"),
])
def test_a_converted_host_that_fails_a_check_is_refused_by_name(tmp_path, case, name):
    meta, root, rungs = _host(tmp_path, seed="00" * 8 if case == "seed" else None,
                              area_scale=1.01 if case == "area" else 1.0, n=5 if case == "walked" else 0)
    if case == "table":
        meta["reuse"]["field_table"]["sha256"] = "0" * 64
    if case == "ladder":
        meta["reuse"]["pore_ladder"]["sha256"] = "0" * 64
    if case == "no_feature":
        meta["requires"] = []
    if case == "sheath":
        meta["start_pools"]["pools"].append(dict(label=9, role="sheath_water_reused", centre=[1e-5, 2e-5, 0.0], n=0,
                                                 area="1/1000000000000", a=1.9e-6, b=1.9e-6 / 0.7, d_s=7.5e-9, d_w=3e-9))
    if case == "unknown":
        meta["requires"] = ["sealed_pore_reuse/1", "other/1"]
    if case == "grid":
        del meta["fidelity"]
    with pytest.raises(ValueError, match=rf"^{name}: "):
        ru.ReuseHost(meta, root=root, pore_rungs=rungs, surface_rungs=None, where="h")


def test_a_columnar_host_requiring_reuse_opens_on_the_reuse_route_only(tmp_path):
    src = DATA / "shard_set" / "layout"
    meta, root, rungs = _host(tmp_path)
    lay_root = Path(shutil.copytree(src.parent, tmp_path / "lay")) / src.name
    shutil.copytree(root / "reuse", lay_root / "reuse")
    manifest = lay_root / "manifest.json"
    doc = json.loads(manifest.read_bytes())
    doc["meta"].update({k: v for k, v in meta.items() if k != "fidelity"})          # the layout's own grid
    manifest.write_text(json.dumps(doc))
    with pytest.raises(FeatureRefusal, match=r"^feature_not_supported: .*sealed_pore_reuse/1.* on other routes \(.*reuse"):
        columnar.open_columnar(str(lay_root), allow_uncertified=True)
    with pytest.raises(FeatureRefusal, match="^feature_not_supported: "):
        dr.ReplayPack.open(str(lay_root), allow_uncertified=True)
    lay, host = ru.open_reuse(str(lay_root), pore_rungs=rungs, surface_rungs=None, allow_uncertified=True)
    assert isinstance(lay, columnar.ColumnarPack) and sorted(host.lumens) == [1, 3, 5]
    assert features.SUPPORTED_FEATURES >= {"sealed_pore_reuse/1", "myelin_water_reuse/1"}
    with _refused("reuse_member_remote"):
        ru.open_reuse("hf://owner/name/prefix", pore_rungs=rungs, surface_rungs=None)
