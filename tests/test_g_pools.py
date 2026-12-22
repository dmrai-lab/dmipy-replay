"""The pool decode under a g request (``replay.g_pools``): the expected pool shares, the own lumen offset (the package's
1/2), the demyelinated bin, the neighbours' mean per Legendre degree and their second moment, the refusals by name,
and the end-to-end path through the menu read on a hand-built pack (the menu fixture's sources, a one-rung pore ladder,
a synthetic surface rung, hand-made pool tables). Gate 3.1 on the real cell is ``test_g_pools_gate.py``."""
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from dmipy_analytic.constants import GAMMA

from dmipy_replay import Tissue, gre, mgre, read_rpk
from dmipy_replay.phantom import Grid
from dmipy_replay.replay import g_menu, g_pools as gp, reuse as ru, surface_read as sr
from dmipy_replay.replay.g_menu import GNodes, GRequest
from dmipy_replay.replay.g_pools import GPoolRefusal
from dmipy_replay.replay.host_dither import HostCodingRefusal
from dmipy_replay.replay.replay import ReplayPack
from dmipy_replay.replay.weighted_field import WeightedFieldRefused, selections_digest, subset_selected

DATA = Path(__file__).parent / "data"
MENU = DATA / "g_menu"


def _refused(name):
    return pytest.raises(GPoolRefusal, match=rf"^{name}: ")


def _tables(b, *, seed=3, scale=1.0):
    rng = np.random.default_rng(seed)
    n = len(b)
    s0 = (rng.normal(size=(n, 6)) + 1j * rng.normal(size=(n, 6))) * 2e-3 * scale
    sheath = np.zeros((n, 6, 17), complex)
    sheath[:, :, 0] = s0
    sheath[:, :, 1] = (rng.normal(size=(n, 6)) + 1j * rng.normal(size=(n, 6))) * 2e2 * scale
    v = rng.normal(size=(n, 4, 3, 12)) * 1e-2 * scale
    S = np.einsum("iqka,iqkb->iqab", v, v)[:, :, np.triu_indices(12)[0], np.triu_indices(12)[1]]
    return gp.PoolTables(b=np.asarray(b, np.float64), c0=ru.sheath_channels(s0), c1=np.zeros((n, 6, 12, 2)),
                         sheath=sheath, s_lumen=S, s_sheath=0.5 * S, rest_bound=np.zeros((n, 2)),
                         rest17=np.zeros((n, 2)), chi=np.array([1e-6, 2e-6]))


# ---- the pieces ------------------------------------------------------------------------------------------------------

def test_the_pool_shares_are_the_expected_ones():
    """Lumen water pi b^2 E[g^2], myelin water WC pi b^2 E[1 - g^2]: on a two-bin fibre E[g^2] = 0.5 (0.5^2 + 0.9^2) =
    0.53, not (E g)^2 = 0.49; the shares of a request are never those of its mean g."""
    g = np.array([[0.5, 0.9], [1.0, 1.0]])
    w = np.array([[0.5, 0.5], [1.0, 0.0]])
    b = np.array([1e-6, 2e-6])
    lumen, myelin = gp.expected_water(g, w, b, 0.4)
    assert lumen == pytest.approx([math.pi * 1e-12 * 0.53, math.pi * 4e-12], rel=1e-15)
    assert myelin == pytest.approx([0.4 * math.pi * 1e-12 * 0.47, 0.0], rel=1e-15, abs=0)


def test_the_own_lumen_offset_is_the_packages_half():
    """The science's example: -33.4 rad/s at g 0.7, 7 T, chi_A -0.1 ppm, perpendicular (0.5 gamma B0 chi_A ln(1/g),
    not the 3/4 of the uniform-sheath literature form); an isotropic chi gives no lumen offset; g = 1 has no own field."""
    own = gp.lumen_own_channels(np.array([0.7, 1.0]), np.array([1.3e-6, 1.3e-6]))
    perp = ru.FieldSetting(7.0, (1.0, 0.0, 0.0), 0.0, -1e-7)
    omega = GAMMA * perp.tesla(own)
    assert omega[0] == pytest.approx(0.5 * GAMMA * 7.0 * -1e-7 * math.log(1 / 0.7), rel=1e-12)
    assert round(float(omega[0]), 1) == -33.4 and omega[1] == 0.0
    iso = ru.FieldSetting(7.0, (1.0, 0.0, 0.0), -1e-7, 0.0)
    assert GAMMA * iso.tesla(own[0]) == 0.0


def test_the_spread_factor_is_the_quadratic_form_of_each_quartile():
    rng = np.random.default_rng(5)
    M = rng.normal(size=(2, 4, 12, 12))
    M = M + np.swapaxes(M, -1, -2)
    packed = M[..., np.triu_indices(12)[0], np.triu_indices(12)[1]]
    np.testing.assert_array_equal(gp.sym12(packed), M)
    chi = rng.normal(size=12) * 1e-6
    k2q = np.array([0.01, 0.02, 0.0, 0.03])
    want = np.array([sum(k2q[q] * chi @ M[i, q] @ chi for q in range(4)) for i in range(2)])
    np.testing.assert_allclose(gp.spread_exponent(packed, k2q, chi), want, rtol=1e-12)
    F = gp.spread_factor(want, [0.0, 0.02])
    np.testing.assert_allclose(F[:, 1], np.exp(-0.5 * (GAMMA * 0.02) ** 2 * want), rtol=1e-14)
    assert np.all(F[:, 0] == 1.0)


def test_the_neighbours_mean_is_each_table_at_the_requests_legendre_coefficients():
    b = np.linspace(0.8e-6, 1.4e-6, 5)
    T = _tables(b)
    coef = np.array([0.5, 0.1, -0.02, 0.01, 0.0, 0.003])
    c0, c1, s = gp.neighbour_means(T, coef)
    np.testing.assert_allclose(c0, sum(coef[m] * T.c0[:, m] for m in range(6)), rtol=1e-14, atol=0)
    np.testing.assert_allclose(s, sum(coef[m] * T.sheath[:, m] for m in range(6)), rtol=1e-14, atol=0)
    assert c1.shape == (5, 12, 2)


def _closed(field, t):
    chi = gp.chi_vector(field)

    def lumens(spec):
        om = GAMMA * (spec["own"] @ chi + (spec["c0"] @ chi)[spec["fibre"]])
        return np.exp(1j * om[:, None] * np.asarray(t)[None, :])

    def sheaths(spec):
        om = GAMMA * (ru.sheath_channels(spec["s"][:, 0]) @ chi)[spec["fibre"]]
        return (1 - 0.1 * spec["g"])[:, None] * np.exp(1j * om[:, None] * np.asarray(t)[None, :])
    return lumens, sheaths


def test_the_decode_sums_each_bin_at_its_own_g_and_weight():
    """The decode against its definition written out bin by bin: the lumen of bin j of fibre i weighs pi b^2 w g^2 with
    its own offset at g_ij and the neighbours' mean at the request; the myelin water WC pi b^2 w (1 - g^2); a g = 1 bin
    is a lumen of radius b with no own field and no sheath; each fibre's pools carry its spread factor."""
    b = np.array([0.9e-6, 1.2e-6, 1.4e-6])
    T = _tables(b, scale=50.0)
    g = np.array([[0.5, 0.8, 1.0], [0.6, 0.7, 0.75], [0.95, 1.0, 1.0]])
    w = np.array([[0.2, 0.5, 0.3], [0.3, 0.3, 0.4], [0.6, 0.4, 0.0]])
    coef = np.array([0.4, 0.05, 0.0, 0.0, 0.0, 0.0])
    k2q = np.array([0.01, 0.0, 0.02, 0.005])
    field = ru.FieldSetting(7.0, (1.0, 0.0, 0.0), -1e-7, -1e-7)
    t = np.array([0.0, 0.02, 0.04])
    lumens, sheaths = _closed(field, t)
    got = gp.decode_pools(GNodes(g, w), b, wc=0.4, coef=coef, k2q=k2q, tables=T, field=field, t=t, lumens=lumens,
                          sheaths=sheaths, served=(0.25e-6, 2.6e-6))
    chi = gp.chi_vector(field)
    c0, _, s = gp.neighbour_means(T, coef)
    Fl = gp.spread_factor(gp.spread_exponent(T.s_lumen, k2q, chi), t)
    Fs = gp.spread_factor(gp.spread_exponent(T.s_sheath, k2q, chi), t)
    assert np.all(Fl[:, 2] < 0.999) and np.all(Fs[:, 2] < Fl[:, 2] ** 0.4)          # the spread enters, per table
    lum = np.zeros(3, complex)
    mye = np.zeros(3, complex)
    for i in range(3):
        for j in range(3):
            if w[i, j] == 0:
                continue
            own = 0.0 if g[i, j] == 1 else GAMMA * 7.0 * -1e-7 * 0.5 * math.log(1 / g[i, j])
            om = own + GAMMA * float(c0[i] @ chi)
            lum = lum + math.pi * b[i] ** 2 * w[i, j] * g[i, j] ** 2 * np.exp(1j * om * t) * Fl[i]
            if g[i, j] < 1:
                oms = GAMMA * float(ru.sheath_channels(s[i, 0]) @ chi)
                mye = mye + (0.4 * math.pi * b[i] ** 2 * w[i, j] * (1 - g[i, j] ** 2) * (1 - 0.1 * g[i, j])
                             * np.exp(1j * oms * t) * Fs[i])
    np.testing.assert_allclose(got.lumen.signal, lum, rtol=1e-12, atol=0)
    np.testing.assert_allclose(got.myelin_water.signal, mye, rtol=1e-12, atol=0)
    np.testing.assert_allclose(got.pools.signal, lum + mye, rtol=1e-12, atol=0)
    lw, mw = gp.expected_water(g, w, b, 0.4)
    assert got.lumen.water == pytest.approx(lw.sum(), rel=1e-14)
    assert got.myelin_water.water == pytest.approx(mw.sum(), rel=1e-14)
    assert got.pools.water == pytest.approx(lw.sum() + mw.sum(), rel=1e-14)
    np.testing.assert_allclose(got.lumen.value[0], 1.0, rtol=1e-14)               # t = 0: the shares alone


def test_a_bin_outside_the_ladders_served_range_is_refused_by_name():
    b = np.array([1.0e-6, 2.0e-6])
    T = _tables(b)
    field = ru.FieldSetting(7.0, (1.0, 0.0, 0.0), -1e-7, -1e-7)
    lumens, sheaths = _closed(field, [0.01])
    kw = dict(wc=0.4, coef=np.zeros(6), k2q=np.zeros(4), tables=T, field=field, t=[0.01], lumens=lumens,
              sheaths=sheaths)
    ok = GNodes(np.array([[0.5, 1.0], [0.4, 1.0]]), np.array([[0.5, 0.5], [0.5, 0.5]]))
    gp.decode_pools(ok, b, served=(0.25e-6, 2.0e-6), **kw)
    for nodes, served in ((GNodes(np.array([[0.39, 1.0], [0.5, 0.9]]), ok.w), (0.25e-6, 2.0e-6)),  # g below 0.4
                          (GNodes(np.array([[0.4, 1.0], [0.5, 0.9]]), ok.w), (0.45e-6, 2.0e-6)),  # a = 0.4 um <= lo
                          (ok, (0.25e-6, 1.9e-6))):                       # a demyelinated bin, a = b, above the top
        with _refused("g_bin_outside_ladder"):
            gp.decode_pools(nodes, b, served=served, **kw)
    # a bin of no weight is not read, so it is not refused
    gp.decode_pools(GNodes(np.array([[0.3, 1.0], [0.5, 0.9]]), np.array([[0.0, 1.0], [0.5, 0.5]])), b,
                    served=(0.25e-6, 2.0e-6), **kw)
    with _refused("g_pool_tables_invalid"):
        gp.decode_pools(ok, b * 1.01, served=(0.25e-6, 2.0e-6), **kw)


# ---- the members and the end-to-end path -------------------------------------------------------------------------------

def _surface_rung(dest, *, r_top=1.4e-6, T=0.1, n_w=64, order=16, seed=1029):
    rng = np.random.default_rng(7)
    n_ch, Kc, K = 2 * order, 9, 8
    x = rng.normal(size=(n_w, n_ch, Kc)) * 1e-4
    step = np.full((n_ch, Kc), 2e-6, np.float32)
    q = np.round(x / step + sr.surface_dither(seed, np.arange(n_w), n_ch, Kc)).astype(np.int16)
    pos = {k: (rng.normal(size=(n_w, K + 2)) * 2e-7).astype(np.float32) for k in ("pos_x", "pos_y", "pos_z")}
    np.savez(dest / "pack.npz", susc_path_dct=q, susc_path_scale=step, surface_instance=np.zeros(n_w, np.int32), **pos)
    meta = dict(walk_params=dict(T=T, K=K, diffusivity=2e-9),
                compression=dict(channels=dict(susc_field_basis=dict(
                    order=order, K=Kc, n_ch=n_ch,
                    dither=dict(kind=sr.DITHER_KIND, seed=seed, first_walker=0,
                                index="((walker * n_ch + channel) * K + mode)")))),
                provenance=dict(walk=dict(surface_pool=dict(radius=r_top, n_instances=1))),
                fidelity=dict(err_max=5e-4, err_truncation=3e-4, surface_basis=dict(rate_max=[1e6] * order)),
                acquisition=dict(G_max=0.5, band_hz=800.0))
    (dest / "meta.json").write_text(json.dumps(meta))


def _members(tmp_path, b, *, second=("lumen", "sheath"), mean=True, seed=None):
    """A hand-built pack's pool members: the fixture cylinder (r 2 um) as a one-rung pore ladder serving (0.45, 2] um, a
    synthetic surface rung (r 1.4 um) serving (0.45, 1.4] um, and hand-made tables over the menu fixture's
    sources."""
    from dmipy_replay.replay.container import read_safetensors, write_safetensors
    root = tmp_path / "pack"
    pr, sl = root / "pore", root / "surface"
    for d in (root, pr, sl):
        d.mkdir(exist_ok=True)
    arrays, header = read_safetensors(DATA / "cylinder.rpk")
    meta = json.loads(header["rpk"])
    meta["fidelity"]["target_floor"] = 5e-3
    write_safetensors(pr / "cylinder.rpk", arrays, dict(header, rpk=json.dumps(meta)))
    pl = dict(format="pore_ladder/1", rungs=[dict(id="c", top_m=2e-6, lo_m=0.45e-6, shards=[
        dict(file="cylinder.rpk", sha256=sr.file_sha256(pr / "cylinder.rpk"))])])
    (root / "pore_ladder.json").write_text(json.dumps(pl))
    _surface_rung(sl)
    sld = dict(format="surface_ladder/1", basis=dict(N_b=16), rungs=[dict(
        rung=0, r_lo_m=0.45e-6, r_top_m=1.4e-6, walk_r_m=1.4e-6, T_s=0.1, path="pack.npz",
        sha256=sr.file_sha256(sl / "pack.npz"), meta_sha256=sr.file_sha256(sl / "meta.json"))])
    (root / "surface_ladder.json").write_text(json.dumps(sld))
    T = _tables(b)
    np.savez(root / "mean.npz", b=T.b, c0=T.c0, c1=T.c1, sheath_re=T.sheath.real, sheath_im=T.sheath.imag,
             rest_bound=T.rest_bound, rest17=T.rest17, chi=T.chi, channels=np.array(ru.CHANNELS))
    rec = dict(rule=gp.POOL_RULE, sheath_grid=dict(d_s=7.5e-9, d_w=3e-9), cell_area_m2=1.92e-5 ** 2,
               pore_ladder=dict(file="pore_ladder.json", sha256=sr.file_sha256(root / "pore_ladder.json")),
               surface_ladder=dict(file="surface_ladder.json", sha256=sr.file_sha256(root / "surface_ladder.json")),
               second_moment={})
    if mean:
        rec["neighbour_mean"] = dict(file="mean.npz", sha256=sr.file_sha256(root / "mean.npz"))
    for pool, S in (("lumen", T.s_lumen), ("sheath", T.s_sheath)):
        np.savez(root / f"sm_{pool}.npz", S=S, channels=np.array(ru.CHANNELS))
        if pool in second:
            rec["second_moment"][pool] = dict(file=f"sm_{pool}.npz", sha256=sr.file_sha256(root / f"sm_{pool}.npz"))
    rec["rotation_seed"] = seed or ru.pore_rotation_seed(rec["neighbour_mean"]["sha256"] if mean else "0" * 64,
                                                         rec["pore_ladder"]["sha256"], rec["surface_ladder"]["sha256"])
    return dict(g_pools=rec), root


@pytest.fixture(scope="module")
def menu():
    ref = json.loads((MENU / "reference.json").read_text())
    with np.load(MENU / "reference.npz") as z:
        voxel = z["voxel"]
    path = MENU / "g_menu.rpk"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ref["pack_sha256"]
    pack = read_rpk(path)
    b = np.asarray(pack.meta["compression"]["channels"]["susceptibility_grid"]["source"]["outer_radii"])
    return pack, ref, voxel, b


def _open(meta, root):
    return gp.GPoolMembers(meta, root=root, pore_rungs=root / "pore", surface_rungs=root / "surface")


@pytest.fixture(scope="module")
def whole_menu(menu):
    pack, ref, _, b = menu
    meta = copy.deepcopy(pack.meta)
    summary = meta["fidelity"]["per_voxel"]
    domain = meta["substrate"]["domain"]
    lo, hi = np.asarray(domain["box_min"]), np.asarray(domain["box_max"])
    grid = Grid(shape=(1, 1, 1), voxel_size_m=hi - lo, origin_m=(hi + lo) / 2)
    summary.update(grid=grid.to_meta(), n_voxels=1)
    meta["g_promise"]["refused"] = {}
    channel = meta["compression"]["channels"]["weighted_field"]
    group = channel["groups"][1]
    # Keep the draws that would have been selected at the lower threshold in either half of the same walk.
    selector = group["selector"]
    selector["g-subset/1"] = [min(selector["g-subset/1"])]
    channel["selections_digest"] = selections_digest(channel["groups"])
    keys = pack.arrays["weighted_field_g1_keys"]
    selected = subset_selected(keys, np.zeros(len(keys), int), selector["g-subset/1"])
    arrays = {name: data[selected] if name.startswith("weighted_field_g1_") else data
              for name, data in pack.arrays.items()}
    # The split walk carries volume weights per half. This test fixture exercises one cell with equal spin weights.
    arrays["spin_weights"] = np.ones(pack.n_walkers)
    return ReplayPack(arrays, meta), ref, np.zeros(pack.n_walkers, int), b


def test_the_members_are_checked_and_a_missing_table_is_refused_by_name(tmp_path, menu):
    _, _, _, b = menu
    meta, root = _members(tmp_path, b)
    m = _open(meta, root)
    assert m.wc == pytest.approx(0.4, rel=1e-15) and m.served == (0.45e-6, 2e-6)
    assert np.array_equal(m.tables.b, b)
    for kw, name in ((dict(second=("lumen",)), "g_second_moment_missing"),
                     (dict(second=("sheath",)), "g_second_moment_missing"),
                     (dict(mean=False), "g_neighbour_mean_missing"),
                     (dict(seed="00" * 8), "g_pool_members_invalid")):
        meta, root = _members(_sub(tmp_path), b, **kw)
        with _refused(name):
            _open(meta, root)
    meta, root = _members(_sub(tmp_path), b)
    meta["g_pools"]["neighbour_mean"]["sha256"] = "1" * 64
    with _refused("g_pool_members_invalid"):
        _open(meta, root)


def _sub(tmp_path):
    d = tmp_path / f"m{len(list(tmp_path.iterdir()))}"
    d.mkdir()
    return d


def test_the_menu_read_decodes_all_three_pools_end_to_end(tmp_path, whole_menu):
    """Through the reader on the hand-built pack, a gradient echo at 2 and 4 ms (the factory): the lumen pool is each
    bin's ladder read (the constant field phase of its own offset and its neighbours' mean, exactly, on a
    gradient-free echo) at its expected water with its spread factor; the myelin water is each bin's sheath read from
    the surface ladder; the voxel composes the menu read's extra-axonal value with both by their water."""
    pack, ref, voxel, b = whole_menu
    meta, root = _members(tmp_path, b)
    members = _open(meta, root)
    req = np.asarray(ref["requests"]["table"]["table"])
    n = ref["n_t_per_ms"]
    seq = mgre((2e-3, 4e-3), n_t=4 * n + 1)
    kw = dict(n_voxels=1, request=req, tissue=Tissue(chi_iso=ref["chi_iso"]), scanner=ref["scanner_B0"],
              orientation=np.asarray(ref["rotation"]))
    plain = g_menu.replay_g_menu_voxels(pack, seq, voxel, **kw)
    got = pack.replay_g_menu_voxels(seq, voxel, pools=members, D_lumen=2e-9, D_water=2e-9, **kw)
    assert got.pools is not None
    assert plain.pools is None and plain.total == {} and set(plain.value) == {0} and plain.served == "request"
    for v in got.value:
        np.testing.assert_array_equal(got.value[v], plain.value[v])
    nodes = g_menu.realise(GRequest.from_table(req, b), b)
    P = pack._prepare(seq, tissue=Tissue(chi_iso=ref["chi_iso"]), scanner=ref["scanner_B0"],
                      orientation=np.asarray(ref["rotation"]), compartment=None, read=dict(tol=None, K=None, modes=None))
    h = np.asarray(P["b0_dir"], np.float64)
    field = ru.FieldSetting(float(P["B0"]), tuple(h / np.linalg.norm(h)), float(P["chi_iso"]), 0.0)
    chi = gp.chi_vector(field)
    c0, _, s = gp.neighbour_means(members.tables, got.coef)
    t = np.array([float(ru.field_gate(e).sum()) * float(e.dt) for e in g_menu._echo_sequences(seq)])
    Fl = gp.spread_factor(gp.spread_exponent(members.tables.s_lumen, got.k2q, chi), t)
    Fs = gp.spread_factor(gp.spread_exponent(members.tables.s_sheath, got.k2q, chi), t)
    lum = np.zeros(2, complex)
    mye = np.zeros(2, complex)
    mye_se = np.zeros(2)
    for i in range(len(b)):
        for gj, wj in zip(nodes.g[i], nodes.w[i]):
            own = gp.lumen_own_channels(np.array([gj]), np.array([b[i]]))[0]
            om = GAMMA * float((own + c0[i]) @ chi)
            lum += math.pi * b[i] ** 2 * wj * gj ** 2 * np.exp(1j * om * t) * Fl[i]
            if gj < 1:
                sh = dict(a=gj * b[i], b=b[i], d_s=7.5e-9, d_w=3e-9, s=s[i], rest17=np.zeros(2),
                          rotation=members.rotation(i), chi=members.tables.chi)
                reads = [ru.read_sheaths(members.surface_ladder, e, [sh], D=2e-9, field=field)[0]
                         for e in g_menu._echo_sequences(seq)]
                water = 0.4 * math.pi * b[i] ** 2 * wj * (1 - gj ** 2)
                mye += water * np.array([r.value[0] for r in reads]) * Fs[i]
                mye_se += water * np.array([r.se[0] for r in reads]) * Fs[i]
    np.testing.assert_allclose(got.pools.lumen.signal, lum, rtol=1e-11, atol=0)
    np.testing.assert_allclose(got.pools.myelin_water.signal, mye, rtol=1e-11, atol=0)
    assert np.all(mye_se > 0)
    np.testing.assert_allclose(got.pools.myelin_water.signal_se, mye_se, rtol=1e-13, atol=0)
    assert np.all(np.abs(got.pools.lumen.signal / got.pools.lumen.water - 1) > 1e-4)   # a field the pool reads
    extra = 1.92e-5 ** 2 - math.pi * float(np.sum(b ** 2))
    whole = got.pools.pools
    for v in got.value:
        np.testing.assert_allclose(got.total[v], (extra * got.value[v] + whole.signal) / (extra + whole.water),
                                   rtol=1e-14, atol=0)


def test_menu_lumen_composition_refuses_a_host_dithered_pore(tmp_path, whole_menu, monkeypatch):
    pack, ref, voxel, b = whole_menu
    meta, root = _members(tmp_path, b)
    members = _open(meta, root)
    path = DATA / "host_dither" / "lumen_dither_linked.rpk"
    sums = dict(line.split()[::-1] for line in (path.parent / "SHA256SUMS").read_text().splitlines())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sums[path.name]
    dithered = read_rpk(path, allow_uncertified=True)
    # Inject a host-coded shard at the rung boundary to exercise the composition's decoder.
    monkeypatch.setattr(members.pore_ladder, "packs", lambda i: ([dithered], 0.0, np.zeros(2)))
    with pytest.raises(HostCodingRefusal, match="^host_dither_route: the g menu lumen composition"):
        pack.replay_g_menu_voxels(gre(2e-3, n_t=2 * ref["n_t_per_ms"] + 1), voxel, n_voxels=1,
                                 request=np.asarray(ref["requests"]["table"]["table"]), pools=members,
                                 D_lumen=2e-9, D_water=2e-9, tissue=Tissue(chi_iso=ref["chi_iso"]),
                                 scanner=ref["scanner_B0"], orientation=np.asarray(ref["rotation"]))


def test_total_se_includes_the_independent_pool_errors(tmp_path, whole_menu, monkeypatch):
    pack, ref, voxel, b = whole_menu
    meta, root = _members(tmp_path, b)
    members = _open(meta, root)
    monkeypatch.setattr(gp, "spread_factor", lambda exponent, t: np.ones((len(exponent), len(t))))
    for kind, se in (("lumens", 0.1), ("sheaths", 0.2)):
        def bins(self, spec, se=se):
            shape = (len(spec["fibre"]), 1)
            return gp.BinReads(np.ones(shape, complex), np.full(shape, se))
        monkeypatch.setattr(gp.LadderReads, kind, bins)
    seq = gre(2e-3, n_t=2 * ref["n_t_per_ms"] + 1)
    result = pack.replay_g_menu_voxels(seq, voxel, n_voxels=1, request=np.asarray(ref["requests"]["table"]["table"]),
                                      tissue=Tissue(chi_iso=ref["chi_iso"]), scanner=ref["scanner_B0"],
                                      orientation=np.asarray(ref["rotation"]), pools=members, D_lumen=2e-9, D_water=2e-9)
    lumen, myelin = result.pools.lumen, result.pools.myelin_water
    np.testing.assert_allclose(lumen.se, 0.1, rtol=1e-14)
    np.testing.assert_allclose(myelin.se, 0.2, rtol=1e-14)
    extra = members.cell_area - math.pi * np.sum(b ** 2)
    for v, se in result.total_se.items():
        expected = np.sqrt((extra * result.se[v]) ** 2 + (0.1 * lumen.water) ** 2 + (0.2 * myelin.water) ** 2)
        np.testing.assert_allclose(se, expected / (extra + lumen.water + myelin.water), rtol=1e-14)
    assert result.total_se.keys() == result.value.keys() and result.total_se


def test_total_refuses_two_voxels_with_different_water_shares(tmp_path, menu, monkeypatch):
    pack, ref, voxel, b = menu
    meta, root = _members(tmp_path, b)
    members = _open(meta, root)
    walls = pack.meta["substrate"]["walls"]
    sheath = next(w for w in walls if w["outside_pool"] in pack.meta["substrate"]["seeding"]["pools"])
    x = np.asarray(sheath["surface"]["instances"]["centers"])[:, 0]
    lo, hi = (pack.meta["substrate"]["domain"][key][0] for key in ("box_min", "box_max"))
    cut = (lo + hi) / 2

    # Integrate the circular cross sections over the first half, including their periodic images.
    def area_to(edge, centers):
        u = np.clip((edge - centers) / b, -1.0, 1.0)
        return b ** 2 * (np.arcsin(u) + u * np.sqrt(1 - u ** 2))
    left = sum(np.sum(area_to(cut, x + shift) - area_to(lo, x + shift)) for shift in (lo - hi, 0.0, hi - lo))
    right = math.pi * np.sum(b ** 2) - left
    assert left != pytest.approx(right, abs=1e-14)
    seq = gre(2e-3, n_t=2 * ref["n_t_per_ms"] + 1)
    kw = dict(n_voxels=2, request=np.asarray(ref["requests"]["table"]["table"]),
              tissue=Tissue(chi_iso=ref["chi_iso"]), scanner=ref["scanner_B0"], orientation=np.asarray(ref["rotation"]))
    assert pack.replay_g_menu_voxels(seq, voxel, **kw).value.keys() == {0, 1}
    lumen = gp.PoolPart(1e-11, np.array([1e-11 + 0j]))
    myelin = gp.PoolPart(2e-12, np.array([2e-12 + 0j]))
    monkeypatch.setattr(gp, "read_g_pools", lambda *_args, **_kw: gp.GPoolRead(np.array([2e-3]), lumen, myelin))
    with pytest.raises(WeightedFieldRefused, match="^g_pool_total_needs_whole_cell: "):
        pack.replay_g_menu_voxels(seq, voxel, pools=members, D_lumen=2e-9, D_water=2e-9, **kw)


@pytest.mark.parametrize("defect", ["crop", "assignment", "smaller than the cell around every start"])
def test_total_requires_whole_cell_coverage_and_assignments(tmp_path, whole_menu, defect):
    pack, ref, voxel, b = whole_menu
    meta = copy.deepcopy(pack.meta)
    if defect == "crop":
        meta["fidelity"]["per_voxel"]["grid"]["voxel_size_m"][0] /= 2
    elif defect == "smaller than the cell around every start":        # as a walk seeded in a part of the cell
        r0 = np.asarray(pack.r0, np.float64)
        lo, hi = (np.asarray(meta["substrate"]["domain"][key], np.float64) for key in ("box_min", "box_max"))
        low, high = lo.copy(), hi.copy()
        low[0], high[0] = (lo[0] + r0[:, 0].min()) / 2, (hi[0] + r0[:, 0].max()) / 2
        assert lo[0] < low[0] < r0[:, 0].min() and r0[:, 0].max() < high[0] < hi[0]
        meta["fidelity"]["per_voxel"]["grid"] = Grid(shape=(1, 1, 1), voxel_size_m=high - low, origin_m=(high + low) / 2).to_meta()
    else:
        voxel = voxel.copy()
        voxel[0] = -1
    edited = ReplayPack(dict(pack.arrays), meta)
    pool_meta, root = _members(tmp_path, b)
    why = "Every walker must be assigned" if defect == "assignment" else "do not cover the walk's box"
    with pytest.raises(WeightedFieldRefused, match=f"^g_pool_total_needs_whole_cell: .*{why}"):
        edited.replay_g_menu_voxels(gre(2e-3, n_t=2 * ref["n_t_per_ms"] + 1), voxel, n_voxels=1,
                                    request=np.asarray(ref["requests"]["table"]["table"]),
                                    tissue=Tissue(chi_iso=ref["chi_iso"]), scanner=ref["scanner_B0"],
                                    orientation=np.asarray(ref["rotation"]), pools=_open(pool_meta, root),
                                    D_lumen=2e-9, D_water=2e-9)


def test_a_pack_whose_walkers_start_in_a_lumen_is_still_refused(menu):
    pack, ref, voxel, _ = menu
    edited = copy.copy(pack)
    edited.meta = copy.deepcopy(pack.meta)
    edited.meta["substrate"]["seeding"]["pools"] = [0, 1]
    with pytest.raises(ValueError, match="^g_pool_not_decoded: "):
        g_menu.replay_g_menu_voxels(edited, gre(2e-3, n_t=2 * ref["n_t_per_ms"] + 1), voxel, n_voxels=2,
                                    request=GRequest([([0.7], [1.0])] * 4), tissue=Tissue(chi_iso=ref["chi_iso"]),
                                    scanner=ref["scanner_B0"], orientation=np.asarray(ref["rotation"]))


def test_composition_refuses_unwalked_plain_axons(tmp_path):
    path = MENU / "exchange.rpk"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == path.with_suffix(".rpk.sha256").read_text().strip()
    pack = read_rpk(path)
    spec = pack.meta["substrate"]
    b = np.asarray(pack.meta["compression"]["channels"]["susceptibility_grid"]["source"]["outer_radii"])
    side = spec["domain"]["box_max"][0] - spec["domain"]["box_min"][0]
    cell_area = side ** 2
    meta, root = _members(tmp_path, b)
    meta["g_pools"]["cell_area_m2"] = cell_area
    members = _open(meta, root)
    seq = gre(2e-3, n_t=201)
    args = dict(n_voxels=1, request=GRequest([([0.73], [1.0])] * 4), tissue=Tissue(chi_iso=1e-6, chi_aniso=0.0),
                scanner=7.0, orientation=np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]),
                pools=members, D_lumen=2e-9, D_water=2e-9)
    voxel = np.zeros(pack.n_walkers, int)
    plain = next(w for w in spec["walls"] if w["permeability"]["in_to_out"] > 0)
    spec["seeding"]["pools"] = [plain["outside_pool"]]
    plain["permeability"].update(in_to_out=0.0, out_to_in=0.0)

    outside = pack.replay_g_menu_voxels(seq, voxel, **{**args, "pools": None})
    assert outside.served == "request" and outside.water == "extra-axonal" and 0 in outside.value
    with pytest.raises(WeightedFieldRefused, match="^g_pool_composition_incomplete: .*unwalked plain-axon pools"):
        pack.replay_g_menu_voxels(seq, voxel, **args)
