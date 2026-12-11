"""The reader of a pack whose host positions and field are stored with subtractive dither (``host_dither/1``) and whose
field declares linked channels (``linked_channels/1``), on packs the WRITER built by its own path
(``tests/data/host_dither/``: ``make_fixtures.py``, ``SHA256SUMS``):

- T2: the decode is the writer's reference decode, bit for bit, on every pack and window, and on the 4,096-walker pack
  ``decoded - float`` is uniform on ``[-step/2, step/2]`` per stored (channel, mode) and (axis, band).
- T3: the corrected dequantised read against the float read, at a direction and gate where a linked pair's
  ``f W_link`` is half of ``W_src`` and of the opposite sign: no bias within Monte Carlo, the per-walker phase error's
  variance the dither's ``sigma_q^2``, and the attenuation the writer's. A read below the 0.95 floor is refused.
- T4: a walker slice, a window and a window prefix regenerate the whole pack's dither, and the stored codes are
  ``rint(c / step + u)`` with ``u`` derived in this file from the record's rule.
- T6: the linked pack's twelve channels are the writer's reference decode and the six-channel pack's within the rounding,
  on every channel and the 13 directions of the writer's field certificate.
- A pack with neither feature decodes byte for byte and replays within four ULPs of main's reader.
- A pack with neither feature matches the legacy phase-to-signal read in the same process.
- The refusals by name: an unknown dither record, a link of another pair or factor, a route that does not divide by the
  attenuation, a slice made outside the reader, and the layouts that do not read the features.
"""
import dataclasses
import json
import struct
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay import host_dither as hd
from dmipy_replay.replay.compression import read_position_coeffs
from dmipy_replay.replay.dither import DitherRefusal
from dmipy_replay.replay.features import COLUMNAR_ROUTE, PACK_ROUTE, FeatureRefusal, refuse_unsupported_features
from dmipy_replay.replay.field import CHANNEL_NAMES, contract, field_terms, path_gate_projection, susc_path_coeffs

DATA = Path(__file__).resolve().parent / "data" / "host_dither"
PACKS = ("cell_dither_linked", "cell_dither_6ch", "cell_plain", "lumen_dither_linked", "cell_dither_linked_native8",
         "cell_linked")
FULL = list(CHANNEL_NAMES)
PAIRS = (("aniso_G_xx", "iso_P_xx"), ("aniso_G_yy", "iso_P_yy"), ("aniso_G_xy", "iso_P_xy"))
M64 = (1 << 64) - 1


@pytest.fixture(scope="module", autouse=True)
def _fixtures():
    """Every fixture file is the one ``SHA256SUMS`` states; no test reads a file it does not list."""
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert sha256((DATA / name).read_bytes()).hexdigest() == digest, name


@pytest.fixture(scope="module")
def ref():
    with np.load(DATA / "reference.npz") as z:
        return {k: z[k] for k in z.files}


def load(name):
    return dr.read_rpk(str(DATA / f"{name}.rpk"), allow_uncertified=True)


def field_meta(pack):
    return pack.meta["compression"]["channels"]["susc_field_basis"]


def raw(name):
    """``(tensors, meta)`` of a fixture as stored."""
    from safetensors.numpy import load_file
    b = (DATA / f"{name}.rpk").read_bytes()
    header = json.loads(b[8:8 + struct.unpack("<Q", b[:8])[0]])
    return dict(load_file(str(DATA / f"{name}.rpk"))), json.loads(header["__metadata__"]["rpk"])


def rewritten(tmp_path, name, edit):
    """A copy of fixture ``name`` whose header ``edit(meta)`` changed (its tensors as stored)."""
    from safetensors.numpy import save_file
    tensors, meta = raw(name)
    edit(meta)
    path = tmp_path / f"{name}.rpk"
    save_file(tensors, str(path), metadata={"rpk": json.dumps(meta)})
    return path


# ---------------------------------------------------------------- the stream, derived here from the records' rule text
def splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


def stated_dither(walk_seed, label, window, walkers, n_ch, K):
    """``u`` ``(len(walkers), n_ch, K)`` by the record's ``seed_rule``, ``index`` and ``stream``, in plain integers."""
    seed = splitmix64(splitmix64(walk_seed) ^ int.from_bytes(sha256(label.encode()).digest()[:8], "little"))
    if window:
        seed = splitmix64(splitmix64(seed) ^ splitmix64(window))
    key = splitmix64(seed)
    out = np.empty((len(walkers), n_ch, K))
    for i, w in enumerate(walkers):
        for c in range(n_ch):
            for k in range(K):
                out[i, c, k] = (splitmix64((((w * n_ch + c) * K + k) & M64) ^ key) >> 11) * 2.0 ** -53 - 0.5
    return out


# ------------------------------------------------------------------------------------------------------------- T2
@pytest.mark.parametrize("name", PACKS)
def test_t2_the_decode_is_the_writers_reference_decode(name, ref):
    """Every pack and window: the field (twelve canonical channels, linked ones expanded) and the positions equal the
    writer's ``decode_field`` / ``read_positions`` bit for bit."""
    pack = load(name)
    for w in range(pack.n_windows):
        q = pack.window(w)
        C, names = hd.decode_field(q)
        assert names == FULL
        assert np.array_equal(C, ref[f"{name}_w{w}_field"]), (name, w)
        assert np.array_equal(hd.decode_positions(q), ref[f"{name}_w{w}_pos"]), (name, w)


def _uniform(e, where):
    """``e`` (dither errors over steps, one stored value's walkers): within [-1/2, 1/2], KS against U(-1/2, 1/2) at
    p > 1e-4, mean within 5 se of 0 and variance within 5 se of 1/12."""
    n = e.size
    assert np.abs(e).max() <= 0.5 + 1e-9, (where, np.abs(e).max())
    x = np.sort(e) + 0.5
    ks = max(np.max(np.arange(1, n + 1) / n - x), np.max(x - np.arange(n) / n))
    assert ks < np.sqrt(-np.log(1e-4 / 2) / 2) / np.sqrt(n), (where, ks)
    assert abs(e.mean()) < 5 * np.sqrt(1 / 12 / n), (where, e.mean())
    assert abs(e.var() - 1 / 12) < 5 * np.sqrt(1 / 180 / n), (where, e.var())      # var of U^2 for U(-1/2, 1/2)


def test_t2_decoded_less_float_is_uniform_per_value(ref):
    """The 4,096-walker pack against its walk's float coefficients: ``(decoded - float) / step`` per stored field
    (channel, mode) and position (axis, band), in both windows, is the subtractive dither's uniform error. The
    endpoints are stored exactly."""
    pack = load("t3_cell")
    pm = field_meta(pack)
    for w in range(pack.n_windows):
        q = pack.window(w)
        C, names = hd.decode_field(q)
        F = ref["t3_walk_field"][:, w].astype(np.float64)
        step = np.asarray(q.arrays["susc_path_scale"], np.float64)
        for i, ch in enumerate(pm["channels"]):
            for k in range(step.shape[1]):
                _uniform((C[:, names.index(ch), k] - F[:, FULL.index(ch), k]) / step[i, k], (w, ch, k))
        X = hd.decode_positions(q)
        P = ref["t3_walk_pos"][:, w].astype(np.float64)
        pstep = np.asarray(q.arrays["pos_band_scale"], np.float64)[0]                  # (3, K)
        assert np.array_equal(X[:, :2], P[:, :2])
        for a in range(3):
            for k in range(pstep.shape[1]):
                _uniform((X[:, 2 + k, a] - P[:, 2 + k, a]) / pstep[a, k], (w, "pos", a, k))


# ------------------------------------------------------------------------------------------------------------- T3
def t3_setup(ref, chi_iso=None, chi_aniso=None):
    r = json.loads((DATA / "t3_read.json").read_text())
    p = r["pgse"]
    seq = dr.pgse(p["directions"], p["delta"], p["Delta"], bvalues=p["bvalues"])
    scanner = dataclasses.replace(dr.ScannerLimits.of("connectom"), field_T=r["B0"], b0_axis=tuple(r["b0_dir"]))
    tissue = dr.Tissue(chi_iso=r["chi_iso"] if chi_iso is None else chi_iso,
                       chi_aniso=r["chi_aniso"] if chi_aniso is None else chi_aniso)
    return r, seq, scanner, tissue


@pytest.mark.parametrize("scale", [1.0, 2.5 / 7], ids=["at_A_0.96", "at_A_0.995"])
def test_t3_the_corrected_read_against_the_float_read(ref, scale):
    """The spin echo's read of the linked, dithered pack at B0 along (1, 1, 0) / sqrt(2) with chi_aniso = -3 chi_iso,
    where each linked pair's ``f W_link`` is ``-W_src / 2``, against the same read of the walk's float coefficients:

    - the corrected ensemble read is the float read within 4 Monte-Carlo se, and so is the mean over walkers of the
      corrected walker factor over the float one (1 when the correction is right, ``A`` without it);
    - the per-walker phase error's variance is ``sigma_q^2 = sum (gamma g_k W_eff step)^2 / 12`` within 5 se, with
      ``W_eff = W_src + f W_link`` folded here from the contraction's weights;
    - the attenuation each walker is divided by is the writer's (``field_attenuation``) and this file's sinc product.

    At the read ``t3_read.json`` states (A = 0.96), and at 2.5 / 7 of its susceptibility (A = 0.995), where the
    attenuation a wrong weight gives (``W_src`` alone: 0.98; the factor's sign flipped: 0.95) is still above the floor, so
    that the read is made and its bias seen.
    """
    r0 = json.loads((DATA / "t3_read.json").read_text())
    r, seq, scanner, tissue = t3_setup(ref, chi_iso=scale * r0["chi_iso"], chi_aniso=scale * r0["chi_aniso"])
    pack = load("t3_cell")
    pm = field_meta(pack)
    assert [(e["channel"], e["source"], e["factor"]) for e in pm["linked"]] == [(c, s, "-1/6") for c, s in PAIRS]
    assert pm["channels"] == ["iso_P_xx", "iso_P_yy", "iso_P_xy"]
    w, ew, E = pack.walker_signals(seq, tissue=tissue, scanner=scanner, tol=None)
    E = np.asarray(E)[:, 0]
    n = E.shape[0]
    # the float read: the walk's coefficients under the same contraction and gate
    G = float(ref["gamma"])
    d = np.asarray(r["b0_dir"], np.float64)
    W = contract(np.eye(12), d, B0=r["B0"], chi_iso=tissue.chi_iso, chi_aniso=tissue.chi_aniso)        # (12,) T per unit
    F = ref["t3_walk_field"].astype(np.float64)
    phi_f = sum(G * np.einsum("nck,c,k->n", F[:, i], W, path_gate_projection(seq, pack.T_window, F.shape[3],
                                                                              t0=i * pack.T_window))
                for i in range(pack.n_windows))
    E_f = np.exp(1j * phi_f)
    # the effective weights folded here, the gate's projection and the steps
    W_src = np.array([W[FULL.index(s)] for _, s in PAIRS])
    W_eff = W_src + np.array([-W[FULL.index(c)] / 6 for c, _ in PAIRS])
    g = ref["t3_g"]
    step = np.asarray(pack.arrays["susc_path_scale"], np.float64)                       # (3, K): one block
    # no bias within Monte Carlo
    se = np.sqrt(np.mean(np.abs(E - E_f) ** 2) / n)
    bias = abs(E.mean() - E_f.mean())
    assert bias < 4 * se, (bias, se)
    ratio = E / E_f                                                                     # e^{i eps} / A per walker
    se_r = np.sqrt(np.mean(np.abs(ratio - ratio.mean()) ** 2) / n)
    assert abs(ratio.mean() - 1) < 4 * se_r, (ratio.mean(), se_r)
    # the sd increase is sigma_q^2
    eps = np.angle(ratio)
    sigma_q2 = float(np.sum((G * W_eff[:, None] * g[None] * step) ** 2) / 12)
    se_var = np.sqrt(np.var((eps - eps.mean()) ** 2) / n)
    assert abs(eps.var() - sigma_q2) < 5 * se_var, (eps.var(), sigma_q2, se_var)
    # the attenuation: the reader's against the writer's and against the closed form with W_eff folded here
    A = 1.0 / np.abs(E)
    assert np.allclose(W_eff, W_src / 2, rtol=1e-12)                                    # f W_link = -W_src / 2
    assert np.allclose(g, path_gate_projection(seq, pack.T_window, g.shape[0], t0=0.0), rtol=0, atol=1e-15)
    a_true = np.prod(np.sinc(G * W_eff[:, None] * g[None] * step / 2 / np.pi))
    a_src = np.prod(np.sinc(G * W_src[:, None] * g[None] * step / 2 / np.pi))
    assert np.allclose(A, a_true, rtol=1e-12), (A[0], a_true)
    if scale == 1.0:                                                                    # the writer's, at its read
        assert np.allclose(W_eff, ref["t3_W_eff"], rtol=1e-12)
        assert np.allclose(A, ref["t3_attenuation"], rtol=1e-12), (A[0], ref["t3_attenuation"][0])
        assert 0.95 < a_true < 0.97 and a_src < a_true - 0.05, (a_true, a_src)      # the read sees both plants
    else:
        a_flip = np.prod(np.sinc(G * (W_src + (W_src - W_eff))[:, None] * g[None] * step / 2 / np.pi))
        assert 0.99 < a_true and 0.95 < a_flip < a_src < 0.99, (a_true, a_src, a_flip)
    # replay() is the weighted mean of walker_signals, the correction in it
    S = pack.replay(seq, tissue=tissue, scanner=scanner, tol=None, complex_signal=True)
    assert np.allclose(np.asarray(S)[0], (ew * E).sum() / w.sum(), rtol=1e-12)


def test_t3_a_read_below_the_attenuation_floor_is_refused_by_name(ref):
    """The same read at chi_iso = 1e-4 (inside the pack's certified field scale) attenuates to 0.92 < 0.95: refused."""
    _, seq, scanner, tissue = t3_setup(ref, chi_iso=1e-4, chi_aniso=-3e-4)
    with pytest.raises(DitherRefusal, match="dither_attenuation_too_strong") as exc:
        load("t3_cell").replay(seq, tissue=tissue, scanner=scanner, tol=None)
    assert exc.value.name == "dither_attenuation_too_strong"


def test_t3_the_position_attenuation_is_the_sinc_product(ref):
    """A gradient read of the dithered bands without a field: each walker's factor is divided by
    ``prod_window prod_k prod_a sinc(gamma Wp_k,a step_a,k / 2)`` (the reader's band projection; endpoints carry none),
    and the read is the float bands' within its Monte-Carlo se (at this cell's G_max the attenuation is 1 - 4e-7)."""
    from dmipy_replay.replay.compression import band_projection
    pack = load("t3_cell")
    seq = dr.pgse([[1, 0, 0], [0, 1, 0], [0, 0, 1]], 8e-5, 1.2e-4, gradient_strengths=[0.29] * 3, slew_rate=1e5)
    w, ew, E = pack.walker_signals(seq, tol=None)
    E = np.asarray(E)
    G = float(ref["gamma"])
    A = np.ones(E.shape[1])
    phi = 0.0
    for i in range(pack.n_windows):
        Wp = G * band_projection(np.asarray(seq.G_eff, np.float64), float(seq.dt), pack.T_window, pack.K,
                                 t0=i * pack.T_window)                                   # (n_meas, K + 2, 3)
        step = np.asarray(pack.window(i).arrays["pos_band_scale"], np.float64)[0]        # (3, K)
        A = A * np.prod(np.sinc(Wp[:, 2:, :] * step.T[None] / 2 / np.pi), axis=(1, 2))
        phi = phi + np.einsum("nka,mka->nm", ref["t3_walk_pos"][:, i, :pack.K + 2].astype(np.float64), Wp)
    assert np.all(A < 1) and np.allclose(1 / np.abs(E), A[None], rtol=1e-13, atol=0)
    E_f = np.exp(1j * phi)
    se = np.sqrt(np.mean(np.abs(E - E_f) ** 2, axis=0) / E.shape[0])
    assert np.all(np.abs(E.mean(0) - E_f.mean(0)) < 4 * se)


# ------------------------------------------------------------------------------------------------------------- T4
@pytest.mark.parametrize("rows", [(0, 64), (5, 23), (40, 64), (63, 64)])
def test_t4_a_walker_slice_regenerates_the_packs_dither(rows, ref):
    """``ReplayPack.walkers(a, b)`` (and a window of it) decodes the whole pack's rows ``a:b``, in both windows."""
    a, b = rows
    pack = load("cell_dither_linked")
    part = pack.walkers(a, b)
    for w in range(pack.n_windows):
        assert np.array_equal(hd.decode_field(part.window(w))[0], ref[f"cell_dither_linked_w{w}_field"][a:b])
        assert np.array_equal(hd.decode_positions(part.window(w)), ref[f"cell_dither_linked_w{w}_pos"][a:b])


def test_t4_a_window_prefix_regenerates_the_packs_dither(ref):
    """A pack holding window 0 alone (``windows_present`` 1, what ``load(windows=range(1))`` fetches) decodes and reads
    as the whole pack's window 0."""
    pack = load("cell_dither_linked")
    tensors, meta = raw("cell_dither_linked")
    prefix = dr.ReplayPack({k: v for k, v in tensors.items() if "/" not in k}, dict(meta, windows_present=1))
    assert not any(k.startswith("s1/") for k in prefix.arrays)
    assert np.array_equal(hd.decode_field(prefix.window(0))[0], ref["cell_dither_linked_w0_field"])
    assert np.array_equal(hd.decode_positions(prefix.window(0)), ref["cell_dither_linked_w0_pos"])
    seq = dr.pgse([[1, 0, 0]], 4e-5, 1e-4, gradient_strengths=[0.29], slew_rate=1e5)       # within window 0
    kw = dict(tissue=dr.Tissue(chi_iso=7e-7, chi_aniso=-3e-7), scanner=7.0, tol=None, complex_signal=True)
    assert np.array_equal(prefix.replay(seq, **kw), pack.replay(seq, **kw))


@pytest.mark.parametrize("name", ["cell_dither_linked", "lumen_dither_linked"])
def test_t4_the_stored_codes_are_the_stated_streams(name, ref):
    """Against the float walk: in each window the stored codes are ``rint(c / step + u)`` with ``u`` derived HERE from
    the record's rule (sha256 of the label, the window's hash, the index), and the reader's decode is ``(q - u) step``
    with that ``u``: the codes recovered from the decode are those integers."""
    pack = load(name)
    walk = "cell_walk" if name.startswith("cell") else "lumen_walk"
    seed = int(pack.meta["walk_params"]["windows"]["walks"][0]["seed"])
    pm = field_meta(pack)
    stored = list(pm["channels"])
    rows = list(range(0, 64, 7))
    for w in range(pack.n_windows):
        q = pack.window(w)
        C, names = hd.decode_field(q)
        step = np.asarray(q.arrays["susc_path_scale"], np.float64)
        K = step.shape[1]
        u = stated_dither(seed, "host_field", w, rows, len(stored), K)
        idx = [names.index(c) for c in stored]
        codes = C[rows][:, idx] / step[None] + u
        assert np.allclose(codes, np.rint(codes), rtol=0, atol=1e-6), (name, w)
        c = ref[f"{walk}_field"][rows, w][:, [FULL.index(s) for s in stored], :K].astype(np.float64)
        assert np.array_equal(np.rint(codes), np.rint(c / step[None] + u)), (name, w)
        X = hd.decode_positions(q)
        pstep = np.asarray(q.arrays["pos_band_scale"], np.float64)[0]                     # (3, K_b)
        up = stated_dither(seed, "host_pos", w, rows, 3, pstep.shape[1])                  # (n, axis, band)
        pcodes = np.transpose(X[rows][:, 2:], (0, 2, 1)) / pstep[None] + up
        assert np.allclose(pcodes, np.rint(pcodes), rtol=0, atol=1e-6), (name, w)
        P = np.transpose(ref[f"{walk}_pos"][rows, w][:, 2:2 + pstep.shape[1]].astype(np.float64), (0, 2, 1))
        assert np.array_equal(np.rint(pcodes), np.rint(P / pstep[None] + up)), (name, w)


# ------------------------------------------------------------------------------------------------------------- T6
def test_t6_the_linked_pack_reads_as_the_six_channel_pack(ref):
    """``cell_dither_linked`` (three iso_P channels stored, the three aniso_G linked at -1/6) against ``cell_dither_6ch``
    (the same walk, six channels stored, its own dither draws), in both windows: each linked channel is -1/6 times its
    decoded source exactly; every channel differs from the six-channel pack's by at most the two packs' rounding
    (``step/2`` each, ``|f| step_src / 2`` for a linked channel, plus the float check's stated deviation); and so does
    the contracted field (the isotropic and anisotropic terms) on each of the writer's 13 field directions."""
    lk, six = load("cell_dither_linked"), load("cell_dither_6ch")
    pm_l = field_meta(lk)
    dev = float(pm_l["linked_check"]["max_abs_dev_over_step"])
    for w in range(lk.n_windows):
        C_l, names = hd.decode_field(lk.window(w))
        C_6, names6 = hd.decode_field(six.window(w))
        assert names == names6 == FULL
        for c, s in PAIRS:
            assert np.array_equal(C_l[:, FULL.index(c)], -1 / 6 * C_l[:, FULL.index(s)]), c
        s_l = np.asarray(lk.window(w).arrays["susc_path_scale"], np.float64)            # (3, K)
        s_6 = np.asarray(six.window(w).arrays["susc_path_scale"], np.float64)           # (6, K)
        bound = np.zeros((12, s_l.shape[1]))
        for i, s in enumerate(pm_l["channels"]):
            bound[FULL.index(s)] = s_l[i] / 2 + s_6[field_meta(six)["channels"].index(s)] / 2
        for c, s in PAIRS:
            s6c = s_6[field_meta(six)["channels"].index(c)]
            bound[FULL.index(c)] = s_l[pm_l["channels"].index(s)] / 6 / 2 + s6c / 2 + dev * s6c
        bound *= 1 + 1e-9
        diff = np.abs(C_l - C_6)
        assert np.all(diff <= bound[None]), (w, np.max(diff - bound[None]))
        for d in ref["field_directions"]:
            for term_l, term_6, sel in zip(field_terms(C_l, d, axis=1), field_terms(C_6, d, axis=1),
                                           (slice(0, 6), slice(6, 12))):
                wts = np.abs(np.concatenate(_term_weights(d)))[sel]                     # this term's channel weights
                assert np.all(np.abs(term_l - term_6) <= (wts @ bound[sel]) * (1 + 1e-9) + 1e-30), (w, d)


def _term_weights(d):
    from dmipy_replay.replay.field import iso_weights, q_of_H
    return iso_weights(d), q_of_H(d)


def test_t6_a_partly_linked_pack_expands_only_its_declared_pair(ref):
    """``lumen_dither_linked`` links aniso_G_xy alone (xx and yy refused by the writer's check and stored): xy is -1/6
    times its decoded source; xx and yy are their own stored modes, not -1/6 of iso_P."""
    pack = load("lumen_dither_linked")
    pm = field_meta(pack)
    assert [e["channel"] for e in pm["linked"]] == ["aniso_G_xy"] and "aniso_G_xx" in pm["channels"]
    C, names = hd.decode_field(pack)
    assert np.array_equal(C[:, FULL.index("aniso_G_xy")], -1 / 6 * C[:, FULL.index("iso_P_xy")])
    assert not np.allclose(C[:, FULL.index("aniso_G_xx")], -1 / 6 * C[:, FULL.index("iso_P_xx")])
    assert np.array_equal(C, ref["lumen_dither_linked_w0_field"])


def test_t6_a_linked_pack_without_dither_is_read_on_scalar_and_bloch_routes():
    """Scalar and RF-aware replay use the linked anisotropic basis.

    At B0 along (1, 1, 0), the linked pack's per-walker phases match the plain pack's to rounding.
    Dropping the anisotropic term would leave the phase of chi_aniso = 0.
    """
    lk, plain = load("cell_linked"), load("cell_plain")
    assert lk.meta["requires"] == ["linked_channels/1"] and not any("dither_key" in k for k in lk.arrays)
    seq = dr.pgse([[1, 0, 0]], 5e-5, 2e-4, bvalues=[0.0])
    scanner = dataclasses.replace(dr.ScannerLimits.of("connectom"), field_T=7.0, b0_axis=(1.0, 1.0, 0.0))
    phases = {}
    for chi_a in (-3e-7, 0.0):
        tissue = dr.Tissue(chi_iso=7e-7, chi_aniso=chi_a)
        for name, pack in (("linked", lk), ("plain", plain)):
            for route, kw in (("bloch", dict(b1_scale=1.0)), ("scalar", dict(tol=None))):
                E = np.asarray(pack.walker_signals(seq, tissue=tissue, scanner=scanner, **kw)[2])[:, 0]
                phases[chi_a, name, route] = np.angle(E)
    for route in ("bloch", "scalar"):
        assert np.allclose(phases[-3e-7, "linked", route], phases[-3e-7, "plain", route], rtol=0, atol=1e-8), route
        aniso = phases[-3e-7, "linked", route] - phases[0.0, "linked", route]
        assert np.sqrt(np.mean(aniso ** 2)) > 1e-4, route


def test_t6_a_linked_pack_without_dither_is_read_on_the_pose_route():
    pytest.importorskip("scipy")                    # the pose extra
    lk = load("cell_linked")
    seq = dr.pgse([[1, 0, 0]], 5e-5, 2e-4, bvalues=[0.0])
    scanner = dataclasses.replace(dr.ScannerLimits.of("connectom"), field_T=7.0, b0_axis=(1.0, 1.0, 0.0))
    lk.pose_response(seq, tissue=dr.Tissue(chi_iso=7e-7, chi_aniso=-3e-7), scanner=scanner)


# ------------------------------------------------------------------------------------------ the pack with neither
def test_plain_pack_matches_main_reader():
    """Check both windows' decode bytes and the gradient and field replay against main's saved values."""
    golden = json.loads((DATA / "plain_golden.json").read_text())
    pack = load("cell_plain")
    assert pack.n_windows == 2
    for w in range(pack.n_windows):
        arrays = pack.window(w).arrays
        decoded = {
            "positions": read_position_coeffs(arrays),
            "field": susc_path_coeffs(arrays, field_meta(pack))[0],
            "position_steps": arrays["pos_band_scale"],
            "field_steps": arrays["susc_path_scale"],
        }
        for name, actual in decoded.items():
            key = f"w{w}_{name}"
            saved = golden[key]
            expected = np.asarray(saved["values"], dtype=saved["dtype"])
            assert actual.dtype == expected.dtype, key
            assert actual.shape == expected.shape, key
            assert actual.tobytes() == expected.tobytes(), key

    gradient = dr.pgse([[1, 0, 0], [0, 1, 0]], 8e-5, 1.2e-4, gradient_strengths=[0.29, 0.29], slew_rate=1e5)
    field = dr.pgse([[1, 0, 0]], 5e-5, 2e-4, bvalues=[0.0])
    gradient_signal = pack.replay(gradient, complex_signal=True, tol=None)
    field_signal = pack.replay(field, tissue=dr.Tissue(chi_iso=7e-7, chi_aniso=-3e-7), scanner=7.0,
                               complex_signal=True, tol=None)
    # Allow for the measured 1–2 ULP variation from contraction order.
    for name, actual in (("gradient_signal", gradient_signal), ("field_signal", field_signal)):
        expected = np.asarray(golden[name])
        np.testing.assert_array_max_ulp(actual.real, expected[:, 0], maxulp=4)
        np.testing.assert_array_max_ulp(actual.imag, expected[:, 1], maxulp=4)


def test_a_pack_with_neither_feature_reads_as_it_did():
    """The ordinary gradient and field reads use the uncorrected phase-to-signal calculation."""
    pack = load("cell_plain")
    assert "requires" not in pack.meta and not any("dither_key" in k for k in pack.arrays)
    assert field_meta(pack).get("linked") is None
    gradient = dr.pgse([[1, 0, 0], [0, 1, 0]], 8e-5, 1.2e-4, gradient_strengths=[0.29, 0.29], slew_rate=1e5)
    field = dr.pgse([[1, 0, 0]], 5e-5, 2e-4, bvalues=[0.0])
    for seq, tissue, scanner in ((gradient, None, None), (field, dr.Tissue(chi_iso=7e-7, chi_aniso=-3e-7), 7.0)):
        w, ew, phase = pack.walker_phases(seq, tissue=tissue, scanner=scanner, tol=None)
        # Main's scalar replay reduced the uncorrected complex phase factors. These refocused sequences have unit
        # voxel factors, so the public phase read supplies everything needed for that calculation.
        expected = (ew[:, None] * np.exp(1j * np.asarray(phase))).sum(0) / w.sum()
        actual = pack.replay(seq, tissue=tissue, scanner=scanner, complex_signal=True, tol=None)
        np.testing.assert_array_equal(actual, expected)


# ------------------------------------------------------------------------------------------------------- refusals
def test_both_features_are_implemented_on_pack_and_columnar_reads():
    header = {"requires": ["host_dither/1", "linked_channels/1"]}
    refuse_unsupported_features(header, "x", route=PACK_ROUTE)
    refuse_unsupported_features(header, "x", route=COLUMNAR_ROUTE)
    for route in (None, "reuse"):
        with pytest.raises(FeatureRefusal, match="feature_not_supported") as exc:
            refuse_unsupported_features(header, "x", route=route)
        assert exc.value.features == ("host_dither/1", "linked_channels/1")
        assert "by the pack or columnar read" in str(exc.value)


def test_columnar_host_coding_requires_an_origin_table(tmp_path):
    """Declaring support without source rows would yield a plausible but incorrect decode."""
    import shutil
    from dmipy_replay.replay.columnar import open_columnar
    src = Path(__file__).resolve().parent / "data" / "columnar_writer" / "fixed"
    dst = tmp_path / "layout"
    shutil.copytree(src, dst)
    m = json.loads((dst / "manifest.json").read_text())
    m["meta"]["requires"] = ["host_dither/1", "linked_channels/1"]
    (dst / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(hd.HostCodingRefusal, match="host_dither_runs_invalid.*origin_runs"):
        open_columnar(str(dst), allow_uncertified=True)


@pytest.mark.parametrize("field,value", [("kind", "subtractive_uniform_splitmix64/2"), ("label", "host_pos"),
                                         ("index", "((walker * K + mode) * n_ch + channel)"),
                                         ("stream", "(splitmix64(seed ^ index) >> 11) * 2^-53 - 1/2"),
                                         ("seed_rule", "seed = walk_seed")])
def test_an_unknown_dither_record_is_refused_by_name(tmp_path, field, value):
    def edit(meta):
        meta["compression"]["channels"]["susc_field_basis"]["dither"][field] = value
    with pytest.raises(hd.HostCodingRefusal, match="host_dither_record_unknown") as exc:
        dr.read_rpk(str(rewritten(tmp_path, "cell_dither_linked", edit)), allow_uncertified=True)
    assert exc.value.name == "host_dither_record_unknown" and field in str(exc.value)


def test_a_dither_record_whose_runs_miss_rows_is_refused_by_name(tmp_path):
    def edit(meta):
        meta["compression"]["dither"]["runs"] = [[1, 0, 60]]
    with pytest.raises(hd.HostCodingRefusal, match="host_dither_runs_invalid"):
        dr.read_rpk(str(rewritten(tmp_path, "cell_dither_linked", edit)), allow_uncertified=True)


@pytest.mark.parametrize("entry", [{"channel": "aniso_G_xx", "source": "iso_P_xx", "factor": "1/6"},      # the sign flip
                                   {"channel": "aniso_G_yy", "source": "iso_P_xx", "factor": "-1/6"},     # a crossed pair
                                   {"channel": "aniso_G_xx", "source": "iso_P_xx", "factor": -1 / 6},     # not a string
                                   {"channel": "aniso_G_xx", "source": "iso_P_xx", "factor": "-0.1667"},
                                   {"channel": "aniso_G_zz", "source": "iso_local", "factor": "-1/6"},
                                   {"channel": "aniso_G_xx", "source": "iso_P_xx", "factor": "-1/6", "offset": 0}])
def test_a_link_of_another_pair_or_factor_is_refused_by_name(tmp_path, entry):
    def edit(meta):
        meta["compression"]["channels"]["susc_field_basis"]["linked"][0] = entry
    with pytest.raises(hd.HostCodingRefusal, match="linked_channel_invalid"):
        dr.read_rpk(str(rewritten(tmp_path, "cell_dither_linked", edit)), allow_uncertified=True)


def test_a_link_without_its_check_is_refused_by_name(tmp_path):
    def edit(meta):
        meta["compression"]["channels"]["susc_field_basis"]["linked_check"]["rule"] = "float/2"
    with pytest.raises(hd.HostCodingRefusal, match="linked_channel_invalid"):
        dr.read_rpk(str(rewritten(tmp_path, "cell_dither_linked", edit)), allow_uncertified=True)


def test_routes_that_do_not_divide_by_the_attenuation_refuse_by_name():
    """The pose expansion, the RF-aware route, the per-walker phases and the walker primitives refuse a dithered pack;
    the scalar replay at one pose reads it."""
    pack = load("cell_dither_linked")
    seq = dr.pgse([[1, 0, 0]], 8e-5, 1.2e-4, gradient_strengths=[0.29], slew_rate=1e5)
    pack.replay(seq, tol=None)
    calls = {"pose_response": lambda: pack.pose_response(seq),
             "distribution": lambda: pack.replay(seq, orientation=dr.Distribution.uniform()),
             "walker_phases": lambda: pack.walker_phases(seq),
             "bloch": lambda: pack.walker_signals(seq, b1_scale=1.0),
             "primitives": lambda: pack.walker_primitives(seq)}
    for name, call in calls.items():
        with pytest.raises(hd.HostCodingRefusal, match="host_dither_route"):
            call()


def test_a_slice_made_outside_the_reader_is_refused_by_name():
    """Tensors cut without their rows' keys, given a header whose runs cover the whole pack: refused, never read with
    the first rows' dither."""
    from dmipy_replay.replay.compression import walker_rows
    tensors, meta = raw("cell_dither_linked")
    with pytest.raises(hd.HostCodingRefusal, match="host_dither_runs_invalid"):
        dr.ReplayPack(walker_rows(tensors, 10, 30), meta)


# ------------------------------------------------------------------------------------------- the read's quadratic form
FORM_PACKS = ("cell_dither_linked", "cell_dither_6ch", "lumen_dither_linked", "cell_dither_linked_native8", "t3_cell",
              "pos_strong")


def _t3_seq():
    p = json.loads((DATA / "t3_read.json").read_text())["pgse"]
    return dr.pgse(p["directions"], p["delta"], p["Delta"], bvalues=p["bvalues"])


def _strong_seq():
    p = json.loads((DATA / "pos_strong_read.json").read_text())["pgse"]
    return dr.pgse(p["directions"], p["delta"], p["Delta"], gradient_strengths=p["gradient_strengths"],
                   slew_rate=p["slew_rate"])


def _form_reads(ref):
    """``(pack, window, form, w)``: every dithered block form of the fixtures with a read of it -- the field at the T3
    read's B0, chi and gate along its direction and the writer's 13 certificate directions; the positions under the T3
    position test's gradients and the strong read."""
    from dmipy_replay.replay.compression import band_projection
    from dmipy_replay.replay.field import _susc_path_expanded_names, path_mode_count
    r = json.loads((DATA / "t3_read.json").read_text())
    seq = _t3_seq()
    grads = (dr.pgse([[1, 0, 0], [0, 1, 0], [0, 0, 1]], 8e-5, 1.2e-4, gradient_strengths=[0.29] * 3, slew_rate=1e5),
             _strong_seq())
    G = float(ref["gamma"])
    for name in FORM_PACKS:
        pack = load(name)
        pm = field_meta(pack)
        names = _susc_path_expanded_names(pm)
        for i in range(pack.n_windows):
            arrays = pack.window(i).arrays
            if pm.get("dither") is not None:
                M = path_mode_count(arrays, pm)
                g = path_gate_projection(seq, pack.T_window, M, t0=i * pack.T_window)
                for d in [r["b0_dir"], *ref["field_directions"]]:
                    W = contract(np.eye(len(names)), np.asarray(d, np.float64), B0=r["B0"], chi_iso=r["chi_iso"],
                                 chi_aniso=r["chi_aniso"] if "aniso_G_xx" in names else 0.0)
                    W_eff = hd.effective_weights(W, names, list(pm["channels"]), hd.linked_pairs(pm))
                    yield name, i, hd.field_form(arrays, M, W_eff), g[None]
            if hd.POSITION_KEY in arrays:
                for s in grads:
                    if s.G.shape[1] * s.dt > pack.T_window * pack.n_windows:
                        continue
                    Wp = G * band_projection(np.asarray(s.G_eff, np.float64), float(s.dt), pack.T_window, pack.K,
                                             t0=i * pack.T_window)
                    yield name, i, hd.position_form(arrays, pack.K, 3), \
                        np.transpose(Wp[:, 2:, :], (0, 2, 1)).reshape(Wp.shape[0], -1)


def _exact(form, w):
    """The exact product per block and read, ``(n_blocks, n_reads)``."""
    return np.prod(np.sinc(form.half()[:, None] * w[None, :, None, :] / np.pi), axis=(2, 3))


def test_the_quadratic_form_is_the_exact_product_within_its_bound(ref):
    """Every dithered block of every fixture, under the field and gradient reads of the T3, T6 and strong-gradient
    tests: where every term is within ``QUADRATIC_X_MAX`` the read's attenuation is the quadratic form
    ``exp(-v . w^2 / 6)``, at or above the exact product and within ``expm1(QUADRATIC_BOUND |log A|)`` of it; where a
    term is not, it is the exact product. Both cases occur on the fixtures. On synthetic blocks of terms at the
    threshold the bound is reached to within 1 %: it is the form's error, not a loose cap."""
    from dmipy_replay.replay.dither import QUADRATIC_BOUND, QUADRATIC_X_MAX, attenuation, sinc_form
    served = fell_back = 0
    worst = 0.0
    for name, i, form, w in _form_reads(ref):
        got, exact = attenuation(form, w), _exact(form, w)
        quad = np.exp(-(form.v @ (w * w).T) / 6)
        x_max = np.max(np.abs(form.half()[:, None] * w[None, :, None, :]), axis=(2, 3))
        within = x_max <= QUADRATIC_X_MAX
        assert np.array_equal(got[within], quad[within]), (name, i)
        assert np.allclose(got[~within], exact[~within], rtol=1e-14, atol=0), (name, i)
        rel = quad[within] / exact[within] - 1
        assert np.all(rel >= -1e-15) and np.all(rel <= np.expm1(QUADRATIC_BOUND * -np.log(quad[within])) + 1e-15), \
            (name, i, rel.max())
        served, fell_back = served + int(within.sum()), fell_back + int((~within).sum())
        worst = max(worst, float(np.max(np.abs(rel), initial=0.0)))
    assert served and fell_back, (served, fell_back)
    # the bound is tight: 400 terms all at the threshold, and terms drawn below it
    rng = np.random.default_rng(3)
    for half in (np.full((1, 2, 200), QUADRATIC_X_MAX), rng.uniform(0, QUADRATIC_X_MAX, (50, 3, 300))):
        form = sinc_form(2 * half)                                               # steps: twice the half steps
        got, exact = attenuation(form, np.ones((1, half.shape[2]))), _exact(form, np.ones((1, half.shape[2])))
        bound = np.expm1(QUADRATIC_BOUND * -np.log(got))
        assert np.all(got / exact - 1 >= 0) and np.all(got / exact - 1 <= bound + 1e-15)
        if np.all(half == QUADRATIC_X_MAX):
            assert got / exact - 1 >= 0.99 * bound, (got / exact - 1, bound)


def test_a_block_above_the_threshold_takes_the_exact_product(ref):
    """The T3 read's field block (a term beyond ``QUADRATIC_X_MAX``) is divided by the exact product, which the
    quadratic form misses by more than 1e-6 there; and in the strong-gradient read window 0's position block (beyond
    the threshold) is exact while window 1's (within it) is the form: the reader's attenuation is their product."""
    from dmipy_replay.replay.dither import QUADRATIC_X_MAX
    _, seq, scanner, tissue = t3_setup(ref)
    pack = load("t3_cell")
    _, _, E = pack.walker_signals(seq, tissue=tissue, scanner=scanner, tol=None)
    r = json.loads((DATA / "t3_read.json").read_text())
    names = list(CHANNEL_NAMES)
    W = contract(np.eye(12), np.asarray(r["b0_dir"]), B0=r["B0"], chi_iso=r["chi_iso"], chi_aniso=r["chi_aniso"])
    pm = field_meta(pack)
    W_eff = hd.effective_weights(W, names, list(pm["channels"]), hd.linked_pairs(pm))
    A_exact = A_quad = 1.0
    for i in range(pack.n_windows):
        form = hd.field_form(pack.window(i).arrays, ref["t3_g"].shape[0],  W_eff)
        g = path_gate_projection(seq, pack.T_window, ref["t3_g"].shape[0], t0=i * pack.T_window)
        A_exact *= float(_exact(form, g[None])[0, 0])
        A_quad *= float(np.exp(-(form.v[0] @ g ** 2) / 6))
        if i == 0:
            assert np.max(np.abs(form.half([0])[0] * g[None])) > QUADRATIC_X_MAX
    assert np.allclose(1 / np.abs(np.asarray(E)), A_exact, rtol=1e-13, atol=0)
    assert abs(A_quad / A_exact - 1) > 1e-6, (A_quad, A_exact)
    # the strong read: one window exact, one the form
    from dmipy_replay.replay.compression import band_projection
    pack = load("pos_strong")
    seq = _strong_seq()
    _, _, E = pack.walker_signals(seq, tol=None)
    parts = []
    for i in range(pack.n_windows):
        Wp = float(ref["gamma"]) * band_projection(np.asarray(seq.G_eff, np.float64), float(seq.dt), pack.T_window,
                                                   pack.K, t0=i * pack.T_window)
        w = np.transpose(Wp[:, 2:, :], (0, 2, 1)).reshape(Wp.shape[0], -1)
        form = hd.position_form(pack.window(i).arrays, pack.K, 3)
        x_max = float(np.max(np.abs(form.half([0])[0] * w)))
        parts.append(float(_exact(form, w)[0, 0]) if x_max > QUADRATIC_X_MAX else
                     float(np.exp(-(form.v[0] @ w[0] ** 2) / 6)))
        assert (x_max > QUADRATIC_X_MAX) == (i == 0), (i, x_max)
    assert np.allclose(1 / np.abs(np.asarray(E)), parts[0] * parts[1], rtol=1e-14, atol=0)


def test_every_dithered_read_divides_by_the_one_attenuation(monkeypatch, ref):
    """The host field and positions and the g columns' lead read their attenuation through ONE function,
    ``dither.attenuation`` (the quadratic form with its exact fallback): each of them calls it."""
    from dmipy_replay.replay import dither, g_menu
    calls = []
    real = dither.attenuation
    monkeypatch.setattr(dither, "attenuation", lambda form, w: calls.append(form) or real(form, w))
    _, seq, scanner, tissue = t3_setup(ref)
    load("t3_cell").replay(seq, tissue=tissue, scanner=scanner, tol=None)
    assert len(calls) == 1, len(calls)                                        # the field (the read ends in window 0)
    calls.clear()
    load("pos_strong").replay(_strong_seq(), tol=None)
    assert len(calls) == 2, len(calls)                                        # the positions, per window
    # the g columns' lead (the menu fixture's read, as tests/test_dither.py makes it)
    calls.clear()
    data = Path(__file__).parent / "data" / "g_menu"
    gref = json.loads((data / "reference.json").read_text())
    pack = dr.read_rpk(data / "g_menu.rpk")
    n = gref["n_t_per_ms"]
    gseq = dr.pgse([[1.0, 0.0, 0.0]], 1e-3, 2e-3, bvalues=[0.0], TE=4e-3, n_t=4 * n + 1)
    P = pack._prepare(gseq, tissue=dr.Tissue(chi_iso=gref["chi_iso"]), scanner=gref["scanner_B0"],
                      orientation=np.asarray(gref["rotation"]), compartment=None, read=dict(tol=None, K=None, modes=None))
    a_base, a_lead = g_menu.lead_attenuation(pack, P, gseq, np.array([0.5, 0.3, 0.2, 0.1, 0.05, 0.02]), 1 - 0.7 ** 2)
    assert len(calls) == 2 * len(P["windows"]), len(calls)                   # the base and the lead, per window
    assert 0.95 < a_lead < 1 and 0.95 < a_base < 1


def test_the_form_is_made_once_per_pack_and_field_direction(monkeypatch, ref):
    """``v`` is computed once per pack (and, for the field, per field direction), never per read: a second read of
    the same pack makes no form, a read along another direction makes the field's again."""
    import dataclasses as dc
    from dmipy_replay.replay import dither
    made = []
    real = dither.sinc_form
    monkeypatch.setattr(dither, "sinc_form", lambda *a: made.append(np.shape(a[0])) or real(*a))
    r0 = json.loads((DATA / "t3_read.json").read_text())
    _, seq, scanner, tissue = t3_setup(ref, chi_iso=2.5 / 7 * r0["chi_iso"], chi_aniso=2.5 / 7 * r0["chi_aniso"])
    pack = load("t3_cell")
    pack.replay(seq, tissue=tissue, scanner=scanner, tol=None)
    assert len(made) == 1                                                     # the field form of window 0 (the read's)
    made.clear()
    pack.replay(seq, tissue=tissue, scanner=scanner, tol=None)
    assert made == []
    pack.replay(seq, tissue=tissue, scanner=dc.replace(scanner, b0_axis=(0.6, 0.0, 0.8)), tol=None)
    assert len(made) == 1


def test_the_position_correction_against_the_float_read_at_a_strong_gradient(ref):
    """The strong-gradient read of ``pos_strong`` (a PGSE at 11.9 T/m, ``pos_strong_read.json``), where the position
    attenuation is 0.97 or below, against the same read of the walk's float bands: the corrected read is the float read
    within 4 Monte-Carlo se, the mean corrected/float factor is 1 within 4 se (it is ``A`` without the correction,
    which is more than 4 se from 1), and the phase error's variance is ``sigma_q^2`` within 5 se. Without the
    position correction this read is off by ``1 - A``."""
    from dmipy_replay.replay.compression import band_projection
    pack = load("pos_strong")
    seq = _strong_seq()
    w, ew, E = pack.walker_signals(seq, tol=None)
    E = np.asarray(E)[:, 0]
    n = E.shape[0]
    G = float(ref["gamma"])
    F = np.load(DATA / "pos_strong_float.npz")["pos"].astype(np.float64)          # (n, windows, K + 2, 3)
    A, phi, sigma_q2 = 1.0, 0.0, 0.0
    for i in range(pack.n_windows):
        Wp = G * band_projection(np.asarray(seq.G_eff, np.float64), float(seq.dt), pack.T_window, pack.K,
                                 t0=i * pack.T_window)[0]                          # (K + 2, 3)
        step = np.asarray(pack.window(i).arrays["pos_band_scale"], np.float64)[0].T  # (K, 3)
        A *= float(np.prod(np.sinc(Wp[2:] * step / 2 / np.pi)))
        sigma_q2 += float(np.sum((Wp[2:] * step) ** 2) / 12)
        phi = phi + np.einsum("nka,ka->n", F[:, i, :pack.K + 2], Wp)
    assert A <= 0.97 and A > 0.95, A
    assert np.allclose(1 / np.abs(E), A, rtol=1e-11, atol=0)                  # window 1 by the form (its bound: 4e-12)
    E_f = np.exp(1j * phi)
    se = np.sqrt(np.mean(np.abs(E - E_f) ** 2) / n)
    assert abs(E.mean() - E_f.mean()) < 4 * se, (abs(E.mean() - E_f.mean()), se)
    ratio = E / E_f
    se_r = np.sqrt(np.mean(np.abs(ratio - ratio.mean()) ** 2) / n)
    assert abs(ratio.mean() - 1) < 4 * se_r, (ratio.mean(), se_r)
    assert 1 - A > 4 * se_r, (A, se_r)                                          # the omission is visible here
    eps = np.angle(ratio)
    se_var = np.sqrt(np.var((eps - eps.mean()) ** 2) / n)
    assert abs(eps.var() - sigma_q2) < 5 * se_var, (eps.var(), sigma_q2, se_var)
