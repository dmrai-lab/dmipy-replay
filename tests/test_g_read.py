"""The grouped weighted field decode and the g-ratio law read, on a pack WRITTEN by dmipy-sim main (566c3fe5) with the
released g-channel layout (``tests/data/g_read``, made by ``tools/make_g_read_fixture.py``; no dmipy-sim here).

Frozen beside the pack: the writer's own decode of every group, the walk's float coefficients it encoded, the released
``salted-hash/1`` bucket and sign of every subset key, and the reference read -- the read's reference implementation
(``law_terms``, 8 salted buckets, moments P0..P5, the Jensen term) with the released sketch rule, run on per-source
phases whose layout projections are the pack's columns -- per walker and per voxel."""
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from dmipy_analytic.constants import GAMMA
from dmipy_replay import ScannerLimits, Tissue, gre, pgse, read_rpk
from dmipy_replay.replay import compression, g_read, host_dither
from dmipy_replay.replay.dither import DitherRefusal
from dmipy_replay.replay.field import CHANNEL_NAMES, contract, path_gate_projection, susc_path_coeffs
from dmipy_replay.replay.g_read import law_coefficients, law_log_terms, layout_projections
from dmipy_replay.replay.replay import ReplayPack
from dmipy_replay.replay.weighted_field import (WeightedFieldRefused, decode_group, descriptor, group_columns,
                                                salted_bucket_sign, sketch_spec)

DATA = Path(__file__).parent / "data" / "g_read"
RTOL = 1e-12


@pytest.fixture(scope="module")
def ref():
    return json.loads((DATA / "reference.json").read_text())


@pytest.fixture(scope="module")
def arrays():
    with np.load(DATA / "reference.npz") as z:
        return {k: z[k] for k in z.files}


@pytest.fixture(scope="module")
def pack():
    return read_rpk(DATA / "g_read.rpk")


def gate(name, ref):
    """The fixture's gates: a gradient-free FID and spin echo of ``TE`` on ``n_t`` samples."""
    if name == "fid":
        return gre(ref["TE"], n_t=ref["n_t"])
    return pgse([[1.0, 0.0, 0.0]], 1e-3, 2e-3, bvalues=[0.0], TE=ref["TE"], n_t=ref["n_t"])


def read(pack, ref, arrays, cell, **kw):
    gname = ref["cells"][cell]["gate"] if cell in ref["cells"] else "fid"
    args = dict(n_voxels=2, cell=cell, tissue=Tissue(chi_iso=ref["chi_iso"]), scanner=ref["scanner_B0"],
                orientation=np.asarray(ref["rotation"]))
    args.update(kw)
    return pack.replay_g_law_voxels(gate(gname, ref), arrays["voxel"], **args)


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def test_the_fixture_is_the_frozen_bytes(ref):
    assert hashlib.sha256((DATA / "g_read.rpk").read_bytes()).hexdigest() == ref["pack_sha256"]


def test_group_columns_are_the_released_layout(pack, ref):
    expected = {int(c): (g, dense) for c, (g, dense) in ref["group_columns"].items()}
    assert group_columns(pack.meta) == expected
    assert descriptor(pack.meta)["weights"]["sketch"]["spec_sha256"] == g_read.LAYOUT_SPEC_SHA256
    assert sketch_spec(8, range(1, 6)) == descriptor(pack.meta)["weights"]["sketch"]["spec"]


def test_decode_matches_the_writer_decode(pack, arrays):
    """Every group decodes bit for bit as dmipy-sim's own decoder, on the same rows; and within half a step of the
    walk's float coefficients the codes were made from (the round trip)."""
    steps = np.asarray(descriptor(pack.meta)["steps"])
    for g, columns in ((0, [0]), (1, list(range(1, 13)))):
        rows, modes = decode_group(pack.arrays, pack.meta, g)
        np.testing.assert_array_equal(rows, arrays[f"rows_g{g}"])
        assert modes.dtype == np.float64 and modes.tobytes() == arrays[f"decode_g{g}_w0"].tobytes()
        original = arrays[f"coeffs_g{g}"][:, 0]
        assert np.all(np.abs(modes - original) <= 0.5 * steps[columns])


def test_the_dense_group_holds_every_walker_in_row_order(pack):
    rows, modes = decode_group(pack.arrays, pack.meta, 0)
    np.testing.assert_array_equal(rows, np.arange(pack.n_walkers))
    assert modes.shape == (pack.n_walkers, 1, 2, 8)


def test_salted_rule_matches_the_released_bucket_and_sign(arrays):
    buckets, signs = salted_bucket_sign(arrays["keys"], np.arange(16), 8)
    np.testing.assert_array_equal(buckets, arrays["buckets"])
    np.testing.assert_array_equal(signs, arrays["signs"])


def test_law_terms_on_the_source_phases_match_the_reference(ref, arrays, pack):
    """The read's arithmetic on the reference's own per-source phases: the layout's projections (the source sum, P1..P5
    and the released sketch), the law's coefficients and the per-walker log S, to 1e-12."""
    radii = np.asarray(pack.meta["compression"]["channels"]["susceptibility_grid"]["source"]["outer_radii"])
    x = 2 * (radii - radii.min()) / (radii.max() - radii.min()) - 1
    sub = np.asarray(ref["subset_rows"])
    for cell, c in ref["cells"].items():
        law = pack.meta["g_promise"]["laws"][cell.split(" | ")[2]]
        coef, k2 = law_coefficients(x, law["u_mean"], law["u_var"])
        assert rel(coef, c["coef"]) < RTOL and abs(k2 - c["k2"]) < RTOL * c["k2"]
        M0, P, Q = layout_projections(arrays[f"Ph_{c['gate']}"][sub], radii, arrays["keys"])
        log_s = law_log_terms(M0, P, Q, coef, k2)
        assert rel(log_s, arrays[f"logS_{c['index']}"]) < RTOL, cell


def test_law_read_matches_the_reference(pack, ref, arrays):
    """The public read of every served (voxel, cell) against the reference's two-level value and standard error."""
    for cell, c in ref["cells"].items():
        r = read(pack, ref, arrays, cell)
        assert r.law == cell.split(" | ")[2]
        assert rel(r.coef, c["coef"]) < RTOL
        assert set(r.value) == {int(v) for v in c["voxels"]}, cell
        for v, rv in c["voxels"].items():
            v = int(v)
            assert abs(r[v] - complex(*rv["value"])) < RTOL * abs(complex(*rv["value"])), (cell, v)
            assert abs(r.se[v] - rv["se"]) < RTOL * rv["se"], (cell, v)
            assert (r.n_walkers[v], r.n_subset[v]) == (rv["n_all"], rv["n_subset"])


def test_a_refused_cell_is_refused_by_name_and_never_served(pack, ref, arrays):
    cell = "SE 4 ms | 1 chi | D"
    assert cell in pack.meta["g_promise"]["refused"]["1"]
    r = read(pack, ref, arrays, cell)
    assert set(r.value) == {0} and [(x.voxel, x.name) for x in r.refused] == [(1, "g_cell_refused")]
    with pytest.raises(ValueError, match="g_cell_refused"):
        r[1]


def test_a_cell_not_promised_is_refused_by_name_everywhere(pack, ref, arrays):
    r = read(pack, ref, arrays, ref["not_promised"])
    assert r.value == {} and [(x.voxel, x.name) for x in r.refused] == [(0, "g_cell_not_promised"),
                                                                        (1, "g_cell_not_promised")]
    with pytest.raises(ValueError, match="g_cell_not_promised"):
        r[0]


def test_a_grouped_pack_replays_its_host_field_with_a_planned_read(pack, ref):
    """The ordinary replay's mode-variance pilot reads the walker rows; a sparse group's tensors hold selected rows and
    are no walker-leading tensor, so they are left out of it."""
    w, ew, phi = pack.walker_phases(gate("fid", ref), tissue=Tissue(chi_iso=ref["chi_iso"]), scanner=ref["scanner_B0"],
                                    orientation=np.asarray(ref["rotation"]))
    assert phi.shape == (pack.n_walkers, 1) and np.all(np.isfinite(phi)) and np.any(phi != 0)


# ---- refusals by name --------------------------------------------------------------------------------------------

def _edited(pack, edit):
    meta = copy.deepcopy(pack.meta)
    edit(meta)
    return ReplayPack(dict(pack.arrays), meta)


def _channel(meta):
    return meta["compression"]["channels"]["weighted_field"]


def _respec(meta, change):
    sk = _channel(meta)["weights"]["sketch"]
    spec = json.loads(sk["spec"])
    change(spec)
    sk["spec"] = json.dumps(spec, sort_keys=True, separators=(",", ":"))
    sk["spec_sha256"] = hashlib.sha256(sk["spec"].encode()).hexdigest()


def _scale(values, i, factor):
    values[i] = factor * values[i]


def _double(values, i):
    _scale(values, i, 2.0)


def _rule(spec):
    spec["rule"] = "salted-hash/3"


def _moments(spec):
    spec["moments"] = [1, 2, 3, 4, 6]


DECODE_REFUSALS = {
    "weighted_field_selector_unknown": lambda m: _channel(m)["groups"][1].update(selector={"g-subset/2": [0, 0]}),
    "weighted_field_selections_digest": lambda m: _channel(m).update(selections_digest="0" * 64),
    "weighted_field_steps_digest": lambda m: _double(_channel(m)["steps"][0][0], 0),
    "weighted_field_sketch_digest": lambda m: _channel(m)["weights"]["sketch"].update(spec_sha256="0" * 64),
    "weighted_field_sketch_rule": lambda m: _respec(m, _rule),
    "weighted_field_layout_spec": lambda m: _respec(m, _moments),
}


@pytest.mark.parametrize("name", sorted(DECODE_REFUSALS))
def test_decode_refuses_by_name(pack, ref, arrays, name):
    edited = _edited(pack, DECODE_REFUSALS[name])
    for group in (0, 1):
        with pytest.raises(WeightedFieldRefused, match=f"^{name}: ") as err:
            decode_group(edited.arrays, edited.meta, group)
        assert err.value.name == name
    with pytest.raises(WeightedFieldRefused, match=f"^{name}: "):
        read(edited, ref, arrays, "FID 4 ms | 1 chi | A")


def _source(meta):
    return meta["compression"]["channels"]["susceptibility_grid"]["source"]


READ_REFUSALS = {
    "g_weights_digest": (lambda m: _scale(_source(m)["outer_radii"], 0, 1.001), {}),
    "g_walked_u_not_uniform": (lambda m: _scale(_source(m)["inner_radii"], 0, 0.9), {}),
    "g_promise_absent": (lambda m: m.pop("g_promise"), {}),
    "g_promise_rule": (lambda m: m["g_promise"].update(rule="g-promise/2"), {}),
    "g_law_parameters": (lambda m: m["g_promise"]["laws"]["A"].pop("u_var"), {}),
    "g_cell_malformed": (lambda m: None, dict(cell="FID 4 ms | A")),
    "g_voxel_grid": (lambda m: None, dict(n_voxels=3)),
    "g_read_tissue": (lambda m: None, dict(tissue=Tissue(chi_iso=1e-7, T2={"extra": 0.07}))),
}


@pytest.mark.parametrize("name", sorted(READ_REFUSALS))
def test_law_read_refuses_by_name(pack, ref, arrays, name):
    edit, kw = READ_REFUSALS[name]
    kw = dict(kw)
    cell = kw.pop("cell", "FID 4 ms | 1 chi | A")
    with pytest.raises(WeightedFieldRefused, match=f"^{name}: "):
        read(_edited(pack, edit), ref, arrays, cell, **kw)


def test_law_read_refuses_a_layout_that_is_not_the_released_one(pack, ref, arrays, monkeypatch):
    """A self-consistent layout other than the pinned release (here: the reader pinned to another digest)."""
    monkeypatch.setattr(g_read, "LAYOUT_SPEC_SHA256", "0" * 64)
    with pytest.raises(WeightedFieldRefused, match="^g_layout_not_released: "):
        read(pack, ref, arrays, "FID 4 ms | 1 chi | A")


def test_law_read_refuses_subset_rows_that_are_not_the_draw(pack, ref, arrays):
    """The stored subset is ``g-subset/1`` of the keys in their start voxels: the voxels given must be the draw's."""
    swapped = 1 - arrays["voxel"]
    with pytest.raises(WeightedFieldRefused, match="^g_subset_rows: "):
        read(pack, ref, {**arrays, "voxel": swapped}, "FID 4 ms | 1 chi | A")


def test_law_read_refuses_a_gradient(pack, ref, arrays):
    seq = pgse([[1.0, 0.0, 0.0]], 1e-3, 2e-3, bvalues=[1e6], TE=ref["TE"], n_t=ref["n_t"])
    with pytest.raises(WeightedFieldRefused, match="^g_read_gradient: "):
        pack.replay_g_law_voxels(seq, arrays["voxel"], n_voxels=2, cell="SE 4 ms | 1 chi | A",
                                 tissue=Tissue(chi_iso=ref["chi_iso"]), scanner=ref["scanner_B0"])


@pytest.fixture(scope="module")
def linked_host():
    path = DATA.parent / "host_dither" / "cell_dither_linked.rpk"
    sums = dict(line.split()[::-1] for line in (path.parent / "SHA256SUMS").read_text().splitlines())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sums[path.name]
    return _host_channel(read_rpk(path, allow_uncertified=True).meta)


def _host_channel(meta):
    return meta["compression"]["channels"]["susc_field_basis"]


def _host_pack(pack, modes, names, *, coding=None, step=None, seed=None, linked=False):
    """Replace the fixture's host modes while holding its g columns and walker rows fixed."""
    meta = copy.deepcopy(pack.meta)
    pm = _host_channel(meta)
    pm.pop("container")
    pm.update(channels=list(names), n_ch=len(names), bits=None, dtype="float64")
    tensors = {k: v for k, v in pack.arrays.items() if not k.startswith("susc_path_")}
    if coding is not None:
        meta["requires"] = ["host_dither/1"]
        record = dict(coding["dither"], runs=[[seed, 0, len(modes)]])
        pm.update(bits=8, dtype="int8", dither=record)
        if linked:
            meta["requires"].append("linked_channels/1")
            pm.update(linked=coding["linked"], linked_check=coding["linked_check"])
        keys = host_dither.row_keys(record, len(modes), 0, "test field")
        u = host_dither.stream(keys, *modes.shape[1:])
        codes = np.rint(modes / step + u)
        assert np.max(np.abs(codes)) < 127
        tensors["susc_path_dct"] = codes.astype(np.int8)
        tensors["susc_path_scale"] = np.full(modes.shape[1:], step)
    else:
        tensors["susc_path_dct"] = modes
    return ReplayPack(tensors, meta)


def _stored_host(pack):
    pm = _host_channel(pack.meta)
    modes, names = susc_path_coeffs(pack.arrays, pm)
    return modes[:, [names.index(name) for name in pm["channels"]]], pm["channels"]


def test_g_host_dither_mean_matches_float_host(pack, ref, arrays, linked_host):
    modes, names = _stored_host(pack)
    cell = "FID 4 ms | 1 chi | D"
    expected = read(_host_pack(pack, modes, names), ref, arrays, cell)
    # A coarse step attenuates this law's host phase by about 2%, with a different factor at unit weight.
    samples = [read(_host_pack(pack, modes, names, coding=linked_host, step=0.0107, seed=int(seed)),
                    ref, arrays, cell).value
               for seed in np.random.default_rng(16).integers(0, 2**64, size=384, dtype=np.uint64)]
    for voxel, target in expected.value.items():
        draws = np.array([sample[voxel] for sample in samples])
        for observed, want in ((draws.real, target.real), (draws.imag, target.imag)):
            se = observed.std(ddof=1) / np.sqrt(len(observed))
            assert abs(observed.mean() - want) < 4 * se


def test_g_host_dither_folds_linked_channel_weights(pack, ref, arrays, linked_host, monkeypatch):
    def forbid_positions(*args, **kwargs):
        pytest.fail("the zero-gradient g read decoded position bands")

    monkeypatch.setattr(compression, "read_position_coeffs", forbid_positions)
    original, names = _stored_host(pack)
    stored = linked_host["channels"]
    modes = original[:, [names.index(name) for name in stored]]
    step = 0.016
    dithered = _host_pack(pack, modes, stored, coding=linked_host, step=step, seed=190, linked=True)

    chi = ref["chi_iso"] / 4
    b0 = ref["scanner_B0"]
    axis = np.array([1., 1., 0.]) / np.sqrt(2)
    scanner = replace(ScannerLimits.of("connectom"), field_T=b0, b0_axis=tuple(axis))
    kw = dict(tissue=Tissue(chi_iso=chi, chi_aniso=-3 * chi), scanner=scanner, orientation=np.eye(3))
    cell = "FID 4 ms | 1 chi | A"
    corrected = read(dithered, ref, arrays, cell, **kw)

    # Independent expansion and exact sinc product for the stored source plus its shared error.
    u = host_dither.stream(dithered.arrays[host_dither.FIELD_KEY], *modes.shape[1:])
    decoded = (dithered.arrays["susc_path_dct"] - u) * step
    plain = _host_pack(pack, np.concatenate([decoded, -decoded / 6], axis=1), names)
    raw = read(plain, ref, arrays, cell, **kw)
    basis = np.eye(len(CHANNEL_NAMES))
    weights = contract(basis, axis, B0=b0, chi_iso=chi, chi_aniso=-3 * chi)
    sources = [CHANNEL_NAMES.index(name) for name in stored]
    links = [CHANNEL_NAMES.index(name) for name in ("aniso_G_xx", "aniso_G_yy", "aniso_G_xy")]
    effective = weights[sources] - weights[links] / 6
    g = path_gate_projection(gate("fid", ref), ref["TE"], modes.shape[-1], t0=0.)
    x = GAMMA * np.outer(effective, g) * step * corrected.coef[0] / (2 * ref["u_walk"])
    attenuation = np.prod(np.sinc(x / np.pi))
    for voxel in raw.value:
        assert corrected[voxel] == pytest.approx(raw[voxel] / attenuation, rel=RTOL)
        assert corrected.se[voxel] == pytest.approx(raw.se[voxel] / attenuation, rel=RTOL)


def test_g_host_dither_refuses_below_the_floor(pack, ref, arrays, linked_host):
    modes, names = _stored_host(pack)
    coarse = _host_pack(pack, modes, names, coding=linked_host, step=0.028, seed=5)
    with pytest.raises(DitherRefusal, match="^dither_attenuation_too_strong:") as err:
        read(coarse, ref, arrays, "FID 4 ms | 1 chi | D")
    assert err.value.name == "dither_attenuation_too_strong"
