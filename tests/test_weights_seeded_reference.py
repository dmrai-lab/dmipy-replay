"""Open and read seeded mixtures, including an assembled CPU walk."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay.container import write_safetensors
from dmipy_replay.replay.remote import RemotePack
from dmipy_replay.replay.weights import basis as wb
from dmipy_replay.replay.weights.column import CodecRefusal
from dmipy_replay.spec.tissue import Tissue

from test_weights_prefix_read import D, KAPPA_TARGET, LONG, TENSORS, Z, plain_pack, seq, single_rung_pack, toy  # noqa: F401
from test_weights_replay import _serve, _spans

MASK = "wcol_design_a_mask"
MASK_SHA = "design_a_mask_sha256"
RECORD = "design_a_rederivation"
BETA_TABLE = "seeding_beta_table"
REAL_PACK = Path(__file__).parent / "data" / "seeded_reference" / "seeded_reference.rpk"
BETA = {"voxels": [{"v": 0, "ijk": [0, 0, 0], "beta_pin": 0.30},
                   {"v": 1, "ijk": [1, 0, 0], "beta_pin": 0.70}]}
COUNTS = [19, 45, 19, 45]
A_MASSES = [0.015625, 0.015625, 0.015625, 0.015625, 0.9375]
RUNG_MASSES = [0.125, 0.125, 0.25, 0.25, 0.25]
TAU = [1 << 50, 1 << 51, 1 << 52, 3 << 51]


def _digest(a):
    return hashlib.sha256(a).hexdigest()


def _density(tensors, h, shares):
    """Evaluate the mixture directly on the fixture's original trial modes."""
    rungs = tensors["wref_rungs_d0"]
    coef = wb.coefficients(rungs, h["u_max"], h["n_modes"])
    log_mass = np.log(RUNG_MASSES)
    rows = dict(zip(("w", "s", "o", "ng", "modes"),
                    (Z["row_walker"], Z["row_seg"], Z["row_obj"], Z["row_ng"], Z["row_S"])))
    with np.errstate(divide="ignore"):
        for seg in range(h["n_segments"]):
            same_node = np.zeros((h["n_walkers"], len(RUNG_MASSES)))
            by_object = np.zeros(h["n_walkers"])
            for o in range(h["n_objects"]):
                chosen = (rows["s"] <= seg) & (rows["o"] == o)
                w, ng, U = (rows[k][chosen] for k in ("w", "ng", "modes"))
                if not len(w):
                    continue
                q = ng[:, None] * np.log(rungs[:, o]) - U @ coef[:, o].T
                log_q = np.zeros_like(same_node)
                np.add.at(log_q, w, q)
                same_node += log_q
                by_object += np.logaddexp.reduce(log_q + log_mass, axis=1)
            a = np.logaddexp.reduce(same_node + np.log(A_MASSES), axis=1)
            tensors[f"wcol_log_reference_s{seg:03d}"] = np.logaddexp(np.log(shares) + a, np.log1p(-shares) + by_object)


@pytest.fixture
def seeded(tmp_path, toy, request):
    meta = copy.deepcopy(toy.meta)
    arrays = {**dict(toy.arrays), **TENSORS}
    h = meta["compression"]["channels"]["permeability_weights"]["header"]
    base = h["reference"]["designs"][0]
    counts = getattr(request, "param", COUNTS)
    designs, packed, shares = [], [], []
    for shard in range(2):
        mask = np.zeros(128, bool)
        blocks = []
        for i, n_a in enumerate(counts):
            # The last A walker of each block is in the second shard.
            start = 32 * i
            mask[start:start + n_a // 2 + shard * (n_a % 2)] = True
            threshold = {0: 0, 64: 2 ** 64}.get(n_a, 2 ** 63)
            blocks.append(dict(v=i % 2, pool=("extra" if i < 2 else "lumen"), n=32,
                               n_A=n_a, total=64, threshold=threshold))
            shares.extend([n_a / 64] * 32)
        packed.append(np.packbits(mask, bitorder="little"))
        for kind, selected in [("walker", mask), ("walker_object", ~mask)]:
            walkers = dict(domain="reference-design/1", span=[128 * shard, 128 * (shard + 1)],
                           seed=81 + shard, blocks=blocks, n=int(selected.sum()),
                           mask_sha256=_digest(np.packbits(selected, bitorder="little")),
                           design_a_mask_sha256=_digest(packed[-1]))
            d = dict(base, kind=kind, walkers=walkers, fractions=RUNG_MASSES)
            if kind == "walker":
                d["fractions"] = A_MASSES
            else:
                d["rule"] = dict(name="object_nodes/1", index_first=0, thresholds=TAU)
            designs.append(d)
    h["reference"]["designs"] = designs
    arrays[MASK] = np.concatenate(packed)
    beta = copy.deepcopy(BETA)
    for row, n_a in zip(beta["voxels"], counts[:2]):
        if n_a in (0, 64):
            row["beta_pin"] = n_a / 64
    arrays["seeding_beta_table"] = np.frombuffer(json.dumps(beta).encode(), np.uint8)
    digest = _digest(arrays["seeding_beta_table"])
    seeding = meta.setdefault("provenance", {}).setdefault("seeding", {})
    seeding["per_voxel"] = {"beta_sha256": digest}
    seeding[RECORD] = {"blocks_checked": 4, "mismatches": [], "beta_sha256": digest,
                       "scope": ("pack-checked: the A set and the share declared by the block counts; code-tested, "
                                 "not re-derived on the pack: that the stored log mixture used that share"),
                       "shard_design_a_mask_sha256": [_digest(bits) for bits in packed],
                       MASK_SHA: _digest(arrays[MASK])}
    _density(arrays, h, np.array(shares))
    path = tmp_path / "seeded.rpk"
    manifest = {"packs": [{"path": path.name, "beta_sha256": digest, MASK_SHA: _digest(arrays[MASK])}]}

    def open_pack():
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        write_safetensors(path, arrays, {"rpk": json.dumps(meta)})
        return dr.read_rpk(path, allow_uncertified=True)

    open_pack.path = path
    return open_pack, arrays, h, manifest, meta


def test_weighted_read_uses_the_stored_segment_denominators(seeded, monkeypatch):
    open_pack, arrays, _, _, _ = seeded
    pack = open_pack()
    col = pack.weights
    table = np.tile(col.to_column_units(KAPPA_TARGET, D), (col.n_bands, 1))
    out = pack.replay_weighted(seq(LONG), tissue=Tissue(kappa_target=KAPPA_TARGET),
                               v_budget=8.0, weights_tol=0.25)
    expected = []
    for s in range(col.encoded.header["n_segments"]):
        from dmipy_replay.replay.weights.column import decode_chunk
        log_numerator = []
        for c in range(2):
            rows = decode_chunk(col.encoded, "object", range(s + 1), c, 128)
            k = table[0, rows.obj]
            with np.errstate(divide="ignore", invalid="ignore"):
                value = np.where(rows.ng > 0, rows.ng * np.log(k), 0.0)
            value -= (wb.coefficients(k, rows.u_max, rows.U.shape[1]) * rows.U).sum(axis=1)
            log_numerator.extend(np.bincount(rows.walker, value, minlength=128))
        expected.append(np.array(log_numerator) - arrays[f"wcol_log_reference_s{s:03d}"])
    np.testing.assert_array_equal(out.weights.log_w, expected[-1])
    horizons = col.band_edges[1:] * col.step_s
    np.testing.assert_array_equal(col.read_horizons(table, horizons, chunk_walkers=37).log_w, expected)
    np.testing.assert_array_equal(pack.walkers(0, 111).weights.read_horizons(table, horizons).log_w,
                                  np.asarray(expected)[:, :111])
    monkeypatch.setenv("DMIPY_REPLAY_READ_WORKERS", "2")
    np.testing.assert_array_equal(col.read_horizons(table, horizons, chunk_walkers=37).log_w, expected)


def test_open_refuses_a_pin_used_in_place_of_the_realised_share(seeded):
    open_pack, arrays, h, _, _ = seeded
    pins = np.tile(np.repeat([row["beta_pin"] for row in BETA["voxels"]], 32), 4)
    _density(arrays, h, pins)
    with pytest.raises(CodecRefusal, match="^design_table_mismatch: .*segment"):
        open_pack()


def test_open_refuses_a_flipped_mask_bit(seeded):
    open_pack, arrays, _, _, _ = seeded
    arrays[MASK][0] ^= 1
    with pytest.raises(CodecRefusal, match="^design_mask_mismatch: .*SHA-256"):
        open_pack()


def test_open_checks_aggregate_block_counts_even_when_digests_match(seeded):
    open_pack, _, h, _, _ = seeded
    for d in h["reference"]["designs"]:
        d["walkers"]["blocks"][0]["n_A"] += 1
    with pytest.raises(CodecRefusal, match="^design_mask_mismatch: .*block"):
        open_pack()


@pytest.mark.parametrize("where", ["tensor", "manifest"])
def test_open_refuses_a_beta_table_digest_mismatch(seeded, where):
    open_pack, arrays, _, manifest, _ = seeded
    if where == "tensor":
        arrays["seeding_beta_table"] = arrays["seeding_beta_table"].copy()
        arrays["seeding_beta_table"][0] ^= 1
    else:
        manifest["packs"][0]["beta_sha256"] = "0" * 64
    with pytest.raises(CodecRefusal, match="^design_table_mismatch: .*SHA-256"):
        open_pack()


def test_range_open_uses_the_same_stored_weights(seeded):
    open_pack, _, _, _, _ = seeded
    local = open_pack()
    options = dict(tissue=Tissue(kappa_target=KAPPA_TARGET), v_budget=8.0, weights_tol=0.25)
    with _serve(open_pack.path.read_bytes()) as (url, _):
        remote = RemotePack("hf://example/fixture/seeded.rpk", url=url, revision="fixture", allow_uncertified=True)
        got = remote.replay_weighted(seq(LONG), **options)
    expected = local.replay_weighted(seq(LONG), **options)
    np.testing.assert_array_equal(got.weights.log_w, expected.weights.log_w)
    np.testing.assert_array_equal(got.signal, expected.signal)


@pytest.mark.parametrize("seeded", [[0, 64, 0, 64]], indirect=True)
def test_pure_a_and_b_blocks_have_finite_weights_and_moments(seeded):
    open_pack, _, _, _, _ = seeded
    col = open_pack().weights
    table = np.tile(col.to_column_units(KAPPA_TARGET, D), (col.n_bands, 1))
    result = col.read_horizons(table, col.band_edges[1:] * col.step_s, walker_moments=True)
    assert np.all(np.isfinite(result.log_w))
    assert np.all(np.isfinite(result.v_walkers))


def _real_read(pack):
    col = pack.weights
    kappa = np.full(col.n_objects, 1e-5)
    kappa[col.encoded.header["sealed_objects"]] = 0.0
    waveform = dr.pgse([[1, 0, 0], [0, 0, 1]], 1e-5, 1e-4, gradient_strengths=0.001, slew_rate=200.0)
    return pack.replay_weighted(waveform, tissue=Tissue(kappa_target=kappa), v_budget=8.0, weights_tol=0.25)


def test_assembled_pack_opens_and_reads_weights_over_http():
    data = REAL_PACK.read_bytes()
    checksums = dict(line.split()[::-1] for line in REAL_PACK.with_name("SHA256SUMS").read_text().splitlines())
    for name, digest in checksums.items():
        assert _digest(REAL_PACK.with_name(name).read_bytes()) == digest
    local = dr.read_rpk(REAL_PACK)
    assert local.n_walkers == 17
    expected = _real_read(local)
    assert expected.weights.needs.segments == (0, 1)
    assert np.all(np.isfinite(expected.signal))
    assert np.all(np.isfinite(expected.weights.log_w))
    assert np.any(expected.weights.log_w != 0.0)

    with _serve(data) as (url, asked):
        remote = RemotePack("hf://example/fixture/seeded_reference.rpk", url=url, revision="fixture")
        got = _real_read(remote)
    spans = _spans(data)
    for name in (MASK, BETA_TABLE, "wcol_log_reference_s000", "wcol_log_reference_s001"):
        assert spans[name] in asked
    np.testing.assert_array_equal(got.weights.log_w, expected.weights.log_w)
    np.testing.assert_array_equal(got.signal, expected.signal)


def _change_real_tensor(name, offset, bit):
    data = bytearray(REAL_PACK.read_bytes())
    first, last = _spans(data)[name]
    assert 0 <= offset <= last - first
    data[first + offset] ^= bit
    return data


def _change_real_record(data, change):
    size = int.from_bytes(data[:8], "little")
    header = json.loads(data[8:8 + size])
    meta = json.loads(header["__metadata__"]["rpk"])
    change(meta["provenance"]["seeding"][RECORD])
    header["__metadata__"]["rpk"] = json.dumps(meta)
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    return len(raw).to_bytes(8, "little") + raw + data[8 + size:]


def _refuse_real_copy(tmp_path, data, match):
    path = tmp_path / REAL_PACK.name
    path.write_bytes(data)
    with pytest.raises(CodecRefusal, match=match):
        dr.read_rpk(path)


def test_assembled_pack_refuses_a_flipped_mask_bit(tmp_path):
    _refuse_real_copy(tmp_path, _change_real_tensor(MASK, 0, 1), "^design_mask_mismatch: .*SHA-256")


def test_assembled_pack_refuses_a_changed_beta_table_byte(tmp_path):
    _refuse_real_copy(tmp_path, _change_real_tensor(BETA_TABLE, 0, 1), "^design_table_mismatch: .*SHA-256")


def test_assembled_pack_refuses_padding_even_with_matching_digest(tmp_path):
    data = _change_real_tensor(MASK, 2, 0x80)
    first, last = _spans(data)[MASK]
    digest = _digest(data[first:last + 1])
    data = _change_real_record(data, lambda record: record.update({MASK_SHA: digest}))
    _refuse_real_copy(tmp_path, data, "^design_mask_mismatch: .*padding")


def test_assembled_pack_refuses_nonempty_rederivation_mismatches(tmp_path):
    data = _change_real_record(REAL_PACK.read_bytes(), lambda record: record.update(mismatches=["changed"]))
    _refuse_real_copy(tmp_path, data, "^design_mask_mismatch: .*empty mismatches")


@pytest.mark.parametrize("field,value,code", [
    ("mismatches", 0, "design_mask_mismatch"),
    ("blocks_checked", 3, "design_mask_mismatch"),
    ("scope", "different scope", "design_mask_mismatch"),
    ("shard_design_a_mask_sha256", ["0" * 64] * 2, "design_mask_mismatch"),
    (MASK_SHA, "0" * 64, "design_mask_mismatch"),
    ("beta_sha256", "0" * 64, "design_table_mismatch"),
])
def test_assembled_pack_refuses_an_invalid_rederivation_field(tmp_path, field, value, code):
    data = _change_real_record(REAL_PACK.read_bytes(), lambda record: record.update({field: value}))
    _refuse_real_copy(tmp_path, data, f"^{code}: ")
