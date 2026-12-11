"""Strict admission and playback of a positions-only CLASS pack."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay import host_dither as hd
from dmipy_replay.replay.compression import bridge_at, bridge_basis, read_position_coeffs
from dmipy_replay.replay.container import read_safetensors, write_safetensors

DATA = Path(__file__).with_name("data")
CLASS_PACK = DATA / "class_positions" / "positions.rpk"
CLASS_FLOAT = CLASS_PACK.with_name("positions_float.npz")
FIELD_PACK = DATA / "g_read" / "g_read.rpk"
CLASS_SHA256 = CLASS_PACK.with_suffix(".rpk.sha256").read_text().split()[0]
FIELD_SHA256 = "eab570b50cf1eb16a5e5ca2c500cd9e0f2f24e6c83405c7284ca788cbfe7b14c"


def checked(path, digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    return path


def test_positions_only_class_pack_opens_strictly_and_replays():
    pack = dr.read_rpk(checked(CLASS_PACK, CLASS_SHA256))
    assert pack.has_field is False
    assert pack.has_surface is False
    assert pack.boundary_local_time is None
    assert pack.contact() is None
    assert pack.susceptibility_field == "absent"

    # Endpoints plus bands, as decoded independently by the writer's certificate verifier.
    coefficients = read_position_coeffs(pack.arrays).astype("<f8")
    assert hashlib.sha256(coefficients.tobytes()).hexdigest() == (
        "4f392893502b040daaa2b8a6b093afc5a27fc27ae74318299c7f4219b6535030")

    inside = dr.pgse([[1, 0, 0]], 1e-3, 2e-3, gradient_strengths=[1e-4], slew_rate=5)
    signal = pack.replay(inside)
    assert signal.shape == (1,)
    assert 0 < signal[0] < 1
    assert signal.plan.modes_stored == 0
    assert pack.plan(inside, tol=None).bytes_stored > 0
    with pytest.raises(ValueError, match="declares its susceptibility field absent"):
        pack.replay(inside, scanner=3.0, tissue=dr.Tissue(chi_iso=1e-7))
    with pytest.raises(ValueError, match="this pack carries no C2 channel"):
        pack.replay(inside, tissue=dr.Tissue(rho2=1e-5))

    # Point P from the writer's CLASS smoke test, with its virtual scanner slew cap.
    point_p = dr.pgse([[1, 0, 0]], 1e-3, 2e-3, bvalues=[1e6], slew_rate=229)
    with pytest.raises(ValueError, match=r"G2 slew: .*replay_envelope\.class\.slew_max\[0\] = 5 T/m/s"):
        pack.replay(point_p)


def test_one_step_position_bands_decode_to_the_writers_float_positions():
    path = checked(CLASS_PACK, CLASS_SHA256)
    stored, _ = read_safetensors(path)
    # The pack declares one shared step for its three axis-specific range lists.
    step = np.asarray(stored["pos_step"]).item()
    pack = dr.read_rpk(path)
    container = pack.meta["compression"]["container"]
    assert container["kind"] == "one_step"
    assert container["rounding"] == "nearest"
    digest = CLASS_FLOAT.with_suffix(".npz.sha256").read_text().split()[0]
    with np.load(checked(CLASS_FLOAT, digest), allow_pickle=False) as reference:
        raw = reference["positions"]
        coefficients = reference["coefficients"]

    decoded = read_position_coeffs(pack.arrays)
    assert decoded.shape == coefficients.shape
    assert decoded.dtype == coefficients.dtype == raw.dtype == np.float64
    np.testing.assert_array_equal(decoded[:, :2], coefficients[:, :2])
    bands = decoded[:, 2:]
    float_bands = coefficients[:, 2:]
    error = np.abs(bands - float_bands)
    eps = np.finfo(np.float64).eps
    # Four epsilons at coefficient scale cover float64 dequantisation and subtraction.
    rounding = 4 * eps * np.maximum(np.abs(bands), np.abs(float_bands))
    assert np.all(error <= step / 2 + rounding), (
        f"max absolute band error by axis (x, y, z): {error.max(axis=(0, 1))}, pos_step / 2: {step / 2:.17g}"
    )
    assert error.max() > 0, f"max absolute band error is {error.max():.17g}, expected quantisation"

    # At raw sample times, include the unquantised bridge's projection error and
    # propagate each band's half-step through the absolute sine basis weights.
    window = pack.T_window
    times = np.arange(pack.n_t) * pack.dt
    replayed = pack.positions()
    assert replayed.shape == raw.shape
    projected = bridge_at(coefficients, times, window)
    basis, _ = bridge_basis(times, bands.shape[1], window)
    quantisation = np.einsum("wka,kt->wta", step / 2 + rounding, np.abs(basis))
    scale = np.abs(coefficients[:, :2]).sum(axis=1)[:, None] + np.einsum(
        "wka,kt->wta", np.abs(float_bands), np.abs(basis)
    )
    trajectory_error = np.abs(replayed - raw)
    bound = np.abs(projected - raw) + quantisation + 16 * eps * (scale + np.abs(raw))
    assert np.all(trajectory_error <= bound), (
        f"max absolute trajectory error: {trajectory_error.max():.17g} m, "
        f"max excess over bound: {(trajectory_error - bound).max():.17g} m"
    )


def edited_pack(source, digest, out, edit):
    arrays, header = read_safetensors(checked(source, digest))
    meta = json.loads(header["rpk"])
    edit(meta)
    write_safetensors(out, {key: np.asarray(value) for key, value in arrays.items()},
                      {"rpk": json.dumps(meta)})
    return out


def test_class_can_omit_field_playback_for_magnetic_substrate(tmp_path):
    _, header = read_safetensors(checked(FIELD_PACK, FIELD_SHA256))
    substrate = json.loads(header["rpk"])["substrate"]
    assert "field" in substrate["validity"]["tiers"]
    path = edited_pack(CLASS_PACK, CLASS_SHA256, tmp_path / "magnetic-substrate.rpk",
                       lambda meta: meta.update(substrate=substrate))
    pack = dr.read_rpk(path)
    assert pack.susceptibility_field == "absent"
    assert pack.has_field is False


@pytest.mark.parametrize("feature", ["host_dither/1", "linked_channels/1"])
def test_host_coding_requires_a_field(tmp_path, feature):
    path = edited_pack(CLASS_PACK, CLASS_SHA256, tmp_path / "host-coding-without-field.rpk",
                       lambda meta: meta.update(requires=[feature]))
    with pytest.raises(hd.HostCodingRefusal, match=r"susc_field_basis is declared absent") as exc:
        dr.read_rpk(path)
    assert exc.value.name == "host_coding_field_absent"
    assert feature in str(exc.value)


def test_declared_absent_field_has_no_host_coding(tmp_path):
    def add_unused_records(meta):
        field = meta["compression"]["channels"]["susc_field_basis"]
        field.update(dither={"kind": "unused"}, linked=[{"channel": "unused"}])

    path = edited_pack(CLASS_PACK, CLASS_SHA256, tmp_path / "absent-field-records.rpk", add_unused_records)
    pack = dr.read_rpk(path)
    assert not hd.is_host_coded(pack.meta)
    assert hd.records(pack.meta) == (None, None)
    with pytest.raises(ValueError, match=r"no field channel \(susc_field_basis\)"):
        hd.decode_field(pack)


def test_stored_field_requires_field_increments(tmp_path):
    path = edited_pack(FIELD_PACK, FIELD_SHA256, tmp_path / "no-qv.rpk",
                       lambda meta: meta["walk_params"]["qv"].pop("field_increments"))
    with pytest.raises(ValueError, match=r"no walk_params\.qv\.field_increments"):
        dr.read_rpk(path)


@pytest.mark.parametrize("source,digest,flag", [(CLASS_PACK, CLASS_SHA256, True),
                                              (FIELD_PACK, FIELD_SHA256, False)],
                         ids=["absent-with-true", "stored-with-false"])
def test_field_declaration_and_envelope_must_agree(tmp_path, source, digest, flag):
    path = edited_pack(source, digest, tmp_path / "field-mismatch.rpk",
                       lambda meta: meta["replay_envelope"].update(field=flag))
    with pytest.raises(ValueError, match=r"field_flag_mismatch: .*replay_envelope\.field"):
        dr.read_rpk(path)


@pytest.mark.parametrize("channel,tensor", [("susc_field_basis", "susc_path_"),
                                           ("boundary_local_time", "blt_")])
def test_declared_absent_channel_cannot_have_stored_tensors(tmp_path, channel, tensor):
    def declare_absent(meta):
        meta["compression"]["channels"][channel] = {"declared": "absent"}
        envelope = meta["replay_envelope"]
        if channel == "susc_field_basis":
            envelope["field"] = False
        else:
            envelope["surface_relaxivity"] = False
            envelope["tissue"]["rho2_over_D_max"] = 0.0

    path = edited_pack(FIELD_PACK, FIELD_SHA256, tmp_path / "absent-with-data.rpk", declare_absent)
    with pytest.raises(ValueError, match=rf"channel_storage_mismatch: .*{channel}.*{tensor}"):
        dr.read_rpk(path)
