"""Exercise C5 refusal names and precedence with malformed records."""

import copy
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from dmipy_replay.replay.columnar import ColumnFileMissing, ColumnSource, open_columnar
from dmipy_replay.replay.weights import column as wc, columnar as wcol, pack as wpack, reader
from dmipy_replay.replay.weights.read import target_table
from test_weights_prefix_read import META, TENSORS


LAYOUT = Path(__file__).parent / "data/weights_columnar/layout"
BLOCK = META["compression"]["channels"][wpack.CHANNEL]


def test_variance_predictor_refuses_a_zero_reference():
    with pytest.raises(reader.WeightsRefusal, match="^weights_reference_zero_for_ratio:"):
        reader.predicted_second_moment_cells([0], 1, [[0.25]], 0.1, 0.0, 1.0)


def test_all_zero_weights_refused_within_variance_budget():
    plan = reader.read_plan(
        "signal", "weighted", np.ones(12), np.full(12, -np.inf), np.zeros(12),
        v_raw=1, v_budget=8, tol=1, n_modes=1, quant_exponent=None,
    )
    assert plan.statistical.refused == "weights_all_weights_zero"


@pytest.mark.parametrize(("fault", "flag"), [
    ("mean", "weights_mean_inconsistent"),
    ("truncation", "weights_truncation_exceeds_limit"),
    ("rounding", "weights_quantisation_exceeds_limit"),
])
def test_served_weights_flag_each_excess(fault, flag):
    n = 20
    weights = np.full(n, np.log(1.25) if fault == "mean" else 0.0)
    bound = np.full(n, 0.1 if fault == "truncation" else 0.0)
    exponent = np.full(n, 0.1 if fault == "rounding" else 0.0)
    plan = reader.read_plan(
        "signal", "weighted", np.arange(n) % 2, weights, bound,
        v_raw=1, v_budget=8, tol=0.1, n_modes=1, quant_exponent=exponent,
    )
    assert plan.statistical.refused is None
    assert flag in plan.flags


@pytest.mark.parametrize(("path", "value", "name"), [
    (("levels",), {"object": {"steps": [1], "rho": []}}, "weights_header_field_missing"),
    (("levels", "walker", "steps"), None, "weights_header_field_missing"),
    (("levels", "walker", "rho"), ["0"] * 3, "weights_header_field_invalid"),
    (("levels", "walker", "steps"), ["1"] * 4, "weights_header_field_invalid"),
    (("levels", "walker"), [], "weights_header_field_invalid"),
    (("band_edges",), [0, 40.5, 90], "weights_header_field_invalid"),
    (("band_edges",), [-1, 40, 90], "weights_header_field_invalid"),
    (("reference",), [], "weights_header_field_invalid"),
    (("reference", "designs", 0, "walkers"), [0, 128, 256], "weights_header_field_invalid"),
    (("reference", "designs", 0, "fractions"), ["0.1"] * 5, "weights_header_field_invalid"),
    (("reference", "designs", 0, "kind"), "epoch", "weights_epoch_design_not_read"),
    (("reference", "designs", 0), {"epoch_schedule": []}, "weights_epoch_design_not_read"),
])
def test_stored_header_refuses_the_named_defect(path, value, name):
    header = copy.deepcopy(BLOCK["header"])
    parent = header
    for key in path[:-1]:
        parent = parent[key]
    if value is None:
        del parent[path[-1]]
    else:
        parent[path[-1]] = value
    with pytest.raises(wc.CodecRefusal) as exc:
        wpack.resolve_header(header, wpack.ArraySource(TENSORS))
    assert exc.value.name == name
    detail = "designs[0]" if name == "weights_epoch_design_not_read" else path[-1]
    assert detail in str(exc.value)


def test_stored_one_rung_design_refuses_a_seed():
    header = copy.deepcopy(BLOCK["header"])
    design = header["reference"]["designs"][0]
    table = np.zeros((1, header["n_objects"]), dtype="<f8")
    design.update(walkers=[0, header["n_walkers"]], rungs_shape=list(table.shape), fractions=[1.0],
                  rungs_sha256=wpack.rungs_sha256(table))
    header["reference"]["designs"] = [design]
    with pytest.raises(wc.CodecRefusal, match=r"^weights_header_field_invalid: .*designs\[0\]\.seed"):
        wpack.resolve_header(header, wpack.ArraySource({wpack.rungs_name(0): table}))


@pytest.mark.parametrize("lane", [8.0, "8", True, 24])
def test_empty_piece_refuses_invalid_lane(lane):
    with pytest.raises(wc.CodecRefusal, match="^weights_codec_stream_mismatch:"):
        wc.unpack_chunk((lane, b"", [0, 0]), 0, 0)


def test_unselected_segment_has_its_lanes_checked_at_admission():
    meta = copy.deepcopy(META)
    meta["compression"]["channels"][wpack.CHANNEL]["bits"]["walker"][1][0] = 8.0
    with pytest.raises(wc.CodecRefusal, match="^weights_codec_stream_mismatch:"):
        wpack.column_block(meta, TENSORS)


@pytest.mark.parametrize(("field", "value"), [("fields", []), ("bits", {"walker": None}), ("bytes", "none")])
def test_trial_block_refuses_wrong_descriptor_shapes(field, value):
    meta = copy.deepcopy(META)
    meta["compression"]["channels"][wpack.CHANNEL][field] = value
    with pytest.raises(wc.CodecRefusal, match="^weights_column_inconsistent:"):
        wpack.column_block(meta, TENSORS)


@pytest.mark.parametrize("fault", ["table_dtype", "table_decreases", "stream_trailer"])
def test_chunk_table_is_checked_even_when_planning_a_prefix(fault):
    header = BLOCK["header"]
    tensors = TENSORS.copy()
    table = wpack.table_name("walker", 0)
    stream = wpack.stream_name("walker", 0)
    if fault == "table_dtype":
        tensors[table] = tensors[table].astype("<f8")
    elif fault == "table_decreases":
        tensors[table] = tensors[table].copy()
        tensors[table][-2] = -1
    else:
        tensors[stream] = np.append(tensors[stream], np.uint8(0))
    meta = copy.deepcopy(META)
    meta["compression"].setdefault("precision_tiers", {})["walkers_shuffled"] = True
    column = wpack.pack_column(meta, wpack.ArraySource(tensors), n_walkers=header["chunk_walkers"])
    with pytest.raises(wc.CodecRefusal, match="^weights_column_inconsistent:"):
        column.encoded.streams.nbytes("walker", [0])


def test_trial_counts_refuse_same_shape_wrong_dtype():
    h = BLOCK["header"]
    tensors = TENSORS.copy()
    name = wpack.trials_name(0)
    tensors[name] = tensors[name].astype("<i4")
    with pytest.raises(ValueError, match=f"^weights_trials_shape: {name}:"):
        wpack.trial_counts(tensors, h["band_edges"], h["bands_per_segment"], [h["band_edges"][1]], h["n_walkers"])


@pytest.fixture
def layout(tmp_path):
    return shutil.copytree(LAYOUT, tmp_path / "layout")


def edit_json(root, filename, mutate):
    path = root / filename
    data = json.loads(path.read_bytes())
    mutate(data)
    path.write_text(json.dumps(data))


def test_declared_weights_file_missing(layout):
    edit_json(layout, "manifest.json", lambda doc: doc["meta"]["replay_envelope"].update(permeability_weights=True))
    (layout / "weights.json").unlink()
    with pytest.raises(wcol.ColumnarWeightsRefusal, match="^weights_column_inconsistent:"):
        wcol.open_weights(layout)


def test_weights_horizon_requires_columnar_fidelity(layout):
    edit_json(layout, "manifest.json", lambda doc: doc["meta"].update(fidelity=None))
    with pytest.raises(ValueError, match="^columnar_fidelity_absent:"):
        wcol.open_weights(layout)


@pytest.mark.parametrize("mutate", [
    lambda doc: doc.pop("blocks"),
    lambda doc: doc["blocks"]["walker"][0].pop("bytes"),
    lambda doc: doc["blocks"]["walker"][0]["bits"][0].pop(),
    lambda doc: doc["files"]["wcol_walker_s000"].pop("nbytes"),
    lambda doc: doc["shards"].reverse(),
])
def test_bad_weight_layout_is_named_at_open(layout, mutate):
    edit_json(layout, "weights.json", mutate)
    with pytest.raises(wcol.ColumnarWeightsRefusal, match="^columnar_weights_not_this_layout:"):
        wcol.open_weights(layout)


def test_explicit_empty_voxel_is_refused_by_name(layout):
    def append_voxel(doc):
        doc["rows"].append({"ijk": [3, 0, 0], "start": doc["n_rows"], "end": doc["n_rows"]})

    def append_block(doc):
        doc["voxel_start"].append(doc["n_rows"])
        for segments in doc["blocks"].values():
            for block in segments:
                for key in ("bytes", "chunks"):
                    block[key].append(block[key][-1])
                block["bits"].append(block["bits"][-1])

    edit_json(layout, "index.json", append_voxel)
    edit_json(layout, "weights.json", append_block)
    with pytest.raises(wcol.ColumnarWeightsRefusal, match="^columnar_weights_voxel_without_walkers:"):
        wcol.open_weights(layout).weights_block((3, 0, 0))


def test_direct_selection_refuses_repeated_voxel(layout):
    with pytest.raises(wcol.ColumnarWeightsRefusal, match="^columnar_weights_voxel_repeated:"):
        wcol.open_weights(layout).weights_block([(0, 0, 0), (0, 0, 0)])


@pytest.mark.parametrize("both", [False, True])
def test_source_order_reconciles_shard_counts(layout, both):
    def add_unrepresented_walker(doc):
        doc["shards"][-1]["n_walkers"] += 1

    edit_json(layout, "weights.json", add_unrepresented_walker)
    if both:
        edit_json(layout, "manifest.json", add_unrepresented_walker)
    with pytest.raises(wcol.ColumnarWeightsRefusal, match="^columnar_row_source_not_a_permutation:"):
        wcol.open_weights(layout).finish_source_order([], [0.001])


def test_weighted_replay_without_diffusivity_refuses_before_unit_conversion():
    import dmipy_replay as dr
    from test_weights_replay import KAPPA_REF, fresh, read

    pack = fresh()
    pack.meta["walk_params"].pop("diffusivity")
    pack.meta["replay_envelope"].get("tissue", {}).pop("rho2_over_D_max", None)
    waveform = dr.pgse([[1, 0, 0]], 0.006, 0.02, bvalues=1e9)
    with pytest.raises(ValueError, match="the pack records no diffusivity"):
        read(pack, waveform, KAPPA_REF, K=pack.meta["compression"]["K"])


def test_weighted_replay_rejects_mismatched_path_and_trial_counts():
    import dmipy_replay as dr
    from test_weights_replay import KAPPA_REF, fresh, read

    pack = fresh()
    # Keep the record whole while selecting a shorter set of paths.
    shortened = pack.walkers(0, pack.n_walkers - 1)
    shortened._column_prefix = None
    waveform = dr.pgse([[1, 0, 0]], 0.006, 0.02, bvalues=1e9)
    with pytest.raises(wc.CodecRefusal, match="^weights_column_inconsistent:"):
        read(shortened, waveform, KAPPA_REF)


def test_step_schedule_refuses_change_inside_band():
    with pytest.raises(reader.WeightsRefusal, match="^weights_band_straddled:.*band 0"):
        reader.target_per_cell([[0.01], [0.02], [0.02]], [0, 2, 3], 0, 2)


def test_weight_file_length_must_match_last_block_edge(layout):
    edit_json(layout, "weights.json", lambda doc: doc["blocks"]["walker"][0]["bytes"].__setitem__(-1, 2000))
    with pytest.raises(wcol.ColumnarWeightsRefusal, match="^columnar_weights_not_this_layout: .*wcol_walker_s000"):
        wcol.open_weights(layout)


def test_weight_file_descriptor_refuses_wrong_trial_dtype(layout):
    edit_json(layout, "weights.json", lambda doc: doc["files"]["wcol_walker_s000_trials"].update(dtype="<i4"))
    with pytest.raises(ValueError, match="^weights_trials_shape: wcol_walker_s000_trials:"):
        wcol.open_weights(layout)


@pytest.mark.parametrize("per_voxel", [False, True])
@pytest.mark.parametrize("columnar", [False, True])
def test_weighted_replay_outside_declared_range_requires_opt_in(per_voxel, columnar):
    import dmipy_replay as dr
    from dmipy_replay.spec.tissue import Tissue
    from test_weights_replay import KAPPA_REF, certified, certified_rpk

    pack = certified(1.0) if columnar else certified_rpk()
    waveform = dr.pgse([[1, 0, 0]], 0.006, 0.02, bvalues=1e9)

    def plans(target, **kwargs):
        opts = dict(tissue=Tissue(kappa_target=target), v_budget=8.0, weights_tol=0.25, **kwargs)
        if per_voxel:
            voxel = np.zeros(pack.n_walkers, dtype=int)
            return pack.replay_weighted_voxels(waveform, voxel, n_voxels=1, **opts).plans[0][0]
        return pack.replay_weighted(waveform, **opts).plans[0]

    name = "weights_target_outside_declared_range"
    # One rung makes the reference permeability both endpoints of the declared range.
    for plan in plans(KAPPA_REF, allow_uncertified=True):
        assert plan.certified and plan.as_dict()["certified"] is True
        assert name not in plan.flags
    extension = 0.99 * KAPPA_REF
    with pytest.raises(reader.WeightsRefusal, match=rf"^{name}: .*allow_uncertified=True"):
        plans(extension)
    for plan in plans(extension, allow_uncertified=True):
        assert plan.uncertified == "outside declared permeability range"
        assert plan.served and plan.as_dict()["certified"] is False
        assert name in plan.flags
        assert plan.v_line is None and plan.floor_max is None
    assert all(plan.certified for plan in plans(KAPPA_REF))


@pytest.mark.parametrize(("field", "value"), [
    ("err_max", None), ("floor_max", "0.02"), ("per_voxel.floor_median", -0.02), ("per_voxel.grid", []),
])
def test_published_object_refuses_an_invalid_required_fidelity_field(layout, field, value):
    from dmipy_replay.replay.columnar import open_columnar

    def change(doc):
        node = doc["meta"]["fidelity"]
        key = field
        if "." in field:
            parent, key = field.split(".")
            node = node[parent]
        node[key] = value

    edit_json(layout, "manifest.json", change)
    with pytest.raises(ValueError, match=r"^columnar_fidelity_absent:.*" + field.replace(".", r"\.")):
        open_columnar(layout)


def test_range_route_refuses_trial_count_disagreement_before_fetching_payloads():
    from safetensors.numpy import save
    from dmipy_replay.replay.container import read_safetensors
    from dmipy_replay.replay.remote import RemotePack
    from test_weights_replay import PACK, _serve

    tensors, metadata = read_safetensors(PACK)
    meta = json.loads(metadata["rpk"])
    header = meta["compression"]["channels"][wpack.CHANNEL]["header"]
    header["n_walkers"] += 1
    header["reference"]["designs"][-1]["walkers"][1] += 1
    raw = save(dict(tensors), metadata={"rpk": json.dumps(meta)})
    with _serve(raw) as (url, requested):
        pack = RemotePack("hf://fixture/local/example.rpk", url=url, revision="fixture", allow_uncertified=True)
        before = len(requested)
        with pytest.raises(wc.CodecRefusal, match="^weights_column_inconsistent:"):
            _ = pack.weights
        assert len(requested) == before


def test_capped_object_uses_certificate_truncation(layout):
    def edit_manifest(doc):
        doc["meta"]["fidelity"].update(target_floor=0.02, err_truncation=0.009)

    edit_json(layout, "manifest.json", edit_manifest)
    manifest_hash = hashlib.sha256((layout / "manifest.json").read_bytes()).hexdigest()
    edit_json(layout, "certificate.json", lambda doc: doc.update(
        object_manifest_sha256=manifest_hash, figures={"err_truncation": 0.002}))
    pack = open_columnar(layout)
    budget = pack.truncation_budget
    assert budget["other_terms"] == 0.01 - 0.002
    assert budget["budget"] == 0.02 - (0.01 - 0.002)
    edit_json(layout, "certificate.json", lambda doc: doc.update(object_manifest_sha256="0" * 64))
    with pytest.raises(ValueError, match="^columnar_certificate_invalid: .*object_manifest_sha256"):
        _ = pack.truncation_budget


@pytest.mark.parametrize(("fault", "second_fault", "expected"), [
    ("fidelity", "flag", "columnar_fidelity_absent"),
    ("flag", "certificate", "weights_column_inconsistent"),
    ("shape", "digest", "weights_trials_shape"),
    ("epoch", "certificate", "weights_epoch_design_not_read"),
    ("epoch", "header", "weights_epoch_design_not_read"),
    ("header", "certificate", "weights_header_field_missing"),
    ("certificate", None, "columnar_file_missing"),
    ("flag", None, "weights_column_inconsistent"),
])
def test_preflight_refuses_before_reading_any_payload(layout, monkeypatch, fault, second_fault, expected):
    for defect in (fault, second_fault):
        if defect == "fidelity":
            edit_json(layout, "manifest.json", lambda doc: doc["meta"].pop("fidelity"))
        elif defect == "flag":
            edit_json(layout, "manifest.json", lambda doc: doc["meta"]["replay_envelope"].update(permeability_weights=False))
        elif defect == "certificate":
            (layout / "certificate.json").unlink()
        elif defect == "shape":
            edit_json(layout, "weights.json", lambda doc: doc["files"]["wcol_walker_s000_trials"].update(shape=[1]))
        elif defect == "epoch":
            edit_json(layout, "weights.json", lambda doc: doc["header"]["reference"]["designs"][0].update(kind="epoch"))
        elif defect == "header":
            edit_json(layout, "weights.json", lambda doc: doc["header"].pop("coin_bits"))
        elif defect == "digest":
            edit_json(layout, "weights.json", lambda doc: doc["files"][wpack.rungs_name(0)].update(sha256="0" * 64))

    def fail_read(*args):
        pytest.fail(f"preflight touched a payload: {args[1:]}")

    monkeypatch.setattr(ColumnSource, "read", fail_read)
    with pytest.raises((ValueError, ColumnFileMissing), match=f"^{expected}:"):
        wcol.open_weights(layout)


def test_declared_duration_precedes_chunk_limit():
    from test_weights_parallel_read import _walker_column

    column = _walker_column([[1, 2]])
    table = target_table(0.25, column.n_bands, column.n_objects)
    outside = (column.band_edges[-1] + 1) * column.step_s
    with pytest.raises(wc.CodecRefusal, match="^weights_horizon_beyond_column:"):
        column.read_horizons(table, [outside], chunk_walkers=0)


def test_empty_walker_levels_is_missing():
    header = copy.deepcopy(BLOCK["header"])
    header["levels"] = {}
    with pytest.raises(wc.CodecRefusal, match=r"^weights_header_field_missing: .*levels\.walker"):
        wpack.resolve_header(header, wpack.ArraySource(TENSORS))


@pytest.mark.parametrize(("crossings", "name"), [
    ([0, 0], "weights_reference_impermeable"),
    ([0, 1], "weights_reference_path_impossible"),
])
def test_zero_reference_refusal_uses_recorded_crossings(monkeypatch, crossings, name):
    from test_weights_parallel_read import WORKERS, _read, _walker_column

    monkeypatch.setenv(WORKERS, "2")
    column = _walker_column([[1, 2]], ng=crossings, rung=0)
    with pytest.raises(reader.WeightsRefusal, match=f"^{name}:"):
        _read(column, 1)


def test_missing_c5_precedes_gradient_range():
    import dmipy_replay as dr
    from test_weights_replay import KAPPA_REF, fresh, read

    pack = fresh()
    pack.meta["replay_envelope"].update(permeability_weights=False)
    pack.meta["compression"]["channels"].pop(wpack.CHANNEL)
    pack.meta["replay_envelope"]["acquisition"]["G_max"] = 0.00001
    waveform = dr.pgse([[1, 0, 0]], 0.006, 0.02, bvalues=1e9)
    with pytest.raises(wc.CodecRefusal, match="^weights_column_absent:"):
        read(pack, waveform, KAPPA_REF)


def test_time_varying_weighted_mt_is_refused_as_a_tier():
    import dmipy_replay as dr
    from test_weights_replay import KAPPA_REF, fresh, read

    pack = fresh()
    pack.meta["replay_envelope"]["magnetization_transfer"] = True
    waveform = dr.pgse([[1, 0, 0]], 0.006, 0.02, bvalues=1e9)
    target = np.array([[KAPPA_REF], [2 * KAPPA_REF]])
    with pytest.raises(reader.WeightsRefusal, match="^weights_mt_time_varying_not_read:"):
        read(pack, waveform, target)


def test_weighted_read_itself_retains_the_uncertified_advisory():
    import dmipy_replay as dr
    from test_weights_replay import KAPPA_REF, fresh, read

    pack = fresh()
    waveform = dr.pgse([[1, 0, 0]], 0.006, 0.02, bvalues=1e9)
    result = read(pack, waveform, KAPPA_REF)
    assert result.uncertified == "uncertified pack"
    assert result.read_plan.uncertified == result.uncertified


def test_columnar_preflight_names_a_missing_trial_descriptor(layout):
    name = wpack.trials_name(0)
    edit_json(layout, "weights.json", lambda doc: doc["files"].pop(name))
    with pytest.raises(ValueError, match=f"^weights_trials_absent: {name}$"):
        wcol.open_weights(layout)


def test_columnar_preflight_names_a_malformed_weight_document(layout):
    (layout / "weights.json").write_text("{")
    with pytest.raises(wcol.ColumnarWeightsRefusal, match="^columnar_weights_not_this_layout: .*weights.json"):
        wcol.open_weights(layout)


def test_file_fidelity_precedes_tensor_descriptor_shape(tmp_path):
    from dmipy_replay.replay.replay import read_rpk

    header = json.dumps({
        "__metadata__": {"rpk": json.dumps({"walk_params": {"block": 1}})},
        "pos_x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 0]},
    }).encode()
    path = tmp_path / "double-fault.rpk"
    path.write_bytes(len(header).to_bytes(8, "little") + header)
    with pytest.raises(ValueError, match="^columnar_fidelity_absent:"):
        read_rpk(path)


@pytest.mark.parametrize("route", ["local", "range"])
@pytest.mark.parametrize(("fault", "expected"), [
    ("bands", "weights_horizon_beyond_column"),
    ("digest", "weights_horizon_beyond_column"),
    ("declaration", "weights_column_inconsistent"),
    ("header", "weights_header_field_missing"),
])
def test_file_first_refusal(tmp_path, route, fault, expected):
    import dmipy_replay as dr
    from safetensors.numpy import save
    from dmipy_replay.replay.container import read_safetensors
    from dmipy_replay.replay.remote import RemotePack
    from test_weights_replay import KAPPA_REF, PACK, _serve, read

    tensors, metadata = read_safetensors(PACK)
    meta = json.loads(metadata["rpk"])
    header = meta["compression"]["channels"][wpack.CHANNEL]["header"]
    header["step_s"] /= 100
    if fault == "header":
        del header["coin_bits"]
    if fault == "digest":
        tensors[wpack.rungs_name(0)] = tensors[wpack.rungs_name(0)] + 0.01
    if fault == "declaration":
        meta["replay_envelope"][wpack.FLAG] = False
        del meta["compression"]["channels"][wpack.CHANNEL]
    raw = save(dict(tensors), metadata={"rpk": json.dumps(meta)})
    waveform = dr.pgse([[1, 0, 0]], 0.006, 0.02, bvalues=1e9)

    def run(open_pack):
        if fault == "declaration":
            with pytest.raises(wc.CodecRefusal, match=f"^{expected}:"):
                open_pack()
        else:
            pack = open_pack()
            with pytest.raises(wc.CodecRefusal, match=f"^{expected}:"):
                read(pack, waveform, KAPPA_REF, K=65 if fault == "bands" else None)

    if route == "local":
        path = tmp_path / "example.rpk"
        path.write_bytes(raw)
        run(lambda: dr.read_rpk(path, allow_uncertified=True))
    else:
        with _serve(raw) as (url, requested):
            run(lambda: RemotePack("hf://fixture/local/example.rpk", url=url, revision="fixture",
                                   allow_uncertified=True))
            assert len(requested) == 2  # Only the length prefix and the header.
