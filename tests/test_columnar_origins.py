"""Read the same source walkers as float and as host-coded origin runs."""
import json
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_analytic.constants import GAMMA
from dmipy_replay.replay import host_dither as hd
from dmipy_replay.replay.columnar import ColumnarPack, ColumnSource, ColumnFileMissing, open_columnar
from dmipy_replay.replay.features import FeatureRefusal
from dmipy_replay.replay.field import CHANNEL_NAMES, contract, path_gate_projection

DATA = Path(__file__).parent / "data"
ORIGIN_DATA = DATA / "origin_runs"
VOXEL = (0, 0, 0)
PAIRS = (("iso_P_xx", "aniso_G_xx"), ("iso_P_yy", "aniso_G_yy"), ("iso_P_xy", "aniso_G_xy"))


def _fixture_checksums():
    return dict(line.split()[::-1] for line in (ORIGIN_DATA / "SHA256SUMS").read_text().splitlines())


@pytest.fixture(scope="module")
def layouts():
    roots = []
    checksums = _fixture_checksums()
    for name in ("coded", "float"):
        root = ORIGIN_DATA / name
        archive = BytesIO()
        with ZipFile(archive, "w") as pack:
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    pack.writestr(ZipInfo(path.relative_to(root).as_posix()), path.read_bytes())
        assert sha256(archive.getvalue()).hexdigest() == checksums[f"{name}.zip"]
        roots.append(open_columnar(str(root), allow_uncertified=True))
    return roots


def test_rpk_and_columnar_read_one_walk_to_the_same_bits(layouts):
    """Compare every decoded coefficient after reordering the source rows."""
    coded, _ = layouts
    checksums = _fixture_checksums()
    shards = []
    for i in range(2):
        path = ORIGIN_DATA / f"shard-{i}.rpk"
        assert sha256(path.read_bytes()).hexdigest() == checksums[path.name] == coded.shards[i]["sha256"]
        shards.append(dr.read_rpk(str(path), allow_uncertified=True))
    assert [shard.n_walkers for shard in shards] == [32, 32]
    fields = [shard.meta["compression"]["channels"]["susc_field_basis"] for shard in shards]
    assert [{link["channel"] for link in field["linked"]} for field in fields] == [
        {"aniso_G_xx", "aniso_G_yy", "aniso_G_xy"}, {"aniso_G_yy", "aniso_G_xy"},
    ]

    pack = coded.view(modes=coded.path_groups[-1])
    assert pack.n_walkers == 64
    assert pack.n_windows == shards[0].n_windows == shards[1].n_windows == 2
    origin_column = coded.meta["columnar"]["origin_runs"]
    runs = coded.columns_over([origin_column], [(0, 0)])[origin_column]
    rows = []
    for output, shard, first, count in runs.tolist():
        assert output == len(rows)
        rows.extend((shard, source) for source in range(first, first + count))
    assert len(rows) == 64
    np.testing.assert_array_equal(rows, pack.arrays["row_source"])
    shard_ids, source_rows = np.asarray(rows).T
    for i in range(2):
        np.testing.assert_array_equal(np.sort(source_rows[shard_ids == i]), np.arange(32))

    for window in range(2):
        columnar = pack.window(window)
        sources = [shard.window(window) for shard in shards]
        rpk_positions = np.stack([hd.decode_positions(source) for source in sources])[shard_ids, source_rows]
        rpk_fields = []
        columnar_field, names = hd.decode_field(columnar)
        assert tuple(names) == CHANNEL_NAMES
        for source in sources:
            field, source_names = hd.decode_field(source)
            assert source_names == names
            rpk_fields.append(field)
        rpk_field = np.stack(rpk_fields)[shard_ids, source_rows]

        comparisons = [("positions", hd.decode_positions(columnar), rpk_positions)]
        comparisons.extend((name, columnar_field[:, i], rpk_field[:, i]) for i, name in enumerate(names))
        for name, actual, expected in comparisons:
            assert np.array_equal(actual, expected), (window, name)
            # Float equality treats positive and negative zero as equal.
            assert actual.dtype == expected.dtype == np.float64
            assert np.array_equal(actual.view(np.uint64), expected.view(np.uint64)), (window, name)


def test_origin_runs_read_gradient_and_field_inside_certificate(layouts):
    coded, _ = layouts
    T = coded.T_window
    directions = np.eye(3)
    gradient = dr.pgse(directions, 8e-5, 1.2e-4, gradient_strengths=[0.29] * 3, slew_rate=1e5, TE=2*T)
    field = dr.pgse(directions[:1], 5e-5, 2e-4, bvalues=[0.0], TE=2*T)
    chi = coded.meta["replay_envelope"]["tissue"]["chi_max"]
    scanner = replace(dr.ScannerLimits.of("connectom"), field_T=7.0, b0_axis=(1.0, 1.0, 0.0))
    bound = coded.meta["fidelity"]["err_max"]
    floor = coded.meta["fidelity"]["floor_max"]
    assert coded.meta["walk_params"]["windows"]["n"] == 2

    for seq, kwargs in ((gradient, {}), (field, {"scanner": scanner, "tissue": dr.Tissue(chi_aniso=-chi)})):
        actual, expected = [layout.image(seq, floor=floor, tol=1e-12, **kwargs) for layout in layouts]
        assert actual[2]["rows"] == expected[2]["rows"] == 64
        assert np.isfinite(actual[0]).all() and np.isfinite(expected[0]).all()
        difference = np.max(np.abs(actual[0] - expected[0]))
        print(f"image difference {difference:.9g} vs {bound:.9g}")
        assert difference <= bound

        view, reference = [layout.view(modes=actual[2]["modes"]) for layout in layouts]
        np.testing.assert_array_equal(view.arrays["row_source"], reference.arrays["row_source"])
        assert np.bincount(view.arrays["row_source"][:, 0].astype(int)).tolist() == [32, 32]
        signals = [v.replay(seq, tol=None, complex_signal=True, **kwargs) for v in (view, reference)]
        difference = np.max(np.abs(signals[0] - signals[1]))
        print(f"complex read difference {difference:.9g} vs {bound:.9g}")
        assert difference <= bound


def test_origin_runs_correct_field_attenuation_once_per_window(layouts):
    coded, _ = layouts
    T = coded.T_window
    seq = dr.pgse([[1, 0, 0]], 5e-5, 2e-4, bvalues=[0.0], TE=2*T)
    chi = coded.meta["replay_envelope"]["tissue"]["chi_max"]
    scanner = replace(dr.ScannerLimits.of("connectom"), field_T=7.0, b0_axis=(1.0, 1.0, 0.0))
    tissue = dr.Tissue(chi_aniso=-chi)
    modes = coded.path_groups[-1]
    pack = coded.view(voxels=[VOXEL], modes=modes)
    source = pack.arrays["row_source"][:, 0]
    _, _, signal = pack.walker_signals(seq, tissue=tissue, scanner=scanner, tol=None)
    weights = contract(np.eye(len(CHANNEL_NAMES)), scanner.b0_axis, B0=scanner.field_T, chi_aniso=-chi)
    expected = np.ones(pack.n_walkers)
    for shard, origin in enumerate(coded.meta["columnar"]["origin_shards"]):
        pm = origin["susc_field_basis"]
        effective = {c: weights[CHANNEL_NAMES.index(c)] for c in pm["channels"]}
        for link in pm["linked"]:
            effective[link["source"]] += float(Fraction(link["factor"])) * weights[CHANNEL_NAMES.index(link["channel"])]
        for window in range(2):
            gate = path_gate_projection(seq, T, modes, t0=window*T)
            step = _source_steps(coded, origin, window)
            half = (GAMMA / 2) * np.array(list(effective.values()))[:, None] * step * gate
            expected[source == shard] *= np.prod(np.sinc(half / np.pi))
    assert np.ptp(expected) > 0
    assert np.max(1 - expected) > 1e-10
    np.testing.assert_allclose(np.abs(signal[:, 0]), 1 / expected, rtol=2e-14, atol=0)

    study = dr.Study([dr.Acquisition(seq)], tissues=[tissue], scanners=[scanner])
    floor = coded.meta["fidelity"]["floor_max"]
    signal, _, plan = coded.image_study(study, tol=1e-12, floor=floor)
    image, _, _ = coded.image(seq, tissue=tissue, scanner=scanner, tol=1e-12, floor=floor)
    assert plan["rows"] == 64
    np.testing.assert_allclose(signal[0], image, rtol=2e-14, atol=0)


def _source_steps(layout, origin, window):
    prefix = f"s{window}/" if window else ""
    column = origin["field_columns"][prefix + "susc_path_scale"]
    part, = column["parts"]
    return np.frombuffer(layout.src.read(part["file"], part["data_offset"], part["nbytes"]),
                         np.dtype(column["dtype"])).reshape(column["shape"])


def test_origin_runs_decode_clean_field_channels(layouts):
    coded, plain = layouts
    kwargs = dict(voxels=[VOXEL], modes=coded.path_groups[-1])
    actual, expected = [layout.view(**kwargs) for layout in layouts]
    source = actual.arrays["row_source"]
    np.testing.assert_array_equal(source, expected.arrays["row_source"])
    assert actual.n_walkers == 14
    assert np.bincount(source[:, 0].astype(int)).tolist() == [7, 7]
    origins = coded.meta["columnar"]["origin_shards"]
    assert [len(shard["susc_field_basis"]["linked"]) for shard in origins] == [3, 2]

    for window in range(2):
        got, names = hd.decode_field(actual.window(window))
        want, float_names = hd.decode_field(expected.window(window))
        assert names == float_names
        for shard, origin in enumerate(origins):
            field = origin["susc_field_basis"]
            check = field["linked_check"]["windows"][window]
            # The writer identifies off-diagonal misreads before it issues the link check.
            # Its committed source has none, so all rows of this mixed voxel are clean.
            assert all(p["misread_walkers"] == 0 for p in check["pairs"])
            selected = source[:, 0] == shard
            steps = _source_steps(coded, origin, window)
            links = {p["channel"]: (p["source"], abs(Fraction(p["factor"]))) for p in field["linked"]}
            if shard == 1:
                # The xx target in this shard has its own stored code and dither.
                stored = got[selected, names.index("aniso_G_xx")]
                linked = got[selected, names.index("iso_P_xx")] * (-1 / 6)
                assert np.any(stored != linked)
            for name in (channel for pair in PAIRS for channel in pair):
                base, limit = links.get(name, (name, Fraction(1, 2)))
                step = steps[field["channels"].index(base)].astype(np.float64)
                error = np.abs(got[selected, names.index(name)] - want[selected, names.index(name)])
                ratio = np.max(error / step)
                print(f"window {window}, shard {shard}, {name}: {error.max():.9g}, {ratio:.7g} steps vs {limit}")
                assert ratio <= float(limit), (window, shard, name, ratio, limit)


def test_origin_runs_subtract_position_dither(layouts):
    coded, plain = layouts
    actual, expected = [layout.view(ranges=[(2, 12), (31, 48)]).walkers(1, 26) for layout in layouts]
    np.testing.assert_array_equal(actual.arrays["row_source"], expected.arrays["row_source"])
    for window in range(2):
        pk = actual.window(window)
        got = hd.decode_positions(pk)
        want = hd.decode_positions(expected.window(window))
        step = pk.arrays["pos_band_scale"][pk.arrays["band_block"]].transpose(0, 2, 1)
        np.testing.assert_array_equal(got[:, :2], want[:, :2])
        ratio = np.max(np.abs(got[:, 2:] - want[:, 2:]) / step)
        print(f"window {window} position error {ratio:.7g} steps vs 0.5")
        assert ratio <= 0.5


def test_mixed_voxel_fetches_both_shards_in_one_batch(layouts):
    coded, _ = layouts

    class RecordingSource(ColumnSource):
        def __init__(self, path):
            super().__init__(path)
            self.remote = True
            self.batches = []

        def text(self, rel):
            return (Path(self.uri) / rel).read_text()

        def require_file(self, rel):
            if not (Path(self.uri) / rel).is_file():
                raise ColumnFileMissing(rel)

        def read(self, rel, start, length):
            with (Path(self.uri) / rel).open("rb") as f:
                f.seek(start)
                return f.read(length)

        def read_many(self, jobs):
            self.batches.append(list(jobs))
            return super().read_many(jobs)

    src = RecordingSource(coded.uri)
    layout = ColumnarPack(coded.uri, src=src, allow_uncertified=True)
    pk = layout.view(voxels=[VOXEL], modes=layout.path_groups[-1])
    assert pk.n_walkers == 14
    batches = [[job for job in batch if job[0].endswith("/field.safetensors")] for batch in src.batches]
    batch, = [b for b in batches if b]
    assert {file for file, _, _ in batch} == {"shards/s00000/field.safetensors", "shards/s00001/field.safetensors"}
    assert all(0 < size < (Path(coded.uri) / file).stat().st_size for file, _, size in batch)


def test_reference_open_still_refuses_host_coding(layouts):
    coded, _ = layouts
    with pytest.raises(FeatureRefusal) as exc:
        dr.ReplayPack.open(coded.uri, allow_uncertified=True)
    assert set(exc.value.features) == {"host_dither/1", "linked_channels/1"}


def test_position_only_layout_opens_without_a_channels_table(tmp_path):
    """A position-only layout can omit the optional compression channels table."""
    source = DATA / "columnar_float"
    header = (source / "manifest.json").read_bytes()
    index = (source / "index.json").read_bytes()
    assert sha256(header).hexdigest() == "aa372834c1b365420652a5344c3decf3a24cde6e96b5ef7ea6eb8826a2759708"
    assert sha256(index).hexdigest() == "26f488ec656ae88aad548e2ac2bf0eef359bc7821211007013c841c6954b93a5"
    manifest = json.loads(header)
    del manifest["meta"]["compression"]["channels"]
    envelope = manifest["meta"]["replay_envelope"]
    envelope.update(bulk_relaxation=False, surface_relaxivity=False)
    envelope["tissue"]["rho2_over_D_max"] = 0.0
    manifest["columns"] = {name: col for name, col in manifest["columns"].items()
                           if not name.startswith(("blt_", "comp_"))}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "index.json").write_bytes(index)

    layout = open_columnar(str(tmp_path))
    assert layout.K == manifest["meta"]["compression"]["K"]
    assert layout.susceptibility_field == "absent"


@pytest.mark.parametrize("name,digest", [
    ("columnar_float", "36a1c3d8bebd2195a6dfa5130582836e85785f38c7d6705f84a99283678b5a40"),
    ("columnar_quant", "587ad4c923e549f973954ea42059d3867de15664f9515fbee71a88169f862357"),
])
def test_plain_columnar_views_match_previous_bytes(name, digest):
    layout = open_columnar(str(DATA / name))
    h = sha256()
    for K in layout.band_groups:
        pack = layout.view(K=K)
        h.update(np.asarray(pack.position_coeffs, dtype="<f8").tobytes())
        h.update(np.asarray(pack.spin_weights, dtype="<f8").tobytes())
    assert h.hexdigest() == digest
