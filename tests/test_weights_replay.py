"""A weighted read in the client: the permeable replay pack's stored paths replayed plainly, one likelihood weight per walker
at the mean, the weights the replay pack's OWN column. ``tests/data/weights/permeable_weights.rpk`` is ``permeable.rpk`` with a
synthetic column (drawn from its own reference law over its walkers, ``synthetic_column.npz``) written into it by the
producer's writer, so the weight has mean one at every read; what is held here is the wiring: the read at the reference is
the plain replay, the plan states what it must, the seam says what a read needs before it decodes, the column is pulled
only as a read needs it (locally and by HTTP range), refusals are named."""
import contextlib
import http.server
import json
import threading
from pathlib import Path

import math

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay.remote import RemotePack
from dmipy_replay.replay.weights import column as wc
from dmipy_replay.replay.weights import pack as wpk
from dmipy_replay.replay.weights import reader as wr
from dmipy_replay.replay.weights.read import WeightedReplay, WeightsColumn, target_table
from dmipy_replay.spec.tissue import Tissue

DATA = Path(__file__).parent / "data"
PACK = DATA / "weights" / "permeable_weights.rpk"
D = 2e-9
LENGTH = 1e-6                       # column kappa* = kappa LENGTH / D
KREF = 0.025                        # kappa* of the reference = 5e-5 m/s
KAPPA_REF = KREF * D / LENGTH


def fresh():
    """The replay pack read anew: its column not yet pulled."""
    return dr.read_rpk(str(PACK), allow_uncertified=True)


@pytest.fixture(scope="module")
def pack():
    return fresh()


@pytest.fixture(scope="module")
def column(pack):
    col = pack.weights
    assert isinstance(col, WeightsColumn)
    assert col.length_m == LENGTH and col.step_s == pack.dt          # the header states the units the column was built in
    return col


@pytest.fixture(scope="module")
def seq():
    return dr.pgse([[1, 0, 0], [0, 0, 1]], 0.006, 0.02, bvalues=[1e9, 3e9])


def read(pack, seq, kappa, **kw):
    return pack.replay_weighted(seq, tissue=Tissue(kappa_target=kappa), v_budget=8.0, weights_tol=0.25, **kw)


def test_the_column_is_the_written_one_bit_for_bit(column):
    enc = wc.load(DATA / "weights" / "synthetic_column.npz")
    # the header a read holds is the written one, each design's rungs taken from the pack's rung table tensor
    held = json.dumps(column.encoded.header, sort_keys=True, default=lambda a: a.tolist())
    assert held == json.dumps(enc.header, sort_keys=True)
    for k, (bits, b, off) in enc.streams.items():
        b2, s2, o2 = column.encoded.streams[k]
        assert bits == b2 and b == s2 and np.array_equal(off, o2)


def test_the_column_is_not_among_the_path_arrays(pack):
    assert not any(wpk.is_column_tensor(k) for k in pack.arrays)
    sub = pack.walkers(0, 700)
    assert sub.n_walkers == 700 and sub.weights.n_walkers == 700
    with pytest.raises(wc.CodecRefusal, match="weights_column_inconsistent"):
        pack.walkers(100, 700).weights                                  # only a prefix carries the column


def test_a_read_at_the_reference_is_the_plain_replay(pack, seq):
    out = read(pack, seq, KAPPA_REF)
    assert isinstance(out, WeightedReplay)
    assert np.allclose(out.signal, pack.replay(seq), rtol=0, atol=1e-12)
    for re, im in out.plans:
        assert re.counts["mean_w"] == 1.0 and re.counts["zero_weight_paths"] == 0 and re.served and im.served
        assert "weights_mean_inconsistent" not in re.flags
    assert out.read_plan.K == pack.plan(seq).K                       # the paths' plan is the client's own


def test_another_permeability_reweights_and_states_its_plan(pack, seq):
    out = read(pack, seq, 0.6 * KAPPA_REF)
    plain = pack.replay(seq)
    assert np.all(np.isfinite(out.signal)) and not np.allclose(out.signal, plain, atol=1e-6)
    p = out.plans[0][0]
    assert p.v_predicted == wr.V_SAFETY * p.v_raw and p.v_budget == 8.0 and p.served
    assert p.statistical.value > 0 and {t.name for t in p.terms} == {"truncation", "quantisation"}
    assert "weights_beta_in_sample" in p.flags and abs(p.counts["mean_w_z"]) < wr.MEAN_W_Z
    assert out.weights.needs.level == "walker" and out.weights.n_modes == 4


def test_the_target_is_a_number_a_per_object_array_or_a_band_object_table(pack, seq):
    uniform = read(pack, seq, 0.6 * KAPPA_REF)
    assert uniform.weights.needs.level == "walker"
    same_per_object = read(pack, seq, np.full(3, 0.6 * KAPPA_REF))
    assert same_per_object.weights.needs.level == "walker"           # one value for every object: the coarsest level serves it
    assert np.array_equal(same_per_object.signal, uniform.signal)
    per_object = read(pack, seq, np.array([0.5, 0.6, 0.7]) * KAPPA_REF)
    assert per_object.weights.needs.level == "object"                # objects differ: the object level
    schedule = np.array([[0.6], [0.5], [0.6], [0.6]]) * KAPPA_REF
    by_band = read(pack, seq, np.tile(schedule, (1, 3)))
    assert by_band.weights.needs.level == "band"                     # a schedule uniform over objects, changing inside a segment
    table = read(pack, seq, schedule * np.array([[0.9, 1.0, 1.1]]))
    assert table.weights.needs.level == "cell"                       # a schedule per object: only the cell level serves it
    assert target_table(2.0, 4, 3).shape == (4, 1) and target_table(np.ones(3), 4, 3).shape == (4, 3)
    for bad in (np.ones(5), -1.0, np.nan):
        with pytest.raises(ValueError):
            target_table(bad, 4, 3)


def test_the_seam_names_the_levels_and_segments_before_a_stream_is_decoded(pack, column):
    table = target_table(0.6 * KREF, column.n_bands, column.n_objects)
    short = column.needs(table, 0.5 * 63 * pack.dt)                  # inside the first band
    full = column.needs(table, 251 * pack.dt)
    assert short.segments == (0,) and short.bands == (0,) and full.segments == (0, 1) and full.bands == (0, 1, 2, 3)
    assert short.bytes_read < full.bytes_read <= full.bytes_stored
    assert "level walker" in str(short)
    with pytest.raises(wc.CodecRefusal, match="weights_horizon_beyond_column"):
        column.needs(table, 300 * pack.dt)


def test_a_read_pulls_exactly_what_its_seam_states(seq):
    p = fresh()
    col = p.weights
    assert col.bytes_pulled == 0                                      # finding the column pulls nothing of it
    short = dr.pgse([[1, 0, 0]], 0.003, 0.012, bvalues=[1e9])         # a read inside the first segment
    out = read(p, short, 0.6 * KAPPA_REF)
    assert out.weights.needs.segments == (0,) and out.weights.needs.level == "walker"
    assert col.bytes_pulled == out.weights.needs.bytes_read          # the walker level's first segment: table and stream
    blk = p.meta["compression"]["channels"]["permeability_weights"]
    assert col.bytes_pulled == blk["bytes"]["walker"][0] + 8 * (4 * len(wpk.fields("walker", 4)) + 1)


def test_a_walker_prefix_pulls_only_its_chunks_and_reads_the_same_walkers(pack, seq):
    full = read(pack, seq, 0.6 * KAPPA_REF)
    p = fresh()
    sub = p.walkers(0, 512)                                           # chunk_walkers = 512: the first chunk
    out = read(sub, seq, 0.6 * KAPPA_REF)
    assert np.array_equal(out.weights.log_w, full.weights.log_w[:512])         # one rung: a walker's weight is its own
    assert np.array_equal(out.weights.bound, full.weights.bound[:512])
    col = sub.weights
    t = [np.asarray(p._column_tensors[wpk.table_name("walker", s)]) for s in out.weights.needs.segments]
    F = len(wpk.fields("walker", 4))
    assert col.bytes_pulled == sum(8 * len(x) + int(x[F]) for x in t)          # the tables and chunk 0 of each stream


def test_the_remote_read_is_the_local_read_bit_for_bit_and_pulls_the_same(pack, seq):
    data = PACK.read_bytes()
    with _serve(data) as (url, asked):
        remote = RemotePack("hf://owner/w/permeable_weights.rpk", url=url, revision="rev0", allow_uncertified=True)
        head = remote.bytes_fetched
        table = _spans(data)[wpk.rungs_name(0)]
        # opening the column fetches its rung table whole, counted in weights_bytes, and none of its streams
        assert remote.weights is not None and remote.weights_bytes == table[1] - table[0] + 1
        assert remote.bytes_fetched == head + table[1] - table[0] + 1
        for kappa, n in ((0.6 * KAPPA_REF, None), (np.array([0.5, 0.6, 0.7]) * KAPPA_REF, 512)):
            got = remote.replay_weighted(seq, tissue=Tissue(kappa_target=kappa), v_budget=8.0, weights_tol=0.25, walkers=n)
            src = pack if n is None else fresh().walkers(0, n)
            want = read(src, seq, kappa)
            assert np.array_equal(got.signal, want.signal) and np.array_equal(got.weights.log_w, want.weights.log_w)
            for result in (got, want):
                assert result.read_plan.uncertified == "uncertified pack"
                assert result.read_plan.as_dict()["uncertified"] == "uncertified pack"
                for pair in result.plans:
                    for plan in pair:
                        assert plan.uncertified == "uncertified pack"
                        assert plan.as_dict()["uncertified"] == "uncertified pack"
        spans = _spans(data)
        col_asked = [r for r in asked if any(a <= r[0] <= b for k, (a, b) in spans.items() if wpk.is_column_tensor(k))]
        assert sum(e - s + 1 for s, e in col_asked) == remote.weights_bytes
        touched = {k for k, (a, b) in spans.items() if wpk.is_column_tensor(k) and any(s <= b and a <= e for s, e in col_asked)}
        assert touched <= {wpk.stream_name(lv, s) for lv in ("walker", "object") for s in (0, 1)} | \
            {wpk.table_name(lv, s) for lv in ("walker", "object") for s in (0, 1)} | {wpk.rungs_name(0)}


def test_a_read_the_plan_refuses_raises_by_name(pack, seq):
    with pytest.raises(wr.WeightsRefusal, match="weights_variance_exceeds_budget"):
        pack.replay_weighted(seq, tissue=Tissue(kappa_target=40 * KAPPA_REF), v_budget=1.01, weights_tol=0.25)


def test_remote_weighted_band_check_covers_more_than_a_requested_prefix(pack, seq):
    K = 4
    assert K < pack.waveform_band(seq)[1] <= pack.K
    kappa = 0.6 * KAPPA_REF
    expected = read(pack, seq, kappa, K=K)
    with _serve(PACK.read_bytes()) as (url, _):
        remote = RemotePack("hf://owner/w/permeable_weights.rpk", url=url, revision="rev0", allow_uncertified=True)
        actual = read(remote, seq, kappa, K=K)
    assert actual.read_plan.K == expected.read_plan.K == K
    np.testing.assert_array_equal(actual.signal, expected.signal)
    with pytest.raises(wr.WeightsRefusal, match="weights_budget_beyond_validated_range"):
        pack.replay_weighted(seq, tissue=Tissue(kappa_target=KAPPA_REF), v_budget=wr.BUDGET_MAX + 1, weights_tol=0.25)


def test_plain_replay_refuses_a_weighted_target_and_weighted_replay_requires_one(pack, seq):
    with pytest.raises(ValueError, match="replay_weighted"):
        pack.replay(seq, tissue=Tissue(kappa_target=KAPPA_REF))
    with pytest.raises(ValueError, match="states its permeability"):
        pack.replay_weighted(seq, tissue=Tissue(), v_budget=8.0, weights_tol=0.25)


@pytest.mark.parametrize("knob", [{"D": 2 * D}, {"kappa": 2 * KAPPA_REF}], ids=["diffusivity", "permeability"])
def test_local_weighted_read_refuses_a_similarity_request(pack, seq, knob):
    with pytest.raises(wr.WeightsRefusal, match="^weights_similarity_view_not_read:"):
        pack.replay_weighted(seq, tissue=Tissue(kappa_target=KAPPA_REF, **knob), v_budget=8.0, weights_tol=0.25)


@pytest.mark.parametrize("axis", ["time", "space"])
def test_local_weighted_read_refuses_a_prescaled_view(pack, seq, axis):
    view = pack.at_diffusivity(2 * D) if axis == "time" else pack.at_length_scale(2)
    with pytest.raises(wr.WeightsRefusal, match="^weights_similarity_view_not_read:"):
        read(view, seq, KAPPA_REF)


@pytest.mark.parametrize("view", [None, "time", "space"], ids=["request", "time", "space"])
def test_range_weighted_read_refuses_similarity_before_fetching_payload(pack, seq, tmp_path, view):
    from dmipy_replay.replay.container import read_safetensors, write_safetensors

    tissue = Tissue(kappa_target=KAPPA_REF)
    data = PACK.read_bytes()
    if view is None:
        tissue = tissue.replace(D=2 * D)
    else:
        scaled = pack.at_diffusivity(2 * D) if view == "time" else pack.at_length_scale(2)
        tensors, header = read_safetensors(PACK)
        path = tmp_path / "view.rpk"
        # Keep the original trial record with the scaled path tensors and metadata.
        write_safetensors(path, {**tensors, **scaled.arrays}, {**header, "rpk": json.dumps(scaled.meta)})
        data = path.read_bytes()
    with _serve(data) as (url, asked):
        remote = RemotePack("hf://owner/w/permeable_weights.rpk", url=url, revision="rev0", allow_uncertified=True)
        with pytest.raises(wr.WeightsRefusal, match="^weights_similarity_view_not_read:"):
            remote.replay_weighted(seq, tissue=tissue, v_budget=8.0, weights_tol=0.25)
        assert len(asked) == 2  # safetensors length and header


def test_a_replay_pack_without_the_column_serves_its_walked_permeability_only(seq):
    plain = dr.read_rpk(str(DATA / "permeable.rpk"), allow_uncertified=True)
    assert plain.weights is None
    for k in (KAPPA_REF, 0.6 * KAPPA_REF):
        with pytest.raises(wc.CodecRefusal, match="weights_column_absent"):
            read(plain, seq, k)


def test_a_flag_a_block_and_tensors_that_disagree_are_refused_by_name(pack):
    from dmipy_replay.replay.container import read_safetensors
    arrays, md = read_safetensors(PACK)
    meta = json.loads(md["rpk"])
    no_flag = json.loads(json.dumps(meta))
    no_flag["replay_envelope"].pop("permeability_weights")
    no_block = json.loads(json.dumps(meta))
    no_block["compression"]["channels"].pop("permeability_weights")
    short = {k: v for k, v in arrays.items() if k != wpk.stream_name("cell", 1)}
    for a, m in ((arrays, no_flag), (arrays, no_block), (short, meta),
                 ({k: v for k, v in arrays.items() if not k.startswith(wpk.PREFIX)}, meta)):
        with pytest.raises(wc.CodecRefusal, match="weights_column_inconsistent"):
            dr.ReplayPack(a, m).weights


def test_a_pack_without_the_rung_table_its_designs_state_or_with_another_is_refused_by_name(pack):
    from dmipy_replay.replay.container import read_safetensors
    arrays, md = read_safetensors(PACK)
    meta = json.loads(md["rpk"])
    name = wpk.rungs_name(0)
    with pytest.raises(wc.CodecRefusal, match="^weights_rung_table_missing: .*wref_rungs_d0"):
        dr.ReplayPack({k: v for k, v in arrays.items() if k != name}, meta).weights
    other = np.array(arrays[name], np.float64)
    other[0, 0] = np.nextafter(other[0, 0], np.inf)                    # one ulp of one rung
    for t, why in ((other, "sha256"), (other.astype(np.float32), "float32"), (other[:, :2].copy(), r", 2\)")):
        with pytest.raises(wc.CodecRefusal, match=f"^weights_rung_table_mismatch: .*{why}"):
            dr.ReplayPack({**arrays, name: t}, meta).weights
    old = json.loads(md["rpk"])                                        # the table in the header: not the format's
    for d in old["compression"]["channels"]["permeability_weights"]["header"]["reference"]["designs"]:
        d["rungs"] = np.asarray(arrays[name]).tolist()
    with pytest.raises(wc.CodecRefusal, match=r"^weights_header_field_invalid: .*designs\[0\]\.rungs: not a field"):
        dr.ReplayPack(arrays, old).weights
    for d in old["compression"]["channels"]["permeability_weights"]["header"]["reference"]["designs"]:
        del d["rungs_shape"], d["rungs_sha256"]
    with pytest.raises(wc.CodecRefusal, match=r"^weights_header_field_missing: .*designs\[0\]\.rungs_shape"):
        dr.ReplayPack({k: v for k, v in arrays.items() if k != name}, old).weights


def test_a_column_states_what_it_needs_in_its_header():
    enc = wc.load(DATA / "weights" / "synthetic_column.npz")
    for field in ("length_m", "step_s", "reference"):
        h = {k: v for k, v in enc.header.items() if k != field}
        with pytest.raises(wc.CodecRefusal, match="weights_header_field_missing") as e:
            WeightsColumn(wc.Encoded(h, enc.streams))
        assert field in str(e.value)
    with pytest.raises(wc.CodecRefusal, match="weights_header_field_invalid"):
        WeightsColumn(wc.Encoded({**enc.header, "length_m": 0.0}, enc.streams))


def test_the_tissue_carries_kappa_target_through_its_record():
    for v in (3e-5, [1e-5, 2e-5, 3e-5], [[1e-5, 2e-5], [3e-5, 4e-5]]):
        t = Tissue(kappa_target=v)
        assert Tissue.from_meta(t.to_meta()) == t and hash(t) == hash(Tissue.from_meta(t.to_meta()))
    for bad in (-1.0, [1.0, np.inf], np.ones((2, 2, 2))):
        with pytest.raises(ValueError, match="kappa_target"):
            Tissue(kappa_target=bad)


# ------------------------------------------------------------------------------------------------- a range server
class _Ranges(http.server.BaseHTTPRequestHandler):
    data = b""
    asked = []

    def do_GET(self):
        body = type(self).data
        start_s, _, end_s = self.headers.get("Range").split("=", 1)[1].partition("-")
        start, end = int(start_s), min(int(end_s), len(body) - 1)
        type(self).asked.append((start, end))
        chunk = body[start:end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(body)}")
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        self.wfile.write(chunk)

    def log_message(self, *a):
        pass


@contextlib.contextmanager
def _serve(data):
    handler = type("H", (_Ranges,), {"data": data, "asked": []})
    httpd = http.server.HTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}/pack.rpk", handler.asked
    finally:
        httpd.shutdown()
        t.join()


def _spans(blob):
    n = int.from_bytes(blob[:8], "little")
    head = json.loads(blob[8:8 + n])
    head.pop("__metadata__", None)
    return {k: (8 + n + v["data_offsets"][0], 8 + n + v["data_offsets"][1] - 1) for k, v in head.items()}


def test_a_remote_rung_table_of_a_dtype_the_reader_does_not_know_is_refused_by_name_before_it_is_fetched():
    import types
    from dmipy_replay.replay.remote import _RangeSource

    def no_fetch(*a):
        raise AssertionError("a byte was fetched")
    remote = types.SimpleNamespace(_table={"wref_rungs_d0": {"dtype": "X64", "shape": [1, 3], "data_offsets": [0, 24]}},
                                   _bytes_of=no_fetch, _range=no_fetch, bytes_fetched=0, _rung_bytes=0)
    with pytest.raises(wc.CodecRefusal, match="^weights_rung_table_mismatch: .*wref_rungs_d0: dtype 'X64'"):
        _RangeSource(remote).rungs("wref_rungs_d0")


# ---- the floor limit is the certificate's PROMISE, certificate.json figures.sd_limit (the lead's ruling, mail 1583)
SEQ = dr.pgse([[1, 0, 0]], 0.006, 0.02, bvalues=1e9)
TARGET = 0.6 * KAPPA_REF
LIMIT_WHERE = "fixture: certificate.json figures.sd_limit"


def certified_rpk(floor_median=1e-6):
    """The fixture pack (uncertified: it states no per-voxel floor) certified as an ``.rpk``: its label dropped and a
    per-voxel floor (a MEASURED median, ``floor_median``, here far below the read's floors) and grid stated, as
    :func:`~dmipy_replay.replay.columnar.refuse_fidelity_absent` admits a certified header; no per-voxel limit."""
    p = fresh()
    p.meta.pop("uncertified")
    p.meta["fidelity"] = dict(p.meta["fidelity"], per_voxel={"floor_median": floor_median, "grid": {}})
    return p


def certified(sd_limit):
    """The certified pack of :func:`certified_rpk` as a VIEW of a certified columnar object whose ``certificate.json``
    states ``sd_limit`` as its per-voxel limit (``figures.sd_limit``; None: states none), carried as the layout reads it
    at open (:attr:`~dmipy_replay.replay.replay.ReplayPack.certificate_limit`)."""
    p = certified_rpk()
    p.certificate_limit = wr.CertificateLimit(sd_limit, LIMIT_WHERE if sd_limit is not None else LIMIT_WHERE + ": not stated")
    return p


def floors(r):
    return [q.floor for pair in r.plans for q in pair]


@pytest.mark.parametrize("khat", [0.4, 0.5, 0.6])
def test_served_observables_label_heavy_tails(monkeypatch, seq, khat):
    def fit(W):
        return khat, khat, wr.pareto_tail_size(len(W))

    monkeypatch.setattr(wr, "pareto_khat_fit", fit)
    result = read(fresh(), seq, TARGET)
    for m, pair in enumerate(result.plans):
        for part, plan in zip(("real", "imag"), pair, strict=True):
            stated = plan.as_dict()
            assert stated["observable"] == f"measurement {m} {part}"
            assert plan.served and stated["counts"]["khat"] == khat
            if khat >= 0.5:
                assert stated["heavy_tail"] == plan.heavy_tail == (
                    "the weights' tail shape k-hat is between 0.5 and 0.7, so their variance may not be finite and "
                    "the stated floor is the sample's standard error, not a finite-variance SD; measured on 539 such "
                    "reads of a 30-cell pack, 95 % intervals from this standard error covered a full-N reference in "
                    "0.974 / 0.953 of sub-reads at N/4 / N/16, against nominal 0.976 / 0.957 (docs/research/psis.md)"
                )
            else:
                assert plan.heavy_tail is None and "heavy_tail" not in stated


def test_an_uncertified_pack_states_its_floor_and_is_refused_only_above_the_callers_floor_max():
    """An uncertified pack (read through ``allow_uncertified``): served with each plan's floor stated beside the
    ``"uncertified pack"`` label and no limit; with the caller's ``floor_max`` above every floor, the same read bit for
    bit; below one of them, refused ``weights_floor_exceeds_maximum`` naming the caller's limit."""
    r = read(fresh(), SEQ, TARGET)
    fl = floors(r)
    assert min(fl) > 1e-2                                        # above the card's old 1e-2: served all the same
    for q in (q for pair in r.plans for q in pair):
        assert (q.uncertified, q.floor_max, q.floor_max_source) == ("uncertified pack", None, None) and q.served
        assert q.as_dict()["floor"] == q.floor and q.as_dict()["uncertified"] == "uncertified pack"
    held = read(fresh(), SEQ, TARGET, floor_max=1.01 * max(fl))
    assert np.array_equal(held.signal, r.signal) and floors(held) == fl
    assert all(q.floor_max == 1.01 * max(fl) for pair in held.plans for q in pair)
    with pytest.raises(wr.WeightsRefusal, match=r"^weights_floor_exceeds_maximum:.*floor_max = 0\.01 \(floor_max= \(the caller's\)\)"):
        read(fresh(), SEQ, TARGET, floor_max=1e-2)


def line_sd(r):
    """The smallest ``sd_limit`` whose line ``n x sd_limit^2`` holds every plan's ``v_raw`` of the read ``r``."""
    return max(math.sqrt(q.v_raw / q.n_paths) for pair in r.plans for q in pair)


def test_a_certified_columnar_view_is_held_to_its_certificates_sd_limit():
    """A view of a certified columnar object is served iff (a) ``v_raw <= n x sd_limit^2``, the certificate's own line
    (in place of ``V_SAFETY x v_raw <= v_budget``), (b) k-hat below its threshold, (c) the floor at most
    ``sd_limit``. With ``sd_limit`` just below the line's: refused ``weights_variance_exceeds_budget``, naming the
    certificate's line and field. Just above it (and above every floor): served, the uncertified read's signal bit for
    bit, each plan stating the line, the limit and their sources. The header's measured ``floor_median`` (far below every
    floor) plays no part."""
    free = read(fresh(), SEQ, KAPPA_REF)
    top, sd_a = max(floors(free)), line_sd(free)
    assert sd_a > top                                   # this fixture's line binds before its floor
    with pytest.raises(wr.WeightsRefusal, match=r"^weights_variance_exceeds_budget:.*above the line .*the certificate's "
                                                r"line on v_raw \(fixture: certificate\.json figures\.sd_limit\)") as e:
        read(certified(0.99 * sd_a), SEQ, KAPPA_REF)
    assert e.value.name == "weights_variance_exceeds_budget"
    for cert in (1.01 * sd_a, 2.0 * sd_a):
        r = read(certified(cert), SEQ, KAPPA_REF)
        assert np.array_equal(r.signal, free.signal) and floors(r) == floors(free)
        for q in (q for pair in r.plans for q in pair):
            assert q.certified and q.as_dict()["certified"] is True
            assert q.floor_max == cert
            assert q.floor_max_source == f"the certificate's figures.sd_limit ({LIMIT_WHERE})"
            assert q.v_line == q.n_paths * cert ** 2 and q.v_raw <= q.v_line
            assert f"the certificate's line on v_raw ({LIMIT_WHERE}); v_raw includes the column's rounding factor v_q" \
                in q.v_line_source
            assert q.as_dict()["v_line"] == q.v_line
    for q in (q for pair in free.plans for q in pair):                             # uncertified: no line, as before
        assert q.v_line is None and "v_line" not in q.as_dict()


def test_a_certified_rpk_is_not_refused_for_its_floor_and_states_why_it_has_no_limit():
    """A certified ``.rpk`` header states no per-voxel limit (its ``floor_median`` is a measurement), so 0.3.1 refuses
    none of its reads for the floor: served with no limit, the uncertified read's signal bit for bit, each plan stating
    ``floor_max`` None and the source :data:`~dmipy_replay.replay.weights.reader.RPK_NO_LIMIT`; the caller's
    ``floor_max`` is its only limit (served above the read's floor, refused below it, its source the caller's)."""
    free = read(fresh(), SEQ, KAPPA_REF)
    top = max(floors(free))
    r = read(certified_rpk(), SEQ, KAPPA_REF)
    assert np.array_equal(r.signal, free.signal) and floors(r) == floors(free)
    for q in (q for pair in r.plans for q in pair):
        assert q.served and (q.floor_max, q.floor_max_source) == (None, wr.RPK_NO_LIMIT)
        assert "floor_max" not in q.as_dict() and q.as_dict()["floor_max_source"] == wr.RPK_NO_LIMIT
    held = read(certified_rpk(), SEQ, KAPPA_REF, floor_max=2.0 * top)
    assert np.array_equal(held.signal, free.signal) and held.plans[0][0].floor_max == 2.0 * top
    with pytest.raises(wr.WeightsRefusal, match=r"^weights_floor_exceeds_maximum:.*\(floor_max= \(the caller's\); a "
                                                r"certified \.rpk header states no per-voxel limit\)"):
        read(certified_rpk(), SEQ, KAPPA_REF, floor_max=0.99 * top)


def test_a_caller_may_tighten_a_certified_columnar_limit_never_loosen_it():
    """On a certified columnar view the caller's ``floor_max`` below the certificate's ``sd_limit`` is the limit (refused
    at it, below the read's floor; served above it); one above the certificate's is refused by name,
    ``weights_floor_max_above_certificate``, not clamped; a certificate that states no ``sd_limit`` refuses the read by
    name, ``weights_certificate_limit_absent``, before anything is read."""
    free = read(fresh(), SEQ, KAPPA_REF)
    top = max(floors(free))
    cert = 4.0 * top
    with pytest.raises(wr.WeightsRefusal, match=r"^weights_floor_exceeds_maximum:.*\(floor_max= \(the caller's\), "
                                                r"within the certificate's"):
        read(certified(cert), SEQ, KAPPA_REF, floor_max=0.99 * top)
    r = read(certified(cert), SEQ, KAPPA_REF, floor_max=2.0 * top)
    assert np.array_equal(r.signal, free.signal) and r.plans[0][0].floor_max == 2.0 * top
    p = certified(top)
    with pytest.raises(wr.WeightsRefusal, match="^weights_floor_max_above_certificate:") as e:
        read(p, SEQ, KAPPA_REF, floor_max=2.0 * top)
    assert e.value.name == "weights_floor_max_above_certificate"
    with pytest.raises(wr.WeightsRefusal, match=r"^weights_certificate_limit_absent: .*\(fixture: certificate\.json "
                                                r"figures\.sd_limit: not stated \(value None\)\)$") as e:
        read(certified(None), SEQ, KAPPA_REF)
    assert e.value.name == "weights_certificate_limit_absent"
