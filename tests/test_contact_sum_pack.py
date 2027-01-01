"""Contact stored as a running sum, read through whole packs: a real pack re-encoded by the test encoder (old and new form
side by side), its views at another size and diffusivity, a read by address over a real HTTP server, and the pack's
own admission. The functions themselves are held in ``test_contact_sum``."""
import copy
import json
from hashlib import sha256

import numpy as np
import pytest

import dmipy_replay as dr
import contact_sum_packs as packs
from contact_sum_encoder import assemble, encode_entry
from test_remote import _serve, _spans
from dmipy_replay import read_rpk
from dmipy_replay.replay import contact_sum as cs
from dmipy_replay.replay.compression import local_time_at
from dmipy_replay.replay.container import write_safetensors
from dmipy_replay.replay.contact_sum import ContactRefused
from dmipy_replay.replay.remote import RemotePack
from dmipy_replay.replay.replay import ReplayPack, surface_logweight
from dmipy_replay.replay.study import Study

RHO_MAX = 2e-6
D = packs.D_WALK


@pytest.fixture(scope="module")
def forms():
    base = packs.subset()
    t, B = packs.derived_contact(base)
    return dict(base=base, t=t, B=B, new=packs.with_running_sum(base, t, B, rho_max=RHO_MAX),
                old=packs.with_bands(base, t, B, rho_max=RHO_MAX))


def _pgse(b=(1e9, 3e9)):
    return dr.pgse([[1, 0, 0], [0, 0, 1]], 0.006, 0.02, bvalues=list(b))


def _chan(pack):
    return pack.meta["compression"]["channels"]["boundary_local_time"]


# ---- a real pack, both forms of one contact, side by side --------------------------------------------------------

@pytest.mark.parametrize("rho", [5e-7, 2e-6])
def test_the_forms_of_one_contact_replay_alike_on_a_real_pack_and_the_wall_acts(forms, rho):
    seq = _pgse()
    free = np.asarray(forms["new"].replay(seq))
    tissue = dr.Tissue(rho2=rho)
    new, old = np.asarray(forms["new"].replay(seq, tissue=tissue)), np.asarray(forms["old"].replay(seq, tissue=tissue))
    assert (free - new).min() > 0.04 * (rho / RHO_MAX) and (new < free).all()           # the wall relaxes: a loss
    assert np.abs(new - old).max() < 1e-3                                              # and the two forms agree on it


def test_longitudinal_relaxivity_reads_the_complement_gate_of_a_running_sum(forms):
    seq = dr.pgste([[1, 0, 0]], 0.004, 0.02, bvalues=[1e9])
    t, t0 = dr.Tissue(rho2=1e-6, rho1=2e-6), dr.Tissue(rho2=1e-6)
    a, b = (np.asarray(forms[k].replay(seq, tissue=t)) for k in ("new", "old"))
    a0 = np.asarray(forms["new"].replay(seq, tissue=t0))
    assert np.abs(a - b).max() < 1e-3 and (a0 - a).min() > 1e-3                         # rho1 acts, through the same sum


@pytest.mark.parametrize("route", ["pgse", "pgse_aligned", "pgste_rho2", "pgste_rho1", "pgste_aligned_rho1"])
def test_primitives_and_replay_obey_each_gates_relaxivity_limits(forms, route):
    base, t, B = forms["base"], forms["t"], forms["B"]
    instants = [0.010, 0.050, packs.T]
    aligned = route in ("pgse_aligned", "pgste_aligned_rho1")
    if route.startswith("pgse"):
        seq = dr.pgse([[1, 0, 0]], 0.004, 0.012, bvalues=[0.0], TE=0.050 if aligned else 0.026)
    else:
        seq = dr.pgste([[1, 0, 0]], 0.004, 0.040, bvalues=[0.0], TE=0.070, n_t=1401)
    if route == "pgste_aligned_rho1":
        # Storage spans exactly [15, 55] ms. The transverse gate still changes at the 70 ms echo.
        instants = [0.015, 0.055, packs.T]
    wall_max = 2e-4
    columns = np.searchsorted(t, [0.0, *instants])
    arrays, chan = assemble([
        encode_entry(B[:, columns], 0.0049 * D / wall_max, faces=("cylinder.inside",), D=D, rho_max=wall_max),
    ], n_intervals=len(instants), instants_s=instants)
    meta = copy.deepcopy(forms["new"].meta)
    meta["compression"]["channels"]["boundary_local_time"] = chan
    # Isolate the per-entry promise from the separate pack-wide envelope.
    meta["replay_envelope"]["tissue"]["rho2_over_D_max"] = 2 * wall_max / D
    pack = ReplayPack({**base.arrays, **arrays}, meta, source=str(base.source))
    prim = pack.walker_primitives(seq)
    weak = 2e-6

    def tissue_at(rho):
        if route.endswith("rho1"):
            return dr.Tissue(rho2=weak, rho1=rho)
        return dr.Tissue(rho2=rho, rho1=weak if route == "pgste_rho2" else None)

    def study(tissue):
        return pack.study(Study([seq], tissues=[tissue]))[0]

    reference = pack.replay(seq, tissue=tissue_at(0.0))
    allowed = [weak, wall_max] if aligned else [weak]
    for rho in allowed:
        tissue = tissue_at(rho)
        expected = pack.replay(seq, tissue=tissue)
        assert np.min(reference - expected) > 1e-3
        np.testing.assert_allclose(prim.signal(tissue), expected, rtol=1e-12)
        np.testing.assert_allclose(study(tissue), expected, rtol=1e-12)
        for got, want in zip(prim.signals(tissue), pack.walker_signals(seq, tissue=tissue)):
            np.testing.assert_allclose(got, want, rtol=1e-12)

    refused = [(1.5 * wall_max, "contact_wall_above_promise")]
    if not aligned:
        refused.append((wall_max, "contact_between_instants"))
    for rho, name in refused:
        tissue = tissue_at(rho)
        with pytest.raises(ContactRefused, match=name):
            pack.replay(seq, tissue=tissue)
        for read in (prim.signal, prim.signals, prim.reduction_terms, study):
            with pytest.raises(ContactRefused, match=name):
                read(tissue)


def test_the_bloch_route_reads_each_entry_as_a_log_weight_too(forms):
    seq = _pgse((0.0, 1e9))
    tissue = dr.Tissue(rho2=2e-6)
    new, old = forms["new"].walkers(0, 100), forms["old"].walkers(0, 100)
    a = np.asarray(new.replay_bloch(seq, tissue=tissue))
    b = np.asarray(old.replay_bloch(seq, tissue=tissue))
    free = np.asarray(new.replay_bloch(seq))
    assert (free - a).min() > 0.04 and np.abs(a - b).max() < 1e-3


def test_the_plain_log_weight_of_a_real_pack_is_the_contact_of_its_own_trajectories(forms):
    pack, B = forms["new"], forms["B"]
    chan = dict(_chan(pack), T=packs.T)
    u = chan["entries"][0]["unit"]
    for rho in (5e-7, RHO_MAX):
        got = surface_logweight(pack.arrays, 0.0, chan, rho=rho)
        want = -(rho / D) * B[:, -1]
        assert np.abs(got - want).max() <= (rho / D) * u / 2 * (1 + 1e-9)                 # within half a unit
        assert (got <= 0).all()
    at = local_time_at(pack.arrays, chan, np.linspace(0, packs.T, 9), rho=RHO_MAX)
    assert (np.diff(at, axis=1) <= 0).all() and (at[:, 0] == 0).all()                       # a loss, growing


def test_contact_per_block_has_the_old_forms_convention_and_sum(forms):
    new, old = forms["new"].contact(), forms["old"].contact()
    assert new.shape == old.shape and (new[:, 0] == 0).all() and (new <= 0).all()           # a log-weight at rho2 / D = 1
    u = _chan(forms["new"])["entries"][0]["unit"]
    assert np.abs(new.sum(axis=1) - old.sum(axis=1)).max() < u                              # the same total, to a unit
    np.testing.assert_allclose(forms["new"].boundary_local_time, -forms["B"][:, -1], atol=u / 2 * (1 + 1e-9))


def test_walkers_read_alone_are_the_same_rows_of_the_whole_read(forms):
    pack = forms["new"]
    chan = dict(_chan(pack), T=packs.T)
    whole = surface_logweight(pack.arrays, 0.0, chan, rho=1e-6)
    part = pack.walkers(100, 140)
    np.testing.assert_array_equal(surface_logweight(part.arrays, 0.0, chan, rho=1e-6), whole[100:140])
    np.testing.assert_array_equal(local_time_at(pack.arrays, chan, [0.05, 0.1], walkers=slice(100, 140), rho=1e-6),
                                  local_time_at(pack.arrays, chan, [0.05, 0.1], rho=1e-6)[100:140])


# ---- views --------------------------------------------------------------------------------------------------------

def _hand(pack, rho, D_view, scale_B):
    """The log-weight of ``pack``'s window the long way: the integers decoded by hand from the packed bytes, one unit and
    one diffusivity of the view stated by the caller: ``-(rho / D_view) scale_B u n_J``."""
    chan = _chan(pack)
    en = chan["entries"][0]
    packed = np.asarray(pack.arrays["blt_growth_e0"])
    bits = np.unpackbits(packed, axis=1)[:, :chan["n_intervals"] * en["bits"]].reshape(packed.shape[0], chan["n_intervals"], en["bits"])
    g = (bits.astype(np.int64) * (1 << np.arange(en["bits"] - 1, -1, -1))).sum(axis=2)
    return -(rho / D_view) * scale_B * en["unit"] * g.sum(axis=1)


@pytest.mark.parametrize("s", [0.6, 1.7])
def test_the_size_view_keeps_the_time_and_moves_b_unit_rho_max_and_d(forms, s):
    pack = forms["new"]
    view = pack.at_length_scale(s)
    w, c = _chan(pack), _chan(view)
    e0, e1 = w["entries"][0], c["entries"][0]
    assert c["interval_s"] == w["interval_s"] and c["n_intervals"] == w["n_intervals"]    # the time is kept: no instant moves
    assert e1["unit"] == pytest.approx(s * e0["unit"], rel=1e-14)                          # u and B times s
    assert e1["rho_max"] == pytest.approx(s * e0["rho_max"], rel=1e-14)                     # rho_max times s^2 / s
    assert e1["D"] == pytest.approx(s * s * e0["D"], rel=1e-14)                              # D times s^2
    np.testing.assert_allclose(np.asarray(view.arrays["blt_start_e0"], np.float64),
                               s * np.asarray(pack.arrays["blt_start_e0"], np.float64), rtol=1e-12)
    np.testing.assert_array_equal(view.arrays["blt_growth_e0"], pack.arrays["blt_growth_e0"])      # integers: untouched
    # read the long way: the view's tissue rho' on the view's own contact (s B) and diffusivity (s^2 D)
    rho_view = 0.5 * s * RHO_MAX
    got = surface_logweight(view.arrays, 0.0, dict(c, T=packs.T), rho=rho_view)
    np.testing.assert_allclose(got, _hand(pack, rho_view, s * s * D, s), rtol=1e-12)
    # and it is this pack's read at rho' / s: the form's second similarity
    np.testing.assert_allclose(got, surface_logweight(pack.arrays, 0.0, dict(w, T=packs.T), rho=rho_view / s), rtol=1e-12)
    # the refusal compares pure numbers of the view: rho / rho_max with the view's own rho_max
    surface_logweight(view.arrays, 0.0, dict(c, T=packs.T), rho=0.999 * s * RHO_MAX)
    with pytest.raises(ContactRefused, match="contact_wall_above_promise"):
        surface_logweight(view.arrays, 0.0, dict(c, T=packs.T), rho=1.001 * s * RHO_MAX)
    # a view of a view is the product
    again = view.at_length_scale(1 / s)
    assert _chan(again)["entries"][0]["unit"] == pytest.approx(e0["unit"], rel=1e-12)


@pytest.mark.parametrize("s", [0.6, 1.7])
def test_the_size_view_scales_nonzero_running_sum_starts(forms, s):
    existing = forms["new"]
    start = (1 + np.arange(existing.n_walkers) % 5) * 2.0 ** -21
    arrays = {**existing.arrays, "blt_start_e0": start.astype(np.float32)}
    pack = ReplayPack(arrays, existing.meta, source=str(existing.source))
    view = pack.at_length_scale(s)
    np.testing.assert_allclose(view.arrays["blt_start_e0"], s * start, rtol=1e-12)
    rho = s * RHO_MAX / 2
    got = local_time_at(view.arrays, _chan(view), [0.0, packs.T], rho=rho)
    initial = -(rho / (s * s * D)) * s * start
    np.testing.assert_allclose(got[:, 0], initial, rtol=1e-12)
    np.testing.assert_allclose(got[:, 1], initial + _hand(pack, rho, s * s * D, s), rtol=1e-12)


@pytest.mark.parametrize("a", [0.5, 2.5])
def test_the_diffusivity_view_divides_every_instant_and_keeps_b_and_the_unit(forms, a):
    pack = forms["new"]
    view = pack.at_diffusivity(a * D)
    w, c = _chan(pack), _chan(view)
    e0, e1 = w["entries"][0], c["entries"][0]
    assert c["interval_s"] == pytest.approx(w["interval_s"] / a, rel=1e-14)
    assert e1["unit"] == e0["unit"]
    assert e1["rho_max"] == pytest.approx(a * e0["rho_max"], rel=1e-14) and e1["D"] == pytest.approx(a * e0["D"], rel=1e-14)
    np.testing.assert_array_equal(view.arrays["blt_start_e0"], pack.arrays["blt_start_e0"])
    rho_view = 0.7 * a * RHO_MAX
    got = surface_logweight(view.arrays, 0.0, dict(c, T=packs.T / a), rho=rho_view)
    np.testing.assert_allclose(got, _hand(pack, rho_view, a * D, 1.0), rtol=1e-12)
    with pytest.raises(ContactRefused, match="contact_wall_above_promise"):
        surface_logweight(view.arrays, 0.0, dict(c, T=packs.T / a), rho=1.001 * a * RHO_MAX)
    # a gate read in the view's time lands where it lands in the walk's: the pure relaxation of an acquisition of
    # duration tau in the view is the walk's of a tau at rho / a
    flat = dr.pgse([[1, 0, 0]], 0.006, 0.02, bvalues=[0.0])
    slow = dr.pgse([[1, 0, 0]], 0.006 * a, 0.02 * a, bvalues=[0.0])
    for rho in (0.2 * a * RHO_MAX, 0.9 * a * RHO_MAX):
        v = np.asarray(view.replay(flat, tissue=dr.Tissue(rho2=rho)))
        w_ = np.asarray(pack.replay(slow, tissue=dr.Tissue(rho2=rho / a)))
        np.testing.assert_allclose(v, w_, rtol=1e-6)
        assert np.asarray(pack.replay(slow)).item() - w_.item() > 1e-3


def test_a_size_view_of_the_pack_gives_the_relaxation_of_the_scaled_wall_on_the_unscaled_replay(forms):
    # the contact tier of the view at s: rho2 / s of the pack, read at the same instants (the time is kept)
    pack, s = forms["new"], 1.4
    flat = dr.pgse([[1, 0, 0]], 0.006, 0.02, bvalues=[0.0])
    v = np.asarray(pack.at_length_scale(s).replay(flat, tissue=dr.Tissue(rho2=1.2e-6)))
    w = np.asarray(pack.replay(flat, tissue=dr.Tissue(rho2=1.2e-6 / s)))
    np.testing.assert_allclose(v, w, rtol=1e-6)


# ---- the admission of a pack ---------------------------------------------------------------------------------------

def _written(pack, tmp_path, name="pack.rpk", meta=None, extra=None):
    arrays = {k: np.asarray(v) for k, v in pack.arrays.items()}
    arrays.update(extra or {})
    write_safetensors(tmp_path / name, arrays, {"rpk": json.dumps(meta or pack.meta)})
    return tmp_path / name


def test_a_file_of_the_running_sum_opens_and_reads_as_the_pack_in_memory(forms, tmp_path):
    path = _written(forms["new"], tmp_path)
    opened = read_rpk(path, allow_uncertified=True)
    seq, tissue = _pgse(), dr.Tissue(rho2=1e-6)
    np.testing.assert_array_equal(np.asarray(opened.replay(seq, tissue=tissue)), np.asarray(forms["new"].replay(seq, tissue=tissue)))


def test_a_file_that_carries_both_forms_is_refused_at_open(forms, tmp_path):
    extra = {k: np.asarray(v) for k, v in forms["old"].arrays.items() if k.startswith("blt_")}
    path = _written(forms["new"], tmp_path, extra=extra)
    with pytest.raises(ValueError, match="contact_two_forms"):
        read_rpk(path, allow_uncertified=True)


@pytest.mark.parametrize("edit, name", [
    (lambda ch: ch.update(mode="contact_runs"), "contact_mode_unknown"),
    (lambda ch: ch.update(n_intervals=ch["n_intervals"] + 5), "contact_header_mismatch"),
    (lambda ch: ch["entries"][0].update(bits=ch["entries"][0]["bits"] + 1 + 7), "contact_header_mismatch"),
    (lambda ch: ch.update(instants_s=[1.0]), "contact_instants"),
])
def test_a_header_that_does_not_fit_the_tensors_is_refused_when_the_pack_is_read(forms, tmp_path, edit, name):
    meta = copy.deepcopy(forms["new"].meta)
    edit(meta["compression"]["channels"]["boundary_local_time"])
    path = _written(forms["new"], tmp_path, meta=meta)
    with pytest.raises(ValueError, match=name):
        read_rpk(path, allow_uncertified=True)


def test_a_wall_that_lets_water_through_is_refused_when_the_pack_is_read(forms, tmp_path):
    meta = copy.deepcopy(forms["new"].meta)
    meta["substrate"]["walls"][0]["permeability"] = dict(in_to_out=1e-6, out_to_in=1e-6)
    with pytest.raises(ValueError, match="contact_wall_not_closed"):
        read_rpk(_written(forms["new"], tmp_path, meta=meta), allow_uncertified=True)


def test_the_binding_read_takes_sine_bands_only(forms):
    with pytest.raises(ValueError, match="binding_contact_absent: the contact is stored without sine bands"):
        forms["new"]._binding_contact_band((forms["new"], 0.0, packs.T))
    assert forms["old"]._binding_contact_band((forms["old"], 0.0, packs.T)) > 0


def test_a_study_weighing_every_entry_by_the_walks_d_refuses_an_entry_of_another_d(forms):
    chan = _chan(forms["new"])
    cs.require_walk_diffusivity(chan, D)
    with pytest.raises(ContactRefused, match="contact_entry_diffusivity"):
        cs.require_walk_diffusivity(chan, 2 * D)
    cs.require_walk_diffusivity(dict(mode="bridge_dst"), 2 * D)
    meta = copy.deepcopy(forms["new"].meta)
    meta["compression"]["channels"]["boundary_local_time"]["entries"][0]["D"] = 2 * D
    with pytest.raises(ContactRefused, match="contact_entry_diffusivity"):
        ReplayPack(forms["new"].arrays, meta, source="another water").walker_primitives(_pgse())


# ---- a read by address over a real HTTP server ---------------------------------------------------------------------

def test_a_read_by_address_equals_the_local_one_to_the_bit_whole_and_for_some_molecules(forms, tmp_path):
    path = _written(forms["new"], tmp_path)
    data = path.read_bytes()
    local = read_rpk(path, allow_uncertified=True)
    seq, tissue = _pgse(), dr.Tissue(rho2=1.2e-6)
    with _serve(data) as (url, srv):
        remote = RemotePack("hf://owner/contact/pack.rpk", url=url, revision="rev0", allow_uncertified=True)
        asked = len(srv.asked)
        S = remote.replay(seq, tissue=tissue)
        np.testing.assert_array_equal(np.asarray(S), np.asarray(local.replay(seq, tissue=tissue)))      # whole
        assert len(srv.asked) > asked
        rows = slice(100, 140)                                        # some molecules only, decoded to the same log-weights
        part = {n: np.asarray(local.arrays[n])[rows] for n in ("blt_growth_e0", "blt_start_e0")}
        chan = dict(_chan(local), T=packs.T)
        np.testing.assert_array_equal(surface_logweight(part, 0.0, chan, rho=1.2e-6),
                                      surface_logweight(local.arrays, 0.0, chan, rho=1.2e-6)[rows])
        np.testing.assert_array_equal(local_time_at(part, chan, [0.03, 0.09], rho=1.2e-6),
                                      local_time_at(local.arrays, chan, [0.03, 0.09], rho=1.2e-6)[rows])
        assert remote.meta["compression"]["channels"]["boundary_local_time"] == _chan(local)
    contact = [_spans(data)[n] for n in ("blt_growth_e0", "blt_start_e0")]
    with _serve(data) as (url, srv):                                  # the contact is asked for only when the tissue has a wall
        remote = RemotePack("hf://owner/contact/pack.rpk", url=url, revision="rev1", allow_uncertified=True)
        for read, asked in ((dict(), False), (dict(tissue=tissue), True)):
            del srv.asked[:]
            remote.replay(seq, **read)
            assert [any(a <= first and last <= b for a, b in srv.asked) for first, last in contact] == [asked] * 2


D_ONE = 2e-9


@pytest.fixture(scope="module")
def two_windows():
    """A pack of two windows of 0.5 ms, instants at 0.125, 0.25 and 0.5 ms, that promises a strong wall under an envelope wide enough
    for square pulses (``data/contact_sum/make_two_windows.py``)."""
    stored = read_rpk(packs.DATA / "two_windows.rpk", allow_uncertified=True)
    meta = copy.deepcopy(stored.meta)
    for entry in meta["compression"]["channels"]["boundary_local_time"]["entries"]:
        entry["rho_max"] = 1e-3
    return ReplayPack(stored.arrays, meta, source="two windows")


def _refused_alike(pack, seq, rho):
    tissue, primitives = dr.Tissue(rho2=rho), pack.walker_primitives(seq)
    for read in (lambda: pack.replay(seq, tissue=tissue), lambda: primitives.signal(tissue=tissue)):
        with pytest.raises(ContactRefused, match="contact_between_instants"):
            read()


@pytest.mark.parametrize("TE, units", [(5e-4, (64, 12, 0)), (7.5e-4, (96, 12, 0))])
def test_an_echo_at_an_instant_of_either_window_reads_the_sums_by_hand(two_windows, TE, units):
    seq = dr.pgse([[1, 0, 0]], 2e-5, 1.5e-4, bvalues=[1e2], TE=TE, slew_rate=np.inf)
    unit = _chan(two_windows)["entries"][0]["unit"]
    by_hand = np.exp(-8e-4 / D_ONE * unit * np.array(units)).mean()
    for S in (two_windows.replay(seq, tissue=dr.Tissue(rho2=8e-4)),
              two_windows.walker_primitives(seq).signal(tissue=dr.Tissue(rho2=8e-4))):
        np.testing.assert_allclose(np.asarray(S), by_hand, rtol=1e-4)
    _refused_alike(two_windows, dr.pgse([[1, 0, 0]], 2e-5, 1.5e-4, bvalues=[1e2], TE=TE + 5e-5, slew_rate=np.inf), 1e-3)


def test_the_first_windows_limit_holds_when_the_read_ends_in_the_second(two_windows):
    """Stored at 0.3 ms and recalled at 0.7 ms: the gate cuts an interval of 0.25 ms in the first window (a wall up to
    2.8e-4 m/s) and one of 0.125 ms in the second (up to 4e-4). A wall between the two is refused for the first alone."""
    seq = dr.pgste([[1, 0, 0]], 2e-5, 4e-4, bvalues=[1e2], TE=1e-3, n_t=1001, slew_rate=np.inf)
    _refused_alike(two_windows, seq, 3.5e-4)
    weak = dr.Tissue(rho2=2.5e-4)
    np.testing.assert_allclose(two_windows.walker_primitives(seq).signal(tissue=weak), two_windows.replay(seq, tissue=weak),
                               rtol=1e-12)
