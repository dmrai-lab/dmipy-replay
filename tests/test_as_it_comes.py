"""A replay from the first molecules on: the portions add up to the whole, of a pack in memory and of a file fetched by range, and no more is fetched than the error needs."""
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay import as_it_comes, codec, container
from dmipy_replay.replay.remote import RemotePack

from test_echo_times_together import TILTED, echo
from test_remote import _serve

DATA = Path(__file__).parent / "data"


def load(name):
    return dr.read_rpk(DATA / f"{name}.rpk", allow_uncertified=True)


def remote(url):
    return RemotePack("hf://owner/plan/pack.rpk", url=url, revision="rev0", allow_uncertified=True)


CASES = {
    "field": ("field", lambda: dr.Protocol([echo(3e-3, True), echo(5e-3, False, 0.01)]), dict(tissue=dr.Tissue(chi_iso=7e-8, chi_aniso=-3e-8, rho2=1e-6), scanner=3.0,
                                                                                             orientation=TILTED)),
    "one water of it": ("field", lambda: echo(5e-3, False, 0.01), dict(tissue=dr.Tissue(chi_iso=7e-8, T2=dict(extra=0.05, intra=0.03, myelin=0.01)), scanner=3.0, compartment=1)),
    "by symmetry": ("cylinder", lambda: dr.pgse([[1, 0, 0], [0, 1, 0]], 3e-3, 2e-2, gradient_strengths=[0.1, 0.3], slew_rate=200.0), {}),
    "two windows": ("host_dither/cell_plain", lambda: echo(4.5e-4, False), dict(
        tissue=dr.Tissue(chi_iso=7e-7, T2=dict(extra=2e-3, intra_sealed=1e-3, myelin=3e-4, intra_exchanging=1e-3)), scanner=7.0, orientation=TILTED)),
    "water that changes sides": ("slab_exchange", lambda: echo(3e-2, False), dict(tissue=dr.Tissue(T2=dict(extra=0.05, intra=0.01)))),
}


@pytest.mark.parametrize("fetched", [False, True], ids=["in memory", "fetched"])
@pytest.mark.parametrize("case", CASES)
def test_the_last_answer_is_that_of_the_whole_walk(case, fetched, monkeypatch):
    name, sequence, read = CASES[case]
    whole, sequence = load(name), sequence()
    portion = whole.n_walkers // 3 + 1
    monkeypatch.setattr(as_it_comes, "PORTION", portion)
    want = whole.replay(sequence, complex_signal=True, **read)
    with _serve((DATA / f"{name}.rpk").read_bytes()) as (url, _), warnings.catch_warnings():
        warnings.simplefilter("ignore", as_it_comes.MoleculesInOrder)           # the small tissue of the tests, the next test
        got = list((remote(url) if fetched else whole).replay_as_it_comes(sequence, complex_signal=True, **read))
    assert [one.so_far.walkers for one in got] == [portion, 2 * portion, whole.n_walkers] and got[-1].so_far.of == whole.n_walkers
    np.testing.assert_allclose(got[-1], want, rtol=0, atol=1e-5 if "rho2" in str(read.get("tissue")) and read["tissue"].rho2 else 1e-12)      # the contact's rounding is reckoned by portions
    np.testing.assert_allclose(got[-1].se, want.se, rtol=0.1)
    first = whole.walkers(0, portion).replay(sequence, complex_signal=True, **read)
    np.testing.assert_allclose(got[0], first, rtol=1e-12)
    np.testing.assert_allclose(got[0].se, first.se, rtol=1e-12)
    assert got[-1].estimator == want.estimator and (got[-1].so_far.in_order or np.all(np.abs(got[0] - want) < 5 * got[0].se))


def test_a_walk_whose_molecules_lie_in_an_order_says_so_and_is_read_to_its_end(monkeypatch):
    """The molecules of the small test tissue lie pool by pool and axon by axon. No walk we looked at does, but a reader cannot know."""
    monkeypatch.setattr(as_it_comes, "PORTION", 50)
    name, sequence, read = CASES["one water of it"]
    with pytest.warns(as_it_comes.MoleculesInOrder) as said:
        got = list(load(name).replay_as_it_comes(sequence(), error=1e9, **read))
    assert len(said) == 1 and said[0].filename == __file__ and [one.so_far.in_order for one in got] == [False, True, True]


@pytest.mark.parametrize("coded", codec.CODECS)
def test_streams_stored_in_pieces_are_fetched_piece_by_piece(coded, tmp_path):
    """The walkers of a coded stream lie in pieces of a power of two, and a portion is one of them."""
    if coded == codec.ZSTD_CODEC and codec._zstd_module() is None:
        pytest.skip("zstandard is not installed")
    arrays, header = container.read_safetensors(DATA / "field.rpk")
    arrays, meta = codec.encode_ranges(dict(arrays), json.loads(header["rpk"]), codec=coded, chunk_walkers=64)
    container.write_safetensors(tmp_path / "coded.rpk", arrays, {"rpk": json.dumps(meta)})
    _, sequence, read = CASES["field"]
    with _serve((tmp_path / "coded.rpk").read_bytes()) as (url, _), warnings.catch_warnings():
        warnings.simplefilter("ignore", as_it_comes.MoleculesInOrder)
        got = list(remote(url).replay_as_it_comes(sequence(), complex_signal=True, **read))
        np.testing.assert_array_equal(remote(url).replay(echo(3e-3, True), **read), load("field").replay(echo(3e-3, True), **read))
    assert [one.so_far.walkers for one in got] == [64, 128, 150]
    for one in got:
        np.testing.assert_allclose(one, load("field").walkers(0, one.so_far.walkers).replay(sequence(), complex_signal=True, **read), rtol=0, atol=1e-5)


def test_no_more_is_fetched_than_the_error_asks_for(monkeypatch):
    monkeypatch.setattr(as_it_comes, "PORTION", 200)
    sequence, data = dr.pgse([[1, 0, 0]], 3e-3, 2e-2, gradient_strengths=[0.3], slew_rate=200.0), (DATA / "cylinder.rpk").read_bytes()
    with _serve(data) as (url, asked):
        pack = remote(url)
        answers = list(pack.replay_as_it_comes(sequence))
        errors = [one.se[0] for one in answers]
        assert len(answers) == 10 and errors[-1] < errors[2] < errors[0]
        again = remote(url)
        few = list(again.replay_as_it_comes(sequence, error=errors[2]))
        assert len(list(remote(url).replay_as_it_comes(sequence, error=1.0))) == 2           # one portion cannot tell whether its error is small by chance
    assert len(few) == 3 and few[-1].se[0] <= errors[2]
    assert 0 < answers[0].so_far.seconds < answers[-1].so_far.seconds < 60
    assert few[-1].so_far.bytes_fetched < 0.6 * answers[-1].so_far.bytes_fetched
    assert [one.so_far.bytes_fetched for one in answers] == sorted(one.so_far.bytes_fetched for one in answers)
    assert "not the digest of the whole file" in few[-1].so_far.checked and "rev0" in few[-1].so_far.checked


def test_what_it_refuses_it_refuses_before_the_walk_is_fetched():
    with pytest.raises(ValueError, match="as_it_comes_error"):
        next(load("cylinder").replay_as_it_comes(echo(3e-3, True), error=0.0))
    with pytest.raises(ValueError, match="as_it_comes_compartment"):
        load("field").replay_as_it_comes(echo(3e-3, True), compartment=np.ones(150, bool))
    with pytest.raises(ValueError, match="no walkers|no walker"):
        list(load("field").replay_as_it_comes(echo(3e-3, True), compartment=77))


def test_a_class_walk_is_held_to_its_class_by_reference_as_in_memory(monkeypatch):
    """A walk of today's form, its limits stated per axis: read by reference it gives the same numbers, and a gradient beyond the limits the same refusal, with nothing fetched."""
    path = DATA / "contact_sum" / "cylinder_subset.rpk"
    whole = dr.read_rpk(path, allow_uncertified=True)
    monkeypatch.setattr(as_it_comes, "PORTION", 250)
    def pair(strength):
        return dr.pgse([[1, 0, 0]], 2e-3, 1e-2, gradient_strengths=[strength], slew_rate=500.0)
    with _serve(path.read_bytes()) as (url, _):
        pack = remote(url)
        np.testing.assert_array_equal(pack.replay(pair(0.4)), whole.replay(pair(0.4)))
        np.testing.assert_allclose(list(remote(url).replay_as_it_comes(pair(0.4)))[-1], whole.replay(pair(0.4)), rtol=1e-12)
        strong = remote(url)
        header = strong.bytes_fetched
        for read in (strong.replay, strong.plan, lambda one: list(strong.replay_as_it_comes(one)), whole.replay):
            with pytest.raises(ValueError, match="G1 amplitude"):
                read(pair(0.6))
        assert strong.bytes_fetched == header
