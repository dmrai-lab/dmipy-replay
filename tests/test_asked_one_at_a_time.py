"""The notice that a pack is asked one waveform at a time, the tally, and the stack the notice recommends."""
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.replay import asked, decoded
from dmipy_replay.replay.study import Acquisition

DATA = Path(__file__).parent / "data"


@pytest.fixture
def pack():
    return dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)


def pairs(n, turn=0.0):
    angles = turn + np.linspace(0, np.pi, n, endpoint=False)
    return dr.pgse(np.column_stack((np.cos(angles), np.sin(angles), 0 * angles)), 3e-3, 2e-2, gradient_strengths=np.linspace(0.01, 0.03, n), slew_rate=200.0)


def one_by_one(pack, sequence, **kw):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        signals = [pack.replay(sequence.select([row]), **kw)[0] for row in range(sequence.n_meas)]
    return np.array(signals), [w for w in seen if issubclass(w.category, asked.OneAtATime)]


def test_the_notice_comes_once_and_its_call_gives_the_same(pack, monkeypatch):
    monkeypatch.setattr(asked, "SECONDS", 0.0)
    sequence = pairs(20)
    signals, said = one_by_one(pack, sequence, tissue=dr.Tissue(rho2=1e-6))
    assert len(said) == 1 and said[0].filename == __file__
    text = str(said[0].message)
    assert "asked for 8 waveforms" in text and "pack.replay(ScannerSequence.stack(sequences), tissue=...)" in text
    stacked = pack.replay(dr.ScannerSequence.stack([sequence.select([row]) for row in range(20)]), tissue=dr.Tissue(rho2=1e-6))
    np.testing.assert_allclose(stacked, signals, rtol=1e-12)
    assert not one_by_one(pack, pairs(20, 0.1))[1]                              # once for a pack, whatever it is asked next


def test_what_is_no_loop_over_waveforms_is_left_in_peace(pack, monkeypatch):
    monkeypatch.setattr(asked, "SECONDS", 0.0)
    sequence = pairs(7)
    assert not one_by_one(pack, sequence)[1]                                    # seven
    with warnings.catch_warnings():
        warnings.simplefilter("error", asked.OneAtATime)
        for _ in range(12):
            pack.replay(sequence)                                               # stacks
        for number in range(12):
            pack.replay(sequence.select([number % 7]), tissue=dr.Tissue(rho2=1e-7 * (1 + number)))      # another waveform at another wall each time
        for _ in range(12):
            pack.replay(sequence.select([0]))                                   # the same question again
    assert len(pack._one_at_a_time) <= asked._SETTINGS


def test_calls_that_take_no_time_are_not_worth_a_word(pack, monkeypatch):
    monkeypatch.setattr(asked, "SECONDS", 1e9)
    assert not one_by_one(pack, pairs(20))[1]


def test_the_notice_knows_the_walker_signals_and_counts_a_read_within_a_read_once(pack, monkeypatch):
    monkeypatch.setattr(asked, "SECONDS", 0.0)
    sequence = pairs(8)
    with pytest.warns(asked.OneAtATime, match="walker_signals was asked for 8 waveforms"):
        for row in range(8):
            pack.walker_signals(sequence.select([row]))
    monkeypatch.setenv(asked.TALLY, "1")
    monkeypatch.setattr(asked, "_tallies", [])
    monkeypatch.setattr(asked.atexit, "register", lambda _: None)
    other = dr.read_rpk(DATA / "sphere.rpk", allow_uncertified=True)
    other.replay(dr.Protocol([pairs(3), pairs(2)]))
    one, = map(json.loads, asked.tally_lines())
    assert (one["calls"], one["calls_for_one"], one["waveforms"]) == (1, 0, 5)


def test_a_read_that_is_refused_leaves_the_count_open_for_the_next(pack, monkeypatch):
    monkeypatch.setattr(asked, "SECONDS", 0.0)
    with pytest.raises(ValueError, match="estimator"):
        pack.replay(pairs(1), estimator="none such")
    assert len(one_by_one(pack, pairs(8))[1]) == 1


def test_the_tally_is_written_when_the_program_ends(tmp_path):
    out = tmp_path / "tally.jsonl"
    code = ("import dmipy_replay as dr\n"
            f"p = dr.read_rpk({str(DATA / 'cylinder.rpk')!r}, allow_uncertified=True)\n"
            "s = dr.pgse([[1, 0, 0], [0, 1, 0]], 3e-3, 2e-2, gradient_strengths=[0.03, 0.03], slew_rate=200.0)\n"
            "p.replay(s); p.replay(s.select([0])); p.replay(s.select([1]))\n")
    for where in (str(out), None):                                                # the second time nobody asks, and nothing is added
        env = {k: v for k, v in os.environ.items() if k != asked.TALLY} | ({asked.TALLY: where} if where else {})
        subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        assert len(out.read_text().splitlines()) == 1
    one = json.loads(out.read_text())
    assert (one["calls"], one["calls_for_one"], one["waveforms"], one["times_unpacked"]) == (3, 2, 4, 1.0)          # unpacked once and held
    assert one["bytes_unpacked"] > 0 and one["bytes_read"] > 0 and one["seconds"] > 0


def test_one_waveform_at_many_tissues_is_read_from_its_primitives(pack, monkeypatch):
    monkeypatch.setattr(asked, "SECONDS", 0.0)
    sequence, tissues = pairs(1), [dr.Tissue(rho2=1e-7 * (1 + number)) for number in range(12)]
    with pytest.warns(asked.OneAtATime, match="one waveform at 8 tissues or fields") as said:
        signals = [pack.replay(sequence, tissue=tissue, estimator="naive")[0] for tissue in tissues]
    assert len(said) == 1 and said[0].filename == __file__ and "pack.walker_primitives(Acquisition(sequence))" in str(said[0].message)
    read = pack.walker_primitives(Acquisition(sequence))
    assert [read.signal(tissue, None)[0] for tissue in tissues] == signals
    other = dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", asked.OneAtATime)
        best = [other.replay(sequence, tissue=tissue) for tissue in tissues]    # by the cylinder's symmetry, which the primitives do not use
    assert best[0].estimator != "naive" and best[0][0] != signals[0]


def test_a_walk_that_does_not_fit_says_so_when_it_is_unpacked_again(pack, monkeypatch):
    sequence, before = pairs(2), dict(decoded.unpacked)
    pack.decode_budget = 1000
    with warnings.catch_warnings():
        warnings.simplefilter("error", decoded.UnpackedAgain)
        first = pack.replay(sequence)                                           # once is no waste
    with pytest.warns(decoded.UnpackedAgain, match="are allowed") as said:
        for _ in range(3):
            np.testing.assert_array_equal(pack.replay(sequence), first)
    assert len(said) == 1 and said[0].filename == __file__ and "pack.walkers" in str(said[0].message)
    made, new = (decoded.unpacked[name] - before[name] for name in ("all", "first"))
    assert made == 4 * new > 0


def test_the_machine_decides_how_much_is_held(pack, monkeypatch):
    monkeypatch.setattr(decoded, "DECODE_BUDGET_BYTES", 1000)
    monkeypatch.setattr(decoded, "_caches", type(decoded._caches)())            # a pack of another test may live on
    sequence = pairs(1)
    monkeypatch.setattr(decoded, "free_memory", lambda: 10**9)
    pack.replay(sequence)
    held = pack.decoded_bytes
    assert held > 1000 and pack.decode_budget == (10**9 + held) // 2
    pack.release_decoded()
    for free in (held - 1, None):                                               # as much again must stay free, and a system that does not tell gets the small share
        monkeypatch.setattr(decoded, "free_memory", lambda free=free: free)
        pack.replay(sequence)
        assert pack.decoded_bytes < held
        pack.release_decoded()
    assert pack.decode_budget == 1000
    pack.decode_budget = 10 * held
    pack.replay(sequence)
    assert pack.decoded_bytes == held and pack.decode_budget == 10 * held
    pack.decode_budget = None
    assert pack.decode_budget == 1000


def test_many_packs_share_what_the_machine_has_free(monkeypatch):
    """A machine of ten packs' worth of memory and no more: it is never more than half full, and what a closed pack held is free again."""
    monkeypatch.setattr(decoded, "DECODE_BUDGET_BYTES", 1000)
    monkeypatch.setattr(decoded, "_caches", type(decoded._caches)())
    sequence, packs = pairs(1), []

    def taken():
        return sum(cache.nbytes for cache in decoded._caches)
    monkeypatch.setattr(decoded, "free_memory", lambda: 10**12)
    first = dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)
    first.replay(sequence)
    size = taken()
    monkeypatch.setattr(decoded, "free_memory", lambda: 10 * size - taken())
    for _ in range(12):
        packs.append(dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True))
        packs[-1].replay(sequence)
    # what is being held is in memory before it is counted: here it is not, so one pack less than half would do
    assert 4 * size <= taken() <= 5 * size
    assert packs[0].decoded_bytes == size and packs[-1].decoded_bytes < size and packs[-1].decode_budget <= size
    del packs[:2]
    late = dr.read_rpk(DATA / "cylinder.rpk", allow_uncertified=True)
    late.replay(sequence)
    assert late.decoded_bytes == size


def test_the_first_part_of_a_longer_read_is_not_counted_as_unpacked_twice():
    stored, before = {"x": np.zeros(3)}, dict(decoded.unpacked)
    held, tight = decoded.DecodedCache(), decoded.DecodedCache(budget=0)
    for cache in (held, tight):
        for n in (4, 10):
            cache.get_prefix("k", "s", stored, n, lambda lo, hi: np.zeros(hi - lo), axis=0)
    made, new = (decoded.unpacked[name] - before[name] for name in ("all", "first"))
    assert (made, new) == (8 * (10 + 14), 8 * (10 + 10))


def test_what_is_free_is_what_the_job_may_take(tmp_path):
    (tmp_path / "memory.max").write_text("max\n")
    assert decoded._left_in(tmp_path, 77) == 77 == decoded._left_in(tmp_path / "none", 77)
    (tmp_path / "memory.max").write_text("5000\n")
    (tmp_path / "memory.current").write_text("3000\n")
    (tmp_path / "memory.stat").write_text("anon 2000\ninactive_file 400\nactive_file 600\n")
    assert decoded._left_in(tmp_path, 77) == 2400
    free = decoded.free_memory()
    assert free is None or free > 0


def test_a_stack_puts_together_what_select_takes_apart():
    whole = pairs(5)
    again = dr.ScannerSequence.stack([whole.select([row]) for row in range(5)])
    np.testing.assert_array_equal(again.G, whole.G)
    np.testing.assert_array_equal(again.encoding.bvalues, whole.encoding.bvalues)
    np.testing.assert_array_equal(again.encoding.gradient_directions, whole.encoding.gradient_directions)
    assert again.rf == whole.rf and again.readout == whole.readout and again.dt == whole.dt and again.family == whole.family
    mixed = dr.ScannerSequence.stack([whole.with_background_gradient([0.001, 0, 0]), whole.select([0, 1])])
    assert mixed.n_meas == 7 and np.array(mixed.background_gradient)[:, 0].tolist() == pytest.approx([0.001] * 5 + [0.0] * 2)
    plain = dr.ScannerSequence(G=whole.G, dt=whole.dt, rf=whole.rf, readout=whole.readout)
    assert dr.ScannerSequence.stack([plain]).n_meas == 5


def test_a_stack_refuses_by_name_what_does_not_belong_together():
    one, G = pairs(1), np.zeros((1, 101, 3))
    plain = dr.ScannerSequence(G=G, dt=1e-5)
    with pytest.raises(ValueError, match="no sequence"):
        dr.ScannerSequence.stack([])
    with pytest.raises(ValueError, match="read as a Protocol"):
        dr.ScannerSequence.stack([plain, dr.ScannerSequence(G=np.zeros((1, 90, 3)), dt=1e-5)])
    with pytest.raises(ValueError, match="read as a Protocol"):
        dr.ScannerSequence.stack([plain, dr.ScannerSequence(G=G, dt=2e-5)])
    with pytest.raises(ValueError, match="differs from the first in rf"):
        dr.ScannerSequence.stack([plain, dr.ScannerSequence(G=G, dt=1e-5, rf=one.rf)])
    with pytest.raises(ValueError, match="differs from the first in scanner"):
        dr.ScannerSequence.stack([plain, dr.ScannerSequence(G=G, dt=1e-5, scanner="another")])
    with pytest.raises(ValueError, match="carries concomitant"):
        dr.ScannerSequence.stack([one, one.with_concomitant([0.01, 0, 0.02], 3.0)])
