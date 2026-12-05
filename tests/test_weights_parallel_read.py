"""The weighted reader's calculation chunks can run in spawned processes."""
import multiprocessing
import os
from concurrent.futures import Future
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_info

from dmipy_replay.replay import codec
from dmipy_replay.replay.weights import _parallel_read as parallel
from dmipy_replay.replay.weights import column as wc
from dmipy_replay.replay.weights import reader as wr
from dmipy_replay.replay.weights.read import WeightsColumn


WORKERS = "DMIPY_REPLAY_READ_WORKERS"
DATA = Path(__file__).parent / "data" / "weights"


def _header(n, n_segments, storage_size, rungs):
    rounding = dict(steps=[0.01], rho=[])
    return dict(n_walkers=n, n_objects=len(rungs), band_edges=list(range(n_segments + 1)),
                bands_per_segment=1, n_segments=n_segments, n_modes=1, u_max=0.2, length_m=2e-6,
                step_s=1.5e-6, chunk_walkers=storage_size, coin_bits=32, p_rel_error=1e-7, bounce_budget=6,
                stochastic_rounding=dict(seed=3), levels=dict(walker=rounding), sealed_objects=[],
                reference=dict(designs=[dict(walkers=[0, n], kind="walker", rungs=[rungs], fractions=[1.0])]))


def _stream(values, width):
    blob, offsets = codec.encode_chunks(np.asarray(values).reshape(-1, 1), 8, width)
    return 8, blob.tobytes(), offsets


def _walker_column(loads, *, storage_size=1, ng=None, rung=0.25):
    n = len(loads[0])
    header = _header(n, len(loads), storage_size, [rung])
    streams = {}
    for seg, q1 in enumerate(loads):
        streams["walker", seg, "q1"] = _stream(q1, storage_size)
        streams["walker", seg, "ng"] = _stream([0] * n if ng is None else ng, storage_size)
    return WeightsColumn(wc.Encoded(header, streams))


def _read(column, size, **kwargs):
    return column.read_horizons(np.full((column.n_bands, 1), 0.75), column.band_edges[1:] * column.step_s,
                                chunk_walkers=size, **kwargs)


def _assert_same(got, expected):
    for field in fields(expected):
        left, right = getattr(got, field.name), getattr(expected, field.name)
        if isinstance(right, np.ndarray):
            assert (left.dtype, left.shape) == (right.dtype, right.shape), field.name
            np.testing.assert_array_equal(left.ravel().view(np.uint8), right.ravel().view(np.uint8),
                                          err_msg=field.name)
        else:
            assert left == right, field.name


def test_all_returned_arrays_are_byte_identical(monkeypatch):
    # Three calculation chunks: [0:2], [2:4], [4:5], cut from two storage chunks.
    column = _walker_column([[1, 3, 4, 2, 7], [4, 2, 1, 6, 3]], storage_size=4)
    kwargs = dict(groups=[0, 1, 0, 1, -1], n_groups=3, walker_moments=True)
    monkeypatch.delenv(WORKERS, raising=False)
    serial = _read(column, 2, **kwargs)
    first = serial.v_walkers[0]
    chunk_sums = [np.sum(first[i:i + 2]) for i in range(0, len(first), 2)]
    # This fixture can distinguish the exact full-array mean from the planted reduction.
    assert (sum(chunk_sums) / len(first)).tobytes() != serial.v_raw[0].tobytes()
    for workers in ("1", "2", "4"):
        monkeypatch.setenv(WORKERS, workers)
        _assert_same(_read(column, 2, **kwargs), serial)


def test_pooled_variance_keeps_each_design_on_a_prefix(monkeypatch):
    encoded = wc.load(DATA / "mix_pooled.npz")
    column = WeightsColumn(encoded, n_held=5, walkers_shuffled=True)
    kwargs = dict(reference=encoded.header, groups=[0, 1, 0, 1, 0], n_groups=2, walker_moments=True)
    monkeypatch.setenv(WORKERS, "1")
    serial = _read(column, 2, **kwargs)
    monkeypatch.setenv(WORKERS, "2")
    _assert_same(_read(column, 2, **kwargs), serial)


_original_compute_chunk = parallel._compute_chunk


def _init_observed_worker(initializer, initargs, started, ready, reports):
    global _observation
    _observation = started, ready, reports
    initializer(*initargs)


def _observe_chunk(chunk):
    started, ready, reports = _observation
    with started.get_lock():
        started.value += 1
        if started.value >= 2:
            ready.set()
    if not ready.wait(15):
        raise RuntimeError("two different worker processes did not take tasks within 15 seconds")
    blas_threads = [item["num_threads"] for item in threadpool_info() if item["user_api"] == "blas"]
    reports.put((chunk.ng.item(), os.getpid(), multiprocessing.get_start_method(), blas_threads,
                 tuple(os.environ[key] for key in parallel._thread_env)))
    return _original_compute_chunk(chunk)


@pytest.mark.parametrize("workers", [2, 4])
def test_each_chunk_runs_once_in_a_single_blas_thread_worker(monkeypatch, workers):
    column = _walker_column([[1, 2, 3, 4, 5]], ng=list(range(5)))
    monkeypatch.setenv(WORKERS, str(workers))
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(key, "3")
    context = multiprocessing.get_context("spawn")
    started, ready = context.Value("i", 0), context.Event()
    executor = parallel.ProcessPoolExecutor
    reports_queue = context.Queue()

    def observed_pool(*args, initializer, initargs, **kwargs):
        return executor(*args, initializer=_init_observed_worker,
                        initargs=(initializer, initargs, started, ready, reports_queue), **kwargs)

    monkeypatch.setattr(parallel, "ProcessPoolExecutor", observed_pool)
    monkeypatch.setattr(parallel, "_compute_chunk", _observe_chunk)
    try:
        _read(column, 1)
        reports = [reports_queue.get_nowait() for _ in range(started.value)]
    finally:
        reports_queue.close()
        reports_queue.join_thread()
    assert sorted(index for index, *_ in reports) == list(range(5))
    assert 2 <= len({pid for _, pid, *_ in reports}) <= workers
    for _, pid, method, blas_threads, env in reports:
        assert pid != os.getpid()
        assert method == "spawn"
        assert blas_threads and all(threads == 1 for threads in blas_threads)
        assert env == ("1", "1", "1")
    assert os.environ["OPENBLAS_NUM_THREADS"] == os.environ["MKL_NUM_THREADS"] == "3"


def test_reversed_completion_uses_walker_offsets(monkeypatch):
    column = _walker_column([[1, 5]])
    monkeypatch.setenv(WORKERS, "1")
    expected = _read(column, 1, walker_moments=True)

    class ReverseExecutor:
        def __init__(self, *, max_workers, mp_context, initializer, initargs):
            assert max_workers == 2
            self.initializer, self.initargs = initializer, initargs
            self.first = None

        def __enter__(self):
            self.initializer(*self.initargs)
            return self

        def __exit__(self, *_):
            pass

        def submit(self, compute, chunk):
            if self.first is None:
                self.first = Future()
                self.first_chunk = chunk
                return self.first
            first, first_chunk = self.first, self.first_chunk

            class SecondFuture(Future):
                def result(self):
                    first.set_result(compute(first_chunk))
                    return super().result()

            second = SecondFuture()
            second.set_result(compute(chunk))
            return second

    monkeypatch.setattr(parallel, "_worker_state", None, raising=False)
    monkeypatch.setattr(parallel, "ProcessPoolExecutor", ReverseExecutor)
    monkeypatch.setenv(WORKERS, "2")
    _assert_same(_read(column, 1, walker_moments=True), expected)


def test_refusal_precedence_is_the_storage_size_retry(monkeypatch):
    # The first size-3 batch covers walkers 0:3, crossing the boundary at 2.
    # Walkers 1 and 2 have accepted crossings on an object with reference 0.
    # In storage chunk 2, count is zero but q1 has an unexpected payload.
    header = _header(7, 1, 2, [0.0, 0.25])
    header["levels"]["object"] = header["levels"]["walker"]
    streams = {("object", 0, "count"): _stream([0, 1, 1, 0, 0, 0, 1], 2)}
    for field, values in {"obj": [0, 0, 1], "ng": [1, 1, 0], "q1": [1, 1, 1, 1]}.items():
        bits, blob, offsets = _stream(values, 1)
        if field != "q1":
            offsets = offsets[[0, 1, 2, 2, 3]]
        streams["object", 0, field] = bits, blob, offsets
    encoded = wc.Encoded(header, streams)
    column = WeightsColumn(encoded)
    with pytest.raises(wc.CodecRefusal, match=r"^weights_codec_stream_mismatch: .*chunk 2 has no entry"):
        wc.decode_chunk(encoded, "object", [0], 2, 2)

    monkeypatch.setenv(WORKERS, "1")
    batches = wc._read_chunks(header, streams, "object", [0], 7, 3)
    _, first = next(batches)
    with pytest.raises(wr.WeightsRefusal, match=r"2 walkers' paths have zero density under every design"):
        wr.log_weight_column(first, header, np.full((1, 1), 0.75))
    with pytest.raises(wr.WeightsRefusal, match=r"1 walkers' paths have zero density under every design") as serial:
        _read(column, 3)
    for workers in ("2", "4"):
        monkeypatch.setenv(WORKERS, workers)
        with pytest.raises(wr.WeightsRefusal) as spawned:
            _read(column, 3)
        assert str(spawned.value) == str(serial.value)


@pytest.mark.parametrize("refused", [False, True])
def test_spawned_workers_are_joined(monkeypatch, refused):
    monkeypatch.setenv(WORKERS, "2")
    column = _walker_column([[1, 2]], ng=[1, 1], rung=0.0 if refused else 0.25)
    processes = []
    start = parallel._ReadProcess.start

    def record_start(process):
        start(process)
        processes.append(process)

    monkeypatch.setattr(parallel._ReadProcess, "start", record_start)
    if refused:
        with pytest.raises(wr.WeightsRefusal, match="^weights_reference_path_impossible:"):
            _read(column, 1)
    else:
        _read(column, 1)
    assert len(processes) == 2
    assert all(process.exitcode == 0 and not process.is_alive() for process in processes)


@pytest.mark.parametrize("value", ["0", "-1", "x", "2.5"])
def test_invalid_worker_count_precedes_read_setup(monkeypatch, value):
    monkeypatch.setenv(WORKERS, value)
    # Neither a column nor read inputs are required to validate the option.
    with pytest.raises(ValueError, match=r"^read_workers_invalid:"):
        WeightsColumn.read_horizons(None, None, None)
