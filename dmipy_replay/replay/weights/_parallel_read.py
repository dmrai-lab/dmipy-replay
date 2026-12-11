"""Compute weighted walker chunks in a spawned pool."""
import multiprocessing
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import copy
from threading import Lock

import numpy as np

from . import column as col_mod


_spawn = multiprocessing.get_context("spawn")
_start_lock = Lock()
_thread_env = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


class _ReadProcess(_spawn.Process):
    def start(self):
        # A spawned process can import NumPy while importing __main__, before
        # the pool initializer. Set the environment at launch and restore it
        # before the coordinator resumes work.
        with _start_lock:
            original = {key: os.environ.get(key) for key in _thread_env}
            try:
                os.environ.update(dict.fromkeys(_thread_env, "1"))
                super().start()
            finally:
                for key, value in original.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value


class _ReadContext(type(_spawn)):
    Process = _ReadProcess


def _init_worker(terms, table, v, variance_field, horizon_segments, errors):
    global _worker_state
    _worker_state = terms, table, v, variance_field, horizon_segments
    np.seterr(**errors)


def _compute_chunk(chunk, stored_log=None):
    terms, table, v, variance_field, horizon_segments = _worker_state
    ends = [int(np.searchsorted(chunk.seg, seg, side="right")) for seg in horizon_segments]
    kt = col_mod.table_at(chunk, table)
    weights = terms.log_weight_horizons(chunk, kt, ends, stored_log=stored_log)
    if v is None:
        return weights, None
    shape = getattr(v, variance_field).shape[:-1]
    variance = np.empty((*shape, chunk.n_walkers))
    setattr(v, variance_field, variance)
    for i, end in enumerate(ends):
        v.add_rows(i, 0, col_mod.head(chunk, end), kt[:end])
    return weights, variance


def read_chunks(chunks, needs, terms, table, v, outputs, workers, *, logs=None):
    """Keep up to ``workers`` batches in flight and report the first failure in serial order."""
    variance_field = variance = worker_v = None
    if v is not None:
        variance_field = "second_moment" if v.one_rung else "logv"
        variance = getattr(v, variance_field)
        worker_v = copy(v)
        worker_v.table = None
        worker_v.shares = None
        setattr(worker_v, variance_field, np.empty((*variance.shape[:-1], 0)))
    initargs = terms, np.asarray(table, np.float64), worker_v, variance_field, tuple(nd.segments[-1] for nd in needs), np.geterr()
    pending = {}
    failure = None
    with ProcessPoolExecutor(max_workers=workers, mp_context=_ReadContext(),
                             initializer=_init_worker, initargs=initargs) as pool:
        while True:
            while failure is None and len(pending) < workers:
                try:
                    batch = next(chunks, None)
                except Exception as exc:
                    # A decode failure follows all previously submitted chunks.
                    failure = outputs[0].shape[-1], exc
                    break
                if batch is None:
                    break
                first, chunk = batch
                args = (chunk,) if logs is None else (chunk, logs[:, first:first + chunk.n_walkers])
                pending[pool.submit(_compute_chunk, *args)] = first
                del batch, chunk
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                first = pending.pop(future)
                if failure is not None and first >= failure[0]:
                    continue
                try:
                    weights, part = future.result()
                except Exception as exc:
                    failure = first, exc
                else:
                    last = first + weights[0].shape[-1]
                    for dest, values in zip(outputs, weights):
                        dest[:, first:last] = values
                    if variance is not None:
                        variance[..., first:last] = part
        if failure is not None:
            raise failure[1]
