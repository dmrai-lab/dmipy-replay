"""A replay that answers from the first molecules while the next are on their way.

A walk is stored some thousand molecules at a time, and its molecules lie in no order that a signal could see: a portion is a small walk of the same tissue. (Where they do lie in
an order the portions disagree, which is looked at: :class:`MoleculesInOrder`.) So each portion is read
as a pack of its own, by every rule of :meth:`~dmipy_replay.replay.replay.ReplayPack.replay`, and the answers are added up by the weight of their molecules, their errors as those of
molecules that do not know of each other. After the last portion the signal is that of the whole pack."""
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np

from .asked import outside
from .planning import planned

#: molecules of a portion where the file states none
PORTION = 4096
#: errors of their difference by which a portion and those before it may differ
_APART = 5.0
#: portions read before an error may end the read
_AT_LEAST = 2


class MoleculesInOrder(UserWarning):
    """The portions of a walk differ by more than chance: its molecules lie in an order, and only the whole is a fair draw."""


class SoFar(NamedTuple):
    """What an answer rests on: the ``walkers`` read and those of the whole walk, the bytes of the file fetched (None for a pack in memory), the
    ``seconds`` since the read began, and what was ``checked`` of the file."""
    walkers: int
    of: int
    bytes_fetched: int | None
    seconds: float
    checked: str
    in_order: bool = False                                                      #: the portions differ by more than chance: only the last answer counts


def answers(portions, total, waveform, *, error, complex_signal, compartment, read):
    """``portions`` yields ``(pack, walkers, bytes, checked)``; for each, the signal of all portions so far, as
    :meth:`ReplayPack.replay_as_it_comes` gives it, until every measurement's standard error is at most ``error``. An error is itself drawn from the molecules, and by chance too
    small now and then: it ends the read after :data:`_AT_LEAST` portions at the earliest."""
    if error is not None and not np.all(np.asarray(error) > 0):
        raise ValueError(f"as_it_comes_error: the error asked for must be positive, not {error!r}")
    began = time.perf_counter()
    weight = signal = variance = cutoff = unstored = 0.0
    walkers, tally, part, in_order = 0, None, None, False
    for number, (pack, count, fetched, checked) in enumerate(portions, 1):
        if tally is not None:
            pack._tally = tally
        walkers += count
        here = _weight_of(pack, compartment)
        if here > 0:
            part = pack.replay(waveform, complex_signal=True, compartment=compartment, **read)
            if weight > 0 and not in_order:
                apart = np.abs(np.asarray(part) - signal / weight) > _APART * np.sqrt(np.asarray(part.se) ** 2 + variance / weight ** 2) + 1e-9
                in_order = bool(np.any(apart))
                if in_order:
                    warnings.warn(f"the molecules {walkers - count} to {walkers} give another signal than those before them, by more than {_APART:g} errors: this walk's molecules lie "
                                  "in an order, so only the answer of the whole walk counts, and it is read to its end (dmipy_replay.replay.as_it_comes.MoleculesInOrder).",
                                  MoleculesInOrder, stacklevel=outside())
            weight, signal, variance = weight + here, signal + here * np.asarray(part), variance + (here * np.asarray(part.se)) ** 2
            cutoff, unstored = cutoff + here * np.asarray(part.cutoff_error), unstored + here * np.asarray(part.unstored_phase_error)
        tally = getattr(pack, "_tally", None)
        if part is None:
            continue                                                            # none of this water among the molecules so far
        so_far = signal / weight
        answer = planned(so_far if complex_signal else np.abs(so_far), part.plan, estimator=part.estimator, se=np.sqrt(variance) / weight,
                         cutoff_error=cutoff / weight, unstored_phase_error=unstored / weight)
        answer.so_far = SoFar(walkers, total, fetched, time.perf_counter() - began, checked, in_order)
        yield answer
        if error is not None and number >= _AT_LEAST and not in_order and np.all(answer.se <= error):
            return
    if part is None:
        raise ValueError("compartment selection matched no walkers")


def _weight_of(pack, compartment):
    """The weight of a portion's molecules, of the chosen water."""
    w = np.asarray(pack.spin_weights, np.float64)
    if compartment is None:
        return float(w.sum())
    from .compression import occupancy_events
    column = next(one for one in pack.meta["compression"]["channels"]["compartment"]["columns"] if one["name"] == "comp")
    return float(w[occupancy_events(pack.arrays, column)[0].astype(int) == int(compartment)].sum())


def ahead(make, count):
    """``make(0) .. make(count - 1)``, each begun while the one before is being used. Whoever stops early does not wait for what is on its way."""
    worker = ThreadPoolExecutor(1)
    try:
        coming = worker.submit(make, 0)
        for number in range(count):
            here = coming.result()
            if number + 1 < count:
                coming = worker.submit(make, number + 1)
            yield here
    finally:
        worker.shutdown(wait=False, cancel_futures=True)


def refuse_weighted(meta, tensors):
    """A walk read at a permeability by weights adds up otherwise, and a mask is of the whole walk."""
    from .weights.pack import column_block
    if column_block(meta, tensors) is not None:
        raise ValueError("as_it_comes_weights: this pack is read at a permeability by the weights of its walkers, which are judged on the whole walk; use replay_weighted")


def edges(total, portion):
    return [(start, min(start + portion, total)) for start in range(0, total, portion)]
