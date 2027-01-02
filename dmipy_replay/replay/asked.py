"""What a pack is asked for: a notice where it is asked piece by piece for what one call gives, and a tally where one is wanted.

A walk is unpacked once and held, yet every call puts the field together for its tissue and pose, the contact's gate and its storage error anew, and none of these depends on
the gradient. Twelve waveforms in a loop took 2.6 s on a walk of 22,000 molecules with a field and a wall, as one stack 0.27 s; twelve tissues in a loop 3.2 s, from one set of
primitives 0.32 s; the same numbers. So a pack that is asked for :data:`CALLS` different waveforms one at a time, or for one waveform at as many tissues or fields, all else the same,
says so ONCE (:class:`OneAtATime`), when those calls have taken :data:`SECONDS`, with the call that asks for all of them.

With the environment variable :data:`TALLY` set, each pack's calls are written when the program ends, one line of JSON a pack: to the file it names, or to the error stream for
``1``. ``bytes_unpacked`` is what was decoded, ``times_unpacked`` how many times over (1 where the walk was held, more where it did not fit in memory)."""
import atexit
import functools
import json
import os
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np

#: different waveforms, or tissues, asked for one at a time before the notice, and the seconds those calls must have taken together
CALLS, SECONDS = 8, 1.0
#: the environment variable that asks for the tally
TALLY = "DMIPY_REPLAY_TALLY"
#: settings remembered a pack: a loop over many is not to fill the memory
_SETTINGS = 32
_PACKAGE = str(Path(__file__).resolve().parents[1]) + os.sep

_inside = threading.local()
_tallies: list[dict] = []


class OneAtATime(UserWarning):
    """A pack was asked many times for what one call gives at once."""


def outside():
    """The ``stacklevel`` of a warning given by the caller that points at the first line outside this package."""
    frame, level = sys._getframe(1), 1
    while frame.f_back is not None and os.path.abspath(frame.f_code.co_filename).startswith(_PACKAGE):
        frame, level = frame.f_back, level + 1
    return level


def counted(read):
    """A read of a pack whose calls are counted. A read that calls another counts as one."""
    @functools.wraps(read)
    def wrapper(pack, *args, **kw):
        if getattr(_inside, "read", False):
            return read(pack, *args, **kw)
        from .decoded import unpacked
        _inside.read = True
        start, before = time.perf_counter(), dict(unpacked)
        try:
            answer = read(pack, *args, **kw)
        finally:
            _inside.read = False
        seconds = time.perf_counter() - start
        waveform = args[0] if args else kw.get("waveform")
        if os.environ.get(TALLY):
            _count(pack, waveform, answer, seconds, {name: unpacked[name] - before[name] for name in unpacked})
        if getattr(pack, "_one_at_a_time", None) != "said":
            _notice(pack, read.__name__, waveform, answer, args[1:], {key: value for key, value in kw.items() if key != "waveform"}, seconds)
        return answer
    return wrapper


def _played(waveform):
    """The sequence behind a read's first argument, or None where it is no single sequence on a grid."""
    waveform = getattr(waveform, "waveform", waveform)
    return waveform if hasattr(waveform, "G") and np.ndim(waveform.G) == 3 else None


def _waveforms(waveform):
    if isinstance(waveform, (list, tuple)):
        return sum(_waveforms(one) for one in waveform)
    sequence = _played(waveform)
    return 1 if sequence is None else len(sequence.G)


def _same(value):
    """What tells two values of an argument apart."""
    if isinstance(value, np.ndarray):
        return value.shape, hash(value.tobytes())
    if isinstance(value, (list, tuple)):
        return tuple(_same(one) for one in value)
    return repr(value)


def _notice(pack, name, waveform, answer, rest, kw, seconds):
    sequence = _played(waveform)
    if sequence is None or len(sequence.G) != 1:
        return
    given = {key: _same(value) for key, value in kw.items()}
    gradient = _same(sequence.G)
    clock = (sequence.G.shape[1], float(sequence.dt), _same(getattr(sequence, "rf", None)))
    others = "".join(f", {key}=..." for key in kw)
    if _asked(pack, ("waveforms", name, clock, _same(rest), tuple(sorted(given.items()))), gradient, seconds):
        _say(pack, f"{name} was asked for {CALLS} waveforms one at a time", "Ask for all of them at once:\n"
             f"    pack.{name}(ScannerSequence.stack(sequences){others})\n"
             "The numbers are the same. Where each waveform depends on the last answer there is nothing to gain.")
        return
    # the primitives give the plain mean: a read by a symmetry of the pore has no such short cut
    sample = tuple(given.pop(key, None) for key in ("tissue", "scanner"))
    if name == "replay" and not rest and hasattr(pack, "walker_primitives") and given.keys() <= {"orientation", "estimator"} and getattr(answer, "estimator", None) == "naive" \
            and _asked(pack, ("tissues", clock, gradient, tuple(given.items())), sample, seconds):
        _say(pack, f"{name} was asked for one waveform at {CALLS} tissues or fields, one at a time", "Read the walk once and the tissues from that:\n"
             f"    read = pack.walker_primitives(Acquisition(sequence{', orientation=...' if 'orientation' in given else ''}))        # dmipy_replay.replay.study.Acquisition\n"
             "    signals = [read.signal(tissue, scanner) for tissue in tissues]\n"
             "The numbers are the same.")


def _asked(pack, setting, one, seconds):
    """Note that ``one`` was asked for under ``setting``; whether that makes enough of them to speak of."""
    settings = pack.__dict__.setdefault("_one_at_a_time", {})
    seen, spent = settings.pop(setting, (set(), 0.0))
    settings[setting] = seen, spent = seen | {one}, spent + seconds            # the last asked stands last
    while len(settings) > _SETTINGS:
        del settings[next(iter(settings))]
    return len(seen) >= CALLS and spent >= SECONDS


def _say(pack, what, instead):
    pack._one_at_a_time = "said"
    warnings.warn(f"{what}, all else the same; each call goes through the whole walk. {instead} Said once for this pack (dmipy_replay.replay.asked.OneAtATime).",
                  OneAtATime, stacklevel=outside())


def _count(pack, waveform, answer, seconds, unpacked):
    tally = getattr(pack, "_tally", None)
    if tally is None:
        arrays = getattr(pack, "arrays", None) or {}
        stored = sum(np.asarray(value).nbytes for value in arrays.values() if value is not None) if isinstance(arrays, dict) else 0
        tally = pack._tally = dict(pack=pack.meta.get("id"), source=str(getattr(pack, "source", None) or ""), calls=0, calls_for_one=0, waveforms=0, seconds=0.0,
                                   bytes_stored=stored, bytes_read=0, bytes_unpacked=0, first=0)
        if not _tallies:
            atexit.register(_write)
        _tallies.append(tally)
    asked = _waveforms(waveform)
    tally["calls"] += 1
    tally["calls_for_one"] += asked == 1
    tally["waveforms"] += asked
    tally["seconds"] += seconds
    tally["bytes_read"] += _read(answer)
    tally["bytes_unpacked"] += unpacked["all"]
    tally["first"] += unpacked["first"]


def _read(answer):
    """The stored bytes a read went through, where it says so (its plan)."""
    plans = getattr(answer, "plan", None)
    return int(sum(plan.bytes_read for plan in (plans if isinstance(plans, tuple) else (plans,)) if hasattr(plan, "bytes_read")))


def tally_lines():
    """The tally so far, one line of JSON a pack."""
    lines = []
    for one in _tallies:
        line = dict(one, seconds=round(one["seconds"], 3))
        first = line.pop("first")
        lines.append(json.dumps(dict(line, times_unpacked=round(one["bytes_unpacked"] / first, 1) if first else None)))
    return lines


def _write():
    where = os.environ.get(TALLY)
    if not where or not _tallies:
        return
    text = "".join(line + "\n" for line in tally_lines())
    if where == "1":
        sys.stderr.write(text)
    else:
        with open(where, "a", encoding="utf-8") as out:
            out.write(text)
