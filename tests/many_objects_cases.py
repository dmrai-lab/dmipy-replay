"""Reference designs and targets for the synthetic many-object column."""
import copy
import json
from pathlib import Path

import numpy as np

from dmipy_replay.replay.weights import column as wc
from dmipy_replay.replay.weights.read import WeightsColumn, target_table

DATA = Path(__file__).parent / "data" / "weights"
FIELDS = ("log_w", "bound", "qexp", "delta", "v_raw")
N_GROUPS = 7




def load():
    """``(Encoded, kappa_target)`` of the stored column."""
    enc = wc.load(DATA / "many_objects.npz")
    kt = np.load(DATA / "many_objects.npz")["kappa_target"]
    return enc, kt


def _thresholds(fractions):
    """The simulator's object-node thresholds ``ceil(c_i 2^53)`` of requested fractions (``c_i`` their float64 running
    sums)."""
    c, out = np.float64(0.0), []
    for f in fractions[:-1]:
        c = np.float64(c + np.float64(f))
        out.append(int(np.ceil(np.ldexp(c, 53))))
    return out


def _design(kind, rungs, fractions, walkers, seed=None):
    """A design over ``walkers``; one per (walker, object) states its object-node ``rule`` (the thresholds of the
    requested ``fractions``, the run's first walker its stable index) and the masses those thresholds realise."""
    d = {"walkers": [int(walkers[0]), int(walkers[1])], "kind": kind, "rungs": np.asarray(rungs).tolist(),
         "fractions": list(fractions)}
    if seed is not None:
        d["seed"] = int(seed)
    if kind == "walker_object":
        tau = _thresholds(fractions)
        edges = [0] + tau + [2 ** 53]
        d["fractions"] = [float(np.ldexp(float(b - a), -53)) for a, b in zip(edges[:-1], edges[1:])]
        d["rule"] = {"name": "object_nodes/1", "index_first": int(walkers[0]), "thresholds": tau}
    return d


def cases(enc, kt):
    """``{name: (header, table, durations, n_held, groups)}``."""
    h0 = enc.header
    n, nb = h0["n_walkers"], len(h0["band_edges"]) - 1
    A = h0["reference"]["designs"][0]
    rungs, fr = np.asarray(A["rungs"], np.float64), A["fractions"]
    five, fr5 = rungs[::50], [0.1, 0.2, 0.4, 0.2, 0.1]                         # 5 of the nodes
    step = h0["step_s"]
    e = h0["band_edges"]
    two = [e[1] * step, e[2] * step]
    per_obj = target_table(kt, nb, kt.size)
    sched = np.stack([kt, 1.5 * kt])                                            # a schedule changing at the band edge
    dead = rungs.copy()
    dead[:, :2000] = 0.0                                                        # objects with crossings: every node 0

    def hdr(*designs, sealed=None):
        h = copy.deepcopy(h0)
        h["reference"]["designs"] = list(designs)
        if sealed is not None:
            h["sealed_objects"] = sealed
        return json.loads(json.dumps(h))                                       # lists, as a pack's JSON states them

    # rungs equal across every object (a header that seals none): the walker level serves them, and one rung is a read
    # of the single-rung predictor
    flat5 = np.full((5, kt.size), 0.03) * np.array([0.25, 0.5, 1.0, 2.0, 4.0])[:, None]
    flat1 = np.full((1, kt.size), 0.05)

    groups = np.arange(n) % N_GROUPS
    half = n // 2
    a_all = _design("walker", rungs, fr, (0, n), A["seed"])
    b_all = _design("walker_object", rungs, fr, (0, n), 911)
    a_half = _design("walker", rungs, fr, (0, half), A["seed"])                 # the first half of the walkers
    b_half = _design("walker_object", rungs, fr, (half, n), 911)                # the second half
    return {
        "A_obj": (hdr(a_all), per_obj, two, None, None),
        "B_obj": (hdr(b_all), per_obj, two, None, None),
        "pooled_obj": (hdr(a_half, b_half), per_obj, two, None, groups),
        "pooled_copies": (hdr(a_half, _design("walker", rungs, fr, (half, n), 5)), per_obj, two, None, None),
        "pooled_two_tables": (hdr(a_half, _design("walker", five, fr5, (half, n), 77)), per_obj, two, None, None),
        "pooled_mixed": (hdr(a_half, _design("walker_object", five, fr5, (half, n), 911)), per_obj, two, None, groups),
        "pooled_halved": (hdr(a_half, _design("walker_object", 0.5 * rungs, fr, (half, n), 911)), per_obj, two, None,
                          None),
        "A5_sched": (hdr(_design("walker", five, fr5, (0, n), 77)), sched, two, None, None),
        "B5_uniform": (hdr(_design("walker_object", five, fr5, (0, n), 911)), np.full((nb, 1), 0.03), two, None, None),
        "B_one_horizon": (hdr(b_all), per_obj, [two[1]], None, None),
        "pooled_prefix": (hdr(a_half, b_half), per_obj, two, half + 77, groups[:half + 77]),
        "walker_level": (hdr(_design("walker", flat5, fr5, (0, n), 77), sealed=[]), np.full((nb, 1), 0.04), two, None,
                         None),
        "one_rung_walker": (hdr(_design("walker", flat1, [1.0], (0, n)), sealed=[]), np.full((nb, 1), 0.04), two, None,
                            None),
        "one_rung_object": (hdr(_design("walker", flat1, [1.0], (0, n)), sealed=[]), per_obj + 0.01, two, None, groups),
        "one_node_refused": (hdr(_design("walker", kt[None, :], [1.0], (0, n))), per_obj, two, None, None),
        "dead_objects_refused": (hdr(_design("walker_object", dead, fr, (0, n), 911)), per_obj, two, None, None),
    }


def run(enc, case):
    """``{field: array}`` of the read, or ``{"refused": "Class: text"}``."""
    header, table, durations, n_held, groups = case
    col = WeightsColumn(wc.Encoded(header, enc.streams), n_held=n_held, walkers_shuffled=True if n_held else None)
    try:
        r = col.read_horizons(table, durations, groups=groups, n_groups=None if groups is None else N_GROUPS)
    except ValueError as ex:
        return {"refused": f"{type(ex).__name__}: {ex}"}
    out = {f: np.asarray(getattr(r, f)) for f in FIELDS}
    out["needs"] = np.array([str(x) for x in r.needs])
    if r.v_raw_groups is not None:
        out["v_raw_groups"] = r.v_raw_groups
    return out
