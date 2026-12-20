"""One definition of a spin echo's lobe pair: no builder module places a lobe or checks a gap of its own.

Where a pair goes (centred on the 180, or packed outward from it), what gap it needs (the lobes may not overlap, the 180's
window must fit between them), the budget's lead-in and readout tail and the echo time are the plan's
(:class:`~dmipy_replay.sequences.assemble.SpinEchoPairs`). A builder names the LOBE -- its span, its samples, its gap -- and
its shape-specific rules (whole lobes, the sine's whole step), and calls the plan through ``builders._play_pairs``.

The scan covers every module of ``dmipy_replay/sequences`` except ``assemble.py`` and refuses:

* a class that defines ``layout`` or ``te_min`` (an assembler);
* a placement tuple (``("end", ...)``, ``("start", ...)``, ``("at", ...)``) and any use of ``_margin_cap``, ``_pair_cap`` or
  ``_about_the_180``;
* an error message (docstrings aside) about the 180's window or the blocks overlapping, and any read of ``t_refocus``;
* the grid placement helpers ``_steps_before`` / ``_first_step_at`` outside ``fexi``, whose filter and detection blocks sit
  against its store and recall (a stimulated echo has no 180 and no pair), and which the plan does not build.
"""
import ast
from pathlib import Path

import pytest

import dmipy_replay.sequences as sequences

PACKAGE = Path(sequences.__file__).parent
BUILDER_MODULES = sorted(p for p in PACKAGE.glob("*.py") if p.name != "assemble.py")
PLACEMENT_HELPERS = {"_margin_cap", "_pair_cap", "_about_the_180"}
GRID_HELPERS = {"_steps_before", "_first_step_at"}
GRID_USERS = {"fexi"}                    # its blocks sit against a store and a recall, not around a 180
WINDOW_TEXT = ("refocusing window", "blocks overlap", "the 180 does not fit")


def violations(source, filename="<module>"):
    """What in ``source`` places a lobe or checks a gap of its own."""
    tree = ast.parse(source)
    found = []
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    docstrings = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef))
                  and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}

    def function_of(node):
        while node in parents:
            node = parents[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not isinstance(parents.get(node), (ast.FunctionDef, ast.AsyncFunctionDef)):
                return node.name
        return None

    for node in ast.walk(tree):
        where = f"{filename}:{getattr(node, 'lineno', 0)}"
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in ("layout", "te_min"):
                    found.append(f"{where}: class {node.name} defines {item.name} (an assembler)")
        elif isinstance(node, ast.Tuple) and node.elts and isinstance(node.elts[0], ast.Constant) \
                and node.elts[0].value in ("end", "start", "at") and len(node.elts) >= 3:
            found.append(f"{where}: a placement tuple ({node.elts[0].value!r}, ...)")
        elif isinstance(node, (ast.Name, ast.Attribute)):
            name = node.id if isinstance(node, ast.Name) else node.attr
            if name in PLACEMENT_HELPERS:
                found.append(f"{where}: uses {name}")
            elif name == "t_refocus":
                found.append(f"{where}: reads t_refocus (the 180's window)")
            elif name in GRID_HELPERS and function_of(node) not in GRID_USERS:
                found.append(f"{where}: {name} outside {sorted(GRID_USERS)}")
        elif isinstance(node, ast.Constant) and id(node) not in docstrings and isinstance(node.value, str) and any(t in node.value for t in WINDOW_TEXT):
            found.append(f"{where}: a gap message of its own ({node.value[:40]!r})")
        elif isinstance(node, ast.alias) and node.name in PLACEMENT_HELPERS | {"t_refocus"}:
            found.append(f"{where}: imports {node.name}")
    return found


def test_the_scan_covers_the_builder_modules():
    assert {p.name for p in BUILDER_MODULES} >= {"builders.py", "pulseq.py", "btable.py", "_helpers.py"}


@pytest.mark.parametrize("path", BUILDER_MODULES, ids=lambda p: p.name)
def test_no_builder_module_places_a_lobe_or_checks_a_gap(path):
    assert violations(path.read_text(), path.name) == []


def test_the_scan_flags_what_it_exists_for():
    """A gap check or a placement re-added to a builder is found (the plant, as a source string)."""
    gap_check = '''
def ogse(timing, gap):
    if timing is not None and gap < timing.t_refocus:
        raise ValueError("the gap is narrower than the refocusing window: the 180 does not fit")
'''
    assert len(violations(gap_check)) == 2
    assert violations("class A:\n    def layout(self, spans, g, TE, dt, n_t):\n        return [('end', 1.0, 1.0, None)]")
    assert violations("def f(t, dt):\n    return _steps_before(t, dt)")
    assert not violations("def fexi(t, dt):\n    return _steps_before(t, dt)")


def test_the_spin_echo_assembler_is_the_one_pair_plan():
    from dmipy_replay.sequences import assemble
    assert not isinstance(assemble.SpinEcho, type), "a second spin-echo placement class is back"
    assert isinstance(assemble.SpinEcho(lambda m, g: 0.0), assemble.SpinEchoPairs)
    placing = [name for name, obj in vars(assemble).items()
               if isinstance(obj, type) and "t_refocus" in _source_of(obj) and "gap" in _source_of(obj)
               and name not in ("PreparedEchoTrain", "EchoTrain")]
    assert placing == ["SpinEchoPairs"], placing


def _source_of(cls):
    import inspect
    return inspect.getsource(cls)
