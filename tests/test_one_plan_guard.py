"""One definition of a spin echo's lobe pair: no builder module places a lobe or checks a gap of its own.

Where a pair goes (centred on the 180, or packed outward from it), what gap it needs (the lobes may not overlap, the 180's
window must fit between them), the budget's lead-in and readout tail and the echo time are the plan's
(:class:`~dmipy_replay.sequences.assemble.SpinEchoPairs`). A builder names the LOBE -- its span, its samples, its gap -- and
its shape-specific rules (whole lobes, the sine's whole step), and calls the plan through ``builders._play_pairs``.

The scan covers every module of ``dmipy_replay/sequences`` except ``assemble.py``, and every other module of the package that
a sequence module imports from (a placement helper does not become allowed by living outside ``sequences/``). It refuses:

* a class that defines ``layout`` or ``te_min`` (an assembler);
* a placement tuple (``("end", ...)``, ``("start", ...)``, ``("at", ...)``) and any use of ``_margin_cap``, ``_pair_cap`` or
  ``_about_the_180``;
* an error message (docstrings aside) about the 180's window or the blocks overlapping, and any read of ``t_refocus``;
* the grid placement helpers ``_steps_before`` / ``_first_step_at``, and a NumPy slice store of a block into a gradient array
  (``G[m, a:b] += block``; any slice with a computed bound, into a name such as ``G``, ``G_eff`` or ``Gw``), except at the
  qualified call sites of ``EXEMPT``: today only ``fexi`` in ``sequences/builders.py``, whose filter and detection blocks sit
  against its store and recall (a stimulated echo has no 180 and no pair), and which the plan does not build. An exemption names
  the module AND the function, so a second ``fexi`` elsewhere is refused.
"""
import ast
import re
from pathlib import Path

import pytest

import dmipy_replay.sequences as sequences

ROOT = Path(sequences.__file__).parent.parent           # the dmipy_replay package
PACKAGE = ROOT / "sequences"
PLAN_MODULE = "sequences/assemble.py"                    # the one place the pair plan lives


def _imported_modules():
    """Package-relative paths of the modules the sequence modules import from (``from ..x import``, ``from dmipy_replay.x``)."""
    found = set()
    for path in PACKAGE.glob("*.py"):
        here = path.relative_to(ROOT).with_suffix("").parts[:-1]          # the package of this module
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level:
                base = list(here[:len(here) - node.level + 1])
            elif node.module and node.module.split(".")[0] == "dmipy_replay":
                base = []
            else:
                continue
            parts = base + (node.module.split(".") if node.module else [])
            if not node.level:
                parts = parts[1:]
            for cand in [parts] + [parts + [a.name] for a in node.names]:
                for rel in ("/".join(cand) + ".py", "/".join(cand) + "/__init__.py"):
                    if cand and (ROOT / rel).is_file():
                        found.add(rel)
    return found


SCANNED = sorted(({p.relative_to(ROOT).as_posix() for p in PACKAGE.glob("*.py")} | _imported_modules()) - {PLAN_MODULE})
PLACEMENT_HELPERS = {"_margin_cap", "_pair_cap", "_about_the_180"}
GRID_HELPERS = {"_steps_before", "_first_step_at"}
# The qualified call sites that may place blocks of their own: (module, function) -> what they may do. Its blocks sit against a
# store and a recall, not around a 180.
# ``"*"`` is the whole module: ``timing.py`` DEFINES the budget (its ``t_refocus`` field and the messages that name it) and places
# nothing; ``with_split_readout`` pads an already built G with zeros (a copy, not a placement).
EXEMPT = {("sequences/builders.py", "fexi"): {"grid", "slice"},
          ("acquisition/timing.py", "*"): {"window"},
          ("acquisition/scanner_sequence.py", "with_split_readout"): {"slice"}}
GRADIENT_NAME = re.compile(r"^(G|g|G_eff|g_eff|Gw|G_t)$")
WINDOW_TEXT = ("refocusing window", "blocks overlap", "the 180 does not fit")


def _slice_store_into_gradient(target):
    """``G[..., a:b] = ...`` where ``G`` is gradient-named and a slice bound is computed (a name, an attribute, a call, a sum)."""
    if not isinstance(target, ast.Subscript):
        return False
    base = target.value
    name = base.id if isinstance(base, ast.Name) else base.attr if isinstance(base, ast.Attribute) else ""
    if not GRADIENT_NAME.match(name):
        return False
    index = target.slice
    for part in (index.elts if isinstance(index, ast.Tuple) else [index]):
        if isinstance(part, ast.Slice):
            for bound in (part.lower, part.upper):
                if bound is not None and any(isinstance(n, (ast.Name, ast.Attribute, ast.Call)) for n in ast.walk(bound)):
                    return True
    return False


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

    def exempt(node):
        return EXEMPT.get((filename, function_of(node)), set()) | EXEMPT.get((filename, "*"), set())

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
            elif name == "t_refocus" and "window" not in exempt(node):
                found.append(f"{where}: reads t_refocus (the 180's window)")
            elif name in GRID_HELPERS and "grid" not in exempt(node):
                found.append(f"{where}: {name} outside {sorted(EXEMPT)}")
        elif isinstance(node, ast.Constant) and id(node) not in docstrings and "window" not in exempt(node) and isinstance(node.value, str) and any(t in node.value for t in WINDOW_TEXT):
            found.append(f"{where}: a gap message of its own ({node.value[:40]!r})")
        elif isinstance(node, (ast.Assign, ast.AugAssign)) and "slice" not in exempt(node):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if _slice_store_into_gradient(target):
                    found.append(f"{where}: a block placed into a gradient array by slice ({ast.unparse(target)})")
        elif isinstance(node, ast.alias) and node.name in PLACEMENT_HELPERS | {"t_refocus"}:
            found.append(f"{where}: imports {node.name}")
    return found


def test_the_scan_covers_the_builder_modules():
    assert set(SCANNED) >= {"sequences/builders.py", "sequences/pulseq.py", "sequences/btable.py", "sequences/_helpers.py"}
    assert PLAN_MODULE not in SCANNED
    assert any(not m.startswith("sequences/") for m in SCANNED), "modules the builders import from are not scanned"


@pytest.mark.parametrize("module", SCANNED)
def test_no_builder_module_places_a_lobe_or_checks_a_gap(module):
    assert violations((ROOT / module).read_text(), module) == []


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
    assert not violations("def fexi(t, dt):\n    return _steps_before(t, dt)", "sequences/builders.py")


def test_regression_slice_placement_of_both_lobes():
    """Route 1: a helper that writes both lobes into G with NumPy slices (no tuple, no helper name) is found."""
    helper = '''
def _both_lobes(G, blk, i0, i1, n):
    G[:, i0:i0 + n] += blk
    G[:, i1 - n:i1] -= blk
'''
    assert len(violations(helper, "sequences/_helpers.py")) == 2
    assert violations("def f(G_eff, b, k, n):\n    G_eff[0, k:k + n, :] = b", "sequences/builders.py")
    assert not violations("def f(G, j):\n    G[:, j] = 0\n    G[:, :-1, :] = 1", "sequences/builders.py")   # no computed bound


def test_regression_placement_helper_outside_the_sequences_modules():
    """Route 2: a builder calling a placement helper from another module of the package: the scan reaches that module."""
    outside = "def lobes(t, dt, spans):\n    return _pair_cap(spans) + _steps_before(t, dt)"
    assert len(violations(outside, "acquisition/waveforms.py")) == 2
    # and such a module is in the scanned set when a sequence module imports from it
    assert "acquisition/waveforms.py" in SCANNED and "acquisition/scanner_sequence.py" in SCANNED


def test_regression_exemption_is_qualified_by_module_and_function():
    """Route 3: ``fexi`` is exempt only in builders.py; a ``fexi`` in another module, or another function there, is refused."""
    snippet = "def fexi(t, dt):\n    return _steps_before(t, dt)"
    assert not violations(snippet, "sequences/builders.py")
    assert violations(snippet, "sequences/_helpers.py")
    assert violations(snippet, "acquisition/scanner_sequence.py")
    assert violations("def other(t, dt):\n    return _first_step_at(t, dt)", "sequences/builders.py")
    slicing = "def fexi(G, blk, i, n):\n    G[0, i:i + n] += blk"
    assert not violations(slicing, "sequences/builders.py") and violations(slicing, "sequences/_helpers.py")
    assert set(EXEMPT) == {("sequences/builders.py", "fexi"), ("acquisition/timing.py", "*"),
                           ("acquisition/scanner_sequence.py", "with_split_readout")}
    assert violations("def with_split_readout(G, n):\n    G[:, :n] = 0", "sequences/builders.py")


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
