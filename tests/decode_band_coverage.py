"""The decode band's coverage contract, enforced for the whole pytest session (a helper of ``conftest.py``).

Every supported runner host must run at least ``MINIMUM`` band comparisons (a case that decodes in a fresh process and
is compared against the unset run). A case may be skipped, by a named reason, where the host lacks what it needs; but
a session that selected the whole band and ran fewer than ``MINIMUM`` comparisons exits non-zero, naming each skip,
so a host that cannot compare is a failure to fix and never a green run.

The band test carries ``@pytest.mark.decode_band``. A session that deselected some of its cases (``-k``, a node id)
is not held to the contract: it did not ask for the whole band.
"""
import sys

MARK = "decode_band"
#: comparisons every supported runner host must run: two forced OpenBLAS cores (every runner CPU has SSE4.2 and AVX)
MINIMUM = 2


def band_items(items):
    return [i for i in items if i.get_closest_marker(MARK)]


def case_id(item):
    """The band case an item runs (its ``name`` parameter), or ``None``."""
    callspec = getattr(item, "callspec", None)
    return callspec.params.get("name") if callspec else None


def expected_cases(item):
    """Every case the band test parametrises, read from its own marks (a node id or ``-k`` narrows collection, not these)."""
    out = set()
    for mark in getattr(item.function, "pytestmark", []):
        if mark.name == "parametrize" and mark.args[0] == "name":
            out |= {p.values[0] if hasattr(p, "values") else p for p in mark.args[1]}
    return out


def whole_band_selected(selected):
    """True where the distinct case ids selected are every case the band test expects (a single node is partial)."""
    items = band_items(selected)
    expected = set().union(*(expected_cases(i) for i in items)) if items else set()
    return bool(expected) and expected <= {case_id(i) for i in items}


def shortfall(ran, skipped, minimum=MINIMUM):
    """The failure text when ``ran`` comparisons fall below ``minimum`` (``skipped``: node id -> reason), else ``None``."""
    if ran >= minimum:
        return None
    why = "; ".join(f"{k}: {v}" for k, v in sorted(skipped.items())) or "no case was run"
    return (f"decode_band_coverage: the decode band ran {ran} comparison(s), the contract is at least {minimum} on "
            f"every supported host. Skipped: {why}")


class Coverage:
    """A pytest plugin: counts the DISTINCT band comparisons that ran and fails the session below the contract."""

    def __init__(self, minimum=MINIMUM):
        self.minimum, self.ran, self.skipped, self.enforce = minimum, set(), {}, False

    def pytest_collection_finish(self, session):
        # after every deselection (-k, -m, node ids): the items the session will run
        self.enforce = whole_band_selected(session.items) and not session.config.option.collectonly

    def pytest_runtest_logreport(self, report):
        if "decode_band" not in report.keywords:
            return
        if report.skipped and report.when in ("setup", "call"):
            self.skipped[report.nodeid] = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
        elif report.when == "call":                         # passed or failed: the comparison ran
            self.ran.add(report.nodeid)                     # a set: one setting run twice (--keep-duplicates) is one

    def pytest_sessionfinish(self, session, exitstatus):
        text = shortfall(len(self.ran), self.skipped, self.minimum) if self.enforce else None
        if text:
            reporter = session.config.pluginmanager.get_plugin("terminalreporter")
            if reporter is not None:
                reporter.write_line(text, red=True)
            else:                                           # -p no:terminal: still say why, on stderr
                print(text, file=sys.stderr)
            session.exitstatus = 1 if exitstatus == 0 else exitstatus

    def pytest_terminal_summary(self, terminalreporter):
        if self.enforce:
            terminalreporter.write_line(f"decode band: {len(self.ran)} comparison(s) ran, contract >= {self.minimum}")
