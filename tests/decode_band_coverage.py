"""The decode band's coverage contract, enforced for the whole pytest session (a helper of ``conftest.py``).

Every supported runner host must run at least ``MINIMUM`` band comparisons (a case that decodes in a fresh process and
is compared against the unset run). A case may be skipped, by a named reason, where the host lacks what it needs; but
a session that selected the whole band and ran fewer than ``MINIMUM`` comparisons exits non-zero, naming each skip,
so a host that cannot compare is a failure to fix and never a green run.

The band test carries ``@pytest.mark.decode_band``. A session that deselected some of its cases (``-k``, a node id)
is not held to the contract: it did not ask for the whole band.
"""
MARK = "decode_band"
#: comparisons every supported runner host must run: two forced OpenBLAS cores (every runner CPU has SSE4.2 and AVX)
MINIMUM = 2


def band_items(items):
    return [i for i in items if i.get_closest_marker(MARK)]


def whole_band_selected(selected, collected):
    """True where every collected band case is among the session's selected items."""
    return bool(collected) and len(band_items(selected)) == len(collected)


def shortfall(ran, skipped, minimum=MINIMUM):
    """The failure text when ``ran`` comparisons fall below ``minimum`` (``skipped``: node id -> reason), else ``None``."""
    if ran >= minimum:
        return None
    why = "; ".join(f"{k}: {v}" for k, v in sorted(skipped.items())) or "no case was run"
    return (f"decode_band_coverage: the decode band ran {ran} comparison(s), the contract is at least {minimum} on "
            f"every supported host. Skipped: {why}")


class Coverage:
    """A pytest plugin: counts the band comparisons that ran and fails the session below the contract."""

    def __init__(self, minimum=MINIMUM):
        self.minimum, self.ran, self.skipped, self.enforce = minimum, 0, {}, False
        self.collected = []

    def pytest_collection_modifyitems(self, items):
        self.collected = band_items(items)

    def pytest_collection_finish(self, session):
        # after every deselection (-k, -m, node ids): the items the session will run
        self.enforce = whole_band_selected(session.items, self.collected) and not session.config.option.collectonly

    def pytest_runtest_logreport(self, report):
        if "decode_band" not in report.keywords:
            return
        if report.skipped and report.when in ("setup", "call"):
            self.skipped[report.nodeid] = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
        elif report.when == "call":                         # passed or failed: the comparison ran
            self.ran += 1

    def pytest_sessionfinish(self, session, exitstatus):
        text = shortfall(self.ran, self.skipped, self.minimum) if self.enforce else None
        if text:
            session.config.pluginmanager.get_plugin("terminalreporter").write_line(text, red=True)
            session.exitstatus = 1 if exitstatus == 0 else exitstatus

    def pytest_terminal_summary(self, terminalreporter):
        if self.enforce:
            terminalreporter.write_line(f"decode band: {self.ran} comparison(s) ran, contract >= {self.minimum}")
