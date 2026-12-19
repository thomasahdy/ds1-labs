"""Keeps the test output readable while you work (you do not need to edit this file).

Functions you have not written yet (they still raise NotImplementedError) are listed at the end as
"Not written yet" instead of being shown as errors. Real mistakes are still shown in full.
"""
import pytest

NOT_WRITTEN = []


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if call.when == "call" and call.excinfo is not None and call.excinfo.errisinstance(NotImplementedError):
        name = call.excinfo.traceback[-1].name
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0, f"not written yet: {name}")
        if name not in NOT_WRITTEN:
            NOT_WRITTEN.append(name)


def pytest_terminal_summary(terminalreporter):
    if NOT_WRITTEN:
        terminalreporter.write_line("")
        terminalreporter.write_line(f"Not written yet ({len(NOT_WRITTEN)}): " + ", ".join(NOT_WRITTEN))
        if terminalreporter.stats.get("failed"):
            terminalreporter.write_line("Next: fix the failing test above first (compare Obtained with Expected), then run the tests again.")
        else:
            terminalreporter.write_line(f"Next: open lab.py, write {NOT_WRITTEN[0]} by following its docstring, then run the tests again.")
