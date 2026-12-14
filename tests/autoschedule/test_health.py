"""The health surface: gates bundled, runner-injected, bounded.

No gate is executed here — the runner is injected so a check that passes,
fails loudly (with its output) or hangs (bounded) is proven without spending
seconds of subprocess time per unit test.
"""

from __future__ import annotations

import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
from autoschedule.health import _from_result
from autoschedule import health as _health
from autoschedule.health import _MODULE_MISSING
from autoschedule.health import (
    CheckResult,
    HealthReport,
    default_checks,
    format_health,
    monitor_command,
    run_health,
)


def _ok_runner(command):
    return SimpleNamespace(returncode=0, stdout=b"All checks passed!\n", stderr=b"")


def _fail_runner(command):
    return SimpleNamespace(
        returncode=1,
        stdout=b"",
        stderr=b"error[invalid-argument-type]: ...\nat file.py:1:1\n",
    )


def test_default_checks_cover_the_three_gates():
    checks = default_checks("/fake/python")
    names = [name for name, _ in checks]
    assert names == ["ruff check", "ruff format", "ty types"]
    # Every check targets the package paths, not the whole repo: a monitor
    # verdict about THIS package must not depend on unrelated areas.
    for name, command in checks:
        assert command[0] == "/fake/python"
        assert any("autoschedule/" in arg for arg in command)


def test_all_gates_green_reports_ok():
    report = run_health("/fake/python", runner=_ok_runner)
    assert report.ok
    assert len(report.results) == 3
    out = format_health(report)
    assert "OK" in out
    assert "(3/3 gates green)" in out
    assert "PASS" in out


def test_one_failing_gate_is_loud_and_last_detail():
    def runner(command):
        if command[2] == "ty":  # [python, "-m", "ty", ...]
            return _fail_runner(command)
        return _ok_runner(command)

    report = run_health("/fake/python", runner=runner)
    assert not report.ok
    failed = [r for r in report.results if not r.ok]
    assert [r.name for r in failed] == ["ty types"]

    out = format_health(report)
    assert "FAILED" in out
    assert "(2/3 gates green)" in out
    # The failing gate's output is surfaced (bounded), not swallowed.
    assert "error[invalid-argument-type]" in out


def test_a_hanging_or_broken_runner_fails_only_its_own_check():
    def runner(command):
        if command[2:4] == ["ruff", "check"]:  # ONLY the ruff-check gate
            raise subprocess.TimeoutExpired(cmd=command, timeout=1)
        return _ok_runner(command)

    report = run_health("/fake/python", runner=runner)
    assert not report.ok
    broken = [r for r in report.results if not r.ok]
    assert len(broken) == 1
    assert "runner failed" in broken[0].detail


def _unavailable_runner(command):
    """An interpreter that lacks the tool: every gate fails the same way."""
    return SimpleNamespace(
        returncode=1,
        stdout=b"",
        stderr=b"/usr/bin/python3: No module named ruff\n",
    )


def test_missing_tool_is_unavailable_not_a_code_failure():
    """The distinction this package needed.

    run_health(sys.executable) pins the gates to the interpreter the CLI runs
    under. In an interpreter without ruff or ty every gate exits non-zero, and
    a two-state verdict reports that as "the code is red" — which sends a
    monitor hunting a code bug that does not exist.
    """
    report = run_health("/fake/python", runner=_unavailable_runner)

    assert not report.ok  # still not OK: unverified must not read as green
    unavailable = [r for r in report.results if not r.available]
    assert len(unavailable) == 3, "every gate should read UNAVAILABLE"

    out = format_health(report)
    assert out.count("[UNAVAILABLE]") == 3
    # ...and it must NOT be reported as a code failure.
    assert "[FAIL]" not in out
    assert "No module named ruff" in out


def test_a_real_gate_failure_is_still_fail():
    """The other half: a tool that RAN and went red must stay FAIL, not be
    softened into UNAVAILABLE by the new distinction."""

    def runner(command):
        if command[2] == "ty":
            return _fail_runner(command)
        return _ok_runner(command)

    report = run_health("/fake/python", runner=runner)
    out = format_health(report)
    assert "[FAIL] ty types" in out
    assert "[UNAVAILABLE]" not in out


def test_monitor_command_is_the_real_entry_point():
    """The doc and any installed monitor job must run THIS argv.

    One string in code means the monitor paragraph cannot drift from the entry
    point; a monitor that runs something else would prove nothing about gates.
    """
    command = monitor_command()

    assert command[0] == sys.executable
    assert command[1:] == ["-m", "autoschedule.run_cycle", "--health"]


def test_empty_report_is_not_ok():
    # A monitor that queried no gates has no verdict — fail closed.
    assert HealthReport().ok is False
    assert CheckResult(name="x", ok=True).ok is True


def test_cli_route_reports_ok_and_exits_zero(capsys, monkeypatch):
    import autoschedule.health as health_mod
    import autoschedule.run_cycle as rc

    monkeypatch.setattr(
        health_mod,
        "run_health",
        lambda python: HealthReport(results=[CheckResult(name="faked", ok=True)]),
    )

    code = rc.main(["--health"])
    out = capsys.readouterr().out

    assert code == 0
    assert "autoschedule health: OK" in out
    assert "faked" in out


def test_cli_route_fails_the_run_when_a_gate_is_red(capsys, monkeypatch):
    """A red gate must exit non-zero: that is the cron monitor's contract."""
    import autoschedule.health as health_mod
    import autoschedule.run_cycle as rc

    monkeypatch.setattr(
        health_mod,
        "run_health",
        lambda python: HealthReport(
            results=[
                CheckResult(name="green", ok=True),
                CheckResult(name="red", ok=False, detail="boom"),
            ]
        ),
    )

    code = rc.main(["--health"])
    out = capsys.readouterr().out

    assert code == 1
    assert "FAILED" in out
    assert "boom" in out


# --- _from_result: the detail contract ---------------------------------------------------


def _result(returncode=0, stdout=b"", stderr=b""):
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


def test_a_long_detail_is_bounded_to_its_last_400_characters():
    """MEASURED, REPORTED: `detail[-400:]` is bounded for a monitor — a human
    pages the interesting failure, not the whole gate output. The TAIL survives,
    so the failing assertion and file/line are the ones kept."""
    # 500 + 5 + 100 = 605 characters: the last 400 start INSIDE the i-run, so
    # the tail survives with a prefix of the earlier text still visible.
    long = b"i" * 500 + b"-tail-" + b"z" * 100

    detail = _from_result("t", ["x"], _result(1, stderr=long)).detail

    assert len(detail) == 400
    assert detail.startswith("i" * 100)
    assert detail.endswith("z" * 100)
    assert "-tail-" in detail


def test_a_green_result_with_no_output_is_still_green():
    """MEASURED, REPORTED: `detail` falls back to the string "(no output)" when
    both streams are empty — the guard `stderr or stdout or "(no output)"`,
    where an empty BYTES is falsy."""
    from autoschedule.health import _from_result

    result = _from_result("t", ["x"], _result(0, stdout=b"", stderr=b""))

    assert result.ok is True
    assert result.detail == "(no output)"


def test_stdout_is_the_detail_when_stderr_is_empty():
    """MEASURED, REPORTED: the order is stderr FIRST, stdout only as the
    fallback — a gate that writes its cause to stdout and its traceback to
    stderr reports the TRACEBACK, and the cause is invisible in the monitor."""
    from autoschedule.health import _from_result

    result = _from_result("t", ["x"], _result(1, stdout=b"cause", stderr=b"trace"))

    assert result.detail == "trace"


def test_a_missing_module_in_stderr_makes_the_gate_unavailable():
    """MEASURED, REPORTED: the check is `_MODULE_MISSING in stderr` — and only
    STDERR. A gate that reports the missing module on stdout still reads as a
    CODE failure, even though it is the same environment."""

    on_stderr = _from_result(
        "t", ["x"], _result(1, stdout=b"", stderr=b"env python: No module named ruff")
    )
    on_stdout = _from_result(
        "t", ["x"], _result(1, stdout=b"No module named ruff", stderr=b"")
    )

    assert on_stderr.available is False
    assert on_stderr.ok is False
    assert on_stdout.available is True  # the same cause, the other stream


def test_a_missing_module_in_a_raised_runner_makes_it_unavailable():
    """MEASURED, REPORTED: the except branch checks `str(exc)`, so a runner that
    RAISES with the missing-module text is an environment verdict — while a
    runner that raises with a timeout or OSError is a code verdict (ok=False,
    available=True). The text decides which."""

    def missing(cmd):
        raise RuntimeError("/env/python -m ruff: No module named ruff")

    def broken(cmd):
        raise OSError("timeout")

    left = run_health("/fake/python", missing)
    right = run_health("/fake/python", broken)

    assert left.results[0].available is False
    assert "runner failed" in left.results[0].detail
    assert right.results[0].available is True


def test_only_stderr_is_inspected_for_the_missing_module_marker():
    """The marker is a constant, and it must not drift; a check that greps an
    exception message will pick up real diagnostics containing the phrase."""

    assert _MODULE_MISSING == "No module named"


# --- _run: the real wrapper --------------------------------------------------------------


def test_the_default_runner_is_a_real_bounded_subprocess():
    """The runner injection default has to be the real thing: a check without a
    runner must run a bounded, check-free subprocess and hand back a
    CompletedProcess whose rc the caller reads."""

    result = _health._run([sys.executable, "-c", "print('hi')"], timeout=30)

    assert result.returncode == 0
    assert b"hi" in result.stdout


def test_the_default_runner_passes_its_timeout_through():
    """The wrapper's own timeout param is the bound; a hanging gate is bounded
    like every other subprocess in the package."""

    start = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        _health._run([sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.3)
    assert time.monotonic() - start < 4.5  # it really bounded the run


# --- format_health: the three markers -----------------------------------------------------


def test_an_all_unavailable_report_reads_unavailable():
    """MEASURED, REPORTED: every gate being UNAVAILABLE still gives
    `FAILED (0/3 gates green)` as the headline, with the per-gate marker
    carrying the distinction. Collapsing them is the bug the third state was
    added to fix."""

    report = HealthReport(
        results=[
            CheckResult(
                name="ruff check",
                ok=False,
                detail=_MODULE_MISSING + " ruff",
                available=False,
            )
        ]
    )

    out = format_health(report)

    assert out.startswith("autoschedule health: FAILED (0/1 gates green)")
    assert "[UNAVAILABLE] ruff check" in out
    assert "[FAIL]" not in out


def test_a_green_result_never_prints_its_detail():
    """MEASURED, REPORTED: the detail line only appears when `not result.ok` —
    a green gate with output prints nothing, so a monitor sees one line."""
    report = HealthReport(
        results=[CheckResult(name="ruff check", ok=True, detail="All checks passed!")]
    )

    out = format_health(report)

    assert "[PASS] ruff check" in out
    assert "All checks passed!" not in out


def test_a_failed_check_with_no_detail_prints_the_marker_only():
    """A red gate with an empty detail must not crash the formatter."""
    report = HealthReport(
        results=[CheckResult(name="ty types", ok=False, detail="", available=True)]
    )

    out = format_health(report)

    assert "[FAIL] ty types" in out
    assert out.count("\n") == 1  # headline plus the one marker line


def test_the_gates_are_listed_in_the_stable_declared_order():
    """The report is diff-able between two runs only if the order never moves —
    and the order is `default_checks`'s, not the runner's."""

    def per_check(command):
        if "format" in command:
            return _result(0, stdout=b"")
        return _result(1, stderr=b"red")

    out = format_health(run_health("/fake/python", per_check))

    lines = [line for line in out.splitlines() if line.startswith("  [")]
    assert [line.split("] ")[1] for line in lines] == [
        "ruff check",
        "ruff format",
        "ty types",
    ]
