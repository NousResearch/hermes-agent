"""The health surface: gates bundled, runner-injected, bounded.

No gate is executed here — the runner is injected so a check that passes,
fails loudly (with its output) or hangs (bounded) is proven without spending
seconds of subprocess time per unit test.
"""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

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
