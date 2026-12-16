"""Health checks: one read-only command over the repo's own quality gates.

The gates exist (ruff check, ruff format, the ``ty`` type-gate) but an operator
had to know all three invocations — and a cron monitor had no single verdict to
watch. This bundles them into bounded subprocess runs and returns one compact
report; it never writes, never consults an execution gate, and a runner that
hangs is bounded like every other subprocess in this package.

Also carries :func:`monitor_command` — the argv a cron phase-1 monitor runs —
so the design doc and any installed monitor job share one string with the code
instead of transcribing it.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass, field
from typing import Callable, Optional

HEALTH_TIMEOUT_SECONDS = 300.0


@dataclass
class CheckResult:
    """One gate's verdict.

    ``available`` separates "this gate ran and the code is red" from "this
    gate could not run at all here". Without it a monitor verdict about the
    code and a verdict about the invoking interpreter are the same word, and
    every run in an interpreter without the tools reads as a code failure.
    """

    name: str
    ok: bool
    detail: str = ""
    returncode: Optional[int] = None
    available: bool = True


@dataclass
class HealthReport:
    """All gates, in a stable order — diff-able between two runs."""

    results: list[CheckResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(r.ok for r in self.results) if self.results else False


def _run(command: list[str], timeout: float = HEALTH_TIMEOUT_SECONDS):
    """Run a gate off any event loop, bounded, check-free (callers read rc)."""
    return subprocess.run(
        command,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


# An interpreter that lacks the tool fails every gate with this, which is a
# statement about the INVOKING ENVIRONMENT, not about the code under test.
_MODULE_MISSING = "No module named"


def _from_result(name: str, command: list[str], result) -> CheckResult:
    stderr = (result.stderr or b"").decode(errors="replace").strip()
    stdout = (result.stdout or b"").decode(errors="replace").strip()
    detail = stderr or stdout or "(no output)"
    unavailable = _MODULE_MISSING in stderr
    return CheckResult(
        name=name,
        ok=result.returncode == 0,
        detail=detail[-400:],  # bounded: a monitor reads it, a human pages it
        returncode=result.returncode,
        available=not unavailable,
    )


def default_checks(python: str) -> list[tuple[str, list[str]]]:
    """The repo's own gates over THIS package, pinned to one interpreter."""
    return [
        (
            "ruff check",
            [python, "-m", "ruff", "check", "autoschedule/", "tests/autoschedule/"],
        ),
        (
            "ruff format",
            [
                python,
                "-m",
                "ruff",
                "format",
                "--check",
                "autoschedule/",
                "tests/autoschedule/",
            ],
        ),
        ("ty types", [python, "-m", "ty", "check", "autoschedule/"]),
    ]


def run_health(
    python: str,
    runner: Optional[Callable[[list[str]], object]] = None,
) -> HealthReport:
    """Run every default check; a raising/hanging runner fails that check only."""
    runner = runner or _run
    report = HealthReport()
    for name, command in default_checks(python):
        try:
            report.results.append(_from_result(name, command, runner(command)))
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:  # timeout, OSError, missing tool — bounded verdict
            # A tool the runner could not even start is an environment verdict,
            # not a gate verdict; it must not read as "the code is red".
            missing = _MODULE_MISSING in str(exc)
            report.results.append(
                CheckResult(
                    name=name,
                    ok=False,
                    detail=f"runner failed: {exc}",
                    available=not missing,
                )
            )
    return report


def monitor_command() -> list[str]:
    """The argv a cron phase-1 monitor runs — one source, doc + job share it.

    Keeping the string here means the CRON_INTEGRATION monitor paragraph and
    any installed monitor job cannot drift apart from the real entry point.
    """
    return [sys.executable, "-m", "autoschedule.run_cycle", "--health"]


def format_health(report: HealthReport) -> str:
    """One screen, stable order; failures loud and last.

    Three markers, not two, because the distinction is what a monitor needs:
    PASS the gate ran and the code is fine, FAIL the gate ran and the code is
    red, UNAVAILABLE the gate could not run here at all. Collapsing the last
    two is what made an interpreter without ruff report a broken codebase.
    """
    lines = [
        f"autoschedule health: {'OK' if report.ok else 'FAILED'} "
        f"({sum(1 for r in report.results if r.ok)}/{len(report.results)} gates green)"
    ]
    for result in report.results:
        if result.ok:
            marker = "PASS"
        elif not result.available:
            marker = "UNAVAILABLE"
        else:
            marker = "FAIL"
        lines.append(f"  [{marker}] {result.name}")
        if not result.ok and result.detail:
            lines.append(f"         {result.detail}")
    return "\n".join(lines)
