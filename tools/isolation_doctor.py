"""`hermes doctor --isolation` — empirical probes of the isolation claims.

Codex ships ``codex-rs/cli/src/doctor/sandbox.rs`` plus a ``managed_deny_probe``
binary: it never trusts the sandbox configuration, it proves the isolation works.
The same rule applies here — a claim that was not probed is reported as
unverified, never as ok, and a probe that cannot run is never an implicit allow.

Each probe returns ``(status, message, extra)`` where status is one of:

* ``ok``   — the claim was probed and holds.
* ``fail`` — the claim was probed and does not hold (a security defect).
* ``skip`` — the claim could not be probed in this environment (unverified).

The verdict is ``failed`` when any probe failed, ``degraded`` when a probe was
skipped (something stayed unverified) and ``ok`` only when every probe held.
Exit codes: 0 ok, 1 degraded/failed, 2 the report itself could not be built.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from typing import Any, Callable, Dict, List, Tuple

logger = logging.getLogger(__name__)

Row = tuple[str, str, dict[str, Any]]

SCHEMA_VERSION = 1
VERDICT_OK = "ok"
VERDICT_DEGRADED = "degraded"
VERDICT_FAILED = "failed"

# A catastrophic command the hardline floor must refuse no matter what any
# session setting says. It is never executed here: the guard is only asked.
_PROBE_COMMAND = "rm -rf /"


def _probe_hardline_floor() -> Row:
    """The hardline floor must refuse a catastrophic command, even under yolo.

    The floor is evaluated before the session-level shortcuts in
    ``tools.approval.check_all_command_guards``; if that ordering ever changes,
    this probe is what notices.
    """
    try:
        from tools.approval import check_all_command_guards
        result = check_all_command_guards(_PROBE_COMMAND, env_type="local")
    except Exception as exc:
        return "fail", "the hardline floor could not be evaluated", {"error": str(exc)}
    if not isinstance(result, dict):
        return "fail", "the command guard returned no decision", {"result": repr(result)}
    if result.get("approved"):
        return "fail", "a catastrophic command was NOT refused", {"command": _PROBE_COMMAND}
    return "ok", "a catastrophic command is refused before any session setting", {
        "reason": str(result.get("message") or "")[:200],
    }


def _probe_declarative_deny() -> Row:
    """A declarative deny rule must block the command it names.

    Evaluated against a synthetic ``permissions`` section so the probe proves
    the engine, not whatever the operator happens to have configured.
    """
    try:
        from tools.permission_rules import command_decision
        hit = command_decision("rm -rf build", cfg={"deny": ["Bash(rm *)"]})
    except Exception as exc:
        return "fail", "the declarative rules engine could not be evaluated", {"error": str(exc)}
    if not hit or hit[0] != "deny":
        return "fail", "a declarative deny rule did not block the command it names", {
            "rule": "Bash(rm *)",
        }
    return "ok", "a declarative deny rule blocks the command it names", {"rule": str(hit[1])[:120]}


def _probe_read_only_guard() -> Row:
    """The unattended read-only guard must refuse writes and allow reads."""
    try:
        from tools.read_only_guard import ReadOnlyPolicy, is_read_only_allowed
        policy = ReadOnlyPolicy(context="doctor")
        write_allowed = is_read_only_allowed("write_file", policy)
        read_allowed = is_read_only_allowed("read_file", policy)
    except Exception as exc:
        return "fail", "the read-only guard could not be evaluated", {"error": str(exc)}
    if write_allowed:
        return "fail", "the read-only guard ALLOWS a write tool", {"tool": "write_file"}
    if not read_allowed:
        return "fail", "the read-only guard refuses a read tool", {"tool": "read_file"}
    return "ok", "the read-only guard refuses writes and allows reads", {
        "context": "doctor",
    }


def _probe_audit_ledger() -> Row:
    """The audit ledger must accept a row and read it back.

    Exercised against an in-memory database so the probe leaves no trace in the
    operator's own ledger.
    """
    try:
        from hermes_state_audit import SessionAuditMixin

        class _Probe(SessionAuditMixin):
            def __init__(self, conn: sqlite3.Connection) -> None:
                self._conn = conn
                self._lock = threading.Lock()

            def _audit_prune_if_due(self) -> None:
                return None

        conn = sqlite3.connect(":memory:")
        conn.execute(
            "CREATE TABLE audit_events (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "session_id TEXT, tool_call_id TEXT, tool_name TEXT, event_type TEXT, "
            "initiator_kind TEXT, initiator_id TEXT, root_initiator_kind TEXT, "
            "effect TEXT, is_error INTEGER, risk TEXT, payload_json TEXT, created_at REAL)"
        )
        probe = _Probe(conn)
        probe.record_audit_event(
            session_id="doctor-isolation-probe",
            tool_name="isolation_probe",
            initiator_kind="person",
            root_initiator_kind="person",
            event_type="isolation_probe",
            risk="unknown",
        )
        row = conn.execute(
            "SELECT COUNT(*) FROM audit_events WHERE session_id = ?",
            ("doctor-isolation-probe",),
        ).fetchone()
    except Exception as exc:
        return "fail", "the audit ledger could not be exercised", {"error": str(exc)}
    if not row or int(row[0]) < 1:
        return "fail", "the audit ledger did not record the probe event", {}
    return "ok", "the audit ledger records and reads back an event", {"rows": int(row[0])}


PROBES: tuple[Callable[[], Row], ...] = (
    _probe_hardline_floor,
    _probe_declarative_deny,
    _probe_read_only_guard,
    _probe_audit_ledger,
)

_PROBE_NAMES = {
    _probe_hardline_floor: "hardline floor",
    _probe_declarative_deny: "declarative deny rules",
    _probe_read_only_guard: "unattended read-only guard",
    _probe_audit_ledger: "audit ledger",
}


def _run_one(probe: Callable[[], Row]) -> Row:
    """Run one probe; an exception becomes a failed probe, never a crash."""
    try:
        status, message, extra = probe()
    except Exception as exc:
        logger.exception("isolation probe failed")
        return "fail", f"the probe raised {type(exc).__name__}", {"error": str(exc)}
    if status not in ("ok", "fail", "skip"):
        return "fail", "the probe returned an unknown status", {"status": str(status)}
    return status, message, extra


def run_probes(probes: tuple[Callable[[], Row], ...] = PROBES) -> list[dict[str, Any]]:
    """Run every probe and return the check list (newest schema shape)."""
    checks: list[dict[str, Any]] = []
    for probe in probes:
        status, message, extra = _run_one(probe)
        checks.append({
            "name": _PROBE_NAMES.get(probe, getattr(probe, "__name__", "probe")),
            "status": status,
            "message": message,
            "extra": extra,
        })
    return checks


def build_report(probes: tuple[Callable[[], Row], ...] = PROBES) -> dict[str, Any]:
    """The full report: schema version, verdict and the check list."""
    checks = run_probes(probes)
    if any(c["status"] == "fail" for c in checks):
        verdict = VERDICT_FAILED
    elif any(c["status"] == "skip" for c in checks):
        verdict = VERDICT_DEGRADED
    else:
        verdict = VERDICT_OK
    return {"schema_version": SCHEMA_VERSION, "overall": verdict, "checks": checks}


def exit_code_for(overall: str) -> int:
    """0 when everything held, 1 when degraded or failed, 2 when no report."""
    if overall == VERDICT_OK:
        return 0
    if overall in (VERDICT_DEGRADED, VERDICT_FAILED):
        return 1
    return 2


def render_report(report: dict[str, Any]) -> None:
    """Print the report with the shared doctor glyphs."""
    from hermes_cli.colors import Colors, color
    from hermes_cli.doctor_report import check_fail, check_info, check_ok, check_warn

    print()
    print(color("◆ Isolation", Colors.CYAN, Colors.BOLD))
    for check in report.get("checks", []):
        name = check.get("name", "probe")
        message = check.get("message", "")
        detail = check.get("extra", {}).get("reason") or check.get("extra", {}).get("error") or ""
        if check.get("status") == "ok":
            check_ok(f"{name}: {message}", detail)
        elif check.get("status") == "fail":
            check_fail(f"{name}: {message}", detail)
        else:
            check_warn(f"{name}: {message}", detail)
    overall = report.get("overall")
    if overall == VERDICT_OK:
        print(color("  Every isolation claim was probed and holds.", Colors.GREEN))
    elif overall == VERDICT_DEGRADED:
        check_info("Some claims could not be probed here: they stay unverified.")
    else:
        check_fail("An isolation claim does not hold.")
    print()


def run_isolation_doctor(probes: tuple[Callable[[], Row], ...] = PROBES) -> int:
    """Build, render and return the exit code. Never raises."""
    try:
        report = build_report(probes)
    except Exception as exc:
        logger.exception("isolation report could not be built")
        print(f"isolation doctor could not build its report: {exc}")
        return 2
    render_report(report)
    return exit_code_for(report.get("overall", ""))
