"""``hermes approvals history`` / ``revoke`` — what was asked, what was answered, what then ran.

Each row joins one dangerous-command approval to the result of the call it gated, so an approval
whose command then failed reads "approved by you · failed (exit 1)", never as a success. The
standing-grant column is read from ``command_allowlist`` NOW, apart from the decision, so revoking
a grant changes only that column: the original record stays as it was.

Nothing new is logged. The rows are the terminal tool results already kept in the session store,
so they stay local and age out with their sessions; commands are shown through the secret
redactor and shortened.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable, Optional

from agent.i18n import t
from agent.redact import redact_sensitive_text
from approval.gate import revoke_permanent_allowlist_entry, standing_grants
from hermes_cli.approvals_suggest import _bare_call_id, _iter_terminal_calls, _shown_store, _store_target
from persistence_assembly import open_persistence_reader


class Decision(str, Enum):
    YOU_APPROVED = "you_approved"
    SMART_APPROVED = "smart_approved"
    EARLIER_GRANT = "earlier_grant"
    DENIED = "denied"
    NO_ANSWER = "no_answer"
    BLOCKED = "blocked"


class Execution(str, Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    BACKGROUND = "background"
    NOT_RUN = "not_run"


# The ``approval`` note tools/terminal_tool.py attaches to a command that ran after a guard flagged it.
_NOTE_DECISIONS: tuple[tuple[re.Pattern, Decision], ...] = (
    (re.compile(r"Command required approval \(.*\) and was approved by the user", re.DOTALL), Decision.YOU_APPROVED),
    (re.compile(r"Command was flagged \(.*\) and auto-approved by smart approval\.", re.DOTALL), Decision.SMART_APPROVED),
    (re.compile(r"Command was flagged \(.*\) and auto-approved by ", re.DOTALL), Decision.EARLIER_GRANT),
)
# The refusal texts approval/gate.py returns when a flagged command did not run.
_REFUSAL_DECISIONS: tuple[tuple[re.Pattern, Decision], ...] = (
    (re.compile(r"\bdenied\b", re.IGNORECASE), Decision.DENIED),
    (re.compile(r"timed out|no response|without user response", re.IGNORECASE), Decision.NO_ANSWER),
    (re.compile(r"^BLOCKED", re.IGNORECASE), Decision.BLOCKED),
)
_COMMAND_WIDTH = 72


@dataclass(frozen=True)
class HistoryRow:
    """One approval decision and what became of the call it gated."""

    at: float
    session_id: str
    command: str            # redacted, shortened
    decision: Decision
    execution: Execution
    exit_code: Optional[int]
    grants: tuple[str, ...]  # command_allowlist entries that would let it run without asking today


def _result_payload(content: str) -> Optional[dict]:
    """The terminal tool's own JSON at the head of a stored result (hints and notices follow it)."""
    try:
        payload = json.JSONDecoder().raw_decode(content or "")[0]
    except (TypeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _first_match(text: str, table) -> Optional[Decision]:
    return next((decision for pattern, decision in table if pattern.search(text)), None)


def classify(payload: dict) -> Optional[tuple[Decision, Execution, Optional[int]]]:
    """``(decision, execution, exit_code)`` for one stored terminal result, or None when no approval
    decided it (an ordinary run, or a request still waiting for its answer)."""
    note = payload.get("approval")
    if isinstance(note, str):
        decision = _first_match(note, _NOTE_DECISIONS)
        if decision is None:
            return None
        exit_code = payload.get("exit_code")
        if not isinstance(exit_code, int):
            return decision, Execution.BACKGROUND, None
        if note.rstrip(".").endswith("then interrupted"):
            return decision, Execution.INTERRUPTED, exit_code
        return decision, (Execution.SUCCEEDED if exit_code == 0 else Execution.FAILED), exit_code
    if payload.get("status") != "blocked":
        return None
    decision = _first_match(str(payload.get("error") or ""), _REFUSAL_DECISIONS)
    return (decision, Execution.NOT_RUN, None) if decision else None


def _shown_command(command: str) -> str:
    shown = " ".join(redact_sensitive_text(command, force=True).split())
    return shown if len(shown) <= _COMMAND_WIDTH else shown[: _COMMAND_WIDTH - 1] + "…"


def read_history(db_path: Optional[Path] = None, days: int = 30, limit: int = 50) -> list[HistoryRow]:
    """The newest ``limit`` approval decisions of the last ``days`` days (0 = all), oldest first."""
    path = _store_target(db_path)
    if path is None:
        return []
    since_ts = 0.0 if days <= 0 else time.time() - days * 86400
    rows: list[HistoryRow] = []
    with open_persistence_reader(path) as store:
        # Calls are matched over all history: an approval wait can carry a result past the cutoff, not its call.
        commands = {(sid, call_id): command for sid, call_id, command in _iter_terminal_calls(store.messages, 0.0)}
        for session_id, tool_call_id, content, at in store.messages.terminal_approval_results(since_ts=since_ts):
            payload = _result_payload(content)
            verdict = classify(payload) if payload else None
            command = commands.get((session_id, _bare_call_id(tool_call_id)))
            if verdict is None or command is None:
                continue
            decision, execution, exit_code = verdict
            rows.append(HistoryRow(
                at=float(at), session_id=session_id, command=_shown_command(command), decision=decision,
                execution=execution, exit_code=exit_code, grants=standing_grants(command)))
    return rows[-limit:] if limit > 0 else rows


def _ran_label(row: HistoryRow) -> str:
    return t(f"approvals_history.ran.{row.execution.value}", code=row.exit_code)


def _render_text(rows: Iterable[HistoryRow], days: int) -> None:
    rows = list(rows)
    if not rows:
        print(t("approvals_history.empty", days=days) if days > 0 else t("approvals_history.empty_all"))
        return
    print(t("approvals_history.header", count=len(rows)))
    print()
    for row in rows:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(row.at))
        grant = ", ".join(row.grants) if row.grants else t("approvals_history.grant.none")
        print(f"  {when}  {row.command}")
        print(f"    {t('approvals_history.col.decision')}: {t(f'approvals_history.decision.{row.decision.value}')}"
              f" · {t('approvals_history.col.ran')}: {_ran_label(row)}"
              f" · {t('approvals_history.col.grant')}: {grant}")
    print()
    if any(row.grants for row in rows):
        print(t("approvals_history.revoke_hint"))
    print(t("approvals_history.retention"))


def history_command(args) -> int:
    """Entry point for ``hermes approvals history``."""
    db = getattr(args, "db", None)
    if _store_target(db) is None:
        print(t("approvals_history.no_store", path=_shown_store(db)))
        return 1
    days = getattr(args, "days", 30)
    rows = read_history(db, days=days, limit=getattr(args, "limit", 50))
    if getattr(args, "json", False):
        print(json.dumps({"days": days, "decisions": [
            {**asdict(row), "decision": row.decision.value, "execution": row.execution.value, "grants": list(row.grants)}
            for row in rows]}, indent=2))
        return 0
    _render_text(rows, days)
    return 0


def revoke_command(args) -> int:
    """Entry point for ``hermes approvals revoke <entry>``."""
    entry = getattr(args, "entry", "")
    if not revoke_permanent_allowlist_entry(entry):
        print(t("approvals_history.revoke_missing", entry=entry))
        return 1
    print(t("approvals_history.revoked", entry=entry))
    return 0
