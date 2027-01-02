"""Turn-end guard for kanban workers, which must end with a terminal board tool that hands
the card to whoever owns it next (``kanban_complete``, ``kanban_block``,
``kanban_request_review``, ``kanban_request_changes``, ``kanban_schedule``). Some models narrate the next step
and stop with no tool calls; Hermes treats that as a clean exit → ``rc=0`` → dispatcher
``protocol_violation``. Only nudge for a missing handoff. End the turn when a new receipt
confirms the worker handed off the card.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Iterable, Optional

from agent.delegation_context import owned_kanban_task
from agent.kanban_turn_recovery import _kanban_db_path
from session_rules.turns import coalesce_tool_call_id

logger = logging.getLogger(__name__)


# Every tool that ends this worker's responsibility for the card, not just the two that
# close it out: ``kanban_request_review`` moves it to ``review`` (hermes_cli/goals/kanban_loop.py's continuation /
# finalize prompts tell builders to call it) and ``kanban_request_changes`` returns it to
# ``ready`` (the sdlc-review skill tells reviewers to). Nudging after either asks a worker
# that did the right thing to ``kanban_complete`` a card it must not close.
_TERMINAL_KANBAN_TOOLS = {
    "kanban_complete": "completed",
    "kanban_block": "blocked",
    "kanban_schedule": "scheduled",
    "kanban_request_review": "review_requested",
    "kanban_request_changes": "changes_requested",
}

_DEFAULT_MAX_ATTEMPTS = 2


def kanban_stop_nudge_enabled() -> bool:
    """On when ``HERMES_KANBAN_TASK`` is set for the dispatcher-owned worker, unless
    ``HERMES_KANBAN_STOP_NUDGE`` disables it. In-process delegate_task children and cron runs
    inherit the env var but own no board task and carry no kanban toolset."""
    if (os.environ.get("HERMES_KANBAN_STOP_NUDGE") or "").strip().lower() in {"0", "false", "no", "off"}:
        return False
    return bool(owned_kanban_task())


def _tool_call_name(tc: Any) -> str:
    """Tool name from a dict or object tool call (``function.name`` first, then ``name``)."""
    if isinstance(tc, dict):
        fn = tc.get("function")
        return str((fn.get("name") if isinstance(fn, dict) else tc.get("name")) or "")
    fn = getattr(tc, "function", None)
    return str((getattr(fn, "name", "") if fn is not None else getattr(tc, "name", "")) or "")


def _paired_result(call: Any, row: Any) -> dict:
    """Only a native result paired to this call can confirm a handoff or a pre-dispatch veto."""
    call_id = coalesce_tool_call_id(call)
    if not (
        call_id and isinstance(row, dict) and row.get("role") == "tool"
        and row.get("name") == _tool_call_name(call) and row.get("tool_call_id") == call_id
        and isinstance(row.get("content"), str)
    ):
        return {}
    # The executor can append a budget notice before the row is flushed.
    try:
        body = json.loads(row["content"].partition("\n\n[SYSTEM NOTICE — iteration budget checkpoint]")[0])
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _closed_run_reply(task: str, run: int, outcome: str) -> Optional[str]:
    """Confirm the original run even if a reviewer or implementer has already claimed the next one.

    A result transform can rewrite the tool response and a pre-hook can change the arguments.
    Use the actual handoff on the pinned board for both confirmation and the final text.
    """
    db = _kanban_db_path()
    lock = os.environ.get("HERMES_KANBAN_CLAIM_LOCK", "")
    if not db or not lock.strip():
        return None
    try:
        with closing(sqlite3.connect(Path(db).absolute().as_uri() + "?mode=ro", uri=True)) as conn:
            row = conn.execute(
                "SELECT summary FROM task_runs WHERE id = ? AND task_id = ? AND claim_lock = ? "
                "AND ended_at IS NOT NULL AND outcome = ?", (run, task, lock, outcome),
            ).fetchone()
    except (OSError, sqlite3.Error):
        logger.warning("Could not confirm Kanban handoff for %s run %s", task, run, exc_info=True)
        return None
    if row is None:
        return None
    return row[0] or f"Kanban recorded {outcome.replace('_', ' ')} for task {task}."


def accepted_handoff_reply(assistant: dict, messages: list[dict]) -> Optional[str]:
    """Only short-circuit a single fresh terminal call outside goal-mode verification."""
    calls = assistant.get("tool_calls") or []
    if len(calls) != 1 or len(messages) < 2 or messages[-2] is not assistant:
        return None
    outcome = _TERMINAL_KANBAN_TOOLS.get(_tool_call_name(calls[0]))
    if not outcome or os.environ.get("HERMES_KANBAN_GOAL_MODE"):
        return None
    task = owned_kanban_task()
    result = messages[-1]
    receipt = _paired_result(calls[0], result)
    run = receipt.get("run_id")
    if not (
        task and receipt.get("ok") is True and "error" not in receipt
        and not result.get("effect_disposition") and receipt.get("task_id") == task
        and type(run) is int and run > 0 and str(run) == os.environ.get("HERMES_KANBAN_RUN_ID")
    ):
        return None
    return _closed_run_reply(task, run, outcome)


def _vetoed_completion(call: Any, row: Any) -> bool:
    """A generic error or a missing receipt says nothing about whether the call ran."""
    body = _paired_result(call, row)
    return (
        body.get("kanban_dispatch") == "vetoed" and bool(body.get("error"))
        and "ok" not in body and row.get("effect_disposition") == "none"
    )


def session_called_kanban_terminal(messages: Iterable[dict] | None) -> bool:
    """Suppress another handoff unless every attempt was vetoed before dispatch."""
    stream = iter(messages or ())
    for msg in stream:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "tool" and msg.get("name") in _TERMINAL_KANBAN_TOOLS:
            return True
        if msg.get("role") != "assistant":
            continue
        calls = msg.get("tool_calls") or []
        if not any(_tool_call_name(tc) in _TERMINAL_KANBAN_TOOLS for tc in calls):
            continue
        if len(calls) != 1 or _tool_call_name(calls[0]) != "kanban_complete":
            return True
        if not _vetoed_completion(calls[0], next(stream, None)):
            return True
    return False


def build_kanban_stop_nudge(
    *,
    messages: Iterable[dict] | None = None,
    attempts: int = 0,
    max_attempts: int = _DEFAULT_MAX_ATTEMPTS,
    task_id: Optional[str] = None,
) -> Optional[str]:
    """Synthetic follow-up when a kanban worker exits without a terminal tool; ``None`` when
    the guard should not fire (not a kanban worker, already completed/blocked, budget exhausted)."""
    if (
        not kanban_stop_nudge_enabled()
        or attempts >= max_attempts
        or session_called_kanban_terminal(messages)
    ):
        return None

    tid = (task_id or os.environ.get("HERMES_KANBAN_TASK") or "").strip() or "this task"
    # Call-shaped examples can be copied as prose, leaving the card running.
    return (
        f"[System: Task `{tid}` still needs a board handoff. Use a native tool call with JSON arguments. "
        "The task is implicit. Omit task_id. Do not print code or repeat completed work. "
        "Correct any rejected arguments and finish remaining deliverables. "
        "Use kanban_complete with a summary and any required artifacts for finished work or approval, "
        "kanban_request_review for same-card review, kanban_request_changes for rework, "
        "kanban_schedule for a planned wait, or kanban_block with a reason for an external blocker. "
        "Only a successful tool receipt confirms the handoff.]"
    )


__all__ = ["accepted_handoff_reply", "build_kanban_stop_nudge", "kanban_stop_nudge_enabled",
           "session_called_kanban_terminal"]
