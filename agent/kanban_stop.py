"""Turn-end guard for kanban workers, which must end with a terminal board tool that hands
the card to whoever owns it next (``kanban_complete``, ``kanban_block``,
``kanban_request_review``, ``kanban_request_changes``). Some models narrate the next step
and stop with no tool calls; Hermes treats that as a clean exit → ``rc=0`` → dispatcher
``protocol_violation``. Policy-only: return a bounded synthetic nudge so the loop continues
instead of exiting.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Iterable, Optional

from agent.delegation_context import owned_kanban_task

logger = logging.getLogger(__name__)


# Every tool that ends this worker's responsibility for the card, not just the two that
# close it out: ``kanban_request_review`` moves it to ``review`` (hermes_cli/goals/kanban_loop.py's continuation /
# finalize prompts tell builders to call it) and ``kanban_request_changes`` returns it to
# ``ready`` (the sdlc-review skill tells reviewers to). Nudging after either asks a worker
# that did the right thing to ``kanban_complete`` a card it must not close.
_TERMINAL_KANBAN_TOOLS = frozenset({
    "kanban_complete",
    "kanban_block",
    "kanban_schedule",
    "kanban_request_review",
    "kanban_request_changes",
})

_DEFAULT_MAX_ATTEMPTS = 2

# ``task_runs.outcome`` values that mean this worker already handed the card off durably,
# so a transcript that lost the tool call to context compression still ended correctly.
# ``crashed`` / ``timed_out`` / ``spawn_failed`` / ``gave_up`` / ``reclaimed`` / NULL are not
# handoffs: a worker that died without a terminal call still gets the nudge.
_TERMINAL_BOARD_OUTCOMES = frozenset({
    "completed",
    "blocked",
    "review_requested",
    "changes_requested",
})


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


def session_called_kanban_terminal(messages: Iterable[dict] | None) -> bool:
    """True if this conversation already invoked a terminal kanban tool."""
    for msg in filter(lambda m: isinstance(m, dict), messages or ()):
        role = msg.get("role")
        if role == "assistant" and any(
            _tool_call_name(tc) in _TERMINAL_KANBAN_TOOLS for tc in msg.get("tool_calls") or []
        ):
            return True
        if role == "tool" and str(msg.get("name") or "") in _TERMINAL_KANBAN_TOOLS:
            return True
    return False


def board_handoff_already_recorded(task_id: str) -> bool:
    """True when the newest ``task_runs`` row for ``task_id`` already ended in a handoff.

    Compression prunes old ``messages``, so the assistant/tool pair that carried
    ``kanban_complete`` / ``kanban_block`` / ``kanban_request_review`` /
    ``kanban_request_changes`` can be gone by turn end while the outcome is still on the
    board. Read-only by contract: a missing board, an old schema, a locked DB or any other
    read failure returns ``False`` so the caller keeps today's nudge instead of raising.
    """
    tid = (task_id or "").strip()
    if not tid:
        return False
    try:
        from hermes_cli import kanban_db, kanban_db_connect

        # Never let a worker with no board on disk create one just to answer this.
        if not kanban_db.kanban_db_path().exists():
            return False
        with kanban_db_connect.connect_closing() as conn:
            run = kanban_db.latest_run(conn, tid)
        return bool(run is not None and (run.outcome or "") in _TERMINAL_BOARD_OUTCOMES)
    except Exception:
        logger.debug(
            "kanban board unreadable for task %s; keeping the stop nudge", tid, exc_info=True
        )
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

    tid = (task_id or os.environ.get("HERMES_KANBAN_TASK") or "").strip()
    # Cheap in-memory detector already ran above; only a worker whose live transcript has
    # no terminal call falls back to the board. Compression can prune that call after a
    # correct handoff, while ``task_runs.outcome`` stays durable.
    if tid and board_handoff_already_recorded(tid):
        return None
    tid = tid or "this task"
    # Reached only when neither the live transcript nor the board records a handoff, so it
    # never tells a worker to close a card it already sent to review.
    return (
        "[System: You are a Hermes kanban worker. A plain-text reply is NOT a "
        "terminal state for the board.\n\n"
        f"Task `{tid}` has not been handed off: this session made no terminal board "
        "call (`kanban_complete` / `kanban_request_review` / `kanban_block`). Ending now "
        "causes a protocol violation (clean exit with the card still `running`).\n\n"
        "Do this immediately in your next response — do not narrate intent:\n"
        "1. Finish any remaining deliverable (write the required file(s) now).\n"
        "2. Call `kanban_complete(summary=..., artifacts=[...])` if the work is done "
        "and needs no review, `kanban_request_review(summary=...)` if it is a code "
        "change that needs same-card review, OR `kanban_block(reason=...)` if you are "
        "blocked. Reviewers approve with `kanban_complete` or send the card back with "
        "`kanban_request_changes(reason=...)`.\n\n"
        "Never end a turn with only a promise of future action. Repeated "
        "protocol violations will block this task and require manual intervention.]"
    )


__all__ = [
    "board_handoff_already_recorded",
    "build_kanban_stop_nudge",
    "kanban_stop_nudge_enabled",
    "session_called_kanban_terminal",
]
