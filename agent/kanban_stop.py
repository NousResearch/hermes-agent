"""Turn-end guard for Kanban workers.

Workers must end with a terminal board transition. Some models narrate the next
step and stop with no tool calls; Hermes treats that as a clean exit → ``rc=0``
→ dispatcher ``protocol_violation``. A review handoff is also terminal for the
implementer's run, even though a reviewer may claim the same card immediately.
"""

from __future__ import annotations

import os
from typing import Any, Iterable, Optional

from agent.delegation_context import owned_kanban_task


# These transitions close the current worker run. In particular, a review
# handoff is not an invitation for the implementer to call complete/block after
# another profile has claimed the reviewer run.
_TERMINAL_KANBAN_TOOLS = frozenset({
    "kanban_complete", "kanban_block", "kanban_request_review", "kanban_request_changes",
})

_DEFAULT_MAX_ATTEMPTS = 2


def _worker_run_status(task_id: str) -> Optional[str]:
    """Return the lifecycle status as seen by this worker's run.

    ``tasks.status`` is shared by successive profiles: after an implementer
    requests review, a reviewer can change the same card back to ``running``
    while the implementer's run remains terminal with outcome
    ``review_requested``. Use the spawn-time run id and the run-aware Kanban
    lookup so the old process never treats the successor's status as its own.
    ``None`` means the lookup is unavailable and callers may use the legacy
    message-history fallback.
    """
    raw_run_id = (os.environ.get("HERMES_KANBAN_RUN_ID") or "").strip()
    if not raw_run_id:
        return None
    try:
        run_id = int(raw_run_id)
    except (TypeError, ValueError):
        return None

    try:
        from hermes_cli import kanban_db as kb
        from hermes_cli import kanban_db_connect as kbc

        with kbc.connect_closing() as conn:
            return kb.goal_run_status(conn, task_id, run_id)
    except Exception:
        # The turn-end guard must never wedge a worker because a read-only
        # diagnostic lookup failed. The caller falls back to the existing
        # message-based protection in this case.
        return None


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
    ):
        return None

    tid = (task_id or os.environ.get("HERMES_KANBAN_TASK") or "").strip() or "this task"
    # The card's status belongs to whichever profile currently owns it. A
    # run-aware status check is authoritative when the dispatcher supplied a
    # run id; only an active run may receive the nudge. Keep the message-history
    # fallback for local/legacy workers without that identity.
    run_status = _worker_run_status(tid)
    if run_status is not None and run_status != "running":
        return None
    if session_called_kanban_terminal(messages):
        return None

    return (
        "[System: You are a Hermes kanban worker. A plain-text reply is NOT a "
        "terminal state for the board.\n\n"
        f"Task `{tid}` is still `running` for this worker run. Ending now without "
        "a board handoff causes a protocol violation (clean exit with no "
        "terminal Kanban transition).\n\n"
        "Do this immediately in your next response — do not narrate intent:\n"
        "1. Finish any remaining deliverable (write the required file(s) now).\n"
        "2. If the implementation is complete and needs independent review, call "
        "`kanban_request_review(summary=...)`; otherwise call "
        "`kanban_complete(summary=..., artifacts=[...])` if the work is done, "
        "or `kanban_block(reason=...)` if you are blocked.\n\n"
        "Never end a turn with only a promise of future action. Repeated "
        "protocol violations will block this task and require manual intervention.]"
    )


__all__ = ["build_kanban_stop_nudge", "kanban_stop_nudge_enabled", "session_called_kanban_terminal"]
