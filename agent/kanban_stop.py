"""Turn-end guard for kanban workers, which must end with a terminal board tool that hands
the card to whoever owns it next (``kanban_complete``, ``kanban_block``,
``kanban_request_review``, ``kanban_request_changes``). Some models narrate the next step
and stop with no tool calls; Hermes treats that as a clean exit → ``rc=0`` → dispatcher
``protocol_violation``. Policy-only: return a bounded synthetic nudge so the loop continues
instead of exiting.

Also the opposite guard: once someone else has ended the worker's run on the board (an
orchestrator or operator blocked, completed or archived the card), :func:`kanban_run_end_notice`
tells the tool round to run nothing more and end the turn.
"""

from __future__ import annotations

from contextlib import closing
import logging
import os
from pathlib import Path
import sqlite3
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


# (board path, run id) of the runs this process handed off itself. Not read from the transcript:
# context compression may drop the handoff's result while the worker finishes its turn.
_own_handoffs: set[tuple[str, str]] = set()


def _pinned_run() -> tuple[str, str]:
    return (os.environ.get("HERMES_KANBAN_DB") or "").strip(), (os.environ.get("HERMES_KANBAN_RUN_ID") or "").strip()


def note_own_handoff(tool_rows: Iterable[dict]) -> None:
    """Remember that one of this round's terminal board calls succeeded (``kanban_tools._ok``)."""
    if owned_kanban_task() and any(
        isinstance(row, dict) and row.get("role") == "tool"
        and row.get("name") in _TERMINAL_KANBAN_TOOLS
        and str(row.get("content") or "").lstrip().startswith('{"ok": true')
        for row in tool_rows
    ):
        _own_handoffs.add(_pinned_run())


def kanban_run_end_notice() -> Optional[str]:
    """Why the dispatcher-owned worker must stop: someone else ended its run on the board.

    Every lifecycle write that takes a card away from its worker ends the worker's run
    (``kanban_block`` of any kind, ``kanban_complete``, review/schedule handoffs, archive,
    reclaim). The worker process itself is only signalled later by the dispatcher's
    terminal-worker reaper, so until then the agent loop would keep running tools on a card
    it no longer owns. A worker that handed the card off itself (:func:`note_own_handoff`)
    keeps that grace period to finish its final turn.

    Returns ``None`` (keep going, today's behaviour) unless the board positively says the
    run pinned in ``HERMES_KANBAN_RUN_ID`` has ended: not the dispatcher-owned worker (an
    orchestrator, a delegate child, a cron run), no pinned board/run, or an unreadable
    board. Board writes are still fenced by the run-id compare-and-swap in ``kanban_db``.
    """
    task_id = owned_kanban_task()
    db_path, run_id = _pinned_run()
    if not task_id or not db_path or not run_id.isdigit() or (db_path, run_id) in _own_handoffs:
        return None
    try:
        uri = f"{Path(db_path).absolute().as_uri()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            run = conn.execute(
                "SELECT ended_at, outcome FROM task_runs WHERE id = ? AND task_id = ?",
                (int(run_id), task_id),
            ).fetchone()
            if run is None or run[0] is None:
                return None
            task = conn.execute("SELECT status FROM tasks WHERE id = ?", (task_id,)).fetchone()
    except (sqlite3.Error, OSError, ValueError):
        logger.debug("kanban run-end check failed for %s run %s", task_id, run_id, exc_info=True)
        return None
    status = (task[0] if task else None) or "unknown"
    return (
        f"Kanban run {run_id} of task {task_id} has ended (outcome: {run[1] or 'ended'}; "
        f"task status is now '{status}'), so this worker no longer owns the task and its "
        "turn ends here. No further tool calls are run."
    )


def build_kanban_stop_nudge(
    *,
    messages: Iterable[dict] | None = None,
    attempts: int = 0,
    max_attempts: int = _DEFAULT_MAX_ATTEMPTS,
    task_id: Optional[str] = None,
) -> Optional[str]:
    """Synthetic follow-up when a kanban worker exits without a terminal tool; ``None`` when
    the guard should not fire (not a kanban worker, already completed/blocked, budget
    exhausted, or the run was already ended for it, e.g. blocked by an orchestrator)."""
    if (
        not kanban_stop_nudge_enabled()
        or attempts >= max_attempts
        or session_called_kanban_terminal(messages)
        or kanban_run_end_notice() is not None
    ):
        return None

    tid = (task_id or os.environ.get("HERMES_KANBAN_TASK") or "").strip() or "this task"
    # The transcript is the status source: this text is only reached when the session made no
    # handoff call, so it never tells a worker to close a card it already sent to review.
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
    "build_kanban_stop_nudge", "kanban_run_end_notice", "kanban_stop_nudge_enabled", "note_own_handoff",
    "session_called_kanban_terminal",
]
