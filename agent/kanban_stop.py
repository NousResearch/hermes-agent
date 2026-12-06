"""Turn-end guard for kanban workers, which must end with a terminal board tool that hands
the card to whoever owns it next (``kanban_complete``, ``kanban_block``,
``kanban_request_review``, ``kanban_request_changes``). Some models narrate the next step
and stop with no tool calls; Hermes treats that as a clean exit → ``rc=0`` → dispatcher
``protocol_violation``. Policy-only: return a bounded synthetic nudge so the loop continues
instead of exiting.
"""

from __future__ import annotations

import os
from typing import Any, Iterable, Optional

from agent.delegation_context import owned_kanban_task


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

# --- worker lifecycle hard stops (t_1f90d09f F2) -----------------------------------------
# A bound worker interpreter whose card has landed owes no further inference to the model,
# and a worker whose run was superseded can never mutate the board again. Both cases used to
# keep conversing: the proven zombie burned ~78 minutes of paid turns between its run's block
# and its own eventual stop. These two pieces of state let the tool layer latch the first and
# count the second; the turn loop and the interpreter itself act on them.

_MAX_STALE_RUN_REFUSALS = 3

_terminal_success_task: str = ""
_stale_run_refusals = 0


def note_terminal_board_success(task_id: str) -> None:
    """Latch: a terminal board tool (``_TERMINAL_KANBAN_TOOLS``) SUCCEEDED for this worker's
    own card. ``begin_iteration`` ends the conversation on latch + board-proven supersession
    (``board_says_run_superseded``) — the card has reached its NEXT owner and every further
    model turn is inference spent on an attempt that can never touch the board again."""
    global _terminal_success_task
    if task_id:
        _terminal_success_task = task_id


def terminal_board_success_done() -> bool:
    """True once this dispatcher-owned worker has landed its terminal board tool."""
    tid = owned_kanban_task()
    return bool(tid) and _terminal_success_task == tid


def reset_worker_stop_state() -> None:
    """Clear the latches at worker bind (fresh interpreter state per attempt)."""
    global _terminal_success_task, _stale_run_refusals
    _terminal_success_task = ""
    _stale_run_refusals = 0


def clear_stale_run_refusals() -> None:
    global _stale_run_refusals
    _stale_run_refusals = 0


def board_says_run_superseded() -> bool:
    """Board truth for the policy stop. Fires when the card has NO run on it (``_end_run``
    NULLs ``current_run_id`` on every terminal) AND the card did not reach a terminal state
    my own tools landed it in: ``done`` / ``review`` mean the worker legitimately closed the
    card and is composing its final answer (the real-dispatcher lifecycle contract runs its
    remaining tool iterations through exactly that window); any OTHER status with no run is
    the reclaimed/zombie shape — the interpreter pins a run the board no longer carries and
    can never pass its CAS again. A live successor run belongs to the reclaim path too — the
    stale-run refusal counter owns that class, not the turn loop. Fail-open on any read error."""
    tid = owned_kanban_task()
    if not tid:
        return False
    raw = os.environ.get("HERMES_KANBAN_RUN_ID")
    try:
        pinned = int(raw) if raw else None
    except ValueError:
        return False
    if pinned is None:
        return False
    try:
        from hermes_cli import kanban_db as kb
        from hermes_cli import kanban_db_connect as kbc
        with kbc.connect(board=None) as conn:
            task = kb.get_task(conn, tid)
    except Exception:
        return False
    return (task is not None and task.current_run_id is None
            and task.status not in ("done", "review"))


def note_stale_run_refusal(tool_name: str, task_id: str, *, expected_run_id, current_run_id) -> None:
    """A lifecycle-tool call refused because the pinned run no longer owns the card is proof
    THIS interpreter is a zombie: its CAS can never match again. Loud, then hard-exit — the
    same idiom as ``session_kanban._watch_submitter`` (a dead-worker sweep books the run; a
    zombie that cannot prove its run must not keep spending inference)."""
    import logging
    global _stale_run_refusals
    _stale_run_refusals += 1
    logging.getLogger(__name__).warning(
        "kanban worker: %s refused for %s — pinned run %s superseded by run %s "
        "(stale-run refusal %d/%d)", tool_name, task_id, expected_run_id, current_run_id,
        _stale_run_refusals, _MAX_STALE_RUN_REFUSALS)
    if _stale_run_refusals >= _MAX_STALE_RUN_REFUSALS:
        logging.getLogger(__name__).error(
            "kanban worker: %d consecutive lifecycle-tool refusals for %s with the board on run "
            "%s — this worker is a zombie; self-terminating (post findings with kanban_comment "
            "next time instead of retrying terminal tools)",
            _stale_run_refusals, task_id, current_run_id)
        os._exit(1)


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
        or session_called_kanban_terminal(messages)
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


__all__ = ["build_kanban_stop_nudge", "kanban_stop_nudge_enabled", "session_called_kanban_terminal"]
