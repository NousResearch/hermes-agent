"""Turn-end guard for kanban workers, which must end with a terminal board tool that hands
the card to whoever owns it next (``kanban_complete``, ``kanban_block``,
``kanban_request_review``, ``kanban_request_changes``). Some models narrate the next step
and stop with no tool calls; Hermes treats that as a clean exit → ``rc=0`` → dispatcher
``protocol_violation``. Policy-only: return a bounded synthetic nudge so the loop continues
instead of exiting.
"""

from __future__ import annotations

import json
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


def _terminal_result_error(msg: dict) -> bool:
    """Outcome of one terminal tool result row: True only on a recognized failure.

    ``tools/kanban_tools.py`` handlers reject through ``tool_error()``, whose body is
    ``{"error": ...}`` JSON. The transcript may carry that JSON with a harness notice
    appended after it (``[Tool loop warning: ...]``), so a failed whole-string
    ``json.loads`` falls back to decoding the leading JSON object. The executor can
    also fail the call with its plain ``Error executing tool '...'`` string (e.g. the
    tool timeout). Anything else — a successful ``{"ok": ...}`` payload, a duplicate
    -result placeholder, unparseable or empty content — counts as landed, because the
    board transition either happened or cannot be ruled out (fail-open).
    """
    text = msg.get("content") if isinstance(msg.get("content"), str) else ""
    data: Any = None
    try:
        data = json.loads(text.strip())
    except ValueError:
        decoded = json.JSONDecoder()
        try:
            data, _ = decoded.raw_decode(text.strip())
        except ValueError:
            data = None
    if isinstance(data, dict) and data.get("error"):
        return True
    return text.startswith("Error executing tool ")


def session_called_kanban_terminal(messages: Iterable[dict] | None) -> bool:
    """True if this conversation handed the card off with a SUCCEEDED terminal call.

    A terminal tool call whose result reports a failure (structured ``{"error": ...}``
    or the executor's ``Error executing tool '...'`` string) did not end the worker's
    ownership: the handlers run their gates before the board write, so a rejected
    call leaves the card untouched, and ``#136843`` records how the name-only scan
    then disabled the nudge for the rest of the session. Suppression is per call id:
    a rejected attempt is concluded by its own result row, and a later attempt with a
    new id is read on its own outcome.
    """
    transcript = [msg for msg in (messages or ()) if isinstance(msg, dict)]
    rejected_call_ids = {
        str(msg.get("tool_call_id"))
        for msg in transcript
        if msg.get("role") == "tool"
        and str(msg.get("name") or "") in _TERMINAL_KANBAN_TOOLS
        and _terminal_result_error(msg)
        and msg.get("tool_call_id")
    }
    for msg in transcript:
        role = msg.get("role")
        if role == "assistant" and any(
            _tool_call_name(tc) in _TERMINAL_KANBAN_TOOLS
            and str(getattr(tc, "id", "") if not isinstance(tc, dict) else tc.get("id") or "")
            not in rejected_call_ids
            for tc in msg.get("tool_calls") or []
        ):
            return True
        if role == "tool" and str(msg.get("name") or "") in _TERMINAL_KANBAN_TOOLS:
            result = msg.get("tool_call_id") and str(msg.get("tool_call_id")) in rejected_call_ids
            if not result and not _terminal_result_error(msg):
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
