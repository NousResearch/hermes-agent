"""Delegation-wake continuation guard.

An async delegation completion is injected as a machinery user row the parent
agent must consume: the parent dispatched the batch to *continue a task*, so the
wake is often the only event that will ever re-run the loop. Upstream machinery
turns may end quietly (``agent.turn_empty_response._machinery_quiet_exit``,
``gateway.response_filters.silence_allowed``) — a policy that fits a liveness
notice but abandons work here: silence after the *last* delegation unit leaves
the session idle with nothing left to wake it (delivery is one-shot).

This module holds the shared predicate both stop-path consumers use:
``delegation_wake_needs_continuation`` is True only when the turn's latest user
row is an ``async_delegation_complete`` notice, no tool ran after it (the model
did not already act on the results), and no live sibling delegation remains for
the session (another wake *is* coming → ending the turn is legitimate waiting).
Fail-open by contract: any lookup error returns False so the established silence
policy is never displaced by a broken probe.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Iterable, Optional

logger = logging.getLogger("agent.conversation_loop")

DELEGATION_COMPLETE_DISPLAY_KIND = "async_delegation_complete"

# Budgeted so a stuck model can never loop the turn open on nudge → empty →
# nudge; the human-facing reply or a tool call breaks the pattern.
MAX_WAKE_NUDGES = 2

# Nudge appended (user role, synthetic) when a delegation wake would otherwise
# end unanswered. Mirrors the kanban/verify stop-gate style: name the next
# action, not just the violation.
DELEGATION_WAKE_NUDGE = (
    "[System: A background delegation batch you dispatched has finished and you "
    "neither acted on its results nor wrote any reply, and no sibling unit is "
    "still running — this wake was the last event that would resume the session. "
    "Ending silently abandons the task you dispatched it for. Take the next step "
    "now (act on the results, re-dispatch, or verify), or send a visible reply "
    "stating the blocker or the decision you need from the user.]"
)

# States where a live record guarantees a later wake for the same session
# (mirror agent.subagents.background._LIVE_STATES; imported defensively below).
_FALLBACK_LIVE_STATES = frozenset({"running", "stalling", "finalizing"})


def delegation_wake_nudge_enabled() -> bool:
    """On by default; ``HERMES_DELEGATION_WAKE_NUDGE=0`` disables the guard."""
    return (os.environ.get("HERMES_DELEGATION_WAKE_NUDGE") or "").strip().lower() not in {
        "0", "false", "no", "off"
    }


def _turn_opened_on_delegation_wake(messages: Iterable[dict]) -> bool:
    """True when the latest user row is a delegation-complete notice with no tool
    row after it (same back-scan shape as ``_notification_turn_without_tool_round``)."""
    for msg in reversed(list(messages or [])):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "tool":
            return False
        if msg.get("role") == "user":
            return msg.get("display_kind") == DELEGATION_COMPLETE_DISPLAY_KIND
    return False


def _live_states() -> frozenset[str] | set[str]:
    from agent.subagents.background import _LIVE_STATES

    return _LIVE_STATES or set(_FALLBACK_LIVE_STATES)


def _sibling_wake_pending(agent: Any) -> bool:
    """True when the live delegation ledger still holds a unit for this session.

    A still-running sibling means its own completion will re-wake the session, so
    ending this turn quietly is the documented 'wait for siblings' behaviour."""
    try:
        from agent.subagents.background import list_async_delegations

        live, states = list_async_delegations(), _live_states()
    except Exception:
        logger.debug("delegation-wake sibling probe failed; assuming a wake is pending", exc_info=True)
        return True  # fail open: a broken probe must not nag or block silence
    states = getattr(__import__("agent.subagents.background", fromlist=["_LIVE_STATES"]),
                     "_LIVE_STATES", _FALLBACK_LIVE_STATES) or _FALLBACK_LIVE_STATES
    keys = {k for k in (
        getattr(agent, "session_id", None),
        getattr(agent, "session_key", None),
        getattr(agent, "origin_session_id", None),
    ) if k}
    if not keys:
        return True  # cannot attribute records to this session; assume one is pending
    for record in live or []:
        if str(record.get("status") or "").lower() not in states:
            continue
        # ``session_key`` is the dispatching session (origin); parent_session_id
        # covers routed/child-origin units. Any overlap counts as a future wake.
        for field in ("session_key", "origin_session_id", "parent_session_id"):
            if record.get(field) and record[field] in keys:
                return True
    return False


# Whole-response tokens the gateway treats as deliberate silence
# (gateway/response_filters.LIVE_GATEWAY_SILENT_MARKERS — tests/agent/
# test_delegation_wake_guard.py asserts the two sets cannot drift; agent/
# cannot import gateway/). A delegation wake answered with one of these is the
# abandonment case: the model "chose" not to act and nothing will re-wake it.
SILENCE_MARKER_RESPONSES = frozenset({
    "[SILENT]", "SILENT", "NO_REPLY", "NO REPLY",
    "[静默]", "静默", "[沉默]", "沉默",
    "[审核]", "审核",
})


def is_silence_marker(text: Any) -> bool:
    return isinstance(text, str) and text.strip().upper() in {m.upper() for m in SILENCE_MARKER_RESPONSES}


def delegation_wake_needs_continuation(agent: Any, messages: list[dict[str, Any]]) -> bool:
    """The guard's single predicate: consumed delegation wake, no action taken,
    no later wake scheduled. See module docstring for the fail-open contract."""
    if not delegation_wake_nudge_enabled():
        return False
    if not _turn_opened_on_delegation_wake(messages):
        return False
    attempts = getattr(agent, "_delegation_wake_nudges", 0)
    if not isinstance(attempts, int) or attempts >= MAX_WAKE_NUDGES:
        return False
    return not _sibling_wake_pending(agent)


def wake_nudge_issued(agent: Any) -> None:
    """Count one nudge toward the per-agent budget (both stop paths share it)."""
    agent._delegation_wake_nudges = getattr(agent, "_delegation_wake_nudges", 0) + 1
