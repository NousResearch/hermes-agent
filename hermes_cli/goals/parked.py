"""Goals that wait by themselves: what a failed turn does to a goal, and which waits are over.

A turn reports ``failed`` only after its own request retries and recovery ran out. A temporary cause (outage,
overload, rate limit) parks the goal on the ordinary timed wait and it resumes by itself; any other cause
pauses it with the reason, since repeating the turn would repeat the failure.
"""
from __future__ import annotations

import logging
import math
import time
from datetime import datetime
from typing import Any, Optional

from agent.error_classifier import TRANSIENT_REASONS, FailoverReason
from persistence.core.identity import SessionId

logger = logging.getLogger(__name__)

# Seconds before each automatic retry, about an hour in all; one judged turn starts the list over.
RETRY_DELAYS = (60, 120, 300, 900, 1800)
# A provider-stated limit reset at most this far off is waited out instead of guessed at.
MAX_RESET_WAIT_S = 24 * 3600
_RESET_SLACK_S = 30
# ``invalid_response``: the provider kept answering with empty or broken replies.
_TEMPORARY = {r.value for r in TRANSIENT_REASONS | {FailoverReason.rate_limit, FailoverReason.upstream_rate_limit}} | {"invalid_response"}
# The turn never ran to an outcome of its own (Hermes closing, another surface owning the chat): the goal stays put.
_NOT_THE_GOALS = frozenset({"interpreter_shutdown", "session_busy", "gateway_connection", "stale_turn_retry",
                            "workspace_unavailable", "launch_credentials_unavailable"})
RESULT_KEYS = ("failure_reason", "failure_resets_at", "compression_exhausted", "interrupted", "admitted")


def concerns_goal(result: dict) -> bool:
    """False for a stop, compression exhaustion (it has its own bounded recovery) and turns that never ran."""
    return not (result.get("interrupted") or result.get("admitted") is False or result.get("compression_exhausted")
                or result.get("failure_reason") in _NOT_THE_GOALS)


def retry_delay(result: dict, retries: int, now: float) -> Optional[int]:
    """Seconds to wait before retrying, or None when the goal should pause for the user."""
    if retries >= len(RETRY_DELAYS):
        return None
    resets_at = result.get("failure_resets_at")
    if isinstance(resets_at, (int, float)) and resets_at > now:  # a plan or rate limit that names its own end
        return math.ceil(resets_at - now) + _RESET_SLACK_S if resets_at - now <= MAX_RESET_WAIT_S else None
    return RETRY_DELAYS[retries] if result.get("failure_reason") in _TEMPORARY else None


def settle_failed_turn(mgr: Any, result: Any) -> str:
    """``GoalManager.after_failed_turn``: park an active goal for an automatic retry, or pause it with the
    reason. The notice to show, or "" when the failure leaves the goal as it is."""
    result = result if isinstance(result, dict) else {}
    if not mgr.is_active() or not concerns_goal(result):
        return ""
    if mgr.is_waiting(clear=False):
        # A message sent during the wait failed too. The planned retry stands, unless this failure says that
        # retrying an outage is pointless now. A wait set for another reason is never touched.
        if not (mgr.state.outage_retries and mgr.state.waiting_until) or retry_delay(result, 0, time.time()) is not None:
            return ""
    from agent.i18n import t
    from hermes_time import now as local_now
    reason = str(result.get("failure_reason") or "error")
    delay = retry_delay(result, mgr.state.outage_retries, time.time())
    if delay is None:
        mgr.pause(reason=f"turn failed ({reason})")
        return t("cli.goal.paused_turn_failed", reason=reason)
    mgr.state.outage_retries += 1
    mgr.wait_for_seconds(delay, reason=f"turn failed ({reason})")
    at = datetime.fromtimestamp(mgr.state.waiting_until, local_now().tzinfo).strftime("%H:%M")
    return t("cli.goal.parked_turn_failed", reason=reason, at=at, attempt=mgr.state.outage_retries, limit=len(RETRY_DELAYS))


def waiting_decision(mgr: Any, state: Any) -> dict[str, Any]:
    """The post-turn decision while the wait still holds: nothing judged, nothing queued."""
    from hermes_cli.goals.manager import _decision
    if state.waiting_on_session is not None:
        tgt = f"session {state.waiting_on_session}"
    elif state.waiting_on_pid is not None:
        tgt = f"pid {state.waiting_on_pid}"
    else:
        tgt = f"{max(0, int(state.waiting_until - time.time()))}s remaining"
    reason = state.waiting_reason or tgt
    return _decision("active", False, None, "waiting", reason, f"⏳ Goal parked — waiting on {tgt}: {reason}")


def _open_session(db: Any, session_id: str) -> bool:
    """A goal of an ended or deleted session stays saved but dormant: nothing can wake that chat."""
    row = db.sessions.get(SessionId(session_id))
    return row is not None and row.ended_at is None


def list_resumable_goals() -> list[tuple[str, Any, str]]:
    """``(session_id, state, continuation prompt)`` of every active goal in this store whose wait is over."""
    from hermes_cli.goals import manager
    db = manager._get_session_db()
    if db is None:
        return []
    out = []
    prefix = manager._meta_key("")
    for entry in db.state_meta.list_prefix(prefix):
        try:
            state = manager.GoalState.from_json(entry.value)
            if state.status != "active" or not state.parked() or state.waiting_until > time.time() and not state.waiting_on_delegations:
                continue
            mgr = manager.GoalManager(session_id=entry.key[len(prefix):])
            if not _open_session(db, mgr.session_id):
                continue
            if not mgr.is_waiting(resuming=True, clear=False) and (prompt := mgr.next_continuation_prompt()):
                out.append((mgr.session_id, mgr.state, prompt))
        except Exception:  # health: allow BLE001 -- one unreadable row never hides the others
            logger.debug("parked goal scan: %s unreadable", entry.key, exc_info=True)
    return out


def store_has_parked_goal(db: Any) -> bool:
    """Idle gate: a parked goal needs this process awake to resume it. Read errors propagate (fail open)."""
    from hermes_cli.goals.manager import GoalState, _meta_key
    prefix = _meta_key("")
    return any((state := GoalState.from_json(entry.value)).status == "active" and state.parked()
               and _open_session(db, entry.key[len(prefix):])
               for entry in db.state_meta.list_prefix(prefix) if entry.value)
