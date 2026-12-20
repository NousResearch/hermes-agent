"""What a Kanban event may truthfully say about its task NOW.

Notifications are rendered from events, and events are history: "crashed" was true of one run
when it happened. Rendering the kind alone promised retries that were exhausted, announced a
completion the task had since been reopened out of, and showed a time limit for a run that used
up its iteration budget. Both delivery surfaces (the gateway notifier and the TUI poller) call
:func:`assess` right after they claim a batch of events, while they hold the board connection,
and render from the returned :class:`Disposition` so they cannot disagree.

Read-only: nothing here writes, claims or moves a cursor. Any failure to read the board yields an
UNKNOWN disposition, which renders neutrally and never promises an action.

The retry statement relies on the dispatcher accounting a crash or timeout in the same
transaction that releases the card (``_reclaim_dead_workers`` / ``enforce_max_runtime``): after
that commit, ``ready`` really does mean another automatic attempt is queued, and a tripped
breaker is already ``blocked`` + ``gave_up``. The ``retry_status`` recorded in an event payload is
where the reaper released the card BEFORE the breaker decided, so it is never used here.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

# Task status -> the state a notification may describe.
_STATE_BY_STATUS = {
    "ready": "queued", "todo": "waiting", "running": "running", "blocked": "blocked",
    "done": "done", "archived": "archived", "review": "review", "triage": "triage",
}
# Lanes a failed attempt returns to when the breaker has NOT tripped (implementation / review lane).
_RETRY_LANES = ("ready", "review")

_ITERATION_BUDGET = re.compile(r"iteration budget exhausted \((\d+)\s*/\s*(\d+)\)", re.IGNORECASE)


@dataclass(frozen=True)
class EventView:
    """What one claimed event may say."""

    current: bool = True
    # Why the event no longer describes the task: "reopened" (the task left the state the event
    # announced), "later" (a newer event of the same kind exists) or "later_attempt" (a newer run exists).
    superseded: Optional[str] = None
    # crashed / timed_out only: another automatic attempt for THIS run's outcome is really queued.
    retry_queued: bool = False


@dataclass(frozen=True)
class Disposition:
    """The task's present state, plus a per-event view, for one claimed batch."""

    status: str = ""
    state: str = "unknown"  # queued | running | waiting | blocked | done | archived | review | triage | unknown
    cause: Optional[str] = None  # blocked only: content_policy | terminal_provider | retries_exhausted | explicit
    views: dict = field(default_factory=dict)

    def view(self, ev: Any) -> EventView:
        """The view of ``ev``; an event this disposition never assessed is current with no retry promise."""
        return self.views.get(getattr(ev, "id", None), EventView())


UNKNOWN = Disposition()


def _scalar(conn: Any, sql: str, *params: Any) -> Any:
    row = conn.execute(sql, params).fetchone()
    return None if row is None else row[0]


def _payload(ev: Any) -> dict:
    payload = getattr(ev, "payload", None)
    return payload if isinstance(payload, dict) else {}


def _later_event(conn: Any, task_id: str, kind: str, after_id: int) -> bool:
    return _scalar(conn, "SELECT 1 FROM task_events WHERE task_id=? AND kind=? AND id>? LIMIT 1",
                   task_id, kind, after_id) is not None


def blocked_cause(conn: Any, task_id: str) -> str:
    """Why a ``blocked`` task is blocked, from the newest block-class event since the last unblock."""
    row = conn.execute(
        "SELECT kind, payload FROM task_events WHERE task_id=? AND kind IN ('gave_up','blocked') "
        "AND id > COALESCE((SELECT MAX(id) FROM task_events WHERE task_id=? AND kind='unblocked'), 0) "
        "ORDER BY id DESC LIMIT 1", (task_id, task_id)).fetchone()
    if row is None or row[0] == "blocked":
        return "explicit"
    return gave_up_cause(_load(row[1]))


def _load(raw: Any) -> dict:
    import json
    try:
        value = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def gave_up_cause(payload: dict) -> str:
    """What tripped a ``gave_up``: a policy refusal, a provider that rejected the profile, or repeated failures."""
    if payload.get("content_policy"):
        return "content_policy"
    if payload.get("terminal_provider"):
        return "terminal_provider"
    return "retries_exhausted"


def stop_reason(payload: dict) -> tuple:
    """Why a run was stopped: ``("iterations", used, max)``, ``("wall", seconds)`` or ``("unknown",)``.

    An iteration-budget stop carries no ``limit_seconds``; reading that as a zero-second wall-clock
    limit was the old mislabel. Rows written before the budget fields reached the event are read
    from the recorder's own message."""
    budget_max = _positive_int(payload.get("budget_max"))
    if budget_max:
        return ("iterations", _positive_int(payload.get("budget_used")) or budget_max, budget_max)
    match = _ITERATION_BUDGET.search(str(payload.get("error") or ""))
    if match and int(match.group(2)) > 0:
        return ("iterations", int(match.group(1)), int(match.group(2)))
    seconds = _positive_int(payload.get("limit_seconds"))
    if seconds:
        return ("wall", seconds)
    return ("unknown",)


def _positive_int(value: Any) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return 0
    return max(0, number)


def _view(conn: Any, task: Any, status: str, latest_run: Optional[int], ev: Any) -> EventView:
    kind, tid = getattr(ev, "kind", ""), task.id
    # Only present-tense claims ("is done", "is blocked", "is ready for review") can become false.
    # Historical facts ("routed to triage", "status -> ready", "review requested changes") stay true.
    expected = {"review_requested": "review", "blocked": "blocked", "gave_up": "blocked", "completed": "done"}
    if kind in expected:
        if status != expected[kind]:
            return EventView(False, "reopened")
        if kind in ("completed", "review_requested") and _later_event(conn, tid, kind, ev.id):
            return EventView(False, "later")
        return EventView()
    if kind in ("crashed", "timed_out"):
        run = getattr(ev, "run_id", None)
        if run is not None and latest_run is not None and latest_run > run:
            return EventView(False, "later_attempt")
        queued = (run is not None and latest_run == run and status in _RETRY_LANES
                  and not _later_event(conn, tid, "gave_up", ev.id))
        return EventView(True, None, bool(queued))
    return EventView()


def assess(conn: Any, task: Any, events: Iterable[Any]) -> Disposition:
    """Disposition of ``task`` and a view of every event in the claimed batch.

    Never raises: an unreadable board or an absent task yields UNKNOWN (neutral wording)."""
    if task is None:
        return UNKNOWN
    try:
        status = str(getattr(task, "status", "") or "")
        latest_run = _scalar(conn, "SELECT MAX(id) FROM task_runs WHERE task_id=?", task.id)
        cause = blocked_cause(conn, task.id) if status == "blocked" else None
        views = {ev.id: _view(conn, task, status, latest_run, ev) for ev in events}
        return Disposition(status, _STATE_BY_STATUS.get(status, "unknown"), cause, views)
    except Exception as exc:  # a notification must never fail because the board could not be read
        logger.debug("kanban event assessment failed for %s: %s", getattr(task, "id", "?"), exc)
        return UNKNOWN
