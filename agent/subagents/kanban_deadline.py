"""Bound delegated children by the enclosing Kanban run's wall-clock deadline.

A Kanban worker joins its ``delegate_task`` children inside the card run, but a child has no
wall-clock cap of its own (``child_timeout_seconds`` bounds inactivity and is off by default), and
a busy child never reads as stale. When the run reaches ``max_runtime_seconds`` the dispatcher
SIGTERMs the whole worker (``enforce_max_runtime``): the parent is killed mid-join, its progress
is never recorded, and the card is booked ``timed_out`` for work that was mostly done.

Inside a dispatcher-owned Kanban run each joined child is therefore steered to wrap up shortly
before the run deadline and stopped a reserve before it, so the parent receives the child's
partial result and still has time to record progress and make its terminal board call. Only the
worker's own children are armed: a grandchild stops with its parent through the interrupt
fan-out, and a cron run inside the worker is not the worker.
"""
from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

# The stop lands this long before the dispatcher's kill: the parent's time to fold in the partial
# result, record progress, and make its terminal board call. Scaled down for short runs so a small
# ``max_runtime_seconds`` still leaves the child most of the budget.
RESERVE_SECONDS = 300.0
RESERVE_FRACTION = 0.2
# The child is steered to return its summary this long before the stop.
WARN_LEAD_SECONDS = 120.0
# Below this much time to the stop a wrap-up nudge cannot help.
MIN_WARN_LEAD_SECONDS = 10.0
# A deadline this far in the past is not being enforced (the dispatcher kills within a tick or two),
# so it is not a deadline at all.
STALE_DEADLINE_SECONDS = 180.0


@dataclass(frozen=True)
class RunDeadline:
    at: float  # epoch seconds of the dispatcher's kill
    reserve: float  # seconds before ``at`` at which children are stopped


def kanban_run_deadline() -> Optional[RunDeadline]:
    """The dispatcher-owned Kanban run's kill deadline, or None when there is none to honour.

    Mirrors ``enforce_max_runtime``: the task's ``max_runtime_seconds`` from the current run's
    ``started_at``, only while this process's run is the task's current ``running`` run under a
    host-local claim. Read-only; any failure means "no deadline".
    """
    from agent.delegation_context import owned_kanban_task

    task_id = owned_kanban_task()
    db = os.environ.get("HERMES_KANBAN_DB")
    run_id = (os.environ.get("HERMES_KANBAN_RUN_ID") or "").strip()
    if not task_id or not db or not run_id.isdigit() or not os.path.exists(db):
        return None
    try:
        from hermes_cli.kanban_db import _host_prefix, _to_epoch

        conn = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True, timeout=2)
        try:
            row = conn.execute(
                "SELECT COALESCE(r.started_at, t.started_at), t.max_runtime_seconds, t.claim_lock "
                "FROM tasks t LEFT JOIN task_runs r ON r.id = t.current_run_id "
                "WHERE t.id = ? AND t.status = 'running' AND t.current_run_id = ?",
                (task_id, int(run_id)),
            ).fetchone()
        finally:
            conn.close()
        host_prefix = _host_prefix()
    except (sqlite3.Error, ImportError) as exc:  # a deadline we cannot read is no deadline
        logger.debug("kanban run deadline unreadable: %s", exc)
        return None
    if not row or row[1] is None or not str(row[2] or "").startswith(host_prefix):
        return None  # not our current run, no limit, or another host's claim (not killed from here)
    started = _to_epoch(row[0])
    try:
        limit = int(row[1])
    except (TypeError, ValueError):
        return None
    if started is None or limit <= 0 or started + limit < time.time() - STALE_DEADLINE_SECONDS:
        return None
    return RunDeadline(at=float(started + limit), reserve=min(RESERVE_SECONDS, limit * RESERVE_FRACTION))


@dataclass
class ArmedDeadline:
    """Handle for one child's deadline timers. ``stopped`` is set when the stop fired."""

    reserve: float = 0.0
    stopped: threading.Event = field(default_factory=threading.Event)
    _timers: list = field(default_factory=list)

    def cancel(self) -> None:
        for timer in self._timers:
            timer.cancel()


def arm_kanban_deadline(
    child: Any,
    task_index: int,
    stop: Callable[[str], None],
    *,
    deadline: Optional[RunDeadline] = None,
) -> ArmedDeadline:
    """Steer, then stop, ``child`` ahead of the Kanban run deadline.

    ``stop(reason)`` performs the cooperative stop (``_signal_child_stop``). A no-op handle outside
    a dispatcher-owned Kanban run.
    """
    deadline = kanban_run_deadline() if deadline is None else deadline
    if deadline is None:
        return ArmedDeadline()
    armed = ArmedDeadline(reserve=deadline.reserve)
    stop_in = max(0.0, deadline.at - deadline.reserve - time.time())

    def _warn() -> None:
        steer = getattr(child, "steer", None)
        if not callable(steer):
            return
        try:
            steer(
                f"[kanban run budget] The parent card run ends in about {deadline.at - time.time():.0f}s. "
                "Stop starting new work and return your summary now: what is done, what remains, exact next steps."
            )
        except Exception:  # health: allow BLE001 -- best-effort nudge on a timer thread; the stop still follows
            logger.debug("kanban deadline steer failed", exc_info=True)

    def _stop() -> None:
        armed.stopped.set()
        logger.warning("Subagent %d stopped %.0fs before its kanban run deadline", task_index, deadline.reserve)
        stop(f"kanban run budget: the parent's run ends in {deadline.reserve:.0f}s — stopped so it can record progress")

    if stop_in > MIN_WARN_LEAD_SECONDS:  # a shorter lead than WARN_LEAD_SECONDS still helps
        armed._timers.append(threading.Timer(max(0.0, stop_in - WARN_LEAD_SECONDS), _warn))
    armed._timers.append(threading.Timer(stop_in, _stop))
    for timer in armed._timers:
        timer.daemon = True
        timer.start()
    logger.info("Subagent %d bounded by kanban run deadline: stop in %.0fs", task_index, stop_in)
    return armed
