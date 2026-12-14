"""Conditional session resume for an interrupted Kanban attempt (R1 design, Option A).

After an infrastructure interruption (crash, timeout, stale lock, reclaim, orphan),
the NEW run may continue the PREVIOUS attempt's session — its transcript — instead of
starting fresh, and only when every condition holds. This module is the board-side
decision and it is READ-ONLY on the board: it decides, it never writes.
``gateway.session_kanban`` applies the decision (store-side boundary checks, session
restore, re-baptised ``kanban_json``) and journals the outcome as an event on the card.

Never eligible: ``gave_up``, any ``blocked`` / ``needs_input`` / ``capability``
outcome, a pending review lane, an operator gate (owner reclaim pause), or exhausted
retries. Kill switch ``kanban.resume_session`` (default False): off means today's
behaviour, bit for bit — no event, no store read, no re-baptism.
"""
import json
import sqlite3
from dataclasses import dataclass
from typing import Optional

# Outcomes of a CLOSED previous attempt whose session a new run may continue. Every
# name here is one the dispatcher itself writes as a run outcome (verified):
# crashed / timed_out / reclaimed (stale lock, owner kill, orphaned-running
# reconciliation) / stale / spawn_failed / rate_limited. Anything else — completed,
# blocked, review_requested, changes_requested, gave_up, scheduled, review — is a
# fresh session, whatever the operator did in between.
ELIGIBLE_OUTCOMES = frozenset({
    'crashed', 'timed_out', 'reclaimed', 'stale', 'spawn_failed', 'rate_limited',
})

# Event kinds this decision reads (written by run_task / the dispatcher sweeps).
_MARKER_KIND = 'owner_admitted'
_BOUND_KIND = 'worker_bound'

# Event kinds the gateway writes from the decision (explicit, no session content).
RESUME_EVENT_KIND = 'resume_session'
RESUME_REFUSED_EVENT_KIND = 'resume_session_refused'


def resume_session_enabled(config=None) -> bool:
    """The opt-in flag (family of ``kanban.review_dispatch``, ``DEFAULT_CONFIG``
    default False). The gateway reads the user YAML raw, so an absent key must mean
    OFF, never on: a resume is only ever an operator's explicit choice."""
    if config is None:
        from hermes_cli.config import load_config
        config = load_config() or {}
    kanban = config.get('kanban') if isinstance(config, dict) else None
    if not isinstance(kanban, dict):
        return False
    return bool(kanban.get('resume_session', False))


def failure_limit(config=None) -> int:
    """The dispatcher's own breaker threshold (``kanban.failure_limit``, else
    ``DEFAULT_FAILURE_LIMIT``): the resume decision spends the same budget, it never
    invents a second one."""
    from hermes_cli import kanban_db_dispatch as dispatch
    kanban = (config or {}).get('kanban') if isinstance(config, dict) else None
    value = kanban.get('failure_limit') if isinstance(kanban, dict) else None
    try:
        return int(value) if value is not None else int(dispatch.DEFAULT_FAILURE_LIMIT)
    except (TypeError, ValueError):
        return int(dispatch.DEFAULT_FAILURE_LIMIT)


@dataclass(frozen=True)
class ResumeDecision:
    """Why this new run does — or does not — continue the previous attempt's session.

    ``session_id`` set = resume it. ``reasons`` carries refusal reason codes, in check
    order, for the card's event log (codes only, never board or session content).
    """

    session_id: Optional[str] = None
    previous_run_id: Optional[int] = None
    previous_outcome: Optional[str] = None
    reasons: tuple = ()

    @property
    def resume(self) -> bool:
        return self.session_id is not None

    @property
    def journal(self) -> bool:
        """Whether the gateway should write an event for this decision: a resumption,
        or a refusal of an attempt that actually existed (never a first run, never the
        kill switch — both are today's behaviour)."""
        return bool(self.session_id or (self.reasons and self.previous_run_id is not None))


@dataclass(frozen=True)
class _PreviousAttempt:
    run_id: int
    outcome: str
    worker_pid: Optional[int]
    worker_started_at: Optional[str]
    session_id: str


def _row_get(row, key):
    try:
        return row[key]
    except (IndexError, KeyError):
        return None


def _latest_event_payload(conn, task_id, kind, run_id):
    row = conn.execute(
        "SELECT payload FROM task_events WHERE task_id=? AND run_id=? AND kind=?"
        " ORDER BY id DESC LIMIT 1", (task_id, run_id, kind)).fetchone()
    if row is None or not row[0]:
        return {}
    try:
        payload = json.loads(row[0])
    except (TypeError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def previous_admitted_attempt(conn, task_id: str, run_id: int) -> Optional[_PreviousAttempt]:
    """The most recent CLOSED attempt before *run_id* that was admitted to a session,
    read from its ``owner_admitted`` marker: the only durable link a run leaves to the
    session it ran. None when there is nothing to continue (a first run)."""
    rows = conn.execute(
        "SELECT * FROM task_runs WHERE task_id=? AND id!=? AND ended_at IS NOT NULL"
        " ORDER BY started_at DESC, id DESC LIMIT 8", (task_id, int(run_id))).fetchall()
    for row in rows:
        payload = _latest_event_payload(conn, task_id, _MARKER_KIND, row['id'])
        sid = payload.get('session_id')
        if isinstance(sid, str) and sid:
            return _PreviousAttempt(
                run_id=row['id'], outcome=str(_row_get(row, 'outcome') or ''),
                worker_pid=_row_get(row, 'worker_pid'),
                worker_started_at=_row_get(row, 'worker_started_at'),
                session_id=sid)
    return None


def _previous_worker_alive(conn, task_id, prev: _PreviousAttempt) -> bool:
    """Whether the previous attempt's spawned worker is still alive on this host: a
    resume must never run beside it (the reclaim sweeps defer for the same reason)."""
    from hermes_cli import kanban_db_dispatch as dispatch
    if dispatch._worker_alive(prev.worker_pid, prev.worker_started_at):
        return True
    # The managed worker's own bind: pid + spawn fingerprint, the run row's worker_pid
    # is the dispatcher's spawned submitter when the two differ. The event reader
    # lives in kanban_owner_recovery, NOT kanban_db: importing it from the wrong
    # namespace raised inside this read and the decision's fail-closed swallowed
    # it as a plain refusal (R4). A missing read stays a read failure (refuse),
    # never a namespace error.
    try:
        from hermes_cli.kanban_owner_recovery import _latest_run_event
        bound = _latest_run_event(conn, task_id, 'worker_bound')
    except (ImportError, AttributeError):
        bound = None
    if bound and isinstance(bound, dict) and bound.get('pid'):
        if dispatch._pid_alive(bound['pid']):
            return True
    return dispatch._pid_alive(prev.worker_pid)


def _retries_remaining(task, config=None) -> bool:
    from hermes_cli import kanban_db_dispatch as dispatch
    failures = int(getattr(task, 'consecutive_failures', 0) or 0)
    override = getattr(task, 'max_retries', None)
    limit = int(override) if override is not None else failure_limit(config)
    return failures < limit


def decide_resume(conn, task, run_id, *, config=None) -> ResumeDecision:
    """Read-only decision: does attempt *run_id* of *task* continue the previous
    attempt's session? Every condition from the R1 matrix must hold; the first
    failure collects as a reason code (all checks still run, so the refusal event
    names everything that failed)."""
    if not resume_session_enabled(config):
        return ResumeDecision(reasons=('kill_switch_off',))
    prev = previous_admitted_attempt(conn, task.id, run_id)
    if prev is None:
        return ResumeDecision()  # a first run: nothing to refuse, today's behaviour
    reasons: list = []
    if prev.outcome not in ELIGIBLE_OUTCOMES:
        reasons.append('outcome_not_eligible:' + (prev.outcome or 'none'))
    try:
        if _previous_worker_alive(conn, task.id, prev):
            reasons.append('previous_worker_alive')
    except Exception:
        # Fail-closed: any error reading worker info assumes the worker might still exist
        reasons.append('previous_worker_alive_check_failed')
    # The assignee since the previous attempt: a reassignment is a different task
    # identity, and its session (and its model route) with it.
    if getattr(task, 'assignee', None):
        row = conn.execute('SELECT profile FROM task_runs WHERE id=?', (prev.run_id,)).fetchone()
        run_profile = row[0] if row is not None else None
        if run_profile and run_profile != task.assignee:
            reasons.append('profile_changed')
    if _owner_pause(conn, task.id):
        reasons.append('owner_reclaim_blocked')
    if _sticky_block(conn, task.id):
        reasons.append('sticky_block')
    if _retry_status(conn, task.id, run_id) == 'review':
        reasons.append('review_lane')
    guard = _respawn_guard(conn, task.id)
    if guard:
        reasons.append('respawn_guard:' + str(guard))
    if not _retries_remaining(task, config):
        reasons.append('retries_exhausted')
    if reasons:
        return ResumeDecision(previous_run_id=prev.run_id, previous_outcome=prev.outcome,
                              reasons=tuple(reasons))
    return ResumeDecision(session_id=prev.session_id, previous_run_id=prev.run_id,
                          previous_outcome=prev.outcome)


def _owner_pause(conn, task_id) -> bool:
    """The owner-reclaim pause: a kill/report pair in flight must not be raced."""
    from hermes_cli.kanban_owner_recovery import owner_reclaim_blocked
    try:
        return bool(owner_reclaim_blocked(conn, task_id))
    except Exception:
        return True  # unreadable pause state refuses the resume, never crashes the dispatch


def _sticky_block(conn, task_id) -> bool:
    from hermes_cli import kanban_db as _kb
    try:
        return bool(_kb._has_sticky_block(conn, task_id))
    except Exception:
        return True


def _retry_status(conn, task_id, run_id) -> str:
    from hermes_cli import kanban_db as _kb
    try:
        return str(_kb._retry_status_for_run(conn, task_id, run_id))
    except Exception:
        return 'review'


def _respawn_guard(conn, task_id):
    from hermes_cli.kanban_db_respawn_guard import check_respawn_guard
    try:
        return check_respawn_guard(conn, task_id)
    except Exception:
        return 'respawn_guard_unreadable'