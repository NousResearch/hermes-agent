"""/goal wait barriers that need an owner-side wake.

A barrier (``/goal wait <seconds>``, a judged wait, ``wait_for_session``) is re-read when a turn's judge runs,
except on the classic CLI, which polls it from its own idle hook (``_maybe_resume_parked_goal``). A goal nobody
drives — a gateway-owned one, with no other traffic — therefore stayed parked once its deadline passed.

These are the store-wide scans such an owner polls, plus the read-only barrier test between them. The barrier's
rules live in :class:`hermes_cli.goals.manager.GoalManager` and are read here through its own module, so a
patched or replaced rule is seen once; settling one is always the manager's compare-and-set write, and only
after the wake it decided on actually ran.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Optional

# Read through the module: the barrier's rules are the manager's, and a test (or a build) that replaces one
# of them must see the replacement here too.
from hermes_cli.goals import manager as _manager
from hermes_cli.goals.manager import GoalState

logger = logging.getLogger(__name__)

# The ``goal:`` rows ``GoalState`` is stored under (``manager._meta_key`` is the one writer of the shape).
_META_PREFIX = _manager._meta_key("")


def is_parked(state: Optional[GoalState]) -> bool:
    """True while a wait barrier (pid, session or deadline) is SET on *state*, satisfied or not."""
    return bool(state is not None and (
        state.waiting_on_pid is not None or state.waiting_on_session is not None
        or bool(state.waiting_until)))


def barrier_still(session_id: str, state: Optional[GoalState], *, resuming: bool = False) -> Optional[bool]:
    """Whether *state*'s wait barrier still holds; ``None`` when it has no barrier. READ-ONLY.

    ``GoalManager.is_waiting`` clears a satisfied barrier; an idle wake must not, because the wake it decided
    on has not run yet (a refused admission has to leave the wait standing for the next tick).
    """
    if state is None:
        return None
    if resuming and _manager.count_active_delegations(session_id):
        return True  # a surface's own reminder must not run ahead of the results
    if state.waiting_on_session is not None:
        still = _manager._session_waiting(state.waiting_on_session)
    elif state.waiting_on_pid is not None:
        still = _manager._pid_alive(state.waiting_on_pid)
    elif state.waiting_until:
        still = time.time() < state.waiting_until
        if still and state.waiting_on_delegations > 0:
            # Set because of live delegations: the moment one of them returned it lifts.
            live = _manager.count_active_delegations(session_id)
            if live < state.waiting_on_delegations:
                still = False
    else:
        return None
    if still and state.waiting_since and state.waiting_until == 0.0 and (
            time.time() - state.waiting_since > _manager._MAX_BARRIER_WAIT_S):
        # A watcher or poller that never exits would otherwise park the goal indefinitely (one run sat
        # 3 h 22 min on a poller that outlived the work it was polling).
        logger.info("goal %s: wait barrier on %s exceeded %ds; resuming judging",
                    session_id, state.waiting_on_session or state.waiting_on_pid,
                    _manager._MAX_BARRIER_WAIT_S)
        still = False
    return still


def list_parked_goals() -> list[tuple[str, GoalState]]:
    """``[(session_id, GoalState), ...]`` for every ACTIVE goal holding a wait barrier; ``[]`` on any DB error.

    The idle scan's input: it only narrows the stores' rows, so a hit is re-read through its manager before
    anything is resumed or cleared.
    """
    db = _manager._get_session_db()
    if db is None:
        return []
    try:
        entries = db.state_meta.list_prefix(_META_PREFIX)
    except Exception as exc:  # health: allow BLE001 -- an unreadable store yields no rows, as list_active_loops
        logger.debug("GoalManager: list_parked_goals read failed: %s", exc)
        return []
    out: list[tuple[str, GoalState]] = []
    for entry in entries:
        session_id = entry.key[len(_META_PREFIX):]
        if not session_id or not entry.value:
            continue
        try:
            state = GoalState.from_json(entry.value)
        except Exception as exc:  # health: allow BLE001 -- a corrupt row is no parked goal, not a read failure
            logger.debug("GoalManager: could not parse stored goal for %s: %s", session_id, exc)
            continue
        if state.status == "active" and is_parked(state):
            out.append((session_id, state))
    return out


def store_has_parked_goal(db: Any, *, live_sessions_only: bool = False) -> bool:
    """True when *db* holds an ACTIVE parked ``goal:`` row — or a row that cannot be parsed (unknown, so the
    caller keeps its full scan). Unlike :func:`list_parked_goals` this takes the store explicitly and
    propagates read errors, so an idle gate can tell "empty" from "unavailable".

    ``live_sessions_only``: count only a goal whose session is still open. A closed session's parked goal is
    resumed by hand, never by an idle wake, so it must not hold an idle-exiting gateway awake; a session
    ended by a vanished viewer (an orphan reap) never was closed and still counts. A chat its owner archived
    on purpose is dormant too; the idle sweep's own archive is not (it un-archives on the next turn)."""
    from gateway.session_viewer_close import ended_without_a_close
    from persistence.core.identity import SessionId

    for entry in db.state_meta.list_prefix(_META_PREFIX):
        if not entry.value:
            return True
        try:
            state = GoalState.from_json(entry.value)
        except Exception:  # health: allow BLE001 -- unparseable is "cannot prove empty": keep the full scan
            return True
        if state.status != "active" or not is_parked(state):
            continue
        if not live_sessions_only:
            return True
        session_id = entry.key[len(_META_PREFIX):]
        row = db.sessions.get(SessionId(session_id)) if session_id else None
        if row is None or (row.archived and not row.auto_archived):
            continue
        if row.ended_at is None or ended_without_a_close(row.end_reason):
            return True
    return False
