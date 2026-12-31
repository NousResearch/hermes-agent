"""/goal wait barriers that need an owner-side wake.

A barrier (``/goal wait <seconds>``, a judged wait, ``wait_for_session``) is re-read only when a turn's judge
happens to run, except on the classic CLI, whose own idle tick polls it (``_maybe_resume_parked_goal``). A goal
nobody drives — a gateway-owned one with no attached viewer — therefore stayed parked once its deadline passed.
These are the store-wide scans an idle owner polls; the barrier itself is always settled by a
:class:`~hermes_cli.goals.manager.GoalManager` so delegations, the age cap and a concurrent replace keep their
one rule.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from hermes_cli.goals.manager import GoalState, _get_session_db, _meta_key

logger = logging.getLogger(__name__)

# The ``goal:`` rows ``GoalState`` is stored under (``manager._meta_key`` is the one writer of the shape).
_META_PREFIX = _meta_key("")


def is_parked(state: Optional[GoalState]) -> bool:
    """True while a wait barrier (pid, session or deadline) is SET on *state*, satisfied or not."""
    return bool(state is not None and (
        state.waiting_on_pid is not None or state.waiting_on_session is not None
        or bool(state.waiting_until)))


def list_parked_goals() -> list[tuple[str, GoalState]]:
    """``[(session_id, GoalState), ...]`` for every ACTIVE goal holding a wait barrier; ``[]`` on any DB error.

    The idle scan's input: it only narrows the stores' rows, so a hit is re-read through its manager before
    anything is resumed or cleared.
    """
    db = _get_session_db()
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


def store_has_parked_goal(db: Any) -> bool:
    """True when *db* holds an ACTIVE parked ``goal:`` row — or a row that cannot be parsed (unknown, so the
    caller keeps its full scan). Unlike :func:`list_parked_goals` this takes the store explicitly and
    propagates read errors, so an idle gate can tell "empty" from "unavailable"."""
    for entry in db.state_meta.list_prefix(_META_PREFIX):
        if not entry.value:
            return True
        try:
            state = GoalState.from_json(entry.value)
        except Exception:  # health: allow BLE001 -- unparseable is "cannot prove empty": keep the full scan
            return True
        if state.status == "active" and is_parked(state):
            return True
    return False
