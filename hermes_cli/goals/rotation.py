"""Goal/loop rows that a rotating compression moved while a judged decision was in flight.

A manual compress can rotate the conversation while the viewer judges a turn off the session's mutation lock
(``gateway/session_viewer_automation.py``). The rotation carries the goal/loop rows to the continuation byte for
byte and archives the parent's (``persistence/sqlite/workers/_compression.py::_migrate_rotation_automation``).

One rule for every judged read and write: the row a decision was made about is found by following the session's
compression chain, and accepted only while it is still that exact row (``matches``). A decision lands exactly
once, wherever the conversation now lives, through any number of rotations (one landing between the lookup and
the conditional write included); a row changed meanwhile (a replaced goal, an edit, a pause) wins and the stale
decision is dropped. A manager re-reading after it lost follows the chain too, so it reports the live row (the
edit or pause that won), never the archived parent's ``cleared`` copy.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

# More rotations than this inside one judged decision means the row keeps moving: give up (superseded).
_MAX_HOPS = 16


def moved_by_compression(db: Any, session_id: str) -> Optional[str]:
    """The live continuation a rotating compression moved *session_id* to, else None (still the tip, or
    the store cannot say)."""
    try:
        tip = db.lineage.tip(session_id)
    except Exception:
        logger.debug("compression tip lookup failed for %s", session_id, exc_info=True)
        return None
    return str(tip) if tip and str(tip) != session_id else None


def locate(db: Any, session_id: str, key: Callable[[str], str],
           matches: Callable[[str], bool]) -> Optional[tuple[str, str]]:
    """``(session_id, raw)`` of the row *matches* accepts: the session's own, else on the continuation a
    compression moved it to. None when the row changed (or the store cannot say)."""
    sid = session_id
    for _ in range(_MAX_HOPS if db is not None else 0):
        raw = db.state_meta.get(key(sid))
        if raw and matches(raw):
            return sid, raw
        moved = moved_by_compression(db, sid)
        if not moved:
            return None
        sid = moved
    return None


def claimed_write(db: Any, session_id: str, key: Callable[[str], str], matches: Callable[[str], bool],
                  write: Callable[[str, str], bool]) -> Optional[str]:
    """Run ``write(session_id, expected_raw)`` (a compare-and-set) against the located row; when it misses
    because a compression moved the row again in between, locate it and retry. The session it landed on,
    or None (the row changed: the caller's decision is stale)."""
    for _ in range(_MAX_HOPS):
        found = locate(db, session_id, key, matches)
        if found is None:
            return None
        session_id, raw = found
        if write(session_id, raw):
            return session_id
        if not moved_by_compression(db, session_id):
            return None
    return None


def _archived(raw: Optional[str]) -> bool:
    try:
        return raw is None or json.loads(raw).get("status") == "cleared"
    except (ValueError, AttributeError):
        return False


def live_session(db: Any, session_id: str, key: Callable[[str], str]) -> str:
    """The session a manager re-reads: its own while its row is live, else the compression tip its archived
    row moved to (where it may since have been edited, paused or replaced). A row archived without moving
    (stopped before the compression) stays where it is."""
    if db is None or not _archived(db.state_meta.get(key(session_id))):
        return session_id
    moved = moved_by_compression(db, session_id)
    return moved if moved and db.state_meta.get(key(moved)) is not None else session_id


# --- the goal family (hermes_cli.goals.manager imports this module; its names load lazily) ---------------

def _goal_matches(judged: dict[str, Any]) -> Callable[[str], bool]:
    from hermes_cli.goals.manager import GoalState, _identity

    def matches(raw: str) -> bool:
        try:
            return _identity(GoalState.from_json(raw)) == judged
        except (ValueError, TypeError, AttributeError):
            return False
    return matches


def locate_goal(db: Any, session_id: str, judged: dict[str, Any]) -> Optional[str]:
    """The session holding the goal exactly as judged (*judged* is its ``_identity``), else None."""
    from hermes_cli.goals.manager import _meta_key
    found = locate(db, session_id, _meta_key, _goal_matches(judged))
    return found[0] if found else None


def save_judged_goal(db: Any, session_id: str, state: Any, judged: dict[str, Any], new_blocker: bool) -> Optional[str]:
    """Compare-and-set *state* over the goal row still exactly as judged, wherever a compression moved it;
    the session it landed on, or None (superseded)."""
    from hermes_cli.goals.manager import _meta_key, _write_goal
    return claimed_write(db, session_id, _meta_key, _goal_matches(judged),
                         lambda sid, raw: _write_goal(db, _meta_key(sid), state, new_blocker, expected=raw))


def live_goal_session(db: Any, session_id: str) -> str:
    from hermes_cli.goals.manager import _meta_key
    return live_session(db, session_id, _meta_key)
