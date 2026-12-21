"""Claimed goal/loop writes that raced a rotating compression.

A manual compress can rotate the conversation while the viewer judges a turn off the session's mutation lock
(``gateway/session_viewer_automation.py``). The rotation carries the goal/loop rows to the continuation byte for
byte and archives the parent's (``persistence/sqlite/workers/_compression.py::_migrate_rotation_automation``), so a
write claimed against the row as read retries on the continuation and lands only while that row is still the
identical one: the decision applies exactly once, wherever the conversation now lives.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from hermes_cli.goals.manager import GoalState, _identity, _meta_key

logger = logging.getLogger(__name__)


def moved_by_compression(db: Any, session_id: str) -> Optional[str]:
    """The live continuation a rotating compression moved *session_id* to, else None (still the tip, or
    the store cannot say)."""
    try:
        tip = db.lineage.tip(session_id)
    except Exception as exc:
        logger.debug("compression tip lookup failed for %s: %s", session_id, exc)
        return None
    return str(tip) if tip and str(tip) != session_id else None


def judged_row(db: Any, session_id: str, judged: dict[str, Any]) -> tuple[str, str, Optional[str], Optional[GoalState]]:
    """``(session_id, key, raw, state)`` of the goal row a judged write compares against: the session's own,
    or the continuation's when a compression moved the goal there unchanged since the judge read it."""
    key = _meta_key(session_id)
    raw = db.state_meta.get(key) if db is not None else None
    current = GoalState.from_json(raw) if raw else None
    if db is not None and (current is None or _identity(current) != judged):
        moved = moved_by_compression(db, session_id)
        moved_raw = db.state_meta.get(_meta_key(moved)) if moved else None
        moved_state = GoalState.from_json(moved_raw) if moved_raw else None
        if moved and moved_state is not None and _identity(moved_state) == judged:
            return moved, _meta_key(moved), moved_raw, moved_state
    return session_id, key, raw, current