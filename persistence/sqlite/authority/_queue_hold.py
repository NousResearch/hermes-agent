"""A session's durable queue hold: the request ids a person's Stop held, in ``state_meta`` under
:data:`QUEUE_HOLD_PREFIX` plus the session id (a sorted JSON list). Every step runs on the caller's
connection: a claim reads the hold it honours in its own write transaction, and ``queue_hold`` reads
on a read connection.
"""

from __future__ import annotations

import json
import logging

QUEUE_HOLD_PREFIX = 'gateway.queue_hold.v1.'

logger = logging.getLogger("hermes_state")

__all__ = ['QUEUE_HOLD_PREFIX', 'add_held', 'held_requests', 'inherit_hold', 'release_hold', 'resume_hold']


def held_requests(conn, session_id: str) -> frozenset[str]:
    """The stored hold. An unreadable value holds nothing, as before any Stop was stored: refusing every
    claim on a hold no view can read back would leave the drain retrying forever."""
    row = conn.execute('SELECT value FROM state_meta WHERE key=?', (QUEUE_HOLD_PREFIX + session_id,)).fetchone()
    if row is None:
        return frozenset()
    try:
        held = json.loads(row[0])
    except (TypeError, ValueError):
        held = None
    if not isinstance(held, list) or not all(isinstance(value, str) for value in held):
        logger.warning("Session %s: its stored queue hold is unreadable (%.80r); the queue runs as not held. "
                       "Stop the session again to hold it.", session_id, row[0])
        return frozenset()
    return frozenset(held)


def add_held(conn, session_id: str, request_ids) -> frozenset[str]:
    held = held_requests(conn, session_id)
    merged = held | frozenset(request_ids)
    if merged != held:
        conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                     (QUEUE_HOLD_PREFIX + session_id, json.dumps(sorted(merged))))
    return merged


def release_hold(conn, session_id: str) -> bool:
    return conn.execute('DELETE FROM state_meta WHERE key=?', (QUEUE_HOLD_PREFIX + session_id,)).rowcount > 0


def inherit_hold(conn, session_id: str, replaced_admission_id: str, request_id: str) -> None:
    """A replacement of a held row (an edit, an automation supersede or fold) stays held under its own request id."""
    old = conn.execute('SELECT request_id FROM session_admissions WHERE admission_id=?',
                       (replaced_admission_id,)).fetchone()
    if old is not None and old[0] in held_requests(conn, session_id):
        add_held(conn, session_id, (request_id,))


def resume_hold(conn, session_id: str) -> bool:
    """A person's new input resumes the queue, unless an ``unknown`` turn or worker still fences it (the fence
    ``claim`` refuses ``unknown_execution`` on): the Stop stays independent of that fence. True when the fence
    kept the hold, stored or not (a Stop whose write failed holds only in its owner's view)."""
    from ..workers._runtime_workers import worker_states
    if (conn.execute("SELECT 1 FROM session_admissions WHERE target_session_id=? AND status='unknown' LIMIT 1",
                     (session_id,)).fetchone() is None and 'unknown' not in worker_states(conn, session_id)):
        release_hold(conn, session_id)
        return False
    return True
