"""A session's durable queue hold on sqlite-v2: the request ids a person's Stop held, in ``state_meta`` under
:data:`QUEUE_HOLD_PREFIX` plus the session id (a sorted JSON list), legacy's key and value. Every step runs on the
caller's connection: a claim honours the hold its own write transaction reads.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Iterable, Optional

from ._admissions_rows import QUEUE_HOLD_PREFIX, drop_meta, get_meta, put_meta

__all__ = ["add_held", "held_requests", "parse_hold", "release_hold"]

logger = logging.getLogger("hermes_state")


def parse_hold(session_id: str, stored: Optional[str]) -> frozenset[str]:
    """The stored hold's request ids. An unreadable value holds nothing, as before any Stop was stored: refusing every
    claim on a hold no view can read back would leave the drain retrying forever."""
    if stored is None:
        return frozenset()
    try:
        held = json.loads(stored)
    except (TypeError, ValueError):
        held = None
    if not isinstance(held, list) or not all(isinstance(value, str) for value in held):
        logger.warning("Session %s: its stored queue hold is unreadable (%.80r); the queue runs as not held. "
                       "Stop the session again to hold it.", session_id, stored)
        return frozenset()
    return frozenset(held)


def held_requests(conn: Any, session_id: str) -> frozenset[str]:
    return parse_hold(session_id, get_meta(conn, QUEUE_HOLD_PREFIX + session_id))


def add_held(conn: Any, session_id: str, request_ids: Iterable[str],
             held: Optional[frozenset[str]] = None) -> frozenset[str]:
    """The hold grown by ``request_ids`` (``held`` the stored hold when the caller already read it)."""
    held = held_requests(conn, session_id) if held is None else held
    merged = held | frozenset(request_ids)
    if merged != held:
        put_meta(conn, QUEUE_HOLD_PREFIX + session_id, json.dumps(sorted(merged)))
    return merged


def release_hold(conn: Any, session_id: str) -> bool:
    return drop_meta(conn, (QUEUE_HOLD_PREFIX + session_id,)) > 0
