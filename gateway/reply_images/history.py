"""Every stored row a conversation was built from, for the check of a reply's picture addresses."""

from __future__ import annotations

import math
from typing import Any

from persistence.conversation.messages import TranscriptRead, TranscriptView
from persistence.core.identity import SessionId

_MAX_SEGMENTS = 100  # defensive, like the store's own lineage walks


def every_stored_row(store: Any, session_id: str) -> list[dict[str, Any]]:
    """The rows of ``session_id`` and of the sessions it continues, oldest session first, archived and
    rewound rows included. Each session is read on its own: a lineage read merges copies, and would put a
    summary where the row it was merged into began. A compaction's child continues all of its parent. A
    branch or fork holds only the rows that were live when it was made, so its parent is read too, but only
    up to that moment: the parent chat may go on without it."""
    sessions: list[list[dict[str, Any]]] = []
    visited: set[str] = set()
    current, until = SessionId(session_id), math.inf
    while current not in visited and len(visited) < _MAX_SEGMENTS:
        visited.add(current)
        rows = store.messages.read_transcript(current, TranscriptRead(view=TranscriptView.ALL))
        sessions.append([row.as_wire_row() for row in rows if row.timestamp <= until])
        record = store.sessions.get(current)
        parent = record.parent_session_id if record else None
        if not parent:
            break
        if record.branched_from == parent:
            until = min(until, record.started_at)
        elif not store.lineage.is_compression_child(record):
            break  # a reset or a delegated run: another conversation
        current = parent
    return [row for rows in reversed(sessions) for row in rows]
