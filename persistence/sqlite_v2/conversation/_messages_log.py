"""Writing the log: the append fence, entry and part inserts, edit and cover entries.

Every transcript write runs in one state.db transaction (``write_txn``, transcript patience) that first reads the fence
(the session row, its end, and the turn lease on the addressed id), then appends. Appends never update a row
(``messages`` and ``parts`` are append-only): a rewrite is an ``edit`` entry over the target's seq carrying the new
parts, a deactivation an ``edit`` entry with ``edit_op = 'deactivate'``. Queued usage rows ride every transcript write
(``flush_usage=True``).
"""

from __future__ import annotations

import json
import time
from typing import Any, Optional, Sequence

from persistence import CompressionClosed, SessionId, SessionRowMissing, TurnLeaseLost

from .. import sql_registry
from .._holder import TRANSCRIPT_WRITE_PATIENCE_S
from ..housekeeping.projections_maint import bump_session_projection_revision
from ._parts import Part

__all__ = ["CALL_UIDS", "append_edit", "fence", "insert_entries", "insert_parts", "transcript_write"]

_FENCE = sql_registry.declare(
    "messages.append.fence", "hot write",
    """SELECT s.id, s.ended_at, s.end_reason, l.holder, l.expires_at,
       CASE WHEN s.end_reason = 'compression' THEN
           (SELECT k.session_id FROM links k WHERE k.from_session_id = s.id AND k.kind = 'continuation'
            ORDER BY k.created_at DESC, k.session_id DESC LIMIT 1) END
FROM sessions s LEFT JOIN leases l ON l.session_id = s.id AND l.resource = 'turn'
WHERE s.id = ?1""",
)

_RENEW = sql_registry.declare(
    "messages.append.renew_lease", "hot write",
    "UPDATE leases SET expires_at = ?3 WHERE session_id = ?1 AND resource = 'turn' AND holder = ?2",
)

# One statement appends the batch's entries at the session's next seqs (one autoindex seek for the head).
_INSERT = sql_registry.declare(
    "messages.append.entries", "hot write",
    """INSERT INTO messages(session_id, seq, kind, role, created_at, finish_reason, token_count, legacy_uid)
SELECT ?1, b.head + j.key + 1, j.value ->> 0, j.value ->> 1, j.value ->> 2, j.value ->> 3, j.value ->> 4, j.value ->> 5
FROM (SELECT COALESCE(MAX(seq), 0) AS head FROM messages WHERE session_id = ?1) b, json_each(?2) j
RETURNING id, seq""",
    reason="the batch's own rows (a JSON array the caller sized), inserted in one pass",
    expect="VIRTUAL TABLE INDEX",
)

# A tool result names the seq of its call: the batch's own call when the batch holds it (?7), else the newest earlier
# call with its id in the session (parts_call_id, covering), else its own seq.
_PARTS = sql_registry.declare(
    "messages.append.parts", "hot write",
    """INSERT INTO parts(message_id, ordinal, kind, format, audience, call_id, call_seq, tool_name, effect, body,
                  blob_sha256)
VALUES (?1, ?2, ?3, ?4, ?5, ?6,
        CASE WHEN ?3 = 'tool_call' THEN ?8
             WHEN ?3 = 'tool_result' THEN COALESCE(?7,
                 (SELECT MAX(m.seq) FROM parts c INDEXED BY parts_call_id CROSS JOIN messages m ON m.id = c.message_id
                  WHERE c.kind = 'tool_call' AND c.call_id = ?9 AND m.session_id = ?10 AND m.seq < ?8), ?8) END,
        ?11, ?12, ?13, ?14)""",
)

# The uid map of the newest call with this id in the session (a tool result appended after its call's batch).
CALL_UIDS = sql_registry.declare(
    "messages.append.call_uids", "hot write",
    """SELECT u.body FROM parts c INDEXED BY parts_call_id CROSS JOIN messages m ON m.id = c.message_id
LEFT JOIN parts u ON u.message_id = m.id AND u.ordinal = 12
WHERE c.kind = 'tool_call' AND c.call_id = ?2 AND m.session_id = ?1
ORDER BY c.message_id DESC LIMIT 1""",
)

_EDIT = sql_registry.declare(
    "messages.edit.entry", "hot write",
    """INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq, edit_op)
SELECT ?1, COALESCE(MAX(seq), 0) + 1, 'edit', ?2, ?3, ?3, ?4 FROM messages WHERE session_id = ?1
RETURNING id, seq""",
)


def fence(conn: Any, raw_id: str, *, holder: Optional[str], ttl_s: float, now: Optional[float] = None,
          check_closed: bool = True) -> str:
    """Check the transcript write guards inside ``conn``'s write transaction and return the resolved session id:
    ``SessionRowMissing`` for a missing session, ``CompressionClosed`` for one ended by compression (unless
    ``check_closed`` is False), ``TurnLeaseLost`` when ``holder`` is given and the turn lease on the addressed id does not
    name it (an expired lease that still names it is renewed for ``ttl_s``). The turn lease is the resolved session's
    (compression no longer starts a session, so the session is the conversation)."""
    row = conn.execute(_FENCE, (raw_id,)).fetchone()
    if row is None:
        if holder:
            # The lease guard runs before the missing-session check: a holder without the id's lease loses.
            from ..authority.coordination import _LEASE
            found = conn.execute(_LEASE, (raw_id, "turn")).fetchone()
            if found is None or found[0] != holder:
                raise TurnLeaseLost(SessionId(raw_id))
        raise SessionRowMissing(SessionId(raw_id))
    session_id, _ended_at, end_reason, lease_holder, expires_at, tip = row
    if check_closed and end_reason == "compression":
        raise CompressionClosed(SessionId(raw_id), SessionId(tip or raw_id))
    if holder:
        lease_key = session_id
        if lease_holder != holder:
            from ..authority._shared import conversation_key
            from ..authority.coordination import _LEASE
            lease_key = conversation_key(conn, session_id)
            if lease_key != session_id:
                found = conn.execute(_LEASE, (lease_key, "turn")).fetchone()
                lease_holder, expires_at = (found[0], found[1]) if found is not None else (None, None)
        if lease_holder != holder:
            raise TurnLeaseLost(SessionId(raw_id))
        now = time.time() if now is None else now
        if expires_at is not None and expires_at <= now:
            renew_lease(conn, lease_key, holder, now + max(0.1, float(ttl_s)))
    return session_id


def renew_lease(conn: Any, raw_id: str, holder: str, expires_at: float) -> None:
    conn.execute(_RENEW, (raw_id, holder, expires_at))


def insert_entries(conn: Any, session_id: str, entries: Sequence[tuple]) -> list[tuple[int, int]]:
    """Append ``entries`` (``(kind, role, created_at, finish_reason, token_count, legacy_uid)`` each) at the session's
    next seqs, in order; returns ``(id, seq)`` per entry."""
    if not entries:
        return []
    rows = conn.execute(_INSERT, (session_id, json.dumps([list(e) for e in entries]))).fetchall()
    bump_session_projection_revision(conn)
    return sorted(((int(i), int(s)) for i, s in rows), key=lambda pair: pair[1])


def insert_parts(conn: Any, session_id: str, rows: Sequence[tuple[int, int, Sequence[Part], dict[str, int]]]) -> None:
    """Insert every part of ``rows`` (``(message_id, seq, parts, call_seqs)``; ``call_seqs`` maps a call id to the seq
    of its call earlier in the same batch) with one ``executemany``."""
    params = []
    for message_id, seq, parts, call_seqs in rows:
        for part in parts:
            lookup = part.call_id.split("|", 1)[0].strip() if part.call_id else None
            params.append((message_id, part.ordinal, part.kind, part.format, part.audience, part.call_id,
                           call_seqs.get(lookup) if lookup else None, seq, lookup, session_id, part.tool_name,
                           part.effect, part.body, part.blob_sha256))
    if params:
        conn.executemany(_PARTS, params)


def append_edit(conn: Any, session_id: str, target_seq: int, op: str, parts: Sequence[Part] = (),
                *, now: Optional[float] = None) -> tuple[int, int]:
    """Append one ``edit`` entry over ``target_seq`` with ``parts``; returns its ``(id, seq)``."""
    row = conn.execute(_EDIT, (session_id, time.time() if now is None else now, int(target_seq), op)).fetchone()
    edit_id, edit_seq = int(row[0]), int(row[1])
    bump_session_projection_revision(conn)
    if parts:
        insert_parts(conn, session_id, [(edit_id, edit_seq, parts, {})])
    return edit_id, edit_seq


def transcript_write(holder: Any, fn: Any) -> Any:
    """``fn(conn)`` in one state.db transaction with transcript patience; queued usage rides along."""
    return holder.write(fn, patience_s=TRANSCRIPT_WRITE_PATIENCE_S, flush_usage=True)
