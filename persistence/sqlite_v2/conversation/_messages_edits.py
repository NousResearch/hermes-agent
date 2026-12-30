"""In-place rewrites as log entries: content, sidecar and display edits, deactivations, reactions, cooldowns, the
idempotent delivery rows and ``clear_transcript``.

A rewrite never updates a row: it appends an ``edit`` entry over the target's seq carrying the parts that change
(``_parts.slot_part``); readers overlay it. Reactions append to ``reactions`` (the current one is the newest per
author) and announcements to ``reaction_takes``.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Mapping, Optional, Sequence

from persistence import (
    CooldownRestoreRefused, MessageId, RowVisibility, SessionId, TurnLeaseLost,
)
from persistence.conversation.messages import (
    CooldownSnapshot, DelegationDelivery, NewMessage, Reaction, UnseenReaction,
)

from .. import sql_registry
from .._lineage import resolve_session_id
from ._messages_append import _uids_text, append_batch
from .._holder import TRANSCRIPT_WRITE_PATIENCE_S
from ..housekeeping.projections_maint import bump_session_projection_revision
from ._messages_log import append_edit, fence, transcript_write
from ._messages_reads import COOLDOWN, resume_chain, uid_rows, walk_back
from ._messages_rows import Row, load_ids, load_page, on_display
from ._parts import CONTENT_SLOT, Part, clean_text, parts_from_cells, slot_part, unset_part
from ._payloads import fill, spill

logger = logging.getLogger("hermes_state")

__all__ = [
    "append_once", "clear_cooldown", "clear_transcript", "deactivate", "deactivate_by_display_kind",
    "merge_display_metadata",
    "pending_reply_holds", "queue_purge", "record_cooldown", "record_tool_attempt", "restore_cooldown",
    "set_api_content", "set_display_kind", "set_reaction", "set_user_content", "settle_reply_visibility", "take_unseen",
    "tool_attempt_counts",
]

_RESOLVE = sql_registry.declare(
    "messages.edit.resolve", "hot write",
    "SELECT (SELECT s.id FROM sessions s WHERE s.id = ?1)",
)


def _resolved(conn: Any, raw_id: str) -> Optional[str]:
    return conn.execute(_RESOLVE, (raw_id,)).fetchone()[0]


def _content_part(content: Any, audience: str = "all") -> Part:
    probe = NewMessage("user", content)
    part = next(p for p in parts_from_cells(probe) if p.ordinal == CONTENT_SLOT)
    return Part(part.ordinal, part.kind, part.format, audience, part.call_id, part.tool_name, part.effect, part.body)


def _content_equal(row: Row, content: Any) -> bool:
    stored = row.cells.get("content")
    if isinstance(content, str):
        return isinstance(stored, str) and stored == clean_text(content)
    return stored == content


def _meta_part(meta: Optional[Mapping[str, Any]]) -> Part:
    return slot_part("display_metadata", dict(meta) if meta else None)


def _row(conn: Any, holder: Any, session_id: str, message_id: int) -> Optional[Row]:
    """One row of the session read inside a write, as displays show it (the display cells and reactions these
    verbs rewrite are the shown ones), its spilled bodies whole."""
    rows = [on_display(row) for row in load_ids(conn, session_id, [int(message_id)], in_write=True)[0]]
    fill(holder, rows)
    return rows[0] if rows else None


def _newest(conn: Any, holder: Any, session_id: str, match: Any) -> Optional[Row]:
    """The newest active row ``match`` accepts, each candidate read with its spilled bodies whole."""
    for row in walk_back(conn, session_id, view="active", in_write=True):
        fill(holder, [row])
        if match(row):
            return row
    return None


# ------------------------------------------------------------------ content and sidecars

def set_user_content(holder: Any, raw_id: str, message_id: int, content: Any,
                     display_metadata: Optional[Mapping[str, Any]]) -> bool:
    def write(conn: Any) -> bool:
        session_id = _resolved(conn, raw_id)
        row = _row(conn, holder, session_id, message_id) if session_id else None
        if (session_id is None or row is None or row.role != "user"
                or row.visibility is not RowVisibility.ACTIVE):
            return False
        audience = "display" if display_metadata is None and row.cells.get("api_content") is not None else "all"
        parts = [_content_part(content, audience)]
        if display_metadata is not None:
            meta = dict(row.display_metadata() or {})
            meta.pop("reactions", None)
            for key, value in display_metadata.items():
                if value is None:
                    meta.pop(key, None)
                else:
                    meta[key] = value
            parts += [_meta_part(meta), unset_part("api_content")]
        (parts,) = spill(holder, [sorted(parts, key=lambda p: p.ordinal)], patience_s=TRANSCRIPT_WRITE_PATIENCE_S)
        append_edit(conn, session_id, row.seq, "content", parts)
        return True
    return transcript_write(holder, write)


def set_api_content(holder: Any, raw_id: str, content: Any, api_content: str, *,
                    message_id: Optional[int] = None) -> bool:
    """Stamp ``api_content`` on the newest active user row (or the active user row ``message_id``) when its content
    equals ``content``."""
    def write(conn: Any) -> bool:
        session_id = _resolved(conn, raw_id)
        if session_id is None:
            return False
        if message_id is None:
            row = _newest(conn, holder, session_id, lambda r: r.role == "user")
        else:
            row = _row(conn, holder, session_id, message_id)
            if row is not None and (row.role != "user" or row.visibility is not RowVisibility.ACTIVE):
                row = None
        if row is None or not _content_equal(row, content):
            return False
        parts = [slot_part("api_content", api_content)]
        current = next((p for p in row.parts if p.ordinal == CONTENT_SLOT), None)
        if current is not None and current.audience != "display":
            parts.insert(0, Part(current.ordinal, current.kind, current.format, "display", current.call_id,
                                 current.tool_name, current.effect, current.body, current.blob_sha256))
        append_edit(conn, session_id, row.seq, "api_content", parts)
        return True
    return transcript_write(holder, write)


def set_display_kind(holder: Any, raw_id: str, *, role: str, content: str, display_kind: Optional[str],
                     display_metadata: Optional[Mapping[str, Any]]) -> bool:
    """Replace the display metadata of the newest active row with ``role`` and ``content``, and stamp its display
    kind when one is given (none keeps the row's own)."""
    if not raw_id or not role or not (display_kind or display_metadata) or content is None:
        return False

    def write(conn: Any) -> bool:
        session_id = _resolved(conn, raw_id)
        if session_id is None:
            return False
        row = _newest(conn, holder, session_id, lambda r: r.role == role and _content_equal(r, content))
        if row is None:
            return False
        parts = [slot_part("display_metadata", dict(display_metadata) if display_metadata else None)]
        if display_kind:
            parts.append(slot_part("display_kind", display_kind))
        append_edit(conn, session_id, row.seq, "display", parts)
        return True
    return transcript_write(holder, write)


def _merge_patch(target: Any, patch: Any) -> Any:
    """``patch`` merged into ``target`` as a JSON merge patch (RFC 7396, SQLite's ``json_patch``)."""
    if not isinstance(patch, Mapping):
        return patch
    out = dict(target) if isinstance(target, Mapping) else {}
    for key, value in patch.items():
        if value is None:
            out.pop(key, None)
        else:
            out[key] = _merge_patch(out.get(key), value)
    return out


def merge_display_metadata(holder: Any, raw_id: str, message_id: Any, *, display_kind: Optional[str],
                           display_metadata: Optional[Mapping[str, Any]]) -> bool:
    """Merge a turn's presentation into the active row it wrote, addressed by id: ``display_kind`` when given, and
    ``display_metadata`` as a merge patch over the stored metadata (keys another writer added stay)."""
    if not raw_id or isinstance(message_id, bool) or not isinstance(message_id, int) or message_id <= 0:
        return False
    if not (display_kind or display_metadata):
        return False

    def write(conn: Any) -> bool:
        session_id = _resolved(conn, raw_id)
        row = _row(conn, holder, session_id, message_id) if session_id else None
        if session_id is None or row is None or row.visibility is not RowVisibility.ACTIVE:
            return False
        parts = []
        if display_metadata:
            parts.append(slot_part("display_metadata", _merge_patch(_hold_metadata(row), dict(display_metadata))))
        if display_kind:
            parts.append(slot_part("display_kind", display_kind))
        append_edit(conn, session_id, row.seq, "display", parts)
        return True
    return transcript_write(holder, write)


# ------------------------------------------------------------------ tool attempts

_ATTEMPT = sql_registry.declare(
    "messages.tool_attempts.add", "hot write",
    "INSERT INTO tool_attempts(message_id, call_uid, attempt_uid) VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
)
_ATTEMPTS = sql_registry.declare(
    "messages.tool_attempts.count", "hot read",
    "SELECT call_uid, COUNT(*) FROM tool_attempts WHERE message_id = ? GROUP BY call_uid",
)


def _request(conn: Any, session_id: str, message_uid: str, *, in_write: bool) -> Optional[Row]:
    """The newest active assistant row of the session carrying ``message_uid`` (the request's current copy)."""
    rows = [r for r in uid_rows(conn, session_id, message_uid, in_write=in_write)
            if r.role == "assistant" and r.visibility is RowVisibility.ACTIVE]
    return rows[-1] if rows else None


def record_tool_attempt(holder: Any, raw_id: str, *, message_uid: str, call_id: str, call_uid: str,
                        attempt_uid: str, lease_holder: str) -> bool:
    """Record one possible dispatch of ``call_uid`` on the active request ``message_uid`` under the turn lease; False
    for a repeated attempt, or when the request is not active or does not map ``call_id`` to ``call_uid``."""
    if not all((message_uid, call_id, call_uid, attempt_uid, lease_holder)):
        return False

    def write(conn: Any) -> bool:
        session_id = fence(conn, raw_id, holder=lease_holder, ttl_s=300.0)
        row = _request(conn, session_id, message_uid, in_write=True)
        if row is None or (_uids_text(row.cells.get("tool_call_uids")) or {}).get(call_id) != call_uid:
            return False
        return conn.execute(_ATTEMPT, (row.id, call_uid, attempt_uid)).rowcount == 1
    return transcript_write(holder, write)


def tool_attempt_counts(conn: Any, session_id: str, message_uid: str) -> dict[str, int]:
    """Attempts per call uid on the active request ``message_uid`` (attempts on a copy since re-issued read as
    none)."""
    row = _request(conn, session_id, message_uid, in_write=False) if message_uid else None
    return {} if row is None else {uid: int(n) for uid, n in conn.execute(_ATTEMPTS, (row.id,))}


# ------------------------------------------------------------------ reply visibility holds

def _hold_metadata(row: Row) -> dict[str, Any]:
    meta = dict(row.display_metadata() or {})
    meta.pop("reactions", None)
    return meta


def pending_reply_holds(conn: Any, session_id: str) -> tuple[tuple[str, str], ...]:
    """The distinct ``(turn_id, admission_id)`` of the session's hidden assistant rows a silence hold still owns,
    active or archived (the display view: every row not rewound or deactivated), in log order."""
    holds: dict[tuple[str, str], None] = {}
    for row in map(on_display, load_page(conn, session_id, view="display", full=False, role="assistant")[0]):
        meta = row.stored_metadata() or {}
        turn, admission = meta.get("pending_silence_turn"), meta.get("silence_admission_id")
        if row.cells.get("display_kind") == "hidden" and isinstance(turn, str) and isinstance(admission, str):
            holds[(turn, admission)] = None
    return tuple(holds)


def settle_reply_visibility(holder: Any, session_id: str, message_id: Optional[int], *, turn_id: str,
                            hidden: bool) -> bool:
    """Settle the assistant rows the silence hold of ``turn_id`` owns (only ``message_id`` when given): each becomes
    hidden or shown and its hold is marked settled, its content and other metadata kept. False when no row of this
    session is owned by the turn or one of them was settled the other way; settling again the same way is True."""
    def write(conn: Any) -> bool:
        if not turn_id:
            return False
        rows = [on_display(r) for r in load_page(conn, session_id, view="display", in_write=True, role="assistant")[0]
                if message_id is None or r.id == int(message_id)]
        owned = [(row, _hold_metadata(row)) for row in rows]
        owned = [(row, meta) for row, meta in owned
                 if turn_id in (meta.get("pending_silence_turn"), meta.get("settled_silence_turn"))]
        if not owned:
            return False
        kind = "hidden" if hidden else None
        for row, meta in owned:
            shown = row.cells.get("display_kind")
            if meta.get("pending_silence_turn") != turn_id:
                if meta.get("settled_silence_turn") != turn_id or shown != kind:
                    return False
            elif shown != "hidden":
                return False
        for row, meta in owned:
            if meta.get("pending_silence_turn") != turn_id:
                continue                                   # settled this way already
            meta.pop("pending_silence_turn", None)
            meta["settled_silence_turn"] = turn_id
            append_edit(conn, session_id, row.seq, "display",
                        [slot_part("display_metadata", meta), slot_part("display_kind", kind)])
        return True
    return transcript_write(holder, write)


def deactivate(holder: Any, raw_id: str, message_id: int) -> bool:
    def write(conn: Any) -> bool:
        session_id = _resolved(conn, raw_id)
        row = _row(conn, holder, session_id, message_id) if session_id else None
        if session_id is None or row is None:
            return False
        if row.visibility is RowVisibility.ACTIVE:
            append_edit(conn, session_id, row.seq, "deactivate")
        return True
    return transcript_write(holder, write)


def deactivate_by_display_kind(holder: Any, raw_id: str, display_kind: str) -> int:
    def write(conn: Any) -> int:
        session_id = _resolved(conn, raw_id)
        if session_id is None:
            return 0
        rows = [r for r in load_page(conn, session_id, view="active", in_write=True)[0]
                if r.cells.get("display_kind") == display_kind]
        for row in rows:
            append_edit(conn, session_id, row.seq, "deactivate")
        return len(rows)
    return transcript_write(holder, write)


# ------------------------------------------------------------------ reactions

_REACTIONS = sql_registry.declare(
    "messages.reactions.of", "user read",
    """SELECT x.id, x.author, x.emoji, x.at, EXISTS (SELECT 1 FROM reaction_takes t WHERE t.reaction_id = x.id)
FROM reactions x WHERE x.message_id = ? ORDER BY x.author, x.id""",
)
_REACT = sql_registry.declare(
    "messages.reactions.add", "user read",
    "INSERT INTO reactions(message_id, session_id, author, emoji, at) VALUES (?, ?, ?, ?, ?)",
)
_UNSEEN = sql_registry.declare(
    "messages.reactions.unseen", "hot write",
    """SELECT x.id, x.message_id, x.emoji FROM json_each(?1) s CROSS JOIN reactions x INDEXED BY reactions_session
ON x.session_id = s.value
WHERE x.author = ?2 AND x.emoji IS NOT NULL
  AND x.id = (SELECT MAX(y.id) FROM reactions y WHERE y.message_id = x.message_id AND y.author = ?2)
  AND NOT EXISTS (SELECT 1 FROM reaction_takes t WHERE t.reaction_id = x.id)""",
    reason="the resume lineage's reactions (reactions_session range per lineage session, a short JSON array)",
    expect="VIRTUAL TABLE INDEX",
)
_TAKE = sql_registry.declare(
    "messages.reactions.take", "hot write",
    "INSERT OR IGNORE INTO reaction_takes(reaction_id, taken_at) VALUES (?, ?)",
)


def _current(conn: Any, message_id: int) -> list[Reaction]:
    latest: dict[str, tuple] = {}
    for rid, author, emoji, at, seen in conn.execute(_REACTIONS, (int(message_id),)):
        latest[author] = (rid, emoji, at, bool(seen))
    return [Reaction(emoji=emoji, author=author, at=float(at), seen=seen)
            for author, (rid, emoji, at, seen) in sorted(latest.items(), key=lambda kv: kv[1][0]) if emoji]


def set_reaction(holder: Any, raw_id: str, message_id: int, emoji: Optional[str], *,
                 author: str) -> Optional[tuple[Reaction, ...]]:
    def write(conn: Any) -> Optional[tuple[Reaction, ...]]:
        for sid in reversed(resume_chain(conn, raw_id, display=True)):
            row = _row(conn, holder, sid, message_id)
            if row is None:
                continue
            if row.visibility is RowVisibility.REWOUND:
                return None
            previous = next((r for r in _current(conn, message_id) if r.author == author), None)
            if emoji and (previous is None or previous.emoji != emoji):
                conn.execute(_REACT, (int(message_id), sid, author, clean_text(emoji), time.time()))
            elif previous is not None:
                conn.execute(_REACT, (int(message_id), sid, author, None, time.time()))
            return tuple(_current(conn, message_id))
        return None
    return transcript_write(holder, write)


def _mark_seen(conn: Any, row: Row, author: str) -> None:
    """Mark ``author``'s reaction in the row's stored display metadata seen (the reaction the append mirrored), as the
    legacy take rewrote the column."""
    meta = row.stored_metadata() or {}
    listed = meta.get("reactions")
    if not isinstance(listed, list):
        return
    meta = {**meta, "reactions": [{**item, "seen": True} if isinstance(item, dict) and item.get("author") == author
                                  else item for item in listed]}
    append_edit(conn, row.session_id, row.seq, "display", [_meta_part(meta)])


def take_unseen(holder: Any, raw_id: str, *, author: str) -> tuple[UnseenReaction, ...]:
    def write(conn: Any) -> tuple[UnseenReaction, ...]:
        chain = resume_chain(conn, raw_id)
        found = conn.execute(_UNSEEN, (json.dumps(chain), author)).fetchall()
        if not found:
            return ()
        by_message = {int(mid): (int(rid), emoji) for rid, mid, emoji in found}
        out: list[tuple[int, UnseenReaction, int]] = []
        mirrored: list[Row] = []
        for sid in chain:
            for row in map(on_display, load_ids(conn, sid, sorted(by_message), in_write=True)[0]):
                if row.visibility is RowVisibility.REWOUND:
                    continue
                rid, emoji = by_message[row.id]
                if row.mirrored.get(author) == rid:
                    mirrored.append(row)
                content = row.cells.get("content")
                out.append((row.id, UnseenReaction(row_id=MessageId(row.id), role=row.role, emoji=emoji or "",
                                                   text=content if isinstance(content, str) else ""), rid))
        out.sort(key=lambda item: item[0])
        if out:
            now = time.time()
            conn.executemany(_TAKE, [(rid, now) for _id, _u, rid in out])
            for row in mirrored:
                _mark_seen(conn, row, author)
        return tuple(item[1] for item in out)
    return transcript_write(holder, write)


# ------------------------------------------------------------------ compression cooldown

_COOLDOWN_SET = sql_registry.declare(
    "messages.cooldown.record", "hot write",
    """INSERT INTO session_runtime(session_id, compaction_cooldown_until, compaction_error, updated_at)
SELECT ?1, ?2, ?3, ?4 WHERE EXISTS (SELECT 1 FROM sessions WHERE id = ?1)
ON CONFLICT(session_id) DO UPDATE SET
    compaction_cooldown_until = MAX(COALESCE(compaction_cooldown_until, excluded.compaction_cooldown_until),
                                    excluded.compaction_cooldown_until),
    compaction_error = excluded.compaction_error, updated_at = excluded.updated_at""",
)
_COOLDOWN_CLEAR = sql_registry.declare(
    "messages.cooldown.clear", "hot write",
    "UPDATE session_runtime SET compaction_cooldown_until = NULL, compaction_error = NULL, updated_at = ?2 "
    "WHERE session_id = ?1",
)
_COOLDOWN_EXACT = sql_registry.declare(
    "messages.cooldown.restore", "hot write",
    """INSERT INTO session_runtime(session_id, compaction_cooldown_until, compaction_error, updated_at)
SELECT ?1, ?2, ?3, ?4 WHERE true
ON CONFLICT(session_id) DO UPDATE SET compaction_cooldown_until = excluded.compaction_cooldown_until,
    compaction_error = excluded.compaction_error, updated_at = excluded.updated_at""",
)
def record_cooldown(holder: Any, raw_id: str, until: float, error: Optional[str]) -> None:
    holder.write(lambda conn: conn.execute(_COOLDOWN_SET, (raw_id, float(until), error, time.time())))


def clear_cooldown(holder: Any, raw_id: str) -> None:
    holder.write(lambda conn: conn.execute(_COOLDOWN_CLEAR, (raw_id, time.time())))


def restore_cooldown(holder: Any, raw_id: str, snapshot: CooldownSnapshot) -> None:
    def write(conn: Any) -> None:
        present, _until, _error = conn.execute(COOLDOWN, (raw_id,)).fetchone()
        if not present:
            return
        if not snapshot.present:
            raise CooldownRestoreRefused(SessionId(raw_id))
        conn.execute(_COOLDOWN_EXACT, (raw_id, snapshot.until, snapshot.error, time.time()))
        _p, until, error = conn.execute(COOLDOWN, (raw_id,)).fetchone()
        if until != snapshot.until or error != snapshot.error:
            raise CooldownRestoreRefused(SessionId(raw_id))
    holder.write(write)


# ------------------------------------------------------------------ idempotent delivery rows

_META_MATCH = sql_registry.declare(
    "messages.meta_match", "hot write",
    """SELECT m.id, p.blob_sha256 FROM messages m CROSS JOIN parts p ON p.message_id = m.id AND p.ordinal = 7
WHERE m.session_id = ?1 AND m.kind IN ('message', 'observation') AND m.role = 'user'
  AND CASE WHEN p.blob_sha256 IS NOT NULL THEN 1            -- a spilled body is a cut preview: matched whole below
           ELSE json_extract(p.body, ?2) = ?3 AND COALESCE(json_extract(p.body, ?4), '') = ?5 END
ORDER BY m.seq DESC""",
    reason="one session's user entries (its (session_id, seq) autoindex range), each one parts PK seek",
    expect="SEARCH p USING INDEX sqlite_autoindex_parts_1 (message_id=? AND ordinal=?)",
)


def append_once(holder: Any, raw_id: str, message: NewMessage, key: tuple[str, Any, str, Any]) -> MessageId:
    """Append ``message`` (a user row) unless a row of the session or its continuation ancestors already carries
    the same ``key`` (``(path, value, second path, second value)`` in its display metadata); refuses a new insert
    under a live turn lease or on a session ended by compression."""
    path, value, path2, value2 = key

    def find(conn: Any) -> Optional[int]:
        # The session and its compression ancestors only (an open parent is not searched); a matching row of any
        # visibility answers: the identity survives the row leaving the active set.
        from .lineage import resume_lineage_in
        resolved = resolve_session_id(conn, raw_id) or raw_id
        for sid in reversed(resume_lineage_in(conn, resolved)):
            for mid, sha in conn.execute(_META_MATCH, (sid, path, value, path2, value2 or "")).fetchall():
                if sha is None:
                    return int(mid)
                row = load_ids(conn, sid, [mid], in_write=True)[0][0]
                fill(holder, [row])
                meta = row.display_metadata() or {}
                if meta.get(path[2:]) == value and (meta.get(path2[2:]) or "") == (value2 or ""):
                    return row.id
        return None

    def guard(conn: Any) -> Optional[int]:
        found = find(conn)
        if found is not None:
            return found
        fence(conn, raw_id, holder=None, ttl_s=0.0)
        if _live_lease(conn, raw_id):
            raise TurnLeaseLost(SessionId(raw_id))
        return None

    found = transcript_write(holder, guard)
    if found is not None:
        return MessageId(found)
    result = append_batch(holder, raw_id, [message], lease_holder=None, chunk_rows=None, ttl_s=300.0)
    return result.outcomes[0].id


_LIVE_LEASE = sql_registry.declare(
    "messages.lease.live", "hot write",
    "SELECT 1 FROM leases WHERE session_id = ?1 AND resource = 'turn' AND holder IS NOT NULL AND expires_at > ?2",
)


def _live_lease(conn: Any, raw_id: str) -> bool:
    """Whether a live turn lease holds ``raw_id`` or the conversation it belongs to (a compression ancestor's lease
    fences its continuation)."""
    now = time.time()
    if conn.execute(_LIVE_LEASE, (raw_id, now)).fetchone() is not None:
        return True
    from ..authority._shared import conversation_key
    key = conversation_key(conn, raw_id)
    return key != raw_id and conn.execute(_LIVE_LEASE, (key, now)).fetchone() is not None


def delivery_message(delivery: DelegationDelivery) -> NewMessage:
    meta = dict(delivery.metadata)
    kind = "hidden" if meta.get("presentation_suppressed") else "async_delegation_complete"
    return NewMessage("user", delivery.content, display_kind=kind, display_metadata=meta)


# ------------------------------------------------------------------ clear

_CLEAR_IDS = sql_registry.declare(
    "messages.clear.ids", "admin",
    "SELECT id FROM messages WHERE session_id = ?1 AND kind != 'prefix'",
    reason="one session's entries (its (session_id, seq) autoindex range)",
    expect="SEARCH messages USING INDEX sqlite_autoindex_messages_1 (session_id=?)",
)
_CLEAR = sql_registry.declare(
    "messages.clear", "admin",
    "DELETE FROM messages WHERE session_id = ?1 AND kind != 'prefix'",
    reason="one session's entries (its (session_id, seq) autoindex range); parts and reactions go by cascade",
    expect="SEARCH messages USING INDEX sqlite_autoindex_messages_1 (session_id=?)",
)
_PURGE_QUEUE = sql_registry.declare(
    "messages.clear.purge_queue", "admin",
    "INSERT OR IGNORE INTO search_purge(docid) SELECT value FROM json_each(?1)",
    reason="the cleared entries' ids only (a JSON array)", expect="VIRTUAL TABLE INDEX",
)
_DROP_ROLLUP = sql_registry.declare(
    "messages.clear.rollup", "admin",
    "DELETE FROM session_rollup WHERE session_id = ?1",
)


def clear_transcript(holder: Any, raw_id: str) -> None:
    """Delete every transcript entry of the session (its prefix entries stay); after commit, queue the deleted ids for
    the search postings purge and drop the session's rollup row (both rebuildable, so best effort)."""
    def write(conn: Any) -> tuple[Optional[str], list[int]]:
        session_id = _resolved(conn, raw_id)
        if session_id is None:
            return None, []
        ids = [int(r[0]) for r in conn.execute(_CLEAR_IDS, (session_id,))]
        if ids:
            conn.execute(_CLEAR, (session_id,))
            bump_session_projection_revision(conn)
        return session_id, ids

    session_id, ids = transcript_write(holder, write)
    if session_id is not None:
        queue_purge(holder, session_id, ids)


def queue_purge(holder: Any, session_id: str, ids: Sequence[int]) -> None:
    """After a commit that deleted entries: queue their ids for the search postings purge and drop the session's
    rollup row, in one projections.db transaction (best effort: both are rebuildable)."""
    def projections(conn: Any) -> None:
        if ids:
            conn.execute(_PURGE_QUEUE, (json.dumps(list(ids)),))
        conn.execute(_DROP_ROLLUP, (session_id,))
    try:
        holder.write(projections, file="projections")
    except Exception:                                      # missed postings stay, unreturned, until a rebuild
        logger.warning("sqlite-v2: queueing the search purge of %s failed", session_id, exc_info=True)
