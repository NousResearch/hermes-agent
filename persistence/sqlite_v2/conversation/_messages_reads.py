"""The single-purpose transcript reads: ids, watermarks, counts, revisions, probes and the store-wide sweeps.

Walks newest-first read the log back a page at a time (``_messages_rows.load_page``) and stop at the first row that
answers; counts and id lists read entry ids only (no parts). The store-wide sweeps stream in rowid batches inside one
read snapshot that ends when the iterator is exhausted or closed.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Iterator, Optional, Sequence

from persistence import RowVisibility, SessionId
from persistence.conversation.messages import (
    CompressionCooldown, ConversationRevision, CooldownSnapshot, MessageStorageState,
)

from .. import _lineage, sql_registry
from ._lineage_graph import across_overflow_resets
from ._messages_display import has_copies
from ._messages_rows import _HEAD, _MSG, _TAKEN_BACK, LATER_TEXT_COPY, LIVE_CARRY_SLOT, NOT_TAKEN_BACK, SEQ_MAX, Row, display_index, load_ids, load_page

__all__ = [
    "active_ids",
    "anchor_seq",
    "blocked_tool_results",
    "carried_original",
    "continuation_chain",
    "conversation_revision",
    "cooldown",
    "cooldown_snapshot",
    "copy_spans",
    "count_all",
    "count_around",
    "count_view",
    "cursor_counts",
    "display_chain",
    "display_count",
    "gateway_owner_row",
    "has_any_message",
    "has_platform_message_id",
    "json_list",
    "latest_boundary",
    "latest_role",
    "message_session",
    "pr_url_rows",
    "resume_chain",
    "resume_count",
    "spillover_rows",
    "storage_state",
    "terminal_tool_calls",
    "tool_calls_before",
    "uid_rows",
    "walk_back",
    "walk_forward",
]

_IDS_REASON = ("one session's log: the (session_id, seq) autoindex range of its entries, each probed against the "
               "session's short hidden-range list")
_IDS_EXPECT = "SEARCH m USING INDEX sqlite_autoindex_messages_1 (session_id=?"

_IDS = sql_registry.declare(
    "messages.ids", "hot read",
    f"""WITH {_HEAD}
SELECT m.id FROM vis CROSS JOIN messages m ON m.session_id = (SELECT v FROM r) AND m.seq BETWEEN vis.lo AND vis.hi
WHERE m.kind IN {_MSG}
ORDER BY m.seq""",
    reason=_IDS_REASON, expect=_IDS_EXPECT,
)

# The view's visible seq ranges (``vis``, the complement of the hidden ranges) each read as one index range, so the
# count never tests a row against every hiding cover.
_COUNT_RANGES = f"""WITH {_HEAD},
{_TAKEN_BACK}
SELECT COUNT(*) FROM (SELECT 1 FROM vis CROSS JOIN messages m
    ON m.session_id = (SELECT v FROM r) AND m.seq >= vis.lo AND m.seq <= MIN(vis.hi, :before - 1)
  WHERE vis.lo < :before AND m.kind IN {_MSG}
  AND (:view != 'display' OR NOT EXISTS (
      SELECT 1 FROM parts p WHERE p.message_id = m.id AND p.ordinal = 4 AND p.audience = 'model'))
  AND (:view != 'display' OR NOT ({LATER_TEXT_COPY})){NOT_TAKEN_BACK}
  LIMIT :cap + 0)"""
# A view with no entry that hides (``hid`` would be empty) sees every transcript row below ``:before``: counted
# straight off the (session_id, seq) range, without building the session's cover list and ranges. That is the ALL
# view always, and the resume and active views when the session holds no rewind, for active no compaction or prune
# either (``messages_edits`` seeks, probed first), and no deactivate edit (a walk of its edit entries to the first
# one, probed last). Otherwise the ranges count. (pp-b2, O18.) The display view keeps the ranges count for its
# model-only filter.
_COUNT = sql_registry.declare(
    "messages.count.view", "user read",
    f"""SELECT CASE WHEN :view = 'all' OR (:view IN ('resume', 'active')
    AND NOT EXISTS (SELECT 1 FROM messages c INDEXED BY messages_edits
                    WHERE c.session_id = :sid AND c.kind != 'message' AND c.kind = 'rewind')
    AND (:view = 'resume' OR NOT EXISTS (SELECT 1 FROM messages c INDEXED BY messages_edits
                    WHERE c.session_id = :sid AND c.kind != 'message' AND c.kind IN ('compaction', 'prune')))
    AND NOT EXISTS (SELECT 1 FROM messages c INDEXED BY messages_edits
                    WHERE c.session_id = :sid AND c.kind != 'message' AND c.kind = 'edit' AND c.edit_op = 'deactivate'))
THEN (SELECT COUNT(*) FROM (SELECT 1 FROM messages m
    WHERE m.session_id = :sid AND m.seq <= MIN(:before - 1, 4611686018427387904) AND m.kind IN {_MSG}
    LIMIT :cap + 0))
ELSE ({_COUNT_RANGES}) END""",
    reason=_IDS_REASON + "; a view nothing hides counts the session's range directly after its messages_edits "
                         "probes, else the visible ranges come from that list; the count stops at the caller's cap",
    expect=_IDS_EXPECT,
)

_REVISION = sql_registry.declare(
    "messages.revision", "hot read",
    f"""WITH {_HEAD}
SELECT COUNT(m.id), COALESCE(MAX(m.id), 0),
       (SELECT COUNT(*) FROM cov WHERE kind = 'edit')
       + COALESCE((SELECT MAX(x.id) FROM reactions x WHERE x.session_id = (SELECT v FROM r)), 0)
FROM vis CROSS JOIN messages m ON m.session_id = (SELECT v FROM r) AND m.seq BETWEEN vis.lo AND vis.hi
WHERE m.kind IN {_MSG}""",
    reason=_IDS_REASON, expect=_IDS_EXPECT,
)

_COUNT_ALL = sql_registry.declare(
    "messages.count_all", "admin",
    f"SELECT COUNT(*) FROM messages WHERE kind IN {_MSG}",
    reason="store-wide row count for stats and admin only (O(messages), as legacy)", expect="SCAN messages",
)

_ANY = sql_registry.declare(
    "messages.any", "admin",
    f"SELECT 1 FROM messages WHERE kind IN {_MSG} LIMIT 1",
    reason="stops at the first transcript entry (every session's first entries are its prefix and its prompt)",
    expect="SCAN messages",
)

_OWNER = sql_registry.declare(
    "messages.entry.owner", "user read",
    "SELECT session_id FROM messages WHERE id = ?",
)

_PLATFORM_ID = sql_registry.declare(
    "messages.platform_id", "hot read",
    """SELECT 1 FROM messages m CROSS JOIN parts p ON p.message_id = m.id AND p.ordinal = 10
WHERE m.session_id = ?1 AND p.body = ?2 LIMIT 1""",
    reason="one session's entries (its (session_id, seq) autoindex range), each one parts PK seek; stops at the first "
           "match", expect="SEARCH p USING INDEX sqlite_autoindex_parts_1 (message_id=? AND ordinal=?)",
)

# Newest first: the user entries of the session whose display metadata (inline, or the spilled body) names the owner,
# as written or as an edit entry over them rewrote it; the caller checks each candidate's current metadata.
_OWNER_META = "json_extract(CASE WHEN p.blob_sha256 IS NOT NULL THEN CAST(pl.data AS TEXT) ELSE p.body END, " \
              "'$.gateway_input_owner') = :owner"
_OWNER_ROWS = sql_registry.declare(
    "messages.gateway_owner", "hot read",
    f"""WITH r(v) AS MATERIALIZED (SELECT :sid)
SELECT m.id, m.seq FROM messages m CROSS JOIN parts p ON p.message_id = m.id AND p.ordinal = 7
LEFT JOIN pl.payloads pl ON pl.sha256 = p.blob_sha256
WHERE m.session_id = (SELECT v FROM r) AND m.kind IN ('message', 'compaction') AND m.role = 'user' AND {_OWNER_META}
UNION
SELECT t.id, t.seq FROM messages e INDEXED BY messages_edits
CROSS JOIN parts p ON p.message_id = e.id AND p.ordinal = 7
LEFT JOIN pl.payloads pl ON pl.sha256 = p.blob_sha256
CROSS JOIN messages t ON t.session_id = e.session_id AND t.seq = e.to_seq
WHERE e.session_id = (SELECT v FROM r) AND e.kind != 'message' AND e.kind = 'edit' AND t.kind IN ('message', 'compaction')
  AND t.role = 'user'
  AND {_OWNER_META}
ORDER BY 2 DESC""",
    reason="a backward walk of one session's entries (its (session_id, seq) autoindex range) and of its edit entries "
           "(messages_edits range), each one parts PK seek; the union sorts the matching rows only",
    expect="SEARCH p USING INDEX sqlite_autoindex_parts_1 (message_id=? AND ordinal=?)",
)

_BY_UID = sql_registry.declare(
    "messages.by_uid", "hot read",
    "SELECT id FROM messages INDEXED BY messages_legacy_uid WHERE session_id = ?1 AND legacy_uid = ?2",
)

_CARRIED_ORIGINAL = sql_registry.declare(
    "messages.carried_original", "hot read",
    f"""SELECT MIN(o.id) FROM messages e INDEXED BY messages_edits
CROSS JOIN parts p ON p.message_id = e.id AND p.ordinal = {LIVE_CARRY_SLOT}
CROSS JOIN messages o ON o.session_id = ?1 AND o.seq = e.to_seq
WHERE e.session_id = ?1 AND e.kind != 'message' AND e.kind = 'edit' AND e.seq > ?2
  AND e.edit_op = 'display' AND p.audience = 'display' AND p.body = ?3""",
)

# Each named uid's first and newest stored copy in the session (main 3a507a1971a, f539b361289: the newest copy of a
# message decides whether recall shows it, and its first copy places it).
_COPY_SPANS = sql_registry.declare(
    "messages.copies.span", "user read",
    f"""SELECT j.value, MIN(m.seq), MAX(m.seq) FROM json_each(?2) j
CROSS JOIN messages m INDEXED BY messages_legacy_uid ON m.session_id = ?1 AND m.legacy_uid = j.value
WHERE m.kind IN {_MSG} GROUP BY j.value""",
    reason="the named uids only (a JSON array bounded by one page of rows), each a messages_legacy_uid range of its "
           "copies",
    expect="USING INDEX messages_legacy_uid (session_id=? AND legacy_uid=?)",
)

_ANCHOR = sql_registry.declare(
    "messages.anchor", "user read",
    f"SELECT seq FROM messages WHERE id = ?2 AND session_id = ?1 AND kind IN {_MSG}",
)

_AROUND = sql_registry.declare(
    "messages.around.counts", "user read",
    f"""SELECT (SELECT COUNT(*) FROM messages WHERE session_id = ?1 AND seq < ?2 AND kind IN {_MSG}),
       (SELECT COUNT(*) FROM messages WHERE session_id = ?1 AND seq > ?2 AND kind IN {_MSG})""",
)

_PR_URLS = sql_registry.declare(
    "messages.pr_urls", "user read",
    f"""SELECT m.session_id, m.id FROM json_each(?1) s CROSS JOIN messages m ON m.session_id = s.value
CROSS JOIN parts p ON p.message_id = m.id AND p.ordinal = 4
LEFT JOIN pl.payloads pl ON pl.sha256 = p.blob_sha256
WHERE m.role = 'tool' AND m.kind IN {_MSG}
  AND (CASE WHEN p.blob_sha256 IS NOT NULL THEN CAST(pl.data AS TEXT) ELSE p.body END) LIKE '%/pull/%'""",
    reason="the named sessions' entries only (their (session_id, seq) ranges), each one parts PK seek, as legacy's "
           "per-session scan",
    expect="VIRTUAL TABLE INDEX",
)

_CALLS_BEFORE = sql_registry.declare(
    "messages.tool_calls_before", "user read",
    f"""SELECT m.id, '[' || group_concat(CASE WHEN p.blob_sha256 IS NOT NULL THEN CAST(pl.data AS TEXT) ELSE p.body END,
                                ', ') || ']',
       (SELECT u.body FROM parts u WHERE u.message_id = m.id AND u.ordinal = 12)
FROM json_each(?1) s CROSS JOIN messages m ON m.session_id = s.value
CROSS JOIN parts p ON p.message_id = m.id AND p.ordinal >= 100
LEFT JOIN pl.payloads pl ON pl.sha256 = p.blob_sha256
WHERE m.id < ?2 AND m.role = 'assistant' AND m.kind IN {_MSG}
GROUP BY m.id ORDER BY m.id DESC LIMIT ?3 + 0""",
    reason="the named segments' entries only (their (session_id, seq) ranges, a short JSON array); the grouping and "
           "order sort their tool-calling assistant entries",
    expect="VIRTUAL TABLE INDEX",
)

_CURSOR = sql_registry.declare(
    "messages.cursor_state", "user read",
    f"""WITH {_HEAD},
shown(id) AS (SELECT m.id FROM vis CROSS JOIN messages m
    ON m.session_id = (SELECT v FROM r) AND m.seq BETWEEN vis.lo AND vis.hi WHERE m.kind IN {_MSG})
SELECT (SELECT COUNT(*) FROM shown WHERE id <= :through),
       COUNT(*) - (SELECT COUNT(*) FROM shown)
FROM messages m WHERE m.session_id = (SELECT v FROM r) AND m.kind IN {_MSG}""",
    reason=_IDS_REASON, expect=_IDS_EXPECT,
)

_BOUNDARY = sql_registry.declare(
    "messages.peer_boundary", "hot read",
    "SELECT MAX(generation) FROM peer_boundaries WHERE source = ? AND session_key = ?",
)

COOLDOWN = sql_registry.declare(
    "messages.cooldown.read", "hot read",
    """SELECT EXISTS (SELECT 1 FROM sessions WHERE id = ?1),
       (SELECT compaction_cooldown_until FROM session_runtime WHERE session_id = ?1),
       (SELECT compaction_error FROM session_runtime WHERE session_id = ?1)""",
)

# The newest active-view entry (the rows ``messages.page.latest`` picks for ``active``: no compaction, prune, rewind or
# deactivate cover over its seq) whose role is not ``session_meta``/``system``, with the role its cells read (the
# ``hermes.role`` part over the stored role), walking back from the newest entry; it stops at an entry whose cells an
# edit entry, a tool-fields part or a role part not held inline as written (spilled, redacted) can rewrite
# (``tricky``): only an assembled row answers for that one. The walk reads the newest :data:`_ROLE_WINDOW` seqs only
# (each candidate probes the covers past it, so an unbounded walk under many covers costs their product); an answer
# beyond them is the assembled walk's.
_ROLE_PART, _TOOL_FIELDS_PART, _ROLE_WINDOW = 9, 15, 64
_ROLE_OF = f"COALESCE((SELECT p.body FROM parts p WHERE p.message_id = m.id AND p.ordinal = {_ROLE_PART}), m.role)"
_TRICKY = f"""(EXISTS (SELECT 1 FROM messages e INDEXED BY messages_edit_target
                    WHERE e.session_id = m.session_id AND e.kind = 'edit' AND e.to_seq = m.seq)
            OR EXISTS (SELECT 1 FROM parts f WHERE f.message_id = m.id AND f.ordinal = {_TOOL_FIELDS_PART})
            OR EXISTS (SELECT 1 FROM parts q WHERE q.message_id = m.id AND q.ordinal = {_ROLE_PART}
                       AND (q.body IS NULL OR q.blob_sha256 IS NOT NULL OR q.format != 'hermes.role')))"""
_LATEST_ROLE = sql_registry.declare(
    "messages.latest_role", "hot read",
    f"""WITH r(v) AS MATERIALIZED (SELECT ?1),
top(s) AS MATERIALIZED (SELECT MAX(seq) FROM messages WHERE session_id = (SELECT v FROM r))
SELECT (SELECT s FROM top), hit.role, hit.tricky FROM (SELECT 1) one LEFT JOIN (
    SELECT {_ROLE_OF} AS role, {_TRICKY} AS tricky FROM messages m
    WHERE m.session_id = (SELECT v FROM r) AND m.seq > (SELECT s FROM top) - {_ROLE_WINDOW} AND m.kind IN {_MSG}
      AND NOT EXISTS (SELECT 1 FROM messages h INDEXED BY messages_edits_seq
                      WHERE h.session_id = m.session_id AND h.kind != 'message' AND h.seq > m.seq
                        AND h.kind IN ('compaction', 'prune', 'rewind', 'edit') AND h.from_seq IS NOT NULL
                        AND (h.kind IN ('compaction', 'prune', 'rewind') OR h.edit_op = 'deactivate')
                        AND m.seq BETWEEN h.from_seq AND h.to_seq)
      AND ({_TRICKY} OR {_ROLE_OF} NOT IN ('session_meta', 'system'))
    ORDER BY m.seq DESC LIMIT 1) hit""",
    reason="the newest 64 seqs of one session's log (its (session_id, seq) autoindex range), each probed against the "
           "cover entries past it (messages_edits_seq); the one-row result joins the constant row",
    expect="sqlite_autoindex_messages_1 (session_id=? AND seq>?)",
)


def latest_role(conn: Any, session_id: str) -> tuple[bool, Optional[str]]:
    """``(answered, role)``: the role of the session's newest active row not ``session_meta``/``system`` (None when it
    holds none), read off the log's newest seqs without assembling rows; ``answered`` False when the row it stopped at
    has cells only an assembly reads, or when no row answered among the newest seqs and older ones exist, so only the
    assembled walk (``walk_back``) answers."""
    top, role, tricky = conn.execute(_LATEST_ROLE, (session_id,)).fetchone()
    if tricky is None:                                  # no row answered among the newest seqs
        return (top is None or int(top) <= _ROLE_WINDOW), None
    return (False, None) if tricky else (True, role)


def active_ids(conn: Any, session_id: str, *, view: str = "active") -> list[int]:
    return [int(r[0]) for r in conn.execute(_IDS, {"sid": session_id, "view": view})]


def count_view(conn: Any, session_id: str, *, view: str, cap: int = -1, before: int = SEQ_MAX) -> int:
    """How many rows of the session ``view`` shows below seq ``before``, counted up to ``cap``."""
    return int(conn.execute(_COUNT, {"sid": session_id, "view": view, "cap": int(cap),
                                     "before": int(before)}).fetchone()[0])


def display_count(conn: Any, session_id: str) -> int:
    """The rows a display read shows, counted on the (session_id, seq) index (carried-forward copies are marked
    ``audience='model'`` at write time)."""
    return count_view(conn, session_id, view="display")


def count_all(conn: Any) -> int:
    return int(conn.execute(_COUNT_ALL).fetchone()[0])


def has_any_message(conn: Any) -> bool:
    return conn.execute(_ANY).fetchone() is not None


def message_session(conn: Any, message_id: int) -> Optional[str]:
    row = conn.execute(_OWNER, (int(message_id),)).fetchone()
    return row[0] if row else None


def resume_chain(conn: Any, session_id: str, *, display: bool = False) -> list[str]:
    """The session's resume lineage: its continuation ancestors and itself, oldest first (the resolved id; the raw id
    when it names no session). ``display``: a read that only shows messages also crosses an overflow reset."""
    resolved = _lineage.resolve_session_id(conn, session_id)
    if resolved is None:
        return [session_id]
    return display_chain(conn, resolved) if display else continuation_chain(conn, resolved)


def continuation_chain(conn: Any, session_id: str) -> list[str]:
    """The stored session ``session_id`` and its continuation ancestors, oldest first."""
    chain = list(_lineage.lineage_session_ids(conn, session_id))
    return chain[:chain.index(session_id) + 1] if session_id in chain else [session_id]


def display_chain(conn: Any, session_id: str) -> list[str]:
    """:func:`continuation_chain` as a read that only shows messages walks it: across each overflow reset too."""
    return across_overflow_resets(conn, continuation_chain(conn, session_id), lambda sid: continuation_chain(conn, sid))


def conversation_revision(conn: Any, session_id: str, *, include_lineage: bool) -> ConversationRevision:
    ids = resume_chain(conn, session_id) if include_lineage else [session_id]
    count = top = revision = 0
    for sid in ids:
        c, m, r = conn.execute(_REVISION, {"sid": sid, "view": "active"}).fetchone()
        count, top, revision = count + int(c), max(top, int(m)), revision + int(r)
    return ConversationRevision(lineage_ids=tuple(SessionId(i) for i in ids), active_count=count,
                                max_active_id=top, transcript_revision=revision)


def resume_count(conn: Any, session_id: str, *, cap: int, tip_only: bool) -> int:
    """The rows a resume loads, counted up to ``cap``: the tip's active rows, or the lineage's display set."""
    if tip_only:
        return count_view(conn, session_id, view="active", cap=cap)
    total = 0
    for sid in resume_chain(conn, session_id, display=True):
        total += count_view(conn, sid, view="resume", cap=cap - total)
        if total >= cap:
            break
    return total


def walk_back(conn: Any, session_id: str, *, view: str, before: int = SEQ_MAX, batch: int = 64,
              in_write: bool = False, first: Optional[int] = None) -> Iterator[Row]:
    """The session's rows in ``view`` below seq ``before``, newest first, a page at a time: pages of ``batch`` rows,
    or, with ``first``, a first page of ``first`` rows and each next page twice the last, up to ``batch`` (a reader
    that usually stops at the newest rows assembles only those)."""
    size = batch if first is None else max(1, min(int(first), batch))
    while True:
        rows, _covers = load_page(conn, session_id, view=view, latest=True, before=before, limit=size,
                                  in_write=in_write)
        yield from reversed(rows)
        if len(rows) < size:
            return
        before = rows[0].seq
        size = min(size * 2, batch)


def walk_forward(conn: Any, session_id: str, *, view: str, after: int = 0, batch: int = 64,
                 first: Optional[int] = None) -> Iterator[Row]:
    """The session's rows in ``view`` above seq ``after``, oldest first, a page at a time (``first`` as in
    :func:`walk_back`)."""
    size = batch if first is None else max(1, min(int(first), batch))
    while True:
        rows, _covers = load_page(conn, session_id, view=view, after=after, limit=size)
        yield from rows
        if len(rows) < size:
            return
        after = rows[-1].seq
        size = min(size * 2, batch)


def uid_rows(conn: Any, session_id: str, uid: str, *, in_write: bool = False) -> list[Row]:
    """Every row of the session carrying ``uid`` (its copies), in seq order (a messages_legacy_uid seek)."""
    ids = [int(r[0]) for r in conn.execute(_BY_UID, (session_id, uid))]
    return load_ids(conn, session_id, ids, in_write=in_write)[0] if ids else []


def carried_original(conn: Any, session_id: str, seq: int, copy_id: int) -> Optional[int]:
    """The displayed original's row id for a hidden carried copy, else None."""
    row = conn.execute(_CARRIED_ORIGINAL, (session_id, int(seq), str(int(copy_id)))).fetchone()
    return int(row[0]) if row and row[0] is not None else None


def copy_spans(conn: Any, session_id: str, uids: Sequence[str]) -> dict[str, tuple[int, int]]:
    """``{uid: (seq of its first copy, seq of its newest copy)}`` in the session for each of ``uids`` it holds."""
    if not uids:
        return {}
    return {uid: (int(lo), int(hi)) for uid, lo, hi in conn.execute(_COPY_SPANS, (session_id, json.dumps(sorted(uids))))}


def anchor_seq(conn: Any, session_id: str, message_id: int) -> Optional[int]:
    """The seq of row ``message_id`` when it is a transcript row of the session, else None."""
    row = conn.execute(_ANCHOR, (session_id, int(message_id))).fetchone()
    return int(row[0]) if row else None


def count_around(conn: Any, session_id: str, seq: int) -> tuple[int, int]:
    """How many transcript rows of every visibility the session holds before and after ``seq``."""
    before, after = conn.execute(_AROUND, (session_id, int(seq))).fetchone()
    return int(before), int(after)


def pr_url_rows(conn: Any, session_ids: Sequence[str]) -> list[Row]:
    """The tool rows of the sessions whose result holds ``/pull/``, in id order (current content re-checked)."""
    found: dict[str, list[int]] = {}
    for sid, mid in conn.execute(_PR_URLS, (json.dumps(list(session_ids)),)):
        found.setdefault(sid, []).append(int(mid))
    rows = [row for sid, ids in found.items() for row in load_ids(conn, sid, ids)[0]]
    return sorted((r for r in rows if isinstance(r.cells.get("content"), str) and _PULL.search(r.cells["content"])),
                  key=lambda r: r.id)


_PULL = re.compile("/pull/", re.IGNORECASE | re.ASCII)       # LIKE's match: ASCII case-insensitive


def tool_calls_before(conn: Any, session_ids: Sequence[str], before_id: int,
                      limit: int) -> list[tuple[Optional[str], Optional[str]]]:
    rows = conn.execute(_CALLS_BEFORE, (json.dumps(list(session_ids)), int(before_id), int(limit))).fetchall()
    return [(calls, uids) for _mid, calls, uids in rows]


def cursor_counts(conn: Any, session_id: str, through_id: int) -> tuple[int, int]:
    """``(live rows with id at most through_id, inactive rows)`` of one session."""
    live, inactive = conn.execute(_CURSOR, {"sid": session_id, "view": "active", "through": int(through_id)}).fetchone()
    return int(live or 0), int(inactive or 0)


def has_platform_message_id(conn: Any, session_id: str, platform_message_id: str) -> bool:
    return conn.execute(_PLATFORM_ID, (session_id, platform_message_id)).fetchone() is not None


def gateway_owner_row(conn: Any, session_id: str, owner: str, *,
                       keep: Callable[[Row], bool]) -> Optional[int]:
    """The id of the newest user row of the session whose current display metadata names ``owner`` and that
    ``keep`` accepts (its visibility and observation as read now), else None."""
    ids = [int(r[0]) for r in conn.execute(_OWNER_ROWS, {"sid": session_id, "owner": owner})]
    for start in range(0, len(ids), 32):
        chunk = ids[start:start + 32]
        rows = {row.id: row for row in load_ids(conn, session_id, chunk)[0]}
        for rid in chunk:
            row = rows.get(rid)
            if row is None:
                continue
            meta = row.display_metadata() or {}
            if meta.get("gateway_input_owner") == owner and keep(row):
                return rid
    return None


def latest_boundary(conn: Any, source: str, session_key: str) -> Optional[int]:
    row = conn.execute(_BOUNDARY, (source, session_key)).fetchone()
    return int(row[0]) if row and row[0] is not None else None


def cooldown(conn: Any, session_id: str, at: float) -> Optional[CompressionCooldown]:
    present, until, error = conn.execute(COOLDOWN, (session_id,)).fetchone()
    if not present or until is None or float(until) <= at:
        return None
    return CompressionCooldown(until=float(until), error=error)


def cooldown_snapshot(conn: Any, session_id: str) -> CooldownSnapshot:
    present, until, error = conn.execute(COOLDOWN, (session_id,)).fetchone()
    if not present:
        return CooldownSnapshot(present=False)
    return CooldownSnapshot(present=True, until=None if until is None else float(until), error=error)


def storage_state(conn: Any, message_id: int) -> Optional[MessageStorageState]:
    """The owning session, visibility and ``superseded`` flag of one stored row."""
    owner = message_session(conn, message_id)
    if owner is None:
        return None
    rows, _covers = load_ids(conn, owner, [message_id])
    if not rows:
        return None
    row = rows[0]
    uid = row.cells.get("message_uid")
    superseded = row.visibility is RowVisibility.REWOUND and bool(uid) and any(
        other.seq > row.seq and other.cells.get("content") != row.cells.get("content")
        for other in uid_rows(conn, owner, uid))
    return MessageStorageState(session_id=SessionId(owner), visibility=row.visibility, superseded=superseded)


# ------------------------------------------------------------------ store-wide sweeps

_SWEEP_BATCH = 500

# The sessions a time-windowed sweep reads: those the rollup saw active since the time, and those with entries the
# rollup has not folded yet (past rollup_state.msg_through); a store never folded reads every session's entries.
_ACTIVE_SINCE = """th(v) AS MATERIALIZED (SELECT COALESCE((SELECT msg_through FROM pj.rollup_state WHERE singleton = 1), 0)),
cand(sid) AS MATERIALIZED (
    SELECT r.session_id FROM pj.session_rollup r INDEXED BY session_rollup_recent WHERE r.last_activity_at >= :since
    UNION
    SELECT m.session_id FROM messages m NOT INDEXED WHERE m.id > (SELECT v FROM th))"""
_SWEEP_REASON = ("time-windowed analytics sweep: the sessions active since the time (session_rollup_recent range) and "
                 "those with unfolded entries (the rowid range past rollup_state.msg_through), each its (session_id, "
                 "seq) range filtered on time; the candidate union and the id order sort those rows only")

_TOOL_CALLS_SINCE = sql_registry.declare(
    "messages.sweep.tool_calls", "analytics",
    f"""WITH {_ACTIVE_SINCE}
SELECT m.id, m.session_id,
       '[' || group_concat(CASE WHEN p.blob_sha256 IS NOT NULL THEN CAST(pl.data AS TEXT) ELSE p.body END, ', ') || ']'
FROM cand c CROSS JOIN messages m INDEXED BY sqlite_autoindex_messages_1 ON m.session_id = c.sid
CROSS JOIN parts p ON p.message_id = m.id AND p.ordinal >= 100
LEFT JOIN pl.payloads pl ON pl.sha256 = p.blob_sha256
WHERE m.id > :after AND m.created_at >= :since AND m.role = 'assistant' AND m.kind IN {_MSG}
GROUP BY m.id ORDER BY m.id LIMIT :batch + 0""",
    reason=_SWEEP_REASON, expect="SEARCH m USING INDEX sqlite_autoindex_messages_1 (session_id=?)",
)

_RESULTS_SINCE = sql_registry.declare(
    "messages.sweep.tool_results", "analytics",
    f"""WITH {_ACTIVE_SINCE}
SELECT m.id, m.session_id, p.call_id, p.tool_name,
       CASE WHEN p.blob_sha256 IS NOT NULL THEN CAST(pl.data AS TEXT) ELSE p.body END
FROM cand c CROSS JOIN messages m INDEXED BY sqlite_autoindex_messages_1 ON m.session_id = c.sid
CROSS JOIN parts p ON p.message_id = m.id AND p.ordinal = 4
LEFT JOIN pl.payloads pl ON pl.sha256 = p.blob_sha256
WHERE m.id > :after AND m.created_at >= :since AND m.role = 'tool' AND m.kind IN {_MSG}
  AND p.kind = 'tool_result' AND p.format = 'plain'
ORDER BY m.id LIMIT :batch + 0""",
    reason=_SWEEP_REASON, expect="SEARCH m USING INDEX sqlite_autoindex_messages_1 (session_id=?)",
)

_SPILL_REFS = sql_registry.declare(
    "messages.sweep.spillover", "maintenance",
    """SELECT m.id, p.ordinal, CASE WHEN p.blob_sha256 IS NOT NULL THEN CAST(pl.data AS TEXT) ELSE p.body END
FROM messages m CROSS JOIN parts p ON p.message_id = m.id AND p.ordinal IN (4, 5)
LEFT JOIN pl.payloads pl ON pl.sha256 = p.blob_sha256
WHERE m.id > :after AND m.id <= :upto AND m.kind != 'prefix'
ORDER BY m.id""",
    reason="maintenance sweep of every row in bounded rowid chunks (the whole log, as legacy's scan)",
    expect="SEARCH m USING INTEGER PRIMARY KEY (rowid>? AND rowid<?)",
)

_MAX_ID = sql_registry.declare("messages.max_id", "maintenance", "SELECT COALESCE(MAX(id), 0) FROM messages")


def _sweep(conn: Any, sql: str, since_ts: float) -> Iterator[tuple]:
    """The rows of a time-windowed sweep in id order, a batch at a time."""
    after = 0
    while True:
        rows = conn.execute(sql, {"after": after, "since": float(since_ts), "batch": _SWEEP_BATCH}).fetchall()
        yield from rows
        if len(rows) < _SWEEP_BATCH:
            return
        after = rows[-1][0]


def terminal_tool_calls(conn: Any, since_ts: float) -> Iterator[tuple[str, str]]:
    for _mid, sid, calls in _sweep(conn, _TOOL_CALLS_SINCE, since_ts):
        if calls and "terminal" in calls.lower():
            yield sid, calls


def blocked_tool_results(conn: Any, since_ts: float) -> Iterator[tuple[str, str, Optional[str], Optional[str]]]:
    for _mid, sid, call_id, tool_name, text in _sweep(conn, _RESULTS_SINCE, since_ts):
        lowered = (text or "").lower()
        if call_id and ("blocked" in lowered or "approval" in lowered):
            yield sid, call_id, tool_name, text


def spillover_rows(conn: Any, markers: Sequence[str]) -> Iterator[tuple[Optional[str], Optional[str]]]:
    top = int(conn.execute(_MAX_ID).fetchone()[0])
    after = 0
    while after < top:
        upto = after + 2000
        cells: dict[int, dict[int, Optional[str]]] = {}
        for mid, ordinal, text in conn.execute(_SPILL_REFS, {"after": after, "upto": upto}):
            cells.setdefault(mid, {})[ordinal] = text
        for mid in sorted(cells):
            content, api = cells[mid].get(4), cells[mid].get(5)
            if any(marker in (content or "") or marker in (api or "") for marker in markers):
                yield content, api
        after = upto


def json_list(text: Optional[str]) -> list:
    if not text:
        return []
    try:
        value = json.loads(text)
    except ValueError:
        return []
    return value if isinstance(value, list) else []
