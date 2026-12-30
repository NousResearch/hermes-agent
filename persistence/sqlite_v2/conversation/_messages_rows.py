"""Reading transcript rows off the log: one statement per read returns a page of entries with their parts, the edit
entries that rewrite them, the session's cover entries and the page's reactions, and :func:`assemble` turns that into
:class:`Row` records (cells, visibility, revision).

A row's visibility comes from the covers: a ``rewind`` entry or a ``deactivate`` edit over its seq
makes it REWOUND; otherwise a ``compaction`` or ``prune`` cover makes it COMPACTION_ARCHIVED; otherwise it is ACTIVE.
A view picks rows by visibility: ``active`` the ACTIVE ones, ``display`` everything not REWOUND, ``all`` every row.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from dataclasses import dataclass, field, fields, replace
from typing import Any, Callable, Iterable, Optional, Sequence

from persistence import RowVisibility
from persistence.conversation.messages import WHOLE_CARD_TOOL_NAMES
from session_rules.turns import STEER_DISPLAY_KIND

from .. import sql_registry
from ._parts import (
    CONTENT_SLOT, DISPLAY_KIND_SLOT, RAW_TOOL_CALLS_SLOT, SHOWN_ARCHIVED_SLOT, SHOWN_UID_SLOT, SUMMARY_SLOT, Part,
    cells_from_parts, overlay, part_of,
    row_snapshot, sqlite_length,
)

_new = object.__new__

__all__ = [
    "LIVE_CARRY_SLOT", "NO_LIMIT", "SEQ_MAX", "Row", "assemble", "carried_to", "carries", "load_ids", "load_page",
    "load_seqs", "on_display", "twin_positions", "visibility_index", "visibility_of",
]

_MSG = "('message', 'observation', 'compaction')"
_REWRITES = frozenset({"content", "api_content", "display", "prune_rewrite"})
_REVISES = frozenset({"content", "api_content", "prune_rewrite"})

# The session and its cover and edit entries (messages_edits_seq, small: prefix, compaction, prune, rewind and edit
# entries only). The ALL view hides nothing: its ``hid`` is empty by the view term alone, a constant SQLite tests once
# before the scan, so an ALL read never reads ``cov``.
_HEAD = """
r(v) AS MATERIALIZED (SELECT :sid),
cov AS MATERIALIZED (
    SELECT c.id, c.seq, c.kind, c.edit_op, c.from_seq, c.to_seq FROM messages c INDEXED BY messages_edits_seq
    WHERE c.session_id = (SELECT v FROM r) AND c.kind != 'message'
      AND c.kind IN ('compaction', 'prune', 'rewind', 'edit')),
hid AS MATERIALIZED (
    SELECT from_seq, to_seq FROM cov WHERE :view != 'all' AND from_seq IS NOT NULL AND (
        (:view = 'active' AND (kind IN ('compaction', 'prune', 'rewind') OR edit_op = 'deactivate'))
        OR (:view IN ('display', 'resume') AND (kind = 'rewind' OR edit_op = 'deactivate')))),
hid_s AS (
    SELECT from_seq, to_seq, MAX(to_seq) OVER (ORDER BY from_seq, to_seq) AS mx,
           LEAD(from_seq) OVER (ORDER BY from_seq, to_seq) AS nxt FROM hid),
vis(lo, hi) AS MATERIALIZED (
    SELECT 1, (SELECT MIN(from_seq) - 1 FROM hid)
    WHERE EXISTS (SELECT 1 FROM hid) AND (SELECT MIN(from_seq) FROM hid) > 1
    UNION ALL
    SELECT mx + 1, nxt - 1 FROM hid_s WHERE nxt IS NOT NULL AND nxt > mx + 1
    UNION ALL
    SELECT COALESCE((SELECT MAX(to_seq) + 1 FROM hid), 1), 4611686018427387904)"""

# A spilled part's body and size are read by its sha256 (a payloads.db primary-key seek) for that part only: a part
# with no spilled body (nearly all of them) does no payloads work at all.
_PL = "(SELECT {} FROM pl.payloads pl WHERE pl.sha256 = p.blob_sha256)"
_PART_COLS = f"""p.ordinal, p.kind, p.format, p.audience, p.call_id, p.tool_name, p.effect, p.body, p.blob_sha256,
       CASE WHEN p.blob_sha256 IS NOT NULL AND :full THEN {_PL.format("CAST(pl.data AS TEXT)")} END,
       CASE WHEN p.blob_sha256 IS NOT NULL THEN {_PL.format("pl.size")} END"""
# A whole-card tool's result is never cut, so it is never counted (a request's extra whole names still are).
_WHOLE = "(" + ", ".join("'" + name.replace("'", "''") + "'" for name in sorted(WHOLE_CARD_TOOL_NAMES)) + ")"
# A spilled body's character count is SQLite's ``length()`` of its text, which decodes the whole body (over 64 KiB):
# read in SQL only where nothing else yields it and a reader may use it, the own plain content part of a tool row on a
# preview read (``_paging._previewable`` cuts plain tool results only, and a truncated row reports ``content_chars``;
# the role is the entry's, or a ``system`` entry's role part naming ``tool``); a user or assistant body is never cut,
# so it is never counted. A whole-body read counts the text it fetched in Python (``_record``), and an edit's parts
# never carry one (``_record`` reads the entry's own lengths only).
_CHARS = f"""CASE WHEN p.blob_sha256 IS NOT NULL AND NOT :full AND p.ordinal = 4 AND p.format = 'plain'
                 AND (p.tool_name IS NULL OR p.tool_name NOT IN {_WHOLE})
                 AND (m.role = 'tool' OR (m.role = 'system' AND EXISTS (
                     SELECT 1 FROM parts rp WHERE rp.message_id = m.id AND rp.ordinal = 9 AND rp.body = 'tool')))
            THEN {_PL.format("length(CAST(pl.data AS TEXT))")} END"""
# A state.db writer connection has no payloads.db attached: its reads leave spilled bodies at their inline preview.
_PART_COLS_W = """p.ordinal, p.kind, p.format, p.audience, p.call_id, p.tool_name, p.effect, p.body, p.blob_sha256,
       NULL, NULL"""

# The covers a read returns (the ``'c'`` leg), read off the indexes, never off ``cov`` (whose whole list is the cost
# pp-k measured: up to 1,148 entries per read): those that can hide one of its rows, a deactivate edit over a picked
# seq (``messages_edit_target``; an edit covers its target only) or a rewind, compaction or prune cover reaching into
# the picked seq span (``messages_edits``), each past the span's first row (``visibility_index`` reads no other); and,
# when ``:twins`` is set, every prune rewrite of the session (``twin_positions``: an ALL page places twins outside the
# rows it picked). A cover outside the span, or with a seq at or below its first row, hides none of them.
_C_COLS = """'c', c.seq, c.id, c.kind, NULL, NULL, NULL, NULL, NULL, c.edit_op, c.from_seq, c.to_seq,
       NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL"""
_COVER_LEG = f"""SELECT {_C_COLS}
FROM messages c INDEXED BY messages_edit_target
WHERE c.session_id = (SELECT v FROM r) AND c.kind = 'edit'
  AND c.to_seq BETWEEN (SELECT MIN(seq) FROM pick) AND (SELECT MAX(seq) FROM pick)
  AND c.edit_op = 'deactivate' AND c.seq > (SELECT MIN(seq) FROM pick)
UNION ALL
SELECT {_C_COLS}
FROM messages c INDEXED BY messages_edits
WHERE c.session_id = (SELECT v FROM r) AND c.kind != 'message' AND c.kind IN ('compaction', 'prune', 'rewind')
  AND c.to_seq >= (SELECT MIN(seq) FROM pick) AND c.from_seq <= (SELECT MAX(seq) FROM pick)
  AND c.seq > (SELECT MIN(seq) FROM pick)
UNION ALL
SELECT {_C_COLS}
FROM messages c INDEXED BY messages_edits
WHERE :twins AND c.session_id = (SELECT v FROM r) AND c.kind != 'message' AND c.kind = 'edit'
  AND c.edit_op = 'prune_rewrite'"""
# The edit branch's gate: one probe of the session's edit entries (``messages_edits``), not ``cov``'s whole list.
_EDIT_GATE = """EXISTS (SELECT 1 FROM messages eg INDEXED BY messages_edits
                             WHERE eg.session_id = (SELECT v FROM r) AND eg.kind != 'message' AND eg.kind = 'edit')"""


# The rows of ``pick`` (one seq per row), their edits and reactions, and the covers (``_COVER_LEG``); unordered
# (sorted in Python). The edit branch runs only when the session holds an edit entry (``_EDIT_GATE``), the
# reaction branch only when it holds a reaction (one ``reactions_session`` probe): each gate is the branch's outermost
# loop (one row or none), so a session with none skips its branch's per-row probes (a WHERE term with a subquery is
# tested per row instead).
def _body(payloads: bool) -> str:
    cols, chars = (_PART_COLS, _CHARS) if payloads else (_PART_COLS_W, "NULL")
    return f"""
SELECT 'm', m.seq, m.id, m.kind, m.role, m.created_at, m.finish_reason, m.token_count, m.legacy_uid, NULL, NULL, NULL,
       {cols}, {chars}, NULL, NULL, NULL, NULL
FROM pick k CROSS JOIN messages m ON m.session_id = (SELECT v FROM r) AND m.seq = k.seq
LEFT JOIN parts p ON p.message_id = m.id
UNION ALL
SELECT 'e', e.to_seq, e.id, e.kind, NULL, e.created_at, NULL, NULL, NULL, e.edit_op, e.seq, NULL,
       {cols}, NULL, NULL, NULL, NULL, NULL
FROM (SELECT 1 WHERE {_EDIT_GATE}) eg1
CROSS JOIN pick k CROSS JOIN messages e INDEXED BY messages_edit_target ON e.session_id = (SELECT v FROM r)
     AND e.kind = 'edit' AND e.to_seq = k.seq
LEFT JOIN parts p ON p.message_id = e.id
UNION ALL
{_COVER_LEG}
UNION ALL
SELECT 'x', m.seq, m.id, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
       NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
       x.id, x.author, x.emoji, x.at
FROM (SELECT 1 WHERE EXISTS (SELECT 1 FROM reactions xs INDEXED BY reactions_session
                             WHERE xs.session_id = (SELECT v FROM r))) xg
CROSS JOIN pick k CROSS JOIN messages m ON m.session_id = (SELECT v FROM r) AND m.seq = k.seq
CROSS JOIN reactions x ON x.message_id = m.id"""

_PICK_REASON = ("one page of one session's log: the (session_id, seq) autoindex walks to the page's bounds (OFFSET and "
                "LIMIT) and reads the page as one range; the cover and hidden-range CTEs hold the session's cover "
                "entries only (a short list), so their scans and the union's materialization are bounded by the page "
                "and that list")


# The whitespace legacy's ``compaction_display._SPACE_SQL`` trims.
_SPACE = ("char(9,10,11,12,13,28,29,30,31,32,133,160,5760,8192,8193,8194,8195,8196,8197,8198,8199,8200,8201,8202,"
          "8232,8233,8239,8287,12288)")
_STEER = "'" + STEER_DISPLAY_KIND.replace("'", "''") + "'"


def _part_body(row: str, ordinal: int) -> str:
    return f"(SELECT b.body FROM parts b WHERE b.message_id = {row}.id AND b.ordinal = {ordinal})"


# A content part's text: its inline body, or, on a read connection (payloads.db attached), its spilled body whole.
def _text(part: str) -> str:
    return (f"CASE WHEN {part}.blob_sha256 IS NULL THEN {part}.body ELSE "
            f"(SELECT CAST(pl.data AS TEXT) FROM pl.payloads pl WHERE pl.sha256 = {part}.blob_sha256) END")


def _later_text_copy(payloads: bool) -> str:
    """A display read does not show row ``m`` when it is an earlier row's text stripped and written back under its
    uid, role, clock and display kind by a build before durable carries, that earlier row compaction-archived and shown
    (legacy ``compaction_display.not_a_later_copy_sql``, main c187e96d5ca, c7af1b21152; the lineage read's rule is
    ``_messages_display._text_copies``): it paints once, as its original. A read compares the two texts whole, a
    spilled body read from payloads.db (a prompt over the spill threshold); a writer connection has no payloads.db
    and compares inline bodies only. The first probe is a messages_legacy_uid seek for an earlier row of m's uid,
    which nearly every row lacks, so the rest runs only for a uid written twice."""
    if payloads:
        texts = (f"op.format = mp.format AND ({_text('op')}) != ({_text('mp')})\n"
                 f"            AND trim(({_text('op')}), {_SPACE}) = ({_text('mp')})")
    else:
        texts = (f"op.blob_sha256 IS NULL AND mp.blob_sha256 IS NULL\n"
                 f"            AND op.format = mp.format AND op.body != mp.body AND trim(op.body, {_SPACE}) = mp.body")
    return f"""m.legacy_uid IS NOT NULL AND m.role IN ('user', 'assistant') AND EXISTS (
          SELECT 1 FROM messages o INDEXED BY messages_legacy_uid
          CROSS JOIN parts op ON op.message_id = o.id AND op.ordinal = {CONTENT_SLOT}
          CROSS JOIN parts mp ON mp.message_id = m.id AND mp.ordinal = {CONTENT_SLOT}
          WHERE o.session_id = m.session_id AND o.legacy_uid = m.legacy_uid AND o.seq < m.seq
            AND o.kind IN ('message', 'observation') AND o.role = m.role AND o.created_at = m.created_at
            AND op.audience != 'model' AND {texts}
            AND {_part_body("o", DISPLAY_KIND_SLOT)} IS {_part_body("m", DISPLAY_KIND_SLOT)}
            AND {_part_body("o", DISPLAY_KIND_SLOT)} IS NOT {_STEER}
            AND NOT EXISTS (SELECT 1 FROM parts s WHERE s.message_id IN (o.id, m.id)
                            AND (s.ordinal = {SUMMARY_SLOT} OR s.ordinal >= {RAW_TOOL_CALLS_SLOT}))
            AND EXISTS (SELECT 1 FROM messages c INDEXED BY messages_edits_seq
                        WHERE c.session_id = o.session_id AND c.kind != 'message'
                          AND c.kind IN ('compaction', 'prune') AND c.seq > o.seq
                          AND o.seq BETWEEN c.from_seq AND c.to_seq)
            AND NOT EXISTS (SELECT 1 FROM hid h WHERE o.seq BETWEEN h.from_seq AND h.to_seq))"""


#: The read connection's rule (the display count's statement reads on one).
LATER_TEXT_COPY = _later_text_copy(True)


# Entry ``{0}`` is archived: a compaction or prune cover written after it spans its seq (a display row is never in
# ``hid``, so a covered display row is archived, not removed).
_ARCHIVED = """EXISTS (SELECT 1 FROM cov ac WHERE ac.kind IN ('compaction', 'prune') AND ac.seq > {0}.seq
                    AND {0}.seq BETWEEN ac.from_seq AND ac.to_seq)"""
# Entry ``{0}`` is removed: a rewind cover or a deactivate edit spans its seq (the display view's ``hid``).
_REMOVED = "EXISTS (SELECT 1 FROM hid hh WHERE {0}.seq BETWEEN hh.from_seq AND hh.to_seq)"
# The uids a part 14 (``absorbed_message_uids``) of entry ``{0}`` names: a damaged list names nothing.
_ABSORBED = ("parts ap ON ap.message_id = {0}.id AND ap.ordinal = 14 CROSS JOIN json_each(CASE WHEN "
             "json_valid(ap.body) AND json_type(ap.body) = 'array' THEN ap.body END) au")

# The messages a display read no longer shows because the user took them back (main 8128cc95203, af666e3dc2e): a uid
# whose newest naming entry (its own uid, or an entry that absorbed it) is removed, and that has an archived copy.
# One set per statement, read off the session's removed rows only, and only when it holds a removed row and an archived
# one (``cov``). A name with a later visible row of its own uid (a compaction's deactivated original, carried live) is
# dropped by one messages_legacy_uid seek before anything else is read for it; the visible rows that may still name a
# remaining uid by absorbing it are read only past the first such removal. A session with no compaction, prune or
# removal reads no row here.
_TAKEN_BACK = f"""tg(v) AS MATERIALIZED (SELECT 1 WHERE :view = 'display' AND EXISTS (SELECT 1 FROM hid)
    AND EXISTS (SELECT 1 FROM cov WHERE kind IN ('compaction', 'prune'))),
named(uid, last) AS MATERIALIZED (
    SELECT n.uid, MAX(n.seq) FROM (
        SELECT d.legacy_uid AS uid, d.seq AS seq FROM tg CROSS JOIN hid h CROSS JOIN messages d
            ON d.session_id = (SELECT v FROM r) AND d.seq BETWEEN h.from_seq AND h.to_seq
        WHERE d.kind IN {_MSG} AND d.legacy_uid IS NOT NULL
        UNION ALL
        SELECT au.value, d.seq FROM tg CROSS JOIN hid h CROSS JOIN messages d
            ON d.session_id = (SELECT v FROM r) AND d.seq BETWEEN h.from_seq AND h.to_seq
        CROSS JOIN {_ABSORBED.format("d")}
        WHERE d.kind IN {_MSG} AND au.type = 'text' AND au.value != '') n
    GROUP BY n.uid),
cand(uid, last) AS MATERIALIZED (
    SELECT n.uid, n.last FROM named n
    WHERE NOT EXISTS (SELECT 1 FROM messages s INDEXED BY messages_legacy_uid
                      WHERE s.session_id = (SELECT v FROM r) AND s.legacy_uid = n.uid AND s.seq > n.last
                        AND s.kind IN {_MSG} AND NOT {_REMOVED.format("s")})
      AND EXISTS (SELECT 1 FROM messages a INDEXED BY messages_legacy_uid
                  WHERE a.session_id = (SELECT v FROM r) AND a.legacy_uid = n.uid AND a.kind IN {_MSG}
                    AND {_ARCHIVED.format("a")} AND NOT {_REMOVED.format("a")})),
held(uid, last) AS MATERIALIZED (
    SELECT au.value, MAX(v.seq) FROM messages v CROSS JOIN {_ABSORBED.format("v")}
    WHERE v.session_id = (SELECT v FROM r) AND v.seq > (SELECT MIN(last) FROM cand) AND v.kind IN {_MSG}
      AND au.type = 'text' AND NOT {_REMOVED.format("v")}
    GROUP BY au.value),
gone(uid) AS MATERIALIZED (
    SELECT c.uid FROM cand c WHERE NOT EXISTS (SELECT 1 FROM held WHERE held.uid = c.uid AND held.last > c.last))"""


#: The display view's filter for a row ``m`` of a taken-back message (``_TAKEN_BACK``): every statement that pages or
#: counts what a display shows applies it.
NOT_TAKEN_BACK = f"""
      AND (:view != 'display' OR (SELECT COUNT(*) FROM tg) = 0 OR (SELECT COUNT(*) FROM gone) = 0
           OR m.legacy_uid IS NULL OR m.legacy_uid NOT IN (SELECT uid FROM gone) OR NOT {_ARCHIVED.format("m")})"""


def _visible_row(payloads: bool) -> str:
    return f"""m.kind IN {_MSG} AND m.id < (SELECT i FROM b)
      AND (:role IS NULL OR m.role = :role)
      AND (:view != 'display' OR NOT EXISTS (
          SELECT 1 FROM parts p WHERE p.message_id = m.id AND p.ordinal = 4 AND p.audience = 'model'))
      AND (:view != 'display' OR NOT ({_later_text_copy(payloads)})){NOT_TAKEN_BACK}"""


_VISIBLE_ROW = _visible_row(False)

_VISIBLE = f"""m.session_id = (SELECT v FROM r) AND {_VISIBLE_ROW}
      AND NOT EXISTS (SELECT 1 FROM hid h WHERE m.seq BETWEEN h.from_seq AND h.to_seq)"""

# The page's upper bound. A cursor names a durable row (:cursor_id): the page ends before it, or, when the view hides
# that row (a carried original a compaction rewound), before the newest copy of its message the view shows; a cursor
# row that is gone bounds the page by id (:cursor_pos). Without a cursor the bound is :before.
_BOUND = """b(s, i) AS MATERIALIZED (SELECT
    COALESCE((SELECT MAX(c.seq) FROM messages o CROSS JOIN messages c INDEXED BY messages_legacy_uid
                  ON c.session_id = o.session_id AND c.legacy_uid = o.legacy_uid
              WHERE o.id = :cursor_id AND o.session_id = (SELECT v FROM r)
                AND EXISTS (SELECT 1 FROM hid h WHERE o.seq BETWEEN h.from_seq AND h.to_seq)
                AND NOT EXISTS (SELECT 1 FROM hid h WHERE c.seq BETWEEN h.from_seq AND h.to_seq)
                AND (:view != 'display' OR NOT EXISTS (
                    SELECT 1 FROM parts p WHERE p.message_id = c.id AND p.ordinal = 4 AND p.audience = 'model'))),
             (SELECT o.seq FROM messages o WHERE o.id = :cursor_id AND o.session_id = (SELECT v FROM r)), :before),
    CASE WHEN :cursor_id > 0 AND NOT EXISTS (SELECT 1 FROM messages o WHERE o.id = :cursor_id
                                             AND o.session_id = (SELECT v FROM r))
         THEN :cursor_pos ELSE :id_max END)"""


# A bare bound LIMIT or OFFSET (``LIMIT :limit``) makes SQLite recompile the statement on every execution (the
# planner reads the bound value, so each bind expires the prepared statement); ``:limit + 0`` is an expression the
# planner leaves alone, so the cached statement is reused. Every bound LIMIT and OFFSET in these modules takes it.
def _page_sql(latest: bool, payloads: bool) -> str:
    """A page of visible rows (of ``:role`` when set) between ``:after`` and the bound (exclusive). Oldest first: the
    ``:offset``-th to the ``:limit``-th. Latest: the upper bound skips the newest ``:offset`` rows, the lower bound is
    the seq of the ``:limit``-th row below it, and the page is read as one ascending range between them
    (``p3.page``)."""
    visible = _visible_row(payloads)
    if not latest:
        pick = f"""pick AS MATERIALIZED (
    SELECT m.seq FROM vis CROSS JOIN messages m
    ON m.session_id = (SELECT v FROM r)
       AND m.seq >= MAX(vis.lo, :after + 1) AND m.seq <= MIN(vis.hi, (SELECT s FROM b) - 1)
    WHERE vis.hi > :after AND vis.lo < (SELECT s FROM b) AND {visible}
    ORDER BY m.seq LIMIT :limit + 0 OFFSET :offset + 0)"""
    else:
        pick = f"""hi(v) AS MATERIALIZED (SELECT CASE WHEN :offset <= 0 THEN (SELECT s FROM b) ELSE COALESCE((
    SELECT m.seq FROM (SELECT lo, hi FROM vis WHERE hi > :after AND lo < (SELECT s FROM b) ORDER BY lo DESC) g
    CROSS JOIN messages m ON m.session_id = (SELECT v FROM r)
       AND m.seq >= MAX(g.lo, :after + 1) AND m.seq <= MIN(g.hi, (SELECT s FROM b) - 1)
    WHERE {visible}
    ORDER BY m.seq DESC LIMIT 1 OFFSET :offset - 1), 0) END),
lo(v) AS MATERIALIZED (SELECT CASE WHEN :limit < 0 THEN :after ELSE COALESCE((
    SELECT m.seq - 1 FROM (SELECT lo, hi FROM vis WHERE hi > :after AND lo < (SELECT v FROM hi) ORDER BY lo DESC) g
    CROSS JOIN messages m ON m.session_id = (SELECT v FROM r)
       AND m.seq >= MAX(g.lo, :after + 1) AND m.seq <= MIN(g.hi, (SELECT v FROM hi) - 1)
    WHERE {visible}
    ORDER BY m.seq DESC LIMIT 1 OFFSET :limit - 1), :after) END),
pick AS MATERIALIZED (
    SELECT m.seq FROM vis CROSS JOIN messages m
    ON m.session_id = (SELECT v FROM r)
       AND m.seq >= MAX(vis.lo, (SELECT v FROM lo) + 1) AND m.seq <= MIN(vis.hi, (SELECT v FROM hi) - 1)
    WHERE vis.hi > (SELECT v FROM lo) AND vis.lo < (SELECT v FROM hi) AND {visible}
    ORDER BY m.seq)"""
    return f"WITH {_HEAD},\n{_BOUND},\n{_TAKEN_BACK},\n{pick}{_body(payloads)}"


def _ids_sql(payloads: bool) -> str:
    return f"""WITH {_HEAD},
pick AS MATERIALIZED (
    SELECT m.seq FROM json_each(:ids) j CROSS JOIN messages m ON m.id = j.value
    WHERE m.session_id = (SELECT v FROM r) AND m.kind IN {_MSG}){_body(payloads)}"""


def _seqs_sql(payloads: bool) -> str:
    return f"""WITH {_HEAD},
pick AS MATERIALIZED (
    SELECT m.seq FROM json_each(:seqs) j CROSS JOIN messages m ON m.session_id = (SELECT v FROM r) AND m.seq = j.value
    WHERE m.kind IN {_MSG}){_body(payloads)}"""


_PAGE_EXPECT = "SEARCH m USING INDEX sqlite_autoindex_messages_1 (session_id=? AND seq"
_IDS_REASON = ("the named ids only (a JSON array the caller bounds), each a rowid seek; the cover CTEs hold one "
               "session's cover entries")
_IDS_EXPECT = "SEARCH m USING INTEGER PRIMARY KEY (rowid=?)"

# (latest, payloads) -> statement: the reads join payloads.db; a write transaction's reads cannot.
_PAGE = {
    (True, True): sql_registry.declare("messages.page.latest", "user read", _page_sql(True, True),
                                       reason=_PICK_REASON, expect=_PAGE_EXPECT),
    (False, True): sql_registry.declare("messages.page.oldest", "user read", _page_sql(False, True),
                                        reason=_PICK_REASON, expect=_PAGE_EXPECT),
    (True, False): sql_registry.declare("messages.page.latest.in_write", "hot write", _page_sql(True, False),
                                        reason=_PICK_REASON, expect=_PAGE_EXPECT),
    (False, False): sql_registry.declare("messages.page.oldest.in_write", "hot write", _page_sql(False, False),
                                         reason=_PICK_REASON, expect=_PAGE_EXPECT),
}
_BY_IDS = {
    True: sql_registry.declare("messages.rows.by_ids", "user read", _ids_sql(True), reason=_IDS_REASON,
                               expect=_IDS_EXPECT),
    False: sql_registry.declare("messages.rows.by_ids.in_write", "hot write", _ids_sql(False), reason=_IDS_REASON,
                                expect=_IDS_EXPECT),
}

_BY_SEQS = sql_registry.declare(
    "messages.rows.by_seqs", "user read", _seqs_sql(True),
    reason="the named seqs of one session only (a JSON array the caller bounds: the owners of the prune twins one ALL "
           "page places), each a (session_id, seq) seek; the cover CTEs hold one session's cover entries",
    expect=_PAGE_EXPECT)

NO_LIMIT = -1
SEQ_MAX = 2 ** 62


def visibility_of(seq: int, covers: Sequence[tuple[int, str, Optional[str], int, int]]) -> RowVisibility:
    """The visibility the covers give the entry at ``seq`` (covers: ``(seq, kind, edit_op, from_seq, to_seq)``)."""
    archived = False
    for cseq, kind, edit_op, lo, hi in covers:
        if lo is None or not (lo <= seq <= hi) or cseq <= seq:
            continue
        if kind == "rewind" or edit_op == "deactivate":
            return RowVisibility.REWOUND
        if kind in ("compaction", "prune"):
            archived = True
    return RowVisibility.COMPACTION_ARCHIVED if archived else RowVisibility.ACTIVE


def _merged(spans: Iterable[tuple[int, int]]) -> tuple[list[int], list[int]]:
    """The union of the inclusive ``spans`` as sorted disjoint ``(starts, ends)``."""
    starts: list[int] = []
    ends: list[int] = []
    for lo, hi in sorted(spans):
        if starts and lo <= ends[-1] + 1:
            ends[-1] = max(ends[-1], hi)
        else:
            starts.append(lo)
            ends.append(hi)
    return starts, ends


def _within(spans: tuple[list[int], list[int]], seq: int) -> bool:
    i = bisect_right(spans[0], seq) - 1
    return i >= 0 and seq <= spans[1][i]


def visibility_index(covers: Sequence[tuple[int, str, Optional[str], int, int]]) -> Callable[[int], RowVisibility]:
    """:func:`visibility_of` over ``covers`` as a lookup built once: each cover that can hide a row is clipped to the
    seqs before its own (``cseq <= seq`` never hides) and merged by kind, so a row costs two bisects, not a pass over
    every cover."""
    rewound = _merged((lo, min(hi, cseq - 1)) for cseq, kind, op, lo, hi in covers
                      if lo is not None and (kind == "rewind" or op == "deactivate") and lo <= min(hi, cseq - 1))
    archived = _merged((lo, min(hi, cseq - 1)) for cseq, kind, op, lo, hi in covers
                       if lo is not None and kind in ("compaction", "prune") and lo <= min(hi, cseq - 1))

    def at(seq: int) -> RowVisibility:
        if _within(rewound, seq):
            return RowVisibility.REWOUND
        return RowVisibility.COMPACTION_ARCHIVED if _within(archived, seq) else RowVisibility.ACTIVE
    return at


@dataclass
class Row:
    """One transcript row read off the log: its entry columns, its overlaid parts as legacy-shaped cells, its
    visibility, the seq of the newest edit that rewrote it (its own seq when none did), its reactions (newest per
    author, cleared ones dropped) and, per spilled part, the body's byte and character length."""

    id: int
    session_id: str
    seq: int
    kind: str
    cells: dict[str, Any]
    visibility: RowVisibility
    revision: int
    parts: list[Part] = field(default_factory=list)
    entry: dict[str, Any] = field(default_factory=dict)
    reactions: list[dict[str, Any]] = field(default_factory=list)
    reactions_stored: bool = False
    mirrored: dict[str, int] = field(default_factory=dict)
    content_bytes: Optional[int] = None
    content_chars: Optional[int] = None
    content_spilled: bool = False
    twins: list[Row] = field(default_factory=list)
    durable: Optional[int] = None                      # a display-index read's first durable row id of the message
    named_snapshot: Optional[str] = None      # a repair redirected here: the version of the archived row it named
    calls: Optional[list[Any]] = None         # the tool calls decoded, once per row (``tool_call_list``)
    shown: Optional[Row] = None               # a carried original read off a non-display view: as displays show it
    #                                           (``on_display``; a reader that wants it maps the row before filling)

    def refill(self, bodies: dict[str, str]) -> None:
        """Give spilled parts their whole text from ``bodies`` (sha256 to text) and rebuild the cells."""
        self.parts = [replace(p, full=bodies[p.blob_sha256]) if p.blob_sha256 in bodies and p.full is None else p
                      for p in self.parts]
        self.cells = cells_from_parts(self.entry, self.parts)
        self.calls = None

    def tool_call_list(self) -> Optional[list[Any]]:
        """The row's tool calls decoded from their stored text, decoded once however many readers ask: None without
        tool calls, ``[]`` for text that is no JSON array."""
        if self.calls is None:
            text = self.cells.get("tool_calls")
            if not text:
                return None
            try:
                value = json.loads(text)
            except ValueError:
                value = []
            self.calls = value if isinstance(value, list) else []
        return self.calls

    def take_tool_calls(self) -> Optional[list[Any]]:
        """:meth:`tool_call_list` handed over to a caller that keeps it (a replay dict, a record): the decoded list
        leaves the row, so a later reader of the same row decodes its own copy and no two outputs share one list."""
        calls = self.tool_call_list()
        self.calls = None
        return calls

    def missing_bodies(self, *, skip_content: bool = False) -> set[str]:
        """The spilled bodies of this row not read whole (the content's skipped with ``skip_content``)."""
        return {p.blob_sha256 for p in self.parts if p.blob_sha256 and p.full is None
                and not (skip_content and p.ordinal == CONTENT_SLOT)}

    @property
    def snapshot(self) -> str:
        return row_snapshot(self.id, self.revision)

    @property
    def role(self) -> str:
        return self.cells["role"]

    def stored_metadata(self) -> Optional[dict[str, Any]]:
        """The decoded display metadata as the row's parts hold it (reactions table not folded in)."""
        raw = self.cells.get("display_metadata")
        if raw is None:
            return None
        try:
            decoded = json.loads(raw)
        except ValueError:
            return None
        return decoded if isinstance(decoded, dict) else None

    def display_metadata(self) -> Optional[dict[str, Any]]:
        """The decoded display metadata with the row's reactions folded in (as the legacy column kept them)."""
        meta = self.stored_metadata()
        if self.reactions:
            meta = dict(meta or {})
            meta["reactions"] = [dict(r) if isinstance(r, dict) else r for r in self.reactions]
        elif self.reactions_stored and meta and "reactions" in meta:
            meta = {k: v for k, v in meta.items() if k != "reactions"} or None
        return meta


_ROW_FIELDS = tuple(f.name for f in fields(Row))
if _ROW_FIELDS[:9] != ("id", "session_id", "seq", "kind", "cells", "visibility", "revision", "parts", "entry"):
    raise RuntimeError("_new_row assigns Row's leading fields by position: keep it in step with the dataclass")


def _new_row(row_id: int, session_id: str, seq: int, kind: str, cells: dict[str, Any], visibility: RowVisibility,
             revision: int, parts: list[Part], entry: dict[str, Any]) -> Row:
    """A :class:`Row` equal to ``Row(row_id, session_id, seq, kind, cells, visibility, revision, parts, entry)``,
    built without the dataclass ``__init__`` and its five default factories, which a page read pays once per row."""
    row = _new(Row)
    row.__dict__.update(id=row_id, session_id=session_id, seq=seq, kind=kind, cells=cells, visibility=visibility,
                        revision=revision, parts=parts, entry=entry, reactions=[], reactions_stored=False, mirrored={},
                        content_bytes=None, content_chars=None, content_spilled=False, twins=[], durable=None,
                        named_snapshot=None, calls=None, shown=None)
    return row


#: The slot of the live-carry marker a compaction writes on a carried original: a ``display`` edit's part at
#: ordinal 14 (the slot ``absorbed_message_uids`` is stored in) with audience ``display``, naming the live copy.
LIVE_CARRY_SLOT = 14


def carries(parts: Iterable[Part]) -> bool:
    """Whether ``parts`` hold the live-carry marker (``_messages_compact``; the migration's carried pairs)."""
    return any(p.ordinal == LIVE_CARRY_SLOT and p.audience == "display" and p.body for p in parts)


def carried_to(parts: Iterable[Part]) -> Optional[int]:
    """The id of the live copy the live-carry marker in ``parts`` names, else None."""
    return next((int(p.body) for p in parts if p.ordinal == LIVE_CARRY_SLOT and p.audience == "display"
                 and p.body and p.body.isdigit()), None)


def on_display(row: Row) -> Row:
    """``row`` as a display read shows it: a carried original read off a non-display view (its own cells) with its
    live-carry edit applied, any other row itself."""
    return row if row.shown is None else row.shown


def _by_ordinal(part: Part) -> int:
    return part.ordinal


def _by_leg(rows: Iterable[tuple]) -> tuple[
        dict[int, dict[str, Any]], dict[int, dict[int, tuple[str, list[Part], int]]], list[tuple],
        dict[int, dict[str, tuple[int, Optional[str], float, bool]]], dict[int, dict[str, tuple[int, int]]],
        dict[int, Any]]:
    """The statement's rows by the leg that sent them (their first column): the entries by seq, the edits by target seq
    and their own, the covers, the newest reaction per row id and author with its first id and count, and each edit's
    time by its id."""
    base: dict[int, dict[str, Any]] = {}
    edits: dict[int, dict[int, tuple[str, list[Part], int]]] = {}
    covers: list[tuple] = []
    reactions: dict[int, dict[str, tuple[int, Optional[str], float, bool]]] = {}
    firsts: dict[int, dict[str, tuple[int, int]]] = {}
    edit_at: dict[int, Any] = {}
    for row in rows:
        src = row[0]
        if src == "m":
            entry: Optional[dict[str, Any]] = base.get(row[1])
            if entry is None:
                entry = base[row[1]] = {"id": row[2], "seq": row[1], "kind": row[3], "role": row[4],
                                        "created_at": row[5], "finish_reason": row[6], "token_count": row[7],
                                        "legacy_uid": row[8], "parts": [], "sizes": {}}
            if row[12] is not None:
                entry["parts"].append(part_of(row[12:22]))
                if row[20] is not None and row[12] == CONTENT_SLOT:
                    entry["sizes"][CONTENT_SLOT] = (row[22], row[23])
            continue
        if src == "e":
            slot = edits.setdefault(row[1], {}).setdefault(row[10], (row[9], [], row[2]))
            edit_at[row[2]] = row[5]
            if row[12] is not None:
                slot[1].append(part_of(row[12:22]))
        elif src == "c":
            covers.append((row[1], row[3], row[9], row[10], row[11]))
        elif src == "x":
            per_author = reactions.setdefault(row[2], {})
            known = per_author.get(row[25])
            if known is None or known[0] < row[24]:
                per_author[row[25]] = (row[24], row[26], row[27], False)
            first, count = firsts.setdefault(row[2], {}).get(row[25], (row[24], 0))
            firsts[row[2]][row[25]] = (min(first, row[24]), count + 1)
    return base, edits, covers, reactions, firsts, edit_at


def assemble(session_id: str, rows: Iterable[tuple], *, view: str = "all") -> tuple[list[Row], list]:
    """The statement's output as rows in seq order, and the covers it sent ``(seq, kind, edit_op, from, to)``: those
    that can hide one of the rows, and the session's prune rewrites when the read asked for them (``_COVER_LEG``)."""
    base, edits, covers, reactions, firsts, edit_at = _by_leg(rows)
    out = []
    visibility = visibility_index(covers)
    display = view == "display"
    for seq in sorted(base):
        entry = base[seq]
        twins: list[Row] = []
        own = edits.get(seq)
        shown_parts = None
        shown_at = None
        if own is None:                                  # no edit entry: the row's own parts, in slot order
            revision = seq
            final_parts = sorted(entry["parts"], key=_by_ordinal)
        else:
            ordered = sorted(own.items())
            rewrites: list[list[Part]] = []
            carried: list[list[Part]] = []               # with the live-carry edits, as a display shows the row
            for eseq, (op, eparts, eid) in ordered:
                if display and op == "display" and any(p.ordinal == SHOWN_UID_SLOT for p in eparts):
                    # a row of another uid shown in this slot shows its own time, the edit's (036 port-n3)
                    shown_at = edit_at.get(eid)
                if op == "prune_rewrite":                # the body it replaced stays readable as an archived twin
                    before = overlay(entry["parts"], rewrites)
                    twins.append(_record(eid, session_id, eseq, entry, before, RowVisibility.COMPACTION_ARCHIVED,
                                         max([s for s, (o, _p, _i) in ordered if s < eseq and o in _REVISES],
                                             default=seq)))
                if op in _REWRITES:
                    carried.append(eparts)
                    # A live-carry edit (a carried original's display slot) applies on display reads only: the
                    # other views keep the row's own cells, as legacy stores the original.
                    if display or op != "display" or not carries(eparts):
                        rewrites.append(eparts)
            revision = max([eseq for eseq, (op, _p, _i) in ordered if op in _REVISES], default=seq)
            final_parts = overlay(entry["parts"], rewrites)
            if len(carried) != len(rewrites):
                shown_parts = overlay(entry["parts"], carried)
        vis = visibility(seq)
        if (display and vis is RowVisibility.COMPACTION_ARCHIVED and carries(final_parts)
                and not any(p.ordinal == SHOWN_ARCHIVED_SLOT for p in final_parts)):
            vis = RowVisibility.ACTIVE  # a carried copy is live; a shown archived row keeps its flags (036 port-n4)
        record = _record(entry["id"], session_id, seq, entry, final_parts, vis, revision)
        if shown_at is not None:
            record.cells["timestamp"] = shown_at
        record.twins = twins
        if shown_parts is not None:
            record.shown = _record(entry["id"], session_id, seq, entry, shown_parts, vis, revision)
            record.shown.twins = twins
        latest = reactions.get(entry["id"])
        if latest:
            _fold_reactions(record, latest, firsts[entry["id"]])
            if record.shown is not None:
                _fold_reactions(record.shown, latest, firsts[entry["id"]])
        out.append(record)
    return out, covers


def reaction_epoch(value: Any) -> float:
    """A metadata reaction's ``at`` as the reactions table keeps it (an unreadable one as 0)."""
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _mirrors(meta: Optional[dict[str, Any]], latest: dict[str, tuple], firsts: dict[str, tuple[int, int]]) -> dict:
    """The authors whose only reactions-table row mirrors their reaction in the stored metadata (the append wrote it
    alongside), each to that row's id."""
    out: dict[str, int] = {}
    listed = (meta or {}).get("reactions")
    if not isinstance(listed, list):
        return out
    for item in listed:
        if not isinstance(item, dict) or not isinstance(item.get("author"), str):
            continue
        author = item["author"]
        first, count = firsts.get(author, (0, 0))
        rid, emoji, at, _seen = latest.get(author, (None, None, None, None))
        emoji_in = item.get("emoji")
        if (count == 1 and rid == first and emoji == (str(emoji_in) if emoji_in else None)
                and at == reaction_epoch(item.get("at"))):
            out.setdefault(author, rid)
    return out


def _fold_reactions(record: Row, latest: dict[str, tuple], firsts: dict[str, tuple[int, int]]) -> None:
    """The row's reactions as the legacy metadata list kept them: the stored metadata's own (an author's mirrored row
    keeps its dict whole), then the newest table reaction of every other author, oldest first; cleared ones dropped."""
    if not latest:
        return
    record.reactions_stored = True
    meta = record.stored_metadata()
    record.mirrored = _mirrors(meta, latest, firsts)
    listed = (meta or {}).get("reactions")
    kept = [item for item in listed if not isinstance(item, dict) or item.get("author") in record.mirrored
            or item.get("author") not in latest] if isinstance(listed, list) else []
    record.reactions = kept + [{"emoji": emoji, "author": author, "at": at}
                               for author, (_rid, emoji, at, _seen) in sorted(latest.items(), key=lambda kv: kv[1][0])
                               if emoji and author not in record.mirrored]


def _record(row_id: int, session_id: str, seq: int, entry: dict[str, Any], parts: list[Part],
            visibility: RowVisibility, revision: int) -> Row:
    """One row from its entry and its overlaid parts; a spilled content part's lengths come with it when the part is
    the entry's own."""
    record = _new_row(row_id, session_id, seq, entry["kind"], cells_from_parts(entry, parts), visibility, revision,
                      parts, entry)
    content = next((p for p in parts if p.ordinal == CONTENT_SLOT), None)
    if content is not None and content.blob_sha256 is not None:
        record.content_spilled = True
        sizes = entry["sizes"].get(CONTENT_SLOT)
        if sizes is not None and content is next((p for p in entry["parts"] if p.ordinal == CONTENT_SLOT), None):
            record.content_bytes, record.content_chars = sizes
            if record.content_chars is None and content.full is not None:
                record.content_chars = sqlite_length(content.full)       # what the statement's length() returned
    return record


def load_page(conn: Any, session_id: str, *, view: str = "all", latest: bool = False, after: int = 0,
              before: int = SEQ_MAX, limit: int = NO_LIMIT, offset: int = 0, full: bool = True,
              in_write: bool = False, cursor_id: int = 0, cursor_pos: int = SEQ_MAX,
              role: Optional[str] = None, twins: bool = False) -> tuple[list[Row], list]:
    """One page of ``session_id``'s rows in ``view`` (``active``, ``display`` or ``all``; of ``role`` when given)
    with seq strictly between ``after`` and ``before``: the newest ``limit`` past ``offset`` when ``latest``, else the
    oldest; in seq order. ``cursor_id`` (a durable row id) replaces ``before`` as the bound (``_BOUND``), with
    ``cursor_pos`` the id bound when that row is gone. ``full`` reads spilled bodies whole (else their inline preview
    and lengths); ``in_write`` reads on a state.db writer connection (spilled bodies stay at their preview). The covers
    returned are those that can hide a row of the page, and with ``twins`` every prune rewrite of the session too."""
    sql = _PAGE[(bool(latest), not in_write)]
    params = {"sid": session_id, "view": view, "after": int(after), "before": int(before), "limit": int(limit),
              "offset": int(offset), "full": 1 if full else 0, "cursor_id": int(cursor_id),
              "cursor_pos": int(cursor_pos), "id_max": SEQ_MAX, "role": role, "twins": 1 if twins else 0}
    rows, covers = assemble(session_id, conn.execute(sql, params).fetchall(), view=view)
    return rows, covers


def display_index(conn: Any, session_id: str, *, full: bool = True, in_write: bool = False) -> Any:
    """The session's display index (``_messages_display.DisplayIndex``) over every row it holds."""
    from ._messages_display import DisplayIndex
    return DisplayIndex(load_page(conn, session_id, view="all", full=full, in_write=in_write)[0])


def load_ids(conn: Any, session_id: str, ids: Sequence[int], *, full: bool = True,
             in_write: bool = False) -> tuple[list[Row], list]:
    """The rows of ``session_id`` among ``ids`` (any visibility), in seq order. A repeated id is read once (the
    statement joins one row per JSON element, and ``assemble`` takes each row's part tuples as its parts)."""
    params = {"sid": session_id, "view": "all", "ids": json.dumps(sorted({int(i) for i in ids})),
              "full": 1 if full else 0, "twins": 0}
    return assemble(session_id, conn.execute(_BY_IDS[not in_write], params).fetchall())


def load_seqs(conn: Any, session_id: str, seqs: Sequence[int], *, full: bool = True) -> list[Row]:
    """The message rows of ``session_id`` at ``seqs`` (any visibility), in seq order, on a read connection."""
    params = {"sid": session_id, "view": "all", "seqs": json.dumps(sorted({int(s) for s in seqs})),
              "full": 1 if full else 0, "twins": 0}
    return assemble(session_id, conn.execute(_BY_SEQS, params).fetchall())[0]


def twin_positions(covers: Sequence[tuple]) -> list[tuple[int, int]]:
    """Every prune rewrite of the session as ``(its seq, its target row's seq)``, in seq order: where an ALL read
    places the archived twin it leaves (``Row.twins``). ``covers`` comes from a ``load_page(..., twins=True)``."""
    return sorted((cseq, hi) for cseq, kind, op, _lo, hi in covers if kind == "edit" and op == "prune_rewrite")
