"""Message search on the sqlite-v2 provider: query preparation, routing and the reads of one search.

Query preparation and routing are legacy's, copied, not imported (the provider never imports the legacy package): the
sanitizer, the any-term relaxation, the CJK classifier and the
route order (words; a Latin miss retried on the trigram index, then with its units ORed; CJK on the trigram index when
every CJK word has three or more characters, else any word by substring; a ``tool`` role filter by substring).

The reads: the word and trigram routes match ``pj.search_msg`` / ``pj.search_trigram`` (contentless, full
BM25 over the full match set), filter on ``pj.search_doc`` (hidden rows, session) and on indexed probes of
``state.db`` (rewind and deactivate covers on ``messages_edits_seq``, the entry by its id for the role, the session by
its key for source and start), and page with LIMIT/OFFSET after the filters. A word-index relevance page without a
narrowing filter first filters only the best-ranked candidates (a bounded sort in the matched order, rank then
docid): exact when the page fills, since every match outside them ranks after all of them, or when they were the whole
match set; otherwise the full ranked walk answers. Only the page's hits read their text back
(``search_docs.read_docs``) to render real ``snippet()`` output through the per-connection scratch tables
``temp.snip`` / ``temp.snip_tri`` (created once per reader, the page's rows rolled back once read). Search never feeds and never reads the feeder's backlog: it answers from what is
indexed. The substring routes read the stored rows (an O(entries) scan, as legacy's LIKE routes).
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from typing import Any, Collection, Optional, Sequence

from persistence.conversation.search import MAX_SEARCH_QUERY_CHARS, SEARCH_RESULT_FIELDS, SenderScope

from .. import sql_registry
from .._ddl import guard_fts_ddl
from .search_docs import F_MODEL_ONLY, F_UNGROUPED, MSG_KINDS, REWRITE_OPS, TRIGRAM_EXCLUDED_SOURCES, Doc, read_docs

__all__ = [
    "Filters", "Hit", "contains_cjk", "or_relaxed_query", "result_fields", "sanitize", "search",
]

# ------------------------------------------------------------------ query preparation (legacy, copied)

_FTS5_SPECIAL_CHARS = '+{}():"^@/#&|~[]<>,;!?$=\\\''
_FTS5_SPECIAL_RE = re.compile(f"[{re.escape(_FTS5_SPECIAL_CHARS)}]")
_FTS_OPERATORS = frozenset({"AND", "OR", "NOT"})
_LIKE_TOKEN_RE = re.compile(r'"[^"]+"|\S+')
_QUOTED_PHRASE_RE = re.compile(r'"[^"]*"')
_CJK_RANGES = ((0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0x20000, 0x2A6DF), (0x3000, 0x303F), (0x3040, 0x309F),
               (0x30A0, 0x30FF), (0xAC00, 0xD7AF))


def _is_cjk(cp: int) -> bool:
    return any(lo <= cp <= hi for lo, hi in _CJK_RANGES)


def contains_cjk(text: str) -> bool:
    return any(_is_cjk(ord(ch)) for ch in text)


def _count_cjk(text: str) -> int:
    return sum(1 for ch in text if _is_cjk(ord(ch)))


def _non_operator_tokens(query: str) -> list[str]:
    return [t for t in query.split() if t.upper() not in _FTS_OPERATORS]


def _quote_fts_tokens(query: str) -> str:
    """Each non-operator token quoted (FTS5 special characters neutralised); AND/OR/NOT kept."""
    return " ".join(tok if tok.upper() in _FTS_OPERATORS else '"' + tok.replace('"', '""') + '"'
                    for tok in query.split())


def _strip_cjk_wildcards(query: str) -> str:
    """Trailing prefix stars dropped from each token (no CJK route honours them); an all-star token kept."""
    if "*" not in query:
        return query
    out = [tok if tok.upper() in _FTS_OPERATORS else (tok.rstrip("*") or tok) for tok in query.split()]
    return " ".join(out) or query


def sanitize(query: str) -> str:
    """The query as FTS5 accepts it (module docstring of ``persistence.conversation.search``): balanced phrases kept,
    special characters to spaces, stars collapsed, one leading and trailing operator dropped, punctuated words
    quoted."""
    query = query[:MAX_SEARCH_QUERY_CHARS]
    held: list[str] = []

    def hold(match: re.Match[str]) -> str:
        held.append(match.group(0))
        return f"\x00Q{len(held) - 1}\x00"

    text = _QUOTED_PHRASE_RE.sub(hold, query).replace('"', " ")
    text = _FTS5_SPECIAL_RE.sub(" ", text)
    if "%" in text and not contains_cjk(text):
        text = text.replace("%", " ")
    text = re.sub(r"\*+", "*", text)
    text = re.sub(r"(^|\s)\*", r"\1", text)
    text = re.sub(r"(?i)^(AND|OR|NOT)\b\s*", "", text.strip())
    text = re.sub(r"(?i)\s+(AND|OR|NOT)\s*$", "", text.strip())
    text = re.sub(r"\b(\w+(?:[._-]\w+)+)\b", r'"\1"', text)
    for i, quoted in enumerate(held):
        text = text.replace(f"\x00Q{i}\x00", quoted)
    return text.strip()


def or_relaxed_query(query: str) -> Optional[str]:
    """The sanitized implicit-AND query as an any-unit OR query; None for fewer than two units or explicit OR/NOT."""
    units: list[str] = []
    for token in _LIKE_TOKEN_RE.findall(query):
        upper = token.upper()
        if upper in {"OR", "NOT"}:
            return None
        if upper != "AND":
            units.append(token)
    return " OR ".join(units) if len(units) >= 2 else None


def _trigram_eligible_tokens(query: str) -> bool:
    tokens = _non_operator_tokens(query.strip('"').strip())
    return bool(tokens) and all(len(t) >= 3 for t in tokens)


def _trigram_route_ok(query: str) -> bool:
    """Every CJK token has three or more CJK characters (the trigram tokenizer's minimum)."""
    return _count_cjk(query) >= 3 and not any(
        _count_cjk(t) < 3 for t in _non_operator_tokens(query) if contains_cjk(t))


def result_fields(fields: Optional[Collection[str]]) -> Optional[tuple[str, ...]]:
    """``fields`` validated and in canonical order (None for every field)."""
    if fields is None:
        return None
    if isinstance(fields, str):
        raise TypeError("search fields must be a collection of field names, not a string")
    requested = set(fields)
    unknown = requested.difference(SEARCH_RESULT_FIELDS)
    if unknown:
        raise ValueError(f"unknown search result field(s): {', '.join(sorted(unknown))}")
    return tuple(field for field in SEARCH_RESULT_FIELDS if field in requested)


def _like_groups(query: str) -> list[list[tuple[str, bool]]]:
    """The supported boolean subset as OR groups of (term, negated): terms of a group are ANDed, NOT negates the next
    term, quotes and stars are stripped; a group without a positive term is dropped."""
    groups: list[list[tuple[str, bool]]] = [[]]
    negate = False
    for token in _LIKE_TOKEN_RE.findall(query):
        upper = token.upper()
        if upper == "OR":
            if groups[-1]:
                groups.append([])
            negate = False
            continue
        if upper in {"AND", "NEAR"}:
            continue
        if upper == "NOT":
            negate = True
            continue
        term = token.strip('"').strip("*").strip()
        if term:
            groups[-1].append((term, negate))
            negate = False
    return [g for g in groups if any(not neg for _t, neg in g)]


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


# ------------------------------------------------------------------ the reads

# Per hit: rewound (a later rewind or deactivate edit over its seq), archived (a later compaction or prune over it),
# each one probe of the session's later entries of the kinds that can cover it (messages_edits, one seek per kind):
# the same predicate as a walk of every later non-message entry, read over fewer rows.
_COVER = """EXISTS (SELECT 1 FROM messages c INDEXED BY messages_edits
    WHERE c.session_id = {sid} AND c.kind != 'message' AND c.kind IN {kinds} AND c.seq > {seq} AND {which}
      AND {seq} BETWEEN c.from_seq AND c.to_seq)"""


def _rewound(sid: str, seq: str) -> str:
    return _COVER.format(sid=sid, seq=seq, kinds="('edit', 'rewind')",
                         which="(c.kind = 'rewind' OR c.edit_op = 'deactivate')")


def _archived(sid: str, seq: str) -> str:
    return _COVER.format(sid=sid, seq=seq, kinds="('compaction', 'prune')", which="1")


# A rewound row another copy of its message (same legacy uid), active or archived, shows with different content.
_SUPERSEDED = f"""(m.legacy_uid IS NOT NULL AND EXISTS (
    SELECT 1 FROM messages t INDEXED BY messages_legacy_uid
    WHERE t.session_id = m.session_id AND t.legacy_uid = m.legacy_uid AND t.id <> m.id AND t.kind IN {MSG_KINDS}
      AND NOT {_rewound('t.session_id', 't.seq')}
      AND NOT EXISTS (SELECT 1 FROM parts a CROSS JOIN parts b ON b.message_id = m.id AND b.ordinal = 4
                      WHERE a.message_id = t.id AND a.ordinal = 4 AND a.format = b.format AND a.body IS b.body
                        AND a.blob_sha256 IS b.blob_sha256)))"""


# Whether the newest stored copy of ``m``'s message (its uid's last entry in the session) is undone: recall shows no
# copy of an undone message, archived ones included (main 3a507a1971a; legacy ``recall_visible_sql``).
_NEWEST_UNDONE = f"""(SELECT {_rewound('u.session_id', 'u.seq')} FROM messages u INDEXED BY messages_legacy_uid
    WHERE u.session_id = m.session_id AND u.legacy_uid = m.legacy_uid AND u.kind IN {MSG_KINDS}
    ORDER BY u.id DESC LIMIT 1)"""
# The parts that make two copies of one message the same row: its content, its tool fields and its tool calls, as
# stored; a copy whose content an edit rewrote is never the same row as another (legacy compares the rewritten text).
_EDITED = """EXISTS (SELECT 1 FROM messages x INDEXED BY messages_edit_target WHERE x.session_id = {r}.session_id
      AND x.to_seq = {r}.seq AND x.kind = 'edit' AND x.edit_op IN ('content', 'api_content', 'prune_rewrite'))"""
_SAME_PARTS = """NOT EXISTS (SELECT 1 FROM parts a WHERE a.message_id = {x} AND (a.ordinal IN (4, 15) OR a.ordinal >= 99)
      AND NOT EXISTS (SELECT 1 FROM parts b WHERE b.message_id = {y} AND b.ordinal = a.ordinal AND b.kind = a.kind
                      AND b.format IS a.format AND b.call_id IS a.call_id AND b.tool_name IS a.tool_name
                      AND b.body IS a.body AND b.blob_sha256 IS a.blob_sha256))"""
# Several unchanged copies of one message that left the session's live transcript count once (main 0397b6ad25c; legacy
# ``_ONE_LEFT_COPY_SQL``): ``m`` is kept unless an equal copy that also left it (archived, or rewound and not hidden)
# beats it, an archived copy before a rewound one, else the earlier. A copy that beats ``m`` is searchable when ``m``
# is: an archived copy always is, and rewound copies of equal content share the rewritten copy that made ``m`` one.
_ONE_LEFT_COPY = f"""(m.legacy_uid IS NULL OR m.legacy_uid = '' OR NOT EXISTS (
    SELECT 1 FROM messages k INDEXED BY messages_legacy_uid
    WHERE k.session_id = m.session_id AND k.legacy_uid = m.legacy_uid AND k.id <> m.id AND k.kind IN {MSG_KINDS}
      AND (CASE WHEN {_rewound('k.session_id', 'k.seq')} THEN 0 WHEN {_archived('k.session_id', 'k.seq')} THEN 1 END
           > (NOT {_rewound('m.session_id', 'm.seq')})
           OR (CASE WHEN {_rewound('k.session_id', 'k.seq')} THEN 0 WHEN {_archived('k.session_id', 'k.seq')} THEN 1 END
               = (NOT {_rewound('m.session_id', 'm.seq')}) AND k.id < m.id))
      AND NOT EXISTS (SELECT 1 FROM parts h WHERE h.message_id = k.id AND h.ordinal = 8 AND h.body = 'hidden')
      AND NOT {_EDITED.format(r='k')} AND NOT {_EDITED.format(r='m')}
      AND {_SAME_PARTS.format(x='m.id', y='k.id')} AND {_SAME_PARTS.format(x='k.id', y='m.id')}))"""


# The row's public role: a role outside the four base roles is stored as 'system' plus its role part.
_ROLE = "COALESCE((SELECT x.body FROM parts x WHERE x.message_id = m.id AND x.ordinal = 9), m.role)"


# A display search (neither ``include_inactive`` nor ``compacted_in_session``) answers one hit per message uid (main
# c428737fbc8, 89fb4849ebd, ab5ae6d899c, c643c534b46; legacy ``uid_projection.search_representative_sql`` and
# ``search_timestamp_sql``). A uid's occurrences in its session are its entries a display search could show: not
# rewound, neither model-only nor ungrouped (their documents' flag bits; an entry not indexed yet counts). The entry's
# other rows with its uid are one ``messages_legacy_uid`` seek; the cover probes run only when there are any.
_DISPLAYED = "(:cis IS NULL AND NOT :inactive)"
_SAME_UID = """messages t INDEXED BY messages_legacy_uid
    WHERE t.session_id = m.session_id AND t.legacy_uid = m.legacy_uid"""
_OCCURRENCE = f"""t.kind IN ('message', 'observation') AND NOT {_rewound('t.session_id', 't.seq')}
      AND NOT EXISTS (SELECT 1 FROM pj.search_doc td
                      WHERE td.docid = t.id AND (td.flags & {F_MODEL_ONLY | F_UNGROUPED}) != 0)"""
# A hit that is not live (an archived entry, or a twin) is answered only as its uid's first occurrence while no
# occurrence of the uid is live: no occurrence before it and none live. A live hit is always answered. The terms
# short-circuit in order, so a uid with no other row costs its one seek.
_REPRESENTATIVE = f"""((d.flags & {F_UNGROUPED}) != 0 OR m.legacy_uid IS NULL
    OR NOT EXISTS (SELECT 1 FROM {_SAME_UID} AND t.id <> d.docid)
    OR ((d.flags & 8) = 0 AND NOT {_archived('m.session_id', 'm.seq')})
    OR NOT EXISTS (SELECT 1 FROM {_SAME_UID} AND t.id <> d.docid
                   AND (t.id < d.docid OR NOT {_archived('t.session_id', 't.seq')}) AND {_OCCURRENCE}))"""
# A display hit's time: the earliest of its uid's occurrences while at most one of them is live, else its own.
_TS = f"""CASE WHEN {_DISPLAYED} AND (d.flags & {F_UNGROUPED}) = 0 AND m.legacy_uid IS NOT NULL
         AND EXISTS (SELECT 1 FROM {_SAME_UID} AND t.id <> m.id)
    THEN COALESCE((SELECT CASE WHEN SUM(NOT {_archived('t.session_id', 't.seq')}) <= 1 THEN MIN(t.created_at) END
                   FROM {_SAME_UID} AND {_OCCURRENCE}), d.ts)
    ELSE d.ts END"""


_SESSION_FILTERS = """
    AND (:src IS NULL OR o.source IN (SELECT value FROM json_each(:src)))
    AND (:xsrc IS NULL OR o.source IS NULL OR o.source NOT IN (SELECT value FROM json_each(:xsrc)))
    AND (:after IS NULL OR s.created_at >= :after)
    AND (:before IS NULL OR s.created_at < :before)
    AND (:scuid IS NULL OR (o.source = :scsrc AND o.user_id = :scuid
                            AND (o.chat_id = :scchat OR (:scdm AND o.chat_type = 'dm'))))"""
# ``:sc*`` is the sender scope (``SenderScope.admits`` on the session's stored origin; a session without a stored
# ``user_id`` is never in scope).
# The session and origin joins those filters read (``d`` the matched document); a route without them skips both.
_SESSION_JOINS = """
CROSS JOIN sessions s ON s.id = d.session_id
LEFT JOIN session_origins o ON o.session_id = d.session_id"""


def _filters(sid: str, seq: str, *, session: bool = True, representative: bool = True) -> str:
    """The filters every route applies (``d`` the document, ``m`` the entry, ``s`` its session, ``o`` its origin);
    without ``session`` the source and start filters (the statement then joins neither ``s`` nor ``o``, and the caller
    binds none of them). A role filter first reads the document's tool bit (``search_docs.F_TOOL``: a tool row's
    public role is ``tool``, any other row's is not), so a document whose bit no role of the filter can match is
    dropped before its entry is read. A twin document (``search_docs.F_TWIN``) is an archived row: shown by default,
    kept by the compacted-in-session filter, never rewound (legacy's ``compacted = 1`` twin). By default a model-only
    row (``search_docs.F_MODEL_ONLY``) is never answered, and a uid is answered once (:data:`_REPRESENTATIVE`;
    without ``representative`` the caller applies it to its matching rows)."""
    return f"""(:roles IS NULL OR CASE WHEN (d.flags & 2) != 0 THEN :rtool ELSE :rother END)
    AND (:roles IS NULL OR {_ROLE} IN (SELECT value FROM json_each(:roles)))
    AND (:sids IS NULL OR {sid} IN (SELECT value FROM json_each(:sids))){_SESSION_FILTERS if session else ""}
    AND CASE WHEN :cis IS NOT NULL THEN {sid} = :cis AND ((d.flags & 8) != 0 OR
             (CASE WHEN {_rewound(sid, seq)} THEN {_SUPERSEDED} ELSE {_archived(sid, seq)} END
              AND {_ONE_LEFT_COPY} AND (m.legacy_uid IS NULL OR NOT {_NEWEST_UNDONE})))
         WHEN :inactive THEN 1
         ELSE ((d.flags & 8) != 0 OR NOT {_rewound(sid, seq)}) AND (d.flags & {F_MODEL_ONLY}) = 0
              AND (m.legacy_uid IS NULL OR NOT {_archived(sid, seq)} OR NOT {_NEWEST_UNDONE})
              {"AND " + _REPRESENTATIVE if representative else ""} END"""


_INDEX_ORDER = {
    "relevance": "ORDER BY rank",
    "newest": "ORDER BY ts DESC, rank, d.docid DESC",
    "oldest": "ORDER BY ts ASC, rank, d.docid",
}
_INDEX_REASON = ("FTS5 walks the match set inside the virtual table (rank order consumed); each hit joins its "
                 "search_doc, entry, session and origin by key and probes the session's cover entries; LIMIT stops "
                 "after the filtered page. newest/oldest sort the filtered match set by timestamp (legacy's order)")


def _index_sql(table: str, order: str, session: bool) -> str:
    return f"""SELECT d.docid, {_TS} AS ts FROM pj.{table}
CROSS JOIN pj.search_doc d ON d.docid = {table}.rowid
CROSS JOIN messages m ON m.id = d.message_id{_SESSION_JOINS if session else ""}
WHERE {table} MATCH :q AND (d.flags & 1) = 0
    AND {_filters('d.session_id', 'd.seq', session=session)}
{_INDEX_ORDER[order]} LIMIT :limit + 0 OFFSET :offset + 0"""


# One statement per (table, order) and whether a source or start filter is bound: the plain form joins no session or
# origin row (``Filters.session_filtered``).
_MATCH = {(table, order, session): sql_registry.declare(
    f"search.match.{'words' if table == 'search_msg' else 'trigram'}.{order}{'' if session else '.plain'}",
    "user read", _index_sql(table, order, session), reason=_INDEX_REASON, expect="VIRTUAL TABLE INDEX")
    for table in ("search_msg", "search_trigram") for order in _INDEX_ORDER for session in (True, False)}


def _hit_filters(docid: str, session: bool) -> str:
    """The joins and filters of a matched document ``docid`` (``_index_sql``'s)."""
    return f"""CROSS JOIN pj.search_doc d ON d.docid = {docid}
    CROSS JOIN messages m ON m.id = d.message_id{_SESSION_JOINS if session else ""}
    WHERE (d.flags & 1) = 0
        AND {_filters('d.session_id', 'd.seq', session=session)}"""


# A word relevance page off the :k best-ranked matches (module docstring), in one statement. ``ORDER BY rank`` alone
# makes FTS5 sort the whole match set; (rank, rowid), the order that sort yields, leaves SQLite a bounded top-k sort.
# When the candidates cannot answer exactly, the full ranked walk does; otherwise its LIMIT is 0 and it never starts.
# The word index only: trigram match sets are phrase matches, small and dominated by matching, not by the sort.
def _topk_sql(session: bool) -> str:
    return f"""WITH f AS MATERIALIZED (
    SELECT rowid AS docid, rank AS r FROM pj.search_msg WHERE search_msg MATCH :q ORDER BY r, rowid LIMIT :k + 0),
page AS MATERIALIZED (
    SELECT f.docid, {_TS} AS ts, f.r FROM f
    {_hit_filters('f.docid', session)}
    ORDER BY f.r, f.docid LIMIT :limit + 0 OFFSET :offset + 0),
exact AS MATERIALIZED (SELECT (SELECT count(*) FROM page) = :limit OR (SELECT count(*) FROM f) < :k AS ok)
SELECT docid, ts, r FROM page WHERE (SELECT ok FROM exact)
UNION ALL
SELECT docid, ts, r FROM (
    SELECT d.docid, {_TS} AS ts, rank AS r FROM pj.search_msg
    {_hit_filters('search_msg.rowid', session)}
        AND search_msg MATCH :q
    ORDER BY rank LIMIT (SELECT CASE WHEN ok THEN 0 ELSE :limit END FROM exact) OFFSET :offset + 0)
ORDER BY r, docid"""


_TOPK = {session: sql_registry.declare(
    f"search.match.words.relevance.topk{'' if session else '.plain'}", "user read", _topk_sql(session),
    reason="FTS5 ranks the match set inside the virtual table; a bounded sort keeps the :k best (rank, rowid); the "
           "candidates, or the walk when they cannot answer, join their search_doc, entry, session and origin by key "
           "and probe the session's cover entries; the page sorts its own rows", expect="VIRTUAL TABLE INDEX")
    for session in (True, False)}

# Candidate bounds of a relevance page: the user-and-assistant filter passes few of the best-ranked rows (short tool
# rows rank high), and one conversation role or ``system`` may pass none of them (the full walk answers). A page past
# the largest bound reads the walk.
_TOPK_FLOOR, _TOPK_ROLES, _TOPK_PER_ROW = 2000, 20000, 8
_TOPK_CONVERSATION = frozenset({"user", "assistant"})


def _topk(filters: Filters) -> Optional[int]:
    """How many best-ranked matches a relevance page reads, or None for the full ranked walk: an unbounded, empty or
    deep page, or a filter that may pass almost none of them (session, source, time, sender scope, compaction, or a role filter
    without both user and assistant)."""
    if filters.limit <= 0 or any(v is not None for v in (filters.session_ids, filters.compacted_in_session,
                                                          filters.source_filter, filters.after_ts, filters.before_ts,
                                                          filters.sender_scope)):
        return None
    if filters.role_filter and not _TOPK_CONVERSATION.issubset(filters.role_filter):
        return None
    need = _TOPK_PER_ROW * (filters.limit + max(0, filters.offset))
    if need > _TOPK_ROLES:
        return None
    return max(need, _TOPK_ROLES if filters.role_filter else _TOPK_FLOOR)


# The substring routes: the stored rows of the indexed, shown documents (the current content: the latest content
# rewrite, else the entry's own part; a twin's: the latest before its own edit; structured or absent content never
# matches), each row's tool name (the tool result's, else the tool fields') and its tool-call parts, whole when
# spilled, against OR groups of ANDed (term, negated) pairs (``:groups``, a JSON array of [[pattern, neg]..]).
# A carried original's live-carry edit (``_messages_rows.carries``) paints its live copy for displays; the original's
# document keeps its own text (``search_docs.read_docs``), the copy being its own document (main c428737fbc8).
_CARRY_EDIT = """EXISTS (SELECT 1 FROM parts k WHERE k.message_id = e.id AND k.ordinal = 14 AND k.audience = 'display'
                     AND k.body IS NOT NULL AND k.body != '')"""
_CONTENT = f"""COALESCE(
    (SELECT CASE WHEN q.format = 'plain' THEN COALESCE(CAST(ql.data AS TEXT), q.body) ELSE '' END
     FROM messages e INDEXED BY messages_edit_target CROSS JOIN parts q ON q.message_id = e.id AND q.ordinal = 4
     LEFT JOIN pl.payloads ql ON ql.sha256 = q.blob_sha256
     WHERE e.session_id = m.session_id AND e.kind = 'edit' AND e.to_seq = m.seq AND e.edit_op IN {REWRITE_OPS}
       AND ((d.flags & 8) = 0 OR e.seq < d.seq) AND NOT {_CARRY_EDIT}
     ORDER BY e.seq DESC LIMIT 1),
    (SELECT CASE WHEN q.format = 'plain' THEN COALESCE(CAST(ql.data AS TEXT), q.body) END
     FROM parts q LEFT JOIN pl.payloads ql ON ql.sha256 = q.blob_sha256 WHERE q.message_id = m.id AND q.ordinal = 4),
    '')"""
_TOOL_NAME = f"""COALESCE(
    (SELECT q.tool_name
     FROM messages e INDEXED BY messages_edit_target CROSS JOIN parts q ON q.message_id = e.id AND q.ordinal = 4
     WHERE e.session_id = m.session_id AND e.kind = 'edit' AND e.to_seq = m.seq AND e.edit_op IN {REWRITE_OPS}
       AND ((d.flags & 8) = 0 OR e.seq < d.seq) AND NOT {_CARRY_EDIT}
     ORDER BY e.seq DESC LIMIT 1),
    (SELECT q.tool_name FROM parts q WHERE q.message_id = m.id AND q.ordinal = 4),
    (SELECT CASE WHEN json_valid(q.body) THEN json_extract(q.body, '$.tool_name') END
     FROM parts q WHERE q.message_id = m.id AND q.ordinal = 15), '')"""
_MATCHES = """(r.content LIKE t.value ->> 0 ESCAPE '\\' OR r.tool_name LIKE t.value ->> 0 ESCAPE '\\'
     OR EXISTS (SELECT 1 FROM parts c LEFT JOIN pl.payloads cl ON cl.sha256 = c.blob_sha256
                WHERE c.message_id = r.owner AND c.ordinal >= 99
                  AND COALESCE(CAST(cl.data AS TEXT), c.body, '') LIKE t.value ->> 0 ESCAPE '\\'))"""

_SUBSTRING = sql_registry.declare(
    "search.substring", "user read",
    f"""WITH r AS MATERIALIZED (
    SELECT d.docid AS id, m.id AS owner, {_CONTENT} AS content, {_TOOL_NAME} AS tool_name
    FROM pj.search_doc d NOT INDEXED
    CROSS JOIN messages m ON m.id = d.message_id
    CROSS JOIN sessions s ON s.id = d.session_id
    LEFT JOIN session_origins o ON o.session_id = d.session_id
    WHERE (d.flags & 1) = 0
      AND {_filters('d.session_id', 'd.seq', representative=False)})
SELECT h.id, h.ts, h.snip FROM (
    SELECT r.id, {_TS} AS ts,
           CASE WHEN :snip THEN substr(r.content, max(1, instr(r.content, :term) - 40), 120) END AS snip
    FROM r
    CROSS JOIN pj.search_doc d ON d.docid = r.id
    CROSS JOIN messages m ON m.id = d.message_id
    WHERE EXISTS (SELECT 1 FROM json_each(:groups) g
                  WHERE NOT EXISTS (SELECT 1 FROM json_each(g.value) t WHERE {_MATCHES} = (t.value ->> 1)))
      AND (NOT {_DISPLAYED} OR {_REPRESENTATIVE})) h
ORDER BY CASE WHEN :asc THEN h.ts END ASC, CASE WHEN :asc AND :by_id THEN h.id END ASC,
         h.ts DESC, CASE WHEN :by_id THEN h.id END DESC
LIMIT :limit + 0 OFFSET :offset + 0""",
    reason="the substring routes (a tool role filter, short CJK text) read the stored rows as legacy's LIKE routes "
           "did: one pass over the indexed documents, each its entry and parts by key; the term groups are the "
           "query's few words; only the matching rows probe their uid's other rows (one hit per uid, its time); the "
           "order sorts the matching rows; each row's snippet is legacy's substr/instr cut",
    expect="SCAN d",
)

# Context: each hit's previous and next presenting entry of its session by (timestamp, id); a twin hit sits at its
# entry's time under its own (later) id, as legacy's twin row did.
_NEIGHBOURS = sql_registry.declare(
    "search.context.neighbours", "user read",
    f"""SELECT x.id,
    (SELECT p.id FROM messages p WHERE p.session_id = t.session_id AND p.kind IN {MSG_KINDS}
        AND (p.created_at < t.created_at OR (p.created_at = t.created_at AND p.id < x.id))
     ORDER BY p.created_at DESC, p.id DESC LIMIT 1),
    (SELECT n.id FROM messages n WHERE n.session_id = t.session_id AND n.kind IN {MSG_KINDS}
        AND (n.created_at > t.created_at OR (n.created_at = t.created_at AND n.id > x.id))
     ORDER BY n.created_at, n.id LIMIT 1)
FROM json_each(:ids) j CROSS JOIN messages x ON x.id = j.value
CROSS JOIN messages t ON t.session_id = x.session_id AND t.seq = CASE WHEN x.kind = 'edit' THEN x.to_seq ELSE x.seq END""",
    reason="the page's hits only (a JSON array of at most the page), each its session's (session_id, seq) range "
           "ordered by time",
    expect="sqlite_autoindex_messages_1 (session_id=?)",
)

# The page's snippets: the hit rows' columns in a per-connection scratch FTS5 table, matched again.
_SNIP_ARGS = "-1, '>>>', '<<<', '...', 40"
_SNIP_DDL = {
    "words": sql_registry.declare("search.snip.words.create", "user read", guard_fts_ddl(
        "CREATE VIRTUAL TABLE IF NOT EXISTS temp.snip USING fts5(content, tool_name, tool_calls, tokenize='unicode61')")),
    "trigram": sql_registry.declare("search.snip.trigram.create", "user read", guard_fts_ddl(
        "CREATE VIRTUAL TABLE IF NOT EXISTS temp.snip_tri USING fts5(content, tool_name, tokenize='trigram')")),
}
_SNIP_PUT = {
    "words": sql_registry.declare("search.snip.words.put", "user read",
                                  "INSERT INTO temp.snip(rowid, content, tool_name, tool_calls) VALUES (?, ?, ?, ?)"),
    "trigram": sql_registry.declare("search.snip.trigram.put", "user read",
                                    "INSERT INTO temp.snip_tri(rowid, content, tool_name) VALUES (?, ?, ?)"),
}
_SNIP_GET = {
    "words": sql_registry.declare(
        "search.snip.words.get", "user read",
        f"SELECT rowid, snippet(snip, {_SNIP_ARGS}) FROM temp.snip WHERE snip MATCH ?",
        reason="the page's hit rows only (at most the page)", expect="VIRTUAL TABLE INDEX"),
    "trigram": sql_registry.declare(
        "search.snip.trigram.get", "user read",
        f"SELECT rowid, snippet(snip_tri, {_SNIP_ARGS}) FROM temp.snip_tri WHERE snip_tri MATCH ?",
        reason="the page's hit rows only (at most the page)", expect="VIRTUAL TABLE INDEX"),
}


@dataclass(frozen=True)
class Filters:
    """The filters and paging of one search, as the statements bind them."""

    include_inactive: bool = False
    source_filter: Optional[Sequence[str]] = None
    exclude_sources: Optional[Sequence[str]] = None
    role_filter: Optional[Sequence[str]] = None
    after_ts: Optional[int] = None
    before_ts: Optional[int] = None
    session_ids: Optional[Sequence[str]] = None
    compacted_in_session: Optional[str] = None
    sender_scope: Optional[SenderScope] = None
    limit: int = 20
    offset: int = 0

    def params(self) -> dict[str, Any]:
        def js(values: Optional[Sequence[str]]) -> Optional[str]:
            return None if values is None else json.dumps(list(values))
        roles = list(self.role_filter or ())
        scope = self.sender_scope
        return {
            "roles": js(self.role_filter) if self.role_filter else None, "sids": js(self.session_ids),
            "rtool": 1 if "tool" in roles else 0, "rother": 1 if any(r != "tool" for r in roles) else 0,
            "src": js(self.source_filter), "xsrc": js(self.exclude_sources),
            "after": None if self.after_ts is None else int(self.after_ts),
            "before": None if self.before_ts is None else int(self.before_ts),
            "cis": self.compacted_in_session, "inactive": 1 if self.include_inactive else 0,
            "limit": int(self.limit) if self.limit >= 0 else -1, "offset": max(0, int(self.offset)),
            "scsrc": scope.source if scope else None, "scuid": scope.user_id if scope else None,
            "scchat": scope.chat_id if scope else None, "scdm": 1 if scope and scope.include_dms else 0,
        }

    @property
    def session_filtered(self) -> bool:
        """A source, excluded-source, start or sender-scope filter is bound (the index routes then join session and
        origin)."""
        return any(v is not None for v in (self.source_filter, self.exclude_sources, self.after_ts, self.before_ts,
                                           self.sender_scope))

    @property
    def wants_tool(self) -> bool:
        return bool(self.role_filter) and "tool" in self.role_filter

    @property
    def wants_unindexed(self) -> bool:
        """The filter reaches rows the trigram index skips (tool rows, cron and subagent sessions)."""
        return self.wants_tool or (bool(self.source_filter)
                                   and any(s in TRIGRAM_EXCLUDED_SOURCES for s in self.source_filter))


@dataclass
class Hit:
    """One matching entry of a search page and how its snippet is rendered."""

    id: int
    doc: Optional[Doc] = None
    snippet: Optional[str] = None
    context: tuple[tuple[str, str], ...] = ()
    #: The hit's time as the search ordered it (a display search's uid time, else the row's own).
    ts: Optional[float] = None


@dataclass(frozen=True)
class _Route:
    kind: str                        # 'words', 'trigram' or 'substring'
    query: str                       # the MATCH text, or the snippet term of a substring route
    cut: Optional[dict[int, str]] = None     # a substring route's snippets, cut by its statement


def _match(conn: Any, kind: str, query: str, order: str, filters: Filters) -> Optional[list[tuple[int, float]]]:
    """One index route's page of (docid, time); None when FTS5 refuses the query. A word relevance page reads its best-ranked
    candidates first (``_topk``)."""
    table = "search_msg" if kind == "words" else "search_trigram"
    params = {"q": query, **filters.params()}
    k = _topk(filters) if kind == "words" and order == "relevance" else None
    session = filters.session_filtered
    if not session:
        for name in ("src", "xsrc", "after", "before", "scsrc", "scuid", "scchat", "scdm"):
            del params[name]                     # the plain statements bind none of them
    try:
        if k is not None:
            rows = conn.execute(_TOPK[session], {**params, "k": k}).fetchall()
        else:
            rows = conn.execute(_MATCH[(table, order, session)], params).fetchall()
    except sqlite3.OperationalError as exc:
        code = getattr(exc, "sqlite_errorcode", None)
        if code is not None and code & 0xFF != sqlite3.SQLITE_ERROR:
            raise
        return None
    return [(int(r[0]), r[1]) for r in rows]


def _substring(conn: Any, groups: list[list[tuple[str, bool]]], term: str, filters: Filters, *, asc: bool,
               by_id: bool, snip: bool) -> tuple[list[tuple[int, float]], _Route]:
    """A substring route's page and its route, the snippets (``term``'s cut, when ``snip``) read with the page."""
    if not groups:
        return [], _Route("substring", term, {})
    encoded = json.dumps([[[f"%{_escape_like(term)}%", 1 if neg else 0] for term, neg in group] for group in groups])
    params = {**filters.params(), "groups": encoded, "term": term, "asc": 1 if asc else 0, "by_id": 1 if by_id else 0,
              "snip": 1 if snip else 0}
    rows = conn.execute(_SUBSTRING, params).fetchall()
    return [(int(r[0]), r[1]) for r in rows], _Route("substring", term, {int(r[0]): r[2] for r in rows})


def _route(conn: Any, query: str, order: str, filters: Filters, *,
           snip: bool = True) -> tuple[list[tuple[int, float]], Optional[_Route]]:
    """Legacy's route order (module docstring); the page's (docid, time) pairs and the route that served them (a substring route
    cuts its snippets only when ``snip``)."""
    if filters.wants_tool:
        groups = _like_groups(query)
        first = next((t for g in groups for t, neg in g if not neg), "")
        return _substring(conn, groups, first, filters, asc=order == "oldest", by_id=True, snip=snip)
    if contains_cjk(query):
        raw = _strip_cjk_wildcards(query).strip('"').strip()
        match_query = _quote_fts_tokens(raw)
        if _trigram_route_ok(raw) and not filters.wants_unindexed:
            ids = _match(conn, "trigram", match_query, order, filters)
            if ids is not None:
                return ids, _Route("trigram", match_query)
        tokens = _non_operator_tokens(raw) or [raw]
        groups = [[(t, False)] for t in tokens]
        return _substring(conn, groups, tokens[0], filters, asc=False, by_id=False, snip=snip)
    ids = _match(conn, "words", query, order, filters)
    if ids is None:
        return [], None                                  # FTS5 syntax error despite sanitizing: no retry
    route = _Route("words", query)
    if not ids and _trigram_eligible_tokens(query):
        fallback = _quote_fts_tokens(query.strip('"').strip())
        tri = _match(conn, "trigram", fallback, order, filters)
        if tri:
            ids, route = tri, _Route("trigram", fallback)
    if not ids:
        relaxed = or_relaxed_query(query)
        if relaxed is not None:
            more = _match(conn, "words", relaxed, order, filters)
            if more:
                ids, route = more, _Route("words", relaxed)
    return ids, route


def _flatten(cells: dict[str, Any]) -> str:
    """A context row's text: text parts joined (a parts list without text is a placeholder), text as is, else ''."""
    value = cells.get("content")
    if isinstance(value, list):
        texts = [p.get("text", "") for p in value if isinstance(p, dict) and p.get("type") == "text"]
        return " ".join(t for t in texts if t).strip() or "[multimodal content]"
    return value if isinstance(value, str) else ""


def _snippets(conn: Any, route: _Route, docs: dict[int, Doc], ids: Sequence[int]) -> dict[int, str]:
    """The page's snippets: re-matched in the scratch table for an index route; for a substring route 120 characters
    from 40 before the first occurrence of the first word (legacy's ``substr``/``instr``), cut by the route's
    statement (structured content cuts to '' there, as legacy's NUL-led JSON column did)."""
    if route.kind == "substring":
        return dict(route.cut or {})
    present = [i for i in ids if i in docs]
    kind = route.kind
    rows = [docs[i].words_row() if kind == "words" else docs[i].trigram_row() for i in present]
    # The page's rows live in their own transaction on the scratch table, rolled back once read: the table persists
    # empty for the reader's next page and never keeps a page's text. A reader without the table (its first snippet
    # page) creates it, empty, outside any transaction so that it outlives the rollback.
    for first in (True, False):
        conn.execute("BEGIN")
        try:
            if rows:
                conn.executemany(_SNIP_PUT[kind], rows)
            return {int(r[0]): r[1] for r in conn.execute(_SNIP_GET[kind], (route.query,)).fetchall()}
        except sqlite3.OperationalError as exc:
            if not first or "no such table" not in str(exc):
                raise
        finally:
            conn.execute("ROLLBACK")
        conn.execute(_SNIP_DDL[kind])
    raise AssertionError("unreachable: the second pass returns or raises")


def search(conn: Any, query: str, *, order: str, filters: Filters,
           fields: Optional[tuple[str, ...]]) -> list[Hit]:
    """One search page on a read connection (state.db with ``pj`` and ``pl`` attached): the hits in order with what
    ``fields`` asks for (every field when None)."""
    if not query or not query.strip():
        return []
    query = sanitize(query)
    if not query:
        return []
    wants = set(SEARCH_RESULT_FIELDS if fields is None else fields)
    page, route = _route(conn, query, order, filters, snip="snippet" in wants)
    if not page or route is None:
        return []
    ids = [i for i, _ts in page]
    # A substring route's snippets come with its page: only the other fields read the documents.
    detail = wants - ({"id", "snippet"} if route.kind == "substring" else {"id"})
    neighbours: dict[int, tuple[Optional[int], Optional[int]]] = {}
    if "context" in wants:
        neighbours = {int(r[0]): (r[1], r[2]) for r in conn.execute(_NEIGHBOURS, {"ids": json.dumps(ids)})}
    docs: dict[int, Doc] = {}
    if detail:
        extra = [n for pair in neighbours.values() for n in pair if n is not None]
        docs = read_docs(conn, [*ids, *extra], hits=ids if "model" in wants else (), facts=ids)
    snippets: dict[int, str] = {}
    if "snippet" in wants:
        if route.kind != "substring" and conn.in_transaction:
            # Every store read of the page is done; the snippet pass reads only the scratch table, in its own
            # transaction (``_snippets``). Ending the snapshot first lets the scratch table's CREATE commit once per
            # reader (inside the snapshot the lease's ROLLBACK would drop it, so every page would create it again).
            conn.execute("ROLLBACK")
        snippets = _snippets(conn, route, docs, ids)
    hits = []
    for i, ts in page:
        hit = Hit(i, docs.get(i), snippets.get(i), ts=ts)
        if i in neighbours:
            prev, nxt = neighbours[i]
            hit.context = tuple((str(docs[n].cells.get("role") or ""), _flatten(docs[n].cells)[:200])
                                for n in (prev, i, nxt) if n is not None and n in docs)
        hits.append(hit)
    return hits
