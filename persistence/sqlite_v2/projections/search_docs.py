"""The search documents of the sqlite-v2 provider: one per presenting log entry (``message``, ``observation``,
``compaction``), its ``docid`` the entry's ``messages.id``, its columns the legacy ``messages_fts`` source row's.

A document is read off ``state.db`` with its parts and the parts of the edits that rewrite it (``content``,
``api_content``, ``display``, ``prune_rewrite``), oldest edit first, so a document always carries the entry's current
cells (``_parts.overlay``). Its columns, as legacy's FTS source row read them:

- ``content``: the content part as legacy stored the column: text as written, structured content as the ``\\x00json:``
  sentinel plus its ASCII-escaped JSON, no content as NULL. A tool row's word document keeps the text before its first
  NUL, cut to ``FTS_TOOL_CONTENT_PREFIX_CHARS`` characters (legacy's ``substr`` on the column); the trigram document
  keeps the whole text.
- ``tool_name`` and ``tool_calls``: the row's cells.

``search_doc.flags`` carries what a search filters on without reading ``state.db``: :data:`F_HIDDEN` (display kind
``hidden``), :data:`F_TOOL` (a tool row: a role filter reads it before the entry), :data:`F_TRI` (the trigram index
holds the document: a non-tool row of a session not created by ``cron`` or ``subagent`` and not a delegation child)
, :data:`F_TWIN` (a twin document), :data:`F_MODEL_ONLY` (a row only the model reads: its display metadata marks it
``model_only``; a display search never answers it) and :data:`F_UNGROUPED`
(a row a display search never groups by uid, legacy's non-occurrence: a compaction summary or an in-flight task
restatement). Main c428737fbc8 and 89fb4849ebd identify display-search results by uid; the two bits let the search
statements apply those rules without reading parts.

A twin document is the body a ``prune_rewrite`` edit replaced. Legacy kept it as an archived row of its own (the prune
twin), indexed and searched like any row; the sqlite-v2 ALL read shows it as one, under the edit's id
(``_messages_rows.assemble``). Its ``docid`` is the edit's id, its ``message_id`` the entry the edit rewrote, its
``seq`` the edit's; its cells are the entry's parts with the rewrites before that edit, its facts and time the
entry's. A search answers it as an archived row: shown by default, never rewound, kept by a compacted-in-session
filter, as legacy's ``compacted = 1`` twin.

:func:`read_docs` reads any set of entries and twins in one statement (the feeder's batch, a search page and its
context rows), with only the cells search reads; the session facts only for the documents that need them (not a
page's context rows).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from persistence.conversation.search import FTS_TOOL_CONTENT_PREFIX_CHARS
from session_rules.turns import _INFLIGHT_TASK_REPLAY_HEADER, INFLIGHT_TASK_RESTATEMENT, MODEL_ONLY_DISPLAY_METADATA_KEY

from .. import sql_registry
from ..conversation._messages_rows import carries
from ..conversation._parts import (
    CONTENT_SLOT, DISPLAY_KIND_SLOT, DISPLAY_METADATA_SLOT, RAW_TOOL_CALLS_SLOT, ROLE_SLOT, SUMMARY_SLOT, TOOL_CALL_BASE,
    TOOL_FIELDS_SLOT, Part, overlay, part_of,
)

__all__ = [
    "F_HIDDEN", "F_MODEL_ONLY", "F_TOOL", "F_TRI", "F_TWIN", "F_UNGROUPED", "JSON_SENTINEL", "MSG_KINDS", "REWRITE_OPS", "TRIGRAM_EXCLUDED_SOURCES",
    "Doc", "read_docs",
]

F_HIDDEN, F_TOOL, F_TRI, F_TWIN, F_MODEL_ONLY, F_UNGROUPED = 1, 2, 4, 8, 16, 32
JSON_SENTINEL = "\x00json:"
MSG_KINDS = "('message', 'observation', 'compaction')"
#: The edit operations whose parts rewrite an entry's cells (the others are covers).
REWRITE_OPS = "('content', 'api_content', 'display', 'prune_rewrite')"
TRIGRAM_EXCLUDED_SOURCES = ("cron", "subagent")
# Legacy's in-flight re-statement frame: its ASCII lead, looked for in the content's first characters
# (``uid_projection._FRAME_LEAD`` / ``_FRAME_SCAN``).
_FRAME_LEAD = _INFLIGHT_TASK_REPLAY_HEADER.split(" \u2014", 1)[0]
_FRAME_SCAN = len(_INFLIGHT_TASK_REPLAY_HEADER) + 200

_PART = "p.ordinal, p.kind, p.format, p.audience, p.call_id, p.tool_name, p.effect, p.body, p.blob_sha256"

#: The part slots a document's cells are read from: content, display metadata, display kind, role, the live-carry
#: marker, tool fields, the summary flag, raw and per-call tool calls (``_parts.overlay`` keys its tool-call
#: replacement on ordinals from 99, all kept). The other slots (reasoning, provider items, annotations) are never read.
_DOC_PARTS = "(p.ordinal IN (4, 7, 8, 9, 14, 15, 16, 99) OR p.ordinal >= 100)"

# The named documents ``n(doc, owner, upto)``, off ``:ids`` (a JSON array) and the rowid range ``(:lo, :hi]`` (a
# feeder batch's own entries, read as one range instead of one seek per id): a presenting entry as (its id, its id,
# NULL); a ``prune_rewrite`` edit whose entry is stored as its twin (the edit's id, the entry's id, the edit's seq).
_NAMED = f"""n(doc, owner, upto) AS MATERIALIZED (
    SELECT x.id, COALESCE(t.id, x.id), CASE WHEN x.kind = 'edit' THEN x.seq END
    FROM messages x
    LEFT JOIN messages t ON x.kind = 'edit' AND t.session_id = x.session_id AND t.seq = x.to_seq
                            AND t.kind IN {MSG_KINDS}
    WHERE (x.id > :lo AND x.id <= :hi OR x.id IN (SELECT value FROM json_each(:ids)))
      AND (x.kind IN {MSG_KINDS} OR (x.kind = 'edit' AND x.edit_op = 'prune_rewrite' AND t.id IS NOT NULL)))"""

# 'm' rows: a document, its entry and, for the documents ``:facts`` names (every one when NULL), its session's facts;
# 'p' rows: its entry's parts; 'e' rows: the parts of its entry's rewriting edits (a twin's: those before its own
# edit), keyed by the edit's seq. The session's model (its latest prefix, else its first usage model) is read once per
# distinct session of the documents named in ``:hits`` (a search page's hits), and only for those.
_FACTS = "(:facts IS NULL OR n.doc IN (SELECT value FROM json_each(:facts)))"
_READ = sql_registry.declare(
    "search.docs.read", "user read",
    f"""WITH {_NAMED},
hs(sid, model) AS MATERIALIZED (
    SELECT x.sid, COALESCE(
           (SELECT y.model FROM messages f INDEXED BY messages_edits CROSS JOIN prefixes y ON y.sha256 = f.prefix_sha256
            WHERE f.session_id = x.sid AND f.kind != 'message' AND f.kind = 'prefix' ORDER BY f.seq DESC LIMIT 1),
           (SELECT u.model FROM usage u INDEXED BY usage_session
            WHERE u.session_id = x.sid AND u.model IS NOT NULL ORDER BY u.id LIMIT 1))
    FROM (SELECT DISTINCT h.session_id AS sid FROM json_each(:hits) j CROSS JOIN messages h ON h.id = j.value) x)
SELECT 'm', n.doc, COALESCE(n.upto, m.seq), m.id, m.session_id, m.kind, m.role, m.created_at, m.legacy_uid,
       CASE WHEN {_FACTS} THEN (SELECT s.created_via FROM sessions s WHERE s.id = m.session_id) END,
       CASE WHEN {_FACTS} THEN (SELECT o.source FROM session_origins o WHERE o.session_id = m.session_id) END,
       CASE WHEN {_FACTS} THEN (SELECT s.created_at FROM sessions s WHERE s.id = m.session_id) END,
       CASE WHEN {_FACTS} THEN (SELECT 1 FROM links k WHERE k.session_id = m.session_id AND k.kind = 'delegation')
       END,
       CASE WHEN n.doc IN (SELECT value FROM json_each(:hits))
            THEN (SELECT hs.model FROM hs WHERE hs.sid = m.session_id) END,
       NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
FROM n
CROSS JOIN messages m ON m.id = n.owner
UNION ALL
SELECT 'p', n.doc, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
       {_PART}, CAST(pl.data AS TEXT)
FROM n
CROSS JOIN parts p ON p.message_id = n.owner AND {_DOC_PARTS}
LEFT JOIN pl.payloads pl ON pl.sha256 = p.blob_sha256
UNION ALL
SELECT 'e', n.doc, e.seq, e.edit_op, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
       {_PART}, CAST(pl.data AS TEXT)
FROM n
CROSS JOIN messages m ON m.id = n.owner
CROSS JOIN messages e INDEXED BY messages_edit_target
    ON e.session_id = m.session_id AND e.kind = 'edit' AND e.to_seq = m.seq AND e.edit_op IN {REWRITE_OPS}
       AND (n.upto IS NULL OR e.seq < n.upto)
CROSS JOIN parts p ON p.message_id = e.id AND {_DOC_PARTS}
LEFT JOIN pl.payloads pl ON pl.sha256 = p.blob_sha256""",
    reason="the named documents only (a rowid range and a JSON array the caller bounds: a feeder batch or a search "
           "page), each its entry by key, with its parts' (message_id, ordinal) range and its edits' "
           "messages_edit_target range; the model lookup runs once per distinct session of the page's hits (at most "
           "the page)",
    expect="MULTI-INDEX OR",
)


@dataclass
class Doc:
    """One entry as a search document: its entry and session facts, its current cells and its index columns. ``cells``
    holds what search reads (role, content, tool name and calls, display kind); the other part-derived cells are None. ``model``
    is read for the entries a search names as hits only."""

    id: int
    session_id: str
    seq: int
    kind: str
    role: str
    created_at: float
    cells: dict[str, Any]
    content: Optional[str]
    source: Optional[str]
    session_started: Optional[float]
    model: Optional[str]
    trigram_eligible: bool
    #: The entry the document belongs to: its own id, or the entry a twin's edit rewrote.
    message_id: Optional[int] = None
    #: Its display metadata marks the row model-only (:data:`F_MODEL_ONLY`).
    model_only: bool = False
    #: A display search never groups the row by uid (:data:`F_UNGROUPED`).
    ungrouped: bool = False

    @property
    def twin(self) -> bool:
        return self.message_id is not None and self.message_id != self.id

    @property
    def tool_name(self) -> Optional[str]:
        return self.cells.get("tool_name")

    @property
    def tool_calls(self) -> Optional[str]:
        return self.cells.get("tool_calls")

    @property
    def is_tool(self) -> bool:
        return self.role == "tool"

    @property
    def hidden(self) -> bool:
        return self.cells.get("display_kind") == "hidden"

    @property
    def words_content(self) -> Optional[str]:
        """The word document's content column (a tool row's text cut as legacy's ``substr`` cut it)."""
        if self.is_tool:
            return (self.content or "").split("\x00", 1)[0][:FTS_TOOL_CONTENT_PREFIX_CHARS]
        return self.content

    @property
    def flags(self) -> int:
        return ((F_HIDDEN if self.hidden else 0) | (F_TOOL if self.is_tool else 0)
                | (F_TRI if self.trigram_eligible else 0) | (F_TWIN if self.twin else 0)
                | (F_MODEL_ONLY if self.model_only else 0) | (F_UNGROUPED if self.ungrouped else 0))

    def words_row(self) -> tuple[int, Optional[str], Optional[str], Optional[str]]:
        return self.id, self.words_content, self.tool_name, self.tool_calls

    def trigram_row(self) -> tuple[int, Optional[str], Optional[str]]:
        return self.id, self.content, self.tool_name


#: The cells a document keeps (what search reads); a tool-fields part's other keys are never read.
_DOC_CELLS = frozenset({"role", "content", "tool_name", "tool_calls", "display_kind"})


def _cells(role: str, kind: str, parts: Iterable[Part]) -> tuple[dict[str, Any], Optional[str], bool, bool]:
    """The cells search reads, as ``_parts.cells_from_parts`` derives them from these (overlaid, ordinal-ordered)
    parts, the content column legacy stored (structured content is decoded once for both), and whether the row is
    model-only and ungrouped (:data:`F_MODEL_ONLY`, :data:`F_UNGROUPED`, legacy ``uid_projection.is_occurrence``). A
    compaction's carried copy (its content part hidden to ``model``) is its uid's live occurrence, as legacy's live
    copy row, so the content's audience is not read."""
    cells: dict[str, Any] = {"role": role, "content": None, "tool_name": None, "tool_calls": None,
                             "display_kind": None}
    column: Optional[str] = None
    calls: list[str] = []
    raw_calls: Optional[str] = None
    metadata: Optional[str] = None
    summary = False
    for part in parts:
        text = part.full if part.full is not None else part.body
        ordinal = part.ordinal
        if ordinal == CONTENT_SLOT:
            if part.format == "null":
                cells["content"] = column = None
            elif part.format == "json":
                try:
                    value = json.loads(text or "null")
                    cells["content"], column = value, JSON_SENTINEL + json.dumps(value)
                except ValueError:
                    cells["content"] = column = text
            else:
                cells["content"], column = (text if text is not None else ""), text
            if part.kind == "tool_result":
                cells["tool_name"] = part.tool_name
        elif ordinal == DISPLAY_METADATA_SLOT:
            metadata = text
        elif ordinal == SUMMARY_SLOT:
            summary = True
        elif ordinal >= TOOL_CALL_BASE:
            if text is not None:
                calls.append(text)
        elif ordinal == DISPLAY_KIND_SLOT:
            cells["display_kind"] = text
        elif ordinal == ROLE_SLOT:
            cells["role"] = text
        elif ordinal == TOOL_FIELDS_SLOT:
            try:
                fields = json.loads(text or "{}")
            except ValueError:
                continue
            if isinstance(fields, dict):
                cells.update((k, v) for k, v in fields.items() if k in _DOC_CELLS)
        elif ordinal == RAW_TOOL_CALLS_SLOT:
            raw_calls = text
    if calls:
        cells["tool_calls"] = "[" + ", ".join(calls) + "]"
    elif raw_calls is not None:
        cells["tool_calls"] = raw_calls
    try:
        shown = json.loads(metadata) if metadata else None
    except ValueError:
        shown = None
    model_only = isinstance(shown, dict) and bool(shown.get(MODEL_ONLY_DISPLAY_METADATA_KEY))
    ungrouped = (kind == "compaction" or summary or INFLIGHT_TASK_RESTATEMENT in (metadata or "")
                 or (isinstance(column, str) and _FRAME_LEAD in column[:_FRAME_SCAN]))
    return cells, column, model_only, ungrouped


def _part(row: Any) -> Part:
    return part_of(row[14:24])


def _ordinal(part: Part) -> int:
    return part.ordinal


def read_docs(conn: Any, ids: Iterable[int], *, hits: Iterable[int] = (), span: Optional[tuple[int, int]] = None,
              facts: Optional[Iterable[int]] = None) -> dict[int, Doc]:
    """The documents of ``ids`` and of the ids in ``span`` (``(lo, hi]``, a feeder batch's own range) that are
    presenting entries still stored, or ``prune_rewrite`` edits of one (their twins), by id; ``hits`` (among them) also
    read their session's model (a search page's hits). Only the documents ``facts`` names read their session's facts
    (``source``, ``session_started``, trigram eligibility; every document when None): a page's context rows need
    none."""
    wanted = sorted({int(i) for i in ids})
    lo, hi = (int(span[0]), int(span[1])) if span is not None else (0, 0)
    if not wanted and hi <= lo:
        return {}
    meta: dict[int, Any] = {}
    base: dict[int, list[Part]] = {}
    edits: dict[int, dict[int, list[Part]]] = {}
    params = {"ids": json.dumps(wanted), "hits": json.dumps(sorted({int(i) for i in hits})), "lo": lo, "hi": hi,
              "facts": None if facts is None else json.dumps(sorted({int(i) for i in facts}))}
    for row in conn.execute(_READ, params).fetchall():
        if row[0] == "m":
            meta[row[1]] = row
        elif row[0] == "p":
            base.setdefault(row[1], []).append(_part(row))
        else:
            edits.setdefault(row[1], {}).setdefault(row[2], []).append(_part(row))
    out: dict[int, Doc] = {}
    for doc_id, row in meta.items():
        # A carried original's live-carry edit paints its live copy's cells for displays; the original's own document
        # keeps its stored text, as legacy's archived row (the copy is its own document).
        own = {seq: eparts for seq, eparts in edits.get(doc_id, {}).items() if not carries(eparts)}
        parts = (overlay(base.get(doc_id, ()), [eparts for _seq, eparts in sorted(own.items())]) if own
                 else sorted(base.get(doc_id, ()), key=_ordinal))
        cells, column, model_only, ungrouped = _cells(row[6], row[5], parts)
        tri = row[6] != "tool" and row[9] not in TRIGRAM_EXCLUDED_SOURCES and not row[12]
        out[doc_id] = Doc(id=doc_id, session_id=row[4], seq=row[2], kind=row[5], role=row[6], created_at=row[7],
                          cells=cells, content=column, source=row[10], session_started=row[11],
                          model=row[13], trigram_eligible=tri, message_id=row[3], model_only=model_only,
                          ungrouped=ungrouped)
    return out
