"""Transcript reads: ``read_transcript``, ``read_transcript_page``, the prompt timeline
and prompt pages, and ``read_display_message``.

A page is one statement (``_messages_rows.load_page``): the rows of one keyset page of the session's log in seq
order, with their edits, covers and reactions. A ``latest`` read walks back from the newest row; a ``before_cursor``
read walks back from the cursor's position. On a single-session read a cursor's position is the seq of the page's
oldest row (seqs are never reused, so a cursor survives compaction, rewinds and deletions); on a lineage read
(``include_lineage``) it is the row's durable id. ``tool_preview_chars`` slices long generic tool results in Python
from the page's rows (a spilled body is read only as its inline preview and its lengths unless it must be shown
whole, which costs one payload read).
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterator, Optional, Sequence

from persistence import MessageId, RowVisibility
from persistence.conversation.messages import (
    GENERIC_LARGE_TEXT_TOOL_NAMES, TOOL_PREVIEW_ENVELOPE_FAMILIES, WHOLE_CARD_TOOL_NAMES, PromptPage, SessionTimeline,
    TimelineEntry, TranscriptCursor, TranscriptPage, TranscriptRead, TranscriptRow, TranscriptView,
)
from session_rules.turns import (
    HOOK_WAKE_PREFIX, STEER_DISPLAY_KIND, describe_skill_invocation, project_compaction_message_for_display,
    steer_display_text, user_originated_turn_view,
)
from session_rules.typed_ask import typed_ask_view

from .. import sql_registry
from ._messages_joins import mark_live_replies
from ._messages_reads import continuation_chain, copy_spans, count_view, display_chain, message_session
from ._messages_rows import (
    NO_LIMIT, SEQ_MAX, Row, carried_to, load_ids, load_page, load_seqs, on_display, twin_positions,
)
from ._messages_wire import transcript_row
from ._parts import CONTENT_SLOT, PREVIEW_CHARS
from ._payloads import fetch_bodies

__all__ = [
    "fetch_bodies", "is_plain_tool_output", "later_prompts", "read_display_message", "read_page", "read_prompt_page", "read_rows",
    "read_timeline", "recall_rows", "recall_walk",
]

_ENTRY_SEQ = sql_registry.declare(
    "messages.page.after_seq", "user read",
    "SELECT seq FROM messages WHERE id = ?2 AND session_id = ?1",
)

# The uid of each live copy a display page's carried originals name (their live-carry markers): a display read reports
# the message as the live copy's uid, as legacy shows the replay itself in the slot (main c643c534b46, 4ff2f59bca6: a
# uid-less exact replay keeps its own minted uid). Read only for a page that holds a carried original.
_LIVE_UIDS = sql_registry.declare(
    "messages.display.live_uids", "user read",
    "SELECT c.id, c.legacy_uid FROM json_each(?1) j CROSS JOIN messages c ON c.id = j.value",
    reason="the live copies a display page's carried originals name (a JSON array bounded by the page), each a "
           "rowid seek",
    expect="SEARCH c USING INTEGER PRIMARY KEY (rowid=?)",
)


def live_uids(conn: Any, rows: Sequence[Row]) -> None:
    """Give each carried original among ``rows`` (as a display read shows them) its live copy's uid."""
    marked = {row.id: copy for row in rows if (copy := carried_to(row.parts)) is not None}
    if not marked:
        return
    found = dict(conn.execute(_LIVE_UIDS, (json.dumps(sorted(set(marked.values()))),)).fetchall())
    for row in rows:
        uid = found.get(marked.get(row.id, 0))
        if uid:
            row.cells["message_uid"] = uid


_VIEW = {TranscriptView.ACTIVE: "active", TranscriptView.DISPLAY: "display", TranscriptView.ALL: "all"}
_MSG_KINDS = frozenset({"message", "observation", "compaction"})
_DELIVERY = re.compile(r"-p .*chat.*-q.*Message from", re.DOTALL)


# ------------------------------------------------------------------ tool previews

def _scalar(value: Any, cap: int) -> Any:
    if isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value[:cap]
    return None


def _envelope(tool_name: str, text: str, limit: int) -> Optional[str]:
    """The in-place slice of a known JSON tool envelope (``TOOL_PREVIEW_ENVELOPE_FAMILIES``), None when ``text`` is no
    envelope of its family."""
    for names, body_keys, scalar_keys in TOOL_PREVIEW_ENVELOPE_FAMILIES:
        if tool_name not in names:
            continue
        if not text.lstrip().startswith("{"):
            return None
        try:
            obj = json.loads(text)
        except ValueError:
            return None
        if not isinstance(obj, dict):
            return None
        if not any(isinstance(obj.get(k), str) for k in body_keys):
            return text[:limit]
        out: dict[str, Any] = {}
        for key in body_keys:
            value = obj.get(key)
            if isinstance(value, str):
                cap = limit
                other = {"stdout": "stderr", "stderr": "stdout"}.get(key)
                if other and isinstance(obj.get(other), str):
                    cap = max(limit // 2, 1)
                out[key] = value[:cap]
        error = _scalar(obj.get("error"), limit)
        if error is not None:
            out["error"] = error
        for key in scalar_keys:
            value = _scalar(obj.get(key), 256)
            if value is not None:
                out[key] = value
        return json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    return None


def _is_envelope(row: Row) -> bool:
    name = row.cells.get("tool_name") or ""
    return any(name in names for names, _bodies, _scalars in TOOL_PREVIEW_ENVELOPE_FAMILIES)


def _issuing_call_delivers(rows: Sequence[Row], at: int) -> bool:
    """Whether the nearest earlier assistant row issued this terminal result with an agent-delivery command."""
    call_id = rows[at].cells.get("tool_call_id")
    for row in reversed(rows[:at]):
        if row.role == "assistant":
            calls = row.cells.get("tool_calls") or ""
            if not _DELIVERY.search(calls):
                return False
            try:
                parsed = json.loads(calls)
            except ValueError:
                return False
            ids = {part for part in str(call_id).split("|")} | {str(call_id)}
            for call in parsed if isinstance(parsed, list) else ():
                if not isinstance(call, dict):
                    continue
                named = {str(call.get(k)) for k in ("call_id", "id", "response_item_id") if call.get(k)}
                named |= {half for v in list(named) for half in v.split("|")}
                if named & ids and _DELIVERY.search(json.dumps(call)):
                    return True
            return False
    return False


def _media_follows(rows: Sequence[Row], at: int) -> bool:
    for row in rows[at + 1:]:
        if row.role == "user":
            return False
        content = row.cells.get("content")
        if row.role == "assistant" and isinstance(content, str) and "MEDIA:" in content:
            return True
    return False


def _previewable(rows: Sequence[Row], at: int, limit: int, whole: frozenset[str]) -> bool:
    """Whether the row at ``at`` is a long generic tool result a preview slices (the legacy eligibility rule)."""
    row = rows[at]
    cells = row.cells
    content = cells.get("content")
    if row.role != "tool" or not isinstance(content, str) or cells.get("_content_format") != "plain":
        return False
    length = row.content_chars if row.content_spilled and row.content_chars is not None else len(content)
    name = cells.get("tool_name") or ""
    if length <= limit or not name or name in whole or "MEDIA:" in content:
        return False
    if name == "terminal" and cells.get("tool_call_id") and _issuing_call_delivers(rows, at):
        return False
    if name not in GENERIC_LARGE_TEXT_TOOL_NAMES and _media_follows(rows, at):
        return False
    return True


def present(conn: Any, rows: list[Row], *, preview: Optional[int],
            extra_whole: frozenset[str] = frozenset()) -> list[TranscriptRow]:
    """``rows`` as served: previewed tool results sliced, every other spilled body read whole (one payload read when
    any is needed)."""
    whole = WHOLE_CARD_TOOL_NAMES | frozenset(extra_whole)
    sliced = [preview is not None and _previewable(rows, i, preview, whole) for i in range(len(rows))]
    needed: set[str] = set()
    for row, cut in zip(rows, sliced):
        # A cut body is read whole only when the preview reaches past its inline prefix or parses an envelope.
        inline_enough = cut and preview is not None and preview < PREVIEW_CHARS and not _is_envelope(row)
        needed |= row.missing_bodies(skip_content=inline_enough)
    if needed:
        bodies = fetch_bodies(conn, needed)
        for row in rows:
            row.refill(bodies)
    out = []
    for row, cut in zip(rows, sliced):
        if not cut:
            out.append(transcript_row(row))
            continue
        text = row.cells["content"]
        if not row.content_spilled:
            row.content_bytes, row.content_chars = len(text.encode("utf-8")), len(text)
        sliced_text = _envelope(row.cells.get("tool_name") or "", text, preview) if preview else None
        out.append(transcript_row(row, content=sliced_text if sliced_text is not None else text[:preview],
                                  truncated=True))
    return out


# ------------------------------------------------------------------ pages

def _resume_chain(conn: Any, session_id: str, *, display: bool = True) -> tuple[str, list[str]]:
    """The session and its resume lineage (its continuation ancestors and itself, oldest first); with ``display`` as a
    read that only shows messages walks it, across an overflow reset too."""
    return session_id, (display_chain if display else continuation_chain)(conn, session_id)


def _check_cursor(cursor: TranscriptCursor, names: Sequence[str]) -> None:
    if not cursor.matches_lineage(list(names)):
        raise ValueError("transcript cursor belongs to another session")


def _after_seq(conn: Any, session_id: str, after_id: int) -> int:
    row = conn.execute(_ENTRY_SEQ, (session_id, int(after_id))).fetchone()
    return int(row[0]) if row else 0


def _cursor_args(cursor: Optional[TranscriptCursor]) -> dict[str, int]:
    """A cursor as page bounds: its durable row (``_messages_rows._BOUND``), with its position as the id bound when
    that row is gone."""
    if cursor is None:
        return {}
    return {"cursor_id": int(cursor.durable_id), "cursor_pos": int(cursor.position)}


def _next_cursor(request: TranscriptRead, oldest: Row, root: str) -> TranscriptCursor:
    return TranscriptCursor.for_lineage(position=oldest.id, durable_id=MessageId(oldest.id), view=request.view,
                                        lineage_root=root)


def _served(conn: Any, rows: list[Row], request: TranscriptRead, view: str) -> list[TranscriptRow]:
    if view == "display":
        live_uids(conn, rows)
        mark_live_replies(conn, rows)
    return present(conn, rows, preview=request.tool_preview_chars, extra_whole=request.extra_whole_tool_names)


def load_items(conn: Any, session_id: str, *, view: str, latest: bool = False, after: int = 0, limit: int = NO_LIMIT,
               offset: int = 0, full: bool = True, cursor_id: int = 0, cursor_pos: int = SEQ_MAX) -> list[Row]:
    """``load_page``'s rows as a page serves them. An ALL read also shows each prune rewrite's archived twin at the
    rewrite's own position (``twin_positions``), and its ``limit`` and ``offset`` count twins as rows, as legacy pages
    its stored rows: the twins inside the page's span are placed (their target rows read by seq when the page does
    not hold them) before the page is cut, so a page never holds more than ``limit`` rows and a twin whose target
    sits on an earlier page still shows on its own. With ``T`` twins in range, an offset page reads its entries from
    ``offset - T`` (at most ``T`` twins precede them) and ``limit + T`` of them, never the skipped prefix. The reads
    after the first need the caller's read snapshot (``twin_snapshot``)."""
    offset = max(0, int(offset))                       # a negative offset reads as none, as SQLite's OFFSET does
    rows, covers = load_page(conn, session_id, view=view, latest=latest, after=after, limit=limit, offset=offset,
                             full=full, cursor_id=cursor_id, cursor_pos=cursor_pos, twins=view == "all")
    twins = twin_positions(covers) if view == "all" else []
    if not twins:
        for row in rows:
            row.twins = []
        return rows
    upper = SEQ_MAX
    if cursor_id:
        found = conn.execute(_ENTRY_SEQ, (session_id, int(cursor_id))).fetchone()
        upper = int(found[0]) if found else SEQ_MAX
    in_range = [(eseq, owner) for eseq, owner in twins if after < eseq < upper]
    skipped = max(0, offset - len(in_range))           # entries certainly before the page
    want = limit
    if offset:
        want = NO_LIMIT if limit < 0 else limit + len(in_range)
        rows = load_page(conn, session_id, view=view, latest=latest, after=after, limit=want, offset=skipped,
                         full=full, cursor_id=cursor_id, cursor_pos=cursor_pos)[0]
    truncated = want >= 0 and len(rows) >= want
    if rows:
        near = rows[-1].seq if latest else rows[0].seq     # the loaded edge next to the skipped entries
        far = rows[0].seq if latest else rows[-1].seq
    if not rows:
        placed, before = ([] if skipped else in_range), 0
    elif latest:
        placed = [t for t in in_range if (not skipped or t[0] < near) and (not truncated or t[0] > far)]
        before = sum(1 for eseq, _o in in_range if eseq > near) if skipped else 0
    else:
        placed = [t for t in in_range if (not skipped or t[0] > near) and (not truncated or t[0] < far)]
        before = sum(1 for eseq, _o in in_range if eseq < near) if skipped else 0
    by_seq = {row.seq: row for row in rows}
    missing = sorted({owner for _eseq, owner in placed if owner not in by_seq})
    owners = dict(by_seq)
    if missing:
        owners.update((row.seq, row) for row in load_seqs(conn, session_id, missing, full=full))
    shown = []
    for eseq, owner in placed:
        twin = next((t for t in (owners[owner].twins if owner in owners else ()) if t.seq == eseq), None)
        if twin is not None and not (cursor_id and upper == SEQ_MAX and twin.id >= cursor_pos):
            shown.append(twin)
    for row in owners.values():
        row.twins = []
    items = sorted([*rows, *shown], key=lambda row: row.seq)
    start = offset - skipped - before                  # the page's first item within ``items``
    if latest:
        end = len(items) - start
        return items[max(0, end - limit) if limit >= 0 else 0:max(0, end)]
    return items[start:] if limit < 0 else items[start:start + limit]


def twin_snapshot(request: TranscriptRead) -> bool:
    """Whether a page read needs one read snapshot across its statements: a lineage read, or an ALL read (whose twin
    placement can read the session again after the page statement)."""
    return bool(request.include_lineage) or request.view is TranscriptView.ALL


_KEPT_TOOL_NAMES = frozenset({"", *WHOLE_CARD_TOOL_NAMES})


def is_plain_tool_output(row: Row) -> bool:
    """``TranscriptRead.omit_tool_outputs``: a tool result no card consumes."""
    return row.role == "tool" and (row.cells.get("tool_name") or "") not in _KEPT_TOOL_NAMES


def read_page(conn: Any, session_id: str, request: TranscriptRead) -> TranscriptPage:
    """See ``MessageRepository.read_transcript_page``."""
    view = _VIEW[request.view]
    if request.limit == 0:
        return TranscriptPage(rows=(), has_more=False, next_cursor=None)
    if request.include_lineage:
        return _lineage_page(conn, session_id, request, view)
    cursor = request.before_cursor
    if cursor is not None:
        _check_cursor(cursor, [session_id])
    after = _after_seq(conn, session_id, int(request.after_id)) if request.after_id is not None else 0
    if request.omit_tool_outputs:
        rows = [r for r in load_items(conn, session_id, view=view, latest=request.latest, after=after, limit=NO_LIMIT,
                                      offset=0, full=request.tool_preview_chars is None, **_cursor_args(cursor))
                if not is_plain_tool_output(r)]
        off = 0 if cursor is not None else int(request.offset)
        if request.latest:
            end = max(0, len(rows) - off)
            start = 0 if request.limit is None else max(0, end - int(request.limit))
            rows, has_more = rows[start:end], start > 0
        else:
            has_more = request.limit is not None and (off + int(request.limit)) < len(rows)
            rows = rows[off:] if request.limit is None else rows[off:off + int(request.limit)]
    else:
        limit = NO_LIMIT if request.limit is None else int(request.limit) + 1
        rows = load_items(conn, session_id, view=view, latest=request.latest, after=after, limit=limit,
                          offset=int(request.offset), full=request.tool_preview_chars is None, **_cursor_args(cursor))
        has_more = request.limit is not None and len(rows) > int(request.limit)
        if has_more:
            rows = rows[1:] if request.latest else rows[:-1]
    next_cursor = _next_cursor(request, rows[0], rows[0].session_id) if request.latest and has_more and rows else None
    return TranscriptPage(rows=tuple(_served(conn, rows, request, view)), has_more=has_more, next_cursor=next_cursor)


def _lineage_page(conn: Any, session_id: str, request: TranscriptRead, view: str) -> TranscriptPage:
    """A page over the resume lineage, its segments read in order (newest first for a ``latest`` page) and each only
    as far as the page needs; a cursor bounds the segment holding its row and drops the newer ones."""
    resolved, chain = _resume_chain(conn, session_id, display=view == "display")
    cursor = request.before_cursor
    bounds: dict[str, dict[str, int]] = {}
    segments = list(chain)
    if cursor is not None:
        _check_cursor(cursor, [session_id, resolved, *chain])
        owner = message_session(conn, int(cursor.durable_id))
        if owner in segments:
            segments = segments[:segments.index(owner) + 1]
            bounds[owner] = _cursor_args(cursor)
        else:                                     # the cursor's row is gone: every segment is bounded by its id
            bounds = {sid: {"cursor_id": int(cursor.durable_id), "cursor_pos": int(cursor.position)}
                      for sid in segments}
    # Rows the offset skips (a cursor page takes none) are counted on the index, never read.
    skip = 0 if cursor is not None else int(request.offset)
    want = None if request.limit is None else int(request.limit) + 1
    full = request.tool_preview_chars is None
    rows: list[Row] = []
    if request.omit_tool_outputs:
        for sid in (reversed(segments) if request.latest else segments):
            bound = bounds.get(sid, {})
            got = [r for r in load_items(conn, sid, view=view, latest=request.latest, limit=NO_LIMIT, offset=0,
                                         full=full, **bound) if not is_plain_tool_output(r)]
            rows = got + rows if request.latest else rows + got
            if want is not None and len(rows) >= skip + want:
                break
        if request.latest:
            end = max(0, len(rows) - skip)
            start = 0 if request.limit is None else max(0, end - int(request.limit))
            page, has_more = rows[start:end], start > 0
        else:
            has_more = request.limit is not None and (skip + int(request.limit)) < len(rows)
            page = rows[skip:] if request.limit is None else rows[skip:skip + int(request.limit)]
        next_cursor = _next_cursor(request, page[0], chain[0]) if request.latest and has_more and page else None
        return TranscriptPage(rows=tuple(_served(conn, page, request, view)), has_more=has_more,
                              next_cursor=next_cursor)
    for sid in (reversed(segments) if request.latest else segments):
        bound = bounds.get(sid, {})
        if skip > 0:
            held = count_view(conn, sid, view=view, cap=skip + 1)
            if view == "all":                    # an ALL offset counts the segment's prune twins as rows
                held += len(twin_positions(load_page(conn, sid, view=view, limit=0, twins=True)[1]))
            if held <= skip:
                skip -= held
                continue
        need = NO_LIMIT if want is None else want - len(rows)
        got = load_items(conn, sid, view=view, latest=request.latest, limit=need, offset=skip, full=full, **bound)
        skip = 0
        rows = got + rows if request.latest else rows + got
        if want is not None and len(rows) >= want:
            break
    if request.latest:
        start = 0 if request.limit is None else max(0, len(rows) - int(request.limit))
        page, has_more = rows[start:], start > 0
    else:
        page = rows if request.limit is None else rows[:int(request.limit)]
        has_more = request.limit is not None and len(rows) > int(request.limit)
    next_cursor = _next_cursor(request, page[0], chain[0]) if request.latest and has_more and page else None
    return TranscriptPage(rows=tuple(_served(conn, page, request, view)), has_more=has_more, next_cursor=next_cursor)


def read_rows(conn: Any, session_id: str, request: TranscriptRead) -> tuple[TranscriptRow, ...]:
    """See ``MessageRepository.read_transcript``."""
    return read_page(conn, session_id, request).rows


# ------------------------------------------------------------------ prompts

_SYNTHETIC_PROMPT = re.compile(
    r"^\s*(?:\[IMPORTANT: Background process |" + re.escape(HOOK_WAKE_PREFIX) + r"|"
    r"\[ASYNC (?:DELEGATION )?(?:BATCH )?COMPLETE\b|"
    r"A background fan-out of \d+ subagent\(s\) you dispatched earlier has finished\.|"
    r"A background subagent you dispatched earlier has finished\.)",
    re.IGNORECASE,
)


def prompt_text(row: Row, *, sidecar: bool = False, typed: bool = False) -> str:
    """What the user wrote in a stored user row, ``""`` when it is no human prompt (legacy ``timeline._prompt_text``,
    main f539b361289). ``sidecar``: also read the words of a steer row that holds them only in its ``api_content``.
    ``typed``: an image turn's ask as typed, for a preview."""
    cells = row.cells
    if row.role != "user":
        return ""
    display_kind = cells.get("display_kind")
    message = project_compaction_message_for_display({
        "role": "user", "content": cells["content"], "display_kind": display_kind,
        "_compressed_summary": bool(cells.get("_compressed_summary")), "display_metadata": row.display_metadata(),
    })
    if message is None or user_originated_turn_view(message) is None:
        return ""
    content = message.get("content")
    if display_kind == STEER_DISPLAY_KIND:               # the user's words, not the marker wrapping them
        content = steer_display_text({"content": content, "api_content": cells.get("api_content") if sidecar else None})
    elif typed:
        content = (typed_ask_view(message) or message).get("content")
    if isinstance(content, list):
        content = " ".join(part if isinstance(part, str) else part.get("text", "")
                           for part in content if isinstance(part, (str, dict)))
    if not isinstance(content, str) or not content.strip() or _SYNTHETIC_PROMPT.match(" ".join(content.split())):
        return ""
    return content


def prompt_preview(row: Row) -> str:
    """The timeline preview of a user row, ``""`` when it is no human prompt."""
    text = " ".join(prompt_text(row, typed=True).split())
    return text if len(text) <= 120 else text[:119].rstrip() + "\u2026"


# ------------------------------------------------------------------ recall

def _uid(row: Row) -> str:
    return row.entry.get("legacy_uid") or ""


def recall_rows(conn: Any, session_id: str, rows: Sequence[Row]) -> list[Row]:
    """The rows among ``rows`` (one session's, read off the ALL view) that a recall read shows (``exclude_rewound``,
    main 7b721b69c69, 40d4bd5a786, 3a507a1971a): a live row, and a row whose message's newest stored copy (same uid)
    is not undone, so an original compaction replaced with a later copy stays and every copy of an undone message
    goes; a row without a uid by its own visibility. The newest copies are read only for the non-live rows' uids."""
    uids = {uid for row in rows if row.visibility is not RowVisibility.ACTIVE and (uid := _uid(row))}
    newest: dict[str, RowVisibility] = {}
    if uids:
        spans = copy_spans(conn, session_id, sorted(uids))
        known = {row.seq: row.visibility for row in rows}
        missing = [hi for _lo, hi in spans.values() if hi not in known]
        if missing:
            known.update((row.seq, row.visibility) for row in load_seqs(conn, session_id, missing, full=False))
        newest = {uid: known[hi] for uid, (_lo, hi) in spans.items() if hi in known}
    return [row for row in rows if row.visibility is RowVisibility.ACTIVE
            or newest.get(_uid(row), row.visibility) is not RowVisibility.REWOUND]


def recall_walk(conn: Any, session_id: str, *, back: bool, seq: int, first: int, batch: int = 64) -> Iterator[Row]:
    """The rows a recall read shows below seq ``seq`` newest first (``back``), else above it oldest first, a page at a
    time: a first page of ``first`` rows, each next twice the last, up to ``batch`` (``walk_back``'s paging)."""
    size = max(1, min(int(first), batch))
    while True:
        rows = (load_page(conn, session_id, view="all", latest=True, before=seq, limit=size) if back
                else load_page(conn, session_id, view="all", after=seq, limit=size))[0]
        kept = recall_rows(conn, session_id, rows)
        yield from (reversed(kept) if back else kept)
        if len(rows) < size:
            return
        seq = rows[0].seq if back else rows[-1].seq
        size = min(size * 2, batch)


def later_prompts(conn: Any, session_id: str, message_id: int, *, limit: int) -> list[tuple[Row, str]]:
    """See ``MessageRepository.read_later_prompts`` (legacy ``timeline.get_later_prompts``, main f539b361289): the
    session's user rows walked forward from the first copy of ``message_id``'s message, a page at a time; each
    message's first copy places it and its newest copy (whole) is what is returned, with the user's words. Stops at
    ``limit`` prompts."""
    if limit <= 0:
        return []
    anchors = load_ids(conn, session_id, [message_id], full=False)[0]
    if not anchors:
        return []
    uid = _uid(anchors[0])
    after = copy_spans(conn, session_id, [uid])[uid][0] if uid else anchors[0].seq
    found: list[tuple[Row, str]] = []
    size = min(limit + 1, 64)
    while True:
        page = load_page(conn, session_id, view="all", after=after, limit=size, full=False, role="user")[0]
        spans = copy_spans(conn, session_id, sorted({u for row in page if (u := _uid(row))}))
        newest_seqs = [spans[u][1] if (u := _uid(row)) else row.seq for row in page
                       if not _uid(row) or spans[_uid(row)][0] == row.seq]
        newest = {row.seq: row for row in load_seqs(conn, session_id, newest_seqs)} if newest_seqs else {}
        for seq in newest_seqs:
            row = newest.get(seq)
            if row is None or row.role != "user" or row.visibility is RowVisibility.REWOUND:
                continue
            words = prompt_text(row, sidecar=True)
            if words:
                found.append((row, describe_skill_invocation(words, separator=" ") or words))
                if len(found) == limit:
                    return found
        if len(page) < size:
            return found
        after = page[-1].seq
        size = min(size * 2, 64)


def read_timeline(conn: Any, chain: Sequence[str], *, limit: int, after_row_id: int,
                  carried: Optional[tuple[list[Row], dict[int, int]]] = None) -> SessionTimeline:
    """See ``MessageRepository.read_session_timeline``: the shown user rows of the lineage ``chain`` (their inline
    text), the prompts among them counted for the total and paged from the cursor. ``carried`` holds the deduped rows of
    a lineage whose segments carry copies, with each one's first durable row id (its cursor)."""
    if carried is not None:
        users, first_ids = carried
    else:
        users = [row for sid in chain for row in load_page(conn, sid, view="display", full=False, role="user")[0]]
        first_ids = {}
    prompts = [(row, preview) for row in users if (preview := prompt_preview(row))]
    total = len(prompts)
    start = 0
    if after_row_id:
        start = next((i + 1 for i, (row, _p) in enumerate(prompts) if first_ids.get(row.id, row.id) == after_row_id), 0)
    window = prompts[start:start + limit + 1]
    has_more = len(window) > limit
    page = window[:limit]
    entries = tuple(TimelineEntry(row_id=MessageId(row.id), preview=preview, timestamp=float(row.cells["timestamp"]))
                    for row, preview in page)
    last = page[-1][0].id if has_more and page else None
    return SessionTimeline(entries=entries, limit=limit, after_row_id=after_row_id, returned=len(entries), total=total,
                           has_more=has_more, next_cursor=None if last is None else first_ids.get(last, last))


def read_prompt_page(conn: Any, session_id: str, row_id: int, *, limit: int, preview: Optional[int],
                     extra_whole: frozenset[str]) -> Optional[PromptPage]:
    """See ``MessageRepository.read_prompt_page``: the anchor read by id, the page read forward from it across the
    lineage, and the rows before and after it counted on the index."""
    _resolved, chain = _resume_chain(conn, session_id)
    owner = message_session(conn, row_id)
    if owner not in chain:
        return None
    anchors, _covers = load_ids(conn, owner, [row_id])
    if not anchors or anchors[0].visibility is RowVisibility.REWOUND or anchors[0].kind not in _MSG_KINDS:
        return None
    anchor = anchors[0]
    if not prompt_preview(on_display(anchor)):
        return None
    at = chain.index(owner)
    page: list[Row] = []
    for sid in chain[at:]:
        if len(page) >= limit:
            break
        page += load_page(conn, sid, view="display", after=anchor.seq - 1 if sid == owner else 0,
                          limit=limit - len(page), full=preview is None)[0]
    older = sum(count_view(conn, sid, view="display") for sid in chain[:at])
    before = older + count_view(conn, owner, view="display", before=anchor.seq)
    total = older + sum(count_view(conn, sid, view="display") for sid in chain[at:])
    served = present(conn, page, preview=preview, extra_whole=extra_whole)
    return PromptPage(messages=tuple(served), row_id=MessageId(row_id), limit=limit, returned=len(served),
                      offset=before, total=total, has_older=before > 0, has_newer=before + len(served) < total)


def read_display_message(conn: Any, session_id: str, message_id: int, *, include_lineage: bool) -> Optional[TranscriptRow]:
    """See ``MessageRepository.read_display_message``: the row by id in the session (or its lineage), whole, when a
    display read shows it (not rewound, not a model-only row)."""
    if not session_id or type(message_id) is not int or message_id <= 0:
        return None
    _resolved, chain = _resume_chain(conn, session_id) if include_lineage else (session_id, [session_id])
    owner = message_session(conn, message_id)
    if owner not in chain:
        return None
    rows, _covers = load_ids(conn, owner, [message_id])
    if not rows or rows[0].visibility is RowVisibility.REWOUND or _model_only(on_display(rows[0])):
        return None
    shown = on_display(rows[0])
    live_uids(conn, [shown])
    return transcript_row(shown)


def _model_only(row: Row) -> bool:
    """A row whose content part is for the model only (never displayed)."""
    content = next((p for p in row.parts if p.ordinal == CONTENT_SLOT), None)
    return content is not None and content.audience == "model"
