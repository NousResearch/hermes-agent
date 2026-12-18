"""Committed conversation events a workflow stage may receive.

Events are rows already saved in THIS conversation's transcript (its own session and the sessions it was
compressed or branched from) in the calling profile's ``state.db``. A stage names them by row id; the child
gets the saved text, secret-redacted and byte-capped, never a model's restatement of it. An id from any other
conversation or profile is refused.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Optional

from agent.redact import redact_sensitive_text
from persistence.conversation.messages import TranscriptRead, TranscriptView
from persistence_assembly import open_persistence_reader, profile_scope

from .plan import EventRef, PlanError

EVENT_MAX_BYTES = 4000
TOTAL_MAX_BYTES = 24000
# A listing pages back through the conversation PAGE_ROWS rows at a time, at most SCAN_MAX_ROWS rows, reading
# tool output only up to PREVIEW_CHARS (sliced inside storage). Selected ids are fetched one row each, any age.
SCAN_MAX_ROWS = 2000
PAGE_ROWS = 200
PREVIEW_CHARS = 2 * EVENT_MAX_BYTES
# A preview cut before the fields that say whether a tool call failed is classified from its full row; at most
# this many such rows per listing, after which the listing stops early (``more: true``).
FULL_CLASSIFY_MAX = 16
KINDS = ("tool_error", "tool_result", "user", "assistant")
# The kinds a row of each role can be listed as.
_ROLE_KINDS = {"tool": {"tool_error", "tool_result"}, "user": {"user"}, "assistant": {"assistant"}}


def _outer_failure(body: dict[str, Any]) -> bool:
    exit_code = body.get("exit_code")
    return bool(body.get("error")) or body.get("success") is False or (type(exit_code) is int and exit_code != 0)


def _is_failure(content: str) -> bool:
    try:
        body = json.loads(content)
    except (TypeError, ValueError):
        return content.lstrip().lower().startswith(("error", "blocked"))
    return isinstance(body, dict) and _outer_failure(body)


def _outer_fields(head: str) -> Optional[dict[str, Any]]:
    """The top-level ``error``/``success``/``exit_code`` members that are complete in *head*, the start of a
    JSON object cut short (``None`` when it is not one). Members nested inside other values are never read."""
    decoder, out = json.JSONDecoder(), {}

    def skip(i: int, chars: str = " \t\r\n") -> int:
        while i < len(head) and head[i] in chars:
            i += 1
        return i

    i = skip(0)
    if head[i:i + 1] != "{":
        return None
    i += 1
    while True:
        try:
            key, i = decoder.raw_decode(head, skip(i, " \t\r\n,"))
            i = skip(i)
            if not isinstance(key, str) or head[i:i + 1] != ":":
                return out
            value, i = decoder.raw_decode(head, skip(i + 1))
        except ValueError:
            return out  # the cut: the members after it are unknown
        if key in ("error", "success", "exit_code"):
            out[key] = value


def _kind(row: dict[str, Any]) -> Optional[str]:
    role = row.get("role")
    if role == "tool":
        return "tool_error" if _is_failure(str(row.get("content") or "")) else "tool_result"
    return role if role in ("user", "assistant") and row.get("content") else None


def _cap(text: str, limit: int) -> str:
    raw = text.encode()
    if len(raw) <= limit:
        return text
    return raw[: limit - 40].decode(errors="ignore") + f"\n[... {len(raw) - limit + 40} bytes cut]"


def _need_session(session_id: Optional[str]) -> str:
    if not session_id:
        raise PlanError("committed events need a saved conversation; this session has none.")
    return session_id


def _store():
    # The calling profile's store only: another profile's rows are never reachable from here.
    return open_persistence_reader(profile_scope().profile_dir)


def _ref(row: dict[str, Any], kind: str) -> EventRef:
    text = _cap(redact_sensitive_text(str(row.get("content") or ""), force=True), EVENT_MAX_BYTES)
    return EventRef(int(row["id"]), kind, row.get("tool_name") or None, hashlib.sha256(text.encode()).hexdigest(), text)


def _preview_kind(store: Any, session_id: str, row: dict[str, Any], budget: list[int]) -> Optional[str]:
    """Kind of a previewed row. A tool preview cut short is a failure when its head already says so; otherwise
    its full row decides (``budget`` counts those reads; ``None`` with the budget spent means stop)."""
    if row.get("role") != "tool" or not row.get("content_truncated"):
        return _kind(row)
    outer = _outer_fields(str(row.get("content") or ""))
    if outer is None:  # not a JSON object: its start alone decides, and the preview holds it
        return _kind(row)
    if _outer_failure(outer):
        return "tool_error"
    if budget[0] <= 0:
        return None
    budget[0] -= 1
    full = store.messages.read_display_message(session_id, int(row["id"]), include_lineage=True)
    return _kind(full.as_wire_row()) if full is not None else "tool_result"


def _newest_rows(store: Any, session_id: str):
    """Previewed DISPLAY rows of this conversation, newest first, paged back at most SCAN_MAX_ROWS rows; rows
    compression archived stay, rewound rows do not. Yields ``None`` last when older rows were left unread."""
    scanned, cursor = 0, None
    while scanned < SCAN_MAX_ROWS:
        page = store.messages.read_transcript_page(session_id, TranscriptRead(
            view=TranscriptView.DISPLAY, include_lineage=True, latest=True, before_cursor=cursor,
            limit=min(PAGE_ROWS, SCAN_MAX_ROWS - scanned), tool_preview_chars=PREVIEW_CHARS))
        scanned += len(page.rows)
        for item in reversed(page.rows):
            yield item.as_wire_row()
        if not page.has_more or page.next_cursor is None:
            return
        cursor = page.next_cursor
    yield None


def list_events(session_id: Optional[str], *, kinds: Iterable[str] = (), tools: Iterable[str] = (),
                after_id: Optional[int] = None, last: int = 20) -> dict[str, Any]:
    """Newest *last* committed events of this conversation matching the filters, with redacted previews, oldest
    first. ``more`` is true when the listing stopped before reaching the start (or *after_id*)."""
    sid = _need_session(session_id)
    wanted_kinds, wanted_tools = set(kinds) or set(KINDS), set(tools)
    unknown = wanted_kinds - set(KINDS)
    if unknown:
        raise PlanError(f"unknown event kind(s) {', '.join(sorted(unknown))}; use {', '.join(KINDS)}.")
    want, found, more, budget = max(1, min(last, 100)), [], False, [FULL_CLASSIFY_MAX]
    with _store() as store:
        for row in _newest_rows(store, sid):
            if row is None or len(found) >= want:
                more = True
                break
            if after_id is not None and int(row["id"]) <= after_id:
                break
            if wanted_tools and row.get("tool_name") not in wanted_tools:
                continue
            if not _ROLE_KINDS.get(row.get("role"), set()) & wanted_kinds:
                continue  # never classified: a long tool row cannot use up the budget of a prompt search
            kind = _preview_kind(store, sid, row, budget)
            if kind is None and row.get("role") == "tool":
                more = True
                break
            if kind in wanted_kinds:
                text = _cap(redact_sensitive_text(str(row.get("content") or ""), force=True), EVENT_MAX_BYTES)
                found.append({"id": int(row["id"]), "kind": kind, "tool": row.get("tool_name") or None,
                              "bytes": len(text.encode()), "preview": text[:240]})
    return {"events": found[::-1], "more": more}


def resolver(session_id: Optional[str]):
    """The ``compile_plan`` event resolver for this conversation. Each selected id is fetched on its own, with its
    full saved text, through the store's display-row read scoped to this conversation's lineage: an id that is
    rewound, model-only, or owned by another session or profile is refused, whatever its age."""

    def resolve(ids: list[int]) -> list[EventRef]:
        sid = _need_session(session_id)
        rows: dict[int, tuple[dict[str, Any], str]] = {}
        with _store() as store:
            for i in ids:
                found = store.messages.read_display_message(sid, i, include_lineage=True)
                row = found.as_wire_row() if found is not None else None
                kind = _kind(row) if row is not None else None
                if row is not None and kind is not None:
                    rows[i] = (row, kind)
        foreign = [i for i in ids if i not in rows]
        if foreign:
            raise PlanError(f"event(s) {', '.join(map(str, foreign))} are not committed events of this conversation "
                            "(another session or profile, rewound, or not saved yet); list them with action='events'.")
        refs = [_ref(*rows[i]) for i in ids]
        total = sum(len(r.text.encode()) for r in refs)
        if total > TOTAL_MAX_BYTES:
            raise PlanError(f"selected events are {total} bytes after redaction; at most {TOTAL_MAX_BYTES} per stage.")
        return refs

    return resolve
