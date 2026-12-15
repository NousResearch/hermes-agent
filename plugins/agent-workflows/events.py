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
# Newest rows a lookup reads: listing and id resolution page back this far, never the whole conversation.
SCAN_MAX_ROWS = 2000
KINDS = ("tool_error", "tool_result", "user", "assistant")


def _is_failure(content: str) -> bool:
    try:
        body = json.loads(content)
    except (TypeError, ValueError):
        return content.lstrip().lower().startswith(("error", "blocked"))
    if not isinstance(body, dict):
        return False
    exit_code = body.get("exit_code")
    return bool(body.get("error")) or body.get("success") is False or (type(exit_code) is int and exit_code != 0)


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


def _rows(session_id: Optional[str]) -> list[dict[str, Any]]:
    if not session_id:
        raise PlanError("committed events need a saved conversation; this session has none.")
    # The calling profile's store only: another profile's rows are never reachable from here.
    # DISPLAY: the saved transcript including rows compression archived (so an id stays selectable after the
    # conversation compacts), without rewound rows; only the newest SCAN_MAX_ROWS.
    with open_persistence_reader(profile_scope().profile_dir) as store:
        rows = store.messages.read_transcript(session_id, TranscriptRead(
            view=TranscriptView.DISPLAY, include_lineage=True, latest=True, limit=SCAN_MAX_ROWS))
        return [row.as_wire_row() for row in rows]


def _ref(row: dict[str, Any], kind: str) -> EventRef:
    text = _cap(redact_sensitive_text(str(row.get("content") or ""), force=True), EVENT_MAX_BYTES)
    return EventRef(int(row["id"]), kind, row.get("tool_name") or None, hashlib.sha256(text.encode()).hexdigest(), text)


def list_events(session_id: Optional[str], *, kinds: Iterable[str] = (), tools: Iterable[str] = (),
                after_id: Optional[int] = None, last: int = 20) -> list[dict[str, Any]]:
    """Newest *last* committed events of this conversation matching the filters, with redacted previews."""
    wanted_kinds, wanted_tools = set(kinds) or set(KINDS), set(tools)
    unknown = wanted_kinds - set(KINDS)
    if unknown:
        raise PlanError(f"unknown event kind(s) {', '.join(sorted(unknown))}; use {', '.join(KINDS)}.")
    matches = []
    for row in _rows(session_id):
        kind = _kind(row)
        if kind not in wanted_kinds or (wanted_tools and row.get("tool_name") not in wanted_tools):
            continue
        if after_id is not None and int(row["id"]) <= after_id:
            continue
        matches.append((row, kind))
    out = []
    for row, kind in matches[-max(1, min(last, 100)):]:
        ref = _ref(row, kind)
        out.append({"id": ref.id, "kind": kind, "tool": ref.tool, "bytes": len(ref.text.encode()),
                    "preview": ref.text[:240]})
    return out


def resolver(session_id: Optional[str]):
    """The ``compile_plan`` event resolver for this conversation: ids not in its committed transcript fail."""
    cache: dict[int, tuple[dict[str, Any], str]] = {}

    def resolve(ids: list[int]) -> list[EventRef]:
        if not cache:
            for row in _rows(session_id):
                kind = _kind(row)
                if kind is not None:
                    cache[int(row["id"])] = (row, kind)
        foreign = [i for i in ids if i not in cache]
        if foreign:
            raise PlanError(f"event(s) {', '.join(map(str, foreign))} are not committed events of this conversation "
                            "(another session or profile, or not saved yet); list them with action='events'.")
        refs = [_ref(*cache[i]) for i in ids]
        total = sum(len(r.text.encode()) for r in refs)
        if total > TOTAL_MAX_BYTES:
            raise PlanError(f"selected events are {total} bytes after redaction; at most {TOTAL_MAX_BYTES} per stage.")
        return refs

    return resolve
