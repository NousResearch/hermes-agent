"""One transcript row as a log entry and its typed parts, and back.

A row is a ``messages`` entry (kind ``message``, or ``observation`` for an observed row; role, time, finish reason,
token count, ``legacy_uid`` = the row's ``message_uid``) plus ``parts`` in fixed ordinal slots. Slots 0 to 7 follow the
migrator's layout (``032 migrate.py PIECES``; display metadata is ordinal 7, kind ``annotation``, format ``json``), so a
migrated row and a written row read the same:

    0 reasoning  1 reasoning_content  2 reasoning_details  3 codex_reasoning_items  4 content  5 api_content
    6 codex_message_items  7 display_metadata  8 display_kind  9 role (outside the four base roles)
    10 platform_message_id  12 tool_call_uids  13 tool_call_uid  14 absorbed_message_uids
    15 tool fields not carried by a tool_result part  16 compressed-summary flag  17 to 19 a ``display`` edit's
    shown row's uid, archived mark and absorbed uids  20 the uid of the join an archived reply is shown in place of
    99 tool_calls text that is no array
    100+i one tool_call part per call (its JSON)

A tool row's content is a ``tool_result`` part carrying its call id, tool name and effect. ``content`` is format
``plain`` (text as written), ``json`` (structured content) or ``null``. A body over :data:`SPILL_BYTES` lives in
``payloads.db`` and its part keeps the first :data:`PREVIEW_CHARS` characters inline. An ``edit`` entry carries parts in
the same slots for the cells it changes; a part of format :data:`UNSET` clears its slot.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, fields, replace
from datetime import datetime
from typing import Any, Iterable, Mapping, Optional, Sequence

from persistence.conversation.messages import NewMessage
from session_rules.turns import MODEL_ONLY_DISPLAY_METADATA_KEY, coalesce_tool_call_id

__all__ = [
    "BASE_ROLES", "CELL_KEYS", "CONTENT_SLOT", "OWNED_SLOTS", "PREVIEW_CHARS", "RAW_TOOL_CALLS_SLOT", "SPILL_BYTES",
    "TEXT_SLOT_ORDINALS", "TOOL_CALL_BASE", "UNSET", "Part", "cells_from_parts", "clean_text", "entry_kind",
    "entry_role", "epochs", "overlay", "parts_from_cells", "row_snapshot", "slot_part", "summary_stamps", "unset_part",
]

#: A body larger than this many UTF-8 bytes is spilled to payloads.db.
SPILL_BYTES = 64 * 1024
#: How many characters of a spilled body its part keeps inline.
PREVIEW_CHARS = 8192
#: The format of an edit part that clears its slot.
UNSET = "hermes.unset"

BASE_ROLES = frozenset({"system", "user", "assistant", "tool"})
_EFFECTS = frozenset({"none", "unknown", "committed"})

CONTENT_SLOT = 4
API_CONTENT_SLOT = 5
DISPLAY_METADATA_SLOT = 7
DISPLAY_KIND_SLOT = 8
ROLE_SLOT = 9
TOOL_FIELDS_SLOT = 15
SUMMARY_SLOT = 16
#: A ``display`` edit's uid of the row it shows in its target's slot (a slot main paints with another row's uid).
SHOWN_UID_SLOT = 17
#: A ``display`` edit's mark that the row it shows in its target's slot is compaction-archived (main shows that row's
#: own flags there; a carried pair's copy is live).
SHOWN_ARCHIVED_SLOT = 18
#: A ``display`` edit's absorbed uids of the row it shows in its target's slot: the live-carry marker holds the
#: absorbed uids' own slot (14) on that edit, and main shows the shown row's own (c428737fbc8, 89fb4849ebd).
SHOWN_ABSORBED_SLOT = 19
#: An archived reply's mark that displays show it in place of the model's join of it and its neighbours: the join's uid
#: (``_messages_joins``).
JOINED_SLOT = 20
#: The slots that hold what a row replays (reasoning, content, api_content, provider items); tool calls are 99 and up.
OWNED_SLOTS = (0, 1, 2, 3, CONTENT_SLOT, API_CONTENT_SLOT, 6)
RAW_TOOL_CALLS_SLOT = 99
TOOL_CALL_BASE = 100

#: The stored row's cells, in the legacy table's order.
CELL_KEYS = (
    "role", "content", "tool_call_id", "tool_calls", "tool_name", "effect_disposition", "timestamp", "token_count",
    "finish_reason", "reasoning", "reasoning_content", "reasoning_details", "codex_reasoning_items",
    "codex_message_items", "platform_message_id", "observed", "_compressed_summary", "api_content", "display_kind",
    "display_metadata", "message_uid", "absorbed_message_uids", "tool_call_uids", "tool_call_uid",
)
_BLANK_CELLS: dict[str, Any] = dict.fromkeys(CELL_KEYS)

# (ordinal, cell, part kind, format, audience) of the cells stored as one text part each.
_TEXT_SLOTS = (
    (0, "reasoning", "reasoning", "plain", "all"),
    (1, "reasoning_content", "reasoning", "reasoning_content", "all"),
    (2, "reasoning_details", "reasoning", "openrouter.reasoning_details", "all"),
    (3, "codex_reasoning_items", "provider_item", "codex.reasoning_items", "all"),
    (API_CONTENT_SLOT, "api_content", "text", "plain", "model"),
    (6, "codex_message_items", "provider_item", "codex.message_items", "all"),
    (DISPLAY_METADATA_SLOT, "display_metadata", "annotation", "json", "display"),
    (DISPLAY_KIND_SLOT, "display_kind", "annotation", "hermes.display_kind", "display"),
    (10, "platform_message_id", "annotation", "hermes.platform_message_id", "all"),
    (12, "tool_call_uids", "annotation", "hermes.tool_call_uids", "all"),
    (13, "tool_call_uid", "annotation", "hermes.tool_call_uid", "all"),
    (14, "absorbed_message_uids", "annotation", "hermes.absorbed_message_uids", "all"),
)
_SLOT_OF_CELL = {cell: (ordinal, kind, fmt, audience) for ordinal, cell, kind, fmt, audience in _TEXT_SLOTS}
_CELL_OF_SLOT = {ordinal: cell for ordinal, cell, *_ in _TEXT_SLOTS}
_ABSORBED_SLOT = _SLOT_OF_CELL["absorbed_message_uids"][0]
#: The slots of the cells stored as one text part each.
TEXT_SLOT_ORDINALS = tuple(_CELL_OF_SLOT)


@dataclass(frozen=True)
class Part:
    """One part as stored or about to be stored. ``body`` is the inline text (a spilled body's preview);
    ``full`` is the whole text when the caller holds it (a spilled body read back, or a part about to be written)."""

    ordinal: int
    kind: str
    format: str
    audience: str = "all"
    call_id: Optional[str] = None
    tool_name: Optional[str] = None
    effect: Optional[str] = None
    body: Optional[str] = None
    blob_sha256: Optional[str] = None
    full: Optional[str] = None

    @property
    def text(self) -> Optional[str]:
        """The part's whole text when known, else its inline body."""
        return self.full if self.full is not None else self.body


_new = object.__new__
if tuple(f.name for f in fields(Part)) != ("ordinal", "kind", "format", "audience", "call_id", "tool_name", "effect",
                                           "body", "blob_sha256", "full"):
    raise RuntimeError("part_of assigns Part's fields by position: keep it in step with the dataclass")


def part_of(values: Sequence[Any]) -> Part:
    """A :class:`Part` from its ten field values in declaration order (a read's part columns): equal to
    ``Part(*values)``, built without the frozen dataclass ``__init__`` (one ``object.__setattr__`` per field), which a
    page read otherwise pays once per part tuple."""
    part = _new(Part)
    d = part.__dict__
    (d["ordinal"], d["kind"], d["format"], d["audience"], d["call_id"], d["tool_name"], d["effect"], d["body"],
     d["blob_sha256"], d["full"]) = values
    return part


def sqlite_length(text: str) -> int:
    """SQLite's ``length()`` of a TEXT value: its characters before the first NUL (the whole string when none)."""
    nul = text.find("\0")
    return len(text) if nul < 0 else nul


def clean_text(value: str) -> str:
    """``value`` with lone surrogates replaced, so it binds and reads back as written otherwise."""
    try:
        value.encode("utf-8")
        return value
    except UnicodeEncodeError:
        return value.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


_SQLITE_TEXT: Optional[sqlite3.Connection] = None


def _as_sqlite_text(value: Any) -> Optional[str]:
    """A scalar as a TEXT column stores it (SQLite's own spelling of a number)."""
    global _SQLITE_TEXT
    if _SQLITE_TEXT is None:
        _SQLITE_TEXT = sqlite3.connect(":memory:", check_same_thread=False)
    return _SQLITE_TEXT.execute("SELECT CAST(? AS TEXT)", (value,)).fetchone()[0]


def _cell_text(value: Any) -> Optional[str]:
    """A cell as part text: text as is, structured values as their JSON."""
    if value is None:
        return None
    if isinstance(value, str):
        return clean_text(value)
    return clean_text(json.dumps(value, ensure_ascii=False))


def _sorted_json(value: Any) -> Any:
    """A uid map as the legacy column stored it (keys sorted); other values unchanged."""
    if isinstance(value, Mapping):
        return json.dumps(dict(value), sort_keys=True, ensure_ascii=False) if value else None
    return value


def _content_part(message: NewMessage) -> Part:
    content = message.content
    text = None if content is None or isinstance(content, (str, list, tuple, dict)) else _as_sqlite_text(content)
    if isinstance(content, str):
        fmt, body = "plain", clean_text(content)
    elif isinstance(content, (list, tuple, dict)):
        fmt, body = "json", clean_text(json.dumps(content, ensure_ascii=False))
    elif text is None:
        fmt, body = "null", ""                           # None, or a value SQLite stores as NULL (NaN)
    else:
        fmt, body = "plain", text
    if message.role == "tool" and isinstance(message.tool_call_id, str) and message.tool_call_id:
        effect = message.effect_disposition if message.effect_disposition in _EFFECTS else None
        return Part(CONTENT_SLOT, "tool_result", fmt, call_id=message.tool_call_id, tool_name=message.tool_name,
                    effect=effect, body=body)
    return Part(CONTENT_SLOT, "text", fmt, body=body)


def _tool_call_parts(calls: Sequence[Any]) -> list[Part]:
    parts = []
    for index, call in enumerate(calls):
        call_id = coalesce_tool_call_id(call) if isinstance(call, Mapping) else ""
        function = call.get("function") if isinstance(call, Mapping) else None
        name = function.get("name") if isinstance(function, Mapping) else (
            call.get("name") if isinstance(call, Mapping) else None)
        parts.append(Part(TOOL_CALL_BASE + index, "tool_call", "json", call_id=call_id or f"missing:{index}",
                          tool_name=name if isinstance(name, str) else None,
                          body=clean_text(json.dumps(call, ensure_ascii=False))))
    return parts


_EPOCH_MIN, _EPOCH_MAX = 0.0, 4_200_000_000.0


def _epoch(value: Any) -> Optional[float]:
    """A timestamp as epoch seconds (a ``datetime`` read as its instant), None when unset or outside the range a
    stored epoch takes."""
    if value is None or value == "":
        return None
    try:
        ts = float(value.timestamp()) if isinstance(value, datetime) else float(value)
    except (TypeError, ValueError):
        return None
    return ts if _EPOCH_MIN <= ts <= _EPOCH_MAX else None


def epochs(values: Sequence[Any], now: float) -> list[float]:
    """The stored timestamps of a write's rows: each valid epoch as given; an unset or invalid one takes the insertion
    clock, which starts at ``now`` and moves past every row stored before it, so rows keep their order."""
    out = []
    clock = now
    for value in values:
        ts = _epoch(value)
        stored = clock if ts is None else ts
        out.append(stored)
        clock = max(clock, stored) + 1e-6
    return out


def summary_stamps(messages: Sequence[NewMessage], given: Sequence[Any], *, last_summarised: Optional[float] = None,
                   cloned_after: Optional[float] = None) -> list[Any]:
    """``given`` with each untimestamped compaction summary stamped from the window it sits in (legacy
    ``_stamp_compaction_summary_timestamps``): just before the first later timestamped row (the carried tail) and
    before ``cloned_after`` (the earliest row cloned after the write), floored at ``last_summarised`` (the newest row
    it summarized) and at the row before it when that does not invert the order; with no later row, the later of
    those floors, else unset (the insertion clock). A run of summaries steps down by 1e-6 each."""
    out = list(given)
    following: list[Optional[float]] = [None] * len(out)
    later: Optional[float] = None
    for i in range(len(out) - 1, -1, -1):
        ts = _epoch(out[i])
        later = ts if ts is not None else later
        following[i] = later

    def unstamped(i: int) -> bool:
        return bool(messages[i].compressed_summary) and _epoch(out[i]) is None

    i, before = 0, None
    while i < len(out):
        if not unstamped(i):
            before = _epoch(out[i]) if _epoch(out[i]) is not None else before
            i += 1
            continue
        end = i + 1
        while end < len(out) and unstamped(end):
            end += 1
        after = following[end - 1]
        if cloned_after is not None:
            after = cloned_after if after is None else min(after, cloned_after)
        floors = [ts for ts in (last_summarised, before) if ts is not None and (after is None or ts <= after)]
        for k, idx in enumerate(range(i, end)):
            stamp = max(floors, default=None) if after is None else max([after - (end - i - k) * 1e-6, *floors])
            if stamp is not None:
                out[idx] = stamp
        i = end
    return out


def entry_kind(message: NewMessage) -> str:
    return "observation" if message.observed else "message"


def entry_role(role: str) -> str:
    return role if role in BASE_ROLES else "system"


def parts_from_cells(message: NewMessage, *, display_metadata: Any = None, tool_call_uids: Any = None,
                     tool_call_uid: Optional[str] = None) -> list[Part]:
    """Every part of one row, in ordinal order. ``display_metadata``, ``tool_call_uids`` and ``tool_call_uid`` override
    the message's own (the write folds ``data_use`` and mints uids before encoding)."""
    content = _content_part(message)
    parts = [content]
    cells: dict[str, Any] = {
        "reasoning": message.reasoning, "reasoning_content": message.reasoning_content,
        "reasoning_details": message.reasoning_details, "codex_reasoning_items": message.codex_reasoning_items,
        "api_content": message.api_content, "codex_message_items": message.codex_message_items,
        "display_metadata": display_metadata if display_metadata is not None else message.display_metadata,
        "display_kind": message.display_kind, "platform_message_id": message.platform_message_id,
        "tool_call_uids": _sorted_json(tool_call_uids if tool_call_uids is not None else message.tool_call_uids),
        "tool_call_uid": tool_call_uid if tool_call_uid is not None else message.tool_call_uid,
        "absorbed_message_uids": list(message.absorbed_message_uids) or None,
    }
    for cell, value in cells.items():
        text = _cell_text(value)
        if text is None:
            continue
        ordinal, kind, fmt, audience = _SLOT_OF_CELL[cell]
        if cell == "api_content" and text == content.body:
            continue                                     # the model reads the content itself
        parts.append(Part(ordinal, kind, fmt, audience=audience, body=text))
    if message.api_content is not None and _cell_text(message.api_content) != content.body:
        parts[0] = replace(content, audience="display")
    if isinstance(cells["display_metadata"], Mapping) and cells["display_metadata"].get(MODEL_ONLY_DISPLAY_METADATA_KEY):
        parts[0] = replace(content, audience="model")    # displays leave the row out (legacy ``DISPLAY_VISIBLE_SQL``)
    if message.role not in BASE_ROLES:
        parts.append(Part(ROLE_SLOT, "annotation", "hermes.role", audience="display", body=message.role))
    tool_fields = {key: value for key, value in (("tool_call_id", message.tool_call_id),
                                                 ("tool_name", message.tool_name),
                                                 ("effect_disposition", message.effect_disposition))
                   if value is not None}
    if content.kind == "tool_result":
        tool_fields = {key: value for key, value in tool_fields.items()
                       if key == "effect_disposition" and value not in _EFFECTS}
    if tool_fields:
        parts.append(Part(TOOL_FIELDS_SLOT, "annotation", "hermes.tool_fields",
                          body=json.dumps(tool_fields, ensure_ascii=False)))
    if message.compressed_summary:
        parts.append(Part(SUMMARY_SLOT, "annotation", "hermes.compressed_summary", body="1"))
    calls = list(message.tool_calls)
    if calls:
        parts += _tool_call_parts(calls)
    return sorted(parts, key=lambda part: part.ordinal)


def unset_part(cell: str) -> Part:
    """An edit part clearing ``cell``'s slot."""
    ordinal, _kind, _fmt, audience = _SLOT_OF_CELL[cell]
    return Part(ordinal, "annotation", UNSET, audience=audience, body="")


def unset_part_at(ordinal: int) -> Part:
    """An edit part clearing slot ``ordinal``."""
    return Part(ordinal, "annotation", UNSET, body="")


def slot_part(cell: str, value: Any) -> Part:
    """The part holding ``value`` in ``cell``'s slot (an unset part for None)."""
    text = _cell_text(value)
    if text is None:
        return unset_part(cell)
    ordinal, kind, fmt, audience = _SLOT_OF_CELL[cell]
    return Part(ordinal, kind, fmt, audience=audience, body=text)


def _decode_content(fmt: str, text: Optional[str]) -> Any:
    if fmt == "null":
        return None
    if fmt == "json":
        try:
            return json.loads(text or "null")
        except ValueError:
            return text
    return text if text is not None else ""


def overlay(base: Iterable[Part], edits: Iterable[Iterable[Part]]) -> list[Part]:
    """The parts of a row after its edits (oldest first): each edit part replaces the part in its slot; an
    :data:`UNSET` part removes it. An edit carrying any tool-call part replaces every tool-call part."""
    slots = {part.ordinal: part for part in base}
    for edit in edits:
        edit = list(edit)
        if any(part.ordinal >= RAW_TOOL_CALLS_SLOT for part in edit):
            slots = {k: v for k, v in slots.items() if k < RAW_TOOL_CALLS_SLOT}
        for part in edit:
            if part.format == UNSET:
                slots.pop(part.ordinal, None)
            else:
                slots[part.ordinal] = part
    return [slots[k] for k in sorted(slots)]


def cells_from_parts(entry: Mapping[str, Any], parts: Iterable[Part]) -> dict[str, Any]:
    """The legacy-shaped cells of one row: the entry's columns and its (overlaid) parts. ``content`` is decoded
    (structured content as its value); sidecars stay their stored text."""
    cells: dict[str, Any] = _BLANK_CELLS.copy()
    cells["role"] = entry["role"]
    cells["timestamp"] = entry["created_at"]
    cells["token_count"] = entry["token_count"]
    cells["finish_reason"] = entry["finish_reason"]
    cells["message_uid"] = entry["legacy_uid"]
    cells["observed"] = 1 if entry["kind"] == "observation" else 0
    cells["_compressed_summary"] = 0
    calls: list[str] = []
    raw_calls: Optional[str] = None
    for part in parts:
        text = part.full if part.full is not None else part.body
        ordinal = part.ordinal
        if ordinal == CONTENT_SLOT:
            cells["content"] = _decode_content(part.format, text)
            cells["_content_format"] = part.format
            if part.kind == "tool_result":
                cells["tool_call_id"] = part.call_id
                cells["tool_name"] = part.tool_name
                cells["effect_disposition"] = part.effect
        elif ordinal >= TOOL_CALL_BASE:
            if text is not None:
                calls.append(text)
        elif ordinal in _CELL_OF_SLOT:
            # A live-carry marker (a ``display`` part in the absorbed uids' slot) names the copy a carried original
            # shows; it holds no cell, and the copy's own absorbed uids, which main shows there (c428737fbc8), are
            # the edit's ``SHOWN_ABSORBED_SLOT`` part.
            if not (ordinal == _ABSORBED_SLOT and part.audience == "display"):
                cells[_CELL_OF_SLOT[ordinal]] = text
        elif ordinal == ROLE_SLOT:
            cells["role"] = text
        elif ordinal == TOOL_FIELDS_SLOT:
            try:
                cells.update(json.loads(text or "{}"))
            except ValueError:
                pass
        elif ordinal == SUMMARY_SLOT:
            cells["_compressed_summary"] = 1
        elif ordinal == SHOWN_UID_SLOT and part.audience == "display":
            cells["message_uid"] = text
        elif ordinal == SHOWN_ABSORBED_SLOT and part.audience == "display":
            cells["absorbed_message_uids"] = text
        elif ordinal == RAW_TOOL_CALLS_SLOT:
            raw_calls = text
    if calls:
        cells["tool_calls"] = "[" + ", ".join(calls) + "]"
    elif raw_calls is not None:
        cells["tool_calls"] = raw_calls
    return cells


def row_snapshot(message_id: int, revision: int) -> str:
    """The ownership version of one stored row: its id and the seq of the newest entry that rewrote it (its own seq
    while none did). Rows are append-only, so the pair moves exactly when an edit lands on the row."""
    return hashlib.blake2b(f"{int(message_id)}:{int(revision)}".encode("ascii"), digest_size=16).hexdigest()
