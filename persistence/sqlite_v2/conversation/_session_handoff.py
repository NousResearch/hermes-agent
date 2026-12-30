"""The rows a compression publish writes into its continuation, inside the publish's own state.db transaction.

The handoff rows take the transcript append's encoding (the messages repository writes the same log): a ``messages``
entry per row (kind ``message`` or ``observation``, role, time, finish reason, token count, ``legacy_uid`` = the row's
``message_uid``) plus ``parts`` in fixed ordinal slots:

    0 reasoning  1 reasoning_content  2 reasoning_details  3 codex_reasoning_items  4 content  5 api_content
    6 codex_message_items  7 display_metadata  8 display_kind  9 role (outside the four base roles)
    10 platform_message_id  12 tool_call_uids  13 tool_call_uid  14 absorbed_message_uids
    15 tool fields not carried by a tool_result part  16 compressed-summary flag  100+i one tool_call part per call

A body over :data:`SPILL_BYTES` is written to payloads.db first (its own transaction, content-addressed, so a publish
that then refuses leaves only a blob the payload GC collects) and its part keeps the first :data:`PREVIEW_CHARS`
characters inline.

The parent's concurrent tail (its active rows in ``(watermark, ceiling]``) follows the handoff as fresh rows of the
child, each copied as it reads now: its base parts with its content edits laid over them, its uid kept.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Iterable, Mapping, Optional, Sequence, cast

from persistence import MessageId
from persistence.conversation.messages import NewMessage, RowStamp, RowUids
from session_rules.tool_call_uids import tool_call_uid_map
from session_rules.turns import (
    MODEL_ONLY_DISPLAY_METADATA_KEY, STEER_DISPLAY_KIND, coalesce_tool_call_id, index_tool_call_uids, mint_uid, resolve_tool_call_uid,
)

from .. import sql_registry

__all__ = [
    "CONTENT_SLOT", "DISPLAY_METADATA_SLOT", "PART_TEXT", "PREVIEW_CHARS", "REWRITES", "SLOT_OF_CELL", "SPILL_BYTES",
    "SUMMARY_SLOT", "copy_tail", "encode", "part_cell", "spill", "write_handoff",
]

#: A body larger than this many UTF-8 bytes is spilled to payloads.db.
SPILL_BYTES = 64 * 1024
#: How many characters of a spilled body its part keeps inline.
PREVIEW_CHARS = 8192
_UNSET = "hermes.unset"
_BASE_ROLES = frozenset({"system", "user", "assistant", "tool"})
_EFFECTS = frozenset({"none", "unknown", "committed"})
CONTENT_SLOT = 4
_ROLE_SLOT = 9
_TOOL_FIELDS_SLOT = 15
SUMMARY_SLOT = 16
_RAW_TOOL_CALLS_SLOT = 99
_TOOL_CALL_BASE = 100
_EPOCH_MIN, _EPOCH_MAX = 0.0, 4_200_000_000.0
# The edit operations that rewrite a row's parts (the others hide or recount it).
REWRITES = ("content", "api_content", "display", "prune_rewrite")

# (ordinal, cell, part kind, format, audience) of the cells stored as one text part each.
_TEXT_SLOTS = (
    (0, "reasoning", "reasoning", "plain", "all"),
    (1, "reasoning_content", "reasoning", "reasoning_content", "all"),
    (2, "reasoning_details", "reasoning", "openrouter.reasoning_details", "all"),
    (3, "codex_reasoning_items", "provider_item", "codex.reasoning_items", "all"),
    (5, "api_content", "text", "plain", "model"),
    (6, "codex_message_items", "provider_item", "codex.message_items", "all"),
    (7, "display_metadata", "annotation", "json", "display"),
    (8, "display_kind", "annotation", "hermes.display_kind", "display"),
    (10, "platform_message_id", "annotation", "hermes.platform_message_id", "all"),
    (12, "tool_call_uids", "annotation", "hermes.tool_call_uids", "all"),
    (13, "tool_call_uid", "annotation", "hermes.tool_call_uid", "all"),
    (14, "absorbed_message_uids", "annotation", "hermes.absorbed_message_uids", "all"),
)
SLOT_OF_CELL = {cell: (ordinal, kind, fmt, audience) for ordinal, cell, kind, fmt, audience in _TEXT_SLOTS}
DISPLAY_METADATA_SLOT = SLOT_OF_CELL["display_metadata"][0]

#: A part ``p``'s full text: its body, or the payloads.db blob a spilled part names.
PART_TEXT = """CASE WHEN p.blob_sha256 IS NULL THEN p.body ELSE (
    SELECT CAST(pl.data AS TEXT) FROM pl.payloads pl WHERE pl.sha256 = p.blob_sha256 AND pl.encoding = 'identity') END"""


def part_cell(ordinal: int, expr: str) -> str:
    """Row ``m``'s part at ``ordinal`` as its latest rewriting edit left it (an edit's part replaces the row's part of
    the same ordinal), else its own, read as ``expr`` over ``p`` (NULL when neither has one)."""
    return f"""COALESCE(
        (SELECT {expr} FROM messages e INDEXED BY messages_edit_target CROSS JOIN parts p
            ON p.message_id = e.id AND p.ordinal = {ordinal}
         WHERE e.session_id = m.session_id AND e.kind = 'edit' AND e.to_seq = m.seq AND e.edit_op IN {REWRITES!r}
         ORDER BY e.seq DESC LIMIT 1),
        (SELECT {expr} FROM parts p WHERE p.message_id = m.id AND p.ordinal = {ordinal}))"""

_ENTRIES = sql_registry.declare(
    "lineage.handoff.entries", "hot write",
    """INSERT INTO messages(session_id, seq, kind, role, created_at, finish_reason, token_count, legacy_uid)
    SELECT ?1, b.head + j.key + 1, j.value ->> 0, j.value ->> 1, j.value ->> 2, j.value ->> 3, j.value ->> 4,
           j.value ->> 5
    FROM (SELECT COALESCE(MAX(seq), 0) AS head FROM messages WHERE session_id = ?1) b, json_each(?2) j
    RETURNING id, seq""",
    reason="the continuation's own new rows (a JSON array the publish sized), inserted in one pass",
    expect="VIRTUAL TABLE INDEX",
)
_PARTS = sql_registry.declare(
    "lineage.handoff.parts", "hot write",
    """INSERT INTO parts(message_id, ordinal, kind, format, audience, call_id, call_seq, tool_name, effect, body,
                         blob_sha256)
    VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)""",
)
from ..housekeeping.projections_maint import bump_session_projection_revision
from ._messages_rows import LIVE_CARRY_SLOT
from ._payloads import _PUT as _PUT_PAYLOAD, fetch_bodies
# The parent's rows in the (watermark, ceiling] id range that read active: not under a compaction, prune or rewind
# cover and not deactivated.
_TAIL_ROWS = sql_registry.declare(
    "lineage.tail.rows", "hot write",
    """SELECT m.id, m.seq, m.kind, m.role, m.created_at, m.finish_reason, m.token_count, m.legacy_uid
    FROM messages m NOT INDEXED WHERE m.id > ?2 AND m.id <= ?3 AND m.session_id = ?1
      AND m.kind IN ('message','observation')
      AND m.id NOT IN (SELECT value FROM json_each(?4))
      AND (m.legacy_uid IS NULL OR m.legacy_uid NOT IN (SELECT value FROM json_each(?5)))
      AND NOT EXISTS (SELECT 1 FROM messages c INDEXED BY messages_edits_seq
                      WHERE c.session_id = ?1 AND c.kind != 'message' AND c.kind IN ('compaction','prune','rewind')
                        AND c.seq > m.seq AND m.seq BETWEEN c.from_seq AND c.to_seq)
      AND NOT EXISTS (SELECT 1 FROM messages e INDEXED BY messages_edit_target
                      WHERE e.session_id = ?1 AND e.kind = 'edit' AND e.to_seq = m.seq AND e.edit_op = 'deactivate')
    ORDER BY m.id""",
    reason="the parent's rows in the (watermark, ceiling] id range (the compressor's concurrent tail) less the "
           "rotation's own rows (the excluded ids and uids, main 68e9dc26e4f, c8f78d1591a), each probed against the "
           "session's edit entries",
    expect="INTEGER PRIMARY KEY (rowid>? AND rowid<?)",
)
# Each tail row's own parts, then the parts of the edits that rewrote it (oldest edit first), then one row (edit seq
# -1) per live-carry marker (``LIVE_CARRY_SLOT``) in the session, named by the id its body holds: ``copy_tail`` keeps
# those naming a tail row (a copy a carry hid on the parent).
_TAIL_PARTS = sql_registry.declare(
    "lineage.tail.parts", "hot write",
    f"""SELECT j.value ->> 0, 0, p.ordinal, p.kind, p.format, p.audience, p.call_id, p.tool_name, p.effect, p.body,
           p.blob_sha256
    FROM json_each(?2) j CROSS JOIN parts p ON p.message_id = j.value ->> 0
    UNION ALL
    SELECT j.value ->> 0, e.seq, p.ordinal, p.kind, p.format, p.audience, p.call_id, p.tool_name, p.effect, p.body,
           p.blob_sha256
    FROM json_each(?2) j CROSS JOIN messages e INDEXED BY messages_edit_target
         ON e.session_id = ?1 AND e.kind = 'edit' AND e.to_seq = j.value ->> 1
    CROSS JOIN parts p ON p.message_id = e.id
    WHERE e.edit_op IN {tuple(REWRITES)!r}
    UNION ALL
    SELECT CAST(p.body AS INTEGER), -1, p.ordinal, p.kind, p.format, p.audience, NULL, NULL, NULL, NULL, NULL
    FROM messages e INDEXED BY messages_edits
    CROSS JOIN parts p ON p.message_id = e.id AND p.ordinal = {LIVE_CARRY_SLOT}
    WHERE e.session_id = ?1 AND e.kind != 'message' AND e.kind = 'edit' AND e.edit_op = 'display'
      AND p.audience = 'display'""",
    reason="one row per copied tail row (the JSON array of (id, seq)), each reading its parts by primary key and its "
           "edit entries by messages_edit_target; then the session's edit entries by messages_edits, each probing its "
           "marker part by primary key",
    expect="SCAN j",
)
# The continuation's parent's active user and assistant rows under the uids a handoff carries (legacy ``carried_text``,
# main c187e96d5ca): their clock, display kind, summary flag, whether they call tools, and their content part, each as
# its latest rewriting edit left it.
_ORIGINALS = sql_registry.declare(
    "lineage.handoff.originals", "hot write",
    f"""SELECT m.id, m.legacy_uid, m.role, m.created_at,
           {part_cell(SLOT_OF_CELL["display_kind"][0], "json_array(p.format, p.body)")},
           {part_cell(SUMMARY_SLOT, "p.format")},
           EXISTS (SELECT 1 FROM parts p WHERE p.message_id = m.id AND p.ordinal >= {_RAW_TOOL_CALLS_SLOT}),
           {part_cell(CONTENT_SLOT, "json_array(p.format, p.body, p.blob_sha256)")}
    FROM links l CROSS JOIN json_each(?2) j
    CROSS JOIN messages m INDEXED BY messages_legacy_uid ON m.session_id = l.from_session_id AND m.legacy_uid = j.value
    WHERE l.session_id = ?1 AND l.kind = 'continuation' AND m.kind IN ('message','observation')
      AND m.role IN ('user','assistant')
      AND NOT EXISTS (SELECT 1 FROM messages c INDEXED BY messages_edits_seq
                      WHERE c.session_id = m.session_id AND c.kind != 'message'
                        AND c.kind IN ('compaction','prune','rewind') AND c.seq > m.seq
                        AND m.seq BETWEEN c.from_seq AND c.to_seq)
      AND NOT EXISTS (SELECT 1 FROM messages e INDEXED BY messages_edit_target
                      WHERE e.session_id = m.session_id AND e.kind = 'edit' AND e.to_seq = m.seq
                        AND e.edit_op = 'deactivate')""",
    reason="one probe of the parent's uid index per carried uid (the JSON array the handoff holds), each row checked "
           "against the parent's edit entries",
    expect="SCAN j",
)


@dataclass(frozen=True)
class Part:
    """One part about to be stored."""

    ordinal: int
    kind: str
    format: str
    audience: str = "all"
    call_id: Optional[str] = None
    tool_name: Optional[str] = None
    effect: Optional[str] = None
    body: Optional[str] = None
    blob_sha256: Optional[str] = None


# ------------------------------------------------------------------ encoding


def _clean(value: str) -> str:
    """``value`` with lone surrogates replaced, so it binds and reads back as written otherwise."""
    try:
        value.encode("utf-8")
        return value
    except UnicodeEncodeError:
        return value.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


_SQLITE_TEXT: Optional[sqlite3.Connection] = None
# Run on a private in-memory connection: SQLite's own spelling of a scalar, no store table touched.
_AS_TEXT = sql_registry.declare("lineage.handoff.as_text", "hot read", "SELECT CAST(?1 AS TEXT)")


def _as_sqlite_text(value: Any) -> Optional[str]:
    """A scalar as a TEXT column stores it (SQLite's own spelling of a number)."""
    global _SQLITE_TEXT
    if _SQLITE_TEXT is None:
        _SQLITE_TEXT = sqlite3.connect(":memory:", check_same_thread=False)
    return _SQLITE_TEXT.execute(_AS_TEXT, (value,)).fetchone()[0]


def _cell_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        return _clean(value)
    return _clean(json.dumps(value, ensure_ascii=False))


def _sorted_json(value: Any) -> Any:
    """A uid map as the legacy column stored it (keys sorted); other values unchanged."""
    if isinstance(value, Mapping):
        return json.dumps(dict(value), sort_keys=True, ensure_ascii=False) if value else None
    return value


def _content_part(message: NewMessage) -> Part:
    content = message.content
    text = None if content is None or isinstance(content, (str, list, tuple, dict)) else _as_sqlite_text(content)
    if isinstance(content, str):
        fmt, body = "plain", _clean(content)
    elif isinstance(content, (list, tuple, dict)):
        fmt, body = "json", _clean(json.dumps(content, ensure_ascii=False))
    elif text is None:
        fmt, body = "null", ""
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
        parts.append(Part(_TOOL_CALL_BASE + index, "tool_call", "json", call_id=call_id or f"missing:{index}",
                          tool_name=name if isinstance(name, str) else None,
                          body=_clean(json.dumps(call, ensure_ascii=False))))
    return parts


def _parts(message: NewMessage, uids: RowUids) -> list[Part]:
    """Every part of one row, in ordinal order, carrying the row's settled uids and ``data_use`` in its metadata."""
    meta = dict(message.display_metadata) if isinstance(message.display_metadata, dict) else message.display_metadata
    if message.data_use:
        meta = {**(meta or {}), "data_use": list(message.data_use)}
    content = _content_part(message)
    parts = [content]
    cells: dict[str, Any] = {
        "reasoning": message.reasoning, "reasoning_content": message.reasoning_content,
        "reasoning_details": message.reasoning_details, "codex_reasoning_items": message.codex_reasoning_items,
        "api_content": message.api_content, "codex_message_items": message.codex_message_items,
        "display_metadata": meta, "display_kind": message.display_kind,
        "platform_message_id": message.platform_message_id,
        "tool_call_uids": _sorted_json(uids.tool_call_uids), "tool_call_uid": uids.tool_call_uid,
        "absorbed_message_uids": list(message.absorbed_message_uids) or None,
    }
    for cell, value in cells.items():
        text = _cell_text(value)
        if text is None:
            continue
        ordinal, kind, fmt, audience = SLOT_OF_CELL[cell]
        if cell == "api_content" and text == content.body:
            continue                                     # the model reads the content itself
        parts.append(Part(ordinal, kind, fmt, audience=audience, body=text))
    if message.api_content is not None and _cell_text(message.api_content) != content.body:
        parts[0] = replace(content, audience="display")
    if isinstance(meta, Mapping) and meta.get(MODEL_ONLY_DISPLAY_METADATA_KEY):
        parts[0] = replace(content, audience="model")    # displays leave the row out (legacy ``DISPLAY_VISIBLE_SQL``)
    if message.role not in _BASE_ROLES:
        parts.append(Part(_ROLE_SLOT, "annotation", "hermes.role", audience="display", body=message.role))
    tool_fields = {key: value for key, value in (("tool_call_id", message.tool_call_id),
                                                 ("tool_name", message.tool_name),
                                                 ("effect_disposition", message.effect_disposition))
                   if value is not None}
    if content.kind == "tool_result":
        tool_fields = {key: value for key, value in tool_fields.items()
                       if key == "effect_disposition" and value not in _EFFECTS}
    if tool_fields:
        parts.append(Part(_TOOL_FIELDS_SLOT, "annotation", "hermes.tool_fields",
                          body=json.dumps(tool_fields, ensure_ascii=False)))
    if message.compressed_summary:
        parts.append(Part(SUMMARY_SLOT, "annotation", "hermes.compressed_summary", body="1"))
    if message.tool_calls:
        parts += _tool_call_parts(list(message.tool_calls))
    return sorted(parts, key=lambda part: part.ordinal)


def _uids(messages: Sequence[NewMessage]) -> list[RowUids]:
    """The uids every row carries once written: its own, else minted; an assistant row's tool-call map minted for its
    calls it does not name yet; a tool result's uid from its call earlier in the handoff."""
    index: dict[str, Any] = {}
    out = []
    for message in messages:
        call_uids = message.tool_call_uids
        call_uid = message.tool_call_uid
        if message.role == "assistant":
            if message.tool_calls:
                call_uids = tool_call_uid_map(call_uids, list(message.tool_calls)) or None
                index_tool_call_uids(index, {"tool_calls": list(message.tool_calls), "_tool_call_uids": call_uids},
                                     extend="" in index)
        elif message.role == "user":
            index.clear()
        else:
            index.pop("", None)                            # a tool-calling run ends at any other row
            if message.role == "tool" and call_uid is None and message.tool_call_id:
                call_uid = resolve_tool_call_uid(index, message.tool_call_id, tool_name=message.tool_name)
        out.append(RowUids(message_uid=message.message_uid or mint_uid(), tool_call_uids=call_uids,
                           tool_call_uid=call_uid))
    return out


def _epoch(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        ts = float(value.timestamp()) if isinstance(value, datetime) else float(value)
    except (TypeError, ValueError):
        return None
    return ts if _EPOCH_MIN <= ts <= _EPOCH_MAX else None


def _epochs(values: Sequence[Any], now: float) -> list[float]:
    """Each valid epoch as given; an unset or invalid one takes an insertion clock that keeps the rows in order."""
    out = []
    clock = now
    for value in values:
        ts = _epoch(value)
        stored = clock if ts is None else ts
        out.append(stored)
        clock = max(clock, stored) + 1e-6
    return out


def encode(messages: Sequence[NewMessage]) -> tuple[list[RowUids], list[list[Part]], list[float]]:
    """Each handoff row's uids, parts and stored timestamp."""
    from ._parts import summary_stamps                  # the summary sorts with the carried tail it precedes

    uids = _uids(messages)
    given = summary_stamps(messages, [m.timestamp for m in messages])
    return uids, [_parts(m, u) for m, u in zip(messages, uids)], _epochs(given, time.time())


def spill(holder: Any, parts_per_row: Sequence[list[Part]], *, patience_s: float) -> list[list[Part]]:
    """``parts_per_row`` with every body over :data:`SPILL_BYTES` written to payloads.db (one transaction, committed
    before this returns) and replaced by its inline preview naming the body. No transaction runs when nothing spills."""
    blobs: dict[str, tuple[int, str, bytes]] = {}
    out: list[list[Part]] = []
    for parts in parts_per_row:
        kept = []
        for part in parts:
            body = part.body
            if body is not None and len(body) * 4 > SPILL_BYTES:          # cheap bound first: at most 4 bytes a char
                data = body.encode("utf-8")
                if len(data) > SPILL_BYTES:
                    sha = hashlib.sha256(data).hexdigest()
                    media = "application/json" if part.format == "json" or part.kind == "tool_call" else "text/plain"
                    blobs[sha] = (len(data), media, data)
                    part = replace(part, body=body[:PREVIEW_CHARS], blob_sha256=sha)
            kept.append(part)
        out.append(kept)
    if blobs:
        now = time.time()
        holder.write(lambda conn: conn.executemany(
            _PUT_PAYLOAD, [(sha, size, media, data, now) for sha, (size, media, data) in blobs.items()]),
            file="payloads", patience_s=patience_s)
    return out


def _snapshot(message_id: int, revision: int) -> str:
    """A fresh row's ownership version, as the messages repository reports it (its id and its own seq)."""
    return hashlib.blake2b(f"{int(message_id)}:{int(revision)}".encode("ascii"), digest_size=16).hexdigest()


# ------------------------------------------------------------------ writing


def _insert(conn: Any, session_id: str, entries: Sequence[tuple], parts_per_row: Sequence[Sequence[Part]],
            call_seqs: dict[str, int]) -> list[tuple[int, int]]:
    """Append ``entries`` with their parts at the session's next seqs; ``call_seqs`` maps a call id to the seq of the
    newest call written so far (a tool result names it, else its own seq) and is updated. Returns ``(id, seq)``."""
    placed = sorted(((int(i), int(s)) for i, s in conn.execute(
        _ENTRIES, (session_id, json.dumps([list(e) for e in entries]))).fetchall()), key=lambda pair: pair[1])
    bump_session_projection_revision(conn)
    params = []
    for (message_id, seq), parts in zip(placed, parts_per_row):
        for part in parts:
            lookup = part.call_id.split("|", 1)[0].strip() if part.call_id else ""
            call_seq = seq if part.kind == "tool_call" else (
                call_seqs.get(lookup, seq) if part.kind == "tool_result" and lookup else None)
            params.append((message_id, part.ordinal, part.kind, part.format, part.audience, part.call_id, call_seq,
                           part.tool_name, part.effect, part.body, part.blob_sha256))
        for part in parts:
            if part.kind == "tool_call" and part.call_id:
                call_seqs[part.call_id.split("|", 1)[0].strip()] = seq
    if params:
        conn.executemany(_PARTS, params)
    return placed


def _carries_text(message: NewMessage) -> bool:
    """Whether ``message`` can be a restored copy of a parent row, its text stripped for the model."""
    return (message.role in ("user", "assistant") and bool(message.message_uid) and isinstance(message.content, str)
            and message.content == message.content.strip() and not message.compressed_summary
            and not message.tool_calls and message.display_kind != STEER_DISPLAY_KIND)


def _durable_copies(conn: Any, session_id: str, messages: Sequence[NewMessage],
                    parts_per_row: Sequence[Sequence[Part]], times: Sequence[float],
                    holder: Any = None) -> Sequence[Sequence[Part]]:
    """``parts_per_row`` with a carried message's content stored as its parent original's bytes when the message is
    that row restored for the model (legacy ``durable_copy``, main c187e96d5ca): the original is a live row of the
    continuation's parent with the same uid, role, clock and display kind, neither a summary nor calling tools, and
    its text stripped is the message's. Only the stored row changes; the model reads the message as given. An
    original spilled to payloads.db is read whole on ``holder``'s reader (as :func:`._payloads.fill` reads one) and its
    copy names the same body; without a ``holder`` it keeps the stripped copy."""
    uids = sorted({m.message_uid for m in messages if m.message_uid and _carries_text(m)})
    if not uids:
        return parts_per_row
    originals: dict[str, tuple] = {}
    for _id, uid, role, at, kind, summary, calls, content in sorted(
            conn.execute(_ORIGINALS, (session_id, json.dumps(uids))).fetchall(), key=lambda r: r[0]):
        originals[uid] = (role, at, kind, summary, calls, content)         # the newest row of a uid stands for it
    spilled = {json.loads(found[5])[2] for found in originals.values() if found[5]} - {None}
    if spilled and holder is not None:
        with holder.read() as reader:
            whole = fetch_bodies(reader, spilled)
    else:
        whole = {}
    out = list(parts_per_row)
    for i, (message, at) in enumerate(zip(messages, times)):
        found = originals.get(message.message_uid or "") if _carries_text(message) else None
        if found is None:
            continue
        role, created_at, kind, summary, calls, content = found
        kind_format, kind_body = json.loads(kind) if kind else (None, None)
        fmt, body, blob = json.loads(content) if content else (None, None, None)
        shown_kind = None if kind_format in (None, _UNSET) else kind_body
        text = body if blob is None else whole.get(blob)
        if (role == message.role and created_at == at and shown_kind == message.display_kind
                and summary in (None, _UNSET) and not calls and fmt == "plain"
                and isinstance(text, str) and text != message.content and text.strip() == message.content):
            out[i] = [replace(part, body=body, blob_sha256=blob) if part.ordinal == CONTENT_SLOT else part
                      for part in parts_per_row[i]]
    return out


def write_handoff(conn: Any, session_id: str, messages: Sequence[NewMessage], uids: Sequence[RowUids],
                  parts_per_row: Sequence[Sequence[Part]], times: Sequence[float],
                  call_seqs: dict[str, int], *, holder: Any = None) -> tuple[RowStamp, ...]:
    """Append the handoff rows to ``session_id`` inside ``conn``'s open write; one ``RowStamp`` per row, in order.
    ``holder`` reads a spilled original's body for a durable copy (:func:`_durable_copies`)."""
    parts_per_row = _durable_copies(conn, session_id, messages, parts_per_row, times, holder)
    entries = [("observation" if m.observed else "message", m.role if m.role in _BASE_ROLES else "system", at,
                m.finish_reason, m.token_count if type(m.token_count) is int else None, u.message_uid)
               for m, u, at in zip(messages, uids, times)]
    placed = _insert(conn, session_id, entries, parts_per_row, call_seqs)
    return tuple(RowStamp(id=MessageId(message_id), timestamp=at, db_row_snapshot=_snapshot(message_id, seq),
                          message_uid=cast(str, u.message_uid), tool_call_uids=u.tool_call_uids, tool_call_uid=u.tool_call_uid)
                 for (message_id, seq), u, at in zip(placed, uids, times))


def _overlay(base: Iterable[Part], edits: Iterable[Sequence[Part]]) -> list[Part]:
    """A row's parts after its edits (oldest first): each edit part replaces the part in its slot, an unset part
    removes it, and an edit carrying any tool-call part replaces every tool-call part."""
    slots = {part.ordinal: part for part in base}
    for edit in edits:
        if any(part.ordinal >= _RAW_TOOL_CALLS_SLOT for part in edit):
            slots = {k: v for k, v in slots.items() if k < _RAW_TOOL_CALLS_SLOT}
        for part in edit:
            if part.format == _UNSET:
                slots.pop(part.ordinal, None)
            else:
                slots[part.ordinal] = part
    return [slots[k] for k in sorted(slots)]


def tail_rows(conn: Any, parent_sid: str, watermark: int, ceiling: Optional[int],
              excluded: tuple[str, str] = ("[]", "[]")) -> list[Any]:
    """The parent's active rows in ``(watermark, ceiling]`` (unbounded above for None) less ``excluded``, the JSON
    arrays of the rotation's own row ids and uids."""
    return conn.execute(_TAIL_ROWS, (parent_sid, watermark, ceiling if ceiling is not None else 1 << 62,
                                     *excluded)).fetchall()


def copy_tail(conn: Any, parent_sid: str, child_id: str, watermark: int, ceiling: Optional[int],
              call_seqs: dict[str, int], excluded: tuple[str, str] = ("[]", "[]")) -> None:
    """Copy the parent's active rows in ``(watermark, ceiling]`` after the child's handoff as fresh rows of the child,
    each as it reads now (its content edits applied); the originals stay. A live copy a carry hid on the parent (its
    content part ``model``-only, a live-carry marker on its original, which is no tail row, naming it) is copied with
    the content audience the row's other parts give it (:func:`_shown`), as legacy's clone copies the live row."""
    rows = tail_rows(conn, parent_sid, watermark, ceiling, excluded)
    if not rows:
        return
    base: dict[int, list[Part]] = {int(r[0]): [] for r in rows}
    edits: dict[int, dict[int, list[Part]]] = {}
    carried: set[int] = set()
    for mid, edit_seq, *cells in conn.execute(_TAIL_PARTS, (parent_sid, json.dumps([[r[0], r[1]] for r in rows]))):
        if edit_seq == -1:
            if mid is not None and int(mid) in base:
                carried.add(int(mid))
            continue
        part = Part(*cells)
        if edit_seq:
            edits.setdefault(int(mid), {}).setdefault(int(edit_seq), []).append(part)
        else:
            base[int(mid)].append(part)
    entries, parts = [], []
    for mid, _seq, kind, role, created_at, finish_reason, token_count, uid in rows:
        entries.append((kind, role, created_at, finish_reason, token_count, uid))
        own = _shown(base[int(mid)]) if int(mid) in carried else base[int(mid)]
        overlaid = _overlay(own, [edit for _s, edit in sorted(edits.get(int(mid), {}).items())])
        parts.append(overlaid)
    _insert(conn, child_id, entries, parts, call_seqs)


def _for_model_only(parts: Sequence[Part]) -> bool:
    meta = next((part.body for part in parts if part.ordinal == DISPLAY_METADATA_SLOT), None)
    try:
        value = json.loads(meta) if meta else None
    except ValueError:
        return False
    return isinstance(value, dict) and bool(value.get(MODEL_ONLY_DISPLAY_METADATA_KEY))


def _shown(parts: Sequence[Part]) -> list[Part]:
    """A carried copy's own parts with its hidden content part shown again: ``display`` when the row holds an
    ``api_content`` part (the model reads that instead), else ``all``, as :func:`_parts` stores a fresh row's. A row its
    own display metadata keeps for the model stays hidden."""
    if _for_model_only(parts):
        return list(parts)
    api = any(part.ordinal == SLOT_OF_CELL["api_content"][0] for part in parts)
    return [replace(part, audience="display" if api else "all")
            if part.ordinal == CONTENT_SLOT and part.audience == "model" else part for part in parts]
