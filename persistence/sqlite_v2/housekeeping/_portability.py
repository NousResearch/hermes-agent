"""Logical export and import of sessions on the sqlite-v2 schema: the ``SessionMaintenance`` verbs over whole session
rows and their messages, mixed into ``SQLiteV2SessionMaintenance`` (``maintenance.py``), which supplies ``_store``.

Export reads through the store's own verbs: a session's row is ``sessions.get`` (its 66 legacy columns from
``as_session_row``) and its messages ``messages.read_transcript`` in the view the flags ask for, so an export is the
same row and transcript every other reader serves. ``export_all`` is O(store) by contract (at most 100000 sessions);
it reads the session graph once for its order and then each session's row and transcript.

Import validates the whole payload first (the legacy rules: shape, size and count limits, typed text, JSON and number
fields, no NaN or infinity anywhere; and no folded-segment or session-alias data, which this store cannot hold) and
writes nothing on any rejection. Each new row is created as
``SessionRepository.create`` creates one (session, origin, prefix), then gets its start, end, title, view flags and
usage totals (one ``absolute`` usage entry) and its messages, appended as entries with their parts (bodies over the
spill threshold go to payloads.db first); a message exported inactive is restored archived: a compacted one under a
``prune`` cover, any other under a ``rewind`` cover; copies of one message (one uid) show once. Parent edges are linked
last, kept only when the parent exists in the store or the payload and closes no cycle.

Project membership: an imported ``project_id`` is kept only while ``set_project_check``'s injected callable says it
names an active project in this profile (``""`` is an explicit detach and is always kept); without a check installed
every other id imports as auto (None). The provider never imports the application to ask.
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from persistence import Conflict, RowVisibility, SessionId
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import MAX_TITLE_LENGTH, NewSession, sanitize_title
from persistence.core.conventions import stored_instant
from persistence.housekeeping.maintenance import (
    IMPORT_MAX_MESSAGES_PER_SESSION, IMPORT_MAX_SESSION_BYTES, IMPORT_MAX_SESSIONS, IMPORT_MAX_TOTAL_BYTES,
    IMPORT_MAX_TOTAL_MESSAGES, ForeignImportResult, ForeignOrigin, ForeignTurn, ImportResult, SessionExport,
    SessionExportRow, SessionLineageExport,
)
from session_rules.activity import session_is_active
from session_rules.session_ids import new_session_id

from .. import sql_registry
from .._backend import translated
from ..conversation._messages_append import _mirror_reactions, encode
from ..conversation._messages_compact import _carried_cells
from ..conversation._messages_display import _restated_uids, display_set
from ..conversation._messages_joins import joined_replies, with_join
from ..conversation._messages_log import append_edit, insert_entries, insert_parts
from ..conversation._messages_rewrites import _cover
from ..conversation._messages_rows import LIVE_CARRY_SLOT, Row
from ..conversation._parts import CONTENT_SLOT, Part, cells_from_parts, entry_kind, entry_role
from ..conversation._payloads import spill
from ..conversation._session_graph import Graph, last_active as read_last_active
from ..conversation._paging import read_page
from ..conversation._session_rows import build_record, drain_before_read, read_rows, totals_loader
from ..conversation._session_writes import (
    create_in_txn, is_retired, set_facets, set_title_cells, set_views,
)
from ..conversation.sessions import own_profile_name
from .projections_maint import bump_session_projection_revision

__all__ = ["SessionPortability", "set_project_check"]

_SQLITE_INT_MAX = (1 << 63) - 1
_SQLITE_INT_MIN = -(1 << 63)
_EXPORT_ALL_CAP = 100_000

_IMPORT_SESSION_TEXT_FIELDS = (
    "source", "user_id", "model", "system_prompt", "end_reason", "cwd", "git_branch", "git_repo_root",
    "billing_provider", "billing_base_url", "billing_mode", "cost_status", "cost_source", "pricing_version", "title",
    "project_id",
)
_IMPORT_MESSAGE_TEXT_FIELDS = (
    "tool_call_id", "tool_name", "effect_disposition", "finish_reason", "reasoning", "reasoning_content",
    "platform_message_id", "message_id",
)
_IMPORT_MESSAGE_JSON_FIELDS = (
    "reasoning_details", "codex_reasoning_items", "codex_message_items", "absorbed_message_uids", "tool_call_uids",
)
_IMPORT_INT_COLS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens",
                    "api_call_count")
_IMPORT_FLOAT_COLS = ("ended_at", "estimated_cost_usd", "actual_cost_usd")
_IMPORT_FLAG_COLS = ("archived", "auto_archived", "pinned", "hidden")
_MARKER_KINDS = (("_branched_from", "branch"), ("_delegate_from", "delegation"), ("_reset_from", "reset"))
# Folded-segment and session-alias data under the v2 schema's own names for it (the alias table and the segment
# columns): no exporter writes these keys, and a payload carrying one (a non-null segment, or an alias collection that
# is not empty) is refused rather than imported without it.
_SEGMENT_KEYS = ("segment", "from_segment", "origin_segment")
_ALIAS_KEYS = ("session_aliases",)

_ProjectCheck = Callable[[Path, str], bool]
_project_check: list[Optional[_ProjectCheck]] = [None]


def set_project_check(check: Optional[_ProjectCheck]) -> None:
    """Install (or with None remove) the callable that says whether ``(profile_dir, project_id)`` names an active
    project; the assembly injects the application's ``is_active_project_id``."""
    _project_check[0] = check


def _q(name: str, sql: str, *, reason: Optional[str] = None, expect: Optional[str] = None) -> str:
    return sql_registry.declare(f"portability.{name}", "admin", sql, reason=reason, expect=expect)


_SET_STARTED = _q("started", "UPDATE sessions SET created_at = ?2 WHERE id = ?1")
_SET_ENDED = _q("ended", "UPDATE sessions SET end_reason = ?3, ended_at = ?2 WHERE id = ?1")
_SET_COMPRESSION_COUNT = _q(
    "compression_count",
    """INSERT INTO session_runtime(session_id, compaction_count, updated_at) VALUES (?1, ?2, ?3)
       ON CONFLICT(session_id) DO UPDATE SET compaction_count = excluded.compaction_count,
           updated_at = excluded.updated_at""",
)
_SET_ORIGIN_TEXT = _q("origin_text", "UPDATE session_origins SET origin_text = ?2, profile_name = ?3 WHERE session_id = ?1")
_SESSION_EXISTS = _q("session_exists", "SELECT 1 FROM sessions WHERE id = ?1")
# Kept for ``authority/_runtime_commands.py`` (another file's import).
_EXISTS = _SESSION_EXISTS
# Touches state.db, projections.db and payloads.db in one statement: SQLite opens the read transaction of every file a
# statement reads before it runs, so an export's snapshot pins all three at once (three primary-key seeks).
_EXPORT_PIN = _q("export.pin", """SELECT EXISTS (SELECT 1 FROM sessions WHERE id = ?1),
       EXISTS (SELECT 1 FROM pj.session_rollup WHERE session_id = ?1), EXISTS (SELECT 1 FROM pl.payloads WHERE sha256 = ?1)""")
_ANNOUNCED = _q("export.announced", """SELECT x.message_id, x.author, x.at FROM reactions x INDEXED BY reactions_session
    CROSS JOIN reaction_takes t ON t.reaction_id = x.id WHERE x.session_id = ?1""")
_TITLE_TAKEN = _q("title_taken", "SELECT 1 FROM sessions INDEXED BY sessions_title WHERE title = ?1 LIMIT 1")
_PARENT_OF = _q("parent_of", "SELECT from_session_id FROM links WHERE session_id = ?1")
_LINK = _q("link", """INSERT INTO links(session_id, kind, from_session_id, created_at) VALUES (?1, ?2, ?3, ?4)
    ON CONFLICT(session_id) DO UPDATE SET kind = excluded.kind, from_session_id = excluded.from_session_id""")
_ABSOLUTE = _q("absolute_usage", """INSERT INTO usage(session_id, entry, at, model, billing_provider, billing_base_url,
        billing_mode, api_calls, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, reasoning_tokens,
        estimated_cost_usd, actual_cost_usd, cost_status, cost_source, pricing_version)
    VALUES (?1, 'absolute', ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)""")
_FOREIGN_CANDIDATES = _q("foreign", """SELECT session_id, origin_text FROM session_origins INDEXED BY session_origins_source
    WHERE source = ?1 AND origin_text IS NOT NULL""",
    reason="one source's sessions by session_origins_source (a foreign tool's imports)", expect="session_origins_source")


# ------------------------------------------------------------------ validation (the legacy rules, pure Python)

def _epoch(value: Any, *, session_id: Optional[str] = None, field: str = "timestamp") -> Optional[float]:
    instant = stored_instant(value, session_id=session_id, field=field)
    return None if instant is None else instant.timestamp()


def _text_or_none(value: Any, field: str) -> Optional[str]:
    if value is None or isinstance(value, str):
        return value
    raise ValueError(f"{field} must be a string")


def _int_or_none(value: Any, field: str) -> Optional[int]:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an integer") from exc


def _non_finite_path(value: Any, path: str) -> Optional[str]:
    """The first path of a NaN or infinite number anywhere in decoded JSON data, else None (iterative)."""
    pending = [(value, path)]
    while pending:
        current, current_path = pending.pop()
        if isinstance(current, float) and not math.isfinite(current):
            return current_path
        if isinstance(current, dict):
            pending.extend((child, f"{current_path}.{key}") for key, child in current.items())
        elif isinstance(current, list):
            pending.extend((child, f"{current_path}[{key}]") for key, child in enumerate(current))
    return None


def _load_json(value: str, path: str) -> Any:
    parsed = json.loads(value)
    if (bad := _non_finite_path(parsed, path)) is not None:
        raise ValueError(f"non-finite number at {bad}")
    return parsed


def _json_object_or_none(value: Any, field: str) -> Optional[dict]:
    if value is None:
        return None
    path = f"session.{field}"
    if isinstance(value, str):
        try:
            parsed = _load_json(value, path)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{field} must be valid JSON") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"{field} must be a JSON object")
        return parsed
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a JSON object")
    if _non_finite_path(value, path) is not None:
        raise ValueError(f"non-finite number at {path}")
    try:
        json.dumps(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be JSON serializable") from exc
    return dict(value)


def _coerce_or(value: Any, cast: Callable[[Any], Any], default: Any) -> Any:
    try:
        return default if value is None else cast(value)
    except (TypeError, ValueError):
        return default


def _int_or_bounded(value: Any, default: int) -> int:
    number = _coerce_or(value, int, default)
    if number is None or isinstance(number, bool) or not (_SQLITE_INT_MIN <= number <= _SQLITE_INT_MAX):
        return default
    return number


def _float_or_finite(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _refuse_segment_data(raw: Mapping[str, Any], path: str) -> None:
    """Refuse, loudly, a session or message object that carries folded-segment or session-alias data: any non-null
    segment value, or an alias collection that is not empty."""
    for key in (*_SEGMENT_KEYS, *_ALIAS_KEYS):
        value = raw.get(key)
        if value is not None and (key in _SEGMENT_KEYS or value not in ([], {})):
            raise ValueError(f"{path}.{key} carries folded-segment or session-alias data, which this store does not "
                             "hold: remove the field and import again")


def _normalize_message(message: dict[str, Any], index: int) -> dict[str, Any]:
    _refuse_segment_data(message, f"session.messages[{index}]")
    clean = dict(message)
    role = clean.get("role")
    if not isinstance(role, str) or not role:
        raise ValueError(f"messages[{index}].role must be a non-empty string")
    for field in _IMPORT_MESSAGE_TEXT_FIELDS:
        clean[field] = _text_or_none(clean.get(field), field)
    token_count = _int_or_none(clean.get("token_count"), "token_count")
    if token_count is not None and not (_SQLITE_INT_MIN <= token_count <= _SQLITE_INT_MAX):
        raise ValueError("token_count is outside SQLite's integer range")
    clean["token_count"] = token_count
    path = f"session.messages[{index}]"
    timestamp = clean.get("timestamp")
    if timestamp is not None and _epoch(timestamp, field="messages[].timestamp") is None:
        raise ValueError(f"{path}.timestamp must be a supported Unix timestamp")
    content = clean.get("content")
    if isinstance(content, int) and not isinstance(content, bool) and not (_SQLITE_INT_MIN <= content <= _SQLITE_INT_MAX):
        raise ValueError(f"{path}.content is outside SQLite's integer range")
    if isinstance(content, float) and not math.isfinite(content):
        raise ValueError(f"non-finite number at {path}.content")
    if isinstance(content, (bytes, bytearray)):
        raise ValueError(f"{path}.content must be a string, list, object, finite number, or null")
    for field in _IMPORT_MESSAGE_JSON_FIELDS:
        value = clean.get(field)
        if isinstance(value, str):
            try:
                _load_json(value, f"{path}.{field}")
            except json.JSONDecodeError:
                pass
        elif value is not None and (bad := _non_finite_path(value, f"{path}.{field}")) is not None:
            raise ValueError(f"non-finite number at {bad}")
    return clean


def _normalize_session(raw: dict[str, Any], session_id: str, messages: list) -> dict[str, Any]:
    _refuse_segment_data(raw, "session")
    clean = dict(raw)
    clean["id"] = session_id
    clean["model_config"] = _json_object_or_none(clean.get("model_config"), "model_config")
    for field in ("parent_session_id", *_IMPORT_SESSION_TEXT_FIELDS):
        clean[field] = _text_or_none(clean.get(field), field)
    started = clean.get("started_at")
    if started is not None and _epoch(started, field="started_at") is None:
        raise ValueError("session.started_at must be a supported Unix timestamp")
    for field in _IMPORT_FLOAT_COLS:
        value = clean.get(field)
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"non-finite number at session.{field}")
    for field in _IMPORT_INT_COLS:
        value = clean.get(field)
        if isinstance(value, int) and not isinstance(value, bool) and not (_SQLITE_INT_MIN <= value <= _SQLITE_INT_MAX):
            raise ValueError(f"{field} is outside SQLite's integer range")
    return {"session": clean, "messages": [_normalize_message(m, i) for i, m in enumerate(messages)]}


def _validate_session(raw: Any, session_id: str, seen: set, totals: dict[str, int]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("session must be an object")
    if not session_id:
        raise ValueError("session id is required")
    if session_id in seen:
        raise ValueError("duplicate session id")
    # Launchers write the id into script lines (Desktop's Open in Terminal); a line break would split one.
    if any(ord(char) < 0x20 or 0x7F <= ord(char) <= 0x9F for char in session_id):
        raise ValueError("session id contains control characters")
    messages = raw.get("messages") or []
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")
    if len(messages) > IMPORT_MAX_MESSAGES_PER_SESSION:
        raise ValueError("messages exceeds the per-session import limit")
    if any(not isinstance(m, dict) for m in messages):
        raise ValueError("messages must contain only objects")
    try:
        measured = {k: v for k, v in raw.items() if k != "timings"}
        size = len(json.dumps(measured, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    except (TypeError, ValueError):
        raise ValueError("session must be JSON serializable") from None
    if size > IMPORT_MAX_SESSION_BYTES:
        raise ValueError("session exceeds the import size limit")
    totals["bytes"] += size
    if totals["bytes"] > IMPORT_MAX_TOTAL_BYTES:
        raise ValueError("import exceeds the total size limit")
    item = _normalize_session(raw, session_id, messages)
    totals["messages"] += len(item["messages"])
    if totals["messages"] > IMPORT_MAX_TOTAL_MESSAGES:
        raise ValueError("messages exceeds the total import limit")
    return item


def validate_payload(sessions: Sequence[Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``(normalized items, errors)``: every rejected entry reported as ``{"index", "error"[, "session_id"]}``."""
    normalized: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    seen: set[str] = set()
    totals = {"messages": 0, "bytes": 0}
    for index, raw in enumerate(sessions):
        session_id = str(raw.get("id") or "").strip() if isinstance(raw, dict) else ""
        try:
            item = _validate_session(raw, session_id, seen, totals)
        except ValueError as exc:
            error: dict[str, Any] = {"index": index, "error": str(exc)}
            if session_id:
                error["session_id"] = session_id
            errors.append(error)
            continue
        seen.add(session_id)
        normalized.append({"index": index, **item})
    return normalized, errors


def _membership(value: Optional[str], profile_dir: Path) -> Optional[str]:
    """The membership an imported row keeps here: an explicit detach (``""``), or a project id the injected check
    says is active in this profile; anything else imports as auto (None)."""
    if value == "":
        return ""
    check = _project_check[0]
    return value if value and check is not None and check(profile_dir, value) else None


# ------------------------------------------------------------------ writing one imported row

def _new_message(message: Mapping[str, Any]) -> NewMessage:
    live = dict(message)
    for key in _IMPORT_MESSAGE_JSON_FIELDS:
        value = live.get(key)
        if isinstance(value, str):
            try:
                live[key] = json.loads(value)
            except ValueError:
                pass
    live.pop("_row_id", None)
    live.pop("_db_row_snapshot", None)
    return NewMessage.from_live(live)


def _encoded(holder: Any, messages: Sequence[Mapping[str, Any]]) -> tuple[list[NewMessage], list[Any], list[Any]]:
    """The import's messages as rows to write: their uids and parts, bodies over the spill threshold already written
    to payloads.db (its own transaction, before the state write names them)."""
    rows = [_new_message(m) for m in messages]
    uids, parts = encode(rows)
    return rows, uids, spill(holder, parts, patience_s=60.0)


def _at(timestamp: Any, default: float) -> float:
    """A message's stored time: its own when it has a supported one (epoch zero included), else ``default``."""
    at = _epoch(timestamp)
    return default if at is None else at


def _shown_once(session_id: str, messages: Sequence[Mapping[str, Any]], entries: Sequence[tuple],
                parts: Sequence[Any]) -> tuple[list[Any], list[tuple[int, int, list[Part]]]]:
    """The rows' parts with every copy a display does not show hidden, and ``(first, copy, cells)`` (row indexes) for
    each message shown in its first row's place as a later copy. An export lists a compacted message as its archived
    row and the copy the compaction kept, both under one uid; the store shows it once, as its own compaction writes it
    (``_messages_compact``): the first row shown with the copy's cells, the copy hidden."""
    hidden = list(parts)
    keys = [entry[5] for entry in entries]
    if len(set(keys)) == len(keys) and not any(m.get("absorbed_message_uids") for m in messages):
        return hidden, []                                 # no uid twice, and no summary standing for another message
    probes = []
    for index, (message, (kind, role, at, finish, tokens, uid), own) in enumerate(zip(messages, entries, parts)):
        visibility = (RowVisibility.ACTIVE if _coerce_or(message.get("active"), int, 1) else
                      RowVisibility.COMPACTION_ARCHIVED if _coerce_or(message.get("compacted"), int, 0) else
                      RowVisibility.REWOUND)
        cells = cells_from_parts({"role": role, "created_at": at, "token_count": tokens, "finish_reason": finish,
                                  "legacy_uid": uid, "kind": kind}, own)
        probes.append(Row(id=index, session_id=session_id, seq=index, kind=kind, cells=cells, visibility=visibility,
                          revision=0, parts=list(own)))
    places: dict[int, int] = {}
    keep, carried = set(), []
    for row in display_set(probes, sort_positions=places):
        first = probes[places[row.id]]
        frame = bool(row.cells.get("_compressed_summary") or _restated_uids(row))
        if first.id == row.id or (first.role != row.role and not frame):  # an edit carries every cell but its role
            keep.add(row.id)
            continue
        keep.add(first.id)                                # a summary or restatement carries none (``_messages_compact``)
        carried.append((first.id, row.id, [] if frame else _carried_cells(first, row.parts, row.parts)))
    for probe in probes:
        if probe.id not in keep and probe.visibility is not RowVisibility.REWOUND:
            hidden[probe.id] = [dataclasses.replace(part, audience="model") if part.ordinal == CONTENT_SLOT else part
                                for part in probe.parts]
    for join, replies in joined_replies(None, probes).items():
        for reply in replies:                             # shown in place of a live join (``_messages_joins``)
            hidden[reply.id] = with_join(hidden[reply.id], probes[join].cells["message_uid"])
    return hidden, carried


def _write_messages(conn: Any, session_id: str, messages: Sequence[Mapping[str, Any]], rows: Sequence[NewMessage],
                    uids: Sequence[Any], parts: Sequence[Any], now: float) -> None:
    if not rows:
        return
    entries = [(entry_kind(m), entry_role(m.role), _at(m.timestamp, now), m.finish_reason,
                m.token_count if type(m.token_count) is int else None, u.message_uid) for m, u in zip(rows, uids)]
    parts, carried = _shown_once(session_id, messages, entries, parts)
    placed = insert_entries(conn, session_id, entries)
    call_seqs: dict[str, int] = {}
    batch = []
    for (mid, seq), p in zip(placed, parts):
        batch.append((mid, seq, p, dict(call_seqs)))
        call_seqs.update({part.call_id: seq for part in p if part.kind == "tool_call" and part.call_id})
    insert_parts(conn, session_id, batch)
    _mirror_reactions(conn, session_id, [(mid, m) for (mid, _seq), m in zip(placed, rows)], now)
    # A row exported inactive stays inactive and out of the counters: compacted under a prune cover, any other under a
    # rewind cover.
    for (_mid, seq), message in zip(placed, messages):
        if not _coerce_or(message.get("active"), int, 1):
            kind = "prune" if _coerce_or(message.get("compacted"), int, 0) else "rewind"
            _cover(conn, session_id, kind, seq, seq, now)
    for first, copy, cells in carried:
        live = _coerce_or(messages[copy].get("active"), int, 1)
        marker = [Part(LIVE_CARRY_SLOT, "annotation", "plain", audience="display", body=str(placed[copy][0]))] if live else []
        if marker or cells:
            append_edit(conn, session_id, placed[first][1], "display", [*marker, *cells], now=now)


def _suffixed(title: str, session_id: str) -> str:
    suffix = f" ({session_id[-12:]})"
    return title[:MAX_TITLE_LENGTH - len(suffix)] + suffix


def _import_title(conn: Any, title: Any, session_id: str) -> Optional[str]:
    """The stored form of a given title: one over the limit is cut, with the id's tail when the cut title is taken."""
    if not isinstance(title, str):
        return None
    text = " ".join(title.split())
    stored = sanitize_title(text[:MAX_TITLE_LENGTH])
    if stored and len(text) > MAX_TITLE_LENGTH and conn.execute(_TITLE_TAKEN, (stored,)).fetchone():
        return _suffixed(stored, session_id)
    return stored


def _write_row(conn: Any, raw: Mapping[str, Any], messages: Sequence[Mapping[str, Any]], encoded: tuple,
               session_id: str, *, own_profile: Optional[str], project_id: Optional[str], now: float) -> None:
    """Insert one normalized session and its messages."""
    source = str(raw.get("source") or "import")
    config = raw.get("model_config")
    create_in_txn(conn, NewSession(SessionId(session_id), source, model=raw.get("model"), cwd=raw.get("cwd"),
                                   git_repo_root=raw.get("git_repo_root"), user_id=raw.get("user_id"),
                                   model_config=config, system_prompt=raw.get("system_prompt")),
                  own_profile=own_profile, now=now)
    started = _epoch(raw.get("started_at"), session_id=session_id, field="started_at")
    conn.execute(_SET_STARTED, (session_id, now if started is None else started))
    bump_session_projection_revision(conn)
    ended = _float_or_finite(raw.get("ended_at"))
    if ended is not None or raw.get("end_reason") is not None:
        conn.execute(_SET_ENDED, (session_id, ended, raw.get("end_reason")))
    row = read_rows(conn, [session_id])[0]
    if raw.get("git_branch") is not None:
        set_facets(conn, row, {"git_branch": raw.get("git_branch")}, "import", now=now)
    title = _import_title(conn, raw.get("title"), session_id)
    if title:
        set_title_cells(conn, row, title, None)
    flags = {col: 1 if _coerce_or(raw.get(col), int, 0) else 0 for col in _IMPORT_FLAG_COLS}
    if flags["archived"]:
        set_views(conn, [session_id], now, archived="auto" if flags["auto_archived"] else "user")
    if flags["pinned"] or flags["hidden"]:
        set_views(conn, [session_id], now, pinned=flags["pinned"], hidden=flags["hidden"])
    if project_id is not None:
        set_views(conn, [session_id], now, project_id=project_id)
    comp_count = max(0, _int_or_bounded(raw.get("compression_count"), 0))
    if comp_count:
        conn.execute(_SET_COMPRESSION_COUNT, (session_id, comp_count, now))
    totals = {col: _int_or_bounded(raw.get(col), 0) for col in _IMPORT_INT_COLS}
    costs = {col: _float_or_finite(raw.get(col)) for col in ("estimated_cost_usd", "actual_cost_usd")}
    if any(totals.values()) or any(v is not None for v in costs.values()):
        conn.execute(_ABSOLUTE, (session_id, now, raw.get("model"), raw.get("billing_provider"),
                                 raw.get("billing_base_url"), raw.get("billing_mode"), totals["api_call_count"],
                                 totals["input_tokens"], totals["output_tokens"], totals["cache_read_tokens"],
                                 totals["cache_write_tokens"], totals["reasoning_tokens"], costs["estimated_cost_usd"],
                                 costs["actual_cost_usd"], raw.get("cost_status"), raw.get("cost_source"),
                                 raw.get("pricing_version")))
    _write_messages(conn, session_id, messages, *encoded, now)


def _link_kind(config: Optional[Mapping[str, Any]], parent_id: str) -> str:
    for key, kind in _MARKER_KINDS:
        if (config or {}).get(key) == parent_id:
            return kind
    return "continuation"


def _attach_parents(conn: Any, edges: Sequence[tuple[str, str, str]], now: float) -> int:
    """Link imported children to their parent when it exists (in the store or the payload) and closes no cycle;
    returns the detached count. Only the closing edge of a cycle is dropped."""
    parent_by_child = {child: parent for child, parent, _kind in edges}

    def cycle(child: str, parent: str) -> bool:
        seen = {child}
        current: Optional[str] = parent
        while current:
            if current in seen:
                return True
            seen.add(current)
            if current in parent_by_child:
                current = parent_by_child[current]
                continue
            found = conn.execute(_PARENT_OF, (current,)).fetchone()
            current = found[0] if found else None
        return False

    detached = 0
    for child, parent, kind in edges:
        if conn.execute(_SESSION_EXISTS, (parent,)).fetchone() and not cycle(child, parent):
            conn.execute(_LINK, (child, kind, parent, now))
            bump_session_projection_revision(conn)
        else:
            parent_by_child.pop(child, None)
            detached += 1
    return detached


def _usage_owed(holder: Any, session_id: str) -> bool:
    """Whether the holder's usage buffer still owes ``session_id`` a row (queued, or claimed by an uncommitted flush):
    what ``drain_usage(session_id)`` would wait for or write."""
    buffer = holder.usage_buffer
    return any(buffer.outstanding(session_id, through=buffer.last_id()))


def _find_foreign(conn: Any, origin: Mapping[str, Any]) -> Optional[str]:
    for session_id, text in conn.execute(_FOREIGN_CANDIDATES, (origin["tool"],)).fetchall():
        try:
            stored = json.loads(text)
        except ValueError:
            continue
        imported = stored.get("imported_from") if isinstance(stored, dict) else None
        if not isinstance(imported, dict) or imported.get("tool") != origin["tool"]:
            continue
        foreign = origin.get("foreign_session_id")
        if (foreign and foreign == imported.get("foreign_session_id")) or (
                not foreign and imported.get("path") == origin["path"]):
            return str(session_id)
    return None


def _with_announced(conn: Any, session_id: str, messages: Sequence[Any]) -> Sequence[Any]:
    """``messages`` with ``seen`` on each reaction the agent was told about, as the current store's export has it: an
    import then does not announce it again. Read only for a transcript holding a reaction."""
    if not any((m.display_metadata or {}).get("reactions") for m in messages):
        return messages
    taken = {tuple(row) for row in conn.execute(_ANNOUNCED, (session_id,))}
    out = []
    for message in messages:
        listed = (message.display_metadata or {}).get("reactions")
        if isinstance(listed, list):
            message = dataclasses.replace(message, display_metadata={**message.display_metadata, "reactions": [
                {**item, "seen": True} if isinstance(item, dict)
                and (message.id, item.get("author"), item.get("at")) in taken else item for item in listed]})
        out.append(message)
    return out


# ------------------------------------------------------------------ the mixin

class SessionPortability:
    """Export, import and foreign-import verbs; ``SQLiteV2SessionMaintenance`` sets ``_store``."""

    _store: Any

    def _export(self, session_id: str, include_compacted: bool, include_inactive: bool,
                last_active: Optional[float] = None) -> Optional[SessionExport]:
        # The session row, its lazy totals and the transcript are read in one snapshot, so the exported counts and
        # messages describe one instant: ``_EXPORT_PIN`` opens the read transaction of all three files at once (a
        # deferred BEGIN pins each file at its first read). Usage the buffer still owes the session is drained first
        # (``sessions.get``'s record drains on its first usage read), before the snapshot opens, so the snapshot holds
        # what the drain wrote; only a session the store holds is drained (one primary-key probe, no row read), as a
        # drain may create the row it flushes to. The buffer is checked again inside the snapshot: usage queued between
        # the check and the snapshot (the snapshot may hold a later commit) is drained and the snapshot read again,
        # once, so the row is read once unless that race happens.
        holder = self._store.holder()
        if not session_id:
            return None
        view = TranscriptView.ALL if include_inactive else (
            TranscriptView.DISPLAY if include_compacted else TranscriptView.ACTIVE)
        drain = drain_before_read(holder)
        drained = False
        if drain and _usage_owed(holder, session_id):
            with translated(), holder.read(snapshot=False) as conn:
                drained = conn.execute(_SESSION_EXISTS, (session_id,)).fetchone() is not None
            if drained:
                holder.drain_usage(session_id)
        while True:
            with translated(), holder.read(snapshot=True) as conn:
                conn.execute(_EXPORT_PIN, (session_id,)).fetchone()
                found = read_rows(conn, [session_id])
                if not found:
                    return None
                if not drain or drained or not _usage_owed(holder, session_id):
                    record = build_record(found[0], loader=totals_loader(holder, found[0], conn=conn))
                    # The 66 stored cells straight into the export row (``as_session_row`` without its marker merge).
                    cells: dict[str, Any] = dict(record._row_cells())
                    row = SessionExportRow(**cells, last_active=last_active,
                                           reset_from=record.reset_from or None,
                                           branched_from=record.branched_from or None)
                    # A session that is not active exports no turn clock: its process was killed mid-turn (main
                    # bf36de2f71f). Only a row holding a clock reads its recency, when the caller has none.
                    if row.turn_started_at is not None and not session_is_active(
                            row.ended_at, read_last_active(conn, session_id) if last_active is None else last_active,
                            time.time()):
                        row = dataclasses.replace(row, turn_started_at=None)
                    messages = _with_announced(conn, session_id, read_page(conn, session_id, TranscriptRead(view=view)).rows)
                    break
            holder.drain_usage(session_id)
            drained = True
        return SessionExport(session=row, messages=tuple(messages))

    def export_session(self, session_id: SessionId, include_compacted: bool = False,
                       include_inactive: bool = False) -> Optional[SessionExport]:
        return self._export(str(session_id), include_compacted, include_inactive)

    def export_session_lineage(self, session_id: SessionId, include_compacted: bool = False,
                               include_inactive: bool = False) -> Optional[SessionLineageExport]:
        with translated(), self._store.holder().read(snapshot=True) as conn:
            graph = Graph.lazy(conn)
            if graph.get(str(session_id)) is None:
                return None
            ancestors = [str(session_id)]
            while (parent := graph.continued_parent(graph.get(ancestors[-1]))) and parent not in ancestors:
                ancestors.append(parent)
            lineage = [*reversed(ancestors)]
            while (child := next((kid for kid in graph.continuation_kids(lineage[-1]) if kid not in lineage
                                  and graph.continued_parent(graph.get(kid)) == lineage[-1]), None)) is not None:
                lineage.append(child)
        segments = tuple(seg for seg in (self._export(sid, include_compacted, include_inactive) for sid in lineage)
                         if seg is not None)
        if not segments:
            return None
        messages = tuple(m for seg in segments for m in seg.messages)
        return SessionLineageExport(segments=segments, lineage_session_ids=tuple(s.session.id for s in segments),
                                    message_count=len(messages), messages=messages)

    def export_all(self, source: Optional[str] = None, include_compacted: bool = False,
                   include_inactive: bool = False) -> tuple[SessionExport, ...]:
        with translated(), self._store.holder().read(snapshot=True) as conn:
            nodes = [n for n in Graph(conn).values() if source is None or n.source == source]
        stamps = {n.id: n.last_active() for n in nodes}
        nodes.sort(key=lambda n: (stamps[n.id] is not None, stamps[n.id] or 0.0, n.started, n.id), reverse=True)
        out = []
        for node in nodes[:_EXPORT_ALL_CAP]:
            exported = self._export(node.id, include_compacted, include_inactive, last_active=stamps[node.id])
            if exported is not None:
                out.append(exported)
        return tuple(out)

    def import_sessions(self, sessions: Sequence[Mapping[str, Any]]) -> ImportResult:
        if not isinstance(sessions, (list, tuple)):
            raise ValueError("sessions must be a list")
        if len(sessions) > IMPORT_MAX_SESSIONS:
            raise ValueError(f"sessions must contain at most {IMPORT_MAX_SESSIONS} entries")
        normalized, errors = validate_payload(list(sessions))
        if errors:
            return ImportResult(ok=False, imported=0, skipped=0, detached=0, errors=tuple(errors))
        store = self._store
        holder = store.holder()
        profile_dir = store.scope.profile_dir
        own = None
        items = [(item, str(item["session"]["id"]).strip()) for item in normalized]
        memberships = {sid: _membership(item["session"].get("project_id"), profile_dir) for item, sid in items}
        with translated():
            encoded = {sid: _encoded(holder, item["messages"]) for item, sid in items}

        def write(conn: Any) -> ImportResult:
            now = time.time()
            if deleted := [sid for _item, sid in items if is_retired(conn, sid)]:
                return ImportResult(ok=False, imported=0, skipped=0, detached=0, errors=tuple(
                    f"session {sid} was deleted here; a deleted session is not restored" for sid in deleted))
            imported: list[SessionId] = []
            skipped: list[SessionId] = []
            edges: list[tuple[str, str, str]] = []
            for item, sid in items:
                if conn.execute(_SESSION_EXISTS, (sid,)).fetchone():
                    skipped.append(SessionId(sid))
                    continue
                raw = item["session"]
                _write_row(conn, raw, item["messages"], encoded[sid], sid, own_profile=own,
                           project_id=memberships[sid], now=now)
                parent = str(raw.get("parent_session_id") or "").strip()
                if parent:
                    edges.append((sid, parent, _link_kind(raw.get("model_config"), parent)))
                imported.append(SessionId(sid))
            return ImportResult(ok=True, imported=len(imported), skipped=len(skipped),
                                detached=_attach_parents(conn, edges, now), imported_ids=tuple(imported),
                                skipped_ids=tuple(skipped))
        with translated():
            return holder.write(write)

    def find_foreign_import(self, origin: ForeignOrigin) -> Optional[SessionId]:
        with translated(), self._store.holder().read() as conn:
            found = _find_foreign(conn, origin.as_dict())
        return None if found is None else SessionId(found)

    def import_foreign_history(self, origin: ForeignOrigin, messages: Sequence[ForeignTurn], *, title: str,
                               cwd: Optional[str], profile: str) -> ForeignImportResult:
        """Adopt or mint a foreign snapshot in one transaction, its provenance included."""
        origin_cells = origin.as_dict()
        session_id = new_session_id(hex_len=12)
        normalized, errors = validate_payload([{
            "id": session_id, "source": origin_cells["tool"], "title": title, "cwd": cwd,
            "messages": [{"role": turn.role, "content": turn.content} for turn in messages]}])
        if errors:
            raise ValueError(errors[0]["error"])
        item = normalized[0]
        holder = self._store.holder()
        own = own_profile_name(self._store.store_path)
        with translated():
            encoded = _encoded(holder, item["messages"])

        def write(conn: Any) -> ForeignImportResult:
            if existing := _find_foreign(conn, origin_cells):
                return ForeignImportResult(session_id=SessionId(existing), already_imported=True)
            if conn.execute(_SESSION_EXISTS, (session_id,)).fetchone() or is_retired(conn, session_id):
                raise Conflict("session", session_id)
            raw = dict(item["session"])
            stored = sanitize_title(" ".join(title.split())[:MAX_TITLE_LENGTH])
            if stored and conn.execute(_TITLE_TAKEN, (stored,)).fetchone():
                raw["title"] = _suffixed(stored, session_id)
            _write_row(conn, raw, item["messages"], encoded, session_id, own_profile=own, project_id=None,
                       now=time.time())
            conn.execute(_SET_ORIGIN_TEXT, (session_id, json.dumps({"imported_from": origin_cells}), profile))
            bump_session_projection_revision(conn)
            return ForeignImportResult(session_id=SessionId(session_id), already_imported=False)
        with translated():
            return holder.write(write)
