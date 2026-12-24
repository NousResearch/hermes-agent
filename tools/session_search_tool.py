#!/usr/bin/env python3
"""Session Search Tool - long-term conversation recall over the SQLite session DB.

Single-shape tool; the mode is inferred from the args: DISCOVERY (``query``;
FTS5 deduped by lineage, adaptive detail hydrates only the top result),
SCROLL (``session_id`` + ``around_message_id``; ±window around the anchor),
SEARCH-IN-SESSION (``query`` + ``session_id``; FTS5 scoped to that session's
compression lineage, one result per matching message), READ (``session_id``
alone; whole session or head/tail), BROWSE (no args).
No LLM calls — every shape returns actual DB messages.
"""

import heapq
import json
import logging
import re
import time
from contextlib import ExitStack
from itertools import islice, zip_longest
from pathlib import Path
from datetime import datetime, timezone, UTC
from typing import Any, Collection, Dict, List, Optional, Union

from agent.message_metadata import DATA_USE
from agent.redact import redact_derived_text
from hermes_time import safe_strftime
from persistence import MessageId, RowVisibility
from persistence.conversation.messages import MessageRecord, MessageStorageState, TranscriptRead, TranscriptRow, TranscriptView
from persistence.conversation.search import SearchHit, SearchSort, SenderScope
from persistence.conversation.sessions import BOUNDARY_END_REASONS, PREVIEW_MAX_CHARS, RecentBrowseQuery, SessionRecord
from session_rules.turns import STEER_DISPLAY_KIND, project_compaction_message_for_display, steer_display_text, user_originated_turn_view
from tools.connectors.data_use import record_data_use
from gateway.session_context import get_session_env
from hermes_cli.config import cfg_get
from hermes_cli.config_store import ConfigLayer, ConfigStore, OnReadError

# Hidden from browsing/searching — integrations (HERMES_SESSION_SOURCE=tool), delegate
# subagent runs, kanban workers are not the user's history.
_HIDDEN_SESSION_SOURCES = ("kanban", "subagent", "tool")
# Searchable but DEMOTED below interactive sessions: cron vocabulary dominates bare
# BM25 and starves out the user's own sessions ("recall blindness").
# Automation sources that are kept searchable but DEMOTED below interactive sessions in discover ranking.
# Cron jobs run on a schedule and accumulate large volumes of repetitive vocabulary (recurring project
# names, dates, "session", summaries); under bare BM25 they dominate the top-N FTS rows and starve out the
# user's own interactive sessions, producing "recall blindness" where only cron sessions surface (#19434).
# Demoting — not excluding — keeps cron content reachable when it's the only match, while interactive
# sessions always win when both match.
_DEMOTED_SESSION_SOURCES = ("cron",)

# Read-shape per-message content cap. #69334 capped discovery bookends (1200) and
# scroll windows (4000) but left ``_read_session`` returning whole messages, so a
# single archived tool result stored as a message could come back verbatim - one
# read returned 74K chars and took a request from ~50K to ~89K tokens in a step.
# Bounding message COUNT (head/tail) is not enough when content per message is
# unbounded; the agent can scroll around a message for detail (#114344).
_READ_MAX_CONTENT = 2000
# Scroll caps (#147548): a window=10 scroll on a real 440K-message store ran p90 100K chars, half of
# it tool output, and past the tool-result budget it spilled to a preview without the anchor.
_SCROLL_TOOL_ROW_MAX, _SCROLL_TEXT_MAX = 1500, 8000
# Stored tool-call arguments (whole file bodies, heredocs) are uncapped: one 8-result discovery
# returned 152K chars, 118K of it tool_calls JSON. The anchor row keeps more of its own call.
_TOOL_ARGS_PREVIEW, _ANCHOR_TOOL_ARGS_MAX = 200, 2000
# Asked for "the resume command" in 7 of 81 recall requests; agents then queried state.db for the
# compression children because nothing said a resume follows the lineage (resolve_resume_target).
_RESUME_HINT = ("To resume one: `hermes --resume <session_id>`; it opens the latest continuation, "
                "so any session_id from its lineage works.")
# FTS rows scanned before dedup-by-lineage — well above the distinct sessions a query
# returns, so interactive matches buried under cron hits survive the demotion pass.
_DISCOVER_SCAN_LIMIT = 300
# exclude_session_ids: ids already inspected this task; capped so a runaway list can't fan out lineage walks.
_EXCLUDE_SESSION_IDS_CAP = 20
# Relative time bounds: "7d" / "24h" / "2w" = now minus N hours/days/weeks.
_RELATIVE_BOUND_RE = re.compile(r"^(\d+)\s*(h|d|w)$", re.IGNORECASE)
_RELATIVE_UNIT_SECONDS = {"h": 3600, "d": 86400, "w": 604800}
# Raw FTS rows are only a plan input; the response hydrates its own window/bookends.
_DISCOVER_SEARCH_FIELDS = ("id", "session_id", "role", "snippet", "timestamp", "source", "model", "session_started")
# Compaction handoff summaries (agent/context_compressor.py); excluded from bookends.
_COMPACTION_PREFIXES = ("[CONTEXT COMPACTION", "[CONTEXT SUMMARY]:")
# /new, /reset, idle/daily expiry and CLI /new ("new_session") end the predecessor WITHOUT
# carrying its transcript forward — unlike compression continuations and live delegation
# children. The store's boundary set, so the two cannot drift.
_FRESH_RESET_END_REASONS = BOUNDARY_END_REASONS


def _quiet(fn, default, msg, *log_args, with_exc: bool = False):
    """``fn()``, or *default* after debug-logging *msg* (+ the exception when *with_exc*)."""
    try:
        return fn()
    except Exception as e:
        logging.debug(msg, *(log_args + (e,) if with_exc else log_args), exc_info=True)
        return default


def _loud(fn, log_msg, error_prefix, *log_args):
    """``(fn(), None)``, or ``(None, tool_error_json)`` after an error-level log — for DB
    calls whose failure the model must see."""
    try:
        return fn(), None
    except Exception as e:
        logging.error(log_msg, *log_args, e, exc_info=True)
        return None, tool_error(f"{error_prefix}: {e}", success=False)


def _format_timestamp(ts: float | str | None) -> str:
    """Unix timestamp -> readable date; ISO strings pass through; "unknown" for None."""
    if ts is None:
        return "unknown"
    if isinstance(ts, str) and not ts.replace(".", "").replace("-", "").isdigit():
        return ts
    return _quiet(lambda: safe_strftime(datetime.fromtimestamp(float(ts)), "%B %d, %Y at %I:%M %p"), str(ts),
                  "Failed to format timestamp %s: %s", ts, with_exc=True)


def _get_session_meta(persistence, session_id: str) -> Optional[SessionRecord]:
    """``sessions.get`` that degrades to None on error."""
    return _quiet(lambda: persistence.sessions.get(session_id), None,
                  "get_session failed for %s: %s", session_id, with_exc=True)


def _session_meta_block(meta: SessionRecord) -> dict[str, Any]:
    return {"when": _format_timestamp(meta.started_at), "source": meta.source,
            "model": meta.model, "title": redact_derived_text(meta.title)}


def _ok(**payload) -> str:
    _record_returned_data_use(payload)
    return json.dumps({"success": True, **payload}, ensure_ascii=False)


def _record_returned_data_use(value: Any) -> None:
    """Record the stored ``data_use`` of every row this response returns, and keep it off the model-visible text:
    a recalled connector result binds the asking turn as it bound the turn that fetched it."""
    if isinstance(value, dict):
        record_data_use(value.pop(DATA_USE, None) or ())
        value = list(value.values())
    for item in value if isinstance(value, list) else ():
        _record_returned_data_use(item)


def _is_compaction_summary(content: str) -> bool:
    return bool(content) and content.lstrip().startswith(_COMPACTION_PREFIXES)


def _resolve_to_parent(persistence, session_id: str) -> tuple[str, bool]:
    """Walk parent_session_id to the root -> ``(root_id, has_compression_hop)``; the flag
    separates a compression-split lineage (parent summarised away) from a delegation
    lineage (child still visible to the parent)."""
    visited: set[str] = set()
    cur, has_compression = session_id, False
    while cur and cur not in visited:
        visited.add(cur)
        s = _get_session_meta(persistence, cur)
        has_compression = has_compression or (s is not None and s.end_reason == "compression")
        if s is None or not s.parent_session_id:
            break
        cur = s.parent_session_id
    return cur, has_compression


def _resolve_lineage(persistence, session_id: str) -> str:
    return _resolve_to_parent(persistence, session_id)[0]


def _parse_iso_bound(value: Optional[str]) -> Optional[int]:
    """Parse an ISO date/datetime OR a relative duration into a UTC unix timestamp.

    ISO: a date-only value (``YYYY-MM-DD``) is midnight UTC on that day (the SQL
    ``before`` predicate is exclusive, so ``before=2026-07-01`` keeps June and drops
    July 1 00:00). Relative: ``"7d"``, ``"24h"``, ``"2w"`` = now minus N
    hours/days/weeks, so ``after="7d"`` is the last week and ``before="7d"`` is
    everything older than a week.
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if rel := _RELATIVE_BOUND_RE.match(text):
        return int(time.time()) - int(rel.group(1)) * _RELATIVE_UNIT_SECONDS[rel.group(2).lower()]
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        raise ValueError(f"invalid time bound: {value!r} (expected ISO date/datetime like "
                         "2026-07-01, or a relative duration like 7d, 24h, 2w)") from None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return int(parsed.timestamp())


def _coerce_started_ts(value: Any) -> Optional[int]:
    """``sessions.started_at`` as an int unix timestamp (numeric or ISO text); None if unusable."""
    if value is None or value == "" or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip()
    try:
        return int(float(text))
    except (TypeError, ValueError):
        pass
    try:
        return _parse_iso_bound(text)
    except ValueError:
        return None


def _in_time_window(started_ts: Optional[int], after_ts: Optional[int], before_ts: Optional[int]) -> bool:
    """``after_ts <= started_ts < before_ts``; an unknown start fails any bound."""
    if after_ts is None and before_ts is None:
        return True
    if started_ts is None:
        return False
    return (after_ts is None or started_ts >= after_ts) and (before_ts is None or started_ts < before_ts)


def _normalize_exclude_session_ids(raw: Any) -> list[str]:
    """Deduped, stripped session ids from a str or list, capped at ``_EXCLUDE_SESSION_IDS_CAP``."""
    items = [raw] if isinstance(raw, str) else list(raw) if isinstance(raw, (list, tuple)) else []
    out: list[str] = []
    for item in items:
        sid = item.strip() if isinstance(item, str) else ""
        if sid and sid not in out:
            out.append(sid)
        if len(out) >= _EXCLUDE_SESSION_IDS_CAP:
            break
    return out


def _excluded_lineage_roots(persistence, exclude_session_ids: list[str]) -> set[str]:
    """The excluded ids plus their lineage roots, so a child id also hides its parent chain."""
    roots: set[str] = set()
    for sid in exclude_session_ids:
        roots.add(sid)
        roots.add(_resolve_lineage(persistence, sid) or sid)
    return roots


def _same_lineage(persistence, a: str, b: str) -> bool:
    a_root = _resolve_lineage(persistence, a)
    return bool(a_root and a_root == _resolve_lineage(persistence, b))


def _session_left_live_context(persistence, session_id: str) -> bool:
    """True when the transcript left everyone's live context: ``compression``
    (summarised into the child) or a fresh reset (child starts empty). Live delegation
    children (``end_reason is None``) and ``branched`` parents (copied verbatim into
    the branch) ARE the current context, so they stay excluded from recall."""
    meta = _get_session_meta(persistence, session_id) if session_id else None
    end_reason = meta.end_reason if meta is not None else None
    return end_reason == "compression" or end_reason in _FRESH_RESET_END_REASONS


def _get_message_storage_state(persistence, message_id) -> Optional[MessageStorageState]:
    """Owning session and visibility of *message_id* (None if missing/error)."""
    return (message_id and _quiet(lambda: persistence.messages.message_storage_state(message_id), None,
                                  "message storage-state lookup failed for %s", message_id)) or None


_RECALL_TOOL_NAMES = frozenset({"session_search", "tool_search"})


def _json_or_value(value: Any) -> Any:
    """``value`` decoded when it is a JSON string (tool-call arguments are stored either way)."""
    return json.loads(value) if isinstance(value, str) else value


def _is_recall_only_call(call: Any) -> bool:
    """True for a ``session_search``/``tool_search`` call, or a ``tool_call`` bridge whose nested
    calls are all such lookups. The bridge also runs real deferred work (``write_file``…), so any
    other nested name keeps the row as history."""
    fn = call.get("function") if isinstance(call, dict) else None
    if not isinstance(fn, dict):
        return False
    name = fn.get("name")
    if not isinstance(name, str):  # malformed stored call: history, not an echo
        return False
    if name in _RECALL_TOOL_NAMES:
        return True
    if name != "tool_call":
        return False
    try:
        args = _json_or_value(fn.get("arguments"))
        nested = _json_or_value(args.get("calls")) if isinstance(args, dict) else None
    except (TypeError, ValueError):
        return False
    return isinstance(nested, list) and bool(nested) and all(
        isinstance(inner, dict) and isinstance(inner.get("name"), str) and inner["name"] in _RECALL_TOOL_NAMES
        for inner in nested)


def _is_search_echo(persistence, hit: SearchHit) -> bool:
    """True for a text-less assistant row whose tool calls are only recall lookups: it holds the
    query words because an earlier agent *searched* for them, not because it did the work."""
    if hit.role != "assistant" or not hit.session_id or not hit.message_id:
        return False
    view = _quiet(lambda: persistence.messages.read_around(hit.session_id, hit.message_id, window=0), None,
                  "search-echo lookup failed for %s", hit.message_id)
    row = next((m for m in (view.window if view else ()) if m.id == hit.message_id), None)
    if row is None or _content_text(row.content).strip() or not row.tool_calls:
        return False
    return all(_is_recall_only_call(call) for call in row.tool_calls)


def _is_compacted_state(state: Optional[MessageStorageState]) -> bool:
    """Rows compaction took out of live context: archived rows and superseded originals (a demoted tool
    result's full text). Plain rewound (rewind/undo) rows must stay hidden."""
    return state is not None and (state.visibility is RowVisibility.COMPACTION_ARCHIVED or state.superseded)


def _is_compacted_message(persistence, message_id) -> bool:
    """True for a compaction-archived row: no longer in live context, so discoverable
    even on the current session. False on any error."""
    return _is_compacted_state(_get_message_storage_state(persistence, message_id))


def _redact_tool_calls(tool_calls: Any) -> Any:
    """Strictly redact each call's ``function.arguments`` (field-wise, so the JSON shape survives)."""
    if not isinstance(tool_calls, (list, tuple)):
        return _redact_derived_value(tool_calls)
    out = []
    for call in tool_calls:
        fn = call.get("function") if isinstance(call, dict) else None
        if isinstance(fn, dict) and fn.get("arguments") is not None:
            call = {**call, "function": {**fn, "arguments": _redact_derived_value(fn["arguments"])}}
        out.append(call)
    return out


_DATA_URL_PLACEHOLDER = "[inline data omitted]"
_DATA_URL_RE = re.compile(r"data:[^\s,]*;base64,")


def _redact_derived_value(value: Any) -> Any:
    """Strictly redact every string leaf of stored message structure (str content, multimodal
    part lists, tool_calls), keeping the shape. Inline ``data:`` URLs (base64 images) are
    replaced outright: they are opaque to the redactor and never useful in recall output."""
    if isinstance(value, str):
        return _DATA_URL_PLACEHOLDER if _DATA_URL_RE.match(value) else redact_derived_text(value)
    if isinstance(value, (list, tuple)):
        return [_redact_derived_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _redact_derived_value(v) for k, v in value.items()}
    return value


def _content_text(content: Any) -> str:
    """Searchable text of a message body: str as-is, a multimodal part list's text parts joined."""
    if isinstance(content, list):
        return " ".join(p["text"] for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
    return "" if content is None else str(content)


def _slim_tool_calls(tool_calls: Any, cap: int) -> Any:
    """Each call's ``function.arguments`` cut to *cap* chars, keeping the stored call shape. Runs after
    redaction, so a cut can never split a secret the redactor would otherwise have matched."""
    if not isinstance(tool_calls, (list, tuple)):
        return tool_calls
    out = []
    for call in tool_calls:
        fn = call.get("function") if isinstance(call, dict) else None
        args = fn.get("arguments") if isinstance(fn, dict) else None
        if args is not None and not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        if isinstance(fn, dict) and args is not None and len(args) > cap:
            call = {**call, "function": {**fn, "arguments": args[:cap] + "…"}}
        out.append(call)
    return out


def _shape_message(m: TranscriptRow | MessageRecord, anchor_id: Optional[int] = None,
                   max_content_len: Optional[int] = None, derived: bool = False,
                   anchor_args_max: Optional[int] = _ANCHOR_TOOL_ARGS_MAX) -> dict[str, Any]:
    """Slim a stored row; keeps ``content`` even when empty (tool-call-only turns).

    ``derived`` marks rows surfaced by a discovery query rather than an explicit
    ``session_id`` read: those resurface across sessions, so they get the same
    strict redaction as compaction summaries (#113165)."""
    content = m.content
    if isinstance(content, str) and "\x1b" in content:  # archived terminal output carries ANSI
        from utils.text import strip_ansi
        content = strip_ansi(content)
    if derived:
        content = _redact_derived_value(content)
    entry = {"id": m.id, "role": m.role, "content": content, "timestamp": m.timestamp}
    stored = (m.display_metadata or {}).get(DATA_USE)
    if isinstance(stored, list) and stored:
        entry[DATA_USE] = [r for r in stored if isinstance(r, str)]
    entry.update({k: getattr(m, k) for k in ("tool_name", "tool_calls", "tool_call_id") if getattr(m, k)})
    if derived and entry.get("tool_calls"):
        entry["tool_calls"] = _redact_tool_calls(entry["tool_calls"])
    is_anchor = anchor_id is not None and m.id == anchor_id
    if entry.get("tool_calls"):
        cap = anchor_args_max if is_anchor else _TOOL_ARGS_PREVIEW
        if cap is not None:
            entry["tool_calls"] = _slim_tool_calls(entry["tool_calls"], cap)
    if is_anchor:
        entry["anchor"] = True
    if max_content_len and isinstance(content, str) and len(content) > max_content_len:
        entry.update(content=content[:max_content_len] + "…", content_truncated=True,
                     original_content_chars=len(content))
    return {k: v for k, v in entry.items() if v is not None or k == "content"}


def _session_link(session_id: str, profile: str | None = None) -> str:
    """The reference the agent writes for a session — same value the desktop composer
    emits, so it renders as a titled link. The profile segment is omitted when it
    can't be named confidently (a bare id still resolves, just not across profiles)."""
    def _active():
        from hermes_cli.profiles import get_active_profile_name
        resolved = get_active_profile_name()
        return "" if resolved == "custom" else resolved
    name = (profile or "").strip() or _quiet(_active, "", "get_active_profile_name failed for session link")
    return f"@session:{name}/{session_id}" if name else f"@session:{session_id}"


def _discovery_entry(lineage_root: Optional[str], **fields) -> dict[str, Any]:
    """Canonical key order; ``parent_session_id`` set when the hit lives in a child."""
    entry = {k: fields[k] for k in (
        "session_id", "when", "source", "model", "title", "matched_role", "match_message_id", "snippet",
        "bookend_start", "messages", "bookend_end", "messages_before", "messages_after", "detail")}
    if lineage_root and lineage_root != entry["session_id"]:
        entry["parent_session_id"] = lineage_root
    return entry


def _recall_operators(raw: Any) -> set[str]:
    """``group_sessions.recall_operators`` as ``{"<platform>:<user id>"}`` (a list, or one string)."""
    items = [raw] if isinstance(raw, str) else raw if isinstance(raw, (list, tuple)) else []
    return {str(item).strip() for item in items if str(item).strip()}


_UNREADABLE_CONFIG_RECALL = {"group_sessions": {"recall_scope": "sender"}}


def _recall_config() -> dict:
    """The effective config (managed overlay, ``${VAR}`` expansion) that decides recall scope.

    An absent ``config.yaml`` is an empty user layer (``shared``). An unreadable or unparseable one
    must not silently drop an established ``recall_scope: sender``: it reads as ``sender`` with no
    operators, which still leaves CLI, Desktop, cron and DM callers unlimited.
    """
    try:
        return ConfigStore.active().read(ConfigLayer.EFFECTIVE, on_error=OnReadError.RAISE, backup=False)
    except Exception:
        logging.warning("session_search: config.yaml unreadable; scoping group recall to the sender", exc_info=True)
        return _UNREADABLE_CONFIG_RECALL


def _sender_recall_enabled(config: dict) -> bool:
    """``group_sessions.recall_scope: sender`` (default ``shared``)."""
    return str(cfg_get(config, "group_sessions", "recall_scope") or "shared").strip().lower() == "sender"


def _caller_origin(meta: Optional[SessionRecord]) -> tuple[Optional[str], Optional[str], Optional[str], str]:
    """``(platform, chat_id, chat_type, sender)`` of the turn asking.

    The live gateway context comes first: a thread or shared group session is one stored row for
    every participant, so its stored ``user_id`` names the session's first sender, not who asks now.
    When that context binds a chat, the sender is its ``ACTOR_ID`` alone (empty when several
    senders' input joined the turn, which admits nothing). The caller's stored row answers only
    when no live chat is bound, and a row with no ``chat_type`` (a delegated subagent's, a legacy
    row) never hides a live chat: it has no origin of its own to judge.
    """
    live_chat_type = get_session_env("HERMES_SESSION_CHAT_TYPE") or None
    if live_chat_type:
        return (get_session_env("HERMES_SESSION_PLATFORM") or None, get_session_env("HERMES_SESSION_CHAT_ID") or None,
                live_chat_type, get_session_env("HERMES_SESSION_ACTOR_ID"))
    if meta is None or not meta.chat_type:
        return None, None, None, ""
    return meta.source, meta.chat_id, meta.chat_type, get_session_env("HERMES_SESSION_ACTOR_ID") or meta.user_id or ""


def _sender_recall_scope(config: dict, persistence, current_session_id: str | None) -> Optional[SenderScope]:
    """The recall limit for this caller, or None when recall is unlimited.

    Called only under ``group_sessions.recall_scope: sender`` (:func:`_sender_recall_enabled`). A caller
    in a messaging group/channel/thread chat (:func:`_caller_origin`; ``chat_type`` set and not ``dm``)
    recalls only sessions stored with its own platform, chat and sender ``user_id``; a sender listed in
    ``group_sessions.recall_operators`` (``"<platform>:<user id>"``) also recalls their DMs on that
    platform. A group caller with no sender id gets a scope that admits nothing.
    """
    meta = _get_session_meta(persistence, current_session_id) if current_session_id else None
    source, chat_id, chat_type, user_id = _caller_origin(meta)
    if not chat_type or chat_type == "dm":
        return None  # CLI, Desktop, cron and direct messages keep today's recall
    operator = bool(user_id) and f"{source}:{user_id}" in _recall_operators(
        cfg_get(config, "group_sessions", "recall_operators"))
    return SenderScope(source=str(source or ""), user_id=user_id, chat_id=str(chat_id or ""), include_dms=operator)


def _in_scope(persistence, scope: Optional[SenderScope], session_id: Optional[str],
              meta: Optional[SessionRecord] = None) -> bool:
    """True when *session_id*'s stored row (*meta* when already read) is inside *scope* (always True without one)."""
    if scope is None:
        return True
    if meta is None and session_id:
        meta = _get_session_meta(persistence, session_id)
    return meta is not None and scope.admits(meta.source, meta.user_id, meta.chat_id, meta.chat_type)


def _title_match_result(persistence, query: str, current_lineage_root: Optional[str],
                        scope: Optional[SenderScope] = None, excluded_roots: Collection[str] = (),
                        after_ts: Optional[int] = None, before_ts: Optional[int] = None) -> Optional[dict[str, Any]]:
    """Discovery-shaped result when the query matches a session title, else None. FTS rows are excluded and
    time-bounded elsewhere; a title match bypasses that query, so both filters apply here, before hydration."""
    title_query = query.strip().strip("`'\"")  # models often quote a remembered title
    session_id = title_query and _quiet(lambda: persistence.sessions.resolve_by_title(title_query), None,
                                        "resolve_session_by_title failed for %r", title_query)
    if not session_id or not _in_scope(persistence, scope, session_id):
        return None
    lineage_root = _resolve_lineage(persistence, session_id)
    if session_id in excluded_roots or lineage_root in excluded_roots:
        return None
    if after_ts is not None or before_ts is not None:
        root_meta = _get_session_meta(persistence, lineage_root) or _get_session_meta(persistence, session_id)
        if not _in_time_window(_coerce_started_ts(root_meta.started_at if root_meta else None), after_ts, before_ts):
            return None
    # Same-lineage title hits are in-context only while the session is live;
    # /new-reset and compression-ended parents are not.
    if current_lineage_root and lineage_root == current_lineage_root and not _session_left_live_context(persistence, session_id):
        return None
    # Title-hit metadata also comes from the matched session, not the lineage root (#103184).
    session_meta = _quiet(lambda: persistence.sessions.get(session_id) or persistence.sessions.get(lineage_root), None,
                          "get_session failed for title match %s", session_id)
    if session_meta is not None and session_meta.source in _HIDDEN_SESSION_SOURCES:
        return None
    def transcript(**page):
        return _quiet(lambda: persistence.messages.read_transcript(session_id, TranscriptRead(**page)), (),
                      "get_messages failed for title match %s", session_id)
    # The response shows at most the first five rows and the last three: page them, never the whole session.
    messages = transcript(limit=5)
    anchor_id = messages[0].id if messages else None
    view = None if anchor_id is None else _quiet(
        lambda: persistence.messages.read_anchored_view(session_id, anchor_id, window=5, bookend=3), None,
        "get_anchored_view failed for title match %s/%s", session_id, anchor_id)
    if messages and view is None:
        messages = transcript()  # no view: messages_after is counted from the transcript itself
    tail = messages[-3:] if view is None or view.bookend_end or len(messages) < 5 else transcript(latest=True, limit=3)
    title = redact_derived_text((session_meta and session_meta.title) or title_query)
    # Same caps as FTS hits (_bookend / _hydrate_hit): a title match is a discovery entry too.
    def shape(rows, fallback, anchor=None, max_content_len=1200):
        return [_shape_message(m, anchor_id=anchor, max_content_len=max_content_len, derived=True)
                for m in (rows or fallback)]
    return {**_discovery_entry(
        lineage_root, session_id=session_id,
        when=_format_timestamp(session_meta.started_at if session_meta else None),
        source=session_meta.source if session_meta else "unknown",
        model=(session_meta and session_meta.model) or "unknown",
        title=title, matched_role="session_title", match_message_id=anchor_id,
        snippet=f"Session title matched: {title}",
        bookend_start=shape(view and view.bookend_start, messages[:3]),
        messages=shape(view and view.window, messages[:5], anchor_id, max_content_len=4000),
        bookend_end=shape(view and view.bookend_end, tail), messages_before=view.before if view else 0,
        messages_after=view.after if view else max(len(messages) - 5, 0), detail="full"),
        "_lineage_root": lineage_root}


def _discover_payload(persistence, query: str, detail: str, results: list, **extra) -> str:
    """Discovery response; notes FTS backfill progress so the agent can explain thin
    results instead of treating them as ground truth."""
    status = _quiet(lambda: persistence.search.search_index_rebuild_status(), None, "fts_rebuild_status failed")
    rebuild = {} if status is None else {"index_rebuild": {"percent": status.percent, "note": (
        f"The search index is rebuilding in the background ({status.percent}% done, "
        f"{status.indexed:,} of {status.total:,} messages). Results from older messages "
        f"may be incomplete until it finishes.")}}
    return _ok(mode="discover", query=query, detail=detail, results=results, count=len(results), **extra, **rebuild)


def _bookend(rows: tuple[MessageRecord, ...]) -> list[dict[str, Any]]:
    return [_shape_message(m, max_content_len=1200, derived=True) for m in rows
            if not (isinstance(m.content, str) and _is_compaction_summary(m.content))]


_SNIPPET_MARK_RE = re.compile(r">>>(.*?)<<<", re.DOTALL)
_SNIPPET_BEFORE, _SNIPPET_AFTER = 100, 200


def _derived_snippet(fts_snippet: Any, anchor: Optional[MessageRecord]) -> str:
    """Rebuild the hit snippet from the strictly-redacted anchor message.

    FTS ``snippet()`` output can't be redacted after the fact: a highlight marker inside a
    token (``>>>ghp<<<_...``) or the window crop (``...<token body>``) breaks the vendor-prefix
    patterns. So the FTS row only contributes its highlighted terms; the text comes from the
    redacted anchor body (or tool-call arguments), windowed and re-highlighted here (#113165).
    """
    if not anchor:
        return ""
    terms = [t for t in dict.fromkeys(_SNIPPET_MARK_RE.findall(str(fts_snippet or ""))) if t.strip()]
    sources = [_content_text(_redact_derived_value(anchor.content))]
    calls = anchor.tool_calls
    if calls:
        calls = _redact_tool_calls(calls)
        sources.append(calls if isinstance(calls, str) else json.dumps(calls, ensure_ascii=False))
    # LIKE-fallback snippets carry no markers: locate by their leading text instead.
    probes = terms or [str(fts_snippet or "").strip(". ")[:20]]
    text, pos = sources[0], -1
    for candidate in sources:
        lowered = candidate.lower()
        pos = min((i for i in (lowered.find(t.lower()) for t in probes if t) if i >= 0), default=-1)
        if pos >= 0:
            text = candidate
            break
    start = max(0, pos - _SNIPPET_BEFORE) if pos >= 0 else 0
    end = min(len(text), max(pos, 0) + _SNIPPET_AFTER)
    window = text[start:end]
    if terms:
        window = re.sub("|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True)),
                        lambda m: f">>>{m.group(0)}<<<", window, flags=re.IGNORECASE)
    return ("..." if start else "") + window + ("..." if end < len(text) else "")


def _hydrate_hit(persistence, lineage_root: str, hit: SearchHit, result_detail: str) -> Optional[dict[str, Any]]:
    """Discovery result from a surviving FTS row; None (dropped) if the view can't load."""
    hit_sid, msg_id, full = hit.session_id or lineage_root, hit.message_id, result_detail == "full"
    try:
        # A compact result returns no bookends, so it does not read them.
        view = persistence.messages.read_anchored_view(hit_sid, msg_id, window=5, bookend=3 if full else 0)
    except Exception as e:
        logging.warning("get_anchored_view failed for %s/%s: %s", hit_sid, msg_id, e, exc_info=True)
        return None
    # Hydrate when/title from the session that owns the hit — a long-lived gateway
    # lineage's root can be months older than the matched conversation (#103184).
    session_meta = _get_session_meta(persistence, hit_sid) or _get_session_meta(persistence, lineage_root)
    anchor = next((m for m in view.window if m.id == msg_id), None)
    return _discovery_entry(
        lineage_root, session_id=hit_sid,
        when=_format_timestamp((session_meta.started_at if session_meta is not None else None) or hit.session_started),
        source=(session_meta and session_meta.source) or hit.source,
        model=(session_meta and session_meta.model) or hit.model or "unknown",
        title=redact_derived_text(session_meta.title if session_meta else None) or None,
        matched_role=hit.role, match_message_id=msg_id,
        snippet=_derived_snippet(hit.snippet, anchor),
        bookend_start=_bookend(view.bookend_start) if full else [],
        messages=[_shape_message(m, anchor_id=msg_id, max_content_len=4000, derived=True)
                  for m in view.window if full or m.id == msg_id],
        bookend_end=_bookend(view.bookend_end) if full else [],
        messages_before=view.before, messages_after=view.after,
        detail=result_detail)


def _search_rows(persistence, query: str, role_filter: Optional[list[str]], scan_limit: int, sort: Optional[str],
                 after_ts: Optional[int], before_ts: Optional[int], **narrow) -> list[SearchHit]:
    """The search every query shape runs: ``role_filter`` (default user/assistant), the discovery projection.

    A tool role sends a search down the stored-row substring route, which can't read structured content (an image
    turn's caption), so conversation roles search the word index separately. A date sort merges the two legs by
    timestamp; relevance (no score shared across the two routes) interleaves them."""
    roles = role_filter or ["user", "assistant"]
    groups = [g for g in ([r for r in roles if r != "tool"], [r for r in roles if r == "tool"]) if g]
    order = SearchSort(sort) if sort else SearchSort.RELEVANCE
    legs = [persistence.search.search_messages(
        query=query, role_filter=group, limit=scan_limit, offset=0, sort=order, fields=_DISCOVER_SEARCH_FIELDS,
        after_ts=after_ts, before_ts=before_ts, **narrow) for group in groups]

    def _merge(legs) -> list[SearchHit]:
        if order is SearchSort.RELEVANCE:
            merged = (hit for pair in zip_longest(*legs) for hit in pair if hit is not None)
        else:
            merged = heapq.merge(*legs, key=lambda hit: (hit.timestamp or 0.0, hit.message_id),
                                 reverse=order is SearchSort.NEWEST)
        return list(islice(merged, scan_limit))
    if isinstance(owners := narrow.get("compacted_in_session"), list):  # one page per session, joined in order
        pages = {sid: [[] for _ in legs] for sid in owners}
        for i, leg in enumerate(legs):
            for hit in leg:
                pages[hit.session_id][i].append(hit)
        return [hit for page in pages.values() for hit in _merge(page)]
    return _merge(legs)


def _question_retry(query: str, roles: Optional[list[str]]) -> str | None:
    # A stale index uses substring search even for user rows; never erase exclusions.
    if "tool" in (roles or ()) or not query.rstrip().endswith("?") or re.search(r'[*"`]|\b(?:AND|OR|(?i:not))\b|(?:^|\s)-', query):
        return None
    cleaned = re.sub(r'(?<=\w)\.(?=\s|\?)|(?<!\S)or(?=\s)', ' ', query)
    return cleaned if cleaned != query else None


_ORDER_NOTE = ("User messages of this conversation in the order they were sent (a message stored again by compaction keeps its first "
               "place; a request sent twice is listed twice). `not_shown` marks user messages left out at that point: a later one may "
               "correct or cancel an earlier one, so read them before relying on it, with "
               "session_search(session_id=<session_id>, around_message_id=<first_id>). `already_in_your_context` marks the ones from "
               "`first` to `last` that you still have as messages of their own (not lines quoted in a compaction summary); the message "
               "you are answering now is not counted.")
#: Matches listed; messages listed after each and in all; then short lines; prompts read past the first match.
_ORDER_MATCHES, _ORDER_AFTER, _ORDER_AFTER_TOTAL, _ORDER_BRIEF, _ORDER_PAGE = 4, 8, 12, 16, 500


def _prompt_text(m: MessageRecord) -> str:
    """The user's own words in a stored user row, without a compaction summary merged around them."""
    content: Any = m.content
    if m.display_kind == STEER_DISPLAY_KIND:
        content = steer_display_text({"content": content, "api_content": m.api_content}) or content
    elif m.compressed_summary:
        view = user_originated_turn_view(project_compaction_message_for_display({
            "role": "user", "content": content, "display_kind": m.display_kind, "_compressed_summary": True,
            "display_metadata": m.display_metadata}) or {})
        content = (view or {}).get("content")
    return _content_text(content)


def _prompts_from(persistence, session_id: str, anchors: list[tuple[str, int]]):
    """``(entries, {anchor id: index}, has_more)`` of the prompts from the earliest anchor on. One segment is read from the
    anchor, never from the start of the chat; a rotated lineage has no cheaper read than its whole list, taken once."""
    messages = persistence.messages
    lineage = list(persistence.lineage.lineage(session_id)) or [session_id]
    # Search groups resets and branches by root, but their hits are not copies in this timeline.
    owners = set(lineage)
    anchors = [(sid, mid) for sid, mid in anchors if sid in owners]
    if not anchors:
        return (), {}, False
    if len(lineage) == 1:
        page = messages.read_session_timeline(lineage[0], limit=_ORDER_PAGE, after_row_id=min(mid for _, mid in anchors) - 1, count=False)
    else:
        page = messages.read_session_timeline(lineage[-1], limit=1_000_000)

    def places(entries):
        by_id = {i: n for n, e in enumerate(entries) for i in (e.first_row_id, e.row_id)}
        return {mid: by_id[mid] for _, mid in anchors if mid in by_id}
    found = places(page.entries)
    if len(found) == len({mid for _, mid in anchors}):
        return page.entries, found, page.has_more
    # An anchor that is neither the first nor the newest copy of its message: look its uid up.
    uids = {mid: m.message_uid for sid, mid in anchors if mid not in found
            for m in messages.read_around(sid, mid, window=0).window if m.id == mid and m.message_uid and m.role == "user"}
    if not uids:
        return page.entries, found, page.has_more
    if len(lineage) == 1:
        page = messages.read_session_timeline(lineage[0], limit=1_000_000)
        found = places(page.entries)
        # Hits beyond the first page need no copy lookup once their row is visible.
        uids = {mid: uid for mid, uid in uids.items() if mid not in found}
        if not uids:
            return page.entries, found, page.has_more
    # Resolve intermediate copies together, never reading a transcript once per match.
    positions = {i: n for n, e in enumerate(page.entries) for i in (e.first_row_id, e.row_id)}
    for owner in {sid for sid, mid in anchors if mid in uids}:
        by_uid = {m.message_uid: positions[m.id] for m in messages.read_transcript(owner, TranscriptRead(view=TranscriptView.ALL))
                  if m.id in positions and m.message_uid}
        found.update((mid, by_uid[uids[mid]]) for sid, mid in anchors if sid == owner and mid in uids and uids[mid] in by_uid)
    return page.entries, found, page.has_more


def _discovery_rows(kept: list[int], live: set[int], end: int) -> tuple[set[int], set[int]]:
    """Share the detailed preview budget across matches, then fill in shorter rows in order."""
    listed = set(kept)
    budget = _ORDER_AFTER_TOTAL
    for step in range(1, _ORDER_AFTER + 1):
        for i in kept:
            if budget and i + step < end and i + step not in listed | live:
                listed.add(i + step)
                budget -= 1
    brief = set(islice((i for i in range(kept[0], end) if i not in listed | live), _ORDER_BRIEF))
    return listed, brief


def _user_messages_in_order(persistence, session_id: str, anchors: list[tuple[str, int]], current_session_id: str | None,
                            *, opened: bool = False) -> Optional[dict[str, Any]]:
    """The user messages at *anchors* (``(session_id, row id)``) and the user messages following them, in the order they
    were sent: short previews on discovery, longer consecutive messages on explicit scroll. Order and identity come from the session timeline (one entry per
    message), never from row ids: compaction stores a kept message again under a newer id. Every user message left out after
    the first anchor is counted, with the message's first id, which later compactions keep, to continue from."""
    if not anchors:
        return None
    entries, found_at, has_more = _prompts_from(persistence, session_id, anchors)
    if not found_at:
        return None

    def text(i):  # redacted whole: a cut key would escape redaction
        m = next((m for m in persistence.messages.read_around(entries[i].session_id, entries[i].row_id, window=0).window
                  if m.id == entries[i].row_id), None)
        return redact_derived_text(_prompt_text(m)) if m is not None else ""
    live: set[int] = set()
    if current_session_id and _same_lineage(persistence, session_id, current_session_id):
        # The rule of _anchor_in_live_context, from what the timeline read says of each row (it lists no undone ones).
        if current_session_id in (persistence.lineage.lineage(session_id) or [session_id]):
            held = {current_session_id}
        else:
            held = {sid for sid in {e.session_id for e in entries if e.active} if not _session_left_live_context(persistence, sid)}
        live = {i for i, e in enumerate(entries) if e.active and e.session_id in held}
    places = sorted(set(found_at.values()) - live)
    if not places:
        return None
    end = len(entries)
    if end - 1 in live and entries[-1].row_id == persistence.messages.latest_row_id(current_session_id):
        end -= 1  # the message being answered now
    kept = places[-_ORDER_MATCHES:]
    listed, brief = (set(kept), set()) if opened else _discovery_rows(kept, live, end)
    # On scroll, fill consecutive rows by redacted length. Never skip a long row to fit a shorter one.
    room, remaining = 8000, _ORDER_AFTER_TOTAL + _ORDER_BRIEF
    out: list[dict[str, Any]] = []
    run: list[int] = []

    def close_run():
        if run:
            first, last = (text(i)[:80] for i in (run[0], run[-1]))
            out.append({"already_in_your_context": len(run), "first": first, **({"last": last} if len(run) > 1 else {})})
            run.clear()
    for i in range(kept[0], end):
        if i in live:
            run.append(i)
            continue
        close_run()
        words = ""
        if opened and i not in places and remaining:
            words = text(i)
            room -= min(len(words), 2000)
            if room < 0:
                remaining = 0
            else:
                remaining -= 1
                listed.add(i)
        if i in listed or i in brief:
            if opened and i not in places:
                head, tail = 1300, 700
            else:
                words = text(i)
                head, tail = (600, 400) if i in places else (200, 120) if i in listed else (120, 0)
            cut = len(words) - head - tail
            out.append({"id": entries[i].first_row_id, "content": words if cut <= 0 else words[:head] + "…" if not tail
                        else f"{words[:head]}\n[… {cut} chars omitted …]\n{words[-tail:]}"})
            if i in places:
                out[-1]["match"] = True
        elif out and "not_shown" in out[-1]:
            out[-1]["not_shown"] += 1
        else:
            out.append({"not_shown": 1, "first_id": entries[i].first_row_id})
    close_run()
    if has_more:  # past the page: the count is a floor
        if "not_shown" not in out[-1]:
            out.append({"not_shown": 1, "first_id": entries[-1].first_row_id})
        out[-1]["or_more"] = True
    return {"note": _ORDER_NOTE, "messages": out,
            **({"earlier_matches_not_shown": len(places) - len(kept)} if len(places) > len(kept) else {})}


def _discover(persistence, query: str, role_filter: Optional[list[str]], limit: int, sort: Optional[str],
              detail: str, current_session_id: str | None = None, link_profile: str | None = None,
              after_ts: Optional[int] = None, before_ts: Optional[int] = None,
              exclude_session_ids: Optional[list[str]] = None, relaxed_from: Optional[str] = None,
              scope: Optional[SenderScope] = None) -> str:
    """Discover sessions, retaining the original query on a single any-term retry."""
    current_lineage_root = _resolve_lineage(persistence, current_session_id) if current_session_id else None
    excluded_roots = _excluded_lineage_roots(persistence, exclude_session_ids or [])
    title_result = _title_match_result(persistence, query, current_lineage_root, scope, excluded_roots, after_ts, before_ts)
    raw_results, err = _loud(lambda: _search_rows(
        persistence, query, role_filter, _DISCOVER_SCAN_LIMIT, sort, after_ts, before_ts,
        exclude_sources=list(_HIDDEN_SESSION_SOURCES), sender_scope=scope), "FTS5 search failed: %s", "Search failed")
    if err:
        return err
    # Demote cron rows below interactive ones BEFORE dedup so a high-volume cron corpus
    # can't starve the user's own sessions out of the top `limit`; stable sort keeps BM25
    # order within each class.
    raw_results = sorted(raw_results, key=lambda r: (r.source or "") in _DEMOTED_SESSION_SOURCES)
    seen_sessions: dict[str, Optional[SearchHit]] = {}
    results = [title_result] if title_result else []
    if title_result and (title_lineage := title_result.pop("_lineage_root", None)):
        seen_sessions[title_lineage] = None  # the title match holds this lineage
    # Same-lineage rows dropped by the live-context skip below (#103184): counted per
    # FTS row and deduped per session so the payload can disclose the hiding instead of
    # returning 0 results with no signal.
    hidden_rows, hidden_sessions = 0, {}
    # Dedupe by lineage (lineage_root -> first surviving FTS row) up to `limit`. The raw
    # owning session_id stays on the row — only it pairs validly with the FTS match id.
    for r in raw_results:
        if len(seen_sessions) >= limit:
            break
        raw_sid, resolved_sid = r.session_id, _resolve_lineage(persistence, r.session_id)
        if raw_sid in excluded_roots or resolved_sid in excluded_roots:
            continue
        # Skip the current session lineage — UNLESS the hit's transcript has left live context. Three
        # sub-cases: Legacy compression rotation: the FTS hit lives in a session that itself ended with
        # end_reason='compression'. That session's content has been replaced by a summary in the
        # continuation child, so it must stay discoverable. /new-reset (and idle/daily/CLI new_session): the
        # predecessor was ended without carrying any transcript into the child. Same lineage root, but the
        # prior conversation is NOT in the active context — hiding it made gateway recall go blind after
        # every /new (#85756). A live delegation child has end_reason=None, so it stays excluded. In-place
        # compaction: the FTS hit lives on the SAME session_id as the current session, but the matched
        # message row is an archived (active=0, compacted=1) row. The live-context load filters active=1, so
        # that content is no longer in context — let it through.
        in_own_lineage = bool(current_lineage_root) and resolved_sid == current_lineage_root
        # Direct session identity still matters if either parent lookup failed.
        is_compacted_hit = (in_own_lineage or raw_sid == current_session_id) and _is_compacted_message(
            persistence, r.message_id)
        if in_own_lineage and not (
                _session_left_live_context(persistence, raw_sid) or is_compacted_hit):
            # An unended same-lineage row (e.g. a gateway predecessor whose end-write was
            # lost across a restart) is dropped here with no signal, so the agent
            # concludes the conversation never existed (#103184). Disclose it; the
            # current session's own live rows are not counted — they are already in
            # context (the same-session skip below) and hiding them is expected.
            # A predecessor row that only *searched* holds no evidence (same rule as below).
            if raw_sid != current_session_id and not _is_search_echo(persistence, r):
                hidden_rows += 1
                if raw_sid not in hidden_sessions:
                    meta = _get_session_meta(persistence, raw_sid)
                    hidden_sessions[raw_sid] = {"session_id": raw_sid,
                                                "end_reason": meta.end_reason if meta else None,
                                                "last_activity": _format_timestamp(meta.last_activity_at if meta else None)}
            continue
        if current_session_id and raw_sid == current_session_id and not is_compacted_hit:
            continue
        if resolved_sid not in seen_sessions and _is_search_echo(persistence, r):
            continue
        seen_sessions.setdefault(resolved_sid, r)
    # Retry a hit hidden by the asking session, or a plain question that failed before
    # any-term fallback. Never retry a hidden-lineage disclosure or an explicit operator.
    if not seen_sessions and not hidden_rows and relaxed_from is None and not title_result:
        retry = _question_retry(query, role_filter) or (query if raw_results else None)
        if retry and (any_term := _quiet(lambda: persistence.search.any_term_query(retry), None, "any-term rewrite failed")):
            return _discover(persistence, any_term, role_filter, limit, sort, detail, current_session_id,
                             link_profile, after_ts, before_ts, exclude_session_ids, relaxed_from=query, scope=scope)
    if not raw_results and not title_result:  # See #19434.
        return _discover_payload(persistence, query, detail, [], message=(
            "No matching sessions found. FTS5 ANDs all terms by default — "
            "broaden with OR (`alpha OR beta`), exact-match with quoted "
            "phrases, exclude with NOT, or prefix-match with `deploy*`."),
            **({"relaxed_from": relaxed_from} if relaxed_from is not None else {}))
    for lineage_root, hit in seen_sessions.items():
        if hit is None:
            continue
        # Adaptive: only the top-ranked result is fully hydrated.
        first = not results
        entry = _hydrate_hit(persistence, lineage_root, hit, "full" if detail == "full" or first else "compact")
        if entry is not None:
            # Other senders' messages would follow a match, so a sender-scoped search lists none.
            if first and not sort and scope is None and (ordered := _quiet(lambda hit=hit, root=lineage_root: _user_messages_in_order(
                    persistence, hit.session_id or root, [
                        (r.session_id, r.message_id) for r in raw_results
                        if r.role == "user" and _resolve_lineage(persistence, r.session_id) == root],
                    current_session_id), None, "ordered user messages failed for %s", hit.message_id)):
                entry["user_messages_in_order"] = ordered
            results.append(entry)
    for entry in results:
        entry["link"] = _session_link(entry["session_id"], link_profile)
    return _discover_payload(persistence, query, detail, results, sessions_searched=len(seen_sessions),
        **({"relaxed_from": relaxed_from, "message": (
            "No other session matched every term; showing sessions that match any term.")}
           if relaxed_from is not None else {}),
        **({"hidden_same_lineage": {"count": hidden_rows, "sessions": list(hidden_sessions.values()),
            "note": f"{hidden_rows} matching message(s) in {len(hidden_sessions)} same-lineage session(s) "
            "were hidden because they are still treated as live context (unended). This can be a gateway "
            "session whose end-write was lost. To read one anyway, pass only its session_id: "
            "session_search(session_id=...)."}} if hidden_rows else {}),
        link_hint=(
        "When referring the user to a session, write its `link` value "
        "verbatim inline mid-sentence (it renders as a titled link) — never "
        "as markdown, in backticks, on its own line, or next to the "
        "title/id/date. To read more around a compact result, scroll: "
        "session_search(session_id=..., around_message_id=match_message_id). " + _RESUME_HINT))


def _search_session(persistence, session_id: str, query: str, role_filter: Optional[list[str]], limit: int,
                    sort: Optional[str], detail: str, current_session_id: str | None = None,
                    profile: str | None = None, after_ts: Optional[int] = None,
                    before_ts: Optional[int] = None, recall_scope: Optional[SenderScope] = None) -> str:
    """Search-in-session shape: message search scoped in SQL to ``session_id``'s compression lineage.

    One result per matching message (no per-session dedup), each with a
    ``match_message_id``. Inside the caller's own session only rows that left its live
    transcript match (compaction-archived rows, and the superseded original of a tool
    result demoted at compaction), selected in SQL so live rows can't fill the scan;
    those lead, then the other lineage sessions under the scroll guard's live-context rule.
    """
    if not (meta := _get_session_meta(persistence, session_id)) or not _in_scope(persistence, recall_scope, session_id, meta):
        return _read_scoped(persistence, session_id, profile, recall_scope)  # same not-found error + cross-profile hint
    scope = list(_quiet(lambda: persistence.lineage.lineage(session_id), (),
                        "compression lineage lookup failed for %s", session_id)) or [session_id]

    def _search(scan_limit: int, **narrow):
        return _search_rows(persistence, query, role_filter, scan_limit, sort, after_ts, before_ts,
                            sender_scope=recall_scope, **narrow)
    # The own leg needs no Python filtering, so `limit` rows suffice; the other leg over-fetches for the guard.
    own_sid = current_session_id if current_session_id in scope else None
    own, err = (_loud(lambda: _search(limit, compacted_in_session=own_sid), "FTS5 search failed: %s", "Search failed")
                if own_sid else ((), None))
    if err:
        return err
    others = [sid for sid in scope if sid != own_sid]
    raw_results, err = (_loud(lambda: _search(_DISCOVER_SCAN_LIMIT, session_ids=others), "FTS5 search failed: %s",
                              "Search failed") if others and len(own) < limit else ((), None))
    if err:
        return err
    # The default visibility hides a demoted tool result's superseded original (its full text), so a
    # compression continuation or another caller would lose it: add each other session's left-live rows.
    seen_ids = {r.message_id for r in (*own, *raw_results)}
    archived = _quiet(lambda: _search(limit, compacted_in_session=others), (), "left-live search failed for %s",
                      session_id) if others and len(own) < limit else ()
    raw_results = (*raw_results, *(r for r in archived if r.message_id not in seen_ids))
    if sort in ("newest", "oldest"):  # the added originals join the date order before `limit` applies
        raw_results = sorted(raw_results, key=lambda hit: (hit.timestamp or 0.0, hit.message_id), reverse=sort == "newest")
    hits, live_skipped = list(own), 0
    for r in raw_results:
        if len(hits) >= limit:
            break
        if current_session_id and _anchor_in_live_context(
                persistence, _get_message_storage_state(persistence, r.message_id), r.session_id, current_session_id):
            live_skipped += 1
            continue
        hits.append(r)
    results = [entry for i, r in enumerate(hits) if (entry := _hydrate_hit(
        persistence, scope[0], r, "full" if detail == "full" or i == 0 else "compact")) is not None]
    for entry in results:
        entry["link"] = _session_link(entry["session_id"], profile)
    extra: dict[str, Any] = {"session_id": session_id}
    if not results:
        extra["message"] = ("Matches exist only in your active context; nothing earlier in this session matched."
                            if live_skipped else "No matching messages in this session. FTS5 ANDs all terms by "
                            "default — broaden with OR (`alpha OR beta`) or prefix-match with `deploy*`.")
    return _discover_payload(persistence, query, detail, results, **extra, link_hint=(
        "Results are matching messages inside this session. To read around one, scroll: "
        "session_search(session_id=<result session_id>, around_message_id=match_message_id)."))


def _cross_profile_reads_confined(*policy) -> bool:
    """True when the calling task may read only its own profile's store.

    One process serving several profiles (multiplexed gateway, a pooled or ``--isolated`` backend
    on a multi-profile host, a routed turn) makes each secondary profile a tenant: its allowlisted
    users must not reach the root profile's transcripts by naming it (#87779). The root profile
    keeps cross-profile reads, which is how its ``@session:<profile>/<id>`` links resolve. A
    standalone process for one profile has no such boundary, and neither does the operator's own
    CLI/TUI/Desktop/ACP session (its frozen launch policy), whose All-profiles sidebar offers
    ``@session:`` chips from every profile; A2A peers, hosted rooms, cron and messaging stay confined.
    The caller is the active scope (``get_hermes_home()``), never ``os.environ``, which holds the
    launch profile's home. *policy*: the session's frozen policy (``None``: none) when it is not
    bound yet; omitted, the bound one is judged.
    """
    from agent.secret_scope import serves_routed_profile
    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import get_hermes_home, hermes_home_key
    from approval.context import is_local_interactive_session
    if not serves_routed_profile() or is_local_interactive_session(*policy):
        return False
    return hermes_home_key(get_hermes_home()) != hermes_home_key(get_profile_dir("default"))


def _resolve_profile_db(profile: str, handles: ExitStack):
    """Another profile's store opened read-only (safe on a live DB) and closed with *handles*; None = current."""
    if profile is None or not str(profile).strip():
        return None
    from hermes_cli import profiles as profiles_mod
    from hermes_constants import get_hermes_home, hermes_home_key
    from persistence_assembly import open_persistence_reader
    canon = profiles_mod.normalize_profile_name(profile)
    profiles_mod.validate_profile_name(canon)
    target = profiles_mod.get_profile_dir(canon)
    if hermes_home_key(target) != hermes_home_key(get_hermes_home()) and _cross_profile_reads_confined():
        raise PermissionError("this profile may only search its own sessions; reading another "
                              "profile's sessions is limited to the default profile")
    if not profiles_mod.profile_exists(canon):
        raise ValueError(f"profile '{canon}' does not exist")
    reader = handles.enter_context(open_persistence_reader(target))
    reader.ready()
    return reader


def _read_ends(persistence, session_id: str, head: int, tail: int) -> tuple[tuple[TranscriptRow, ...], int]:
    """Read just the visible ends on a pinned snapshot or a dedicated reader.

    On a writable store without a free reader, each read can wait for a pool slot, and checking the
    split reads would wait on the writer: ask for a pinned snapshot only and keep the original single
    read there, and when a snapshot loses consistency.
    """
    messages, fits = persistence.messages, head + tail
    with messages.read_snapshot(pinned_only=not persistence.read_only) as consistent:
        if consistent.pinned or persistence.read_only:
            first = messages.read_transcript(session_id, TranscriptRead(limit=fits + 1))
            if len(first) <= fits:
                return first, len(first)
            last = messages.read_transcript(session_id, TranscriptRead(latest=True, limit=tail))
            # A read-only profile may predate transcript_revision. Its transcript is still readable.
            total = _quiet(lambda: messages.conversation_revision(session_id).active_count, None,
                           "session count unavailable for %s; reading whole transcript", session_id)
            if total is not None and consistent():
                return first[:head] + last, total
    rows = messages.read_transcript(session_id)
    return (rows[:head] + rows[-tail:] if len(rows) > fits else rows), len(rows)


def _read_session(persistence, session_id: str, head: int = 20, tail: int = 10, link_profile: str | None = None) -> str:
    """Read shape: whole session, or ``head`` + ``tail`` messages with a scroll pointer."""
    meta = _get_session_meta(persistence, session_id)
    if not meta:
        return tool_error(f"session_id not found: {session_id}", success=False)
    page, err = _loud(lambda: _read_ends(persistence, session_id, head, tail), "get_messages failed for %s: %s",
                      "failed to load session", session_id)
    if err:
        return err
    rows, total = page
    shaped, truncated = [_shape_message(m, max_content_len=_READ_MAX_CONTENT) for m in rows], total > head + tail
    return _ok(mode="read", session_id=session_id, link=_session_link(session_id, link_profile),
               session_meta=_session_meta_block(meta), message_count=total, truncated=truncated,
               messages=shaped,
               **({"message": (f"Session has {total} messages; showing first {head} + last {tail}. "
                               "Pass around_message_id (any id above) to scroll the middle.")} if truncated else {}))


def _read_scoped(persistence, sid: str, profile: Optional[str], scope: Optional[SenderScope] = None) -> str:
    """Read shape scoped to ONE store: the caller's profile, or the profile it named.

    A miss is a miss. Profiles are isolated islands, so a bare id never falls through to
    a scan of every other profile's ``state.db`` — that returned another profile's full
    transcript to any caller holding the id (#106761). The hint tells the model how to
    ask properly: ``@session:<profile>/<id>`` or ``profile=``.
    """
    if not _in_scope(persistence, scope, sid):  # out of the sender's scope reads as a miss, not a refusal
        return tool_error(f"session_id not found: {sid}", success=False)
    result = _read_session(persistence, sid, link_profile=profile)
    if json.loads(result).get("success") is not False or profile:
        return result
    if _cross_profile_reads_confined():
        return tool_error(f"session_id not found in this profile: {sid}", success=False)
    return tool_error(f"session_id not found in this profile: {sid}. If it belongs to another "
                      "profile, pass profile=<name> (or the @session:<profile>/<id> link).", success=False)


def _derived_preview(preview: Any) -> str:
    """Strictly redacted browse preview. ``_shape_preview`` cut it at ``PREVIEW_MAX_CHARS``, which can
    leave a fixed-length key (``AKIA…``, ``AIza…``) too short for its pattern: drop the cut word first."""
    text = "" if preview is None else str(preview)
    if len(text) == PREVIEW_MAX_CHARS + 3 and text.endswith("..."):
        text = re.sub(r"\S*$", "", text[:-3]) + "..."
    return redact_derived_text(text)


def _list_recent_sessions(persistence, limit: int, current_session_id: str | None = None, link_profile: str | None = None,
                          scope: Optional[SenderScope] = None) -> str:
    """Browse shape: metadata for the most recent sessions (no LLM, no FTS5)."""
    def _browse():
        # Never use the rich session listing ordered by last activity here: it walks every
        # compression chain and derives activity/previews before LIMIT, which can
        # monopolise a gateway callback for minutes on a multi-GB state.db. The
        # bounded browse query preselects an indexed candidate set and carries a
        # cooperative SQLite VM cancellation deadline.
        sessions = persistence.sessions.list_recent_sessions(RecentBrowseQuery(
            limit=limit + 15,  # extra so we can skip current / compression roots
            exclude_sources=_HIDDEN_SESSION_SOURCES, timeout_seconds=3.0, sender_scope=scope))
        current_root, has_compression_hop = (
            _resolve_to_parent(persistence, current_session_id) if current_session_id else (None, False))
        # Compression continuation: the root was summarised into the live child, so hide
        # it. /new-reset children carry no transcript — keep that root browsable.
        hidden = {current_session_id, current_root if has_compression_hop and current_root else None}
        results = [{
            "session_id": s.session_id, "link": _session_link(s.session_id, link_profile),
            "title": redact_derived_text(s.title) or None,
            "source": s.source, "started_at": s.started_at, "last_active": s.last_active,
            "message_count": s.message_count,
            "preview": _derived_preview(s.preview)}
            for s in [x for x in sessions if x.session_id not in hidden][:limit]]
        return _ok(mode="browse", results=results, count=len(results), message=(
            f"Showing {len(results)} most recent sessions. Pass a query= to search, "
            "or session_id+around_message_id to scroll. " + _RESUME_HINT))

    out, err = _loud(_browse, "Error listing recent sessions: %s", "Failed to list recent sessions")
    return err or out


def _clamp_int(value, default: int, lo: int, hi: int) -> int:
    try:
        value = int(value)
    except (TypeError, ValueError):
        value = default
    return max(lo, min(value, hi))


def _anchor_in_live_context(persistence, anchor_state, anchor_sid: str, current_session_id: str) -> bool:
    """True when the scroll anchor is still in the caller's active context (reject).
    Same-lineage history that LEFT live context (compacted rows, compression-ended
    parents, /new-reset predecessors) passes, so scroll never rejects a discovery result.
    Rewind/undo rows (active=0, compacted!=1) never count as out-of-context history."""
    if not _same_lineage(persistence, anchor_sid, current_session_id) or _is_compacted_state(anchor_state):
        return False
    return (anchor_state is not None and anchor_state.visibility is not RowVisibility.ACTIVE) or not _session_left_live_context(persistence, anchor_sid)


def _snap_to_nearest(persistence, session_id: str, anchor: int, window: int, current_session_id: str | None):
    """``(nearest_id, view)`` for an anchor that is not in *session_id*, or None.

    Message ids are global and increasing, so a guessed id between two of this session's ids (models
    pick one to reach the middle of a truncated read) still names a position: scroll there instead of
    failing and inviting another guess. The snapped row passes the same live-context guard."""
    def _first(request):
        rows = persistence.messages.read_transcript(session_id, request)
        return rows[0].id if rows else None
    nearest = _quiet(lambda: _first(TranscriptRead(view=TranscriptView.ALL, after_id=MessageId(anchor), limit=1)), None,
                     "nearest-anchor lookup failed for %s", session_id) or _quiet(
        lambda: _first(TranscriptRead(view=TranscriptView.ALL, latest=True, limit=1)), None,
        "nearest-anchor lookup failed for %s", session_id)
    if not nearest or (current_session_id and _anchor_in_live_context(
            persistence, _get_message_storage_state(persistence, nearest), session_id, current_session_id)):
        return None
    view = _quiet(lambda: persistence.messages.read_around(session_id, nearest, window=window), None,
                  "nearest-anchor get_messages_around failed for %s", session_id)
    return (nearest, view) if view and view.window else None


def _scroll(persistence, session_id: str, around_message_id: int, window: int = 5,
            current_session_id: str | None = None, scope: Optional[SenderScope] = None) -> str:
    """Scroll shape: a window centered on an anchor (no FTS5, no bookends)."""
    try:
        around_message_id = int(around_message_id)
    except (TypeError, ValueError):
        return tool_error("scroll requires integer around_message_id", success=False)
    window = _clamp_int(window, 5, 1, 20)
    # Locate the anchor BEFORE the current-lineage guard (see _anchor_in_live_context).
    anchor_state = _get_message_storage_state(persistence, around_message_id)
    owning = anchor_state.session_id if anchor_state else None
    if current_session_id and _anchor_in_live_context(persistence, anchor_state, owning or session_id, current_session_id):
        return tool_error("scroll rejected: anchor lives in the current session lineage (already in your active context)", success=False)
    session_meta = _get_session_meta(persistence, session_id)
    if not session_meta or not _in_scope(persistence, scope, session_id, session_meta):
        return tool_error(f"session_id not found: {session_id}", success=False)
    view, err = _loud(lambda: persistence.messages.read_around(session_id, around_message_id, window=window),
                      "get_messages_around failed: %s", "failed to load messages")
    if err:
        return err
    messages = view.window
    extra = {}
    if not messages and owning and owning != session_id:
        # Lineage rebind: the caller paired a parent session_id with a message id
        # living in a descendant — serve the owner's window transparently.
        rebind_view = _same_lineage(persistence, session_id, owning) and _in_scope(persistence, scope, owning) and _quiet(
            lambda: persistence.messages.read_around(owning, around_message_id, window=window),
            None, "rebind get_messages_around failed: %s", with_exc=True)
        if rebind_view and rebind_view.window:
            extra["warning"] = (f"around_message_id {around_message_id} lives in {owning} "
                                f"(child of {session_id}); rebound transparently")
            view, messages, session_id = rebind_view, rebind_view.window, owning
            session_meta = _get_session_meta(persistence, owning) or session_meta
    if not messages and (snapped := _snap_to_nearest(persistence, session_id, around_message_id, window, current_session_id)):
        extra["warning"] = (f"around_message_id {around_message_id} is not in {session_id}; "
                            f"scrolled to its nearest message, {snapped[0]}")
        around_message_id, view = snapped
        messages = view.window
    if not messages:
        return tool_error(f"around_message_id {around_message_id} not in session_id {session_id}", success=False)
    if scope is None and any(m.id == around_message_id and m.role == "user" for m in messages) and (ordered := _quiet(
            lambda: _user_messages_in_order(persistence, session_id, [(session_id, around_message_id)], current_session_id,
                                            opened=True), None, "ordered user messages failed for %s", around_message_id)):
        extra["user_messages_in_order"] = ordered
    return _ok(
        mode="scroll", session_id=session_id, around_message_id=around_message_id,
        session_meta=_session_meta_block(session_meta), window=window,
        # Neighbours are bounded: tool output is most of a window and rarely the answer (1,500 chars),
        # user/assistant text keeps 8,000 (that held every answer keyword on a real recall set, #147548).
        # The anchor itself comes back whole, content and tool-call arguments: scroll is the one shape
        # that retrieves a full message, and an oversized one spills to a file the model can read.
        messages=[_shape_message(m, anchor_id=around_message_id, anchor_args_max=None,
                                 max_content_len=None if m.id == around_message_id
                                 else _SCROLL_TOOL_ROW_MAX if m.role == "tool" else _SCROLL_TEXT_MAX)
                  for m in messages],
        messages_before=view.before, messages_after=view.after,
        hint=("Scroll forward: re-call with around_message_id = the LAST message's "
              "id; backward: the FIRST message's id (the boundary message repeats "
              "as an orientation marker). messages_before/messages_after < window "
              "means you've hit that end of the session."), **extra)


def _dispatch(query, role_filter, limit, persistence, current_session_id, session_id,
              around_message_id, window, sort, profile, detail,
              after=None, before=None, exclude_session_ids=None, scope=None) -> str:
    """Mode dispatch (see module docstring); scroll wins when an anchor is set, and a
    query with a session_id searches inside that session instead of reading it whole."""
    sid = session_id.strip() if isinstance(session_id, str) else ""
    has_query = isinstance(query, str) and bool(query.strip())
    if sid and around_message_id is not None:
        return _scroll(persistence, sid, around_message_id, window, current_session_id, scope)
    if sid and not has_query:
        return _read_scoped(persistence, sid, profile, scope)
    # Browse lists enough recent sessions to pick from; discovery returns a few ranked hits.
    limit = _clamp_int(limit, 3 if has_query else 10, 1, 10)
    if not has_query:
        return _list_recent_sessions(persistence, limit, current_session_id, link_profile=profile, scope=scope)
    sort_norm = sort.strip().lower() if isinstance(sort, str) else None
    try:
        after_ts, before_ts = _parse_iso_bound(after), _parse_iso_bound(before)
    except ValueError as e:
        return tool_error(str(e), success=False)
    sort_norm = sort_norm if sort_norm in ("newest", "oldest") else None
    roles = ([r.strip() for r in role_filter.split(",") if r.strip()] or None) if isinstance(role_filter, str) else None
    detail = "full" if isinstance(detail, str) and detail.strip().lower() == "full" else "adaptive"
    if sid:
        return _search_session(persistence, sid, query.strip(), roles, limit, sort_norm, detail, current_session_id,
                               profile, after_ts=after_ts, before_ts=before_ts, recall_scope=scope)
    return _discover(
        persistence=persistence, query=query.strip(), limit=limit, sort=sort_norm, role_filter=roles, detail=detail,
        current_session_id=current_session_id, link_profile=profile, after_ts=after_ts, before_ts=before_ts,
        exclude_session_ids=_normalize_exclude_session_ids(exclude_session_ids), scope=scope)


def session_search(query: str = "", role_filter: str | None = None, limit: int | None = None, db=None,
                   current_session_id: str | None = None, session_id: str | None = None, around_message_id: int | None = None,
                   window: int = 5, sort: str | None = None, profile: str | None = None, detail: str = "adaptive",
                   after: str | None = None, before: str | None = None, exclude_session_ids: Optional[list[str]] = None,
                   persistence=None) -> str:
    """Run session search through the ``persistence`` handle, or a reader over ``db``'s file without one, closing
    stores opened here. Positional order is frozen for old callers; new parameters are appended after ``detail``."""
    from hermes_constants import get_hermes_home
    from storage_user_copy import format_session_db_unavailable
    from persistence_assembly import open_persistence_reader
    # A raw `@session:<profile>/<id>` link as session_id: ids never contain "/", so
    # split on it and adopt the embedded profile only when none was passed.
    if isinstance(session_id, str) and "/" in session_id:
        emb_profile, _, emb_id = session_id.partition("/")
        if emb_id:
            session_id = emb_id
            if emb_profile and (profile is None or not str(profile).strip()):
                profile = emb_profile
    handles = ExitStack()

    # No handle: recall reads the store file ``db`` holds through its own read-only handle, or the home's
    # store when ``db`` has no file (a managed worker's RuntimeSessionStore, whose every read is an owner
    # RPC without the FTS read API, #141705).
    def _open_own():
        db_path = getattr(db, "db_path", None)
        reader = handles.enter_context(open_persistence_reader(
            Path(db_path) if isinstance(db_path, (str, Path)) else get_hermes_home()))
        reader.ready()
        return reader
    try:
        # The sender scope is the caller's, judged in the caller's own store before any profile swap.
        config = _recall_config()
        scope = None
        if _sender_recall_enabled(config):
            if persistence is None:
                persistence = _quiet(_open_own, None, "session store unavailable for session_search")
                if persistence is None:
                    return tool_error(format_session_db_unavailable(), success=False)
            scope = _sender_recall_scope(config, persistence, current_session_id)
        if scope is not None and profile and str(profile).strip():
            return tool_error(f"profile '{profile}': not available from this chat", success=False)
        # Swap in the named profile's store (read-only) for every shape. Another profile's sessions are
        # never the caller's live context, so its current-lineage guards stay off; the caller's own
        # profile named explicitly (its ``@session:`` links do) is still the caller's own history.
        try:
            profile_store = _resolve_profile_db(profile, handles) if profile else None
        except Exception as e:
            logging.debug("session_search: cannot open profile %r", profile, exc_info=True)
            return tool_error(f"profile '{profile}': {e}", success=False)
        if profile_store is not None:
            from hermes_cli.profiles import profile_matches_home  # health: allow PLC0415 -- avoid 31 ms CLI import on ordinary searches
            persistence = profile_store
            if not profile_matches_home(str(profile)):
                current_session_id = None
        if persistence is None:
            persistence = _quiet(_open_own, None, "session store unavailable for session_search")
            if persistence is None:
                return tool_error(format_session_db_unavailable(), success=False)
        return _dispatch(query, role_filter, limit, persistence, current_session_id, session_id,
                         around_message_id, window, sort, profile, detail,
                         after=after, before=before, exclude_session_ids=exclude_session_ids, scope=scope)
    finally:
        _quiet(handles.close, None, "Failed to close the session_search store")


def check_session_search_requirements() -> bool:
    """Requires the SQLite state database."""
    try:
        from persistence_assembly import profile_scope
        return profile_scope().profile_dir.exists()
    except ImportError:
        return False


SESSION_SEARCH_SCHEMA = {
    "name": "session_search",
    "description": (
        "Search or read past Hermes conversations (FTS5), or scroll inside one. Five shapes, picked by args: `query` = discovery "
        "(top-N matching sessions, top result fully hydrated); `session_id` + "
        "`around_message_id` = scroll (window of messages around an anchor); "
        "`query` + `session_id` = search inside that session's compression lineage (matching messages, "
        "with ids to scroll around); "
        "`session_id` alone = read a whole session — how you resolve an "
        "`@session:<profile>/<id>` link (split on '/' into profile + id); no "
        "args = browse recent sessions. Results are actual DB messages, no LLM. "
        "Searches conversation history ONLY — when the user gave a direct "
        "source (URL, file, contact, live system), inspect that first; never "
        "conclude 'not found' from history alone. Use for questions about past "
        "conversations: 'what did we do about X', 'where did we leave Y'. When "
        "referring the user to a session, write its `link` value verbatim "
        "inline (it renders as a titled link)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "Search query (discovery shape). Keywords, phrases, or boolean "
                    "expressions to find in past sessions. With session_id, searches "
                    "inside that session's compression lineage. Omit to browse recent "
                    "sessions. Ignored when session_id + around_message_id are set "
                    "(scroll shape)."
                ),
            },
            "limit": {
                "type": "integer",
                "description": (
                    "Max sessions to return. Discovery defaults to 3; browse/no-args "
                    "defaults to 10. Bump discovery to 5–10 when the topic "
                    "likely spans several sessions and you want to pick the right one "
                    "to scroll into."
                ),
                "maximum": 10,
            },
            "sort": {
                "type": "string",
                "enum": ["newest", "oldest"],
                "description": (
                    "Discovery shape only. Temporal bias on top of FTS5 ranking: omit "
                    "for relevance-only (exploratory recall), 'newest' for "
                    "\"where did we leave X\", 'oldest' for \"how did X start\"."
                ),
            },
            "detail": {
                "type": "string",
                "enum": ["adaptive", "full"],
                "description": (
                    "Discovery shape only. 'adaptive' fully hydrates the "
                    "top-ranked result and returns only the exact anchor message for "
                    "lower-ranked results. 'full' returns bookends and the complete "
                    "anchored window for every result."
                ),
                "default": "adaptive",
            },
            "after": {
                "type": "string",
                "description": (
                    "Discovery shape only. Inclusive lower bound on session start "
                    "time. ISO date/datetime (e.g. 2026-06-01) or relative duration "
                    "(7d, 24h, 2w = within the last N). Use only when the user names "
                    "a time frame. sort is a ranking bias, not a bound."
                ),
            },
            "before": {
                "type": "string",
                "description": (
                    "Discovery shape only. Exclusive upper bound on session start "
                    "time. ISO date/datetime (a date-only value is midnight UTC that "
                    "day) or relative duration (7d = older than a week). Use only "
                    "when the user names a time frame."
                ),
            },
            "exclude_session_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Discovery shape only. Session ids already inspected this task. "
                    "Those sessions and their lineage are omitted so a later query "
                    "explores instead of repeating the same hit."
                ),
                "maxItems": _EXCLUDE_SESSION_IDS_CAP,
            },
            "session_id": {
                "type": "string",
                "description": (
                    "Session to scroll, search, or read. Use the session_id returned "
                    "from a prior discovery call. With around_message_id: scroll. "
                    "With query: search its compression lineage; each hit's session_id is the one to scroll. "
                    "Alone: read it whole."
                ),
            },
            "around_message_id": {
                "type": "integer",
                "description": (
                    "Scroll shape. Message id to center the window on — use "
                    "match_message_id from a discovery result, or any id from a "
                    "prior window."
                ),
            },
            "window": {
                "type": "integer",
                "description": (
                    "Scroll shape only. Messages to return on each side of the anchor "
                    "(anchor itself always included)."
                ),
                "default": 5,
                "minimum": 1,
                "maximum": 20,
            },
            "role_filter": {
                "type": "string",
                "description": (
                    "Optional. Comma-separated roles to include. Discovery defaults to "
                    "'user,assistant' (tool output is usually noise). Pass "
                    "'user,assistant,tool' to include tool output (debugging tool "
                    "behaviour) or 'tool' to search tool output only."
                ),
            },
            "profile": {
                "type": "string",
                "description": (
                    "Optional. Read sessions from another Hermes profile's database "
                    "(read-only). Use when resolving an `@session:<profile>/<id>` link: "
                    "pass the profile segment here with session_id as the id segment. "
                    "Omit to use the current profile."
                ),
            },
        },
        "required": [],
    },
}


from tools.registry import registry, tool_error

registry.register(
    name="session_search",
    toolset="session_search",
    schema=SESSION_SEARCH_SCHEMA,
    handler=lambda args, **kw: session_search(
        query=args.get("query") or "", limit=args.get("limit"), window=args.get("window", 5),
        detail=args.get("detail", "adaptive"), db=kw.get("db"), current_session_id=kw.get("current_session_id"),
        **{k: args.get(k) for k in ("role_filter", "session_id", "around_message_id", "sort", "profile",
                                    "after", "before", "exclude_session_ids")}),
    check_fn=check_session_search_requirements,
    emoji="🔍")
