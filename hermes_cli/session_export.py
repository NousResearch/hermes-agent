"""Shared renderers for session export commands.

CLI, dashboard, and slash-command surfaces all deal with the same session-shaped data (a session
dict with a ``messages`` list); filtering and human-readable rendering live here so each surface
only loads sessions and writes bytes.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone, UTC
from html import escape as html_escape
import itertools
import json
import os
from typing import Any, Dict, Iterable, Iterator, List, Literal, Optional, Tuple

from agent.redact import redact_sensitive_text
from hermes_cli.timefmt import coerce_epoch
from persistence.housekeeping.maintenance import SessionExport, SessionLineageExport
from storage_limits import resolved_max_export_messages


ExportFormat = Literal["jsonl", "markdown"]
ExportOnly = Literal["user-prompts"]

_EXPORT_FORMATS: dict[str, ExportFormat] = {"jsonl": "jsonl", "markdown": "markdown", "md": "markdown"}
_ONLY_ALIASES = {"user", "prompts", "user-prompts", "user_prompts"}


def normalize_export_format(fmt: str) -> ExportFormat:
    """Return the canonical export format name."""
    value = _EXPORT_FORMATS.get((fmt or "jsonl").strip().lower())
    if value is None:
        raise ValueError(f"Unsupported session export format: {fmt}")
    return value


def normalize_export_only(only: Optional[str]) -> Optional[ExportOnly]:
    """Return the canonical export filter name."""
    if only is None:
        return None
    if only.strip().lower() in _ONLY_ALIASES:
        return "user-prompts"
    raise ValueError(f"Unsupported session export filter: {only}")


def render_sessions_export(sessions: Iterable[dict[str, Any]], *, fmt: str = "jsonl", only: Optional[str] = None) -> str:
    """Render exported sessions in a stable, reusable format.

    ``fmt=jsonl`` with no filter keeps the legacy shape (one full session object per line);
    ``only=user-prompts`` switches the unit to one prompt record per line for piping into
    review / memory-ingestion / prompt-library tooling.
    """
    session_list = list(sessions)
    export_format = normalize_export_format(fmt)
    prompts_only = normalize_export_only(only) == "user-prompts"
    if export_format == "jsonl":
        rows = iter_user_prompt_records(session_list) if prompts_only else session_list
        lines = [json.dumps(row, ensure_ascii=False) for row in rows]
        return ("\n".join(lines) + "\n") if lines else ""
    # One session → its own H1 with body at H2; several → a shared H1, each session H2/H3.
    if prompts_only:
        multi_title, append_body = "User prompts export", _append_prompt_records
        headings = (lambda s: f"User prompts for session {_heading_text(_session_id(s))}",
                    lambda s: f"Session {_heading_text(_session_id(s))}")
    else:
        multi_title, append_body = "Hermes sessions export", _append_session_messages
        headings = (lambda s: f"Session: {_heading_text(_session_title_or_id(s))}",) * 2
    lines: list[str] = []
    single = len(session_list) == 1
    if not single:
        lines += [f"# {multi_title}", ""]
    for session in session_list:
        level = 1 if single else 2
        lines += [f"{'#' * level} {headings[level - 1](session)}", *_session_metadata_lines(session), ""]
        append_body(lines, session, heading_level=level + 1)
    if prompts_only and not session_list:
        lines += ["_No user prompts found._", ""]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines) + "\n"


def export_record_count(sessions: Iterable[dict[str, Any]], *, only: Optional[str] = None) -> tuple[int, str]:
    """Return ``(count, noun)`` for status messages after an export."""
    session_list = list(sessions)
    if normalize_export_only(only) == "user-prompts":
        return sum(1 for _ in iter_user_prompt_records(session_list)), "prompt"
    return len(session_list), "session"


def iter_user_prompt_records(sessions: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Yield one normalized record for each user-authored prompt."""
    for session in sessions:
        session_id = str(session.get("id") or session.get("session_id") or "")
        prompts = [m for m in _messages(session) if m.get("role") == "user"]
        for index, message in enumerate(prompts, start=1):
            record: dict[str, Any] = {
                "session_id": session_id,
                "index": index,
                "created_at": _format_timestamp(message.get("timestamp"), session_id),
                "role": "user",
                "text": _message_text(message.get("content")),
            }
            if (message_id := message.get("id")) is not None:
                record["message_id"] = message_id
            if event_id := message.get("platform_message_id") or message.get("event_id"):
                record["event_id"] = event_id
            yield record


@dataclass(frozen=True)
class SharedReply:
    """One assistant answer cut out of its session for sharing: no neighbouring messages, tool calls,
    reasoning or session metadata. ``text`` is already redacted."""
    number: int
    total: int
    text: str
    attachments_omitted: int


def _user_turns(session: dict[str, Any]) -> list[list[dict[str, Any]]]:
    """The non-user rows after each user message, one list per user turn."""
    turns: list[list[dict[str, Any]]] = []
    for message in _messages(session):
        if message.get("role") == "user":
            turns.append([])
        elif turns:
            turns[-1].append(message)
    return turns


def _share_scrub(text: str) -> str:
    """Credentials become Hermes's non-reusable sentinels (forced: the text leaves the machine) and the
    user's home directory becomes ``~``, so a shared answer names no account or local layout."""
    text = redact_sensitive_text(text, force=True, file_read=True, secret_file=True, redact_url_credentials=True)
    for home in sorted({os.path.expanduser("~"), os.path.realpath(os.path.expanduser("~"))}, key=len, reverse=True):
        if home and home not in (os.sep, "~"):
            text = text.replace(home, "~")
    return text


def select_reply(session: dict[str, Any], number: int) -> SharedReply:
    """The final text answer of user turn *number* (1-based; negative counts from the end). Attachments
    and other non-text parts are left out and counted. Raises ``ValueError`` naming the valid range."""
    turns = _user_turns(session)
    total = len(turns)
    index = number - 1 if number > 0 else total + number
    if number == 0 or not 0 <= index < total:
        raise ValueError(f"No reply {number}: this session has {total} turn{'' if total == 1 else 's'} "
                         f"(use 1..{total}, or -1 for the last).")
    answers = [m for m in turns[index] if m.get("role") == "assistant" and _text_parts(m.get("content"))[0].strip()]
    if not answers:
        raise ValueError(f"Turn {index + 1} has no text reply to share.")
    text, omitted = _text_parts(answers[-1].get("content"))
    return SharedReply(number=index + 1, total=total, text=_share_scrub(text.strip()), attachments_omitted=omitted)


def _text_parts(content: Any) -> tuple[str, int]:
    """``(text, non-text part count)`` of a message's content."""
    if not isinstance(content, list):
        return ("" if content is None else _content_part_text(content)), 0
    texts = [part if isinstance(part, str) else part.get("text") for part in content
             if isinstance(part, str) or (isinstance(part, dict) and isinstance(part.get("text"), str))]
    return "\n".join(texts), len(content) - len(texts)


def render_reply(reply: SharedReply, fmt: str) -> str:
    """``jsonl``: one record; ``markdown``: the answer under a one-line heading."""
    if normalize_export_format(fmt) == "jsonl":
        record = {"reply": reply.number, "text": reply.text, "attachments_omitted": reply.attachments_omitted}
        return json.dumps(record, ensure_ascii=False) + "\n"
    return f"# Reply from Hermes\n\n{reply.text}\n"


def _append_prompt_records(lines: list[str], session: dict[str, Any], *, heading_level: int) -> None:
    prompts = list(iter_user_prompt_records([session]))
    if not prompts:
        lines += ["_No user prompts found._", ""]
        return
    marker = "#" * heading_level
    for prompt in prompts:
        lines.append(f"{marker} {prompt['index']}. {prompt.get('created_at') or 'timestamp unavailable'}")
        if (message_id := prompt.get("message_id")) is not None:
            lines += [f"Message ID: `{message_id}`", ""]
        lines += [str(prompt.get("text") or ""), ""]


def _append_session_messages(lines: list[str], session: dict[str, Any], *, heading_level: int) -> None:
    marker = "#" * heading_level
    visible_messages = [message for message in _messages(session) if message.get("role") != "system"]
    if not visible_messages:
        lines += ["_No messages found._", ""]
        return
    for message in visible_messages:
        role = str(message.get("role") or "unknown")
        timestamp = _format_timestamp(message.get("timestamp"), _session_id(session))
        suffix = f" - {timestamp}" if timestamp else ""
        text = _message_text(message.get("content"))
        if role == "tool":
            tool_name = str(message.get("tool_name") or message.get("name") or "tool")
            lines += [
                f"{marker} Tool: {_heading_text(tool_name)}{suffix}", "",
                f"<details><summary>{html_escape(tool_name)}</summary>", "",
                _fenced_text(text), "", "</details>", "",
            ]
        else:
            label = {"user": "User", "assistant": "Assistant"}.get(role, role.title())
            lines += [f"{marker} {label}{suffix}", "", text, ""]


def _messages(session: dict[str, Any]) -> list[dict[str, Any]]:
    return [message for message in session.get("messages") or [] if isinstance(message, dict)]


def _message_text(content: Any) -> str:
    if isinstance(content, list):
        return "\n".join(part for part in map(_content_part_text, content) if part)
    return "" if content is None else _content_part_text(content)


def _content_part_text(part: Any) -> str:
    if not isinstance(part, dict):
        return part if isinstance(part, str) else str(part)
    for key in ("text", "content"):
        if isinstance(value := part.get(key), str):
            return value
    return json.dumps(part, ensure_ascii=False, sort_keys=True)


def _format_timestamp(value: Any, session_id: Optional[str] = None) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = (value if value.tzinfo else value.replace(tzinfo=UTC)).astimezone(UTC)
    elif (ts := coerce_epoch(value, session_id=session_id)) is None:
        return str(value)  # corrupt cell: odd-looking date, not an aborted export
    else:
        dt = datetime.fromtimestamp(ts, tz=UTC)
    return dt.isoformat(timespec="seconds").replace("+00:00", "Z")


def _session_metadata_lines(session: dict[str, Any]) -> list[str]:
    lines: list[str] = [f"- Session ID: `{_session_id(session)}`"]
    for key, label in (("source", "Source"), ("model", "Model")):
        if session.get(key):
            lines.append(f"- {label}: `{session[key]}`")
    if title := session.get("title"):
        lines.append(f"- Title: {' '.join(str(title).splitlines()).strip()}")
    if started := _format_timestamp(session.get("started_at"), _session_id(session)):
        lines.append(f"- Started: {started}")
    if (message_count := session.get("message_count")) is not None:
        lines.append(f"- Messages: {message_count}")
    return lines


def _session_id(session: dict[str, Any]) -> str:
    return str(session.get("id") or session.get("session_id") or "unknown")


def _session_title_or_id(session: dict[str, Any]) -> str:
    return str(session.get("title") or "").strip() or _session_id(session)


def _heading_text(value: str) -> str:
    return " ".join(str(value).splitlines()).strip() or "unknown"


def _fenced_text(text: str, *, language: str = "text") -> str:
    fence = "```"
    while fence in text:
        fence += "`"
    return f"{fence}{language}\n{text}\n{fence}"


# --- Current-session save helper (shared by CLI /save and gateway /save) ---

SAVE_FORMATS = ("json", "md", "html")
SAVE_TRANSCRIPT_FORMATS = frozenset({"md", "html"})


def export_projection(transcript: bool) -> dict[str, bool]:
    """``export_session`` flags for an export. A transcript shows what the user sees, compaction-archived
    turns included. A JSON snapshot is what an import restores, so it carries every stored row with its
    ``active``/``compacted`` flags: live rows alone would drop every turn in-place compaction archived, and
    ``import_sessions`` brings the flagged rows back archived, never as live context."""
    return {"include_compacted": True} if transcript else {"include_inactive": True}


def export_timings(messages: list[dict[str, Any]], session_id: Optional[str] = None) -> dict[str, Any]:
    """Text-free timing evidence for a session export.

    Exports get attached to bug reports; a reader should not have to infer from raw
    timestamps whether a slow turn was one long model gap or many small tool
    intervals. Hermes persists no model/tool stopwatch samples, so message
    timestamps are the durable floor (``complete`` is therefore always False).
    Ids, roles, counts and durations only: never prompt text, arguments or results.
    Corrupt timestamp cells go through ``coerce_epoch`` like every other reader: they
    count as ``missing`` and never abort the export.
    """
    timestamped = [(msg, ts) for msg in messages
                   if (ts := coerce_epoch(msg.get("timestamp"), session_id=session_id)) is not None]
    role_counts = Counter(str(msg.get("role") or "unknown") for msg in messages)
    tool_calls_emitted = sum(
        len(tc) if isinstance(tc, list) else 1 for tc in (msg.get("tool_calls") for msg in messages) if tc)
    intervals = [{
        "from_message_id": prev.get("id"), "to_message_id": nxt.get("id"),
        "from_role": prev.get("role"), "to_role": nxt.get("role"),
        "gap_ms": max(0, round((nxt_ts - prev_ts) * 1000)),
    } for (prev, prev_ts), (nxt, nxt_ts) in itertools.pairwise(timestamped)]
    iso = lambda ts: datetime.fromtimestamp(ts, tz=UTC).isoformat()
    first_ts, last_ts = (timestamped[0][1], timestamped[-1][1]) if timestamped else (None, None)
    return {
        "source": "message_timestamps",
        "available": bool(timestamped),
        "complete": False,
        "unavailable_reason": None if timestamped else "no_timestamped_messages",
        "message_timestamps": {"available": len(timestamped), "missing": len(messages) - len(timestamped)},
        "first_message_at": iso(first_ts) if first_ts is not None else None,
        "last_message_at": iso(last_ts) if last_ts is not None else None,
        "wall_clock_ms": max(0, round((last_ts - first_ts) * 1000)) if first_ts is not None and last_ts is not None else None,
        "largest_gap_ms": max(i["gap_ms"] for i in intervals) if intervals else None,
        "role_counts": dict(role_counts),
        "tool_result_count": role_counts.get("tool", 0),
        "tool_calls_emitted": tool_calls_emitted,
        "intervals": intervals,
    }


def to_legacy_export_dict(export: SessionExport | SessionLineageExport, *, session_id: Optional[str] = None) -> dict[str, Any]:
    """The export dict the CLI, TUI and gateway write: the session row with ``messages`` (stored row dicts) and
    ``timings``. A lineage is its tip's dict with ``segments``, ``lineage_session_ids``, ``message_count``,
    ``messages`` and ``timings`` replaced; *session_id* is the id the lineage was exported for, which its timings
    name in a corrupt-timestamp warning."""
    if isinstance(export, SessionExport):
        messages = [message.as_wire_row() for message in export.messages]
        return {**export.session.as_dict(), "messages": messages, "timings": export_timings(messages, export.session.id)}
    segments = [to_legacy_export_dict(segment) for segment in export.segments]
    messages = [message.as_wire_row() for message in export.messages]
    return {
        **segments[-1], "segments": segments,
        "lineage_session_ids": list(export.lineage_session_ids), "message_count": export.message_count,
        "messages": messages, "timings": export_timings(messages, session_id),
    }


def assert_exports_safe(store: Any, session_ids: Iterable[str], max_messages: Optional[int] = None) -> None:
    """``assert_export_safe`` for each id on *store* with the limit resolved once (``None`` reads
    ``sessions.max_export_messages``); 0 disables the guard without a read. The first session over the limit
    raises ``ExportTooLarge``; a negative limit raises ``ValueError`` once there is an id to check."""
    if max_messages is None:
        max_messages = resolved_max_export_messages()
    if max_messages == 0:
        return
    for session_id in session_ids:
        store.maintenance.assert_export_safe(session_id, max_messages)


def drop_undone_rows(export: dict[str, Any]) -> dict[str, Any]:
    """Keep live and compaction-archived rows in a ``/save`` JSON snapshot; rows removed by /undo, rewind
    or edit stay out. ``timings`` is rebuilt from the kept rows so it names no dropped row."""
    export["messages"] = [m for m in export["messages"] if m["active"] or m["compacted"]]
    export["timings"] = export_timings(export["messages"], export.get("id"))
    return export


def load_save_snapshot(db: Any, session_id: str, fmt: str, *, persistence: Any = None) -> Optional[dict[str, Any]]:
    """The stored session a ``/save <fmt>`` writes, or None when it has no row. A JSON snapshot loads every
    stored row in memory, so it is refused past ``sessions.max_export_messages``, like ``hermes sessions export``:
    read through *persistence* when given (raises ``ExportTooLarge``), else through *db* (raises
    ``SessionExportTooLargeError``)."""
    transcript = fmt in SAVE_TRANSCRIPT_FORMATS
    if persistence is not None:
        if not transcript:
            assert_exports_safe(persistence, [session_id])
        record = persistence.maintenance.export_session(session_id, **export_projection(transcript))
        export = to_legacy_export_dict(record) if record is not None else None
    else:
        if not transcript:
            db.assert_export_safe(session_id)
        export = db.export_session(session_id, **export_projection(transcript))
    if export and not transcript:
        drop_undone_rows(export)
    return export


SAVE_USAGE = """/save — export the current session to a file
Usage: /save <format> [filename] [redact]

Formats:
  json    full session snapshot (canonical export shape)
  md      readable Markdown transcript
  html    standalone single-file HTML page (shareable, no dependencies)

Options:
  filename   optional output name/path (default: auto-named;
             CLI saves under ~/.hermes/sessions/saved/)
  redact     scrub API keys, tokens, and credentials before writing

Examples:
  /save json
  /save html
  /save md notes.md
  /save html session.html redact"""

_SAVE_FORMAT_ALIASES = {"json": "json", "snapshot": "json", "md": "md", "markdown": "md", "html": "html"}


def normalize_save_format(fmt: Optional[str]) -> str:
    """Map a user-typed /save format token to a canonical format."""
    token = (fmt or "json").strip().lower()
    if token not in _SAVE_FORMAT_ALIASES:
        raise ValueError(f"Unknown format {token!r} — expected one of: json, md, html")
    return _SAVE_FORMAT_ALIASES[token]


def _render_html_for_save(session: dict[str, Any]) -> str:
    from hermes_cli.session_export_html import generate_html_export

    return generate_html_export(session)


_SAVE_RENDERERS = {
    "json": lambda session: json.dumps(session, indent=2, ensure_ascii=False, default=str),
    "md": lambda session: render_sessions_export([session], fmt="markdown"),
    "html": _render_html_for_save,
}


def render_session_for_save(session: dict[str, Any], fmt: str) -> str:
    """Render one exported session dict for /save."""
    renderer = _SAVE_RENDERERS.get(fmt)
    if renderer is None:
        raise ValueError(f"Unknown save format: {fmt!r}")
    return renderer(session)


def default_save_filename(session_id: str, fmt: str) -> str:
    """Default filename for a /save export of the given session."""
    safe_id = "".join(ch for ch in str(session_id) if ch.isalnum() or ch in ("-", "_")) or "session"
    return f"hermes_session_{safe_id}.{fmt}"
