"""Tool lifecycle callbacks (tool.start/complete/progress events), verbose-text capping/redaction, todo-state
projection. Bodies are rebound onto server.py's globals (method_ctx.bind_module) and reference them bare."""

from __future__ import annotations

import json
import logging

from .method_ctx import bind_module
from .store_handles import _persistence_for

# Bound copies resolve these on server.py; the module's own (imported directly) needs them too.
logger = logging.getLogger(__name__)

# Verbose tool text is capped to the Ink render budget (a hair more, so the "[omitted …]" label
# stays informative): unbounded output fed a render-tree blowup that OOM-killed the TUI parent.
# Full output stays in the agent context and the SQLite session, untouched.
# Tool Args/Result text shipped to the TUI for the verbose trail line. The TUI renders only a small
# persisted preview (ui-tui VERBOSE_TRAIL_MAX_CHARS), kept all session and expanded by default — so shipping
# more than that is pure pipe waste AND feeds the Ink render-tree blowup that silently OOM-killed the TUI
# parent (#34095).
_TUI_VERBOSE_TEXT_MAX_CHARS = 1_000
_TUI_VERBOSE_TEXT_MAX_LINES = 16


def _cap_tui_verbose_text(text: str) -> str:
    if len(text) <= _TUI_VERBOSE_TEXT_MAX_CHARS and text.count("\n") < _TUI_VERBOSE_TEXT_MAX_LINES:
        return text
    # Start of the last MAX_LINES lines, then pull forward to the char budget (never mid-line).
    line_start = len(text) - len("\n".join(text.split("\n")[-_TUI_VERBOSE_TEXT_MAX_LINES:]))
    start = max(line_start, len(text) - _TUI_VERBOSE_TEXT_MAX_CHARS)
    if start > line_start:
        next_break = text.find("\n", start)
        if 0 <= next_break < len(text) - 1:
            start = next_break + 1
    tail = text[start:].lstrip()
    omitted_chars = max(0, len(text) - len(tail))
    omitted_lines = text[:start].count("\n")
    omitted = f"{omitted_lines} lines / {omitted_chars} chars" if omitted_lines else f"{omitted_chars} chars"
    return f"[showing verbose tail; omitted {omitted}]\n{tail}"


def _redact_tui_verbose_text(text: str) -> str:
    try:
        from agent.redact import redact_sensitive_text
        redacted = redact_sensitive_text(str(text), force=True)
    except Exception:
        return ""
    return _cap_tui_verbose_text(redacted)


def _verbose_text(render, fallback) -> str:
    """Redacted+capped ``render()``; ``fallback()`` when rendering raises."""
    try:
        raw = render()
    except Exception:
        raw = fallback()
    return _redact_tui_verbose_text(raw)


def _tool_args_text(args: dict) -> str:
    return _verbose_text(lambda: json.dumps(args or {}, indent=2, ensure_ascii=False, default=str), lambda: str(args or {}))


def _tool_result_text(result: object) -> str:
    def render():
        from session_rules.turns import _multimodal_text_summary
        return _multimodal_text_summary(result)

    return _verbose_text(render, lambda: str(result))


def _fmt_tool_duration(seconds: float | None) -> str:
    if seconds is None:
        return ""
    if seconds < 10:
        return f"{seconds:.1f}s"
    if seconds < 60:
        return f"{round(seconds)}s"
    mins, secs = divmod(round(seconds), 60)
    return f"{mins}m {secs}s" if secs else f"{mins}m"


def _count_list(obj: object, *path: str) -> int | None:
    cur = obj
    for key in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return len(cur) if isinstance(cur, list) else None


# tool name -> (count-from-result, verb, singular, plural) for the tool.complete summary line.
_SUMMARY_COUNTERS = {
    "web_search": (lambda d: _count_list(d, "data", "web"), "Did", "search", "searches"),
    "web_extract": (lambda d: _count_list(d, "results") or _count_list(d, "data", "results"), "Extracted", "page", "pages"),
}


def _tool_summary(name: str, result: str, duration_s: float | None) -> str | None:
    try:
        data = json.loads(result)
    except Exception:
        data = None
    if not isinstance(data, dict):
        return None
    dur = _fmt_tool_duration(duration_s)
    suffix = f" in {dur}" if dur else ""
    warning = str(data.get("fallback_warning") or "").strip()
    if warning:
        return f"{warning}{suffix}"
    entry = _SUMMARY_COUNTERS.get(name)
    if entry is None:
        return None
    n = entry[0](data)
    return f"{entry[1]} {n} {entry[2] if n == 1 else entry[3]}{suffix}" if n is not None else None


def _normalize_todo_state(value: object) -> dict | None:
    """Return a client-safe full todo snapshot or ``None`` when malformed."""
    if not isinstance(value, dict) or not isinstance(value.get("todos"), list):
        return None
    try:
        revision = max(0, int(value.get("revision") or 0))
    except (TypeError, ValueError):
        return None
    todos = list(value["todos"])
    # Unused TodoStore snapshot() is {todos: [], revision: 0}: attaching it on resume stamps a client
    # watermark and blocks unversioned tool.start merges. Empty at revision >= 1 is a real clear.
    if not todos and revision == 0:
        return None
    return {"todos": todos, "revision": revision}


def _cache_todo_state(session: dict, state: dict | None) -> None:
    """Keep the newest snapshot on the session (revision-monotonic)."""
    cached = _normalize_todo_state(session.get("todo_state")) if state is not None else None
    if state is not None and (cached is None or state["revision"] >= cached["revision"]):
        session["todo_state"] = state


def _session_todo_state(session: dict) -> dict | None:
    """Return the newest live/cached todo snapshot for a runtime session."""
    cached = _normalize_todo_state(session.get("todo_state"))
    live = None
    snapshot = getattr(getattr(session.get("agent"), "_todo_store", None), "snapshot", None)
    if callable(snapshot):
        try:
            live = _normalize_todo_state(snapshot())
        except Exception:
            logger.debug("failed to read live todo state", exc_info=True)
    if live is not None and (cached is None or live["revision"] >= cached["revision"]):
        cached = live
    if cached is not None:
        session["todo_state"] = cached
    return cached


def _attach_todo_state(payload: dict, session: dict) -> dict:
    """Attach the authoritative todo snapshot to a session response."""
    state = _session_todo_state(session)
    if state is not None:
        payload["todo_state"] = state
    return payload


def _todo_state_from_db(db, session_id: str) -> dict | None:
    """Cold-resume Todo snapshot without the REST page or model-history limits."""
    from tools.todo_tool import MAX_TODO_RESULT_CHARS
    with _persistence_for(db) as persistence:
        if persistence is None:
            return None
        try:
            content = persistence.messages.latest_todo_result(session_id, max_chars=MAX_TODO_RESULT_CHARS)
            if not isinstance(content, str) or len(content) > MAX_TODO_RESULT_CHARS:
                return None
            return _normalize_todo_state(json.loads(content))
        except (TypeError, ValueError):
            return None
        except Exception:
            logger.debug("failed to read persisted todo state", exc_info=True)
            return None


def _todo_state_from_history(history) -> dict | None:
    """Latest todo snapshot from a loaded transcript, for resume paths that answer before an AIAgent (and
    its live TodoStore) exists: the newest tool result paired with an assistant Todo-tool call (aliases and
    the ``tool_call`` bridge included) IS it."""
    if not isinstance(history, list) or not history:
        return None
    try:
        from tools.todo_tool import MAX_TODO_RESULT_CHARS, is_todo_tool_call
        todo_call_ids = {
            call.get("id")
            for msg in history if isinstance(msg, dict)
            for call in msg.get("tool_calls") or []
            if isinstance(call, dict) and call.get("id") and is_todo_tool_call(call)
        }
        if not todo_call_ids:
            return None
        for msg in reversed(history):
            if not isinstance(msg, dict) or msg.get("role") != "tool" or msg.get("tool_call_id") not in todo_call_ids:
                continue
            content = msg.get("content", "")
            if not isinstance(content, str) or len(content) > MAX_TODO_RESULT_CHARS or '"todos"' not in content:
                continue
            try:
                return _normalize_todo_state(json.loads(content))
            except Exception:
                continue
        return None
    except Exception:
        logger.debug("failed to derive todo state from history", exc_info=True)
        return None


def _tool_result_needs_user(result: object) -> bool:
    """A failed call the user still has to see. Display policy must not swallow it."""
    if not isinstance(result, str) or not result:
        return False
    try:
        data = json.loads(result)
    except Exception:
        return False
    if not isinstance(data, dict):
        return False
    if data.get("success") is False or data.get("ok") is False:
        return True
    error = data.get("error")
    if isinstance(error, str) and bool(error.strip()):
        return True
    # terminal reports a failed command as {output, exit_code: 1, error: null}:
    # a non-zero exit is a failure the user must see even without an error string.
    exit_code = data.get("exit_code")
    return isinstance(exit_code, int) and exit_code != 0 and not isinstance(exit_code, bool)


def _tool_labels(name: str, args: dict) -> list[dict] | None:
    from agent.display import tool_labels_for_call

    return [label.as_payload() for label in tool_labels_for_call(name, args)] or None


def _connector_tool_lifecycle(name: str, args: dict) -> bool:
    from tools.connectors import is_connector_name

    if name == "manage_connections" or is_connector_name(name):
        return True
    if name != "tool_call" or not isinstance(args, dict):
        return False
    calls = args.get("calls") if isinstance(args.get("calls"), list) else [args]
    return any(isinstance(call, dict) and (call.get("name") == "manage_connections"
               or is_connector_name(call.get("name"))) for call in calls)


def _connector_lifecycle_is_stale(sid: str, name: str, args: dict) -> bool:
    if not _connector_tool_lifecycle(name, args):
        return False
    owner = _current_runtime_session_record.get()
    return owner is not None and (_sessions.get(sid) is not owner or owner.get("_finalized", False))


def _emit_tool_lifecycle(event, sid, name, args, payload):
    if not _connector_tool_lifecycle(name, args):
        return _emit(event, sid, payload)
    from tui_gateway.connector_payload import connector_ui_payload
    from tui_gateway.event_replay import _stamp_event

    payload = connector_ui_payload(payload)
    # Capture the owner after projection so id reuse cannot redirect its link,
    # then release the session lock before potentially blocking transport I/O.
    with _sessions_lock:
        if _connector_lifecycle_is_stale(sid, name, args):
            return
        transport = (_sessions.get(sid) or {}).get("transport")
        if transport is None:
            transport = current_transport() or _stdio_transport
    frame = _event_frame(event, sid, payload)
    from tui_gateway.transport import write_stamped
    line = _stamp_event(frame)
    from tui_gateway.hosted_room_member_activity import project_room_member_activity
    project_room_member_activity(frame, _sessions)
    write_stamped(transport, frame, line)


def _on_tool_start(sid: str, tool_call_id: str, name: str, args: dict):
    if _connector_lifecycle_is_stale(sid, name, args):
        return
    session = _sessions.get(sid)
    if session is not None:
        with contextlib.suppress(Exception):
            from agent.display import capture_local_edit_snapshot
            task_id = session.get("session_key") or getattr(session.get("agent"), "session_id", None) or sid
            snapshot = capture_local_edit_snapshot(name, args, task_id=task_id)
            if snapshot is not None:
                session.setdefault("edit_snapshots", {})[tool_call_id] = snapshot
        session.setdefault("tool_started_at", {})[tool_call_id] = time.time()
        # A preview prepared for an earlier call whose completion never fired (failed
        # flush) must not attach to a provider that reuses the same call id.
        session.setdefault("tool_result_metadata", {}).pop(tool_call_id, None)
    if (_tool_progress_enabled(sid) or _tool_lifecycle_required_for_ui(name)
            or _connector_tool_lifecycle(name, args)):
        payload: dict[str, object] = {"tool_id": tool_call_id, "name": name, "context": _tool_ctx(name, args)}
        if (labels := _tool_labels(name, args)) is not None:
            payload["labels"] = labels
        # Full args (not just the 80-char `context` preview) so the desktop's expanded tool row is complete
        # while the tool runs. args.todos may be a partial merge — tool.complete is the truth.
        if args:
            payload["args"] = args
        if _session_verbose(sid) and (args_text := _tool_args_text(args)):
            payload["args_text"] = args_text
        _emit_tool_lifecycle("tool.start", sid, name, args, payload)


def _prepare_tool_result_metadata(sid: str, tool_call_id: str, name: str, args: dict, result: str) -> dict:
    """Non-emitting preview preparation for the canonical tool-result append.

    Retain the exact preview for the post-flush event, including an empty preview
    for failed/no-op edits. A cold client reads the same sidecar from SQLite.
    """
    session = _sessions.get(sid)
    snapshot = session.setdefault("edit_snapshots", {}).pop(tool_call_id, None) if session is not None else None
    metadata = {}
    with contextlib.suppress(Exception):
        from agent.display import render_edit_diff_with_delta
        rendered: list[str] = []
        if render_edit_diff_with_delta(name, result, function_args=args, snapshot=snapshot, print_fn=rendered.append):
            metadata["inline_diff"] = "\n".join(rendered)
    if session is not None:
        session.setdefault("tool_result_metadata", {})[tool_call_id] = metadata
    return {"tool_result_metadata": metadata} if metadata else {}


def _has_rounded_int(value) -> bool:
    """Whether a decoded JSON *value* holds an integer that a double cannot."""
    left = [value]  # a loop: a result may nest deeper than Python recurses
    while left:
        item = left.pop()
        if isinstance(item, (dict, list)):
            left.extend(item.values() if isinstance(item, dict) else item)
        # The part above its trailing zero bits is what a double's 53 bits must hold.
        elif isinstance(item, int) and item != 0 and (item // (item & -item)).bit_length() > 53:
            return True
    return False


def _on_tool_complete(sid: str, tool_call_id: str, name: str, args: dict, result: str):
    session = _sessions.get(sid)
    prepared = session.setdefault("tool_result_metadata", {}) if session is not None else {}
    # Consume the pre-flush preview even when this completion is dropped as stale.
    metadata = prepared.pop(tool_call_id, None)
    if _connector_lifecycle_is_stale(sid, name, args):
        return
    payload = {"tool_id": tool_call_id, "name": name, "args": args}
    if (labels := _tool_labels(name, args)) is not None:
        payload["labels"] = labels
    if metadata is None:
        # Native runtimes may emit lifecycle callbacks without the tool executor.
        metadata = _prepare_tool_result_metadata(sid, tool_call_id, name, args, result).get("tool_result_metadata", {})
        prepared.pop(tool_call_id, None)
    payload.update(metadata)
    started_at = session.setdefault("tool_started_at", {}).pop(tool_call_id, None) if session is not None else None
    duration_s = time.time() - started_at if started_at else None
    if duration_s is not None:
        payload["duration_s"] = duration_s
    try:
        payload["result"] = json.loads(result)
    except Exception:
        payload["result"] = result
    # The model needs the full read-before-write repair instructions in its tool result,
    # but the Desktop/TUI tool card lives in the user's transcript. Keep its no-write
    # outcome without copying the model-facing refusal paragraph into that card.
    presentation_result = result
    if (name == "write_file" and isinstance(payload["result"], dict)
            and payload["result"].get("stale_write_blocked") is True):
        payload["result"] = {**payload["result"], "error": "Write skipped: file was not modified."}
        presentation_result = json.dumps(payload["result"], ensure_ascii=False)
    summary = _tool_summary(name, result, duration_s)
    if summary:
        payload["summary"] = summary
    from agent.display import _detect_tool_failure
    from agent.terminal_image import tool_image_path
    if image_path := tool_image_path(name, args, payload["result"], is_error=_detect_tool_failure(name, result)[0]):
        payload["image_path"] = image_path
    if _session_verbose(sid) and (result_text := _tool_result_text(presentation_result)):
        payload["result_text"] = result_text
    from tools.todo_tool import is_todo_tool_name

    todo_state = _normalize_todo_state(payload.get("result")) if is_todo_tool_name(name) else None
    # JavaScript clients read numbers as doubles, which turn a 64-bit chat id into another one: send
    # such a result as the tool's own text, the form they already take a non-JSON result in. Connector
    # results stay structured: their secret fields are masked by key.
    if not _connector_tool_lifecycle(name, args) and _has_rounded_int(payload["result"]):
        payload["result"] = result
    if todo_state is not None:
        payload.update(todo_state)
        if session is not None:
            _cache_todo_state(session, todo_state)
    from agent.display import is_neutral_failure
    if (_tool_progress_enabled(sid) or payload.get("inline_diff") or _tool_lifecycle_required_for_ui(name)
            or is_todo_tool_name(name) or _connector_tool_lifecycle(name, args)
            or (_tool_result_needs_user(result) and not is_neutral_failure(name, result))):
        _emit_tool_lifecycle("tool.complete", sid, name, args, payload)
    # Task state is application data, not tool-progress chrome: a dedicated full-snapshot event lets
    # every client reconcile without parsing tool args.
    if todo_state is not None:
        _emit("todo.updated", sid, todo_state)
    # A tool (a plugin adding goal criteria, parking the goal) can move automation state mid-turn: repaint
    # the cards now, not at turn end. Revision-gated, so an ordinary tool emits nothing.
    if session is not None:
        _publish_session_control_snapshot(sid, session, only_if_changed=True)


# ── _on_tool_progress dispatch: each handler takes (sid, name, preview, kw) ─────────────────────
# `tool.started` is dropped on purpose: _on_tool_start already emits the authoritative tool.start with
# the stable id and args; an id-less duplicate row makes the desktop live view diverge from history.

def _progress_tool_progress(sid, name, preview, kw):
    # Live MCP progress on a running tool row: tool chrome, so it follows display.tool_progress.
    if _tool_progress_enabled(sid):
        from tools.context import tool_progress_payload
        _emit("tool.progress", sid, tool_progress_payload(name, preview, kw))


def _output_risk_payload(name, kw) -> dict | None:
    """The ``tool.output_risk`` payload for one progress callback, else ``None`` when it carries no risk metadata.

    gateway/local_viewer_events.publish_progress reuses it so a gateway-owned run emits the identical shape.
    """
    metadata = kw.get("risk_metadata")
    if not isinstance(metadata, dict):
        return None
    return {
        "tool_id": str(kw.get("tool_call_id") or ""), "name": str(name), "risk": str(metadata.get("risk") or "low"),
        "findings": [str(item) for item in metadata.get("findings", [])], "redacted": bool(metadata.get("redacted", False)),
    }


def _progress_output_risk(sid, name, preview, kw):
    # A risk badge on a tool row: tool chrome, so it follows display.tool_progress.
    payload = _output_risk_payload(name, kw)
    if payload is not None and _tool_progress_enabled(sid):
        _emit("tool.output_risk", sid, payload)


def _progress_reasoning(sid, name, preview, kw):
    if not _session_show_reasoning(sid):
        return
    _emit("reasoning.available", sid, {"text": str(preview), **({"verbose": True} if _session_verbose(sid) else {})})


def _progress_moa_reference(sid, name, preview, kw):
    # Reference-model output lands in the reasoning disclosure. Answer-only drops it.
    if not _session_show_reasoning(sid):
        return
    # `name` is the slot label, `preview` the text.
    ref_payload: dict[str, object] = {"label": str(name), "text": str(preview or "")}
    for key, out in (("moa_index", "index"), ("moa_count", "count")):
        if kw.get(key) is not None:
            ref_payload[out] = kw[key]
    _emit("moa.reference", sid, ref_payload)


def _progress_moa_progress(sid, name, preview, kw):
    # Drives the status-bar `MOA: 2/3 refs done`; both counters required for deterministic rendering.
    refs_done, refs_total = kw.get("moa_refs_done"), kw.get("moa_refs_total")
    if not _session_show_reasoning(sid) or refs_done is None or refs_total is None:
        return
    _emit("moa.progress", sid, {"label": str(name or ""), "refs_done": int(refs_done), "refs_total": int(refs_total)})


def _progress_moa_phase(sid, name, preview, kw):
    # Currently only phase="aggregator" fires, once fan-out completes.
    phase = kw.get("moa_phase")
    if not phase or not _session_show_reasoning(sid):
        return
    phase_payload: dict[str, object] = {"phase": str(phase)}
    for key, out in (("moa_refs_done", "refs_done"), ("moa_refs_total", "refs_total")):
        if kw.get(key) is not None:
            phase_payload[out] = int(kw[key])
    if name:
        phase_payload["aggregator"] = str(name)
    _emit("moa.phase", sid, phase_payload)


def _not_none(v):
    return v is not None


def _str_list(v):
    return [str(x) for x in v]


def _int_or_skip(v):
    """Per-branch token/api rollups tolerate junk from older emitters: unparsable -> field omitted."""
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


# Optional subagent.* payload fields in WIRE ORDER: (source key, present-when, coerce). Identity fields
# are all optional: older emitters omit them and the TUI spawn tree falls back to flat rendering.
# `tool_name`/`text` are fed from the positional name/preview; `output_tail` is a list of dicts.
_SUBAGENT_FIELDS = (
    ("subagent_id", bool, str), ("parent_id", bool, str), ("child_session_id", bool, str),
    ("delegation_id", bool, str), ("depth", _not_none, int), ("model", bool, str), ("tool_count", _not_none, int),
    ("toolsets", bool, _str_list), ("input_tokens", _not_none, _int_or_skip), ("output_tokens", _not_none, _int_or_skip),
    ("reasoning_tokens", _not_none, _int_or_skip), ("api_calls", _not_none, _int_or_skip),
    ("files_read", bool, _str_list), ("files_written", bool, _str_list), ("output_tail", bool, list),
    ("tool_name", bool, str), ("text", bool, str), ("status", bool, str), ("summary", bool, str),
    ("duration_seconds", _not_none, float),
)


def _subagent_payload(event_type: str, name: str | None, preview, kw: dict, *, show_reasoning: bool) -> dict:
    payload = {"goal": str(kw.get("goal") or ""), "task_count": int(kw.get("task_count") or 1), "task_index": int(kw.get("task_index") or 0)}
    source = {**kw, "tool_name": name, "text": preview}
    for key, present, coerce in _SUBAGENT_FIELDS:
        if present(source.get(key)):
            val = coerce(source[key])
            if val is not None:
                payload[key] = val
    # subagent.thinking's text is the child's chain of thought: with reasoning hidden the
    # delegate card must not leak it, same policy as the child-mirror's reasoning.delta.
    if event_type == "subagent.thinking" and not show_reasoning:
        payload.pop("text", None)
    if preview and event_type == "subagent.tool":
        payload["tool_preview"] = str(preview)
        payload["text"] = str(preview)
    return payload


def _progress_subagent(sid: str, name: str, preview, kw, event_type):
    payload = _subagent_payload(event_type, name, preview, kw, show_reasoning=bool(_session_show_reasoning(sid)))
    # subagent.text is the child's per-token reply, relayed solely to feed a watch window's live mirror
    # (keyed off the child sid); on the parent it's hundreds of ignored frames, so skip it.
    if event_type != "subagent.text":
        _emit(event_type, sid, payload)
    # The child runs under the PARENT's profile: the mirror and its liveness registry are scoped to
    # that home. A parent record already gone (close / WS orphan reap mid-turn) cannot be attributed
    # to a profile — bind nothing rather than fold the run into the launch profile.
    if (parent := _sessions.get(sid)) is not None:
        _mirror_subagent_to_child(event_type, payload, parent.get("profile_home"))


# event_type -> (handler, requires): `requires` names the arg that must be truthy for the row to be
# emitted at all ("name" / "preview" / None).
_PROGRESS_HANDLERS = {
    "tool.output_risk": (_progress_output_risk, "name"), "tool.progress": (_progress_tool_progress, "name"),
    "reasoning.available": (_progress_reasoning, "preview"),
    "moa.reference": (_progress_moa_reference, "name"),
    # Answer-only drops MoA content (references, progress/phase lines that land in the reasoning
    # disclosure or activity log) but keeps this: a bare state transition both clients use only
    # for the busy indicator. Same rule as subagent.thinking: frame kept, text dropped.
    "moa.aggregating": (lambda sid, name, preview, kw: _emit("moa.aggregating", sid, {"aggregator": str(name or "")}), None),
    "moa.progress": (_progress_moa_progress, None), "moa.phase": (_progress_moa_phase, None),
}


def _on_tool_progress(
    sid: str, event_type: str, name: str | None = None, preview: str | None = None,
    _args: dict | None = None, **_kwargs,
):
    if event_type == "tool.started" and name:
        return
    # Subagent lifecycle is application state (Desktop status stack, TUI spawn tree), not
    # tool-progress chrome: it must survive display.tool_progress=off like todo.updated does.
    if event_type.startswith("subagent."):
        return _progress_subagent(sid, name, preview, _kwargs, event_type)
    # No blanket tool_progress gate here: reasoning.available and moa.* are reasoning
    # content that follow display.show_reasoning in their own handlers.
    handler, requires = _PROGRESS_HANDLERS.get(event_type, (None, None))
    if handler is not None and (requires is None or {"name": name, "preview": preview}[requires]):
        handler(sid, name, preview, _kwargs)


def register(server) -> None:
    """Publish this module's helpers + handlers onto ``server``, rebound to its globals."""
    bind_module(globals(), server, skip=("_",))
