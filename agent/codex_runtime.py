"""Codex API runtime — App Server and Responses-API streaming paths. Every entry point takes the parent
AIAgent first: ``run_codex_app_server_turn`` drives one ``codex app-server`` subprocess turn;
``run_codex_stream`` runs one streaming Codex Responses call."""

from __future__ import annotations

import contextvars
import functools
import json
import logging
import os
import threading
import time
from contextlib import suppress
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Protocol, runtime_checkable

from agent import turn_tool_tally
from agent.codex_headers import is_official_codex_base_url
from agent.display import redact_tool_args_for_display
from agent.provider_error_resets import responses_reset_fields
from agent.reasoning_summaries import redact_reasoning_fields
from agent.redact import redact_sensitive_text
from agent.redact_phone_policy import redact_assistant_reply
from agent.review_signals import restart_skill_review_count, reviews_due
from agent.stream_ending import INCOMPLETE_KINDS, StreamEndKind, responses_stream_ending
from agent.stream_single_writer import carry_shown_text, claim_stream_writer, stream_writer_is_current
from agent.turn_failure_copy import CODEX_RECONNECTING_NOTICE
from agent.usage_pricing import first_counted_usage
from agent.stream_wire_activity import watch_raw_bytes
from agent.transports.hermes_tools_mcp_server import HERMES_TOOLS_MCP_SERVER_NAME
from agent.sdk_transform_bypass import bypass_sdk_request_transform
from agent.stream_diag import api_timed_open, api_timing_mark, buffer_connect_exhausted_notice, note_first_output
from agent.compaction.context_accounting import set_usage_anchor
from hermes_constants import PARTIAL_STREAM_STUB_ID
from persistence.workers.vocabulary import CODEX_THREAD_ID_MODEL_CONFIG_KEY

logger = logging.getLogger(__name__)
_codex_watchdog_state_var: contextvars.ContextVar[Any | None] = contextvars.ContextVar(
    "codex_watchdog_state", default=None
)

_DEFAULT_STREAM_DRAIN_TIMEOUT = 2.0


def _stream_drain_timeout() -> float:
    """``agent.stream_drain_timeout`` (seconds) — how long the post-terminal SSE drain may block.

    The drain is a courtesy to Relay's finalizer, never a correctness requirement: ``final`` is fully
    assembled before it starts. A relay that never closes the socket after ``response.completed`` would
    otherwise wedge the turn until the idle watchdog discards the already-billed response (#103864).
    ``0`` skips the drain entirely.
    """
    try:
        from hermes_cli.config import load_config_readonly
        agent_cfg = load_config_readonly().get("agent")
        value = agent_cfg.get("stream_drain_timeout") if isinstance(agent_cfg, dict) else None
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return max(0.0, float(value))
    except Exception:
        pass
    return _DEFAULT_STREAM_DRAIN_TIMEOUT


def _call_guarded(fn: Callable | None, fail_msg: str, *fail_args: Any, args: tuple = (), kwargs: dict | None = None):
    """Invoke an optional display/debug callback; a buggy hook must never tear down the turn."""
    if fn is None:
        return
    try:
        fn(*args, **(kwargs or {}))
    except Exception:
        logger.debug(fail_msg, *fail_args, exc_info=True)


def _codex_request_failure_details(error: BaseException) -> tuple[int | None, str]:
    """(serialized request bytes, exception class chain); the buffered ``httpx.Request`` content
    on OpenAI connection errors gives the exact byte count without logging payloads or URLs."""
    request_body_bytes: int | None = None
    exception_classes: list[str] = []
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen and len(seen) < 8:
        seen.add(id(current))
        exception_classes.append(type(current).__name__)
        if request_body_bytes is None:
            content = None
            with suppress(Exception):
                content = getattr(getattr(current, "request", None), "content", None)
            if isinstance(content, str):
                request_body_bytes = len(content.encode("utf-8"))
            elif isinstance(content, (bytes, bytearray, memoryview)):
                request_body_bytes = len(content)
        implicit_chain = current.__cause__ is None and not current.__suppress_context__
        current = current.__context__ if implicit_chain else current.__cause__
    return request_body_bytes, " <- ".join(exception_classes)


def _prune_zero_event_retry_payload(api_kwargs: dict, attempt: int, attempts: int) -> dict:
    """#95429 criterion 3: a reconnect after an attempt that produced no stream event must not resend
    a pathological payload unchanged. Inline ``function_call_output`` strings over the per-result
    threshold (results that escaped commit-time persistence) are spilled through the standard
    policy -- bounded preview + recoverable ``<persisted-output>`` reference -- and ONE log line
    records the size delta. When nothing is prunable the resend is logged as unchanged. The
    caller's kwargs are never mutated; only the retried wire payload changes."""
    from tools.results import DEFAULT_BUDGET
    from tools.results import maybe_persist_tool_result

    items = api_kwargs.get("input")
    if not isinstance(items, list):
        return api_kwargs
    before = len(json.dumps(items, default=str).encode("utf-8"))
    if before <= DEFAULT_BUDGET.turn_budget:
        return api_kwargs
    # A skill_view output loads whole (tools/results.py PINNED_THRESHOLDS), on a retry too.
    skill_calls = {item.get("call_id") for item in items
                   if isinstance(item, dict) and item.get("type") == "function_call" and item.get("name") == "skill_view"}
    pruned_items, pruned = [], 0
    for item in items:
        output = item.get("output") if isinstance(item, dict) and item.get("type") == "function_call_output" else None
        if isinstance(output, str) and item.get("call_id") not in skill_calls:
            replaced = maybe_persist_tool_result(content=output, tool_name="codex_zero_event_retry",
                                                 tool_use_id=str(item.get("call_id") or "call"),
                                                 config=DEFAULT_BUDGET, threshold=DEFAULT_BUDGET.default_result_size)
            if replaced != output:
                item, pruned = {**item, "output": replaced}, pruned + 1
        pruned_items.append(item)
    if not pruned:
        logger.warning("Codex zero-event retry (attempt %s/%s): no prunable tool output; resending payload "
                       "unchanged (serialized_input_bytes=%s, model=%s)", attempt, attempts, before, api_kwargs.get("model"))
        return api_kwargs
    after = len(json.dumps(pruned_items, default=str).encode("utf-8"))
    logger.warning("Codex zero-event retry (attempt %s/%s): spilled %d oversized tool output(s) before reconnect, "
                   "serialized_input_bytes=%s -> %s (model=%s)", attempt, attempts, pruned, before, after,
                   api_kwargs.get("model"))
    return {**api_kwargs, "input": pruned_items}


def _coerce_usage_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(value, 0)
    if isinstance(value, float):
        return max(int(value), 0)
    if isinstance(value, str):
        # Only the str->int parse is guarded; a float NaN still raises like it always has.
        with suppress(ValueError):
            return max(int(value), 0)
    return 0


def _queue_token_counts(
    agent, fail_msg: str, *fail_extra: Any, counts: Callable[[], dict], session_id: Any = None,
) -> None:
    """Enqueue per-call accounting for the session store's usage writer. ``counts`` is built
    lazily inside the guarded try so a stub agent without a session DB is never touched."""
    if not (agent._session_db and (session_id or agent.session_id)):
        return
    target_session_id = agent.session_id if session_id is None else session_id
    try:
        if not agent._session_db_created:
            agent._ensure_db_session()
        from agent.turn_usage import queue_usage
        queue_usage(agent, session_id=target_session_id, **counts())
    except Exception as exc:
        logger.debug(fail_msg, target_session_id, *fail_extra, exc)


def _record_codex_app_server_usage(agent, turn, messages=None, *, adjudicate: bool = True) -> dict[str, Any]:
    """Translate Codex app-server token usage into Hermes accounting. Prompt bucket = uncached + cached
    + cache-write input; a turn with no usage still counts as one API call.
    ``messages`` (the transcript mirror) lets real usage anchor the next preflight: this runtime bypasses
    the main loop's capture, and the mirror is never compacted natively, so without an anchor the rough
    estimate grows monotonically and hermes-mode fires thread compaction on tiny threads (#100381).
    ``adjudicate=False`` (a compact-only turn, an estimate-only report, or a stopped, failed or
    deadline-accepted turn without a real reading) accounts the call but
    neither feeds the compressor, anchors, nor consumes the pending post-compaction verdict: nothing measured
    the compacted thread."""
    from agent.prompt_cache_lifecycle import session_totals_lock
    from agent.turn_usage import (
        add_session_usage, cache_clock_column, feed_compressor_usage, unlatch_compressor_on_usage_less_response,
        usage_cost_or_unknown,
    )

    usage = getattr(turn, "token_usage_last", None)
    compressor = getattr(agent, "context_compressor", None)

    def billing(**extra):
        return dict(model=agent.model, billing_provider=agent.provider, billing_base_url=agent.base_url, api_call_count=1, **extra)
    if not isinstance(usage, dict) or not usage:
        with session_totals_lock(agent):
            agent.session_api_calls += 1
            commit_session_id = agent.session_id if agent._session_db else None
        unlatch_compressor_on_usage_less_response(compressor, accepted=adjudicate)
        _queue_token_counts(
            agent, "Codex app-server api-call persistence failed (session=%s): %s",
            counts=lambda: billing(billing_mode="subscription_included"),
            session_id=commit_session_id,
        )
        return {}
    from agent.usage_pricing import CanonicalUsage
    # ``inputTokens`` is INCLUSIVE of ``cachedInputTokens`` (same contract as the Responses API, see
    # normalize_usage's codex_responses branch); CanonicalUsage.prompt_tokens re-adds cache_read on top of
    # input_tokens, so the canonical input bucket must be the UNCACHED remainder or cached tokens count twice.
    # ``cacheWriteInputTokens`` (codex-rs TokenUsageBreakdown, from Responses
    # ``input_tokens_details.cache_write_tokens``) is inside ``inputTokens`` too; older servers omit it (0).
    cache_read_tokens = _coerce_usage_int(usage.get("cachedInputTokens"))
    cache_write_tokens = _coerce_usage_int(usage.get("cacheWriteInputTokens"))
    canonical_usage = CanonicalUsage(
        input_tokens=max(0, _coerce_usage_int(usage.get("inputTokens")) - cache_read_tokens - cache_write_tokens),
        output_tokens=_coerce_usage_int(usage.get("outputTokens")),
        cache_read_tokens=cache_read_tokens, cache_write_tokens=cache_write_tokens,
        reasoning_tokens=_coerce_usage_int(usage.get("reasoningOutputTokens")), raw_usage=usage,
    )
    prompt_tokens = canonical_usage.prompt_tokens
    total_tokens = _coerce_usage_int(usage.get("totalTokens")) or canonical_usage.total_tokens
    token_counts = {f: getattr(canonical_usage, f) for f in
                    ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens")}
    usage_dict = {"prompt_tokens": prompt_tokens, "completion_tokens": canonical_usage.output_tokens,
                  "total_tokens": total_tokens, **token_counts}
    if compressor is not None:
        try:
            if adjudicate:
                feed_compressor_usage(compressor, usage_dict)
            context_window = getattr(turn, "model_context_window", None)
            if isinstance(context_window, int) and context_window > 0:
                compressor.context_length = context_window
                from agent.context_default_record import confirm_context_length
                # The app-server reported this window for the turn's route: an idle read may keep it.
                confirm_context_length(context_window, getattr(compressor, "model", ""), getattr(compressor, "base_url", ""))
        except Exception:
            logger.debug("codex app-server usage update failed", exc_info=True)
    if adjudicate and isinstance(messages, list):
        from agent.compaction.context_accounting import capture_usage_anchor, set_usage_anchor

        anchor = capture_usage_anchor(prompt_tokens, canonical_usage.output_tokens, messages,
                                      previous=getattr(agent, "_usage_anchor", None))
        if anchor is not None:
            set_usage_anchor(agent, anchor)
    cost_result = usage_cost_or_unknown(
        agent.model, canonical_usage, provider=agent.provider, base_url=agent.base_url, api_key=getattr(agent, "api_key", ""),
    )
    cost_usd = float(cost_result.amount_usd) if cost_result.amount_usd is not None else None
    with session_totals_lock(agent):
        commit_session_id = agent.session_id if agent._session_db else None
        agent.session_api_calls += 1
        add_session_usage(
            agent, canonical_usage,
            prompt_tokens=prompt_tokens,
            completion_tokens=canonical_usage.output_tokens,
            total_tokens=total_tokens,
        )
        if cost_usd is not None:
            agent.session_estimated_cost_usd += cost_usd
        agent.session_cost_status, agent.session_cost_source = cost_result.status, cost_result.source
    cost_fields = {"estimated_cost_usd": cost_usd, "cost_status": cost_result.status, "cost_source": cost_result.source}
    # The app-server builds its own requests (cache options included), so Hermes cannot know the
    # window: an explicit unknown keeps an older window from outliving this cache activity.
    from agent.prompt_cache_clock import record_unobserved_cache_response
    clock = cache_clock_column(record_unobserved_cache_response(agent, canonical_usage, reason="codex_app_server"))
    _queue_token_counts(
        agent, "Codex app-server token persistence failed (session=%s, tokens=%d): %s", total_tokens,
        counts=lambda: billing(**token_counts, **cost_fields, **clock,
                               billing_mode="subscription_included" if cost_result.status == "included" else None),
        session_id=commit_session_id,
    )
    return {**usage_dict, "last_prompt_tokens": prompt_tokens, **cost_fields}


def _measured_thread(turn) -> bool:
    """A real reading of the thread: positive ``inputTokens``. After codex compacts a thread its usage report is
    a post-compaction estimate with ``inputTokens=0``; that is accounted, never treated as a measurement."""
    usage = getattr(turn, "token_usage_last", None)
    return isinstance(usage, dict) and (usage.get("inputTokens") or 0) > 0


@runtime_checkable
class _DurableCompactionCounter(Protocol):
    """An engine that stores its committed-compaction count on the bound session row (#146153)."""

    def record_committed_compaction_count(self) -> None: ...


def _record_codex_app_server_compaction(agent, turn, *, approx_tokens: int | None = None, force: bool = False) -> bool:
    """Record a Codex-native compaction boundary: the app-server owns the compacted thread,
    so local transcript rows are NOT rewritten — only session event/usage counters."""
    if not force and not getattr(turn, "compacted", False):
        return False
    thread_id, turn_id = getattr(turn, "thread_id", None) or "", getattr(turn, "turn_id", None) or ""
    logger.info("codex app-server compaction observed: session=%s thread=%s turn=%s force=%s",
                getattr(agent, "session_id", None) or "none", thread_id, turn_id, force)
    if not force:
        with suppress(Exception):
            from agent.compaction.conversation_compression import COMPACTION_STATUS
            agent._emit_status(COMPACTION_STATUS)
    compressor = getattr(agent, "context_compressor", None)
    if compressor is not None:
        compressor.compression_count = getattr(compressor, "compression_count", 0) + 1
        # No transcript commit follows (the app-server owns the thread): this boundary is the commit to count.
        if isinstance(compressor, _DurableCompactionCounter):
            compressor.record_committed_compaction_count()
        compressor.last_compression_rough_tokens = approx_tokens or 0
        # Codex owns this summary: a prior Hermes deterministic-fallback flag must not leak into it.
        record_boundary = getattr(type(compressor), "record_completed_compaction", None)
        if callable(record_boundary):
            record_boundary(compressor, used_fallback=False)
        elif hasattr(compressor, "_verify_compaction_cleared_threshold"):
            compressor._verify_compaction_cleared_threshold = True
        # A forced (compact-only) turn never carries a fresh reading of the compacted thread, even with usage;
        # a native one carries one only when a model call followed the compaction (not just its estimate).
        if force or not _measured_thread(turn):
            compressor.last_prompt_tokens, compressor.last_completion_tokens = -1, 0
            compressor.awaiting_real_usage_after_compression = True
    # Provider-side context was rewritten; the usage anchor's transcript snapshot no longer matches.
    set_usage_anchor(agent, None)
    agent._last_compaction_in_place = False
    _call_guarded(getattr(agent, "event_callback", None) or None, "event_callback error on codex session:compress",
                  args=("session:compress", {
                      "platform": getattr(agent, "platform", None) or "", "session_id": getattr(agent, "session_id", None) or "",
                      "old_session_id": "", "in_place": False,
                      "compression_count": getattr(compressor, "compression_count", 0) if compressor is not None else 0,
                      "runtime": "codex_app_server", "thread_id": thread_id, "turn_id": turn_id,
                  }))
    if not force:
        # Hermes-forced compactions are recorded by their compress_context attempt; this one Codex ran alone.
        from agent.compaction.ui.display import publish_provider_native
        publish_provider_native(agent)
    return True


# --- Codex app-server → Hermes UI bridge -------------------------------------
# The app-server bypasses the Hermes tool loop, so the bridge translates JSON-RPC notifications
# into the callbacks the standard runtime fires (tool_progress_callback, _fire_stream_delta, ...).

# Item types that project to a Hermes tool_call (keep in sync with agent/transports/codex_event_projector.py
# so UI names match recorded names). webSearch is codex's built-in tool; the projector records it under the same id.
_CODEX_TOOL_ITEM_TYPES = frozenset({"commandExecution", "fileChange", "mcpToolCall", "dynamicToolCall", "webSearch"})
# Text-delta notifications → the agent stream hook each one feeds. Single source for both the display
# handlers and the liveness set below, so a new delta method can't stream without refreshing activity (#118410).
_CODEX_TEXT_DELTA_METHODS = (
    ("item/agentMessage/delta", "_fire_stream_delta"),
    ("item/reasoning/delta", "_fire_reasoning_delta"),
    ("item/reasoning/summaryDelta", "_fire_reasoning_delta"),
    ("item/reasoning/textDelta", "_fire_reasoning_delta"),
    ("item/reasoning/summaryTextDelta", "_fire_reasoning_delta"),
)
# Notifications that prove the turn is alive: every text delta plus tool output streams (no UI handler).
_CODEX_PROGRESS_DELTA_METHODS = frozenset(m for m, _ in _CODEX_TEXT_DELTA_METHODS) | {
    "item/commandExecution/outputDelta", "item/fileChange/outputDelta",
}
_CODEX_PROGRESS_ITEM_TYPES = _CODEX_TOOL_ITEM_TYPES | {"agentMessage", "reasoning"}
# Internal MCP server wrapping Hermes' native tools: its inner dispatch has no tool_progress_callback, so the
# codex-level mcpToolCall IS the display event and the mcp.hermes-tools.* prefix is stripped (users see Hermes tools).
_STATIC_TOOL_NAMES = {"commandExecution": "exec_command", "fileChange": "apply_patch", "webSearch": "web_search"}
_STABLE_ID_PREFIXES = {"commandExecution": "exec", "fileChange": "apply_patch"}
_MCP_LIKE_ITEM_TYPES = {"mcpToolCall", "dynamicToolCall"}
# Item types whose preview is the first 120 chars of one string field.
_PREVIEW_FIELDS = {"commandExecution": "command", "webSearch": "query"}


def _delta_text(params: dict) -> str:
    """Non-empty text carried by an app-server delta notification, else ""."""
    text = params.get("delta") or params.get("text")
    return text if isinstance(text, str) else ""


def _item_changes(item: dict) -> list[dict]:
    return [c for c in (item.get("changes") or []) if isinstance(c, dict)]


def _codex_item_to_tool_name(item: dict) -> str:
    """Synthetic Hermes tool name for a codex item (mirrors CodexEventProjector)."""
    item_type = item.get("type") or ""
    if item_type == "mcpToolCall":
        server, tool = item.get("server") or "mcp", item.get("tool") or "unknown"
        return tool if server == HERMES_TOOLS_MCP_SERVER_NAME else f"mcp.{server}.{tool}"
    if item_type == "dynamicToolCall":
        return item.get("tool") or "dynamic"
    return _STATIC_TOOL_NAMES.get(item_type) or item_type or "unknown"


def _codex_item_to_args(item: dict) -> dict:
    """Args dict for tool_progress_callback("tool.started"); mirrors the projector shapes."""
    item_type = item.get("type") or ""
    if item_type == "commandExecution":
        return {"command": item.get("command") or "", "cwd": item.get("cwd") or ""}
    if item_type == "fileChange":
        return {"changes": [{"kind": (c.get("kind") or {}).get("type") or "update", "path": c.get("path") or ""}
                            for c in _item_changes(item)]}
    if item_type in _MCP_LIKE_ITEM_TYPES:
        args = item.get("arguments") or {}
        return args if isinstance(args, dict) else {"arguments": args}
    return {"query": item.get("query") or ""} if item_type == "webSearch" else {}


def _codex_item_to_preview(item: dict, args: dict | None = None) -> Any:
    """Short preview for the tool.started bubble; None when nothing useful (UI tolerates None).

    ``args`` overrides the item's raw arguments (the display-redacted copy)."""
    item_type = item.get("type") or ""
    if item_type in _PREVIEW_FIELDS:
        source = args if args is not None else item
        return (source.get(_PREVIEW_FIELDS[item_type]) or "")[:120] or None
    if item_type == "fileChange":
        paths = [c.get("path") for c in _item_changes(item) if c.get("path")]
        return (", ".join(paths[:3]) + (f", +{len(paths) - 3} more" if len(paths) > 3 else "")) if paths else None
    if item_type in _MCP_LIKE_ITEM_TYPES:
        args = args if args is not None else item.get("arguments") or {}
        if isinstance(args, dict) and args:
            with suppress(TypeError, ValueError):
                return json.dumps(args, ensure_ascii=False)[:120]
    return None


def _codex_display_args(name: str, args: dict) -> dict:
    """Display-safe copy of a codex item's args for progress previews and tool cards.

    Native ``exec_command`` text gets the same forced secret redaction as the terminal tool's display
    path; Hermes-tools MCP items carry the bare Hermes tool name, so the shared display redactor applies."""
    if name == "exec_command" and isinstance(args.get("command"), str):
        return {**args, "command": redact_sensitive_text(args["command"], force=True)}
    return redact_tool_args_for_display(name, args) or args


def _codex_item_completion_payload(item: dict) -> tuple[str, bool]:
    """(result_text, is_error) for a completed tool item — display-facing text for live tool cards (the
    persisted history keeps the projector's ``{exit_code, output}`` envelope instead)."""
    item_type = item.get("type") or ""
    if item_type == "commandExecution":
        out, exit_code = item.get("aggregatedOutput") or "", item.get("exitCode")
        is_error = bool(exit_code is not None and exit_code != 0)
        return (f"[exit {exit_code}]\n{out}" if is_error else out), is_error
    if item_type == "fileChange":
        status = item.get("status") or "unknown"
        n = len(item.get("changes") or [])
        return f"apply_patch status={status}, {n} change(s)", status not in {"completed", "applied", "success"}
    if item_type == "mcpToolCall":
        if error := item.get("error"):
            return f"[error] {json.dumps(error, ensure_ascii=False)[:1000]}", True
        result = item.get("result")
        return (json.dumps(result, ensure_ascii=False)[:4000] if result is not None else ""), False
    if item_type == "dynamicToolCall":
        content_items, success = item.get("contentItems") or [], item.get("success", True)
        has_items = isinstance(content_items, list) and content_items
        return (json.dumps(content_items, ensure_ascii=False)[:4000] if has_items else f"success={success}"), not bool(success)
    return "", False


def _stable_call_id(item: dict, name: str) -> str:
    """Deterministic tool_call id mirroring CodexEventProjector (live TUI card correlates with projected history)."""
    from agent.transports.codex_event_projector import _deterministic_call_id
    item_type = item.get("type") or ""
    tool = item.get("tool") or "unknown"
    prefix = {"mcpToolCall": f"mcp__{item.get('server') or 'mcp'}__{tool}", "dynamicToolCall": f"dyn_{tool}"}.get(item_type)
    return _deterministic_call_id(prefix or _STABLE_ID_PREFIXES.get(item_type, name), item.get("id") or "")


def make_codex_app_server_event_bridge(agent) -> Callable[[dict], None]:
    """Build the ``on_event`` callback for ``CodexAppServerSession(on_event=...)``.

    Tool items fire ``tool_progress_callback`` plus the stable-ID ``tool_start_callback`` /
    ``tool_complete_callback`` card hooks; deltas go to ``_fire_stream_delta`` / ``_fire_reasoning_delta``;
    a completed agentMessage goes to ``_emit_interim_assistant_message`` (the gateway's ``already_streamed``
    check dedupes against streamed deltas). Current-turn progress refreshes the activity clock even
    without display hooks. Every callback is guarded so a buggy display hook cannot tear down the turn loop."""
    # item_id -> (tool_name, args, started_monotonic); duration even when codex omits durationMs.
    started: dict[str, tuple[str, dict, float]] = {}
    # The last agentMessage of the turn ``followup`` belongs to, and whether a tool ran before it. Its phase says
    # whether it is an update or the answer; without one, a tool coming next proves it was an update. Only
    # updates are offered to the chat's title.
    update: dict[str, Any] = {"followup": None, "text": "", "after_tool": False, "tool_seen": False}

    def _this_turns_update() -> dict[str, Any]:
        followup = getattr(agent, "_title_followup", None)
        if update["followup"] is not followup:  # the bridge outlives the turn
            update.update(followup=followup, text="", after_tool=False, tool_seen=False)
        return update

    def _offer_title_update() -> None:
        from agent.title_generator import offer_title_progress
        last = _this_turns_update()
        text, last["text"] = last["text"], ""
        if text:
            offer_title_progress(agent, text, after_tool=last["after_tool"])

    def _note_tool_for_title() -> None:
        _offer_title_update()
        _this_turns_update()["tool_seen"] = True

    def agent_cb(attr: str, fail_msg: str, *fail_args: Any, args: tuple = (), kwargs: dict | None = None) -> None:
        _call_guarded(getattr(agent, attr, None), fail_msg, *fail_args, args=args, kwargs=kwargs)

    def _fire_tool_started(item: dict) -> None:
        _note_tool_for_title()
        item_id, name = item.get("id") or "", _codex_item_to_tool_name(item)
        args = _codex_item_to_args(item)
        if item_id:
            started[item_id] = (name, args, time.monotonic())
        shown = _codex_display_args(name, args)
        agent_cb("tool_progress_callback", "tool_progress_callback raised on tool.started for %s", name,
                 args=("tool.started", name, _codex_item_to_preview(item, shown), shown))
        # Stable-ID tool card (TUI/desktop) fires alongside the progress bubble.
        agent_cb("tool_start_callback", "tool_start_callback raised for %s", name,
                 args=(_stable_call_id(item, name), name, shown))

    def _fire_tool_completed(item: dict) -> None:
        _note_tool_for_title()  # some codex versions only emit completed for fast items
        name = _codex_item_to_tool_name(item)
        prior = started.pop(item_id, None) if (item_id := item.get("id") or "") else None
        # Prefer codex's durationMs; else our started timestamp; else None (some codex
        # versions only emit completed for fast items).
        codex_ms = item.get("durationMs")
        has_codex_ms = isinstance(codex_ms, (int, float)) and codex_ms >= 0
        duration: Any = codex_ms / 1000.0 if has_codex_ms else (time.monotonic() - prior[2] if prior else None)
        result, is_error = _codex_item_completion_payload(item)
        agent_cb("tool_progress_callback", "tool_progress_callback raised on tool.completed for %s", name,
                 args=("tool.completed", name, None, None),
                 kwargs={"duration": duration, "is_error": is_error, "result": result})
        args = prior[1] if prior is not None else _codex_item_to_args(item)
        agent_cb("tool_complete_callback", "tool_complete_callback raised for %s", name,
                 args=(_stable_call_id(item, name), name, _codex_display_args(name, args), result))

    def _fire_delta(params: dict, attr: str) -> None:
        text = _delta_text(params)
        # Single-writer guard (#65991): a superseded stream must not pollute the turn's accumulated text
        # (which also feeds the interim-visible-text de-dup comparison), even when a caller reaches this
        # directly (the tool-suppressed content path) rather than through _fire_stream_delta.
        if text:
            agent_cb(attr, f"{attr} raised", args=(text,))

    def _fire_agent_message_completed(item: dict) -> None:
        text = item.get("text") or ""
        # display.show_commentary=false keeps mid-turn narration off the interim path too (codex_responses contract).
        if isinstance(text, str) and text.strip() and getattr(agent, "show_commentary", True):
            agent_cb("_emit_interim_assistant_message", "_emit_interim_assistant_message raised",
                     args=({"role": "assistant", "content": text},))
            last = _this_turns_update()
            phase = _message_phase(item)
            last.update(text="" if phase == "final_answer" else text, after_tool=last["tool_seen"])
            if phase == "commentary":
                _offer_title_update()
        # Each agentMessage item is its own delivered message: the completed item was just compared
        # against ITS deltas, so drop them before the next item's deltas arrive. Otherwise the buffer
        # holds "commentary + final", the final agentMessage no longer prefix-matches, and it is
        # re-delivered with already_streamed=False as a second copy (#74248 boundary 2).
        agent._current_streamed_assistant_text = ""

    def _on_item(params: dict, completed: bool) -> None:
        item = params.get("item")
        if not isinstance(item, dict):
            return
        item_type = item.get("type") or ""
        if item_type in _CODEX_TOOL_ITEM_TYPES:
            (_fire_tool_completed if completed else _fire_tool_started)(item)
        elif completed and item_type == "agentMessage":
            _fire_agent_message_completed(item)
    handlers: dict[str, Callable[[dict], None]] = {
        method: functools.partial(_fire_delta, attr=attr) for method, attr in _CODEX_TEXT_DELTA_METHODS
    }
    handlers["item/started"] = lambda p: _on_item(p, completed=False)
    handlers["item/completed"] = lambda p: _on_item(p, completed=True)

    def on_event(note: dict) -> None:
        if not isinstance(note, dict):
            return
        method = note.get("method") or ""
        params = note.get("params")
        params = params if isinstance(params, dict) else {}
        # The session has already filtered foreign thread/turn notifications. Count
        # progress even without UI callbacks (or when commentary is hidden), but
        # never let empty deltas or transport keepalives mask a stalled turn.
        item = params.get("item")
        is_delta = method in _CODEX_PROGRESS_DELTA_METHODS and bool(_delta_text(params))
        is_item = (
            method in {"item/started", "item/completed"} and isinstance(item, dict)
            and item.get("type") in _CODEX_PROGRESS_ITEM_TYPES
        )
        if is_delta or is_item:
            agent_cb("_touch_activity", "_touch_activity raised", args=(f"codex app-server: {method}",))
        handler = handlers.get(method)
        if handler is not None:
            handler(params)
    return on_event


# --- Codex app-server turn ----------------------------------------------------


def _close_codex_session(agent) -> None:
    """Drop the session so the next turn respawns codex instead of reusing a dead client. A compaction verdict
    still pending belongs to the thread going away: the next thread is seeded fresh, so its first reading must
    neither wait for nor be judged against a compaction it never had."""
    with suppress(Exception):
        agent._codex_session.close()
    agent._codex_session = None
    from agent.turn_usage import discard_pending_compaction_verdict
    discard_pending_compaction_verdict(getattr(agent, "context_compressor", None))


# ``turn_exit_reason`` of a turn the codex app-server interrupted on its own (not a user stop, not an error).
CODEX_TURN_INTERRUPTED_EXIT = "codex_turn_interrupted"


def _consume_user_interrupt(agent, active: bool = True) -> tuple[bool, Any]:
    """(user_interrupted, interrupt_message); clears the agent-level interrupt so a hard
    stop cannot poison the next turn (mirrors the conversation-loop finalizer)."""
    interrupted = bool(active and getattr(agent, "_interrupt_requested", False))
    message = getattr(agent, "_interrupt_message", None) if interrupted else None
    if interrupted:
        agent.clear_interrupt()
    return interrupted, message


def _codex_developer_instructions(agent) -> str:
    """The prompt composition the standard loop sends as its system message (turn_context order)."""
    developer_instructions = getattr(agent, "_cached_system_prompt", None) or ""
    if getattr(agent, "ephemeral_system_prompt", None):
        developer_instructions = (developer_instructions + "\n\n" + agent.ephemeral_system_prompt).strip()
    return developer_instructions


# Durable codex thread binding: ``sessions.model_config.codex_thread_id`` (hermes_state), written after the
# turn's projected rows were committed, read by the next AIAgent built for the same Hermes session so an
# API-server restart (or the per-request agents of /api/sessions/{id}/chat) resumes the model-side thread
# instead of starting an empty one while Hermes' own transcript continues (#100531).
_CODEX_THREAD_RESUME_NOTICE = "Codex thread could not be resumed; starting a new one."


def _stored_codex_thread_id(agent) -> str | None:
    db, session_id = getattr(agent, "_session_db", None), getattr(agent, "session_id", None)
    if db is None or not session_id:
        return None
    from agent.agent_init_session import agent_interface
    store = agent_interface(agent)
    getter = store.sessions.get_model_config_value if store is not None else db.get_session_model_config_value
    thread_id = getter(session_id, CODEX_THREAD_ID_MODEL_CONFIG_KEY)
    return thread_id if isinstance(thread_id, str) and thread_id else None


def _store_codex_thread_id(agent, thread_id: str | None) -> None:
    """Merge (``None`` clears) the binding into the session row; a failed write only logs — the turn is done."""
    db, session_id = getattr(agent, "_session_db", None), getattr(agent, "session_id", None)
    if db is None or not session_id:
        return
    from agent.agent_init_session import agent_interface
    store = agent_interface(agent)
    patcher = store.sessions.patch_model_config if store is not None else db.patch_session_model_config
    _call_guarded(patcher, "codex thread id could not be stored on the session row",
                  args=(session_id, {CODEX_THREAD_ID_MODEL_CONFIG_KEY: thread_id}))


def _start_codex_thread(agent, messages: list[dict[str, Any]] | None = None) -> str:
    """``ensure_started`` with the fail-closed resume policy: a stored thread that codex cannot hand back
    (unknown id, rollout locked by a killed app-server, different thread) is dropped from the session row,
    the user is told once on the status rail, and a fresh thread starts on the same client, seeded from
    *messages*: turns finished since the session object was built are missing from the seed it holds."""
    from agent.codex_runtime_history_seed import render_history_seed
    from agent.transports.codex_app_server_session import CodexThreadResumeError
    try:
        return agent._codex_session.ensure_started()
    except CodexThreadResumeError as exc:
        logger.warning("%s; starting a new codex thread (session=%s)", exc.message, getattr(agent, "session_id", None))
        _store_codex_thread_id(agent, None)
        agent._emit_diagnostic_status(_CODEX_THREAD_RESUME_NOTICE)
        if messages is not None:
            agent._codex_session.history_seed = render_history_seed(messages) or None
        return agent._codex_session.ensure_started()


def _codex_model_provider(agent) -> str | None:
    """codex's ``[model_providers.<id>]`` for a named custom provider (``providers.<name>``); None means codex's
    own provider. Only the stable id is sent and codex resolves base_url/env_key itself, so Hermes' credential
    never enters the JSON-RPC payload (#75186)."""
    if str(getattr(agent, "provider", "") or "").strip().lower() != "custom":
        return None
    from hermes_cli.runtime_provider_custom import codex_model_provider_id
    return codex_model_provider_id(str(getattr(agent, "requested_provider", "") or ""))


def _codex_wire_model(agent, model_provider: str | None) -> str | None:
    """The slug codex should run. ``-900k`` picker variants are Hermes-side aliases the backend rejects
    ("not supported when using Codex with a ChatGPT account"); codex applies the catalog's extended window
    to the base slug itself. On codex's own provider the slug is bare (``openai/gpt-5.5`` -> ``gpt-5.5``),
    as for openai-codex; a named custom provider's model ids are its own and pass through."""
    from agent.model_metadata import strip_codex_context_variant_suffix
    model = strip_codex_context_variant_suffix(getattr(agent, "model", None)) or None
    if model and model_provider is None:
        from hermes_cli.model_normalize import normalize_model_for_provider
        model = normalize_model_for_provider(model, "openai-codex")
    return model


def _codex_turn_effort(agent, model: str | None) -> str | None:
    """``turn/start.effort``: only an explicit Hermes reasoning setting overrides codex's own default, clamped
    to the route's vocabulary like the Responses path (a level the model lacks fails the turn with 400
    "Unsupported value"). ``ultra`` stays ``ultra`` where the model reaches ``max``: codex runs it as its
    harness mode. Disabled reasoning goes out as ``none`` where the route accepts it."""
    from agent.codex_persistent_turn import request_reasoning
    reasoning_config, set_aside = request_reasoning(agent, model)
    if set_aside:
        # App-server bypasses the chat request builder that records this for delegation reports.
        agent._wire_reasoning_config = reasoning_config
    # Guard first: _resolve_reasoning fills an unset config with "medium", which would override codex's default.
    if not isinstance(reasoning_config, dict) or not (
            reasoning_config.get("enabled") is False or reasoning_config.get("effort")):
        return None
    from agent.codex_responses_adapter import classify_responses_route
    from agent.reasoning_effort import route_supported_efforts
    from agent.transports.codex import _resolve_reasoning
    route = classify_responses_route(agent)
    effort, _enabled = _resolve_reasoning(model or "", {
        "reasoning_config": reasoning_config, "provider": getattr(agent, "provider", None),
        "base_url": getattr(agent, "base_url", None), "is_codex_backend": route.is_codex_backend,
        "is_xai_responses": route.is_xai_responses,
    })
    # ``ultra`` and ``persistent`` are codex harness modes, not fixed inference levels: pass them
    # verbatim to ``codex app-server`` where the route accepts them instead of the Responses wire map.
    requested = str(reasoning_config.get("effort") or "").strip().lower()
    app_server_efforts = route_supported_efforts(
        getattr(agent, "provider", None), model, "codex_app_server", getattr(agent, "base_url", None),
    )
    if _enabled and requested == "persistent" and "persistent" in app_server_efforts:
        return "persistent"
    if _enabled and effort == "max" and requested == "ultra" and "ultra" in app_server_efforts:
        return "ultra"
    return effort


def _codex_turn_service_tier(agent) -> str | None:
    """``turn/start.serviceTier``: the tier Hermes' own Responses path would request this turn (a static
    ``/fast`` tier pinned in request_overrides, or an open ``auto``/``cold`` window), in codex's words: the
    OpenAI ``priority`` tier is codex's ``fast``. A tier codex has no word for (``ultrafast``) is not sent."""
    from agent.fast_mode import CODEX_TIER_WORDS, effective_request_overrides
    return CODEX_TIER_WORDS.get(effective_request_overrides(agent).get("service_tier"))


def _hermes_named_provider_settings(provider_name: str) -> dict[str, str]:
    """``base_url`` / ``key_env`` Hermes holds for a named provider, for the TOML snippet only."""
    try:
        from hermes_cli.config import load_config
        providers = load_config().get("providers")
    except Exception:
        logger.debug("could not read Hermes provider settings for codex preflight", exc_info=True)
        return {}
    entry = providers.get(provider_name) if isinstance(providers, dict) else None
    if not isinstance(entry, dict):
        return {}
    return {
        "base_url": str(entry.get("base_url") or "").strip(),
        "key_env": str(entry.get("key_env") or entry.get("api_key_env") or "").strip(),
    }


# Codex reserves these ids for its built-in providers (RESERVED_MODEL_PROVIDER_IDS in
# codex-rs/config/src/config_toml.rs). A ``[model_providers.<id>]`` table makes codex refuse the
# whole config ("Built-in providers cannot be overridden"), and without the table codex silently
# uses its own local endpoint instead of the Hermes base_url — so the missing-table advice is wrong
# either way and the only fix is a rename. ``openai`` is reserved too, with its own rules.
_CODEX_BUILTIN_PROVIDER_IDS = frozenset({"ollama", "lmstudio"})


def _warn_codex_provider_preflight(agent, model_provider: str | None) -> None:
    """Tell the user once per provider when codex's config is missing what ``modelProvider`` needs.

    Hermes sends only the provider id; codex resolves the endpoint from its own config.toml, so a
    missing ``[model_providers.<id>]`` table fails the first turn with an opaque ``-32600`` and no
    hint. Name the missing piece before it runs; the turn still proceeds — this is a heads-up, not a
    gate (add the table, or ``/codex-runtime auto``). The top-level ``model_provider`` that codex
    0.166-0.167 also checks is supplied by the launch override (``-c model_provider=<id>``), so it is
    not worth warning about. Unknown config (missing file, invalid TOML) is not treated as missing,
    so a profile or ``-c`` override never draws a false warning. Preflight must never fail the turn.
    """
    if not model_provider:
        return
    checked = getattr(agent, "_codex_provider_preflight", None)
    if checked is None:
        checked = {}
        try:
            agent._codex_provider_preflight = checked
        except AttributeError:
            return
    if model_provider in checked:
        # One verdict per provider per agent instance; a second agent costs one small file read.
        return
    if model_provider in _CODEX_BUILTIN_PROVIDER_IDS:
        # Independent of the local config, so no config read: renaming is the only working setup.
        checked[model_provider] = "reserved"
        table_header = f"[model_providers.{model_provider}]"
        message = (
            f"providers.{model_provider} uses a codex built-in provider id: codex ignores this "
            f"entry's base_url and uses its own local {model_provider} endpoint, and adding "
            f"{table_header} makes codex reject the config. Rename the Hermes provider entry "
            f"(for example {model_provider}-custom) and point the model at "
            f"custom:{model_provider}-custom, or switch runtime with /codex-runtime auto."
        )
        logger.warning(message)
        agent._emit_warning(message)
        return
    try:
        from pathlib import Path

        from hermes_cli.codex_provider_tables import (
            codex_config_path,
            codex_provider_config,
            model_provider_table_snippet,
            toml_key,
        )
        table_ids = codex_provider_config()
        if table_ids is None:
            # Unreadable / unparsable config: we cannot say what to add. Do not memoize — the file
            # may be fixed (or created) before the next turn.
            return
        if model_provider in table_ids:
            checked[model_provider] = "ok"
            return
        config_path = codex_config_path()
        try:
            display = "~/" + config_path.expanduser().resolve().relative_to(
                Path.home().resolve()).as_posix()
        except (OSError, ValueError):
            display = str(config_path)
        table_header = f"[model_providers.{toml_key(model_provider)}]"
        base_url = str(getattr(agent, "base_url", "") or "")
        env_key = str(getattr(agent, "key_env", "") or getattr(agent, "api_key_env", "") or "")
        if not (base_url and env_key):
            settings = _hermes_named_provider_settings(model_provider)
            base_url = base_url or settings.get("base_url", "")
            env_key = env_key or settings.get("key_env", "")
        snippet = model_provider_table_snippet(model_provider, base_url=base_url, env_key=env_key)
        logger.warning(
            "codex has no %s table in %s; this turn will fail until you add:\n%s",
            table_header, display, snippet.rstrip(),
        )
        user_message = (
            f"Codex has no {table_header} table in {display}; "
            "this turn will fail until you add it (see log) or switch runtime with /codex-runtime auto."
        )
        checked[model_provider] = "table"
        agent._emit_warning(user_message)
    except Exception:  # health: allow BLE001 -- preflight must never fail the turn
        logger.debug("codex model-provider preflight failed", exc_info=True)


def _ensure_codex_session(agent, messages: list[dict[str, Any]] | None = None) -> None:
    """Lazily spawn one CodexAppServerSession per AIAgent (reused across turns, closed by the _cleanup hook).
    A live session whose thread was started with a different prompt composition (TUI/Desktop ``/personality``
    or a prompt mirror mutate the agent in place) is retired first so the new thread carries the current one.
    Only the FIRST session of an AIAgent resumes the stored codex thread: a retired/recreated one keeps
    today's fresh-thread behaviour and overwrites the binding once its turn is committed. ``messages`` is the
    turn's transcript (current user row last); a thread started from scratch is seeded with the prior turns."""
    developer_instructions = _codex_developer_instructions(agent)
    model_provider = _codex_model_provider(agent)
    # Codex resolves [model_providers.<id>] itself; a missing table fails the first turn as JSON-RPC
    # -32600 with no hint. Warn now so the table can be added (or the runtime switched) before
    # decoding a traceback. Continue either way — this is not a gate.
    _warn_codex_provider_preflight(agent, model_provider)
    if getattr(agent, "_codex_session", None) is not None:
        # Only a session whose recorded composition differs is stale; one attached without a record is kept.
        # The provider is fixed per thread (turn/start can switch the model, not the provider), so an
        # in-place switch to or from a named custom provider retires the thread too.
        recorded = getattr(agent, "_codex_session_prompt", None)
        if recorded is None or (recorded == developer_instructions
                                and getattr(agent, "_codex_session_model_provider", None) == model_provider):
            return
        _close_codex_session(agent)
    resume_thread_id = None if getattr(agent, "_codex_session_prompt", None) is not None else _stored_codex_thread_id(agent)
    from agent.runtime_cwd import resolve_agent_cwd
    from agent.transports.codex_app_server_session import CodexAppServerSession, _ServerRequestRouting
    from hermes_cli.codex_runtime_switch import get_configured_codex_binary
    from hermes_cli.config import load_config
    # Approval callback: Hermes' standard prompt flow when a CLI thread installed one. `hermes chat -q`, cron and
    # unattended platforms can have one registered with nobody to answer it, so they get none and fail closed at once.
    approval_callback = None
    with suppress(Exception):
        from approval.context import _no_user_can_answer
        from tools.terminal_tool import _get_approval_callback
        if not _no_user_can_answer():
            approval_callback = _get_approval_callback()
    # Gateway/cron have no UI for codex approval requests, so exec/apply_patch fail closed by default. Only an
    # explicit approval bypass (approvals.mode: off, /yolo, --yolo, HERMES_YOLO_MODE) hands policy to codex's sandbox.
    auto_approve_requests = False
    try:
        from approval.gate import is_approval_bypass_active
        auto_approve_requests = is_approval_bypass_active()
    except Exception:
        logger.debug("codex app-server: approval-bypass lookup failed; keeping fail-closed default", exc_info=True)
    # Bridge codex JSON-RPC notifications (item/started, item/completed, item/agentMessage/delta, ...) into
    # Hermes' gateway UI callbacks (tool_progress_callback, _fire_stream_delta,
    # _emit_interim_assistant_message). Without this, Discord/Telegram users see no live tool-progress or
    # interim commentary while codex_app_server is running — only the final answer (#33200). Supersedes the
    # narrower item/started-only bridge from #38835.
    # Hermes owns the prompt: the same composition the standard loop sends as its system message
    # (cached per-session prompt + ephemeral additions such as channel overrides) rides along ONCE per
    # thread as developerInstructions. A retired/recreated session re-sends the current composition.
    # A thread started from scratch (no resumable codex thread) also receives the session's prior turns
    # once, so a /model switch into codex or a retired thread does not start blind (#74712, #26035).
    # The recorded composition stays the bare prompt: the seed must not make the next turn retire the thread.
    agent._codex_session_prompt = developer_instructions
    agent._codex_session_model_provider = model_provider
    from agent.codex_runtime_history_seed import render_history_seed
    history_seed = render_history_seed(messages) or None
    # The model always rides along: codex's home is shared, while the Hermes model is per profile/session,
    # so omitting it ran codex's own default instead of the selection.
    agent._codex_session = CodexAppServerSession(
        cwd=getattr(agent, "session_cwd", None) or str(resolve_agent_cwd()), approval_callback=approval_callback,
        codex_bin=get_configured_codex_binary(load_config()),
        request_routing=_ServerRequestRouting(auto_approve_exec=auto_approve_requests, auto_approve_apply_patch=auto_approve_requests),
        on_event=make_codex_app_server_event_bridge(agent),
        developer_instructions=developer_instructions or None,
        model=_codex_wire_model(agent, model_provider), model_provider=model_provider,
        resume_thread_id=resume_thread_id, history_seed=history_seed,
    )


def _redact_projected_assistant_row(message: dict[str, Any]) -> None:
    """Storage-boundary scrub of one projected assistant row, as ``build_assistant_message`` does on the
    chat path (#43666): ``content`` and the unsigned ``reasoning`` copy are masked in place (no-op with
    ``security.redact_secrets`` off). Runs after ``_transform_codex_reply``, which finds the final row by
    its raw text. Tool-call arguments stay verbatim (#43083)."""
    if message.get("role") != "assistant":
        return
    content = message.get("content")
    if isinstance(content, str) and content:
        message["content"] = redact_assistant_reply(content)
    redact_reasoning_fields(message)


def _persist_projected_messages(agent, turn, messages: list[dict[str, Any]]) -> bool:
    """Splice the projected messages into ``messages`` and flush them to the session DB; True when the
    rows are durable in the session DB (the codex thread binding may then be published).

    Bypasses conversation_loop's per-step _persist_session(); the flush dedups via _DB_PERSISTED_MARKER so
    only the new codex rows are written. The agent stays the sole persister (agent_persisted=True): a
    gateway re-write would re-INSERT the user turn."""
    if not turn.projected_messages:
        return False
    from agent.message_metadata import append_message
    projected_messages = turn.projected_messages
    # Turn-start persistence owns the accepted input. Codex's leading user item
    # only echoes its coerced wire text; later/nonmatching events remain real.
    submitted_user_text = getattr(turn, "submitted_user_text", None)
    first = projected_messages[0]
    if (submitted_user_text is not None and first.get("role") == "user"
            and first.get("content") == submitted_user_text):
        projected_messages = projected_messages[1:]
    for projected_message in projected_messages:
        _redact_projected_assistant_row(projected_message)
        append_message(messages, projected_message)
        if projected_message.get("role") == "assistant":
            turn_tool_tally.count_issued(agent, projected_message)
    if getattr(agent, "_session_db", None) is None:
        return False
    flush_ok = False
    try:
        flush_ok = agent._flush_messages_to_session_db(messages)
    except Exception:
        logger.warning("codex app-server projected-message flush failed", exc_info=True)
    if flush_ok is False:
        # Output already streamed and agent_persisted cannot flip to False: surface the gap loudly.
        logger.warning("codex app-server turn was delivered but could NOT be persisted to the session DB "
                       "(session=%s) — this turn will be missing after restart/resume", getattr(agent, "session_id", None))
    return flush_ok is True


def _finish_codex_turn(agent, turn, messages: list[dict[str, Any]], *, original_user_message: Any,
                       should_review_memory: bool, final_response: Any) -> dict[str, Any]:
    """Post-turn bookkeeping mirroring the chat_completions loop; returns usage fields.
    ``final_response`` is the reply after ``transform_llm_output``: memory keeps what the user got."""
    # run_conversation() already bumped _turns_since_memory / _user_turn_count; only _iters_since_skill is ours.
    agent._iters_since_skill = getattr(agent, "_iters_since_skill", 0) + turn.tool_iterations
    _record_codex_app_server_compaction(agent, turn)
    # Only a real reading settles the compaction verdict, and an overflow failure is itself the verdict. A turn
    # that confirmed completion with no usage at all is the usage-less case (#2153). An estimate-only report
    # (inputTokens=0) or a stopped, failed or unconfirmed (deadline-accepted) turn measured nothing on the thread.
    confirmed_usage_less = (not getattr(turn, "token_usage_last", None) and not turn.interrupted
                            and turn.error is None and not getattr(turn, "completion_unconfirmed", False))
    adjudicate = _measured_thread(turn) or getattr(turn, "context_window_exceeded", False) or confirmed_usage_less
    usage_result = _record_codex_app_server_usage(agent, turn, messages=messages, adjudicate=adjudicate)
    # Skill nudge check AFTER iters were incremented (same as chat_completions).
    memory_due = should_review_memory  # by its own count; joining a skill review does not restart that
    should_review_memory, should_review_skills = reviews_due(agent, messages, memory_due)
    if not turn.interrupted:  # an interrupted turn keeps its reviews due, as in turn_finalizer
        if memory_due:
            agent._turns_since_memory = 0
        if should_review_skills:
            restart_skill_review_count(agent)
    from agent.background_review import with_owed_background_review
    should_review_memory, should_review_skills = with_owed_background_review(
        agent, should_review_memory, should_review_skills)
    # External memory sync skipped on interrupt/error (no partial transcripts).
    if not turn.interrupted and turn.error is None:
        _call_guarded(getattr(agent, "_sync_external_memory_for_turn", None), "external memory sync raised", kwargs=dict(
            original_user_message=original_user_message, final_response=final_response, interrupted=False, messages=messages,
        ))
    from agent.title_generator import settle_title_from_answer
    from agent.turn_context import start_deferred_title_upgrade
    start_deferred_title_upgrade(agent)  # as finalize_turn does: the model has answered
    settle_title_from_answer(agent, final_response, stopped=turn.interrupted or turn.error is not None)
    # Background review fork: only when a trigger tripped AND a real final response exists.
    if turn.final_text and not turn.interrupted and (should_review_memory or should_review_skills):
        _call_guarded(getattr(agent, "_spawn_background_review", None), "background review spawn raised", kwargs=dict(
            messages_snapshot=list(messages), review_memory=should_review_memory, review_skills=should_review_skills,
        ))
    return usage_result


def _transform_codex_reply(agent, turn, turn_id: Any) -> dict[str, Any]:
    """Run ``transform_llm_output`` on a codex reply before its rows are persisted, as
    ``finish_text_response`` does on the generic loop: the user and the stored row get the rewrite.
    A turn that failed after an agentMessage completed still delivers that text, so it is rewritten
    too; a held turn rewrites even an interrupted one, and its earlier agentMessages (commentary the
    user never saw) are typed hidden for every history load."""
    held = getattr(agent, "_hold_stream", False)
    if not turn.final_text or (turn.interrupted and not held):
        return {"final_response": turn.final_text}
    from agent.turn_finalizer import apply_llm_output_transform, public_pre_transform
    final, transformed, pre_transform = apply_llm_output_transform(agent, turn.final_text, turn_id=turn_id)
    rows = [m for m in turn.projected_messages or [] if m.get("role") == "assistant" and m.get("content")]
    final_row = next((m for m in reversed(rows) if m.get("content") == turn.final_text), None)
    if transformed and final_row is not None:
        final_row["content"] = final
    for message in rows if held else ():
        if message is not final_row and not message.get("display_kind"):
            message["display_kind"] = "hidden"
    return {"final_response": final, "response_transformed": transformed,
            "pre_transform_response": public_pre_transform(agent, pre_transform)}


def run_codex_app_server_turn(agent, *, user_message: str, original_user_message: Any, messages: list[dict[str, Any]],
                              effective_task_id: str, should_review_memory: bool = False,
                              turn_id: Any = None) -> dict[str, Any]:
    """Hand the turn to a ``codex app-server`` subprocess and project its events into ``messages``.
    Returns the chat_completions result shape. The user message is ALREADY in ``messages`` — never append it again."""
    # Defense in depth for compression.checkpoint_required: agent init refuses the combination, but
    # api_mode is mutable. Explicit-True check matches compress_context().
    if getattr(agent, "compression_checkpoint_required", False) is True:
        from agent.compaction.persistence.store import _checkpoint_blocked
        raise _checkpoint_blocked("codex_app_server owns the authoritative thread and compacts it "
                                  "without a truthful pre-compaction transcript boundary")
    _ensure_codex_session(agent, messages)
    try:
        _start_codex_thread(agent, messages)
        wire_model = _codex_wire_model(agent, getattr(agent, "_codex_session_model_provider", None))
        turn = agent._codex_session.run_turn(
            user_input=user_message,
            model=wire_model, reasoning_effort=_codex_turn_effort(agent, wire_model),
            service_tier=_codex_turn_service_tier(agent))
    except Exception as exc:
        logger.exception("codex app-server turn failed")
        _close_codex_session(agent)
        # A failed thread start lands here, not in the session's own error formatter: same masking as there.
        detail = redact_sensitive_text(str(exc), force=True, redact_url_credentials=True)
        return _turn_result(
            _consume_user_interrupt(agent), messages, api_calls=0, completed=False,
            error=detail or type(exc).__name__,
            final_response=f"Codex app-server turn failed: {detail}. Fall back to default runtime with `/model --runtime auto`.",
        )
    interrupt = _consume_user_interrupt(agent, turn.interrupted)
    # Wedged client (turn deadline blown, OAuth refresh died, subprocess exited): retire it. Post-tool
    # silence alone no longer retires — it only logs a warning (#112928).
    retire = bool(getattr(turn, "should_retire", False))
    try:
        reply = _transform_codex_reply(agent, turn, turn_id)
        # The binding is published only once the transcript it belongs to is durable, and never for a
        # retired thread (the next agent would only resume into the same wedge).
        if _persist_projected_messages(agent, turn, messages) and not retire:
            _store_codex_thread_id(agent, turn.thread_id)
        usage_result = _finish_codex_turn(
            agent, turn, messages, original_user_message=original_user_message,
            should_review_memory=should_review_memory, final_response=reply["final_response"],
        )
    finally:
        # Retired after the turn's bookkeeping, so a compaction it recorded cannot outlive the discarded thread.
        if retire:
            logger.warning("codex app-server session retired (turn error: %s)", turn.error)
            _close_codex_session(agent)
    # A turn the server ended without a user interrupt or an error still names why it stopped: a missing
    # reason reads as iteration-budget exhaustion to a parent (``child_run._unfailed_exit_reason``).
    server_stop = turn.interrupted and turn.error is None and not interrupt[0]
    return _turn_result(
        interrupt, messages, api_calls=1, completed=not turn.interrupted and turn.error is None, error=turn.error,
        # We flushed the projected rows ourselves (agent_persisted); the gateway must skip its own DB write.
        agent_persisted=True, codex_thread_id=turn.thread_id, codex_turn_id=turn.turn_id, **reply, **usage_result,
        **({"turn_exit_reason": CODEX_TURN_INTERRUPTED_EXIT} if server_stop else {}),
    )


def _turn_result(interrupt: tuple[bool, Any], messages: list[dict[str, Any]], *, api_calls: int, completed: bool,
                 error: Any, final_response: Any, **extra: Any) -> dict[str, Any]:
    """Result shape shared with the chat_completions path (``partial`` == ``not completed``)."""
    user_interrupted, interrupt_message = interrupt
    return {
        "final_response": final_response, "messages": messages, "api_calls": api_calls,
        "completed": completed, "partial": not completed, "interrupted": user_interrupted,
        **({"interrupt_message": interrupt_message} if interrupt_message else {}),
        "error": error, **extra,
    }


# --- Event-driven Responses streaming -----------------------------------------
# The SDK's ``responses.stream(...)`` helper rebuilds a typed Response from ``response.completed.response.output``
# and crashes when it is null. We consume raw ``responses.create(stream=True)`` SSE events and assemble the final
# response from ``output_item.done``, so the terminal ``output`` may be null / [] / a string / absent.


def _event_field(event: Any, name: str, default: Any = None) -> Any:
    """Field access for attr-style (SDK objects) and dict (raw JSON) events/items."""
    value = getattr(event, name, None)
    if value is None and isinstance(event, dict):
        value = event.get(name, default)
    return value if value is not None else default


_CODEX_PROGRESS_DELTA_TYPES = frozenset({
    "response.output_text.delta", "response.reasoning_summary_text.delta", "response.text.delta",
    "response.audio.delta", "response.function_call_arguments.delta", "response.reasoning_text.delta",
    "response.refusal.delta",
})


def _codex_event_has_content(event: Any) -> bool:
    """Whether a Codex Responses event carries substantive forward progress.

    Lifecycle/keepalive frames and empty structural deltas prove transport
    liveness, but do not mean the model has begun producing its response.
    """
    event_type = _event_field(event, "type")
    if event_type in _CODEX_PROGRESS_DELTA_TYPES:
        return bool(_event_field(event, "delta"))
    if event_type == "response.output_item.added":
        item = _event_field(event, "item")
        return "function_call" in str(_event_field(item, "type") or "") and any(
            bool(_event_field(item, field)) for field in ("id", "call_id", "name", "arguments"))
    return False


def _codex_wire_output_kind(event: Any) -> str | None:
    """First-output kind of an event no delivery seam surfaces: a function call starting (``tool``), or
    a refusal (``refusal``: a non-empty refusal delta, or a done message item carrying a refusal part,
    collected as answer text and never streamed). Text/reasoning/commentary stamp where delivered."""
    event_type = str(_event_field(event, "type") or "")
    if event_type == "response.refusal.delta":
        return "refusal" if _event_field(event, "delta") else None
    if event_type == "response.output_item.done":
        parts = _event_field(_event_field(event, "item"), "content") or ()
        return "refusal" if any(_event_field(p, "type") == "refusal" and _event_field(p, "refusal")
                                for p in parts if p is not None) else None
    if ("function_call" in event_type or event_type == "response.output_item.added") and _codex_event_has_content(event):
        return "tool"
    return None


def _raise_stream_error(event: Any) -> None:
    """Raise ``_StreamErrorEvent`` from a ``type=error`` SSE frame. The spec puts code/message/param at the
    top level, but the SDK and several proxies nest them under ``error``; read top-level first, then the envelope."""
    from run_agent import _StreamErrorEvent
    nested = _event_field(event, "error")

    def _error_field(name: str) -> Any:
        value = _event_field(event, name)
        return _event_field(nested, name) if value is None and nested is not None else value
    raw_message = _error_field("message")
    message = (str(raw_message) if raw_message is not None else "stream emitted error event").strip() or "stream emitted error event"
    code = _error_field("code")
    if not code and _event_field(nested, "type") == "usage_limit_reached":
        code = "usage_limit_reached"
    exc = _StreamErrorEvent(message, code=code, param=_error_field("param"))
    exc.body.update(responses_reset_fields(event))
    exc.body["error"].update(responses_reset_fields(nested))
    raise exc


def _message_phase(item: Any) -> str | None:
    phase = _event_field(item, "phase", None)
    return phase.strip().lower() if isinstance(phase, str) else None


def _output_text_of(item: Any) -> str:
    """Concatenated ``output_text`` parts of a message item ("" if content is not a list)."""
    content_parts = _event_field(item, "content", [])
    parts = content_parts if isinstance(content_parts, list) else []
    return "".join(
        str(_event_field(part, "text", "") or "") for part in parts if _event_field(part, "type", "") == "output_text"
    ).strip()


class _CodexResponseAssembler:
    """Assemble a Response-shaped ``SimpleNamespace`` from raw Responses SSE events.

    Only ``usage`` / ``status`` / ``id`` / ``service_tier`` are read from the terminal frame — never ``response.output``. Output
    items come from ``output_item.done``, or are synthesized from text deltas, or settled from function calls
    announced via ``output_item.added`` but never confirmed (some backends omit per-item done events on success)."""

    has_tool_calls = first_delta_fired = saw_terminal = False
    next_output_sequence = 0
    active_message_phase: str | None = None
    # Reasoning summary parts carry no separator; a summary_index change is where the blank line belongs.
    active_summary_index: Any = None
    terminal_status: str = "completed"
    terminal_usage = terminal_response_id = terminal_incomplete_details = terminal_error = None
    terminal_service_tier = None  # the tier the backend SERVED (may differ from the one requested)
    # terminal_status defaults to "completed", so settlement needs an explicitly observed response.completed frame.
    saw_response_completed = False
    # An assistant answer message item was announced (output_item.added, not commentary/analysis): its text deltas
    # are real answer text even when its done event never arrives. Bare output_text deltas carry no such proof.
    saw_answer_item_added = False
    # Live consumption only: Relay's finalizer replays the same frames and must not raise again.
    abort_degenerate_args = False
    on_reasoning_started: Callable | None = None

    def __init__(self, *, model, on_text_delta, on_reasoning_delta, on_commentary_message, on_first_delta):
        self.model, self.on_text_delta, self.on_reasoning_delta = model, on_text_delta, on_reasoning_delta
        self.on_commentary_message, self.on_first_delta = on_commentary_message, on_first_delta
        self.output_items: list[Any] = []
        # output_index / first-observed sequence per output item, in lockstep, so settled pending calls merge
        # back in stream order.
        self.output_indexes, self.output_sequences = [], []
        self.text_deltas, self.commentary_text_deltas = [], []
        self.active_text_item_started = True
        # Whether the latest answer text is still being written (a later part or message opens it again), and the
        # answer text no done message item carries yet.
        self.answer_open = False
        self.unsettled_text: list[str] = []
        # pending_function_calls: announced-but-unconfirmed function calls keyed by item id. announced_output_order:
        # first-observed (sequence, output_index) per announced item id so a later .done keeps its announced position.
        self.pending_function_calls: dict[str, dict[str, Any]] = {}
        self.announced_output_order: dict[str, tuple] = {}
        # Phase per announced message item id: a delta that names its item keeps that item's phase even after a
        # later item (a function call) was announced, so commentary is never fused into the answer text.
        self.message_phases: dict[str, str | None] = {}

    def _safe(self, cb: Callable | None, label: str, *args: Any) -> None:
        _call_guarded(cb, f"Codex stream {label} raised", args=args)

    def _on_item_added(self, event: Any, event_type: str) -> None:
        item = _event_field(event, "item")
        item_type = _event_field(item, "type", "")
        if item_type == "reasoning":
            self._safe(self.on_reasoning_started, "on_reasoning_started")
        self.active_message_phase = _message_phase(item) if item_type == "message" else None
        if item_type == "message" and self.active_message_phase not in ("commentary", "analysis"):
            self.saw_answer_item_added = self.answer_open = True
        if item_type == "message":
            self.active_text_item_started = False
        if self.active_message_phase == "commentary":
            self.commentary_text_deltas = []
        # Record first-observed ordering for EVERY announced item; .done must reuse it or a mixed
        # announced/pending stream without output_index values reorders the calls.
        item_id = str(_event_field(item, "id", ""))
        if item_id and item_type == "message":
            self.message_phases[item_id] = self.active_message_phase
        if item_id and item_id not in self.announced_output_order:
            self.announced_output_order[item_id] = (self.next_output_sequence, _event_field(event, "output_index"))
            self.next_output_sequence += 1
        if "function_call" in str(item_type):
            self.has_tool_calls = True
            if item_id:
                announced_sequence, announced_index = self.announced_output_order[item_id]
                self.pending_function_calls[item_id] = {
                    "item": item, "arguments": str(_event_field(item, "arguments", "") or ""),
                    "output_index": announced_index, "sequence": announced_sequence,
                }

    def _on_text_delta(self, event: Any, event_type: str) -> None:
        delta_text = _event_field(event, "delta", "")
        if not delta_text:
            return
        # Harmony commentary/analysis text is mid-turn narration, never the final answer: route to the
        # reasoning callback, keep only the item for replay.
        phase = self.message_phases.get(str(_event_field(event, "item_id", "") or ""), self.active_message_phase)
        if phase == "commentary":
            self.commentary_text_deltas.append(delta_text)
            # Legacy fallback when no first-class commentary consumer is installed.
            if self.on_commentary_message is None:
                self._safe(self.on_reasoning_delta, "on_reasoning_delta", delta_text)
        elif phase == "analysis":
            self._safe(self.on_reasoning_delta, "on_reasoning_delta", delta_text)
        else:
            if not self.active_text_item_started:
                if self.text_deltas:
                    delta_text = f"\n\n{delta_text}"
                self.active_text_item_started = True
            self.text_deltas.append(delta_text)
            self.unsettled_text.append(delta_text)
            self.answer_open = True
            if self.has_tool_calls:
                return
            if not self.first_delta_fired:
                self.first_delta_fired = True
                self._safe(self.on_first_delta, "on_first_delta")
            self._safe(self.on_text_delta, "on_text_delta", delta_text)

    def _on_text_done(self, event: Any, event_type: str) -> None:
        phase = self.message_phases.get(str(_event_field(event, "item_id", "") or ""), self.active_message_phase)
        self.answer_open = self.answer_open and phase in ("commentary", "analysis")

    def _on_refusal_delta(self, event: Any, event_type: str) -> None:
        # ``response.refusal.delta``: the model declined and streams its explanation on the refusal
        # channel instead of output_text. It is answer text — a refusal-only stream must not end
        # with zero content and "did not emit a terminal response". The done item's ``refusal``
        # part is read by the normalizer; the deltas cover backends that omit the done item.
        refusal_text = _event_field(event, "delta", "")
        if isinstance(refusal_text, str) and refusal_text:
            self.text_deltas.append(refusal_text)
            self.unsettled_text.append(refusal_text)

    def _pending_function_key(self, item_id: str, output_index: Any) -> str | None:
        if item_id in self.pending_function_calls:
            return item_id
        # Some Responses backends rotate opaque item IDs between SSE events. The response-local
        # output_index still identifies the call, including index zero.
        if output_index is not None:
            return next((key for key, pending in self.pending_function_calls.items()
                         if pending["output_index"] == output_index), None)
        return None

    def _on_function_call(self, event: Any, event_type: str) -> None:
        self.has_tool_calls = True
        key = self._pending_function_key(str(_event_field(event, "item_id", "")),
                                         _event_field(event, "output_index"))
        pending = self.pending_function_calls.get(key)
        if pending is None:
            return  # the item itself lands on output_item.done
        if "delta" in event_type:
            delta = _event_field(event, "delta", "") or ""
            pending["arguments"] += delta
            if self.abort_degenerate_args:
                # Deferred: it needs httpx, which the fresh-install CI env lacks when it loads this module.
                from agent.repetition_guard import ToolArgsWhitespaceWatch

                pending.setdefault("ws_watch", ToolArgsWhitespaceWatch()).feed(delta)
        elif event_type.endswith("function_call_arguments.done"):
            # Authoritative only when non-blank: compatible hosts/proxies that rebuild the stream close the
            # call with "" after streaming the real deltas, and a zero-arg call has no deltas to lose.
            if str(_event_field(event, "arguments", None) or "").strip():
                pending["arguments"] = str(_event_field(event, "arguments"))

    def _on_reasoning_delta(self, event: Any, event_type: str) -> None:
        reasoning_text = _event_field(event, "delta", "")
        if not reasoning_text or self.on_reasoning_delta is None:
            return
        summary_index = _event_field(event, "summary_index")
        if summary_index is not None:
            if self.active_summary_index is not None and summary_index != self.active_summary_index:
                reasoning_text = f"\n\n{reasoning_text}"
            self.active_summary_index = summary_index
        self._safe(self.on_reasoning_delta, "on_reasoning_delta", reasoning_text)

    def _on_item_done(self, event: Any, event_type: str) -> None:
        done_item = _event_field(event, "item")
        if done_item is None:
            return
        self.output_items.append(done_item)
        if _event_field(done_item, "type", "") == "message" and _message_phase(done_item) not in ("commentary", "analysis"):
            self.answer_open = False
            self.unsettled_text.clear()
        # Reuse the announced position when known (fresh tail sequence for unannounced items); the .done
        # event's own output_index wins over the announced one.
        done_id = str(_event_field(done_item, "id", ""))
        announced_sequence, announced_index = self.announced_output_order.get(done_id, (None, None))
        pending_keys = []
        if "function_call" in str(_event_field(done_item, "type", "")):
            done_call_id = _event_field(done_item, "call_id", "")
            if isinstance(done_call_id, str) and done_call_id.strip():
                # A stable call_id is exclusive: conflicting item/index identities
                # must not evict unrelated calls, even when no alias matches.
                pending_keys = [key for key, pending in self.pending_function_calls.items()
                                if _event_field(pending["item"], "call_id") == done_call_id]
                # An announcement that carried no call_id cannot contradict this one, so the
                # positional match argument events use is the only evidence left for it.
                if not pending_keys:
                    pending_key = self._pending_function_key(done_id, _event_field(event, "output_index"))
                    if pending_key is not None and not _event_field(
                            self.pending_function_calls[pending_key]["item"], "call_id"):
                        pending_keys = [pending_key]
                announced_sequence, announced_index = None, None
            else:
                # Without a stable call_id, retain item-id then index association,
                # as used by argument events (which never carry a call_id).
                pending_key = self._pending_function_key(done_id, _event_field(event, "output_index"))
                if pending_key is not None:
                    pending_keys = [pending_key]
            if pending_keys:
                announced_alias = min((self.pending_function_calls[key] for key in pending_keys),
                                      key=lambda pending: pending["sequence"])
                announced_sequence, announced_index = announced_alias["sequence"], announced_alias["output_index"]
        if announced_sequence is None:
            announced_sequence, self.next_output_sequence = self.next_output_sequence, self.next_output_sequence + 1
        self.output_indexes.append(_event_field(event, "output_index", announced_index))
        self.output_sequences.append(announced_sequence)
        # The done payload is authoritative for every pending alias of this call, except blank arguments:
        # a host that empties the final item after streaming them must not run the tool with {}.
        streamed = next((args for key in pending_keys
                         if (args := self.pending_function_calls[key]["arguments"]).strip()), "")
        if streamed and not str(_event_field(done_item, "arguments", "") or "").strip():
            if isinstance(done_item, dict):
                self.output_items[-1] = {**done_item, "arguments": streamed}
            else:
                done_item.arguments = streamed
        for pending_key in pending_keys:
            self.pending_function_calls.pop(pending_key, None)
        if _message_phase(done_item) == "commentary" and self.on_commentary_message is not None:
            # Cleaned like the stored copy, or the interim display sees two texts and shows both.
            from agent.codex_responses_adapter import strip_citation_markers
            commentary_text = strip_citation_markers(
                "".join(self.commentary_text_deltas).strip() or _output_text_of(done_item)).strip()
            if commentary_text:
                self._safe(self.on_commentary_message, "on_commentary_message", commentary_text)
            self.commentary_text_deltas = []

    def _on_terminal(self, event: Any, event_type: str) -> bool:
        self.saw_terminal = True
        resp_obj = _event_field(event, "response")
        if resp_obj is not None:
            # Some Responses-compatible servers put usage on the event itself, beside its ``response``.
            self.terminal_usage = first_counted_usage(_event_field(resp_obj, "usage"), _event_field(event, "usage"))
            self.terminal_response_id = _event_field(resp_obj, "id")
            self.terminal_service_tier = _event_field(resp_obj, "service_tier")
            rstatus = _event_field(resp_obj, "status")
            if isinstance(rstatus, str):
                self.terminal_status = rstatus
            if event_type == "response.incomplete":
                self.terminal_incomplete_details = _event_field(resp_obj, "incomplete_details")
            elif event_type == "response.failed":
                self.terminal_error = _event_field(resp_obj, "error")
        self.saw_response_completed = self.saw_response_completed or event_type == "response.completed"
        self.terminal_status = self.terminal_status or event_type.removeprefix("response.")
        return True

    # Exact-type handlers first, then substring-matched ones in priority order. ``error`` frames
    # carry the provider's real failure reason; raise so the credential pool + classifier see the body.
    _EXACT_HANDLERS = {
        "error": lambda self, event, event_type: _raise_stream_error(event),
        "response.output_item.added": _on_item_added, "response.output_item.done": _on_item_done,
        "response.completed": _on_terminal, "response.incomplete": _on_terminal, "response.failed": _on_terminal,
        "response.refusal.delta": _on_refusal_delta, "response.output_text.done": _on_text_done,
    }
    _FUZZY_HANDLERS = (
        (lambda t: "output_text.delta" in t, _on_text_delta), (lambda t: "function_call" in t, _on_function_call),
        (lambda t: "reasoning" in t and "delta" in t, _on_reasoning_delta),
    )

    def feed(self, event: Any) -> bool:
        """Process one event; True when the stream hit a terminal frame."""
        event_type = _event_field(event, "type", "")
        event_type = event_type if isinstance(event_type, str) else ""
        handler = self._EXACT_HANDLERS.get(event_type) or next((h for m, h in self._FUZZY_HANDLERS if m(event_type)), None)
        return bool(handler(self, event, event_type)) if handler is not None else False

    def _settled_output(self) -> list[Any]:
        """Merge .done items with settled pending calls, keeping stream order."""
        indexed = list(zip(self.output_indexes, self.output_sequences, self.output_items))
        for pending in self.pending_function_calls.values():
            item = pending["item"]
            indexed.append((pending.get("output_index"), pending["sequence"], SimpleNamespace(
                type="function_call", id=_event_field(item, "id", None), call_id=_event_field(item, "call_id", None),
                name=_event_field(item, "name", None), status="completed",
                # Empty/whitespace arguments become "{}" so zero-delta calls stay executable; malformed
                # non-empty JSON passes through untouched.
                arguments=(pending["arguments"] or "").strip() or "{}",
            )))
        # output_index is optional: protocol order only when every entry has one, else wire order.
        if all(entry[0] is not None for entry in indexed):
            with suppress(TypeError):  # non-comparable index values: keep wire order
                indexed.sort(key=lambda entry: entry[0])
        else:
            indexed.sort(key=lambda entry: entry[1])
        return [entry[2] for entry in indexed]

    def holds_answer(self) -> bool:
        """Text of an announced answer arrived, and no client tool call whose loss a continuation would hide."""
        return (self.saw_answer_item_added and bool(self.text_deltas) and not self.has_tool_calls
                and not any(_event_field(item, "type", "") == "custom_tool_call" for item in self.output_items))

    def result(self) -> SimpleNamespace:
        # Successful completion orders all output, even when no calls remain pending.
        # Done items stay authoritative; only successful streams settle missing done events.
        output: list[Any] = self._settled_output() if self.saw_response_completed else list(self.output_items)
        # An announced answer that neither finished nor reached a terminal frame stopped mid-sentence (#177437).
        cut_answer = not self.saw_terminal and self.answer_open and self.holds_answer()
        # Its text, when finished items before it keep it out of ``output``.
        cut_text = "".join(self.unsettled_text) if cut_answer and output else ""
        # Plain text deltas with no output at all: synthesize one message item. Beside tool calls and commentary
        # items, only an ANNOUNCED answer message whose done event never came is recovered, or the text said around
        # a call is dropped from the turn (#143893); bare output_text beside commentary stays narration (length).
        # The recovery needs a terminal frame: a stream cut mid-turn (no terminal, a call still pending) must raise
        # below and retry, never end the turn on the cut-off sentence with the call silently lost.
        if self.text_deltas and (
                (not output and not self.has_tool_calls)
                or (self.saw_terminal and self.saw_answer_item_added and not any(
                    _event_field(item, "type", "") == "message"
                    and _message_phase(item) not in ("commentary", "analysis") for item in output))):
            content = [SimpleNamespace(type="output_text", text="".join(self.text_deltas))]
            message = SimpleNamespace(type="message", role="assistant", status="completed", content=content)
            first_call = next((i for i, item in enumerate(output)
                               if "function_call" in str(_event_field(item, "type", ""))), len(output))
            output.insert(first_call, message)
        # No terminal frame AND no usable content = truncated / rejected stream.
        if not self.saw_terminal and not output:
            raise RuntimeError("Codex Responses stream did not emit a terminal response")
        return SimpleNamespace(
            output=output, output_text="".join(self.text_deltas), usage=self.terminal_usage, status=self.terminal_status,
            id=self.terminal_response_id, model=self.model, incomplete_details=self.terminal_incomplete_details,
            error=self.terminal_error, service_tier=self.terminal_service_tier,
            cut_answer=cut_answer, cut_text=cut_text, saw_terminal=self.saw_terminal)


def _consume_codex_event_stream(
    event_iter: Any, *, model: str, on_text_delta=None, on_reasoning_delta=None, on_commentary_message=None,
    on_first_delta=None, on_event=None, interrupt_check=None, abort_degenerate_args=False, on_reasoning_started=None,
    ended_by_us: Callable[[], bool] | None = None,
) -> SimpleNamespace:
    """Consume a Codex Responses SSE stream into a Response-shaped ``SimpleNamespace`` (see
    :class:`_CodexResponseAssembler`; ``status`` is ``completed`` when the stream ended with content but no
    terminal frame; ``model`` comes from kwargs).

    Callbacks: ``on_text_delta`` per output_text delta, suppressed once a function_call is seen;
    ``on_reasoning_delta`` for reasoning and ``phase=analysis`` deltas (also commentary without a commentary
    callback); ``on_reasoning_started`` when a reasoning item opens, before any of its text;
    ``on_commentary_message`` once per completed ``phase=commentary`` message, before any following
    tool item; ``on_first_delta`` one-shot; ``on_event`` every event before any processing; ``interrupt_check()``
    True breaks the loop and may raise ``TimeoutError`` / ``InterruptedError`` for request retirement that
    must not become a partial final response; ``ended_by_us()``: a watchdog closed the silent connection, which
    most servers' framing reports as a receive error, not as the end of the stream. Answer text is kept either way."""
    assembler = _CodexResponseAssembler(model=model, on_text_delta=on_text_delta, on_reasoning_delta=on_reasoning_delta,
                                        on_commentary_message=on_commentary_message, on_first_delta=on_first_delta)
    assembler.abort_degenerate_args = abort_degenerate_args
    assembler.on_reasoning_started = on_reasoning_started
    try:
        for event in event_iter:
            if on_event is not None:
                try:
                    on_event(event)
                except (TimeoutError, InterruptedError):
                    raise  # watchdog / cancellation control flow must propagate
                except Exception:
                    logger.debug("Codex stream on_event hook raised", exc_info=True)
            if (interrupt_check is not None and interrupt_check()) or assembler.feed(event):
                break
    except Exception:
        if ended_by_us is None or not ended_by_us() or not assembler.holds_answer():
            raise
    return assembler.result()


def _sanitize_consumer_codex_request(agent: Any, request: dict[str, Any]) -> dict[str, Any]:
    """Drop fields the ChatGPT OAuth Codex endpoint rejects, at the final wire boundary (after Relay /
    middleware / ``request_overrides``): a late ``prompt_cache_retention``, top-level or nested in
    ``extra_body``, would otherwise HTTP 400 a valid follow-up."""
    sanitized = dict(request)
    # getattr: run_codex_stream is also driven with stand-in agents carrying only the attrs a path needs.
    backend_predicate = getattr(agent, "_is_codex_backend", None)
    if not (callable(backend_predicate) and bool(backend_predicate())):
        return sanitized
    dropped_from = ["top-level"] if "prompt_cache_retention" in sanitized else []
    sanitized.pop("prompt_cache_retention", None)
    # Copy before editing (caller's mapping must not mutate); drop when emptied.
    extra_body = sanitized.get("extra_body")
    if isinstance(extra_body, dict) and "prompt_cache_retention" in extra_body:
        sanitized["extra_body"] = {k: v for k, v in extra_body.items() if k != "prompt_cache_retention"}
        if not sanitized["extra_body"]:
            sanitized.pop("extra_body")
        dropped_from.append("extra_body")
    if dropped_from:
        logger.warning("Dropped unsupported prompt_cache_retention at consumer Codex wire boundary (model=%s, via %s).",
                       sanitized.get("model", getattr(agent, "model", "unknown")), ", ".join(dropped_from))
    return sanitized


def _settle_unended_answer(agent: Any, final: Any, endpoint: str, *, killed: bool) -> None:
    """Mark an answer that stopped mid-sentence for the turn loop to continue, like a dropped chat stream. The
    text is already on screen, so it is never asked again from the start. It was cut when a watchdog ended the
    silent stream (*killed*), or when the endpoint always sends a final event and did not: OpenAI's own, and any
    seen sending one in this session. Any other endpoint may just end its answers this way, so the text stands."""
    from hermes_cli.providers import is_official_openai_host
    seen: set[str] = agent.__dict__.setdefault("_final_event_endpoints", set())
    if final.saw_terminal:
        seen.add(endpoint)
    elif final.cut_answer and not agent._interrupt_requested:
        if not (killed or endpoint in seen or is_official_openai_host(endpoint) or is_official_codex_base_url(endpoint)):
            logger.warning("Codex Responses stream ended without marking the answer finished; "
                           "delivering it as received. %s", agent._client_log_context())
            return
        final.id, final._clean_eof = PARTIAL_STREAM_STUB_ID, not killed
        if final.cut_text:
            final.output.append(SimpleNamespace(type="message", role="assistant", status="completed",
                                                content=[SimpleNamespace(type="output_text", text=final.cut_text)]))


def run_codex_stream(agent, api_kwargs: dict, client: Any = None, on_first_delta=None):
    """One streaming Responses API request over raw ``responses.create(stream=True)`` events."""
    import httpx as _httpx
    from openai import APIConnectionError as _APIConnectionError
    from agent import relay_llm
    transport_errors = (_httpx.RemoteProtocolError, _httpx.ReadTimeout, _httpx.ReadError, _httpx.ConnectError, ConnectionError)
    active_client = client or agent._ensure_primary_openai_client(reason="codex_stream_direct")
    max_stream_retries, model = 1, api_kwargs.get("model")
    # Accumulate streamed text so callers / compat shims can read it.
    agent._codex_streamed_text_parts: list = []
    # Retirement token for THIS request (installed by ``interruptible_api_call``). A watchdog that kills the
    # connection clears the agent-level token, so a worker still draining frames can tell it was retired.
    # ``None`` = no watchdog; every check passes.
    watchdog_state = _codex_watchdog_state_var.get()
    request_token = (
        watchdog_state.token
        if watchdog_state is not None
        else getattr(agent, "_active_codex_stream_request_token", None)
    )
    # Delta-sink claim for the CURRENT physical attempt (None until the stream opens). A newer attempt that
    # claims the sink supersedes this token; that only silences OUR live callbacks — consumption continues,
    # because stopping here handed the gateway a "completed" response missing its tail (#69486).
    writer_token: dict[str, Any] = {"value": None, "raw_stream": None, "superseded_logged": False}

    def _request_is_current() -> bool:
        return request_token is None or getattr(agent, "_active_codex_stream_request_token", None) is request_token

    def _writer_is_current() -> bool:
        token = writer_token["value"]
        if token is None or stream_writer_is_current(agent, token):
            return True
        if not writer_token["superseded_logged"]:
            writer_token["superseded_logged"] = True
            logger.warning("Codex streaming attempt superseded by a newer stream; suppressing its live deltas while "
                           "consuming to completion so the final response is not truncated (model=%s).",
                           api_kwargs.get("model", "unknown"))
        return False

    def _fenced(fn: Callable[[Any], None]) -> Callable[[Any], None]:
        """Wrap a callback so a retired request's late frames never reach the agent."""
        return lambda value: fn(value) if _request_is_current() else None

    def _live(fn: Callable[..., None]) -> Callable[..., None]:
        """Wrap a live-display callback so a superseded writer's frames never reach the sink (retired ones neither)."""
        return lambda *args: fn(*args) if _request_is_current() and _writer_is_current() else None

    from agent.codex_responses_adapter import CitationStreamScrubber
    citations = CitationStreamScrubber()  # ChatGPT citation tokens never reach the live display (#168151)

    def _on_text_delta(text: str) -> None:
        agent._codex_streamed_text_parts.append(text)
        if _writer_is_current() and (visible := citations.feed(text)):
            agent._fire_stream_delta(visible)

    def _note_wire_bytes() -> None:
        # A retired worker's bytes must not refresh a newer request.
        if watchdog_state is not None and _request_is_current():
            watchdog_state.last_wire_ts = time.time()  # never ``last_event_ts``: a ping is not an event

    def _on_event(event: Any) -> None:  # TTFB/activity touch — once per SSE event.
        now = time.time()
        # Lifecycle frames can precede text, so the first accepted parsed event is the Responses
        # equivalent of Chat Completions' first chunk. Preserve the per-attempt reset; the ``_fenced``
        # wrapper around this callback already keeps a retired worker from overwriting a newer request.
        if getattr(agent, "_last_api_first_chunk_at", None) is None:
            agent._last_api_first_chunk_at = now
        api_timing_mark(agent, "first_chunk")
        has_progress = _codex_event_has_content(event)
        if kind := _codex_wire_output_kind(event):  # text/reasoning/commentary stamp at delivery
            note_first_output(agent, kind)
        first_event = first_progress = False
        if watchdog_state is not None:
            with watchdog_state.lock:
                first_event = watchdog_state.last_event_ts is None
                watchdog_state.last_event_ts = now
                if has_progress:
                    first_progress = watchdog_state.last_progress_ts is None
                    watchdog_state.last_progress_ts = now
                    if watchdog_state.phase_aware:
                        watchdog_state.retry_started_ts = None
        if first_event:
            logger.info("Codex stream first parsed event at %.3f (attempt=%s/%s, model=%s)",
                now, attempt + 1, max_stream_retries + 1, model)
        if first_progress:
            logger.info("Codex stream first substantive progress at %.3f (attempt=%s/%s, model=%s)",
                now, attempt + 1, max_stream_retries + 1, model)
        agent._touch_activity("receiving stream response")

    def _interrupt_or_superseded() -> bool:
        # A retired request must NOT break out of the consume loop (that returns a partial ``final`` with
        # status "completed"); raise so the watchdog's TimeoutError is seen.
        if not _request_is_current():
            raise TimeoutError("Codex Responses stream request retired before terminal response")
        return bool(agent._interrupt_requested)

    def _killed() -> bool:
        return watchdog_state is not None and watchdog_state.killed and not agent._interrupt_requested

    def _open_codex_stream(next_api_kwargs: dict[str, Any]):
        from agent.transports.codex_websocket import open_responses_stream
        from hermes_cli.providers import is_actual_route

        if is_actual_route(
            getattr(agent, "provider", ""),
            str(getattr(active_client, "base_url", "") or ""),
        ):
            raise ValueError(
                "Actual requests require Chat Completions; refusing to call /responses."
            )
        stream_kwargs = _sanitize_consumer_codex_request(agent, next_api_kwargs)
        stream_kwargs["stream"] = True
        return api_timed_open(agent, functools.partial(open_responses_stream, agent, active_client),
                              **bypass_sdk_request_transform(stream_kwargs))

    def _log_failure(exc: BaseException) -> None:
        request_body_bytes, exception_chain = _codex_request_failure_details(exc)
        logger.warning("Codex Responses request failed: serialized_request_body_bytes=%s stream_opened=%s "
                       "exception_chain=%s model=%s attempt=%s", "unknown" if request_body_bytes is None else request_body_bytes,
                       str(writer_token["value"] is not None).lower(), exception_chain, getattr(agent, "model", "unknown"),
                       f"{attempt + 1}/{max_stream_retries + 1}")
        if writer_token["value"] is None:
            # No stream ever opened: the user gets one line naming host/attempts/size (#97548).
            buffer_connect_exhausted_notice(
                agent, exc, attempts=attempt + 1,
                base_url=getattr(active_client, "base_url", None) or getattr(agent, "base_url", ""))

    def _codex_stream_created(_raw_stream: Any) -> None:
        # Claim the delta sink for THIS attempt; a newer attempt supersedes this token.
        writer_token["value"] = claim_stream_writer(agent, ended=not _request_is_current())
        writer_token["raw_stream"] = _raw_stream
        if watchdog_state is not None:  # SSE comment keepalives are transport activity too (#151280)
            watch_raw_bytes(_raw_stream, _note_wire_bytes)
        logger.debug("Codex stream opened (attempt=%s/%s, model=%s)",
            attempt + 1, max_stream_retries + 1, model)

    def _drain_for_finalizer(event_stream: Any) -> None:
        # The final response is already assembled. Keep the finalizer drain on THIS owner thread:
        # moving the reader to a daemon thread and later closing from here releases the FD under that
        # thread's SSL BIO (#127390, same class as #29507). A tiny watchdog may only shutdown() the
        # socket; shutdown wakes this owner-thread read without releasing the descriptor.
        budget = _stream_drain_timeout()
        if budget <= 0:
            return
        from agent.agent_runtime_helpers import _socket_from_response

        # Only the raw SDK stream carries ``.response``; any lookup failure means "not interruptible".
        try:
            sock = _socket_from_response(getattr(writer_token.get("raw_stream"), "response", None))
        except Exception:
            sock = None
        if sock is None:
            # Without a shutdown-capable socket a synchronous drain could become unbounded. The drain
            # is only for Relay's finalizer, so skip it and let the owner-thread finally close below.
            logger.debug("Codex post-terminal drain skipped: no interruptible stream socket found. %s",
                         agent._client_log_context())
            return

        timed_out = threading.Event()

        def _wake_owner() -> None:
            timed_out.set()
            # FD-safe from a stranger thread: never close here. The owner continues the iteration,
            # observes EOF/error, and performs the real close from the same thread that was reading.
            from agent.agent_runtime_helpers import _shutdown_socket
            _shutdown_socket(sock)

        watchdog = threading.Timer(budget, _wake_owner)
        watchdog.name = "codex-post-terminal-watchdog"
        watchdog.daemon = True
        try:
            watchdog.start()
            for _ignored in event_stream:
                pass
        except (*transport_errors, _APIConnectionError) as exc:
            # A timeout-triggered shutdown is the expected wakeup, not another provider failure. Other
            # transport failures still get the old diagnostic, but none may discard the completed response.
            if not timed_out.is_set():
                if not isinstance(exc, transport_errors):
                    _log_failure(exc)
                logger.warning(
                    "Codex Responses stream transport finalization failed after a terminal response was already "
                    "received; returning the completed response instead of retrying. %s error=%s",
                    agent._client_log_context(), exc,
                )
        except Exception:
            logger.debug("Codex Responses stream finalization failed after a terminal response", exc_info=True)
        finally:
            # cancel() wins if the budget has not fired; join() also waits for an already-running shutdown
            # callback, preserving shutdown-before-close ordering at the exact timeout boundary. A failed
            # or interrupted start() leaves no thread (ident None) to join.
            watchdog.cancel()
            if watchdog.ident is not None:
                watchdog.join()

        if timed_out.is_set():
            logger.warning(
                "Codex Responses stream remained open %.1fs after a terminal response "
                "(agent.stream_drain_timeout); shut down its socket and completed cleanup on the owner thread. %s",
                budget, agent._client_log_context(),
            )

    def _close_event_stream(event_stream: Any) -> None:
        close_fn = getattr(event_stream, "close", None)  # None while connect never succeeded
        try:
            if callable(close_fn):
                close_fn()
        except Exception:
            # A failed close can leave this connection checked out of the httpx pool while the caller
            # reuse-caches the client; poison the slot so close really closes the pool. ``client is None``
            # is the shared primary client — never force-shut.
            if client is not None:
                agent._abort_request_openai_client(active_client, reason="codex_stream_close_failed")
    show_commentary = getattr(agent, "show_commentary", True)
    wants_commentary = getattr(agent, "interim_assistant_callback", None) is not None and show_commentary
    on_commentary_message = _live(agent._fire_streamed_codex_commentary) if wants_commentary else None
    call_role = relay_llm.model_call_role(agent)
    for attempt in range(max_stream_retries + 1):
        if not _request_is_current():
            raise TimeoutError("Codex Responses stream request retired before retry")
        if agent._interrupt_requested:
            raise InterruptedError("Agent interrupted before Codex stream retry")
        if attempt > 0 and watchdog_state is not None and watchdog_state.phase_aware:
            # One origin for the whole physical attempt: lifecycle frames may change
            # diagnostics, but cannot restart the first-progress budget.
            with watchdog_state.lock:
                watchdog_state.retry_started_ts = time.time()
                watchdog_state.last_event_ts = None
                watchdog_state.last_progress_ts = None
                logger.info("Codex physical stream retry at %.3f (attempt=%s/%s, model=%s)",
                    watchdog_state.retry_started_ts, attempt + 1, max_stream_retries + 1, model)
        intercepted_events: list = []
        citations.reset()
        writer_token["value"] = writer_token["raw_stream"] = event_stream = None
        writer_token["superseded_logged"] = False
        try:
            try:
                event_stream = relay_llm.stream(
                    dict(api_kwargs), _open_codex_stream,
                    session_id=str(getattr(agent, "session_id", "") or ""),
                    name=str(getattr(agent, "provider", "") or "codex"), model_name=str(model or ""),
                    finalizer=lambda: _consume_codex_event_stream(list(intercepted_events), model=model),
                    on_stream_created=_codex_stream_created, on_chunk=intercepted_events.append,
                    chunk_adapter=lambda chunk: chunk,
                    completed_response_predicate=lambda r: bool(hasattr(r, "output") and not hasattr(r, "__iter__")),
                    metadata={"api_mode": "codex_responses", "call_role": call_role, "retry_count": attempt,
                              "api_request_id": getattr(agent, "_current_api_request_id", None)},
                    defer_logical_completion=True,
                )
                final = _consume_codex_event_stream(
                    event_stream, model=model, on_text_delta=_fenced(_on_text_delta),
                    on_reasoning_delta=_live(agent._fire_reasoning_delta), on_commentary_message=on_commentary_message,
                    on_first_delta=_live(on_first_delta) if on_first_delta is not None else None,
                    on_event=_fenced(_on_event), interrupt_check=_interrupt_or_superseded,
                    abort_degenerate_args=True, on_reasoning_started=_live(agent._fire_reasoning_started),
                    ended_by_us=_killed,
                )
                _settle_unended_answer(agent, final, str(getattr(active_client, "base_url", "") or ""), killed=_killed())
            except transport_errors as exc:
                if attempt >= max_stream_retries:
                    _log_failure(exc)
                    raise
                logger.debug(
                    "Codex Responses stream connect failed (attempt %s/%s); retrying. %s error=%s" if event_stream is None
                    else "Codex Responses stream transport failed mid-iteration (attempt %s/%s); retrying. %s error=%s",
                    attempt + 1, max_stream_retries + 1, agent._client_log_context(), exc,
                )
                if agent._codex_streamed_text_parts and _request_is_current() and _writer_is_current():
                    # The retry streams the reply again: mark that and forget the first copy, as chat completions does.
                    agent._codex_streamed_text_parts.clear()
                    carry_shown_text(agent)
                    notice = f"{CODEX_RECONNECTING_NOTICE}\n\n" if agent._warning_presentation_enabled() else ""
                    agent._fire_stream_delta(f"\n\n{notice}")
                    agent._reset_stream_delivery_tracking()
                if not intercepted_events:  # zero-event attempt: never resend a pathological payload silently
                    api_kwargs = _prune_zero_event_retry_payload(api_kwargs, attempt + 1, max_stream_retries + 1)
                continue
            except RuntimeError:
                # "No terminal response"; Relay may still hold a finalizer-assembled response.
                if event_stream is not None and event_stream.final_response is not None:
                    return event_stream.final_response
                raise
            except _APIConnectionError as exc:
                # The SDK wraps every connect/receive failure (``raise APIConnectionError from err``), so the
                # raw ``transport_errors`` branch above never sees a pre-stream failure. Before the stream
                # opened nothing is billed, so one fresh physical request is safe (#103673); once the writer
                # token is claimed the inference may already be billed, so mid-stream failures still raise.
                if (attempt < max_stream_retries and writer_token["value"] is None
                        and isinstance(exc.__cause__, _httpx.TransportError)):
                    logger.debug(
                        "Codex Responses pre-stream connect failed (attempt %s/%s); retrying. %s error=%s",
                        attempt + 1, max_stream_retries + 1, agent._client_log_context(), exc,
                    )
                    continue
                _log_failure(exc)
                raise
            if not agent._interrupt_requested:
                _drain_for_finalizer(event_stream)
            if (held := citations.flush()) and _request_is_current() and _writer_is_current():
                agent._fire_stream_delta(held)
            ending = responses_stream_ending(
                final, streamed_chars=sum(len(p) for p in agent._codex_streamed_text_parts))
            if ending.kind in INCOMPLETE_KINDS or ending.kind is StreamEndKind.FAILED:
                logger.warning("Codex Responses stream terminal status=%s "
                               "(incomplete_details=%s, error=%s, streamed_chars=%d). %s",
                               ending.status, final.incomplete_details, final.error,
                               ending.streamed_chars, agent._client_log_context())
            return final
        finally:
            # relay_llm.stream is ManagedLlmStream, whose close() always owns the provider stream; only
            # when construction itself failed (event_stream None) may a raw stream be left to close here.
            if event_stream is None:
                _close_event_stream(writer_token.get("raw_stream"))
            else:
                _close_event_stream(event_stream)


__all__ = [
    "_consume_codex_event_stream",
    "make_codex_app_server_event_bridge",
    "run_codex_app_server_turn",
    "run_codex_stream",
]
