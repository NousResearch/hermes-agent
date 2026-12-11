"""User-facing compaction surfaces: ``hermes.compaction`` records and their Relay marks, the transcript
projection, the ``/context`` breakdown, ``/compress`` feedback, the typed outcome and snapshot builders, and
the agent-init compression notices.

A process that outlived ``hermes update`` may load this beside older modules, so importing it loads only the
standard library: every first-party name is imported inside the function that uses it. Process-wide state
(the publish-warning lock, the stalled-Relay latch, the ``CompressionOutcome`` class callers check with
``isinstance``) is taken over from an earlier copy of the module it moved from.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import logging
import re
import sys
import threading
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING, Any, Callable, Literal, Optional, Protocol, Sequence, assert_never, runtime_checkable,
)

if TYPE_CHECKING:
    from agent import relay_runtime
    from agent.codex_responses_adapter import NativeReplayRoute
    from agent.compaction.facts import CompactionEvent, CompactionOutcome, ContextSnapshot, OutcomeKind
    from agent.compaction.route_plan import RouteCompactionPlan

logger = logging.getLogger(__name__)

_EVENTS_PATHS = ("agent.compaction.compaction_events", "agent.compaction_events")
_FEEDBACK_PATHS = ("agent.compaction.manual_compression_feedback", "agent.manual_compression_feedback")


def _carried(name: str, kind: type, paths: tuple[str, ...]) -> Any:
    """``name`` from the first already-loaded old module that really owns it as a ``kind``, else ``None``.
    ``__dict__.get`` skips an old path's shim that is still executing (present but empty)."""
    for path in paths:
        prior = sys.modules.get(path)
        value = prior.__dict__.get(name) if prior is not None else None
        if isinstance(value, kind):
            return value
    return None


def t(key: str, **values: Any) -> str:
    from agent.i18n import t as translate

    return translate(key, **values)


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _count(payload: dict[str, Any], key: str) -> int:
    """A display payload's integer field; a missing or null one reads ``0``."""
    return int(payload.get(key) or 0)


# --- hermes.compaction records ------------------------------------------------------------------------

# Relay's reserved mark name: it resets the owning agent scope's LLM-history freshness, so it is used only
# for a committed rewrite of what the model will see next. Everything else is an ordinary attempt mark.
COMPACTION_MARK = "compaction"
ATTEMPT_MARK = "compaction.attempt"
COMPACTION_DATA_SCHEMA = {"name": "hermes.compaction", "version": "1"}

# The v1 sets list only values this module emits.
_KINDS = frozenset({"summarize", "prune_tool_results", "provider_native"})
_SCOPES = frozenset({"history", "provider"})
_METHODS = frozenset({
    "llm_summary", "aux_fallback_main", "deterministic_fallback", "deterministic_prune", "provider", "none",
})
_OUTCOMES = frozenset({"committed", "aborted", "failed", "skipped", "blocked"})
# A fully committed split -> its ``(in_place, session_rotated)`` flags; any other status leaves both null.
_COMMIT_MODES = {"in_place_committed": (True, False), "rotated_committed": (False, True)}
_SPLIT_STATUSES = frozenset(_COMMIT_MODES) | {"not_applicable", "failed_not_indexed", "aborted"}
_TOKEN_COUNT_METHODS = frozenset({"estimate_rough"})
# Attempt classes beyond the shared-metrics closed set: guards, Codex route exits, lease races, an engine's
# empty transcript, and summary-model failures.
_EXTRA_FAILURE_CLASSES = frozenset({
    "blocked:cooldown", "blocked:structural_backoff", "blocked:ineffective", "blocked:unknown",
    "codex_auto_native", "codex_auto_off", "codex_no_thread", "codex_compaction_failed", "codex_session_changed",
    "session_ownership_lost", "session_ownership_unreadable", "cooldown_state_unreadable", "empty_transcript",
    "summary_model_benched", "summary_server_failure",
})
# An aborted attempt the compressor ran but deliberately did not commit; other aborts are failures.
_ABORTED_CLASSES = frozenset({"would_grow", "no_progress", "commit_fence_cancelled"})

# Every v1 key, so consumers see a stable shape; unknown values stay null.
_FIELDS = (
    "harness", "kind", "scope", "official", "method", "trigger", "trigger_class", "overflow_reason", "outcome",
    "failure_class", "attempt_id", "session_id", "tokens_before", "tokens_after", "tokens_reclaimed",
    "token_count_method", "messages_before", "messages_after", "items_dropped", "context_limit", "threshold_tokens",
    "protected_head_tokens", "middle_window_tokens", "protected_tail_tokens", "duration_ms",
    "summary_generation_ms", "aux_call_duration_ms", "queue_wait_ms", "commit_ms", "summarizer_provider",
    "summarizer_model", "tool_results_pruned", "reasoning_items_pruned", "summary_input_omitted_chars",
    "compression_count", "in_place", "session_rotated", "split_status", "cache_break", "has_focus_topic",
)
# Integer fields copied as-is from the attempt record (record key -> payload key).
_ATTEMPT_INTS = {
    **{key: key for key in (
        "tokens_before", "tokens_after", "tokens_reclaimed", "messages_before", "messages_after", "items_dropped",
        "protected_head_tokens", "middle_window_tokens", "protected_tail_tokens", "summary_generation_ms",
        "aux_call_duration_ms", "queue_wait_ms", "commit_ms", "tool_results_pruned", "reasoning_items_pruned",
        "summary_input_omitted_chars")},
    "main_context_limit": "context_limit", "effective_threshold": "threshold_tokens", "total_duration_ms": "duration_ms",
}
# ``agent.error_classifier.CONTEXT_PRESSURE_REASON_VALUES`` for a cached copy that predates it (v0.21.6..v0.23.5).
_CONTEXT_PRESSURE_REASON_VALUES = frozenset({"context_overflow", "long_context_tier", "payload_too_large"})

_warned_lock = _carried("_warned_lock", type(threading.Lock()), _EVENTS_PATHS) or threading.Lock()
_warned = _carried("_warned", bool, _EVENTS_PATHS) is True
# Marks are observability: after one stalled publish, stop waiting on Relay for the rest of the process
# so a wedged pipeline costs one bounded timeout, not one per compaction under the compression lease.
_stalled = _carried("_stalled", bool, _EVENTS_PATHS) is True


@functools.cache
def _failure_classes() -> frozenset[str]:
    from hermes_cli.observability.shared_metrics_contract import COMPRESSION_FAILURE_CLASSES

    return COMPRESSION_FAILURE_CLASSES | _EXTRA_FAILURE_CLASSES


@functools.cache
def _trigger_vocabulary() -> tuple[frozenset[str], dict[str, str], frozenset[str], frozenset[str]]:
    """``(triggers, trigger -> class, trigger classes, overflow reasons)``. The overflow reasons are the error-classifier reasons whose recovery compresses with
    ``trigger="overflow"``."""
    from agent import error_classifier
    from agent.compaction.guard import Trigger, TriggerClass, trigger_class

    overflow = error_classifier.__dict__.get("CONTEXT_PRESSURE_REASON_VALUES", _CONTEXT_PRESSURE_REASON_VALUES)
    triggers = frozenset(trigger.value for trigger in Trigger)
    return (triggers, {trigger: trigger_class(trigger).value for trigger in (*triggers, "other")},
            frozenset(kind.value for kind in TriggerClass), frozenset(overflow))


def _closed(value: Any, allowed: frozenset[str], default: str | None = "other") -> str | None:
    if not isinstance(value, str) or not value:
        return None
    return value if value in allowed else default


def failure_class(value: Any) -> str:
    """Closed failure class: ``exception:<Type>`` / ``rollback:<Type>`` keep only the prefix (the type name
    may be a plugin's); a missing class reads ``none``."""
    if isinstance(value, str) and value.startswith(("exception:", "rollback:")):
        value = value.split(":", 1)[0]
    return _closed(value, _failure_classes()) or "none"


def event_name(payload: dict[str, Any]) -> str:
    """``compaction`` only for a committed history or provider rewrite; ``compaction.attempt`` otherwise."""
    return COMPACTION_MARK if payload.get("outcome") == "committed" and payload.get("scope") in _SCOPES else ATTEMPT_MARK


def _payload(**values: Any) -> dict[str, Any]:
    """A v1 record: every key present, every vocabulary field closed over its set."""
    triggers, trigger_classes, trigger_class_values, overflow_reasons = _trigger_vocabulary()
    payload = {**dict.fromkeys(_FIELDS), **values, "harness": "hermes"}
    for key, allowed, missing in (
        ("kind", _KINDS, None), ("scope", _SCOPES, None), ("method", _METHODS, "none"),
        ("trigger", triggers, "unknown"), ("overflow_reason", overflow_reasons, None), ("outcome", _OUTCOMES, "other"),
        ("token_count_method", _TOKEN_COUNT_METHODS, None),
    ):
        payload[key] = _closed(payload[key], allowed) or missing
    payload["trigger_class"] = (_closed(payload["trigger_class"], trigger_class_values, None)
                                or trigger_classes[payload["trigger"]])
    payload["attempt_id"] = payload["attempt_id"] or uuid.uuid4().hex
    payload["session_id"] = payload["session_id"] or ""
    # A provider thread's cache is not Hermes's prompt cache, so only a history record says whether it broke.
    payload["cache_break"] = payload["outcome"] == "committed" if payload["scope"] == "history" else None
    return payload


def _attempt_outcome(record: dict[str, Any], failure: str) -> Any:
    # A split that failed after publishing the compacted history still rewrote what the model sees next: it is
    # a committed compaction whose failure_class records the failure.
    if record.get("history_rewritten") is True:
        return "committed"
    if record.get("commit_status") != "aborted":
        return record.get("commit_status")
    from hermes_cli.observability.shared_metrics_contract import COMPRESSION_SKIP_CLASSES

    if failure in COMPRESSION_SKIP_CLASSES:
        return "skipped"
    return "aborted" if failure in _ABORTED_CLASSES else "failed"


def attempt_payload(record: dict[str, Any], *, compression_count: Any = None) -> dict[str, Any]:
    """Map one attempt telemetry record (the attempt log line's dict) onto the v1 schema."""
    codex = record.get("route") == "codex_app_server"
    failure = failure_class(record.get("failure_class"))
    # ``auto`` is what an unlabelled automatic caller records: the reason is unknown, the class is not.
    auto = record.get("trigger_source") == "auto"
    split_status = _closed(record.get("split_status"), _SPLIT_STATUSES)
    in_place, session_rotated = _COMMIT_MODES.get(split_status or "", (None, None))
    return _payload(
        **{key: _int(record.get(source)) for source, key in _ATTEMPT_INTS.items()},
        **{key: record.get(key) for key in (
            "method", "overflow_reason", "attempt_id", "session_id", "token_count_method")},
        kind="provider_native" if codex else "summarize", scope="provider" if codex else "history", official=True,
        trigger=None if auto else record.get("trigger_source"), trigger_class="auto" if auto else None,
        outcome=_attempt_outcome(record, failure), failure_class=failure,
        summarizer_provider=record.get("aux_provider") or None, summarizer_model=record.get("aux_model") or None,
        compression_count=_int(compression_count),
        split_status=split_status, in_place=in_place, session_rotated=session_rotated,
        has_focus_topic=_bool(record.get("has_focus_topic")),
    )


def prune_payload(
    *, session_id: str, tokens_before: int, tokens_after: int, messages: int, tool_results_pruned: int,
    overflow_reason: str | None = None,
) -> dict[str, Any]:
    """A committed tool-result prune: deterministic, no LLM, message count unchanged. With ``overflow_reason`` it
    is provider-overflow recovery (trigger ``overflow``), else the proactive prune."""
    return _payload(
        kind="prune_tool_results", scope="history", official=False, outcome="committed",
        trigger="overflow" if overflow_reason else "proactive_prune", overflow_reason=overflow_reason,
        method="deterministic_prune", failure_class="none", session_id=session_id, tokens_before=tokens_before,
        tokens_after=tokens_after, tokens_reclaimed=tokens_before - tokens_after, token_count_method="estimate_rough",
        messages_before=messages, messages_after=messages, tool_results_pruned=tool_results_pruned,
    )


def provider_native_payload(*, session_id: str, compression_count: Any = None) -> dict[str, Any]:
    """A compaction the provider ran on its own thread and Hermes only observed."""
    return _payload(
        kind="provider_native", scope="provider", official=False, trigger="provider", outcome="committed",
        method="provider", failure_class="none", session_id=session_id, compression_count=_int(compression_count),
    )


def fire_post_compaction(
    *, session_id: str, old_session_id: str = "", kind: str | None, reason: str | None,
    before_tokens: int | None, after_tokens: int | None, messages_removed: int | None,
) -> None:
    """The ``post_compaction`` plugin hook, gated on a listener. Callbacks are isolated by the dispatcher."""
    from hermes_cli.lifecycle import has_hook, invoke_hook

    if has_hook("post_compaction"):
        invoke_hook(
            "post_compaction", session_id=session_id, old_session_id=old_session_id, kind=kind, reason=reason,
            before_tokens=before_tokens, after_tokens=after_tokens, messages_removed=messages_removed,
        )


# --- Relay fan-out ------------------------------------------------------------------------------------
# Records go out as NeMo Relay marks on the owning session's scope stack: Relay resets LLM-history freshness
# only for the agent scope that owns a ``compaction`` mark, so the next LLM start after a committed rewrite
# records the full history again. Exporters are the user's configuration: a mark adds no outbound path.

if TYPE_CHECKING:
    _RelayTarget = tuple[relay_runtime.RelayRuntime, relay_runtime.RelaySession, Any]


def _turn_target(session_id: str) -> _RelayTarget | None:
    from agent import relay_runtime

    turn = relay_runtime.active_turn(session_id)
    host = turn.lease.live_runtime() if turn is not None else None
    session = turn.lease.session if turn is not None else None
    if turn is None or host is None or session is None:
        return None
    return host, session, turn.handle or session.handle


def _session_target(session_id: str) -> _RelayTarget | None:
    from agent import relay_runtime

    host = relay_runtime.HOST_REGISTRY.for_profile(create=False)
    session = host.get_session(session_id) if isinstance(host, relay_runtime.RelayRuntime) else None
    if not isinstance(host, relay_runtime.RelayRuntime) or session is None or session.handle is None:
        return None
    return host, session, session.handle


def _resolve_target(session_id: str, turn_session_id: str | None = None) -> _RelayTarget | None:
    """``(host, session, parent handle)`` for ``session_id``: its live turn, then its session scope, then the
    live turn of ``turn_session_id``, the session the compacting agent's turn started in.

    A rotating commit moves the agent to a child session that has no Relay scope until the next turn opens
    one, so a later rotation in the same turn is marked on that turn. A turn Relay does not instrument (a
    second concurrent turn on the session, such as a background-review fork) gets nothing: its compaction
    rewrote its own transcript, not the live session's."""
    from agent import relay_runtime

    if not session_id or not relay_runtime.relay_instrumentation_enabled():
        return None
    return (_turn_target(session_id) or _session_target(session_id)
            or (_turn_target(turn_session_id) if turn_session_id else None))


def compaction_target_available(session_id: str, *, turn_session_id: str | None = None) -> bool:
    """Whether a mark for this session has a live Relay scope to receive it."""
    return _resolve_target(session_id, turn_session_id) is not None


def emit_compaction_mark(
    session_id: str, name: str, data: dict[str, Any], *, turn_session_id: str | None = None,
) -> bool:
    """Emit one mark; returns False when no Relay scope owns ``session_id`` (see ``_resolve_target``)."""
    global _stalled
    target = _resolve_target(session_id, turn_session_id)
    if target is None:
        logger.debug("no live Relay session for %s; %s mark not recorded", session_id or "none", name)
    if target is None or _stalled:
        return False
    from agent import relay_runtime

    host, session, handle = target
    try:
        host.run_in_session(
            session, host.relay.scope.event, name, handle=handle, data=data,
            data_schema=dict(COMPACTION_DATA_SCHEMA), metadata=relay_runtime.runtime_metadata(host.runtime_id),
            timeout=relay_runtime.SCOPE_OP_TIMEOUT,
        )
    except TimeoutError:
        _stalled = True
        raise
    return True


def _fire_for(payload: dict[str, Any], live_id: str) -> None:
    """``post_compaction`` for one committed record; a rotating commit moved the transcript to ``live_id``."""
    recorded_id, before, after = payload["session_id"], payload["messages_before"], payload["messages_after"]
    session_id = live_id or recorded_id
    fire_post_compaction(
        session_id=session_id, old_session_id=recorded_id if recorded_id != session_id else "",
        kind=payload["kind"], reason=payload["trigger"], before_tokens=payload["tokens_before"],
        after_tokens=payload["tokens_after"],
        messages_removed=None if before is None or after is None else before - after,
    )


def _publish_failure_level() -> int:
    """WARNING for the process's first publish failure, DEBUG after it."""
    global _warned
    with _warned_lock:
        first, _warned = not _warned, True
    return logging.WARNING if first else logging.DEBUG


def _publish(agent: Any, build: Callable[[str], dict[str, Any]], *, needs_reader: bool = False) -> None:
    """Build one record for *agent*'s session, fire ``post_compaction`` for a committed one, and emit its Relay
    mark. ``needs_reader`` skips a record that is costly to build when neither would receive it. A
    persistence-detached fork (background review) rewrites only its own throwaway transcript and publishes
    nothing. Never raises into compaction."""
    from agent.compaction.host_views import agent_session_id, compaction_config_of, inflight_turn_session_id

    if compaction_config_of(agent).persist_disabled:
        return
    live_id, turn_id = agent_session_id(agent) or "", inflight_turn_session_id(agent)
    try:
        from hermes_cli.lifecycle import has_hook

        relay = not needs_reader or compaction_target_available(live_id, turn_session_id=turn_id)
        hook = has_hook("post_compaction")
        if not (relay or hook):
            return
        payload = build(live_id)
        name = event_name(payload)
        if hook and name == COMPACTION_MARK:
            _fire_for(payload, live_id)
        if relay:
            emit_compaction_mark(payload["session_id"], name, payload, turn_session_id=turn_id)
    except Exception:
        logger.log(_publish_failure_level(), "compaction event publish failed", exc_info=True)


def _engine_count(engine: Any) -> int | None:
    """The engine's committed-compaction count; ``None`` without a ``ContextEngine``."""
    from agent.context_engine.contract import ContextEngine

    return _int(engine.compression_count) if isinstance(engine, ContextEngine) else None


def publish_attempt(agent: Any, record: dict[str, Any]) -> None:
    """Publish one ``compress_context`` attempt record (the attempt telemetry seam calls this)."""
    from agent.compaction.host_views import agent_engine

    _publish(agent, lambda _session_id: attempt_payload(record, compression_count=_engine_count(agent_engine(agent))))


def publish_prune(
    agent: Any, messages: list, pruned: list, tool_results_pruned: int, *, overflow_reason: str | None = None,
) -> None:
    """Publish one committed tool-result prune, measured like the attempt record (rough estimate of the message
    list the model sees next). ``overflow_reason``: the prune answered a provider overflow."""
    from agent.model_metadata import estimate_messages_tokens_rough

    _publish(agent, lambda session_id: prune_payload(
        session_id=session_id, tokens_before=estimate_messages_tokens_rough(messages),
        tokens_after=estimate_messages_tokens_rough(pruned), messages=len(pruned),
        tool_results_pruned=tool_results_pruned, overflow_reason=overflow_reason,
    ), needs_reader=True)


def publish_provider_native(agent: Any) -> None:
    """Publish one provider-native compaction Hermes observed but did not run."""
    from agent.compaction.host_views import agent_engine

    _publish(agent, lambda session_id: provider_native_payload(
        session_id=session_id, compression_count=_engine_count(agent_engine(agent))))


# --- transcript projection ----------------------------------------------------------------------------

def project_compaction_message_for_display(message: dict[str, Any]) -> Optional[dict[str, Any]]:
    """``session_rules.turns.project_compaction_message_for_display``, for callers that reach it here."""
    from session_rules import turns

    return turns.project_compaction_message_for_display(message)


def __getattr__(name: str) -> Any:
    """``_COMPACTION_INTERNAL_FIELDS``, which v0.21.6..v1.1.2 import through the display path (the API server's
    client projection); its owner ``session_rules.turns`` is loaded on first use, not at import."""
    if name == "_COMPACTION_INTERNAL_FIELDS":
        from session_rules.turns import _COMPACTION_INTERNAL_FIELDS

        return _COMPACTION_INTERNAL_FIELDS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_HISTORICAL_ONLY_LINE = "Historical only; newer protected-tail messages after this summary win."
_COMPACTED_COUNT = re.compile(r"The (\d+) compacted message\(s\) remain fully preserved")


def compaction_summary(message: Any) -> Optional[dict[str, Any]]:
    """What a compaction handoff tells a reader: ``{summary, compacted_messages}``, or ``None`` for any
    other message. ``summary`` is the summary as the compressor wrote it, without the model-facing
    preamble and end marker, prior-tail content or live ask merged into the carrier, the lean
    sections and the snapshot's ranking line; ``compacted_messages`` is the count the recovery
    footer names (``None`` when it has none)."""
    from agent.compaction.context_compressor import _LEAN_RECOVERY_HEADING, _LEAN_USER_MESSAGES_HEADING, ContextCompressor
    from session_rules.turns import flatten_message_text, is_compaction_summary_message

    if not is_compaction_summary_message(message):
        return None
    text = ContextCompressor._strip_summary_prefix(flatten_message_text(message.get("content")))
    sections = {}
    # Lean-mode sections written for the model, not for a reader: the compacted turns' user messages
    # quoted again, and the footer naming ``session_search`` (``ContextCompressor._augment_summary_lean``).
    for heading in (_LEAN_USER_MESSAGES_HEADING, _LEAN_RECOVERY_HEADING):
        start = text.find(heading)
        if start >= 0:
            end = text.find("\n## ", start + len(heading))
            sections[heading] = text[start:end if end >= 0 else len(text)]
            text = text[:start] + (text[end + 1:] if end >= 0 else "")
    # The footer's count, never one a quoted user message happens to spell out (the quotes are cut first).
    counts = _COMPACTED_COUNT.findall(sections.get(_LEAN_RECOVERY_HEADING, text))
    text = "\n".join(line for line in text.splitlines() if line.strip() != _HISTORICAL_ONLY_LINE)
    return {"summary": re.sub(r"\n{3,}", "\n\n", text).strip(),
            "compacted_messages": int(counts[-1]) if counts else None}


# --- context breakdown --------------------------------------------------------------------------------

_SKILLS_BLOCK_RE = re.compile(r"<available_skills>.*?</available_skills>", re.DOTALL)
_SUBAGENT_TOOL_NAMES = frozenset({"delegate_task"})
# A category at zero tokens is dropped, which reads as "not configured": true for MCP, memory and skills. It
# stays when zero is a MEASUREMENT of something every session has, so an empty transcript is not mistaken for
# a breakdown that never measured it (#87903).
_ALWAYS_REPORTED = frozenset({"conversation"})
# id -> (dashboard color, /context glyph); declaration order is display order. The label is
# ``gateway.context.category.<id>`` resolved when the payload is built (never at import).
_CATEGORIES = {
    "system_prompt": ("var(--context-usage-system)", "■"),
    "tool_definitions": ("var(--context-usage-tools)", "▣"),
    "rules": ("var(--context-usage-rules)", "▩"),
    "skills": ("var(--context-usage-skills)", "▤"),
    "mcp": ("var(--context-usage-mcp)", "▥"),
    "subagent_definitions": ("var(--context-usage-subagents)", "▦"),
    "memory": ("var(--context-usage-memory)", "▧"),
    "conversation": ("var(--context-usage-conversation)", "▨"),
}
_FREE_GLYPH = "·"
_CONTEXT_SOURCES = frozenset({"local_estimate", "provider_usage", "provider_usage_plus_estimate"})
_GRID_COLUMNS = 20
_GRID_ROWS = 5  # 100 cells → 1 cell per percent of the context window
_DETAILS_TABLE_LIMIT = 15  # display cap only; the underlying data keeps everything


def _chars_to_tokens(text: str) -> int:
    from agent.model_metadata import estimate_tokens_rough
    return estimate_tokens_rough(text)


def _json_tokens(value: Any) -> int:
    return _chars_to_tokens(json.dumps(value, ensure_ascii=False)) if value else 0


def _bytes_to_tokens(size: Optional[int]) -> Optional[int]:
    from agent.model_metadata import CHARS_PER_TOKEN
    return None if size is None else (int(size) + 3) // CHARS_PER_TOKEN


def _skills_block(stable: str) -> str:
    """The live ``<available_skills>`` block inside the stable tier, or ''."""
    m = _SKILLS_BLOCK_RE.search(stable)
    return m.group(0) if m else ""


def _tool_category(tool: Any) -> str:
    fn = tool.get("function") if isinstance(tool, dict) else None
    name = str((fn if isinstance(fn, dict) else tool).get("name") or "")
    if name.startswith("mcp_"):
        return "mcp"
    return "subagent_definitions" if name in _SUBAGENT_TOOL_NAMES else "tool_definitions"


def _memory_blocks(agent: Any) -> tuple[str, str]:
    from agent.compaction.host_views import compaction_config_of, memory_store

    config, store = compaction_config_of(agent), memory_store(agent)
    blocks = {"memory": "", "user": ""}
    enabled = {"memory": config.memory_enabled, "user": config.user_profile_enabled} if store is not None else {}
    with suppress(Exception):
        for name in (name for name, on in enabled.items() if on):
            blocks[name] = store.format_for_system_prompt(name) or ""
    return blocks["memory"], blocks["user"]


def _strip_blocks(text: str, *blocks: str) -> str:
    for block in filter(None, blocks):
        text = text.replace(block, "")
    return text.strip()


def _join(*parts: str) -> str:
    return "\n\n".join(filter(None, parts)).strip()


def _glyph(cat: dict[str, Any]) -> str:
    return _CATEGORIES.get(str(cat.get("id") or ""), (None, "▪"))[1]


def context_display_source(compressor: Any) -> str:
    """Distinguish the built-in preflight display seed from a provider reading.

    Engines without the built-in real-usage ledger own their occupancy figure.
    A seed never updates that ledger, even if its number later matches real usage."""
    from agent.compaction.host_views import last_real_prompt_tokens
    from agent.context_engine.contract import ContextEngine

    real = last_real_prompt_tokens(compressor)
    shown = (_int(compressor.last_prompt_tokens) or 0) if isinstance(compressor, ContextEngine) else 0
    return "local_estimate" if real is not None and shown > 0 and shown != real else "provider_usage"


def display_prompt_tokens(compressor: Any) -> int:
    """A checkpoint-producing response priced the old prompt. Keep that ledger out of current occupancy."""
    from agent.context_engine.contract import ContextEngine

    if not isinstance(compressor, ContextEngine) or compressor.awaiting_real_usage_after_compression is True:
        return 0
    return max(0, _int(compressor.last_prompt_tokens) or 0)


def context_usage_fields(compressor: Any) -> dict[str, Any]:
    """Current occupancy only; lifetime throughput is never a context fallback."""
    snapshot = engine_snapshot(compressor)
    return snapshot.usage_fields() if snapshot is not None else {}


def _replayed(messages: list[dict], replay: Optional[NativeReplayRoute]) -> list[dict]:
    """*messages* as this route would replay them: a checkpoint on disk need not survive the current request's
    issuer and model checks. For the estimate only: a usage anchor must still match the original prefix."""
    from agent.codex_responses_adapter import native_responses_replay_items
    from session_rules.checkpoints import has_compaction_checkpoint

    if not replay or not any(has_compaction_checkpoint(m.get("codex_reasoning_items")) for m in messages):
        return messages
    items = native_responses_replay_items(replay, messages)
    return items if items is not None and has_compaction_checkpoint(items) else messages


def _categories(system_prompt: str, skills: str, tools: Sequence[dict], messages: list[dict],
                *, replay: Optional[NativeReplayRoute], rules: str = "", memory: str = "") -> dict[str, Any]:
    """The category list in display order and its estimated total."""
    from agent.model_metadata import estimate_messages_tokens_rough

    schemas: dict[str, list[dict]] = {"tool_definitions": [], "mcp": [], "subagent_definitions": []}
    for tool in tools:
        schemas[_tool_category(tool)].append(tool)
    texts = {"system_prompt": system_prompt, "rules": rules, "skills": skills, "memory": memory}
    tokens = {
        **{category: _chars_to_tokens(text) for category, text in texts.items()},
        **{category: _json_tokens(group) for category, group in schemas.items()},
        "conversation": estimate_messages_tokens_rough(_replayed(messages, replay)),
    }
    return {
        "categories": [
            {"color": color, "id": category, "label": t(f"gateway.context.category.{category}"), "tokens": tokens[category]}
            for category, (color, _) in _CATEGORIES.items()
            if tokens[category] > 0 or category in _ALWAYS_REPORTED
        ],
        "estimated_total": sum(tokens.values()),
    }


def stored_context_breakdown(system_prompt: str, tools: Sequence[dict], messages: list[dict], *,
                             replay: Optional[NativeReplayRoute] = None) -> dict[str, Any]:
    """Categories and estimated total from a frozen system prompt and tool schemas, without an agent. Only an
    agent re-renders the prompt's tiers apart, so ``rules`` and ``memory`` count inside ``system_prompt``."""
    skills_index = _skills_block(system_prompt)
    return _categories(_strip_blocks(system_prompt, skills_index), skills_index, tools, messages, replay=replay)


def sent_system_prompt(agent: Any) -> str:
    """The system text a resident agent sends: its cached prompt plus the ephemeral tier (personality,
    ``agent.system_prompt``, launch-time skills), joined as ``turn_context`` joins them per request.
    '' until the agent has built its prompt (its first turn)."""
    cached = getattr(agent, "_cached_system_prompt", None) or ""
    ephemeral = getattr(agent, "ephemeral_system_prompt", None) or ""
    return (cached + "\n\n" + ephemeral).strip() if cached and ephemeral else cached


def context_prelude(system_prompt: Optional[str], tools: Sequence[dict], *, source: str) -> dict[str, Any]:
    """What the model receives ahead of the conversation (``session.context_inspect``): the system
    prompt text as sent and one row per tool definition, each with its chars/4 estimate. *source* is
    ``live`` (the resident agent's cached prompt), ``stored`` (the session row's frozen prompt and
    tools pin) or ``none`` (no prompt built yet)."""
    rows = []
    for tool in tools or ():
        fn = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            rows.append({"name": str(fn["name"]), "description": str(fn.get("description") or ""),
                         "parameters": fn.get("parameters"), "tokens": _json_tokens(tool)})
    text = system_prompt or ""
    return {"source": source, "system_prompt": text, "system_prompt_tokens": _chars_to_tokens(text) if text else 0,
            "tools": rows}


def breakdown_replay_route(agent: Any) -> Optional[NativeReplayRoute]:
    """Resolve the wire model without refreshing the account catalog for a status read."""
    from agent.codex_responses_adapter import native_replay_route
    from agent.model_metadata_http import offline
    with offline():
        return native_replay_route(agent)


def compute_session_context_breakdown(agent: Any, messages: Optional[list[dict]] = None) -> dict[str, Any]:
    """Return a Cursor-style context usage breakdown for one live agent."""
    return live_context_breakdown(agent, messages or [], replay=breakdown_replay_route(agent))


def _live_meter(agent: Any, messages: list[dict], estimated_total: int) -> ContextSnapshot:
    """The occupancy ``/context`` draws. A usage anchor (provider-exact tokens of a response + the delta
    appended since) beats the engine's last reading (lags), which beats the heuristic. The turn-base anchor
    comes first: on reasoning models later same-turn responses inflate prompt_tokens with replayed thinking
    that evaporates at the turn boundary, so anchoring on the LAST response makes the meter sawtooth."""
    from agent.compaction import host_views
    from agent.compaction.context_accounting import anchored_reading
    from agent.compaction.facts import ContextSnapshot

    engine = host_views.agent_engine(agent)
    snapshot = context_snapshot(agent, compressor=engine) if engine is not None else None
    if snapshot is None:
        snapshot = ContextSnapshot(0, 0, 0, 0.0, 0, "")
    used, source = (
        anchored_reading(messages, host_views.turn_base_usage_anchor(agent), charge_stale_thinking=False)
        or anchored_reading(messages, host_views.usage_anchor(agent))
        or ((snapshot.prompt_tokens, snapshot.source) if snapshot.prompt_tokens > 0 else (estimated_total, "local_estimate")))
    return dataclasses.replace(snapshot, prompt_tokens=max(0, used), source=source, awaiting_real_usage=False)


def live_context_breakdown(agent: Any, messages: list[dict], *, replay: Optional[NativeReplayRoute]) -> dict[str, Any]:
    """Measure the live prompt with the replay decision used to key this snapshot."""
    from agent.compaction.host_views import agent_model, agent_tools
    from agent.prompt_cache_clock import cache_window_payload
    from agent.prompt_cache_lifecycle.miss import miss_payload
    from agent.system_prompt import build_system_prompt_parts

    parts = build_system_prompt_parts(agent)
    stable, volatile, rules = (parts.get(tier) or "" for tier in ("stable", "volatile", "context"))
    skills_index = _skills_block(stable)
    # Only what the prompt shows: a chat with --ignore-rules has a store but no blocks.
    memory = [block for block in _memory_blocks(agent) if block in volatile]
    system_prompt = _join(_strip_blocks(stable, skills_index), _strip_blocks(volatile, *memory))
    breakdown = _categories(system_prompt, skills_index, agent_tools(agent), messages, replay=replay, rules=rules,
                            memory=_join(*memory))
    meter = _live_meter(agent, messages, breakdown["estimated_total"])
    return {
        **breakdown,
        "context_max": meter.context_window,
        "context_percent": meter.percent,
        "context_used": meter.used_tokens,
        "context_source": meter.source,
        "context_estimated": meter.estimated,
        "model": agent_model(agent),
        "prompt_cache": cache_window_payload(agent),
        "prompt_cache_miss": miss_payload(agent),
    }


def compute_context_details(agent: Any) -> dict[str, Any]:
    """Expanded per-skill / per-toolset cost listing for ``/context all``.

    Reuses the ``hermes prompt-size`` attribution (index-line bytes from the
    live skills block; schema bytes via the registry's tool→toolset map)."""
    from agent.compaction.host_views import agent_tools
    from agent.system_prompt import build_system_prompt_parts
    from hermes_cli.prompt_size import _compute_skills_breakdown, _compute_toolsets_breakdown

    skills_block = _skills_block(build_system_prompt_parts(agent).get("stable") or "")
    tools = agent_tools(agent)
    return {
        "skills": [
            {"name": entry.get("name", ""), "index_tokens": _bytes_to_tokens(entry.get("index_line_bytes")) or 0,
             "skill_md_tokens": _bytes_to_tokens(entry.get("skill_md_bytes"))}
            for entry in (_compute_skills_breakdown(skills_block) if skills_block else [])
        ],
        "toolsets": [
            {"toolset": group.get("toolset", ""), "tool_count": _count(group, "tool_count"),
             "schema_tokens": _bytes_to_tokens(group.get("json_bytes")) or 0}
            for group in (_compute_toolsets_breakdown(tools) if tools else [])
        ],
    }


# ── /context rendering (CLI + gateway) ──────────────────────────────────────
# Pure text renderers over the payload above. The gateway skips the glyph grid
# (monospace is not guaranteed on messaging platforms).


def render_context_grid(payload: dict[str, Any]) -> list[str]:
    """Glyph grid: 100 cells, one per percent of the context window; categories
    fill in declaration order, the remainder is free space."""
    context_max, total_cells = _count(payload, "context_max"), _GRID_COLUMNS * _GRID_ROWS
    cells: list[str] = []
    for cat in (payload.get("categories") or []) if context_max > 0 else []:
        tokens = _count(cat, "tokens")
        # never render a nonzero category as invisible
        cells.extend([_glyph(cat)] * (round(tokens / context_max * total_cells) or int(tokens > 0)))
    cells = [*cells, *[_FREE_GLYPH] * total_cells][:total_cells]
    return [" ".join(cells[start:start + _GRID_COLUMNS]) for start in range(0, total_cells, _GRID_COLUMNS)]


def _category_cells(cat: dict[str, Any]) -> tuple[str, str, int]:
    return _glyph(cat), str(cat.get("label") or cat.get("id") or ""), _count(cat, "tokens")


def render_context_category_lines(payload: dict[str, Any]) -> list[str]:
    """Render the 'Estimated usage by category' table as plain-text lines."""
    categories = payload.get("categories") or []
    if not categories:
        return [t("gateway.context.category_header"), t("gateway.context.no_data_yet")]
    context_max, estimated_total = _count(payload, "context_max"), _count(payload, "estimated_total")
    denom, free_label = context_max or estimated_total, t("gateway.context.free_space")
    width = max(len(free_label), *(len(str(cat.get("label") or "")) for cat in categories))
    rows = [*map(_category_cells, categories)]
    if context_max > 0:
        rows.append((_FREE_GLYPH, free_label, max(0, context_max - estimated_total)))
    return [t("gateway.context.category_header"), *(
        t("gateway.context.category_row", glyph=glyph, label=f"{label:<{width}}", tokens=f"{tokens:>9,}",
          pct=f"{tokens / denom * 100 if denom else 0.0:>5.1f}")
        for glyph, label, tokens in rows)]


def _toolset_row(group: dict[str, Any]) -> str:
    return t("gateway.context.toolset_row", toolset=f"{group['toolset']:<24}", count=f"{group['tool_count']:>3}",
             tokens=f"{group['schema_tokens']:>8,}")


def _skill_row(entry: dict[str, Any]) -> str:
    name, md = str(entry.get("name") or ""), entry.get("skill_md_tokens")
    name = name if len(name) <= 28 else name[:27] + "…"
    return t("gateway.context.skill_row", name=f"{name:<28}", index_tokens=f"{entry['index_tokens']:>6,}",
             md_tokens=f"~{md:>8,}" if md is not None else f"{t('gateway.context.not_available'):>8}")


def render_context_details_lines(details: dict[str, Any]) -> list[str]:
    """Render the expanded ``/context all`` per-skill / per-toolset tables, display-capped and blank-separated."""
    lines: list[str] = []
    for title, key, fmt in (("gateway.context.toolsets_title", "toolsets", _toolset_row),
                            ("gateway.context.skills_title", "skills", _skill_row)):
        rows = details.get(key) or []
        if rows:
            lines += [*([""] if lines else []), t(title), *map(fmt, rows[:_DETAILS_TABLE_LIMIT])]
        if len(rows) > _DETAILS_TABLE_LIMIT:
            lines.append(t("gateway.context.and_more", count=len(rows) - _DETAILS_TABLE_LIMIT))
    return lines


def _window_lines(payload: dict[str, Any]) -> list[str]:
    context_max, source = _count(payload, "context_max"), payload.get("context_source")
    if context_max <= 0:
        return []
    lines = ["", t("gateway.context.window_line", mark="~" if payload.get("context_estimated") else "",
                   used=f"{_count(payload, 'context_used'):,}", max=f"{context_max:,}",
                   pct=_count(payload, "context_percent"))]
    if source:
        label = t(f"gateway.context.source.{source}") if source in _CONTEXT_SOURCES else source
        lines.append(t("gateway.context.source_line", source=label))
    return lines


def render_context_breakdown_lines(
    payload: dict[str, Any], *, details: Optional[dict[str, Any]] = None, grid: bool = True,
) -> list[str]:
    """Full /context view. ``grid`` prepends the glyph grid (CLI; the gateway
    keeps its own gauge); ``details`` appends the expanded listings."""
    from agent.prompt_cache_clock import render_prompt_cache_line
    from agent.prompt_cache_lifecycle.miss import render_miss_line

    cache_lines = (render_prompt_cache_line(payload.get("prompt_cache")),
                   render_miss_line(payload.get("prompt_cache_miss")))
    tail = [t("gateway.context.hint_all")] if details is None else render_context_details_lines(details)
    return [
        *([*render_context_grid(payload), ""] if grid else []), *render_context_category_lines(payload),
        *_window_lines(payload), *filter(None, cache_lines), *(["", *tail] if tail else []),
    ]


# --- manual compression feedback ----------------------------------------------------------------------

_AttemptStatus = Literal["unchanged", "commit_failed", "committed"]


@dataclass(frozen=True)
class CompressionOutcome:
    """What one attempt left in the chat, for the caller that reports it. ``compress_context`` keeps the latest on
    ``agent._last_compression_outcome`` (``None`` until an attempt reaches the summary phase): the returned list
    cannot tell, since a rotation may have swapped in a longer stored history, and the compressor's own fallback
    fields are cleared by the commit's session-end reset."""

    status: _AttemptStatus
    fallback_used: bool = False
    dropped_count: Any = None
    failure_reason: Any = None
    saved_not_adopted: bool = False

    @classmethod
    def committed(cls, compressor: Any) -> CompressionOutcome:
        """The report of *compressor*'s candidate, read before the commit resets it."""
        facts = engine_outcome(compressor, committed=True)
        return cls("committed", facts.fallback_used, facts.dropped_count, facts.failure_text)


# A process that outlived the update may still hold outcomes built from its earlier class (v1.1.0 onward).
CompressionOutcome = _carried("CompressionOutcome", type, _FEEDBACK_PATHS) or CompressionOutcome


def describe_compression_lock_skip(lock_signal: Any) -> str:
    """User-facing text for a manual /compress skipped by the compression lock.

    ``lock_signal`` is a holder string when another compressor CONFIRMED holds the lock, else ``True``/``None``.
    A failed acquire is NOT proof another compression is running (``try_acquire_compression_lock`` swallows
    ``sqlite3.Error``), so the two cases are worded differently."""
    if _str(lock_signal):
        return (
            f"⏳ Compression already in progress for this session "
            f"(holder: {lock_signal}). Please wait for it to finish."
        )
    return (
        "⏳ Compression skipped: could not acquire this session's compression lock. Another compression may "
        "still be running, or the lock check failed — try again shortly."
    )


DATA_POLICY_COMPRESSION_NOTE = (
    "The compression model may train on your data, and this chat holds a connected-app result, so "
    "nothing was summarized. Set a no-training model for compression (auxiliary.compression.model), "
    "or start a new chat with /new."
)


def summary_blocked_by_data_policy(failure_reason: Any) -> bool:
    """``ContextCompressor._on_summary_failure`` leads the stored error with the classifier's code, so the
    220-character cap on that text cannot cut the code off."""
    return isinstance(failure_reason, str) and "data_policy_denied" in failure_reason


def compression_aborted_warning(summary_error: Any) -> str:
    if summary_blocked_by_data_policy(summary_error):
        return f"⚠ Compression skipped. {DATA_POLICY_COMPRESSION_NOTE} No messages were dropped."
    return (
        f"⚠ Compression aborted: {summary_error or 'unknown error'}. "
        "No messages were dropped — conversation continues unchanged. "
        "Run /compress to retry, or /new to start a fresh session."
    )


_Verdict = Literal["commit_failed", "refused", "blocked", "aborted", "saved_only", "fallback", "noop", "compressed"]


@dataclass(frozen=True, slots=True)
class _ManualAttempt:
    """What one manual compression did to this session, with counts and rough request sizes on either side."""

    before: int
    after: int
    before_tokens: int
    after_tokens: int
    commit_failed: bool
    refused: bool
    aborted: bool
    saved_only: bool  # the open session changed meanwhile and kept its own history
    noop: bool
    fallback_used: bool
    dropped: int | None
    failure: str | None

    @property
    def blocked(self) -> bool:
        return self.aborted and summary_blocked_by_data_policy(self.failure)

    @property
    def verdict(self) -> _Verdict:
        ranked: tuple[tuple[bool, _Verdict], ...] = (
            (self.commit_failed, "commit_failed"), (self.refused, "refused"), (self.blocked, "blocked"),
            (self.aborted, "aborted"), (self.saved_only, "saved_only"), (self.fallback_used, "fallback"),
            (self.noop, "noop"))
        return next((verdict for holds, verdict in ranked if holds), "compressed")

    @property
    def size_line(self) -> str:
        size = f"~{self.before_tokens:,} → ~{self.after_tokens:,} tokens"
        if self.saved_only:  # compression did not change what this session sends
            size = f"~{self.after_tokens:,} tokens (unchanged)"
        elif self.refused or (self.noop and self.after_tokens == self.before_tokens):
            size = f"~{self.before_tokens:,} tokens (unchanged)"
        return f"Approx request size: {size}"


def _feedback(attempt: _ManualAttempt) -> tuple[str, str | None]:
    """``(headline, note)`` for an attempt's verdict."""
    before, after, verdict = attempt.before, attempt.after, attempt.verdict
    match verdict:
        case "commit_failed":
            # A rollback restores a store other surfaces may have grown meanwhile; the attempt knows only its snapshot.
            return "Compression failed: no messages were removed", "The compressed history could not be saved."
        case "refused":
            return (f"Compression refused (summary would grow the conversation): {before} messages preserved",
                    "The generated summary was larger than what it would replace; no messages were removed.")
        case "blocked":
            return f"Compression skipped: {before} messages preserved", DATA_POLICY_COMPRESSION_NOTE
        case "aborted":
            return (f"Compression aborted: {before} messages preserved",
                    "Summary generation failed; no messages were removed.")
        case "saved_only":
            limited = "Summary generation failed; Hermes saved limited fallback context. " if attempt.fallback_used else ""
            return "Compressed and saved", (
                f"{limited}This chat changed during compression, so the open session kept its {after} messages.")
        case "fallback":
            removed = attempt.dropped if attempt.dropped is not None else max(before - after, 0)
            return (f"Compressed with fallback: {before} → {after} messages",
                    f"Summary generation failed; Hermes used limited fallback context and removed {removed} message(s).")
        case "noop":
            return f"No changes from compression: {before} messages", None
        case "compressed":
            denser = after < before and attempt.after_tokens > attempt.before_tokens
            return f"Compressed: {before} → {after} messages", (
                "Note: fewer messages can still raise this estimate when "
                "compression rewrites the transcript into denser summaries.") if denser else None
        case _:
            assert_never(verdict)


def _adopted_summary(facts: CompactionOutcome, report: CompressionOutcome | None) -> tuple[bool, Any, Any]:
    """``(fallback used, rows it dropped, failure)`` as the session's report states them; without a report the
    engine's record decides."""
    if report is None:
        return facts.fallback_used, facts.dropped_count, facts.failure_text
    status: _AttemptStatus = report.status
    match status:
        case "committed":
            return report.fallback_used, report.dropped_count, report.failure_reason
        case "unchanged":  # a discarded candidate's fallback was never used
            return False, None, facts.failure_text
        case "commit_failed":  # nothing the summary did was kept, and the store's error is in the log
            return False, None, None
        case _:
            assert_never(status)


def summarize_manual_compression(
    before_messages: Sequence[dict[str, Any]], after_messages: Sequence[dict[str, Any]],
    before_tokens: int, after_tokens: int, *, compression_state: Any = None, outcome: Any = None,
) -> dict[str, Any]:
    """Consistent user-facing feedback (headline, token line, optional note) for manual compression.
    ``outcome`` is the agent's ``_last_compression_outcome``; without one the message lists decide.
    ``compression_state`` is the attempt's ``CompactionOutcome`` (``engine_outcome``); an engine passed by
    an older caller is read through the same builder."""
    from agent.compaction.facts import CompactionOutcome
    from agent.redact import redact_sensitive_text

    facts = compression_state if isinstance(compression_state, CompactionOutcome) else engine_outcome(compression_state)
    report = outcome if isinstance(outcome, CompressionOutcome) else None  # else none recorded, or a mock's attribute
    if report is not None and report.status != "committed":  # the history the session now holds is preserved
        before_messages, before_tokens = after_messages, after_tokens
    fallback_used, dropped, failure = _adopted_summary(facts, report)
    commit_failed = report is not None and report.status == "commit_failed"
    saved_only = report is not None and report.saved_not_adopted
    attempt = _ManualAttempt(
        before=len(before_messages), after=len(after_messages), before_tokens=before_tokens, after_tokens=after_tokens,
        commit_failed=commit_failed, refused=facts.refused_would_grow, aborted=commit_failed or facts.aborted,
        saved_only=saved_only, noop=not saved_only and list(after_messages) == list(before_messages),
        fallback_used=fallback_used, dropped=_int(dropped), failure=_str(failure))
    headline, note = _feedback(attempt)
    if attempt.failure and attempt.verdict != "blocked" and (attempt.aborted or fallback_used):
        # Crosses a user-facing UI boundary: never let a disabled global redaction
        # preference expose credentials embedded in provider exception text.
        note = f"{note} Reason: {redact_sensitive_text(attempt.failure.strip(), force=True)}"
    return {
        "noop": attempt.noop, "aborted": attempt.aborted, "commit_failed": commit_failed,
        "blocked_by_data_policy": attempt.blocked, "refused_would_grow": attempt.refused,
        "fallback_used": fallback_used, "headline": headline, "token_line": attempt.size_line, "note": note,
    }


# --- typed downstream facts ---------------------------------------------------------------------------
# Surfaces format ``agent.compaction.facts`` values built here from the records above, never raw record keys
# or status wording. A guard refusal waits for a later turn and an abort is a candidate the compressor chose
# not to commit: neither is an error.

_OUTCOME_KIND_BY_RECORD: dict[Any, OutcomeKind] = {
    "committed": "committed", "blocked": "deferred", "skipped": "skipped", "aborted": "skipped",
}
# Failure classes a retry of the same request cannot fix, and what to do instead: the session is still usable.
_FATAL_ADVICE = {
    "summary_auth_failure": "Check the summary model's credentials, permissions and quota, then retry with /compress.",
    "empty_transcript": "You can continue this conversation unchanged.",
}


def compaction_outcome_notice(outcome: CompactionOutcome) -> str:
    """The one-line notice for ``outcome``, formatted from its live fields (the only notice source). Only a
    ``failed_*`` outcome is framed as a failure; a token range appears only when both counts were measured."""
    reason = f" ({outcome.reason})" if outcome.reason else ""
    failed = f"⚠ Compression failed{reason}. No messages were dropped."
    match outcome.kind:
        case "committed":
            if outcome.before_tokens is None or outcome.after_tokens is None:
                return f"Compressed{reason}."
            return f"Compressed{reason}: ~{outcome.before_tokens:,} → ~{outcome.after_tokens:,} tokens"
        case "deferred":
            return f"Compression deferred{reason}: the conversation continues unchanged."
        case "skipped":
            return f"Compression skipped{reason}: no messages were removed."
        case "failed_transient":
            return f"{failed} Run /compress to retry."
        case "failed_fatal":
            return f"{failed} {_FATAL_ADVICE.get(outcome.reason, 'Run /new to start a fresh session.')}"
        case _:
            assert_never(outcome.kind)


def compaction_outcome(payload: dict[str, Any]) -> CompactionOutcome:
    """The typed outcome of one ``hermes.compaction`` record (``attempt_payload`` and siblings). A count the
    record does not carry stays ``None``; a committed record is labelled by its trigger, else (an unlabelled
    automatic attempt) its trigger class."""
    from agent.compaction.facts import CompactionOutcome

    def label(key: str, unset: str) -> str:
        value = payload.get(key)
        return value if isinstance(value, str) and value != unset else ""

    failure = label("failure_class", unset="none")
    kind = _OUTCOME_KIND_BY_RECORD.get(payload.get("outcome")) or (
        "failed_fatal" if failure in _FATAL_ADVICE else "failed_transient")
    return CompactionOutcome.of(
        kind, reason=label("trigger", "unknown") or label("trigger_class", "unknown") if kind == "committed" else failure,
        before_tokens=_int(payload.get("tokens_before")), after_tokens=_int(payload.get("tokens_after")),
        compression_count=_int(payload.get("compression_count")),
    )


def compaction_event(outcome: CompactionOutcome, *, mode: str, timestamp: float) -> CompactionEvent:
    """The terminal lifecycle edge that reports ``outcome``."""
    from agent.compaction.facts import CompactionEvent

    return CompactionEvent(outcome.event_kind, mode, outcome.reason, outcome.before_tokens, outcome.after_tokens,
                           timestamp)


@runtime_checkable
class SnapshotSource(Protocol):
    """An engine stand-in that already knows its occupancy (the remote viewer's mirror of the gateway's
    usage frames) publishes the snapshot instead of the ledger fields a ``ContextEngine`` keeps."""

    def context_snapshot(self) -> ContextSnapshot: ...


def engine_outcome(engine: Any, *, committed: bool = False,
                   tokens: tuple[int, int] | None = None) -> CompactionOutcome:
    """The ``CompactionOutcome`` the engine's last attempt left: the built-in compressor's per-attempt record,
    read before a commit resets it. A plugin engine keeps no such record, so only its count is known.
    ``committed`` is the caller's verdict that this attempt was adopted; an abort or a refusal is never
    committed. ``tokens`` (before, after) is recorded on a committed outcome only: an uncommitted attempt
    moved nothing.

    A feasibility skip chose the static fallback on purpose, so it is not reported as a failed summary."""
    from agent.compaction.context_compressor import ContextCompressor
    from agent.compaction.facts import CompactionOutcome

    count = _engine_count(engine)
    if not isinstance(engine, ContextCompressor):
        before, after = tokens if committed and tokens is not None else (None, None)
        return CompactionOutcome.of("committed" if committed else "skipped", compression_count=count,
                                    before_tokens=before, after_tokens=after)
    aborted, refused = engine._last_compress_aborted is True, engine._last_compress_refused_would_grow is True
    adopted = committed and not (aborted or refused)
    before, after = tokens if adopted and tokens is not None else (None, None)
    return CompactionOutcome.of(
        "committed" if adopted else "skipped", compression_count=count, before_tokens=before, after_tokens=after,
        reason="refused_would_grow" if refused else "aborted" if aborted else "",
        fallback_used=engine._last_summary_fallback_used is True and engine._last_feasibility_skip is not True,
        dropped_count=_int(engine._last_summary_dropped_count), aborted=aborted, refused_would_grow=refused,
        aux_fallback_model=_str(engine._last_aux_model_failure_model),
        aux_fallback_error=_str(engine._last_aux_model_failure_error), failure_text=_str(engine._last_summary_error))


def engine_snapshot(engine: Any, *, plan: RouteCompactionPlan | None = None) -> ContextSnapshot | None:
    """The occupancy reading of *engine* against *plan* (resolved from the engine alone when omitted);
    ``None`` for an object that is neither a ``ContextEngine`` nor a ``SnapshotSource``."""
    from agent.compaction.facts import ContextSnapshot
    from agent.compaction.host_views import last_savings_pct
    from agent.compaction.route_plan import route_plan_for_agent
    from agent.context_engine.contract import ContextEngine

    if isinstance(engine, SnapshotSource):
        return engine.context_snapshot()
    if not isinstance(engine, ContextEngine):
        return None
    plan = plan if plan is not None else route_plan_for_agent(None, compressor=engine)
    used = display_prompt_tokens(engine)
    # Sampled once, after the token read: a checkpoint landing between the two reads hides the figure
    # it just made stale instead of building a snapshot that holds both.
    awaiting = engine.awaiting_real_usage_after_compression is True
    used, window, count = 0 if awaiting else used, max(0, plan.context_window), _engine_count(engine) or 0
    return ContextSnapshot(
        prompt_tokens=used, context_window=window, threshold_tokens=plan.threshold_tokens,
        usage_ratio=used / window if window else 0.0, compression_count=count, strategy=plan.strategy,
        source=context_display_source(engine) if used else "provider_usage", awaiting_real_usage=awaiting,
        threshold_percent=plan.threshold_percent, last_savings_pct=last_savings_pct(engine) if count else None,
    )


def context_snapshot(agent: Any, *, compressor: Any = None) -> ContextSnapshot | None:
    """The single meter builder: *agent*'s live engine (or *compressor*) read against the route plan the
    turn runtime compacts by, so every surface shows the same window, trigger and occupancy, and none shows
    a pre-compaction figure after a compaction. ``None`` without an engine."""
    from agent.compaction.host_views import agent_engine
    from agent.compaction.route_plan import route_plan_for_agent
    from agent.context_engine.contract import ContextEngine

    engine = compressor if compressor is not None else agent_engine(agent)
    planned = isinstance(engine, ContextEngine) and not isinstance(engine, SnapshotSource)
    return engine_snapshot(engine, plan=route_plan_for_agent(agent, compressor=engine) if planned else None)


def _ran_natively(engine: Any, count_before: int | None) -> bool:
    """Whether the engine's compaction count advanced past *count_before*."""
    count = _engine_count(engine)
    return count is not None and count_before is not None and count > count_before


def manual_compress_outcome(summary: dict[str, Any], engine: Any = None, *, count_before: int | None = None,
                            tokens: tuple[int, int] | None = None) -> CompactionOutcome:
    """The outcome a manual ``/compress`` closes with, from its ``summarize_manual_compression`` *summary* and,
    in process, the *engine*'s attempt record.

    A rolled-back save is a failure on every path, before abort and no-op handling. A provider-side
    (native) compaction leaves the local transcript as it was but advances the engine's count: it is
    committed, without quoting the unchanged local estimate as savings. *tokens* (before, after) is
    recorded on a committed local compaction only."""
    from agent.compaction.facts import CompactionOutcome

    if summary.get("commit_failed") is True:
        return CompactionOutcome.of("failed_transient", reason="could not save history")
    aborted, noop = summary.get("aborted") is True, summary.get("noop") is True
    if engine is not None:
        native = noop and not aborted and _ran_natively(engine, count_before)
        return engine_outcome(engine, committed=native or not (aborted or noop), tokens=None if native else tokens)
    # A compute host's reply: only its summary is known here.
    if aborted:
        return CompactionOutcome.of("skipped", reason="aborted", aborted=True)
    if noop:
        return CompactionOutcome.of("skipped")
    before, after = tokens or (None, None)
    return CompactionOutcome.of("committed", before_tokens=before, after_tokens=after)


def manual_compacting_status(message_count: int, *, timestamp: float) -> dict[str, str]:
    """The ``status.update`` a manual ``/compress`` sends while it runs: the lifecycle's ``compacting``
    edge, so viewers clear it on the same ``compacted`` edge automatic compaction closes with."""
    from agent.compaction.facts import CompactionEvent

    event = CompactionEvent("compacting", "manual", "", None, None, timestamp)
    return event.status_update(f"⠋ compressing {message_count} messages…")


def manual_compaction_done_status(outcome: CompactionOutcome, *, timestamp: float) -> dict[str, str]:
    """The terminal ``status.update`` for a manual ``/compress``: the outcome's edge and its notice."""
    return compaction_event(outcome, mode="manual", timestamp=timestamp).status_update(
        compaction_outcome_notice(outcome))


# Set on the session record while a pinned manual ``/compress`` owns its status edges (``ManualCompactionEdges``).
MANUAL_EDGES_OWNER_KEY = "manual_compaction_edges_pinned"


class ManualCompactionEdges:
    """The manual ``/compress`` status edges around a run: ``compacting`` on entry (runs of 4+ messages),
    then exactly one terminal edge for ``outcome`` on exit — success, no-op or raise. The caller sets
    ``outcome`` as it learns it; an unset one closes as a transient failure. ``emit`` receives each edge's whole
    ``status.update`` payload.

    ``owner`` (the session record) carries ``MANUAL_EDGES_OWNER_KEY`` while pinned edges are open, so the host drops
    the engine's own untyped ``compacted`` callback: a forced terminal (a rejected attempt) would otherwise reach a
    viewer before the typed closing edge and settle the ``/compress`` as a success."""

    def __init__(self, emit: Callable[[dict[str, str]], Any], message_count: int,
                 owner: dict[str, Any] | None = None) -> None:
        from agent.compaction.facts import CompactionOutcome

        self.emit, self.count, self.pinned = emit, message_count, message_count >= 4
        self.owner: dict[str, Any] = owner if owner is not None else {}
        self.outcome = CompactionOutcome.of("failed_transient")

    def skip(self) -> None:
        """Nothing ran here (another holder is compacting this session)."""
        self.outcome = self.outcome.of("skipped")

    def __enter__(self) -> ManualCompactionEdges:
        if self.pinned:
            self.owner[MANUAL_EDGES_OWNER_KEY] = True
            self.emit(manual_compacting_status(self.count, timestamp=time.time()))
        return self

    def __exit__(self, *_exc: object) -> None:
        if self.pinned:
            self.owner.pop(MANUAL_EDGES_OWNER_KEY, None)
            self.emit(manual_compaction_done_status(self.outcome, timestamp=time.time()))


# --- agent-init compression notices -------------------------------------------------------------------

def offer_codex_native_compaction(agent: Any) -> None:
    """Old installers wrote false. Never guess whether the user chose it."""
    from agent.compaction.host_views import agent_platform, compaction_config_of
    from agent.compaction.modes.native import is_codex_compaction_route
    from agent.oneshot_footprint import agent_is_oneshot
    from hermes_constants import get_hermes_home

    config = compaction_config_of(agent)
    if (
        config.codex_responses_native_compaction is not False
        or not is_codex_compaction_route(agent)
        or not config.compression_enabled
        or config.compression_checkpoint_required
        or agent_platform(agent) not in ("cli", "tui", "desktop")
        or agent_is_oneshot(agent)
    ):
        return
    # A gateway can rebuild multiple agents for one profile concurrently. Only the first
    # watched turn claims the notice; do not rewrite the config or block the conversation.
    try:
        (get_hermes_home() / ".codex_native_compaction_notice").touch(exist_ok=False)
    except OSError:
        return
    host = "" if agent.platform == "cli" else " on the gateway host"
    agent._emit_startup_warning(
        "This profile has Codex native compaction turned off. To let OpenAI compact long chats, "
        f"run `hermes config set compression.codex_responses_native auto` for this profile{host}. "
        "To keep Hermes summaries, leave the setting off."
    )


def _autoraise_parts(autoraise: dict[str, Any], default_model: str = "") -> tuple[str, int, int]:
    """``(bare model name, from percent, to percent)`` of an autoraise record (``model``/``from``/``to``)."""
    model = str(autoraise.get("model") or default_model).strip().lower().rsplit("/", 1)[-1]
    return model, round(float(autoraise["from"]) * 100), round(float(autoraise["to"]) * 100)


def _build_codex_gpt5_autoraise_notice(autoraise: dict[str, Any], context_length: Optional[int] = None) -> str:
    """One-time notice when Codex gpt-5.x raises compaction.

    ``context_length`` is the live-resolved window (Codex's catalog shifts server-side) so the
    banner reports what this session got. Printed for CLI and replayed via status_callback for
    gateway users, so it must be self-contained and include the exact opt-back-out command."""
    model, from_pct, to_pct = _autoraise_parts(autoraise, "gpt-5.4/5.5")
    # Static fallback: codex-spark is natively 128K; gpt-5.4/5.5/5.6 are capped at 272K.
    cap = "128K" if model.startswith("gpt-5.3-codex-spark") else "272K"
    if isinstance(context_length, int) and context_length > 0:
        cap = f"{round(context_length / 1000)}K"
    return (
        f"ℹ Codex {model} caps context at {cap}, so auto-compaction was raised "
        f"to {to_pct}% (from {from_pct}%) to use more of the window before "
        f"summarizing.\n"
        f"  Opt back out: hermes config set compression.codex_gpt55_autoraise false"
    )


def _codex_gpt55_autoraise_notice_marker():
    """Per-profile marker path (``$HERMES_HOME`` is profile-scoped; not a config key)."""
    from hermes_constants import get_hermes_home

    return get_hermes_home() / ".codex_gpt55_autoraise_notice"


def _codex_gpt55_autoraise_notice_state(autoraise: dict[str, Any]) -> str:
    """Notice identity keyed on what it displays: an unchanged threshold stays silent across restarts; a
    changed one, or a different autoraised model, re-notifies once (#54432)."""
    return "{}:{}:{}".format(*_autoraise_parts(autoraise))


def _codex_gpt55_autoraise_notice_seen(autoraise: dict[str, Any]) -> bool:
    """True if this exact notice was already shown for this profile (unreadable = unseen)."""
    try:
        shown = _codex_gpt55_autoraise_notice_marker().read_text(encoding="utf-8-sig").strip()
        return shown == _codex_gpt55_autoraise_notice_state(autoraise)
    except (OSError, KeyError, TypeError, ValueError):
        return False


def _record_codex_gpt55_autoraise_notice(autoraise: dict[str, Any]) -> None:
    """Persist that the notice was shown. Best-effort: a failure only re-shows it later."""
    with suppress(OSError, KeyError, TypeError, ValueError):
        marker = _codex_gpt55_autoraise_notice_marker()
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(_codex_gpt55_autoraise_notice_state(autoraise), encoding="utf-8")


def compaction_banner(agent: Any, *, configured_ratio: float = 0.5) -> str:
    """The startup ``📊 Context limit`` line: window, trigger and strategy from the route plan the turn
    runtime compacts by, so the banner never names a trigger preflight does not use."""
    from agent.compaction.route_plan import route_plan_for_agent

    plan = route_plan_for_agent(agent, compressor=agent.context_compressor)
    limit = f"📊 Context limit: {plan.context_window:,} tokens"
    if plan.strategy == "disabled":
        return f"{limit} (auto-compression disabled)"
    # The active engine's own ratio: a plugin's differs from the configured one.
    pct = plan.threshold_percent or configured_ratio
    # Name the cap only when it is what set the trigger; on small windows the ratio already sits below it.
    cap_note = f" (capped at {plan.threshold_cap:,} tokens)" if plan.threshold_cap is not None else ""
    return f"{limit} (compress at {int(pct * 100)}% = {plan.threshold_tokens:,}{cap_note})"


def _emit_compression_summary(agent, cs):
    # Codex autoraise notice: once per profile/config state (persisted marker; the gateway rebuilds the agent
    # per message). The display gate (compression.codex_gpt55_autoraise_notice) hides the banner, not the autoraise.
    autoraise, notice = agent._compression_threshold_autoraised, None
    if autoraise and cs.enabled and cs.autoraise_notice_enabled and not _codex_gpt55_autoraise_notice_seen(autoraise):
        from agent.compaction.route_plan import route_plan_for_agent

        notice = _build_codex_gpt5_autoraise_notice(autoraise, route_plan_for_agent(agent).context_window)
    if not agent.quiet_mode:
        print(compaction_banner(agent, configured_ratio=cs.threshold))
        if notice:
            agent._safe_print(notice, diagnostic=True)
    # status_callback isn't wired yet: stash for replay to gateway users on the first turn; mark shown so
    # repeated inits stay silent.
    agent._compression_warning = notice
    if notice:
        _record_codex_gpt55_autoraise_notice(autoraise)
    # Feasibility check deferred to the first turn near threshold (eager costs ~400ms cold).
    agent._compression_feasibility_checked = False
