"""User-facing compaction surfaces: ``hermes.compaction`` records, display projection, context breakdown,
compression feedback text and the agent-init compression notices.

One module that no release or canary shipped, so a process that outlived ``hermes update`` and still
holds older compaction modules never gets a stale copy of it through an old path's shim. Importing it
loads only the standard library: every first-party dependency is imported inside the function that
uses it, and the few module-level vocabularies built from first-party enums are computed on first
use. Process-wide state (the publish-warning lock, the stalled-Relay latch and the
``CompressionOutcome`` class that callers check with ``isinstance``) is taken over from an earlier
copy of a folded module that a pre-update process already loaded.

Sections, in order, named after the modules they were: compaction events (``compaction_events``),
display projection (``compaction_display``), context breakdown (``context_breakdown``), compression
feedback (``manual_compression_feedback``) and agent-init notices (``agent_init_compression_notice``).
"""

from __future__ import annotations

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
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, Protocol, Sequence, runtime_checkable

if TYPE_CHECKING:
    from agent import relay_runtime
    from agent.codex_responses_adapter import NativeReplayRoute
    from agent.compaction.facts import CompactionEvent, CompactionOutcome, ContextSnapshot, OutcomeKind
    from agent.compaction.route_plan import RouteCompactionPlan


# Old paths a process that started before the update may have loaded each folded stateful module under.
_EVENTS_PATHS = ("agent.compaction.compaction_events", "agent.compaction_events")
_FEEDBACK_PATHS = ("agent.compaction.manual_compression_feedback", "agent.manual_compression_feedback")


def _carried(name: str, kind: type, paths: tuple[str, ...]) -> Any:
    """``name`` from the first already-loaded old module that really owns it as a ``kind``, else ``None``.

    A process that outlived ``hermes update`` keeps its earlier copy in ``sys.modules`` and still calls it;
    this module takes over that copy's process-wide objects so both share one lock and one class
    identity. ``__dict__.get`` skips an old path's shim that is still executing (present but empty)."""
    for path in paths:
        prior = sys.modules.get(path)
        value = prior.__dict__.get(name) if prior is not None else None
        if isinstance(value, kind):
            return value
    return None


# --- compaction_events --------------------------------------------------------------------------------

logger = logging.getLogger(__name__)

SCHEMA_NAME = "hermes.compaction"
SCHEMA_VERSION = "1"
# Relay's reserved mark name: it resets the owning agent scope's LLM-history freshness, so it is used only
# for a committed rewrite of what the model will see next. Everything else is an ordinary attempt mark.
COMPACTION_MARK = "compaction"
ATTEMPT_MARK = "compaction.attempt"

# The v1 sets list only values this module emits. Later versions may add request-scope truncation kinds.
_KINDS = frozenset({"summarize", "prune_tool_results", "provider_native"})
_SCOPES = frozenset({"history", "provider"})
_METHODS = frozenset({
    "llm_summary", "aux_fallback_main", "deterministic_fallback", "deterministic_prune", "provider", "none",
})
_OUTCOMES = frozenset({"committed", "aborted", "failed", "skipped", "blocked"})
_SPLIT_STATUSES = frozenset({
    "not_applicable", "in_place_committed", "rotated_committed", "failed_not_indexed", "aborted",
})
_TOKEN_COUNT_METHODS = frozenset({"estimate_rough"})
# Attempt classes beyond the shared-metrics closed set: guards, Codex route exits, lease races, an engine's
# empty transcript, and summary-model failures.
_EXTRA_FAILURE_CLASSES = frozenset({
    "blocked:cooldown", "blocked:structural_backoff", "blocked:ineffective", "blocked:unknown",
    "codex_auto_native", "codex_auto_off", "codex_no_thread", "codex_compaction_failed",
    "session_ownership_lost", "session_ownership_unreadable", "cooldown_state_unreadable", "empty_transcript",
    "summary_model_benched", "summary_server_failure",
})
# An aborted attempt the compressor ran but deliberately did not commit; other aborts are failures.
_ABORTED_CLASSES = frozenset({"would_grow", "no_progress", "commit_fence_cancelled"})
_COMMIT_MODES = frozenset({"in_place_committed", "rotated_committed"})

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
    "tokens_before": "tokens_before", "tokens_after": "tokens_after", "tokens_reclaimed": "tokens_reclaimed",
    "messages_before": "messages_before", "messages_after": "messages_after", "items_dropped": "items_dropped",
    "main_context_limit": "context_limit", "effective_threshold": "threshold_tokens",
    "protected_head_tokens": "protected_head_tokens", "middle_window_tokens": "middle_window_tokens",
    "protected_tail_tokens": "protected_tail_tokens", "total_duration_ms": "duration_ms",
    "summary_generation_ms": "summary_generation_ms", "aux_call_duration_ms": "aux_call_duration_ms",
    "queue_wait_ms": "queue_wait_ms", "commit_ms": "commit_ms", "tool_results_pruned": "tool_results_pruned",
    "reasoning_items_pruned": "reasoning_items_pruned", "summary_input_omitted_chars": "summary_input_omitted_chars",
}

_warned_lock = _carried("_warned_lock", type(threading.Lock()), _EVENTS_PATHS) or threading.Lock()
_warned = _carried("_warned", bool, _EVENTS_PATHS) is True


@functools.cache
def _failure_classes() -> frozenset[str]:
    from hermes_cli.observability.shared_metrics_contract import COMPRESSION_FAILURE_CLASSES

    return COMPRESSION_FAILURE_CLASSES | _EXTRA_FAILURE_CLASSES


# ``agent.error_classifier.CONTEXT_PRESSURE_REASON_VALUES`` for a cached copy that predates it.
_CONTEXT_PRESSURE_REASON_VALUES = frozenset({"context_overflow", "long_context_tier", "payload_too_large"})


@functools.cache
def _trigger_vocabulary() -> tuple[frozenset[str], dict[str, str], frozenset[str], frozenset[str]]:
    """``(triggers, trigger -> class, trigger classes, overflow reasons)``, built on first use from the guard's
    enums and the error classifier so importing this module stays stdlib-only. Every other known trigger is
    automatic; an unknown or unlisted one asserts nothing. The overflow reasons are the error-classifier
    reasons whose recovery compresses with ``trigger="overflow"``."""
    from agent import error_classifier
    from agent.compaction.guard import Trigger, TriggerClass

    # v0.21.6..v0.23.5 lack the name: a process that outlived the update may hold that copy.
    overflow = error_classifier.__dict__.get("CONTEXT_PRESSURE_REASON_VALUES", _CONTEXT_PRESSURE_REASON_VALUES)
    classes = {
        Trigger.MANUAL.value: TriggerClass.MANUAL.value,
        Trigger.OVERFLOW.value: TriggerClass.OVERFLOW.value,
        Trigger.PROVIDER.value: TriggerClass.PROVIDER.value,
        Trigger.UNKNOWN.value: TriggerClass.UNKNOWN.value,
        "other": TriggerClass.UNKNOWN.value,
    }
    return (frozenset(t.value for t in Trigger), classes, frozenset(c.value for c in TriggerClass),
            frozenset(overflow))


@functools.cache
def _skip_classes() -> frozenset[str]:
    from hermes_cli.observability.shared_metrics_contract import COMPRESSION_SKIP_CLASSES

    return COMPRESSION_SKIP_CLASSES


def _closed(value: Any, allowed: frozenset[str], default: str | None = "other") -> str | None:
    if not isinstance(value, str) or not value:
        return None
    return value if value in allowed else default


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def failure_class(value: Any) -> str:
    """Closed failure class: ``exception:<Type>`` / ``rollback:<Type>`` keep only the prefix (the type name
    may be a plugin's); a missing class reads ``none``."""
    if not isinstance(value, str) or not value:
        return "none"
    if value.startswith(("exception:", "rollback:")):
        value = value.split(":", 1)[0]
    return value if value in _failure_classes() else "other"


def event_name(payload: dict[str, Any]) -> str:
    """``compaction`` only for a committed history or provider rewrite; ``compaction.attempt`` otherwise."""
    committed = payload.get("outcome") == "committed" and payload.get("scope") in {"history", "provider"}
    return COMPACTION_MARK if committed else ATTEMPT_MARK


def _payload(**values: Any) -> dict[str, Any]:
    payload = dict.fromkeys(_FIELDS)
    payload.update(values, harness="hermes")
    payload["kind"] = _closed(payload["kind"], _KINDS)
    payload["scope"] = _closed(payload["scope"], _SCOPES)
    payload["method"] = _closed(payload["method"], _METHODS) or "none"
    triggers, trigger_classes, trigger_class_values, _ = _trigger_vocabulary()
    payload["trigger"] = _closed(payload["trigger"], triggers) or "unknown"
    payload["trigger_class"] = (
        _closed(payload["trigger_class"], trigger_class_values, None) or trigger_classes.get(payload["trigger"], "auto")
    )
    payload["outcome"] = _closed(payload["outcome"], _OUTCOMES) or "other"
    payload["token_count_method"] = _closed(payload["token_count_method"], _TOKEN_COUNT_METHODS)
    payload["attempt_id"] = payload["attempt_id"] or uuid.uuid4().hex
    payload["session_id"] = payload["session_id"] or ""
    if payload["cache_break"] is None and payload["scope"] == "history":
        payload["cache_break"] = payload["outcome"] == "committed"
    return payload


def _attempt_outcome(commit_status: Any, failure: str, history_rewritten: Any) -> str:
    # A split that failed after publishing the compacted history still rewrote what the model sees next: it is
    # a committed compaction whose failure_class records the failure.
    if history_rewritten is True:
        return "committed"
    if commit_status != "aborted":
        return commit_status if commit_status in _OUTCOMES else "other"
    if failure in _skip_classes():
        return "skipped"
    return "aborted" if failure in _ABORTED_CLASSES else "failed"


def _attempt_trigger(trigger_source: Any) -> tuple[Any, str | None]:
    """``(trigger, trigger_class)``. ``auto`` is what an unlabelled automatic caller records: the reason is
    unknown, but the attempt is still known to be automatic."""
    if trigger_source == "auto":
        return "unknown", "auto"
    return trigger_source or "unknown", None


def attempt_payload(record: dict[str, Any], *, compression_count: Any = None) -> dict[str, Any]:
    """Map one attempt telemetry record (the attempt log line's dict) onto the v1 schema."""
    codex = record.get("route") == "codex_app_server"
    failure = failure_class(record.get("failure_class"))
    split_status = _closed(record.get("split_status"), _SPLIT_STATUSES)
    outcome = _attempt_outcome(record.get("commit_status"), failure, record.get("history_rewritten"))
    trigger, trigger_class = _attempt_trigger(record.get("trigger_source"))
    values: dict[str, Any] = {key: _int(record.get(src)) for src, key in _ATTEMPT_INTS.items()}
    values.update(
        kind="provider_native" if codex else "summarize", scope="provider" if codex else "history", official=True,
        method=record.get("method"), trigger=trigger, trigger_class=trigger_class,
        overflow_reason=_closed(record.get("overflow_reason"), _trigger_vocabulary()[3]), outcome=outcome,
        failure_class=failure,
        attempt_id=record.get("attempt_id"), session_id=record.get("session_id"),
        token_count_method=record.get("token_count_method"),
        summarizer_provider=record.get("aux_provider") or None, summarizer_model=record.get("aux_model") or None,
        compression_count=_int(compression_count), split_status=split_status,
        # Commit mode is known only for a fully committed split; anything else leaves both null.
        in_place=split_status == "in_place_committed" if split_status in _COMMIT_MODES else None,
        session_rotated=split_status == "rotated_committed" if split_status in _COMMIT_MODES else None,
        has_focus_topic=record.get("has_focus_topic") if isinstance(record.get("has_focus_topic"), bool) else None,
    )
    if codex:
        values["cache_break"] = None  # the Codex thread's provider cache is not Hermes's prompt cache
    return _payload(**values)


def prune_payload(
    *, session_id: str, tokens_before: int, tokens_after: int, messages: int, tool_results_pruned: int,
    overflow_reason: str | None = None,
) -> dict[str, Any]:
    """A committed tool-result prune: deterministic, no LLM, message count unchanged. With ``overflow_reason`` it
    is provider-overflow recovery (trigger ``overflow``), else the proactive prune."""
    return _payload(
        kind="prune_tool_results", scope="history", official=False, outcome="committed",
        trigger="overflow" if overflow_reason else "proactive_prune",
        overflow_reason=_closed(overflow_reason, _trigger_vocabulary()[3]),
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


def _fire_for(payload: dict[str, Any], session_id: str) -> None:
    before, after = payload["messages_before"], payload["messages_after"]
    fire_post_compaction(
        session_id=session_id, old_session_id=payload["session_id"] if payload["session_id"] != session_id else "",
        kind=payload["kind"], reason=payload["trigger"], before_tokens=payload["tokens_before"],
        after_tokens=payload["tokens_after"],
        messages_removed=before - after if before is not None and after is not None else None,
    )



# --- Relay fan-out -------------------------------------------------------------------------------------
# Records go out as NeMo Relay marks on the owning session's scope stack: under the live turn of the same
# session when there is one, else under that session's scope (gateway hygiene and other out-of-turn
# compactions), else under the live turn the compacting agent started in (a child session a rotating commit
# created mid-turn), and never from a turn Relay does not instrument. The session's own stack matters: Relay
# resets LLM-history freshness only for the agent scope that owns a ``compaction`` mark, so the next LLM
# start after a committed rewrite records the full history again. No live Relay host or session scope means
# there is nothing to record. Relay exporters are configured by the user, so the mark adds no outbound path
# of its own. ``relay_runtime`` is imported lazily so importing this module stays light.

COMPACTION_DATA_SCHEMA = {"name": SCHEMA_NAME, "version": SCHEMA_VERSION}
# Marks are observability: after one stalled publish, stop waiting on Relay for the rest of the process
# so a wedged pipeline costs one bounded timeout, not one per compaction under the compression lease.
_stalled = _carried("_stalled", bool, _EVENTS_PATHS) is True


def _turn_target(session_id: str) -> tuple[relay_runtime.RelayRuntime, relay_runtime.RelaySession, Any] | None:
    from agent import relay_runtime

    turn = relay_runtime.active_turn(session_id)
    host = turn.lease.live_runtime() if turn is not None else None
    if host is None or turn is None:
        return None
    session = turn.lease.session
    if session is None:
        return None
    return host, session, turn.handle or session.handle


def _session_target(session_id: str) -> tuple[relay_runtime.RelayRuntime, relay_runtime.RelaySession, Any] | None:
    from agent import relay_runtime

    host = relay_runtime.HOST_REGISTRY.for_profile(create=False)
    if not isinstance(host, relay_runtime.RelayRuntime):
        return None
    session = host.get_session(session_id)
    if session is None or session.handle is None:
        return None
    return host, session, session.handle


def _resolve_target(
    session_id: str, turn_session_id: str | None = None,
) -> tuple[relay_runtime.RelayRuntime, relay_runtime.RelaySession, Any] | None:
    """``(host, session, parent handle)`` for ``session_id``: its live turn, then its session scope, then the
    live turn of ``turn_session_id``.

    ``turn_session_id`` is the session the compacting agent's turn started in. A rotating commit moves the
    agent to a child session that has no Relay scope until the next turn opens one, so a later rotation in
    the same turn is marked on that turn. When the child already has a scope, that scope owns the next LLM
    starts for the child and keeps the mark. A turn Relay does not instrument (a second concurrent turn on
    the session, such as a background-review fork) gets nothing: its compaction rewrote its own transcript,
    not the live session's."""
    from agent import relay_runtime

    if not relay_runtime.relay_instrumentation_enabled():
        return None
    target = _turn_target(session_id) or _session_target(session_id)
    if target is None and turn_session_id:
        target = _turn_target(turn_session_id)
    return target


def compaction_target_available(session_id: str, *, turn_session_id: str | None = None) -> bool:
    """Whether a mark for this session has a live Relay scope to receive it."""
    return bool(session_id and _resolve_target(session_id, turn_session_id))


def emit_compaction_mark(
    session_id: str, name: str, data: dict[str, Any], *, turn_session_id: str | None = None,
) -> bool:
    """Emit one mark; returns False when no Relay scope owns ``session_id`` (see ``_resolve_target``)."""
    target = _resolve_target(session_id, turn_session_id) if session_id else None
    if target is None:
        logger.debug("no live Relay session for %s; %s mark not recorded", session_id or "none", name)
        return False
    global _stalled
    if _stalled:
        return False
    host, session, handle = target
    from agent import relay_runtime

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


def _publish(
    build: Any, *args: Any, turn_session_id: str | None = None, require_target_session_id: str | None = None,
    live_session_id: str | None = None, **kwargs: Any,
) -> None:
    """Build one record, fire ``post_compaction`` for a committed one, and fan it out to the built-in Relay
    integration (``emit_compaction_mark``). ``live_session_id`` is the session holding the compacted transcript now (a rotating commit
    moved it off the record's session). Never raises into compaction: the first failure logs at WARNING with
    its traceback, later ones at DEBUG."""
    global _warned
    try:
        relay = True
        if require_target_session_id is not None:
            relay = compaction_target_available(require_target_session_id, turn_session_id=turn_session_id)
        from hermes_cli.lifecycle import has_hook

        hook = has_hook("post_compaction")
        if not (relay or hook):
            return
        payload = build(*args, **kwargs)
        name = event_name(payload)
        if hook and name == COMPACTION_MARK:
            _fire_for(payload, live_session_id or payload["session_id"])
        if not relay:
            return
        emit_compaction_mark(payload["session_id"], name, payload, turn_session_id=turn_session_id)
    except Exception:
        with _warned_lock:
            first, _warned = not _warned, True
        logger.log(logging.WARNING if first else logging.DEBUG, "compaction event publish failed", exc_info=True)


def _publishes_for(agent: Any) -> bool:
    """A persistence-detached fork (background review) rewrites only its own throwaway transcript."""
    from agent.compaction.host_views import compaction_config_of

    return not compaction_config_of(agent).persist_disabled


def _turn_session_id(agent: Any) -> str | None:
    """The session the agent's current turn started in; a rotating commit moves ``agent.session_id`` off it
    mid-turn. ``None`` outside a turn."""
    from agent.compaction.host_views import inflight_turn_session_id

    return inflight_turn_session_id(agent)


def _engine_compression_count(agent: Any) -> int | None:
    """The live engine's committed-compaction count; ``None`` without a ``ContextEngine``."""
    from agent.compaction.host_views import agent_engine
    from agent.context_engine.contract import ContextEngine

    engine = agent_engine(agent)
    return _int(engine.compression_count) if isinstance(engine, ContextEngine) else None


def publish_attempt(agent: Any, record: dict[str, Any]) -> None:
    """Publish one ``compress_context`` attempt record (the attempt telemetry seam calls this)."""
    from agent.compaction.host_views import agent_session_id

    if _publishes_for(agent):
        _publish(lambda: attempt_payload(record, compression_count=_engine_compression_count(agent)),
                 turn_session_id=_turn_session_id(agent), live_session_id=agent_session_id(agent))


def publish_prune(
    agent: Any, messages: list, pruned: list, tool_results_pruned: int, *, overflow_reason: str | None = None,
) -> None:
    """Publish one committed tool-result prune, measured like the attempt record (rough estimate of the message
    list the model sees next). ``overflow_reason``: the prune answered a provider overflow."""
    from agent.compaction.host_views import agent_session_id
    from agent.model_metadata import estimate_messages_tokens_rough

    session_id = agent_session_id(agent) or ""
    turn_session_id = _turn_session_id(agent)
    if _publishes_for(agent):
        _publish(lambda: prune_payload(
            session_id=session_id, tokens_before=estimate_messages_tokens_rough(messages),
            tokens_after=estimate_messages_tokens_rough(pruned), messages=len(pruned),
            tool_results_pruned=tool_results_pruned, overflow_reason=overflow_reason,
        ), turn_session_id=turn_session_id, require_target_session_id=session_id)


def publish_provider_native(agent: Any) -> None:
    """Publish one provider-native compaction Hermes observed but did not run."""
    from agent.compaction.host_views import agent_session_id

    if _publishes_for(agent):
        _publish(
            provider_native_payload, session_id=agent_session_id(agent) or "",
            compression_count=_engine_compression_count(agent), turn_session_id=_turn_session_id(agent),
        )


# --- compaction_display -------------------------------------------------------------------------------

def project_compaction_message_for_display(message: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Return authentic transcript content, or ``None`` for a row only the model reads (a pure
    handoff, the continuation marker).

    Model-facing recovery history retains the complete carrier. Display
    projections instead remove the handoff, inherited tool state, and internal
    reasoning while preserving any real prior-tail content or live user ask
    embedded in the carrier.
    """
    from agent.compaction.context_compressor import ContextCompressor
    from session_rules.turns import (
        _COMPACTION_INTERNAL_FIELDS, is_compaction_summary_message, is_compression_continuation_marker,
        shown_without_replay_frame,
    )

    if not isinstance(message, dict) or is_compression_continuation_marker(message):
        return None
    if not is_compaction_summary_message(message):
        return shown_without_replay_frame(message, message.copy())

    projected = ContextCompressor._strip_context_summary_handoff_message(message)
    if projected is None:
        return None

    projected = shown_without_replay_frame(message, projected.copy())
    for key in _COMPACTION_INTERNAL_FIELDS:
        projected.pop(key, None)
    # A safety-refused ask embedded in a composite carrier keeps its ``content_refused`` tag through
    # the unwrap, or a reopened chat would redraw it as an ordinary user bubble with no refused notice
    # (#149708 review): the model-facing handoff is gone, the user's live ask survives as a greyed
    # refused block. Every other carrier drops its internal ``display_kind`` as before.
    from agent.turn_failure_copy import CONTENT_REFUSED_DISPLAY_KIND
    if projected.get("display_kind") != CONTENT_REFUSED_DISPLAY_KIND:
        projected.pop("display_kind", None)
    return projected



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
    sections above and the snapshot's ranking line; ``compacted_messages`` is the count the recovery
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


# --- context_breakdown --------------------------------------------------------------------------------

_SKILLS_BLOCK_RE = re.compile(r"<available_skills>.*?</available_skills>", re.DOTALL)
_SUBAGENT_TOOL_NAMES = frozenset({"delegate_task"})

# A category at zero tokens is dropped from the payload, which reads as "not
# configured" - true for MCP, memory and skills, and false for the
# conversation. Every session has one, so hiding the row at zero makes an empty
# transcript indistinguishable from a breakdown that never measured it (#87903).
#
# The membership rule, stated so a later addition argues from the same
# principle rather than from "this one felt important": a category belongs
# here when zero is a MEASUREMENT of something every session has, not the
# ABSENCE of something optional. "conversation" qualifies because a session
# cannot not have a transcript, so zero means "nothing said yet" and is worth
# showing. "mcp", "memory", "skills" and "subagent_definitions" do not: zero
# there means the user configured none, which is what dropping the row already
# communicates, and a permanent 0-token row would be noise on most hosts.
# "system_prompt" and "tool_definitions" are always present too but are never
# zero in practice, so adding them would buy nothing.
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


def _category_label(category_id: str) -> str:
    from agent.i18n import t

    return t(f"gateway.context.category.{category_id}")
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


def _split_tools(tools: Sequence[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    builtin: list[dict] = []
    mcp: list[dict] = []
    subagent: list[dict] = []
    for tool in tools:
        fn = tool.get("function") if isinstance(tool, dict) else None
        name = str((fn if isinstance(fn, dict) else tool).get("name") or "")
        bucket = mcp if name.startswith("mcp_") else subagent if name in _SUBAGENT_TOOL_NAMES else builtin
        bucket.append(tool)
    return builtin, mcp, subagent


def _memory_blocks(agent: Any) -> tuple[str, str]:
    from agent.compaction.host_views import compaction_config_of, memory_store

    memory_block = user_block = ""
    store = memory_store(agent)
    config = compaction_config_of(agent)
    try:
        if store is not None and config.memory_enabled:
            memory_block = store.format_for_system_prompt("memory") or ""
        if store is not None and config.user_profile_enabled:
            user_block = store.format_for_system_prompt("user") or ""
    except Exception:
        pass
    return memory_block, user_block


def _strip_blocks(text: str, *blocks: str) -> str:
    for block in blocks:
        if block:
            text = text.replace(block, "")
    return text.strip()


def _join(*parts: str) -> str:
    return "\n\n".join(part for part in parts if part).strip()


def _glyph(cat: dict[str, Any]) -> str:
    return _CATEGORIES.get(str(cat.get("id") or ""), (None, "▪"))[1]


def context_display_source(compressor: Any) -> str:
    """Distinguish the built-in preflight display seed from a provider reading.

    Engines without the built-in real-usage ledger own their occupancy figure.
    A seed never updates that ledger, even if its number later matches real usage.
    """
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


def _categories(system_prompt: str, skills: str, tools: Sequence[dict], messages: list[dict],
                *, replay: Optional[NativeReplayRoute], rules: str = "", memory: str = "") -> dict[str, Any]:
    """The category list in display order and its estimated total."""
    from agent.codex_responses_adapter import native_responses_replay_items
    from agent.model_metadata import estimate_messages_tokens_rough
    from session_rules.checkpoints import has_compaction_checkpoint
    # A checkpoint on disk need not survive the current request's issuer and model checks.
    # Project only the estimate: a usage anchor must still match the original priced prefix.
    if replay and any(has_compaction_checkpoint(m.get("codex_reasoning_items")) for m in messages):
        items = native_responses_replay_items(replay, messages)
        if items is not None and has_compaction_checkpoint(items):
            messages = items
    builtin_tools, mcp_tools, subagent_tools = _split_tools(tools)
    tokens_by_id = {
        "system_prompt": _chars_to_tokens(system_prompt),
        "tool_definitions": _json_tokens(builtin_tools),
        "rules": _chars_to_tokens(rules),
        "skills": _chars_to_tokens(skills),
        "mcp": _json_tokens(mcp_tools),
        "subagent_definitions": _json_tokens(subagent_tools),
        "memory": _chars_to_tokens(memory),
        "conversation": estimate_messages_tokens_rough(messages),
    }
    return {
        "categories": [
            {"color": color, "id": category_id, "label": _category_label(category_id), "tokens": tokens_by_id[category_id]}
            for category_id, (color, _glyph_) in _CATEGORIES.items()
            if tokens_by_id[category_id] > 0 or category_id in _ALWAYS_REPORTED
        ],
        "estimated_total": sum(tokens_by_id.values()),
    }


def stored_context_breakdown(system_prompt: str, tools: Sequence[dict], messages: list[dict], *,
                             replay: Optional[NativeReplayRoute] = None) -> dict[str, Any]:
    """Categories and estimated total from a frozen system prompt and tool schemas, without an agent. Only an
    agent re-renders the prompt's tiers apart, so ``rules`` and ``memory`` count inside ``system_prompt``."""
    skills_index = _skills_block(system_prompt)
    return _categories(_strip_blocks(system_prompt, skills_index), skills_index, tools, messages, replay=replay)


def stored_occupancy(store: Any, session_id: str, history: list[dict]) -> int:
    """Context size of a session whose agent is gone or has made no call: the provider count on its row while
    that still prices *history* (hygiene's fallback too), else ``stored_context_breakdown`` over the whole
    transcript, as the Desktop meter shows (after an undo or a compress); 0 before a first turn."""
    from agent.compaction.context_accounting import persisted_anchor_tokens
    from agent.tool_snapshot import pinned_tool_defs
    # The gateway's bookkeeping row after a chat app's first turn: the model never saw it, so it was never counted.
    history = [m for m in history if m.get("role") != "session_meta"]
    if counted := persisted_anchor_tokens(store, session_id, history, persistence=store):
        return counted
    row = store.sessions.get(session_id)
    if row is None or not row.system_prompt:
        return 0
    return stored_context_breakdown(row.system_prompt, pinned_tool_defs(row.tool_pin), history)["estimated_total"]


def breakdown_replay_route(agent: Any) -> Optional[NativeReplayRoute]:
    """Resolve the wire model without refreshing the account catalog for a status read."""
    from agent.codex_responses_adapter import native_replay_route
    from agent.model_metadata_http import offline
    with offline():
        return native_replay_route(agent)


def compute_session_context_breakdown(agent: Any, messages: Optional[list[dict]] = None) -> dict[str, Any]:
    """Return a Cursor-style context usage breakdown for one live agent."""
    return live_context_breakdown(agent, messages or [], replay=breakdown_replay_route(agent))


def live_context_breakdown(agent: Any, messages: list[dict], *, replay: Optional[NativeReplayRoute]) -> dict[str, Any]:
    """Measure the live prompt with the replay decision used to key this snapshot."""
    from agent.prompt_cache_clock import cache_window_payload
    from agent.prompt_cache_lifecycle.miss import miss_payload
    from agent.compaction.context_accounting import anchored_reading
    from agent.compaction.facts import ContextSnapshot
    from agent.system_prompt import build_system_prompt_parts

    parts = build_system_prompt_parts(agent)
    stable = parts.get("stable", "") or ""
    skills_index = _skills_block(stable)
    volatile = parts.get("volatile", "") or ""
    # Only what the prompt shows: a chat with --ignore-rules has a store but no blocks.
    memory_block, user_block = (block if block in volatile else "" for block in _memory_blocks(agent))
    system_prompt_text = _join(_strip_blocks(stable, skills_index), _strip_blocks(volatile, memory_block, user_block))
    from agent.compaction import host_views

    breakdown = _categories(system_prompt_text, skills_index, host_views.agent_tools(agent), messages,
                            replay=replay, rules=parts.get("context", "") or "",
                            memory=_join(memory_block, user_block))
    estimated_total = breakdown["estimated_total"]

    comp = host_views.agent_engine(agent)
    snapshot = context_snapshot(agent, compressor=comp) if comp is not None else None
    context_max = snapshot.context_window if snapshot is not None else 0
    # Usage-anchored figure (provider-exact tokens of a response + delta of what was
    # appended since) beats last_prompt_tokens (lags) and the heuristic. Prefer the
    # turn-base anchor: on reasoning models later same-turn responses inflate
    # prompt_tokens with replayed thinking that evaporates at the turn boundary, so
    # anchoring on the LAST response makes the meter sawtooth. Fall back to the
    # last-response anchor, then measured, then estimated.
    reading = (anchored_reading(messages, host_views.turn_base_usage_anchor(agent), charge_stale_thinking=False)
               or anchored_reading(messages, host_views.usage_anchor(agent)))
    if reading is None:
        measured_used = snapshot.prompt_tokens if snapshot is not None else 0
        context_used = measured_used if measured_used > 0 else estimated_total
        source = snapshot.source if snapshot is not None and measured_used > 0 else "local_estimate"
    else:
        context_used, source = reading
    # A single prompt can never exceed the model window; any excess is estimate drift (the snapshot clamps).
    meter = ContextSnapshot(
        prompt_tokens=max(0, context_used), context_window=context_max,
        threshold_tokens=snapshot.threshold_tokens if snapshot is not None else 0,
        usage_ratio=context_used / context_max if context_max else 0.0,
        compression_count=snapshot.compression_count if snapshot is not None else 0,
        strategy=snapshot.strategy if snapshot is not None else "", source=source,
    )
    context_used = meter.used_tokens

    return {
        **breakdown,
        "context_max": context_max,
        "context_percent": meter.percent,
        "context_used": context_used,
        "context_source": source,
        "context_estimated": source != "provider_usage",
        "model": host_views.agent_model(agent),
        "prompt_cache": cache_window_payload(agent),
        "prompt_cache_miss": miss_payload(agent),
    }


def compute_context_details(agent: Any) -> dict[str, Any]:
    """Expanded per-skill / per-toolset cost listing for ``/context all``.

    Reuses the ``hermes prompt-size`` attribution (index-line bytes from the
    live skills block; schema bytes via the registry's tool→toolset map).
    """
    from hermes_cli.prompt_size import _compute_skills_breakdown, _compute_toolsets_breakdown
    from agent.system_prompt import build_system_prompt_parts

    from agent.compaction.host_views import agent_tools

    skills_block = _skills_block(build_system_prompt_parts(agent).get("stable", "") or "")
    tools = agent_tools(agent)
    return {
        "skills": [
            {
                "name": entry.get("name", ""),
                "index_tokens": _bytes_to_tokens(entry.get("index_line_bytes")) or 0,
                "skill_md_tokens": _bytes_to_tokens(entry.get("skill_md_bytes")),
            }
            for entry in (_compute_skills_breakdown(skills_block) if skills_block else [])
        ],
        "toolsets": [
            {
                "toolset": group.get("toolset", ""),
                "tool_count": int(group.get("tool_count", 0) or 0),
                "schema_tokens": _bytes_to_tokens(group.get("json_bytes")) or 0,
            }
            for group in (_compute_toolsets_breakdown(tools) if tools else [])
        ],
    }


# ── /context rendering (CLI + gateway) ──────────────────────────────────────
# Pure text renderers over the payload above. The gateway skips the glyph grid
# (monospace is not guaranteed on messaging platforms).


def render_context_grid(payload: dict[str, Any]) -> list[str]:
    """Glyph grid: 100 cells, one per percent of the context window; categories
    fill in declaration order, the remainder is free space."""
    context_max = int(payload.get("context_max") or 0)
    total_cells = _GRID_COLUMNS * _GRID_ROWS
    cells: list[str] = []
    if context_max > 0:
        for cat in payload.get("categories") or []:
            tokens = int(cat.get("tokens") or 0)
            # never render a nonzero category as invisible
            n = round(tokens / context_max * total_cells) or (1 if tokens > 0 else 0)
            cells.extend([_glyph(cat)] * n)
        cells = cells[:total_cells]
    cells.extend([_FREE_GLYPH] * (total_cells - len(cells)))
    return [" ".join(cells[row * _GRID_COLUMNS:(row + 1) * _GRID_COLUMNS]) for row in range(_GRID_ROWS)]


def render_context_category_lines(payload: dict[str, Any]) -> list[str]:
    """Render the 'Estimated usage by category' table as plain-text lines."""
    from agent.i18n import t

    categories = payload.get("categories") or []
    context_max = int(payload.get("context_max") or 0)
    estimated_total = int(payload.get("estimated_total") or 0)
    denom = context_max or estimated_total

    lines = [t("gateway.context.category_header")]
    if not categories:
        return [*lines, t("gateway.context.no_data_yet")]
    free_label = t("gateway.context.free_space")
    width = max(len(free_label), *(len(str(cat.get("label") or "")) for cat in categories))
    for cat in categories:
        tokens, label = int(cat.get("tokens") or 0), str(cat.get("label") or cat.get("id") or "")
        lines.append(t("gateway.context.category_row", glyph=_glyph(cat), label=f"{label:<{width}}",
                       tokens=f"{tokens:>9,}", pct=f"{tokens / denom * 100 if denom else 0.0:>5.1f}"))
    if context_max > 0:
        free = max(0, context_max - estimated_total)
        lines.append(t("gateway.context.category_row", glyph=_FREE_GLYPH, label=f"{free_label:<{width}}",
                       tokens=f"{free:>9,}", pct=f"{free / context_max * 100:>5.1f}"))
    return lines


def _toolset_row(group: dict[str, Any]) -> str:
    from agent.i18n import t

    return t("gateway.context.toolset_row", toolset=f"{group['toolset']:<24}", count=f"{group['tool_count']:>3}",
             tokens=f"{group['schema_tokens']:>8,}")


def _skill_row(entry: dict[str, Any]) -> str:
    from agent.i18n import t

    name = str(entry.get("name") or "")
    if len(name) > 28:
        name = name[:27] + "…"
    md = entry.get("skill_md_tokens")
    md_str = f"~{md:>8,}" if md is not None else f"{t('gateway.context.not_available'):>8}"
    return t("gateway.context.skill_row", name=f"{name:<28}", index_tokens=f"{entry['index_tokens']:>6,}", md_tokens=md_str)


def _table(lines: list[str], title: str, rows: list[dict[str, Any]], fmt) -> None:
    """Append a titled, display-capped table (blank-separated from a preceding one)."""
    from agent.i18n import t

    if not rows:
        return
    if lines:
        lines.append("")
    lines.append(title)
    lines.extend(fmt(row) for row in rows[:_DETAILS_TABLE_LIMIT])
    if len(rows) > _DETAILS_TABLE_LIMIT:
        lines.append(t("gateway.context.and_more", count=len(rows) - _DETAILS_TABLE_LIMIT))


def render_context_details_lines(details: dict[str, Any]) -> list[str]:
    """Render the expanded ``/context all`` per-skill / per-toolset tables."""
    from agent.i18n import t

    lines: list[str] = []
    _table(lines, t("gateway.context.toolsets_title"), details.get("toolsets") or [], _toolset_row)
    _table(lines, t("gateway.context.skills_title"), details.get("skills") or [], _skill_row)
    return lines


def render_context_breakdown_lines(
    payload: dict[str, Any],
    *,
    details: Optional[dict[str, Any]] = None,
    grid: bool = True,
) -> list[str]:
    """Full /context view. ``grid`` prepends the glyph grid (CLI; the gateway
    keeps its own gauge); ``details`` appends the expanded listings."""
    from agent.i18n import t

    lines: list[str] = [*render_context_grid(payload), ""] if grid else []
    lines.extend(render_context_category_lines(payload))

    context_max = int(payload.get("context_max") or 0)
    if context_max > 0:
        used, pct = int(payload.get("context_used") or 0), int(payload.get("context_percent") or 0)
        mark = "~" if payload.get("context_estimated") else ""
        lines.extend(["", t("gateway.context.window_line", mark=mark, used=f"{used:,}", max=f"{context_max:,}", pct=pct)])
        source = payload.get("context_source")
        if source:
            source_label = t(f"gateway.context.source.{source}") if source in _CONTEXT_SOURCES else source
            lines.append(t("gateway.context.source_line", source=source_label))
    from agent.prompt_cache_clock import render_prompt_cache_line
    if cache_line := render_prompt_cache_line(payload.get("prompt_cache")):
        lines.append(cache_line)
    from agent.prompt_cache_lifecycle.miss import render_miss_line
    if miss_line := render_miss_line(payload.get("prompt_cache_miss")):
        lines.append(miss_line)

    if details is None:
        lines.extend(["", t("gateway.context.hint_all")])
    elif detail_lines := render_context_details_lines(details):
        lines.extend(["", *detail_lines])
    return lines


# --- manual_compression_feedback ----------------------------------------------------------------------

@dataclass(frozen=True)
class CompressionOutcome:
    """What one attempt left in the chat, for the caller that reports it. ``compress_context`` keeps the latest on
    ``agent._last_compression_outcome`` (``None`` until an attempt reaches the summary phase): the returned list
    cannot tell, since a rotation may have swapped in a longer stored history, and the compressor's own fallback
    fields are cleared by the commit's session-end reset."""

    status: Literal["unchanged", "commit_failed", "committed"]
    fallback_used: bool = False
    dropped_count: Any = None
    failure_reason: Any = None
    saved_not_adopted: bool = False

    @classmethod
    def committed(cls, compressor: Any) -> CompressionOutcome:
        """The report of *compressor*'s candidate, read before the commit resets it. A feasibility skip chose
        the fallback on purpose, so it is not reported as a failed summary (``engine_outcome``)."""
        facts = engine_outcome(compressor, committed=True)
        return cls("committed", facts.fallback_used, facts.dropped_count, facts.failure_text)


# A process that outlived the update may still hold outcomes built from its earlier class (v1.1.0 onward):
# keep that class so ``isinstance`` checks here and in its callers accept them.
CompressionOutcome = _carried("CompressionOutcome", type, _FEEDBACK_PATHS) or CompressionOutcome


def describe_compression_lock_skip(lock_signal: Any) -> str:
    """User-facing text for a manual /compress skipped by the compression lock.

    ``lock_signal`` is a holder string when another compressor CONFIRMED holds
    the lock, else ``True``/``None``. A failed acquire is NOT proof another
    compression is running (``try_acquire_compression_lock`` swallows
    ``sqlite3.Error``), so the two cases are worded differently.
    """
    if isinstance(lock_signal, str) and lock_signal.strip():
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


def summarize_manual_compression(
    before_messages: Sequence[dict[str, Any]],
    after_messages: Sequence[dict[str, Any]],
    before_tokens: int,
    after_tokens: int,
    *,
    compression_state: Any = None,
    outcome: Any = None,
) -> dict[str, Any]:
    """Consistent user-facing feedback (headline, token line, optional note) for manual compression.
    ``outcome`` is the agent's ``_last_compression_outcome``; without one the message lists decide.
    ``compression_state`` is the attempt's ``CompactionOutcome`` (``engine_outcome``); an engine passed by
    an older caller is read through the same builder."""
    from agent.compaction.facts import CompactionOutcome
    from agent.redact import redact_sensitive_text

    facts = (compression_state if isinstance(compression_state, CompactionOutcome)
             else engine_outcome(compression_state))

    if not isinstance(outcome, CompressionOutcome):  # none recorded, or a MagicMock agent's attribute
        outcome = None
    # A save the open session kept out (it changed meanwhile) compressed the snapshot, not this session's history.
    saved_only = outcome is not None and outcome.saved_not_adopted
    if outcome is not None and outcome.status != "committed":  # the history the session now holds is preserved
        before_messages, before_tokens = after_messages, after_tokens
    commit_failed = outcome is not None and outcome.status == "commit_failed"
    before_count = len(before_messages)
    after_count = len(after_messages)
    noop = not saved_only and list(after_messages) == list(before_messages)

    aborted = commit_failed or facts.aborted
    refused_would_grow = facts.refused_would_grow
    fallback_used = facts.fallback_used
    dropped_count: Any = facts.dropped_count
    failure_reason: Any = facts.failure_text
    if outcome is not None and outcome.status == "unchanged":  # a discarded candidate's fallback was never used
        fallback_used, dropped_count = False, None
    elif commit_failed:  # nothing the summary did was kept, and the store's error is in the log
        fallback_used, failure_reason = False, None
    elif outcome is not None and outcome.status == "committed":
        fallback_used, dropped_count = outcome.fallback_used, outcome.dropped_count
        failure_reason = outcome.failure_reason
    if not isinstance(failure_reason, str) or not failure_reason.strip():
        failure_reason = None

    blocked_by_data_policy = aborted and summary_blocked_by_data_policy(failure_reason)
    note = None
    if commit_failed:
        # A rollback restores a store other surfaces may have grown meanwhile; the attempt knows only its snapshot.
        headline = "Compression failed: no messages were removed"
        note = "The compressed history could not be saved."
    elif refused_would_grow:
        headline = f"Compression refused (summary would grow the conversation): {before_count} messages preserved"
        note = "The generated summary was larger than what it would replace; no messages were removed."
    elif blocked_by_data_policy:
        headline = f"Compression skipped: {before_count} messages preserved"
        note = DATA_POLICY_COMPRESSION_NOTE
        failure_reason = None
    elif aborted:
        headline = f"Compression aborted: {before_count} messages preserved"
        note = "Summary generation failed; no messages were removed."
    elif saved_only:
        headline = "Compressed and saved"
        note = f"This chat changed during compression, so the open session kept its {after_count} messages."
        if fallback_used:
            note = f"Summary generation failed; Hermes saved limited fallback context. {note}"
    elif fallback_used:
        headline = f"Compressed with fallback: {before_count} → {after_count} messages"
        if not isinstance(dropped_count, int) or isinstance(dropped_count, bool):
            dropped_count = max(before_count - after_count, 0)
        note = (
            "Summary generation failed; Hermes used limited fallback context "
            f"and removed {dropped_count} message(s)."
        )
    elif noop:
        headline = f"No changes from compression: {before_count} messages"
    else:
        headline = f"Compressed: {before_count} → {after_count} messages"
        if after_count < before_count and after_tokens > before_tokens:
            note = (
                "Note: fewer messages can still raise this estimate when "
                "compression rewrites the transcript into denser summaries."
            )

    if saved_only:  # compression did not change what this session sends
        token_line = f"Approx request size: ~{after_tokens:,} tokens (unchanged)"
    elif (noop and after_tokens == before_tokens) or refused_would_grow:
        token_line = f"Approx request size: ~{before_tokens:,} tokens (unchanged)"
    else:
        token_line = f"Approx request size: ~{before_tokens:,} → ~{after_tokens:,} tokens"

    if failure_reason and (aborted or fallback_used):
        # Crosses a user-facing UI boundary: never let a disabled global redaction
        # preference expose credentials embedded in provider exception text.
        note = f"{note} Reason: {redact_sensitive_text(failure_reason.strip(), force=True)}"

    return {
        "noop": noop,
        "aborted": aborted,
        "commit_failed": commit_failed,
        "blocked_by_data_policy": blocked_by_data_policy,
        "refused_would_grow": refused_would_grow,
        "fallback_used": fallback_used,
        "headline": headline,
        "token_line": token_line,
        "note": note,
    }


# --- typed downstream facts ---------------------------------------------------------------------------
# Surfaces format ``agent.compaction.facts`` values built here from the records above, never raw record keys
# or status wording. A guard refusal waits for a later turn and an abort is a candidate the compressor chose
# not to commit: neither is an error.

_OUTCOME_KIND_BY_RECORD: dict[Any, OutcomeKind] = {
    "committed": "committed", "blocked": "deferred", "skipped": "skipped", "aborted": "skipped",
}
# Failure classes a retry of the same request cannot fix.
_FATAL_FAILURE_CLASSES = frozenset({"summary_auth_failure", "empty_transcript"})


# Advice for a fatal failure class: retrying the same request cannot fix it, but the session is still usable.
_FATAL_ADVICE = {
    "summary_auth_failure": "Check the summary model's credentials, permissions and quota, then retry with /compress.",
    "empty_transcript": "You can continue this conversation unchanged.",
}


def compaction_outcome_notice(outcome: CompactionOutcome) -> str:
    """The one-line notice for ``outcome``, formatted from its live fields (the only notice source). Only a
    ``failed_*`` outcome is framed as a failure; a token range appears only when both counts were measured."""
    reason = f" ({outcome.reason})" if outcome.reason else ""
    if outcome.kind == "committed":
        if outcome.before_tokens is None or outcome.after_tokens is None:
            return f"Compressed{reason}."
        return f"Compressed{reason}: ~{outcome.before_tokens:,} → ~{outcome.after_tokens:,} tokens"
    if outcome.kind == "deferred":
        return f"Compression deferred{reason}: the conversation continues unchanged."
    if outcome.kind == "skipped":
        return f"Compression skipped{reason}: no messages were removed."
    retry = "Run /compress to retry."
    if outcome.kind == "failed_fatal":
        retry = _FATAL_ADVICE.get(outcome.reason, "Run /new to start a fresh session.")
    return f"⚠ Compression failed{reason}. No messages were dropped. {retry}"


def _committed_reason(payload: dict[str, Any]) -> str:
    """The best label a committed record has: its trigger, else its trigger class (an unlabelled automatic
    attempt records ``trigger="unknown"``, ``trigger_class="auto"``), else nothing."""
    for key in ("trigger", "trigger_class"):
        value = payload.get(key)
        if isinstance(value, str) and value and value != "unknown":
            return value
    return ""


def compaction_outcome(payload: dict[str, Any]) -> CompactionOutcome:
    """The typed outcome of one ``hermes.compaction`` record (``attempt_payload`` and siblings). A count the
    record does not carry stays ``None``."""
    from agent.compaction.facts import CompactionOutcome

    failure = payload.get("failure_class")
    failure = failure if isinstance(failure, str) and failure not in ("", "none") else ""
    kind = _OUTCOME_KIND_BY_RECORD.get(payload.get("outcome")) or (
        "failed_fatal" if failure in _FATAL_FAILURE_CLASSES else "failed_transient")
    return CompactionOutcome.of(
        kind, reason=_committed_reason(payload) if kind == "committed" else failure,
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
    """The ``CompactionOutcome`` the engine's last attempt left: the built-in compressor's per-attempt record
    (abort, refusal, fallback, dropped rows, summary error, auxiliary-summariser failure), read before a
    commit resets it. A plugin engine keeps no such record, so only its count is known. ``committed`` is the
    caller's verdict that this attempt was adopted; an abort or a refusal is never committed. ``tokens``
    (before, after) is recorded on a committed outcome only: an uncommitted attempt moved nothing.

    A feasibility skip chose the static fallback on purpose, so it is not reported as a failed summary."""
    from agent.compaction.context_compressor import ContextCompressor
    from agent.compaction.facts import CompactionOutcome
    from agent.context_engine.contract import ContextEngine

    count = _int(engine.compression_count) if isinstance(engine, ContextEngine) else None
    before, after = tokens if committed and tokens is not None else (None, None)
    if not isinstance(engine, ContextCompressor):
        return CompactionOutcome.of("committed" if committed else "skipped", compression_count=count,
                                    before_tokens=before, after_tokens=after)
    aborted = engine._last_compress_aborted is True
    refused = engine._last_compress_refused_would_grow is True
    error = engine._last_summary_error
    aux_model, aux_error = engine._last_aux_model_failure_model, engine._last_aux_model_failure_error
    kind: OutcomeKind = "committed" if committed and not (aborted or refused) else "skipped"
    before, after = (before, after) if kind == "committed" else (None, None)
    return CompactionOutcome.of(
        kind, reason="refused_would_grow" if refused else "aborted" if aborted else "",
        compression_count=count, before_tokens=before, after_tokens=after,
        fallback_used=engine._last_summary_fallback_used is True and engine._last_feasibility_skip is not True,
        dropped_count=_int(engine._last_summary_dropped_count), aborted=aborted, refused_would_grow=refused,
        aux_fallback_model=aux_model if isinstance(aux_model, str) else None,
        aux_fallback_error=aux_error if isinstance(aux_error, str) else None,
        failure_text=error if isinstance(error, str) and error.strip() else None,
    )


def engine_snapshot(engine: Any, *, plan: RouteCompactionPlan | None = None) -> ContextSnapshot | None:
    """The occupancy reading of *engine* against *plan* (resolved from the engine alone when omitted);
    ``None`` for an object that is neither a ``ContextEngine`` nor a ``SnapshotSource``.

    While the engine awaits the first real reading after a compaction the snapshot carries no prompt
    tokens: the last provider figure priced the pre-compaction prompt."""
    from agent.compaction.facts import ContextSnapshot
    from agent.compaction.host_views import last_savings_pct
    from agent.compaction.route_plan import route_plan_for_agent
    from agent.context_engine.contract import ContextEngine

    if isinstance(engine, SnapshotSource):
        return engine.context_snapshot()
    if not isinstance(engine, ContextEngine):
        return None
    if plan is None:
        plan = route_plan_for_agent(None, compressor=engine)
    used = display_prompt_tokens(engine)
    # Sampled once, after the token read: a checkpoint landing between the two reads hides the figure
    # it just made stale instead of building a snapshot that holds both.
    awaiting = engine.awaiting_real_usage_after_compression is True
    used = 0 if awaiting else used
    window = max(0, plan.context_window)
    count = _int(engine.compression_count) or 0
    return ContextSnapshot(
        prompt_tokens=used, context_window=window, threshold_tokens=plan.threshold_tokens,
        usage_ratio=used / window if window else 0.0, compression_count=count, strategy=plan.strategy,
        source=context_display_source(engine) if used else "provider_usage",
        awaiting_real_usage=awaiting,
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
    if isinstance(engine, SnapshotSource) or not isinstance(engine, ContextEngine):
        return engine_snapshot(engine)
    return engine_snapshot(engine, plan=route_plan_for_agent(agent, compressor=engine))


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
    if engine is None:  # a compute host's reply: only its summary is known here
        if aborted:
            return CompactionOutcome.of("skipped", reason="aborted", aborted=True)
        return CompactionOutcome.of("skipped" if noop else "committed",
                                    before_tokens=None if noop or tokens is None else tokens[0],
                                    after_tokens=None if noop or tokens is None else tokens[1])
    count = engine_outcome(engine).compression_count
    native = (not aborted and noop and count is not None and count_before is not None and count > count_before)
    return engine_outcome(engine, committed=native or not (aborted or noop), tokens=None if native else tokens)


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
    ``status.update`` payload (``kind``, ``text`` and, on the closing edge, ``outcome``).

    ``owner`` (the session record) carries ``MANUAL_EDGES_OWNER_KEY`` while pinned edges are open, so the host drops
    the engine's own untyped ``compacted`` callback: a forced terminal (a rejected attempt) would otherwise reach a
    viewer before the typed closing edge and settle the ``/compress`` as a success."""

    def __init__(self, emit: Callable[[dict[str, str]], Any], message_count: int,
                 owner: dict[str, Any] | None = None) -> None:
        from agent.compaction.facts import CompactionOutcome

        self.emit, self.count, self.pinned, self.owner = emit, message_count, message_count >= 4, owner
        self.outcome = CompactionOutcome.of("failed_transient")

    def skip(self) -> None:
        """Nothing ran here (another holder is compacting this session)."""
        self.outcome = self.outcome.of("skipped")

    def __enter__(self) -> ManualCompactionEdges:
        if self.pinned:
            if self.owner is not None:
                self.owner[MANUAL_EDGES_OWNER_KEY] = True
            self.emit(manual_compacting_status(self.count, timestamp=time.time()))
        return self

    def __exit__(self, *_exc: object) -> None:
        if self.pinned:
            if self.owner is not None:
                self.owner.pop(MANUAL_EDGES_OWNER_KEY, None)
            self.emit(manual_compaction_done_status(self.outcome, timestamp=time.time()))


# --- agent_init_compression_notice --------------------------------------------------------------------

def offer_codex_native_compaction(agent: Any) -> None:
    """Old installers wrote false. Never guess whether the user chose it."""
    from agent.compaction.modes.native import is_codex_compaction_route
    from agent.oneshot_footprint import agent_is_oneshot
    from hermes_constants import get_hermes_home

    from agent.compaction.host_views import agent_platform, compaction_config_of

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


def _build_codex_gpt5_autoraise_notice(
    autoraise: dict[str, Any], context_length: Optional[int] = None
) -> str:
    """One-time notice when Codex gpt-5.x raises compaction (``autoraise``: model/from/to).

    ``context_length`` is the live-resolved window (Codex's catalog shifts server-side) so the
    banner reports what this session got. Printed for CLI and replayed via status_callback for
    gateway users, so it must be self-contained and include the exact opt-back-out command.
    """
    model = str(autoraise.get("model") or "gpt-5.4/5.5").strip().lower().rsplit("/", 1)[-1]
    if isinstance(context_length, int) and context_length > 0:
        cap = f"{round(context_length / 1000)}K"
    else:
        # Static fallback: codex-spark is natively 128K; gpt-5.4/5.5/5.6 are capped at 272K.
        cap = "128K" if model.startswith("gpt-5.3-codex-spark") else "272K"
    from_pct = round(autoraise["from"] * 100)
    to_pct = round(autoraise["to"] * 100)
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
    """Notice identity keyed on what it displays (model + from→to percentages).

    An unchanged threshold stays silent across restarts; a changed global threshold or a
    different autoraised Codex model re-notifies once.
    """
    model = str(autoraise.get("model") or "").strip().lower().rsplit("/", 1)[-1]
    from_pct = round(float(autoraise["from"]) * 100)
    to_pct = round(float(autoraise["to"]) * 100)
    return f"{model}:{from_pct}:{to_pct}"


def _codex_gpt55_autoraise_notice_seen(autoraise: dict[str, Any]) -> bool:
    """True if this exact notice was already shown for this profile (unreadable = unseen)."""
    try:
        current = _codex_gpt55_autoraise_notice_state(autoraise)
        return _codex_gpt55_autoraise_notice_marker().read_text(
            encoding="utf-8"
        ).strip() == current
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

    cc = agent.context_compressor
    plan = route_plan_for_agent(agent, compressor=cc)
    if plan.strategy == "disabled":
        return f"📊 Context limit: {plan.context_window:,} tokens (auto-compression disabled)"
    # The active engine's own ratio: a plugin's differs from the configured one.
    pct = plan.threshold_percent or configured_ratio
    # Name the cap only when it is what set the trigger; on small windows the ratio already sits below it.
    cap_note = f" (capped at {plan.threshold_cap:,} tokens)" if plan.threshold_cap is not None else ""
    return (f"📊 Context limit: {plan.context_window:,} tokens "
            f"(compress at {int(pct * 100)}% = {plan.threshold_tokens:,}{cap_note})")


def _emit_compression_summary(agent, cs):
    # Codex autoraise notice: once per profile/config state (persisted marker; the gateway
    # rebuilds the agent per message). The display gate hides the banner, not the autoraise.
    _autoraise = agent._compression_threshold_autoraised or {}
    _autoraise_notice = None
    if (
        # A change in the raised threshold (or the autoraised model) updates the marker state and
        # re-notifies once. The config display gate (compression.codex_gpt55_autoraise_notice) still
        # suppresses the banner entirely without disabling the threshold autoraise. See #54432.
        bool(_autoraise)
        and cs.enabled
        and cs.autoraise_notice_enabled
        and not _codex_gpt55_autoraise_notice_seen(_autoraise)
    ):
        from agent.compaction.route_plan import route_plan_for_agent

        _autoraise_notice = _build_codex_gpt5_autoraise_notice(
            _autoraise, context_length=route_plan_for_agent(agent).context_window or None
        )

    if not agent.quiet_mode:
        print(compaction_banner(agent, configured_ratio=cs.threshold))
        # Gateway users get the same text via _compression_warning on turn 1.
        if _autoraise_notice:
            agent._safe_print(_autoraise_notice, diagnostic=True)

    # status_callback isn't wired yet: stash for replay on the first turn; mark shown so
    # repeated inits stay silent.
    agent._compression_warning = _autoraise_notice
    if _autoraise_notice:
        _record_codex_gpt55_autoraise_notice(_autoraise)
    # Feasibility check deferred to the first turn near threshold (eager costs ~400ms cold).
    agent._compression_feasibility_checked = False
