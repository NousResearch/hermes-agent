"""Content-free per-attempt compression telemetry: the compressor's attempt record (``CompressionTelemetryMixin``)
and the facade's attempt log line, Relay mark and shared metric.

``context_compressor`` and ``conversation_compression`` import this at module level, so it must never import
either at module level (import cycle); importing it loads only the standard library.
"""

from __future__ import annotations

import copy
import json
import logging
import time
import uuid
from typing import TYPE_CHECKING, Any

logger = logging.getLogger("agent.compaction.conversation_compression")
# The summary's logger, so its "dispatched" and "finished" lines sit together.
_summary_logger = logging.getLogger("agent.compaction.summary")

_Record = dict[str, Any]

# Measurements a phase fills in later; unknown until then.
_UNMEASURED = (
    "protected_head_tokens", "protected_tail_tokens", "middle_window_tokens", "aux_prompt_tokens",
    "aux_output_reservation", "effective_aux_context", "fit_margin", "total_duration_ms", "aux_call_duration_ms",
    "queue_wait_ms", "prompt_build_ms", "time_to_first_progress_ms", "summary_generation_ms", "commit_ms",
    "failure_class", "summary_input_chars", "summary_input_sampled_chars", "summary_input_omitted_chars",
    "summary_input_record_count", "summary_input_sampled_record_count", "summary_input_elided_record_count",
    "summary_output_chars", "messages_before", "messages_after", "tokens_before", "tokens_after",
    "tokens_reclaimed", "token_count_method", "tool_results_pruned", "reasoning_items_pruned",
)
# Wait and generation phases accumulate across retries; the rest are point readings.
_PHASE_ACCUMULATES = {
    "queue_wait_ms": True, "prompt_build_ms": False, "time_to_first_progress_ms": False,
    "summary_generation_ms": True, "commit_ms": False,
}
# Caller-side abort verdicts that only restate an outcome the compressor already classified more precisely
# (``no_compressible_window``, ``summary_auth_failure``, ...): the emitter keeps the compressor's class for these,
# so the attempt log says WHY, not just THAT (#131412). Every other caller label names an event the compressor
# cannot see (fence cancelled, superseded, rollback, pool saturated, ...) and still wins.
_GENERIC_ABORT_VERDICTS = frozenset({"no_progress", "summary_generation_aborted"})
# Fields describing the rewritten transcript; the input-side counts (messages_before, tokens_before) stay.
_CANDIDATE_EFFECT_FIELDS = ("messages_after", "tokens_after", "tokens_reclaimed", "items_dropped", "summary_output_chars")


def _safe_int(value: Any) -> int | None:
    """Best-effort integer coercion for telemetry fields."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _elapsed_ms(started_at: float) -> int:
    return int((time.monotonic() - started_at) * 1000)


def _rough_tokens(messages: list[_Record]) -> int:
    from agent.model_metadata import estimate_messages_tokens_rough

    return estimate_messages_tokens_rough(messages)


def _effect(messages_before: int, tokens_before: int, after: list[_Record]) -> _Record:
    """What a rewrite did. Both token counts are rough message-only estimates (system prompt and tool schemas
    excluded), so they compare like for like."""
    tokens_after = _rough_tokens(after)
    return {
        "messages_before": messages_before, "messages_after": len(after), "tokens_before": tokens_before,
        "tokens_after": tokens_after, "tokens_reclaimed": tokens_before - tokens_after,
        "token_count_method": "estimate_rough",
    }


def _add_phase_timings(telemetry: _Record, timings: _Record) -> None:
    for key in _PHASE_ACCUMULATES.keys() & timings.keys():
        value = _safe_int(timings[key])
        accumulate = _PHASE_ACCUMULATES[key] and value is not None
        telemetry[key] = (telemetry.get(key) or 0) + value if accumulate else value


class CompressionTelemetryMixin:
    """Per-attempt telemetry dict: seeded at attempt start, filled by each compression phase."""

    if TYPE_CHECKING:  # supplied by the host compressor (ContextCompressor)
        provider: str
        model: str
        context_length: int
        threshold_tokens: int

    # Per-attempt state the host compressor resets on construction and session end; read as declared
    # attributes so an object that never ran an attempt reads the same empty values.
    _compression_telemetry_seed: _Record | None = None
    _active_compression_telemetry: _Record | None = None
    _last_compression_telemetry: _Record | None = None
    _last_summary_fallback_used: bool = False
    _last_summary_dropped_count: int = 0
    _last_aux_model_failure_model: str | None = None
    _last_aux_model_failure_error: str | None = None

    def _begin_compression_telemetry(
        self, *, current_tokens: int | None, attempt_id: str | None = None, session_id: str | None = None,
        trigger_source: str | None = None,
    ) -> _Record:
        """Initialize content-free per-attempt compression telemetry."""
        seed = self._compression_telemetry_seed or {}
        telemetry: _Record = {
            **dict.fromkeys(_UNMEASURED),
            "event": "compression_attempt", "attempt_id": attempt_id or seed.get("attempt_id") or uuid.uuid4().hex,
            "session_id": session_id or seed.get("session_id") or "",
            "trigger_source": trigger_source or seed.get("trigger_source") or "unknown",
            "overflow_reason": seed.get("overflow_reason"),
            "main_provider": self.provider or "", "main_model": self.model or "",
            "main_context_limit": _safe_int(self.context_length),
            "current_estimated_tokens": _safe_int(current_tokens),
            "effective_threshold": _safe_int(self.threshold_tokens),
            "aux_provider": "", "aux_model": "", "prellm_skip_count": 0, "chunking": False, "chunk_count": 0,
            "fallback_used": False, "commit_status": "unknown", "split_status": "unknown",
            # Candidate effect is captured by the compressor, then replaced with the exact committed shape.
            "method": "none", "items_dropped": 0, "has_focus_topic": False,
            # True when the summary came from an opt-in prepared (background) pass (compression.prepare_ahead).
            "prepared_summary": False,
        }
        self._active_compression_telemetry = self._last_compression_telemetry = telemetry
        return telemetry

    def _record_summary_output(self, summary: str | None) -> None:
        """Measure the augmented iterative base before handoff framing and commit-time salvage."""
        telemetry = self._active_compression_telemetry
        if telemetry is not None and isinstance(summary, str):
            telemetry["summary_output_chars"] = len(summary)

    def _record_compression_regions(
        self, *, head_messages: list[_Record], middle_messages: list[_Record],
        tail_messages: list[_Record],
    ) -> None:
        telemetry = self._active_compression_telemetry
        if telemetry is not None:
            telemetry["protected_head_tokens"] = _rough_tokens(head_messages)
            telemetry["middle_window_tokens"] = _rough_tokens(middle_messages)
            telemetry["protected_tail_tokens"] = _rough_tokens(tail_messages)

    def _record_aux_compression_call(
        self, *, prompt_messages: list[_Record], max_tokens: int | None, duration_ms: int,
        aux_provider: str | None = None, aux_model: str | None = None,
        effective_aux_context: int | None = None, phase_timings: _Record | None = None,
        aux_route: _Record | None = None,
    ) -> None:
        from agent.model_metadata_token_memo import forget_message_token_memo

        if aux_route is not None:
            # The route call_llm recorded, with no stand-in; "dispatched" can't know it yet (#143576).
            _summary_logger.info(
                "Compression summary call finished: provider=%s model=%s duration_ms=%s",
                aux_route.get("provider") or "unknown", aux_route.get("model") or "unknown", duration_ms,
            )
            aux_provider = aux_route.get("provider") or self.provider or ""

        telemetry = self._active_compression_telemetry
        if telemetry is None:
            return
        prompt_tokens, reserved = _rough_tokens(prompt_messages), _safe_int(max_tokens)
        # The summary prompt is built fresh per attempt and never estimated again; don't let the memo pin it.
        forget_message_token_memo(prompt_messages)
        telemetry.update(aux_prompt_tokens=prompt_tokens, aux_output_reservation=reserved)
        named = {"aux_provider": aux_provider, "aux_model": aux_model}
        telemetry.update({key: value for key, value in named.items() if value})
        if effective_aux_context is not None:
            telemetry["effective_aux_context"] = _safe_int(effective_aux_context)
        if telemetry["effective_aux_context"] is not None:
            telemetry["fit_margin"] = telemetry["effective_aux_context"] - prompt_tokens - (reserved or 0)
        telemetry["aux_call_duration_ms"] = (telemetry.get("aux_call_duration_ms") or 0) + max(0, int(duration_ms))
        _add_phase_timings(telemetry, phase_timings or {})

    def _note_aux_route_fallback(self, route: dict[str, str]) -> None:
        """``call_llm`` answered the summary from a fallback route after the configured one failed (dead
        endpoint, quota): record it like the compressor's own main-model fallback, so telemetry says
        ``fallback_used`` and, when the main model answered, the user is told their compression model is broken."""
        failed_model = route.get("failed_model")
        if not failed_model:
            return
        telemetry = self._active_compression_telemetry
        if telemetry is not None:
            telemetry["fallback_used"] = True
            telemetry["failure_class"] = telemetry.get("failure_class") or "aux_model_fallback"
        # The user warning says "summarised with your main model": only the main-agent route earns it, never a
        # fallback_chain entry that happens to share the model name on another provider.
        if str(route.get("fallback_label") or "").startswith("main-agent("):
            self._last_aux_model_failure_model = failed_model
            failure = route.get("failure") or "unknown error"
            self._last_aux_model_failure_error = failure if len(failure) <= 220 else failure[:217].rstrip() + "..."

    def _compression_method(self) -> str:
        """How the summary that replaced the middle window was produced."""
        if self._last_summary_fallback_used:
            return "deterministic_fallback"
        return "aux_fallback_main" if self._last_aux_model_failure_error else "llm_summary"

    def _record_compression_effect(
        self, messages_before: int, compressed: list[_Record], tokens_before: int, tool_results_pruned: int,
        reasoning_items_pruned: int,
    ) -> None:
        """Record what a finished candidate rewrite did."""
        telemetry = self._active_compression_telemetry
        if telemetry is not None:
            telemetry.update(
                _effect(messages_before, tokens_before, compressed), method=self._compression_method(),
                items_dropped=self._last_summary_dropped_count or 0, tool_results_pruned=tool_results_pruned,
                reasoning_items_pruned=reasoning_items_pruned,
            )

    def _record_committed_compression_effect(
        self, messages_before: list[_Record], messages_after: list[_Record],
    ) -> None:
        """Replace candidate counts with the exact transcript shape that crossed the commit boundary."""
        telemetry = self._active_compression_telemetry
        if telemetry is not None:
            telemetry.update(_effect(len(messages_before), _rough_tokens(messages_before), messages_after))


def _snapshot_compression_effect_input(messages: list, verbatim_tail: list | None) -> list | None:
    """Content-only snapshot for final effect accounting; telemetry must never break compression."""
    if not verbatim_tail:
        return messages
    try:
        from hermes_cli.partial_compress import rejoin_compressed_head_and_tail

        return rejoin_compressed_head_and_tail(messages, copy.deepcopy(verbatim_tail))
    except Exception:
        logger.debug("failed to snapshot compression effect input", exc_info=True)
        return None


def _record_committed_attempt_effect(
    agent: Any, messages_before: list | None, messages_after: list, verbatim_tail: list | None, split_status: str,
) -> None:
    """Finalize effect fields from the transcript shape that crossed the commit boundary."""
    if messages_before is None:
        return
    try:
        if verbatim_tail and split_status == "not_applicable":
            from hermes_cli.partial_compress import rejoin_compressed_head_and_tail

            # Without a SessionDB, the manual-compression caller performs this rejoin after compress_context returns.
            messages_after = rejoin_compressed_head_and_tail(messages_after, verbatim_tail)
        engine = agent.context_compressor
        if isinstance(engine, CompressionTelemetryMixin):
            engine._record_committed_compression_effect(messages_before, messages_after)
    except Exception:
        logger.debug("failed to record committed compression effect", exc_info=True)


def _attempt_seed(
    agent: Any, *, attempt_began: bool = True, attempt_seed: _Record | None = None,
) -> _Record:
    """This attempt's id, the session it started in, and its trigger.

    ``attempt_seed`` is the attempt's own copy and wins: the agent's current-attempt fields belong to the newest
    attempt, so a stalled attempt unwinding after its fallback began would otherwise log the fallback's identity.
    An emit with no attempt begun (pool saturation) gets a fresh id and an unknown trigger."""
    if attempt_seed:
        return dict(attempt_seed)
    from agent.compaction.host_views import agent_session_id, compaction_attempt_id

    return {
        "attempt_id": (attempt_began and compaction_attempt_id(agent)) or uuid.uuid4().hex,
        "session_id": agent_session_id(agent) or "", "trigger_source": "unknown",
    }


def _log_attempt_record(payload: _Record) -> None:
    """The one attempt log line (stable prefix: log tooling parses it)."""
    logger.info("context compression attempt telemetry: %s", json.dumps(payload, sort_keys=True, separators=(",", ":")))


def _attribute(payload: _Record, ledger: CompressionTelemetryMixin | None, failure_class: str | None) -> None:
    """Settle the failure class and fallback flag; only *ledger* (this attempt's own record) has a say."""
    known = payload.get("failure_class") if ledger is not None and failure_class in _GENERIC_ABORT_VERDICTS else None
    if failure_class and not known:
        payload["failure_class"] = failure_class
    flagged = ledger is not None and (ledger._last_summary_fallback_used or ledger._last_aux_model_failure_model)
    payload["fallback_used"] = bool(payload.get("fallback_used") or flagged)


def _own_ledger(agent: Any, attempt_id: str) -> CompressionTelemetryMixin | None:
    """The built-in compressor while its record is still THIS attempt's. Before dispatch it holds the previous
    attempt's dict, a pre-commit restore puts it back, and a newer attempt may have seeded its own: an emit then
    describes its attempt from the seed, never another's numbers or fallback flags."""
    engine = agent.context_compressor
    last = engine._last_compression_telemetry if isinstance(engine, CompressionTelemetryMixin) else None
    return engine if last is not None and last.get("attempt_id") == attempt_id else None


def _finish_shared_metrics(agent: Any, payload: _Record, attempt_id: str) -> None:
    """Close the attempt's shared metric, and the prepared-summary one when its splice never committed."""
    from agent.compaction.protocols import PreparedEngine
    from agent.compaction.route_plan import engine_policy
    from hermes_cli.observability.shared_metrics_events import finish_compression_attempt

    compressor, failure = agent.context_compressor, payload.get("failure_class")
    window = engine_policy(compressor).context_length if compressor is not None else None
    finish_compression_attempt(payload["commit_status"], failure, window or None, agent=agent)
    if payload["commit_status"] == "committed":
        return
    state = compressor.prepared_compaction if isinstance(compressor, PreparedEngine) else None
    if payload.get("prepared_summary") or (state is not None and state.spliced_attempt_id == attempt_id):
        from hermes_cli.observability.shared_metrics_prepared_compaction import record_prepared_compaction

        record_prepared_compaction("compaction_failed", failure_class=failure or "")


def _emit_compression_attempt_telemetry(
    agent: Any, *, started_at: float, commit_status: str, split_status: str, failure_class: str | None = None,
    commit_started_at: float | None = None, include_last_telemetry: bool = True,
    attempt_seed: _Record | None = None, history_rewritten: bool | None = None,
) -> None:
    """Emit one content-free JSON log line for a compression attempt.

    ``include_last_telemetry=False`` is for emits that fire without an attempt having begun
    (pool-saturation refusals): they must not hydrate from the previous attempt's numbers.
    ``history_rewritten`` (commit path only) says whether the returned transcript replaced the input, which
    a split that failed after publishing the compacted history still did."""
    from agent.compaction.ui.display import publish_attempt

    try:
        seed = _attempt_seed(agent, attempt_began=include_last_telemetry, attempt_seed=attempt_seed)
        ledger = _own_ledger(agent, seed["attempt_id"]) if include_last_telemetry else None
        own = (ledger._last_compression_telemetry if ledger is not None else None) or {**seed, "method": "none"}
        payload: _Record = {
            "event": "compression_attempt", "route": "hermes", "session_id": seed["session_id"], "chunking": False,
            "chunk_count": 0, **own,
            "total_duration_ms": _elapsed_ms(started_at), "commit_status": commit_status, "split_status": split_status,
        }
        if history_rewritten is not None:
            payload["history_rewritten"] = history_rewritten
        if commit_status != "committed" and not history_rewritten:
            # A refused or rolled-back candidate never reached the transcript: report no effect it did not have.
            for key in _CANDIDATE_EFFECT_FIELDS:
                payload.pop(key, None)
        if commit_started_at is not None:
            own["commit_ms"] = payload["commit_ms"] = max(0, _elapsed_ms(commit_started_at))
        _attribute(payload, ledger, failure_class)
        _log_attempt_record(payload)
        publish_attempt(agent, payload)
        _finish_shared_metrics(agent, payload, seed["attempt_id"])
    except Exception as exc:
        logger.debug("failed to emit compression attempt telemetry: %s", exc, exc_info=True)


def _emit_aborted_attempt_telemetry(
    agent: Any, started_at: float, failure_class: str | None, attempt_seed: _Record | None = None,
) -> None:
    _emit_compression_attempt_telemetry(
        agent, started_at=started_at, commit_status="aborted", split_status="aborted", failure_class=failure_class,
        attempt_seed=attempt_seed,
    )


def _emit_bypassed_attempt_telemetry(
    agent: Any, started_at: float, *, commit_status: str, failure_class: str | None, approx_tokens: Any,
    route: str = "hermes", method: str = "none", attempt_seed: _Record | None = None,
) -> None:
    """Log one attempt that never reached the local compressor: an automatic gate blocked it, Codex owns the
    thread, or the session lease showed another path already owns the work. The compressor's telemetry still
    describes an earlier attempt, so this record starts from the attempt seed. Shared metrics have never
    counted these exits and still do not."""
    from agent.compaction import host_views
    from agent.compaction.protocols import EngineSizing
    from agent.compaction.ui.display import publish_attempt

    try:
        engine = host_views.agent_engine(agent)
        # Private caches only: the public properties can trigger a synchronous context-length probe.
        window, threshold = (
            (engine._resolved_context_length, engine._threshold_tokens) if isinstance(engine, EngineSizing) else (None, None))
        payload = {
            "event": "compression_attempt", "route": route, "method": method, "failure_class": failure_class,
            **_attempt_seed(agent, attempt_seed=attempt_seed),
            "main_provider": host_views.agent_provider(agent), "main_model": host_views.agent_model(agent),
            "main_context_limit": window, "effective_threshold": threshold,
            "current_estimated_tokens": approx_tokens if isinstance(approx_tokens, int) else None,
            "total_duration_ms": _elapsed_ms(started_at), "commit_status": commit_status,
            "split_status": "not_applicable", "fallback_used": False,
        }
        _log_attempt_record(payload)
        publish_attempt(agent, payload)
    except Exception as exc:
        logger.debug("failed to emit compression attempt telemetry: %s", exc, exc_info=True)
    finally:
        # compress_context opened the thread-local shared-metric lifecycle before reaching this exit; retire it,
        # or an unrelated pool-saturation emit on the same thread can consume its trigger and token count.
        try:
            from hermes_cli.observability.shared_metrics_events import discard_compression_attempt

            discard_compression_attempt()
        except Exception:
            logger.debug("failed to discard bypassed compression metric", exc_info=True)


def _emit_blocked_attempt_telemetry(
    agent: Any, started_at: float, approx_tokens: Any, attempt_seed: _Record | None, reason: str,
) -> None:
    """Record an automatic attempt the breaker gate refused for ``reason`` (the gate's block reason). The class keeps
    only the guard's name (``blocked:cooldown``, ``blocked:structural_backoff``, ``blocked:ineffective``), never its
    seconds."""
    _emit_bypassed_attempt_telemetry(
        agent, started_at, commit_status="blocked", failure_class=f"blocked:{reason.split(':', 1)[0]}",
        approx_tokens=approx_tokens, attempt_seed=attempt_seed,
    )
