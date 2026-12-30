"""Content-free per-attempt compression telemetry for ``ContextCompressor`` and the compression facade.

One module that no release or canary shipped (see ``agent.compaction.ui.display``). Importing it loads
only the standard library; ``agent/compaction/context_compressor.py`` and ``agent/compaction/conversation_compression.py``
import it at module level, so it must never import either at module level (import cycle).

Sections, in order, named after the modules they were: the compressor's attempt record
(``context_compressor_telemetry``) and the facade's attempt log line, Relay mark and shared metric
(``conversation_compression_telemetry``).
"""

from __future__ import annotations

import copy
import json
import logging
import time
import uuid
from typing import TYPE_CHECKING, Any


# --- context_compressor_telemetry ---------------------------------------------------------------------

def _safe_int(value: Any) -> int | None:
    """Best-effort integer coercion for telemetry fields."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class CompressionTelemetryMixin:
    """Per-attempt telemetry dict: seeded at attempt start, filled by each compression phase."""

    if TYPE_CHECKING:  # supplied by the host compressor (ContextCompressor)
        provider: str
        model: str
        context_length: int
        threshold_tokens: int

    # Per-attempt state the host compressor resets on construction and session end; read as declared
    # attributes so an object that never ran an attempt reads the same empty values.
    _compression_telemetry_seed: dict[str, Any] | None = None
    _active_compression_telemetry: dict[str, Any] | None = None
    _last_compression_telemetry: dict[str, Any] | None = None
    _last_summary_fallback_used: bool = False
    _last_summary_dropped_count: int = 0
    _last_aux_model_failure_model: str | None = None
    _last_aux_model_failure_error: str | None = None

    def _begin_compression_telemetry(
        self, *, current_tokens: int | None, attempt_id: str | None = None, session_id: str | None = None,
        trigger_source: str | None = None,
    ) -> dict[str, Any]:
        """Initialize content-free per-attempt compression telemetry."""
        seed = self._compression_telemetry_seed
        seed = seed if isinstance(seed, dict) else {}
        attempt_id = attempt_id or seed.get("attempt_id")
        session_id = session_id or seed.get("session_id")
        trigger_source = trigger_source or seed.get("trigger_source")
        telemetry: dict[str, Any] = {
            "event": "compression_attempt", "attempt_id": attempt_id or uuid.uuid4().hex,
            "session_id": session_id or "", "trigger_source": trigger_source or "unknown",
            "overflow_reason": seed.get("overflow_reason"),
            "main_provider": self.provider or "", "main_model": self.model or "",
            "main_context_limit": _safe_int(self.context_length),
            "current_estimated_tokens": _safe_int(current_tokens),
            "effective_threshold": _safe_int(self.threshold_tokens), "protected_head_tokens": None,
            "protected_tail_tokens": None, "middle_window_tokens": None, "prellm_skip_count": 0,
            "aux_prompt_tokens": None, "aux_output_reservation": None, "aux_provider": "", "aux_model": "",
            "effective_aux_context": None, "fit_margin": None, "chunking": False, "chunk_count": 0,
            "total_duration_ms": None, "aux_call_duration_ms": None, "queue_wait_ms": None, "prompt_build_ms": None,
            "time_to_first_progress_ms": None, "summary_generation_ms": None, "commit_ms": None,
            "fallback_used": False, "commit_status": "unknown", "split_status": "unknown", "failure_class": None,
            "failed_aux_provider": None, "failed_aux_model": None, "failure_reason": None,
            "failure_error_type": None, "failure_status_code": None, "result_estimated_tokens": None,
            # Lean-sampling coverage (filled by _record_summary_input_coverage; None on the legacy path).
            "summary_input_chars": None, "summary_input_sampled_chars": None, "summary_input_omitted_chars": None,
            "summary_input_record_count": None, "summary_input_sampled_record_count": None,
            "summary_input_elided_record_count": None,
            "summary_output_chars": None,
            # Candidate effect is captured by the compressor, then replaced with the exact committed shape.
            "method": "none", "items_dropped": 0, "messages_before": None, "messages_after": None,
            "tokens_before": None, "tokens_after": None, "tokens_reclaimed": None, "token_count_method": None,
            "tool_results_pruned": None, "reasoning_items_pruned": None, "has_focus_topic": False,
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
        self, *, head_messages: list[dict[str, Any]], middle_messages: list[dict[str, Any]],
        tail_messages: list[dict[str, Any]],
    ) -> None:
        from agent.model_metadata import estimate_messages_tokens_rough

        telemetry = self._active_compression_telemetry
        if isinstance(telemetry, dict):
            telemetry["protected_head_tokens"] = estimate_messages_tokens_rough(head_messages)
            telemetry["middle_window_tokens"] = estimate_messages_tokens_rough(middle_messages)
            telemetry["protected_tail_tokens"] = estimate_messages_tokens_rough(tail_messages)

    def _record_aux_compression_call(
        self, *, prompt_messages: list[dict[str, Any]], max_tokens: int | None, duration_ms: int,
        aux_provider: str | None = None, aux_model: str | None = None,
        effective_aux_context: int | None = None, phase_timings: dict[str, Any] | None = None,
    ) -> None:
        from agent.model_metadata import estimate_messages_tokens_rough
        from agent.model_metadata_token_memo import forget_message_token_memo

        telemetry = self._active_compression_telemetry
        if not isinstance(telemetry, dict):
            return
        telemetry["aux_prompt_tokens"] = estimate_messages_tokens_rough(prompt_messages)
        # The summary prompt is built fresh per attempt and never estimated again; don't let the memo pin it.
        forget_message_token_memo(prompt_messages)
        telemetry["aux_output_reservation"] = _safe_int(max_tokens)
        if aux_provider:
            telemetry["aux_provider"] = aux_provider
        if aux_model:
            telemetry["aux_model"] = aux_model
        if effective_aux_context is not None:
            telemetry["effective_aux_context"] = _safe_int(effective_aux_context)
        if telemetry["effective_aux_context"] is not None and telemetry["aux_prompt_tokens"] is not None:
            telemetry["fit_margin"] = (telemetry["effective_aux_context"] - telemetry["aux_prompt_tokens"]
                                       - (telemetry["aux_output_reservation"] or 0))
        telemetry["aux_call_duration_ms"] = (telemetry.get("aux_call_duration_ms") or 0) + max(0, int(duration_ms))
        for key in ("queue_wait_ms", "prompt_build_ms", "time_to_first_progress_ms", "summary_generation_ms", "commit_ms"):
            if not isinstance(phase_timings, dict) or key not in phase_timings:
                continue
            value = _safe_int(phase_timings[key])
            # Wait and generation phases accumulate across retries; the rest are point readings.
            accumulate = key in {"queue_wait_ms", "summary_generation_ms"} and value is not None
            telemetry[key] = (telemetry.get(key) or 0) + value if accumulate else value

    def _record_summary_failure_telemetry(
        self, *, route_info: dict[str, str], reason: str, error_type: str, status_code: Any,
    ) -> None:
        """Keep the first failure's diagnostics together across retries."""
        telemetry = self._active_compression_telemetry
        if telemetry is None or telemetry.get("failure_error_type") is not None:
            return
        provider = (route_info.get("provider") or "").strip() or None
        model = (route_info.get("model") or "").strip() or None
        if provider in (None, telemetry.get("main_provider")) and model in (None, telemetry.get("main_model")):
            provider = model = None
        telemetry.update(
            failed_aux_provider=provider, failed_aux_model=model, failure_reason=reason,
            failure_error_type=error_type, failure_status_code=_safe_int(status_code),
        )

    def _note_aux_route_fallback(self, route: dict[str, str]) -> None:
        """``call_llm`` answered the summary from a fallback route after the configured one failed (dead
        endpoint, quota): record it like the compressor's own main-model fallback, so telemetry says
        ``fallback_used`` and, when the main model answered, the user is told their compression model is broken."""
        failed_model = route.get("failed_model")
        if not failed_model:
            return
        telemetry = self._active_compression_telemetry
        if isinstance(telemetry, dict):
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
        if self._last_aux_model_failure_error:
            return "aux_fallback_main"
        return "llm_summary"

    def _record_compression_effect(
        self, messages_before: int, compressed: list[dict[str, Any]], tokens_before: int, tool_results_pruned: int,
        reasoning_items_pruned: int,
    ) -> None:
        """Record what a finished rewrite did. ``tokens_before`` and the after count are rough message-only
        estimates (system prompt and tool schemas excluded), so they compare like for like."""
        from agent.model_metadata import estimate_messages_tokens_rough

        telemetry = self._active_compression_telemetry
        if not isinstance(telemetry, dict):
            return
        tokens_after = estimate_messages_tokens_rough(compressed)
        telemetry.update(
            method=self._compression_method(), items_dropped=self._last_summary_dropped_count or 0,
            messages_before=messages_before, messages_after=len(compressed), tokens_before=tokens_before,
            tokens_after=tokens_after, tokens_reclaimed=tokens_before - tokens_after,
            token_count_method="estimate_rough", tool_results_pruned=tool_results_pruned,
            reasoning_items_pruned=reasoning_items_pruned,
        )

    def _record_committed_compression_effect(
        self, messages_before: list[dict[str, Any]], messages_after: list[dict[str, Any]],
    ) -> None:
        """Replace candidate counts with the exact transcript shape that crossed the commit boundary."""
        from agent.model_metadata import estimate_messages_tokens_rough

        telemetry = self._active_compression_telemetry
        if not isinstance(telemetry, dict):
            return
        tokens_before = estimate_messages_tokens_rough(messages_before)
        tokens_after = estimate_messages_tokens_rough(messages_after)
        telemetry.update(
            messages_before=len(messages_before), messages_after=len(messages_after),
            tokens_before=tokens_before, tokens_after=tokens_after,
            tokens_reclaimed=tokens_before - tokens_after, token_count_method="estimate_rough",
        )


# --- conversation_compression_telemetry ---------------------------------------------------------------

logger = logging.getLogger("agent.compaction.conversation_compression")


# Caller-side abort verdicts that only restate an outcome the compressor already classified more precisely:
# ``no_progress`` ("the transcript came back unchanged") covers the structural no-ops
# (``no_compressible_window``, ``insufficient_messages``, ``empty_post_handoff_window``) and
# ``summary_generation_aborted`` covers the terminal summary failures (``summary_auth_failure``,
# ``summary_overload_failure``, ...). The emitter keeps the compressor's class for these so the attempt log
# says WHY, not just THAT (#131412). Every other caller label names an event the compressor cannot see
# (fence cancelled, superseded, rollback, pool saturated, ...) and still wins.
_GENERIC_ABORT_VERDICTS = frozenset({"no_progress", "summary_generation_aborted"})


def _snapshot_compression_effect_input(messages: list, verbatim_tail: list | None) -> list | None:
    """Content-only snapshot for final effect accounting; telemetry must never break compression."""
    try:
        if not verbatim_tail:
            return messages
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
    agent: Any, *, attempt_began: bool = True, attempt_seed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """This attempt's id, the session it started in, and its trigger.

    ``attempt_seed`` is the attempt's own copy and wins: the agent's current-attempt fields belong to the newest
    attempt, so a stalled attempt unwinding after its fallback began would otherwise log the fallback's identity.
    An emit with no attempt begun (pool saturation) gets a fresh id and an unknown trigger."""
    if attempt_seed:
        return dict(attempt_seed)
    from agent.compaction.host_views import agent_session_id, compaction_attempt_id

    attempt_id = compaction_attempt_id(agent) if attempt_began else None
    return {
        "attempt_id": attempt_id or uuid.uuid4().hex, "session_id": agent_session_id(agent) or "",
        "trigger_source": "unknown",
    }


def _log_attempt_record(payload: dict[str, Any]) -> None:
    """The one attempt log line (stable prefix: log tooling parses it)."""
    logger.info("context compression attempt telemetry: %s", json.dumps(payload, sort_keys=True, separators=(",", ":")))


# Fields describing the rewritten transcript; the input-side counts (messages_before, tokens_before) stay.
_CANDIDATE_EFFECT_FIELDS = (
    "messages_after", "tokens_after", "tokens_reclaimed", "items_dropped", "summary_output_chars",
    "result_estimated_tokens",
)


def _emit_compression_attempt_telemetry(
    agent: Any, *, started_at: float, commit_status: str, split_status: str, failure_class: str | None = None,
    commit_started_at: float | None = None, include_last_telemetry: bool = True,
    attempt_seed: dict[str, Any] | None = None, history_rewritten: bool | None = None,
    result_estimated_tokens: int | None = None,
) -> None:
    """Emit one content-free JSON log line for a compression attempt.

    ``include_last_telemetry=False`` is for emits that fire without an attempt having begun
    (pool-saturation refusals): they must not hydrate from the previous attempt's numbers.
    ``attempt_seed`` is the emitting attempt's own seed (see ``_attempt_seed``).
    ``history_rewritten`` (commit path only) says whether the returned transcript replaced the input, which
    a split that failed after publishing the compacted history still did."""
    from agent.compaction.ui.display import publish_attempt

    try:
        compressor = agent.context_compressor
        # Only the built-in compressor keeps per-attempt telemetry and fallback flags (this mixin's fields).
        ledger = compressor if isinstance(compressor, CompressionTelemetryMixin) else None
        telemetry = ledger._last_compression_telemetry if ledger is not None and include_last_telemetry else None
        seed = _attempt_seed(agent, attempt_began=include_last_telemetry, attempt_seed=attempt_seed)
        own = isinstance(telemetry, dict) and telemetry.get("attempt_id") == seed["attempt_id"]
        if not own:
            # Before dispatch the compressor still holds the previous attempt's dict, a pre-commit restore puts
            # it back, and a newer attempt may have seeded its own: describe THIS attempt from its seed, never
            # another's numbers.
            telemetry = {**seed, "method": "none"}
        payload = dict(telemetry)
        payload.setdefault("event", "compression_attempt")
        payload.setdefault("route", "hermes")
        payload.setdefault("attempt_id", seed["attempt_id"])
        payload.setdefault("session_id", seed["session_id"])
        payload.update(
            total_duration_ms=int((time.monotonic() - started_at) * 1000), commit_status=commit_status,
            split_status=split_status,
        )
        if history_rewritten is not None:
            payload["history_rewritten"] = history_rewritten
        if result_estimated_tokens is not None:
            payload["result_estimated_tokens"] = result_estimated_tokens
        if commit_status != "committed" and not history_rewritten:
            # A refused or rolled-back candidate never reached the transcript: report no effect it did not have.
            for key in _CANDIDATE_EFFECT_FIELDS:
                payload.pop(key, None)
        if commit_started_at is not None:
            telemetry["commit_ms"] = payload["commit_ms"] = max(0, int((time.monotonic() - commit_started_at) * 1000))
        # Defer only to THIS attempt's class: an abort restore can put the previous attempt's telemetry back.
        if failure_class and not (failure_class in _GENERIC_ABORT_VERDICTS and own and payload.get("failure_class")):
            payload["failure_class"] = failure_class
        payload.setdefault("chunking", False)
        payload.setdefault("chunk_count", 0)
        # The compressor's fallback flags are this attempt's only when its telemetry is.
        payload["fallback_used"] = bool(
            payload.get("fallback_used")
            or own and ledger is not None and (
                ledger._last_summary_fallback_used or ledger._last_aux_model_failure_model
            )
        )
        _log_attempt_record(payload)
        publish_attempt(agent, payload)
        from agent.compaction.protocols import PreparedEngine
        from agent.compaction.route_plan import engine_policy
        from hermes_cli.observability.shared_metrics_events import finish_compression_attempt

        window = engine_policy(compressor).context_length if compressor is not None else None
        finish_compression_attempt(commit_status, payload.get("failure_class"), window or None, agent=agent)
        state = compressor.prepared_compaction if isinstance(compressor, PreparedEngine) else None
        spliced = payload.get("prepared_summary") or (
            state is not None and state.spliced_attempt_id is not None and state.spliced_attempt_id == seed["attempt_id"])
        if spliced and commit_status != "committed":
            from hermes_cli.observability.shared_metrics_prepared_compaction import record_prepared_compaction

            record_prepared_compaction("compaction_failed", failure_class=payload.get("failure_class") or "")
    except Exception as exc:
        logger.debug("failed to emit compression attempt telemetry: %s", exc, exc_info=True)


def _emit_aborted_attempt_telemetry(
    agent: Any, started_at: float, failure_class: str | None, attempt_seed: dict[str, Any] | None = None,
) -> None:
    _emit_compression_attempt_telemetry(
        agent, started_at=started_at, commit_status="aborted", split_status="aborted", failure_class=failure_class,
        attempt_seed=attempt_seed,
    )


def _emit_bypassed_attempt_telemetry(
    agent: Any, started_at: float, *, commit_status: str, failure_class: str | None, approx_tokens: Any,
    route: str = "hermes", method: str = "none", attempt_seed: dict[str, Any] | None = None,
) -> None:
    """Log one attempt that never reached the local compressor: an automatic gate blocked it, Codex owns the
    thread, or the session lease showed another path already owns the work. The compressor's telemetry still
    describes an earlier attempt, so this record starts from the attempt seed. Shared metrics have never
    counted these exits and still do not."""
    from agent.compaction import host_views
    from agent.compaction.protocols import EngineSizing
    from agent.compaction.ui.display import publish_attempt

    try:
        compressor = host_views.agent_engine(agent)
        # Private caches only: the public properties can trigger a synchronous context-length probe.
        sizing = compressor if isinstance(compressor, EngineSizing) else None
        payload = {
            "event": "compression_attempt", "route": route, "method": method, "failure_class": failure_class,
            **_attempt_seed(agent, attempt_seed=attempt_seed),
            "main_provider": host_views.agent_provider(agent), "main_model": host_views.agent_model(agent),
            "main_context_limit": sizing._resolved_context_length if sizing is not None else None,
            "effective_threshold": sizing._threshold_tokens if sizing is not None else None,
            "current_estimated_tokens": approx_tokens if isinstance(approx_tokens, int) else None,
            "total_duration_ms": int((time.monotonic() - started_at) * 1000), "commit_status": commit_status,
            "split_status": "not_applicable", "fallback_used": False,
        }
        _log_attempt_record(payload)
        publish_attempt(agent, payload)
    except Exception as exc:
        logger.debug("failed to emit compression attempt telemetry: %s", exc, exc_info=True)
    finally:
        # compress_context opened the thread-local shared-metric lifecycle before reaching this exit.
        # Bypassed attempts are log-only, so retire that lifecycle explicitly; otherwise an unrelated
        # pool-saturation emit on the same thread can consume its trigger and token count.
        try:
            from hermes_cli.observability.shared_metrics_events import discard_compression_attempt

            discard_compression_attempt()
        except Exception:
            logger.debug("failed to discard bypassed compression metric", exc_info=True)


def _emit_blocked_attempt_telemetry(
    agent: Any, started_at: float, approx_tokens: Any, attempt_seed: dict[str, Any] | None, reason: str,
) -> None:
    """Record an automatic attempt the breaker gate refused for ``reason`` (the gate's block reason). The class keeps
    only the guard's name (``blocked:cooldown``, ``blocked:structural_backoff``, ``blocked:ineffective``), never its
    seconds."""
    _emit_bypassed_attempt_telemetry(
        agent, started_at, commit_status="blocked", failure_class=f"blocked:{reason.split(':', 1)[0]}",
        approx_tokens=approx_tokens, attempt_seed=attempt_seed,
    )
