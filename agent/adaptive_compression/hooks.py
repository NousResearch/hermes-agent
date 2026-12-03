"""The agent-facing seams of adaptive compression; each is a no-op when the feature is off.

- :func:`attach_adaptive_compression` (agent init): parse ``compression.adaptive`` and attach a
  controller as ``agent.adaptive_compression`` (``None`` when disabled).
- :func:`observe_inference_response` (after each successful response's usage is recorded): build the
  sample and feed the controller.
- :func:`adaptive_compression_due` / :func:`report_adaptive_compression` (post-tool gate): ask whether
  the existing compressor should run for performance reasons, then report what it did.
- :func:`stable_prefix_hint` (post-tool gate, cache-aware only): how many leading messages the
  compressor should keep byte-identical so the server can restore its prefix cache.
- :func:`acquire_prefill_slot` (around the model call, resource manager only): the shared-backend
  prefill lock; release it at the first streamed token.

Telemetry is best-effort by contract: a failure here is logged at DEBUG and never reaches the turn.
"""

from __future__ import annotations

import logging
from typing import Any, Optional
from urllib.parse import urlparse

from agent.adaptive_compression.config import parse_adaptive_config
from agent.adaptive_compression.cache_policy import stable_prefix_message_count
from agent.adaptive_compression.controller import AdaptiveCompressionController
from agent.adaptive_compression.resources import MANAGER, PrefillSlot
from agent.adaptive_compression.telemetry import build_sample, provider_timings
from agent.process_transport import is_local_server
from hermes_constants import PARTIAL_STREAM_STUB_ID

logger = logging.getLogger("agent.adaptive_compression")


def attach_adaptive_compression(agent: Any, raw: Any) -> Optional[AdaptiveCompressionController]:
    """Parse ``compression.adaptive`` and attach the controller (or ``None``) to ``agent``.

    Idempotent for live config re-application: an unchanged section keeps the running controller
    (and its streak/cooldown state) and logs nothing."""
    config, warnings = parse_adaptive_config(raw)
    current = _controller(agent)
    if getattr(agent, "_adaptive_compression_config", None) == config and (current is not None) == config.enabled:
        return current
    agent._adaptive_compression_config = config
    for warning in warnings:
        logger.warning("%s", warning)
    controller = AdaptiveCompressionController(config) if config.enabled else None
    agent.adaptive_compression = controller
    if controller is not None:
        logger.info(
            "Adaptive compression enabled: mode=%s min_context=%d min_tps=%.1f relative=%.2f streak=%d local_only=%s",
            config.threshold_mode, config.min_context_tokens, config.min_tokens_per_second,
            config.relative_speed_threshold, config.consecutive_slow_samples, config.local_only,
        )
    return controller


def _controller(agent: Any) -> Optional[AdaptiveCompressionController]:
    controller = getattr(agent, "adaptive_compression", None)
    return controller if isinstance(controller, AdaptiveCompressionController) else None


def _compression_count(agent: Any) -> Optional[int]:
    count = getattr(getattr(agent, "context_compressor", None), "compression_count", None)
    return count if isinstance(count, int) and not isinstance(count, bool) else None


def observe_inference_response(agent: Any, response: Any, *, api_start_time: Any, api_duration: Any) -> None:
    """Feed one successful model response to the controller (after ``record_response_usage``)."""
    controller = _controller(agent)
    if controller is None:
        return
    try:
        base_url = str(getattr(agent, "base_url", "") or "")
        provider, model = str(getattr(agent, "provider", "") or ""), str(getattr(agent, "model", "") or "")
        backend = urlparse(base_url).netloc.lower() if base_url else ""
        # _last_turn_usage is refreshed only for responses that carry usage; never reuse a stale one.
        usage = getattr(agent, "_last_turn_usage", None) if getattr(response, "usage", None) else None
        usage = usage if isinstance(usage, dict) else {}
        controller.bind(route=(provider, model, backend), session_id=getattr(agent, "session_id", None),
                        compression_count=_compression_count(agent))
        controller.session_budget = _session_budget(agent, controller, backend, usage.get("prompt_tokens"))
        sample = build_sample(
            provider=provider, model=model, backend=backend, prompt_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("output_tokens"), cached_tokens=usage.get("cache_read_tokens"),
            timings=provider_timings(response), started_at=api_start_time, duration=api_duration,
            first_chunk_at=getattr(agent, "_last_api_first_chunk_at", None),
        )
        interrupted = bool(getattr(agent, "_interrupt_requested", False)) or (
            getattr(response, "id", None) == PARTIAL_STREAM_STUB_ID
        )
        controller.observe(sample, is_local=is_local_server(base_url, provider), interrupted=interrupted)
    except Exception as exc:  # telemetry must never fail a turn
        logger.debug("adaptive compression telemetry skipped: %s", exc, exc_info=True)


def _owner(agent: Any) -> str:
    return f"{getattr(agent, 'session_id', None) or 'anon'}-{id(agent):x}"


def _session_budget(agent: Any, controller: AdaptiveCompressionController, backend: str, prompt_tokens: Any
                    ) -> Optional[int]:
    """Heartbeat this session and return its current token budget (None when budgeting is off)."""
    cfg = controller.config
    if not cfg.resource_manager or not backend or not (cfg.global_token_budget or cfg.session_token_budget):
        return None
    tokens = int(prompt_tokens) if isinstance(prompt_tokens, (int, float)) and not isinstance(prompt_tokens, bool) else 0
    MANAGER.heartbeat(backend, _owner(agent), tokens)
    # The global budget is only split across sessions while the backend is contended (a request had to
    # wait for the prefill lock recently); a session working alone may use all of it.
    return MANAGER.session_budget(backend, _owner(agent), global_budget=cfg.global_token_budget,
                                  session_budget=cfg.session_token_budget, idle_seconds=cfg.session_idle_seconds,
                                  share=MANAGER.contended(backend))


def acquire_prefill_slot(agent: Any) -> PrefillSlot:
    """Take the shared-backend prefill lock when the resource manager is on (else a no-op slot)."""
    controller = _controller(agent)
    try:
        if controller is None or not controller.config.resource_manager or not controller.config.prefill_lock:
            return PrefillSlot(None, 0.0, False)
        base_url = str(getattr(agent, "base_url", "") or "")
        if not is_local_server(base_url, str(getattr(agent, "provider", "") or "")):
            return PrefillSlot(None, 0.0, False)
        backend = urlparse(base_url).netloc.lower()
        return MANAGER.acquire_prefill(
            backend, timeout=controller.config.prefill_lock_timeout_seconds,
            interrupted=lambda: bool(getattr(agent, "_interrupt_requested", False)),
        )
    except Exception as exc:  # coordination must never fail a turn
        logger.debug("adaptive compression prefill lock skipped: %s", exc, exc_info=True)
        return PrefillSlot(None, 0.0, False)


def stable_prefix_hint(agent: Any, messages: Any) -> int:
    """Leading messages to keep byte-identical in an adaptive compaction (0 = compressor default)."""
    controller = _controller(agent)
    if controller is None or not controller.config.cache_aware or controller.config.stable_prefix_tokens <= 0:
        return 0
    try:
        from agent.model_metadata import estimate_messages_tokens_rough

        is_summary = getattr(getattr(agent, "context_compressor", None), "_is_context_summary_message", None)
        count = stable_prefix_message_count(
            messages or [], controller.config.stable_prefix_tokens, controller.config.cache_snapshot_interval,
            estimate_messages_tokens_rough, stop_at=is_summary if callable(is_summary) else (lambda _m: False),
        )
        controller._emit("stable_prefix", logging.DEBUG, signal="cache", messages=count,
                         target=controller.config.stable_prefix_tokens)
        return count
    except Exception as exc:
        logger.debug("adaptive compression stable prefix skipped: %s", exc, exc_info=True)
        return 0


def adaptive_compression_due(agent: Any, context_tokens: int) -> bool:
    """True when a pending performance request should run the existing compressor now."""
    controller = _controller(agent)
    if controller is None:
        return False
    try:
        return controller.due(int(context_tokens or 0))
    except Exception as exc:
        logger.debug("adaptive compression gate skipped: %s", exc, exc_info=True)
        return False


def describe_adaptive_request(agent: Any) -> str:
    """Numbers-only reason for the compaction notice ("" when no controller)."""
    controller = _controller(agent)
    return controller.describe_pending() if controller is not None else ""


def report_adaptive_compression(agent: Any, *, committed: bool, tokens_before: int) -> None:
    """Tell the controller whether the compaction it asked for was committed."""
    controller = _controller(agent)
    if controller is not None:
        controller.finish(committed=committed, tokens_before=int(tokens_before or 0),
                          compression_count=_compression_count(agent))
