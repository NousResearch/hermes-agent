"""The agent-facing seams of adaptive compression; each is a no-op when the feature is off.

- :func:`attach_adaptive_compression` (agent init): parse ``compression.adaptive`` and attach a
  controller as ``agent.adaptive_compression`` (``None`` when disabled).
- :func:`observe_inference_response` (after each successful response's usage is recorded): build the
  sample and feed the controller.
- :func:`adaptive_compression_due` / :func:`report_adaptive_compression` (post-tool gate): ask whether
  the existing compressor should run for performance reasons, then report what it did.

Telemetry is best-effort by contract: a failure here is logged at DEBUG and never reaches the turn.
"""

from __future__ import annotations

import logging
from typing import Any, Optional
from urllib.parse import urlparse

from agent.adaptive_compression.config import parse_adaptive_config
from agent.adaptive_compression.controller import AdaptiveCompressionController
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
