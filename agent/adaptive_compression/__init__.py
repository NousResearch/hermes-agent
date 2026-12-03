"""Adaptive, performance-aware context compression (opt-in, ``compression.adaptive``).

Large local context windows advertise capacity, not speed: decode throughput on local runtimes can
collapse long before the static ``compression.threshold`` is reached. This package watches measured
inference performance and, when decode throughput stays degraded at a large context, asks the
EXISTING compressor to run at the next safe boundary (the post-tool gate). It never compresses on its
own and never weakens the static trigger, the overflow handlers or the compressor's breakers.

Modules:

- ``config``: parse and validate ``compression.adaptive`` into a frozen
  :class:`AdaptiveCompressionConfig` (invalid values warn and fall back to defaults).
- ``telemetry``: build one content-free :class:`InferenceSample` per completed API call, preferring
  provider-reported timings (llama.cpp / Ollama ``timings``) over stream timestamps.
- ``baseline``: the healthy decode-throughput baseline (rolling median with outlier rejection), shared
  process-wide per provider/model/backend so concurrent sessions on one backend learn together.
- ``controller``: :class:`AdaptiveCompressionController`, the per-agent decision state machine
  (sustained-degradation streak, cooldown, context growth, effectiveness feedback, circuit breaker).
- ``cache_policy``: snapshot-aligned stable head selection for cache-aware compaction.
- ``resources``: cross-process session budgets, the shared-backend prefill lock and backpressure.
- ``metrics``: process-wide low-cardinality counters and histograms (Prometheus text rendering).
- ``hooks``: the agent-facing seams (attach at init, observe after each response, ask/report at
  the post-tool gate).
"""

from agent.adaptive_compression.config import AdaptiveCompressionConfig, parse_adaptive_config
from agent.adaptive_compression.controller import ADAPTIVE_TRIGGER, AdaptiveCompressionController
from agent.adaptive_compression.hooks import (
    acquire_prefill_slot, adaptive_compression_due, attach_adaptive_compression, describe_adaptive_request,
    observe_inference_response, report_adaptive_compression, stable_prefix_hint,
)
from agent.adaptive_compression.metrics import METRICS
from agent.adaptive_compression.telemetry import InferenceSample, usage_with_provider_timings

__all__ = [
    "ADAPTIVE_TRIGGER", "METRICS", "AdaptiveCompressionConfig", "AdaptiveCompressionController", "InferenceSample",
    "acquire_prefill_slot", "adaptive_compression_due", "attach_adaptive_compression", "describe_adaptive_request",
    "observe_inference_response",
    "parse_adaptive_config", "report_adaptive_compression", "stable_prefix_hint", "usage_with_provider_timings",
]
