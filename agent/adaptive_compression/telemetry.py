"""Per-response inference telemetry: one content-free :class:`InferenceSample` per completed API call.

Decode throughput is the decision signal, and it is measured over the GENERATION window only — never
generated tokens over the whole request or agent step, which would mix in queueing, model loading,
network latency, prefill and tool time. Sources, most authoritative first:

1. ``provider``: the server's own counters. llama.cpp's server and Ollama's OpenAI-compatible endpoint
   send a ``timings`` object (``predicted_n``/``predicted_ms`` for decode, ``prompt_n``/``prompt_ms``
   for prefill of the non-cached prompt) on the final stream chunk or the non-streaming response.
2. ``stream``: Hermes' own stream timestamps. Prefill ~ time to first chunk; decode ~ output tokens
   after the first over the time from the first chunk to completion. Chunks are never counted as
   tokens: the token count is the provider's ``completion_tokens``. Time to first chunk also contains
   queueing, model load and network latency, so this source is only used for decode, not prefill.
3. Neither available (no usage, not streamed, zero/negative windows): the sample is ``reliable=False``
   and adaptive decisions skip it. Missing telemetry never raises.

Prefill is measured over the tokens the server actually processed, never over cache hits. llama.cpp's
``prompt_n`` already excludes the reused prefix (it reports that separately as ``cache_n``), but Ollama's
MLX runner reports the WHOLE prompt as ``prompt_n`` while ``prompt_ms`` only covers the uncached
remainder, so ``prompt_n / prompt_ms`` overstates prefill throughput by the cache hit ratio. When the
response carries ``cached_tokens`` and ``prompt_n`` covers the whole prompt, the cached share is
subtracted first. ``cache_hit_ratio`` is ``cached / prompt`` from usage.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Mapping, Optional

logger = logging.getLogger(__name__)

# Below this generation window the stream fallback is dominated by chunk-delivery jitter.
_MIN_STREAM_DECODE_SECONDS = 0.5
# Fewer uncached tokens than this make a prefill rate meaningless (fixed per-request overhead dominates).
MIN_PREFILL_TOKENS_FOR_RATE = 256


@dataclass(frozen=True)
class InferenceSample:
    """One completed model call. Holds numbers and route identifiers only, never content."""

    provider: str
    model: str
    backend: str  # normalized base URL host:port (the serving runtime), "" when unknown
    context_tokens: int  # prompt tokens the provider reports for this request (the active context)
    output_tokens: int
    cached_tokens: int
    started_at: float  # epoch seconds, the loop's API start stamp (for overlap detection only)
    ended_at: float
    source: str  # "provider" | "stream" | "none"
    decode_tps: Optional[float] = None
    prefill_tps: Optional[float] = None
    time_to_first_token: Optional[float] = None
    reliable: bool = False
    unreliable_reason: str = ""
    # Uncached prompt tokens the server prefilled for this request and how long that took.
    prefill_tokens: int = 0
    prefill_seconds: Optional[float] = None
    # cached / prompt tokens from usage; None when the prompt size is unknown.
    cache_hit_ratio: Optional[float] = None

    @property
    def cache_miss(self) -> bool:
        """True when most of a non-trivial prompt had to be prefilled again."""
        return self.cache_hit_ratio is not None and self.cache_hit_ratio < 0.5 and self.prefill_tokens > 0


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if value == value else None  # drop NaN


def _field(obj: Any, name: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name)
    value = getattr(obj, name, None)
    if value is None:
        extra = getattr(obj, "model_extra", None)  # pydantic models keep unknown wire keys here
        if isinstance(extra, Mapping):
            value = extra.get(name)
    return value


def provider_timings(response: Any) -> Optional[Mapping[str, Any]]:
    """The llama.cpp/Ollama ``timings`` mapping from a response (or its usage), else None."""
    for owner in (response, _field(response, "usage")):
        if owner is None:
            continue
        timings = _field(owner, "timings")
        if isinstance(timings, Mapping):
            return timings
        if timings is not None and hasattr(timings, "__dict__"):
            return vars(timings)
    return None


def usage_with_provider_timings(chunk: Any) -> Any:
    """``chunk.usage`` with the chunk's ``timings`` (if any) attached as ``usage.timings``.

    The streaming assembler keeps only ``usage`` from the final chunk; llama.cpp and Ollama put their
    per-request timings beside it, so they ride along on the usage object. Never raises."""
    usage = chunk.usage if hasattr(chunk, "usage") and chunk.usage else None
    if usage is None:
        return None
    timings = _field(chunk, "timings")
    if isinstance(timings, Mapping) and _field(usage, "timings") is None:
        try:
            if isinstance(usage, dict):
                usage["timings"] = dict(timings)
            else:
                usage.timings = dict(timings)
        except (AttributeError, TypeError):  # frozen/slotted usage: the stream fallback still applies
            logger.debug("adaptive_compression: could not attach provider timings to usage", exc_info=True)
    return usage


def _rate(count: Optional[float], millis: Optional[float]) -> Optional[float]:
    if count is None or millis is None or count <= 0 or millis <= 0:
        return None
    return count / (millis / 1000.0)


def uncached_prefill(timings: Optional[Mapping[str, Any]], prompt_tokens: int, cached_tokens: int
                     ) -> tuple[int, Optional[float]]:
    """``(uncached_tokens, seconds)`` the server spent on prefill, from provider timings (pure).

    llama.cpp: ``prompt_n`` excludes the reused prefix (``cache_n`` is present) and is used as is.
    Ollama: ``prompt_n`` is the whole prompt; the cached share is subtracted when ``prompt_n`` covers it.
    """
    if not timings:
        return 0, None
    count = _number(timings.get("prompt_n"))
    millis = _number(timings.get("prompt_ms"))
    if count is None or millis is None or count <= 0 or millis <= 0:
        return 0, None
    uncached = int(count)
    if timings.get("cache_n") is None and cached_tokens > 0 and prompt_tokens > 0 and count >= prompt_tokens:
        uncached = max(int(count) - cached_tokens, 0)
    return uncached, millis / 1000.0


def build_sample(
    *, provider: str, model: str, backend: str, prompt_tokens: Any, output_tokens: Any, cached_tokens: Any,
    timings: Optional[Mapping[str, Any]], started_at: Any, duration: Any, first_chunk_at: Any,
) -> InferenceSample:
    """Assemble a sample from already-extracted numbers (pure; see module docstring for sources)."""
    prompt = int(_number(prompt_tokens) or 0)
    output = int(_number(output_tokens) or 0)
    cached = int(_number(cached_tokens) or 0)
    start = _number(started_at) or 0.0
    dur = _number(duration)
    end = start + dur if dur is not None and dur > 0 else start
    base = dict(provider=provider, model=model, backend=backend, context_tokens=prompt, output_tokens=output,
                cached_tokens=cached, started_at=start, ended_at=end)
    first = _number(first_chunk_at)
    ttft = first - start if first is not None and start > 0 and first >= start else None
    if prompt > 0:
        base["cache_hit_ratio"] = min(max(cached, 0), prompt) / prompt
    if timings:
        decode = _rate(_number(timings.get("predicted_n")), _number(timings.get("predicted_ms")))
        uncached, prefill_s = uncached_prefill(timings, prompt, cached)
        prefill = (uncached / prefill_s if prefill_s and uncached >= MIN_PREFILL_TOKENS_FOR_RATE else None)
        base.update(prefill_tokens=uncached, prefill_seconds=prefill_s)
        if decode is not None:
            predicted = int(_number(timings.get("predicted_n")) or 0)
            return InferenceSample(**{**base, "output_tokens": max(output, predicted)}, source="provider",
                                   decode_tps=decode, prefill_tps=prefill, time_to_first_token=ttft, reliable=True)
    if prompt <= 0 or output <= 0:
        return InferenceSample(**base, source="none", time_to_first_token=ttft, unreliable_reason="no_usage")
    if first is None or ttft is None or dur is None or dur <= 0:
        return InferenceSample(**base, source="none", time_to_first_token=ttft, unreliable_reason="no_stream_timing")
    window = end - first
    if window < _MIN_STREAM_DECODE_SECONDS or output < 2:
        return InferenceSample(**base, source="none", time_to_first_token=ttft, unreliable_reason="decode_window_too_short")
    # The first token arrives with the first chunk; the remaining ones span the measured window.
    return InferenceSample(**base, source="stream", decode_tps=(output - 1) / window, time_to_first_token=ttft,
                           reliable=True)
