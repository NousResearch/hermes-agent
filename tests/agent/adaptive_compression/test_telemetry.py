"""Sample construction: provider timings first, stream timestamps second, never chunk counting."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletionChunk

from agent.adaptive_compression.telemetry import build_sample, provider_timings, usage_with_provider_timings

_BASE = dict(provider="custom", model="m", backend="127.0.0.1:11434", cached_tokens=0)


def _sample(**kw):
    args = {**_BASE, "prompt_tokens": 100_000, "output_tokens": 400, "timings": None,
            "started_at": 1000.0, "duration": 20.0, "first_chunk_at": 1010.0}
    args.update(kw)
    return build_sample(**args)


def test_provider_timings_win_over_stream_timestamps():
    sample = _sample(timings={"predicted_n": 400, "predicted_ms": 20_000, "prompt_n": 99_000, "prompt_ms": 9_900})
    assert sample.reliable and sample.source == "provider"
    assert sample.decode_tps == pytest.approx(20.0)
    assert sample.prefill_tps == pytest.approx(10_000.0)
    assert sample.time_to_first_token == pytest.approx(10.0)


def test_stream_fallback_measures_generation_window_only():
    # 10 s of prefill/queueing before the first chunk must not dilute decode speed.
    sample = _sample()
    assert sample.source == "stream"
    assert sample.decode_tps == pytest.approx(399 / 10.0)
    assert sample.prefill_tps is None


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"prompt_tokens": 0, "output_tokens": 0}, "no_usage"),
        ({"first_chunk_at": None}, "no_stream_timing"),
        ({"duration": 0}, "no_stream_timing"),
        ({"duration": -5}, "no_stream_timing"),
        ({"first_chunk_at": 1019.8}, "decode_window_too_short"),
        ({"output_tokens": 1}, "decode_window_too_short"),
    ],
)
def test_missing_or_broken_telemetry_is_unreliable(overrides, reason):
    sample = _sample(**overrides)
    assert sample.reliable is False
    assert sample.unreliable_reason == reason
    assert sample.decode_tps is None


def test_zero_provider_durations_fall_back_to_stream():
    sample = _sample(timings={"predicted_n": 400, "predicted_ms": 0})
    assert sample.source == "stream"


def test_provider_timings_read_from_pydantic_extra_and_usage():
    chunk = ChatCompletionChunk.model_validate({
        "id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [],
        "usage": {"prompt_tokens": 17, "completion_tokens": 8, "total_tokens": 25},
        "timings": {"prompt_n": 17, "prompt_ms": 197, "predicted_n": 8, "predicted_ms": 124},
    })
    usage = usage_with_provider_timings(chunk)
    assert usage.prompt_tokens == 17
    response = SimpleNamespace(usage=usage)
    assert provider_timings(response)["predicted_ms"] == 124
    assert provider_timings(chunk)["predicted_n"] == 8


def test_usage_without_timings_is_returned_unchanged():
    usage = SimpleNamespace(prompt_tokens=1)
    assert usage_with_provider_timings(SimpleNamespace(usage=usage)) is usage
    assert usage_with_provider_timings(SimpleNamespace(usage=None)) is None
    assert provider_timings(SimpleNamespace(usage=usage)) is None
