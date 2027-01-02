"""Regression tests for resolved aux route attribution in invalid summary errors."""

from unittest.mock import patch

import pytest

from agent.compaction.context_compressor import ContextCompressor


def _summary_error(compressor, route, message, finish_reason="stop"):
    def respond(*, route_info, **kwargs):
        route_info.update(route)
        return {"choices": [{"message": message, "finish_reason": finish_reason}]}

    with patch("agent.compaction.context_compressor.call_llm", respond), pytest.raises(RuntimeError) as exc:
        compressor._call_summary_llm([{"role": "user", "content": "prompt"}], 0.0)
    return str(exc.value)


@pytest.mark.parametrize(
    "message, finish_reason, reason",
    [
        ({"content": ""}, "stop", "empty content"),
        ({"content": "placeholder", "refusal": "declined"}, "stop", "refusal content"),
        ({"content": "partial"}, "error", "finish_reason=error"),
        ({"content": "partial"}, "length", "finish_reason=length"),
    ],
)
def test_invalid_summary_names_the_resolved_route(message, finish_reason, reason):
    compressor = ContextCompressor(model="gpt-5.6", provider="openai-codex", quiet_mode=True)
    route = {"provider": "deepseek", "model": "deepseek-chat"}
    error = _summary_error(compressor, route, message, finish_reason)

    assert reason in error
    assert "(provider=deepseek model=deepseek-chat)" in error
    assert "openai-codex" not in error
    assert "gpt-5.6" not in error


@pytest.mark.parametrize(
    "provider, summary_model, route, expected",
    [
        ("", "", {}, "provider=auto model=gpt-5.6"),
        ("main-provider", "aux-model", {}, "provider=main-provider model=aux-model"),
        ("main-provider", "aux-model", {"model": "resolved"}, "provider=main-provider model=resolved"),
        ("", "", {"provider": "  ", "model": "  "}, "provider=auto model=gpt-5.6"),
        ("", "aux-model", {"provider": "deepseek"}, "provider=deepseek model=aux-model"),
    ],
)
def test_summary_error_falls_back_per_missing_route_field(provider, summary_model, route, expected):
    compressor = ContextCompressor(
        model="gpt-5.6", provider=provider, summary_model_override=summary_model, quiet_mode=True,
    )

    assert f"empty content ({expected})" in _summary_error(compressor, route, {"content": ""})


def test_truncated_auto_summary_and_failed_main_retry_name_their_own_routes(caplog):
    compressor = ContextCompressor(
        model="gpt-5.6", provider="openai-codex", quiet_mode=True, config_context_length=100_000,
    )

    def respond(*, route_info, provider=None, model=None, **kwargs):
        if model is None:
            route_info.update(provider="deepseek", model="deepseek-chat")
            return {"choices": [{"message": {"content": "partial"}, "finish_reason": "length"}]}
        route_info.update(provider=provider, model=model)
        return {"choices": [{"message": {"content": ""}}]}

    with patch("agent.compaction.context_compressor.call_llm", side_effect=respond) as call:
        result = compressor._generate_summary([{"role": "user", "content": "prompt"}])

    assert result is None
    assert call.call_count == 2
    (fallback,) = (msg for msg in caplog.messages if "Falling back to main model" in msg)
    assert "Summary model 'deepseek-chat'" in fallback
    assert "finish_reason=length" in fallback
    assert "(provider=deepseek model=deepseek-chat)" in fallback
    assert "Falling back to main model 'gpt-5.6'" in fallback
    assert "empty content (provider=openai-codex model=gpt-5.6)" in (compressor._last_summary_error or "")
