"""Regression coverage for the Nous plan-sharing quota refusal (#163953)."""

from unittest.mock import patch

import httpx
from openai import APIError, RateLimitError

from agent.error_classifier import FailoverReason, classify_api_error


MESSAGE = (
    "ChatGPT plan sharing limit reached. Manage usage at "
    "https://chatgpt.com/#settings/Usage or wait for it to reset. "
    "To use Nous credits, pause plan sharing in your Nous settings first."
)


def test_statusless_nous_plan_sharing_refusal_allows_fallback():
    request = httpx.Request("POST", "https://inference-api.nousresearch.com/v1/chat/completions")
    error = APIError(MESSAGE, request, body=None)

    result = classify_api_error(error, provider="nous", model="openai/gpt-6-luna")

    assert result.reason is FailoverReason.billing
    assert result.retryable is False
    assert result.should_fallback is True
    assert result.should_rotate_credential is False


def test_plan_sharing_match_does_not_override_other_providers_or_http_status():
    request = httpx.Request("POST", "https://example.com/v1/chat/completions")
    statusless = APIError(MESSAGE, request, body=None)
    other_provider = classify_api_error(statusless, provider="custom")
    response = httpx.Response(429, request=request)
    rate_limit = classify_api_error(RateLimitError(MESSAGE, response=response, body=None), provider="nous")

    assert other_provider.reason is FailoverReason.unknown
    assert other_provider.should_fallback is False
    assert rate_limit.reason is FailoverReason.rate_limit


def test_plan_sharing_refusal_switches_a_real_fallback_chain(monkeypatch):
    from tests.agent.test_primary_runtime_restore import _make_agent
    from tests.agent.test_run_agent import _mock_response

    monkeypatch.setenv("OPENROUTER_API_KEY", "fallback-test-key")
    agent = _make_agent(
        provider="nous",
        base_url="https://inference-api.nousresearch.com/v1",
        fallback_model={"provider": "openrouter", "model": "test/fallback"},
    )
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent._disable_streaming = agent._disable_streaming_seed = True
    agent.compression_enabled = False
    agent.save_trajectories = False
    request = httpx.Request("POST", "https://inference-api.nousresearch.com/v1/chat/completions")
    calls = []

    def api_call(_kwargs):
        calls.append(agent.provider)
        if len(calls) == 1:
            raise APIError(MESSAGE, request, body=None)
        return _mock_response(content="fallback answered", finish_reason="stop")

    with (
        patch.object(agent, "_interruptible_api_call", side_effect=api_call),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation("hello")

    assert calls == ["nous", "openrouter"]
    assert result["final_response"] == "fallback answered"
