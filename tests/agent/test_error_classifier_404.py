"""How an HTTP 404 is classified.

Every 404 fails fast. Only a 404 that names the model as the problem is model_not_found and
switches to a fallback; a vague one stays unknown so the provider's message surfaces.
"""

from __future__ import annotations

import pytest

from agent.error_classifier import FailoverReason, classify_api_error
from agent.turn_failure_copy import _NONRETRYABLE_COPY, nonretryable_copy


class _MockAPIError(Exception):
    def __init__(self, message: str, *, status_code: int, body=None, code: str = ""):
        super().__init__(message)
        self.status_code = status_code
        self.body = body
        self.code = code


def test_404_naming_the_model_is_model_not_found_with_clear_message():
    err = _MockAPIError(
        "Model 'google/gemini-3-pro' not found. The requested model does not exist in our "
        "configuration or OpenRouter catalog.",
        status_code=404,
    )
    result = classify_api_error(err, provider="nous", model="google/gemini-3-pro")
    assert result.retryable is False
    assert result.reason == FailoverReason.model_not_found
    assert result.should_fallback is True

    copy = _NONRETRYABLE_COPY[FailoverReason.model_not_found.value].format(
        model="google/gemini-3-pro",
        label="Nous Portal",
        prefix_hint="",
    )
    assert "google/gemini-3-pro" in copy


@pytest.mark.parametrize(
    ("provider", "model", "message", "body"),
    [
        ("openai", "gpt-99", "Not Found", {"error": {"code": "model_not_found", "message": "Not Found"}}),
        (
            "anthropic",
            "claude-nonexistent-99",
            "model: claude-nonexistent-99",
            {"type": "error", "error": {"type": "not_found_error", "message": "model: claude-nonexistent-99"}},
        ),
        ("openrouter", "openai/gpt-99", "No endpoints found for openai/gpt-99.", None),
        (
            "gemini",
            "gemini-9-pro",
            "models/gemini-9-pro is not found for API version v1beta, or is not supported for generateContent.",
            None,
        ),
        ("kimi-coding", "kimi-k9", "Not found the model kimi-k9 or Permission denied", None),
        ("openai", "gpt-4.1-mini", "The model `gpt-4.1-mini` does not exist or you do not have access to it.", None),
    ],
)
def test_404_confirmed_model_problem_in_other_shapes(provider, model, message, body):
    err = _MockAPIError(message, status_code=404, body=body)
    result = classify_api_error(err, provider=provider, model=model)
    assert result.retryable is False
    assert result.reason == FailoverReason.model_not_found
    assert result.should_fallback is True


@pytest.mark.parametrize(
    "body_msg", ["", "404 page not found", "Resource unavailable", "Not Found", "Couldn't find that, sorry."]
)
def test_vague_404_fails_fast_without_blaming_the_model(body_msg):
    err = _MockAPIError(body_msg, status_code=404)
    result = classify_api_error(err, provider="nous", model="anthropic/claude-sonnet-4.5")
    assert result.retryable is False
    assert result.reason == FailoverReason.unknown
    assert result.should_fallback is False


@pytest.mark.parametrize(
    "body_msg", ["The requested URL does not exist", "Response with id 'resp_1' does not exist"]
)
def test_404_where_something_other_than_the_model_does_not_exist(body_msg):
    err = _MockAPIError(body_msg, status_code=404)
    result = classify_api_error(err, provider="openai", model="gpt-5")
    assert result.reason == FailoverReason.unknown
    assert result.should_fallback is False


def test_vague_404_copy_shows_what_the_provider_said():
    err = _MockAPIError("Couldn't find that, sorry.", status_code=404)
    result = classify_api_error(err, provider="nous", model="anthropic/claude-sonnet-4.5")
    copy = nonretryable_copy(result, provider="nous", model="anthropic/claude-sonnet-4.5", summary=str(err))
    assert "Couldn't find that, sorry." in copy
    assert "was not found" not in copy and "isn't available" not in copy


def test_transient_provider_failures_preserve_retry_behavior():
    rate_limit = classify_api_error(_MockAPIError("Rate limit exceeded", status_code=429), provider="nous")
    assert rate_limit.retryable is True
    assert rate_limit.reason == FailoverReason.rate_limit

    unavailable = classify_api_error(_MockAPIError("Service temporarily unavailable", status_code=503), provider="openrouter")
    assert unavailable.retryable is True
    assert unavailable.reason in {FailoverReason.server_error, FailoverReason.overloaded}


def test_400_bad_request_non_transient_vs_transient():
    non_transient = classify_api_error(
        _MockAPIError("Invalid request body: unrecognized parameter 'foo'", status_code=400),
        provider="nous",
        model="anthropic/claude-opus-4-6",
    )
    assert non_transient.retryable is False
    assert non_transient.reason == FailoverReason.format_error

    transient_param = classify_api_error(
        _MockAPIError("Unknown parameter: 'prompt_cache_retention'", status_code=400),
        provider="openai-codex",
        model="gpt-5.3-codex",
    )
    assert transient_param.retryable is True
    assert transient_param.reason == FailoverReason.server_error
