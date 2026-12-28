"""Regression tests for HTTP 400 output_limit_exceeded classification (#173543)."""

import httpx
import openai

from agent.error_classifier import FailoverReason, classify_api_error


def test_http_400_output_limit_exceeded_not_classified_as_context_overflow():
    message = (
        "Model stopped at its output token limit (output_limit_exceeded). "
        "Partial output was discarded and no tool calls were released."
    )
    request = httpx.Request("POST", "https://proxy.invalid/v1/chat/completions")
    error = openai.BadRequestError(
        message,
        response=httpx.Response(400, request=request),
        body={"error": {"type": "output_limit_exceeded", "message": message}},
    )

    result = classify_api_error(
        error,
        provider="custom",
        model="fixture",
        approx_tokens=54570,
        context_length=200000,
        num_messages=100,
    )

    assert result.reason is FailoverReason.incomplete_response
    assert result.retryable is False
    assert result.should_compress is False
    assert result.should_fallback is True


def test_statusless_output_limit_exceeded_not_classified_as_context_overflow():
    request = httpx.Request("POST", "https://proxy.invalid/v1/chat/completions")
    error = openai.APIError(
        "Model stopped at its output token limit.",
        request=request,
        body={"error": {"code": "output_limit_exceeded", "message": "Model stopped at its output token limit."}},
    )

    result = classify_api_error(error, provider="custom", model="fixture")

    assert result.reason is FailoverReason.incomplete_response
    assert result.retryable is False
    assert result.should_compress is False


def test_genuine_context_overflow_still_recommends_compression():
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    error = openai.BadRequestError(
        "This model's maximum context length is 128000 tokens.",
        response=httpx.Response(400, request=request),
        body={
            "error": {
                "code": "context_length_exceeded",
                "message": "This model's maximum context length is 128000 tokens.",
            }
        },
    )

    result = classify_api_error(error, provider="openai", model="gpt-4o")

    assert result.reason is FailoverReason.context_overflow
    assert result.retryable is True
    assert result.should_compress is True
