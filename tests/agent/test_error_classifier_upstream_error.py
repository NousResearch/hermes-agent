"""HTTP 400 carrying structured ``upstream_error`` is a transient server error, not format_error.

OpenAI-compatible relays sometimes return HTTP 400 with ``code="upstream_error"`` or
``type="upstream_error"`` and a generic message like ``The request could not be completed.``.
Because ``_classify_400`` always returned a verdict (defaulting to ``_V_FORMAT_ERROR``),
those failures aborted the turn immediately with no retry or fallback (#173497).
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent.error_classifier import FailoverReason, classify_api_error


class _APIError(Exception):
    """Simulates an OpenAI SDK status error carrying a parsed JSON body."""

    def __init__(self, status_code: int, body: dict):
        super().__init__(f"Error code: {status_code} - {json.dumps(body)}")
        self.status_code = status_code
        self.body = body
        self.response = SimpleNamespace(headers={})


def _wrapped_error(status_code: int, inner: dict) -> _APIError:
    """Raw JSON envelope ``{"error": {...}}``."""
    return _APIError(status_code, {"error": dict(inner)})


def _unwrapped_error(status_code: int, inner: dict) -> _APIError:
    """Unwrapped inner error object (the shape ``openai.APIStatusError.body`` holds)."""
    return _APIError(status_code, dict(inner))


@pytest.mark.parametrize("make_error", [_wrapped_error, _unwrapped_error], ids=["wrapped", "unwrapped"])
@pytest.mark.parametrize("inner", [
    {"code": "upstream_error", "message": "The request could not be completed."},
    {"type": "upstream_error", "message": "The request could not be completed."},
    {"code": 400, "type": "upstream_error", "message": "The request could not be completed."},
    {"code": "UPSTREAM_ERROR", "message": "The request could not be completed."},
    {"code": "upstream_error", "message": "The request could not be completed. (request id: 20261220123456)"},
    {"type": "upstream_error", "message": "Upstream error"},
    {"type": "upstream_error", "message": "upstream provider failed"},
    {"code": "upstream_error", "message": ""},
], ids=[
    "code",
    "type-only",
    "numeric-code-and-type",
    "uppercase-code",
    "request-id-suffix",
    "short-upstream-error",
    "upstream-provider-failed",
    "empty-message",
])
def test_400_upstream_error_classifies_as_retryable_server_error(make_error, inner):
    result = classify_api_error(
        make_error(400, inner),
        provider="custom",
        model="deepseek-v4.1-flash-1214",
    )
    assert result.reason == FailoverReason.server_error
    assert result.retryable is True
    assert result.should_compress is False
    assert result.should_rotate_credential is False
    assert result.should_fallback is False


@pytest.mark.parametrize("make_error", [_wrapped_error, _unwrapped_error], ids=["wrapped", "unwrapped"])
@pytest.mark.parametrize("field", ["code", "type"])
@pytest.mark.parametrize("message,expected", [
    ("Invalid schema for function 'lookup': properties/q/type must be a string", FailoverReason.format_error),
    ("temperature must be between 0 and 1", FailoverReason.format_error),
    ("Output blocked by content filtering policy", FailoverReason.content_policy_blocked),
    ("Request blocked by content filter", FailoverReason.content_policy_blocked),
    ("This prompt may be potentially violating our usage policy.", FailoverReason.content_policy_blocked),
    ("upstream error: temperature must be between 0 and 1", FailoverReason.format_error),
    ("invalid temperature", FailoverReason.format_error),
], ids=[
    "invalid-function-schema",
    "temperature-range",
    "output-content-filtering-policy",
    "request-content-filter",
    "usage-policy-violation",
    "prefixed-deterministic-error",
    "short-deterministic-error",
])
def test_400_upstream_error_with_deterministic_message_stays_non_retryable(make_error, field, message, expected):
    result = classify_api_error(
        make_error(400, {field: "upstream_error", "message": message}),
        provider="custom",
        model="deepseek-v4.1-flash-1214",
    )
    assert result.reason == expected
    assert result.retryable is False
    assert result.should_compress is False
    assert result.should_fallback is True


@pytest.mark.parametrize("message", [
    "The request could not be completed.",
    "Upstream error",
], ids=["generic-35-chars", "short-under-30-chars"])
def test_400_upstream_error_on_large_session_stays_server_error(message):
    result = classify_api_error(
        _unwrapped_error(400, {"code": "upstream_error", "message": message}),
        provider="custom",
        model="deepseek-v4.1-flash-1214",
        approx_tokens=150000,
        context_length=200000,
        num_messages=100,
    )
    assert result.reason == FailoverReason.server_error
    assert result.retryable is True
    assert result.should_compress is False


def test_400_invalid_request_error_with_same_message_stays_format_error():
    result = classify_api_error(
        _unwrapped_error(400, {"code": "invalid_request_error", "message": "The request could not be completed."}),
        provider="custom",
        model="deepseek-v4.1-flash-1214",
    )
    assert result.reason == FailoverReason.format_error
    assert result.retryable is False
    assert result.should_fallback is True


def test_400_upstream_error_with_context_overflow_message_keeps_context_overflow():
    result = classify_api_error(
        _unwrapped_error(
            400,
            {
                "code": "upstream_error",
                "message": "This model's maximum context length is 128000 tokens. Your request has 135000 tokens.",
            },
        ),
        provider="custom",
        model="deepseek-v4.1-flash-1214",
    )
    assert result.reason == FailoverReason.context_overflow
    assert result.should_compress is True
