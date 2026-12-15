"""A 409 the provider marks non-retryable is "cannot serve now", not a malformed request.

llamOS answers 409 with ``x-should-retry: false`` when the GPU is held by another process; the
request is valid, so the copy must not blame it or advise /new, and another provider may serve it.
"""
import pytest

from agent.error_classifier import classify_api_error
from agent.turn_failure_copy import nonretryable_copy

NO_ROOM = "card contested: other processes hold 9.7 GiB; needs 28.6 GiB free"


class _Response:
    def __init__(self, headers):
        self.headers = headers


class _APIError(Exception):
    def __init__(self, message, status_code, headers=None):
        super().__init__(message)
        self.status_code = status_code
        self.response = _Response(headers or {})


@pytest.mark.parametrize("message,headers", [
    (NO_ROOM, {"x-should-retry": "false"}),
    ("start qwen4-35b: not installed", {}),
])
def test_409_provider_refusal_is_provider_unavailable(message, headers):
    result = classify_api_error(_APIError(message, 409, headers), provider="llamos")
    assert result.reason.value == "provider_unavailable"
    assert result.retryable is False and result.should_fallback is True
    copy = nonretryable_copy(result, provider="llamos", model="qwen4", summary=message)
    assert "/new" not in copy and "malformed" not in copy
    assert message in copy


def test_plain_409_stays_format_error():
    result = classify_api_error(_APIError("conflict", 409), provider="llamos")
    assert result.reason.value == "format_error"
