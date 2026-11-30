"""Anthropic 429s that are account walls, not throttling: the envelope is always
``type: rate_limit_error``; ``error.details.error_code`` (or the credits wording) decides."""

import pytest

from agent.error_classifier import FailoverReason, classify_api_error


class MockAPIError(Exception):
    def __init__(self, message, status_code=None, body=None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body or {}


def test_anthropic_429_credits_required_is_model_entitlement():
    """Plan-entitlement exhaustion inside a rate_limit_error envelope must rotate, not retry, and
    stay model-scoped so the credential keeps serving its other models (port of can1357/oh-my-pi#11333)."""
    e = MockAPIError(
        "Error code: 429 - rate_limit_error: Usage credits are required for this model.",
        status_code=429,
        body={
            "type": "error",
            "error": {
                "type": "rate_limit_error",
                "message": "Usage credits are required for this model.",
                "details": {"error_code": "credits_required", "model": "claude-fable-5"},
            },
        },
    )

    result = classify_api_error(e, provider="anthropic", model="claude-fable-5")

    assert result.reason == FailoverReason.model_entitlement
    assert result.retryable is False
    assert result.should_rotate_credential is True
    assert result.should_fallback is True


@pytest.mark.parametrize("status_code", [429, None])  # HTTP 429, and a status-less stream error
@pytest.mark.parametrize(("detail_code", "message", "reason"), [
    # Verbatim body from platform.claude.com/docs/en/api/rate-limits#reaching-your-spend-cap.
    ("enforced_spend_limit_reached",
     "You have reached your API usage limits: your organization has crossed its monthly API usage "
     "threshold, set based on your organization's API tier. You will regain access on 2026-12-01 at 00:00 UTC.",
     FailoverReason.billing),
    ("credits_required", "This request would exceed your organization's rate limit.", FailoverReason.model_entitlement),
    # Ramp limits are real throttling and keep the retry path.
    ("ramp_limit_exceeded", "This request would exceed your organization's ramp limit.", FailoverReason.rate_limit),
])
def test_anthropic_detail_error_code_decides_the_wall(status_code, detail_code, message, reason):
    """Anthropic's spend cap and credits walls share ``type: rate_limit_error`` with throttling;
    only ``error.details.error_code`` tells them apart (#91091: retried as a rate limit)."""
    body = {"type": "error", "error": {"type": "rate_limit_error", "message": message,
                                       "details": {"error_code": detail_code}}}
    e = MockAPIError(f"Error code: 429 - {body}", status_code=status_code, body=body)

    result = classify_api_error(e, provider="anthropic", model="claude-opus-5-5")

    assert result.reason == reason
    assert result.retryable is (reason == FailoverReason.rate_limit)
    assert result.should_fallback is True
