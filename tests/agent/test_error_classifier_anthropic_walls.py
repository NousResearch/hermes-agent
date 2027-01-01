"""Anthropic 429s that are account walls, not throttling: the envelope is always
``type: rate_limit_error``; ``error.details.error_code`` decides."""

import pytest

from agent.conversation_loop import _billing_or_entitlement_message
from agent.credential_pool_model_cooldowns import FAILURE_REASON_USAGE_WINDOW, pool_failure_reason
from agent.error_classifier import FailoverReason, classify_api_error
from agent.turn_recovery import _pool_error_context


class _APIError(Exception):
    def __init__(self, message, status_code, body):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


def _classify(status_code, detail_code, message):
    body = {"type": "error", "error": {"type": "rate_limit_error", "message": message,
                                       "details": {"error_code": detail_code}}}
    # The SDK's own text quotes the whole body, so it always contains "rate_limit_error".
    return classify_api_error(_APIError(f"Error code: 429 - {body}", status_code, body),
                              provider="anthropic", model="claude-opus-5-5")


@pytest.mark.parametrize("status_code", [429, None])  # HTTP 429, and a status-less stream error
@pytest.mark.parametrize(("detail_code", "message", "reason"), [
    # Verbatim body from platform.claude.com/docs/en/api/rate-limits#reaching-your-spend-cap.
    ("enforced_spend_limit_reached",
     "You have reached your API usage limits: your organization has crossed its monthly API usage "
     "threshold, set based on your organization's API tier. You will regain access on 2026-12-01 at 00:00 UTC.",
     FailoverReason.billing),
    ("contract_spend_limit_reached", "Your organization has reached its spend limit.", FailoverReason.billing),
    ("credits_required", "This request would exceed your organization's rate limit.", FailoverReason.model_entitlement),
    # Ramp limits are real throttling and keep the retry path.
    ("ramp_limit_exceeded", "This request would exceed your organization's ramp limit.", FailoverReason.rate_limit),
])
def test_anthropic_detail_code_separates_walls_from_throttling(status_code, detail_code, message, reason):
    """#91091: the monthly spend cap was retried as a rate limit until the 1st of next month."""
    result = _classify(status_code, detail_code, message)
    assert result.reason == reason
    assert result.retryable is (reason == FailoverReason.rate_limit)
    assert result.should_fallback is True


def test_a_model_that_needs_paid_credits_is_not_benched_for_a_year():
    """Buying credits brings the model back, so it gets the short per-model bench, not the entitlement one."""
    result = _classify(429, "credits_required", "Usage credits are required for this model.")
    context = _pool_error_context(None, result, {"message": "x"})
    assert pool_failure_reason(result.reason, context, result.billing_unverified) == FAILURE_REASON_USAGE_WINDOW


def test_api_key_billing_wall_does_not_point_at_a_subscription():
    """Only an OAuth login has a subscription page that can lift the wall."""
    links = {oauth: "claude.ai/settings/usage" in _billing_or_entitlement_message(
        capability="model access", provider="anthropic", base_url="https://api.anthropic.com",
        model="claude-opus-5-5", oauth=oauth) for oauth in (True, False)}
    assert links == {True: True, False: False}
