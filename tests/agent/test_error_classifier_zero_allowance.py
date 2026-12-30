"""Mistral answers a model the plan leaves out with a bare "Rate limit exceeded" 429 (code 1300); only the ``0`` in its
limit header says that no wait helps. That refuses one model, not the key."""

import httpx
import openai
import pytest

from agent.agent_runtime_helpers import extract_api_error_context
from agent.credential_pool_model_cooldowns import pool_failure_reason
from agent.error_classifier import FailoverReason, classify_api_error
from agent.turn_recovery import _pool_error_context


@pytest.mark.parametrize("code, headers, reason, bench", [
    ("1300", {"x-ratelimit-limit-req-minute": "0"}, "model_entitlement", "usage_window"),
    ("1300", {"x-ratelimit-limit-tokens-month": "0"}, "model_entitlement", "usage_window"),
    ("1300", {"x-ratelimit-limit-req-minute": "60", "x-ratelimit-remaining-req-minute": "0"}, "rate_limit", "rate_limit"),
    ("1300", {"x-ratelimit-limit-audio-seconds-minute": "0", "x-ratelimit-limit-req-minute": "60"}, "rate_limit", "rate_limit"),
    ("busy", {"x-ratelimit-limit-requests": "0"}, "rate_limit", "rate_limit"),  # a gateway's 0 can mean "no limit set"
])
def test_zero_model_allowance_is_not_waited_on_and_leaves_the_key_usable(code, headers, reason, bench):
    body = {"object": "error", "message": "Rate limit exceeded", "type": "rate_limited", "code": code}
    response = httpx.Response(429, headers=headers, json=body,
                              request=httpx.Request("POST", "https://api.mistral.ai/v1/chat/completions"))
    error = openai.RateLimitError(f"Error code: 429 - {body}", response=response, body=body)

    verdict = classify_api_error(error, provider="mistral", model="mistral-medium-latest")
    context = _pool_error_context(None, verdict, extract_api_error_context(error))

    assert (verdict.reason, verdict.retryable) == (FailoverReason(reason), reason == "rate_limit")
    assert verdict.should_fallback
    assert pool_failure_reason(verdict.reason, context, verdict.billing_unverified) == bench
