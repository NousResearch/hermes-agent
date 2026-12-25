"""A throttle a gateway answers with an auth status (401/403) is a rate limit, not a rejected key."""

from __future__ import annotations

import httpx
import openai
import pytest

from agent.credential_auth_recovery import key_was_judged
from agent.error_classifier import FailoverReason, classify_api_error


def _classify(status: int, error: dict, provider: str = "custom"):
    response = httpx.Response(status, json={"error": error}, request=httpx.Request("POST", "http://gw/v1"))
    exc = openai.OpenAI(api_key="x", base_url="http://gw/v1")._make_status_error_from_response(response)
    return classify_api_error(exc, provider=provider, model="m")


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize("error", [
    {"message": "Rate limit burst, slow down", "type": "rate_limit_error", "code": "rate_limit_exceeded"},
    {"message": "slow down", "type": "rate_limit_error", "code": 1302},
    {"message": "Your account has reached its usage limit. Please try again later.", "code": "usage_limit_reached"},
])
def test_limit_named_by_code_or_type_is_retried_without_judging_the_key(status, error):
    result = _classify(status, error)
    assert (result.reason, result.retryable) == (FailoverReason.rate_limit, True)
    assert not key_was_judged(result)  # no forced OAuth refresh for a key that was never refused


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize("error", [
    {"message": "Incorrect API key provided", "type": "invalid_request_error", "code": "invalid_api_key"},
    {"message": "This key has no rate limit tier; access denied", "code": "access_denied"},  # wording is no proof
])
def test_refused_key_stays_auth(status, error):
    result = _classify(status, error)
    assert (result.reason, result.retryable) == (FailoverReason.auth, False)
    assert key_was_judged(result)


@pytest.mark.parametrize(("error", "reason"), [
    ({"message": "Access denied for this model", "type": "permission_error", "code": "rate_limit_exceeded"},
     FailoverReason.provider_policy_blocked),
    ({"message": "Insufficient credits", "type": "rate_limit_error"}, FailoverReason.billing),
])
def test_specific_403_causes_outrank_the_throttle_code(error, reason):
    assert _classify(403, error).reason is reason
