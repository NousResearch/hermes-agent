"""Provider/data-policy refusals fail over on the first attempt instead of riding the retry ladder (#173409).

The Nous Portal answers a model its organization's provider policy excludes with a 404
``provider_policy_may_restrict`` whose wording matched no policy pattern, so it fell to the
retryable ``unknown`` verdict and burned ``api_max_retries`` before the fallback chain ran.
"""

import pytest

from agent.error_classifier import FailoverReason, classify_api_error


class _APIError(Exception):
    def __init__(self, message, status_code=None, body=None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body or {}


_PORTAL_MSG = ("Nothing available for 'openai/gpt-6.3-astra' with the options requested. "
               "Your organization's provider policy is in force and may be the reason.")
_PORTAL_404 = {"status": 404, "message": _PORTAL_MSG, "code": "provider_policy_may_restrict"}
_REWORDED = {**_PORTAL_404, "message": "No route satisfies the requested options."}


@pytest.mark.parametrize(("provider", "error"), [
    # The exact body the Portal returned in the report.
    ("nous", _APIError("Not Found", 404, _PORTAL_404)),
    # Wording alone (no code), on a 404 and with no status.
    ("nous", _APIError(_PORTAL_MSG, 404)),
    ("nous", Exception(_PORTAL_MSG)),
    # Code alone survives a reworded message, on a 404 and with no status.
    ("nous", _APIError("Not Found", 404, _REWORDED)),
    ("nous", _APIError("upstream error", body={"code": "provider_policy_may_restrict", "message": "Refused."})),
    # The code decides even when the sentence reads like a missing or retired model.
    ("nous", _APIError("Not Found", 404, {**_PORTAL_404, "message": "The model does not exist or has been retired."})),
    # The OpenRouter wordings the same tuple already carried keep working.
    ("openrouter", _APIError("No endpoints available matching your guardrail restrictions and data policy", 404)),
    ("openrouter", _APIError("No endpoints available matching your data policy (Paid model training)", 404)),
    ("openrouter", Exception("No endpoints found matching your data policy")),
])
def test_provider_policy_refusal_falls_back_without_retry(provider, error):
    result = classify_api_error(error, provider=provider, model="openai/gpt-6.3-astra")
    assert result.reason == FailoverReason.provider_policy_blocked
    assert (result.retryable, result.should_fallback) == (False, True)


def test_unrelated_404_code_stays_retryable_unknown():
    e = _APIError("Not Found", 404, {"code": "route_not_found", "message": "Not Found"})
    result = classify_api_error(e, provider="nous", model="openai/gpt-6.3-astra")
    assert result.reason == FailoverReason.unknown
    assert (result.retryable, result.should_fallback) == (True, False)
