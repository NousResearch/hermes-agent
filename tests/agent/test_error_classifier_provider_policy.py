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


_PORTAL_POLICY_404 = {
    "status": 404,
    "message": "Nothing available for 'openai/gpt-6.3-astra' with the options requested. "
               "Your organization's provider policy is in force and may be the reason.",
    "code": "provider_policy_may_restrict",
}


def _assert_policy_blocked(result):
    assert result.reason == FailoverReason.provider_policy_blocked
    assert (result.retryable, result.should_fallback) == (False, True)


def test_404_portal_provider_policy_fails_over_without_retry():
    e = _APIError("Not Found", 404, _PORTAL_POLICY_404)
    _assert_policy_blocked(classify_api_error(e, provider="nous", model="openai/gpt-6.3-astra"))


def test_404_portal_policy_phrase_without_code():
    e = _APIError(_PORTAL_POLICY_404["message"], 404)
    _assert_policy_blocked(classify_api_error(e, provider="nous", model="openai/gpt-6.3-astra"))


def test_404_unrelated_code_stays_retryable_unknown():
    e = _APIError("Not Found", 404, {"code": "route_not_found", "message": "Not Found"})
    result = classify_api_error(e, provider="nous", model="openai/gpt-6.3-astra")
    assert result.reason == FailoverReason.unknown
    assert (result.retryable, result.should_fallback) == (True, False)


def test_404_portal_policy_code_survives_rewording():
    body = {**_PORTAL_POLICY_404, "message": "No route satisfies the requested options."}
    _assert_policy_blocked(classify_api_error(_APIError("Not Found", 404, body), provider="nous",
                                              model="openai/gpt-6.3-astra"))


def test_statusless_portal_policy_phrase():
    e = Exception(_PORTAL_POLICY_404["message"])
    _assert_policy_blocked(classify_api_error(e, provider="nous", model="openai/gpt-6.3-astra"))


def test_statusless_portal_policy_code():
    e = _APIError("upstream error", body={"code": "provider_policy_may_restrict", "message": "Refused."})
    _assert_policy_blocked(classify_api_error(e, provider="nous", model="openai/gpt-6.3-astra"))


@pytest.mark.parametrize("status_code", [404, None])
@pytest.mark.parametrize("message", [
    "No endpoints available matching your guardrail restrictions and data policy",
    "No endpoints available matching your data policy (Paid model training)",
    "No endpoints found matching your data policy",
])
def test_openrouter_policy_wordings_still_blocked(message, status_code):
    e = _APIError(message, status_code)
    _assert_policy_blocked(classify_api_error(e, provider="openrouter", model="openai/gpt-5"))
