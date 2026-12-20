"""Provider safety-filter refusals classify as content_policy_blocked, never as a retryable outage."""

import pytest

from agent.error_classifier import FailoverReason, classify_api_error


class _APIError(Exception):
    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code
        self.body = {}


@pytest.mark.parametrize("status, message", [
    # Output guardrail relayed by OpenRouter / the Nous Portal as an in-band 502 marked provider_unavailable.
    (502, "Upstream error from Alibaba: Output data may contain inappropriate content."),
    (None, "Upstream error from Alibaba: Output data may contain inappropriate content."),
    # Input guardrail: DashScope's documented 400 (code data_inspection_failed).
    (400, "Error code: 400 - {'error': {'message': 'Input data may contain inappropriate content.', "
          "'type': 'data_inspection_failed', 'code': 'data_inspection_failed'}}"),
])
def test_alibaba_guardrail_is_a_content_policy_block_not_an_outage(status, message):
    """Alibaba Model Studio's guardrail refuses this content; retrying the same request repeats the
    refusal, so it must not ride the 5xx / unknown retry ladder."""
    result = classify_api_error(_APIError(message, status), provider="nous", model="qwen/qwen3.8-flash")
    assert result.reason == FailoverReason.content_policy_blocked
    assert result.retryable is False


# --- Structured policy code, neutral message --------------------------------------------------
# A provider can refuse with a typed ``error.code`` and a message that names nothing. The message
# patterns cannot see that, so before the structured-code stage a 403 fell to the generic auth
# fallback: wrong reason, nonretryable for the wrong cause, and credential-rotation advice for a
# refusal the credential did not cause.


class _ProviderFixture(Exception):
    """Synthetic provider exception: status + body only, no network, no SDK."""

    def __init__(self, status, body, message="synthetic response"):
        super().__init__(message)
        self.status_code = status
        self.body = body


_POLICY_CODES = ("content_filter", "responsibleaipolicyviolation", "data_inspection_failed",
                 "content_policy_violation")


@pytest.mark.parametrize("code", _POLICY_CODES)
@pytest.mark.parametrize("status", [400, 403, 422, None])
@pytest.mark.parametrize("envelope", ["nested", "sdk_inner", "no_message", "upper_case"])
def test_structured_policy_code_is_content_policy_not_auth(code, status, envelope):
    body = {
        "nested": {"error": {"code": code, "message": "fixture"}},
        "sdk_inner": {"code": code, "message": "fixture"},
        "no_message": {"error": {"code": code}},
        "upper_case": {"error": {"code": code.upper(), "message": "fixture"}},
    }[envelope]
    result = classify_api_error(_ProviderFixture(status, body))
    assert result.reason == FailoverReason.content_policy_blocked
    assert result.retryable is False


def test_the_reproduced_handoff_shape():
    err = _ProviderFixture(403, {"error": {"code": "content_filter", "message": "fixture"}})
    verdict = classify_api_error(err)
    assert verdict.reason.value == "content_policy_blocked"
    assert verdict.retryable is False


@pytest.mark.parametrize("status, body, expected", [
    # Generic 403 keeps its distinct handling.
    (403, {"error": {"message": "Forbidden"}}, FailoverReason.auth),
    # An unrelated structured code is not a policy code.
    (403, {"error": {"code": "forbidden", "message": "fixture"}}, FailoverReason.auth),
    # Whole-code match only: a longer code that merely contains the word is NOT promoted.
    (403, {"error": {"code": "content_filter_config_error", "message": "fixture"}}, FailoverReason.auth),
    (401, {"error": {"code": "invalid_api_key", "message": "fixture"}}, FailoverReason.auth),
    # Transient outage stays retryable.
    (503, {"error": {"message": "synthetic"}}, FailoverReason.overloaded),
])
def test_non_policy_shapes_are_unchanged(status, body, expected):
    result = classify_api_error(_ProviderFixture(status, body))
    assert result.reason == expected


def test_billing_403_still_wins_over_generic_fallback():
    result = classify_api_error(_ProviderFixture(
        403, {"error": {"code": "insufficient_quota", "message": "You exceeded your current quota"}}))
    assert result.reason == FailoverReason.billing


def test_waf_403_still_reads_as_upstream_block():
    result = classify_api_error(_ProviderFixture(
        403, {"error": {"message": "Access denied by the CDN: your request was blocked"}}), provider="openai")
    assert result.reason != FailoverReason.content_policy_blocked


def test_plugin_hook_keeps_precedence_over_structured_policy_code(monkeypatch):
    """The new stage runs after plugin hooks: a plugin that classifies this shape still wins."""
    from hermes_cli import plugins

    monkeypatch.setattr(plugins, "get_plugin_error_classification",
                        lambda **kw: {"reason": FailoverReason.rate_limit})
    result = classify_api_error(_ProviderFixture(403, {"error": {"code": "content_filter", "message": "x"}}))
    assert result.reason == FailoverReason.rate_limit
