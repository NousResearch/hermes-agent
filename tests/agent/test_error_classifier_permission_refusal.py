"""A 403 that calls itself a permission refusal is not a bill, whatever its ``code`` says.

Relays reuse a billing-shaped code for their default 403: OmniRoute 3.8.49 answers a combo
allow-list denial with ``type: permission_error`` and ``code: insufficient_quota``, which is that
release's default 403 code and not a claim about a balance. The serialized body reaches the
message scan, so the word alone classified the refusal as ``billing`` — which benched credentials
that were healthy (``should_rotate_credential``) and told the user to top up an account with no
billing relationship to the gateway (#146649). The structured ``type`` is the reliable half of
that body, and the sibling case already honours it: a 403 whose body self-identifies as a server
error is read as one.

"""

import json

import httpx
import openai
import pytest

from agent.error_classifier import FailoverReason, classify_api_error


class _APIError(Exception):
    """Simulates an OpenAI SDK status error carrying an already-parsed JSON body."""

    def __init__(self, status_code, body):
        super().__init__(f"Error code: {status_code} - {json.dumps(body)}")
        self.status_code = status_code
        self.body = body


def _combo_denial(type_name, code, message='Combo "deepseek-flash-alpha" is not allowed for this API key'):
    return {"error": {"message": message, "type": type_name, "code": code}}


def _sdk_error(status_code, body):
    """The exception the OpenAI SDK raises for this response (it unwraps ``body["error"]``)."""
    response = httpx.Response(status_code, json=body, request=httpx.Request("POST", "http://localhost:20128/v1"))
    return openai.OpenAI(api_key="test", base_url="http://localhost:20128/v1")._make_status_error_from_response(response)


@pytest.mark.parametrize("make_error", [_APIError, _sdk_error], ids=["wrapped-body", "sdk"])
@pytest.mark.parametrize("type_name, code", [
    ("permission_error", "insufficient_quota"),
    # OmniRoute >=3.8.52 moved the code but kept a permission type; same verdict.
    ("permission_denied", "permission_denied"),
])
def test_permission_refusal_wearing_a_billing_code_is_policy_blocked(type_name, code, make_error):
    result = classify_api_error(
        make_error(403, _combo_denial(type_name, code)),
        provider="custom",
        model="deepseek-flash-alpha",
        base_url="http://localhost:20128/v1",
    )

    assert result.reason == FailoverReason.provider_policy_blocked
    # A permission refusal says nothing about the credential, so the pool must keep serving it.
    assert result.should_rotate_credential is False
    assert result.should_fallback is True
    assert result.retryable is False
    assert result.billing_unverified is False


@pytest.mark.parametrize("body, reason, provider", [
    # A real quota wall keeps reading as billing — including when the relay mislabels its type.
    (
        _combo_denial(
            "insufficient_quota",
            "insufficient_quota",
            "You exceeded your current quota, please check your plan and billing details",
        ),
        FailoverReason.billing, "custom",
    ),
    (
        _combo_denial("permission_error", "budget_exceeded", "Budget limit exceeded (monthly limit)"),
        FailoverReason.billing, "custom",
    ),
    # The 403 billing branch's own wall wording (not only _BILLING_PATTERNS) keeps reading as billing.
    (
        _combo_denial("permission_error", "insufficient_quota", "API key limit exceeded."),
        FailoverReason.billing, "custom",
    ),
    # Without a structured permission claim the 403 keeps its previous reading.
    (
        _combo_denial("invalid_request_error", "forbidden", "Forbidden"),
        FailoverReason.auth, "custom",
    ),
    # xAI's own spending-limit code outranks a permission type label on it.
    (
        _combo_denial("permission_error", "personal-team-blocked:spending-limit", "Access denied for this account"),
        FailoverReason.billing, "xai-oauth",
    ),
])
def test_403_bodies_that_are_not_bare_permission_refusals_keep_their_verdict(body, reason, provider):
    result = classify_api_error(_APIError(403, body), provider=provider)

    assert result.reason == reason


@pytest.mark.parametrize("code, reason, should_fallback", [
    ("reasoning_effort_not_allowed", FailoverReason.reasoning_configuration, False),
    ("unsupported_country_region_territory", FailoverReason.region_blocked, True),
])
def test_permission_type_does_not_hide_a_specific_403_cause(code, reason, should_fallback):
    """A generic permission type on a body whose code names the region or the workspace's reasoning
    policy reports that cause; a reasoning refusal stops instead of silently falling back."""
    body = {"error": {"message": "Request not permitted", "type": "permission_denied", "code": code}}
    result = classify_api_error(_sdk_error(403, body), provider="openai", model="gpt-5.4")

    assert (result.reason, result.should_fallback) == (reason, should_fallback)
