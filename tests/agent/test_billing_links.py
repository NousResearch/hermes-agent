"""Tests for provider-agnostic billing recovery links (agent/billing_links.py).

Behavior/invariant tests — no snapshotting of the exact URL strings beyond the
few that are the whole point of the mapping (the host they must land on).
"""

from __future__ import annotations

import pytest

from agent.anthropic_adapter import _auth_style
from agent.anthropic_credentials import anthropic_route_is_oauth
from agent.billing_links import (
    build_billing_block,
    is_nous_inference_route,
)

def test_is_nous_inference_route_helper():
    assert is_nous_inference_route("nous", "") is True
    assert is_nous_inference_route("", "https://inference-api.nousresearch.com/v1") is True
    assert is_nous_inference_route("openai", "https://api.openai.com/v1") is False

def test_known_provider_by_slug_resolves_label_and_url():
    block = build_billing_block(provider="openai", base_url="", model="gpt-5")
    assert block.is_nous is False
    assert block.provider_label == "OpenAI"
    assert block.billing_url is not None
    assert "openai.com" in block.billing_url


def test_google_ai_ultra_resolves_ultra_url_not_aistudio_billing():
    from agent.conversation_loop import _billing_or_entitlement_message

    for slug in ("google-ai-ultra", "google-account"):
        block = build_billing_block(
            provider=slug,
            base_url="https://generativelanguage.googleapis.com/v1beta/interactions",
            model="gemini-4-neon",
        )
        assert block.is_nous is False
        assert block.provider_label == "Google AI Ultra plan"
        assert block.billing_url == "https://ai.dev/ultra"
        assert "aistudio.google.com/app/billing" not in (block.billing_url or "")

        msg = _billing_or_entitlement_message(
            capability="chat",
            provider=slug,
            base_url="https://generativelanguage.googleapis.com/v1beta/interactions",
            model="gemini-4-neon",
        )
        assert "https://ai.dev/ultra" in msg
        assert "aistudio.google.com/app/billing" not in msg


def test_gemini_api_key_still_resolves_aistudio_billing():
    block = build_billing_block(
        provider="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/interactions",
        model="gemini-4-neon",
    )
    assert block.is_nous is False
    assert block.provider_label == "Google AI"
    assert block.billing_url == "https://aistudio.google.com/app/billing"


# The guidance follows the wire the request went out on, not the provider slug.
_OAUTH_TOKEN = "sk-ant-oat01-" + "x" * 24
_API_KEY = "sk-ant-api03-" + "x" * 24
_CREDIT_BALANCE_400 = "Your credit balance is too low to access the Anthropic API."


class _BillingWall(Exception):
    status_code = 400

    def __init__(self, message):
        super().__init__(message)
        self.body = {"error": {"type": "invalid_request_error", "message": message}}


class _Agent:
    """What the terminal paths read; every other attribute is a no-op helper."""
    log_prefix = ""

    def __init__(self, provider, oauth):
        self.provider, self._is_anthropic_oauth, self.printed = provider, oauth, []

    def _summarize_api_error(self, error):
        return str(error)

    def _vprint(self, line, **_kwargs):
        self.printed.append(line)

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def _terminal_results(provider, base_url, oauth, body):
    """``(result, every text surface)`` from the non-retryable and the max-retries terminal paths."""
    from agent.error_classifier import classify_api_error
    from agent.turn_recovery import max_retries_exhausted_result, nonretryable_client_error_result

    error = _BillingWall(body)
    classified = classify_api_error(error, provider=provider)
    shared = dict(api_kwargs=None, api_messages=[], messages=[], conversation_history=None,
                  approx_tokens=10, provider=provider, base_url=base_url, model="claude-sonnet-5-5")
    for terminal, extra in (
        (nonretryable_client_error_result, dict(status_code=400, api_call_count=1)),
        (max_retries_exhausted_result, dict(attempts=3, is_rate_limited=False, error_msg=body.lower(), api_call_count=3)),
    ):
        agent = _Agent(provider, oauth)
        result = terminal(agent, error, classified, **shared, **extra)
        yield result, ("\n".join(agent.printed), result["final_response"])


@pytest.mark.parametrize("provider,base_url,credential", [
    pytest.param("anthropic", "", _OAUTH_TOKEN, id="native-default-host"),
    pytest.param("anthropic", None, _OAUTH_TOKEN, id="native-base-url-none"),
    pytest.param("work-claude", "https://api.anthropic.com", _OAUTH_TOKEN, id="custom-slug-native-host"),
    pytest.param("anthropic", "http://127.0.0.1:4000", _OAUTH_TOKEN, id="anthropic-slug-local-proxy"),
    pytest.param("anthropic", "https://api.minimax.io/anthropic", _OAUTH_TOKEN, id="anthropic-slug-minimax"),
    pytest.param("anthropic", "https://api.anthropic.com", _API_KEY, id="native-host-api-key"),
])
def test_subscription_page_iff_the_request_went_out_as_a_claude_sign_in(provider, base_url, credential):
    """A Claude sign-in is topped up on claude.ai, a Console API key in the Console: the guidance and
    the billing_block button must both follow the auth style the client actually sent."""
    oauth = anthropic_route_is_oauth(base_url, credential, provider=provider)
    on_subscription = _auth_style(credential, base_url, base_url, provider) == "oauth"

    for result, surfaces in _terminal_results(provider, base_url, oauth, _CREDIT_BALANCE_400):
        assert ("claude.ai" in (result["billing_block"]["billing_url"] or "")) is on_subscription
        for surface in surfaces:
            assert ("claude.ai/settings/usage" in surface) is on_subscription


def test_a_fallback_provider_keeps_its_own_billing_page():
    """``_is_anthropic_oauth`` outlives a fallback from a Claude sign-in to another provider, whose
    billing wall must not send the user to claude.ai."""
    for result, surfaces in _terminal_results("openrouter", "https://openrouter.ai/api/v1", True, _CREDIT_BALANCE_400):
        assert "openrouter.ai" in result["billing_block"]["billing_url"]
        assert not any("claude.ai" in surface for surface in surfaces)


@pytest.mark.parametrize("body,may_be_misread", [
    pytest.param(_CREDIT_BALANCE_400, True, id="console-credit-error"),
    pytest.param("You're out of extra usage. Add more at claude.ai/settings/usage and keep going.", False,
                 id="subscription-wall"),
])
def test_console_credit_error_on_a_sign_in_names_the_possible_misread(body, may_be_misread):
    """A Console key misread as OAuth gets Anthropic's Console credit error (#133856), which no top-up
    fixes; a real subscription wall must not suggest a misread."""
    for _, surfaces in _terminal_results("anthropic", "https://api.anthropic.com", True, body):
        for surface in surfaces:
            assert ("issues/133856" in surface) is may_be_misread
