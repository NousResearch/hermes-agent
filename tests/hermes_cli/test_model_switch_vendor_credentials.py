"""Regression tests for bare vendor model selection with aggregators.

Issue #56465: ``/model mimo-v2.5`` should not switch from an authenticated
aggregator to direct Xiaomi when Xiaomi credentials are missing.
"""

from __future__ import annotations

import re
from unittest.mock import Mock, patch

import httpx
import pytest

from hermes_cli.model_switch import switch_model


_ACCEPTED = {
    "accepted": True,
    "persist": True,
    "recognized": True,
    "message": None,
}


def _runtime_resolver_without_xiaomi(**kwargs):
    requested = kwargs.get("requested")
    if requested == "xiaomi":
        raise RuntimeError("XIAOMI_API_KEY is not configured")
    return {
        "api_key": f"{requested}-token",
        "base_url": f"https://{requested}.example/v1",
        "api_mode": "chat_completions",
    }


def _runtime_resolver_with_xiaomi(**kwargs):
    requested = kwargs.get("requested")
    return {
        "api_key": f"{requested}-token",
        "base_url": f"https://{requested}.example/v1",
        "api_mode": "chat_completions",
    }


def _run_switch(
    *,
    raw_input: str,
    current_provider: str,
    explicit_provider: str = "",
    runtime_resolver=_runtime_resolver_without_xiaomi,
    catalog: list[str] | None = None,
):
    # The real detection ladder: its provider_has_credentials gate decides whether to leave the aggregator.
    import os
    env = {k: v for k, v in os.environ.items() if k != "XIAOMI_API_KEY"}
    if runtime_resolver is _runtime_resolver_with_xiaomi:
        env["XIAOMI_API_KEY"] = "xiaomi-token"
    with patch.dict(os.environ, env, clear=True), \
         patch("hermes_cli.model_switch.list_provider_models", return_value=catalog or []), \
         patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=runtime_resolver), \
         patch("hermes_cli.models_validate.validate_requested_model", return_value=_ACCEPTED), \
         patch("hermes_cli.model_switch.get_model_info", return_value=None), \
         patch("hermes_cli.model_switch.get_model_capabilities", return_value=None):
        return switch_model(
            raw_input=raw_input,
            current_provider=current_provider,
            current_model="old-model",
            current_api_key=f"{current_provider}-token",
            explicit_provider=explicit_provider,
        )


def test_bare_mimo_stays_on_nous_when_xiaomi_credentials_missing():
    result = _run_switch(raw_input="mimo-v2.5", current_provider="nous")

    assert result.success is True, result.error_message
    assert result.target_provider == "nous"
    assert result.new_model == "xiaomi/mimo-v2.5"
    assert result.api_key == "nous-token"


def test_bare_mimo_stays_on_openrouter_when_xiaomi_credentials_missing():
    result = _run_switch(raw_input="mimo-v2.5", current_provider="openrouter")

    assert result.success is True, result.error_message
    assert result.target_provider == "openrouter"
    assert result.new_model == "xiaomi/mimo-v2.5"
    assert result.api_key == "openrouter-token"


def test_explicit_xiaomi_still_reports_missing_credentials():
    result = _run_switch(
        raw_input="mimo-v2.5",
        current_provider="nous",
        explicit_provider="xiaomi",
    )

    assert result.success is False
    assert result.target_provider == "xiaomi"
    assert "hermes auth add xiaomi" in result.error_message
    assert "XIAOMI_API_KEY is not configured" in result.error_message


def test_switch_does_not_send_an_intact_login_through_setup_during_a_refresh_outage():
    from hermes_cli.auth_constants import AuthError, TEMPORARILY_UNAVAILABLE_CODE

    def unavailable(**kwargs):
        raise AuthError("Sign-in refresh is temporarily unavailable.", provider="openai-codex",
                        code=TEMPORARILY_UNAVAILABLE_CODE, retryable=True)

    result = _run_switch(raw_input="gpt-6.3-astra", current_provider="custom", explicit_provider="openai-codex",
                         runtime_resolver=unavailable)
    assert not result.success
    assert result.error_message.startswith("Sign-in refresh is temporarily unavailable.")
    assert "retry" in result.error_message.lower()
    assert "auth add" not in result.error_message


@pytest.mark.parametrize("same_provider", [True, False], ids=["same", "cross"])
@pytest.mark.parametrize("provider, status, headers, delay, hint", [
    ("openai-codex", 429, {"Retry-After": "600"}, 600, "600s"),
    ("openai-codex", 429, {"Retry-After": "1.5"}, 1.5, "2s"),
    ("openai-codex", 429, {}, None, "retry after the usage limit resets"),
    ("nous", 429, {"Retry-After": "600"}, 600, "600s"),
    ("nous", 429, {"x-vercel-mitigated": "challenge", "Retry-After": "1.5"}, 1.5, "2s"),
    ("nous", 429, {}, None, "try again shortly"),
    ("openai-codex", 503, {"Retry-After": "600"}, 600, "600s"),
    ("nous", 503, {"Retry-After": "1.5"}, 1.5, "2s"),
    ("openai-codex", None, {}, None, "temporarily unavailable"),
    ("nous", None, {}, None, "temporarily unavailable"),
])
def test_switch_shows_refresh_retry_window_once_before_validation(same_provider, provider, status, headers, delay, hint):
    from hermes_cli.auth_codex import refresh_codex_oauth_pure
    from hermes_cli.auth_constants import AuthError
    from hermes_cli.auth_nous import _refresh_access_token

    client = Mock()
    if status is None:
        client.post.side_effect = httpx.ConnectError("private transport detail")
    else:
        client.post.return_value = httpx.Response(status, headers=headers)
    with pytest.raises(AuthError) as failure:
        if provider == "nous":
            _refresh_access_token(client=client, portal_base_url="https://portal.example", client_id="test",
                                  refresh_token="unused")
        else:
            with patch("hermes_cli.auth_codex._codex_http_client") as factory:
                factory.return_value.__enter__.return_value = client
                refresh_codex_oauth_pure("unused", "unused")

    with patch("hermes_cli.model_switch.list_provider_models", return_value=["test-model"]), \
         patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=failure.value), \
         patch("hermes_cli.models_validate.validate_requested_model", return_value={"accepted": True}) as validate:
        result = switch_model(raw_input="test-model", current_provider=provider if same_provider else "custom",
                              current_model="old", current_api_key="session-only",
                              explicit_provider="" if same_provider else provider)

    validate.assert_not_called()
    assert not result.success and result.target_provider == provider
    assert not failure.value.relogin_required
    assert "private transport detail" not in result.error_message
    assert "few seconds" not in result.error_message
    assert failure.value.retry_after == delay
    assert result.error_message.count(hint) == 1
    assert re.findall(r"\b\d+(?:\.\d+)?s\b", result.error_message) == ([] if delay is None else [hint])
    assert "auth add" not in result.error_message


def test_bare_mimo_uses_xiaomi_when_credentials_available():
    result = _run_switch(
        raw_input="mimo-v2.5",
        current_provider="nous",
        runtime_resolver=_runtime_resolver_with_xiaomi,
    )

    assert result.success is True, result.error_message
    assert result.target_provider == "xiaomi"
    assert result.new_model == "mimo-v2.5"
    assert result.api_key == "xiaomi-token"


def test_mimo_alias_still_uses_aggregator_catalog_match():
    result = _run_switch(
        raw_input="mimo",
        current_provider="openrouter",
        catalog=["xiaomi/mimo-v2.5-pro"],
    )

    assert result.success is True, result.error_message
    assert result.target_provider == "openrouter"
    assert result.new_model == "xiaomi/mimo-v2.5-pro"
    assert result.resolved_via_alias == "mimo"
