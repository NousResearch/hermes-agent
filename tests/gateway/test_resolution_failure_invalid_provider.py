"""A chat pinned to a provider that is no longer registered fails as a provider choice, never as a
rejected API key (#151085): the client must offer another model, not "Update API key"."""
from __future__ import annotations

import json

import pytest

from hermes_constants import get_hermes_home


def _removed_provider_error(via_gateway: bool):
    from gateway.run import _resolve_runtime_agent_kwargs_for_provider
    from hermes_cli.runtime_provider import resolve_runtime_provider

    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(json.dumps({"model": {"provider": "openrouter", "default": "m"}}), encoding="utf-8")
    with pytest.raises(Exception) as caught:
        if via_gateway:  # the channel resolver wraps the resolver's AuthError in a RuntimeError
            _resolve_runtime_agent_kwargs_for_provider("sohuplus", target_model="m")
        else:
            resolve_runtime_provider(requested="sohuplus", target_model="m")
    return caught.value


def _surface(exc, platform):
    from agent.error_surface import build_error_surface_from_result
    from gateway.run_turn_runner import _resolution_failure_reply

    text, reason, retryable = _resolution_failure_reply(exc, platform)
    surface = build_error_surface_from_result(
        {"failed": True, "error": str(exc), "failure_reason": reason, "failure_retryable": retryable},
        provider="sohuplus")
    return text, surface


@pytest.mark.parametrize("platform_name, via_gateway", [("LOCAL", False), ("TELEGRAM", False), ("TELEGRAM", True)])
def test_removed_provider_pin_is_a_provider_choice_not_a_rejected_key(platform_name, via_gateway):
    from gateway.config import Platform

    exc = _removed_provider_error(via_gateway)
    text, surface = _surface(exc, getattr(Platform, platform_name))

    assert "Unknown provider 'sohuplus'" in text
    assert (surface["layer"], surface["code"], surface["retryable"]) == ("provider", "invalid_provider", False)
    assert surface["message"] == str(exc)
    assert "auth_kind" not in surface


def test_a_credential_failure_still_offers_the_key_fix():
    from gateway.config import Platform
    from hermes_cli.auth import AuthError

    _, surface = _surface(AuthError("API key rejected", provider="openrouter", code="invalid_api_key"), Platform.LOCAL)

    assert (surface["layer"], surface["code"]) == ("auth", "auth_permanent")


@pytest.mark.parametrize(("code", "reason"), [
    ("missing_external_process_cli",
     "Vendor CLI needs the `vendor` command, and Hermes can't find it. Install Vendor, then try again."),
    ("pool_signed_out",
     "Every login in this profile's 'vendor-cli' credential pool is signed out or out of rotation. Sign one in again."),
])
def test_an_unusable_provider_cli_login_names_its_own_fix_in_a_chat_not_a_sign_in(code, reason):
    """A messaging chat on an external-process provider whose CLI isn't installed on the gateway host, or whose
    pooled logins are all signed out, gets the resolver's install or sign-in sentence; "use /login" fixes
    neither (hermes-agent#150427)."""
    from gateway.config import Platform
    from hermes_cli.auth import AuthError

    wrapped = RuntimeError("resolution failed")
    wrapped.__cause__ = AuthError(reason, provider="vendor-cli", code=code, relogin_required=code == "pool_signed_out")
    from gateway.run_turn_runner import _resolution_failure_reply

    text, _, retryable = _resolution_failure_reply(wrapped, Platform.TELEGRAM)
    assert text == f"⚠️ {reason}" and "/login" not in text and retryable is False
