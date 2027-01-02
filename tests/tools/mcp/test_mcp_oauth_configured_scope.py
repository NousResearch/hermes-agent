"""``oauth.scope`` against the scopes a stored MCP sign-in already carries."""

from __future__ import annotations

import asyncio
import logging

import pytest

pytest.importorskip("mcp.client.auth.oauth2")
import httpx
from mcp.shared.auth import OAuthToken

from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tools.mcp.auth import force_interactive_oauth
from tools.mcp.auth.coordinator import MCPOAuthManager, prepare_oauth_config

URL = "https://mail.example/mcp"



def _warnings_on_first_request(caplog, configured, granted, *, name="mail", url=URL, home=None) -> list[str]:
    """Store a sign-in with *granted* scopes in *home* (default: the test's own), then send a request with it."""
    oauth = {"scope": configured} if configured else {}

    async def first_request(provider):
        flow = provider.async_auth_flow(httpx.Request("POST", url))
        request = await flow.__anext__()
        await flow.aclose()
        return request.headers.get("authorization")

    token = set_hermes_home_override(home)
    try:
        _cfg, storage = prepare_oauth_config(name, url, oauth)
        asyncio.run(storage.set_tokens(
            OAuthToken(access_token="tok-TEST", token_type="Bearer", expires_in=3600, scope=granted)))
        with force_interactive_oauth():
            provider = MCPOAuthManager().get_or_build_provider(name, url, oauth)
        with caplog.at_level(logging.WARNING):
            assert asyncio.run(first_request(provider)) == "Bearer tok-TEST"
    finally:
        reset_hermes_home_override(token)
    assert "tok-TEST" not in caplog.text
    return [r.getMessage() for r in caplog.records if "oauth.scope" in r.getMessage()]


@pytest.mark.parametrize("configured, granted, named", [
    ("mail.read", "mail.read mail.send", "mail.send"),
    ("mail.read", "mail.read offline_access", None),
    ("mail.read mail.send", "mail.read", None),
    ("mail.read", None, None),
    (None, "mail.read mail.send", None),
    ("repo read:org", "repo,read:org", None),
    ("repo", "repo,read:org", "read:org"),
], ids=["narrowed", "sdk-added", "widened", "not-recorded", "not-configured", "commas-equal", "commas-narrowed"])
def test_a_stored_sign_in_broader_than_the_configured_scope_is_named(
        hermes_home, caplog, configured, granted, named) -> None:
    """Narrowing ``oauth.scope`` does not narrow the grant already stored, which stays in use."""
    warned = _warnings_on_first_request(caplog, configured, granted)
    assert [f"({named})" in message for message in warned] == ([True] if named else [])


@pytest.mark.parametrize("configured, warns", [(None, False), ("mcp:connect", True)], ids=["filled-in", "configured"])
def test_a_scope_hermes_fills_in_is_not_taken_for_the_users_setting(hermes_home, caplog, configured, warns) -> None:
    warned = _warnings_on_first_request(
        caplog, configured, "mcp:connect file:read", name="figma", url="https://mcp.figma.com/mcp")
    assert bool(warned) is warns


def test_provider_is_rebuilt_when_configured_scope_tightens(hermes_home) -> None:
    manager = MCPOAuthManager()
    with force_interactive_oauth():
        wide = manager.get_or_build_provider("mail", URL, {"scope": "mail.read mail.send", "cimd": False})
        config = {"scope": "mail.read", "cimd": False}
        narrow = manager.get_or_build_provider("mail", URL, config)
        assert manager.get_or_build_provider("mail", URL, config) is narrow

    assert narrow is not wide
    assert narrow.context.client_metadata.scope == "mail.read"


@pytest.mark.parametrize("profile, sticky, command", [
    ("work", None, "hermes -p work mcp login 'my mail'"),
    (None, "work", "hermes -p default mcp login 'my mail'"),
    (None, None, "hermes mcp login 'my mail'"),
], ids=["named", "default-while-another-is-sticky", "default"])
def test_the_login_command_names_the_profile_that_owns_the_sign_in(
        hermes_home, caplog, profile, sticky, command) -> None:
    """One gateway serves every profile; a bare ``hermes`` in the user's shell follows the sticky one."""
    home = hermes_home / "profiles" / profile if profile else None
    if home:
        home.mkdir(parents=True)
    if sticky:
        (hermes_home / "active_profile").write_text(sticky, encoding="utf-8")
    [warning] = _warnings_on_first_request(caplog, "mail.read", "mail.read mail.send", name="my mail", home=home)
    assert warning.endswith(f"run: {command}")
