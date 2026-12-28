"""``oauth.scope`` against the scopes a stored MCP sign-in already carries."""

from __future__ import annotations

import asyncio
import logging

import pytest

pytest.importorskip("mcp.client.auth.oauth2")
import httpx
from mcp.shared.auth import OAuthToken

from tools.mcp.auth import force_interactive_oauth
from tools.mcp.auth.coordinator import MCPOAuthManager, prepare_oauth_config

URL = "https://mail.example/mcp"


@pytest.mark.parametrize("configured, granted, named", [
    ("mail.read", "mail.read mail.send", "mail.send"),
    ("mail.read", "mail.read offline_access", None),
    ("mail.read mail.send", "mail.read", None),
    ("mail.read", None, None),
    (None, "mail.read mail.send", None),
], ids=["narrowed", "sdk-added", "widened", "not-recorded", "not-configured"])
def test_a_stored_sign_in_broader_than_the_configured_scope_is_named(
        hermes_home, caplog, configured, granted, named) -> None:
    """Narrowing ``oauth.scope`` does not narrow the grant already stored, which stays in use."""
    oauth = {"scope": configured} if configured else {}
    _cfg, storage = prepare_oauth_config("mail", URL, oauth)
    asyncio.run(storage.set_tokens(
        OAuthToken(access_token="tok-TEST", token_type="Bearer", expires_in=3600, scope=granted)))
    with force_interactive_oauth():
        provider = MCPOAuthManager().get_or_build_provider("mail", URL, oauth)

    async def first_request():
        flow = provider.async_auth_flow(httpx.Request("POST", URL))
        request = await flow.__anext__()
        await flow.aclose()
        return request.headers.get("authorization")

    with caplog.at_level(logging.WARNING):
        assert asyncio.run(first_request()) == "Bearer tok-TEST"
    warned = [r.getMessage() for r in caplog.records if "oauth.scope" in r.getMessage()]
    assert [f"({named})" in message for message in warned] == ([True] if named else [])
    assert "tok-TEST" not in caplog.text
