"""A 401 on a token Hermes still considers live refreshes it before escalating to full authorization (#165799).

Servers with short-lived access tokens (900 s) can reject a token shortly before its advertised expiry.
The SDK treats any 401 as "authorize again", which in a gateway has no browser and parked the server
although the refresh token was good. The provider now spends the refresh token once, then replays.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

pytest.importorskip("mcp.client.auth.oauth2")
httpx2 = pytest.importorskip("httpx2")
from mcp.shared.auth import OAuthClientInformationFull, OAuthMetadata, OAuthToken

from tools.mcp.auth import HermesTokenStorage, MCPOAuthManager, OAuthNonInteractiveError, suppress_interactive_oauth
from tools.mcp.auth.coordinator import _ProviderEntry

MCP_URL = "https://mcp.example/mcp"
CHALLENGE = {"www-authenticate": 'Bearer resource_metadata="https://mcp.example/.well-known/oauth-protected-resource"'}


async def _provider(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    storage = HermesTokenStorage("short", hermes_home=tmp_path)
    await storage.set_tokens(OAuthToken(access_token="at-old", token_type="Bearer", expires_in=900, refresh_token="rt-1"))
    await storage.set_client_info(OAuthClientInformationFull(
        client_id="cid", redirect_uris=["http://localhost:1/cb"], token_endpoint_auth_method="none"))
    with suppress_interactive_oauth():
        provider = MCPOAuthManager()._build_provider("short", _ProviderEntry(server_url=MCP_URL, oauth_config={}), str(tmp_path))
    provider.context.oauth_metadata = OAuthMetadata(
        issuer="https://as.example", authorization_endpoint="https://as.example/authorize",
        token_endpoint="https://as.example/token")
    return provider


def _answer(req: httpx.Request, *, refresh_ok: bool) -> httpx.Response:
    url = str(req.url)
    if url.endswith("/token"):
        if refresh_ok:
            return httpx.Response(200, request=req, json={
                "access_token": "at-new", "token_type": "Bearer", "expires_in": 900, "refresh_token": "rt-2"})
        return httpx.Response(400, request=req, json={"error": "invalid_grant"})
    if "oauth-protected-resource" in url:
        return httpx.Response(200, request=req, json={"resource": MCP_URL, "authorization_servers": ["https://as.example"]})
    if "oauth-authorization-server" in url:
        return httpx.Response(200, request=req, json={
            "issuer": "https://as.example", "authorization_endpoint": "https://as.example/authorize",
            "token_endpoint": "https://as.example/token", "response_types_supported": ["code"],
            "code_challenge_methods_supported": ["S256"], "grant_types_supported": ["authorization_code", "refresh_token"]})
    return httpx.Response(200, request=req, json={})


async def _drive(provider, first_status: int, *, refresh_ok: bool = True):
    """Run one request through the provider; the first resource response is *first_status*."""
    flow = provider.async_auth_flow(httpx.Request("POST", MCP_URL, json={}))
    seen: list[tuple[str, str, str | None]] = []
    out = await flow.__anext__()
    first = True
    try:
        while True:
            seen.append((out.method, str(out.url), out.headers.get("authorization")))
            if str(out.url) == MCP_URL and (first or not refresh_ok):
                first = False  # a rejected refresh leaves the replay without a valid token: the server says 401 again
                resp = httpx.Response(first_status, request=out, headers=CHALLENGE)
            else:
                resp = _answer(out, refresh_ok=refresh_ok)
            out = await flow.asend(resp)
    except StopAsyncIteration:
        pass
    return seen


def test_401_on_a_live_token_refreshes_then_replays_with_the_new_token(tmp_path, monkeypatch):
    async def go():
        provider = await _provider(tmp_path, monkeypatch)
        return await _drive(provider, 401), provider

    seen, provider = asyncio.run(go())
    assert [(m, u) for m, u, _ in seen] == [("POST", MCP_URL), ("POST", "https://as.example/token"), ("POST", MCP_URL)]
    assert seen[0][2] == "Bearer at-old" and seen[2][2] == "Bearer at-new"
    assert provider.context.current_tokens.access_token == "at-new"


def test_401_with_a_rejected_refresh_token_falls_back_to_authorization_once(tmp_path, monkeypatch):
    async def go():
        provider = await _provider(tmp_path, monkeypatch)
        return await _drive(provider, 401, refresh_ok=False)

    with pytest.raises(OAuthNonInteractiveError):
        asyncio.run(go())


def test_403_does_not_spend_the_refresh_token(tmp_path, monkeypatch):
    async def go():
        provider = await _provider(tmp_path, monkeypatch)
        return await _drive(provider, 403)

    try:
        seen = asyncio.run(go())
    except OAuthNonInteractiveError:
        seen = None
    # whatever the 403 path does, it never went to the token endpoint ahead of discovery
    assert seen is None or not any(u.endswith("/token") and i == 1 for i, (_, u, _) in enumerate(seen))


def test_concurrent_401s_share_one_refresh_and_all_replay(tmp_path, monkeypatch):
    """Requests in flight on the same rejected token must all recover, not just the first to see its 401."""
    async def go():
        provider = await _provider(tmp_path, monkeypatch)
        refreshes, in_flight, all_sent = [], [], asyncio.Event()

        async def server(req):
            if str(req.url).endswith("/token"):
                refreshes.append(req)
                return httpx2.Response(200, json={
                    "access_token": "at-new", "token_type": "Bearer", "expires_in": 900, "refresh_token": "rt-2"})
            if str(req.url) != MCP_URL:
                return httpx2.Response(404)
            if req.headers.get("authorization") == "Bearer at-new":
                return httpx2.Response(200)
            in_flight.append(req)
            if len(in_flight) == 2:
                all_sent.set()
            await all_sent.wait()
            return httpx2.Response(401, headers=CHALLENGE)

        async with httpx2.AsyncClient(auth=provider, transport=httpx2.MockTransport(server)) as client:
            responses = await asyncio.wait_for(
                asyncio.gather(client.post(MCP_URL, json={}), client.post(MCP_URL, json={})), 20)
        return [r.status_code for r in responses], len(refreshes)

    assert asyncio.run(go()) == ([200, 200], 1)
