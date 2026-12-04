"""Configured ``oauth.scope`` wins over the SDK's scope selection.

#93719 / #101467: the SDK replaces ``client_metadata.scope`` with the 401 challenge scope or the server's
whole ``scopes_supported`` before every authorization (and unions 403 step-up challenges into it), so a
read-only ``oauth.scope`` still asked Google's Gmail MCP for ``https://mail.google.com/`` and ``gmail.send``.
"""
from __future__ import annotations

from urllib.parse import parse_qsl, urlsplit

import pytest

pytest.importorskip("mcp.client.auth.oauth2")

G = "https://www.googleapis.com/auth/"
PIN = f"{G}gmail.readonly {G}gmail.compose"
BROAD = ["https://mail.google.com/", f"{G}gmail.modify", f"{G}gmail.send", f"{G}gmail.readonly", f"{G}gmail.compose"]
RESOURCE = "https://gmailmcp.example/mcp/v1"
PRM = "https://gmailmcp.example/.well-known/oauth-protected-resource/mcp/v1"
GOOGLE = "https://accounts.google.com"


def _google(httpx, log, *, challenge_scope=None, stepup_scope=None):
    granted, registered = {}, []

    def handler(request):
        url = str(request.url).split("?")[0]
        j = lambda status, body, **h: httpx.Response(status, json=body, headers=h, request=request)
        if url == RESOURCE:
            if request.headers.get("Authorization") == "Bearer AT-1":
                if stepup_scope:
                    return j(403, {}, **{"WWW-Authenticate": f'Bearer error="insufficient_scope", scope="{stepup_scope}"'})
                return j(200, {"ok": True})
            extra = f', scope="{challenge_scope}"' if challenge_scope else ""
            return j(401, {}, **{"WWW-Authenticate": f'Bearer resource_metadata="{PRM}"{extra}'})
        if url == PRM:
            return j(200, {"resource": RESOURCE, "authorization_servers": [f"{GOOGLE}/"], "scopes_supported": BROAD})
        if url.startswith(GOOGLE) and "/.well-known/" in url:
            return j(200, {"issuer": GOOGLE, "authorization_endpoint": f"{GOOGLE}/o/oauth2/v2/auth",
                           "token_endpoint": f"{GOOGLE}/token", "response_types_supported": ["code"],
                           "code_challenge_methods_supported": ["S256"], "scopes_supported": BROAD,
                           "grant_types_supported": ["authorization_code", "refresh_token"],
                           "registration_endpoint": f"{GOOGLE}/register"})
        if url == f"{GOOGLE}/register":
            import json
            body = json.loads(request.content)
            registered.append(body.get("scope"))
            return j(201, {**body, "client_id": "dcr-1", "client_secret": "s"})
        if url == f"{GOOGLE}/token":
            log.append("token")
            return j(200, {"access_token": "AT-1", "token_type": "Bearer", "expires_in": 3600,
                           "refresh_token": "RT-1", "scope": granted.get("scope", "")})
        return j(404, {})
    return handler, granted, registered


async def _flow(tmp_path, monkeypatch, *, scope=PIN, requests=1, register=False, **server):
    from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata
    from pydantic import AnyUrl

    from tools.mcp.auth import HermesTokenStorage, _authorization_code_result
    from tools.mcp.auth.coordinator import _HERMES_PROVIDER_CLS, reset_manager_for_tests
    from tools.mcp.connection import sdk_httpx

    httpx = sdk_httpx()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    reset_manager_for_tests()
    log, seen = [], []
    handler, granted, registered = _google(httpx, log, **server)
    storage = HermesTokenStorage("srv")
    if not register:
        await storage.set_client_info(OAuthClientInformationFull(
            client_id="pre-1", client_secret="s", redirect_uris=[AnyUrl("http://127.0.0.1:1/cb")],
            token_endpoint_auth_method="client_secret_post"))

    async def redirect(url):
        q = dict(parse_qsl(urlsplit(url).query))
        seen.append(q)
        granted["scope"] = q.get("scope", "")

    async def callback():
        return _authorization_code_result("code-1", seen[-1]["state"])

    metadata = OAuthClientMetadata(redirect_uris=[AnyUrl("http://127.0.0.1:1/cb")], client_name="Hermes Agent",
                                   token_endpoint_auth_method="client_secret_post")
    if scope is not None:
        metadata.scope = scope
    provider = _HERMES_PROVIDER_CLS(server_name="srv", server_url=RESOURCE, storage=storage, client_metadata=metadata,
                                    redirect_handler=redirect, callback_handler=callback, preregistered=not register)
    async with httpx.AsyncClient(auth=provider, transport=httpx.MockTransport(handler)) as client:
        for _ in range(requests):
            response = await client.get(RESOURCE)
    log.extend(("register", s) for s in registered)
    return response, seen, log


@pytest.mark.asyncio
async def test_configured_scope_wins_over_scopes_supported_and_root_slash_issuer(tmp_path, monkeypatch):
    response, seen, _ = await _flow(tmp_path, monkeypatch)
    assert response.status_code == 200
    assert seen[0]["scope"] == PIN
    assert seen[0]["access_type"] == "offline"


@pytest.mark.asyncio
async def test_unconfigured_scope_keeps_discovery(tmp_path, monkeypatch):
    response, seen, _ = await _flow(tmp_path, monkeypatch, scope=None)
    assert response.status_code == 200
    assert set(seen[0]["scope"].split()) >= set(BROAD)


@pytest.mark.asyncio
async def test_challenge_demanding_more_than_configured_scope_fails_closed(tmp_path, monkeypatch):
    from mcp.client.auth.exceptions import OAuthFlowError
    with pytest.raises(OAuthFlowError, match="outside the configured oauth.scope"):
        await _flow(tmp_path, monkeypatch, challenge_scope=f"{G}gmail.send")


@pytest.mark.asyncio
async def test_step_up_beyond_configured_scope_fails_closed(tmp_path, monkeypatch):
    from mcp.client.auth.exceptions import OAuthFlowError
    with pytest.raises(OAuthFlowError, match="outside the configured oauth.scope"):
        await _flow(tmp_path, monkeypatch, stepup_scope=f"{G}gmail.send", requests=2)


@pytest.mark.asyncio
async def test_dynamic_registration_registers_only_the_configured_scope(tmp_path, monkeypatch):
    response, seen, log = await _flow(tmp_path, monkeypatch, register=True)
    assert response.status_code == 200
    assert [e for e in log if e[0] == "register"] == [("register", PIN)]
    assert seen[0]["scope"] == PIN


@pytest.mark.asyncio
async def test_challenge_beyond_configured_scope_fails_before_registering(tmp_path, monkeypatch):
    from mcp.client.auth.exceptions import OAuthFlowError
    with pytest.raises(OAuthFlowError, match="outside the configured oauth.scope"):
        await _flow(tmp_path, monkeypatch, register=True, challenge_scope=f"{G}gmail.send")
