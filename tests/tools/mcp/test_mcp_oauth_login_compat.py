"""MCP OAuth login against servers that never challenge, and monday.com's origin-only ``iss``.

#89412 / #137289: Google's hosted MCP servers serve ``initialize``/``tools/list`` anonymously, so a login
probe never saw a 401 and never authorized. Inside ``request_authorization`` (``hermes mcp login``) the
real provider authorizes anyway; outside it (every background connect) an anonymous 200 stays a 200.
#96107: monday.com's metadata names ``https://auth.monday.com/mcp`` and its redirect carries
``iss=https://auth.monday.com``; only that origin of a path issuer is tolerated.
"""
from __future__ import annotations

from urllib.parse import parse_qsl, urlsplit

import pytest

pytest.importorskip("mcp.client.auth.oauth2")

RESOURCE = "https://mcp.example/mcp"
AS = "https://auth.example"


def _server(httpx, log, *, anonymous_ok: bool, issuer: str):
    def handler(request):
        url = str(request.url).split("?")[0]
        log.append(url)
        j = lambda status, body, **h: httpx.Response(status, json=body, headers=h, request=request)
        if url == RESOURCE:
            if request.headers.get("Authorization") == "Bearer AT-1":
                return j(200, {"authed": True})
            if anonymous_ok:
                return j(200, {"authed": False})
            return j(401, {}, **{"WWW-Authenticate": "Bearer"})
        if url == "https://mcp.example/.well-known/oauth-protected-resource/mcp":
            return j(200, {"resource": RESOURCE, "authorization_servers": [issuer]})
        if url.startswith(AS) and "/.well-known/oauth-authorization-server" in url:
            return j(200, {"issuer": issuer, "authorization_endpoint": f"{AS}/authorize",
                           "token_endpoint": f"{AS}/token", "response_types_supported": ["code"],
                           "code_challenge_methods_supported": ["S256"],
                           "authorization_response_iss_parameter_supported": True})
        if url == f"{AS}/token":
            return j(200, {"access_token": "AT-1", "token_type": "Bearer", "expires_in": 3600, "refresh_token": "RT-1"})
        return j(404, {})
    return handler


async def _get(tmp_path, monkeypatch, *, anonymous_ok=False, issuer=AS, redirect_iss=None, login=False):
    import contextlib

    from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata
    from pydantic import AnyUrl

    from tools.mcp.client import sdk_httpx
    from tools.mcp.oauth import HermesTokenStorage, _authorization_code_result
    from tools.mcp.oauth_manager import _HERMES_PROVIDER_CLS, reset_manager_for_tests
    from tools.mcp.oauth_provider import request_authorization

    httpx = sdk_httpx()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    reset_manager_for_tests()
    log, seen = [], []
    storage = HermesTokenStorage("srv")
    await storage.set_client_info(OAuthClientInformationFull(
        client_id="pre-1", client_secret="s", redirect_uris=[AnyUrl("http://127.0.0.1:1/cb")],
        token_endpoint_auth_method="client_secret_post"))

    async def redirect(url):
        seen.append(dict(parse_qsl(urlsplit(url).query)))

    async def callback():
        return _authorization_code_result("code-1", seen[-1]["state"], redirect_iss or issuer)

    provider = _HERMES_PROVIDER_CLS(
        server_name="srv", server_url=RESOURCE, storage=storage, preregistered=True,
        client_metadata=OAuthClientMetadata(redirect_uris=[AnyUrl("http://127.0.0.1:1/cb")], client_name="Hermes"),
        redirect_handler=redirect, callback_handler=callback)
    scope = request_authorization() if login else contextlib.nullcontext()
    async with httpx.AsyncClient(auth=provider, transport=httpx.MockTransport(
            _server(httpx, log, anonymous_ok=anonymous_ok, issuer=issuer))) as client:
        with scope:
            response = await client.get(RESOURCE)
    return response.json(), seen, log


@pytest.mark.asyncio
async def test_login_authorizes_a_server_that_lists_tools_anonymously(tmp_path, monkeypatch):
    body, seen, log = await _get(tmp_path, monkeypatch, anonymous_ok=True, login=True)
    assert body == {"authed": True}
    assert len(seen) == 1 and f"{AS}/token" in log


@pytest.mark.asyncio
async def test_background_connect_to_anonymous_server_never_authorizes(tmp_path, monkeypatch):
    body, seen, log = await _get(tmp_path, monkeypatch, anonymous_ok=True)
    assert body == {"authed": False}
    assert seen == [] and log == [RESOURCE]


@pytest.mark.asyncio
async def test_origin_iss_of_a_path_issuer_is_accepted(tmp_path, monkeypatch):
    body, _, _ = await _get(tmp_path, monkeypatch, issuer=f"{AS}/mcp", redirect_iss=AS)
    assert body == {"authed": True}


@pytest.mark.parametrize("issuer,redirect_iss", [
    (f"{AS}/mcp", "https://evil.example"),       # another origin
    (f"{AS}/mcp", f"{AS}/other"),                # another path on the same origin
    (AS, "https://evil.example"),                # root issuer: strict rule unchanged
])
@pytest.mark.asyncio
async def test_any_other_iss_mismatch_is_still_rejected(tmp_path, monkeypatch, issuer, redirect_iss):
    from mcp.client.auth.exceptions import OAuthFlowError
    with pytest.raises(OAuthFlowError, match="iss"):
        await _get(tmp_path, monkeypatch, issuer=issuer, redirect_iss=redirect_iss)


def test_redirect_iss_wrapper_is_installed_once_per_provider():
    from types import SimpleNamespace

    from tools.mcp.oauth_provider import HermesProviderMixin

    async def callback():  # pragma: no cover - never awaited here
        return None

    provider = HermesProviderMixin.__new__(HermesProviderMixin)
    provider.context = SimpleNamespace(callback_handler=callback)
    provider._normalize_redirect_iss()
    first = provider.context.callback_handler
    provider._normalize_redirect_iss()
    assert provider.context.callback_handler is first is not callback
