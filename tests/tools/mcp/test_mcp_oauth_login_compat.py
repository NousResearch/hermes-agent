"""MCP OAuth login against servers that never challenge, and monday.com's origin-only ``iss``.

#89412 / #137289: Google's hosted MCP servers serve ``initialize``/``tools/list`` anonymously, so a login
probe never saw a 401 and never authorized. Inside ``request_authorization`` (``hermes mcp login``) the
real provider authorizes anyway; outside it (every background connect) an anonymous 200 stays a 200.
#96107: monday.com's metadata names ``https://auth.monday.com/mcp`` and its redirect carries
``iss=https://auth.monday.com``; only that documented issuer's origin is tolerated.
"""
from __future__ import annotations

from urllib.parse import parse_qsl, urlsplit

import pytest

pytest.importorskip("mcp.client.auth.oauth2")

RESOURCE = "https://mcp.example/mcp"
AS = "https://auth.example"
MONDAY = "https://auth.monday.com"


def _open_event_stream(httpx):
    """An anonymous ``text/event-stream`` answer the server keeps open: one event, then silence."""
    import asyncio

    class OpenEventStream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield b'event: message\ndata: {"jsonrpc": "2.0", "id": 1, "result": {}}\n\n'
            await asyncio.Event().wait()

        async def aclose(self):
            self.closed = True

    return OpenEventStream()


def _server(httpx, log, *, anonymous_ok: bool, issuer: str, sse=None):
    origin = issuer.split("/mcp")[0]  # the authorization server lives on the issuer's origin

    def handler(request):
        url = str(request.url).split("?")[0]
        log.append(url)
        j = lambda status, body, **h: httpx.Response(status, json=body, headers=h, request=request)
        if url == RESOURCE:
            if request.headers.get("Authorization") == "Bearer AT-1":
                return j(200, {"authed": True})
            if sse is not None:
                return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=sse, request=request)
            if anonymous_ok:
                return j(200, {"authed": False})
            return j(401, {}, **{"WWW-Authenticate": "Bearer"})
        if url == "https://mcp.example/.well-known/oauth-protected-resource/mcp":
            return j(200, {"resource": RESOURCE, "authorization_servers": [issuer]})
        if url.startswith(origin) and "/.well-known/oauth-authorization-server" in url:
            return j(200, {"issuer": issuer, "authorization_endpoint": f"{origin}/authorize",
                           "token_endpoint": f"{origin}/token", "response_types_supported": ["code"],
                           "code_challenge_methods_supported": ["S256"],
                           "authorization_response_iss_parameter_supported": True})
        if url == f"{origin}/token":
            return j(200, {"access_token": "AT-1", "token_type": "Bearer", "expires_in": 3600, "refresh_token": "RT-1"})
        return j(404, {})
    return handler


async def _get(tmp_path, monkeypatch, *, anonymous_ok=False, issuer=AS, redirect_iss=None, login=False, sse=None):
    import contextlib

    from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata
    from pydantic import AnyUrl

    from tools.mcp.connection import sdk_httpx
    from tools.mcp.auth import HermesTokenStorage, _authorization_code_result
    from tools.mcp.auth.coordinator import _HERMES_PROVIDER_CLS, reset_manager_for_tests
    from tools.mcp.auth.coordinator import request_authorization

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
            _server(httpx, log, anonymous_ok=anonymous_ok, issuer=issuer, sse=sse))) as client:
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
async def test_login_does_not_wait_for_an_open_anonymous_event_stream(tmp_path, monkeypatch):
    import asyncio

    from tools.mcp.connection import sdk_httpx
    stream = _open_event_stream(sdk_httpx())
    body, seen, _ = await asyncio.wait_for(_get(tmp_path, monkeypatch, login=True, sse=stream), timeout=10)
    assert body == {"authed": True} and len(seen) == 1
    assert stream.closed


@pytest.mark.asyncio
async def test_monday_origin_iss_of_its_path_issuer_is_accepted(tmp_path, monkeypatch):
    body, _, _ = await _get(tmp_path, monkeypatch, issuer=f"{MONDAY}/mcp", redirect_iss=MONDAY)
    assert body == {"authed": True}


@pytest.mark.parametrize("issuer,redirect_iss", [
    (f"{AS}/mcp", AS),                           # origin iss of an undocumented path issuer
    (f"{MONDAY}/mcp", "https://evil.example"),   # another origin
    (f"{MONDAY}/mcp", f"{MONDAY}/other"),        # another path on the same origin
    (AS, "https://evil.example"),                # root issuer: strict rule unchanged
])
@pytest.mark.asyncio
async def test_any_other_iss_mismatch_is_still_rejected(tmp_path, monkeypatch, issuer, redirect_iss):
    from mcp.client.auth.exceptions import OAuthFlowError
    with pytest.raises(OAuthFlowError, match="iss"):
        await _get(tmp_path, monkeypatch, issuer=issuer, redirect_iss=redirect_iss)


def test_redirect_iss_wrapper_is_installed_once_per_provider():
    from types import SimpleNamespace

    from tools.mcp.auth.coordinator import HermesProviderMixin

    async def callback():  # pragma: no cover - never awaited here
        return None

    provider = HermesProviderMixin.__new__(HermesProviderMixin)
    provider.context = SimpleNamespace(callback_handler=callback)
    provider._normalize_redirect_iss()
    first = provider.context.callback_handler
    provider._normalize_redirect_iss()
    assert provider.context.callback_handler is first is not callback
