"""A server's configured ``headers`` reach its OAuth requests, on the MCP server's own origin only.

Regression for #155708. An auth proxy in front of an MCP host (Cloudflare Access service tokens, an
API-gateway key) redirects every request that lacks its headers. The MCP SDK builds its discovery,
registration and token requests as bare requests that never pick up the HTTP client's default
headers, so ``hermes mcp login`` against such a host died on the proxy's 302 before a browser ever
opened. The fixture plays that host: a request without the service-token header gets a 302 to the
proxy's login page, everything else is a same-origin MCP server + authorization server.
"""

import asyncio
import contextlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest

pytest.importorskip("mcp.client.auth.oauth2", reason="MCP SDK required for OAuth support")

ACCESS_HEADERS = {"CF-Access-Client-Id": "fixture-id.access", "CF-Access-Client-Secret": "fixture-secret"}


@contextlib.contextmanager
def _serve(handle):
    """Loopback HTTP server whose every request goes to ``handle(handler, path, raw_body)``."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, payload=None, headers=None):
            body = json.dumps(payload).encode() if payload is not None else b""
            self.send_response(status)
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            if payload is not None:
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _handle(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            handle(self, self.path.split("?")[0], raw)

        do_GET = do_POST = do_DELETE = _handle

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def _access_fronted_host(seen: list):
    """The MCP host behind an auth proxy; records (method, path, carried the service token, bearer)."""

    def handle(h, path, raw):
        has_token = h.headers.get("CF-Access-Client-Id") == ACCESS_HEADERS["CF-Access-Client-Id"]
        bearer = (h.headers.get("Authorization") or "").startswith("Bearer ")
        seen.append((h.command, path, has_token, bearer))
        base = f"http://127.0.0.1:{h.server.server_port}"
        if not has_token:  # the proxy: cross-origin login page (an unreachable loopback port)
            return h.reply(302, headers={"Location": "http://127.0.0.1:1/cdn-cgi/access/login"})
        if path == "/mcp":
            if bearer:  # authorized: the OAuth leg under test is over
                return h.reply(503, {"error": "fixture stops here"})
            return h.reply(401, {"error": "unauthorized"}, {
                "WWW-Authenticate": f'Bearer resource_metadata="{base}/.well-known/oauth-protected-resource/mcp"'})
        if path.startswith("/.well-known/oauth-protected-resource"):
            return h.reply(200, {"resource": f"{base}/mcp", "authorization_servers": [base]})
        if path.startswith("/.well-known/oauth-authorization-server"):
            return h.reply(200, {
                "issuer": base, "authorization_endpoint": f"{base}/authorize",
                "token_endpoint": f"{base}/token", "registration_endpoint": f"{base}/register",
                "grant_types_supported": ["authorization_code", "refresh_token"],
                "response_types_supported": ["code"], "code_challenge_methods_supported": ["S256"]})
        if path == "/register":
            return h.reply(201, {**json.loads(raw), "client_id": "fixture-client"})
        if path == "/token":
            return h.reply(200, {"access_token": "at", "refresh_token": "rt", "token_type": "Bearer", "expires_in": 3600})
        return h.reply(404, {"error": "not found"})

    return handle


def test_browser_login_carries_configured_headers_on_every_oauth_request(tmp_path, monkeypatch):
    """The real connect path (``MCPServerTask._run_http`` → manager → provider → SDK auth flow) sends
    the configured headers on discovery, registration and the token exchange, so the proxy lets the
    whole OAuth leg through and a token is issued."""
    from mcp.client.auth import AuthorizationCodeResult

    from tools.mcp.auth import flows
    from tools.mcp.auth.coordinator import reset_manager_for_tests
    from tools.mcp.connection import MCPServerTask

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    reset_manager_for_tests()
    authorize_urls: list[str] = []  # stand in for the browser: remember the authorize URL, approve with its state

    def redirect_handler(port, redirect_uri=None, redirect_host=None):
        async def _open(url):
            authorize_urls.append(url)
        return _open

    def callback_waiter(port, cimd_url=None, timeout=300.0):
        async def _wait():
            return AuthorizationCodeResult(code="fixture-code", state=parse_qs(urlsplit(authorize_urls[-1]).query)["state"][0])
        return _wait

    monkeypatch.setattr(flows, "_make_redirect_handler", redirect_handler)
    monkeypatch.setattr(flows, "_make_callback_waiter", callback_waiter)
    seen: list = []
    with _serve(_access_fronted_host(seen)) as base:
        task = MCPServerTask("behind-access")
        task._auth_type = "oauth"
        task._sampling = None
        config = {"url": f"{base}/mcp", "auth": "oauth", "headers": dict(ACCESS_HEADERS), "connect_timeout": 10}

        async def drive():
            with flows.force_interactive_oauth(), contextlib.suppress(Exception):
                await asyncio.wait_for(task._run_http(config), timeout=20)

        asyncio.run(drive())

    paths = [path for _, path, _, _ in seen]
    assert "/register" in paths and "/token" in paths, seen
    assert all(has_token for _, _, has_token, _ in seen), seen  # no request met the proxy's 302
    assert any(path == "/mcp" and bearer for _, path, _, bearer in seen), seen  # a token was issued and used


@pytest.mark.asyncio
async def test_configured_headers_never_leave_the_mcp_origin(tmp_path, monkeypatch):
    """Never to an authorization server on another origin, never a configured ``Authorization``, and
    never along a redirect that leaves the origin (the OAuth client strips them as if strict)."""
    from mcp.shared.auth import OAuthClientMetadata
    from pydantic import AnyUrl

    from tools.mcp.auth.coordinator import HermesMCPOAuthProvider, reset_manager_for_tests
    from tools.mcp.auth.storage import HermesTokenStorage
    from tools.mcp.connection import sdk_httpx
    from tools.mcp.transport import _build_mcp_http_client

    httpx = sdk_httpx()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    reset_manager_for_tests()

    async def _noop(*_args):
        return None

    provider = HermesMCPOAuthProvider(
        server_name="srv", server_url="https://mcp.example.com/mcp", storage=HermesTokenStorage("srv"),
        client_metadata=OAuthClientMetadata(redirect_uris=[AnyUrl("http://127.0.0.1:12345/callback")]),
        redirect_handler=_noop, callback_handler=_noop)
    provider.set_forward_headers({**ACCESS_HEADERS, "Authorization": "Bearer static"})
    request = httpx.Request("POST", "https://mcp.example.com/mcp")
    flow = provider.async_auth_flow(request)
    assert await flow.__anext__() is request
    prm = await flow.asend(httpx.Response(401, request=request, headers={
        "www-authenticate": 'Bearer resource_metadata="https://mcp.example.com/.well-known/oauth-protected-resource"'}))
    assert prm.url.host == "mcp.example.com"
    assert prm.headers.get("CF-Access-Client-Secret") == "fixture-secret"
    assert "authorization" not in prm.headers
    asm = await flow.asend(httpx.Response(200, request=prm, json={
        "resource": "https://mcp.example.com/mcp", "authorization_servers": ["https://auth.example.net"]}))
    assert asm.url.host == "auth.example.net"
    assert "CF-Access-Client-Id" not in asm.headers and "CF-Access-Client-Secret" not in asm.headers
    assert asm.headers.get("user-agent")  # the default stamp still applies cross-origin
    await flow.aclose()

    landed: list = []
    with _serve(lambda h, path, raw: (landed.append(dict(h.headers)), h.reply(200, {}))) as elsewhere, \
            _serve(lambda h, path, raw: h.reply(307, headers={"Location": f"{elsewhere}/as"})) as origin:
        async with _build_mcp_http_client(httpx, f"{origin}/mcp", headers=dict(ACCESS_HEADERS), timeout=10,
                                          ssl_verify=True, client_cert=None, oauth_auth=httpx.Auth()) as client:
            assert (await client.get(f"{origin}/.well-known/oauth-authorization-server")).status_code == 200
    assert landed and not {"cf-access-client-id", "cf-access-client-secret"} & {k.lower() for k in landed[0]}, landed


@pytest.mark.asyncio
async def test_auth_server_redirect_keeps_the_sdk_headers():
    """A separate authorization server that redirects ``/token`` to ``/token/`` still gets the form's
    ``Content-Type`` when the MCP config sets one: that request never carried configured headers."""
    from tools.mcp.connection import sdk_httpx
    from tools.mcp.transport import _build_mcp_http_client

    httpx = sdk_httpx()
    landed: list = []

    def auth_server(h, path, raw):
        if path == "/token":
            return h.reply(307, headers={"Location": "/token/"})
        landed.append((h.headers.get("Content-Type"), h.headers.get("User-Agent"), raw))
        return h.reply(200, {})

    form = "application/x-www-form-urlencoded"
    with _serve(auth_server) as auth:
        async with _build_mcp_http_client(
                httpx, "http://127.0.0.1:1/mcp", headers={"Content-Type": "application/json", "User-Agent": "configured"},
                timeout=10, ssl_verify=True, client_cert=None, oauth_auth=httpx.Auth()) as client:
            request = httpx.Request("POST", f"{auth}/token", content=b"grant_type=x",
                                    headers={"Content-Type": form, "User-Agent": "Hermes-Agent"})
            assert (await client.send(request)).status_code == 200
    assert landed == [(form, "Hermes-Agent", b"grant_type=x")]


def test_device_login_names_the_unset_header_variable(tmp_path, monkeypatch, capsys):
    """An unset ``${VAR}`` in ``headers`` stops device login by name, before anything is sent."""
    from hermes_cli.mcp_config import _reauth_oauth_server

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("FIXTURE_ACCESS_SECRET", raising=False)
    seen: list = []
    with _serve(_access_fronted_host(seen)) as base:
        config = {"url": f"{base}/mcp", "auth": "oauth", "headers": {"CF-Access-Client-Secret": "${FIXTURE_ACCESS_SECRET}"}}
        assert _reauth_oauth_server("behind-access", config, flow="device") is False
    assert "FIXTURE_ACCESS_SECRET" in capsys.readouterr().out and not seen, seen
