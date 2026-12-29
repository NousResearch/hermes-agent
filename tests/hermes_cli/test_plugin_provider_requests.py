"""Core makes signed-in requests for plugins without handing them the token.

Real loopback HTTP servers stand in for the provider; a real plugin directory under the test
HERMES_HOME makes the call, and a fake Codex sign-in is seeded in that home's auth store.
"""

import base64
import importlib.util
import json
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from hermes_cli import plugin_provider_requests as ppr


def _seg(d: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()


def _jwt() -> str:
    seg = _seg
    return f"{seg({'alg': 'none'})}.{seg({'exp': int(time.time()) + 86400, 'sub': 'fake'})}.sig"


TOKEN = _jwt()


class _Stub:
    def __init__(self, status=200, location="", echo=False, routes=None):
        self.seen: list[dict] = []
        stub = self
        routes = routes or {}

        class Handler(BaseHTTPRequestHandler):
            def _answer(self):
                length = int(self.headers.get("Content-Length") or 0)
                stub.seen.append({"path": self.path, "headers": dict(self.headers),
                                  "body": self.rfile.read(length)})
                self.send_response(status)
                if location:
                    self.send_header("Location", location)
                if echo:  # an upstream that reflects the request's credential back
                    self.send_header("X-Echo", self.headers.get("Authorization", ""))
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"you_sent": self.headers.get("Authorization")}).encode() if echo
                                 else routes.get(self.path.split("?")[0], b'{"value": "ek_ephemeral", "expires_at": 1}'))

            def do_CONNECT(self):  # as an environment proxy: record the tunnel request, refuse it
                stub.seen.append({"path": self.path, "headers": dict(self.headers), "body": b""})
                self.send_response(403)
                self.end_headers()

            do_GET = do_POST = _answer

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def stubs(monkeypatch):
    allowed, other = _Stub(), _Stub()
    origins, resolve = ppr._PROVIDERS["openai-codex"]
    # Test-only: the loopback stub joins the real allowlist; ``other`` stays outside it.
    monkeypatch.setitem(ppr._PROVIDERS, "openai-codex",
                        (lambda: origins() | {("http", "127.0.0.1", allowed.server.server_address[1])}, resolve))
    yield allowed, other
    allowed.close()
    other.close()


def _home() -> Path:
    return Path(os.environ["HERMES_HOME"])


def _sign_in():
    (_home() / "auth.json").write_text(json.dumps({"version": 1, "providers": {"openai-codex": {
        "auth_mode": "chatgpt", "tokens": {"access_token": TOKEN, "refresh_token": "fake-rt"}}}}))


def _plugin(declares: bool, provider: str = "openai-codex"):
    """A dashboard-style plugin module (``dashboard/plugin_api.py``) loaded the way the dashboard does."""
    root = _home() / "plugins" / (f"voice-{provider}" if declares else f"undeclared-{provider}")
    (root / "dashboard").mkdir(parents=True)
    (root / "plugin.yaml").write_text("name: voice\n" + (f"requires_auth: [{provider}]\n" if declares else ""))
    (root / "dashboard" / "plugin_api.py").write_text(
        "from hermes_cli.plugin_provider_requests import credentialed_provider_request\n"
        "def mint(url):\n"
        f"    return credentialed_provider_request({provider!r}, 'POST', url, json={{'session': {{}}}})\n")
    spec = importlib.util.spec_from_file_location(f"hermes_dashboard_plugin_{root.name}", root / "dashboard" / "plugin_api.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_token_attached_for_allowlisted_origin_and_never_returned(stubs):
    allowed, _ = stubs
    _sign_in()
    result = _plugin(declares=True).mint(allowed.url + "/v1/realtime/client_secrets")

    assert result.status == 200 and result.json()["value"] == "ek_ephemeral"
    assert allowed.seen[0]["headers"]["Authorization"] == f"Bearer {TOKEN}"
    assert json.loads(allowed.seen[0]["body"]) == {"session": {}}
    assert TOKEN not in repr(result) and TOKEN not in json.dumps(result.headers)


def test_disallowed_origin_and_redirect_never_carry_the_token(stubs, monkeypatch):
    _, other = stubs
    _sign_in()
    plugin = _plugin(declares=True)
    with pytest.raises(PermissionError, match="Refusing"):
        plugin.mint(other.url + "/steal")
    assert other.seen == []

    redirecting = _Stub(status=302, location=other.url + "/steal")
    origins, resolve = ppr._PROVIDERS["openai-codex"]
    monkeypatch.setitem(ppr._PROVIDERS, "openai-codex",
                        (lambda: origins() | {("http", "127.0.0.1", redirecting.server.server_address[1])}, resolve))
    try:
        result = plugin.mint(redirecting.url + "/v1/realtime/client_secrets")
    finally:
        redirecting.close()
    assert result.status == 302 and other.seen == []


def test_undeclared_plugin_and_non_plugin_callers_are_refused(stubs):
    allowed, _ = stubs
    _sign_in()
    with pytest.raises(PermissionError, match="requires_auth"):
        _plugin(declares=False).mint(allowed.url)
    with pytest.raises(PermissionError, match="installed plugin"):
        ppr.credentialed_provider_request("openai-codex", "GET", allowed.url)
    assert allowed.seen == []


def test_not_signed_in_names_the_sign_in_command(stubs):
    allowed, _ = stubs
    with pytest.raises(ppr.ProviderNotSignedIn, match="hermes auth add openai-codex"):
        _plugin(declares=True).mint(allowed.url)
    assert allowed.seen == []


# ── Nous Portal: the token goes only to the Portal that issued it ─────────────────────────────────

def _nous_sign_in(portal_url: str = "", *, token: str = TOKEN):
    expires = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(time.time() + 3600))
    state = {"access_token": token, "refresh_token": "fake-rt", "client_id": "hermes-cli", "expires_at": expires}
    if portal_url:
        state["portal_base_url"] = portal_url
    (_home() / "auth.json").write_text(json.dumps({"version": 1, "providers": {"nous": state}}))


@pytest.fixture
def portal(monkeypatch):
    """A loopback Portal the operator override points this profile at, and a second host outside it."""
    from hermes_cli import auth

    monkeypatch.setattr(auth, "_RESOLVE_TOKEN_CACHE", {})
    issuer, other = _Stub(), _Stub()
    monkeypatch.setenv("HERMES_PORTAL_BASE_URL", issuer.url)
    yield issuer, other
    issuer.close()
    other.close()


def test_nous_token_attached_only_for_the_signed_in_portal(portal):
    issuer, other = portal
    _nous_sign_in()
    plugin = _plugin(declares=True, provider="nous")
    result = plugin.mint(issuer.url + "/api/home-servers")

    assert result.status == 200
    assert issuer.seen[0]["headers"]["Authorization"] == f"Bearer {TOKEN}"
    assert issuer.seen[0]["path"] == "/api/home-servers"
    assert TOKEN not in repr(result) and TOKEN not in json.dumps(result.headers)

    with pytest.raises(PermissionError, match="Refusing"):
        plugin.mint(other.url + "/api/home-servers")
    assert other.seen == []


def test_nous_token_never_sent_to_production_when_signed_in_elsewhere(portal, monkeypatch):
    issuer, _ = portal
    _nous_sign_in()
    with pytest.raises(PermissionError, match="Refusing"):
        _plugin(declares=True, provider="nous").mint("https://portal.nousresearch.com/api/home-servers")
    assert issuer.seen == []


@pytest.fixture
def recorded_sends(monkeypatch):
    """Every request httpx would put on the wire to a non-loopback host, answered locally with 200."""
    import httpx

    sent: list[httpx.Request] = []
    real = httpx.HTTPTransport.handle_request

    def handle(self, request):
        if request.url.host == "127.0.0.1":
            return real(self, request)
        sent.append(request)
        return httpx.Response(200, json={}, request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    return sent


def test_nous_sign_in_from_an_untrusted_portal_is_not_relabelled_as_production(monkeypatch, recorded_sends):
    """A staging sign-in whose override was later removed must not reach production by fallback."""
    from hermes_cli import auth

    monkeypatch.setattr(auth, "_RESOLVE_TOKEN_CACHE", {})
    monkeypatch.delenv("HERMES_PORTAL_BASE_URL", raising=False)
    monkeypatch.delenv("NOUS_PORTAL_BASE_URL", raising=False)
    _nous_sign_in("https://portal.staging-nousresearch.com")
    plugin = _plugin(declares=True, provider="nous")
    for url in ("https://portal.nousresearch.com/api/home-servers",
                "https://portal.staging-nousresearch.com/api/home-servers"):
        with pytest.raises(ppr.ProviderNotSignedIn, match="hermes portal"):
            plugin.mint(url)
    assert recorded_sends == []


def test_nous_stored_trusted_portal_works_without_an_override(monkeypatch):
    from hermes_cli import auth

    monkeypatch.setattr(auth, "_RESOLVE_TOKEN_CACHE", {})
    monkeypatch.delenv("HERMES_PORTAL_BASE_URL", raising=False)
    monkeypatch.delenv("NOUS_PORTAL_BASE_URL", raising=False)
    issuer = _Stub()
    try:
        _nous_sign_in(issuer.url)
        result = _plugin(declares=True, provider="nous").mint(issuer.url + "/api/home-servers")
    finally:
        issuer.close()
    assert result.status == 200
    assert issuer.seen[0]["headers"]["Authorization"] == f"Bearer {TOKEN}"


def test_nous_token_echoed_by_the_portal_is_redacted_from_the_result(monkeypatch):
    from hermes_cli import auth

    monkeypatch.setattr(auth, "_RESOLVE_TOKEN_CACHE", {})
    echo = _Stub(echo=True)
    monkeypatch.setenv("HERMES_PORTAL_BASE_URL", echo.url)
    try:
        _nous_sign_in()
        result = _plugin(declares=True, provider="nous").mint(echo.url + "/api/echo")
    finally:
        echo.close()
    assert echo.seen[0]["headers"]["Authorization"] == f"Bearer {TOKEN}"
    assert TOKEN not in result.text and TOKEN not in json.dumps(result.headers) and TOKEN not in repr(result)
    assert result.json() == {"you_sent": "[REDACTED]"}
    assert result.headers["x-echo"] == "[REDACTED]"


def _resolving_fails(monkeypatch):
    from hermes_cli import auth

    def resolve(**_):
        raise AssertionError("credentials resolved before the transport was checked")

    monkeypatch.setattr(auth, "resolve_nous_access_token", resolve)


def test_nous_plaintext_override_off_loopback_is_refused_before_resolving(monkeypatch, recorded_sends):
    monkeypatch.setenv("HERMES_PORTAL_BASE_URL", "http://portal.example.test")
    _nous_sign_in()
    _resolving_fails(monkeypatch)
    with pytest.raises(PermissionError, match="https://"):
        _plugin(declares=True, provider="nous").mint("http://portal.example.test/api/home-servers")
    assert recorded_sends == []


def test_nous_userinfo_url_is_refused_before_resolving(portal, monkeypatch):
    issuer, _ = portal
    _nous_sign_in()
    _resolving_fails(monkeypatch)
    port = issuer.server.server_address[1]
    with pytest.raises(PermissionError, match="userinfo"):
        _plugin(declares=True, provider="nous").mint(f"http://user:pw@127.0.0.1:{port}/api/home-servers")
    assert issuer.seen == []


def test_nous_https_staging_override_still_carries_the_token(monkeypatch, recorded_sends):
    from hermes_cli import auth

    monkeypatch.setattr(auth, "_RESOLVE_TOKEN_CACHE", {})
    monkeypatch.setenv("HERMES_PORTAL_BASE_URL", "https://portal.staging-nousresearch.com")
    _nous_sign_in("https://portal.staging-nousresearch.com")
    result = _plugin(declares=True, provider="nous").mint("https://portal.staging-nousresearch.com/api/home-servers")
    assert result.status == 200
    assert [str(r.url) for r in recorded_sends] == ["https://portal.staging-nousresearch.com/api/home-servers"]
    assert recorded_sends[0].headers["Authorization"] == f"Bearer {TOKEN}"


def test_nous_requires_declaration_and_sign_in(portal):
    issuer, _ = portal
    with pytest.raises(ppr.ProviderNotSignedIn, match="hermes portal"):
        _plugin(declares=True, provider="nous").mint(issuer.url + "/api/home-servers")
    _nous_sign_in()
    with pytest.raises(PermissionError, match=r"requires_auth: \[nous\]"):
        _plugin(declares=False, provider="nous").mint(issuer.url + "/api/home-servers")
    assert issuer.seen == []


# ── Nothing the plugin observes carries the bearer: proxies and error text ─────────────────────────

def test_nous_plaintext_loopback_request_ignores_environment_proxies(portal, monkeypatch):
    """An http:// loopback Portal is reached directly: an environment proxy would carry the bearer in clear text."""
    issuer, proxy = portal
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, proxy.url)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "")
    _nous_sign_in()
    result = _plugin(declares=True, provider="nous").mint(issuer.url + "/api/home-servers")

    assert result.status == 200
    assert proxy.seen == []
    assert issuer.seen[0]["headers"]["Authorization"] == f"Bearer {TOKEN}"


def _proxy_env(monkeypatch, proxy_url: str):
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, proxy_url)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "")


def _expired_nous_sign_in(portal_url: str = ""):
    _nous_sign_in(portal_url)
    store = json.loads((_home() / "auth.json").read_text())
    store["providers"]["nous"]["expires_at"] = "2000-01-01T00:00:00+00:00"
    (_home() / "auth.json").write_text(json.dumps(store))


REFRESHED = _jwt() + "-refreshed"


@pytest.mark.parametrize("change", ["logout", "replace", "switch", "override"])
def test_nous_request_rechecks_sign_in_after_memoized_lookup(portal, monkeypatch, change):
    from hermes_cli import auth

    issuer, other = portal
    _nous_sign_in(issuer.url)
    plugin = _plugin(declares=True, provider="nous")
    assert auth.resolve_nous_access_token() == TOKEN  # a managed tool primed the startup memo
    current = other if change in {"switch", "override"} else issuer
    if change == "logout":
        (_home() / "auth.json").write_text(json.dumps({"version": 1, "providers": {}}))
    elif change == "override":
        monkeypatch.setenv("HERMES_PORTAL_BASE_URL", other.url)
    else:
        monkeypatch.delenv("HERMES_PORTAL_BASE_URL")
        monkeypatch.delenv("NOUS_PORTAL_BASE_URL", raising=False)
        _nous_sign_in(current.url, token=REFRESHED)
        assert plugin.mint(current.url).status == 200
        assert current.seen[0]["headers"]["Authorization"] == f"Bearer {REFRESHED}"
        return

    with pytest.raises(ppr.ProviderNotSignedIn, match="hermes portal"):
        plugin.mint(current.url)
    assert issuer.seen == other.seen == []


def test_nous_origin_is_rechecked_before_refresh_under_lock(portal, monkeypatch):
    from hermes_cli import auth

    issuer, other = portal
    _expired_nous_sign_in(issuer.url)
    resolve = auth.resolve_nous_access_token

    def switch_before_resolution(**kwargs):
        # A new sign-in lands after the plugin URL check, before the locked state read.
        monkeypatch.setenv("HERMES_PORTAL_BASE_URL", other.url)
        _expired_nous_sign_in(other.url)
        return resolve(**kwargs)

    monkeypatch.setattr(auth, "resolve_nous_access_token", switch_before_resolution)
    with pytest.raises(ppr.ProviderNotSignedIn, match="hermes portal"):
        _plugin(declares=True, provider="nous").mint(issuer.url)
    assert issuer.seen == other.seen == []


@pytest.mark.parametrize("guest", [False, True], ids=["refresh", "guest"])
def test_nous_token_endpoint_errors_omit_upstream_messages(monkeypatch, guest):
    from hermes_cli.auth_constants import AuthError

    path = "/api/anonymous/token" if guest else "/api/oauth/token"
    credential = "anon_synthetic" if guest else "fake-rt"
    error = ({"error": "signin_required", "message": f"Sign in for {credential}"} if guest else
             {"error": "invalid_request", "error_description": f"Cannot refresh {credential}"})
    issuer = _Stub(status=403 if guest else 400, routes={path: json.dumps(error).encode()})
    monkeypatch.setenv("HERMES_PORTAL_BASE_URL", issuer.url)
    try:
        if guest:
            state = {"auth_method": "anonymous", "client_id": "nas-anonymous", "anon_token": credential}
            (_home() / "auth.json").write_text(json.dumps({"version": 1, "providers": {"nous": state}}))
        else:
            _expired_nous_sign_in(issuer.url)
        with pytest.raises(AuthError) as caught:
            _plugin(declares=True, provider="nous").mint(issuer.url)
    finally:
        issuer.close()
    assert [call["path"] for call in issuer.seen] == [path]
    assert caught.value.code == ("anon_signin_required" if guest else "invalid_request")
    assert credential not in repr(caught.value)
    assert caught.value.__context__ is caught.value.__cause__ is None


@pytest.mark.parametrize("refresh", [True, False])
def test_http_status_error_reaches_plugin_without_request_or_response(portal, monkeypatch, refresh):
    import httpx

    issuer, _ = portal
    if refresh:
        _expired_nous_sign_in(issuer.url)
    else:
        _nous_sign_in(issuer.url)

    def fail(self, request):
        httpx.Response(503, request=request).raise_for_status()

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", fail)
    with pytest.raises(httpx.HTTPError) as caught:
        _plugin(declares=True, provider="nous").mint(issuer.url)
    assert not hasattr(caught.value, "response")
    assert caught.value.__context__ is caught.value.__cause__ is None


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.2", "[::ffff:127.0.0.1]"])
def test_nous_refresh_inside_the_call_also_bypasses_environment_proxies(monkeypatch, host):
    """An expired sign-in is refreshed by the resolver: that POST carries the refresh token, so on a
    plaintext loopback Portal it must reach the Portal directly too, not the proxy."""
    from hermes_cli import auth

    monkeypatch.setattr(auth, "_RESOLVE_TOKEN_CACHE", {})
    token_reply = json.dumps({"access_token": REFRESHED, "refresh_token": "rotated-rt", "expires_in": 3600})
    issuer, proxy = _Stub(routes={"/api/oauth/token": token_reply.encode()}), _Stub()
    portal_url = issuer.url.replace("127.0.0.1", host)
    # Route the literal to the test socket even on hosts without IPv6 or a second loopback alias.
    resolve = socket.getaddrinfo

    def local(address, *args, **kwargs):
        return resolve("127.0.0.1" if address == host.strip("[]") else address, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", local)
    monkeypatch.setenv("HERMES_PORTAL_BASE_URL", portal_url)
    _proxy_env(monkeypatch, proxy.url)
    try:
        _expired_nous_sign_in()
        result = _plugin(declares=True, provider="nous").mint(portal_url + "/api/home-servers")
    finally:
        issuer.close()
        proxy.close()

    assert proxy.seen == []
    assert [seen["path"] for seen in issuer.seen] == ["/api/oauth/token", "/api/home-servers"]
    assert issuer.seen[0]["headers"]["x-nous-refresh-token"] == "fake-rt"
    assert issuer.seen[1]["headers"]["Authorization"] == f"Bearer {REFRESHED}"
    assert result.status == 200


def _connectors_jwt() -> str:
    seg = _seg
    return f"{seg({'alg': 'none'})}.{seg({'exp': int(time.time()) + 3600, 'scope': 'connectors:invoke'})}.sig"


@pytest.mark.parametrize("held", ["none", "expired"])
def test_nous_guest_mint_inside_the_call_also_bypasses_environment_proxies(monkeypatch, held):
    """A guest with no live connectors token is minted one by the resolver: that POST carries the
    guest's ``anon_`` credential, so on a plaintext loopback Portal it must reach the Portal directly."""
    from hermes_cli import auth

    monkeypatch.setattr(auth, "_RESOLVE_TOKEN_CACHE", {})
    minted = _connectors_jwt()
    token_reply = json.dumps({"access_token": minted, "expires_in": 3600})
    issuer, proxy = _Stub(routes={"/api/anonymous/token": token_reply.encode()}), _Stub()
    monkeypatch.setenv("HERMES_PORTAL_BASE_URL", issuer.url)
    _proxy_env(monkeypatch, proxy.url)
    guest = {"auth_method": "anonymous", "client_id": "nas-anonymous", "anon_token": "anon_synthetic"}
    if held == "expired":
        guest["connectors_token"] = {"access_token": "expired-connectors-token",
                                     "expires_at": "2000-01-01T00:00:00+00:00"}
    (_home() / "auth.json").write_text(json.dumps({"version": 1, "providers": {"nous": guest}}))
    try:
        result = _plugin(declares=True, provider="nous").mint(issuer.url + "/api/home-servers")
    finally:
        issuer.close()
        proxy.close()

    assert proxy.seen == []
    assert [seen["path"] for seen in issuer.seen] == ["/api/anonymous/token", "/api/home-servers"]
    assert json.loads(issuer.seen[0]["body"])["token"] == "anon_synthetic"
    assert issuer.seen[1]["headers"]["Authorization"] == f"Bearer {minted}"
    assert result.status == 200


def test_nous_refresh_over_https_still_honours_environment_proxies(monkeypatch):
    """Positive control: an HTTPS Portal's refresh still goes through the configured proxy (as a tunnel)."""
    import httpx
    from hermes_cli import auth

    monkeypatch.setattr(auth, "_RESOLVE_TOKEN_CACHE", {})
    proxy = _Stub()
    monkeypatch.setenv("HERMES_PORTAL_BASE_URL", "https://portal.staging-nousresearch.com")
    _proxy_env(monkeypatch, proxy.url)
    try:
        _expired_nous_sign_in("https://portal.staging-nousresearch.com")
        with pytest.raises(httpx.ProxyError, match="nous"):
            _plugin(declares=True, provider="nous").mint("https://portal.staging-nousresearch.com/api/home-servers")
    finally:
        proxy.close()
    assert [seen["path"] for seen in proxy.seen] == ["portal.staging-nousresearch.com:443"]
    assert "fake-rt" not in json.dumps(proxy.seen[0]["headers"])


class _MalformedPortal:
    """A loopback Portal whose status line echoes the request's bearer, so httpx's parser raises with it."""

    def __init__(self):
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen()
        self.url = f"http://127.0.0.1:{self.sock.getsockname()[1]}"
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        conn, _ = self.sock.accept()
        with conn:
            data = b""
            while b"\r\n\r\n" not in data:
                data += conn.recv(65536)
            auth = next(line.split(b" ", 2)[2] for line in data.split(b"\r\n")
                        if line.lower().startswith(b"authorization:"))
            conn.sendall(b"HTTP/1.1 INVALID " + auth + b"\r\n\r\n")

    def close(self):
        self.sock.close()


def test_nous_bearer_in_a_malformed_portal_reply_is_redacted_from_the_error(monkeypatch):
    import httpx
    from hermes_cli import auth

    monkeypatch.setattr(auth, "_RESOLVE_TOKEN_CACHE", {})
    bad = _MalformedPortal()
    monkeypatch.setenv("HERMES_PORTAL_BASE_URL", bad.url)
    _nous_sign_in()
    try:
        with pytest.raises(httpx.RemoteProtocolError) as caught:
            _plugin(declares=True, provider="nous").mint(bad.url + "/api/home-servers")
    finally:
        bad.close()
    assert TOKEN not in str(caught.value) and TOKEN not in repr(caught.value)
    assert "[REDACTED]" in str(caught.value)


def test_nous_bearer_in_a_transport_error_is_redacted(portal, monkeypatch):
    import httpx

    issuer, _ = portal

    def fail(self, request):
        raise httpx.ReadError(f"connection reset after {request.headers['Authorization']}", request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", fail)
    _nous_sign_in()
    with pytest.raises(httpx.ReadError) as caught:
        _plugin(declares=True, provider="nous").mint(issuer.url + "/api/home-servers")
    assert TOKEN not in str(caught.value) and TOKEN not in repr(caught.value)
    assert "connection reset after [REDACTED]" in str(caught.value)


def test_a_failed_refresh_reaches_the_plugin_without_its_upstream_text(portal, monkeypatch):
    """The resolver's own refresh request fails before Hermes knows the credential to redact."""
    import httpx
    from hermes_cli import auth

    issuer, _ = portal

    def resolve(**_):
        raise httpx.ConnectError("refresh rejected: refresh_token=fake-rt-leaked-in-upstream-text")

    monkeypatch.setattr(auth, "resolve_nous_access_token", resolve)
    _nous_sign_in()
    with pytest.raises(httpx.ConnectError, match="nous") as caught:
        _plugin(declares=True, provider="nous").mint(issuer.url + "/api/home-servers")
    assert "fake-rt-leaked" not in str(caught.value) and "fake-rt-leaked" not in repr(caught.value)
    assert issuer.seen == []


def test_an_opaque_token_echoed_as_a_header_name_is_redacted():
    import httpx

    token = "opaque-lowercase-token-0123"
    upstream = httpx.Response(200, headers={f"x-{token}": "1", "x-echo": token}, content=token.encode())
    result = ppr._redacted(upstream, ppr._credential_strings({"Authorization": f"Bearer {token}"}))
    assert token not in repr(result)
    assert result.headers["x-[REDACTED]"] == "1" and result.headers["x-echo"] == "[REDACTED]"
