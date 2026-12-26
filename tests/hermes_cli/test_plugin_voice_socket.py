"""Core opens signed-in websockets for plugins; the token never reaches plugin code.

A real loopback TLS websocket server (test CA) stands in for the provider. A real plugin directory
under the test HERMES_HOME opens the socket, and fake Codex / xAI sign-ins are seeded in that home.
"""

import base64
import importlib.util
import json
import logging
import os
import ssl
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from websockets.sync import client

import pytest
from websockets.sync.server import serve

from hermes_cli import plugin_provider_requests as ppr
from tests.fakes.providers.oauth_token_server import make_test_ca


def _seg(d: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()


def _jwt(sub: str) -> str:
    return f"{_seg({'alg': 'none'})}.{_seg({'exp': int(time.time()) + 86400, 'sub': sub})}.sig"


CODEX_TOKEN = _jwt("codex")
XAI_TOKEN = _jwt("xai")


def _home() -> Path:
    return Path(os.environ["HERMES_HOME"])


class _WSServer:
    """TLS websocket server on 127.0.0.1 recording each handshake; echoes text, or redirects."""

    def __init__(self, ca, redirect_to: str = ""):
        self.seen: list[dict] = []
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(str(ca.leaf_pem), str(ca.leaf_key))

        def process_request(connection, request):
            self.seen.append({"path": request.path, "headers": dict(request.headers.raw_items())})
            if redirect_to:
                response = connection.respond(302, "moved")
                response.headers["Location"] = redirect_to
                return response
            return None

        def request_token(ws):
            return ws.request.headers["Authorization"]

        def handler(ws):
            for message in ws:
                ws.send(request_token(ws) if message == "reflect" else "echo:" + message)

        self.server = serve(handler, "127.0.0.1", 0, ssl=ctx, process_request=process_request)
        self.port = self.server.socket.getsockname()[1]
        self.url = f"wss://127.0.0.1:{self.port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


@pytest.fixture
def ca(tmp_path, monkeypatch):
    test_ca = make_test_ca(tmp_path / "ca", ["127.0.0.1"])

    original = ssl.create_default_context

    def trusting(*args, **kwargs):
        return original(cafile=str(test_ca.ca_pem))

    # Test-only: the client trusts the throwaway CA; production uses the default trust store.
    monkeypatch.setattr(client.ssl_module, "create_default_context", trusting)
    return test_ca


def _sign_in(provider):
    token = CODEX_TOKEN if provider == "openai-codex" else XAI_TOKEN
    data = {"tokens": {"access_token": token, "refresh_token": "fixture-refresh"}}
    (_home() / "auth.json").write_text(json.dumps({"version": 1, "providers": {provider: data}}))
    return token


def _plugin(provider, declares=True):
    root = _home() / "plugins" / "live"
    root.mkdir(parents=True, exist_ok=True)
    (root / "plugin.yaml").write_text("name: live\n" + (f"requires_auth: [{provider}]\n" if declares else ""))
    path = root / "voice.py"
    path.write_text(
        "from hermes_cli import plugin_provider_requests as api\n"
        "def call(provider, call_id=None):\n"
        "    return api.credentialed_voice_websocket(provider, call_id=call_id)\n")
    spec = importlib.util.spec_from_file_location("test_voice_client", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.call


def _route(monkeypatch, server):
    # Redirect only the test dial, not Hermes's provider or caller checks.
    real = client.connect
    destinations = []

    def local(uri, **kwargs):
        destinations.append(uri)
        assert kwargs["proxy"] is None
        parts = urlsplit(uri)
        return real(server.url + parts.path + ("?" + parts.query if parts.query else ""), **kwargs)

    monkeypatch.setattr(client, "connect", local)
    return destinations


def test_voice_surface_is_available_to_plugins():
    assert callable(getattr(ppr, "credentialed_voice_websocket", None))


@pytest.mark.parametrize("provider,call_id,destination", [
    ("openai-codex", "rtc_demo", "wss://api.openai.com/v1/live/rtc_demo"),
    ("xai-oauth", None, "wss://api.x.ai/v1/realtime?model=grok-voice-latest"),
])
def test_real_handshake_and_message_redaction(ca, monkeypatch, provider, call_id, destination, caplog):
    server = _WSServer(ca)
    try:
        destinations = _route(monkeypatch, server)
        token = _sign_in(provider)
        caplog.set_level(logging.DEBUG)
        caplog.set_level(logging.WARNING, logger="websockets.server")
        with _plugin(provider)(provider, call_id) as ws:
            assert not hasattr(ws, "request") and not hasattr(ws, "response")
            ws.send("hi")
            assert ws.recv(timeout=4) == "echo:hi"
            ws.send("reflect")
            assert ws.recv(timeout=4) == "[REDACTED]"
        assert destinations == [destination]
        assert len(server.seen) == 1
        assert server.seen[0]["headers"]["Authorization"] == "Bearer " + token
        assert token not in caplog.text and token not in repr(ws)
    finally:
        server.close()


def test_caller_and_declaration_checked_before_auth(monkeypatch):
    from hermes_cli import auth_codex
    monkeypatch.setattr(auth_codex, "resolve_codex_runtime_credentials", lambda: pytest.fail("resolved auth"))
    with pytest.raises(PermissionError):
        ppr.credentialed_voice_websocket("openai-codex", call_id="rtc_ok")
    for provider, declares in (("xai-oauth", True), ("openai-codex", False)):
        with pytest.raises(PermissionError):
            _plugin(provider, declares)("openai-codex", "rtc_ok")


@pytest.mark.parametrize("provider,call_id", [
    ("openai-codex", None), ("openai-codex", "rtc_a/../b"), ("openai-codex", "rtc_x?token=y"),
    ("xai-oauth", "rtc_a"), ("nous", None), ("xai", None),
])
def test_only_the_two_voice_routes(provider, call_id):
    with pytest.raises(ValueError):
        _plugin(provider)(provider, call_id)


def test_no_metered_fallback(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "paid-fixture")
    monkeypatch.setattr(client, "connect", lambda *a, **k: pytest.fail("unexpected dial"))
    with pytest.raises(ppr.ProviderNotSignedIn):
        _plugin("xai-oauth")("xai-oauth")


@pytest.mark.parametrize("provider", ["openai-codex", "xai-oauth"])
def test_custom_base_refused(monkeypatch, provider):
    from hermes_cli import auth_codex, auth_xai
    def custom():
        return {"provider": provider, "auth_mode": "chatgpt" if provider == "openai-codex" else "oauth_device_code",
                "base_url": "https://other.example/v1", "api_key": CODEX_TOKEN}
    monkeypatch.setattr(auth_codex, "resolve_codex_runtime_credentials", custom)
    monkeypatch.setattr(auth_xai, "resolve_xai_oauth_runtime_credentials", custom)
    monkeypatch.setattr(client, "connect", lambda *a, **k: pytest.fail("unexpected dial"))
    with pytest.raises(PermissionError):
        _plugin(provider)(provider, "rtc_x" if provider == "openai-codex" else None)


def test_redirect_is_not_followed_or_returned(ca, monkeypatch):
    target = _WSServer(ca)
    server = _WSServer(ca, redirect_to=target.url)
    try:
        _sign_in("openai-codex")
        _route(monkeypatch, server)
        with pytest.raises(ConnectionError) as err:
            _plugin("openai-codex")("openai-codex", "rtc_test")
        assert len(server.seen) == 1 and not target.seen
        assert err.value.__context__ is None and err.value.__cause__ is None
        assert not hasattr(err.value, "response") and CODEX_TOKEN not in str(err.value)
    finally:
        server.close()
        target.close()


@pytest.mark.parametrize("failure", ["rate_limited", "network"])
def test_a_temporary_refresh_failure_is_not_reported_as_signed_out(monkeypatch, failure):
    """The user is still signed in: telling them to sign in again would not help, retrying would."""
    import httpx
    from hermes_cli import auth_codex
    from hermes_cli.auth_constants import AuthError

    secret = "refresh-token-fixture"

    def fail():
        if failure == "network":
            raise httpx.ConnectError(secret, request=httpx.Request("POST", "https://auth.example", content=secret))
        raise AuthError(f"provider said {secret}", provider="openai-codex", code=secret, retry_after=30.0)

    monkeypatch.setattr(auth_codex, "resolve_codex_runtime_credentials", fail)
    monkeypatch.setattr(client, "connect", lambda *a, **k: pytest.fail("unexpected dial"))
    with pytest.raises((AuthError, ConnectionError)) as err:
        _plugin("openai-codex")("openai-codex", "rtc_x")
    if failure == "rate_limited":
        assert isinstance(err.value, AuthError)
        assert err.value.retry_after == 30.0 and err.value.retryable and not err.value.relogin_required
    assert secret not in str(err.value) and secret not in repr(vars(err.value))
    assert err.value.__context__ is None and err.value.__cause__ is None


def test_an_account_without_entitlement_is_not_told_to_retry(monkeypatch):
    from hermes_cli import auth_xai
    from hermes_cli.auth_constants import AuthError

    def fail():
        raise AuthError("server text", provider="xai-oauth", code="xai_oauth_tier_denied")

    monkeypatch.setattr(auth_xai, "resolve_xai_oauth_runtime_credentials", fail)
    with pytest.raises(AuthError) as err:
        _plugin("xai-oauth")("xai-oauth")
    assert err.value.retryable is False and err.value.code == "xai_oauth_tier_denied"
    assert "server text" not in str(err.value)


def test_an_unreadable_local_store_is_not_a_network_failure(monkeypatch):
    from hermes_cli import auth_codex

    def fail():
        raise PermissionError(13, "denied", "/private/auth.json")

    monkeypatch.setattr(auth_codex, "resolve_codex_runtime_credentials", fail)
    with pytest.raises(OSError, match="on this machine") as err:
        _plugin("openai-codex")("openai-codex", "rtc_x")
    assert not isinstance(err.value, ConnectionError)
    assert "/private" not in str(err.value) and err.value.__context__ is None


def test_a_revoked_sign_in_is_reported_as_signed_out(monkeypatch):
    from hermes_cli import auth_codex
    from hermes_cli.auth_constants import AuthError

    def fail():
        raise AuthError("revoked", provider="openai-codex", code="invalid_grant", relogin_required=True)

    monkeypatch.setattr(auth_codex, "resolve_codex_runtime_credentials", fail)
    with pytest.raises(ppr.ProviderNotSignedIn):
        _plugin("openai-codex")("openai-codex", "rtc_x")


def test_a_second_reader_is_told_so_and_the_first_keeps_receiving(ca, monkeypatch):
    server = _WSServer(ca)
    try:
        _route(monkeypatch, server)
        _sign_in("xai-oauth")
        with _plugin("xai-oauth")("xai-oauth") as ws:
            got = []
            reader = threading.Thread(target=lambda: got.append(ws.recv(timeout=20)), daemon=True)
            reader.start()
            errors = []
            deadline = time.monotonic() + 10
            while not errors and time.monotonic() < deadline:  # until the first reader is waiting
                try:
                    ws.recv(timeout=0.01)
                except TimeoutError:
                    continue
                except Exception as exc:
                    errors.append(exc)
            assert [type(e) for e in errors] == [RuntimeError]
            assert "already" in str(errors[0]) and errors[0].__context__ is None
            ws.send("hi")
            reader.join(timeout=20)
            assert got == ["echo:hi"]
    finally:
        server.close()
