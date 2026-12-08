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

        def handler(ws):
            for message in ws:
                ws.send("echo:" + message)

        self.server = serve(handler, "127.0.0.1", 0, ssl=ctx, process_request=process_request)
        self.port = self.server.socket.getsockname()[1]
        self.url = f"wss://127.0.0.1:{self.port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


@pytest.fixture
def ca(tmp_path, monkeypatch):
    test_ca = make_test_ca(tmp_path / "ca", ["127.0.0.1"])
    from websockets.sync import client

    original = ssl.create_default_context

    def trusting(*args, **kwargs):
        return original(cafile=str(test_ca.ca_pem))

    # Test-only: the client trusts the throwaway CA; production uses the default trust store.
    monkeypatch.setattr(client.ssl_module, "create_default_context", trusting)
    return test_ca


def _allow(monkeypatch, provider: str, *servers: "_WSServer"):
    origins, resolve = ppr._PROVIDERS[provider]
    extra = {("https", "127.0.0.1", s.port) for s in servers}
    monkeypatch.setitem(ppr._PROVIDERS, provider, (origins | extra, resolve))


def _sign_in_codex():
    (_home() / "auth.json").write_text(json.dumps({"version": 1, "providers": {"openai-codex": {
        "auth_mode": "chatgpt", "tokens": {"access_token": CODEX_TOKEN, "refresh_token": "fake-rt"}}}}))


def _plugin(provider: str, declares: bool = True):
    """A plugin module under the test home that opens a signed-in websocket and sends one message."""
    root = _home() / "plugins" / ("live" if declares else "undeclared")
    root.mkdir(parents=True, exist_ok=True)
    (root / "plugin.yaml").write_text("name: live\n" + (f"requires_auth: [{provider}]\n" if declares else ""))
    (root / "voice.py").write_text(
        "from hermes_cli.plugin_provider_requests import credentialed_provider_websocket\n"
        "def call(url, headers=None):\n"
        f"    ws = credentialed_provider_websocket({provider!r}, url, headers=headers, timeout=5)\n"
        "    try:\n"
        "        ws.send('hi')\n"
        "        return ws.recv(timeout=5), ws\n"
        "    finally:\n"
        "        ws.close()\n")
    spec = importlib.util.spec_from_file_location(f"live_voice_{root.name}_{provider}", root / "voice.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_codex_sign_in_attached_once_and_scrubbed_from_the_connection(ca, monkeypatch, caplog):
    server = _WSServer(ca)
    try:
        _allow(monkeypatch, "openai-codex", server)
        _sign_in_codex()
        caplog.set_level(logging.DEBUG)
        reply, ws = _plugin("openai-codex").call(server.url + "/v1/live/rtc_abc",
                                                 headers={"authorization": "Bearer plugin-guess", "X-Trace": "1"})
    finally:
        server.close()

    assert reply == "echo:hi"
    seen = server.seen[0]
    auth = [v for k, v in seen["headers"].items() if k.lower() == "authorization"]
    assert auth == [f"Bearer {CODEX_TOKEN}"]  # the plugin's own Authorization was replaced, not doubled
    assert seen["headers"].get("X-Trace") == "1" and seen["path"] == "/v1/live/rtc_abc"
    assert "authorization" not in {k.lower() for k in ws.request.headers}
    assert CODEX_TOKEN not in caplog.text


def test_xai_sign_in_is_supported_and_never_falls_back_to_an_api_key(ca, monkeypatch):
    server = _WSServer(ca)
    try:
        _allow(monkeypatch, "xai-oauth", server)
        from hermes_cli import auth_xai

        monkeypatch.setattr(auth_xai, "resolve_xai_http_credentials",
                            lambda **_: {"provider": "xai-oauth", "api_key": XAI_TOKEN,
                                         "base_url": f"https://127.0.0.1:{server.port}/v1"})
        reply, ws = _plugin("xai-oauth").call(server.url + "/v1/realtime?model=grok-voice-latest")
        assert reply == "echo:hi"
        assert server.seen[0]["headers"]["Authorization"] == f"Bearer {XAI_TOKEN}"
        assert XAI_TOKEN not in repr(ws.request.headers)

        # Only XAI_API_KEY available: refused, so a subscription plugin never bills a metered key.
        monkeypatch.setattr(auth_xai, "resolve_xai_http_credentials",
                            lambda **_: {"provider": "xai", "api_key": "xai-metered", "base_url": "https://api.x.ai/v1"})
        with pytest.raises(ppr.ProviderNotSignedIn, match="hermes auth add xai-oauth"):
            _plugin("xai-oauth").call(server.url + "/v1/realtime")
    finally:
        server.close()
    assert len(server.seen) == 1


def test_plain_ws_other_origins_and_userinfo_are_refused_before_resolving(ca, monkeypatch):
    server, other = _WSServer(ca), _WSServer(ca)
    try:
        _allow(monkeypatch, "openai-codex", server)
        _sign_in_codex()
        plugin = _plugin("openai-codex")
        with pytest.raises(PermissionError, match="wss://"):
            plugin.call(f"ws://127.0.0.1:{server.port}/v1/live/x")
        with pytest.raises(PermissionError, match="Refusing"):
            plugin.call(other.url + "/steal")
        with pytest.raises(PermissionError, match="user info"):
            plugin.call(f"wss://user:pw@127.0.0.1:{server.port}/v1/live/x")
    finally:
        server.close()
        other.close()
    assert server.seen == [] and other.seen == []


def test_redirect_fails_the_handshake_and_is_never_followed(ca, monkeypatch):
    other = _WSServer(ca)
    redirecting = _WSServer(ca, redirect_to=other.url + "/steal")
    try:
        _allow(monkeypatch, "openai-codex", redirecting, other)
        _sign_in_codex()
        with pytest.raises(Exception) as excinfo:
            _plugin("openai-codex").call(redirecting.url + "/v1/live/x")
    finally:
        redirecting.close()
        other.close()
    assert other.seen == []
    assert CODEX_TOKEN not in str(excinfo.value) and CODEX_TOKEN not in repr(excinfo.value)
    assert excinfo.value.__cause__ is None and excinfo.value.__context__ is None


def test_undeclared_plugin_and_non_plugin_callers_are_refused(ca, monkeypatch):
    server = _WSServer(ca)
    try:
        _allow(monkeypatch, "openai-codex", server)
        _sign_in_codex()
        with pytest.raises(PermissionError, match="requires_auth"):
            _plugin("openai-codex", declares=False).call(server.url)
        with pytest.raises(PermissionError, match="installed plugin"):
            ppr.credentialed_provider_websocket("openai-codex", server.url)
    finally:
        server.close()
    assert server.seen == []


def test_not_signed_in_names_the_sign_in_command(ca, monkeypatch):
    server = _WSServer(ca)
    try:
        _allow(monkeypatch, "openai-codex", server)
        with pytest.raises(ppr.ProviderNotSignedIn, match="hermes auth add openai-codex"):
            _plugin("openai-codex").call(server.url)
    finally:
        server.close()
    assert server.seen == []
