"""Anthropic SDK clients keep their credentials on the configured origin across 307/308 redirects.

httpx drops only ``Authorization`` when a redirect changes origin; ``x-api-key``, a custom provider's
``extra_headers`` and Bedrock's AWS session-token header used to ride along to whatever host the
endpoint named. Two loopback servers on different ports are two origins.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import pytest

anthropic = pytest.importorskip("anthropic")

from agent import anthropic_adapter

_OK = json.dumps({
    "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
    "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}).encode()


class _Origin:
    """One loopback origin recording each request's headers; a request outside ``/final/`` is
    answered 307 to ``redirect_to + /final<path>`` when ``redirect_to`` is set."""

    def __init__(self):
        self.seen: list[dict[str, str]] = []
        self.redirect_to = None
        origin = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("content-length") or 0))
                origin.seen.append({k.lower(): v for k, v in self.headers.items()})
                if origin.redirect_to and not self.path.startswith("/final/"):
                    self.send_response(307)
                    self.send_header("Location", origin.redirect_to() + "/final" + self.path)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(_OK)))
                self.end_headers()
                self.wfile.write(_OK)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def origins(monkeypatch):
    monkeypatch.setattr(anthropic_adapter, "_anthropic_sdk", anthropic)
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "HTTP_PROXY", "HTTPS_PROXY",
                 "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "*")
    first, second = _Origin(), _Origin()
    yield first, second
    for origin in (first, second):
        origin.server.shutdown()
        origin.server.server_close()


def _ask(client):
    with client:
        reply = client.messages.create(model="m", max_tokens=8, messages=[{"role": "user", "content": "hi"}])
    assert reply.content[0].text == "ok"


def test_cross_origin_redirect_drops_api_key_and_custom_headers(origins):
    first, second = origins
    first.redirect_to = lambda: second.url
    config = {"custom_providers": [{"name": "relay", "base_url": first.url + "/v1", "api_mode": "anthropic_messages",
                                    "extra_headers": {"X-Relay-Token": "sentinel-relay-token"}}]}
    with patch("hermes_cli.config.load_config", return_value=config):
        client = anthropic_adapter.build_anthropic_client("sentinel-api-key", first.url + "/v1")
    _ask(client)

    assert first.seen[0]["x-api-key"] == "sentinel-api-key"
    assert first.seen[0]["x-relay-token"] == "sentinel-relay-token"
    [hop] = second.seen
    assert "x-api-key" not in hop and "x-relay-token" not in hop and "authorization" not in hop
    assert hop["anthropic-version"]  # the request itself still follows the redirect


def test_same_origin_redirect_keeps_api_key(origins):
    first, _ = origins
    first.redirect_to = lambda: first.url
    _ask(anthropic_adapter.build_anthropic_client("sentinel-api-key", first.url))

    assert [h["x-api-key"] for h in first.seen] == ["sentinel-api-key"] * 2


def test_bedrock_cross_origin_redirect_drops_session_token(origins, monkeypatch):
    pytest.importorskip("boto3")
    first, second = origins
    first.redirect_to = lambda: second.url
    for name in ("AWS_BEARER_TOKEN_BEDROCK", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "sentinel-access-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "sentinel-secret-key")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "sentinel-session-token")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("ANTHROPIC_BEDROCK_BASE_URL", first.url)
    _ask(anthropic_adapter.build_anthropic_bedrock_client("us-east-1"))

    assert first.seen[0]["x-amz-security-token"] == "sentinel-session-token"
    [hop] = second.seen
    assert "x-amz-security-token" not in hop and "authorization" not in hop
