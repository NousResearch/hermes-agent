"""Anthropic SDK clients follow 307/308 redirects only within the configured origin.

A 307/308 re-sends the method, the body (the conversation) and the headers, and httpx strips only
``Authorization`` when the origin changes. Two loopback servers on different ports are two origins.
"""
import gc
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch

import pytest

anthropic = pytest.importorskip("anthropic")

import httpx
from anthropic import _base_client

from agent import anthropic_adapter
from agent.error_classifier import classify_api_error
from agent.errors import RedirectRefusedError
from agent.prompt_cache_lifecycle.warmer import PromptCacheWarmer, _Run
from run_agent import AIAgent

_OK = json.dumps({
    "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
    "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}).encode()


class _Origin:
    """One loopback origin recording each request's headers and body. Each request is answered 307 to
    the next base URL in ``redirects`` (a callable or a string) plus its path, then 200 once the list
    is used up."""

    def __init__(self):
        self.seen: list[tuple[dict[str, str], bytes]] = []
        self.redirects: list = []
        origin = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("content-length") or 0))
                origin.seen.append(({k.lower(): v for k, v in self.headers.items()}, body))
                if origin.redirects:
                    target = origin.redirects.pop(0)
                    self.send_response(307)
                    self.send_header("Location", (target() if callable(target) else target) + self.path)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(_OK)))
                self.end_headers()
                self.wfile.write(_OK)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_port
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def origins(monkeypatch):
    monkeypatch.setattr(anthropic_adapter, "_anthropic_sdk", anthropic)
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "ANTHROPIC_CUSTOM_HEADERS",
                 "AWS_PROFILE", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "*")
    first, second = _Origin(), _Origin()
    yield first, second
    for origin in (first, second):
        origin.server.shutdown()
        origin.server.server_close()


def _ask(client):
    reply = client.messages.create(model="m", max_tokens=8, messages=[{"role": "user", "content": "sentinel-conversation"}])
    assert reply.content[0].text == "ok"


def test_cross_origin_redirect_is_refused_before_anything_reaches_the_new_origin(origins, monkeypatch):
    first, second = origins
    first.redirects = [lambda: second.url]
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "X-Sentinel-Custom: sentinel-custom-value")
    config = {"custom_providers": [{"name": "relay", "base_url": first.url + "/v1", "api_mode": "anthropic_messages",
                                    "extra_headers": {"X-Relay-Token": "sentinel-relay-token"}}]}
    with patch("hermes_cli.config.load_config", return_value=config):
        client = anthropic_adapter.build_anthropic_client("sentinel-api-key", first.url + "/v1")
    with client, pytest.raises(RedirectRefusedError, match="different origin") as refused:
        _ask(client)

    [(headers, body)] = first.seen
    assert headers["x-api-key"] == "sentinel-api-key" and headers["x-relay-token"] == "sentinel-relay-token"
    assert headers["x-sentinel-custom"] == "sentinel-custom-value" and b"sentinel-conversation" in body
    assert second.seen == []
    assert first.url in str(refused.value) and second.url in str(refused.value)
    assert str(refused.value.request.url).startswith(first.url)  # the sent request, not the refused hop


def test_same_origin_redirect_keeps_api_key(origins):
    first, _ = origins
    first.redirects = [lambda: first.url]
    with anthropic_adapter.build_anthropic_client("sentinel-api-key", first.url) as client:
        _ask(client)

    assert [h["x-api-key"] for h, _ in first.seen] == ["sentinel-api-key"] * 2


def test_redirect_chain_is_refused_where_it_leaves_the_origin(origins):
    first, second = origins
    first.redirects = [lambda: first.url, lambda: second.url]
    with anthropic_adapter.build_anthropic_client("sentinel-api-key", first.url) as client:
        with pytest.raises(RedirectRefusedError, match="different origin"):
            _ask(client)

    assert len(first.seen) == 2 and second.seen == []


def test_trailing_dot_host_is_a_different_origin(origins):
    first, _ = origins
    first.redirects = [f"http://localhost:{first.port}"]
    with anthropic_adapter.build_anthropic_client("sentinel-api-key", f"http://localhost.:{first.port}") as client:
        with pytest.raises(RedirectRefusedError, match="different origin"):
            _ask(client)

    assert [h["host"] for h, _ in first.seen] == [f"localhost.:{first.port}"]


def test_explicit_port_zero_is_not_the_default_port(origins, monkeypatch):
    """httpx treats ``http://host`` and ``http://host:0`` as two origins; so must the redirect rule."""
    sent = []

    def handler(request):
        sent.append(request.headers["host"])
        return httpx.Response(307, headers={"location": "http://sentinel.invalid:0/next"})

    wrapper = _base_client.SyncHttpxClientWrapper
    monkeypatch.setattr(_base_client, "SyncHttpxClientWrapper",
                        lambda **opts: wrapper(transport=httpx.MockTransport(handler), **opts))
    with anthropic_adapter.build_anthropic_client("sentinel-api-key", "http://sentinel.invalid") as client:
        with pytest.raises(RedirectRefusedError, match="different origin"):
            _ask(client)

    assert sent == ["sentinel.invalid"]


def test_refused_redirect_fails_the_turn_without_retrying(origins, monkeypatch):
    """Every resend meets the same redirect: the turn ends on the refusal, not after the transport retry ladder."""
    first, second = origins
    thread_errors = []
    monkeypatch.setattr(threading, "excepthook", thread_errors.append)
    agent = AIAgent(api_key="sentinel-api-key", base_url=first.url, provider="anthropic", model="m",
                    api_mode="anthropic_messages", quiet_mode=True, skip_context_files=True, skip_memory=True)
    first.redirects = [lambda: second.url] * 100
    result = agent.run_conversation("sentinel-conversation")

    assert result["failed"] and "different origin" in str(result["error"])
    assert [b"sentinel-conversation" in body for _, body in first.seen].count(True) == 1
    assert second.seen == [] and thread_errors == []


def test_refused_redirect_is_not_retried_but_falls_back(origins):
    first, second = origins
    first.redirects = [lambda: second.url]
    with anthropic_adapter.build_anthropic_client("sentinel-api-key", first.url) as client:
        with pytest.raises(RedirectRefusedError) as refused:
            _ask(client)

    verdict = classify_api_error(refused.value, provider="anthropic", model="m")
    assert not verdict.retryable and verdict.should_fallback


def test_abandoned_client_closes_its_connections(origins):
    first, _ = origins
    client = anthropic_adapter.build_anthropic_client("sentinel-api-key", first.url)
    _ask(client)
    pool = client._client._transport._pool
    assert pool.connections

    del client
    gc.collect()
    assert pool.connections == []


def test_bedrock_client_and_its_cache_warming_clone_refuse_cross_origin_redirects(origins, monkeypatch):
    first, second = origins
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "sentinel-bedrock-bearer")
    monkeypatch.setenv("ANTHROPIC_BEDROCK_BASE_URL", first.url)
    client = anthropic_adapter.build_anthropic_bedrock_client("us-east-1")
    first.redirects = [lambda: second.url, lambda: second.url]
    with pytest.raises(RedirectRefusedError, match="different origin"):
        _ask(client)
    run = _Run(api_kwargs={"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "sentinel-conversation"}]},
               client=client, model="m", cached_tokens=0, uncached_tokens=0, ttl_s=300, deadline_at=0,
               is_current=lambda: True, billing={"provider": "bedrock"})
    with pytest.raises(RedirectRefusedError, match="different origin"):
        PromptCacheWarmer(SimpleNamespace(log_prefix=""))._send_with(run, client)

    assert [h["authorization"] for h, _ in first.seen] == ["Bearer sentinel-bedrock-bearer"] * 2
    assert second.seen == []


def test_bedrock_cross_origin_redirect_is_refused_with_aws_credentials(origins, monkeypatch):
    pytest.importorskip("boto3")
    first, second = origins
    first.redirects = [lambda: second.url]
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "sentinel-access-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "sentinel-secret-key")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "sentinel-session-token")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("ANTHROPIC_BEDROCK_BASE_URL", first.url)
    with anthropic_adapter.build_anthropic_bedrock_client("us-east-1") as client:
        with pytest.raises(RedirectRefusedError, match="different origin"):
            _ask(client)

    assert first.seen[0][0]["x-amz-security-token"] == "sentinel-session-token"
    assert second.seen == []
