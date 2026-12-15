"""An accepted relay that bills by ``?key=`` answers; the same relay with another key is refused first.

The preview hashes the URL's query into the payer, while the OpenAI client is built with the query moved
into ``default_query`` and a stripped ``base_url``. Acceptance must follow the query the client actually
sends (the first value of each key), on the real constructor path. The relay is a loopback HTTP proxy
standing in for ``relay.example.test`` (a non-local host, so the route may bill).
"""

from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast

import pytest

from tests.e2e.core.history._helpers import NO_BACKGROUND_REVIEW, OFFLINE_CONFIG

_KEY = "sk-relay-test-not-a-real-key"


class _Relay(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        self.paths: list[str] = []
        super().__init__(("127.0.0.1", 0), _Handler)


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _reply(self, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        cast(_Relay, self.server).paths.append(self.path)
        self._reply({"object": "list", "data": [{"id": "m", "object": "model"}]})

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        cast(_Relay, self.server).paths.append(self.path)
        if not self.path.startswith("http://"):  # direct, not proxied: the local primary is rate limited
            body = json.dumps({"error": {"message": "rate limited", "type": "rate_limit"}}).encode()
            self.send_response(429)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if request.get("stream"):
            chunks = [{"choices": [{"index": 0, "delta": {"role": "assistant", "content": "relay answered"}}]},
                      {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}]
            body = "".join(f"data: {json.dumps({'id': 'c1', 'object': 'chat.completion.chunk', 'created': 0, 'model': 'm', **c})}\n\n"
                           for c in chunks) + "data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body.encode())))
            self.end_headers()
            self.wfile.write(body.encode())
            return
        self._reply({"id": "c1", "object": "chat.completion", "created": 0, "model": "m",
                     "choices": [{"index": 0, "finish_reason": "stop",
                                  "message": {"role": "assistant", "content": "relay answered"}}],
                     "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})


@pytest.fixture
def relay(monkeypatch):
    srv = _Relay()
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    proxy = f"http://127.0.0.1:{srv.server_address[1]}"
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, proxy)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1")
    yield srv
    srv.shutdown()


def _profile(accepted_url: str, routes: str = "", accept: bool = True) -> Path:
    """Profile with the gate on and the preview of ``accepted_url`` accepted, as `hermes usage --routes --accept`."""
    from agent.route_acceptance import accept_rows
    from agent.route_billing import build_route_preview
    from hermes_cli.config import load_config_readonly

    home = Path(os.environ["HERMES_HOME"])
    (home / "config.yaml").write_text(
        OFFLINE_CONFIG + NO_BACKGROUND_REVIEW + "auth: {require_paid_route_acceptance: true}\n"
        + (routes or f"model: {{provider: custom, default: m, base_url: '{accepted_url}', api_key: {_KEY}}}\n"),
        encoding="utf-8")
    assert not accept or accept_rows(build_route_preview(load_config_readonly()))
    return home


def _chat(url: str, **kw):
    from run_agent import AIAgent
    agent = AIAgent(provider="custom", base_url=url, api_key=_KEY, model="m", quiet_mode=True, platform="cli",
                    skip_memory=True, session_id="relay-accept", **kw)
    try:
        return agent.run_conversation("hi", conversation_history=[], task_id="t")
    finally:
        agent.close()


@pytest.mark.parametrize("sent", ["?key=account-A", "?key=account-A&key=account-B"])
def test_accepted_query_relay_answers_and_a_changed_key_is_refused_first(relay, sent):
    from agent.route_acceptance import PaidRouteNotAccepted

    base = "http://relay.example.test/v1"
    _profile(base + sent)
    result = _chat(base + sent)
    assert result.get("final_response") == "relay answered", result
    posts = [p for p in relay.paths if "/chat/completions" in p]
    assert posts and all("key=account-A" in p for p in posts), relay.paths

    # Same relay, same API key, another account chosen by the query (or the first repeated value reversed).
    changed = "?key=account-B" if sent == "?key=account-A" else "?key=account-B&key=account-A"
    relay.paths.clear()
    with pytest.raises(PaidRouteNotAccepted) as refused:
        _chat(base + changed)
    assert not [p for p in relay.paths if "/chat/completions" in p], relay.paths
    # The refusal names the exact command for the configured preview, never the query value.
    from agent.route_billing import build_route_preview, preview_fingerprint
    from hermes_cli.config import load_config_readonly
    _profile(base + changed, accept=False)
    with pytest.raises(PaidRouteNotAccepted) as configured:
        _chat(base + changed)
    fp = preview_fingerprint(build_route_preview(load_config_readonly()))
    assert f"hermes usage --routes --accept {fp}`" in str(configured.value)
    assert "hermes usage --routes" in str(refused.value)
    assert "account-" not in str(refused.value) + str(configured.value)


def test_a_fallback_switch_to_a_query_relay_follows_the_accepted_key(relay):
    """A rate-limited local primary falls back to a relay billed by ?key=: the accepted key answers, another refuses."""
    local = f"http://127.0.0.1:{relay.server_address[1]}/v1"
    relay_url = "http://relay.example.test/v1?key=account-A"
    routes = (f"model: {{provider: custom, default: m, base_url: '{local}', api_key: no-key-required}}\n"
              f"fallback_providers:\n  - {{provider: custom, model: m, base_url: '{relay_url}', api_key: {_KEY}}}\n")
    _profile("", routes)
    fallback = [{"provider": "custom", "model": "m", "base_url": relay_url, "api_key": _KEY}]
    result = _chat(local, fallback_model=fallback)
    assert result.get("final_response") == "relay answered", result
    assert any("relay.example.test/v1/chat/completions?key=account-A" in p for p in relay.paths), "\n".join(relay.paths)

    relay.paths.clear()
    changed = [{**fallback[0], "base_url": relay_url.replace("account-A", "account-B")}]
    result = _chat(local, fallback_model=changed)
    assert result.get("final_response") != "relay answered"
    assert not [p for p in relay.paths if p.startswith("http://") and "/chat/completions" in p], relay.paths
