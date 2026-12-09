"""MoA slot calls rotate the slot provider's credential pool (#84194, #122600, #132284).

A real provider on localhost, a real ``auth.json`` pool and the production MoA entry points:
a reference advisor (complete response) and the streamed aggregator request.
"""

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agent import auxiliary_client as aux
from agent import moa_loop
from agent.credential_pool import load_pool

PROVIDER = "opencode-go"
MESSAGES = [{"role": "user", "content": "hi"}]


@contextmanager
def _provider(status):
    """Refuses every bearer in ``revoked`` with ``status``; answers the rest (JSON or SSE)."""
    seen, revoked = [], set()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, ctype, payload):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(payload.encode())

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if not self.path.endswith("/chat/completions"):  # context-length metadata probes
                return self._send(404, "application/json", "{}")
            key = self.headers.get("Authorization", "").removeprefix("Bearer ")
            seen.append(key)
            if key in revoked:
                kind = "rate_limit_error" if status == 429 else "authentication_error"
                return self._send(status, "application/json", json.dumps({"error": {
                    "message": "usage limit reached" if status == 429 else "OAuth access token has been revoked.",
                    "type": kind, "code": "insufficient_quota" if status == 429 else "invalid_api_key"}}))
            if body.get("stream"):
                chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                         "choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": "stop"}]}
                return self._send(200, "text/event-stream", f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")
            return self._send(200, "application/json", json.dumps({
                "id": "c", "object": "chat.completion", "created": 0, "model": "m",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}))

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", seen, revoked
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)


@pytest.fixture
def pool_home(tmp_path, monkeypatch):
    """A profile whose ``opencode-go`` pool holds keys A then B (fill_first)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    monkeypatch.setattr(moa_loop, "_runtime_cache", {})

    def write(endpoint):
        (tmp_path / "config.yaml").write_text(json.dumps({
            "model": {"provider": PROVIDER, "default": "m", "context_length": 128000},
            "credential_pool_strategies": {PROVIDER: "fill_first"},
            "auxiliary": {"moa_reference": {"transient_retries": 0}},
        }), encoding="utf-8")
        (tmp_path / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {PROVIDER: [
            {"id": f"cred-{name}", "label": name, "priority": index, "auth_type": "api_key",
             "source": "manual", "access_token": f"key-{name}", "base_url": endpoint}
            for index, name in enumerate(("a", "b"))]}}), encoding="utf-8")

    yield write, tmp_path / "auth.json"
    aux._evict_cached_clients(PROVIDER)


def _reference():
    return moa_loop._run_reference({"provider": PROVIDER, "model": "m"}, MESSAGES)[1]


def _aggregator_stream():
    facade = moa_loop.MoAChatCompletions.__new__(moa_loop.MoAChatCompletions)
    facade._pending_trace = None
    prepared = {"aggregator": {"provider": PROVIDER, "model": "m"}, "messages": MESSAGES,
                "aggregator_temperature": None, "guidance": None}
    return "".join(chunk.choices[0].delta.content or ""
                   for chunk in facade._call_prepared_aggregator(prepared, {"stream": True}) if chunk.choices)


def _rotate_row_a(auth_path):
    """Another process refreshed row A: its token changed and the provider revoked the old one."""
    store = json.loads(auth_path.read_text(encoding="utf-8-sig"))
    store["credential_pool"][PROVIDER][0]["access_token"] = "key-a2"
    auth_path.write_text(json.dumps(store), encoding="utf-8")


@pytest.mark.parametrize("call", [_reference, _aggregator_stream], ids=["reference", "aggregator_stream"])
def test_moa_slot_moves_off_an_exhausted_pool_credential(pool_home, call):
    write, _ = pool_home
    with _provider(429) as (endpoint, seen, revoked):
        write(endpoint)
        revoked.add("key-a")
        assert [call(), call()] == ["OK", "OK"]
        assert seen[-2:] == ["key-b", "key-b"]  # recovered on B, and the next call starts there
        statuses = {entry.id: entry.last_status for entry in load_pool(PROVIDER).entries()}
        assert statuses == {"cred-a": "exhausted", "cred-b": None}


@pytest.mark.parametrize("call", [_reference, _aggregator_stream], ids=["reference", "aggregator_stream"])
def test_moa_slot_follows_a_pool_row_refreshed_by_another_process(pool_home, call):
    write, auth_path = pool_home
    with _provider(401) as (endpoint, seen, revoked):
        write(endpoint)
        assert call() == "OK"  # the slot runtime snapshot now holds key-a
        _rotate_row_a(auth_path)
        revoked.add("key-a")
        assert call() == "OK"
        assert seen[-1] == "key-a2"
