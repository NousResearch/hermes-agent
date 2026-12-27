"""Model-metadata probes have a total wall-clock bound, not just per-op httpx timeouts.

Probes run inside requests (a new session resolves its context window through them), so a
``/models`` body that trickles in under the read timeout must not hold the caller.
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

import agent.model_metadata as mm
import agent.model_metadata_http as http


class _Trickle(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        model = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["name"]
        self.server.probes.append((self.path, model))
        self._trickle(self.server.status)

    def do_GET(self):
        self._trickle(200)

    def _trickle(self, status):
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "1000000")
            self.end_headers()
            for _ in range(80):  # ~8 s of one byte per 0.1 s: far under any per-read timeout
                self.wfile.write(b" ")
                self.wfile.flush()
                if self.server.stop.wait(0.1):
                    return
        except (BrokenPipeError, ConnectionResetError):
            pass


@pytest.fixture
def trickling_endpoint(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Trickle)
    server.stop = threading.Event()
    server.probes = []
    server.status = 200
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(http, "TOTAL_DEADLINE_S", 0.5, raising=False)
    yield f"http://127.0.0.1:{server.server_port}", server
    server.stop.set()
    server.shutdown()
    server.server_close()


def test_endpoint_models_probe_on_a_trickling_server_returns_within_the_deadline(trickling_endpoint, monkeypatch):
    monkeypatch.setattr(mm, "is_local_endpoint", lambda _url: False)  # remote shape: /models probes only
    url, _ = trickling_endpoint
    started = time.monotonic()
    assert mm.fetch_endpoint_model_metadata(url + "/v1", force_refresh=True) == {}
    # Two candidates (/v1 and bare), each capped: well under the ~8 s the body takes to arrive.
    assert time.monotonic() - started < 3.0


@pytest.mark.parametrize("status", [200, 404])
def test_custom_context_probe_bounds_ollama_show_body(trickling_endpoint, status, monkeypatch):
    # Custom endpoints get this POST when /models omits the window. A successful
    # body has a deadline. A rejected one should close on headers even without it.
    url, server = trickling_endpoint
    server.status = status
    if status == 404:
        monkeypatch.setattr(http, "TOTAL_DEADLINE_S", 15.0)
    started = time.monotonic()
    assert mm._query_ollama_api_show("custom-model", url + "/v1") is None
    assert server.probes == [("/api/show", "custom-model")]
    assert time.monotonic() - started < 3.0


def _serve(monkeypatch, answer):
    """Every metadata probe goes to ``answer(path, key)``; returns the (path, key) pairs in order."""
    asked, real_client = [], httpx.Client

    def respond(request):
        path, key = request.url.path, request.headers.get("authorization", "").removeprefix("Bearer ")
        asked.append((path, key))
        reply = answer(path, key)
        if reply is None:
            raise httpx.ReadTimeout("accepted, never answered", request=request)
        return httpx.Response(200 if reply else 404, json=reply)

    monkeypatch.setattr(httpx, "Client", lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs))
    return asked


def test_silent_model_list_hides_no_other_source_and_no_other_key(monkeypatch):
    """A model list that never answers says nothing about /api/show, nor about another profile's key."""
    def answer(path, key):
        if path == "/api/show":
            return {"model_info": {"llama.context_length": 32768}} if key == "a" else {}
        if path == "/api/tags":
            return {"models": []}
        return {"data": [{"id": "m", "context_length": 8192}]} if key == "b" else None

    _serve(monkeypatch, answer)
    url = "https://silent-list.example/v1"
    assert mm.get_model_context_length("m", url, api_key="a", provider="custom") == 32768
    assert mm.fetch_endpoint_model_metadata(url, api_key="b")["m"]["context_length"] == 8192
    assert mm.detect_local_server_type("http://10.0.0.93:30080/v1") == "ollama"


def test_unanswered_show_is_repeated_only_for_the_window_a_chat_keeps(monkeypatch):
    """Throwaway startup lookups wait for a silent /api/show once; the chat's own lookup asks again (#177102)."""
    up = []
    asked = _serve(monkeypatch, lambda path, _key: ({"model_info": {"llama.context_length": 32768}} if up else None)
                   if path == "/api/show" else {"data": [{"id": "m"}]})
    url = "https://silent-show.example/v1"
    for _ in range(3):
        with http.throwaway():
            mm.get_model_context_length("m", url, api_key="a", provider="custom")
    assert asked == [("/v1/models", "a"), ("/api/show", "a")]
    with http.throwaway():
        mm.get_model_context_length("m", url, api_key="b", provider="custom")
    assert asked[2:] == [("/v1/models", "b"), ("/api/show", "b")]
    up.append(True)
    assert mm.get_model_context_length("m", url, api_key="a", provider="custom") == 32768


def test_lookups_at_the_same_time_share_one_model_list(monkeypatch):
    second_request = threading.Event()

    def answer(path, _key):
        if len(asked) > 1:
            second_request.set()
        second_request.wait(2)  # hold the reply back while the other lookups start
        return {"data": [{"id": "m", "context_length": 8192}]}

    asked, results = _serve(monkeypatch, answer), []
    lookups = [threading.Thread(target=lambda: results.append(mm.fetch_endpoint_model_metadata("https://busy.example/v1", api_key="a")))
               for _ in range(3)]
    for lookup in lookups:
        lookup.start()
    for lookup in lookups:
        lookup.join(30)
    assert [r["m"]["context_length"] for r in results] == [8192] * 3
    assert asked == [("/v1/models", "a")]
