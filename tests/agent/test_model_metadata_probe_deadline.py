"""Model-metadata probes have a total wall-clock bound, not just per-op httpx timeouts.

Probes run inside requests (a new session resolves its context window through them), so a
``/models`` body that trickles in under the read timeout must not hold the caller.
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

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
