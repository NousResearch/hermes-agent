"""A MoA reference slot on a ``key_cmd`` provider probes its context window with the minted token.

``_reference_context_length`` used to ``str()`` the slot runtime's ``api_key``. For a ``key_cmd``
provider that value is a ``CommandTokenSource``, so every metadata probe sent its repr as the bearer
(``Authorization: Bearer <agent.command_token_source.CommandTokenSource object at 0x...>``) and the
endpoint answered 401. Driven end to end against a local endpoint that records each request's
``Authorization`` header.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest


@pytest.fixture
def endpoint():
    seen: list[tuple[str, str, str | None]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _reply(self):
            seen.append((self.command, self.path, self.headers.get("Authorization")))
            body = json.dumps({"object": "list", "data": [{"id": "ref-model", "object": "model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._reply()

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self._reply()

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1", seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _probe(base_url: str, api_key) -> None:
    from agent.moa_loop import _reference_context_length

    runtime = {"provider": "custom", "base_url": base_url, "api_key": api_key}
    _reference_context_length({"provider": "custom", "model": "ref-model"}, runtime, {})


def test_key_cmd_reference_probes_with_the_minted_token(endpoint):
    from agent.command_token_source import CommandTokenSource

    base_url, seen = endpoint
    _probe(base_url, CommandTokenSource("printf TOKEN-FROM-KEY-CMD", "gw"))

    authorized = [auth for _method, _path, auth in seen if auth is not None]
    assert authorized, f"no authenticated probe reached the endpoint: {seen!r}"
    assert set(authorized) == {"Bearer TOKEN-FROM-KEY-CMD"}, seen


def test_string_key_reference_is_unchanged(endpoint):
    base_url, seen = endpoint
    _probe(base_url, "sk-static")

    authorized = [auth for _method, _path, auth in seen if auth is not None]
    assert authorized and set(authorized) == {"Bearer sk-static"}, seen
