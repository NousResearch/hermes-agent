"""A loopback llama-server imitation whose API-key wall is part of the contract.

``provider: llamacpp`` discovery is a fingerprint check, not a ping: only a ``/props`` that carries
a real ``build_info`` proves a port speaks llama.cpp. A server started with ``--api-key`` answers
401 there, so a bound credential has to be presented to the *same* port before the fingerprint can
be read — and a port that never asked must never be shown a secret (#164751). Both halves are only
observable from the server's side, so the stub records every request it received, in order, with
the ``Authorization`` header it saw.

``GET /props``, ``GET /models``, ``GET /v1/models`` and ``POST /v1/chat/completions`` are gated when
``api_key`` is set; ``GET /health`` never is (llama-server's own behaviour).
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

MODEL_ID = "stub-llamacpp-model"
BUILD_INFO = "b12144-69ee2ecc0"


@dataclass
class LlamaStub:
    """One running stub server. ``api_key`` may be changed between requests."""

    api_key: str = ""
    props: dict = field(default_factory=lambda: {
        "build_info": BUILD_INFO,
        "model_path": "/models/stub.gguf",
        "default_generation_settings": {"n_ctx": 8192},
    })
    models: dict = field(default_factory=lambda: {"data": [{"id": MODEL_ID, "owned_by": "llamacpp"}]})
    chat_answer: str = "Paris"
    seen: list = field(default_factory=list)

    def __post_init__(self) -> None:
        stub = self

        class Handler(BaseHTTPRequestHandler):
            # HTTP/1.0 (one request per connection): ``HTTPServer`` serves requests in its
            # ``serve_forever`` thread, so a keep-alive client would park that thread inside a
            # blocked read and ``shutdown()`` would wait on it forever.
            protocol_version = "HTTP/1.0"

            def log_message(self, format: str, *args: object) -> None:
                pass

            def _record(self) -> str:
                auth = self.headers.get("Authorization", "")
                stub.seen.append({"method": self.command, "path": self.path.split("?")[0], "auth": auth})
                return auth

            def _send(self, code: int, payload: dict | None = None) -> None:
                raw = json.dumps(payload or {}).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                if code == 401:
                    self.send_header("WWW-Authenticate", "Bearer")
                self.end_headers()
                self.wfile.write(raw)

            def _authorized(self) -> bool:
                auth = self._record()
                return not stub.api_key or auth == f"Bearer {stub.api_key}"

            def do_GET(self) -> None:
                path = self.path.split("?")[0]
                if path == "/health":          # reachability probe: never gated
                    self._record()
                    self._send(200, {"status": "ok"})
                    return
                if not self._authorized():
                    self._send(401)
                elif path == "/props":
                    self._send(200, stub.props)
                elif path in ("/models", "/v1/models"):
                    self._send(200, stub.models)
                else:
                    self._send(404)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", 0) or 0)
                if length:
                    self.rfile.read(length)
                if not self._authorized():
                    self._send(401)
                    return
                if self.path.split("?")[0] == "/v1/chat/completions":
                    self._send(200, {
                        "id": "chatcmpl-stub", "object": "chat.completion", "created": 0,
                        "model": MODEL_ID,
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": stub.chat_answer}}],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    })
                else:
                    self._send(404)

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def port(self) -> int:
        return self._server.server_address[1]

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    # ── inspect what Hermes actually sent ────────────────────────
    def paths(self, method: str | None = None) -> list[str]:
        return [r["path"] for r in self.seen if method is None or r["method"] == method]

    def auth_headers(self) -> list[str]:
        """Every Authorization header received, in order; ``""`` means the request carried none."""
        return [r["auth"] for r in self.seen]

    def posts(self) -> list[dict]:
        return [r for r in self.seen if r["method"] == "POST"]

    def saw_key(self, key: str) -> bool:
        return f"Bearer {key}" in self.auth_headers()


@pytest.fixture
def llama_stub_factory() -> Iterator[Callable[..., LlamaStub]]:
    """Start as many stubs as a test needs; every one is stopped at teardown."""
    started: list[LlamaStub] = []

    def _start(*, api_key: str = "", chat_answer: str = "Paris") -> LlamaStub:
        stub = LlamaStub(api_key=api_key, chat_answer=chat_answer)
        started.append(stub)
        return stub

    try:
        yield _start
    finally:
        for stub in started:
            stub.stop()


@pytest.fixture
def llama_stub(llama_stub_factory: Callable[..., LlamaStub]) -> LlamaStub:
    """A single keyless stub — ask the factory for ``api_key=...`` to get a protected one."""
    return llama_stub_factory()
