"""A llama-server router stand-in for the managed supervisor.

Mirrors what llama.cpp b12969 does that recovery depends on: ``/models/unload`` and
``/models/load`` answer before the child has exited or loaded, and the log announces each child
as ``spawning server instance with name=<model> on port <port>`` with the child's own lines
prefixed ``[<port>]``. State advances per ``GET /models`` poll, so tests need no sleeps.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from hermes_cli.local_runtime.router_log import BACKEND_ERROR_STATE_MARKER

VERDICT = (f"0.08.691.000 E ggml_metal_graph_compute: {BACKEND_ERROR_STATE_MARKER} from a previous "
           "command buffer failure - recreate the backend to recover")


class FakeRouter:
    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.status: dict[str, str] = {}
        self.ports: dict[str, int] = {}
        self.unloads: list[str] = []
        self.loads: list[str] = []
        self.unload_sticks = False  # the child ignores the exit command and stays resident
        self.load_exits = False     # the replacement dies while loading
        self.on_unload = None       # hook run inside POST /models/unload
        self._next_port = 61000
        self._lock = threading.RLock()
        router = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send(200, router._poll())

            def do_POST(self):
                model = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
                self._send(*router._post(self.path, model))

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def write(self, line: str) -> None:
        with self._lock, open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def spawn(self, model: str, status: str = "loaded") -> None:
        with self._lock:
            self._next_port += 1
            self.ports[model] = self._next_port
            self.status[model] = status
            self.write(f"0.04.109.822 I srv          load: spawning server instance with name={model} "
                       f"on port {self._next_port}")

    def poison(self, model: str) -> None:
        """The model's current child logs the sticky backend error."""
        self.write(f"[{self.ports[model]}] {VERDICT}")

    def _poll(self) -> dict:
        with self._lock:
            body = {"data": [{"id": m, "status": {"value": s}} for m, s in self.status.items()]}
            for model, status in self.status.items():
                if status == "unloading":
                    self.status[model] = "unloaded"
                elif status == "loading":
                    self.status[model] = "unloaded" if self.load_exits else "loaded"
            return body

    def _post(self, path: str, model: str) -> tuple[int, dict]:
        if path == "/models/unload":
            self.unloads.append(model)
            if self.on_unload:
                self.on_unload()
            with self._lock:
                if not self.unload_sticks:
                    self.status[model] = "unloading"
            return 200, {"success": True}
        with self._lock:
            if self.status.get(model) in ("loaded", "loading", "unloading"):
                return 400, {"error": "model is already running"}
            self.loads.append(model)
            self.spawn(model, status="loading")
        return 200, {"success": True}
