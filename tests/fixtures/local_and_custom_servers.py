"""The managed local model server and an outside ``providers.custom`` endpoint, both recording every request body.

Run as a script it IS the local server: a process of its own, so a test can really stop it, start it on another
port, and have Hermes check its recorded pid."""
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SPARK, QWEN = "Spark-X2.6-4B-Q4_K_M", "Qwen3.5-4B-Q4_K_M"
REMOTE_MODEL = "qwen3.6-plus"
HOLD = "HOLD THIS REPLY"


class _Handler(BaseHTTPRequestHandler):
    """An OpenAI-compatible server that answers any model, so nothing but the route protects a message."""

    def _send(self, body: bytes, kind: str = "application/json") -> None:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(json.dumps({"object": "list", "data": [{"id": m, "object": "model"} for m in self.server.models]}).encode())

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
        self.server.record(raw)
        self.server.last_key = self.headers.get("Authorization")
        body = json.loads(raw or "{}")
        last = next((str(m.get("content")) for m in reversed(body.get("messages") or []) if m.get("role") == "user"), "")
        if HOLD in last and body.get("stream"):
            self.server.held.set()
            self.server.release.wait(60)
        message = {"role": "assistant", "content": f"answered by {self.server.label}"}
        if not body.get("stream"):
            return self._send(json.dumps({"id": "x", "object": "chat.completion", "choices": [
                {"index": 0, "message": message, "finish_reason": "stop"}]}).encode())
        chunk = {"id": "x", "object": "chat.completion.chunk", "model": body.get("model")}
        frames = [{**chunk, "choices": [{"index": 0, "delta": message, "finish_reason": None}]},
                  {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 9000, "completion_tokens": 5, "total_tokens": 9005}}]
        self._send(("".join(f"data: {json.dumps(f)}\n\n" for f in frames) + "data: [DONE]\n\n").encode(), "text/event-stream")

    def log_message(self, *args):
        pass


def _server(label, models, record):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.label, server.models, server.record = label, models, record
    server.held, server.release = threading.Event(), threading.Event()
    return server


class OwnServer:
    """The user's own multi-model server on this machine: no config entry, only the address he typed."""

    def __init__(self):
        self.bodies = []
        self._http = _server("own", ["m1", "m2"], self.bodies.append)
        self.held, self.release = self._http.held, self._http.release
        self.url = f"http://127.0.0.1:{self._http.server_port}/v1"
        threading.Thread(target=self._http.serve_forever, daemon=True).start()

    def answered(self, text: str) -> str:
        """The model of the first request that carried *text*."""
        return next((json.loads(b)["model"] for b in self.bodies if text in b), "")

    @property
    def last_key(self) -> str:
        return self._http.last_key.removeprefix("Bearer ")

    def close(self) -> None:
        self.release.set()
        self._http.shutdown()
        self._http.server_close()


class StandIns:
    """``custom_text()`` / ``local_text()``: everything each server was ever sent."""

    def __init__(self, hermes_home: Path):
        self.home, self._bodies, self._child = hermes_home, [], None
        self._log = hermes_home / "local-requests.log"
        self.custom = _server("custom", [REMOTE_MODEL], self._bodies.append)
        self.custom_url = f"http://127.0.0.1:{self.custom.server_port}/v1"
        threading.Thread(target=self.custom.serve_forever, daemon=True).start()
        (hermes_home / "models").mkdir(parents=True, exist_ok=True)
        for model in (SPARK, QWEN):
            (hermes_home / "models" / f"{model}.gguf").write_bytes(b"GGUF" + bytes(64))

    def config(self, main: str, *, confirm_tokens: int = 0, managed: bool = False) -> None:
        """Main model *main*, beside a ``providers.custom`` entry on the outside endpoint and an endpoint-free
        alias ``desk`` for a local model. *confirm_tokens*: the context size above which a switch asks first.
        *managed*: turns of a chat launched on a typed address run in a worker process."""
        model = {"llamacpp": {"provider": "llamacpp", "default": SPARK},
                 "custom": {"provider": "custom", "default": REMOTE_MODEL, "base_url": self.custom_url, "api_key": "remote-key"},
                 "custom by environment": {"provider": "custom", "default": REMOTE_MODEL},
                 "custom:custom": {"provider": "custom:custom", "default": REMOTE_MODEL}}[main]
        (self.home / "config.yaml").write_text(json.dumps({
            **({"gateway": {"multiplex_profiles": False, "managed_workers": True}} if managed else {}),
            "model": {**model, "context_length": 131072,
                      **({"switch_context_confirm_tokens": confirm_tokens} if confirm_tokens else {})},
            "model_aliases": {"desk": {"model": SPARK, "provider": "llamacpp"}},
            "providers": {"custom": {"base_url": self.custom_url, "api_key": "remote-key", "default_model": REMOTE_MODEL}},
            "agent": {"api_max_retries": 1}, "compression": {"enabled": False}, "nous": {"guest": False},
            "platform_toolsets": {"cli": []}, "auxiliary": {"title_generation": {"enabled": False}}}))

    def start_local(self) -> None:
        import subprocess

        import psutil
        ready = self.home / "local-port"
        ready.unlink(missing_ok=True)
        self._child = subprocess.Popen([sys.executable, __file__, str(self._log), str(ready)], stdin=subprocess.DEVNULL)
        deadline = time.monotonic() + 30
        while not ready.exists() or not ready.read_text():
            assert time.monotonic() < deadline and self._child.poll() is None, "the local stand-in did not start"
            time.sleep(0.05)
        proc, me = psutil.Process(self._child.pid), psutil.Process()
        state = self.home / "runtimes" / "llamacpp" / "server.json"
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(json.dumps({
            "base_url": f"http://127.0.0.1:{ready.read_text()}/v1", "api_key": "local-key", "pid": proc.pid,
            "create_time": proc.create_time(), "executable": proc.exe(), "owner_pid": me.pid,
            "owner_create_time": me.create_time()}))

    def stop_local(self) -> None:
        if self._child is not None:
            self._child.kill()
            self._child.wait(timeout=10)
            self._child = None

    def delete_models(self) -> None:
        for model in (self.home / "models").iterdir():
            model.unlink()

    def custom_text(self) -> str:
        return "\n".join(self._bodies)

    def local_text(self) -> str:
        return self._log.read_text() if self._log.exists() else ""

    def close(self) -> None:
        self.stop_local()
        self.custom.release.set()
        self.custom.shutdown()
        self.custom.server_close()


if __name__ == "__main__":
    log = Path(sys.argv[1])

    def _append(raw: str) -> None:
        with log.open("a") as f:
            f.write(raw + "\n")
    local = _server("local", [SPARK, QWEN], _append)
    Path(sys.argv[2]).write_text(str(local.server_port))
    local.serve_forever()
