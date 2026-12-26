"""``--output-schema``: a one-shot run's final answer is validated against a local JSON Schema.

A pipeline reading ``hermes -z`` / ``chat -q --format stream-json`` must never get a near-miss with
exit 0: a schema-shaped answer is printed (and carried as ``structured_output``); a mismatch after
one corrective turn is a typed failure with a nonzero exit. A bad schema stops before any model call.
"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import pytest

from tests.gateway.test_normal_runtime_boot import control
from tests.fixtures.child_env import hermes_child_env

_SCHEMA = {"type": "object", "required": ["verdict", "score"],
           "properties": {"verdict": {"type": "string"}, "score": {"type": "integer"}}}


@pytest.mark.parametrize(("content", "expected"), [
    ("null", "must hold a JSON Schema object"),
    (json.dumps({"$ref": "https://example.invalid/s.json"}), "remote references are never fetched"),
    (json.dumps({"properties": {"a": {"$dynamicRef": "https://example.invalid/a"}}}), "remote references"),
    ("{not json", "is not valid JSON"),
    (b"\xff\xfe{\x00}\x00", "cannot read --output-schema"),
], ids=["null", "remote-ref", "remote-dynamic-ref", "bad-json", "utf16"])
def test_unusable_schema_is_refused(tmp_path, content, expected):
    from hermes_cli.oneshot import load_output_schema

    path = tmp_path / "schema.json"
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    schema, error = load_output_schema(str(path))
    assert schema is None and expected in error
    local = {**_SCHEMA, "properties": {"verdict": {"$ref": "#/$defs/v"}}, "$defs": {"v": {"type": "string"}}}
    path.write_text(json.dumps(local), encoding="utf-8-sig")
    assert load_output_schema(str(path)) == (local, None)


class _Model(BaseHTTPRequestHandler):
    """First turn: prose around JSON missing ``score``. Corrective turn: ``server.retry_reply``."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        user = [m.get("content") for m in body.get("messages", []) if m["role"] == "user"]
        if user:
            self.server.requests.append(user)
        retry = "rejected by the output contract" in str(user[-1] if user else "")
        text = self.server.retry_reply if retry else 'Looks fine overall. {"verdict": "ok"}'
        message, kind = {"role": "assistant", "content": text}, "application/json"
        payload = json.dumps({"id": "local", "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                              "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}).encode()
        if body.get("stream"):
            chunk = {"id": "local", "choices": [{"index": 0, "delta": message, "finish_reason": "stop"}]}
            payload, kind = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode(), "text/event-stream"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.mark.platforms("linux")
def test_final_answer_is_validated_end_to_end(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user, work = tmp_path / "state", tmp_path / "user", tmp_path / "work"
    for path in (user, work):
        path.mkdir()
    home.mkdir(mode=0o700)
    peer = ThreadingHTTPServer(("127.0.0.1", 0), _Model)
    peer.requests, peer.retry_reply = [], '{"verdict": "ok", "score": 3}'
    threading.Thread(target=peer.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{peer.server_port}/v1"
    (home / "config.yaml").write_text(json.dumps({
        "gateway": {"multiplex_profiles": False},
        "model": {"provider": "custom", "default": "schema-model", "base_url": url},
        "auxiliary": {"title_generation": {"enabled": False}}}))
    (work / "schema.json").write_text(json.dumps(_SCHEMA))
    (work / "null.json").write_text("null")
    env = hermes_child_env(("PATH", "LANG", "TZ"))
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               PYTHONUNBUFFERED="1", OPENAI_API_KEY="loopback-only", OPENAI_BASE_URL=url)

    def hermes(*args):
        return subprocess.run([sys.executable, "-m", "hermes_cli.main", *args], cwd=work, env=env,
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, check=False)

    with (home / "gw.log").open("w") as log:
        daemon = subprocess.Popen([sys.executable, "-m", "gateway.run"], cwd=root, env=env,
                                  stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline, desc = time.monotonic() + 60, {}
            while daemon.poll() is None and time.monotonic() < deadline and desc.get("state") != "ready":
                try:
                    desc = control(home, "identify")
                except (OSError, ValueError):
                    time.sleep(.1)
            assert desc.get("state") == "ready", (home / "gw.log").read_text()

            # A null schema is refused before any turn: it must never silently disable validation.
            refused = hermes("-z", "review", "--output-schema", "null.json")
            assert refused.returncode == 2 and refused.stdout == "" and not peer.requests, refused

            # Prose + incomplete JSON gets one corrective turn; stdout is exactly the valid payload.
            fixed = hermes("-z", "review", "--output-schema", "schema.json")
            assert fixed.returncode == 0, fixed
            assert json.loads(fixed.stdout) == {"verdict": "ok", "score": 3}
            assert len(peer.requests) == 2

            # Still invalid: every JSONL line parses, yet the run fails with a typed, nonzero result.
            peer.retry_reply = 'Sure! {"verdict": "ok"}'
            streamed = hermes("chat", "-q", "review", "--format", "stream-json", "--output-schema", "schema.json")
            events = [json.loads(line) for line in streamed.stdout.splitlines()]
            result = events[-1]
            assert result["type"] == "result" and streamed.returncode == result["exit_code"] != 0, streamed
            assert result["error_type"] == "output_schema_mismatch"
            assert any("score" in error for error in result["schema_errors"])
            assert "structured_output" not in result

            quiet = hermes("-z", "review", "--output-schema", "schema.json")
            assert quiet.returncode != 0 and quiet.stdout == "", quiet
            assert "does not match --output-schema" in quiet.stderr
        finally:
            if daemon.poll() is None:
                daemon.send_signal(signal.SIGINT)
                try:
                    daemon.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    daemon.kill()
                    daemon.wait(timeout=5)
            peer.shutdown()
            peer.server_close()
