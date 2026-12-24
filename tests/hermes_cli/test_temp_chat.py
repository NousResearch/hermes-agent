"""Run the public temporary-chat command against an owned loopback endpoint."""
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest


@pytest.fixture
def endpoint():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers, data))
            text = data["messages"][-1]["content"]
            if text == "redirect":
                self.send_response(307)
                self.send_header("Location", "/leak")
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            if text == "malformed":
                self.wfile.write(b"not-json-private-canary")
                return
            answer = "reply:" + text + "\x1b[2J"
            if text == "invisible":
                answer = "\u200b\u200d"
            self.wfile.write(json.dumps({"choices": [{"message": {"content": answer}}]}).encode())

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port, requests
        finally:
            server.shutdown()
            thread.join(timeout=5)


def _run(home, port, lines, *args):
    env = dict(os.environ, HOME=str(home), HERMES_HOME=str(home / "profile"),
               HTTP_PROXY="http://127.0.0.1:1", NO_PROXY="", OPENAI_API_KEY="not-for-local-use",
               PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8:surrogateescape")
    return subprocess.run(
        [sys.executable, "-m", "hermes_cli.main", "temp", "--port", str(port), "--model", "fixture", *args],
        cwd=Path(__file__).resolve().parents[2], env=env, input=lines, text=isinstance(lines, str),
        capture_output=True, timeout=30, check=False,
    )


def test_history_controls_and_restart(tmp_path, endpoint):
    port, calls = endpoint
    result = _run(tmp_path, port, "canary-71\nsecond\n/undo\n/once aside\nthird\n/status\n/clear\nclean\n/exit\nignored\n")
    assert result.returncode == 0, result.stderr
    assert "reply:canary-71" in result.stdout and "\x1b" not in result.stdout
    assert "[2J" not in result.stdout and not (tmp_path / "profile").exists()
    assert "2 turns" in result.stderr
    assert _run(tmp_path, port, "fresh\n").returncode == 0
    assert [[m["content"] for m in data["messages"]] for _, _, data in calls] == [
        ["canary-71"], ["canary-71", "reply:canary-71", "second"], ["aside"],
        ["canary-71", "reply:canary-71", "third"], ["clean"], ["fresh"],
    ]
    for path, headers, data in calls:
        assert path == "/v1/chat/completions" and "Authorization" not in headers
        assert set(data) == {"model", "messages", "stream"} and data["model"] == "fixture"
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert path.name != "state.db"
            assert b"canary-71" not in path.read_bytes()


def test_failed_turn_and_history_limit(tmp_path, endpoint):
    port, calls = endpoint
    result = _run(tmp_path, port, "first\nredirect\nnext\n/typo\nlast\n", "--keep", "1")
    assert result.returncode == 1 and "307" in result.stderr
    assert [path for path, _, _ in calls] == ["/v1/chat/completions"] * 4
    assert [m["content"] for m in calls[2][2]["messages"]] == ["first", "reply:first", "next"]
    assert [m["content"] for m in calls[3][2]["messages"]] == ["next", "reply:next", "last"]


def test_stateless_and_escaped_commands(tmp_path, endpoint):
    port, calls = endpoint
    result = _run(tmp_path, port, "//literal\nnext\n/status\n", "--keep", "0")
    assert result.returncode == 0 and "0 turns retained" in result.stderr
    assert [data["messages"] for _, _, data in calls] == [
        [{"role": "user", "content": "/literal"}], [{"role": "user", "content": "next"}],
    ]


def test_bad_reply_is_not_printed_or_replayed(tmp_path, endpoint):
    port, calls = endpoint
    result = _run(tmp_path, port, "malformed\nnext\n")
    assert result.returncode == 1 and "Invalid reply" in result.stderr
    assert "private-canary" not in result.stderr + result.stdout
    assert calls[1][2]["messages"] == [{"role": "user", "content": "next"}]


def test_hidden_does_not_read_pipes(tmp_path, endpoint):
    port, calls = endpoint
    result = _run(tmp_path, port, "private\n", "--hidden")
    assert result.returncode == 2 and "interactive terminal" in result.stderr and not calls


def test_invalid_limits_do_not_send(tmp_path, endpoint):
    port, calls = endpoint
    result = _run(tmp_path, port, "never sent\n", "--keep", "-1")
    assert result.returncode != 0 and not calls


def test_import_is_not_a_command(tmp_path):
    result = subprocess.run(
        [sys.executable, "-c", "import hermes_cli.main; print('imported')", "temp"],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=30, check=False,
        env=dict(os.environ, HOME=str(tmp_path), HERMES_HOME=str(tmp_path / "profile")),
    )
    assert result.returncode == 0 and "imported" in result.stdout, result.stderr


def test_invisible_reply_is_not_retained(tmp_path, endpoint):
    port, calls = endpoint
    result = _run(tmp_path, port, "invisible\n👨‍👩‍👧\n")
    assert result.returncode == 1 and "No text returned" in result.stderr
    assert calls[1][2]["messages"] == [{"role": "user", "content": "👨‍👩‍👧"}]
    assert result.stdout == "reply:👨‍👩‍👧\n"


def test_bad_input_is_not_transmitted(tmp_path, endpoint):
    port, calls = endpoint
    result = _run(tmp_path, port, b"sensitive\xff\n")
    assert result.returncode == 1 and not calls
    assert b"UTF-8" in result.stderr and b"Traceback" not in result.stderr
    assert b"sensitive" not in result.stdout + result.stderr


def test_oversize_request_is_not_sent_or_replayed(tmp_path, endpoint):
    port, calls = endpoint
    result = _run(tmp_path, port, "界" * 3_000_000 + "\nnext\n")
    assert result.returncode == 1 and "Request too large" in result.stderr
    assert [data["messages"] for _, _, data in calls] == [[{"role": "user", "content": "next"}]]


def test_once_accepts_tabs(tmp_path, endpoint):
    port, calls = endpoint
    result = _run(tmp_path, port, "first\n/once\taside\nlast\n")
    assert result.returncode == 0
    assert [[m["content"] for m in data["messages"]] for _, _, data in calls] == [
        ["first"], ["aside"], ["first", "reply:first", "last"],
    ]
