"""Occupied ports and refused identities through real, independent CLI processes."""

import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway import host_rendezvous as hr

_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
    home = tmp_path / "hermes"
    dist = tmp_path / "dist"
    home.mkdir()
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><title>Test dashboard</title>", encoding="utf-8")
    return dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path), HERMES_HOME=str(home),
                HERMES_WEB_DIST=str(dist))


def _cli(env, command, port):
    return subprocess.run(
        [sys.executable, "-X", "importtime", "-m", "hermes_cli.main", command,
         "--host", "127.0.0.1", "--port", str(port), "--no-open"],
        cwd=_ROOT, env=env, capture_output=True, text=True, timeout=60, check=False,
    )


def _assert_refused(result, port):
    assert result.returncode == 75, result.stdout + result.stderr[-3000:]
    assert f"BACKEND_PORT_IN_USE port={port}" in result.stdout.splitlines()
    assert f"Port {port} on 127.0.0.1 is already in use" in result.stdout + result.stderr


@pytest.mark.parametrize("command", ["dashboard", "serve"])
def test_occupied_port_refuses_before_importing_web_server(cli_env, command):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        result = _cli(cli_env, command, port)
        with socket.create_connection(("127.0.0.1", port), timeout=2):
            pass  # The guard leaves the existing listener alone.

    _assert_refused(result, port)
    web_imports = [line for line in result.stderr.splitlines() if line.endswith(" hermes_cli.web_server")]
    assert not web_imports, f"occupied port loaded web_server: {web_imports}"
    assert result.stdout.splitlines()[0] == f"BACKEND_PORT_IN_USE port={port}"


def test_supervised_port_refusal_paces_restarts(cli_env):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        start = time.monotonic()
        result = _cli(dict(cli_env, HERMES_SUPERVISED_CHILD="1"), "serve", port)

    _assert_refused(result, port)
    elapsed = time.monotonic() - start
    assert elapsed >= 30, f"supervised retry allowed after {elapsed:.2f}s"


@pytest.fixture
def identity_server():
    seen = []
    state = SimpleNamespace(accepted_token="rotated-fixture")

    class IdentityHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != hr.HOST_IDENTITY_PATH:
                self.send_error(404)
                return
            accepted = self.headers.get("X-Hermes-Token") == state.accepted_token
            seen.append(200 if accepted else 401)
            if not accepted:
                self.send_error(401)
                return
            body = json.dumps({"pid": os.getpid(), "role": hr.ROLE_SERVE, "servesSpa": True}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), IdentityHandler) as server:
        state.port = server.server_port
        state.seen = seen
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield state
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_identity_401_backs_off_across_cli_processes_and_recovers_on_rotation(cli_env, identity_server):
    port, seen = identity_server.port, identity_server.seen
    assert hr.publish_record(hr.ROLE_SERVE, host="127.0.0.1", port=port, token="expired-fixture")
    _assert_refused(_cli(cli_env, "serve", port), port)
    _assert_refused(_cli(cli_env, "serve", port), port)
    assert seen == [401], f"identity HTTP responses after two fresh CLI launches: {seen}"

    assert hr.publish_record(hr.ROLE_SERVE, host="127.0.0.1", port=port, token="rotated-fixture")
    result = _cli(cli_env, "serve", port)
    assert result.returncode == 0, result.stdout + result.stderr[-3000:]
    assert f"already running on this host: PID {os.getpid()}, port {port}" in result.stdout
    assert seen == [401, 200]


def test_identity_retries_after_the_bounded_cooldown_without_rotation(cli_env, identity_server, monkeypatch):
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(hr, "time", SimpleNamespace(monotonic=lambda: clock.now), raising=False)
    record = hr.publish_record(hr.ROLE_SERVE, host="127.0.0.1", port=identity_server.port, token="same-fixture")
    assert record is not None

    assert hr.probe_owner(record) is None  # First 401 starts a 30s cooldown.
    for cooldown in (30, 60, 120, 120):
        count = len(identity_server.seen)
        clock.now += cooldown - 1
        assert hr.probe_owner(record) is None
        assert len(identity_server.seen) == count
        clock.now += 1
        assert hr.probe_owner(record) is None
        assert len(identity_server.seen) == count + 1

    identity_server.accepted_token = "same-fixture"
    clock.now += 120
    identity = hr.probe_owner(record)
    assert identity is not None and identity["pid"] == os.getpid()
    # A successful identity clears the old 401 streak.
    identity_server.accepted_token = "none-fixture"
    assert hr.probe_owner(record) is None
    clock.now += 30
    assert hr.probe_owner(record) is None
    assert identity_server.seen == [401] * 5 + [200, 401, 401]
