"""Regression tests for pre-load dashboard port guard, launchd plist hygiene, and host-identity auth/backoff."""

from __future__ import annotations

import json
import os
import plistlib
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from gateway import host_rendezvous as hr
from hermes_cli.dashboard_port_guard import (
    audit_launchd_plist_secrets,
    generate_dashboard_launchd_plist,
    preflight_dashboard_port,
)
from hermes_cli.web_server_lifecycle import PORT_IN_USE_EXIT_CODE


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _spawn_fake_hermes_dashboard(port: int, *, token: str = "tok-live") -> subprocess.Popen:
    """Spawn a real child process listening on *port* and answering /api/health + /api/host/identity."""
    code = (
        "import json, os, sys\n"
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        if self.path == '/api/health':\n"
        "            body = json.dumps({'ok': True, 'version': '0.99.0'}).encode()\n"
        "            self.send_response(200)\n"
        "        elif self.path == '/api/host/identity' and self.headers.get('X-Hermes-Token') == "
        f"{token!r}:\n"
        "            body = json.dumps({'ok': True, 'pid': os.getpid(), 'role': 'serve', 'servesSpa': True}).encode()\n"
        "            self.send_response(200)\n"
        "        else:\n"
        "            self.send_error(401)\n"
        "            return\n"
        "        self.send_header('Content-Type', 'application/json')\n"
        "        self.send_header('Content-Length', str(len(body)))\n"
        "        self.end_headers()\n"
        "        self.wfile.write(body)\n"
        "    def log_message(self, *a): pass\n"
        f"HTTPServer(('127.0.0.1', {port}), H).serve_forever()\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return proc
        except OSError:
            assert proc.poll() is None
            time.sleep(0.05)
    proc.kill()
    raise AssertionError("fake dashboard did not bind in time")


def test_preflight_terminates_verified_stale_hermes_dashboard_and_takes_over_port(tmp_path, monkeypatch):
    """Port held by a verified Hermes dashboard is cleanly reclaimed before heavy startup."""
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
    hr.reset_identity_probe_backoff()
    port = _free_port()
    old = _spawn_fake_hermes_dashboard(port, token="old-tok")
    try:
        ct = hr.process_create_time(old.pid)
        rec = hr.HostRecord(
            role=hr.ROLE_SERVE,
            pid=old.pid,
            create_time=ct,
            host="127.0.0.1",
            port=port,
            protocol_version=hr.HOST_PROTOCOL_VERSION,
            token_fingerprint=hr.token_fingerprint("old-tok"),
            profiles=("default",),
            updated_at="2026-12-15T00:00:00+00:00",
        )
        p = hr.record_path(hr.ROLE_SERVE)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec.to_json()), encoding="utf-8")
        hr.token_path(hr.ROLE_SERVE).write_text("old-tok", encoding="utf-8")

        preflight_dashboard_port("127.0.0.1", port, replace=True, term_grace_s=3.0)

        assert old.wait(timeout=5.0) is not None
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", port))
    finally:
        hr.reset_identity_probe_backoff()
        if old.poll() is None:
            old.kill()
            old.wait(timeout=3.0)


def test_preflight_refuses_when_record_pid_does_not_hold_listener_socket(tmp_path, monkeypatch):
    """If a stale record points to another PID that does NOT hold the listening socket, NEVER signal it."""
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as foreign:
            foreign.bind(("127.0.0.1", 0))
            foreign.listen(1)
            port = int(foreign.getsockname()[1])

            rec = hr.HostRecord(
                role=hr.ROLE_SERVE,
                pid=bystander.pid,
                create_time=hr.process_create_time(bystander.pid),
                host="127.0.0.1",
                port=port,
                protocol_version=hr.HOST_PROTOCOL_VERSION,
                token_fingerprint="old",
                profiles=("default",),
                updated_at="2026-12-15T00:00:00+00:00",
            )
            p = hr.record_path(hr.ROLE_SERVE)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(rec.to_json()), encoding="utf-8")

            with pytest.raises(SystemExit) as exc:
                preflight_dashboard_port("127.0.0.1", port, replace=True)

            assert exc.value.code == PORT_IN_USE_EXIT_CODE
            assert bystander.poll() is None, "bystander PID not holding the port must never be signaled"
    finally:
        bystander.kill()
        bystander.wait(timeout=3.0)


def test_dashboard_launchd_plist_enforces_throttle_and_blocks_secrets(tmp_path):
    """Generated dashboard plist enforces ThrottleInterval >= 30, SuccessfulExit=false, and no secrets."""
    xml_text = generate_dashboard_launchd_plist(
        program_arguments=["/usr/local/bin/hermes", "dashboard", "--no-open", "--port", "9119"],
        working_directory=tmp_path,
        stdout_log=tmp_path / "out.log",
        stderr_log=tmp_path / "err.log",
        throttle_interval=10,
    )
    parsed = plistlib.loads(xml_text.encode("utf-8"))
    assert parsed["ThrottleInterval"] == 30
    assert parsed["KeepAlive"] == {"SuccessfulExit": False}
    assert parsed["EnvironmentVariables"]["HERMES_SUPERVISED_CHILD"] == "1"
    assert audit_launchd_plist_secrets(xml_text.encode("utf-8")) == []

    with pytest.raises(ValueError, match="Refusing to embed secret"):
        generate_dashboard_launchd_plist(
            program_arguments=["/usr/local/bin/hermes", "dashboard"],
            working_directory=tmp_path,
            stdout_log=tmp_path / "out.log",
            stderr_log=tmp_path / "err.log",
            extra_env={"DASHBOARD_SECRET": "plaintext-oops"},
        )

    with pytest.raises(ValueError, match="Refusing to embed secret"):
        generate_dashboard_launchd_plist(
            program_arguments=["/usr/local/bin/hermes", "dashboard", "--api-key=secret123"],
            working_directory=tmp_path,
            stdout_log=tmp_path / "out.log",
            stderr_log=tmp_path / "err.log",
        )

    bad_plist = plistlib.dumps(
        {
            "EnvironmentVariables": {"PATH": "/usr/bin", "PROXY_SECRET": "x"},
            "ProgramArguments": ["/bin/srv", "--token=abc"],
        }
    )
    assert audit_launchd_plist_secrets(bad_plist) == ["PROXY_SECRET", "argv:--token"]


def test_probe_owner_persists_401_backoff_across_process_restarts_and_recovers_on_rotation(tmp_path, monkeypatch):
    """Item E: 401 backoff persists on disk across CLI/launchd restarts and recovers on token rotation."""
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
    hr.reset_identity_probe_backoff()

    expected_token = {"value": "fresh-token-2"}
    hits: list[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            tok = self.headers.get("X-Hermes-Token", "")
            hits.append(tok)
            if self.path == hr.HOST_IDENTITY_PATH and tok == expected_token["value"]:
                body = json.dumps({"ok": True, "pid": os.getpid(), "role": hr.ROLE_SERVE, "servesSpa": True}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = json.dumps({"error": "session_expired", "reason": "invalid_or_expired_session"}).encode()
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        rec = hr.HostRecord(
            role=hr.ROLE_SERVE,
            pid=os.getpid(),
            create_time=hr.process_create_time(),
            host="127.0.0.1",
            port=server.server_port,
            protocol_version=hr.HOST_PROTOCOL_VERSION,
            token_fingerprint="",
            profiles=("default",),
            updated_at="2026-12-15T00:00:00+00:00",
        )
        hr.token_path(hr.ROLE_SERVE).parent.mkdir(parents=True, exist_ok=True)
        hr.token_path(hr.ROLE_SERVE).write_text("stale-token-1", encoding="utf-8")

        # 1) First 401 records persisted backoff.
        assert hr.probe_owner(rec, timeout=2.0) is None
        assert len(hits) == 1

        # 2) Simulate a brand-new launchd CLI process by clearing in-memory state: disk backoff still blocks!
        hr._identity_401_state.clear()
        assert hr.probe_owner(rec, timeout=2.0) is None
        assert len(hits) == 1, "persisted 401 backoff must suppress immediate re-poll across process restarts"

        # 3) Once token rotates, the new credential immediately succeeds and clears backoff.
        hr.token_path(hr.ROLE_SERVE).write_text("fresh-token-2", encoding="utf-8")
        identity = hr.probe_owner(rec, timeout=2.0)
        assert identity is not None
        assert identity["pid"] == os.getpid()
    finally:
        hr.reset_identity_probe_backoff()
        server.shutdown()
        server.server_close()


def test_gated_auth_middleware_allows_host_identity_only_with_live_session_token(monkeypatch):
    """Item E server-side: auth-gated dashboard accepts local host-serve token ONLY on /api/host/identity."""
    from fastapi.testclient import TestClient
    from hermes_cli import web_server

    monkeypatch.setattr(web_server.app.state, "auth_required", True, raising=False)
    monkeypatch.setattr(web_server.app.state, "bound_host", "127.0.0.1", raising=False)
    monkeypatch.setattr(web_server.app.state, "trusted_public_hosts", frozenset(), raising=False)
    monkeypatch.setattr(web_server, "_SESSION_TOKEN", "live-host-token-xyz")

    client = TestClient(web_server.app, base_url="http://127.0.0.1", raise_server_exceptions=False)

    ok_resp = client.get("/api/host/identity", headers={"X-Hermes-Token": "live-host-token-xyz"})
    assert ok_resp.status_code == 200
    assert ok_resp.json()["pid"] == os.getpid()

    bad_resp = client.get("/api/host/identity", headers={"Authorization": "Bearer wrong-token"})
    assert bad_resp.status_code == 401

    # Non-ASCII raw Latin-1 header bytes arriving via ASGI must cleanly return False (401), never TypeError (500).
    from starlette.requests import Request
    from hermes_cli.dashboard_auth.middleware import _is_host_identity_token_request

    raw_scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/host/identity",
        "headers": [(b"x-hermes-token", b"tok-\xe4\xf6\xfc")],
        "client": ("127.0.0.1", 55555),
        "app": web_server.app,
    }
    assert _is_host_identity_token_request(Request(raw_scope)) is False

    # Same host-rendezvous token MUST NOT bypass auth on unrelated gated endpoints.
    other_resp = client.get("/api/sessions?limit=1", headers={"X-Hermes-Token": "live-host-token-xyz"})
    assert other_resp.status_code == 401
