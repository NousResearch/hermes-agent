"""Webapp SSH Test reaches the authenticated gateway without blocking the listener (#150863)."""
from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from hermes_cli import gateway_connections as store
from hermes_cli import gateway_connections_probe as probe
from hermes_cli import gateway_connections_reach as reach
from hermes_cli import gateway_connections_ssh as ssh
from hermes_cli import web_server


@pytest.fixture
def connection(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setattr("hermes_cli.machines_cmd.probe_ssh_machine", lambda entry: {
        "id": entry["id"], "label": entry["label"], "target": "ssh://fixture.example", "ok": True,
        "os": "Linux", "arch": "x86_64", "hostname": "fixture", "hermes_installed": True,
        "hermes_path": "/usr/bin/hermes", "hermes_status": "found",
    })
    return store.save_connection({"kind": "ssh", "label": "Fixture SSH", "host": "fixture.example",
                                  "user": "fixture", "remoteProfile": "research"})[0]


@pytest.fixture
def status_server():
    seen = []
    state = {"status": 200}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get("X-Hermes-Session-Token")))
            self.send_response(state["status"])
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"version": "fixture-version"}).encode())

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield SimpleNamespace(base_url=f"http://127.0.0.1:{server.server_port}",
                                  token="fixture-tunnel-token", seen=seen, state=state)
        finally:
            server.shutdown()
            thread.join(timeout=5)


@pytest.mark.asyncio
async def test_ssh_test_reaches_status_off_loop_and_preserves_selection(connection, status_server, monkeypatch):
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    before = store.read_registry()

    def ensure(entry):
        assert entry["remoteProfile"] == "research"
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5), "SSH startup blocked the Webapp event loop"
        return status_server

    monkeypatch.setattr(ssh, "ensure_tunnel", ensure)
    task = asyncio.create_task(probe.probe_connection(connection["id"]))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert (await probe.probe_connection("local"))["ok"] is True
    finally:
        release.set()
        result = await task
    assert result == {"ok": True, "baseUrl": status_server.base_url, "version": "fixture-version"}
    assert status_server.seen == [("/api/status", status_server.token)]
    assert status_server.token not in json.dumps(result)
    assert store.read_registry() == before


def test_a_tool_only_ssh_machine_is_refused_as_a_gateway(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    saved = store.save_connection({
        "kind": "ssh", "label": "Tools box", "host": "tools.example", "agentExec": True,
    })[0]
    annotated, matched = store.set_agent_tools_only(saved["id"], True, expected=saved)
    assert matched and annotated is not None
    saved = annotated

    with pytest.raises(store.ConnectionStoreError, match="agent tools only"):
        reach.resolve_target(saved["id"])
    with pytest.raises(ssh.SshReachError, match="agent tools only"):
        ssh.ensure_tunnel(store.find_connection(saved["id"]))


@pytest.mark.asyncio
async def test_webapp_test_probes_a_tool_only_ssh_host_without_a_gateway_tunnel(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    saved = store.save_connection({
        "kind": "ssh", "label": "Tools box", "host": "tools.example", "agentExec": True,
    })[0]
    annotated, matched = store.set_agent_tools_only(saved["id"], True, expected=saved)
    assert matched and annotated is not None
    saved = annotated

    async def inline(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    monkeypatch.setattr(probe, "run_in_threadpool", inline)
    monkeypatch.setattr("hermes_cli.machines_cmd.probe_ssh_machine", lambda entry: {
        "id": entry["id"], "label": entry["label"], "target": "ssh://tools.example", "ok": True,
        "os": "Linux", "arch": "x86_64", "hostname": "tools", "hermes_installed": False, "hermes_path": None,
        "hermes_status": "absent",
    })
    monkeypatch.setattr(ssh, "ensure_tunnel", lambda entry: pytest.fail("gateway tunnel must not open"))

    result = await probe.probe_connection(saved["id"])
    assert result["ok"] is True and result["baseUrl"] is None and result["version"] is None
    assert result["ssh"]["hermes_installed"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("pre_annotated", [False, True])
async def test_webapp_test_does_not_persist_or_trust_indeterminate_discovery(monkeypatch, tmp_path, pre_annotated):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    saved = store.save_connection({
        "kind": "ssh", "label": "Unknown box", "host": "unknown.example", "agentExec": True,
    })[0]
    if pre_annotated:
        updated, matched = store.set_agent_tools_only(saved["id"], True, expected=saved)
        assert matched and updated is not None
        saved = updated

    async def inline(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    monkeypatch.setattr(probe, "run_in_threadpool", inline)
    monkeypatch.setattr("hermes_cli.machines_cmd.probe_ssh_machine", lambda entry: {
        "id": entry["id"], "label": entry["label"], "target": "ssh://unknown.example", "ok": True,
        "os": "Linux", "arch": "x86_64", "hostname": "unknown", "hermes_installed": False,
        "hermes_path": None, "hermes_status": "indeterminate",
    })
    tunnel_calls = []

    def ensure_tunnel(entry):
        tunnel_calls.append(entry["id"])
        raise ssh.SshReachError("unreachable", "gateway tunnel probe failed")

    monkeypatch.setattr(ssh, "ensure_tunnel", ensure_tunnel)

    with pytest.raises(store.ConnectionStoreError if pre_annotated else ssh.SshReachError):
        await probe.probe_connection(saved["id"])
    row = store.find_connection(saved["id"])
    assert row is not None
    assert row.get("agentToolsOnly") is (True if pre_annotated else None)
    assert tunnel_calls == ([] if pre_annotated else [saved["id"]])


@pytest.mark.asyncio
async def test_webapp_probe_runs_annotation_write_off_the_event_loop(monkeypatch, tmp_path):
    import asyncio
    import threading

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    saved = store.save_connection({
        "kind": "ssh", "label": "Offload box", "host": "offload.example", "agentExec": True,
    })[0]
    monkeypatch.setattr("hermes_cli.machines_cmd.probe_ssh_machine", lambda entry: {
        "id": entry["id"], "label": entry["label"], "target": "ssh://offload.example", "ok": True,
        "os": "Linux", "arch": "x86_64", "hostname": "offload", "hermes_installed": False,
        "hermes_path": None, "hermes_status": "absent",
    })
    started = threading.Event()
    release = threading.Event()
    original = store.set_agent_tools_only

    def blocking_setter(*args, **kwargs):
        started.set()
        assert release.wait(2)
        return original(*args, **kwargs)

    monkeypatch.setattr(store, "set_agent_tools_only", blocking_setter)
    task = asyncio.create_task(probe.probe_connection(saved["id"]))
    for _ in range(200):
        if started.is_set():
            break
        await asyncio.sleep(0.01)
    assert started.is_set()
    # The event loop keeps running while the annotation writer is held.
    ticks = 0
    for _ in range(3):
        await asyncio.sleep(0)
        ticks += 1
    assert ticks == 3
    release.set()
    result = await asyncio.wait_for(task, 2)
    assert result["ok"] is True and result["baseUrl"] is None


@pytest.mark.parametrize("failure", ["auth-failed", "unreachable", "host-key-changed", "credential"])
def test_ssh_test_reports_reach_failures_and_keeps_the_webapp_gate(connection, status_server, monkeypatch, failure):
    for key in ("gateway_runner", "listener_public_url", "webapp_home"):
        monkeypatch.delattr(web_server.app.state, key, raising=False)
    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    monkeypatch.setattr(web_server.app.state, "ui_surface", "webapp", raising=False)
    attempts = []
    message = "SSH authentication failed. Load the key into ssh-agent and retry."

    def ensure(entry):
        attempts.append(entry["id"])
        if failure != "credential":
            raise ssh.SshReachError(failure, message)
        status_server.state["status"] = 401
        return status_server

    monkeypatch.setattr(ssh, "ensure_tunnel", ensure)
    client = TestClient(web_server.app, raise_server_exceptions=False)
    path = f"/api/gateway-connections/{connection['id']}/test"
    assert client.post(path).status_code == 401
    assert attempts == []
    client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    response = client.post(path)
    assert response.status_code == (400 if failure == "credential" else 502)
    assert ("refused the saved credential" if failure == "credential" else message) in response.text
    assert status_server.token not in response.text
    assert attempts == [connection["id"]]
    assert client.post("/api/gateway-connections/missing/test").status_code == 404
    monkeypatch.setattr(web_server.app.state, "ui_surface", "serve")
    assert client.post(path).status_code == 404
    assert attempts == [connection["id"]]
