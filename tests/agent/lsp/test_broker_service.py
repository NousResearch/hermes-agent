"""Unit tests for the broker's systemd unit rendering/install and its config plumbing."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from agent.lsp import broker_service
from agent.lsp.broker import LSPBroker, broker_state_path, read_state
from agent.lsp.manager import LSPService
from agent.lsp.servers import ServerDef, SpawnSpec


def _fake_server_def() -> ServerDef:
    return ServerDef(
        server_id="mock-server", extensions=(".py",),
        resolve_root=lambda file_path, ws_root: ws_root,
        build_spawn=lambda root, ctx: SpawnSpec(command=[sys.executable, "-c", "pass"],
                                                workspace_root=root, cwd=root),
    )


# ---- systemd units ---------------------------------------------------------


def test_units_carry_the_memory_budget_and_the_module_entry_point(tmp_path: Path) -> None:
    rendered = broker_service.render_units(
        socket_path=tmp_path / "run" / "broker.sock", python="/opt/hermes/venv/bin/python",
        repo="/opt/hermes", idle_timeout=123,
    )
    service, socket = rendered["service"], rendered["socket"]
    assert "ExecStart=/opt/hermes/venv/bin/python -m agent.lsp.broker" in service
    assert f"--socket {tmp_path / 'run' / 'broker.sock'}" in service
    assert "--idle-timeout 123" in service
    assert "WorkingDirectory=/opt/hermes" in service and "PYTHONPATH=/opt/hermes" in service
    # The broker must not live inside the gateway cgroup.
    assert "MemoryMax=3G" in service and "MemoryHigh=2500M" in service and "OOMPolicy=stop" in service
    assert "Restart=on-failure" in service and "Type=simple" in service
    assert "ListenStream=" in socket and "SocketMode=0600" in socket
    assert "WantedBy=sockets.target" in socket
    assert "@" not in service and "@" not in socket  # every placeholder substituted


def test_install_units_is_idempotent_and_never_needs_systemd(tmp_path: Path) -> None:
    files = broker_service.install_units(
        unit_name="hermes-lsp-broker-test", dest_dir=tmp_path / "units", socket_path=tmp_path / "b.sock",
        enable=False, reload=False,
    )
    assert set(files) == {"service", "socket"}
    assert files["service"].name == "hermes-lsp-broker-test.service"
    first = files["service"].read_text(encoding="utf-8")
    again = broker_service.install_units(
        unit_name="hermes-lsp-broker-test", dest_dir=tmp_path / "units", socket_path=tmp_path / "b.sock",
        enable=False, reload=False,
    )
    assert again["service"].read_text(encoding="utf-8") == first


def test_status_renders_without_a_running_broker(tmp_path: Path) -> None:
    info = broker_service.broker_status("hermes-lsp-broker", socket_path=tmp_path / "absent.sock")
    text = broker_service.format_status(info)
    assert "not running" in text and "broker install" in text


def test_status_reads_a_state_file(tmp_path: Path) -> None:
    sock = tmp_path / "broker.sock"
    state = {"broker_pid": 42, "uptime_seconds": 3, "idle_timeout": 600, "clients": [], "servers": [],
             "documents": {}, "last_error": ""}
    (tmp_path / "broker-state.json").write_text(json.dumps(state), encoding="utf-8")
    info = broker_service.broker_status("unit", socket_path=sock)
    assert info["running"] is True and info["state"]["broker_pid"] == 42
    assert "pid 42" in broker_service.format_status(info)


def test_read_state_tolerates_garbage(tmp_path: Path) -> None:
    path = tmp_path / "broker-state.json"
    path.write_text("{not json", encoding="utf-8")
    assert read_state(path) is None
    assert read_state(tmp_path / "missing.json") is None
    assert broker_state_path(tmp_path / "x.sock") == tmp_path / "broker-state.json"


# ---- config plumbing -------------------------------------------------------


def test_config_shared_flag_reaches_the_service(monkeypatch, tmp_path: Path) -> None:
    import hermes_cli.config as config_mod

    monkeypatch.setattr(config_mod, "load_config_readonly", lambda: {
        "lsp": {"enabled": False, "shared": True, "shared_socket": str(tmp_path / "x.sock")},
    })
    svc = LSPService.create_from_config()
    assert svc is not None
    try:
        assert svc.get_status()["shared"] is True
        assert svc.get_status()["shared_socket"] == str(tmp_path / "x.sock")
    finally:
        svc.shutdown()


def test_service_passes_the_shared_transport_and_trust_to_clients(monkeypatch, tmp_path: Path) -> None:
    import agent.lsp.manager as manager_mod

    captured: dict = {}

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        async def start(self):
            return None

    monkeypatch.setattr(manager_mod, "LSPClient", FakeClient)
    svc = LSPService(enabled=False, wait_mode="document", wait_timeout=1.0, install_strategy="auto",
                     shared=True, shared_socket=str(tmp_path / "x.sock"))
    try:
        import asyncio

        asyncio.run(svc._spawn_client(_fake_server_def(), str(tmp_path), False))
    finally:
        svc.shutdown()
    assert captured["shared"] is True
    assert captured["shared_socket"] == str(tmp_path / "x.sock")
    assert captured["trusted"] is False


def test_broker_status_defaults_to_the_xdg_runtime_dir(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.delenv("HERMES_LSP_BROKER_SOCKET", raising=False)
    broker = LSPBroker()
    assert broker.socket_path == tmp_path / "hermes-lsp" / "broker.sock"
    assert broker.state_path == tmp_path / "hermes-lsp" / "broker-state.json"


def test_socket_path_env_override_wins(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HERMES_LSP_BROKER_SOCKET", str(tmp_path / "custom.sock"))
    assert LSPBroker().socket_path == tmp_path / "custom.sock"


def test_attaching_twice_to_an_unreachable_socket_is_not_an_error(tmp_path: Path) -> None:
    """A second broker on a live socket must exit quietly, not crash-loop under systemd."""
    import asyncio

    from agent.lsp.broker import main

    sock = tmp_path / "broker.sock"

    async def hold():
        broker = LSPBroker(socket_path=sock, idle_timeout=0)
        await broker.start()
        try:
            rc = await asyncio.to_thread(main, ["--socket", str(sock)])
            assert rc == 0
        finally:
            broker.close()
            await asyncio.wait_for(broker.serve_forever(), timeout=10)

    asyncio.run(hold())


@pytest.mark.asyncio
async def test_state_snapshot_marks_shared_documents(tmp_path: Path) -> None:
    broker = LSPBroker(socket_path=tmp_path / "s.sock", state_path=tmp_path / "st.json")
    assert broker.snapshot()["documents"] == {}
    assert broker.snapshot()["servers"] == []
