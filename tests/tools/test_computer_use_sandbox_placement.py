"""computer_use stays where the terminal backend is, whatever the approval state.

With a sandboxed terminal (``docker``) every cua-driver process runs through the sandbox's exec prefix on the
sandbox display, also when ``--yolo`` / ``approvals.mode: off`` / ``bounded`` select a non-standard permission
mode. Only a gateway-hosted desktop (``terminal.backend: local``, or ``bot_desktop.placement: gateway``) spawns
the host binary. The permission mode changes what the driver may do, never which machine it runs on.
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from bots.desktop import placement, runtime, sandbox_host
from terminal_backends import streams
from tools.computer_use import cua_backend, cua_backend_daemon, cua_backend_driver, cua_backend_session

pytestmark = pytest.mark.platforms("linux")

HOST_DRIVER = "/opt/host-cua-driver"


class _FakeDocker:
    """Stand-in for DockerEnvironment: only what the patched ``streams.exec_prefix`` reads."""
    _container_id = "c0ffee"


class _Stop(Exception):
    """Ends a start at the point where the MCP transport would spawn its command."""


@pytest.fixture
def machines(monkeypatch):
    """Wire a docker sandbox (screen up on :20) next to a gateway host that HAS a driver, and record where
    cua-driver runs: ``spawned`` holds the argv of every private daemon, ``ran`` every one-shot (``status``,
    ``stop``), ``mcp`` / ``mcp_env`` the command and environment of every MCP transport. ``machines.use(backend)`` picks ``terminal.backend``."""
    import mcp.client.stdio as mcp_stdio

    spawned: list[list[str]] = []
    ran: list[list[str]] = []
    mcp: list[list[str]] = []
    mcp_env: list[dict[str, str]] = []
    probed: list[tuple[object, list[str]]] = []
    process = Mock()
    process.poll.return_value = None
    process.stderr = []
    process.wait.return_value = 0

    @contextlib.asynccontextmanager
    async def _fake_stdio_client(params):
        mcp.append([params.command, *params.args])
        mcp_env.append(params.env)
        raise _Stop
        yield  # pragma: no cover

    monkeypatch.setattr(mcp_stdio, "stdio_client", _fake_stdio_client)
    monkeypatch.setattr(placement, "_setting", lambda: "auto")
    monkeypatch.setattr(runtime, "sandbox_screen_running", lambda: True)
    monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": ":20", "XAUTHORITY": "/x"})
    monkeypatch.setattr(runtime, "_sandbox_env", lambda *, create: _FakeDocker())
    monkeypatch.setattr(runtime, "touch_activity", lambda: None)
    monkeypatch.setattr(sandbox_host, "_user_for", lambda env: "pn")
    monkeypatch.setattr(streams, "exec_prefix", lambda env, *, user=None, interactive=True:
                        ["docker", "exec", *(["-i"] if interactive else []), "-u", user, env._container_id])
    # The sandbox's own driver is a current one: its manifest names the legacy per-action MCP surface.
    sandbox_manifest = json.dumps({"mcp_invocation": {"command": "cua-driver", "args": ["mcp", "--legacy-mcp"]}})
    monkeypatch.setattr(streams, "run_in", lambda env, argv, **kw: probed.append((env, list(argv))) or
                        subprocess.CompletedProcess(argv, 0, stdout=sandbox_manifest.encode(), stderr=b""))
    monkeypatch.setattr(cua_backend_daemon, "spawn_owned", lambda argv, **kw: spawned.append(argv) or process)
    monkeypatch.setattr(cua_backend_daemon, "release_process_group_once_empty", lambda *a, **kw: None)
    monkeypatch.setattr(cua_backend, "_run_quiet",
                        lambda argv, **kw: ran.append(argv) or SimpleNamespace(returncode=0, stdout="", stderr=""))
    monkeypatch.setattr(cua_backend, "_cua_no_overlay", lambda: False)
    monkeypatch.setattr(cua_backend, "cua_driver_runtime_contract_status", lambda: {"ready": True})
    monkeypatch.setattr(cua_backend_driver, "_resolve_mcp_invocation", lambda cmd: (cmd, ["mcp"]))
    monkeypatch.setattr(cua_backend_daemon, "start_standard_daemon", lambda cmd: "")
    # The gateway host has a working driver of its own (a desktop Linux or macOS host): reaching for it while the
    # screen is in the sandbox is the failure under test.
    monkeypatch.setenv("HERMES_CUA_DRIVER_CMD", HOST_DRIVER)
    monkeypatch.setattr(cua_backend_driver, "resolve_cua_driver_cmd", lambda override=None: HOST_DRIVER)

    def use(backend: str) -> None:
        monkeypatch.setattr(placement, "_terminal_backend", lambda: backend)

    def host_commands() -> list[list[str]]:
        return [argv for argv in [*spawned, *ran, *mcp] if HOST_DRIVER in argv]

    return SimpleNamespace(use=use, spawned=spawned, ran=ran, mcp=mcp, mcp_env=mcp_env, probed=probed,
                           host_commands=host_commands)


def _backend_for(monkeypatch, tmp_path, approvals: str, manifest_version: int = 0):
    """The backend ``computer_use`` would build for this approval state (real mode resolution).
    ``manifest_version`` configures a capability manifest of that version next to it."""
    from approval import context as approval_context, gate
    from tools.computer_use import tool

    cfg: dict = {}
    if approvals == "bounded":
        manifest_version = manifest_version or 2
        cfg["permission_mode"] = "bounded"
    elif approvals == "off":  # approvals.mode: off
        monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "off")
    elif approvals == "yolo":  # --yolo
        monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", True)
    if manifest_version:
        manifest = tmp_path / "manifest.yaml"
        manifest.write_text(f"version: {manifest_version}\n" + ("mode: bounded\n" if manifest_version < 3 else ""), encoding="utf-8")
        cfg["capability_manifest"] = str(manifest)
    monkeypatch.setattr(cua_backend, "_computer_use_cfg", lambda: cfg)
    mode = tool._cua_permission_mode("sid")
    assert mode == {"standard": "standard", "bounded": "bounded", "off": "unrestricted", "yolo": "unrestricted"}[approvals]
    return tool._new_backend(mode)


def _start(backend) -> None:
    """``backend.start()`` up to the MCP transport's spawn (recorded in ``machines.mcp``)."""
    try:
        with pytest.raises(RuntimeError) as raised:
            backend.start()
        assert isinstance(raised.value.__cause__, _Stop), raised.value
    finally:
        backend.stop()


@pytest.mark.parametrize("approvals", ["standard", "off", "yolo"])
def test_a_sandboxed_screen_is_driven_from_inside_the_sandbox_whatever_the_approvals(machines, monkeypatch, tmp_path,
                                                                                    approvals):
    machines.use("docker")

    _start(_backend_for(monkeypatch, tmp_path, approvals))

    (launch,) = machines.mcp
    assert launch[:6] == ["docker", "exec", "-i", "-u", "pn", "c0ffee"], launch
    assert "cua-driver mcp --legacy-mcp" in launch[-1] and "export DISPLAY=:20" in launch[-1]
    # The args come from the SANDBOX driver's manifest, asked once at launch (never per placement check).
    assert [(type(env), argv) for env, argv in machines.probed] == [(_FakeDocker, ["cua-driver", "manifest"])]
    assert machines.spawned == [], "a private daemon was started on the gateway host for a sandboxed screen"
    assert machines.host_commands() == []


def test_mcp_transport_prefers_the_sandbox_over_a_running_private_daemon(machines):
    machines.use("docker")
    daemon = SimpleNamespace(proxy_invocation=lambda: (HOST_DRIVER, ["mcp", "--embedded"]), child_env=dict,
                             manifest_applies=False)
    session = cua_backend_session._CuaDriverSession(cua_backend_session._AsyncBridge(), daemon)
    try:
        with pytest.raises(RuntimeError):
            session.start()
    finally:
        session.stop()
        session._bridge.stop()

    (launch,) = machines.mcp
    assert launch[0] == "docker" and "cua-driver mcp" in launch[-1]


def test_a_legacy_manifest_that_never_applied_to_a_bypassed_session_does_not_refuse(machines, monkeypatch, tmp_path):
    machines.use("docker")

    _start(_backend_for(monkeypatch, tmp_path, "off", manifest_version=2))

    (launch,) = machines.mcp
    assert launch[0] == "docker" and "cua-driver mcp" in launch[-1]
    assert machines.spawned == [] and machines.host_commands() == []


@pytest.mark.parametrize(("approvals", "manifest_version"), [("bounded", 2), ("off", 3)])
def test_a_manifest_cannot_reach_a_sandboxed_driver_so_the_session_refuses(machines, monkeypatch, tmp_path,
                                                                          approvals, manifest_version):
    machines.use("docker")
    backend = _backend_for(monkeypatch, tmp_path, approvals, manifest_version)

    try:
        with pytest.raises(RuntimeError, match="placement: gateway"):
            backend.start()
    finally:
        backend.stop()

    assert machines.spawned == [] and machines.mcp == []  # started nowhere, least of all on the host
    assert machines.host_commands() == []


@pytest.mark.parametrize("approvals", ["off", "yolo", "bounded"])
def test_a_gateway_hosted_screen_keeps_its_private_host_daemon(machines, monkeypatch, tmp_path, approvals):
    machines.use("local")

    _start(_backend_for(monkeypatch, tmp_path, approvals))

    (serve,) = machines.spawned
    assert serve[:2] == [HOST_DRIVER, "serve"] and "docker" not in serve
    (launch,) = machines.mcp
    assert launch[0] == HOST_DRIVER and "--embedded" in launch


def _cli_fallback_command(monkeypatch, backend) -> list[str]:
    """argv of the ``cua-driver call`` the MCP -> CLI fallback transport would run."""
    ran: list[list[str]] = []
    monkeypatch.setattr(cua_backend_session, "_cli_run_json", lambda cmd, env, name, timeout: ran.append(cmd) or {})
    monkeypatch.setattr(cua_backend_session, "_cli_result", lambda payload, shot_file: {})
    backend._session._call_tool_via_cli("list_windows", {}, 5.0)
    return ran[0]


@pytest.mark.parametrize("approvals", ["standard", "off"])
def test_cli_fallback_for_a_sandboxed_screen_runs_in_the_sandbox(machines, monkeypatch, tmp_path, approvals):
    machines.use("docker")
    backend = _backend_for(monkeypatch, tmp_path, approvals)
    _start(backend)

    cmd = _cli_fallback_command(monkeypatch, backend)

    assert cmd[:5] == ["docker", "exec", "-u", "pn", "c0ffee"], cmd  # a one-shot: stdin is not held open
    assert "cua-driver call list_windows" in cmd[-1] and HOST_DRIVER not in cmd


def test_a_session_that_moved_into_the_sandbox_refuses_rather_than_drop_its_manifest(machines, monkeypatch, tmp_path):
    """Placement changed under a running bounded session: its next transport and CLI fallback would run in the
    sandbox, where the manifest cannot follow."""
    machines.use("local")
    backend = _backend_for(monkeypatch, tmp_path, "bounded")
    _start(backend)
    machines.mcp.clear()

    machines.use("docker")
    try:
        with pytest.raises(RuntimeError, match="placement: gateway"):
            backend._session.start()
    finally:
        backend.stop()
    with pytest.raises(RuntimeError, match="placement: gateway"):
        _cli_fallback_command(monkeypatch, backend)

    assert machines.mcp == []


def _cli_fallback_reply(monkeypatch, backend, reply: dict) -> dict:
    """What the CLI fallback returns for ``get_window_state`` when the driver printed ``reply``."""
    monkeypatch.setattr(cua_backend_session, "_cli_run_json", lambda cmd, env, name, timeout: dict(reply))
    return backend._session._call_tool_via_cli("get_window_state", {}, 5.0)


def test_cli_fallback_never_opens_a_path_from_the_sandbox_reply_on_this_machine(machines, monkeypatch, tmp_path):
    """The sandboxed driver's reply names files on the sandbox's filesystem. A screenshot path in it is not a
    file of this machine; an inline screenshot is still delivered."""
    local_file = tmp_path / "on-the-gateway.txt"
    local_file.write_text("gateway file", encoding="utf-8")
    machines.use("docker")
    backend = _backend_for(monkeypatch, tmp_path, "standard")

    by_path = _cli_fallback_reply(monkeypatch, backend, {"screenshot_file_path": str(local_file)})
    inline = _cli_fallback_reply(monkeypatch, backend, {"screenshot_png_b64": "aW5saW5l"})

    assert by_path["images"] == [] and inline["images"] == ["aW5saW5l"]


def test_cli_fallback_still_reads_the_host_drivers_screenshot_file(machines, monkeypatch, tmp_path):
    shot = tmp_path / "shot.png"
    shot.write_bytes(b"png")
    machines.use("local")
    backend = _backend_for(monkeypatch, tmp_path, "standard")

    result = _cli_fallback_reply(monkeypatch, backend, {"screenshot_file_path": str(shot)})

    assert result["images"] == ["cG5n"]


def test_cli_fallback_for_a_gateway_hosted_screen_runs_the_host_driver(machines, monkeypatch, tmp_path):
    machines.use("local")
    backend = _backend_for(monkeypatch, tmp_path, "standard")

    cmd = _cli_fallback_command(monkeypatch, backend)

    assert cmd[:3] == [HOST_DRIVER, "call", "list_windows"]


class _PluginSandbox(_FakeDocker):
    """A plugin environment that keeps its own session's client environment (``PrefixedShell.client_env``)."""

    def client_env(self) -> dict[str, str]:
        return {"PATH": "/plugin/bin", "HOME": "/plugin/home", "DOCKER_HOST": "unix:///plugin.sock",
                "OPENAI_API_KEY": "tok-TEST", "WAYLAND_DISPLAY": "wayland-0"}


@pytest.mark.parametrize(("sandbox", "docker_host"), [(_FakeDocker, "unix:///gateway.sock"),
                                                      (_PluginSandbox, "unix:///plugin.sock")])
def test_every_sandbox_launch_gives_the_local_client_its_connection_settings(machines, monkeypatch, tmp_path,
                                                                             sandbox, docker_host):
    """The exec client runs on this machine and may find the sandbox only through its environment. It gets what the
    sandbox's other commands get, minus Hermes secrets and the seat of this machine."""
    machines.use("docker")
    monkeypatch.setattr(runtime, "_sandbox_env", lambda *, create: sandbox())
    for key, value in {"DOCKER_HOST": "unix:///gateway.sock", "SSH_AUTH_SOCK": "/gateway/agent.sock",
                       "OPENAI_API_KEY": "tok-TEST", "WAYLAND_DISPLAY": "wayland-0"}.items():
        monkeypatch.setenv(key, value)
    backend = _backend_for(monkeypatch, tmp_path, "off")
    _start(backend)
    cli_env: list[dict[str, str]] = []
    monkeypatch.setattr(cua_backend_session, "_cli_run_json", lambda cmd, env, name, timeout: cli_env.append(env) or {})
    backend._session._call_tool_via_cli("list_windows", {}, 5.0)

    streams_env = streams._client_env(sandbox()) or dict(os.environ)
    for env in (*machines.mcp_env, *cli_env):
        assert env["DOCKER_HOST"] == docker_host and env["HOME"] == streams_env["HOME"]
        assert env.get("SSH_AUTH_SOCK") == streams_env.get("SSH_AUTH_SOCK")
        assert "OPENAI_API_KEY" not in env and "WAYLAND_DISPLAY" not in env
    assert len(machines.mcp_env) == len(cli_env) == 1
