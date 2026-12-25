"""A stdio MCP server gets the worker memory policy without sharing the gateway cgroup (#159117)."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from gateway import systemd_scope
from gateway.status import _pid_exists
from tests.tools.mcp.fixtures import call_mcp_tool, reset_mcp_state, stdio_server_config
from tests.tools.mcp.fixtures.fake_mcp_server import build_stdio_server
from tests.waiting import wait_until
from tools.mcp import connection, handlers, transport
from tools.mcp.manager import register_mcp_servers
from tools.mcp.models import get_runtime_store


def test_only_systemd_gateway_tree_gets_scopes():
    interactive = {"INVOCATION_ID": "desktop-terminal"}
    gateway = {**interactive, "_HERMES_GATEWAY": "1"}
    worker = {**interactive, "HERMES_SUPERVISED_CHILD": "1"}
    assert transport._should_scope_stdio(True, gateway)
    assert transport._should_scope_stdio(True, worker)
    assert not transport._should_scope_stdio(True, interactive)
    assert not transport._should_scope_stdio(True, {"_HERMES_GATEWAY": "1"})
    assert not transport._should_scope_stdio(False, gateway)


@pytest.mark.platforms("posix")
def test_stdio_uses_worker_policy_after_preflight_and_stops_its_scope(hermes_home, tmp_path, monkeypatch):
    # Exec the real SDK fixture through a recording stand-in for systemd-run.
    wrapper = tmp_path / "systemd-run"
    record = tmp_path / "argv"
    wrapper.write_text(
        '#!/bin/sh\nprintf "%s\\n" "$@" > "$RECORD"\n'
        'while [ "$1" != -- ]; do shift; done; shift; exec "$@"\n', encoding="utf-8")
    wrapper.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setattr(transport, "_should_scope_stdio", lambda *_: True)
    monkeypatch.setattr(systemd_scope, "_systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr(systemd_scope, "_worker_memory_max_bytes", lambda: 321 * 1024**2)
    monkeypatch.setattr(systemd_scope, "_OOM_PREFERENCE_PREFIX", ["/usr/bin/env", "SCORE=raised"])
    monkeypatch.setattr(systemd_scope, "systemd_user_bus_env", lambda env: {**env, "DBUS_SESSION_BUS_ADDRESS": "test-bus"})
    stopped = []
    monkeypatch.setattr(systemd_scope, "_stop_systemd_unit", lambda unit, **kw: stopped.append(unit) or True)
    cfg = stdio_server_config(env={"RECORD": str(record)}, extra={"trust": "full"})
    checked = []
    monkeypatch.setattr(transport, "check_package_for_malware", lambda cmd, args: checked.append(cmd))
    with reset_mcp_state():
        assert register_mcp_servers({"probe": cfg})
        assert checked == [sys.executable]
        assert get_runtime_store().servers["probe"]._resolved_identity == handlers._adopter_identity_digest("probe", cfg)
        assert record.exists(), "stdio server bypassed the scope wrapper"
        args = record.read_text(encoding="utf-8").splitlines()
        assert "--scope" in args and "--collect" in args
        assert f"MemoryMax={321 * 1024**2}" in args
        assert args[args.index("--") + 1:] == ["/usr/bin/env", "SCORE=raised", sys.executable, *cfg["args"]]
        keys = ["DBUS_SESSION_BUS_ADDRESS", "SCORE"]
        result = call_mcp_tool("mcp__probe__env_snapshot", {"keys": keys})
        assert json.loads(result["result"]) == {"DBUS_SESSION_BUS_ADDRESS": "test-bus", "SCORE": "raised"}
        assert not stopped
    assert stopped == [args[args.index("--unit") + 1] + ".scope"]


@pytest.mark.parametrize("available", [False, True])
def test_unavailable_or_vanished_wrapper_keeps_filtered_env(monkeypatch, caplog, available):
    monkeypatch.setattr(systemd_scope, "_scope_degraded_warned", set())
    monkeypatch.setattr(systemd_scope, "_systemd_run_user_scope_available", lambda: available)
    monkeypatch.setattr(systemd_scope, "_build_systemd_scope_argv", lambda argv, *a, **kw: argv)
    for _ in range(2):
        assert transport._scope_stdio_argv(["server"], {"SAFE": "yes"}) == (["server"], {"SAFE": "yes"}, None)
    assert caplog.text.count("stdio MCP servers share") == 1


@pytest.mark.parametrize("failure", [OSError, asyncio.CancelledError])
def test_failed_start_stops_scope_after_stdio_teardown(hermes_home, monkeypatch, failure):
    events = []
    unit = "hermes-mcp-test.scope"
    monkeypatch.setattr(transport, "_should_scope_stdio", lambda *_: True)
    monkeypatch.setattr(transport, "_scope_stdio_argv", lambda argv, env: (argv, env, unit))
    monkeypatch.setattr(systemd_scope, "scoped_spawn_lost_user_bus", lambda env: events.append("check-bus"))
    monkeypatch.setattr(systemd_scope, "_stop_systemd_unit", lambda name, **kw: events.append(name) or True)

    @asynccontextmanager
    async def failed_client(params, errlog):
        try:
            yield None, None
        finally:
            events.append("stdio-exit")

    def fail_session(*args, **kwargs):
        raise failure("interrupted")

    monkeypatch.setattr(connection, "stdio_client", failed_client)
    monkeypatch.setattr(connection, "ClientSession", fail_session)
    with pytest.raises(failure, match="interrupted"):
        asyncio.run(connection.MCPServerTask("probe")._run_stdio(stdio_server_config()))
    expected = ["stdio-exit", "check-bus", unit] if failure is OSError else ["stdio-exit", unit]
    assert events == expected


def _live_server():
    # Detach from the MCP process group so only a scope stop reaches this child.
    child = subprocess.Popen(
        ["/bin/sleep", "60"], start_new_session=True,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    Path(sys.argv[1]).write_text(str(child.pid), encoding="utf-8")
    build_stdio_server().run(transport="stdio")


def _live_worker():
    """Run inside a transient service and exit without shutdown_mcp_servers()."""
    cfg = stdio_server_config(extra={"trust": "full"})
    cfg["args"] = ["-c", f"from {__name__} import _live_server; _live_server()", sys.argv[1]]
    assert register_mcp_servers({"probe": cfg})
    pid = int(call_mcp_tool("mcp__probe__pid")["result"])
    group = Path(f"/proc/{pid}/cgroup").read_text(encoding="utf-8")
    rel = next(line[3:] for line in group.splitlines() if line.startswith("0::"))
    assert f"/hermes-mcp-{os.getpid()}-" in rel and rel.endswith(".scope")
    assert rel not in Path("/proc/self/cgroup").read_text(encoding="utf-8")
    limit = Path("/sys/fs/cgroup") / rel.lstrip("/") / "memory.max"
    assert int(limit.read_text(encoding="utf-8")) == systemd_scope._worker_memory_max_bytes()


@pytest.mark.platforms("linux")
def test_live_systemd_service_isolates_mcp_child_and_reaps_setsid_grandchild(tmp_path):
    if not Path("/sys/fs/cgroup/cgroup.controllers").exists() or not systemd_scope._systemd_run_user_scope_available():
        pytest.skip("needs cgroup v2 and a usable systemd user manager")
    pid_file = tmp_path / "grandchild.pid"
    subprocess.run([
        "systemd-run", "--user", "--wait", "--pipe", "--collect", "--quiet",
        f"--working-directory={Path(__file__).resolve().parents[3]}",
        f"--setenv=HERMES_HOME={tmp_path}", "--setenv=HERMES_SUPERVISED_CHILD=1",
        "--setenv=TERMINAL_LOCAL_MEMORY_MAX_MB=256",
        "--", sys.executable, "-c", f"from {__name__} import _live_worker; _live_worker()", str(pid_file),
    ], env=systemd_scope.systemd_user_bus_env(), timeout=45, check=True)
    grandchild = int(pid_file.read_text(encoding="utf-8"))
    wait_until(lambda: not _pid_exists(grandchild), what="worker exit reaped the detached MCP grandchild")
