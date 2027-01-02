"""Kanban worker MCP overrides must target the server entry the runtime migration registers.

Regression for #111707: dispatcher-owned workers on the codex app-server runtime injected
``mcp_servers.hermes-mcp.env.*`` while the migration writes ``[mcp_servers.hermes-tools]``;
codex then saw an env-only entry with no transport and refused to start.
"""

import asyncio
import json
import os
import subprocess
import tomllib
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent.delegation_context import (
    DELEGATED_CHILD_ENV_MARKER, KANBAN_ENV_KEYS, delegated_child_context, non_dispatcher_owned_context,
)
from agent.transports import codex_app_server as cas
from hermes_cli.codex_runtime_plugin_migration import migrate

_REAL_POPEN = subprocess.Popen


class _RecordingPopen:
    commands: list[list[str]] = []

    def __init__(self, cmd, *args, **kwargs):
        type(self).commands.append(list(cmd))
        self.stdin = self.stdout = self.stderr = None
        self.pid = 1
        self.returncode = None

    def poll(self):
        return None

    def terminate(self):
        pass

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass


@pytest.fixture
def launch(monkeypatch, tmp_path):
    """Return ``launch(env) -> list[str]`` of the ``mcp_servers.*`` overrides in the worker argv."""
    _RecordingPopen.commands = []
    monkeypatch.setattr(subprocess, "Popen", _RecordingPopen)
    for key in (*KANBAN_ENV_KEYS, DELEGATED_CHILD_ENV_MARKER, "HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD"):
        monkeypatch.delenv(key, raising=False)

    def _launch(env: dict[str, str]) -> list[str]:
        with monkeypatch.context() as ctx:
            for key, value in env.items():
                ctx.setenv(key, value)
            client = cas.CodexAppServerClient(codex_bin="codex", codex_home=str(tmp_path / "codex"))
            client._closed = True
        cmd = _RecordingPopen.commands.pop()
        return [arg for arg in cmd if arg.startswith("mcp_servers.")]

    return _launch


def _migrated_server_names(tmp_path) -> set[str]:
    codex_home = tmp_path / "codex"
    report = migrate({"mcp_servers": {}}, codex_home=codex_home, discover_plugins=False, expose_hermes_tools=True)
    assert not report.errors
    return set(tomllib.loads((codex_home / "config.toml").read_text(encoding="utf-8"))["mcp_servers"])


def test_worker_overrides_target_the_migrated_server(launch, tmp_path):
    """Producer/consumer contract: every ``-c mcp_servers.<name>.env.*`` override the worker
    launcher emits names an entry the migration actually writes to config.toml."""
    overrides = launch({
        "HERMES_KANBAN_TASK": "11111111-1111-4111-8111-111111111111",
        "HERMES_KANBAN_RUN_ID": "42",
        "HERMES_KANBAN_DB": str(tmp_path / "board" / "kanban.db"),
    })
    assert overrides, "dispatcher-owned worker must scope the managed MCP endpoint"
    targeted = {arg.split(".env.", 1)[0].removeprefix("mcp_servers.") for arg in overrides}
    migrated = _migrated_server_names(tmp_path)
    assert targeted <= migrated, f"overrides target {targeted - migrated}, which codex has no transport for"
    assert any(arg.startswith(f"mcp_servers.{next(iter(targeted))}.env.HERMES_KANBAN_TASK=") for arg in overrides)


def test_only_dispatcher_owned_workers_get_mcp_overrides(launch):
    """An ordinary launch and a worker that does not own the dispatcher's task emit no
    ``mcp_servers.*`` override at all (nothing to scope, nothing for codex to reject)."""
    assert launch({}) == []
    with non_dispatcher_owned_context():
        assert launch({"HERMES_KANBAN_TASK": "11111111-1111-4111-8111-111111111111"}) == []


def test_a_delegated_childs_tool_hooks_name_its_call_from_the_mcp_process(launch, tmp_path, monkeypatch):
    """The real MCP server, started with the config Codex would apply, fires tool hooks with the ``delegate_task``
    call's id. Without a registered server or such a call there is no override: an env-only entry stops Codex."""
    with delegated_child_context("child", parent_tool_call_id="call-A"):
        assert launch({}) == []
    _migrated_server_names(tmp_path)
    with delegated_child_context("child"):
        assert launch({}) == []
    with delegated_child_context("child", parent_tool_call_id="call-A"):
        overrides = launch({})

    config = tomllib.loads((tmp_path / "codex" / "config.toml").read_text(encoding="utf-8"))
    server = config["mcp_servers"]["hermes-tools"]
    for override in overrides:  # codex's ``-c dotted.key=value``
        key, value = override.split("=", 1)
        server["env"][key.removeprefix("mcp_servers.hermes-tools.env.")] = json.loads(value)
    log, home = tmp_path / "hooks.jsonl", Path(os.environ["HERMES_HOME"])
    plugin = home / "plugins" / "spy"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: spy\nversion: 1.0.0\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(
        "def register(ctx):\n"
        "    for hook in ('pre_tool_call', 'on_tool_start', 'post_tool_call', 'transform_tool_result'):\n"
        "        def seen(_hook=hook, **kw):\n"
        f"            with open({str(log)!r}, 'a') as f:\n"
        "                print(_hook, kw.get('parent_tool_call_id'), file=f)\n"
        "        ctx.register_hook(hook, seen)\n", encoding="utf-8")
    (home / "config.yaml").write_text("plugins:\n  enabled: [spy]\n", encoding="utf-8")
    params = StdioServerParameters(
        command=server["command"], args=server["args"],
        env={**server["env"], "HERMES_HOME": str(home), "PYTHONPATH": str(Path(cas.__file__).parents[2])})

    async def call():
        async with stdio_client(params) as streams, ClientSession(*streams) as session:
            await session.initialize()
            await session.call_tool("skills_list", {})

    monkeypatch.setattr(subprocess, "Popen", _REAL_POPEN)
    asyncio.run(asyncio.wait_for(call(), 60))
    assert log.read_text(encoding="utf-8").splitlines() == [
        f"{hook} call-A" for hook in ("pre_tool_call", "on_tool_start", "post_tool_call", "transform_tool_result")]
