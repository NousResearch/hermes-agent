"""A remote MCP server definition edited in config.yaml while the process runs must take effect on
the next transport rebuild (#113907): ``run()`` used to keep its start-time dict forever, so a URL
change (catalog migration, dashboard re-auth to a new endpoint) left the loop probing the old URL
and its stale-URL OAuth provider evicted the fresh one built for the new URL."""

import asyncio

import pytest


@pytest.mark.no_isolate
def test_reconnect_adopts_changed_url_from_config_yaml(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools.mcp import config as mcp_tool_config
    from tools.mcp.client import MCPServerTask

    old = {"url": "https://mcp.example.test/sse", "auth": "oauth", "oauth": {"client_id": "a"}}
    new = {"url": "https://mcp.example.test/mcp", "auth": "oauth", "oauth": {"client_id": "a"}}
    disk = {"srv": dict(old)}
    monkeypatch.setattr(mcp_tool_config, "_load_mcp_config", lambda: {k: dict(v) for k, v in disk.items()})
    seen: list = []

    class _Task(MCPServerTask):
        async def _prepare_run(self, config):
            self._config = config
            self._auth_type = config["auth"]
            return True

        async def _run_http(self, config):
            seen.append((config["url"], self._config["url"], self._auth_type))
            self._ready.set()
            self.session = object()
            self._session_proven = True
            if len(seen) == 1:
                disk["srv"] = dict(new)  # the dashboard saved the migrated definition mid-run
                return "reconnect"
            self._shutdown_event.set()
            return "shutdown"

    async def _scenario():
        task = _Task("srv")
        await asyncio.wait_for(task.run(dict(old)), timeout=5)

    asyncio.run(_scenario())
    assert seen == [(old["url"], old["url"], "oauth"), (new["url"], new["url"], "oauth")]


@pytest.mark.no_isolate
def test_unchanged_or_missing_definition_keeps_the_running_config(monkeypatch, tmp_path):
    """No rebuild churn when config.yaml agrees with the running dict (or no longer lists the
    server): the start-time config stays bound byte-for-byte."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools.mcp import config as mcp_tool_config
    from tools.mcp.client import MCPServerTask

    cfg = {"url": "https://mcp.example.test/mcp", "headers": {"X": "1"}, "connect_timeout": 5}
    task = MCPServerTask("srv")
    task._config = cfg
    monkeypatch.setattr(mcp_tool_config, "_load_mcp_config", lambda: {"srv": dict(cfg, connect_timeout=9)})
    assert task._refresh_remote_config(cfg) is cfg  # non-endpoint keys do not trigger a rebind
    monkeypatch.setattr(mcp_tool_config, "_load_mcp_config", dict)
    assert task._refresh_remote_config(cfg) is cfg


@pytest.mark.no_isolate
def test_plugin_remote_server_keeps_its_rendered_header_across_a_rebuild(monkeypatch, tmp_path):
    """A plugin-provided remote server's ``${VAR}`` header is rendered by the config load like a
    native one, so a rebuild sees an unchanged definition instead of adopting the raw placeholder."""
    from types import SimpleNamespace
    from unittest.mock import patch

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("PKG_API_KEY", "k-123")
    from tools.mcp import config as mcp_tool_config
    from tools.mcp.client import MCPServerTask

    portable = {"srv": {"url": "https://mcp.example.test/mcp", "headers": {"apikey": "${PKG_API_KEY}"},
                        "strict_redirect_headers": True}}
    manager = SimpleNamespace(get_portable_mcp_servers=lambda: {k: dict(v) for k, v in portable.items()})
    with patch("hermes_cli.config.load_config", return_value={}), \
            patch("hermes_cli.plugins.discover_plugins"), \
            patch("hermes_cli.plugins.get_plugin_manager", return_value=manager):
        running = mcp_tool_config._interpolate_env_vars(dict(portable["srv"]))
        task = MCPServerTask("srv")
        task._config = running
        assert task._refresh_remote_config(running) is running
        assert mcp_tool_config._load_mcp_config()["srv"]["headers"]["apikey"] == "k-123"


@pytest.mark.no_isolate
def test_unscoped_multiplex_load_keeps_plugin_servers_after_a_templated_one(monkeypatch, tmp_path):
    """With multiplex on and no secret scope bound, a plugin server whose header needs a secret does
    not end the merge: it stays listed with its raw template (connect renders it under the owner's
    scope and refuses an unresolved one) and the plugin servers declared after it still load."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from agent.secret_scope import set_multiplex_active

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools.mcp import config as mcp_tool_config

    portable = {"srv": {"url": "https://mcp.example.test/mcp", "headers": {"apikey": "${VENDOR_KEY}"}},
                "plain": {"url": "https://plain.example.test/mcp"}}
    manager = SimpleNamespace(get_portable_mcp_servers=lambda: {k: dict(v) for k, v in portable.items()})
    set_multiplex_active(True)
    try:
        with patch("hermes_cli.config.load_config", return_value={}), \
                patch("hermes_cli.plugins.discover_plugins"), \
                patch("hermes_cli.plugins.get_plugin_manager", return_value=manager):
            loaded = mcp_tool_config._load_mcp_config()
    finally:
        set_multiplex_active(False)
    assert list(loaded) == ["srv", "plain"]
    with pytest.raises(ValueError, match="VENDOR_KEY"):
        mcp_tool_config._require_rendered_remote("srv", loaded["srv"])


@pytest.mark.no_isolate
def test_parked_stdio_server_adopts_a_corrected_command_on_revival(monkeypatch, tmp_path):
    """A stdio server parked on a command that no longer exists must spawn the corrected one from
    config.yaml on its next revival (#161114), not the start-time dict forever."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools.mcp import config as mcp_tool_config
    from tools.mcp.client import MCPServerTask

    stale = {"command": "/gone/venv/bin/python3", "args": ["server.py"]}
    fixed = {"command": "/stable/hermes-env-python", "args": ["server.py"]}
    disk = {"srv": dict(stale)}
    monkeypatch.setattr(mcp_tool_config, "_load_mcp_config", lambda: {k: dict(v) for k, v in disk.items()})
    spawned: list = []

    class _Task(MCPServerTask):
        async def _prepare_run(self, config):
            self._config = config
            return True

        async def _run_stdio(self, config):
            spawned.append((config["command"], self._config["command"]))
            if len(spawned) == 1:
                disk["srv"] = dict(fixed)  # the user fixed config.yaml while the server was parked
                return "reconnect"
            self._ready.set()
            self._shutdown_event.set()
            return "shutdown"

    async def _scenario():
        await asyncio.wait_for(_Task("srv").run(dict(stale)), timeout=5)

    asyncio.run(_scenario())
    assert spawned == [(stale["command"],) * 2, (fixed["command"],) * 2]


@pytest.mark.no_isolate
@pytest.mark.parametrize("key,value", [("args", ["other.py"]), ("env", {"A": "1"}), ("cwd", "/work")])
def test_stdio_launch_inputs_each_trigger_a_rebind(monkeypatch, tmp_path, key, value):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools.mcp import config as mcp_tool_config
    from tools.mcp.client import MCPServerTask

    running = {"command": "node", "args": ["server.js"]}
    task = MCPServerTask("srv")
    task._config = running
    monkeypatch.setattr(mcp_tool_config, "_load_mcp_config", lambda: {"srv": {**running, key: value}})
    assert task._refresh_stdio_config(running) == {**running, key: value}
    assert task._config == {**running, key: value}


@pytest.mark.no_isolate
def test_stdio_refresh_ignores_unchanged_removed_or_retyped_entries(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools.mcp import config as mcp_tool_config
    from tools.mcp.client import MCPServerTask

    running = {"command": "node", "args": ["server.js"]}
    task = MCPServerTask("srv")
    task._config = running
    for disk in (
        {"srv": {**running, "connect_timeout": 9}},      # not launch inputs
        {},                                              # entry removed: discovery reconciles it
        {"srv": {"url": "https://mcp.example.test/mcp"}},  # became remote: a different server
    ):
        monkeypatch.setattr(mcp_tool_config, "_load_mcp_config", lambda disk=disk: disk)
        assert task._refresh_stdio_config(running) is running
