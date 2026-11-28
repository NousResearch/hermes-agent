"""An MCP server definition edited in config.yaml while the process runs must take effect on the
next transport rebuild. ``run()`` keeps its start-time dict; HTTP re-reads url/auth (#113907) and
stdio must re-read command/args/env/cwd the same way, or a parked server respawns the deleted
command on every self-probe (#161114)."""

import asyncio

import pytest


@pytest.mark.no_isolate
def test_reconnect_adopts_changed_url_from_config_yaml(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools import mcp_tool_config
    from tools.mcp_tool import MCPServerTask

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
def test_stdio_rebuild_adopts_corrected_command_and_args(monkeypatch, tmp_path):
    """A stdio server rebuilt after a failed spawn must re-read command/args/env/cwd.

    ``run()`` keeps the dict it was started with, and ``_refresh_remote_config`` returned
    that dict unchanged for non-HTTP transports. A parked server therefore respawned the
    deleted command on every self-probe after the entry was corrected (#161114).
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools import mcp_tool_config
    from tools.mcp_tool import MCPServerTask

    old = {"command": "/old/venv/bin/python3", "args": ["reddit_mcp.py"], "cwd": "/old"}
    new = {
        "command": "/current/bin/hermes-env-python",
        "args": ["reddit_mcp.py"],
        "cwd": "/current",
        "env": {"MCP_PROFILE": "default"},
    }
    disk = {"srv": dict(old)}
    monkeypatch.setattr(mcp_tool_config, "_load_mcp_config", lambda: {k: dict(v) for k, v in disk.items()})
    seen: list = []

    class _Task(MCPServerTask):
        async def _prepare_run(self, config):
            self._config = config
            return True

        async def _run_stdio(self, config):
            seen.append((config.get("command"), list(config.get("args") or []), config.get("cwd"), config.get("env")))
            self._ready.set()
            self.session = object()
            self._session_proven = True
            if len(seen) == 1:
                disk["srv"] = dict(new)  # config.yaml corrected while the task stayed parked
                return "reconnect"
            self._shutdown_event.set()
            return "shutdown"

    async def _scenario():
        await asyncio.wait_for(task.run(dict(old)), timeout=5)

    task = _Task("srv")
    asyncio.run(_scenario())
    assert seen == [
        (old["command"], old["args"], old["cwd"], None),
        (new["command"], new["args"], new["cwd"], new["env"]),
    ]
    assert task._config["command"] == new["command"]
    assert task._config["env"] == new["env"]


@pytest.mark.no_isolate
def test_stdio_refresh_adopts_args_only_and_keeps_an_unchanged_definition(monkeypatch, tmp_path):
    """Args/env/cwd are transport-defining too: an args-only edit must be adopted, and a
    definition that still matches (or is gone) must keep the running dict object."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools import mcp_tool_config
    from tools.mcp_tool import MCPServerTask

    running = {"command": "/bin/python3", "args": ["old.py"], "env": {"A": "1"}, "cwd": "/work",
               "connect_timeout": 5}
    task = MCPServerTask("srv")
    task._config = running
    monkeypatch.setattr(
        mcp_tool_config, "_load_mcp_config", lambda: {"srv": dict(running, connect_timeout=9)})
    assert task._refresh_remote_config(running) is running

    monkeypatch.setattr(
        mcp_tool_config, "_load_mcp_config", lambda: {"srv": dict(running, args=["new.py"])})
    adopted = task._refresh_remote_config(running)
    assert adopted["args"] == ["new.py"]
    assert adopted["command"] == running["command"]
    assert task._config is adopted

    monkeypatch.setattr(mcp_tool_config, "_load_mcp_config", dict)
    assert task._refresh_remote_config(adopted) is adopted


@pytest.mark.no_isolate
def test_unchanged_or_missing_definition_keeps_the_running_config(monkeypatch, tmp_path):
    """No rebuild churn when config.yaml agrees with the running dict (or no longer lists the
    server): the start-time config stays bound byte-for-byte."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools import mcp_tool_config
    from tools.mcp_tool import MCPServerTask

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
    from tools import mcp_tool_config
    from tools.mcp_tool import MCPServerTask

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
    from tools import mcp_tool_config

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
