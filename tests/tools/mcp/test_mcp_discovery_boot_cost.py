"""Boot MCP discovery cost: a profile with nothing to connect must not pay for a config/plugin load
or take the discovery lock, and the gateway's summary line names the phases that took time."""

import logging
import time

from gateway.run_mcp_startup import _discover
from hermes_cli import mcp_startup
from tools.mcp import manager


def test_phase_recorder_is_a_noop_outside_a_recording():
    """Phase markers cost nothing (and record nothing) on paths that do not report a breakdown."""
    with mcp_startup.discovery_phase("config"):
        pass
    assert mcp_startup.format_discovery_phases({}) == ""
    assert mcp_startup.format_discovery_phases({"config": 0.004}) == ""


def test_phase_breakdown_prints_outer_phases_first_and_drops_microscopic_ones():
    times = {"connect": 1.0, "plugins": 0.5, "config": 1.5, "lock": 0.001, "scope": 0.02, "sdk": 0.8}
    assert mcp_startup.format_discovery_phases(times) == (
        "scope 0.02s, config 1.50s, plugins 0.50s, sdk 0.80s, connect 1.00s")


def test_a_profile_with_nothing_configured_skips_config_and_plugin_load(hermes_home, monkeypatch):
    loaded = []
    monkeypatch.setattr(manager._config, "_load_mcp_config",
                        lambda: loaded.append("config") or {"late": {"command": "x"}})
    monkeypatch.setattr(manager, "_acquire_discovery_lock_with_retry", lambda: loaded.append("lock"))
    monkeypatch.setattr(manager, "register_mcp_servers", lambda servers: loaded.append("register") or [])
    assert manager._discover_mcp_tools(None) == []
    assert loaded == []


def test_only_disabled_servers_take_no_lock_and_spawn_nothing(hermes_home, monkeypatch):
    hermes_home.write_config({"mcp_servers": {"off": {"command": "x", "enabled": False}}})
    calls = []
    monkeypatch.setattr(manager._conn, "_ensure_mcp_sdk", lambda: calls.append("sdk") or True)
    monkeypatch.setattr(manager, "_acquire_discovery_lock_with_retry", lambda: calls.append("lock"))
    monkeypatch.setattr(manager, "register_mcp_servers", lambda servers: calls.append(dict(servers)) or [])
    assert manager._discover_mcp_tools(None) == []
    assert calls == []


def test_enabled_servers_still_pass_the_lock_and_registration(hermes_home, monkeypatch):
    hermes_home.write_config({"mcp_servers": {"on": {"command": "x"}, "off": {"command": "y", "enabled": False}}})
    seen = {}

    def lock():
        seen["lock"] = True
        return manager._models._LOCK_UNAVAILABLE

    def register(servers):
        seen["servers"] = dict(servers)
        return ["mcp__on__tool"]

    monkeypatch.setattr(manager._conn, "_ensure_mcp_sdk", lambda: True)
    monkeypatch.setattr(manager, "_acquire_discovery_lock_with_retry", lock)
    monkeypatch.setattr(manager, "register_mcp_servers", register)
    assert manager._discover_mcp_tools(None) == ["mcp__on__tool"]
    assert seen["lock"] is True
    assert list(seen["servers"]) == ["on"]


def test_config_load_skips_the_plugin_sweep_when_no_enabled_plugin_declares_a_portable_server(
    hermes_home, monkeypatch
):
    """A profile that only has native mcp_servers (no enabled plugin with a portable MCP server)
    must not pay the profile's first plugin sweep inside the MCP config load."""
    from hermes_cli import plugins as plugins_mod
    from tools.mcp import transport

    hermes_home.write_config({"mcp_servers": {"on": {"command": "x"}}})
    sweeps = []
    monkeypatch.setattr(plugins_mod, "discover_plugins", lambda *a, **k: sweeps.append("sweep"))

    cfg = transport._load_mcp_config()

    assert list(cfg) == ["on"]
    assert sweeps == []


def test_config_load_keeps_portable_servers_from_an_enabled_plugin(hermes_home, monkeypatch):
    """An enabled plugin that declares an MCP server still reaches the connect set: the gate is on
    the cheap manifest probe, not on the absence of native servers."""
    import json

    from hermes_cli.agent_plugins import MCP_SCHEMA_V1, PLUGIN_SCHEMA_V1
    from tools.mcp import transport

    plugin = hermes_home.path / "plugins" / "portable"
    plugin.mkdir(parents=True)
    (plugin / "plugin.json").write_text(
        json.dumps({"$schema": PLUGIN_SCHEMA_V1, "name": "portable.test"}), encoding="utf-8")
    (plugin / "mcp.json").write_text(
        json.dumps({"$schema": MCP_SCHEMA_V1,
                    "mcpServers": {"worker": {"type": "stdio", "command": "python"}}}),
        encoding="utf-8")
    hermes_home.write_config({
        "plugins": {"enabled": ["portable.test"]},
        "mcp_servers": {"on": {"command": "x"}},
    })

    cfg = transport._load_mcp_config()

    assert set(cfg) == {"on", "worker"}


def test_discovery_summary_names_the_phases_that_took_time(caplog, monkeypatch):
    def slow_discovery():
        with mcp_startup.discovery_phase("config"):
            time.sleep(0.02)
        with mcp_startup.discovery_phase("connect"):
            time.sleep(0.03)

    monkeypatch.setattr(mcp_startup, "_discover_mcp_tools_without_interactive_oauth", slow_discovery)
    with caplog.at_level(logging.INFO, logger="gateway.run"):
        _discover("p0", None)
    assert "MCP tool discovery finished for profile 'p0' in" in caplog.text
    assert "config " in caplog.text
    assert "connect " in caplog.text
    assert "lock " not in caplog.text
