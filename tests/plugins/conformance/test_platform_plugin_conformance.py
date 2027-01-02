"""Platform plugin conformance: a frozen ``kind: platform`` plugin keeps working through real discovery.

``fixtures/conformance_platform`` is a gateway adapter written the way the platform adapter guide
tells an external author to write one. It is installed flat under a temp home's ``plugins/`` (the
manifest's ``kind: platform`` marks it), enabled in ``plugins.enabled`` and loaded by the process
plugin manager. The tests assert what the gateway relies on: the platform resolves by name in
``platform_registry`` with the fields the plugin passed, ``create_adapter`` builds the adapter from a
``PlatformConfig`` and honours ``validate_config``, the adapter connects, sends and disconnects, and
unloading the plugin takes the platform back. ``register_platform`` is in-process only, so under
``plugins.isolation: host`` the plugin must be refused with a stated reason and leave nothing behind.
"""

from __future__ import annotations

import asyncio
import os
import sys

import pytest

from tests.plugins.conformance.kind_support import events, make_home, plugin_row, stop_hosts_and_reset

PLUGIN = "conformance-platform"
PLATFORM = "conformance"


def _home(tmp_path, monkeypatch, *, isolation="in_process", enabled=(PLUGIN,)):
    return make_home(tmp_path, monkeypatch, "conformance_platform", PLUGIN,
                     {"plugins": {"enabled": list(enabled), "isolation": isolation}})


@pytest.fixture
def platform_plugin(tmp_path, monkeypatch):
    """The process plugin manager after real discovery of a home holding only the platform fixture."""
    from hermes_cli import plugins

    home = _home(tmp_path, monkeypatch)
    plugins.discover_plugins()
    yield plugins.get_plugin_manager(), home
    stop_hosts_and_reset()


def _loaded_from(home) -> list[str]:
    """Modules imported into this process from *home* (the plugin's own files)."""
    return [name for name, module in list(sys.modules.items())
            if str(home) in (getattr(module, "__file__", None) or "")]


def test_platform_plugin_loads_as_kind_platform(platform_plugin):
    manager, home = platform_plugin
    row = plugin_row(manager, PLUGIN)
    assert (row["kind"], row["enabled"], row.get("error")) == ("platform", True, None), row
    [register] = events(home, "register")
    assert register["pid"] == os.getpid()


def test_registered_platform_resolves_by_name_with_its_entry_fields(platform_plugin):
    from gateway.config import Platform
    from gateway.platform_registry import platform_registry

    entry = platform_registry.get(PLATFORM)
    assert entry is not None, f"ctx.register_platform did not make {PLATFORM!r} resolvable"
    assert (entry.name, entry.label, entry.source, entry.plugin_name) == (PLATFORM, "Conformance", "plugin", PLUGIN)
    assert entry.required_env == ["CONFORMANCE_PLATFORM_TOKEN"]
    assert (entry.install_hint, entry.emoji) == ("nothing to install", "🧪")
    assert entry.platform_hint == "You are on the conformance platform."
    assert platform_registry.is_registered(PLATFORM)
    assert entry in platform_registry.plugin_entries()
    # The gateway's Platform enum accepts a runtime-registered plugin platform by value.
    assert Platform(PLATFORM).value == PLATFORM


def test_create_adapter_runs_the_adapter_contract(platform_plugin):
    """``create_adapter`` is what the gateway calls; the adapter then connects, sends and disconnects."""
    from gateway.config import Platform, PlatformConfig
    from gateway.platform_registry import platform_registry
    from gateway.platforms.base import BasePlatformAdapter

    _manager, home = platform_plugin
    adapter = platform_registry.create_adapter(PLATFORM, PlatformConfig(enabled=True, extra={"room": "lab"}))
    assert isinstance(adapter, BasePlatformAdapter)
    assert adapter.platform is Platform(PLATFORM)
    assert events(home, "adapter_created")[0]["extra"] == {"room": "lab"}

    async def drive():
        connected = await adapter.connect()
        sent = await adapter.send("chat-1", "hello", reply_to="m-0")
        info = await adapter.get_chat_info("chat-1")
        await adapter.disconnect()
        return connected, sent, info

    connected, sent, info = asyncio.run(drive())
    assert connected is True
    assert (sent.success, sent.message_id) == (True, "conformance-1")
    assert info == {"name": "chat-1", "type": "dm"}
    [send] = events(home, "send")
    assert (send["chat_id"], send["content"], send["reply_to"]) == ("chat-1", "hello", "m-0")
    assert [row["event"] for row in events(home, "connect") + events(home, "disconnect")] == ["connect", "disconnect"]


def test_validate_config_refusal_stops_adapter_creation(platform_plugin):
    from gateway.config import PlatformConfig
    from gateway.platform_registry import platform_registry

    _manager, home = platform_plugin
    assert platform_registry.create_adapter(PLATFORM, PlatformConfig(enabled=True, extra={"valid": False})) is None
    assert events(home, "adapter_created") == []


def test_unload_takes_the_platform_back(platform_plugin):
    from gateway.platform_registry import platform_registry

    manager, home = platform_plugin
    assert manager.unload(PLUGIN) is True

    assert len(events(home, "on_unload")) == 1
    assert platform_registry.get(PLATFORM) is None
    assert not platform_registry.is_registered(PLATFORM)
    assert PLATFORM not in manager._plugin_platform_names
    assert not manager._ownership_ledger.get(PLUGIN)


def test_platform_plugin_not_in_plugins_enabled_never_runs(tmp_path, monkeypatch):
    """A user ``kind: platform`` plugin is opt-in: discovered and listed, never imported."""
    from gateway.platform_registry import platform_registry
    from hermes_cli import plugins

    home = _home(tmp_path, monkeypatch, enabled=())
    try:
        plugins.discover_plugins()
        row = plugin_row(plugins.get_plugin_manager(), PLUGIN)
        assert (row["kind"], row["enabled"]) == ("platform", False), row
        assert "not enabled" in row["error"]
        assert platform_registry.get(PLATFORM) is None
        assert events(home, "register") == []
    finally:
        stop_hosts_and_reset()


@pytest.mark.platforms("any")  # the host is a child process
def test_host_isolation_refuses_the_platform_with_a_stated_reason(tmp_path, monkeypatch):
    """``register_platform`` hands the plugin the gateway's event loop: under ``plugins.isolation: host``
    the plugin's code runs only in the host, its registration is refused there with the reason, and
    no platform, ledger entry or in-process module is left behind."""
    from gateway.platform_registry import platform_registry
    from hermes_cli import plugins

    home = _home(tmp_path, monkeypatch, isolation="host")
    try:
        plugins.discover_plugins()
        manager = plugins.get_plugin_manager()
        row = plugin_row(manager, PLUGIN)
        assert row["enabled"] is False, row
        assert "ctx.register_platform() cannot run in the plugin host" in row["error"]
        assert "plugins.isolation: in_process" in row["error"]
        [register] = events(home, "register")
        assert register["pid"] != os.getpid()  # register(ctx) ran in the host, not here
        assert platform_registry.get(PLATFORM) is None
        assert PLATFORM not in manager._plugin_platform_names
        assert not manager._ownership_ledger.get(PLUGIN)
        assert _loaded_from(home) == []
    finally:
        stop_hosts_and_reset()
