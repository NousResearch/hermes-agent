"""Plugin discovery must stay off the event loop.

The gateway skips the CLI's background discovery (``hermes_cli/main.py``'s
chat-runs-at-gateway fast path), so before the bootstrap prefetch the first
on-loop consumer paid the whole scan — plugin directory walks plus imports,
seconds under memory pressure — on the loop. These tests pin the pieces:

* a warm registry costs nothing (no sweep, no discovery lock, no thread hop);
* a sync late consumer joins an in-flight background scan instead of racing a
  second full sweep;
* the async accessors discover in a worker thread, never the loop thread, and
  resolve exactly like their sync twins;
* the gateway bootstrap kicks its own background discovery before serving.
"""

import asyncio
import inspect
import threading
import time

import pytest

from hermes_cli.plugins import PluginManager


def _fresh_manager(monkeypatch) -> PluginManager:
    """Replace the module-level manager singleton with a fresh, not-yet-discovered one."""
    from hermes_cli import plugins as plugins_mod

    fresh = PluginManager()
    monkeypatch.setattr(plugins_mod, "get_plugin_manager", lambda: fresh)
    return fresh


def test_warm_registry_skips_discovery_and_lock(monkeypatch):
    from hermes_cli import plugins as plugins_mod

    fresh = _fresh_manager(monkeypatch)
    fresh._discovered = True

    def _no_scan(force=False):
        raise AssertionError("a warm registry must not run a sweep")

    monkeypatch.setattr(fresh, "discover_and_load", _no_scan)
    assert plugins_mod._ensure_plugins_discovered() is fresh


def test_sync_late_consumer_joins_inflight_background_scan(monkeypatch):
    from hermes_cli import plugins as plugins_mod

    fresh = _fresh_manager(monkeypatch)
    done = threading.Event()

    def _scan():
        time.sleep(0.15)  # an in-flight sweep the consumer must wait for, not race
        fresh._discovered = True
        done.set()

    thread = threading.Thread(target=_scan, name="plugin-discovery", daemon=True)
    monkeypatch.setattr(plugins_mod, "_background_discovery_thread", thread)
    thread.start()

    manager = plugins_mod._ensure_plugins_discovered()
    assert manager is fresh
    assert done.is_set(), "the consumer must join the in-flight background scan"
    assert not thread.is_alive()


def test_async_cold_registry_discovers_off_loop(monkeypatch):
    from hermes_cli import plugins as plugins_mod

    fresh = _fresh_manager(monkeypatch)
    threads: list[str] = []

    def _spy(force=False):
        threads.append(threading.current_thread().name)
        fresh._discovered = True

    monkeypatch.setattr(plugins_mod, "discover_plugins", _spy)
    manager = asyncio.run(plugins_mod._ensure_plugins_discovered_async())
    assert manager is fresh
    assert threads, "a cold registry must be discovered"
    assert threads[0] != threading.main_thread().name, "discovery ran on the loop thread"


def test_async_warm_registry_needs_no_thread_hop(monkeypatch):
    from hermes_cli import plugins as plugins_mod

    fresh = _fresh_manager(monkeypatch)
    fresh._discovered = True

    def _spy(force=False):
        raise AssertionError("a warm registry must return without a thread hop")

    monkeypatch.setattr(plugins_mod, "discover_plugins", _spy)
    assert asyncio.run(plugins_mod._ensure_plugins_discovered_async()) is fresh


def test_registered_plugin_command_async_matches_sync(monkeypatch):
    from hermes_cli import plugins as plugins_mod

    fresh = _fresh_manager(monkeypatch)
    fresh._discovered = True  # warm: the async twins take the fast path

    def _handler():
        return "ran"

    fresh._plugin_commands["my-tool"] = {"handler": _handler, "description": "d", "plugin": "p"}

    assert asyncio.run(plugins_mod.registered_plugin_command_async("my_tool")) == "my-tool"
    assert plugins_mod.registered_plugin_command("my_tool") == "my-tool"
    assert asyncio.run(plugins_mod.get_plugin_command_handler_async("my-tool")) is _handler
    assert asyncio.run(plugins_mod.get_plugin_command_handler_async("missing")) is None


def test_gateway_boot_kicks_background_discovery_before_serving():
    """The gateway skips the CLI's background discovery, so its bootstrap must kick its own.

    Source-pinned: driving a real boot needs a platform fleet; the contract is that
    ``_start_gateway_runtime`` calls it ahead of the serving loop."""
    import gateway.run_bootstrap as bootstrap

    source = inspect.getsource(bootstrap._start_gateway_runtime)
    assert "start_background_plugin_discovery" in source
