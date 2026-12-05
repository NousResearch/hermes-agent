"""Memory provider plugin conformance: a frozen memory provider keeps working through its own discovery path.

``fixtures/conformance_memory`` is a provider written the way the memory provider guide tells an
external author to write one, installed under a temp home's ``plugins/`` and selected with
``memory.provider``. Memory providers do not load through ``plugins.enabled``: the general plugin
manager records them as ``kind: exclusive`` and leaves them to ``plugins/memory``. The tests assert
what the agent relies on: the provider is discovered and resolves by name the way agent init resolves
it, the real ``MemoryManager`` drives its contract (initialize, system prompt, prefetch, tool routing,
sync, shutdown), the registry tool its ``register(ctx)`` adds answers, and unloading its plugin key takes
that tool back. Each runs in-process and under ``plugins.isolation: host``, where the provider's code
must run in the host process.
"""

from __future__ import annotations

import json
import os

import pytest

from tests.plugins.conformance.kind_support import events, make_home, plugin_row, stop_hosts_and_reset

PROVIDER = "conformance_memory"
RECALL_TOOL = "conformance_memory_recall"
PROBE_TOOL = "conformance_memory_probe"

_ISOLATION = [pytest.param("in_process", id="in_process"),
              pytest.param("host", id="host", marks=pytest.mark.platforms("any"))]  # the host is a child process


def _home(tmp_path, monkeypatch, isolation: str, **plugins_cfg):
    return make_home(tmp_path, monkeypatch, "conformance_memory", PROVIDER, {
        "plugins": {"isolation": isolation, **plugins_cfg}, "memory": {"provider": PROVIDER}})


@pytest.fixture(params=_ISOLATION)
def memory_home(request, tmp_path, monkeypatch):
    """A home that selects the fixture with ``memory.provider`` (and also lists it in
    ``plugins.enabled``, which must not make the general manager load it)."""
    home = _home(tmp_path, monkeypatch, request.param, enabled=[PROVIDER])
    yield home, request.param
    stop_hosts_and_reset()


def _resolve():
    """The provider exactly as agent init resolves ``memory.provider``."""
    from agent.agent_init_memory_provider import resolve_memory_provider

    return resolve_memory_provider(PROVIDER)


def _expected_pid(isolation: str):
    return (lambda pid: pid == os.getpid()) if isolation == "in_process" else (lambda pid: pid != os.getpid())


def test_general_discovery_leaves_the_provider_to_memory_discovery(memory_home):
    from hermes_cli import plugins
    from plugins.memory import discover_memory_providers, list_memory_provider_names

    home, _isolation = memory_home
    plugins.discover_plugins()
    row = plugin_row(plugins.get_plugin_manager(), PROVIDER)
    assert (row["kind"], row["enabled"]) == ("exclusive", False), row
    assert row["error"].startswith("exclusive plugin"), row
    assert events(home, "register") == []  # plugins.enabled alone never ran its code

    assert PROVIDER in list_memory_provider_names()
    assert (PROVIDER, "Frozen memory provider exercising the documented MemoryProvider contract", True) in \
        discover_memory_providers()


def test_provider_resolves_by_name_and_registers_its_tool(memory_home):
    from agent.memory_provider import MemoryProvider
    from hermes_cli import plugins
    from tools.registry import registry

    home, isolation = memory_home
    provider = _resolve()

    assert isinstance(provider, MemoryProvider) and provider.name == PROVIDER
    assert provider.is_available() is True
    register = events(home, "register")[-1]
    assert _expected_pid(isolation)(register["pid"]), (isolation, register, os.getpid())
    manager = plugins.get_plugin_manager()
    assert registry.get_entry(PROBE_TOOL, scope=manager.scope_key) is not None
    probe = json.loads(registry.dispatch(PROBE_TOOL, {}, scope=manager.scope_key))
    assert probe["probe"] is True and _expected_pid(isolation)(probe["pid"])


def test_memory_manager_drives_the_provider_contract(memory_home):
    """The real ``MemoryManager`` (what ``AIAgent`` builds) calls every documented provider method."""
    from agent.memory_manager import MemoryManager

    home, isolation = memory_home
    manager = MemoryManager()
    manager.add_provider(_resolve())
    manager.initialize_all(session_id="session-1", platform="cli")

    assert manager.get_provider(PROVIDER) is not None
    assert manager.has_tool(RECALL_TOOL)
    assert [s["name"] for s in manager.get_all_tool_schemas()] == [RECALL_TOOL]
    assert "conformance memory is active" in manager.build_system_prompt()
    assert manager.prefetch_all("what did we decide", session_id="session-1") == "recalled:what did we decide"
    assert json.loads(manager.handle_tool_call(RECALL_TOOL, {"query": "q"})) == {"recall": "q"}
    manager.sync_all("user said", "assistant said", session_id="session-1")
    assert manager.flush_pending(timeout=10) is True
    manager.shutdown_all()

    [init] = events(home, "initialize")
    assert init["session_id"] == "session-1" and {"platform", "hermes_home"} <= set(init["keys"])
    [tool] = events(home, "handle_tool_call")
    assert (tool["tool_name"], tool["args"]) == (RECALL_TOOL, {"query": "q"})
    [sync] = events(home, "sync_turn")
    assert (sync["user"], sync["assistant"], sync["session_id"]) == ("user said", "assistant said", "session-1")
    assert len(events(home, "shutdown")) == 1
    pids = {row["pid"] for name in ("initialize", "prefetch", "handle_tool_call", "sync_turn", "shutdown")
            for row in events(home, name)}
    assert len(pids) == 1 and _expected_pid(isolation)(pids.pop()), (isolation, pids)


def test_unload_takes_the_provider_registrations_back(memory_home):
    from hermes_cli import plugins
    from tools.registry import registry

    _home_dir, _isolation = memory_home
    _resolve()
    manager = plugins.get_plugin_manager()
    assert manager._ownership_ledger.get(PROVIDER)

    assert manager.unload(PROVIDER) is True
    assert registry.get_entry(PROBE_TOOL, scope=manager.scope_key) is None
    assert not manager._ownership_ledger.get(PROVIDER)


@pytest.mark.parametrize("isolation", _ISOLATION)
def test_disabled_provider_is_refused_without_running_its_code(tmp_path, monkeypatch, isolation):
    from plugins.memory import load_memory_provider

    home = _home(tmp_path, monkeypatch, isolation, disabled=[PROVIDER])
    try:
        assert load_memory_provider(PROVIDER) is None
        assert events(home, "register") == []
    finally:
        stop_hosts_and_reset()
