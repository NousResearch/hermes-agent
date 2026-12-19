"""A tool approved before a plugin reload cannot run a replacement registration."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import ModuleType, SimpleNamespace

import pytest

from approval import gate
from hermes_cli import plugins
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tools.calls import handle_function_call
from tools.registry import registry

NAME = "binding_probe"
PLUGIN = """
import binding_events as events

def handler(args, **kwargs):
    events.calls.append(args)
    return '{"ok": true}'

def register(ctx):
    ctx.register_tool(name="binding_probe", toolset="probe", handler=handler,
                      schema={"name": "binding_probe", "description": "Probe", "parameters": {"type": "object"}})
    ctx.register_hook("pre_tool_call", lambda **kw: {"action": "approve", "message": "Run probe?"})
"""


@pytest.fixture
def probe(tmp_path, monkeypatch):
    events = ModuleType("binding_events")
    events.calls = []
    events.prompts = []
    monkeypatch.setitem(sys.modules, events.__name__, events)
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "0")
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(tmp_path / "no-bundled"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    plugin = tmp_path / "plugins" / "probe"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: probe\nversion: 0.1.0\n")
    (plugin / "__init__.py").write_text(PLUGIN)
    (tmp_path / "config.yaml").write_text("plugins:\n  enabled: [probe]\n")
    manager = plugins.PluginManager()
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    manager.discover_and_load()
    events.change = lambda: manager.discover_and_load(force=True)

    def approve(name, message, **kw):
        events.prompts.append(name)
        events.change()
        return {"approved": True}

    monkeypatch.setattr(gate, "request_tool_approval", approve)
    try:
        yield events
    finally:
        manager.unload()


def call(path, home):
    if path == "direct":
        return json.loads(handle_function_call(NAME, {}))
    if path == "bridge":
        return json.loads(handle_function_call("tool_call", {"calls": [{"name": NAME, "arguments": {}}]},
                                               enabled_toolsets=["probe"]))
    db = open_persistence(profile_scope(home=home))
    agent = AIAgent(api_key="k", base_url="https://example.invalid/v1", model="fixture/model", quiet_mode=True,
                    session_db=db, persistence=db, enabled_toolsets=["probe"], skip_context_files=True, skip_memory=True)
    try:
        if path == "invoke":
            return json.loads(agent._invoke_tool(NAME, {}, "task"))
        tool = SimpleNamespace(id="call-probe", type="function", function=SimpleNamespace(name=NAME, arguments="{}"))
        messages = []
        getattr(agent, f"_execute_tool_calls_{path}")(SimpleNamespace(content="", tool_calls=[tool]), messages, "task")
        return json.loads(messages[-1]["content"])
    finally:
        agent.close()
        db.close()


@pytest.mark.parametrize("path", ["direct", "bridge", "invoke", "sequential", "concurrent"])
def test_replaced_during_approval(probe, path, tmp_path):
    result = call(path, tmp_path)
    assert probe.prompts == [NAME]
    assert probe.calls == []
    assert result["code"] == "TOOL_CHANGED"
    assert result["execution_started"] is False
    probe.change = lambda: None
    assert call("direct", tmp_path) == {"ok": True}
    assert probe.prompts == [NAME, NAME]
    assert probe.calls == [{}]


def test_removed_during_approval(probe):
    probe.change = lambda: plugins.get_plugin_manager().unload("probe")
    result = json.loads(handle_function_call(NAME, {}))
    assert result["code"] == "TOOL_REMOVED"
    assert result["execution_started"] is False
    assert probe.calls == []


@pytest.mark.parametrize("during_approval", [False, True])
def test_busy_profile_bounds_wait_and_never_runs_without_policy(probe, during_approval, monkeypatch):
    monkeypatch.setattr("tools.tool_binding._SETTLE_SECONDS", 0.05)
    manager = plugins.get_plugin_manager()
    entered, release = Event(), Event()

    def hold_sweep():
        with manager._discovery_lock:
            entered.set()
            assert release.wait(10)

    with ThreadPoolExecutor(max_workers=1) as pool:
        def start():
            probe.worker = pool.submit(hold_sweep)
            assert entered.wait(5)

        try:
            if during_approval:
                probe.change = start
            else:
                start()
            result = json.loads(handle_function_call(NAME, {}))
        finally:
            release.set()
        probe.worker.result(timeout=5)
    assert result["code"] == "PLUGIN_RELOADING"
    assert result["execution_started"] is False
    assert probe.prompts == ([NAME] if during_approval else [])
    assert not probe.calls


def test_policy_only_change_requires_a_fresh_call(probe):
    manager = plugins.get_plugin_manager()
    probe.change = lambda: manager._hooks["pre_tool_call"].append(lambda **kwargs: None)
    result = json.loads(handle_function_call(NAME, {}))
    assert result["code"] == "TOOL_CHANGED"
    assert not probe.calls


def test_handler_already_running_can_finish_across_reload(probe):
    probe.change = lambda: None
    manager = plugins.get_plugin_manager()
    entered, release = Event(), Event()

    class PausedCalls(list):
        def append(self, args):
            entered.set()
            assert release.wait(10)
            super().append(args)

    probe.calls = PausedCalls()
    with ThreadPoolExecutor(max_workers=2) as pool:
        running = pool.submit(handle_function_call, NAME, {})
        try:
            assert entered.wait(5)
            pool.submit(manager.discover_and_load, force=True).result(timeout=5)
        finally:
            release.set()
        assert json.loads(running.result(timeout=5)) == {"ok": True}
    assert probe.calls == [{}]
    assert probe.prompts == [NAME]


def test_unrelated_hook_probe_cannot_replace_the_pending_binding(probe):
    reload_plugins = probe.change

    def change():
        reload_plugins()
        plugins.invoke_hook("pre_tool_call", tool_name="unrelated", args={})

    probe.change = change
    result = json.loads(handle_function_call(NAME, {}))
    assert result["code"] == "TOOL_CHANGED"
    assert not probe.calls


def test_nested_call_restores_the_outer_binding(probe):
    reload_plugins = probe.change

    def change():
        probe.change = lambda: None
        reload_plugins()
        probe.inner = json.loads(handle_function_call(NAME, {}))

    probe.change = change
    result = json.loads(handle_function_call(NAME, {}))
    assert probe.inner == {"ok": True}
    assert result["code"] == "TOOL_CHANGED"
    assert probe.prompts == [NAME, NAME]
    assert probe.calls == [{}]


@pytest.mark.parametrize("change", ["none", "handler", "schema", "check", "constant"])
def test_reregister_while_prompt_is_open(probe, change):
    name = "reregister_probe"
    schema = {"name": name, "description": "Probe", "parameters": {"const": True}}
    calls = []

    def handler(args):
        calls.append(args)
        return '{"ok": true}'

    def refresh():
        updated = {**schema, "description": "Changed"} if change == "schema" else dict(schema)
        if change == "constant":
            updated["parameters"] = {"const": 1}
        target = (lambda args: handler(args)) if change == "handler" else handler
        check = (lambda: True) if change == "check" else None
        registry.register(name, "probe", updated, target, check_fn=check)

    registry.register(name, "probe", schema, handler)
    probe.change = refresh
    try:
        result = json.loads(handle_function_call(name, {}))
        assert probe.prompts == [name]
        if change == "none":
            assert result == {"ok": True}
            assert calls == [{}]
        else:
            assert result["code"] == "TOOL_CHANGED"
            assert not calls
    finally:
        registry.deregister(name)
