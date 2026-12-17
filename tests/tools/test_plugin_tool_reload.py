"""A forced plugin reload must not make an unchanged tool disappear from a concurrent chat."""

import json
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor, wait

import pytest

from hermes_cli import plugins
from tools import deferral
from tools.calls import handle_function_call

NAME = "lookup_probe"
CALL = {"calls": [{"name": NAME, "arguments": {}}]}
PLUGIN = """
import reload_probe as gate

def answer(args, **kwargs):
    gate.calls.append(args)
    return '{"ok": true}'

def register(ctx):
    if gate.reloading.is_set():
        gate.entered.set()
        assert gate.release.wait(15)
    ctx.register_tool(name="lookup_probe", toolset="probe", handler=answer,
                      schema={"name": "lookup_probe", "description": "Probe", "parameters": {"type": "object"}})
"""


@pytest.fixture
def probe(tmp_path, monkeypatch):
    gate = types.ModuleType("reload_probe")
    gate.reloading, gate.entered, gate.release = threading.Event(), threading.Event(), threading.Event()
    gate.calls = []
    monkeypatch.setitem(sys.modules, gate.__name__, gate)
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "0")
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(tmp_path / "no-bundled"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    plugin = tmp_path / "plugins" / "probe"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: probe\nversion: 0.1.0\nprovides_tools: [lookup_probe]\n")
    (plugin / "__init__.py").write_text(PLUGIN)
    (tmp_path / "config.yaml").write_text("plugins:\n  enabled: [probe]\n")
    plugins._reset_plugin_managers_for_tests()
    try:
        plugins.discover_plugins()
        yield gate
    finally:
        plugins.get_plugin_manager().unload()
        plugins._reset_plugin_managers_for_tests()


def bridge(name, args, toolset="probe"):
    return json.loads(handle_function_call(name, args, enabled_toolsets=[toolset]))


@pytest.mark.parametrize(("name", "args"), [
    ("tool_search", {"queries": [NAME]}),
    ("tool_describe", {"names": [NAME]}),
    ("tool_call", CALL),
])
def test_lookup_during_reload(probe, name, args):
    assert NAME in bridge("tool_describe", {"names": [NAME]})["tools"]
    probe.reloading.set()
    reading = threading.Event()

    def read():
        reading.set()
        return bridge(name, args)

    with ThreadPoolExecutor(max_workers=2) as pool:
        reload = pool.submit(plugins.discover_plugins, force=True)
        try:
            assert probe.entered.wait(10)
            lookup = pool.submit(read)
            assert reading.wait(10)
            # Allow the lookup to reach the gap while registration is paused.
            wait([lookup], timeout=2)
        finally:
            probe.release.set()
        reload.result(timeout=10)
        answer = lookup.result(timeout=10)
    if name == "tool_call":
        assert answer == {"ok": True}
        assert probe.calls == [{}]
        assert "not available in this session" in bridge(name, args, "file")["error"]
        assert probe.calls == [{}]
    else:
        assert NAME in answer["tools"], answer


def test_reload_during_validation_does_not_dispatch_or_replay(probe, monkeypatch):
    """Even an identically named replacement cannot inherit a half-resolved call."""
    validate = deferral.validate_deferred_call_args

    def reload_after_validation(name, args):
        result = validate(name, args)
        plugins.discover_plugins(force=True)
        return result

    monkeypatch.setattr(deferral, "validate_deferred_call_args", reload_after_validation)
    answer = bridge("tool_call", CALL)
    assert "reloaded" in answer["error"]
    assert probe.calls == []
