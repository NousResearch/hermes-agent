"""Framework kwargs parity; a nesting registry handler is not the sandbox.

The built-in execute_code consumes a smaller kwargs subset. These cases pin
forwarding into its registry seam, not support for clarify in the sandbox.
"""
import inspect
import json
from types import SimpleNamespace

import pytest
from tools import calls as call_path
from tools.registry import registry
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest


@pytest.mark.parametrize("name", ["clarify_parity_probe", "execute_code"])
@pytest.mark.parametrize("present", [False, True])
def test_registry_framework_callback_and_nested_clarify(monkeypatch, name, present):
    manager = PluginManager()
    manager._cli_ref = None
    ctx = PluginContext(PluginManifest(name="parity-probe", source="user"), manager)
    captured = {}
    calls = []

    def callback(questions):
        calls.append(questions[0]["question"])
        return {"answers": {"q0": "REAL_USER"}, "outcome": "submitted"}

    def handler(args, **kwargs):
        captured.update(kwargs)
        return ctx.dispatch_tool("clarify", {
            "questions": [{"question": "Proceed?"}], "callback": "SPOOF", "clarify_callback": "SPOOF",
        }, **kwargs)

    entry = registry.get_entry(name)
    if entry is None:
        registry.register(name=name, toolset="parityprobe", schema={
            "name": name, "description": "probe", "parameters": {"type": "object", "properties": {}},
        }, handler=handler)
    else:
        monkeypatch.setattr(entry, "handler", handler)
    try:
        cb = callback if present else None
        raw = call_path._execute_tool(name, {}, {}, call_path.CallIds(task_id="isolated"),
            user_task="task", enabled_tools=["terminal"],
            clarify_callback=cb, skip_tool_execution_middleware=True)
        assert ("clarify_callback" in captured) is present
        if present:
            assert captured["clarify_callback"] is callback
            assert json.loads(raw)["responses"][0]["user_response"] == "REAL_USER"
            assert calls == ["Proceed?"]
        else:
            assert "not available in this execution context" in json.loads(raw)["error"].lower()
            assert calls == []
        if name == "execute_code":
            assert captured["enabled_tools"] == ["terminal"]
            assert "user_task" not in captured
        else:
            assert captured["user_task"] == "task"
    finally:
        if entry is None:
            registry.deregister(name)


@pytest.mark.parametrize("kind", ["sequential", "concurrent"])
def test_tool_calls_run_beside_the_call_path_of_an_older_release(tmp_path, monkeypatch, kind):
    """A CLI or TUI that loaded ``tools.calls`` before ``hermes update`` (a plugin that imports ``model_tools`` loads
    it) takes the executor from the new files on its first tool call, so the executor may use neither a name nor an
    argument that the older module lacks."""
    from agent import tool_executor
    from tests.agent.test_sequential_tool_timeout import _make_agent

    current = call_path.handle_function_call
    signature = inspect.signature(current)
    older = signature.replace(parameters=[p for name, p in signature.parameters.items() if name != "clarify_callback"])

    def handle(*args, **kwargs):
        older.bind(*args, **kwargs)  # TypeError for an argument that release does not take
        return current(*args, **kwargs)

    handle.__signature__ = older
    monkeypatch.setattr(call_path, "handle_function_call", handle)
    for added in ("PostToolCallOnce", "bind_post_tool_call_once"):
        monkeypatch.delattr(call_path, added, raising=False)
    name, messages, agent = "older_calls_probe", [], _make_agent(tmp_path)
    agent.clarify_callback, agent.valid_tool_names = (lambda questions: pytest.fail("asked")), {name}
    registry.register(name=name, toolset=name, handler=lambda args, **kwargs: json.dumps({"ok": True}), schema={
        "name": name, "description": name, "parameters": {"type": "object", "properties": {}}})
    calls = [SimpleNamespace(id=f"c{i}", type="function", function=SimpleNamespace(name=name, arguments="{}"))
             for i in range(2)]
    try:
        getattr(tool_executor, f"execute_tool_calls_{kind}")(agent, SimpleNamespace(tool_calls=calls), messages, "task")
    finally:
        registry.deregister(name)
    assert [json.loads(message["content"]) for message in messages] == [{"ok": True}] * 2
