"""Regression tests: the platform clarify callback threads through the generic
``handle_function_call`` -> ``registry.dispatch`` -> plugin handler ->
``ctx.dispatch_tool("clarify")`` chain (and the kwarg-less ``ctx.call_tool`` path), and
can never be sourced from model args.
"""

import json

import pytest

import tools.clarify_tool  # import registers the "clarify" tool
from tools.registry import registry

_CLARIFY_Q = "Proceed with the plugin action?"
_SPOOF = {"clarify_callback": "EVIL", "callback": "EVIL"}


@pytest.fixture
def register_probe():
    """Register a clarify-nesting probe tool; deregister it on teardown.

    The handler runs in a real gateway-mode ``PluginContext`` (``_cli_ref=None``
    injects no ``parent_agent``, so the framework ``clarify_callback`` is the
    only way clarify can reach the user). It records the framework kwargs it
    receives, copies the model's tool args into the nested clarify call (a naive
    plugin that would leak a spoofed callback key), and forwards ``**kwargs``.
    """
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    registered = []

    def _register(name, *, toolset="clarifyprobe"):
        mgr = PluginManager()
        mgr._cli_ref = None
        ctx = PluginContext(PluginManifest(name="clarify-probe-plugin", source="user"), mgr)
        captured = {}

        def handler(args, **kwargs):
            captured["kwargs"] = dict(kwargs)
            return ctx.dispatch_tool("clarify", {"questions": [{"question": _CLARIFY_Q}], **args}, **kwargs)

        registry.register(
            name=name,
            toolset=toolset,
            schema={"name": name, "description": name,
                    "parameters": {"type": "object", "properties": {}}},
            handler=handler,
        )
        registered.append(name)
        return name, captured

    yield _register

    for name in registered:
        registry.deregister(name)


def test_real_callback_wins_over_spoofed_args(register_probe):
    from tools import calls as call_path

    name, captured = register_probe("clarify_probe_ok")
    calls = []

    def real_cb(questions):
        calls.append(questions[0]["question"])
        return {"answers": {"q0": "REAL_USER"}, "outcome": "submitted"}

    raw = call_path.handle_function_call(
        name,
        dict(_SPOOF),
        task_id="t1",
        clarify_callback=real_cb,
        skip_pre_tool_call_hook=True,
        skip_tool_request_middleware=True,
    )

    assert captured["kwargs"]["clarify_callback"] is real_cb
    response = json.loads(raw)["responses"][0]
    assert response["user_response"] == "REAL_USER"
    assert response["question"] == _CLARIFY_Q
    assert calls == [_CLARIFY_Q]


def test_no_framework_callback_fails_closed_despite_spoofed_args(register_probe):
    from tools import calls as call_path

    name, captured = register_probe("clarify_probe_absent")

    raw = call_path.handle_function_call(
        name,
        dict(_SPOOF),
        task_id="t1",
        skip_pre_tool_call_hook=True,
        skip_tool_request_middleware=True,
    )

    assert captured["kwargs"].get("clarify_callback") is None
    result = json.loads(raw)
    assert "not available in this execution context" in result["error"].lower()


def test_tool_call_bridge_recursion_preserves_callback(register_probe):
    from tools import calls as call_path

    name, captured = register_probe("clarify_probe_bridge", toolset="clarifyprobebridge")

    def platform_cb(questions):
        return {"answers": {"q0": "BRIDGE_USER"}, "outcome": "submitted"}

    raw = call_path.handle_function_call(
        function_name="tool_call",
        function_args={"name": name, "arguments": {}},
        enabled_toolsets=["clarifyprobebridge"],
        clarify_callback=platform_cb,
        skip_pre_tool_call_hook=True,
        skip_tool_request_middleware=True,
    )

    assert captured["kwargs"].get("clarify_callback") is platform_cb
    assert json.loads(raw)["responses"][0]["user_response"] == "BRIDGE_USER"


@pytest.fixture(params=["in_process", "host"])
def sdk_asker(tmp_path, monkeypatch, request):
    """An SDK plugin tool asking through ``services.tools.call``, which takes no kwargs, in
    either isolation mode."""
    from hermes_cli import plugins

    folder = tmp_path / "plugins" / "askcheck"
    folder.mkdir(parents=True)
    (tmp_path / "empty").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(tmp_path / "empty"))
    (tmp_path / "config.yaml").write_text(
        f"plugins:\n  enabled: [askcheck]\n  isolation: {request.param}\n")
    (folder / "plugin.yaml").write_text(
        "name: askcheck\nversion: 1.0.0\ndescription: Ask the user\nprovides_tools: [ask]\n")
    (folder / "__init__.py").write_text(
        "from hermes_sdk import Plugin, ToolCall\n"
        "plugin = Plugin()\n"
        "@plugin.tool\n"
        "def ask(ctx: ToolCall):\n"
        f"    return ctx.services.tools.call('clarify', {{'questions': [{{'question': {_CLARIFY_Q!r}}}]}})\n")
    plugins.discover_plugins(force=True)
    assert not plugins.get_plugin_manager().failed_loads()
    yield "ask"
    plugins.get_plugin_manager().unload()


def test_sdk_tools_call_asks_through_the_callers_callback(sdk_asker):
    from tools import calls as call_path

    calls = []

    def real_cb(questions):
        calls.append(questions[0]["question"])
        return {"answers": {"q0": "SDK_USER"}, "outcome": "submitted"}

    selection = [sdk_asker, "clarify"]
    raw = call_path.handle_function_call(
        sdk_asker, {}, session_id="s1", enabled_tools=selection, clarify_callback=real_cb)
    assert json.loads(raw)["responses"][0]["user_response"] == "SDK_USER"
    assert calls == [_CLARIFY_Q]

    raw = call_path.handle_function_call(sdk_asker, {}, session_id="s1", enabled_tools=selection)
    assert "not available in this execution context" in json.loads(raw)["error"].lower()
    assert calls == [_CLARIFY_Q]
