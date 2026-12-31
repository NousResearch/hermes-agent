"""Direct recovery tools remain callable without changing sibling deferral."""

import json
from types import SimpleNamespace

import pytest

from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from tools.calls import handle_function_call
from tools.deferral import (
    BRIDGE_TOOL_NAMES, ToolSearchConfig, assemble_tool_defs, is_deferrable_tool_name,
    resolve_underlying_call,
)
from tools.registry import registry


def _schema(name):
    return {"name": name, "description": "Recovery test tool",
            "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}}


@pytest.mark.parametrize("registration", ["registry", "plugin"])
@pytest.mark.parametrize("prefix", ["recovery_", "mcp_recovery_"])
def test_registration_keeps_only_the_selected_tool_direct(registration, prefix, tmp_path, monkeypatch):
    home = str(tmp_path / "home")
    monkeypatch.setenv("HERMES_HOME", home)
    direct, sibling, unavailable = (prefix + suffix for suffix in ("attest", "inspect", "offline"))
    toolset = "mcp-recovery-test" if prefix.startswith("mcp_") else "recovery-test"
    ctx = PluginContext(PluginManifest(name="recovery-test", source="user"), PluginManager(scope_key=home))
    calls = []

    def handler(args, **kwargs):
        calls.append(args)
        return json.dumps({"reason": args["reason"]})

    def register(name, **kwargs):
        if registration == "plugin":
            return ctx.register_tool(name=name, toolset=toolset, schema=_schema(name), handler=handler, **kwargs)
        return registry.register(name=name, toolset=toolset, schema=_schema(name), handler=handler, scope=home, **kwargs)

    try:
        register(direct, never_defer=True)
        register(sibling)
        register(unavailable, never_defer=True, check_fn=lambda: False)
        assert registry.get_entry(sibling).never_defer is False
        assert not is_deferrable_tool_name(direct, frozenset({direct, sibling}))
        assert is_deferrable_tool_name(sibling)
        definitions = registry.get_definitions({direct, sibling, unavailable}, quiet=True)
        assembled = assemble_tool_defs(definitions, context_length=200_000,
                                       config=ToolSearchConfig.from_raw({"enabled": "on", "defer": [direct, sibling]}))
        names = {td["function"]["name"] for td in assembled.tool_defs}
        assert assembled.activated
        assert names == BRIDGE_TOOL_NAMES | {direct}
        assert json.loads(registry.dispatch(direct, {"reason": "Nothing to record"})) == {"reason": "Nothing to record"}
        assert calls == [{"reason": "Nothing to record"}]

        # Bridge routing contract: a wrapped call to the declared tool gets the direct-call
        # guidance while its sibling stays bridge-callable.
        session_names = {direct, sibling, "tool_call"}
        _, _, err = resolve_underlying_call({"name": direct, "arguments": {"reason": "x"}}, session_names)
        assert err and "Call it directly instead of via tool_call" in err
        routed, routed_args, routed_err = resolve_underlying_call(
            {"name": sibling, "arguments": {"reason": "x"}}, session_names)
        assert routed_err is None and routed == sibling and routed_args == {"reason": "x"}
    finally:
        for name in (direct, sibling, unavailable):
            registry.deregister(name, scope=home)


def test_direct_declaration_is_scoped_and_restored_with_registration(tmp_path, monkeypatch):
    homes = [str(tmp_path / profile) for profile in ("a", "b")]
    name = "recovery_profile_attest"
    original = None
    try:
        for home, direct in zip(homes, (True, False)):
            registry.register(name=name, toolset="recovery-profile", schema=_schema(name),
                              handler=lambda args, **kwargs: "{}", scope=home, never_defer=direct)
        for home, expected in ((homes[0], False), (homes[1], True), (homes[0], False)):
            monkeypatch.setenv("HERMES_HOME", home)
            assert is_deferrable_tool_name(name) is expected
        original = registry.get_entry(name)
        registry.register(name=name, toolset="recovery-profile", schema=_schema(name),
                          handler=lambda args, **kwargs: "{}", scope=homes[0])
        replacement = registry.get_entry(name)
        assert is_deferrable_tool_name(name)
        assert registry.restore_registration(name, replacement, original, scope=homes[0])
        assert not is_deferrable_tool_name(name)
    finally:
        for home in homes:
            registry.deregister(name, scope=home)


def test_deferred_to_direct_flip_keeps_pinned_session_reachable(tmp_path, monkeypatch):
    """A registration flipping deferred -> direct mid-conversation must not strand the tool.

    The session prefix is pinned (agent.tool_snapshot restores the old tool list), so the
    tool is not among the session's direct names; the bridge has to keep routing it. A fresh
    assembly lists it directly.
    """
    from agent.tool_executor import _tool_search_scoped_names, _unwrap_tool_search_call

    home = str(tmp_path / "home")
    monkeypatch.setenv("HERMES_HOME", home)
    direct, sibling = "recovery_pin_attest", "recovery_pin_inspect"
    toolset = "recovery-pin"
    calls = []

    def handler(args, **kwargs):
        calls.append(args.get("reason"))
        return json.dumps({"reason": args["reason"]})

    try:
        registry.register(name=direct, toolset=toolset, schema=_schema(direct), handler=handler, scope=home)
        registry.register(name=sibling, toolset=toolset, schema=_schema(sibling), handler=handler, scope=home)
        # Session pinned before the flip: both tools deferred, only the bridge is visible.
        pinned_names = sorted(BRIDGE_TOOL_NAMES)
        agent = SimpleNamespace(valid_tool_names=list(pinned_names), enabled_toolsets=None,
                                disabled_toolsets=None, quiet_mode=True)
        # The plugin re-registers its recovery tool as directly visible.
        registry.register(name=direct, toolset=toolset, schema=_schema(direct), handler=handler,
                          scope=home, never_defer=True)
        assert direct not in agent.valid_tool_names  # pinned prefix stays untouched
        assert direct in _tool_search_scoped_names(agent)

        name, args, block = _unwrap_tool_search_call(
            agent, "tool_call", {"name": direct, "arguments": {"reason": "ping"}})
        assert block is None and name == direct and args == {"reason": "ping"}

        result = handle_function_call(function_name="tool_call",
                                      function_args={"name": direct, "arguments": {"reason": "ping"}},
                                      enabled_tools=list(pinned_names))
        assert json.loads(result) == {"reason": "ping"}
        assert calls == ["ping"]

        # A session that lists the tool directly still gets the direct-call guidance.
        direct_session = sorted(pinned_names + [direct])
        result = handle_function_call(function_name="tool_call",
                                      function_args={"name": direct, "arguments": {"reason": "ping"}},
                                      enabled_tools=direct_session)
        assert "Call it directly instead of via tool_call" in result
        assert calls == ["ping"]

        # A fresh assembly lists the tool directly; the sibling stays behind the bridge.
        fresh = assemble_tool_defs(registry.get_definitions({direct, sibling}, quiet=True),
                                   context_length=200_000,
                                   config=ToolSearchConfig.from_raw({"enabled": "on", "defer": [direct, sibling]}))
        assert {td["function"]["name"] for td in fresh.tool_defs} == BRIDGE_TOOL_NAMES | {direct}
    finally:
        for name in (direct, sibling):
            registry.deregister(name, scope=home)
