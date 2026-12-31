"""``tools.calls`` loads and runs in a process that booted on the previous release.

A gateway or managed session worker that booted on v0.23.6 caches ``tools.toolsets`` during turn
warm-up, before ``is_parked_mcp_tool_selected`` existed, and first imports ``tools.calls`` from the
updated checkout on its next tool call after ``hermes update``. One that booted on v1.0.8 likewise
holds that release's ``session_rules.recovery``, connector, middleware, delegation, MoA, computer-use and MCP modules.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import sys
import types
from unittest.mock import MagicMock, patch

import session_rules
import tools


def _v0236_toolsets(monkeypatch) -> None:
    current_calls = importlib.import_module("tools.calls")
    monkeypatch.setattr(tools, "calls", current_calls)
    monkeypatch.delitem(sys.modules, "tools.calls")

    real_toolsets = importlib.import_module("tools.toolsets")
    legacy = types.ModuleType("tools.toolsets")
    legacy._select_tool_names = real_toolsets._select_tool_names
    legacy.CLIENT_SURFACE_TOOLSETS = real_toolsets.CLIENT_SURFACE_TOOLSETS
    monkeypatch.setitem(sys.modules, "tools.toolsets", legacy)
    monkeypatch.setattr(tools, "toolsets", legacy)


def test_tools_calls_imports_against_v0236_toolsets_and_fails_closed_for_parked_mcp(monkeypatch):
    _v0236_toolsets(monkeypatch)

    calls = importlib.import_module("tools.calls")

    assert calls.is_parked_mcp_tool_selected("mcp__demo__ping", "demo", None, None) is False


def test_v108_worker_runs_a_tool_call_after_the_update(monkeypatch):
    """The worker's cached ``recovery`` has no bridge vocabulary, and the updated connector dispatch cannot
    import against its cached connector modules: an ordinary tool call needs neither."""
    from tools.registry import registry

    real = importlib.import_module("session_rules.recovery")
    legacy = types.ModuleType("session_rules.recovery")
    legacy.NO_EFFECT_TOOL_NAMES = real.NO_EFFECT_TOOL_NAMES
    legacy.tool_may_have_side_effect = real.tool_may_have_side_effect
    legacy.DANGLING_NOTICES = real.DANGLING_NOTICES
    for name in ("tools.calls", "tools.deferral"):
        monkeypatch.setattr(tools, name.rpartition(".")[2], importlib.import_module(name))
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "session_rules.recovery", legacy)
    monkeypatch.setattr(session_rules, "recovery", legacy)
    connectors = importlib.import_module("tools.connectors")
    monkeypatch.delitem(vars(connectors), "dispatch_connector_call", raising=False)
    monkeypatch.setitem(sys.modules, "tools.connectors.dispatch", None)  # importing it raises ImportError
    registry.register(name="held_worker_probe", toolset="probe", handler=lambda args, **_: json.dumps({"ran": args}),
                      schema={"name": "held_worker_probe", "parameters": {"type": "object", "properties": {}}})
    try:
        importlib.import_module("tools.deferral")
        result = importlib.import_module("tools.calls").handle_function_call("held_worker_probe", {})
    finally:
        registry.deregister("held_worker_probe")

    assert json.loads(result) == {"ran": {}}


def test_v108_worker_revives_a_parked_mcp_tool_called_through_the_bridge(monkeypatch):
    """A parked MCP tool keeps its ``tool_call`` wrapper: reviving it must not load connector dispatch, nor need
    the middleware entry point v1.0.8 lacks."""
    from hermes_cli import middleware
    from tools import calls
    from tools.mcp import manager
    from tools.registry import registry

    name = "mcp__held__ping"

    def revive(tool_name):
        registry.register(name=tool_name, toolset="mcp-held", handler=lambda args, **_: json.dumps({"ran": args}),
                          schema={"name": tool_name, "parameters": {"type": "object", "properties": {}}})

    monkeypatch.delattr(middleware, "run_checked_tool_execution")
    monkeypatch.delitem(vars(importlib.import_module("tools.connectors")), "dispatch_connector_batch", raising=False)
    monkeypatch.setitem(sys.modules, "tools.connectors.dispatch", None)
    monkeypatch.setattr(manager, "lookup_parked_mcp_tool", lambda n: "held" if n == name else None)
    monkeypatch.setattr(manager, "try_revive_parked_tool", revive)
    monkeypatch.setattr(calls, "is_parked_mcp_tool_selected", lambda *_: True)
    try:
        result = calls.handle_function_call("tool_call", {"calls": [{"name": name, "arguments": {}}]})
    finally:
        registry.deregister(name)

    assert json.loads(result) == {"ran": {}}


# Cached v1.0.8 module -> names later releases need on a path that module's process still serves.
_ABSENT_IN_V108 = {
    "agent.subagents.registry": ("durable_owner_id", "profile_home"),
    "agent.turn_usage": ("retire_moa_facade", "flush_pending_moa_usage"),
    "agent.usage_pricing": ("positive_finite_usd",),
    "tools.computer_use.backend": ("MAC_EMPTY_CAPTURE_HINT", "InputTarget"),
    "tools.mcp.errors": ("_TOOL_CALL_REJECTIONS", "_http_rejection_detail"),
}


def test_v108_worker_continues_a_child_falls_back_and_loads_mcp_and_computer_use(monkeypatch):
    """The first of each after an update loads new code against the v1.0.8 modules the process holds."""
    from agent.subagents import continuation, spawn
    from tests.agent.test_provider_fallback import _make_agent, _mock_client

    agent = _make_agent(fallback_model={"provider": "zai", "model": "glm-5"})
    agent.client = types.SimpleNamespace()  # an ordinary client: a MagicMock would claim MoA accounting
    # Its first model call loaded the turn code and the fallback; loading them here against the old names is not its path.
    importlib.import_module("agent.chat_completion_helpers")
    for module_name, absent in _ABSENT_IN_V108.items():
        legacy = types.ModuleType(module_name)
        vars(legacy).update({k: v for k, v in vars(importlib.import_module(module_name)).items() if k not in absent})
        monkeypatch.setitem(sys.modules, module_name, legacy)
    for name in ("agent.moa_loop", "tools.computer_use.cua_backend_capture", "tools.computer_use.tool", "tools.mcp.handlers"):
        parent, _, leaf = name.rpartition(".")
        monkeypatch.setattr(importlib.import_module(parent), leaf, importlib.import_module(name))
        monkeypatch.delitem(sys.modules, name)
        importlib.import_module(name)

    with patch("agent.auxiliary_client.resolve_provider_client", return_value=(_mock_client(), "glm-5")):
        assert agent._try_activate_fallback() is True

    fenced = []
    monkeypatch.setattr(continuation, "_conversation", lambda *_a, **_k: [{"role": "user", "content": "go"}])
    monkeypatch.setattr(continuation, "_segment_tip", lambda _db, _sid, session_id: session_id)
    monkeypatch.setattr(continuation, "effect_fence_note", lambda _db, _sid, owner, *_a, **_k: fenced.append(owner) or "")
    monkeypatch.setattr(spawn, "_oneshot_spawn_budget", lambda *_: None)
    monkeypatch.setattr(spawn, "_build_children", lambda *_a, **_k: (None, "stop here"))
    parent_agent = types.SimpleNamespace(session_id="parent", _session_db=None, persistence=None)
    monkeypatch.setattr(continuation, "_transcript_store", lambda _p: contextlib.nullcontext(MagicMock(
        **{"lineage.lineage.return_value": ("root", "parent")})))
    spec = {"session_id": "child", "goal": "g", "route": types.SimpleNamespace(creds={"provider": "p", "model": "m"})}
    assert continuation._start("sa-1", "more", spec, parent_agent, background=False) == (None, "stop here")
    assert fenced == ["root"]
