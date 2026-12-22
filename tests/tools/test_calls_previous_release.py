"""``tools.calls`` loads and runs in a process that booted on the previous release.

A gateway or managed session worker that booted on v0.23.6 caches ``tools.toolsets`` during turn
warm-up, before ``is_parked_mcp_tool_selected`` existed, and first imports ``tools.calls`` from the
updated checkout on its next tool call after ``hermes update``. One that booted on v1.0.8 likewise
holds that release's ``session_rules.recovery`` and connector modules.
"""

from __future__ import annotations

import importlib
import json
import sys
import types

import session_rules
import tools


def _v0236_toolsets(monkeypatch) -> None:
    current_calls = importlib.import_module("tools.calls")
    monkeypatch.setattr(tools, "calls", current_calls)
    monkeypatch.delitem(sys.modules, "tools.calls")

    real_toolsets = importlib.import_module("tools.toolsets")
    legacy = types.ModuleType("tools.toolsets")
    legacy._select_tool_names = real_toolsets._select_tool_names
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
