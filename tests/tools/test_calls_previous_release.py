"""``tools.calls`` loads in a process whose cached ``tools.toolsets`` predates parked MCP selection.

A gateway or managed session worker that booted on v0.23.6 caches ``tools.toolsets`` during turn
warm-up, before ``is_parked_mcp_tool_selected`` existed, and first imports ``tools.calls`` from the
updated checkout on its next tool call after ``hermes update``.
"""

from __future__ import annotations

import importlib
import sys
import types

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

    assert calls._LEGACY_TOOL_ALIASES["cronjob"] == "cronjob_manage"
    assert calls.is_parked_mcp_tool_selected("mcp__demo__ping", "demo", None, None) is False


def test_tools_calls_binds_real_is_parked_mcp_tool_selected_on_current_tree():
    from tools import calls, toolsets

    assert calls.is_parked_mcp_tool_selected is toolsets.is_parked_mcp_tool_selected
