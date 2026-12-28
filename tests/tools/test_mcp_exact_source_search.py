"""A known MCP source needs one scoped search call, not repeated describe calls."""
import json
from unittest.mock import Mock

import pytest

from tools import calls, deferral
from tools.registry import registry
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.mcp.manager import discover_mcp_tools


def _call(server, queries=None, **kw):
    return json.loads(calls.handle_function_call(
        function_name="tool_search",
        function_args={"server": server, "queries": queries or [], **kw},
        enabled_toolsets=["mcp-exact-editor"]))


def test_configured_granted_server_search_returns_schema_without_extra_lookup(hermes_home, monkeypatch):
    with reset_mcp_state(), RunningFakeHttpMcpServer() as server:
        hermes_home.write_config({"mcp_servers": {
            "exact-editor": {"url": server.url, "tools": {"include": ["read_item", "structured_http"],
                                                          "resources": False, "prompts": False}},
            "excluded-editor": {"url": server.url, "tools": {"include": ["write_item"],
                                                            "resources": False, "prompts": False}},
        }})
        discover_mcp_tools()
        # Existing profile toolsets and filters are still the only authority.
        assert registry.get_entry("mcp__exact_editor__read_item") is not None
        assert registry.get_entry("mcp__excluded_editor__write_item") is not None
        assert registry.get_entry("mcp__exact_editor__write_item") is None
        monkeypatch.setattr(deferral, "search_connectors", Mock(side_effect=AssertionError("hosted search")))
        before = list(server.faults.methods_seen)
        whole = _call("exact-editor")
        assert whole["total_available"] == 2
        expected = {"mcp__exact_editor__read_item", "mcp__exact_editor__structured_http"}
        assert set(whole["tools"]) == expected
        read = "mcp__exact_editor__read_item"
        schema = whole["tools"][read]["schema"]
        described = json.loads(calls.handle_function_call(
            function_name="tool_describe", function_args={"names": [read]},
            enabled_toolsets=["mcp-exact-editor"]))
        assert schema == described["tools"][read]
        assert _call("exact-editor", ["read item"], limit=1)["results"][0]["matches"] == [read]
        first = _call("exact-editor", limit=1)
        second = _call("exact-editor", limit=1, offset=first["results"][0]["next_offset"])
        assert set(first["tools"]) | set(second["tools"]) == expected
        assert set(first["tools"]).isdisjoint(second["tools"])
        assert "next_offset" not in second["results"][0]
        for unavailable in ("excluded-editor", "unconfigured-editor"):
            result = _call(unavailable)
            assert result["total_available"] == 0
            assert result["tools"] == {}
            assert result["results"][0]["hint"].endswith("Do not retry.")
        assert list(server.faults.methods_seen) == before


def _schema(name, *, large=False):
    function = {"name": name, "description": "Read item.",
                "parameters": {"type": "object", "properties": {"x": {
                    "type": "string", "description": "x" * (40000 if large else 10)}}}}
    return {"type": "function", "function": function}


def test_server_scope_budget_and_no_global_enumeration(monkeypatch):
    key = "budget-editor"
    rows = [_schema(f"mcp__budget_editor__read_{i:02}", large=i == 0) for i in range(14)]
    for row in rows:
        registry.register(name=row["function"]["name"], handler=lambda args: "{}",
                          schema=row, toolset=f"mcp-{key}")
    # Production registration route above establishes authority. Here assert the inventory
    # itself needs only exact lookup on those supplied scoped definitions.
    monkeypatch.setattr(registry, "get_all_entries", Mock(side_effect=AssertionError("enumeration")))
    monkeypatch.setattr(registry, "get_all_tool_names", Mock(side_effect=AssertionError("enumeration")))
    monkeypatch.setattr(deferral, "search_connectors", Mock(side_effect=AssertionError("network")))
    config = deferral.ToolSearchConfig.from_raw({})
    result = json.loads(deferral.dispatch_tool_search(
        {"server": key, "queries": [], "limit": 999}, current_tool_defs=rows, config=config))
    assert result["total_available"] == 14
    assert len(result["tools"]) == 10
    assert result["results"][0]["next_offset"] == 10
    assert result["tools"]["mcp__budget_editor__read_00"].get("schema_omitted")
    assert result["tools"]["mcp__budget_editor__read_01"].get("schema")
    page2 = json.loads(deferral.dispatch_tool_search(
        {"server": key, "queries": [], "offset": 10}, current_tool_defs=rows, config=config))
    assert len(page2["tools"]) == 4
    assert "next_offset" not in page2["results"][0]
    for malformed in ({"server": "*", "queries": []}, {"server": key, "queries": [], "offset": -1},
                      {"server": key, "queries": ["read"], "offset": 1}):
        body = json.loads(deferral.dispatch_tool_search(
            malformed, current_tool_defs=rows, config=config))
        assert not body.get("tools")
