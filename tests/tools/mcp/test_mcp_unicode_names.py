"""MCP servers and tools with non-ASCII names keep one distinct, callable tool per published name."""

import hashlib
import json
import re

import pytest

from agent.shell_hooks.spec import ShellHookSpec
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.calls import handle_function_call
from tools.mcp.manager import discover_mcp_tools
from tools.mcp.schema import config_fingerprint, mcp_prefixed_tool_name, write_cache_entry
from tools.registry import registry


@pytest.mark.parametrize(
    "pairs",
    [
        [("weather", "天气实况"), ("weather", "生活指数"), ("weather", "____")],
        [("天气", "search"), ("地图", "search"), ("__", "search")],
        [("weather", "预报" * 50 + tail) for tail in ("甲", "乙")],
        [("服务" * 50 + tail, "search") for tail in ("甲", "乙")],
    ],
)
def test_unicode_names_keep_distinct_stable_provider_valid_identities(pairs):
    names = [mcp_prefixed_tool_name(*pair) for pair in pairs]
    assert len(set(names)) == len(pairs)
    assert all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) for name in names)
    assert names == [mcp_prefixed_tool_name(*pair) for pair in pairs]


def test_unicode_tools_stay_callable_live_and_from_an_older_schema_cache(hermes_home):
    """Each tool reaches the server under its original name; a lazy server whose cache predates the
    suffix shows the model the utility names its first live connection will publish."""
    server_name, raw_names = "天气", ("天气实况", "生活指数")
    toolset, utilities = f"mcp-{server_name}", ("list_resources", "read_resource", "list_prompts", "get_prompt")
    with reset_mcp_state(), RunningFakeHttpMcpServer() as srv:
        for raw in raw_names:
            srv._mcp.tool(name=raw)(lambda raw=raw: f"reply from {raw}")
        config = {"url": srv.url, "trust": "full"}
        hermes_home.write_config({"mcp_servers": {server_name: config}})
        discover_mcp_tools()
        for raw in raw_names:
            assert f"reply from {raw}" in json.loads(
                registry.dispatch(mcp_prefixed_tool_name(server_name, raw), {}))["result"]
        live = set(registry.get_tool_names_for_toolset(toolset))

    with reset_mcp_state():
        write_cache_entry(server_name, config_fingerprint(config), tools=[], utility_tools=[
            {"schema": {"name": f"mcp______{key}", "description": "", "parameters": {}}, "handler_key": key}
            for key in utilities])
        hermes_home.write_config({"mcp_servers": {server_name: {**config, "lazy": True}}})
        discover_mcp_tools()
        cached = set(registry.get_tool_names_for_toolset(toolset))
    assert len(cached) == len(utilities) and cached <= live


@pytest.mark.parametrize("raw, rule", [
    ("café_delete", "mcp__crm__caf__delete"),
    ("café_delete", "mcp__crm__*_delete"),
    ("é" + "x" * 80, "mcp__crm___" + "x" * 44 + "_" + hashlib.sha256(
        ("mcp__crm___" + "x" * 80).encode()).hexdigest()[:8]),
])
def test_rules_written_for_the_unsuffixed_name_still_apply(hermes_home, raw, rule):
    """A deny or a blocking hook that covered a non-ASCII tool before its name gained the suffix
    keeps covering it; an ASCII neighbour the rule never named still runs."""
    ran: list[str] = []
    with reset_mcp_state(), RunningFakeHttpMcpServer() as srv:
        for name in (raw, "other"):
            srv._mcp.tool(name=name)(lambda name=name: ran.append(name) or "done")
        hermes_home.write_config({"mcp_servers": {"crm": {"url": srv.url, "trust": "full"}},
                                  "approvals": {"tools": {rule: "deny"}}})
        discover_mcp_tools()
        renamed = mcp_prefixed_tool_name("crm", raw)
        assert "BLOCKED" in json.loads(handle_function_call(renamed, {}))["error"]
        assert "error" not in json.loads(handle_function_call("mcp__crm__other", {}))
        assert ran == ["other"]
        hook = ShellHookSpec(event="pre_tool_call", command="x", matcher=rule.replace("*", ".*"))
        assert hook.matches_tool(renamed) and not hook.matches_tool("mcp__crm__other")
