"""Small-model slips the tool_search bridge absorbs: singular keys, wrong tool names, plural args,
and MCP tools pinned visible with ``keep_visible``."""

import json

import pytest

from tools import tool_search as ts

KNOWN = [
    "mcp__shodan__search", "mcp__shodan__count", "mcp__shodan__host", "mcp__shodan__cve",
    "mcp__shodan__cve_list", "mcp__shodan__alert_list", "mcp__shodan__alert_info",
    "mcp__mcp_brasil__ibge_consultar_agregado", "mcp__mcp_brasil__senado_consultar_materia",
]


@pytest.mark.parametrize("wrong, right", [
    ("mcp__shodan__shodan_search", "mcp__shodan__search"),       # server repeated in the tool part
    ("shodan_search", "mcp__shodan__search"),                    # bare name with server prefix
    ("shodan_host_count", None),                                 # ambiguous/unknown stays an error
    ("ibge_consultar_agregado", "mcp__mcp_brasil__ibge_consultar_agregado"),  # bare suffix
    ("mcp__shodan__alerts_list", "mcp__shodan__alert_list"),     # plural typo
    ("mcp__shodan__search", "mcp__shodan__search"),              # already right
    ("mcp__other__search", None),                                # unknown server
    ("totally_unknown", None),
])
def test_resolve_tool_alias(wrong, right):
    assert ts.resolve_tool_alias(wrong, KNOWN) == right


def test_tool_search_accepts_singular_query_key():
    items, err = ts._string_list_arg({"query": "shodan"}, "queries", dedupe=False, max_items=7, retry_hint="")
    assert err is None and items == ["shodan"]
    items, err = ts._string_list_arg({"name": "mcp__shodan__host"}, "names", dedupe=True, max_items=7, retry_hint="")
    assert err is None and items == ["mcp__shodan__host"]
    _, err = ts._string_list_arg({}, "queries", dedupe=False, max_items=7, retry_hint="")
    assert "queries is required" in json.loads(err)["error"]


def test_repair_arg_aliases_fills_required_from_plural(monkeypatch):
    from tools.registry import registry
    schema = {"name": "mcp__shodan__count", "parameters": {
        "type": "object", "properties": {"query": {"type": "string"}, "facets": {"type": "string"}},
        "required": ["query"]}}
    monkeypatch.setattr(registry, "get_schema", lambda name: schema)
    fixed = ts.repair_arg_aliases("mcp__shodan__count", {"queries": ["product:nginx", "country:BR"], "facets": "org:5"})
    assert fixed == {"query": "product:nginx country:BR", "facets": "org:5"}
    # Never overwrites an argument the model did send.
    assert ts.repair_arg_aliases("mcp__shodan__count", {"query": "a", "queries": ["b"]}) == {"query": "a", "queries": ["b"]}


def test_keep_visible_config_and_classification():
    config = ts.ToolSearchConfig.from_raw({"keep_visible": ["mcp__shodan__search", " mcp__shodan__count ", ""]})
    assert config.keep_visible == frozenset({"mcp__shodan__search", "mcp__shodan__count"})
    assert ts.ToolSearchConfig.from_raw({"keep_visible": "a, b"}).keep_visible == frozenset({"a", "b"})
    assert ts.ToolSearchConfig.from_raw({}).keep_visible == frozenset()
    assert not ts.is_deferrable_tool_name("mcp__shodan__search", frozenset(), config.keep_visible)
    defs = [{"type": "function", "function": {"name": "mcp__shodan__search", "parameters": {}}}]
    visible, deferrable = ts.classify_tools(defs, frozenset(), config.keep_visible)
    assert [d["function"]["name"] for d in visible] == ["mcp__shodan__search"] and deferrable == []
