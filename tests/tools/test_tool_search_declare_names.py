"""``tools.tool_search.declare_names``: deferred tools get name-only stubs in tools[].

A server that holds tool calls to a grammar of the declared names cannot emit an undeclared
name: a bare-name call to a deferred tool is completed into a *different* declared tool
(``cronjob_manage`` -> ``clarify``). Declaring the name keeps the call intact; the stub call
then routes through the ``tool_call`` bridge like any bare-name deferred call (#130153).
"""

from __future__ import annotations

import pytest

from tools.tool_search import (
    ToolSearchConfig, assemble_tool_defs, is_name_stub, name_stub_schemas)


def _td(name: str, description: str = "", properties: dict | None = None) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description or f"{name} tool",
        "parameters": {"type": "object", "properties": properties or {}, "required": []}}}


_DEFS = [_td("terminal", "Run shell"), _td("clarify", "Ask the user"),
         _td("cronjob_manage", "Schedule agent tasks", {"action": {"type": "string"}}),
         _td("process_manage", "Manage background processes", {"action": {"type": "string"}})]


def _cfg(**extra) -> ToolSearchConfig:
    return ToolSearchConfig.from_raw({"enabled": "on", "defer": ["cronjob_manage", "process_manage"],
                                      **extra})


def _names(result) -> list[str]:
    return [t["function"]["name"] for t in result.tool_defs]


@pytest.mark.parametrize("raw, expected", [
    ({}, False), ({"declare_names": True}, True), ({"declare_names": "on"}, True),
    ({"declare_names": "yes"}, True), ({"declare_names": False}, False),
    ({"declare_names": "bogus"}, False),
])
def test_config_parsing(raw, expected):
    assert ToolSearchConfig.from_raw({"enabled": "on", **raw}).declare_names is expected


def test_off_by_default_adds_no_stubs():
    result = assemble_tool_defs(_DEFS, context_length=200_000, config=_cfg())
    assert result.activated and result.tier == 1 and result.declared_names == 0
    assert "cronjob_manage" not in _names(result)
    assert not any(is_name_stub(t) for t in result.tool_defs)


def test_on_declares_each_deferred_name_after_the_bridge():
    result = assemble_tool_defs(_DEFS, context_length=200_000, config=_cfg(declare_names=True))
    names = _names(result)
    assert result.declared_names == 2
    assert names == ["terminal", "clarify", "tool_search", "tool_describe", "tool_call",
                     "cronjob_manage", "process_manage"]
    stubs = [t for t in result.tool_defs if is_name_stub(t)]
    assert [t["function"]["name"] for t in stubs] == ["cronjob_manage", "process_manage"]
    # A stub never leaks the real schema, and declares no (empty) properties: a grammar reads
    # ``properties: {}`` as "no keys", which would strip the arguments to ``{}``.
    assert all(t["function"]["parameters"] == {"type": "object", "additionalProperties": True}
               for t in stubs)


def test_reassembly_is_idempotent_and_stubs_do_not_shadow_real_schemas():
    cfg = _cfg(declare_names=True)
    first = assemble_tool_defs(_DEFS, context_length=200_000, config=cfg)
    stale = [t for t in first.tool_defs if is_name_stub(t)]
    # Stale stubs beside the real defs are stripped, never classified as the tools themselves
    # (a stub must not shadow the real schema the bridge catalog is built from).
    again = assemble_tool_defs(stale + _DEFS, context_length=200_000, config=cfg)
    assert again.tool_defs == first.tool_defs and again.deferred_count == first.deferred_count


def test_tier_two_declares_nothing():
    """Over budget even names-only: stubs would cost more than the listing that overflowed."""
    many = _DEFS + [_td(f"mcp_tool_{i}", "x" * 200) for i in range(400)]
    cfg = ToolSearchConfig.from_raw({"enabled": "on", "declare_names": True,
                                     "defer": ["cronjob_manage", "process_manage",
                                               *[f"mcp_tool_{i}" for i in range(400)]],
                                     "threshold_pct": 0.1, "listing_max_tokens": 200})
    result = assemble_tool_defs(many, context_length=8_000, config=cfg)
    assert result.activated and result.tier == 2
    assert result.declared_names == 0 and not any(is_name_stub(t) for t in result.tool_defs)


def test_stub_bytes_are_stable():
    """tools[] is part of the cached prompt prefix: the same catalog yields identical stubs."""
    assert name_stub_schemas(_DEFS[2:]) == name_stub_schemas(_DEFS[2:])
