"""Tool Search bridge and the system prompt know the active context engine's tools (ticket 1080)."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.context_engine import ContextEngine
from agent import tool_executor
from agent.inline_tool_executors import context_engine_tool_defs
from tools import deferral as ts

ENGINE_TOOL = {"type": "function", "function": {
    "name": "context_ops",
    "description": "Fold, drop or summarize context blocks of the managed conversation.",
    "parameters": {"type": "object", "properties": {"ops": {"type": "array"}}, "required": ["ops"]}}}
NOISE = {"type": "function", "function": {
    "name": "cronjob_manage", "description": "Manage scheduled jobs and context cron.",
    "parameters": {"type": "object", "properties": {}}}}


def _agent(with_engine: bool = True):
    engine = MagicMock()
    engine.handle_tool_call.return_value = '{"ok": true}'
    return SimpleNamespace(
        tools=[ENGINE_TOOL] if with_engine else [],
        _context_engine_tool_names={"context_ops"} if with_engine else set(),
        context_compressor=engine, enabled_toolsets=None, disabled_toolsets=None,
        quiet_mode=True, _should_emit_quiet_tool_messages=lambda: False, valid_tool_names={"context_ops"} if with_engine else set())


class TestSearch:
    def test_exact_name_is_listed_first_and_marked_direct(self):
        out = json.loads(ts.dispatch_tool_search(
            {"queries": ["context_ops"]}, current_tool_defs=[NOISE], engine_tool_defs=[ENGINE_TOOL]))
        assert out["results"][0]["matches"][0] == "context_ops"
        rec = out["tools"]["context_ops"]
        assert rec["direct"] is True and "call it by name, not through tool_call" in rec["hint"]

    def test_bm25_hit_on_description(self):
        out = json.loads(ts.dispatch_tool_search(
            {"queries": ["fold blocks"]}, current_tool_defs=[], engine_tool_defs=[ENGINE_TOOL]))
        assert out["results"][0]["matches"] == ["context_ops"]
        assert out["tools"]["context_ops"]["direct"] is True

    def test_without_engine_tools_nothing_changes(self):
        out = json.loads(ts.dispatch_tool_search({"queries": ["context_ops"]}, current_tool_defs=[]))
        assert "context_ops" not in out["tools"]


class TestDescribe:
    def test_engine_tool_described_with_direct_hint(self):
        out = json.loads(ts.dispatch_tool_describe(
            {"names": ["context_ops"]}, current_tool_defs=[], engine_tool_defs=[ENGINE_TOOL]))
        rec = out["tools"]["context_ops"]
        assert rec["direct"] is True and rec["parameters"]["required"] == ["ops"]
        assert rec["description"].startswith("Fold")
        assert "not_found" not in out

    def test_without_engine_tools_still_not_found(self):
        out = json.loads(ts.dispatch_tool_describe({"names": ["context_ops"]}, current_tool_defs=[]))
        assert out["not_found"] == ["context_ops"]


class TestToolCall:
    CALL = {"name": "context_ops", "arguments": {"ops": []}}

    def test_unwrapped_to_direct_engine_call(self):
        name, args, block = tool_executor._unwrap_tool_search_call(_agent(), "tool_call", self.CALL)
        assert (name, args, block) == ("context_ops", {"ops": []}, None)

    def test_parse_marks_bridge_and_dispatch_adds_tip(self):
        agent = _agent()
        tc = SimpleNamespace(id="c1", function=SimpleNamespace(name="tool_call", arguments=json.dumps(self.CALL)))
        pc = tool_executor._parse_tool_call(agent, tc)
        assert pc.name == "context_ops" and pc.via_bridge and pc.scope_block is None
        messages: list = []
        dispatch = tool_executor._resolve_sequential_dispatch(agent, pc.ref("t"), messages)
        result = dispatch.execute({"ops": []})
        agent.context_compressor.handle_tool_call.assert_called_once_with("context_ops", {"ops": []}, messages=messages)
        assert result == '{"ok": true}\n(tip: context_ops can be called directly)'

    def test_direct_call_has_no_tip(self):
        agent = _agent()
        tc = SimpleNamespace(id="c1", function=SimpleNamespace(name="context_ops", arguments="{}"))
        pc = tool_executor._parse_tool_call(agent, tc)
        assert not pc.via_bridge
        dispatch = tool_executor._resolve_sequential_dispatch(agent, pc.ref("t"), [])
        assert dispatch.execute({}) == '{"ok": true}'

    def test_agent_without_engine_keeps_old_behaviour(self):
        agent = _agent(with_engine=False)
        name, _, _ = tool_executor._unwrap_tool_search_call(agent, "tool_call", self.CALL)
        assert name == "tool_call"
        out = json.loads(ts.dispatch_tool_describe({"names": ["context_ops"]}, current_tool_defs=[],
                                                   engine_tool_defs=context_engine_tool_defs(agent)))
        assert out["not_found"] == ["context_ops"]

    def test_engine_tool_defs_helper_is_per_agent(self):
        assert context_engine_tool_defs(_agent()) == [ENGINE_TOOL]
        assert context_engine_tool_defs(_agent(False)) == []


class TestSystemPromptHook:
    def test_default_block_is_empty(self):
        assert ContextEngine.system_prompt_block(object()) == ""

    @pytest.mark.parametrize("names,block,expected", [
        ({"context_ops"}, "  engine text  ", ["engine text"]),
        ({"context_ops"}, "", []),
        (set(), "engine text", []),
    ])
    def test_block_appended_when_not_empty_and_tools_exposed(self, names, block, expected):
        from agent.system_prompt import _memory_parts
        agent = SimpleNamespace(
            _memory_store=None, _memory_manager=None, _context_engine_tool_names=names,
            context_compressor=SimpleNamespace(system_prompt_block=lambda: block))
        assert _memory_parts(agent) == expected
