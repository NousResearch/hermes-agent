"""Callers can distinguish a refusal from an operation with unknown effects."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent import tool_executor
from approval import gate
from hermes_cli import plugins
from run_agent import AIAgent
from tools import calls
from tools.context import ToolNotStarted
from tools.registry import registry

NAME = "failure_detail_probe"


@pytest.fixture
def probe(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(tmp_path / "no-bundled"))
    manager = plugins.PluginManager()
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    manager.discover_and_load()
    handler = Mock(return_value='{"ok": true}')
    registry.register(NAME, "failure_probe", {"name": NAME, "description": "Probe",
                      "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}}, handler)
    try:
        yield handler
    finally:
        registry.deregister(NAME)
        manager.unload()


def failure(result, code, started):
    body = json.loads(result)
    assert body["code"] == code
    assert body["execution_started"] is started
    assert body["hint"]
    return body["error"]


def test_scope_block_is_distinct_from_argument_errors(probe):
    def bridge(toolset, args):
        return calls.handle_function_call("tool_call", {"calls": [{"name": NAME, "arguments": args}]},
                                          enabled_toolsets=[toolset])

    assert "not available in this session" in failure(bridge("file", {}), "TOOL_RESTRICTED", False)
    bad_args = json.loads(bridge("failure_probe", {"n": {"bad": True}}))
    assert "parameters" in bad_args and "code" not in bad_args
    probe.assert_not_called()


@pytest.mark.parametrize("outcome, code", [("denied", "APPROVAL_DENIED"), ("timeout", "APPROVAL_REQUIRED")])
def test_gate_outcome_is_classified_without_parsing_text(monkeypatch, probe, outcome, code):
    plugins.get_plugin_manager()._hooks["pre_tool_call"] = [lambda **kw: {"action": "approve", "message": "Probe?"}]
    monkeypatch.setattr(gate, "request_tool_approval", lambda *a, **kw: {
        "approved": False, "outcome": outcome, "message": "Same reason"})
    assert failure(calls.handle_function_call(NAME, {}), code, False) == "Same reason"
    probe.assert_not_called()


def test_policy_message_is_not_misidentified_as_a_user_denial(probe):
    plugins.get_plugin_manager()._hooks["pre_tool_call"] = [lambda **kw: {"action": "block", "message": "Denied"}]
    assert json.loads(calls.handle_function_call(NAME, {})) == {"error": "Denied"}
    probe.assert_not_called()


def test_handler_error_reports_possible_side_effects_once(probe):
    probe.side_effect = RuntimeError("lost reply")
    assert "lost reply" in failure(calls.handle_function_call(NAME, {}), "EXECUTION_UNKNOWN", True)
    probe.assert_called_once()


def test_dispatch_guard_and_async_handler_failures_are_distinct(probe, monkeypatch):
    async def handler(args):
        probe(args)
        raise RuntimeError("lost reply")

    entry = registry.get_entry(NAME)
    monkeypatch.setattr(entry, "is_async", True)
    monkeypatch.setattr(entry, "handler", handler)
    guard = Mock(side_effect=ToolNotStarted("interrupted"))
    failure(registry.dispatch(NAME, {}, _before_handler=guard), "TOOL_NOT_STARTED", False)
    probe.assert_not_called()
    failure(registry.dispatch(NAME, {}), "EXECUTION_UNKNOWN", True)
    probe.assert_called_once_with({})


def test_handler_defined_results_remain_opaque(probe):
    probe.return_value = '{"error":"denied","details":"from handler"}'
    assert calls.handle_function_call(NAME, {}) == probe.return_value
    probe.assert_called_once()


@pytest.mark.parametrize("sequential", [False, True])
@pytest.mark.parametrize("dispatched", [False, True])
@pytest.mark.parametrize("name", [NAME, "web_search", "read_file"])
def test_timeout_respects_dispatch_fence_and_retry_policy(sequential, dispatched, name):
    ref = SimpleNamespace(name=name, args={}, trace=[], emit_post=Mock())
    agent = SimpleNamespace(_interrupt_requested=False)
    if sequential:
        result = tool_executor._abandoned_sequential_result(
            agent, ref, "timed out", tool_executor._ToolTimeoutResult,
            dispatched=dispatched, report=True, status="timeout").result
        assert isinstance(result, tool_executor._ToolTimeoutResult)
    else:
        result, _, disposition = tool_executor._unfinished_tool_result(agent, ref, timed_out=True, timeout_s=1, started=dispatched)
        assert disposition == ("unknown" if dispatched else "none")
    if dispatched:
        assert "timed out" in failure(result, "EXECUTION_UNKNOWN", None)
        assert ("Do not automatically repeat" in json.loads(result)["hint"]) == (name == NAME)
    else:
        assert "timed out" in failure(result, "TOOL_NOT_STARTED", False)
    ref.emit_post.assert_called_once()


@pytest.mark.parametrize("path", ["invoke", "sequential", "concurrent"])
def test_denial_survives_agent_serialization(monkeypatch, probe, path):
    plugins.get_plugin_manager()._hooks["pre_tool_call"] = [lambda **kw: {"action": "approve", "message": "Probe?"}]
    prompt = Mock(return_value={"approved": False, "outcome": "denied", "message": "Declined"})
    monkeypatch.setattr(gate, "request_tool_approval", prompt)
    agent = AIAgent(api_key="k", base_url="https://example.invalid/v1", model="fixture/model", quiet_mode=True,
                    enabled_toolsets=["failure_probe"], skip_context_files=True, skip_memory=True)
    try:
        if path == "invoke":
            result = agent._invoke_tool(NAME, {}, "task")
        else:
            tool = SimpleNamespace(id="call-probe", type="function", function=SimpleNamespace(name=NAME, arguments="{}"))
            messages = []
            getattr(agent, f"_execute_tool_calls_{path}")(SimpleNamespace(content="", tool_calls=[tool]), messages, "task")
            result = messages[-1]["content"]
        assert failure(result, "APPROVAL_DENIED", False) == "Declined"
        prompt.assert_called_once()
        probe.assert_not_called()
    finally:
        agent.close()


def test_unavailable_gate_stops_the_call(monkeypatch, probe):
    plugins.get_plugin_manager()._hooks["pre_tool_call"] = [lambda **kw: {"action": "approve", "message": "Probe?"}]
    monkeypatch.setattr(gate, "request_tool_approval", lambda *a, **kw: None)
    assert "gate failed" in failure(calls.handle_function_call(NAME, {}), "APPROVAL_REQUIRED", False)
    probe.assert_not_called()
