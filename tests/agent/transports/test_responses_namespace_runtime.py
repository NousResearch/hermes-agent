"""Exercise namespace request binding through the actual Responses runtime opener."""
from types import SimpleNamespace

import pytest

from tests.agent.test_run_agent_codex_responses import _build_agent, _FakeCreateStream


@pytest.mark.parametrize("rebuild", [False, True])
def test_namespace_runtime_binds_actual_outbound_response_and_stores_wire_identity(monkeypatch, rebuild):
    agent = _build_agent(monkeypatch)
    transport = agent._get_transport()
    tools = [{"type": "function", "function": {
        "name": "mcp__crm__lookup", "parameters": {"type": "object", "properties": {}},
    }}]
    base = {"base_url": agent.base_url, "is_codex_backend": True,
            "request_overrides": {"extra_body": {"hermes_namespaced_tools": True}}}
    messages = [{"role": "user", "content": "lookup"}]
    wire = transport.preflight_kwargs(transport.build_kwargs(agent.model, messages, tools, **base),
                                      sanitize_harmony_tokens=True)
    requests = []
    item = SimpleNamespace(type="function_call", id="fc_n1", call_id="call_n1",
                           namespace="mcp__crm", name="lookup", arguments="{}", status="completed")

    def fake_create(**kwargs):
        requests.append(kwargs)
        if rebuild:
            changed = [{"type": "function", "function": {
                "name": "mcp__crm__lookup", "parameters": {"type": "object", "properties": {"new": {"type": "string"}}},
            }}]
            transport.preflight_kwargs(transport.build_kwargs(agent.model, messages, changed, **base),
                                       sanitize_harmony_tokens=True)
        return _FakeCreateStream([
            SimpleNamespace(type="response.output_item.done", item=item),
            SimpleNamespace(type="response.completed", response=SimpleNamespace(status="completed", id="resp_n1")),
        ])

    agent.client = SimpleNamespace(responses=SimpleNamespace(create=fake_create))
    response = agent._run_codex_stream(wire)
    assert len(requests) == 1
    assert "_hermes_namespace_binding_token" not in requests[0]
    if rebuild:
        with pytest.raises(ValueError, match="namespace"):
            transport.normalize_response(response)
        return
    normalized = transport.normalize_response(response)
    assert normalized.tool_calls[0].name == "mcp__crm__lookup"
    stored = agent._build_assistant_message(normalized, "tool_calls")
    assert stored["tool_calls"][0]["_responses_namespace"] == {"namespace": "mcp__crm", "name": "lookup"}
    replay = transport.preflight_kwargs(transport.build_kwargs(agent.model, messages + [
        stored, {"role": "tool", "tool_call_id": "call_n1", "content": "receipt"},
    ], tools, **base), sanitize_harmony_tokens=True)
    call, result = [i for i in replay["input"] if i["type"].startswith("function_call")]
    assert (call["namespace"], call["name"], call["call_id"]) == ("mcp__crm", "lookup", "call_n1")
    assert result["call_id"] == "call_n1"
