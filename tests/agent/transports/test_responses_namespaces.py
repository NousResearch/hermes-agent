"""Request-scoped Responses namespaces must not alias another local function."""
import json
from types import SimpleNamespace

import pytest

from agent.codex_runtime import _consume_codex_event_stream
from agent.transports.codex import ResponsesApiTransport


def tool(name, argument="query"):
    return {"type": "function", "function": {
        "name": name, "description": name,
        "parameters": {"type": "object", "properties": {argument: {"type": "string"}}},
    }}


TOOLS = [tool("mcp__crm__lookup"), tool("mcp__inventory__lookup", "sku"), tool("lookup")]


def build(transport, *, enabled=True, tools=TOOLS, messages=None, overrides=None):
    options = dict(overrides or {})
    options["extra_body"] = {"hermes_namespaced_tools": enabled, **(options.get("extra_body") or {})}
    return transport.build_kwargs(
        "test-model", messages or [{"role": "user", "content": "Look it up."}], tools,
        base_url="https://responses.example.com/v1", request_overrides=options,
    )


def response(*calls):
    return SimpleNamespace(status="completed", output=list(calls))


def call(namespace, name="lookup", call_id="call_1", **extra):
    return SimpleNamespace(
        type="function_call", status="completed", namespace=namespace, name=name,
        call_id=call_id, id="fc_" + str(call_id), arguments='{"query":"a"}', **extra,
    )


def normalize_bound(transport, candidate):
    """Represent the one attested local response for a synthetic preflighted request."""
    binding = transport._last_namespace_bindings
    if binding is not None:
        binding.attest_response(candidate)
    return transport.normalize_response(candidate)


def test_opt_in_groups_only_offered_mcp_tools_and_replays_exact_call():
    transport = ResponsesApiTransport()
    wire = transport.preflight_kwargs(build(transport))
    assert "hermes_namespaced_tools" not in wire.get("extra_body", {})
    assert [t["name"] for t in wire["tools"]] == ["mcp__crm", "mcp__inventory", "lookup"]
    crm, inventory, flat = wire["tools"]
    assert crm["type"] == inventory["type"] == "namespace"
    assert [t["name"] for t in crm["tools"]] == ["lookup"]
    assert inventory["tools"][0]["parameters"] == TOOLS[1]["function"]["parameters"]
    assert flat["type"] == "function"
    result = normalize_bound(transport, response(call("mcp__crm")))
    assert len(result.tool_calls) == 1
    tc = result.tool_calls[0]
    assert tc.name == "mcp__crm__lookup"
    assert tc.id == "call_1"
    messages = [
        {"role": "user", "content": "Look it up."},
        {"role": "assistant", "content": None, "tool_calls": [{
            "type": "function", "id": tc.id, "call_id": tc.id, "function": {
                "name": tc.name, "arguments": tc.arguments,
            }, "_responses_namespace": tc._responses_namespace,
        }]},
        {"role": "tool", "tool_call_id": tc.id, "content": "found"},
    ]
    next_wire = transport.preflight_kwargs(build(transport, messages=messages))
    sent_call, receipt = [i for i in next_wire["input"] if i["type"].startswith("function_call")]
    assert sent_call["namespace"] == "mcp__crm"
    assert sent_call["name"] == "lookup"
    assert sent_call["call_id"] == receipt["call_id"] == tc.id
    assert json.loads(sent_call["arguments"]) == {"query": "a"}
    assert receipt["output"] == "found"


def test_default_flat_and_unbound_namespace_not_dispatched():
    transport = ResponsesApiTransport()
    wire = transport.preflight_kwargs(transport.build_kwargs(
        "test-model", [{"role": "user", "content": "Lookup"}], TOOLS,
        base_url="https://responses.example.com/v1",
    ))
    assert all(t["type"] == "function" for t in wire["tools"])
    assert normalize_bound(transport, response(call(None))).tool_calls[0].name == "lookup"
    with pytest.raises(ValueError, match="namespace"):
        normalize_bound(transport, response(call("mcp__crm")))


@pytest.mark.parametrize(("namespace", "name"), [
    ("mcp__unknown", "lookup"),
    ("mcp__crm", "not_offered"),
    ("mcp__crm", "mcp__inventory__lookup"),
    ("mcp__crm", "lookup "),
    (None, "mcp__crm__lookup"),
    ("mcp__inventory", "lookup "),
])
def test_unknown_namespace_or_flat_impersonation_is_rejected(namespace, name):
    transport = ResponsesApiTransport()
    transport.preflight_kwargs(build(transport))
    with pytest.raises(ValueError, match="namespace"):
        normalize_bound(transport, response(call(namespace, name)))


def test_equal_leaf_names_distinct_and_no_duplicate_call_id():
    transport = ResponsesApiTransport()
    transport.preflight_kwargs(build(transport))
    both = normalize_bound(transport, response(
        call("mcp__crm", call_id="call_1"), call("mcp__inventory", call_id="call_2"),
    ))
    assert [tc.name for tc in both.tool_calls] == ["mcp__crm__lookup", "mcp__inventory__lookup"]
    transport.preflight_kwargs(build(transport))
    with pytest.raises(ValueError, match="call ID"):
        normalize_bound(transport, response(call("mcp__crm"), call("mcp__inventory")))


@pytest.mark.parametrize("overrides", [
    {"tools": []},
    {"input": []},
    {"extra_body": {"tools": []}},
    {"extra_body": {"input": []}},
])
def test_wire_overrides_cannot_replace_namespace_authorization(overrides):
    with pytest.raises(ValueError, match="namespace"):
        build(ResponsesApiTransport(), overrides=overrides)


def test_changed_catalog_rejected_and_new_request_replaces_bindings():
    transport = ResponsesApiTransport()
    wire = build(transport)
    wire["tools"][0]["tools"][0]["parameters"]["properties"]["new"] = {"type": "string"}
    with pytest.raises(ValueError, match="namespace"):
        transport.preflight_kwargs(wire)
    transport.preflight_kwargs(build(transport, tools=[TOOLS[1], TOOLS[2]]))
    with pytest.raises(ValueError, match="namespace"):
        normalize_bound(transport, response(call("mcp__crm")))


def test_stream_recovery_preserves_namespace():
    transport = ResponsesApiTransport()
    transport.preflight_kwargs(build(transport))
    item = call("mcp__inventory")
    events = [
        SimpleNamespace(type="response.output_item.added", item=item, output_index=0),
        SimpleNamespace(type="response.completed", response=SimpleNamespace(status="completed")),
    ]
    result = normalize_bound(transport, _consume_codex_event_stream(iter(events), model="test-model"))
    assert result.tool_calls[0].name == "mcp__inventory__lookup"
    assert result.tool_calls[0].id == item.call_id


def test_stream_done_cannot_change_namespace_of_announced_call():
    transport = ResponsesApiTransport()
    transport.preflight_kwargs(build(transport))
    added, done = call("mcp__inventory"), call("mcp__crm")
    events = [
        SimpleNamespace(type="response.output_item.added", item=added, output_index=0),
        SimpleNamespace(type="response.output_item.done", item=done, output_index=0),
        SimpleNamespace(type="response.completed", response=SimpleNamespace(status="completed")),
    ]
    with pytest.raises(ValueError, match="namespace"):
        normalize_bound(transport, _consume_codex_event_stream(iter(events), model="test-model"))


def test_actual_sdk_encodes_namespace_schema_and_decodes_qualified_call():
    import httpx
    from openai import OpenAI

    transport = ResponsesApiTransport()
    wire = transport.preflight_kwargs(build(transport))
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "resp_1", "object": "response", "status": "completed",
            "output": [{"type": "function_call", "name": "lookup", "namespace": "mcp__crm",
                        "call_id": "call_1", "id": "fc_1", "arguments": "{}", "status": "completed"}],
        })

    with OpenAI(api_key="not-a-real-key", base_url="https://responses.example.com/v1",
                http_client=httpx.Client(transport=httpx.MockTransport(handle))) as client:
        result = normalize_bound(transport, client.responses.create(**wire))
    assert len(requests) == 1
    assert requests[0]["tools"] == wire["tools"]
    assert "hermes_namespaced_tools" not in requests[0]
    assert result.tool_calls[0].name == "mcp__crm__lookup"


def test_replay_history_cannot_be_replaced_or_rebound_after_build():
    transport = ResponsesApiTransport()
    messages = [
        {"role": "user", "content": "Look it up."},
        {"role": "assistant", "content": None, "tool_calls": [{
            "type": "function", "id": "call_1", "call_id": "call_1",
            "function": {"name": "mcp__crm__lookup", "arguments": "{}"},
            "_responses_namespace": {"namespace": "mcp__crm", "name": "lookup"},
        }]},
        {"role": "tool", "tool_call_id": "call_1", "content": "exact receipt"},
    ]
    wire = transport.preflight_kwargs(build(transport, messages=messages))
    calls = [i for i in wire["input"] if i["type"].startswith("function_call")]
    calls[0]["namespace"] = "mcp__inventory"
    with pytest.raises(ValueError, match="namespace"):
        transport.preflight_kwargs(wire)
    wire = transport.preflight_kwargs(build(transport, messages=messages))
    receipt = next(i for i in wire["input"] if i["type"] == "function_call_output")
    receipt["output"] = "forged receipt"
    with pytest.raises(ValueError, match="namespace"):
        transport.preflight_kwargs(wire)


@pytest.mark.parametrize("call_id", [None, "", "  call_1", "x" * 65])
def test_namespace_requires_exact_call_id(call_id):
    transport = ResponsesApiTransport()
    transport.preflight_kwargs(build(transport))
    with pytest.raises(ValueError, match="call ID"):
        normalize_bound(transport, response(call("mcp__crm", call_id=call_id)))


def test_flat_toolset_override_cannot_sneak_in_native_namespace():
    transport = ResponsesApiTransport()
    wire = transport.build_kwargs(
        "test-model", [{"role": "user", "content": "Lookup"}], TOOLS,
        base_url="https://responses.example.com/v1",
        request_overrides={"tools": [{"type": "namespace", "name": "mcp__crm",
                                     "description": "", "tools": [{"type": "function", **tool("lookup")["function"]}]}]},
    )
    with pytest.raises(ValueError, match="namespace"):
        transport.preflight_kwargs(wire)


def test_ambiguous_mcp_name_and_colliding_flat_namespace_stay_flat():
    transport = ResponsesApiTransport()
    tools = [tool("mcp__server__nested__fn"), tool("mcp__crm"), tool("mcp__crm__lookup")]
    wire = transport.preflight_kwargs(build(transport, tools=tools))
    assert all(t["type"] == "function" for t in wire["tools"])
    assert [t["name"] for t in wire["tools"]] == [t["function"]["name"] for t in tools]


def test_final_provider_boundary_rejects_removed_catalog():
    from agent.responses_namespaces import validate_final_namespace_request

    transport = ResponsesApiTransport()
    wire = transport.preflight_kwargs(build(transport))
    agent = SimpleNamespace(_get_transport=lambda: transport)
    validate_final_namespace_request(agent, wire)
    with pytest.raises(ValueError, match="namespace"):
        validate_final_namespace_request(agent, {**wire, "tools": []})
    with pytest.raises(ValueError, match="namespace"):
        validate_final_namespace_request(SimpleNamespace(), wire)


def test_bare_leaf_not_offered_cannot_dispatch_hidden_or_other_tool():
    transport = ResponsesApiTransport()
    transport.preflight_kwargs(build(transport, tools=TOOLS[:2]))
    with pytest.raises(ValueError, match="namespace"):
        normalize_bound(transport, response(call(None)))


def test_local_flag_consumed_and_other_extra_body_preserved():
    transport = ResponsesApiTransport()
    wire = transport.preflight_kwargs(build(transport, enabled=False, overrides={"extra_body": {"test": 7}}))
    assert wire["extra_body"] == {"test": 7}
    with pytest.raises(ValueError, match="boolean"):
        build(transport, enabled="yes")


@pytest.mark.parametrize("conflict", ["namespace", "call_id"])
def test_terminal_identity_cannot_replace_streamed_namespace(conflict):
    transport = ResponsesApiTransport()
    transport.preflight_kwargs(build(transport))
    announced = call("mcp__crm")
    terminal = call("mcp__crm")
    if conflict == "namespace":
        terminal.namespace = "mcp__inventory"
    else:
        terminal.call_id = "call_2"
    events = [
        SimpleNamespace(type="response.output_item.added", item=announced, output_index=0),
        SimpleNamespace(type="response.completed", response=response(terminal)),
    ]
    with pytest.raises(ValueError, match="namespace"):
        normalize_bound(transport, _consume_codex_event_stream(iter(events), model="test-model"))


def test_namespace_requires_completed_response_and_direct_caller():
    transport = ResponsesApiTransport()
    transport.preflight_kwargs(build(transport))
    with pytest.raises(ValueError, match="completed response"):
        normalize_bound(transport, SimpleNamespace(status="incomplete", output=[call("mcp__crm")]))
    transport.preflight_kwargs(build(transport))
    with pytest.raises(ValueError, match="programmatic"):
        normalize_bound(transport, response(call("mcp__crm", caller=SimpleNamespace(type="program"))))


@pytest.mark.parametrize("late", [{"previous_response_id": "resp_other"}, {"store": True}])
def test_review_final_namespace_protection_cannot_be_replaced(late):
    from agent.responses_namespaces import validate_final_namespace_request
    transport = ResponsesApiTransport()
    wire = transport.preflight_kwargs(build(transport))
    with pytest.raises(ValueError, match="namespace"):
        validate_final_namespace_request(SimpleNamespace(_get_transport=lambda: transport), {**wire, **late})


def test_review_unbound_extra_body_cannot_inject_namespace():
    from agent.responses_namespaces import validate_final_namespace_request
    with pytest.raises(ValueError, match="namespace"):
        validate_final_namespace_request(SimpleNamespace(), {"extra_body": {
            "tools": [{"type": "namespace", "name": "mcp__crm", "tools": []}],
        }})


def _recorded_call(*, qualified=True):
    stored = {"type": "function", "id": "call_1", "call_id": "call_1",
              "function": {"name": "mcp__crm__lookup", "arguments": "{}"}}
    if qualified:
        stored["_responses_namespace"] = {"namespace": "mcp__crm", "name": "lookup"}
    return [{"role": "user", "content": "lookup"}, {"role": "assistant", "content": None, "tool_calls": [stored]},
            {"role": "tool", "tool_call_id": "call_1", "content": "receipt"}]


def test_review_stored_wire_identity_must_not_be_rewritten():
    transport = ResponsesApiTransport()
    with pytest.raises(ValueError, match="namespace"):
        transport.preflight_kwargs(build(transport, tools=TOOLS[1:], messages=_recorded_call()))
    with pytest.raises(ValueError, match="namespace"):
        transport.preflight_kwargs(build(transport, messages=_recorded_call(qualified=False)))


def test_review_reused_historical_call_id_is_rejected_before_dispatch():
    transport = ResponsesApiTransport()
    wire = transport.preflight_kwargs(build(transport, messages=_recorded_call()))
    fresh = response(call("mcp__crm"))
    bound = transport.validate_namespace_request(wire)
    if bound is not None:
        bound.attest_response(fresh)
    with pytest.raises(ValueError, match="call ID"):
        transport.normalize_response(fresh)


def test_review_response_cannot_be_bound_to_later_schema():
    transport = ResponsesApiTransport()
    early = response(call("mcp__crm"))
    wire = transport.preflight_kwargs(build(transport))
    bound = transport.validate_namespace_request(wire)
    if bound is not None:
        bound.attest_response(early)
    transport.preflight_kwargs(build(transport, tools=[tool("mcp__crm__lookup", "new_schema")]))
    with pytest.raises(ValueError, match="namespace"):
        transport.normalize_response(early)


def test_review_stream_recovery_retains_programmatic_caller():
    transport = ResponsesApiTransport()
    wire = transport.preflight_kwargs(build(transport))
    item = call("mcp__crm", caller=SimpleNamespace(type="program", caller_id="program_1"))
    events = [
        SimpleNamespace(type="response.output_item.added", item=item, output_index=0),
        SimpleNamespace(type="response.completed", response=SimpleNamespace(status="completed")),
    ]
    assembled = _consume_codex_event_stream(iter(events), model="test-model")
    bound = transport.validate_namespace_request(wire)
    if bound is not None:
        bound.attest_response(assembled)
    with pytest.raises(ValueError, match="programmatic"):
        transport.normalize_response(assembled)


@pytest.mark.parametrize("change", ["call_id", "flat_to_namespace"])
def test_review_stream_done_identity_cannot_mutate(change):
    added, done = call("mcp__crm"), call("mcp__crm")
    if change == "call_id":
        done.call_id = "call_2"
    else:
        added.namespace = None
    events = [
        SimpleNamespace(type="response.output_item.added", item=added, output_index=0),
        SimpleNamespace(type="response.output_item.done", item=done, output_index=0),
        SimpleNamespace(type="response.completed", response=SimpleNamespace(status="completed")),
    ]
    with pytest.raises(ValueError, match="namespace"):
        _consume_codex_event_stream(iter(events), model="test-model")


def test_review_final_storage_field_cannot_be_deleted():
    from agent.responses_namespaces import validate_final_namespace_request
    transport = ResponsesApiTransport()
    wire = transport.preflight_kwargs(build(transport))
    del wire["store"]
    with pytest.raises(ValueError, match="namespace"):
        validate_final_namespace_request(SimpleNamespace(_get_transport=lambda: transport), wire)


def test_review_stale_namespace_mode_flat_call_cannot_dispatch_after_switch():
    transport = ResponsesApiTransport()
    wire = transport.preflight_kwargs(build(transport))
    stale = response(call(None))
    transport.validate_namespace_request(wire).attest_response(stale)
    transport.preflight_kwargs(build(transport, enabled=False))
    with pytest.raises(ValueError, match="namespace"):
        transport.normalize_response(stale)


@pytest.mark.parametrize("arrival", ["conflicting_done", "conflicting_added", "conflicting_terminal", "two_done"])
def test_review_qualified_output_index_cannot_be_reassigned(arrival):
    first = call("mcp__inventory", call_id="call_a")
    second = call("mcp__crm", call_id="call_b")
    events = [SimpleNamespace(type="response.output_item.added", item=first, output_index=0)]
    if arrival == "conflicting_done":
        events.append(SimpleNamespace(type="response.output_item.done", item=second, output_index=0))
    elif arrival == "conflicting_added":
        events.append(SimpleNamespace(type="response.output_item.added", item=second, output_index=0))
    elif arrival == "two_done":
        events.append(SimpleNamespace(type="response.output_item.done", item=first, output_index=0))
        events.append(SimpleNamespace(type="response.output_item.done", item=second, output_index=0))
    events.append(SimpleNamespace(type="response.completed", response=response(second)))
    with pytest.raises(ValueError, match="namespace"):
        _consume_codex_event_stream(iter(events), model="test-model")


def test_review_flat_only_legacy_output_index_collision_is_unchanged():
    first, second = call(None, call_id="call_a"), call(None, call_id="call_b")
    events = [
        SimpleNamespace(type="response.output_item.added", item=first, output_index=0),
        SimpleNamespace(type="response.output_item.done", item=second, output_index=0),
        SimpleNamespace(type="response.completed", response=response(second)),
    ]
    result = _consume_codex_event_stream(iter(events), model="test-model")
    assert {item.call_id for item in result.output} == {"call_a", "call_b"}


def test_reconciled_qualified_done_without_completed_frame_is_not_authority():
    """Legacy assembler defaults status to completed on EOF; qualification needs native settlement."""
    item = call("mcp__crm")
    events = [
        SimpleNamespace(type="response.output_item.added", item=item, output_index=0),
        SimpleNamespace(type="response.output_item.done", item=item, output_index=0),
    ]
    with pytest.raises(ValueError, match="explicit completed response"):
        _consume_codex_event_stream(iter(events), model="test-model")


def test_reconciled_flat_done_without_completed_frame_retains_legacy():
    item = call(None)
    events = [
        SimpleNamespace(type="response.output_item.added", item=item, output_index=0),
        SimpleNamespace(type="response.output_item.done", item=item, output_index=0),
    ]
    result = _consume_codex_event_stream(iter(events), model="test-model")
    assert result.status == "completed" and not result.saw_terminal
    assert [row.call_id for row in result.output] == ["call_1"]


def _answer_item(item_id, text=""):
    return SimpleNamespace(type="message", id=item_id, role="assistant", phase="final",
                           status="completed", content=[SimpleNamespace(type="output_text", text=text)])


def test_reconciled_answer_done_clears_only_settled_text_before_cut():
    first, second = _answer_item("msg_first", "retained answer"), _answer_item("msg_second")
    events = [
        SimpleNamespace(type="response.output_item.added", item=first, output_index=0),
        SimpleNamespace(type="response.output_text.delta", item_id=first.id, delta="retained answer"),
        SimpleNamespace(type="response.output_item.done", item=first, output_index=0),
        SimpleNamespace(type="response.output_item.added", item=second, output_index=1),
        SimpleNamespace(type="response.output_text.delta", item_id=second.id, delta="cut next answer"),
    ]
    result = _consume_codex_event_stream(iter(events), model="test-model")
    assert result.cut_answer and not result.saw_terminal
    assert result.cut_text.strip() == "cut next answer"
    assert [row.id for row in result.output] == [first.id]


def test_reconciled_pending_namespace_cannot_become_cut_answer_continuation():
    first, second = _answer_item("msg_first", "prior answer"), _answer_item("msg_second")
    pending = call("mcp__crm")
    events = [
        SimpleNamespace(type="response.output_item.added", item=first, output_index=0),
        SimpleNamespace(type="response.output_text.delta", item_id=first.id, delta="prior answer"),
        SimpleNamespace(type="response.output_item.done", item=first, output_index=0),
        SimpleNamespace(type="response.output_item.added", item=second, output_index=1),
        SimpleNamespace(type="response.output_text.delta", item_id=second.id, delta="cut text"),
        SimpleNamespace(type="response.output_item.added", item=pending, output_index=2),
    ]
    with pytest.raises(ValueError, match="explicit completed response"):
        _consume_codex_event_stream(iter(events), model="test-model")
