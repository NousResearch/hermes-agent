"""Local batches execute per entry but replay as the emitted provider call (#168610)."""

import copy
import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from tests.fixtures.storage_read import conversation


def _call(entries, call_id="batch"):
    return SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(
        name="tool_call", arguments=json.dumps({"calls": entries})))


def _response(calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content="" if calls else "done", tool_calls=calls),
        finish_reason="tool_calls" if calls else "stop")], model="test/model", usage=None)


@pytest.fixture
def mcp_server(tmp_path):
    from tools.mcp.manager import register_mcp_servers
    from tools.mcp.runtime import shutdown_mcp_servers

    server = tmp_path / "server.py"
    server.write_text('''import json, pathlib, sys
root = pathlib.Path(__file__).parent
for line in sys.stdin:
    req = json.loads(line)
    if "id" not in req:
        continue
    result = {}
    if req["method"] == "initialize":
        result = {"protocolVersion": req["params"]["protocolVersion"],
                  "capabilities": {"tools": {}}, "serverInfo": {"name": "batch", "version": "1"}}
    elif req["method"] == "tools/list":
        result = {"tools": [{"name": "read_" + n, "description": "Read " + n,
                  "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]},
                  "annotations": {"readOnlyHint": True}} for n in ("alpha", "beta")]}
    elif req["method"] == "tools/call":
        name = req["params"]["name"]
        with (root / "calls.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(name) + "\\n")
        result = {"content": [{"type": "text", "text": name + "-result"}]}
    print(json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": result}), flush=True)
''', encoding="utf-8")
    names = sorted(register_mcp_servers({"batchfixture": {
        "command": sys.executable, "args": [str(server)], "timeout": 10}}))
    assert len(names) == 2
    try:
        yield names, tmp_path / "calls.jsonl"
    finally:
        shutdown_mcp_servers()


@pytest.fixture
def batch_agent(mcp_server, tmp_path, monkeypatch):
    from run_agent import AIAgent

    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *a, **kw: None)
    store = open_persistence(profile_scope(home=tmp_path))
    with patch("agent.process_bootstrap.OpenAI"), patch("agent.model_metadata.fetch_model_metadata", return_value={}):
        agent = AIAgent(
            model="test/model", api_key="test-key", base_url="http://127.0.0.1:1/v1",
            enabled_toolsets=["mcp-batchfixture"], quiet_mode=True,
            skip_context_files=True, skip_memory=True, max_iterations=3, persistence=store)
    agent.client = MagicMock()
    agent._cached_system_prompt = "Use the available tools."
    agent._use_prompt_caching = False
    agent.compression_enabled = False
    agent.save_trajectories = False
    try:
        yield agent
    finally:
        agent.close()
        store.close()


@pytest.mark.parametrize("mode", ["allow", "block", "scope", "schema", "interrupt"])
def test_local_batch_runs_once_per_entry_through_agent_and_persists_pairs(batch_agent, mcp_server, tmp_path, mode):
    agent = batch_agent
    names, call_log = mcp_server
    entries = [{"name": name, "arguments": {"key": "value"}} for name in names]
    if mode == "schema":
        entries[1]["arguments"] = {}
    if mode == "scope":
        agent.disabled_toolsets = ["mcp-batchfixture"]
    batch = _call(entries)
    pending = [batch.id]  # The bridge registers the active response, independently of the replay.
    agent.client.chat.completions.create.side_effect = [_response([batch]), _response()]
    if mode == "interrupt":
        def stop_after_first(event, name, *args, **kwargs):
            if event == "tool.completed" and name == names[0]:
                agent.interrupt("test stop after first result")
        agent.tool_progress_callback = stop_after_first

    hooks, snapshots = [], []

    def pre_hook(name, args, **kwargs):
        hooks.append(name)
        return ("blocked by test policy" if mode == "block" and name == names[1] else None), None

    flush = agent._flush_messages_to_session_db

    def capture_flush(messages, *args, **kwargs):
        snapshots.append(copy.deepcopy(messages))
        return flush(messages, *args, **kwargs)

    with patch("hermes_cli.plugins._dispatch_pre_tool_call_hooks", side_effect=pre_hook), patch.object(
        agent, "_flush_messages_to_session_db", side_effect=capture_flush
    ):
        result = agent.run_conversation("Read alpha and beta without changing anything.")

    if mode != "interrupt":
        assert result["final_response"] == "done"
    expected = {"allow": ["read_alpha", "read_beta"], "scope": []}.get(mode, ["read_alpha"])
    executed = [json.loads(line) for line in call_log.read_text(encoding="utf-8-sig").splitlines()] if call_log.exists() else []
    assert executed == expected
    assert hooks == ([] if mode == "scope" else names[:1] if mode in {"schema", "interrupt"} else names)
    messages = result["messages"]
    assistant = next(m for m in messages if m.get("tool_calls"))
    results = [m for m in messages if m["role"] == "tool"]
    ids = [c["id"] for c in assistant["tool_calls"]]
    assert len(set(ids)) == 2
    assert [m["tool_call_id"] for m in results] == ids
    assert ("not available" if mode == "scope" else "read_alpha-result") in results[0]["content"]
    expected_second = {"allow": "read_beta-result", "block": "blocked by test policy",
                       "scope": "not available", "schema": "key", "interrupt": "skipped"}[mode]
    assert expected_second in results[1]["content"]
    # Both calls are durable before the first result, and every result is flushed.
    before_results = next(s for s in snapshots if any(m.get("tool_calls") for m in s))
    assert not any(m["role"] == "tool" for m in before_results)
    assert next(m for m in before_results if m.get("tool_calls"))["tool_calls"] == assistant["tool_calls"]
    assert any(sum(m["role"] == "tool" for m in s) == 2 for s in snapshots)
    # A fresh reader has no access to the in-flight agent's dispatch plan.
    with open_persistence_reader(tmp_path / "state.db") as reader:
        history = conversation(reader, agent.session_id)
    stored = copy.deepcopy(history)
    resumed = agent._sanitize_api_messages(history)
    assert history == stored
    assert agent._sanitize_api_messages(resumed) == resumed
    resumed_results = [m for m in resumed if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in resumed_results] == pending
    assert all(m["content"] in resumed_results[0]["content"] for m in results)
    if mode == "allow":
        from agent.context_compressor import _estimate_msg_budget_tokens
        from agent.model_metadata import estimate_messages_tokens_rough

        # The envelope and the per-entry calls must not both count toward compaction.
        original = next(m for m in history if m.get("tool_calls"))
        replay = next(m for m in resumed if m.get("tool_calls"))
        assert estimate_messages_tokens_rough([original]) == estimate_messages_tokens_rough([replay])
        assert _estimate_msg_budget_tokens(original) == _estimate_msg_budget_tokens(replay)

        # A process can exit with only one result durable. A skipped duplicate
        # can be recorded even before the first entry starts.
        for saved in results:
            partial = copy.deepcopy([
                m for m in history if m["role"] != "tool" or m["tool_call_id"] == saved["tool_call_id"]
            ])
            agent._repair_message_sequence(partial)
            recovered = agent._sanitize_api_messages(partial)
            replies = [m for m in recovered if m["role"] == "tool"]
            assert [m["tool_call_id"] for m in replies] == pending
            assert saved["content"] in replies[0]["content"]
            assert "unavailable" in replies[0]["content"].lower()
    if mode != "interrupt":
        wire = agent.client.chat.completions.create.call_args_list[1].kwargs["messages"]
        replies = [m for m in wire if m["role"] == "tool"]
        assert [m["tool_call_id"] for m in replies] == pending
        calls = next(m["tool_calls"] for m in wire if m.get("tool_calls"))
        assert [c["id"] for c in calls] == pending
        assert json.loads(calls[0]["function"]["arguments"]) == {"calls": entries}
        assert replies[0]["content"] == resumed_results[0]["content"]
        assert set(calls[0]) == {"id", "type", "function"}


def test_overlapping_batches_and_singleton_keep_independent_results(batch_agent, mcp_server):
    from agent.tool_call_batches import expand_local_tool_batches

    names, call_log = mcp_server
    first, second = ({"name": name, "arguments": {"key": "one"}} for name in names)
    single, last = ({"name": name, "arguments": {"key": "two"}} for name in names)
    parent = _call([first, second], "p")
    # Even a real id that collides with the would-be second entry must win.
    expanded, _ = expand_local_tool_batches([parent])
    calls = [parent, _call([single], expanded[1].id), _call([first, last], "q"), _call([first, second], "r")]
    pending = [c.id for c in calls]
    batch_agent.client.chat.completions.create.side_effect = [_response(calls), _response()]
    result = batch_agent.run_conversation("Read both sets.")
    assert result["final_response"] == "done"
    executed = [json.loads(line) for line in call_log.read_text(encoding="utf-8-sig").splitlines()]
    assert executed == ["read_alpha", "read_beta"] * 2
    wire = batch_agent.client.chat.completions.create.call_args_list[1].kwargs["messages"]
    replay = next(m["tool_calls"] for m in wire if m.get("tool_calls"))
    assert [c["id"] for c in replay] == pending
    replies = [m for m in wire if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in replies] == pending
    assert "read_alpha-result" in replies[1]["content"] and "read_beta-result" not in replies[1]["content"]
    assert replies[2]["content"].index("duplicate") < replies[2]["content"].index("read_beta-result")
    # Even a fully repeated envelope has its own outstanding id, but no new side effects.
    assert replies[3]["content"].count("duplicate") == 2


def test_expansion_preserves_connector_batches_and_rejects_bad_envelopes():
    from agent.tool_call_batches import expand_local_tool_batches
    from agent.transports.types import build_tool_call
    from tools.connectors.gateway.config import MAX_CALLS_PER_DISPATCH

    local = {"name": "mcp__fixture__read", "arguments": {"path": "alpha"}}
    remote = {"name": "connectors__drive__list", "arguments": {}}
    for entries in ([remote, remote], [local], [local] * (MAX_CALLS_PER_DISPATCH + 1), [local, {}]):
        call = _call(entries)
        original = call.function.arguments
        assert expand_local_tool_batches([call]) == ([call], {})
        assert call.function.arguments == original
    signature = {"google": {"thought_signature": "sig"}}
    call = build_tool_call("batch", "tool_call", {"calls": [local, remote]}, extra_content=signature)
    original = call.function.arguments
    expanded, batches = expand_local_tool_batches([call])
    assert [json.loads(c.function.arguments)["calls"] for c in expanded] == [[local], [remote]]
    assert [c.extra_content for c in expanded] == [signature, None]
    assert call.function.arguments == original
    assert [c.id for c in expand_local_tool_batches([call])[0]] == [c.id for c in expanded]
    assert batches["batch"].arguments == original


@pytest.mark.parametrize("api_mode", ["anthropic_messages", "bedrock_converse"])
def test_native_batch_replay_retains_signed_order_and_original_inputs(batch_agent, mcp_server, api_mode):
    names, _ = mcp_server
    entries = [{"name": name, "arguments": {"key": "value"}} for name in names]
    parent = _call(entries)
    payload = {"name": "tool_call", "input": {"calls": entries}}
    anthropic = [{"type": "thinking", "thinking": "opaque", "signature": "signed"},
                 {"type": "tool_use", "id": parent.id, **payload}]
    bedrock = [{"reasoningContent": {"reasoningText": {"text": "opaque", "signature": "signed"}}},
               {"toolUse": {"toolUseId": parent.id, **payload}}]

    def block(fields):
        return SimpleNamespace(model_dump=lambda **_: fields, **fields)

    batch_agent.api_mode = api_mode
    if api_mode == "anthropic_messages":
        response = SimpleNamespace(stop_reason="tool_use", content=list(map(block, anthropic)), usage=None)
        final = SimpleNamespace(stop_reason="end_turn", content=[block({"type": "text", "text": "Done."})], usage=None)
    else:
        response = {"output": {"message": {"role": "assistant", "content": bedrock}}, "stopReason": "tool_use"}
        final = {"output": {"message": {"role": "assistant", "content": [{"text": "Done."}]}}, "stopReason": "end_turn"}

    with patch.object(batch_agent, "_interruptible_api_call", side_effect=[response, final]) as send:
        result = batch_agent.run_conversation("Read both.")
    assert result["final_response"] == "Done."
    wire = send.call_args_list[1].args[0]["messages"]
    if api_mode == "anthropic_messages":
        assert wire[1]["content"] == anthropic
        assert [b["tool_use_id"] for b in wire[2]["content"]] == [parent.id]
    else:
        assert wire[1]["content"] == bedrock
        assert [b["toolResult"]["toolUseId"] for b in wire[2]["content"]] == [parent.id]
