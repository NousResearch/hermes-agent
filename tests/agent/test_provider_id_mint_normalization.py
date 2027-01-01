"""Provider-minted parallel tool-call ids are normalized once, at mint time (#130363)."""

from __future__ import annotations

from agent.compaction.turn.preflight_flow import TurnCompactionGuard
import copy
from types import SimpleNamespace

import pytest

from agent.chat_completion_helpers import _assistant_tool_call_dict
from run_agent import AIAgent
from session_rules.turns import coalesce_tool_call_id


def _tool_call(raw_id, n, **extra):
    return SimpleNamespace(
        id=raw_id, type="function",
        function=SimpleNamespace(name="read_file", arguments=f'{{"path": "{n}"}}'), **extra,
    )


def _agent():
    # Real AIAgent methods (duplicate repair, assistant serialization), no init side effects.
    agent = AIAgent.__new__(AIAgent)
    agent.provider, agent.model, agent.session_id, agent.tools = "nous", "m", "s1", []
    agent._base_url = ""
    agent.valid_tool_names = {"read_file"}
    agent.log_prefix = ""
    agent._invalid_tool_retries = agent._invalid_json_retries = agent._malformed_args_recoveries = 0
    return agent


def _mint(tool_calls, messages=None):
    """Run the real mint path and return the rows that would be stored and replayed."""
    from agent.turn_tool_validation import validate_tool_calls

    agent = _agent()
    verdict = validate_tool_calls(
        agent, SimpleNamespace(content="", tool_calls=tool_calls), "tool_calls",
        messages=messages or [], conversation_history=[], api_call_count=1, effective_task_id="t1",
    )
    assert verdict.action == "ok"
    stored = [_assistant_tool_call_dict(agent, tc, i) for i, tc in enumerate(tool_calls)]
    # Tool results take their id from the same object, so call and result agree.
    assert [row["id"] for row in stored] == [coalesce_tool_call_id(tc) for tc in tool_calls]
    return stored


@pytest.fixture(autouse=True)
def _no_metrics(monkeypatch):
    import hermes_cli.observability.shared_metrics_model as metrics

    monkeypatch.setattr(metrics, "record_tool_call_quality", lambda *a, **k: None)


def test_parallel_provider_ids_are_rewritten_stably():
    raw = ["chatcmpl-tool-aaa", "chatcmpl-tool-bbb"]
    ids = [row["id"] for row in _mint([_tool_call(i, n) for n, i in enumerate(raw)])]

    assert all(i.startswith("call_") for i in ids)
    assert len(set(ids)) == 2
    # Byte-stable across a re-mint of the same turn.
    assert [row["id"] for row in _mint([_tool_call(i, n) for n, i in enumerate(raw)])] == ids


def test_reused_provider_ids_are_uniquified_after_normalization():
    raw = ["chatcmpl-tool-aaa", "chatcmpl-tool-bbb"]
    first = _mint([_tool_call(i, n) for n, i in enumerate(raw)])
    history = [{"role": "assistant", "content": "", "tool_calls": first}]

    second = _mint([_tool_call(i, n) for n, i in enumerate(raw)], messages=history)

    assert [row["id"] for row in second] == [f"{row['id']}_d2" for row in first]


@pytest.mark.parametrize("raw", [
    ["chatcmpl-tool-aaa"],
    ["chatcmpl-tool-aaa", "call_1"],
    ["call_0", "call_1"],
])
def test_single_mixed_and_ordinary_batches_are_untouched(raw):
    assert [row["id"] for row in _mint([_tool_call(i, n) for n, i in enumerate(raw)])] == raw


@pytest.mark.parametrize("keys", [("a", "b"), ("a", "a")], ids=["distinct", "duplicate"])
def test_response_item_half_survives_when_only_id_is_composite(keys):
    calls = [
        _tool_call(f"chatcmpl-tool-{k}|fc_original_{n}", n, call_id=f"chatcmpl-tool-{k}")
        for n, k in enumerate(keys)
    ]
    stored = _mint(calls)

    assert [row["response_item_id"] for row in stored] == ["fc_original_0", "fc_original_1"]
    assert all(row["id"].startswith("call_") for row in stored)
    assert len({row["id"] for row in stored}) == 2


def _padded(calls):
    calls[0].id = " chatcmpl-tool-a"


def _blank_call_id(calls):
    calls[0].call_id = " "


def _mixed_until_capped(calls):
    # Mixed at validation; the delegate cap then drops call_c, leaving an all-provider batch.
    calls.append(_tool_call("call_c", "c"))
    calls[-1].function.name = "delegate_task"


def _allow_no_delegates(agent, monkeypatch):
    agent.valid_tool_names = {"read_file", "delegate_task"}
    monkeypatch.setattr("agent.subagents.spawn._get_max_concurrent_children", lambda: 0)


@pytest.mark.parametrize("shape", [None, _padded, _blank_call_id, _mixed_until_capped],
                         ids=["plain", "padded", "blank_call_id", "mixed_until_capped"])
def test_final_staged_batch_never_reaches_wire_all_provider_prefixed(shape, monkeypatch):
    import agent.turn_tool_round as round_module
    from agent.transports.chat_completions import ChatCompletionsTransport

    class _Staged(Exception):
        pass

    staged = []

    def _capture(agent, *, assistant_message, **kwargs):
        staged.extend(assistant_message.tool_calls)
        raise _Staged

    monkeypatch.setattr(round_module, "stage_tool_call_message", _capture)
    agent = _agent()
    _allow_no_delegates(agent, monkeypatch)
    agent.quiet_mode, agent.verbose_logging = True, False
    calls = [_tool_call("chatcmpl-tool-a", "a"), _tool_call("chatcmpl-tool-b", "b")]
    if shape:
        shape(calls)
    with pytest.raises(_Staged):
        round_module.run_tool_round(
            agent, assistant_message=SimpleNamespace(content="", tool_calls=calls), finish_reason="tool_calls",
            messages=[], conversation_history=[], api_call_count=1, effective_task_id="t", user_message="read",
            system_message="", active_system_prompt="", compression_attempts=0, max_compression_attempts=1,
            final_response=None, failed=False, _turn_exit_reason=None, truncated_tool_call_retries=0,
            current_turn_user_idx=0, turn_compaction_guard=TurnCompactionGuard(),
        )
    rows = [_assistant_tool_call_dict(agent, tc, i) for i, tc in enumerate(staged)]
    wire = ChatCompletionsTransport().convert_messages([
        {"role": "assistant", "content": "", "tool_calls": rows},
        *[{"role": "tool", "tool_call_id": coalesce_tool_call_id(tc), "content": "ok"} for tc in staged],
    ])
    ids = [c["id"] for c in wire[0]["tool_calls"]]

    assert len(ids) == 2
    assert ids == [m["tool_call_id"] for m in wire[1:]]
    assert not any(i.startswith("chatcmpl-tool-") for i in ids), ids


@pytest.mark.parametrize("api", ["responses", "chat"])
def test_real_transport_tool_calls_normalize_without_crashing(api):
    from agent.transports.chat_completions import ChatCompletionsTransport
    from agent.transports.codex import ResponsesApiTransport
    from agent.turn_tool_validation import validate_tool_calls

    if api == "responses":
        # Production ToolCall exposes call_id as a read-only view of provider_data.
        response = SimpleNamespace(status="completed", output=[
            SimpleNamespace(type="function_call", id=f"fc_{n}", call_id=f"chatcmpl-tool-{n}",
                            name="read_file", arguments="{}") for n in range(2)])
        message = ResponsesApiTransport().normalize_response(response)
    else:
        calls = [SimpleNamespace(id=f"chatcmpl-tool-{n}", function=SimpleNamespace(name="read_file", arguments="{}"))
                 for n in range(2)]
        message = ChatCompletionsTransport().normalize_response(SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content="", tool_calls=calls), finish_reason="tool_calls")]))
    agent = _agent()
    verdict = validate_tool_calls(agent, message, "tool_calls", messages=[], conversation_history=[],
                                  api_call_count=1, effective_task_id="t")
    assert verdict.action == "ok"
    rows = [_assistant_tool_call_dict(agent, tc, i) for i, tc in enumerate(message.tool_calls)]

    assert [r["id"] for r in rows] == [coalesce_tool_call_id(tc) for tc in message.tool_calls]
    assert all(r["id"].startswith("call_") for r in rows) and len({r["id"] for r in rows}) == 2
    if api == "responses":
        assert [r["response_item_id"] for r in rows] == ["fc_0", "fc_1"]
        assert [tc.call_id for tc in message.tool_calls] == [r["id"] for r in rows]


@pytest.mark.parametrize("mint_site", ["validation", "post_filter"])
def test_real_responses_cross_turn_collisions_are_uniquified_at_both_mint_sites(
    mint_site, monkeypatch, caplog,
):
    import logging

    import agent.turn_tool_round as round_module
    from agent.transports.codex import ResponsesApiTransport
    from agent.transports.types import ToolCall
    from agent.turn_tool_validation import validate_tool_calls

    def response_message():
        response = SimpleNamespace(status="completed", output=[
            SimpleNamespace(type="function_call", id=f"fc_{n}", call_id=f"chatcmpl-tool-{n}",
                            name="read_file", arguments=f'{{"path": "{n}"}}')
            for n in range(2)
        ])
        return ResponsesApiTransport().normalize_response(response)

    agent = _agent()
    first_message = response_message()
    first_verdict = validate_tool_calls(
        agent, first_message, "tool_calls", messages=[], conversation_history=[],
        api_call_count=1, effective_task_id="t",
    )
    assert first_verdict.action == "ok"
    first_rows = [_assistant_tool_call_dict(agent, tc, i)
                  for i, tc in enumerate(first_message.tool_calls)]
    history = [{"role": "assistant", "content": "", "tool_calls": first_rows}]
    caplog.clear()
    caplog.set_level(logging.WARNING)

    second_message = response_message()
    if mint_site == "validation":
        verdict = validate_tool_calls(
            agent, second_message, "tool_calls", messages=history, conversation_history=[],
            api_call_count=2, effective_task_id="t",
        )
        assert verdict.action == "ok"
    else:
        # Keep validation's batch mixed, then let the post-validation delegate cap expose an
        # all-provider batch for turn_tool_round's second normalization site.
        _allow_no_delegates(agent, monkeypatch)
        second_message.tool_calls.append(ToolCall(
            id="call_ordinary", name="delegate_task", arguments='{"goal": "x"}',
        ))

        class _Staged(Exception):
            pass

        def capture_staged(agent, *, assistant_message, **kwargs):
            raise _Staged

        monkeypatch.setattr(round_module, "stage_tool_call_message", capture_staged)
        agent.quiet_mode, agent.verbose_logging = True, False
        with pytest.raises(_Staged):
            round_module.run_tool_round(
                agent, assistant_message=second_message, finish_reason="tool_calls",
                messages=history, conversation_history=[], api_call_count=2,
                effective_task_id="t", user_message="read", system_message="",
                active_system_prompt="", compression_attempts=0, max_compression_attempts=1,
                final_response=None, failed=False, _turn_exit_reason=None,
                truncated_tool_call_retries=0, current_turn_user_idx=0,
                turn_compaction_guard=TurnCompactionGuard(),
            )

    second_rows = [_assistant_tool_call_dict(agent, tc, i)
                   for i, tc in enumerate(second_message.tool_calls)]
    assert [row["id"] for row in second_rows] == [f"{row['id']}_d2" for row in first_rows]
    assert [row["response_item_id"] for row in second_rows] == ["fc_0", "fc_1"]
    assert [tc.call_id for tc in second_message.tool_calls] == [row["id"] for row in second_rows]
    assert not [record for record in caplog.records
                if "Could not uniquify duplicate tool call id" in record.getMessage()]


@pytest.mark.parametrize("provider", ["anthropic", "bedrock"])
# Dotted ids are sanitized in captured Anthropic blocks but not in tool calls.
@pytest.mark.parametrize("ids", [("call_0", "call_0"), ("chatcmpl-tool-aa", "chatcmpl-tool-bb"),
                                 ("chatcmpl-tool-a.0", "chatcmpl-tool-b.1")])
def test_native_replay_uses_final_ids_after_history_and_batch_collisions(provider, ids):
    from agent.anthropic_message_convert import convert_messages_to_anthropic
    from agent.bedrock_adapter import convert_messages_to_converse
    from agent.transports.anthropic import AnthropicTransport
    from agent.transports.bedrock import BedrockTransport
    from agent.turn_tool_validation import validate_tool_calls

    agent = _agent()
    prior = _mint([_tool_call(i, n) for n, i in enumerate(ids)])
    history = [{"role": "assistant", "tool_calls": prior}]
    before = copy.deepcopy(history)
    if provider == "anthropic":
        blocks = [SimpleNamespace(type="thinking", thinking="plan", signature="signed")]
        blocks.extend(SimpleNamespace(type="tool_use", id=i, name="read_file", input={"path": str(n)})
                      for n, i in enumerate(ids))
        msg = AnthropicTransport().normalize_response(SimpleNamespace(content=blocks, stop_reason="tool_use", usage=None))
    else:
        blocks = [{"reasoningContent": {"reasoningText": {"text": "plan", "signature": "signed"}}}]
        blocks.extend({"toolUse": {"toolUseId": i, "name": "read_file", "input": {"path": str(n)}}}
                      for n, i in enumerate(ids))
        msg = BedrockTransport().normalize_response({
            "output": {"message": {"role": "assistant", "content": blocks}}, "stopReason": "tool_use", "usage": {},
        })
    verdict = validate_tool_calls(agent, msg, "tool_calls", messages=history, conversation_history=[],
                                  api_call_count=2, effective_task_id="t1")
    assert verdict.action == "ok"
    assert msg.tool_calls and msg.provider_data
    calls = [_assistant_tool_call_dict(agent, tc, n) for n, tc in enumerate(msg.tool_calls)]
    expected = [c["id"] for c in calls]
    assert len(set(expected)) == 2 and not set(expected).intersection(c["id"] for c in prior)
    rows = [
        {"role": "user", "content": "read"},
        {"role": "assistant", "content": "", "tool_calls": calls, **msg.provider_data},
    ]
    rows.extend({"role": "tool", "tool_call_id": i, "content": "ok"} for i in expected)
    convert = convert_messages_to_anthropic if provider == "anthropic" else convert_messages_to_converse
    _, wire = convert(rows)
    sent = [b for row in wire for b in row["content"] if isinstance(b, dict) and "text" not in b]
    if provider == "anthropic":
        assert sent[0]["signature"] == "signed"
        assert [b["id"] for b in sent if b.get("type") == "tool_use"] == expected
        assert [b["tool_use_id"] for b in sent if b.get("type") == "tool_result"] == expected
    else:
        assert sent[0]["reasoningContent"]["reasoningText"]["signature"] == "signed"
        assert [b["toolUse"]["toolUseId"] for b in sent if "toolUse" in b] == expected
        assert [b["toolResult"]["toolUseId"] for b in sent if "toolResult" in b] == expected
    assert history == before


def test_unencodable_provider_ids_do_not_crash_and_stay_distinct():
    raw = ["chatcmpl-tool-\ud800", "chatcmpl-tool-?"]
    ids = [row["id"] for row in _mint([_tool_call(i, n) for n, i in enumerate(raw)])]

    assert all(i.startswith("call_") for i in ids)
    assert len(set(ids)) == 2


@pytest.mark.parametrize("blank_call_id", ["", "   "], ids=["empty_call_id", "whitespace_call_id"])
def test_blank_id_unknown_tool_error_result_pairs_with_assistant_call_and_dedupes_retries(blank_call_id):
    from agent.turn_tool_validation import validate_tool_calls

    agent = _agent()
    agent._repair_tool_call = lambda _name: None
    agent._buffer_vprint = lambda *_a, **_k: None
    agent._vprint = lambda *_a, **_k: None
    messages: list[dict] = [{"role": "user", "content": "hi"}]

    def _unknown_call():
        return SimpleNamespace(
            id="", call_id=blank_call_id, type="function",
            function=SimpleNamespace(name="nonexistent_tool", arguments="{}"),
        )

    v1 = validate_tool_calls(
        agent, SimpleNamespace(content="", tool_calls=[_unknown_call()]), "tool_calls",
        messages=messages, conversation_history=[], api_call_count=1, effective_task_id="t1",
    )
    assert v1.action == "continue"
    asst1, tool1 = messages[-2], messages[-1]
    cid1 = asst1["tool_calls"][0]["id"]
    assert cid1.startswith("call_")
    assert tool1["tool_call_id"] == cid1

    # Repeating the identical blank-ID call must not collide with the prior turn's id.
    v2 = validate_tool_calls(
        agent, SimpleNamespace(content="", tool_calls=[_unknown_call()]), "tool_calls",
        messages=messages, conversation_history=[], api_call_count=2, effective_task_id="t1",
    )
    assert v2.action == "continue"
    asst2, tool2 = messages[-2], messages[-1]
    cid2 = asst2["tool_calls"][0]["id"]
    assert cid2 == f"{cid1}_d2"
    assert tool2["tool_call_id"] == cid2


def test_blank_id_invalid_json_recovery_result_pairs_with_assistant_call():
    from agent.turn_tool_validation import validate_tool_calls

    agent = _agent()
    agent._invalid_json_retries = 2  # 3rd attempt injects recovery tool results
    agent._buffer_vprint = lambda *_a, **_k: None
    agent._vprint = lambda *_a, **_k: None
    messages: list[dict] = [{"role": "user", "content": "hi"}]

    tc = SimpleNamespace(
        id="", type="function",
        function=SimpleNamespace(name="read_file", arguments="{bad: json}"),
    )
    verdict = validate_tool_calls(
        agent, SimpleNamespace(content="", tool_calls=[tc]), "tool_calls",
        messages=messages, conversation_history=[], api_call_count=3, effective_task_id="t1",
    )
    assert verdict.action == "continue"
    asst, tool = messages[-2], messages[-1]
    cid = asst["tool_calls"][0]["id"]
    assert cid.startswith("call_")
    assert tool["tool_call_id"] == cid


@pytest.mark.parametrize("raw_args", ["", "  ", None, {"path": "a.txt"}], ids=["empty", "spaces", "none", "dict"])
def test_blank_id_valid_call_preserves_deterministic_id_shape(raw_args):
    from agent.message_sanitization import deterministic_call_id

    tc = SimpleNamespace(
        id="", type="function",
        function=SimpleNamespace(name="read_file", arguments=raw_args),
    )
    stored = _mint([tc])
    expected_args = '{"path": "a.txt"}' if isinstance(raw_args, dict) else "{}"
    expected_id = deterministic_call_id("read_file", expected_args, 0)
    assert stored[0]["id"] == expected_id
    assert tc.id == expected_id
