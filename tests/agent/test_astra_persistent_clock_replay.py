"""GPT-6.3 Astra Persistent (public Responses): timing-item replay across tool calls, expiry, summary clock.

Contract: https://developers.openai.com/api/docs/guides/persistent-reasoning (stateless replay must preserve
timing items in order; ``reasoning_deadline_exceeded`` is not renewed by repeating ``"24h"``; Persistent needs
the hosted ``clock`` tool).
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

BASE_URL = "https://api.openai.com/v1"
DEADLINE = "2026-12-08T14:00:00Z"
CLIENT_TOOL = {"type": "function", "function": {
    "name": "lookup", "description": "Look up", "parameters": {"type": "object", "properties": {}}}}


def _timing_output(prefix: str = "") -> list:
    return [
        NS(type="reasoning_deadline", id=f"{prefix}rd_1", deadline=DEADLINE, reason="activated"),
        NS(type="current_time_reminder", id=f"{prefix}ctr_1", current_time="2026-12-07T14:00:00Z"),
        NS(type="reasoning", id=f"{prefix}rs_1", encrypted_content="enc-1", summary=[]),
        NS(type="clock_call", id=f"{prefix}cc_1", call_id=f"{prefix}call_clock", status="completed"),
        NS(type="clock_call_output", id=f"{prefix}cco_1", call_id=f"{prefix}call_clock", output="2026-12-07T14:20:00Z"),
    ]


def _transport():
    from agent.transports.codex import ResponsesApiTransport
    return ResponsesApiTransport()


def _build(transport, model, messages, effort="persistent"):
    params = transport.build_kwargs(
        model, messages, tools=[CLIENT_TOOL], provider="openai-api", base_url=BASE_URL, is_codex_backend=False,
        reasoning_config={"enabled": True, "effort": effort},
    )
    return transport.preflight_kwargs(params, sanitize_harmony_tokens=True)


def _assistant_row(normalized) -> dict:
    row = {"role": "assistant", "content": normalized.content or "", **(normalized.provider_data or {})}
    if normalized.tool_calls:
        row["tool_calls"] = [{
            "id": tc.id, "call_id": tc.id, "type": "function", **(tc.provider_data or {}),
            "function": {"name": tc.name, "arguments": tc.arguments},
        } for tc in normalized.tool_calls]
    return row


def _first_turn(transport, model):
    messages = [{"role": "system", "content": "You are Hermes."}, {"role": "user", "content": "Plan the season"}]
    first = _build(transport, model, messages)
    response = NS(status="completed", output=[
        *_timing_output(),
        NS(type="function_call", id="fc_1", call_id="call_lookup", name="lookup", arguments="{}", status="completed"),
    ])
    normalized = transport.normalize_response(response)
    assert normalized.finish_reason == "tool_calls"
    messages += [_assistant_row(normalized), {"role": "tool", "tool_call_id": "call_lookup", "content": "ok"}]
    return first, messages


TIMING_TYPES = {"reasoning_deadline", "current_time_reminder", "clock_call", "clock_call_output"}


@pytest.mark.parametrize("model", ["gpt-6.3-astra", "gpt-6.3-astra-900k"])
def test_second_request_replays_timing_items_in_order_with_original_deadline(model):
    transport = _transport()
    first, messages = _first_turn(transport, model)
    assert not any(i.get("type") in TIMING_TYPES for i in first["input"])
    second = _build(transport, model, messages)

    assert second["reasoning"]["experimental"] == {"persistent": {"deadline": "24h"}}
    assert {"type": "clock"} in second["tools"]
    types = [i.get("type") for i in second["input"] if i.get("type") != "message"]
    assert types == [
        "reasoning_deadline", "current_time_reminder", "reasoning", "clock_call", "clock_call_output",
        "function_call", "function_call_output",
    ]
    by_type = {i["type"]: i for i in second["input"] if i.get("type") in TIMING_TYPES}
    assert by_type["reasoning_deadline"] == {"type": "reasoning_deadline", "id": "rd_1", "deadline": DEADLINE, "reason": "activated"}
    assert by_type["clock_call"]["call_id"] == by_type["clock_call_output"]["call_id"] == "call_clock"
    assert by_type["clock_call_output"]["output"] == "2026-12-07T14:20:00Z"
    assert [i["id"] for i in by_type.values()] == ["rd_1", "ctr_1", "cc_1", "cco_1"]


def test_timing_items_from_a_finished_turn_are_not_replayed_after_a_new_user_message():
    transport = _transport()
    _, messages = _first_turn(transport, "gpt-6.3-astra")
    messages += [{"role": "assistant", "content": "done"}, {"role": "user", "content": "next task"}]
    wire = _build(transport, "gpt-6.3-astra", messages)
    assert not any(i.get("type") in TIMING_TYPES for i in wire["input"])
    assert any(i.get("type") == "reasoning" for i in wire["input"])  # encrypted reasoning still replays


@pytest.mark.parametrize("nudge", [
    {"_verification_stop_synthetic": True, "_turn_continuation": True},  # verify-on-stop gate
    {"_turn_continuation": True},  # incomplete-response / late-note continuation
])
def test_internal_continuation_row_keeps_the_turns_timing_items(nudge):
    transport = _transport()
    _, messages = _first_turn(transport, "gpt-6.3-astra")
    messages += [{"role": "assistant", "content": "done?"}, {"role": "user", "content": "Verify first.", **nudge}]
    wire = _build(transport, "gpt-6.3-astra", messages)
    deadline = [i for i in wire["input"] if i.get("type") == "reasoning_deadline"]
    assert deadline == [{"type": "reasoning_deadline", "id": "rd_1", "deadline": DEADLINE, "reason": "activated"}]


def test_incomplete_dedup_merge_keeps_prior_timing_items_with_ids():
    from agent.compaction.modes.native import merge_interim_reasoning_items
    prior = [{"type": "reasoning_deadline", "id": "rd_1", "deadline": DEADLINE, "reason": "activated"},
             {"type": "reasoning", "id": "rs_1", "encrypted_content": "a"},
             {"type": "clock_call", "id": "cc_1", "call_id": "k", "status": "completed"}]
    newer = [{"type": "reasoning", "id": "rs_2", "encrypted_content": "b"},
             {"type": "clock_call", "id": "cc_1", "call_id": "k", "status": "completed"}]
    merged = merge_interim_reasoning_items(prior, newer)
    assert [i["id"] for i in merged] == ["rd_1", "rs_2", "cc_1"]


def test_effort_toggle_mid_turn_drops_timing_items():
    transport = _transport()
    _, messages = _first_turn(transport, "gpt-6.3-astra")
    wire = _build(transport, "gpt-6.3-astra", messages, effort="max")
    assert "experimental" not in wire["reasoning"]
    assert not any(t.get("type") == "clock" for t in wire.get("tools") or [])
    assert not any(i.get("type") in TIMING_TYPES for i in wire["input"])


def test_timing_items_minted_by_another_model_or_issuer_are_not_replayed():
    from agent.codex_responses_adapter import _chat_messages_to_responses_input

    item = {"type": "reasoning_deadline", "deadline": DEADLINE, "reason": "activated",
            "_issuer_kind": "openai_api", "_issuer_model": "gpt-6.3-astra", "_codex_output_index": 0}
    msgs = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "", "codex_reasoning_items": [item],
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "r"}]
    same = _chat_messages_to_responses_input(msgs, current_issuer_kind="openai_api", current_issuer_model="gpt-6.3-astra")
    assert [i["type"] for i in same][:2] == ["message", "reasoning_deadline"]
    for kind, model in (("openai_api", "gpt-6.2-astra"), ("codex_backend", "gpt-6.3-astra")):
        other = _chat_messages_to_responses_input(msgs, current_issuer_kind=kind, current_issuer_model=model)
        assert not any(i.get("type") == "reasoning_deadline" for i in other)


def test_expired_deadline_finishes_terminally_and_token_truncation_still_continues():
    from agent.codex_responses_adapter import _normalize_codex_response
    from agent.stream_ending import REASONING_DEADLINE_EXCEEDED

    expired = NS(status="incomplete", incomplete_details=NS(reason="reasoning_deadline_exceeded"),
                 output=_timing_output())
    msg, finish = _normalize_codex_response(expired, issuer_kind="openai_api", issuer_model="gpt-6.3-astra")
    assert finish == REASONING_DEADLINE_EXCEEDED
    assert any(i["type"] == "reasoning_deadline" for i in msg.codex_reasoning_items)
    empty = NS(status="incomplete", incomplete_details={"reason": "reasoning_deadline_exceeded"}, output=[])
    assert _normalize_codex_response(empty)[1] == REASONING_DEADLINE_EXCEEDED
    with_call = NS(status="incomplete", incomplete_details=NS(reason="reasoning_deadline_exceeded"), output=[
        NS(type="function_call", id="fc_9", call_id="call_9", name="lookup", arguments="{}", status="completed")])
    msg, finish = _normalize_codex_response(with_call, issuer_kind="openai_api", issuer_model="gpt-6.3-astra")
    assert finish == REASONING_DEADLINE_EXCEEDED and not msg.tool_calls
    truncated = NS(status="incomplete", incomplete_details=NS(reason="max_output_tokens"),
                   output=[NS(type="reasoning", id="rs_2", encrypted_content="e", summary=[])])
    assert _normalize_codex_response(truncated, issuer_kind="openai_api")[1] == "incomplete"


def test_partial_and_final_display_use_the_same_context_fence():
    from agent.turn_finalizer import fence_result_reply

    text = "Review\n<memory-context>\nfixture\n</memory-context>"
    result = dict(final_response=text, answer_text=text)
    fence_result_reply(result)
    assert result["answer_text"] == result["final_response"] == "Review"


@pytest.mark.parametrize("held", [False, True])
def test_expired_deadline_ends_the_turn_without_continuation(monkeypatch, held):
    from agent import turn_finalizer

    import agent.turn_response_intake as intake

    def _no_continue(*a, **k):
        raise AssertionError("expired deadline must not reach the incomplete-continuation path")
    monkeypatch.setattr(intake, "continue_codex_incomplete", _no_continue)
    persisted, cleaned = [], []
    agent = NS(
        api_mode="codex_responses", log_prefix="", quiet_mode=True, _codex_incomplete_retries=2,
        _codex_reasoning_only_streak=1,
        _build_assistant_message=lambda m, fr: {"role": "assistant", "content": m.content, "finish_reason": fr,
                                                "codex_reasoning_items": m.codex_reasoning_items},
        _persist_session=lambda msgs, hist: persisted.append(len(msgs)), _cleanup_task_resources=cleaned.append,
    )
    if held:
        agent._hold_stream, agent._held_transforms = True, [object()]
        agent.model, agent.session_id = "model", "session"
        monkeypatch.setattr(turn_finalizer, "_run_held_transforms", lambda _, payload, log: payload["response_text"].upper())
    am = NS(content="half done", codex_reasoning_items=[{"type": "reasoning_deadline"}])
    messages: list = [{"role": "user", "content": "go"}]
    result = intake.end_turn_on_expired_deadline(agent, am, "reasoning_deadline_exceeded", messages=messages,
                                                 conversation_history=None, api_call_count=1, effective_task_id="task-1")
    assert cleaned == ["task-1"]
    assert result["partial"] and not result["completed"]
    assert result["error"] == "reasoning_deadline_exceeded"
    turn_finalizer.settle_held_final(agent, result)
    expected = "HALF DONE" if held else "half done"
    assert result["answer_text"] == expected
    assert expected in result["final_response"] and "deadline" in result["final_response"]
    assert messages[-1]["content"] == expected and persisted == [2]
    assert agent._codex_incomplete_retries == 0


def test_iteration_limit_summary_uses_fixed_effort_without_clock_or_timing_items():
    from agent.codex_responses_adapter import downgrade_persistent_reasoning_for_toolless_request

    transport = _transport()
    _, messages = _first_turn(transport, "gpt-6.3-astra")
    params = transport.build_kwargs(
        "gpt-6.3-astra", messages, tools=[CLIENT_TOOL], provider="openai-api", base_url=BASE_URL,
        is_codex_backend=False, reasoning_config={"enabled": True, "effort": "persistent"},
    )
    for key in ("tools", "tool_choice", "parallel_tool_calls"):  # mirrors _codex_summary_attempt
        params.pop(key, None)
    assert downgrade_persistent_reasoning_for_toolless_request(params)
    wire = transport.preflight_kwargs(params, sanitize_harmony_tokens=True)
    assert wire["reasoning"]["effort"] == "max" and "experimental" not in wire["reasoning"]
    assert "tools" not in wire
    assert not any(i.get("type") in TIMING_TYPES for i in wire["input"])
    assert not downgrade_persistent_reasoning_for_toolless_request({"reasoning": {"effort": "high"}})


def test_codex_summary_attempt_downgrades_persistent(monkeypatch):
    from agent import chat_completion_helpers as cch

    sent = {}
    agent = NS(
        _build_api_kwargs=lambda msgs: {"model": "gpt-6.3-astra", "tools": [{"type": "clock"}], "tool_choice": "auto",
                                        "reasoning": {"experimental": {"persistent": {"deadline": "24h"}},
                                                      "summary": "auto"}},
        _interruptible_api_call=lambda kw: sent.update(kw) or NS(),
    )
    monkeypatch.setattr(cch, "_summary_text", lambda agent, resp, **k: "summary")
    assert cch._codex_summary_attempt(agent, [], "rid")(0) == "summary"
    assert sent["reasoning"] == {"summary": "auto", "effort": "max"} and "tools" not in sent
