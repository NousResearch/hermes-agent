"""Structured tool output must not inherit the plain-text chars-per-token estimate."""

import json
from types import SimpleNamespace

import pytest

from agent.model_metadata import (
    _wire_message_shadow,
    estimate_messages_tokens_rough,
    estimate_tokens_rough,
)
from agent.turn_context import _preflight_request_tokens
from agent.turn_preflight import PreflightGateVerdict, run_preflight_compression
from agent.usage_anchor import capture_usage_anchor


def _tool_result(content: str) -> dict:
    return {
        "role": "tool",
        "name": "read_file",
        "tool_call_id": "call-1",
        "content": content,
    }


def _plain_estimate(message: dict) -> int:
    return estimate_tokens_rough(str(_wire_message_shadow(message)))


def test_nested_json_counts_structure_and_unicode_values():
    message = _tool_result(json.dumps({
        "result": {"records": [{"name": "Привет 世界", "values": [1, 2, 3]}]},
    }, ensure_ascii=False))

    estimate = estimate_messages_tokens_rough([message])

    assert estimate > _plain_estimate(message)


def test_large_numeric_array_counts_each_json_value():
    message = _tool_result(json.dumps({"values": list(range(1_000))}, separators=(",", ":")))

    estimate = estimate_messages_tokens_rough([message])

    assert estimate > 1_000
    assert estimate > _plain_estimate(message)


def test_multilingual_json_retains_existing_unicode_estimate():
    message = _tool_result(json.dumps(
        {"日本語": "これは日本語", "العربية": "مرحبا", "русский": "Привет"},
        ensure_ascii=False,
        separators=(",", ":"),
    ))

    assert estimate_messages_tokens_rough([message]) > _plain_estimate(message)


def test_plain_conversation_and_non_json_tool_text_keep_the_generic_estimate():
    conversation = {"role": "user", "content": "Please summarize the result in one sentence."}
    tool_text = _tool_result("The operation succeeded and returned three records.")

    assert estimate_messages_tokens_rough([conversation]) == _plain_estimate(conversation)
    assert estimate_messages_tokens_rough([tool_text]) == _plain_estimate(tool_text)


def test_mixed_tool_results_are_priced_per_message():
    structured = _tool_result('{"items":[1,2,3]}')
    prose = _tool_result("Found three matching records.")

    assert estimate_messages_tokens_rough([structured, prose]) == (
        estimate_messages_tokens_rough([structured])
        + estimate_messages_tokens_rough([prose])
    )


def test_unchanged_structured_result_uses_the_message_estimate_memo(monkeypatch):
    import agent.model_metadata as metadata

    original_loads = metadata.json.loads
    calls = 0

    def counted_loads(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_loads(*args, **kwargs)

    monkeypatch.setattr(metadata.json, "loads", counted_loads)
    messages = [_tool_result('{"rows":[{"id":1},{"id":2}]}')]

    first = estimate_messages_tokens_rough(messages)
    second = estimate_messages_tokens_rough(messages)

    assert first == second
    assert calls == 1


@pytest.mark.parametrize("offset,should_compact", [(-1, False), (0, True), (1, True)])
def test_preflight_threshold_boundary(offset, should_compact):
    threshold = 54_400
    base = [{"role": "user", "content": "Read records.json"}]
    messages = base + [
        {"role": "assistant", "tool_calls": [{"id": "call-1"}]},
        _tool_result('{"rows":[{"id":1}]}'),
    ]
    delta = estimate_messages_tokens_rough(messages[2:])
    agent = SimpleNamespace(
        _usage_anchor=capture_usage_anchor(threshold - delta + offset, 0, base),
        tools=None,
        api_mode="chat_completions",
        provider="openai",
        model="mock-model",
        base_url="https://mock.invalid",
    )

    pressure = _preflight_request_tokens(agent, messages, "")

    assert pressure == threshold + offset
    assert (pressure >= threshold) is should_compact


def test_reported_dense_json_failure_compacts_before_mock_provider_call(monkeypatch):
    """Regression for #170566: the old char/4 estimate stayed below 54,400."""
    threshold = 54_400
    records = [
        {"id": i, "name": f"record-{i}", "tags": ["a", "b", "c"], "ok": True, "v": [1, 2, 3]}
        for i in range(640)
    ]
    payload = "[\n" + ",\n".join(json.dumps(record) for record in records) + "\n]"
    base = [{"role": "user", "content": "Read records.json and report the count."}]
    messages = base + [
        {
            "role": "assistant",
            "tool_calls": [{
                "id": "call-1",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"path":"records.json"}'},
            }],
        },
        _tool_result(payload),
    ]
    compressor = SimpleNamespace(
        threshold_tokens=threshold,
        context_length=64_000,
        should_compress=lambda tokens: tokens >= threshold,
        get_active_compression_failure_cooldown=lambda: None,
    )
    agent = SimpleNamespace(
        _usage_anchor=capture_usage_anchor(32_000, 20, base),
        tools=None,
        api_mode="chat_completions",
        provider="openai",
        model="mock-model",
        base_url="https://mock.invalid",
        compression_enabled=True,
        context_compressor=compressor,
        _clear_context_overflow_warn=lambda: None,
        _emit_status=lambda *_args: None,
        _compress_context=lambda rows, system, **_kwargs: (list(rows), system),
    )
    pressure = _preflight_request_tokens(agent, messages, "")
    legacy_pressure = 32_020 + _plain_estimate(messages[-1])
    verdict = PreflightGateVerdict(
        action="fallthrough",
        pending_moa_prepared_request=None,
        messages=messages,
        active_system_prompt="",
        conversation_history=list(messages),
        api_call_count=1,
        compression_attempts=0,
        final_response="",
        failed=False,
        _turn_exit_reason=None,
        _compression_timeout_exhausted=False,
        _preflight_compression_blocked=False,
        _provider_overflow_recovery_pending=False,
        _last_preflight_pressure=None,
    )

    class MockProvider:
        calls = 0
        prompt_tokens = 66_400

        def send(self):
            self.calls += 1
            if self.prompt_tokens > 64_000:
                raise RuntimeError("context_length_exceeded")

    provider = MockProvider()
    monkeypatch.setattr("agent.turn_preflight.ensure_compression_feasibility_checked", lambda *_: None)
    monkeypatch.setattr("agent.turn_preflight._reset_retry_state_after_compaction", lambda *_: None)
    monkeypatch.setattr("agent.turn_preflight._refund_api_call", lambda _agent, count: count - 1)
    monkeypatch.setattr("agent.turn_preflight._clear_overflow_warn", lambda *_: None)
    monkeypatch.setattr("agent.turn_preflight.conversation_history_after_compression", lambda *_: [])
    monkeypatch.setattr(
        "agent.turn_preflight.automatic_compaction_status_message",
        lambda *_args, **_kwargs: "",
    )
    monkeypatch.setattr("agent.conversation_loop._maybe_grow_local_window", lambda *_args: None)
    monkeypatch.setattr(
        "agent.conversation_loop._should_skip_model_call_for_reference_handoff",
        lambda *_args: False,
    )

    assert len(payload) > 50_000
    assert legacy_pressure < threshold
    assert provider.prompt_tokens > 64_000
    result = run_preflight_compression(
        agent,
        verdict,
        compressor=compressor,
        request_pressure_tokens=pressure,
        provider_overflow_preflight=False,
        defer_preflight=lambda _tokens: False,
        moa_prepared_request=None,
        system_message="",
        user_message="Read records.json",
        max_compression_attempts=1,
        effective_task_id="task-1",
    )
    if result.action == "fallthrough":
        provider.send()

    assert result.action == "continue"
    assert provider.calls == 0
    assert [(row["role"], row.get("tool_call_id")) for row in result.messages[-2:]] == [
        ("assistant", None),
        ("tool", "call-1"),
    ]
    assert result.messages[-2]["tool_calls"][0]["id"] == result.messages[-1]["tool_call_id"]
