"""Structured tool output must not inherit the plain-text chars-per-token estimate."""

import json
from types import SimpleNamespace

import pytest

from agent.model_metadata import (
    _wire_message_shadow,
    estimate_messages_tokens_rough,
    estimate_request_tokens_rough,
    estimate_tokens_rough,
)
from agent.turn_context import _preflight_request_tokens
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


@pytest.fixture
def read_file_payload():
    """read_file returns numbered records inside an escaped JSON string."""
    records = [
        json.dumps({"id": i, "name": f"record-{i}", "tags": ["a", "b", "c"],
                    "ok": True, "v": [1, 2, 3]})
        for i in range(1, 641)
    ]
    file_content = "\n".join(records)
    numbered_content = "\n".join(
        f"{i}|{record}" for i, record in enumerate(records, 1)
    )
    return json.dumps({
        "content": numbered_content,
        "total_lines": len(records),
        "file_size": len(file_content.encode("utf-8")),
        "truncated": False,
    }, ensure_ascii=False)


def test_read_file_envelope_crosses_preflight_threshold(read_file_payload):
    threshold = 54_400
    base = [{"role": "user", "content": "Read records.json and report the count."}]
    messages = base + [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call-1",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"path":"records.json"}'},
            }],
        },
        _tool_result(read_file_payload),
    ]
    agent = SimpleNamespace(
        _usage_anchor=capture_usage_anchor(32_000, 20, base),
        tools=None,
        api_mode="chat_completions",
        provider="openai",
        model="mock-model",
        base_url="https://mock.invalid",
    )

    legacy_pressure = 32_020 + _plain_estimate(messages[-1])
    pressure = _preflight_request_tokens(agent, messages, "")

    assert agent._request_pressure_anchored
    assert legacy_pressure < threshold <= pressure


def test_responses_read_file_output_crosses_preflight_threshold(read_file_payload):
    item = {"type": "function_call_output", "call_id": "call-1", "output": read_file_payload}
    prompt = "base" * 32_000

    pressure = estimate_request_tokens_rough([item], system_prompt=prompt)

    assert estimate_tokens_rough(prompt) + _plain_estimate(item) < 54_400 <= pressure


def test_parsing_decimals_cannot_reduce_the_wire_estimate():
    payload = "[" + ",".join(["1.00000000000000000000"] * 4_000) + "]"
    message = _tool_result(payload)

    assert estimate_messages_tokens_rough([message]) >= _plain_estimate(message)
