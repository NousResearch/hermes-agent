"""A re-inserted copy of one tool call must not be sent structurally twice.

Regression for the 2026-12-02 summary failure:
``Error code: 400 - Duplicate value for 'tool_call_id' ... in message[6]``.
After a compaction re-inserts the active copy of a turn, the summary window can
carry the archived and the active copy of the same call.  The typed input builder
used to emit both, and strict providers (DeepSeek) reject the request, which drops
the whole summary to a deterministic fallback.
"""

from agent.context_compressor_typed_input import typed_summary_messages


def _run(turns, records):
    return typed_summary_messages(turns, records, [(0, records)], lambda m: False, lambda s: s)


def test_duplicate_tool_call_id_is_emitted_once():
    tc = [{"id": "call_dup", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]
    turns = [
        {"role": "assistant", "content": "", "tool_calls": tc},
        {"role": "tool", "tool_call_id": "call_dup", "content": "[terminal] ok"},
        {"role": "assistant", "content": "", "tool_calls": tc},
        {"role": "tool", "tool_call_id": "call_dup", "content": "[terminal] ok"},
    ]
    records = ["[ASSISTANT]: call", "[TOOL RESULT]: ok", "[ASSISTANT]: call", "[TOOL RESULT]: ok"]
    out = _run(turns, records)
    ids = [m.get("tool_call_id") for m in out if m["role"] == "tool"]
    assert ids == ["call_dup"]
    assert len(ids) == len(set(ids))
    # The duplicate copy degrades to text instead of disappearing from the digest.
    assert any(m["role"] == "assistant" and "call" in (m.get("content") or "") for m in out)


def test_distinct_calls_keep_their_structural_pairs():
    tc_a = [{"id": "call_a", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]
    tc_b = [{"id": "call_b", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]
    turns = [
        {"role": "assistant", "content": "", "tool_calls": tc_a},
        {"role": "tool", "tool_call_id": "call_a", "content": "a"},
        {"role": "assistant", "content": "", "tool_calls": tc_b},
        {"role": "tool", "tool_call_id": "call_b", "content": "b"},
    ]
    records = ["[ASSISTANT]: a", "[TOOL RESULT]: a", "[ASSISTANT]: b", "[TOOL RESULT]: b"]
    out = _run(turns, records)
    assert [m["tool_call_id"] for m in out if m["role"] == "tool"] == ["call_a", "call_b"]
