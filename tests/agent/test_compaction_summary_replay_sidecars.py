"""Compaction summary must reach the wire when the merged tail row carried a replay sidecar.

``_merge_summary_into_tail_row`` rewrites the carried tail row's ``content``. The Anthropic,
Bedrock and Codex Responses converters replay a provider-native sidecar
(``anthropic_content_blocks`` / ``bedrock_content_blocks`` / ``codex_message_items``) verbatim and
ignore ``content``, so a stale sidecar silently drops the summary from the request.
"""

import copy
import json
from unittest.mock import MagicMock, patch

import pytest

from agent.anthropic_message_convert import convert_messages_to_anthropic
from agent.bedrock_adapter import convert_messages_to_converse
from agent.codex_responses_adapter import _chat_messages_to_responses_input
from agent.context_compressor import ContextCompressor

_MARKER = "SUMMARY_MARKER_7f3a"


def _tool_call(i):
    return {"id": f"call_{i:02d}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"n": i})}}


def _sidecar(wire, i):
    if wire == "anthropic":
        return {"anthropic_content_blocks": [
            {"type": "thinking", "thinking": f"thought {i}", "signature": f"sig{i:02d}"},
            {"type": "text", "text": f"Reading slice {i}"},
            {"type": "tool_use", "id": f"call_{i:02d}", "name": "read_file", "input": {"n": i}},
        ]}
    if wire == "bedrock":
        return {"bedrock_content_blocks": [
            {"text": f"Reading slice {i}"},
            {"toolUse": {"toolUseId": f"call_{i:02d}", "name": "read_file", "input": {"n": i}}},
        ]}
    return {"codex_message_items": [{
        "type": "message", "role": "assistant", "id": f"msg_{i:02d}", "status": "completed", "phase": "commentary",
        "content": [{"type": "output_text", "text": f"Reading slice {i}"}],
    }]}


def _history(wire, with_sidecar):
    def assistant_tool_call(i):
        row = {"role": "assistant", "content": f"Reading slice {i}", "tool_calls": [_tool_call(i)]}
        return {**row, **_sidecar(wire, i)} if with_sidecar else row

    def tool_result(i):
        return {"role": "tool", "tool_call_id": f"call_{i:02d}", "content": f"slice {i} " + "x" * 200}

    history = [{"role": "system", "content": "system prompt"}]
    for i in range(1, 4):
        history += [{"role": "user", "content": f"task {i}"}, assistant_tool_call(i), tool_result(i),
                    {"role": "assistant", "content": f"done {i}"}]
    return history + [{"role": "user", "content": "task four"}, assistant_tool_call(4), tool_result(4)]


def _wire_text(wire, messages):
    messages = copy.deepcopy(messages)
    if wire == "anthropic":
        return json.dumps(convert_messages_to_anthropic(messages, base_url="https://api.anthropic.com", model="claude-sonnet-5-5"))
    if wire == "bedrock":
        return json.dumps(convert_messages_to_converse(messages), default=str)
    return json.dumps(_chat_messages_to_responses_input(messages, current_issuer_kind="openai", current_issuer_model="gpt-5"))


def _compress(history):
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = f"{_MARKER}: three tasks done; nothing pending."
    with patch("agent.context_compressor.get_model_context_length", return_value=100000):
        compressor = ContextCompressor(model="test", quiet_mode=True, protect_first_n=3, protect_last_n=6)
    with patch("agent.context_compressor.call_llm", return_value=response):
        return compressor.compress(history)


@pytest.mark.parametrize("wire", ["anthropic", "bedrock", "codex"])
@pytest.mark.parametrize("with_sidecar", [False, True], ids=["no-sidecar", "replay-sidecar"])
def test_merged_summary_reaches_the_wire(wire, with_sidecar):
    compressed = _compress(_history(wire, with_sidecar))
    assert _MARKER in json.dumps(compressed)
    assert _MARKER in _wire_text(wire, compressed)


def _interleaved_turn(i):
    """One Anthropic response with signed thinking interleaved between two tool calls."""
    ids = [f"call_{i:02d}a", f"call_{i:02d}b"]
    blocks = [
        {"type": "thinking", "thinking": f"plan {i}", "signature": f"sigA{i:02d}"},
        {"type": "text", "text": f"Reading slice {i}"},
        {"type": "tool_use", "id": ids[0], "name": "read_file", "input": {"n": i}},
        {"type": "thinking", "thinking": f"then {i}", "signature": f"sigB{i:02d}"},
        {"type": "tool_use", "id": ids[1], "name": "read_file", "input": {"n": -i}},
    ]
    calls = [{"id": cid, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"n": n})}}
             for cid, n in zip(ids, (i, -i))]
    return [
        {"role": "assistant", "content": f"Reading slice {i}", "tool_calls": calls,
         "reasoning_details": [blocks[0], blocks[3]], "anthropic_content_blocks": blocks},
        *({"role": "tool", "tool_call_id": cid, "content": f"slice {cid} " + "x" * 200} for cid in ids),
    ]


def test_merged_summary_keeps_interleaved_signed_thinking_order():
    """The rewrite takes the summary into the replayed text without regrouping signed thinking
    (rebuilding from ``reasoning_details`` + ``tool_calls`` would put both thinking blocks first)."""
    history = [{"role": "system", "content": "system prompt"}]
    for i in range(1, 4):
        history += [{"role": "user", "content": f"task {i}"}, *_interleaved_turn(i),
                    {"role": "assistant", "content": f"done {i}"}]
    history += [{"role": "user", "content": "task four"}, *_interleaved_turn(4)]
    wire = convert_messages_to_anthropic(copy.deepcopy(_compress(history)), base_url="https://api.anthropic.com",
                                         model="claude-sonnet-5-5")[1]
    carrier = next(m for m in wire if _MARKER in json.dumps(m))
    assert carrier["role"] == "assistant"
    shape = [(b["type"], b.get("signature") or b.get("id")) for b in carrier["content"]]
    i = int(shape[0][1][-2:])
    assert shape == [("thinking", f"sigA{i:02d}"), ("text", None), ("tool_use", f"call_{i:02d}a"),
                     ("thinking", f"sigB{i:02d}"), ("tool_use", f"call_{i:02d}b")]
    assert _MARKER in carrier["content"][1]["text"]


def _rich_sidecar(wire, i):
    """A cited Anthropic text block; a Codex commentary item followed by the final answer."""
    if wire == "anthropic":
        return {"anthropic_content_blocks": [
            {"type": "thinking", "thinking": f"thought {i}", "signature": f"sig{i:02d}"},
            {"type": "text", "text": f"Reading slice {i}", "citations": [{
                "type": "char_location", "cited_text": "slice", "document_index": 0,
                "start_char_index": 0, "end_char_index": 5}]},
            {"type": "tool_use", "id": f"call_{i:02d}", "name": "read_file", "input": {"n": i}},
        ]}
    return {"codex_message_items": [
        {"type": "message", "role": "assistant", "id": f"msg_c{i:02d}", "status": "completed", "phase": "commentary",
         "content": [{"type": "output_text", "text": f"Checking slice {i}"}]},
        {"type": "message", "role": "assistant", "id": f"msg_f{i:02d}", "status": "completed", "phase": "final_answer",
         "content": [{"type": "output_text", "text": f"Reading slice {i}"}]},
    ]}


@pytest.mark.parametrize("wire", ["anthropic", "codex"])
def test_merged_summary_keeps_the_carriers_native_blocks(wire):
    """Carrying the summary only adds its text: a cited block, the commentary item and both
    phases of the carrier still reach the wire unchanged."""
    history = _history(wire, with_sidecar=False)
    for i, row in enumerate(history):
        if row.get("tool_calls"):
            history[i] = {**row, **_rich_sidecar(wire, int(row["tool_calls"][0]["id"][-2:]))}
    carrier = next(m for m in _compress(history) if _MARKER in json.dumps(m) and m.get("tool_calls"))
    n = int(carrier["tool_calls"][0]["id"][-2:])
    sent = json.loads(_wire_text(wire, [{"role": "user", "content": "q"}, carrier]))
    if wire == "anthropic":
        blocks = sent[1][1]["content"]
        assert _rich_sidecar(wire, n)["anthropic_content_blocks"][1] in blocks
        assert _MARKER in json.dumps(blocks)
        return
    replies = [item for item in sent if item.get("role") == "assistant"]
    assert [r.get("phase") for r in replies] == ["commentary", "final_answer"]
    assert f"Checking slice {n}" in replies[0]["content"][0]["text"]
    assert _MARKER in replies[1]["content"][0]["text"]




@pytest.mark.parametrize("stale", ["summary", "commentary"])
def test_codex_phases_do_not_mask_a_stale_handoff(stale):
    from session_rules.turns import _SUMMARY_END_MARKER

    history = _history("codex", with_sidecar=False)
    for row in history:
        if row.get("tool_calls"):
            row.update(_rich_sidecar("codex", int(row["tool_calls"][0]["id"][-2:])))
    carrier = next(m for m in _compress(history) if _MARKER in json.dumps(m) and m.get("tool_calls"))
    commentary, final = carrier["codex_message_items"]
    if stale == "summary":
        part = final["content"][0]
        part["text"] = part["text"].replace(_MARKER, "STALE_HANDOFF")
    else:
        commentary["content"][0]["text"] += "STALE_HANDOFF" + _SUMMARY_END_MARKER
    sent = _wire_text("codex", [{"role": "user", "content": "q"}, carrier])
    assert "STALE_HANDOFF" not in sent and sent.count(_MARKER) == 1
