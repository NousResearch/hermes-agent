"""Summarizer input keeps tool identity: calls carry ``#N`` and results repeat it with the tool name.

Before, a turn firing several calls of the same tool produced back-to-back
``[TOOL RESULT <opaque id>]`` blobs the summarizer could only pair with the
``name(args)`` lines by position, and a failed ``read_file`` was
indistinguishable from a failed ``terminal`` once the id was the only label.
Ported from PrimeIntellect-ai/prime-agent#2424.
"""

import json
from unittest.mock import patch

import pytest

from agent.compaction.attempt import summary_view
from agent.compaction.context_compressor import ContextCompressor


@pytest.fixture()
def compressor():
    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=100000):
        return ContextCompressor(model="test/model", threshold_percent=0.85, protect_first_n=2,
                                 protect_last_n=2, quiet_mode=True)


def _call(call_id: str, name: str, args: str) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": args}}


@pytest.mark.parametrize("tools", [("clarify", "read_file"), ("read_file", "clarify")])
def test_summary_window_keeps_only_the_clarify_result_filtered_when_ids_repeat(tools):
    originals = []
    for tool in tools:
        originals.extend([
            {"role": "user", "content": "Next task"},
            {"role": "assistant", "content": "", "tool_calls": [_call("call_1", tool, "{}")]},
            {"role": "tool", "tool_call_id": "call_1", "content": f"raw {tool}"},
        ])
    plan = [dict(row, content="filtered") if row["role"] == "tool" else row for row in originals]

    window = summary_view(plan, originals, 2, len(originals))
    results = [row["content"] for row in window if row["role"] == "tool"]
    assert dict(zip(tools, results, strict=True)) == {"clarify": "filtered", "read_file": "raw read_file"}


def test_same_tool_called_twice_pairs_results_by_index(compressor):
    turns = [
        {"role": "assistant", "content": "", "tool_calls": [
            _call("call_" + "a" * 60, "read_file", '{"path": "a.py"}'),
            _call("call_" + "b" * 60, "read_file", '{"path": "b.py"}'),
        ]},
        {"role": "tool", "tool_call_id": "call_" + "a" * 60, "name": "read_file", "content": "contents of a"},
        {"role": "tool", "tool_call_id": "call_" + "b" * 60, "name": "read_file", "content": '{"error": "b.py missing"}'},
    ]
    out = compressor._serialize_for_summary(turns)
    assert '  #1 read_file({"path": "a.py"})' in out
    assert '  #2 read_file({"path": "b.py"})' in out
    assert "[TOOL RESULT #1 read_file]: contents of a" in out
    assert '[TOOL RESULT #2 read_file]: {"error": "b.py missing"}' in out
    # The opaque provider id never reaches the summarizer once the call is indexed.
    assert "a" * 60 not in out


@pytest.mark.parametrize("sibling", ["terminal", "read_file"])
def test_result_without_a_unique_call_keeps_its_id_and_name(compressor, sibling):
    turns = [
        {"role": "assistant", "_tool_call_uids": {"toolu_1": ["u1", "u2"]}, "tool_calls": [
            {**_call("toolu_1", "read_file", "{}"), "response_item_id": "fc_a"},
            {**_call("toolu_1", sibling, "{}"), "response_item_id": "fc_b"},
        ]},
        {"role": "tool", "tool_call_id": "toolu_1", "content": "ambiguous"},
        {"role": "tool", "tool_call_id": "toolu_1|fc_a", "_tool_call_uid": "u2", "content": "contradiction"},
        {"role": "user", "content": "Continue"},
        {"role": "tool", "tool_call_id": "fc_a", "name": "terminal", "content": "orphan"},
    ]
    text = compressor._serialize_for_summary(turns)
    assert "[TOOL RESULT toolu_1]: ambiguous" in text
    assert "[TOOL RESULT toolu_1|fc_a]: contradiction" in text
    assert "[TOOL RESULT fc_a terminal]: orphan" in text


@pytest.mark.parametrize("call_ids, results", [
    (("call_1|fc_a", "call_1|fc_b"), ("call_1|fc_a", "fc_b")),
    (("call_1", "call_1"), ("call_1", "call_1")),
], ids=["bridge-aliases", "folded-occurrences"])
@pytest.mark.parametrize("tail_mode", ["lean", "legacy"])
def test_parallel_results_keep_their_call_in_both_summary_formats(compressor, call_ids, results, tail_mode):
    compressor.tail_mode = tail_mode
    turns = [
        {"role": "user", "content": "Compare the files"},
        {"role": "assistant", "tool_calls": [
            _call(call_ids[0], "read_file", '{"path":"a"}'),
            _call(call_ids[1], "read_file", '{"path":"b"}'),
        ]},
        {"role": "tool", "tool_call_id": results[1], "content": "second"},
        {"role": "tool", "tool_call_id": "call_1", "content": "uncertain"},
        {"role": "tool", "tool_call_id": results[0], "content": "first"},
    ]
    if call_ids[0] == call_ids[1]:
        turns[1]["_tool_call_uids"] = {"call_1": ["u1", "u2"]}
        turns[2]["_tool_call_uid"], turns[-1]["_tool_call_uid"] = "u2", "u1"
    text = compressor._serialize_for_summary(turns)
    assert "[TOOL RESULT #2 read_file]: second" in text
    assert "[TOOL RESULT #1 read_file]: first" in text
    with patch.object(compressor, "_call_summary_llm", return_value="Compared the files.") as summarize:
        compressor._generate_summary(turns)
    messages = summarize.call_args.args[0]
    assert [(m["tool_call_id"], m["content"]) for m in messages if m["role"] == "tool"] == [
        (call_ids[0], "first"), (call_ids[1], "second"),
    ]
    assert any(m["role"] == "assistant" and "[TOOL RESULT call_1]: uncertain" in m["content"] for m in messages)


@pytest.mark.parametrize("late", [
    {"tool_call_id": "call_1", "name": "clarify"},
    {"tool_call_id": "call_1", "_tool_call_uid": "a"},
    {"tool_call_id": "call_1|fc_a"},
])
def test_late_results_do_not_displace_the_current_reply(compressor, late):
    turns = [
        {"role": "user", "content": "Read the selected file."},
        {"role": "assistant", "_tool_call_uids": {"call_1": "a"}, "tool_calls": [_call("call_1|fc_a", "clarify", "{}")]},
        {"role": "assistant", "_tool_call_uids": {"call_1": "b"}, "tool_calls": [_call("call_1|fc_b", "read_file", "{}")]},
        {"role": "tool", **late, "content": "late answer"},
        {"role": "tool", "tool_call_id": "call_1|fc_b", "content": "file contents"},
    ]
    with patch.object(compressor, "_call_summary_llm", return_value="Read the file.") as summarize:
        compressor._generate_summary(turns)
    messages = summarize.call_args.args[0]
    replies = [(m["tool_call_id"], m["content"]) for m in messages if m["role"] == "tool"]
    assert replies[-1] == ("call_1|fc_b", "file contents")
    assert any(m["role"] == "assistant" and "late answer" in m["content"] for m in messages)


@pytest.mark.parametrize("question, result_id", [
    (_call("a|item", "clarify", "{}"), "a"),
    ({**_call("item", "clarify", "{}"), "call_id": "a"}, "a|item"),
])
def test_folded_call_uid_identifies_the_filtered_result(compressor, question, result_id):
    answer = json.dumps({"question": "Choose a file" + "?" * 500, "user_response": "report.md"})
    contents = "file contents " * 40
    turns = [
        {"role": "user", "content": "Read the selected file."},
        {"role": "assistant", "_tool_call_uids": {"a": ["u1", None]}, "tool_calls": [
            question, _call(result_id, "read_file", "{}"),
        ]},
        {"role": "tool", "tool_call_id": result_id, "_tool_call_uid": "u1", "content": answer},
        {"role": "tool", "tool_call_id": result_id, "name": "read_file", "content": contents},
        {"role": "assistant", "content": "Read the file."},
    ]
    plan, _ = compressor._prune_old_tool_results(turns, protect_tail_count=1)
    text = compressor._serialize_for_summary(summary_view(plan, turns, 0, len(turns)))
    assert '[TOOL RESULT #1 clarify]: [clarify] user responded: "report.md"' in text
    assert f"[TOOL RESULT #2 read_file]: {contents.strip()}" in text
