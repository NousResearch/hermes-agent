"""Summarizer input keeps tool identity: calls carry ``#N`` and results repeat it with the tool name.

Before, a turn firing several calls of the same tool produced back-to-back
``[TOOL RESULT <opaque id>]`` blobs the summarizer could only pair with the
call lines by position, and a failed ``read_file`` was
indistinguishable from a failed ``terminal`` once the id was the only label.
Ported from PrimeIntellect-ai/prime-agent#2424.
"""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.compaction.context_compressor import ContextCompressor
from agent.tool_history_as_text import tool_history_for_request


@pytest.fixture()
def compressor():
    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=100000):
        return ContextCompressor(model="test/model", threshold_percent=0.85, protect_first_n=2,
                                 protect_last_n=2, quiet_mode=True)


def _call(call_id: str, name: str, args: str) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": args}}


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
    assert '  #1 read_file args={"path": "a.py"}' in out
    assert '  #2 read_file args={"path": "b.py"}' in out
    assert "[TOOL RESULT #1 read_file]: contents of a" in out
    assert '[TOOL RESULT #2 read_file]: {"error": "b.py missing"}' in out
    # The opaque provider id never reaches the summarizer once the call is indexed.
    assert "a" * 60 not in out


def test_result_without_a_serialized_call_keeps_id_and_name(compressor):
    turns = [{"role": "tool", "tool_call_id": "orphan-1", "name": "terminal", "content": "ok"}]
    assert "[TOOL RESULT orphan-1 terminal]: ok" in compressor._serialize_for_summary(turns)


@pytest.mark.parametrize("args", [
    json.dumps({"code": "import os\nprint(os.getcwd())\n" * 200}),
    json.dumps({"code": " " * 50_000}),
    json.dumps({"k" * 50_000: 1}),
    "[" * 50_000,
    '{"code": "import os',
], ids=["long-code", "whitespace", "long-key", "deep-nesting", "cut-json"])
def test_calls_are_never_rendered_in_call_syntax_and_stay_capped(compressor, args):
    """A summarizer shown ``execute_code({"code": "imp...)`` can copy it into the summary as a broken call."""
    out = compressor._serialize_for_summary([
        {"role": "assistant", "content": "", "tool_calls": [_call("c1", "execute_code", args)]},
        {"role": "tool", "tool_call_id": "c1", "name": "execute_code", "content": "ok"},
    ])
    assert "  #1 execute_code args=" in out and "execute_code(" not in out
    assert "[TOOL RESULT #1 execute_code]: ok" in out
    assert len(out) < compressor._TOOL_ARGS_MAX + 200


def test_object_shaped_call_arguments_are_redacted_like_dict_ones(compressor, monkeypatch):
    """The summary persists, so the user's display opt-out from masking does not apply to it."""
    monkeypatch.setenv("HERMES_REDACT_SECRETS", "false")
    secret = "sk-ant-api03-" + "A1b2C3d4" * 8
    args = json.dumps({"command": f"export ANTHROPIC_API_KEY={secret}"})
    call = SimpleNamespace(id="c1", function=SimpleNamespace(name="terminal", arguments=args))
    out = compressor._serialize_for_summary([{"role": "assistant", "content": "", "tool_calls": [call]}])
    assert "  #1 terminal args=" in out and "export" in out
    assert secret not in out


def test_typed_history_flattened_for_a_tools_free_request_avoids_call_syntax():
    """Anthropic and Bedrock get the summarizer's typed calls as text: same shape, same risk."""
    call = _call("c1", "execute_code", '{"code": "import os')
    (msg,) = tool_history_for_request([{"role": "assistant", "content": "", "tool_calls": [call]}], None)
    assert '  execute_code args={"code": "import os' in msg["content"] and "execute_code(" not in msg["content"]
