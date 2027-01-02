"""Tests for tool call argument repair in the streaming assembly path.

The streaming path (run_agent._call_chat_completions) assembles tool call
deltas into full arguments.  When a model truncates or malforms the JSON
(e.g. GLM-5.1 via Ollama), the assembly path used to pass the broken JSON
straight through — setting has_truncated_tool_args but NOT repairing it.
That triggered the truncation handler to kill the session with /new required.

The fix: repair arguments in the streaming assembly path using
_repair_tool_call_arguments() so repairable malformations (trailing commas,
unclosed brackets, Python None) don't kill the session.
"""

import json

import pytest

from agent.chat_completion_helpers import _StreamingCall


def _accumulated(arguments: str) -> dict:
    return {0: {"id": "call_1", "type": "function", "function": {"name": "edit", "arguments": arguments}}}


def test_streamed_misnested_arguments_are_repaired_not_flagged_truncated():
    # deepseek-v4-flash via a portal closes an array of objects with "}}" where "}]}" is
    # required (#115061); the assembler must hand the tool a repaired call, not drop it
    # as an unrepairable "{}" flagged as truncated args.
    raw = '{"edits": [{"path": "a.py", "mode": "w"}, {"path": "b.py", "mode": "w"}}'
    calls, truncated = _StreamingCall._assemble_tool_calls(_accumulated(raw), "tool_calls")
    assert truncated is False
    assert json.loads(calls[0].function.arguments) == {
        "edits": [{"path": "a.py", "mode": "w"}, {"path": "b.py", "mode": "w"}],
    }


@pytest.mark.parametrize("cut", [
    '{"path": "a.py", "content": "line one\\n"',  # after a closed string
    '{"path": "a.py", "edits": [{"old": "a", "new": "b"}',  # after a nested value: ends in "}"
])
def test_cut_arguments_are_closed_up_only_for_a_tool_that_changes_nothing(cut):
    def assembled(name, arguments=cut):
        acc = _accumulated(arguments)
        acc[0]["function"]["name"] = name
        return _StreamingCall._assemble_tool_calls(acc, "tool_calls")[0][0].function.arguments

    # Undecodable, so validation refuses to run it. The last two read, but also install tools / promote tasks.
    for name in ("write_file", "skill_view", "kanban_list"):
        assert assembled(name) == cut
        assert json.loads(assembled(name, '{"path": "a.py",}')) == {"path": "a.py"}  # closed by the model: repaired
    assert json.loads(assembled("read_file"))["path"] == "a.py"


def test_streamed_mid_string_cut_stays_unrepairable():
    # Control: content cut inside a string is unrecoverable and must still be flagged,
    # never guessed into a wrong tool call.
    calls, truncated = _StreamingCall._assemble_tool_calls(_accumulated('{"q": "unterminated string'), None)
    assert truncated is True
    assert calls[0].function.arguments == '{"q": "unterminated string'

    # -- Already-valid JSON passes through unchanged --


    # -- Extra closing brackets (rare but happens) --


    # -- Real-world GLM-5.1 truncation pattern --
