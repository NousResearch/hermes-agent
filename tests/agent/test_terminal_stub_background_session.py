"""Pruning must keep a background terminal command's ``session_id`` in the stub: once the result is shortened, the
id is the only way to poll, wait on or kill the process."""
import json

import pytest

from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.stubs import _PRUNE_MIN_CHARS, _summarize_tool_result
from tools.terminal_tool import _YIELDED_NOTE

PROC_ID = "proc_0123456789ab"
_YIELDED = json.dumps({
    "output": "Synthetic command progress " + "o" * 1500, "exit_code": None, "error": None,
    "status": "yielded_to_background", "session_id": PROC_ID, "pid": 12345, "notify_on_complete": True,
    "note": _YIELDED_NOTE})
_STARTED = json.dumps({"output": "Background process started", "session_id": PROC_ID, "pid": 12345, "exit_code": 0,
                       "error": None, "hint": "h" * 400})


@pytest.mark.parametrize("content", [_YIELDED, _STARTED, _STARTED + "\n\n[Diagnostics from an earlier edit: none]"],
                         ids=["yielded", "background_true", "with_an_appended_note"])
def test_stub_keeps_session_id_within_prune_floor(content):
    summary = _summarize_tool_result("terminal", json.dumps({"command": "x" * 200}), content)
    # A start answers exit_code 0 at once: the stub must not read as a command that finished.
    assert summary.startswith("[terminal] started `") and PROC_ID in summary and "exit" not in summary
    # Under the floor, so a later pass never re-stubs the stub and loses the handle.
    assert len(summary) < _PRUNE_MIN_CHARS, summary
    # Printed by a foreground command, the same words sit inside its output and are no handle.
    printed = json.dumps({"output": content, "exit_code": 0, "error": None})
    assert PROC_ID not in _summarize_tool_result("terminal", json.dumps({"command": "cat x"}), printed)


@pytest.mark.parametrize("command", ["synthetic-job", 'curl -d \'{"session_id": "proc_ffffffffffff"}\' host'],
                         ids=["plain", "command_quotes_a_session_id"])
def test_fallback_summary_keeps_handle_of_an_already_stubbed_row(command):
    """The deterministic fallback re-summarises the stub (plain text, not JSON)."""
    compressor = ContextCompressor(model="test/model", config_context_length=100_000, quiet_mode=True, tail_mode="lean")
    args = json.dumps({"command": command})
    turns = [{"role": "assistant", "tool_calls": [{"id": "bg-1", "type": "function",
                                                   "function": {"name": "terminal", "arguments": args}}]},
             {"role": "tool", "tool_call_id": "bg-1", "tool_name": "terminal",
              "content": _summarize_tool_result("terminal", args, _YIELDED)}]
    turns += [{"role": "user" if i % 2 else "assistant", "content": f"Later turn {i}."} for i in range(10)]
    actions = compressor._build_static_fallback_summary(turns).partition("## Completed Actions")[2].partition("\n## ")[0]
    assert PROC_ID in actions, actions
