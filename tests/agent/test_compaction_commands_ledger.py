"""Lean compaction keeps each compacted terminal command verbatim with the outcome its result recorded."""

import json
from unittest.mock import MagicMock, patch

from agent.context_compressor import ContextCompressor
from agent.context_compressor_ledgers import COMMANDS_HEADING
from agent.context_compressor_prune import terminal_stub
from agent.context_compressor_tail import demote_stale_tail_tools


def _compressor():
    with patch("agent.context_compressor.get_model_context_length", return_value=100_000):
        c = ContextCompressor(model="test/model", threshold_percent=0.85, protect_first_n=2,
                              protect_last_n=2, quiet_mode=True, tail_mode="lean")
        _ = c.context_length
    c._session_id = "sess-cmd-ledger"
    return c


def _call(call_id, command, **extra):
    args = json.dumps({"command": command, **extra})
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": "terminal", "arguments": args}}]}


def _result(call_id, content):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def _summary(turns, previous=None, reply="## Goal\nFix the tests.\n\n## Completed Actions\n1. Ran the tests."):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = reply
    c = _compressor()
    c._previous_summary = previous
    with patch("agent.context_compressor.call_llm", return_value=resp):
        summary = c._generate_summary(turns)
    assert summary is not None
    return summary


def _demoted(call_id, command, content):
    """The row a previous compaction's lean tail left after demoting this result to a recovery stub."""
    rows = [_call(call_id, command), {**_result(call_id, content), "tool_name": "terminal"}]
    for n in range(7):
        rows += [_call(f"pad{n}", "true"), _result(f"pad{n}", "{}")]
    demoted, count = demote_stale_tail_tools(rows, 0, "sess-cmd-ledger")
    assert count == 1
    return rows[0], demoted[1]


def test_commands_listed_verbatim_with_latest_outcome_across_compactions():
    failing = json.dumps({"output": "collected 3\nFAILED tests/test_a.py::test_x - AssertionError", "exit_code": 1})
    turns = [
        {"role": "user", "content": "fix tests/test_a.py"},
        _call("c1", "pytest tests/test_a.py -q"), _result("c1", failing),
        _call("c2", "git status --short", workdir="/repo"),
        _result("c2", json.dumps({"output": " M a.py", "exit_code": 0})),
        _call("c3", "rm -rf /"), _result("c3", "BLOCKED: User denied this command."),
        # Already pruned on an earlier pass: only the stub line survives.
        _call("c4", "ruff check ."),
        _result("c4", terminal_stub({"command": "ruff check ."}, json.dumps({"output": "a.py:1 F401\nFound 1 error.", "exit_code": 1}), 0)),
        # Demoted by an earlier compaction's lean tail: the stub keeps the exit code.
        *_demoted("c6", "make lint", json.dumps({"output": "x" * 2_000, "exit_code": 2})),
        # Rerun of the first command after the fix: its newest outcome wins and it moves to the end.
        _call("c5", "pytest tests/test_a.py -q"), _result("c5", json.dumps({"output": "3 passed", "exit_code": 0})),
    ]
    # The previous compaction's ledger carries forward; the summary model's paraphrased copy of it does not.
    previous = f"## Goal\nFix the tests.\n\n{COMMANDS_HEADING}\n- `make build` -> exit 0\n- `pytest tests/test_a.py -q` -> exit 1 (ran x2)\n(note)"
    reply = f"## Goal\nFix the tests.\n\n{COMMANDS_HEADING}\n- `make build` -> passed fine\n\n## Completed Actions\n1. Ran the tests."
    summary = _summary(turns, previous, reply)
    assert summary.count(COMMANDS_HEADING) == 1 and "passed fine" not in summary
    section = summary[summary.index(COMMANDS_HEADING):].split("\n## ")[0]
    rows = [line for line in section.splitlines() if line.startswith("- ")]
    assert rows == [
        "- `make build` -> exit 0",
        "- `git status --short` (in /repo) -> exit 0",
        "- `rm -rf /` -> blocked, did not run",
        "- `ruff check .` -> exit 1 | last: Found 1 error.",
        "- `make lint` -> exit 2",
        "- `pytest tests/test_a.py -q` -> exit 0 (ran x4)",
    ]


def test_no_terminal_calls_adds_no_section():
    turns = [{"role": "user", "content": "explain the plan"}, {"role": "assistant", "content": "Here is the plan."}]
    assert COMMANDS_HEADING not in _summary(turns)
