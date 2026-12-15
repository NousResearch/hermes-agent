"""A failed call keeps its failure mark when the runtime appends a note after the tool's JSON (the
loop warning on a repeated identical failure): the row must not read as a command that ran."""
import json

from agent.display import _detect_tool_failure
from agent.tool_guardrails import append_tool_result_note


def test_a_note_after_the_json_body_keeps_the_failure_and_its_summary():
    denied = json.dumps({"output": "", "exit_code": -1, "error": "BLOCKED: denied", "status": "blocked",
                         "user_summary": "You denied this command — it did not run."})
    warned = append_tool_result_note(denied, "[Tool loop warning: repeated_exact_failure_warning; count=2; ...]")
    assert _detect_tool_failure("terminal", warned) == _detect_tool_failure("terminal", denied)
    assert _detect_tool_failure("terminal", warned)[0] is True

    ok = append_tool_result_note(json.dumps({"output": "hi", "exit_code": 0}), "[hint]")
    assert _detect_tool_failure("terminal", ok) == (False, "")
