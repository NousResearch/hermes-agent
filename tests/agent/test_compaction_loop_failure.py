"""A loop warning must not turn a refused write into a success during compaction."""
import json

import pytest

from agent.compaction.context_compressor import _summarize_tool_result
from agent.tool_guardrails import ToolCallGuardrailController, append_toolguard_guidance


@pytest.mark.parametrize("tool", ["write_file", "tool_call"])
def test_repeated_write_failure_survives_loop_guidance(tool):
    args = {"path": "outside.txt", "content": "x"}
    if tool == "tool_call":
        args = {"name": "write_file", "arguments": args}
    raw = json.dumps({"error": "Write denied: private details"})
    guard = ToolCallGuardrailController()
    for _ in range(3):
        guard.before_call(tool, args)
        decision = guard.after_call(tool, args, raw, failed=True)
    content = append_toolguard_guidance(raw, decision)
    assert content != raw
    for suffix in ("", "\n\nLocal instructions: see AGENTS.md", "\n\nA plugin was updated."):
        stub = _summarize_tool_result(tool, json.dumps(args), content + suffix)
        assert "FAILED" in stub or "BLOCKED, not run" in stub
        assert "wrote to" not in stub and "private details" not in stub


@pytest.mark.parametrize("note", [
    "[history]", "[hermes note: repeated lookup]", "[1, 2]",
    "[Tool loop warning: same_tool_failure_warning; count=unknown]",
])
def test_annotated_record_does_not_imply_a_refusal(note):
    record = json.dumps({"status": "pending_approval", "success": True})
    stub = _summarize_tool_result("case_lookup", "{}", record + "\n\n" + note)
    assert "not run" not in stub and "FAILED" not in stub
