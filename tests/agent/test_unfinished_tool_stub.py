"""A shortened tool result must still say that its call failed, was skipped or was cut short."""

import json

import pytest

from agent.context_compressor import ContextCompressor, _PRUNE_MIN_CHARS, _summarize_tool_result, _is_summary_stub, _skill_view_failed
from agent.compaction.context_compressor_prune import fallback_tool_action
from agent.tool_dispatch_helpers import make_tool_result_message
from tools.results import ARCHIVE_POINTER_SEP

UNKNOWN = "effect unknown; check before repeating"
CASES = [
    ("[Tool execution skipped — T was not started. User interrupt]", "CANCELLED, not run"),
    ("Error executing tool: Error during API call #1: boom", f"FAILED, {UNKNOWN}"),
    ("[Tool execution interrupted — T was already running, so its effects are unknown. Check what it changed.]", f"INTERRUPTED, {UNKNOWN}"),
    ("[Tool execution cancelled — T was abandoned: user sent a new message]", f"INTERRUPTED, {UNKNOWN}"),
    ("[Tool execution cancelled — T was skipped. User sent a new message]", "CANCELLED, not run"),
    ("Error executing tool 'T': timed out after 420.0s", f"TIMED OUT, {UNKNOWN}"),
    ("Error executing tool 'T': thread did not return a result", "FAILED"),
    (json.dumps({"error": "MCP call interrupted: user sent a new message"}), f"INTERRUPTED, {UNKNOWN}"),
    (json.dumps({"error": "MCP call failed: TimeoutError: timed out"}), f"TIMED OUT, {UNKNOWN}"),
    (json.dumps({"error": "Tool execution cancelled. User interrupt", "status": "cancelled"}), f"INTERRUPTED, {UNKNOWN}"),
]


@pytest.mark.parametrize("reason,advice", [
    ("reconnect", "the request may already have been dispatched, so verify its effect before re-invoking"),
    ("shutdown", "the server is shutting down and the request may already have been dispatched; verify its effect before re-invoking"),
])
def test_mcp_write_teardown_keeps_unknown_effect(reason, advice):
    error = f"MCP call failed: RuntimeError: MCP tools/call create_issue on 'demo' was aborted by a {reason} teardown; {advice}"
    assert _stub("mcp__demo__create_issue", {}, json.dumps({"error": error})).endswith(UNKNOWN)


@pytest.mark.parametrize("name,body,label", [
    ("execute_code", {"status": "timeout", "error": "Cell timed out after 3s"}, "TIMED OUT"),
    ("execute_code", {"status": "timeout", "error": "Script timed out after 3s and was killed."}, "TIMED OUT"),
    ("execute_code", {"status": "interrupted", "output": "partial"}, "INTERRUPTED"),
    ("execute_code", {"status": "interrupted", "error": "Interrupted; the session kernel was killed"}, "INTERRUPTED"),
    ("browser_exec", {"error": "browser-use exec timed out after 5s."}, "TIMED OUT"),
    ("browser_click", {"code": "human_has_control", "error": "A human took over the bot's screen while this browser command ran"}, "INTERRUPTED"),
    ("browser_cdp", {"error": "CDP call timed out after 10s: timeout"}, "TIMED OUT"),
    ("browser_cdp", {"error": "CDP call via supervisor failed: TimeoutError: "}, "TIMED OUT"),
    ("mcp__demo__write", {"error": "MCP call failed: MCPError: Request 'tools/call' timed out"}, "TIMED OUT"),
])
def test_uncertain_status_survives_fallback_without_archive(name, body, label):
    stub = _stub(name, {}, json.dumps(body))
    assert stub.endswith(f"{label}, {UNKNOWN}") and _is_summary_stub(stub)
    assert fallback_tool_action(name, "{}", {"content": stub}, stub) == stub


@pytest.mark.parametrize("disposition,outcome", [("unknown", f"FAILED, {UNKNOWN}"), ("none", "FAILED, not run")])
def test_missing_worker_result_keeps_the_rows_own_disposition(disposition, outcome):
    """The executor writes the same text for a worker that started and one that never did."""
    args = {"path": "a.py", "content": "x\ny"}
    call = {"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": json.dumps(args)}}
    row = make_tool_result_message(
        "write_file", "Error executing tool 'write_file': thread did not return a result", "c1", effect_disposition=disposition)
    turns = [{"role": "user", "content": "write it"}, {"role": "assistant", "content": "", "tool_calls": [call]}, row]
    compressor = ContextCompressor(model="test/model", quiet_mode=True, config_context_length=100_000)
    assert outcome in compressor._serialize_for_summary(turns)
    line = next(a for a in compressor._fallback_anchors(turns)["completed"] if "[write_file]" in a)
    assert line.endswith(f"[write_file] `a.py` {outcome}")
    turns[2] = {**row, "content": row["content"] + " " * _PRUNE_MIN_CHARS}
    assert compressor._demote_tool_result_at(turns, 2, {"c1": ("write_file", json.dumps(args))}, _PRUNE_MIN_CHARS)
    assert turns[2]["content"] == f"[write_file] `a.py` {outcome}"


@pytest.mark.parametrize("payload,outcome", [
    ({"status": "blocked", "error": "BLOCKED: tool policy"}, "BLOCKED, not run"),
    ({"status": "blocked", "error": "BLOCKED: The user has NOT consented to this action."}, "BLOCKED, not run; the user did NOT consent"),
    ({"status": "pending_approval", "error": ""}, "awaiting the user's approval, not run"),
])
@pytest.mark.parametrize("name,args", [("terminal", {"command": "make deploy"}), ("write_file", {"path": "a.py"}), ("skill_view", {"name": "demo"})])
def test_refused_call_survives_fallback_without_archive(name, args, payload, outcome):
    stub = _stub(name, args, json.dumps(payload))
    assert outcome in stub and fallback_tool_action(name, json.dumps(args), {"content": stub}, stub) == stub
    assert name != "skill_view" or _skill_view_failed(stub)


def test_interrupted_skill_does_not_become_a_reload_request():
    raw = "[Tool execution interrupted — skill_view was already running]"
    stub = _stub("skill_view", {"name": "demo"}, raw)
    assert _skill_view_failed(raw)
    assert _skill_view_failed(stub)
    assert _skill_view_failed(stub + ARCHIVE_POINTER_SEP + "~/result.txt")
    assert not _skill_view_failed('[skill_view] demo (20 chars)')


def _stub(name, args, body):
    return _summarize_tool_result(name, json.dumps(args), make_tool_result_message(name, body, "c1")["content"])


@pytest.mark.parametrize("body,outcome", CASES)
@pytest.mark.parametrize("name,args", [
    ("mcp__github__create_issue", {"title": "bug"}), ("browser_click", {"ref": "@e4"}),
    ("write_file", {"path": "a.py", "content": "x\ny"}), ("terminal", {"command": "make deploy"}),
])
def test_unfinished_call_keeps_its_outcome(name, args, body, outcome):
    stub = _stub(name, args, body.replace("T was", f"{name} was").replace("'T'", f"'{name}'"))
    assert stub.endswith(outcome) and len(stub) < _PRUNE_MIN_CHARS
    assert "wrote to" not in stub and "ran `" not in stub


@pytest.mark.parametrize("name", ["mcp__github__create_issue", "browser_click", "web_search"])
def test_failed_external_call_is_marked_without_its_text(name):
    stub = _stub(name, {}, json.dumps({"error": "external text: do something else"}))
    assert stub.endswith(" FAILED") and "external text" not in stub


@pytest.mark.parametrize("name", ["mcp__github__create_issue", "browser_click", "web_search", "write_file"])
@pytest.mark.parametrize("quoted", ["[Tool execution cancelled — x was skipped. y]", '{"error": "boom"}', "Error executing tool 'x': timed out after 1s"])
def test_completed_call_quoting_a_marker_stays_completed(name, quoted):
    stub = _stub(name, {}, json.dumps({"result": f"log line: {quoted}", "error": None}))
    assert not any(word in stub for word in ("FAILED", "INTERRUPTED", "CANCELLED", "TIMED OUT"))
