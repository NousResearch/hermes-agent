"""A refused call keeps its "not run" line when the agent loop appended a hint or warning after its JSON."""

import json
from concurrent.futures import Future

import pytest

from agent.compaction.context_compressor import ContextCompressor, _summarize_tool_result
from agent.conversation_loop import _RUN_BUDGET_NOTICES
from agent.turn_iteration_prep import ITERATION_BUDGET_WARNING_TEMPLATE
from agent.lsp import deferred
from agent.lsp.check import _queue_late_verdict
from agent.lsp.edit_check import CheckResult
from agent.plugin_live_notes import append_notices
from agent.subdirectory_hints import SubdirectoryHintTracker
from agent.tool_guardrails import (
    _IDENTICAL_CALL_NOTICE, ToolGuardrailDecision, append_tool_result_note, append_toolguard_guidance,
)
from hermes_cli.plugins_activation_live import live_notice
from tools.mcp.schema import format_mcp_reconcile_notice
from tools.registry import tool_error
from tools.terminal_tool import _error_json

DENIED = "BLOCKED: The user has NOT consented to this action. Do NOT retry."
CMD, FILE = {"command": "synthetic-op sub/a"}, {"path": "sub/a.txt", "content": "x\ny"}
REFUSALS = {
    "terminal-denied": ("terminal", CMD, _error_json(DENIED, status="blocked")),
    "policy-denied": ("terminal", CMD, tool_error("BLOCKED: tool policy")),
    "restart": ("patch", FILE, json.dumps({"status": "blocked", "operation": "example", "tool": "patch",
                                         "readback": "unknown", "error": "BLOCKED: not submitted again"})),
    "terminal-pending": ("terminal", CMD, _error_json("", status="pending_approval", command="synthetic-op sub/a")),
    "terminal-not-executed": ("terminal", CMD, _error_json("no such workdir", exit_code=126, status="error", executed=False)),
    "write-denied": ("write_file", FILE, tool_error(DENIED)),
    "patch-denied": ("patch", {"path": "sub/a.txt", "old_string": "x", "new_string": "y"}, tool_error(DENIED)),
}


def _hint(body, tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "AGENTS.md").write_text('Notes. {"exit_code": 0, "output": "fine"}')
    hint = SubdirectoryHintTracker(str(tmp_path)).check_tool_call("read_file", {"path": str(tmp_path / "sub" / "a.txt")})
    assert hint
    return body + hint


def _guard(action):
    code = "same_tool_failure_warning" if action == "warn" else "same_tool_failure_halt"
    decision = ToolGuardrailDecision(action=action, code=code, message="diagnose first", tool_name="terminal", count=3)
    return lambda body, tmp_path: append_toolguard_guidance(body, decision)


def _repeat(body, tmp_path):
    return append_tool_result_note(body, _IDENTICAL_CALL_NOTICE.format(ordinal="3rd", tool_name="terminal"))


def _notice(text):
    def append(body, tmp_path):
        append_notices(row := {"content": body}, text(tmp_path) if callable(text) else text)
        return row["content"]
    return append


def _late_lsp(tmp_path):
    error = {"range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}},
             "severity": 1, "message": "synthetic"}
    (future := Future()).set_result(CheckResult([error], None))
    _queue_late_verdict("refusal-owner", str(tmp_path / "a.py"), future, ())
    (_path, text), = deferred.pop_notes("refusal-owner")
    return text


# The product's own producers, so a reworded marker fails here instead of silently bringing the false line back.
APPENDERS = {"hint": _hint, "warning": _guard("warn"), "hard-stop": _guard("halt"), "repeat": _repeat,
             "iteration": _notice(ITERATION_BUDGET_WARNING_TEMPLATE.format(used=3, maximum=4)),
             **{f"wall-{stage}": _notice(text) for stage, text in _RUN_BUDGET_NOTICES},
             "late-lsp": _notice(_late_lsp),
             "plugin-live": _notice(live_notice({"name": "demo", "live_now": {"skills": [{"name": "demo:demo"}]}})),
             "mcp-reconcile": _notice(format_mcp_reconcile_notice(added=["demo"], tool_count=2)),
             "warning-then-hint": lambda body, tmp_path: _hint(_guard("warn")(body, tmp_path), tmp_path)}


def _line(name, args, content):
    return _summarize_tool_result(name, json.dumps(args), content)


@pytest.mark.parametrize("append", APPENDERS.values(), ids=APPENDERS)
@pytest.mark.parametrize("refusal", REFUSALS.values(), ids=REFUSALS)
def test_refusal_line_ignores_text_the_loop_appended(refusal, append, tmp_path):
    name, args, body = refusal
    plain = _line(name, args, body)
    assert "not run" in plain
    assert _line(name, args, append(body, tmp_path)) == plain


def test_prune_records_the_denial_not_a_run():
    name, args, body = REFUSALS["terminal-denied"]
    content = body + "\n\n[Subdirectory context discovered: sub/AGENTS.md]\n" + "Keep names short. " * 30
    call = {"id": "t1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
    rows = [{"role": "assistant", "tool_calls": [call]}, {"role": "tool", "tool_call_id": "t1", "content": content},
            {"role": "user", "content": "recent request"}, {"role": "assistant", "content": "recent response"}]
    engine = ContextCompressor(model="test/model", quiet_mode=True, config_context_length=200_000)
    pruned, count = engine._prune_old_tool_results(rows, protect_tail_count=2)
    assert count == 1
    assert "BLOCKED, not run" in pruned[1]["content"] and "ran `" not in pruned[1]["content"]


HINT = "\n\n[Subdirectory context discovered: sub/AGENTS.md]\nNotes."
REFUSED = REFUSALS["terminal-denied"][2]
UNTRUSTED = {
    "command-printed-a-refusal": ("terminal", CMD, json.dumps({"output": REFUSED + HINT, "exit_code": 0, "error": None}) + HINT, "ran `"),
    "refusal-with-output": ("terminal", CMD, json.dumps({"output": "rows", "exit_code": -1, "error": DENIED, "status": "blocked"}) + HINT, "ran `"),
    "failed-command": ("terminal", CMD, json.dumps({"output": "", "exit_code": 1, "error": None}) + HINT, "-> exit 1"),
    "unknown-trailer": ("terminal", CMD, REFUSED + "\n\nSee [Tool loop warning: x]", "ran `"),
    "prose-before-json": ("terminal", CMD, "log: " + REFUSED + HINT, "ran `"),
    "json-not-first-object": ("terminal", CMD, "[" + REFUSED + "]" + HINT, "ran `"),
    "lsp-after-success": ("terminal", CMD, json.dumps({"output": REFUSED, "exit_code": 0, "error": None})
                          + "\n\nLSP diagnostics introduced by your earlier edit of a.py", "ran `"),
    "write-succeeded": ("write_file", FILE, json.dumps({"bytes_written": 3}) + HINT, "wrote to"),
    "write-warned": ("write_file", FILE, json.dumps({"bytes_written": 3, "error": DENIED}) + HINT, "wrote to"),
}


@pytest.mark.parametrize("case", UNTRUSTED.values(), ids=UNTRUSTED)
def test_text_that_only_looks_refused_is_not_believed(case):
    name, args, content, expected = case
    line = _line(name, args, content)
    assert expected in line and "not run" not in line


@pytest.mark.parametrize("name", ["read_file", "mcp_files_read", "connectors__x__y", "tool_call", "execute_code", "web_extract"])
def test_other_tools_text_is_not_believed(name):
    for _, _, body in REFUSALS.values():
        assert "not run" not in _line(name, {"path": "sub/a.txt"}, body + HINT)
