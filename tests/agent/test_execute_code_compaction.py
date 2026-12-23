"""execute_code result outcomes must survive deterministic compaction and replay."""

import json
import time

import pytest

from agent.context_compressor import ContextCompressor, _summarize_tool_result
from persistence.conversation.messages import ConversationRequest
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.code_execution_tool import _error_result, _finish_remote_kernel_result, execute_code
from tools.results import ARCHIVE_POINTER_SEP


@pytest.mark.parametrize("payload, expected", [
    ({"status": "error", "error": "ValueError: invalid schema", "exit_code": 1},
     "FAILED: ValueError: invalid schema"),
    ({"status": "error"}, "FAILED"),
    ({"exit_code": 1}, "FAILED: exit code 1"),
    ({"error": "Traceback (most recent call last):\n  File 'cell.py', line 1\nValueError: invalid schema"},
     "FAILED: ValueError: invalid schema"),
    ({"status": "timeout", "error": "Cell exceeded its deadline", "kernel": {"mode": "session"}},
     "TIMEOUT; kernel state lost: Cell exceeded its deadline"),
    ({"status": "interrupted", "error": "Stopped", "kernel": {"mode": "session"}},
     "INTERRUPTED; kernel state lost: Stopped"),
    ({"status": "error", "kernel": {"state_lost": True}}, "FAILED; kernel state lost"),
    ({"status": "success", "exit_code": 0, "tool_errors": [{"tool": "patch", "error": "old_string not found"}]},
     "inner tool failed: patch: old_string not found"),
    ({"status": "error", "error": "ValueError: bad input", "tool_errors": [{"tool": "patch", "error": "not found"}]},
     "FAILED; inner tool failed: ValueError: bad input"),
    ({"status": "error", "error": "ValueError: " + "long detail\n" * 50,
      "tool_errors": [{"tool": "patch", "error": "not found"}], "kernel": {"state_lost": True}},
     "FAILED; inner tool failed; kernel state lost"),
    ({"status": "success", "kernel": {"state_reset": True}}, "kernel state reset"),
    ({"status": "success", "kernel": {"ended": True}}, "kernel ended"),
    ({"status": "success", "kernel": {"state_reset": True, "ended": True}}, "kernel state reset; kernel ended"),
    ({"status": "blocked", "error": "BLOCKED: not approved"}, "BLOCKED, not run"),
    ({"status": "pending_approval"}, "awaiting the user's approval, not run"),
    ({"status": "success", "exit_code": 0, "output": '{"error":"ordinary output data"}',
      "tool_errors": [], "kernel": {"reused": True, "state_reset": False}}, None),
    ({"status": "success", "exit_code": 0, "tool_errors": [{"tool": "patch", "error": ""}]}, None),
    ({"status": ["error"], "exit_code": False, "tool_errors": [None], "kernel": []}, None),
    (None, None),
    ([], None),
])
@pytest.mark.parametrize("appended", ["", "\n\n[Subdirectory context discovered: ops/AGENTS.md]\nUse the ops venv."])
def test_execute_code_stub_preserves_outcome_without_reclassifying_output(payload, expected, appended):
    content = json.dumps(payload) + appended
    stub = _summarize_tool_result("execute_code", '{"code":"run_validation()"}', content)
    if expected is None:
        lines = content.count("\n") + 1
        assert stub == f"[execute_code] `run_validation()` ({lines} lines output)"
    else:
        assert expected in stub
        assert "\n" not in stub
        assert len(stub) < 200
        long_stub = _summarize_tool_result("execute_code", json.dumps({"code": "x" * 100}), content)
        assert expected in long_stub and len(long_stub) < 200
        assert _summarize_tool_result("execute_code", '{"code":"run_validation()"}', long_stub) == long_stub


def test_fallback_preserves_cell_refusal_before_and_after_lean_demotion(tmp_path, monkeypatch):
    from agent.context_compressor_tail import demote_stale_tail_tools

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    cc = ContextCompressor(model="test", config_context_length=100000, quiet_mode=True)
    refusal = _error_result("BLOCKED: " + "details " * 1000 + "NOT consented")
    messages = []
    reset = json.dumps({"status": "success", "kernel": {"state_reset": True}, "output": "x" * 2000})
    for i in range(20):
        messages.extend([
            {"role": "assistant", "content": "", "tool_calls": [{"id": str(i), "type": "function",
             "function": {"name": "execute_code", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": str(i), "content": {0: refusal, 1: reset}.get(i, "ok")},
        ])
    lean, count = demote_stale_tail_tools(messages, 0, "test")
    assert count == 2
    for rows in (messages, lean):
        summary = cc._build_static_fallback_summary(rows)
        assert "BLOCKED, not run" in summary and "do not retry" in summary
        assert "kernel state reset" in summary


@pytest.mark.parametrize("noise", ["pending_approval", "error"])
def test_fallback_reserves_distinct_cell_outcomes_under_pressure(noise, tmp_path, monkeypatch):
    from agent.context_compressor_tail import demote_stale_tail_tools

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    cc = ContextCompressor(model="test", config_context_length=100000, quiet_mode=True)
    payloads = [{"status": noise, "error": f"ValueError {i}: ` (12 lines output) kernel state lost"}
                for i in range(15)]
    payloads += [{"status": "pending_approval"}, {"status": "blocked", "error": "BLOCKED: NOT consented"}]
    payloads.extend({"status": "success", "kernel": {key: True}} for key in ("state_reset", "ended", "state_lost"))
    raw, pruned = [], []
    for i, payload in enumerate(payloads):
        content = json.dumps(dict(payload, output="x" * (2000 + i)))
        call = {"role": "assistant", "content": "", "tool_calls": [{"id": str(i), "type": "function",
                "function": {"name": "execute_code", "arguments": "{}"}}]}
        result = {"role": "tool", "tool_call_id": str(i), "content": content}
        raw.extend([call, result])
        pruned.extend([call, dict(result, content=_summarize_tool_result("execute_code", "{}", content))])
    for rows in (raw, pruned):
        rows.extend([
            {"role": "assistant", "content": "", "tool_calls": [{"id": "shell", "type": "function",
             "function": {"name": "terminal", "arguments": json.dumps({"command": "echo one\necho two"})}}]},
            {"role": "tool", "tool_call_id": "shell", "content": json.dumps(
                {"status": "blocked", "error": "BLOCKED: NOT consented"})},
        ])
    ordinary = [{"role": "assistant", "content": f"ordinary {i}"} for i in range(12)]
    assert any("do not retry" in a for a in cc._fallback_anchors(ordinary + raw[-2:])["completed"])
    shell = raw[-2:]
    shell[-1]["content"] = json.dumps({"status": "blocked", "error": "BLOCKED: NOT consented" + "!" * 2000})
    compacted, _ = cc._prune_old_tool_results(
        ordinary + shell + ordinary, protect_tail_count=2)
    stub = next(m["content"] for m in compacted if m.get("tool_call_id") == "shell")
    assert stub.startswith("[terminal]") and "do not retry" in stub
    summary = cc._build_static_fallback_summary(compacted)
    assert "do not retry" in summary and "exit ?" not in summary
    lean, _ = demote_stale_tail_tools(raw, 0, "test")
    for rows in (raw, lean, pruned):
        actions = cc._fallback_anchors(rows)["completed"]
        assert len(actions) <= 12
        summary = "\n".join(actions)
        for marker in ("do not retry", "awaiting the user's approval", "kernel state reset", "kernel ended"):
            assert marker in summary
        assert any("kernel state lost" in line and "ValueError" not in line for line in actions)


def test_fallback_reads_cell_status_after_preview_and_keeps_archive():
    from agent.context_compressor_prune import fallback_tool_action

    args = json.dumps({"code": 'print("` BLOCKED, not run — full result: test")'})
    for call, payload, outcome in (
        (args, {"status": "error", "kernel": {"state_lost": True}}, "kernel state lost"),
        ("{}", {"status": "blocked", "error": "BLOCKED: NOT consented"}, "denied"),
    ):
        stub = _summarize_tool_result("execute_code", call, json.dumps(payload))
        for pointer in ("", " — full result: /archive/result.json"):
            content = stub + pointer
            row = {"role": "tool", "content": content}
            assert fallback_tool_action("execute_code", call, row, content) == (content, [outcome])


def test_error_preview_redacts_before_truncation():
    from agent.context_compressor_prune import execute_code_outcome

    credential = "boundary-canary"
    error = (" https://user:" + credential).rjust(80, "x") + "@example.org"
    payload = json.dumps({"error": error, "output": "x" * 2000})
    for stub in (_summarize_tool_result("execute_code", "{}", payload), execute_code_outcome(payload, {})[1]):
        assert "FAILED" in stub and credential not in stub


def test_unread_cell_keeps_failure_on_second_prune():
    from agent.context_compressor_prune import unread_excerpt_stub

    payload = json.dumps({"status": "success", "output": "payload" * 5000,
                          "tool_errors": [{"tool": "patch", "error": "not found"}]})
    excerpt = unread_excerpt_stub("execute_code", "{}", payload)
    stub = _summarize_tool_result("execute_code", "{}", excerpt)
    assert "inner tool failed: patch: not found" in stub and len(stub) < 200

    marker = " — the full output was demoted unread;"
    args = json.dumps({"code": "# ` BLOCKED, not run" + marker})
    failed = json.dumps({"status": "error", "kernel": {"state_lost": True},
                         "output": marker + "payload" * 5000})
    excerpt = unread_excerpt_stub("execute_code", args, failed)
    expected = _summarize_tool_result("execute_code", args, failed)
    assert "kernel state lost" in expected
    assert _summarize_tool_result("execute_code", args, excerpt) == expected


def test_real_pending_approval_cell_is_not_compacted_as_a_failed_run(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text("approvals:\n  mode: manual\n", encoding="utf-8")
    for key, value in (("HERMES_HOME", str(tmp_path)), ("HERMES_EXEC_ASK", "1"),
                       ("HERMES_SESSION_KEY", "pending-cell"), ("TERMINAL_ENV", "local")):
        monkeypatch.setenv(key, value)

    result = execute_code("print('not run')", task_id="pending-cell")
    stub = _summarize_tool_result("execute_code", '{"code":"run_validation()"}', result)

    assert stub == "[execute_code] awaiting the user's approval, not run"


@pytest.mark.parametrize("path", ["prune", "compress", "reopen"])
def test_execute_code_failure_reaches_summary_input_and_durable_history(tmp_path, monkeypatch, path):
    # Use the real error producer and remote-result normalizer; no code/model/remote API is run.
    failure = (_error_result("ValueError: invalid schema " + "detail " * 3000) if path == "reopen" else
               _finish_remote_kernel_result({"status": "error", "kernel": {
                   "state_lost": True, "note": "Remote protocol failed; state lost. " + "transport detail " * 20}},
                   timeout=10, exec_start=time.monotonic()))
    call = {"role": "assistant", "content": "", "tool_calls": [{"id": "execute-1", "type": "function",
            "function": {"name": "execute_code", "arguments": '{"code":"run_validation()"}'}}]}
    messages = [{"role": "user", "content": "Start"}, {"role": "assistant", "content": "Ready"},
                {"role": "user", "content": "Run validation"}, call,
                {"role": "tool", "name": "execute_code", "tool_name": "execute_code",
                 "tool_call_id": "execute-1", "content": failure}]
    for i in range(40 if path == "compress" else 12):
        messages.extend([{"role": "user", "content": f"Follow-up {i}: " + "u" * 3500},
                         {"role": "assistant", "content": f"Reply {i}: " + "a" * 3500}])
    compressor = ContextCompressor(
        model="test", config_context_length=100000, quiet_mode=True,
        proactive_prune_tokens=1, proactive_prune_min_reclaim_tokens=0,
    )
    if path == "compress":
        captured = []
        def summarize(window, **kwargs):
            captured.append(compressor._serialize_for_summary(window))
            return "## Goal\nContinue validation.\n\n## Active State\nValidation failed; inspect the error."
        monkeypatch.setattr(compressor, "_generate_summary", summarize)
        compressor.compress(messages, current_tokens=80000, force=True)
        # Main now builds the summary from the original rows, including the full tool envelope.
        assert captured and failure in captured[0]
        return
    if path == "prune":
        pruned, _ = compressor._prune_old_tool_results(messages, protect_tail_count=2)
        stub = next(m["content"] for m in pruned if m.get("tool_call_id") == "execute-1")
        assert "FAILED; kernel state lost" in stub
        repeated, _ = compressor._prune_old_tool_results(pruned, protect_tail_count=2)
        assert next(m["content"] for m in repeated if m.get("tool_call_id") == "execute-1") == stub
        # Exercise re-summarization, independently of the fallback's overall history-size cap.
        assert "FAILED; kernel state lost" in compressor._build_static_fallback_summary(pruned[:5])
        return
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    scope = profile_scope(home=tmp_path)
    session_id = "compaction-outcome"
    with open_persistence(scope, eager=True) as store:
        seed_session(store, session_id, "test")
        seed_messages(store, session_id, *messages)
        compressor.bind_session_state(store, session_id, persistence=store)
        pruned, count = compressor.prune_tool_results_only(
            conversation(store, session_id, ConversationRequest(include_row_ids=True)), current_tokens=80000)
        assert count == 1
        stub = next(m["content"] for m in pruned if m.get("tool_call_id") == "execute-1")
        assert "FAILED: ValueError: invalid schema" in stub
        archive_name = stub.split(ARCHIVE_POINTER_SEP, 1)[1].rsplit("/", 1)[-1]
        assert (tmp_path / "cache" / "pruned" / archive_name).read_text(encoding="utf-8") == failure
        assert _summarize_tool_result("execute_code", '{"code":"run_validation()"}', stub) == stub
    with open_persistence(scope, eager=True) as reopened:
        restored = conversation(reopened, session_id)
        assert next(m["content"] for m in restored if m.get("tool_call_id") == "execute-1") == stub
