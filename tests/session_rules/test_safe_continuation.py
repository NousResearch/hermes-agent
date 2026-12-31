"""Eligibility for finishing a lost turn with an answer-only step: only a serial turn whose every call has
a finished tool result and no assistant row after the last one, with every safety fence read and clear,
is eligible."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent.message_sanitization import close_interrupted_tool_sequence
from agent.compaction.assembly import strip_dangling_tool_call_tail
from agent.stream_delivery import withhold_held_row
from agent.tool_dispatch_helpers import make_tool_result_message
from session_rules.machinery_kind import PLUGIN_NOTICE_METADATA_KEY
from session_rules.safe_continuation import ContinuationReason, evaluate_safe_continuation
from tools import results
from tools.clarify_tool import _result as clarify_result
from tools.computer_use.cua_backend_parse import _action_result_from
from tools.computer_use.cua_backend_session import _outcome_unknown
from tools.computer_use.tool import _action_payload
from tools.mcp.handlers import _SESSION_OUTCOME_UNCERTAIN_MSG
from tools.registry import tool_error
from tools.results import maybe_persist_tool_result
from tools.terminal_tool_result import _ENV_RECREATED_NOTE, _cwd_fallback_note

_HINT_SUFFIX = "\n\n[Subdirectory context discovered: sub/AGENTS.md]\nUse tabs."

FENCES_CLEAR = dict(has_unverified_hold=False, user_stopped=False, pending_wait=False, followup_started=False)


def _user(text: str = "append once", **extra) -> dict:
    return {"role": "user", "content": text, **extra}


def _asst_call(*ids: str) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": tc_id, "type": "function", "function": {"name": "terminal", "arguments": "{}"}} for tc_id in ids
        ],
    }


def _tool_result(tc_id: str, text: str = "ok", name: str = "terminal", **kwargs) -> dict:
    return make_tool_result_message(name, text, tc_id, **kwargs)


def _evaluate(rows, **fences):
    return evaluate_safe_continuation(rows, **{**FENCES_CLEAR, **fences})


def test_serial_turn_ending_on_a_finished_tool_result_is_eligible():
    single = [_user(), _asst_call("c1"), _tool_result("c1", "APPENDED:M1")]
    verdict = _evaluate(single)
    assert verdict.eligible is True
    assert verdict.reason is ContinuationReason.ELIGIBLE
    assert verdict.completed_tool_call_ids == ("c1",)

    serial = [
        _user("two steps"),
        _asst_call("c1"),
        _tool_result("c1", "step1"),
        _user("background job finished", display_kind="process_complete"),
        _asst_call("c2"),
        _tool_result("c2", "step2", effect_disposition="none"),
    ]
    verdict = _evaluate(serial)
    assert verdict.eligible is True
    assert verdict.completed_tool_call_ids == ("c1", "c2")

    trailing_bookkeeping = [*single, _user("background job finished", display_kind="process_complete")]
    assert _evaluate(trailing_bookkeeping).eligible is True


@pytest.mark.parametrize(
    ("fence", "reason"),
    [
        ("has_unverified_hold", ContinuationReason.UNVERIFIED_WORKER_HOLD),
        ("user_stopped", ContinuationReason.USER_STOPPED),
        ("pending_wait", ContinuationReason.PENDING_WAIT),
        ("followup_started", ContinuationReason.FOLLOWUP_ALREADY_STARTED),
    ],
)
def test_a_set_or_unreadable_fence_refuses(fence, reason):
    rows = [_user(), _asst_call("c1"), _tool_result("c1")]
    assert _evaluate(rows, **{fence: True}).reason is reason
    unreadable = _evaluate(rows, **{fence: None})
    assert unreadable.eligible is False
    assert unreadable.reason is ContinuationReason.FENCE_UNREADABLE


def test_fences_have_no_permissive_default():
    with pytest.raises(TypeError):
        evaluate_safe_continuation([_user(), _asst_call("c1"), _tool_result("c1")])  # ty: ignore[missing-argument]


@pytest.mark.parametrize("banner", [None, "Partial answer before the stop."])
def test_a_stored_stop_mark_refuses(banner):
    rows = [_user(), _asst_call("c1"), _tool_result("c1")]
    assert close_interrupted_tool_sequence(rows, banner, stopped=True)
    verdict = _evaluate(rows)
    assert verdict.eligible is False
    assert verdict.reason is ContinuationReason.USER_STOPPED


def test_a_hidden_post_tool_row_means_the_follow_up_started():
    placeholder = [_user(), _asst_call("c1"), _tool_result("c1")]
    assert close_interrupted_tool_sequence(placeholder, None)
    assert placeholder[-1]["display_kind"] == "hidden"
    assert _evaluate(placeholder).reason is ContinuationReason.FOLLOWUP_ALREADY_STARTED

    agent = SimpleNamespace(_hold_stream=True, show_commentary=True, _strip_think_blocks=lambda text: text)
    held = withhold_held_row(agent, {"role": "assistant", "content": "Appended M1 once."})
    assert held["display_kind"] == "hidden"
    rows = [_user(), _asst_call("c1"), _tool_result("c1"), held]
    assert _evaluate(rows).reason is ContinuationReason.FOLLOWUP_ALREADY_STARTED


def test_a_user_steer_after_the_tool_result_refuses():
    rows = [_user(), _asst_call("c1"), _tool_result("c1"), _user("stop, do something else", display_kind="steer")]
    assert _evaluate(rows).reason is ContinuationReason.UNEXPECTED_USER_ROW


def test_a_plugin_notice_is_bookkeeping_but_a_persons_hidden_send_is_not():
    rows = [_user(), _asst_call("c1"), _tool_result("c1")]
    notice = _user("watcher stopped", display_kind="hidden", display_metadata={PLUGIN_NOTICE_METADATA_KEY: True})
    assert _evaluate([*rows, notice]).eligible is True
    assert _evaluate([*rows, _user("goal: continue", display_kind="hidden")]).reason is (
        ContinuationReason.UNEXPECTED_USER_ROW)


@pytest.mark.parametrize(
    "result",
    [
        _tool_result("c1", "Error executing tool 'terminal': timed out after 30.0s", effect_disposition="unknown"),
        _tool_result("c1", json.dumps({"error": "Tool execution cancelled. Turn interrupted", "status": "cancelled"})),
        _tool_result("c1", "[Tool execution cancelled — terminal was abandoned: interrupt requested]"),
        _tool_result("c1", json.dumps({"output": "partial\n[Command interrupted]", "exit_code": 130})),
        _tool_result("c1", "[Tool execution cancelled — mcp_files_write was skipped. Turn interrupted]",
                     name="mcp_files_write"),
        _tool_result("c1", "[Tool execution skipped — terminal was not started. Turn interrupted]",
                     effect_disposition="none"),
        _tool_result("c1", json.dumps({"output": "partial\n[Command interrupted]", "exit_code": 130}) + _HINT_SUFFIX),
        _tool_result("c1", "partial\n[execution interrupted]" + _HINT_SUFFIX),
        _tool_result("c1", json.dumps({"output": "partial\n[Command timed out after 30s]", "exit_code": 124})),
        _tool_result("c1", json.dumps({"output": "", "exit_code": 124, "error": "Command timed out after 30 seconds"})),
        _tool_result("c1", json.dumps({"error": "Tool execution cancelled. Turn interrupted", "status": "cancelled"},
                                      indent=2)),
    ],
    ids=["unknown-effect", "cancelled-envelope", "abandoned", "interrupted-output", "wrapped-cancel",
         "skipped-not-started", "interrupted-with-suffix", "interrupted-text-with-suffix", "timed-out-output",
         "timed-out-error", "multiline-cancelled-envelope"],
)
def test_a_result_that_does_not_prove_the_call_finished_refuses(result):
    verdict = _evaluate([_user(), _asst_call("c1"), result])
    assert verdict.eligible is False
    assert verdict.reason is ContinuationReason.UNVERIFIED_TOOL_RESULT
    assert verdict.completed_tool_call_ids == ()


_KERNEL_TIMEOUT = ("Cell timed out after 300s; the session kernel was killed and its state was lost. "
                   "The next execute_code call starts a fresh kernel.")
_SPILL_PATH = "/data/hermes/cache/terminal/spill/0b1c2d3e4f5a6b7c8d9e.txt"
# Notes the terminal tool writes beside a command's output; together they fill the preview's metadata block,
# so the preview keeps only the head of the output.
_LONG_TERMINAL_NOTES = {
    "cwd_fallback": _cwd_fallback_note({"requested": "/workspace/project/build/out", "used": "/workspace/project"}),
    "environment_recreated": _ENV_RECREATED_NOTE,
    "output_total_chars": 412331,
    "full_output_path": _SPILL_PATH,
    "truncation_note": ("Output exceeded the capture window (head+tail shown). Full output (412,331 chars) saved "
                        f"to {_SPILL_PATH} — search it with search_files or page it with read_file instead of "
                        "re-running the command."),
}


def _long_noted_command(last_line: str, exit_code: int) -> str:
    return json.dumps({"output": "compiling unit\n" * 3000 + last_line, "exit_code": exit_code, "error": None,
                       **_LONG_TERMINAL_NOTES}, ensure_ascii=False)


@pytest.mark.parametrize(
    ("name", "text", "carrier", "absent"),
    [
        ("mcp_files_write", "partial output line long enough\n[Command interrupted]", "<untrusted_tool_result",
         None),
        ("execute_code", json.dumps({"status": "timeout", "output": "x\n" * 3000 + "⏰ Timed out after 300s",
                                     "exit_code": -1, "error": "Script timed out after 300s"}), "<tool-result-metadata>",
         None),
        ("terminal", json.dumps({"output": "y\n" * 3000, "exit_code": 124,
                                 "error": "Command timed out after 300 seconds"}), "<tool-result-metadata>", None),
        ("execute_code", json.dumps({"status": "timeout", "output": "⏰ " + _KERNEL_TIMEOUT, "exit_code": -1,
                                     "tool_calls_made": 5, "duration_seconds": 300.1, "kernel": {"mode": "session"},
                                     "tool_errors": [{"tool": "read_file", "error": "x" * 1900}] * 5,
                                     "error": _KERNEL_TIMEOUT}, ensure_ascii=False),
         "<persisted-output>", "<tool-result-metadata>"),
        ("terminal", json.dumps({"output": "y\n" * 3000, "exit_code": 124,
                                 "error": "Command timed out after 300 seconds. " + "z" * 2000}),
         "<tool-result-metadata>", "</tool-result-metadata>"),
        ("terminal", _long_noted_command("[Command interrupted]", 130), "<tool-result-metadata>",
         "[Command interrupted]"),
        ("terminal", _long_noted_command("...", 1), "<tool-result-metadata>", None),
    ],
    ids=["wrapped-interrupted", "spilled-timeout", "spilled-exit-124", "spilled-verbatim-timeout",
         "spilled-truncated-metadata", "spilled-exit-130-tail-cut", "spilled-exit-1-tail-cut-ending-in-dots"],
)
def test_an_unfinished_result_inside_a_wrapper_or_spill_refuses(name, text, carrier, absent):
    result = _tool_result("c1", maybe_persist_tool_result(text, name, "c1", threshold=2000), name=name)
    assert carrier in result["content"]
    assert absent is None or absent not in result["content"]
    verdict = _evaluate([_user(), _asst_call("c1"), result])
    assert verdict.eligible is False
    assert verdict.reason is ContinuationReason.UNVERIFIED_TOOL_RESULT


def _computer_action(code: str) -> str:
    """What the computer-use tool stores for a cua-driver call whose outcome is unknown."""
    out = _outcome_unknown("click", TimeoutError(), code)
    structured = out["structuredContent"]
    result = _action_result_from("click", not out["isError"], structured["message"], dict(structured), structured)
    return json.dumps(_action_payload(result))


_CLARIFY_QUESTION = [{"qid": "q1", "question": "Which?", "choices_offered": None, "multi_select": False}]


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("mcp_files_write", tool_error(_SESSION_OUTCOME_UNCERTAIN_MSG.format(s="files", state="not recovered yet"),
                                       outcome_uncertain=True, server="files")),
        ("computer_use", _computer_action("timeout_outcome_unknown")),
        ("computer_use", _computer_action("transport_outcome_unknown")),
        ("mcp_files_write", tool_error("MCP call interrupted: user sent a new message")),
        ("mcp_files_write", tool_error("MCP call failed: TimeoutError: ")),
        ("mcp_files_write", tool_error("MCP call failed: RuntimeError: MCP tools/call on 'files' was aborted by a "
                                       "reconnect teardown; the request may already have been dispatched, so verify "
                                       "its effect before re-invoking")),
        ("clarify", clarify_result(_CLARIFY_QUESTION, {"answers": {}, "outcome": "timed_out"})),
        ("clarify", clarify_result(_CLARIFY_QUESTION, {"answers": {}, "outcome": "cancelled"})),
    ],
    ids=["mcp-outcome-uncertain", "computer-timeout-unknown", "computer-transport-unknown", "mcp-interrupted",
         "mcp-loop-timeout", "mcp-teardown", "clarify-timed-out", "clarify-cancelled"],
)
def test_a_lost_acknowledgement_or_unanswered_question_refuses(name, text):
    verdict = _evaluate([_user(), _asst_call("c1"), _tool_result("c1", text, name=name)])
    assert verdict.reason is ContinuationReason.UNVERIFIED_TOOL_RESULT
    assert verdict.completed_tool_call_ids == ()


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("mcp_files_write", tool_error("MCP call failed: McpError: invalid params")),
        ("computer_use", json.dumps({"ok": False, "action": "click", "code": "stale_element"})),
        ("clarify", clarify_result(_CLARIFY_QUESTION, {"answers": {"q1": "A"}, "outcome": "submitted"})),
    ],
    ids=["mcp-argument-error", "computer-stale-element", "clarify-submitted"],
)
def test_a_finished_failure_or_answered_question_stays_eligible(name, text):
    assert _evaluate([_user(), _asst_call("c1"), _tool_result("c1", text, name=name)]).eligible is True


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("execute_code", json.dumps({"status": "timeout", "output": "⏰ " + _KERNEL_TIMEOUT, "exit_code": -1,
                                     "tool_errors": [{"tool": "read_file", "error": "x" * 1900}] * 5,
                                     "error": _KERNEL_TIMEOUT}, ensure_ascii=False)),
        ("terminal", json.dumps({"output": "y\n" * 6000, "exit_code": 124,
                                 "error": "Command timed out after 300 seconds. " + "z" * 2000})),
        ("terminal", _long_noted_command("[Command interrupted]", 130)),
        ("terminal", json.dumps({"output": "built\n" * 6000, "exit_code": 0})),
    ],
    ids=["verbatim-timeout", "exit-124-metadata-cut", "exit-130-tail-cut", "finished-but-unsaved"],
)
def test_a_truncation_whose_rest_was_not_saved_refuses(monkeypatch, name, text):
    monkeypatch.setattr(results, "_write_to_spillover", lambda *a, **k: None)
    stored = maybe_persist_tool_result(text, name, "c1", threshold=8000) + _HINT_SUFFIX
    assert "could not be saved" in stored and "<persisted-output>" not in stored
    verdict = _evaluate([_user(), _asst_call("c1"), _tool_result("c1", stored, name=name)])
    assert verdict.reason is ContinuationReason.UNVERIFIED_TOOL_RESULT


def test_a_copied_elision_line_does_not_hide_a_cut_tail():
    copied = _long_noted_command("[Command interrupted]", 130).replace(
        '"output": "', '"output": "[... 43,710 chars elided ...]\\n', 1)
    stored = maybe_persist_tool_result(copied, "terminal", "c1", threshold=2000)
    assert "chars elided" in stored and "[Command interrupted]" not in stored
    assert _evaluate([_user(), _asst_call("c1"), _tool_result("c1", stored)]).reason is \
        ContinuationReason.UNVERIFIED_TOOL_RESULT


@pytest.mark.parametrize(("exit_code", "last_line", "eligible"),
                         [(1, "error: build failed", True), (130, "[Command interrupted]", False), (1, "...", True),
                          (130, "...", True)])
def test_a_head_and_tail_preview_is_judged_by_its_tail(exit_code, last_line, eligible):
    text = json.dumps({"output": "compiling unit\n" * 4000 + last_line, "exit_code": exit_code})
    stored = maybe_persist_tool_result(text, "terminal", "c1", threshold=2000)
    assert "chars elided" in stored and last_line in stored
    assert _evaluate([_user(), _asst_call("c1"), _tool_result("c1", stored)]).eligible is eligible


# Kept apart per key so a raising ``code`` lookup cannot mask the ``outcome`` one.
@pytest.mark.parametrize("opener", ['{"code": []}', '{"code": {}}', '{"outcome": []}', '{"outcome": {}}'],
                         ids=["code-list", "code-object", "outcome-list", "outcome-object"])
def test_a_non_string_code_or_outcome_is_judged_not_raised(opener):
    log = json.dumps({"output": opener + "\n" + "compiling unit\n" * 2500, "exit_code": 0})
    spilled = _tool_result("c1", maybe_persist_tool_result(log, "terminal", "c1", threshold=2000))
    assert opener in spilled["content"]
    assert _evaluate([_user(), _asst_call("c1"), spilled]).eligible is True
    timed_out = _tool_result("c1", json.dumps({**json.loads(opener), "status": "timeout"}))
    assert _evaluate([_user(), _asst_call("c1"), timed_out]).reason is ContinuationReason.UNVERIFIED_TOOL_RESULT


@pytest.mark.parametrize("content", [None, {"status": "timeout"}], ids=["null", "mapping"])
def test_a_tool_row_without_text_content_refuses(content):
    row = {"role": "tool", "tool_call_id": "c1", "content": content}
    verdict = _evaluate([_user(), _asst_call("c1"), row])
    assert verdict.reason is ContinuationReason.UNVERIFIED_TOOL_RESULT
    assert verdict.completed_tool_call_ids == ()


def test_an_orphan_recovery_result_refuses():
    recovered = strip_dangling_tool_call_tail([_user(), _asst_call("c1")])
    assert recovered[-1]["role"] == "tool"
    assert _evaluate(recovered).reason is ContinuationReason.UNVERIFIED_TOOL_RESULT


def test_uncertain_transcript_shapes_refuse():
    assert _evaluate([]).reason is ContinuationReason.MISSING_TURN_ANCHOR
    assert _evaluate([_user("hi")]).reason is ContinuationReason.NO_VERIFIED_TOOL_RESULT
    assert _evaluate([_user(), _asst_call("c1")]).reason is ContinuationReason.UNANSWERED_TOOL_CALL
    assert _evaluate([_user(), _asst_call("c1"), "not a row"]).reason is ContinuationReason.MALFORMED_ROW

    parallel = [_user("run two"), _asst_call("c1", "c2"), _tool_result("c1"), _tool_result("c2")]
    assert _evaluate(parallel).reason is ContinuationReason.PARALLEL_TOOL_ROUND

    answered = [_user(), _asst_call("c1"), _tool_result("c1"), {"role": "assistant", "content": "Done!"}]
    assert _evaluate(answered).reason is ContinuationReason.ALREADY_ANSWERED

    mismatched = [_user(), _asst_call("c1"), _tool_result("wrong_id")]
    assert _evaluate(mismatched).reason is ContinuationReason.UNMATCHED_TOOL_RESULT

    two_users = [_user("a"), _asst_call("c1"), _tool_result("c1"), _user("b")]
    assert _evaluate(two_users).reason is ContinuationReason.UNEXPECTED_USER_ROW

    call_while_unanswered = [_user(), _asst_call("c1"), _asst_call("c2"), _tool_result("c2")]
    assert _evaluate(call_while_unanswered).reason is ContinuationReason.UNANSWERED_TOOL_CALL

    no_call_id = [_user(), _asst_call(""), _tool_result("")]
    assert _evaluate(no_call_id).reason is ContinuationReason.UNIDENTIFIED_TOOL_CALL
    repeated_call_id = [_user(), _asst_call("c1"), _tool_result("c1"), _asst_call("c1"), _tool_result("c1")]
    assert _evaluate(repeated_call_id).reason is ContinuationReason.UNIDENTIFIED_TOOL_CALL

    system_row = [_user(), _asst_call("c1"), _tool_result("c1"), {"role": "system", "content": "note"}]
    assert _evaluate(system_row).reason is ContinuationReason.UNEXPECTED_MESSAGE_ROLE


@pytest.mark.parametrize(
    "text",
    [json.dumps({"output": "built\n" * 1000, "exit_code": 0}), "line of plain output\n" * 200,
     _long_noted_command("done", 0)],
    ids=["spilled-exit-0", "spilled-plain-text", "spilled-exit-0-tail-cut"],
)
def test_a_complete_finished_spill_stays_eligible(text):
    result = _tool_result("c1", maybe_persist_tool_result(text, "terminal", "c1", threshold=2000))
    assert "<persisted-output>" in result["content"]
    verdict = _evaluate([_user(), _asst_call("c1"), result])
    assert verdict.eligible is True
    assert verdict.completed_tool_call_ids == ("c1",)


def test_a_finished_result_with_appended_hints_stays_eligible():
    finished = json.dumps({"output": "built", "exit_code": 0}) + _HINT_SUFFIX
    assert _evaluate([_user(), _asst_call("c1"), _tool_result("c1", finished)]).eligible is True
