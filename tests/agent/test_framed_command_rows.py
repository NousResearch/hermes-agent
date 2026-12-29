"""Readers of a stored ``terminal`` or ``execute_code`` row give the same answer when the result of a fetching
command sits inside the untrusted-data block."""

import json
from types import SimpleNamespace

import pytest

from agent.compaction.assembly import strip_interrupted_tool_tails
from agent.subagents.receipts import build_receipts
from agent.tool_dispatch_helpers import make_tool_result_message
from agent.tool_guardrails import ToolCallGuardrailController
from batch_runner import _tool_call_succeeded
from hermes_cli.approvals_suggest import _user_approved_tool_call_ids
from hermes_cli.web_routers.profiles import _pr_url_from_tool_output
from session_rules.tool_outcomes import is_interrupted_tool_result

APPROVED = "Command required approval (example) and was approved by the user."


def _row(framed: bool, name: str = "terminal", **envelope) -> dict:
    raw = json.dumps({"output": "", "exit_code": 0, "error": None, **envelope})
    return make_tool_result_message(name, raw, "c1", untrusted_source=name if framed else None)


def _call(command: str) -> dict:
    return {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {
        "name": "terminal", "arguments": json.dumps({"command": command})}}]}


@pytest.fixture(params=[False, True], ids=["plain", "framed"])
def framed(request) -> bool:
    return request.param


def test_the_rows_under_test_differ_only_by_the_block():
    assert _row(True)["content"].startswith('<untrusted_tool_result source="terminal">')
    assert _row(False)["content"].startswith("{")


def test_a_pull_request_the_session_opened_is_found(framed):
    row = _row(framed, output="https://github.com/example/demo/pull/42")

    assert _pr_url_from_tool_output(row["content"]) == (42, "https://github.com/example/demo/pull/42")


def test_an_interrupted_command_is_recognised_and_removed_on_replay(framed):
    row = _row(framed, output="partial\n[Command interrupted]", exit_code=130)

    assert is_interrupted_tool_result(row["content"])
    assert strip_interrupted_tool_tails([row]) == []


def test_a_marker_in_other_framed_text_is_not_an_interrupt():
    """Only a command's own envelope is read through the block: a page that ends on the marker is data."""
    page = make_tool_result_message("web_extract", "x" * 40 + "\n[Command interrupted]", "c1")["content"]

    assert page.startswith("<untrusted_tool_result") and not is_interrupted_tool_result(page)


@pytest.mark.parametrize("name", ["terminal", "execute_code"])
def test_a_batch_run_counts_a_tool_error_as_a_failure(framed, name):
    assert not _tool_call_succeeded(_row(framed, name, error="Example error")["content"])
    assert _tool_call_succeeded(_row(framed, name, output="fine")["content"])


def test_a_command_the_user_approved_is_found_in_history(framed):
    rows = [("s", "c1", "terminal", _row(framed, approval=APPROVED)["content"])]
    history = SimpleNamespace(blocked_tool_result_payloads=lambda **_: rows)

    assert _user_approved_tool_call_ids(history, 0) == {("s", "c1")}


def test_a_check_a_subagent_ran_keeps_its_receipt(framed):
    row = _row(framed, output="collected 2 items\n2 passed\n")
    receipts = build_receipts([_call("pytest -q tests/ --base-url https://example.invalid"), row])

    assert [(r["passed"], r["exit_code"]) for r in receipts["runs"]] == [(True, 0)]


def test_a_repeated_result_that_is_still_in_context_is_not_taken_for_dropped(framed):
    row = _row(framed, output="a" * 600)
    raw = _row(False, output="a" * 600)["content"]
    guard = ToolCallGuardrailController()
    guard.observe_call("terminal", {"command": "curl -s example.invalid"}, raw, tool_call_id="c1")

    guard.release_dropped_result([row])

    assert guard._identical_streak_body_dropped is False
