"""Refusals by ``approvals.<ctx>_mode: deny`` count toward the denial circuit breaker (#175567)."""

from __future__ import annotations

import json

import pytest

from agent import message_metadata
from approval import context as approval_context
from approval import denial_breaker as D
from approval import gate as A
from tools.results import POLICY_STOP_KEY

BREAKER_MARKER = "CIRCUIT BREAKER:"
SESSION_KEY = "policy-breaker-test-session"


@pytest.fixture(autouse=True)
def headless(monkeypatch):
    """One session, no person present, every context in its default ``deny`` mode."""
    for name in ("HERMES_CRON_SESSION", "HERMES_SINGLE_QUERY_SESSION", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK",
                 "HERMES_INTERACTIVE", "HERMES_SESSION_PLATFORM", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(A, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(D, "_denial_tally", {})
    token = approval_context.set_current_session_key(SESSION_KEY)
    # Every production refusal runs inside a turn (``begin_turn_token``); without one there is no turn to count in.
    turn = message_metadata._CURRENT_TURN_TOKEN.set("policy-breaker-test-turn")
    yield
    message_metadata._CURRENT_TURN_TOKEN.reset(turn)
    approval_context.reset_current_session_key(token)


_GATES = {
    "terminal": lambda: A.check_all_command_guards("rm -rf ./build", "local"),
    "execute_code": lambda: A.check_execute_code_guard("print(1)", "local"),
    "plugin rule": lambda: A.request_tool_approval("some_tool", "needs a person"),
}
_CONTEXTS = {
    "single_query_mode": ("HERMES_SINGLE_QUERY_SESSION", "1"),
    "cron_mode": ("HERMES_CRON_SESSION", "1"),
    "unattended_mode": ("HERMES_SESSION_PLATFORM", "webhook"),
}


@pytest.mark.parametrize("gate", _GATES)
@pytest.mark.parametrize("mode", _CONTEXTS)
def test_the_third_policy_refusal_in_a_run_carries_the_stop_text(monkeypatch, gate, mode):
    monkeypatch.setenv(*_CONTEXTS[mode])
    results = [_GATES[gate]() for _ in range(3)]
    assert [r["approved"] for r in results] == [False] * 3
    assert [BREAKER_MARKER in r["message"] for r in results] == [False, False, True]
    assert [r.get(POLICY_STOP_KEY) is True for r in results] == [False, False, True]


def test_the_count_belongs_to_one_turn_of_the_headless_session(monkeypatch):
    """A webhook session keeps its key for days and nobody in it can give the approval that resets a count."""
    monkeypatch.setenv(*_CONTEXTS["unattended_mode"])

    def turn(token: str) -> list[bool]:
        outer = message_metadata._CURRENT_TURN_TOKEN.set(token)
        try:
            return [BREAKER_MARKER in _GATES["terminal"]()["message"] for _ in range(3)]
        finally:
            message_metadata._CURRENT_TURN_TOKEN.reset(outer)

    assert turn("monday") == turn("tuesday") == [False, False, True]
    # The reviewer's count for a person's own turns on the same session key is untouched.
    assert SESSION_KEY not in D._denial_tally


def test_a_refusal_outside_any_turn_never_carries_the_stop_text(monkeypatch):
    """No turn token means no turn boundary either: a count kept there would never reset, so a later
    turn-less caller would open already tripped by refusals from an earlier, unrelated run."""
    monkeypatch.setenv(*_CONTEXTS["cron_mode"])
    outer = message_metadata._CURRENT_TURN_TOKEN.set(None)
    try:
        first = [_GATES["terminal"]() for _ in range(2)]
        second = [_GATES["terminal"]() for _ in range(3)]
    finally:
        message_metadata._CURRENT_TURN_TOKEN.reset(outer)
    assert [r["approved"] for r in first + second] == [False] * 5
    assert not any(BREAKER_MARKER in r["message"] for r in first + second)
    assert D._denial_tally == {}


# --- The tool-loop guardrail must not contradict the stop text on the same tool result ---------------------------

def _terminal_result(command: str) -> str:
    """The terminal tool's own envelope for an approval refusal (real gate, real terminal wrapper)."""
    from tools import terminal_tool

    with pytest.raises(terminal_tool._Rejected) as rejected:
        terminal_tool._run_approval_guards(command, "local", {}, force=False)
    return rejected.value.result_json


def _guarded(controller, tool: str, args: dict, result: str) -> str:
    """What the model reads: the tool result plus any guardrail note (``AIAgent._append_guardrail_observation``)."""
    from agent.tool_guardrails import append_toolguard_guidance

    return append_toolguard_guidance(result, controller.after_call(tool, args, result))


_RETRY_HINT = "same_tool_failure_warning"
_DANGEROUS = ("rm -rf ./build", "rm -rf ./dist", "rm -rf ./out", "rm -rf ./tmp")


def test_the_stop_result_carries_no_try_variations_hint_but_other_failures_keep_it(monkeypatch):
    from agent.tool_guardrails import ToolCallGuardrailController

    monkeypatch.setenv(*_CONTEXTS["cron_mode"])
    controller = ToolCallGuardrailController()
    seen = [_guarded(controller, "terminal", {"command": c}, _terminal_result(c)) for c in _DANGEROUS[:3]]
    assert [BREAKER_MARKER in s for s in seen] == [False, False, True]
    assert [_RETRY_HINT in s for s in seen] == [False, False, False]
    assert json.loads(seen[2])["status"] == "blocked"  # the refusal itself is unchanged
    # An ordinary failure later in the same turn still gets the recovery hint (4 distinct failures).
    plain = json.dumps({"output": "No such file or directory", "exit_code": 2, "error": None})
    assert _RETRY_HINT in _guarded(controller, "terminal", {"command": "ls /nope"}, plain)


def test_policy_refusals_without_the_stop_text_keep_the_hint(monkeypatch):
    """Breaker disabled (threshold 0): no stop text, so the existing guidance is all the model gets."""
    from agent.tool_guardrails import ToolCallGuardrailController

    monkeypatch.setenv(*_CONTEXTS["cron_mode"])
    monkeypatch.setattr(D, "_get_denial_breaker_threshold", lambda: 0)
    controller = ToolCallGuardrailController()
    seen = [_guarded(controller, "terminal", {"command": c}, _terminal_result(c)) for c in _DANGEROUS[:3]]
    assert [BREAKER_MARKER in s for s in seen] == [False, False, False]
    assert [_RETRY_HINT in s for s in seen] == [False, False, True]


def test_the_next_turn_gets_the_hint_back_until_its_own_stop(monkeypatch):
    """Nothing about the stop carries into the next turn: its counts start over on both sides."""
    from agent.tool_guardrails import ToolCallGuardrailController

    monkeypatch.setenv(*_CONTEXTS["cron_mode"])
    controller = ToolCallGuardrailController()

    def turn(token: str, results) -> list[str]:
        outer = message_metadata._CURRENT_TURN_TOKEN.set(token)
        controller.reset_for_turn()
        try:
            return [_guarded(controller, "terminal", {"command": c}, r()) for c, r in results]
        finally:
            message_metadata._CURRENT_TURN_TOKEN.reset(outer)

    refusals = [(c, lambda c=c: _terminal_result(c)) for c in _DANGEROUS[:3]]
    first = turn("run-1", refusals)
    plain = json.dumps({"output": "", "exit_code": 1, "error": None})
    second = turn("run-2", [(f"false {i}", lambda: plain) for i in range(2)] + refusals[:1])
    assert [(BREAKER_MARKER in s, _RETRY_HINT in s) for s in first] == [(False, False)] * 2 + [(True, False)]
    # Turn 2: two plain failures, then its FIRST refusal: below its own threshold, so the hint is back.
    assert [(BREAKER_MARKER in s, _RETRY_HINT in s) for s in second] == [(False, False)] * 2 + [(False, True)]


def test_execute_code_stop_result_carries_no_try_variations_hint(monkeypatch):
    from agent.tool_guardrails import ToolCallGuardrailController
    from tools.code_execution_tool import execute_code

    monkeypatch.setenv(*_CONTEXTS["cron_mode"])
    controller = ToolCallGuardrailController()
    seen = [_guarded(controller, "execute_code", {"code": f"print({i})"}, execute_code(f"print({i})"))
            for i in range(3)]
    assert [BREAKER_MARKER in s for s in seen] == [False, False, True]
    assert [_RETRY_HINT in s for s in seen] == [False, False, False]


# --- The file tools' approval-required write gate (string guards) carries the same marker ------------------------

def _file_tool_calls():
    import os

    from tools.builtin.files.tool import patch_tool, write_file_tool

    ssh_config, bashrc = os.path.expanduser("~/.ssh/config"), os.path.expanduser("~/.bashrc")
    return {
        "write_file": [({"path": ssh_config, "content": f"Host h{i}\n"},
                        lambda i=i: write_file_tool(ssh_config, f"Host h{i}\n")) for i in range(3)],
        "patch": [({"path": bashrc, "old_string": "a", "new_string": f"b{i}"},
                   lambda i=i: patch_tool(mode="replace", path=bashrc, old_string="a", new_string=f"b{i}"))
                  for i in range(3)],
    }, (ssh_config, bashrc)


@pytest.mark.parametrize("tool", ["write_file", "patch"])
def test_file_write_gate_stop_result_carries_no_try_variations_hint(monkeypatch, tool):
    """write_file/patch to an approval-required path refuse through a string guard; the gate's marker must reach
    the tool result too, or its stop text is followed by the guardrail's "try an absolute path" hint."""
    import os

    from agent.tool_guardrails import ToolCallGuardrailController

    monkeypatch.setenv(*_CONTEXTS["cron_mode"])
    calls, targets = _file_tool_calls()
    contents = [open(t, "rb").read() if os.path.exists(t) else None for t in targets]  # a CI home has a ~/.bashrc
    controller = ToolCallGuardrailController()
    raw = [(args, call()) for args, call in calls[tool]]
    seen = [_guarded(controller, tool, args, result) for args, result in raw]
    assert [BREAKER_MARKER in s for s in seen] == [False, False, True]
    assert [json.loads(r).get(POLICY_STOP_KEY) is True for _, r in raw] == [False, False, True]
    assert [_RETRY_HINT in s for s in seen] == [False, False, False]
    assert all("BLOCKED" in json.loads(r)["error"] for _, r in raw)  # the refusal itself is unchanged
    assert [open(t, "rb").read() if os.path.exists(t) else None for t in targets] == contents


@pytest.mark.parametrize("tool", ["write_file", "patch"])
def test_file_write_gate_refusals_without_the_stop_text_keep_the_hint(monkeypatch, tool):
    from agent.tool_guardrails import ToolCallGuardrailController

    monkeypatch.setenv(*_CONTEXTS["cron_mode"])
    monkeypatch.setattr(D, "_get_denial_breaker_threshold", lambda: 0)
    calls, _ = _file_tool_calls()
    controller = ToolCallGuardrailController()
    raw = [(args, call()) for args, call in calls[tool]]
    seen = [_guarded(controller, tool, args, result) for args, result in raw]
    assert not any(POLICY_STOP_KEY in json.loads(r) for _, r in raw)
    assert [_RETRY_HINT in s for s in seen] == [False, False, True]
