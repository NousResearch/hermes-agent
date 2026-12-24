"""Refusals by ``approvals.<ctx>_mode: deny`` count toward the denial circuit breaker (#175567)."""

from __future__ import annotations

import pytest

from agent import message_metadata
from approval import context as approval_context
from approval import gate as A

BREAKER_MARKER = "CIRCUIT BREAKER:"
SESSION_KEY = "policy-breaker-test-session"


@pytest.fixture(autouse=True)
def headless(monkeypatch):
    """One session, no person present, every context in its default ``deny`` mode."""
    for name in ("HERMES_CRON_SESSION", "HERMES_SINGLE_QUERY_SESSION", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK",
                 "HERMES_INTERACTIVE", "HERMES_SESSION_PLATFORM", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(A, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(A, "_denial_tally", {})
    token = approval_context.set_current_session_key(SESSION_KEY)
    yield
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
    assert SESSION_KEY not in A._denial_tally
