"""Policy denials count toward the approval denial circuit breaker.

``approvals.single_query_mode``, ``approvals.unattended_mode`` and
``approvals.cron_mode`` deny flagged actions deterministically when no human is
present to approve them. Only smart-approval guardian DENY verdicts used to
increment the consecutive-denial tally, so a headless agent that retried a
policy-denied tool call never received the CIRCUIT BREAKER escalation and kept
looping until ``agent.max_turns``.
"""

from __future__ import annotations

import pytest

from approval import gate as A
from approval import context as approval_context
from approval.detection import patterns as approval_detection
from gateway.session_context import set_session_vars, clear_session_vars, reset_session_vars

BREAKER_MARKER = "CIRCUIT BREAKER:"
SESSION_KEY = "policy-breaker-test-session"
DANGER_KEY = "policy-breaker-danger"

_ALL_ENV = (
    "HERMES_CRON_SESSION", "HERMES_SINGLE_QUERY_SESSION", "HERMES_GATEWAY_SESSION",
    "HERMES_EXEC_ASK", "HERMES_INTERACTIVE", "HERMES_SESSION_PLATFORM", "HERMES_YOLO_MODE",
)


@pytest.fixture
def session_key():
    """A dedicated approval session key with an empty denial tally."""
    token = approval_context.set_current_session_key(SESSION_KEY)
    A._reset_denials(SESSION_KEY)
    with A._lock:
        A._permanent_approved.discard(DANGER_KEY)
        A._session_approved.get(SESSION_KEY, set()).discard(DANGER_KEY)
    try:
        yield SESSION_KEY
    finally:
        approval_context.reset_current_session_key(token)
        A._reset_denials(SESSION_KEY)


@pytest.fixture
def denied_detector(monkeypatch):
    """Every command is a dangerous command for the guard, threshold pinned to 3."""
    for name in _ALL_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(A, "_get_denial_breaker_threshold", lambda: 3)
    monkeypatch.setattr(A, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(
        A, "detect_dangerous_command",
        lambda command: (True, DANGER_KEY, f"risk:{command}"),
    )
    monkeypatch.setattr(
        approval_detection, "detect_dangerous_command",
        lambda command: (True, DANGER_KEY, f"risk:{command}"),
    )


def _single_query_deny(monkeypatch):
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setattr(approval_context, "_get_single_query_approval_mode", lambda: "deny")


def test_single_query_terminal_policy_denials_trip_breaker(session_key, denied_detector, monkeypatch):
    _single_query_deny(monkeypatch)

    first = A.check_all_command_guards("dangerous one", "local")
    second = A.check_all_command_guards("dangerous two", "local")
    third = A.check_all_command_guards("dangerous three", "local")

    assert first["approved"] is False and second["approved"] is False and third["approved"] is False
    assert "approvals.single_query_mode" in third["message"]
    assert BREAKER_MARKER not in first["message"]
    assert BREAKER_MARKER not in second["message"]
    assert BREAKER_MARKER in third["message"]
    assert "approval policy" in third["message"]
    assert "security reviewer" not in third["message"]


def test_single_query_execute_code_policy_denials_trip_breaker(session_key, denied_detector, monkeypatch):
    _single_query_deny(monkeypatch)

    first = A.check_execute_code_guard("import os", "local")
    second = A.check_execute_code_guard("import sys", "local")
    third = A.check_execute_code_guard("import json", "local")

    assert first["approved"] is False and second["approved"] is False and third["approved"] is False
    assert first["outcome"] == "blocked"
    assert BREAKER_MARKER not in first["message"]
    assert BREAKER_MARKER not in second["message"]
    assert BREAKER_MARKER in third["message"]


def test_cron_policy_denials_trip_breaker(session_key, denied_detector, monkeypatch):
    monkeypatch.setattr(approval_context, "_get_cron_approval_mode", lambda: "deny")
    tokens = set_session_vars(cron_session="1")
    try:
        first = A.check_all_command_guards("dangerous one", "local")
        second = A.check_all_command_guards("dangerous two", "local")
        third = A.check_all_command_guards("dangerous three", "local")
    finally:
        clear_session_vars(tokens)
        # clear_session_vars pins every session var to "", which would shadow later os.environ
        # values in this process; reset to "never bound" so the env-based tests stay honest.
        reset_session_vars()

    assert first["approved"] is False and second["approved"] is False and third["approved"] is False
    assert "approvals.cron_mode" in third["message"]
    assert BREAKER_MARKER not in first["message"]
    assert BREAKER_MARKER not in second["message"]
    assert BREAKER_MARKER in third["message"]


def test_unattended_platform_policy_denials_trip_breaker(session_key, denied_detector, monkeypatch):
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "webhook")
    monkeypatch.setattr(approval_context, "_get_unattended_approval_mode", lambda: "deny")

    first = A.check_all_command_guards("dangerous one", "local")
    second = A.check_all_command_guards("dangerous two", "local")
    third = A.check_all_command_guards("dangerous three", "local")

    assert first["approved"] is False and second["approved"] is False and third["approved"] is False
    assert "approvals.unattended_mode" in third["message"]
    assert BREAKER_MARKER not in first["message"]
    assert BREAKER_MARKER not in second["message"]
    assert BREAKER_MARKER in third["message"]


def test_approval_gate_policy_denials_trip_breaker(session_key, denied_detector, monkeypatch):
    """The shared action gate (plugin/file-write approvals) counts policy denials too."""
    _single_query_deny(monkeypatch)

    first = A.request_tool_approval("some_tool", "needs a human decision")
    second = A.request_tool_approval("some_tool", "needs a human decision")
    third = A.request_tool_approval("some_tool", "needs a human decision")

    assert first["approved"] is False and second["approved"] is False and third["approved"] is False
    assert BREAKER_MARKER not in first["message"]
    assert BREAKER_MARKER not in second["message"]
    assert BREAKER_MARKER in third["message"]


def test_threshold_zero_disables_policy_denial_breaker(session_key, denied_detector, monkeypatch):
    _single_query_deny(monkeypatch)
    monkeypatch.setattr(A, "_get_denial_breaker_threshold", lambda: 0)

    results = [A.check_all_command_guards(f"dangerous {i}", "local") for i in range(5)]
    assert all(r["approved"] is False for r in results)
    assert all(BREAKER_MARKER not in r["message"] for r in results)
