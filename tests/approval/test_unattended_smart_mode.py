"""``approvals.single_query_mode`` / ``approvals.cron_mode`` accept ``smart``: the guardian LLM judges a
flagged command (and execute_code) in a context where nobody can answer. APPROVE runs it; DENY and
ESCALATE block it with a handover note; nothing ever waits for a person."""

from unittest.mock import patch

import pytest

import approval.gate as gate
from approval.context import _get_cron_approval_mode, _get_single_query_approval_mode
from approval.gate import check_all_command_guards, check_execute_code_guard
from gateway.session_context import reset_session_vars

FLAGGED = "rm -rf /tmp/stuff"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    gate._permanent_approved.clear()
    gate.clear_session("default")
    gate._denial_tally.clear()
    reset_session_vars()
    for name in ("HERMES_GATEWAY_SESSION", "HERMES_YOLO_MODE", "HERMES_SINGLE_QUERY_SESSION", "HERMES_CRON_SESSION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    yield
    gate._permanent_approved.clear()
    gate._denial_tally.clear()
    reset_session_vars()


CONTEXTS = ["single_query", "cron"]


def _enter(ctx, monkeypatch):
    if ctx == "single_query":
        monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
        getter = "approval.context._get_single_query_approval_mode"
    else:
        monkeypatch.setenv("HERMES_CRON_SESSION", "1")
        getter = "approval.context._get_cron_approval_mode"
    return patch(getter, return_value="smart")


def test_config_parses_smart():
    cfg = {"approvals": {"single_query_mode": "Smart", "cron_mode": "smart"}}
    with patch("hermes_cli.config.load_config_readonly", return_value=cfg):
        assert _get_single_query_approval_mode() == "smart"
        assert _get_cron_approval_mode() == "smart"


def test_smart_is_not_an_unattended_platform_mode():
    from approval.context import _get_unattended_approval_mode
    with patch("hermes_cli.config.load_config_readonly", return_value={"approvals": {"unattended_mode": "smart"}}):
        assert _get_unattended_approval_mode() == "deny"


@pytest.mark.parametrize("ctx", CONTEXTS)
def test_approve_runs_the_command(ctx, monkeypatch):
    with _enter(ctx, monkeypatch), patch.object(gate, "_smart_verdict", return_value="approve") as v:
        result = check_all_command_guards(FLAGGED, "local")
    assert result["approved"] is True
    v.assert_called_once()


@pytest.mark.parametrize("ctx", CONTEXTS)
def test_escalate_blocks_with_handover_note(ctx, monkeypatch):
    with _enter(ctx, monkeypatch), patch.object(gate, "_smart_verdict", return_value="escalate"):
        result = check_all_command_guards(FLAGGED, "local")
    assert result["approved"] is False
    assert "patch or write_file tool" in result["message"]


@pytest.mark.parametrize("ctx", CONTEXTS)
def test_deny_blocks_with_handover_note_and_counts(ctx, monkeypatch):
    with _enter(ctx, monkeypatch), patch.object(gate, "_smart_verdict", return_value="deny"):
        result = check_all_command_guards(FLAGGED, "local")
        assert result["approved"] is False
        assert "patch or write_file tool" in result["message"]
        assert gate._denial_tally.get(gate.get_current_session_key()) == 1


@pytest.mark.parametrize("ctx", CONTEXTS)
@pytest.mark.parametrize("verdict", ["escalate", "deny"])
def test_refusal_is_reported_to_the_hooks(ctx, verdict, monkeypatch):
    calls = []
    monkeypatch.setattr(gate.approval_context, "_fire_approval_hook", lambda name, **kw: calls.append((name, kw)))
    with _enter(ctx, monkeypatch), patch.object(gate, "_smart_verdict", return_value=verdict):
        result = check_all_command_guards(FLAGGED, "local")
    assert result["approved"] is False
    refusals = [kw for name, kw in calls if name == "post_approval_response" and kw["choice"] == "unattended_refused"]
    assert len(refusals) == 1
    assert refusals[0]["surface"] == "unattended" and verdict.upper() in refusals[0]["description"]
    assert refusals[0]["command"] == FLAGGED


@pytest.mark.parametrize("ctx", CONTEXTS)
def test_breaker_trips_after_repeated_denials(ctx, monkeypatch):
    with _enter(ctx, monkeypatch), patch.object(gate, "_smart_verdict", return_value="deny"):
        for _ in range(3):
            result = check_all_command_guards(FLAGGED, "local")
    assert "circuit" in result["message"].lower() or "stop" in result["message"].lower()


@pytest.mark.parametrize("ctx", CONTEXTS)
def test_unflagged_command_never_reaches_the_guardian(ctx, monkeypatch):
    with _enter(ctx, monkeypatch), patch.object(gate, "_smart_verdict") as v:
        assert check_all_command_guards("echo hello", "local")["approved"] is True
    v.assert_not_called()


@pytest.mark.parametrize("ctx", CONTEXTS)
@pytest.mark.parametrize("verdict,approved", [("approve", True), ("escalate", False), ("deny", False)])
def test_execute_code(ctx, verdict, approved, monkeypatch):
    with _enter(ctx, monkeypatch), patch.object(gate, "_smart_verdict", return_value=verdict):
        result = check_execute_code_guard("print(1)", "local")
    assert result["approved"] is approved
    if not approved:
        assert "patch or write_file tool" in result["message"]


@pytest.mark.parametrize("ctx", CONTEXTS)
@pytest.mark.parametrize("verdict,approved", [("approve", True), ("escalate", False), ("deny", False)])
def test_action_gate(ctx, verdict, approved, monkeypatch):
    with _enter(ctx, monkeypatch), patch.object(gate, "_smart_verdict", return_value=verdict):
        result = gate._run_approval_gate(pattern_key="x:1", description="d", display_target="<t>",
                                         subject="s", autoapprove_log_prefix="t")
    assert result["approved"] is approved
