"""A plugin ``pre_tool_call`` escalation that nobody can answer (single-query, cron, unattended
platform) is blocked with wording that sends the agent to the user: no other route, and no
``approvals.<ctx>_mode: approve`` switch it could flip itself (#132507)."""

import pytest

from approval import context as approval_context
from approval import gate as approval
from approval.gate import request_tool_approval

_CONTEXTS = {
    "single_query": ({"HERMES_SINGLE_QUERY_SESSION": "1", "HERMES_INTERACTIVE": "1"}, "single-query"),
    "cron": ({"HERMES_CRON_SESSION": "1"}, "cron"),
    "unattended": ({"HERMES_SESSION_PLATFORM": "webhook", "HERMES_EXEC_ASK": "1"}, "unattended platform"),
}


@pytest.mark.parametrize("ctx", sorted(_CONTEXTS))
def test_unattended_plugin_escalation_points_at_the_user(monkeypatch, ctx):
    for var in ("HERMES_SINGLE_QUERY_SESSION", "HERMES_INTERACTIVE", "HERMES_CRON_SESSION", "HERMES_GATEWAY_SESSION",
                "HERMES_SESSION_PLATFORM", "HERMES_EXEC_ASK", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(var, raising=False)
    env, clause = _CONTEXTS[ctx]
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    monkeypatch.setenv("HERMES_SESSION_KEY", f"plugin-escalation-{ctx}")
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(approval, "_human_decision", lambda *a, **k: pytest.fail("nobody can answer this prompt"))
    for getter in ("_get_single_query_approval_mode", "_get_cron_approval_mode", "_get_unattended_approval_mode"):
        monkeypatch.setattr(approval_context, getter, lambda: "deny")

    res = request_tool_approval("email_send", "send the weekly report", rule_key="bulk-email")

    message = res["message"]
    assert res["approved"] is False
    assert "'bulk-email'" in message and clause in message.lower()
    assert "ask the user" in message
    assert "alternative" not in message.lower() and "approvals." not in message and "config.yaml" not in message
