"""A detached fork (plugin fork, background review, side question) never asks a human.

The fork keeps the calling session's gateway context, so without a rule at the shared decision
point its approval would reach the chat's notifier or the guardian LLM before the fork's own
auto-deny callback is ever consulted.
"""
import pytest

from agent.turn_facade import bind_detached_fork_origin
from approval import gate as mod
from approval import context as approval_context

SESSION_KEY = "test-detached-fork-approval"

GATES = {
    "command": lambda: mod.check_all_command_guards("rm -rf .git", "local"),
    "execute_code": lambda: mod.check_execute_code_guard("import os", "local"),
}


@pytest.mark.parametrize("gate", sorted(GATES))
def test_fork_in_a_gateway_session_is_denied_before_notifier_or_smart_approval(gate, monkeypatch):
    mod._gateway_queues.clear()
    mod._gateway_notify_cbs.clear()
    mod._session_approved.clear()
    for k in ("HERMES_CRON_SESSION", "HERMES_YOLO_MODE", "HERMES_INTERACTIVE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", SESSION_KEY)
    monkeypatch.setattr(mod, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "smart", "timeout": 5})
    guardian = []
    monkeypatch.setattr(mod, "_smart_verdict", lambda *a, **k: guardian.append(a) or "escalate")
    notified = []
    mod.register_gateway_notify(SESSION_KEY, notified.append)
    try:
        with bind_detached_fork_origin("plugin_fork:sidecheck"):
            result = GATES[gate]()
    finally:
        mod.unregister_gateway_notify(SESSION_KEY)

    assert result["approved"] is False
    assert result.get("user_consent") is False
    assert "background task cannot ask the user" in result["message"]
    assert notified == [], "the fork's approval reached the chat's notifier"
    assert guardian == [], "the fork's approval reached the guardian LLM"
    assert not mod.has_blocking_approval(SESSION_KEY)
