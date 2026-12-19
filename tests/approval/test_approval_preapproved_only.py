"""A chat in preapproved-only mode runs what is already allowed and refuses every other prompt at once.

Covers each prompt seam (shell command, plugin-flagged domain, MCP connector consent) in a live gateway chat:
none may reach the chat's approval notifier while the mode is on, and switching back restores the prompt.
"""
import threading

from approval import context as approval_context
from approval import gate as mod
from approval import preapproved
from approval.prompt import request_elicitation_consent
from hermes_cli import approval_mode, config as hermes_config

SESSION_KEY = "test-preapproved-only"


def _gateway_chat(monkeypatch):
    mod._gateway_queues.clear()
    mod._gateway_notify_cbs.clear()
    mod._session_approved.clear()
    for k in ("HERMES_CRON_SESSION", "HERMES_YOLO_MODE", "HERMES_INTERACTIVE", "HERMES_EXEC_ASK"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", SESSION_KEY)
    monkeypatch.setattr(mod, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "manual", "timeout": 5})
    notified = []

    def notify(data):
        notified.append(data)
        threading.Timer(0.2, mod.resolve_gateway_approval, (SESSION_KEY, "deny")).start()

    mod.register_gateway_notify(SESSION_KEY, notify)
    return notified


def test_preapproved_only_refuses_unapproved_prompts_without_asking(monkeypatch):
    notified = _gateway_chat(monkeypatch)
    try:
        preapproved.enable(SESSION_KEY)
        read = mod.check_all_command_guards("cat README.md", "local")
        mod.approve_session(SESSION_KEY, "recursive delete")
        granted = mod.check_all_command_guards("rm -rf build", "local")
        domain = mod.request_tool_approval("web_extract", "blocked.example is not an approved domain",
                                           rule_key="domain:blocked.example")
        connector = request_elicitation_consent("Create issue in tracker", "write to connector",
                                                surface="mcp-trust/tracker")
        command = mod.check_all_command_guards("git push --force origin main", "local")

        assert read["approved"] is True
        assert granted["approved"] is True, "an earlier session grant must still run"
        assert domain["approved"] is False and "preapproved" in domain["message"]
        assert connector == "decline"
        assert command["approved"] is False and "preapproved" in command["message"]
        assert notified == [], "a refused item reached the chat's approval prompt"
        assert not mod.has_blocking_approval(SESSION_KEY)
        kinds = [item["kind"] for item in preapproved.skipped(SESSION_KEY)]
        assert kinds == ["action", "connector request", "command"]

        # Back to manual: the very next flagged command asks the chat again.
        preapproved.disable(SESSION_KEY)
        after = mod.check_all_command_guards("git push --force origin main", "local")
        assert notified, "switching back to manual did not restore the prompt"
        assert after["approved"] is False
    finally:
        preapproved.disable(SESSION_KEY)
        mod.unregister_gateway_notify(SESSION_KEY)


def test_approvals_preapproved_is_per_chat_and_manual_lists_what_was_skipped(monkeypatch):
    writes = []
    monkeypatch.setattr(hermes_config, "set_config_value", lambda key, value: writes.append((key, value)))
    monkeypatch.setattr(mod, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "manual"})
    other = SESSION_KEY + "-other"
    try:
        mod.enable_session_yolo(SESSION_KEY)
        refused = approval_mode.run_approval_mode_command("preapproved", session_key=SESSION_KEY)
        assert not refused.ok and not preapproved.is_active(SESSION_KEY), "a bypassed chat cannot claim the mode"
        mod.disable_session_yolo(SESSION_KEY)

        on = approval_mode.run_approval_mode_command("preapproved", session_key=SESSION_KEY)
        assert on.ok and preapproved.is_active(SESSION_KEY) and not preapproved.is_active(other)
        assert writes == [], "preapproved-only must not change the profile"
        preapproved.refuse(SESSION_KEY, kind="command", target="git push --force origin main")
        assert "1 skipped" in approval_mode.run_approval_mode_command(None, session_key=SESSION_KEY).message

        off = approval_mode.run_approval_mode_command("manual", session_key=SESSION_KEY)
        assert off.ok and not preapproved.is_active(SESSION_KEY)
        assert "command: git push --force origin main" in off.message
    finally:
        mod.disable_session_yolo(SESSION_KEY)
        preapproved.disable(SESSION_KEY)
