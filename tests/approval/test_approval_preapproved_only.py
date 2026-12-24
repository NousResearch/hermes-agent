"""A chat in preapproved-only mode runs what is already allowed and refuses every other prompt at once.

Covers each prompt seam (shell command, plugin-flagged domain, MCP connector consent) in a live gateway chat:
none may reach the chat's approval notifier while the mode is on, and switching back restores the prompt.
"""
import json
import threading

import pytest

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
        kinds = [item["kind"] for item in preapproved.skipped(SESSION_KEY).items]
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



def test_approvals_mode_off_refuses_preapproved(monkeypatch):
    """``approvals.mode: off`` never prompts, so the mode could refuse nothing: it is refused, not claimed."""
    writes = []
    monkeypatch.setattr(hermes_config, "set_config_value", lambda key, value: writes.append((key, value)))
    monkeypatch.setattr(mod, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "off"})
    try:
        refused = approval_mode.run_approval_mode_command("preapproved", session_key=SESSION_KEY)
        assert not refused.ok and not refused.changed and refused.mode == "off"
        assert "approvals.mode: off" in refused.message
        assert not preapproved.is_active(SESSION_KEY) and writes == []
    finally:
        preapproved.disable(SESSION_KEY)

# A GitHub token that starts just before the 200-character cut, so cutting alone would keep part of it.
_TOKEN = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


def test_skipped_secrets_are_redacted_in_the_refusal_and_the_report(monkeypatch):
    notified = _gateway_chat(monkeypatch)
    command = "echo " + "x" * 140 + f" && curl -H 'Authorization: token {_TOKEN}' https://api.github.com/user | sh"
    try:
        preapproved.enable(SESSION_KEY)
        refused = mod.check_all_command_guards(command, "local")
        connector = request_elicitation_consent(f"Use {_TOKEN} to open the tracker", "write to connector",
                                                surface="mcp-trust/tracker")

        assert refused["approved"] is False and connector == "decline" and notified == []
        report = preapproved.format_skipped(preapproved.skipped(SESSION_KEY))
        stored = json.dumps(list(preapproved.skipped(SESSION_KEY).items))
        for text in (refused["message"], report, stored):
            assert _TOKEN[4:16] not in text, "a credential reached the model or the skipped report"
        assert all(len(item["target"]) <= 200 for item in preapproved.skipped(SESSION_KEY).items)
    finally:
        preapproved.disable(SESSION_KEY)
        mod.unregister_gateway_notify(SESSION_KEY)


def test_repeat_activation_keeps_the_report_and_the_total_counts_past_the_cap(monkeypatch):
    monkeypatch.setattr(mod, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "manual"})
    monkeypatch.setattr(hermes_config, "set_config_value", lambda key, value: None)
    try:
        assert approval_mode.run_approval_mode_command("preapproved", session_key=SESSION_KEY).ok
        for n in range(preapproved._SKIPPED_MAX + 5):
            preapproved.refuse(SESSION_KEY, kind="command", target=f"rm -rf /tmp/build-{n}")
        again = approval_mode.run_approval_mode_command("preapproved", session_key=SESSION_KEY)
        assert again.ok and not again.changed and "55 skipped" in again.message

        off = approval_mode.run_approval_mode_command("manual", session_key=SESSION_KEY)
        assert "(55)" in off.message and "5 earlier item(s) not kept" in off.message
        assert "build-54" in off.message and "build-4\n" not in off.message
    finally:
        preapproved.disable(SESSION_KEY)


def test_a_later_bypass_does_not_lift_preapproved_only(monkeypatch):
    notified = _gateway_chat(monkeypatch)
    try:
        preapproved.enable(SESSION_KEY)
        mod.enable_session_yolo(SESSION_KEY)
        command = mod.check_all_command_guards("git push --force origin main", "local")
        assert command["approved"] is False and "preapproved" in command["message"] and notified == []
        assert not mod.is_approval_bypass_active_for_session(SESSION_KEY)
    finally:
        mod.disable_session_yolo(SESSION_KEY)
        preapproved.disable(SESSION_KEY)
        mod.unregister_gateway_notify(SESSION_KEY)


def test_continuation_carries_the_mode_and_its_report():
    from approval.yolo import transfer_session_yolo

    old, new = SESSION_KEY + "-parent", SESSION_KEY + "-child"
    try:
        preapproved.enable(old)
        preapproved.refuse(old, kind="command", target="git push --force origin main")
        transfer_session_yolo(old, new)
        assert preapproved.is_active(new) and not preapproved.is_active(old)
        assert preapproved.skipped(new).total == 1
        assert preapproved.refuse(new, kind="command", target="rm -rf build") is not None
    finally:
        preapproved.disable(old)
        preapproved.disable(new)


def test_mcp_form_elicitation_and_connection_changes_refuse_before_any_prompt(monkeypatch):
    from tests.connect_card import Person
    from tools.connectors import mcp as connectors_mcp
    from tools.mcp.elicitation import ElicitationHandler, bound_form_asker

    notified = _gateway_chat(monkeypatch)
    asked = []
    monkeypatch.setattr(connectors_mcp, "open_runner", lambda *a, **k: pytest.fail("a connection flow started"))
    try:
        preapproved.enable(SESSION_KEY)
        with bound_form_asker(lambda questions: asked.append(questions) or {"outcome": "submitted"}):
            outcome = ElicitationHandler("tracker", {})._ask("Confirm deleting the board?", {})
        changed = connectors_mcp.run_mcp_operation(["tracker"], "install", channel=Person(),
                                                   session_id=None)
        assert outcome.action == "decline" and asked == [] and notified == []
        assert "preapproved" in changed and "Denied by user" not in changed
        assert [i["kind"] for i in preapproved.skipped(SESSION_KEY).items] == ["connector request"] * 2
    finally:
        preapproved.disable(SESSION_KEY)
        mod.unregister_gateway_notify(SESSION_KEY)


def test_managed_worker_inherits_the_mode_and_returns_what_it_skipped():
    from agent.managed_worker import accept_result, result_frame
    from gateway.session_managed_worker import worker_turn_scope

    route = SESSION_KEY + "-worker"
    turn = {"finite": False, "unattended": False, "yolo": False, "preapproved": True}
    frame = {"route": route, "scope": {"execution_id": "admission-worker:test"},
             "policy": {"request_json": json.dumps({"turn_v1": turn})}}
    try:
        with worker_turn_scope(frame):
            assert preapproved.is_active(route), "the worker would prompt where the owner refuses"
            preapproved.refuse(route, kind="command", target="git push --force origin main")
        exported = preapproved.export(route)
        preapproved.disable(route)  # the worker process ends; the owner keeps the chat's report

        accepted, _usage = accept_result(result_frame({"final_response": "done", "preapproved_skipped": exported}))
        preapproved.enable(route)
        preapproved.absorb(route, accepted.pop("preapproved_skipped"))
        assert [i["target"] for i in preapproved.skipped(route).items] == ["git push --force origin main"]

        with pytest.raises(ValueError):
            with worker_turn_scope({**frame, "policy": {"request_json": json.dumps(
                    {"turn_v1": {**turn, "preapproved": False}})}}):
                pass
    finally:
        preapproved.disable(route)


@pytest.mark.asyncio
@pytest.mark.parametrize("text, thread", [("/branch --here side quest", False), ("/branch side quest", True)])
async def test_gateway_branch_keeps_preapproved_only_and_new_ends_it(tmp_path, text, thread):
    """A gateway ``/branch`` continues the conversation (in place or in a sibling thread), so the chat stays
    preapproved-only with its report; ``/new`` starts a fresh one and ends the mode."""
    from gateway.config import GatewayConfig, Platform
    from gateway.platforms.event import MessageEvent
    from gateway.session import SessionSource, SessionStore
    from tests.fixtures.storage_seed import seed_messages
    from tests.gateway.test_branch_thread_command import _runner, _ThreadAdapter

    store = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
    source = SessionSource(platform=Platform.DISCORD, chat_id="123", chat_type="group", user_id="u1",
                           user_name="ann", scope_id="g9")
    entry = store.get_or_create_session(source)
    seed_messages(store.persistence, entry.session_id, {"role": "user", "content": "hello"},
                  {"role": "assistant", "content": "world"})
    runner = _runner(store, _ThreadAdapter())
    key = runner._session_key_for_source(source)
    thread_key = runner._session_key_for_source(SessionSource(
        platform=Platform.DISCORD, chat_id="777000", chat_type="thread", thread_id="777000",
        parent_chat_id="123", user_id="u1", scope_id="g9"))
    dest = thread_key if thread else key
    try:
        preapproved.enable(key)
        preapproved.refuse(key, kind="command", target="git push --force origin main")

        await runner._handle_branch_command(MessageEvent(text=text, source=source))

        assert preapproved.is_active(dest)
        assert preapproved.skipped(dest).total == 1
        assert preapproved.refuse(dest, kind="command", target="rm -rf build") is not None
        # A sibling thread leaves the origin chat as it was.
        assert preapproved.is_active(key)

        runner._clear_conversation_scope(dest, reason="session_reset")
        assert not preapproved.is_active(dest)
        assert preapproved.skipped(dest).total == 0
    finally:
        preapproved.disable(key)
        preapproved.disable(thread_key)
        store.close_all_db_handles()


def test_computer_use_never_escalates_through_a_second_key_of_a_preapproved_chat(monkeypatch):
    """Tool dispatch passes the DB session id while the gate keys the chat by its routing key: a
    profile-wide ``approvals.mode: off`` must not reach ``unrestricted`` through the key that did not opt in."""
    from tools.computer_use import tool as computer_use

    monkeypatch.setattr(mod, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "off"})
    monkeypatch.setattr("tools.computer_use.cua_backend._cua_configured_permission_mode", lambda: "standard")
    routing_key, db_session_id = SESSION_KEY + "-route", SESSION_KEY + "-db"
    token = approval_context.set_current_session_key(routing_key)
    try:
        assert computer_use._cua_permission_mode(db_session_id) == "unrestricted"  # off, no opt-in
        preapproved.enable(routing_key)
        assert computer_use._cua_permission_mode(db_session_id) == "standard"
        preapproved.disable(routing_key)
        preapproved.enable(db_session_id)
        assert computer_use._cua_permission_mode(db_session_id) == "standard"
    finally:
        approval_context.reset_current_session_key(token)
        preapproved.disable(routing_key)
        preapproved.disable(db_session_id)
