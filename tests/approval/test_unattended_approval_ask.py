"""``approvals.<context>_mode: ask`` — an unattended run (cron / -q / webhook) pauses on the operator's
SELECTED plugin approval transport instead of resolving from config.

Inspired by Perplexity Computer's Automations ("pause for review before consequential actions").
Invariants:
  * every unattended gate (shell command, execute_code, plugin-escalated action) reaches the selected
    transport under ``ask`` with ``request.surface`` naming the context, and the answer decides;
  * ``ask`` with no transport selected is ``deny`` — nothing waits, nothing auto-approves.
"""

import pytest

import approval.gate as approval_module
from gateway.session_context import clear_session_vars, reset_session_vars, set_session_vars
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from approval import context as approval_context, prompt as approval_prompt


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    approval_module._permanent_approved.clear()
    approval_module.clear_session("default")
    reset_session_vars()
    for var in ("HERMES_CRON_SESSION", "HERMES_GATEWAY_SESSION", "HERMES_INTERACTIVE", "HERMES_EXEC_ASK",
                "HERMES_SINGLE_QUERY_SESSION"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(approval_module, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(approval_module, "_command_matches_permanent_allowlist", lambda command: False)
    yield
    approval_module._permanent_approved.clear()
    approval_module.clear_session("default")
    reset_session_vars()


def _select_transport(monkeypatch, answer: str):
    """Register a transport named ``phone`` and select it; returns the requests it saw."""
    manager = PluginManager()
    seen = []
    manifest = PluginManifest(name="phone-plugin", version="1.0.0", description="fixture", source="user",
                              key="phone-plugin")
    PluginContext(manifest, manager).register_approval_transport(
        "phone", lambda request: seen.append(request) or request.respond(answer))
    monkeypatch.setattr(approval_prompt, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(approval_context, "_get_approval_transport_config", lambda: ("phone", None))
    return seen


def _config(monkeypatch, **approvals):
    """The real readers over a stubbed config: what an operator writes in config.yaml."""
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {"approvals": approvals})


def test_ask_routes_every_unattended_gate_through_the_selected_transport(monkeypatch):
    seen = _select_transport(monkeypatch, "once")
    _config(monkeypatch, cron_mode="ask")
    tokens = set_session_vars(cron_session="1")
    try:
        command = approval_module.check_all_command_guards("rm -rf ./build", "local")
        code = approval_module.check_execute_code_guard("import os", "local")
        action = approval_module.request_tool_approval("send_email", "plugin wants a confirmation")
        # ``deny`` refuses this without calling it dangerous, so ``ask`` may not wave it through.
        push = approval_module.check_all_command_guards("gh pr merge 1 --squash", "local")
        harmless = approval_module.check_all_command_guards("ls", "local")
    finally:
        clear_session_vars(tokens)

    assert [r["approved"] for r in (command, code, action, push, harmless)] == [True] * 5
    assert command["user_approved"] is True
    assert [r.surface for r in seen] == ["cron"] * 4
    assert seen[1].pattern_key == "execute_code"
    assert seen[2].pattern_key.startswith("plugin_rule:send_email:")

    # A transport deny is a hard halt with the consent contract, not a bare block.
    seen = _select_transport(monkeypatch, "deny")
    tokens = set_session_vars(cron_session="1")
    try:
        denied = [approval_module.check_all_command_guards("rm -rf ./build", "local"),
                  approval_module.request_tool_approval("send_email", "plugin wants a confirmation")]
    finally:
        clear_session_vars(tokens)
    for result in denied:
        assert result["approved"] is False and result["outcome"] == "denied" and result["user_consent"] is False
        assert "selected approval transport" in result["message"]
    assert len(seen) == 2


def test_ask_without_a_selected_transport_is_deny_and_session_answers_persist(monkeypatch):
    _config(monkeypatch, cron_mode="ask")
    tokens = set_session_vars(cron_session="1")
    try:
        monkeypatch.setattr(approval_context, "_get_approval_transport_config", lambda: ("builtin", None))
        command = approval_module.check_all_command_guards("rm -rf ./build", "local")
        code = approval_module.check_execute_code_guard("import os", "local")
        assert command["approved"] is False and "approvals.cron_mode" in command["message"]
        assert code["approved"] is False and code["outcome"] == "blocked"

        # A selected transport that cannot deliver denies, even with ``transport_fallback: builtin``: an
        # unattended run has no built-in prompt.
        monkeypatch.setattr(approval_context, "_get_approval_transport_config", lambda: ("gone", "builtin"))
        undelivered = approval_module.check_all_command_guards("rm -rf ./build", "local")
        assert undelivered["approved"] is False and undelivered["outcome"] == "transport_unavailable"

        # "Approve for session" on the phone answers the next identical prompt without a second push.
        seen = _select_transport(monkeypatch, "session")
        first = approval_module.check_execute_code_guard("import os", "local")
        second = approval_module.check_execute_code_guard("import sys", "local")
    finally:
        clear_session_vars(tokens)
    assert first["approved"] is True and second["approved"] is True
    assert len(seen) == 1


def test_kanban_worker_asks_under_single_query_mode_and_a_stacked_deny_still_blocks(monkeypatch):
    """A Kanban worker is a Hermes-launched one-shot run, so ``single_query_mode`` decides it. An ``ask``
    there never waives another active context's ``deny``."""
    seen = _select_transport(monkeypatch, "once")
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    _config(monkeypatch, unattended_mode="ask")
    assert approval_module.check_all_command_guards("rm -rf ./build", "local")["approved"] is False
    assert seen == []

    _config(monkeypatch, single_query_mode="ask", cron_mode="deny")
    assert approval_module.check_all_command_guards("rm -rf ./build", "local")["approved"] is True
    assert [r.surface for r in seen] == ["single_query"]

    tokens = set_session_vars(cron_session="1")
    try:
        for blocked in (approval_module.check_all_command_guards("rm -rf ./build", "local"),
                        approval_module.check_execute_code_guard("import os", "local"),
                        approval_module.request_tool_approval("send_email", "plugin wants a confirmation")):
            assert blocked["approved"] is False
    finally:
        clear_session_vars(tokens)
    assert len(seen) == 1
