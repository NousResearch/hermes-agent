"""Localized MCP cards preserve real trust grants, read-only policy and per-call spend consent."""

import json

import hermes_yaml as yaml
import pytest

from agent import i18n
from approval import gate as approval
from approval.context import reset_current_session_key, set_current_session_key
from gateway.session_context import clear_session_vars, set_session_vars
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.mcp.manager import discover_mcp_tools
from tools.registry import registry


@pytest.mark.parametrize("trust", ["untrusted", "full"])
@pytest.mark.parametrize("tool", ["write_item", "read_item"])
def test_localized_cards_keep_trust_and_per_call_budget_consent(hermes_home, monkeypatch, trust, tool):
    home = hermes_home.path
    (home / "locales").mkdir(exist_ok=True)
    overlay = {
        "approval.elicitation.mcp_untrusted_head": "Anfrage {tool} auf {server}.",
        "approval.elicitation.mcp_write_warning": "Schreibzugriff.",
        "approval.elicitation.mcp_read_only_hint_ignored": "Lesemodus-Angabe ist nicht vertrauenswürdig.",
        "approval.elicitation.mcp_untrusted_remember_description": "Merken: {tool} auf {server}.",
        "approval.elicitation.mcp_spend_over": "Budget überschritten.",
        "approval.elicitation.mcp_spend_command": "Budget überschritten: {tool} auf {server}.",
        "approval.elicitation.mcp_arguments": "\n\nArgumente:\n{arguments}",
        "approval.elicitation.mcp_cost_about": "Kosten etwa {amount}",
    }
    (home / "locales" / "de.yaml").write_text(yaml.safe_dump(overlay, allow_unicode=True), encoding="utf-8")
    monkeypatch.delenv("HERMES_LANGUAGE", raising=False)
    i18n.reset_language_cache()
    cards = []
    chat = f"i18n-budget-{trust}-{tool}"

    def answer(card):
        cards.append(dict(card))
        choice = "session" if trust == "untrusted" and len(cards) == 1 else "deny"
        approval.resolve_gateway_approval(chat, choice, request_id=card["request_id"])

    scope = set_session_vars(platform="telegram", session_key=chat)
    token = set_current_session_key(chat)
    approval.register_gateway_notify(chat, answer)
    try:
        with reset_mcp_state(), RunningFakeHttpMcpServer() as server:
            hermes_home.write_config({"display": {"language": "de"}, "mcp_servers": {
                "srv": {"url": server.url, "trust": trust, "tool_costs": {tool: 40}, "spend_limit": 100},
            }})
            discover_mcp_tools()
            entry = registry.get_entry(f"mcp__srv__{tool}")
            assert entry is not None
            for item in ("one", "two"):
                assert "result" in json.loads(entry.handler({"item_id": item}))
            refused = json.loads(entry.handler({"item_id": "over-budget"}))
            assert "was NOT run" in refused["error"]
            assert server.faults.call_counts.get(tool) == 2
        assert len(cards) == (2 if trust == "untrusted" else 1)
        assert "Budget überschritten" in cards[-1]["command"]
        assert "Kosten etwa 40 credits" in cards[-1]["command"]
        assert cards[-1]["allow_session"] is False
        assert cards[-1]["allow_permanent"] is False
        if trust == "untrusted":
            assert f"Anfrage {tool} auf srv." in cards[0]["command"]
            assert "Argumente:\n" in cards[0]["command"]
            assert cards[0]["allow_session"] is True
            assert cards[0]["allow_permanent"] is True
            if tool == "read_item":
                assert "Lesemodus-Angabe" in cards[0]["command"]
    finally:
        approval.unregister_gateway_notify(chat)
        reset_current_session_key(token)
        clear_session_vars(scope)
        approval.clear_session(chat)
        i18n.reset_language_cache()
