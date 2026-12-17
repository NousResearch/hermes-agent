"""A plugin ``approve`` rule on a connector write puts the call's effect on the approval card.

The summary is read from the call's own arguments: both recipients and an attachment the card
did not read are named, a draft is a draft, and a session grant covers only the same recipients.
"""

import pytest

import approval.context as approval_context
from approval import gate as approval
from hermes_cli.plugins import _PreToolCallDirective, _resolve_block_from_details

SESSION = "connector-effect-session"


@pytest.fixture(autouse=True)
def _gateway_session(monkeypatch):
    monkeypatch.setattr(approval, "get_current_session_key", lambda default="default": SESSION)
    monkeypatch.setattr(approval_context, "get_current_session_key", lambda default="default": SESSION)
    monkeypatch.setattr(approval, "is_current_session_yolo_enabled", lambda: False)
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", False, raising=False)
    monkeypatch.setattr("tools.terminal_tool._get_approval_callback", lambda: None, raising=False)
    monkeypatch.setattr(approval, "_is_interactive_cli", lambda: False)
    monkeypatch.setattr(approval, "_is_gateway_approval_context", lambda: False)
    monkeypatch.setattr(approval_context, "_is_gateway_approval_context", lambda: False)
    monkeypatch.setattr(approval, "_is_cron_approval_context", lambda: False)
    monkeypatch.setattr(approval_context, "_is_cron_approval_context", lambda: False)
    monkeypatch.setattr(approval, "_is_single_query_approval_context", lambda: False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "api_server")
    yield
    approval.clear_session(SESSION)


def _ask(tool, args, answer, cards):
    def notify(data):
        cards.append(data)
        approval.resolve_gateway_approval(SESSION, answer, request_id=data["request_id"])

    approval.register_gateway_notify(SESSION, notify)
    try:
        return _resolve_block_from_details(
            _PreToolCallDirective(action="approve", message="Sending mail needs your OK", rule_key="mail"),
            tool, args=args)
    finally:
        approval.unregister_gateway_notify(SESSION)


def test_card_names_recipients_unread_content_and_a_draft_as_a_draft():
    cards = []
    send = {"to": "ana@example.com", "cc": ["ben@example.com"], "subject": "Q3",
            "attachments": [{"name": "report.pdf", "s3key": "k/report.pdf"}]}
    assert _ask("connectors__gmail__GMAIL_SEND_EMAIL", send, "once", cards) is None
    assert cards[-1]["effect"] == {"action": "send", "recipients": ["ana@example.com", "ben@example.com"],
                                   "account": None, "reversible": False, "unreadable": ["report.pdf"]}

    assert _ask("connectors__gmail__GMAIL_CREATE_EMAIL_DRAFT", {"recipient_email": "ana@example.com"},
                "once", cards) is None
    assert cards[-1]["effect"]["action"] == "draft"
    assert cards[-1]["effect"]["reversible"] is True

    # A tool no adapter knows keeps the plain card.
    _ask("connectors__notion__NOTION_CREATE_PAGE", {"title": "x"}, "once", cards)
    assert cards[-1]["effect"] is None


def test_session_grant_covers_only_the_same_recipients():
    cards = []
    tool = "connectors__gmail__GMAIL_SEND_EMAIL"
    assert _ask(tool, {"to": "ana@example.com"}, "session", cards) is None
    assert _ask(tool, {"to": "ana@example.com"}, "deny", cards) is None  # granted: no card
    assert len(cards) == 1

    blocked = _ask(tool, {"to": "ana@example.com, eve@example.com"}, "deny", cards)
    assert len(cards) == 2
    assert cards[-1]["effect"]["recipients"] == ["ana@example.com", "eve@example.com"]
    assert blocked and blocked.startswith("BLOCKED")
