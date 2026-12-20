"""A plugin ``approve`` rule on a connector write puts the call's effect on the approval card.

The summary is read from the call's own arguments: both recipients and an attachment the card
did not read are named, a draft is a draft, and a session grant covers only the same operation,
recipients and account; one whose recipients or account the card could not name is one call.
"""

import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

import approval.context as approval_context
from approval import gate as approval
from hermes_cli.plugins import _PreToolCallDirective, _resolve_block_from_details
from tools.connectors import effects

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
    monkeypatch.setattr(effects, "_accounts", {})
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
    effects.remember_account(tool, "me@example.com")
    assert _ask(tool, {"to": "ana@example.com"}, "session", cards) is None
    assert _ask(tool, {"to": "ana@example.com"}, "deny", cards) is None  # granted: no card
    assert len(cards) == 1

    blocked = _ask(tool, {"to": "ana@example.com, eve@example.com"}, "deny", cards)
    assert len(cards) == 2
    assert cards[-1]["effect"]["recipients"] == ["ana@example.com", "eve@example.com"]
    assert blocked and blocked.startswith("BLOCKED")


@pytest.mark.parametrize("tool, action", [
    ("GMAIL_SEND_DRAFT", "send"), ("OUTLOOK_SEND_DRAFT", "send"), ("GMAIL_REPLY_TO_THREAD", "send"),
    ("GMAIL_DELETE_DRAFT", "delete"), ("OUTLOOK_CREATE_DRAFT_REPLY", "draft"), ("GMAIL_UPDATE_DRAFT", "draft"),
    ("GMAIL_GET_DRAFT", None), ("GMAIL_LIST_DRAFTS", None),
])
def test_a_draft_that_is_sent_or_deleted_is_not_a_reversible_draft(tool, action):
    effect = effects.effect_summary(f"connectors__gmail__{tool}", {"to": "ana@example.com"})
    assert (effect.action if effect else None) == action
    if action in ("send", "delete"):
        assert effect.reversible is False


@pytest.mark.parametrize("args, account", [
    ({"draft_id": "d1"}, "me@example.com"),       # no recipients read
    ({"to": "ana@example.com"}, None),            # no account reported yet
])
def test_an_effect_it_cannot_name_offers_no_reusable_grant(args, account):
    tool = "connectors__gmail__GMAIL_SEND_DRAFT"
    if account:
        effects.remember_account(tool, account)
    cards = []
    assert _ask(tool, args, "session", cards) is None
    assert (cards[-1]["allow_session"], cards[-1]["allow_permanent"]) == (False, False)
    # Nothing persisted: the next draft, reply or account is asked again.
    assert _ask(tool, args, "once", cards) is None
    assert len(cards) == 2


def test_the_grant_key_names_the_operation_and_the_account():
    base = effects.Effect(action="send", recipients=("ana@example.com",), account="me@example.com",
                          connector="gmail", operation="GMAIL_SEND_EMAIL")
    others = (replace(base, operation="GMAIL_REPLY_TO_THREAD"), replace(base, connector="outlook"),
              replace(base, account="work@example.com"))
    assert all(other.fingerprint() != base.fingerprint() for other in others)


_TOKEN = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
_EFFECT = {"action": "send", "recipients": [f"ana@example.com {_TOKEN}"], "account": "me\u202e@example.com",
           "reversible": False, "unreadable": ["report.pdf"]}


def test_every_transport_sends_the_same_redacted_effect():
    from gateway.platforms.api_server import _approval_request_event
    from gateway.session_pending_controls import PendingControls
    from tui_gateway.server import _approval_request_payload

    published = []
    events = SimpleNamespace(lock=threading.RLock(),
                             publish=lambda sid, prompt, event_type: published.append((event_type, prompt)))
    PendingControls(events).register("s1", object(), 1, {"request_id": "r1", "command": "c", "description": "d",
                                                         "effect": dict(_EFFECT)})
    canonical = published[-1][1]["effect"]
    tui = _approval_request_payload({"command": "c", "effect": dict(_EFFECT)})["effect"]
    api = _approval_request_event("run1", {"command": "c", "effect": dict(_EFFECT)})["effect"]

    assert canonical == tui == api == effects.redact_effect(_EFFECT)
    assert _TOKEN not in canonical["recipients"][0] and "\u202e" not in canonical["account"]
    assert canonical["unreadable"] == ["report.pdf"] and canonical["action"] == "send"
