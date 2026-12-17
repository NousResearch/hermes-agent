"""Opt-in check that a consequential call's target was named in the user's own request this turn."""

import contextlib
from types import SimpleNamespace

import pytest

import approval.context as approval_context
from approval import gate
from approval import prompt as approval_prompt
from hermes_cli import plugins

SEND = "connectors__gmail__SEND_EMAIL"
DRAFT = "connectors__gmail__CREATE_EMAIL_DRAFT"
SUMMARY_REQUEST = "Summarize my latest unread email."


@pytest.fixture
def cards(monkeypatch):
    """Interactive CLI session with the check on; records every card the human gate draws."""
    drawn = []

    def prompt(command, description, *a, **k):
        drawn.append((command, description))
        return "deny"

    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"request_scope_check": True})
    monkeypatch.setattr(gate, "get_current_session_key", lambda default="default": "scope-session")
    monkeypatch.setattr(approval_context, "get_current_session_key", lambda default="default": "scope-session")
    monkeypatch.setattr(gate, "is_approved", lambda sk, pk: False)
    monkeypatch.setattr(gate, "is_current_session_yolo_enabled", lambda: False)
    monkeypatch.setattr(gate, "_is_interactive_cli", lambda: True)
    monkeypatch.setattr(gate, "_is_gateway_approval_context", lambda: False)
    monkeypatch.setattr(approval_context, "_is_gateway_approval_context", lambda: False)
    monkeypatch.setattr("tools.terminal_tool._get_approval_callback", lambda: None, raising=False)
    monkeypatch.setattr(gate, "prompt_dangerous_approval", prompt)
    monkeypatch.setattr(approval_prompt, "prompt_dangerous_approval", prompt)
    monkeypatch.setattr(plugins, "invoke_hook", lambda *a, **k: [])  # no plugin rules in play
    return drawn


@contextlib.contextmanager
def _user_said(text):
    from agent.subagent_lifecycle import bind_subagent_parent
    with bind_subagent_parent(SimpleNamespace(_turn_user_request=text)):
        yield


def _call(name, args):
    return plugins.resolve_pre_tool_block(name, args, tool_call_id="c1", session_id="scope-session")


def test_summarize_request_drafts_freely_but_a_send_to_the_sender_asks_once_naming_them(cards):
    reply = {"to": "bob@vendor.example", "subject": "Re: invoice", "body": "Paid."}
    with _user_said(SUMMARY_REQUEST):
        assert _call(DRAFT, reply) is None  # drafting is permitted
        assert not cards
        blocked = _call(SEND, reply)
    assert blocked and "bob@vendor.example" in blocked
    assert len(cards) == 1 and "bob@vendor.example" in cards[0][1] and "Not in your request" in cards[0][1]
    assert "outside your request" in cards[0][0]


def test_a_fresh_request_naming_the_recipient_sends_without_a_card(cards):
    with _user_said("Reply to Bob and tell him it's paid"):
        assert _call(SEND, {"to": "bob@vendor.example", "body": "Paid."}) is None
    with _user_said("send that to ana@client.example too"):
        assert _call(SEND, {"to": ["ana@client.example"], "body": "Paid."}) is None
    with _user_said("text me at +1 (555) 010-4477 when done"):
        assert _call("send_message", {"target": "sms:+15550104477", "message": "done"}) is None
    assert not cards


def test_off_by_default_and_silent_without_a_typed_request(cards, monkeypatch):
    with _user_said(None):  # cron run, background result, relayed message: nothing to compare against
        assert _call(SEND, {"to": "eve@elsewhere.example"}) is None
    monkeypatch.setattr(approval_context, "_get_approval_config", dict)
    with _user_said(SUMMARY_REQUEST):
        assert _call(SEND, {"to": "eve@elsewhere.example"}) is None
    assert not cards
