"""``/billing`` in a chat: bare and ``topup`` answer exactly what ``/topup`` answers; an unknown word gets the usage."""

import asyncio
from unittest.mock import patch

import pytest

from agent.account_usage_nous import CreditsView
from agent.subscription_view import SubscriptionState
from tests.agent.test_credits_view import _make_gateway_stub


class _Event:
    def __init__(self, args: str):
        self._args = args

    def get_command_args(self) -> str:
        return self._args


_VIEW = CreditsView(logged_in=True, balance_lines=("Balance: $12.34",), identity_line="alice@example.test",
                    topup_url="https://portal.example.test/billing?topup=open")


def _reply(handler: str, args: str = "") -> str:
    stub = _make_gateway_stub()
    with patch("agent.account_usage_nous.build_credits_view", return_value=_VIEW):
        return asyncio.run(getattr(stub, handler)(_Event(args)))


def test_billing_and_billing_topup_answer_what_topup_answers():
    topup = _reply("_handle_topup_command")
    assert "$12.34" in topup
    assert _reply("_handle_billing_command") == topup
    assert _reply("_handle_billing_command", "topup") == topup


def test_billing_unknown_subcommand_names_the_subcommands():
    reply = _reply("_handle_billing_command", "nonsense")
    assert "/billing" in reply and "topup" in reply and "upgrade" in reply


def _upgrade_reply(state: SubscriptionState) -> str:
    stub = _make_gateway_stub()
    with patch("agent.subscription_view.build_subscription_state", return_value=state):
        return asyncio.run(stub._handle_billing_command(_Event("upgrade")))


_PORTAL = "https://portal.example.test"


def test_billing_upgrade_reports_a_portal_outage_not_a_logout():
    from hermes_cli.nous_billing import BillingLookupFailure

    outage = _upgrade_reply(SubscriptionState(logged_in=False, error="HTTP 503", failure=BillingLookupFailure.RETRYABLE))
    logged_out = _upgrade_reply(SubscriptionState(logged_in=False))
    assert outage != logged_out
    assert "Nous Portal" not in outage and "billing service" in outage
    assert "Not logged into Nous Portal" in logged_out


def test_billing_upgrade_gives_a_team_member_no_personal_plan_link():
    team = _upgrade_reply(SubscriptionState(logged_in=True, context="team", org_name="Acme Eng", org_id="org_eng",
                                            role="MEMBER", portal_url=_PORTAL))
    assert "Acme Eng" in team and "manage-subscription" not in team and "Change your plan" not in team
    assert "terminal" not in team  # a chat is not a terminal
    personal = _upgrade_reply(SubscriptionState(logged_in=True, org_id="org_me", role="OWNER", portal_url=_PORTAL))
    assert "Change your plan" in personal and "manage-subscription?org_id=org_me" in personal


def _private_billing_stub(monkeypatch, chat_type, *, admin=True):
    """Gateway stub with ``privacy.private_account_usage: true``; records every account fetch."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    stub = _make_gateway_stub()
    stub._profile_scope_for_source = lambda source: nullcontext()
    monkeypatch.setattr("gateway.run._load_gateway_config",
                        lambda config_path=None: {"privacy": {"private_account_usage": True}})
    policy = SimpleNamespace(enabled=not admin, is_admin=lambda uid: admin)
    monkeypatch.setattr("gateway.slash_commands_status.policy_for_runner_source", lambda r, s: policy)
    fetched = []
    monkeypatch.setattr("agent.account_usage_nous.build_credits_view",
                        lambda **_kw: fetched.append("credits") or _VIEW)
    monkeypatch.setattr("agent.subscription_view.build_subscription_state",
                        lambda: fetched.append("plan") or SubscriptionState(
                            logged_in=True, org_id="org_me", role="OWNER", portal_url=_PORTAL))
    event = _Event
    source = SimpleNamespace(platform="telegram", chat_type=chat_type, chat_id="-100", user_id="u1")

    def reply(handler, args=""):
        ev = event(args)
        ev.source = source
        return asyncio.run(getattr(stub, handler)(ev))
    return reply, fetched


@pytest.mark.parametrize("handler,args", [
    ("_handle_billing_command", ""), ("_handle_billing_command", "topup"),
    ("_handle_billing_command", "upgrade"), ("_handle_topup_command", ""),
], ids=["billing", "billing-topup", "billing-upgrade", "topup"])
@pytest.mark.parametrize("chat_type,admin", [("group", True), ("dm", False)], ids=["group", "non-owner-dm"])
def test_private_account_usage_withholds_billing_outside_a_private_owner_chat(monkeypatch, handler, args,
                                                                              chat_type, admin):
    """Opted in: each /billing form and /topup in a group (or a non-owner DM) fetches no account
    data and points at a direct message instead of showing the Nous balance or plan."""
    reply, fetched = _private_billing_stub(monkeypatch, chat_type, admin=admin)
    text = reply(handler, args)
    assert "direct message" in text and "/billing" in text
    assert "$12.34" not in text and "alice@" not in text and "org_me" not in text
    assert fetched == []


def test_private_account_usage_shows_billing_to_the_owner_in_a_private_chat(monkeypatch):
    reply, _ = _private_billing_stub(monkeypatch, "dm")
    assert "$12.34" in reply("_handle_billing_command") and "$12.34" in reply("_handle_topup_command")
    assert "manage-subscription?org_id=org_me" in reply("_handle_billing_command", "upgrade")
    assert "direct message" not in reply("_handle_billing_command", "topup")
