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


def _private_billing_stub(monkeypatch, tmp_path, chat_type, *, admin=True, shared=False,
                          config_text="privacy:\n  private_account_usage: true\n", user_id="u1",
                          platform_extra=None):
    """Gateway stub whose profile config.yaml (a real file under *tmp_path*) holds *config_text*;
    records every account fetch. *platform_extra* resolves the real slash-access policy from that
    Telegram ``extra`` block instead of the *admin* stub."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from gateway.config import GatewayConfig, Platform, PlatformConfig

    stub = _make_gateway_stub()
    stub._profile_scope_for_source = lambda source: nullcontext()
    (tmp_path / "config.yaml").write_text(config_text, encoding="utf-8")
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    if platform_extra is None:
        policy = SimpleNamespace(enabled=not admin, is_admin=lambda uid: admin)
        monkeypatch.setattr("gateway.slash_commands_status.policy_for_runner_source", lambda r, s: policy)
    else:
        stub.config = GatewayConfig(platforms={
            Platform.TELEGRAM: PlatformConfig(enabled=True, token="***", extra=platform_extra)})
    fetched = []
    monkeypatch.setattr("agent.account_usage_nous.build_credits_view",
                        lambda **_kw: fetched.append("credits") or _VIEW)
    monkeypatch.setattr("agent.subscription_view.build_subscription_state",
                        lambda: fetched.append("plan") or SubscriptionState(
                            logged_in=True, org_id="org_me", role="OWNER", portal_url=_PORTAL))
    event = _Event
    source = SimpleNamespace(platform=Platform.SLACK if shared else Platform.TELEGRAM, chat_type=chat_type,
                             chat_id="-100", user_id=user_id, shared_session=shared)

    def reply(handler, args=""):
        ev = event(args)
        ev.source = source
        return asyncio.run(getattr(stub, handler)(ev))
    return reply, fetched


@pytest.mark.parametrize("handler,args,command", [
    ("_handle_billing_command", "", "/topup"), ("_handle_billing_command", "topup", "/topup"),
    ("_handle_billing_command", "upgrade", "/billing upgrade"), ("_handle_topup_command", "", "/topup"),
], ids=["billing", "billing-topup", "billing-upgrade", "topup"])
@pytest.mark.parametrize("chat_type,admin,shared", [("group", True, False), ("dm", False, False), ("dm", True, True)],
                         ids=["group", "non-owner-dm", "slack-group-dm"])
def test_private_account_usage_withholds_billing_outside_a_private_owner_chat(monkeypatch, tmp_path, handler, args,
                                                                              command, chat_type, admin, shared):
    """Opted in: each /billing form and /topup in a group, a Slack group DM or a non-owner DM fetches
    no account data and points at the command to send in a direct message instead."""
    reply, fetched = _private_billing_stub(monkeypatch, tmp_path, chat_type, admin=admin, shared=shared)
    text = reply(handler, args)
    assert "direct message" in text and command in text
    assert "$12.34" not in text and "alice@" not in text and "org_me" not in text
    assert fetched == []


def test_private_account_usage_shows_billing_to_the_owner_in_a_private_chat(monkeypatch, tmp_path):
    reply, _ = _private_billing_stub(monkeypatch, tmp_path, "dm")
    assert "$12.34" in reply("_handle_billing_command") and "$12.34" in reply("_handle_topup_command")
    assert "manage-subscription?org_id=org_me" in reply("_handle_billing_command", "upgrade")
    assert "direct message" not in reply("_handle_billing_command", "topup")


def test_private_account_usage_fails_closed_on_an_unreadable_config(monkeypatch, tmp_path):
    """A config.yaml that cannot be read withholds the Nous balance in a group instead of showing it."""
    reply, fetched = _private_billing_stub(monkeypatch, tmp_path, "group", config_text="privacy: [unterminated\n")
    assert "direct message" in reply("_handle_topup_command") and fetched == []


@pytest.mark.parametrize("config_text,withheld", [
    ("privacy:\n  private_account_usage:\n", True), ("privacy: null\n", True), ("privacy: private\n", True),
    ("privacy: {}\n", False), ("model: x\n", False),
], ids=["empty-value", "null-section", "string-section", "empty-mapping", "absent"])
def test_private_account_usage_billing_withholds_on_a_null_or_malformed_setting(monkeypatch, tmp_path,
                                                                                config_text, withheld):
    reply, fetched = _private_billing_stub(monkeypatch, tmp_path, "group", config_text=config_text)
    text = reply("_handle_billing_command")
    assert ("direct message" in text) == withheld and ("$12.34" in text) == (not withheld)
    assert bool(fetched) == (not withheld)


_OWNER, _MEMBER = "111", "999"


@pytest.mark.parametrize("platform_extra,chat_type,user_id,shown", [
    ({}, "dm", _OWNER, True), ({}, "dm", _MEMBER, True), ({}, "group", _OWNER, False),
    ({"allow_admin_from": [_OWNER]}, "dm", _OWNER, True), ({"allow_admin_from": [_OWNER]}, "dm", _MEMBER, False),
    ({"allow_admin_from": [_OWNER], "group_allow_admin_from": [_OWNER]}, "group", _OWNER, False),
], ids=["ungated-owner-dm", "ungated-member-dm", "ungated-group",
        "gated-owner-dm", "gated-member-dm", "gated-group"])
def test_private_account_usage_billing_follows_the_real_slash_access_policy(monkeypatch, tmp_path, platform_extra,
                                                                           chat_type, user_id, shown):
    """/topup's owner is whoever the platform's real slash policy makes admin; a group never sees the balance."""
    reply, fetched = _private_billing_stub(monkeypatch, tmp_path, chat_type, user_id=user_id,
                                           platform_extra=platform_extra)
    text = reply("_handle_topup_command")
    assert ("$12.34" in text) is shown and ("direct message" in text) is not shown
    assert bool(fetched) is shown


def test_billing_withheld_reply_without_a_source_returns_the_pointer(monkeypatch, tmp_path):
    """An event with no source is not a private owner chat: opted in, it gets the DM pointer."""
    from agent.i18n import t

    _private_billing_stub(monkeypatch, tmp_path, "dm")
    stub = _make_gateway_stub()
    event = _Event("")
    event.source = None
    assert asyncio.run(stub._billing_withheld_reply(event, "/topup")) == t("gateway.usage.private_only",
                                                                           command="/topup")
