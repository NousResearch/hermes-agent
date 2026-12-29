"""A registered sender check that meets a config outage cannot say who the sender is. Every adapter gate
must then refuse: "unknown" means "no check is wired" to them, and hands the decision to an allow-all flag,
a connect-time list or the runner's check for another profile."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from hermes_cli.config_backend import ConfigBackendUnavailable
from tests.gateway.conftest import _ensure_discord_mock, _ensure_telegram_mock
from tests.gateway.test_slack_approval_buttons import _make_adapter as _slack

_ensure_telegram_mock()
_ensure_discord_mock()

USER = "4242"


def _telegram():
    from plugins.platforms.telegram.adapter import TelegramAdapter

    return TelegramAdapter(PlatformConfig(enabled=True, token="t"))


def _telegram_button(check):
    adapter = _telegram()
    adapter.set_authorization_check(check)
    return adapter._is_callback_user_authorized(USER, chat_id=USER, chat_type="dm")


def _telegram_topic_transfer(check):
    from plugins.platforms.telegram.telegram_topic_transfer import apply_root_dm_topic_transfer

    adapter = _telegram()
    adapter.set_authorization_check(check)
    adapter._topic_transfer_fn = AsyncMock(return_value=None)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id=USER, chat_type="dm", user_id=USER)
    asyncio.run(apply_root_dm_topic_transfer(adapter, MessageEvent(text="hi", source=source)))
    return adapter._topic_transfer_fn.await_count == 1


def _slack_button(check):
    adapter = _slack()
    adapter.set_authorization_check(check)
    return adapter._is_interactive_user_authorized(USER, channel_id="C1")


def _slack_intake(check):
    adapter = _slack()
    adapter.set_authorization_check(check)
    adapter._message_handler = SimpleNamespace(__self__=SimpleNamespace(_is_user_authorized=lambda _source: True))
    return not adapter._early_reject_unauthorized(USER, "C1", False)


def _discord_button(check):
    from plugins.platforms.discord.adapter import DiscordAdapter
    from plugins.platforms.discord.adapter_component_auth import _component_check_auth

    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="t"))
    adapter.set_authorization_check(check)
    click = SimpleNamespace(user=SimpleNamespace(id=int(USER), roles=[]), channel_id=1,
                            guild=SimpleNamespace(id=1), channel=SimpleNamespace(id=1))
    return _component_check_auth(click, {USER}, set(), live_auth=adapter._component_live_auth)


def _signal_reaction(check):
    from plugins.platforms.signal.adapter import SignalAdapter

    adapter = SignalAdapter(PlatformConfig(enabled=True, extra={"http_url": "http://127.0.0.1:1", "account": "+1"}))
    adapter.dm_allow_from = {"*"}
    adapter.set_authorization_check(check)
    source = SessionSource(platform=Platform.SIGNAL, chat_id=USER, chat_type="dm", user_id=USER)
    return adapter._reactions_enabled(MessageEvent(text="hi", source=source))


def _email_open_access(check):
    from plugins.platforms.email.adapter import EmailAdapter

    adapter = EmailAdapter(PlatformConfig(enabled=True, extra={"address": "bot@example.com"}))
    adapter.set_authorization_check(check)
    return adapter._sender_accepted("guest@example.com", {"sender_authenticated": True})


_GATES = {"telegram_button": (_telegram_button, "GATEWAY_ALLOW_ALL_USERS"),
          "telegram_topic_transfer": (_telegram_topic_transfer, None),
          "slack_button": (_slack_button, "SLACK_ALLOW_ALL_USERS"),
          "slack_intake": (_slack_intake, None),
          "discord_button": (_discord_button, None),
          "signal_reaction": (_signal_reaction, None),
          "email_open_access": (_email_open_access, "EMAIL_ALLOW_ALL_USERS")}


@pytest.mark.parametrize("gate", _GATES)
def test_a_gate_refuses_while_its_registered_check_meets_a_config_outage(gate, monkeypatch):
    passes, allow_all = _GATES[gate]
    if allow_all:
        monkeypatch.setenv(allow_all, "true")

    assert passes(MagicMock(return_value=True, spec=["__call__"])) is True
    assert passes(MagicMock(side_effect=ConfigBackendUnavailable("refused"), spec=["__call__"])) is False
