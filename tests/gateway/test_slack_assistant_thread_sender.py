"""Slack Assistant thread metadata never stands in for a message's own sender.

Lifecycle events (``assistant_thread_started``) remember which user opened an
assistant thread, so later messages can recover the channel, team and thread.
The sender of a later message is a property of that message alone: one that
arrives without a ``user`` must reach the gateway without a user ID, so the
``SLACK_ALLOWED_USERS`` check is made for nobody rather than for the user who
opened the thread.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.slack.adapter import SlackAdapter


@pytest.fixture(autouse=True)
def _isolate_slack_env(monkeypatch):
    for var in (
        "SLACK_ALLOW_BOTS",
        "SLACK_ALLOW_ALL_USERS",
        "GATEWAY_ALLOW_ALL_USERS",
        "GATEWAY_ALLOWED_USERS",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("SLACK_ALLOWED_USERS", "U_OPENER,U_SENDER")


@pytest.fixture()
def adapter():
    a = SlackAdapter(PlatformConfig(enabled=True, token="tok-TEST"))
    a._app = MagicMock()
    a._app.client = AsyncMock()
    a._app.client.users_info = AsyncMock(
        return_value={"user": {"is_bot": False, "profile": {"display_name": "Person"}}})
    a._app.client.conversations_replies = AsyncMock(return_value={"messages": []})
    a._bot_user_id = "U_BOT"
    a._team_bot_user_ids = {"T_TEAM": "U_BOT"}
    a._running = True
    a.handle_message = AsyncMock()
    store = MagicMock()
    store.get_or_create_session = MagicMock()
    a.set_session_store(store)
    return a


def _bare_runner():
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.pairing_store = SimpleNamespace(is_approved=lambda *_a, **_kw: False)
    return runner


async def _open_thread(adapter):
    await adapter._handle_assistant_thread_lifecycle_event({
        "type": "assistant_thread_started",
        "team_id": "T_TEAM",
        "assistant_thread": {
            "channel_id": "D123", "thread_ts": "171.000", "user_id": "U_OPENER"},
    })


def _thread_message(**extra):
    event = {
        "type": "message", "text": "hello", "channel": "D123", "channel_type": "im",
        "thread_ts": "171.000", "ts": "171.222", "team": "T_TEAM",
        "client_msg_id": "m-1"}
    event.update(extra)
    return event


@pytest.mark.asyncio
async def test_senderless_message_is_not_attributed_to_thread_opener(adapter):
    await _open_thread(adapter)

    await adapter._handle_slack_message(_thread_message())

    adapter.handle_message.assert_awaited_once()
    source = adapter.handle_message.call_args.args[0].source
    assert source.user_id != "U_OPENER"
    assert _bare_runner()._is_user_authorized(source) is False


@pytest.mark.asyncio
async def test_message_keeps_its_own_sender_in_an_opened_thread(adapter):
    await _open_thread(adapter)

    await adapter._handle_slack_message(_thread_message(user="U_SENDER"))

    source = adapter.handle_message.call_args.args[0].source
    assert source.user_id == "U_SENDER"
    assert source.thread_id == "171.000"
    assert _bare_runner()._is_user_authorized(source) is True
