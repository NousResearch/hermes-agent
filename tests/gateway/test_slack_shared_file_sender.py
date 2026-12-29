"""A ``file_shared`` event is attributed to the user who shared the file, never to its owner.

The ``file_shared`` fallback turns a video share that never arrived as a message into a
synthetic message. ``files.info`` names the file's owner, which is whoever uploaded it, not
whoever shared it into this conversation. An event without its own ``user_id`` must therefore
reach the gateway without a user ID, so the ``SLACK_ALLOWED_USERS`` check is made for nobody
rather than for the owner.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import plugins.platforms.slack.adapter as slack_adapter
from gateway.config import PlatformConfig
from plugins.platforms.slack.adapter import SlackAdapter


@pytest.fixture(autouse=True)
def _isolate_slack_env(monkeypatch):
    for var in ("SLACK_ALLOW_BOTS", "SLACK_ALLOW_ALL_USERS", "GATEWAY_ALLOW_ALL_USERS", "GATEWAY_ALLOWED_USERS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("SLACK_ALLOWED_USERS", "U_OWNER,U_SHARER")
    monkeypatch.setattr(slack_adapter.asyncio, "sleep", AsyncMock())


@pytest.fixture()
def adapter():
    a = SlackAdapter(PlatformConfig(enabled=True, token="tok-TEST"))
    a._app = MagicMock()
    a._app.client = AsyncMock()
    a._app.client.users_info = AsyncMock(
        return_value={"user": {"is_bot": False, "team_id": "T_TEAM", "profile": {"display_name": "Person"}}})
    a._app.client.conversations_replies = AsyncMock(return_value={"messages": []})
    a._app.client.files_info = AsyncMock(return_value={
        "ok": True, "file": {"id": "F_CLIP", "mimetype": "video/mp4", "name": "clip.mp4", "user": "U_OWNER"}})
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


def _file_shared(**extra):
    event = {"type": "file_shared", "channel_id": "D_ROOM", "file_id": "F_CLIP", "event_ts": "171.333"}
    event.update(extra)
    return event


@pytest.mark.asyncio
async def test_share_without_a_user_is_not_attributed_to_the_file_owner(adapter):
    await adapter._handle_slack_file_shared(_file_shared(), {"team_id": "T_TEAM"})

    adapter.handle_message.assert_awaited_once()
    source = adapter.handle_message.call_args.args[0].source
    assert source.user_id is None
    assert _bare_runner()._is_user_authorized(source) is False


@pytest.mark.asyncio
async def test_share_keeps_the_user_named_by_the_event(adapter):
    await adapter._handle_slack_file_shared(_file_shared(user_id="U_SHARER"), {"team_id": "T_TEAM"})

    adapter.handle_message.assert_awaited_once()
    source = adapter.handle_message.call_args.args[0].source
    assert source.user_id == "U_SHARER"
    assert _bare_runner()._is_user_authorized(source) is True
