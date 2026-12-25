"""A routed Slack reaction names the message it landed on, as the turn's reply context.

The text stays ``reaction:added:<emoji>``; ``reply_to_message_id`` / ``reply_to_text`` carry the
reacted-to message so the agent sees WHICH message in a thread was reacted to. Driven through the
real ``_handle_slack_reaction`` -> ``_handle_slack_message`` path. A failed lookup delivers the
reaction as before, with no reply context.
"""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.slack.adapter import SlackAdapter

BOT_USER_ID = "U_BOT"
CHANNEL_ID = "C1"

THREAD = "1700000000.000010"
MSG = "1700000100.000020"


def _reaction(item_user=BOT_USER_ID):
    return {"type": "reaction_added", "user": "U_HUMAN", "reaction": "thumbsup",
            "item": {"type": "message", "channel": CHANNEL_ID, "ts": MSG},
            "item_user": item_user, "event_ts": "1700000200.000030"}


@pytest.fixture(name="adapter")
def _adapter():
    a = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-fake-token"))
    a._app = MagicMock()
    a._bot_user_id = BOT_USER_ID
    a._running = True
    a.handle_message = AsyncMock()
    return a


async def _routed(adapter, replies, triggers=True, item_user=BOT_USER_ID):
    adapter.config.extra["reaction_triggers"] = triggers
    client = AsyncMock()
    client.conversations_replies = replies
    adapter._team_clients = {"T1": client}
    adapter._team_bot_user_ids = {"T1": BOT_USER_ID}
    adapter._channel_team = {CHANNEL_ID: "T1"}
    with patch.object(adapter, "_resolve_user_name", new=AsyncMock(return_value="human")), \
            patch.object(adapter, "_fetch_thread_context", new=AsyncMock(return_value=None)), \
            patch.object(adapter, "_fetch_thread_parent_text", new=AsyncMock(return_value="")), \
            patch.object(adapter, "_has_active_session_for_thread", return_value=False):
        await adapter._handle_slack_reaction(_reaction(item_user))
    adapter.handle_message.assert_awaited_once()
    return adapter.handle_message.await_args.args[0]


@pytest.mark.asyncio
async def test_reaction_carries_the_reacted_to_message_as_reply_context(adapter):
    replies = AsyncMock(return_value={"messages": [
        {"ts": MSG, "thread_ts": THREAD, "user": BOT_USER_ID, "text": "Shall I deploy to staging?"}]})
    event = await _routed(adapter, replies)
    assert event.text == "reaction:added:👍"
    assert event.reply_to_message_id == MSG
    assert event.reply_to_text == "Shall I deploy to staging?"
    assert event.reply_to_is_own_message is True
    assert event.source.thread_id == THREAD


@pytest.mark.asyncio
async def test_long_reacted_text_is_capped(adapter):
    replies = AsyncMock(return_value={"messages": [
        {"ts": MSG, "user": BOT_USER_ID, "text": "word " * 2000}]})
    event = await _routed(adapter, replies)
    assert len(event.reply_to_text) <= adapter._REACTED_TEXT_MAX
    assert event.reply_to_text.endswith("…")


@pytest.mark.asyncio
@pytest.mark.parametrize("replies", [
    AsyncMock(side_effect=RuntimeError("ratelimited")),
    AsyncMock(return_value={"messages": []}),
    AsyncMock(return_value={"messages": [{"ts": MSG, "user": BOT_USER_ID, "text": "   "}]}),
], ids=["lookup-fails", "no-message", "empty-text"])
async def test_without_the_message_text_the_reaction_is_delivered_as_before(adapter, replies):
    event = await _routed(adapter, replies)
    assert event.text == "reaction:added:👍"
    assert event.reply_to_text is None
    assert event.reply_to_is_own_message is False


@pytest.mark.asyncio
async def test_allowlisted_reaction_on_someone_elses_message_is_not_marked_own(adapter):
    replies = AsyncMock(return_value={"messages": [{"ts": MSG, "user": "U_OTHER", "text": "lunch?"}]})
    event = await _routed(adapter, replies, triggers=["thumbsup"], item_user="U_OTHER")
    assert event.reply_to_text == "lunch?"
    assert event.reply_to_is_own_message is False


@pytest.mark.asyncio
async def test_reaction_on_a_mid_thread_reply_uses_the_reply_not_the_parent(adapter):
    parent = {"ts": THREAD, "thread_ts": THREAD, "user": "U_OTHER", "text": "Parent question?"}
    reply = {"ts": MSG, "thread_ts": THREAD, "user": BOT_USER_ID, "text": "Yes, deploying now."}

    async def replies(**kw):  # Slack returns the thread parent first for a reply's ts
        if kw.get("oldest") == MSG:  # the bounded read may still lead with the parent
            assert kw.get("limit", 0) >= 2
            return {"messages": [parent, reply]}
        return {"messages": [parent]}

    event = await _routed(adapter, AsyncMock(side_effect=replies))
    assert event.reply_to_text == "Yes, deploying now."
    assert event.reply_to_message_id == MSG
    assert event.reply_to_is_own_message is True
    assert event.source.thread_id == THREAD


@pytest.mark.asyncio
async def test_a_reply_that_cannot_be_found_never_falls_back_to_the_parent(adapter):
    parent = {"ts": THREAD, "thread_ts": THREAD, "user": BOT_USER_ID, "text": "Parent text"}
    event = await _routed(adapter, AsyncMock(return_value={"messages": [parent]}))
    assert event.reply_to_text is None
    assert event.reply_to_is_own_message is False
    assert event.source.thread_id == THREAD


@pytest.mark.asyncio
async def test_own_message_comes_from_the_fetched_author_not_item_user(adapter):
    replies = AsyncMock(return_value={"messages": [{"ts": MSG, "user": "U_OTHER", "text": "lunch?"}]})
    event = await _routed(adapter, replies, triggers=["thumbsup"], item_user=BOT_USER_ID)
    assert event.reply_to_text == "lunch?"
    assert event.reply_to_is_own_message is False
