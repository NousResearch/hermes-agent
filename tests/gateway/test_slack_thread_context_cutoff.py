"""Slack may return two mentions together. Each turn needs its own prior messages."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.gateway import test_slack_ignore_other_user_mentions as slack

thread_adapter = slack.adapter
_redirect_cache = slack._redirect_cache
ROOT = "1700000000.000001"
BEFORE = "1700000000.000002"
ASK = "1700000000.000003"
AFTER = "1700000000.000004"
FIRST = "Who owns the release?"
SECOND = "When does it ship?"


def _mention(text, ts):
    return slack._event(f"<@{slack.BOT_USER_ID}> {text}", ts, ROOT)


@pytest.fixture
def thread(thread_adapter):
    a = thread_adapter
    a._resolve_user_name = AsyncMock(return_value="Teammate")
    a._has_active_session_for_thread = MagicMock(return_value=False)
    a._app.client.conversations_replies.return_value = {"messages": [
        {"user": "U_HUMAN", "ts": ROOT, "text": "Project notes"},
        {"user": "U_HUMAN", "ts": BEFORE, "text": "Release approved"},
        _mention(FIRST, ASK),
        _mention(SECOND, AFTER),
    ]}
    return a


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True])
async def test_two_mentions_get_distinct_history_from_one_snapshot(thread, reverse):
    # Two events arrive before a session exists. Slack already returns both replies.
    events = [_mention(FIRST, ASK), _mention(SECOND, AFTER)]
    for event in reversed(events) if reverse else events:
        await thread._handle_slack_message(event)
    first, second = [call.args[0] for call in thread.handle_message.await_args_list]
    if reverse:
        first, second = second, first
    assert (first.text, second.text) == (FIRST, SECOND)
    assert "Release approved" in first.channel_context and "Release approved" in second.channel_context
    assert FIRST not in first.channel_context and SECOND not in first.channel_context
    assert FIRST in second.channel_context and SECOND not in second.channel_context
    thread._app.client.conversations_replies.assert_awaited_once()


@pytest.mark.asyncio
async def test_active_mention_only_sees_the_gap_between_watermark_and_trigger(thread):
    thread._has_active_session_for_thread.return_value = True
    thread._get_thread_watermark = AsyncMock(return_value=ROOT)
    thread._set_thread_watermark = AsyncMock(return_value=True)
    await thread._handle_slack_message(_mention(FIRST, ASK))
    event = thread.handle_message.await_args.args[0]
    assert event.text == FIRST
    assert "Release approved" in event.channel_context
    assert "Project notes" not in event.channel_context
    assert FIRST not in event.channel_context and SECOND not in event.channel_context


@pytest.mark.asyncio
async def test_wake_probe_cache_excludes_the_trigger_and_later_replies(thread):
    await thread._bot_authored_thread_root(slack.CHANNEL_ID, ROOT)
    await thread._handle_slack_message(_mention(FIRST, ASK))
    history = thread.handle_message.await_args.args[0].channel_context
    assert "Release approved" in history
    assert FIRST not in history and SECOND not in history
    thread._app.client.conversations_replies.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_later_reply_that_never_mentions_the_bot_reaches_the_next_mention_once(thread):
    # The cutoff drops nothing: the note stays in the thread, so the next mention's refresh delivers it.
    aside, later = "1700000000.000005", "1700000000.000006"
    thread._app.client.conversations_replies.return_value = {"messages": [
        {"user": "U_HUMAN", "ts": ROOT, "text": "Project notes"},
        _mention(FIRST, ASK),
        {"user": "U_HUMAN", "ts": aside, "text": "Ship date moved to Friday"},
        _mention(SECOND, later),
    ]}
    marks = {}
    thread._get_thread_watermark = AsyncMock(side_effect=lambda **kw: marks.get("ts", ""))
    thread._set_thread_watermark = AsyncMock(side_effect=lambda watermark_ts, **kw: marks.update(ts=watermark_ts) or True)
    await thread._handle_slack_message(_mention(FIRST, ASK))
    thread._has_active_session_for_thread.return_value = True
    await thread._handle_slack_message(_mention(SECOND, later))
    first, second = [call.args[0].channel_context or "" for call in thread.handle_message.await_args_list]
    assert (first.count("Ship date moved to Friday"), second.count("Ship date moved to Friday")) == (0, 1)
