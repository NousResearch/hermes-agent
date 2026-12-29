"""``slack.unmentioned_reactions``: every message the bot takes on shows the in-progress reaction.

The flag never decides *whether* a message is processed, so each case states both: what reaches the
agent, and which message carries :eyes: then :white_check_mark:. Driven through the real
``_handle_slack_message`` and the processing hooks, so admission, tracking and the Slack calls are
covered together.
"""
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.event import ProcessingOutcome
from plugins.platforms.slack import adapter as slack_mod

BOT_USER_ID = "U_BOT"
CHANNEL_ID = "C0001"
FOLLOWED = "1700000000.000010"
UNRELATED = "1700000000.000020"
ON = {"unmentioned_reactions": True}
FREE = {"free_response_channels": f"{CHANNEL_ID},G0001"}


@pytest.fixture()
def adapter():
    built = slack_mod.SlackAdapter(PlatformConfig(enabled=True, token="***"))
    built._app = MagicMock()
    built._app.client = AsyncMock()
    built._bot_user_id = BOT_USER_ID
    built._running = True
    built.handle_message = AsyncMock()
    return built


def _message(text, ts, **extra):
    return {"channel": CHANNEL_ID, "channel_type": "channel", "user": "U_HUMAN", "text": text, "ts": ts, **extra}


async def _run(adapter, extra, event):
    """``(processed, [(emoji, ts), ...])`` for one inbound event and its whole turn."""
    adapter.config.extra.update(extra)
    adapter._mentioned_threads.add(FOLLOWED)
    react = AsyncMock(return_value=True)
    with patch.object(adapter, "_resolve_user_name", new=AsyncMock(return_value="human")), \
            patch.object(adapter, "_fetch_thread_context", new=AsyncMock(return_value=None)), \
            patch.object(adapter, "_fetch_thread_parent_text", new=AsyncMock(return_value="")), \
            patch.object(adapter, "_has_active_session_for_thread", return_value=False), \
            patch.object(adapter, "_react", new=react):
        await adapter._handle_slack_message(event)
        if not adapter.handle_message.await_count:
            return False, []
        turn = adapter.handle_message.await_args.args[0]
        await adapter.on_processing_start(turn)
        await adapter.on_processing_complete(turn, ProcessingOutcome.SUCCESS)
    return True, [(c.args[2], c.args[1]) for c in react.await_args_list if not c.kwargs["remove"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("extra, event, processed, reacts", [
    ({}, _message("done?", "1.1", thread_ts=FOLLOWED), True, False),
    (FREE, _message("side chatter", "1.2"), True, False),
    (ON, _message("done?", "1.3", thread_ts=FOLLOWED), True, True),
    (ON | FREE, _message("any idea?", "1.4"), True, True),
    (ON | FREE, _message("any idea?", "1.5", thread_ts=UNRELATED), True, True),
    (ON, _message("chatter", "1.6"), False, False),
    (ON, _message("chatter", "1.7", thread_ts=UNRELATED), False, False),
    (ON | FREE | {"thread_require_mention": True}, _message("chatter", "1.8", thread_ts=UNRELATED), False, False),
    (ON | FREE | {"reactions": False}, _message("any idea?", "1.9"), True, False),
    (ON, _message("reaction:added:eyes", "1.10", thread_ts=FOLLOWED, _hermes_force_process=True), True, False),
    ({}, _message("reaction:added:eyes", "1.11", channel="D0001", channel_type="im", thread_ts=FOLLOWED,
                  _hermes_force_process=True), True, False),
    (ON | FREE, _message("any idea?", "1.12", channel="G0001", channel_type="mpim"), True, False),
    (ON, _message("done?", "1.13", channel="G0001", channel_type="mpim", thread_ts=FOLLOWED), True, False),
    ({}, _message(f"<@{BOT_USER_ID}> hi", "1.14", channel="G0001", channel_type="mpim"), True, True),
    ({}, _message(f"<@{BOT_USER_ID}> hi", "1.15"), True, True),
    ({}, _message("hi", "1.16", channel="D0001", channel_type="im"), True, True),
], ids=["off-thread-followup", "off-free-channel", "thread-followup", "free-channel-top-level",
        "free-channel-unrelated-thread", "ignored-top-level", "ignored-unrelated-thread",
        "ignored-thread-require-mention", "reactions-disabled", "reaction-trigger", "reaction-trigger-in-dm",
        "group-dm-free", "group-dm-thread-followup", "group-dm-mention", "mention", "dm"])
async def test_reaction_follows_what_the_bot_processes(adapter, extra, event, processed, reacts):
    expected = [("eyes", event["ts"]), ("white_check_mark", event["ts"])] if reacts else []
    assert await _run(adapter, extra, event) == (processed, expected)


def test_config_yaml_key_reaches_the_adapter(monkeypatch):
    monkeypatch.delenv("SLACK_UNMENTIONED_REACTIONS", raising=False)
    assert slack_mod.SlackAdapter(PlatformConfig(extra={}))._slack_unmentioned_reactions() is False
    seeded = slack_mod._apply_yaml_config({}, {"unmentioned_reactions": True})
    assert seeded["unmentioned_reactions"] is True
    assert os.environ["SLACK_UNMENTIONED_REACTIONS"] == "true"
    assert slack_mod.SlackAdapter(PlatformConfig(extra={}))._slack_unmentioned_reactions() is True
