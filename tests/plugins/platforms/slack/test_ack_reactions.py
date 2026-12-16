"""Slack ack reactions: the processing-start emoji, its configuration, and sender gating.

``on_processing_start`` adds an ack emoji (default ``eyes``) to every processed DM/mention
and ``on_processing_complete`` swaps it for a success/failure emoji. The emoji is
configurable per profile (``extra.ack_reaction`` / ``SLACK_ACK_REACTION``) and the ack can
be narrowed to specific senders (``extra.ack_reaction_users`` / ``SLACK_ACK_REACTION_USERS``),
e.g. the owner only. Reaction API failures must never break message flow.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType, ProcessingOutcome
from gateway.session import SessionSource
from plugins.platforms.slack.adapter import SlackAdapter

OWNER_ID = "U037HRB1T9S"
OTHER_ID = "U_OTHER"
TS = "1700000000.000001"


def _adapter(extra=None):
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="***", extra=extra or {}))
    adapter._app = MagicMock()
    adapter._app.client = AsyncMock()
    return adapter


def _event(user_id=OWNER_ID, message_id=TS, chat_id="C1", scope_id="T1"):
    source = SessionSource(
        platform=Platform.SLACK, chat_id=chat_id, chat_type="channel",
        user_id=user_id, scope_id=scope_id)
    return MessageEvent(
        text="hi", message_type=MessageType.TEXT, user_id=user_id,
        source=source, message_id=message_id)


def _track(adapter, event):
    """Mark the message as reaction-tracked, as ``_handle_slack_message_impl`` does."""
    marker = adapter._workspace_message_marker(
        str(event.source.scope_id or ""), event.message_id)
    adapter._reacting_message_ids.add(marker)


# ----- ack emoji configuration -----


def test_default_ack_reaction_is_eyes():
    adapter = _adapter()
    assert adapter._ack_reaction_name() == "eyes"


def test_ack_reaction_extra_override_strips_colons():
    adapter = _adapter(extra={"ack_reaction": ":hourglass:"})
    assert adapter._ack_reaction_name() == "hourglass"


def test_ack_reaction_blank_override_falls_back_to_eyes():
    adapter = _adapter(extra={"ack_reaction": "  "})
    assert adapter._ack_reaction_name() == "eyes"


def test_ack_reaction_env_override():
    adapter = _adapter()
    with patch("gateway.platforms._shared.get_scoped_secret",
               return_value="lady_beetle"):
        assert adapter._ack_reaction_name() == "lady_beetle"


# ----- ack sender gate -----


def test_ack_reaction_users_yaml_list():
    adapter = _adapter(extra={"ack_reaction_users": [OWNER_ID, OTHER_ID]})
    assert adapter._ack_reaction_users() == {OWNER_ID, OTHER_ID}


def test_ack_reaction_users_csv_string():
    adapter = _adapter(extra={"ack_reaction_users": f"{OWNER_ID}, {OTHER_ID}"})
    assert adapter._ack_reaction_users() == {OWNER_ID, OTHER_ID}


def test_ack_reaction_users_unset_means_no_sender_restriction():
    adapter = _adapter()
    assert adapter._ack_reaction_users() == set()
    assert adapter._ack_reaction_wanted(OWNER_ID)
    assert adapter._ack_reaction_wanted(OTHER_ID)


def test_ack_reaction_wanted_owner_only():
    adapter = _adapter(extra={"ack_reaction_users": [OWNER_ID]})
    assert adapter._ack_reaction_wanted(OWNER_ID)
    assert not adapter._ack_reaction_wanted(OTHER_ID)
    assert not adapter._ack_reaction_wanted("")


# ----- processing lifecycle -----


@pytest.mark.asyncio
async def test_processing_start_reacts_with_default_emoji():
    adapter = _adapter()
    event = _event()
    _track(adapter, event)
    await adapter.on_processing_start(event)
    adapter._app.client.reactions_add.assert_awaited_once_with(
        channel="C1", timestamp=TS, name="eyes")


@pytest.mark.asyncio
async def test_processing_start_reacts_with_configured_emoji():
    adapter = _adapter(extra={"ack_reaction": ":hourglass:"})
    event = _event()
    _track(adapter, event)
    await adapter.on_processing_start(event)
    adapter._app.client.reactions_add.assert_awaited_once_with(
        channel="C1", timestamp=TS, name="hourglass")


@pytest.mark.asyncio
async def test_processing_start_skips_untracked_message():
    adapter = _adapter()
    await adapter.on_processing_start(_event())
    adapter._app.client.reactions_add.assert_not_awaited()


@pytest.mark.asyncio
async def test_processing_complete_swaps_ack_for_outcome_emoji():
    adapter = _adapter(extra={"ack_reaction": ":hourglass:"})
    event = _event()
    _track(adapter, event)
    await adapter.on_processing_complete(event, ProcessingOutcome.SUCCESS)
    adapter._app.client.reactions_remove.assert_awaited_once_with(
        channel="C1", timestamp=TS, name="hourglass")
    adapter._app.client.reactions_add.assert_awaited_once_with(
        channel="C1", timestamp=TS, name="white_check_mark")


@pytest.mark.asyncio
async def test_processing_complete_failure_adds_x():
    adapter = _adapter()
    event = _event()
    _track(adapter, event)
    await adapter.on_processing_complete(event, ProcessingOutcome.FAILURE)
    adapter._app.client.reactions_remove.assert_awaited_once_with(
        channel="C1", timestamp=TS, name="eyes")
    adapter._app.client.reactions_add.assert_awaited_once_with(
        channel="C1", timestamp=TS, name="x")


@pytest.mark.asyncio
async def test_processing_complete_is_idempotent_per_message():
    adapter = _adapter()
    event = _event()
    _track(adapter, event)
    await adapter.on_processing_complete(event, ProcessingOutcome.SUCCESS)
    # A retry/redelivery runs against an already-discarded marker: no second swap.
    await adapter.on_processing_complete(event, ProcessingOutcome.SUCCESS)
    adapter._app.client.reactions_remove.assert_awaited_once()
    adapter._app.client.reactions_add.assert_awaited_once()


@pytest.mark.asyncio
async def test_reaction_failure_never_breaks_processing():
    adapter = _adapter()
    adapter._app.client.reactions_add = AsyncMock(
        side_effect=RuntimeError("already_reacted"))
    event = _event()
    _track(adapter, event)
    await adapter.on_processing_start(event)  # must not raise
