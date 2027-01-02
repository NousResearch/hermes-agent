"""Mattermost posts with a ``type``: a person's link-preview post and voice note are delivered, notices and alert
cards are not."""
import json
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig

URL = "https://example.com/article"


VOICE = "🎤 Voice message (0:08)"
CLIP = ["zoz4nfo41jfbxfn9iqquj1g1jo"]
VOICE_PROPS = {"voice_message": "true", "fileId": CLIP[0], "duration": 8000}


def _adapter():
    from plugins.platforms.mattermost.adapter import MattermostAdapter
    adapter = MattermostAdapter(PlatformConfig(enabled=True, token="t", extra={"url": "https://mm.example.com"}))
    adapter._bot_user_id, adapter._bot_username = "bot_user_id", "hermes-bot"
    adapter.handle_message = AsyncMock()
    return adapter


async def _post(adapter, post, channel_type="D"):
    await adapter._handle_ws_event(
        {"event": "posted", "data": {"post": json.dumps(post), "channel_type": channel_type, "sender_name": "@alice"}})


@pytest.mark.asyncio
@pytest.mark.parametrize(("post_type", "message", "props", "delivered"), [
    ("slack_attachment", URL, {}, True),                          # link-preview card on a person's post
    ("", URL, {}, True),
    ("slack_attachment", "", {}, False),                          # alert card, no text
    ("slack_attachment", "down", {"from_webhook": "true"}, False),  # alert card from a webhook
    ("system_join_channel", "alice joined", {}, False),
    ("custom_calls", "call started", {}, False),                  # plugin notice
])
async def test_only_a_persons_link_preview_passes_the_type_filter(post_type, message, props, delivered):
    adapter = _adapter()
    post = {"id": "p1", "user_id": "user_123", "channel_id": "dm", "message": message, "type": post_type, "props": props}
    await _post(adapter, post)
    assert adapter.handle_message.called is delivered


@pytest.mark.asyncio
@pytest.mark.parametrize(("file_ids", "props", "delivered"), [
    (CLIP, VOICE_PROPS, True),                                    # recorder post with its clip
    ([], VOICE_PROPS, False),                                     # no clip: nothing to transcribe
    (CLIP, {**VOICE_PROPS, "from_webhook": "true"}, False),       # a webhook imitating the recorder
])
async def test_a_persons_voice_note_passes_the_type_filter(file_ids, props, delivered):
    adapter = _adapter()
    post = {"id": "v1", "user_id": "user_123", "channel_id": "dm", "message": VOICE, "type": "custom_voice",
            "props": props, "file_ids": file_ids}
    await _post(adapter, post)
    assert adapter.handle_message.called is delivered


@pytest.mark.asyncio
async def test_voice_note_arrives_as_voice_without_the_placeholder_text():
    from gateway.platforms.event import MessageType
    adapter = _adapter()
    adapter._is_sender_authorized = lambda *a, **k: True
    adapter._download_attachments = AsyncMock(return_value=(["/cache/audio/clip.mp3"], ["audio/mpeg"]))
    post = {"id": "v2", "user_id": "user_123", "channel_id": "dm", "message": VOICE, "type": "custom_voice",
            "props": VOICE_PROPS, "file_ids": CLIP}
    await _post(adapter, post)
    adapter._download_attachments.assert_awaited_once_with(CLIP)
    event = adapter.handle_message.call_args.args[0]
    assert event.text == ""
    assert event.message_type == MessageType.VOICE
    assert event.media_urls == ["/cache/audio/clip.mp3"]


@pytest.mark.asyncio
async def test_voice_note_in_a_mention_gated_channel_is_ignored():
    # A recording cannot carry an @mention, so a channel that requires one skips it like any unmentioned post.
    adapter = _adapter()
    post = {"id": "v3", "user_id": "user_123", "channel_id": "town-square", "message": VOICE,
            "type": "custom_voice", "props": VOICE_PROPS, "file_ids": CLIP}
    await _post(adapter, post, channel_type="O")
    assert not adapter.handle_message.called
