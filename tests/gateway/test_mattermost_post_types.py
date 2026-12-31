"""Mattermost posts with a ``type``: a person's link-preview post is delivered, notices and alert cards are not."""
import json
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig

URL = "https://example.com/article"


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
    from plugins.platforms.mattermost.adapter import MattermostAdapter
    adapter = MattermostAdapter(PlatformConfig(enabled=True, token="t", extra={"url": "https://mm.example.com"}))
    adapter._bot_user_id, adapter._bot_username = "bot_user_id", "hermes-bot"
    adapter.handle_message = AsyncMock()
    post = {"id": "p1", "user_id": "user_123", "channel_id": "dm", "message": message, "type": post_type, "props": props}
    await adapter._handle_ws_event(
        {"event": "posted", "data": {"post": json.dumps(post), "channel_type": "D", "sender_name": "@alice"}})
    assert adapter.handle_message.called is delivered
