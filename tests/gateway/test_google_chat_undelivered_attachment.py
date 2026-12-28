"""A Google Chat file the bot cannot download reaches the agent as a note, never as an empty turn."""

import pytest

from tests.gateway.test_google_chat import _base_config, _make_chat_envelope
from plugins.platforms.google_chat.adapter import GoogleChatAdapter


@pytest.mark.asyncio
@pytest.mark.parametrize("content_type, ask", [
    ("image/png", "upload the file into the chat"),
    ("application/vnd.google-apps.document", "export it"),
])
async def test_drive_picker_share_tells_the_agent_why_no_file_arrived(content_type, ask):
    """nanoclaw#4176: a Drive-picker share carries only a Drive id the bot cannot download; the
    agent must learn why instead of receiving an empty turn."""
    att = {"source": "DRIVE_FILE", "contentType": content_type, "contentName": "Q3 plan",
           "name": "spaces/S/messages/M/attachments/A", "driveDataRef": {"driveFileId": "1abc"}}
    adapter = GoogleChatAdapter(_base_config())
    adapter.set_authorization_check(lambda *args, **kwargs: True)
    env = _make_chat_envelope(text="", attachments=[att])
    event = await adapter._build_message_event(env["chat"]["messagePayload"]["message"], env)
    assert event.media_urls == []
    assert 'Google Drive file "Q3 plan"' in event.text and ask in event.text
