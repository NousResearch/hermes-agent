"""A Google Chat file the bot cannot download reaches the agent as a note, never as words the user typed."""

import pytest

from gateway.platforms.event import MessageType
from plugins.platforms.google_chat.adapter import GoogleChatAdapter
from tests.gateway.test_google_chat import _base_config, _make_chat_envelope

PDF = {"source": "UPLOADED_CONTENT", "contentType": "application/pdf", "contentName": "report.pdf",
       "name": "spaces/S/messages/M/attachments/B", "attachmentDataRef": {"resourceName": "r"}}


def _drive_share(content_type="image/png"):
    return {"source": "DRIVE_FILE", "contentType": content_type, "contentName": "Q3 plan",
            "name": "spaces/S/messages/M/attachments/A", "driveDataRef": {"driveFileId": "1abc"}}


async def _event(text, attachments, monkeypatch, **envelope):
    adapter = GoogleChatAdapter(_base_config())
    adapter.set_authorization_check(lambda *args, **kwargs: True)
    real = adapter._download_attachment

    async def download(att):
        return ("/cache/report.pdf", "application/pdf") if att is PDF else await real(att)

    monkeypatch.setattr(adapter, "_download_attachment", download)
    env = _make_chat_envelope(text=text, attachments=attachments, **envelope)
    return await adapter._build_message_event(env["chat"]["messagePayload"]["message"], env)


@pytest.mark.asyncio
@pytest.mark.parametrize("content_type, ask", [
    ("image/png", "upload the file into the chat"),
    ("application/vnd.google-apps.document", "export it"),
])
async def test_drive_picker_share_tells_the_agent_why_no_file_arrived(content_type, ask, monkeypatch):
    """nanoclaw#4176: a Drive-picker share carries only a Drive id the bot cannot download; the
    agent must learn why instead of receiving an empty turn."""
    event = await _event("", [_drive_share(content_type)], monkeypatch)
    assert event.media_urls == [] and event.text == ""
    assert 'Google Drive file "Q3 plan"' in event.attachment_note and ask in event.attachment_note


@pytest.mark.asyncio
@pytest.mark.parametrize("order", [1, -1])
async def test_a_failed_file_does_not_change_how_the_one_that_arrived_is_handled(order, monkeypatch):
    """Typed ``TEXT``, the busy text queue would keep the words and drop the PDF."""
    event = await _event("", [_drive_share(), PDF][::order], monkeypatch)
    assert (event.message_type, event.text, event.media_urls) == (MessageType.DOCUMENT, "", ["/cache/report.pdf"])
    assert "Q3 plan" in event.attachment_note


@pytest.mark.asyncio
@pytest.mark.parametrize("text, slash, args", [
    ("/title Q3", None, "Q3"), ("Q3", {"commandId": "7"}, "Q3"), ("/setup-files start", None, "start"),
])
async def test_a_command_gets_only_the_arguments_the_user_typed(text, slash, args, monkeypatch):
    event = await _event(text, [_drive_share()], monkeypatch, slash_command=slash)
    assert event.get_command_args() == args
