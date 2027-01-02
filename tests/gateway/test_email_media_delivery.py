"""Email media delivery: attachments, real MIME types, single-message replies.

Covers:
- #24922: audio MEDIA files (and image/video files) arrive as attachments instead of the
  base adapter's "native send unavailable" fallback notice.
- #38708: send_message routes email-targeted MEDIA files to the standalone sender, which
  attaches them instead of dropping them with an "omitted" warning.
- #74321: reply text and attachments leave as ONE multipart/mixed email rather than a
  body-only email followed by attachment-only emails.
"""

from __future__ import annotations

import asyncio
import os
from email import message_from_string
from email.mime.multipart import MIMEMultipart
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

EMAIL_ENV = {
    "EMAIL_ADDRESS": "hermes@test.com",
    "EMAIL_PASSWORD": "secret",
    "EMAIL_IMAP_HOST": "imap.test.com",
    "EMAIL_SMTP_HOST": "smtp.test.com",
    "EMAIL_SMTP_PORT": "587",
}


def _make_adapter():
    from gateway.config import PlatformConfig

    with patch.dict(os.environ, EMAIL_ENV, clear=False):
        from plugins.platforms.email.adapter import EmailAdapter

        return EmailAdapter(PlatformConfig(enabled=True))


def _attachment_parts(msg):
    return [part for part in msg.walk()
            if "attachment" in str(part.get("Content-Disposition", ""))]


def _text_body(msg) -> str:
    parts = [part for part in msg.walk() if part.get_content_type() == "text/plain"]
    assert parts, "expected a text/plain body part"
    return parts[0].get_payload(decode=True).decode(parts[0].get_content_charset() or "utf-8")


def _send_via_mock_smtp(coro):
    with patch("smtplib.SMTP") as mock_smtp:
        server = MagicMock()
        mock_smtp.return_value = server
        result = asyncio.run(coro)
    return result, server


def test_send_voice_attaches_audio_file(tmp_path):
    """#24922: send_voice must attach audio instead of posting the base fallback notice."""
    audio = tmp_path / "voice_note.mp3"
    audio.write_bytes(b"ID3 fake mp3 payload")
    adapter = _make_adapter()

    result, server = _send_via_mock_smtp(
        adapter.send_voice("user@test.com", str(audio), "Listen to this", is_voice=True))

    assert result.success
    server.send_message.assert_called_once()
    sent = server.send_message.call_args[0][0]
    assert _text_body(sent) == "Listen to this"
    attachments = _attachment_parts(sent)
    assert len(attachments) == 1
    assert attachments[0].get_filename() == "voice_note.mp3"
    assert attachments[0].get_content_type() == "audio/mpeg"
    assert attachments[0].get_payload(decode=True) == b"ID3 fake mp3 payload"


@pytest.mark.parametrize("method, filename, content_type", [
    ("send_image_file", "poster.png", "image/png"),
    ("send_video", "clip.mp4", "video/mp4"),
])
def test_media_send_methods_attach_local_files(tmp_path, method, filename, content_type):
    path = tmp_path / filename
    path.write_bytes(b"binary payload")
    adapter = _make_adapter()

    result, server = _send_via_mock_smtp(
        getattr(adapter, method)("user@test.com", str(path), "Caption"))

    assert result.success
    server.send_message.assert_called_once()
    sent = server.send_message.call_args[0][0]
    assert _text_body(sent) == "Caption"
    attachments = _attachment_parts(sent)
    assert [part.get_filename() for part in attachments] == [filename]
    assert attachments[0].get_content_type() == content_type


def test_attach_file_uses_real_mime_type_and_rfc2231_filename(tmp_path):
    from plugins.platforms.email.adapter import _attach_file

    path = tmp_path / "report.docx"
    path.write_bytes(b"PK\x03\x04docx bytes")
    msg = MIMEMultipart()
    _attach_file(msg, path, "美股每日行情.docx")

    parsed = message_from_string(msg.as_string())
    attachments = _attachment_parts(parsed)
    assert len(attachments) == 1
    part = attachments[0]
    assert part.get_content_type() == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    assert part.get_filename() == "美股每日行情.docx"
    assert part.get_payload(decode=True) == b"PK\x03\x04docx bytes"


def test_send_with_attachments_sends_one_email_with_body_and_files(tmp_path):
    """#74321: reply body and all files ride in one multipart/mixed email, threaded."""
    image = tmp_path / "poster.png"
    image.write_bytes(b"png bytes")
    document = tmp_path / "report.pdf"
    document.write_bytes(b"%PDF-1.4")
    adapter = _make_adapter()

    result, server = _send_via_mock_smtp(
        adapter.send_with_attachments(
            "user@test.com", "Monthly report", [str(image), str(document)],
            reply_to="<original@test.com>"))

    assert result.success
    server.send_message.assert_called_once()
    sent = server.send_message.call_args[0][0]
    assert sent["In-Reply-To"] == "<original@test.com>"
    assert sent["References"] == "<original@test.com>"
    assert sent.get_content_type() == "multipart/mixed"
    assert _text_body(sent) == "Monthly report"
    attachments = _attachment_parts(sent)
    assert [part.get_filename() for part in attachments] == ["poster.png", "report.pdf"]
    assert [part.get_content_type() for part in attachments] == ["image/png", "application/pdf"]


@patch.dict(os.environ, EMAIL_ENV, clear=False)
def test_standalone_send_attaches_all_media_in_one_email(tmp_path):
    """#38708: the send_message/cron standalone sender must attach MEDIA files, not ignore them."""
    from plugins.platforms.email.adapter import _standalone_send

    image = tmp_path / "poster.png"
    image.write_bytes(b"png bytes")
    report = tmp_path / "report.docx"
    report.write_bytes(b"docx bytes")

    with patch("smtplib.SMTP") as mock_smtp:
        server = MagicMock()
        mock_smtp.return_value = server
        result = asyncio.run(_standalone_send(
            SimpleNamespace(extra={}), "user@test.com", "Report body",
            media_files=[(str(image), False), (str(report), True)]))

    assert result["success"] is True
    assert result["media_delivered"] is True
    server.send_message.assert_called_once()
    sent = server.send_message.call_args[0][0]
    assert sent.get_content_type() == "multipart/mixed"
    assert _text_body(sent) == "Report body"
    attachments = _attachment_parts(sent)
    assert [part.get_filename() for part in attachments] == ["poster.png", "report.docx"]
    assert attachments[0].get_content_type() == "image/png"
    assert attachments[1].get_content_type() == (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document")


@patch.dict(os.environ, EMAIL_ENV, clear=False)
def test_standalone_send_missing_media_fails_without_sending(tmp_path):
    from plugins.platforms.email.adapter import _standalone_send

    with patch("smtplib.SMTP") as mock_smtp:
        result = asyncio.run(_standalone_send(
            SimpleNamespace(extra={}), "user@test.com", "Body",
            media_files=[(str(tmp_path / "missing.pdf"), False)]))

    assert "not found" in result["error"]
    mock_smtp.assert_not_called()


def test_send_message_forwards_media_to_email_standalone_sender(monkeypatch):
    """#38708: email media sends route through the standalone sender with media_files intact."""
    from gateway.config import Platform
    from gateway.outbound.send import _send_to_platform
    from gateway.platform_registry import platform_registry
    from hermes_cli.plugins import discover_plugins

    discover_plugins()
    entry = platform_registry.get("email")
    assert entry is not None
    captured: dict = {}

    async def fake_sender(pconfig, chat_id, message, *, thread_id=None, media_files=None,
                          force_document=False, **kwargs):
        captured.update(chat_id=chat_id, message=message, media_files=media_files,
                        force_document=force_document)
        return {"success": True, "platform": "email", "chat_id": chat_id}

    monkeypatch.setattr(entry, "standalone_sender_fn", fake_sender)
    media = [("/tmp/report.pdf", False)]
    result = asyncio.run(_send_to_platform(
        Platform.EMAIL, SimpleNamespace(extra={}), "user@test.com", "See attached",
        media_files=media, force_document=True))

    assert result["success"] is True
    assert captured == {
        "chat_id": "user@test.com",
        "message": "See attached",
        "media_files": media,
        "force_document": True,
    }


def test_combined_reply_attachments_collects_local_media_and_local_files():
    from gateway.platforms.base import _ExtractedResponse

    adapter = _make_adapter()
    assert adapter.combines_reply_attachments is True
    extracted = _ExtractedResponse(
        text_content="hi", images=[], media_files=[("/tmp/poster.png", False)],
        local_files=["/tmp/report.pdf"], force_document_attachments=False, pre_extract="hi")
    assert adapter._combined_reply_attachments(extracted) == ["/tmp/poster.png", "/tmp/report.pdf"]

    with_remote_image = _ExtractedResponse(
        text_content="hi", images=[("https://example.com/a.png", "a")], media_files=[],
        local_files=[], force_document_attachments=False, pre_extract="hi")
    assert adapter._combined_reply_attachments(with_remote_image) is None


def test_send_with_retry_carries_attachments_to_combined_send(monkeypatch):
    from gateway.platforms.base import SendResult

    adapter = _make_adapter()
    calls = []

    async def fake_combined(chat_id, content, attachments, *, reply_to=None, metadata=None):
        calls.append((chat_id, content, attachments))
        return SendResult(success=True, message_id="<m@test.com>")

    async def fail_send(*args, **kwargs):
        raise AssertionError("separate send() must not be used when attachments are bundled")

    monkeypatch.setattr(adapter, "send_with_attachments", fake_combined)
    monkeypatch.setattr(adapter, "send", fail_send)
    result = asyncio.run(adapter._send_with_retry(
        "user@test.com", "Body", attachments=["/tmp/report.pdf"]))

    assert result.success
    assert calls == [("user@test.com", "Body", ["/tmp/report.pdf"])]


def test_delivery_transport_uses_send_with_attachments_for_bundled_send():
    from gateway.config import Platform
    from gateway.delivery import DeliveryTransport

    adapter = SimpleNamespace(
        send_with_attachments=MagicMock(return_value=None),
    )

    async def send_with_attachments(*args, **kwargs):
        adapter.calls = (args, kwargs)
        return "sent"

    adapter.send_with_attachments = send_with_attachments
    transport = DeliveryTransport(adapter=adapter, config=None, transport_platform=Platform.EMAIL)
    result = asyncio.run(transport.send(
        Platform.EMAIL, "user@test.com", "Body", None, attachments=["/tmp/report.pdf"]))

    assert result == "sent"
    args, kwargs = adapter.calls
    assert args == ("user@test.com", "Body", ["/tmp/report.pdf"])
    assert kwargs == {"metadata": None}
