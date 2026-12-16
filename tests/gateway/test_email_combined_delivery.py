"""An email reply's text and its attachments go out in ONE message (#74321).

The gateway sends the final text first and attachments afterwards; for email each
send call is an SMTP message, so a reply with MEDIA files arrived as a text-only
mail plus an attachment-only mail with an empty body. The combined path in
BasePlatformAdapter hands text and local attachments to the adapter in one call,
and EmailAdapter sends them as one multipart MIME message.
"""
import os
import smtplib
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource


def _email_adapter():
    with patch.dict(os.environ, {
        "EMAIL_ADDRESS": "hermes@test.com",
        "EMAIL_PASSWORD": "secret",
        "EMAIL_IMAP_HOST": "imap.test.com",
        "EMAIL_SMTP_HOST": "smtp.test.com",
        "EMAIL_SMTP_SECURITY": "none",
    }, clear=False):
        from plugins.platforms.email.adapter import EmailAdapter
        adapter = EmailAdapter(PlatformConfig(enabled=True))
    adapter._thread_context["user@test.com"] = {
        "subject": "Project question", "message_id": "<original@test.com>",
    }
    adapter._start_typing_refresh = lambda *a: None
    adapter._stop_typing_refresh = AsyncMock()
    adapter._run_processing_hook = AsyncMock()
    adapter._fire_post_delivery_callback = AsyncMock()
    adapter._flush_text_debounce_now = AsyncMock()
    adapter._finish_session_task = lambda *a: None
    adapter._record_delivery_obligation = AsyncMock(return_value=None)
    return adapter


def _parts(msg, content_type, disposition_prefix):
    return [part for part in msg.walk()
            if part.get_content_type() == content_type
            and str(part.get("Content-Disposition", "")).startswith(disposition_prefix)]


@pytest.mark.asyncio
async def test_text_and_attachments_are_one_email(tmp_path):
    first = tmp_path / "antwort.txt"
    first.write_text("Inhalt eins", encoding="utf-8")
    second = tmp_path / "daten.csv"
    second.write_text("a,b\n1,2\n", encoding="utf-8")
    adapter = _email_adapter()
    adapter._message_handler = AsyncMock(
        return_value=f"Hier ist die Datei.\nMEDIA:{first}\nMEDIA:{second}")

    with patch("smtplib.SMTP") as mock_smtp:
        mock_server = MagicMock()
        mock_smtp.return_value = mock_server
        source = SessionSource(platform=Platform.EMAIL, chat_id="user@test.com")
        await adapter._process_message_background(
            MessageEvent(text="Schick mir die Dateien", source=source), "session")

        # One SMTP message carries the reply text and both attachments.
        mock_server.send_message.assert_called_once()
        sent = mock_server.send_message.call_args[0][0]
        bodies = _parts(sent, "text/plain", "")
        assert len(bodies) == 1
        assert "Hier ist die Datei." in bodies[0].get_payload(decode=True).decode("utf-8")
        attachments = _parts(sent, "application/octet-stream", "attachment")
        assert sorted(p.get_filename() for p in attachments) == ["antwort.txt", "daten.csv"]
        assert sent["In-Reply-To"] == "<original@test.com>"
        assert sent["Subject"] == "Re: Project question"


@pytest.mark.asyncio
async def test_text_and_media_image_are_one_email(tmp_path):
    image = tmp_path / "skizze.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")
    adapter = _email_adapter()
    adapter._message_handler = AsyncMock(
        return_value=f"Die Skizze ist dabei.\nMEDIA:{image}")

    with patch("smtplib.SMTP") as mock_smtp:
        mock_server = MagicMock()
        mock_smtp.return_value = mock_server
        source = SessionSource(platform=Platform.EMAIL, chat_id="user@test.com")
        await adapter._process_message_background(
            MessageEvent(text="Schick die Skizze", source=source), "session")

        mock_server.send_message.assert_called_once()
        sent = mock_server.send_message.call_args[0][0]
        bodies = _parts(sent, "text/plain", "")
        assert len(bodies) == 1
        assert "Die Skizze ist dabei." in bodies[0].get_payload(decode=True).decode("utf-8")
        attachments = _parts(sent, "application/octet-stream", "attachment")
        assert [p.get_filename() for p in attachments] == ["skizze.png"]


@pytest.mark.asyncio
async def test_session_ingress_delivery_combines_text_and_attachment(tmp_path):
    """The settled-ingress delivery path uses the same combined lane (#74321)."""
    from gateway.session_ingress import deliver_response

    doc = tmp_path / "bericht.txt"
    doc.write_text("Inhalt", encoding="utf-8")
    adapter = _email_adapter()

    with patch("smtplib.SMTP") as mock_smtp:
        mock_server = MagicMock()
        mock_smtp.return_value = mock_server
        source = SessionSource(platform=Platform.EMAIL, chat_id="user@test.com")
        delivered = await deliver_response(
            adapter, MessageEvent(text="Bericht bitte", source=source), "session",
            f"Anbei der Bericht.\nMEDIA:{doc}")

        assert delivered is True
        mock_server.send_message.assert_called_once()
        sent = mock_server.send_message.call_args[0][0]
        bodies = _parts(sent, "text/plain", "")
        assert len(bodies) == 1
        assert "Anbei der Bericht." in bodies[0].get_payload(decode=True).decode("utf-8")
        assert [p.get_filename() for p in _parts(sent, "application/octet-stream", "attachment")] == ["bericht.txt"]


@pytest.mark.asyncio
async def test_refused_combined_mail_still_delivers_text_and_fitting_files(tmp_path):
    big = tmp_path / "big.txt"
    big.write_text("x" * 5000, encoding="utf-8")
    small = tmp_path / "small.txt"
    small.write_text("ok", encoding="utf-8")
    adapter = _email_adapter()
    adapter._message_handler = AsyncMock(
        return_value=f"Here are the files.\nMEDIA:{big}\nMEDIA:{small}")
    accepted = []

    def send_message(msg):
        if len(msg.as_bytes()) > 3000:
            raise smtplib.SMTPSenderRefused(552, b"message size exceeds limit", "hermes@test.com")
        accepted.append(msg)

    with patch("smtplib.SMTP") as mock_smtp:
        mock_smtp.return_value.send_message.side_effect = send_message
        source = SessionSource(platform=Platform.EMAIL, chat_id="user@test.com")
        await adapter._process_message_background(
            MessageEvent(text="send them", source=source), "session")

    bodies = [p.get_payload(decode=True).decode("utf-8")
              for msg in accepted for p in _parts(msg, "text/plain", "")]
    assert any("Here are the files." in body for body in bodies)
    assert any("big.txt" in body for body in bodies)  # the user is told what did not arrive
    assert [p.get_filename() for msg in accepted
            for p in _parts(msg, "application/octet-stream", "attachment")] == ["small.txt"]


@pytest.mark.asyncio
@pytest.mark.parametrize("lane", ["adapter", "ingress"])
async def test_delivered_text_reply_is_not_reported_dropped(lane, caplog):
    from gateway.session_ingress import deliver_response

    adapter = _email_adapter()
    source = SessionSource(platform=Platform.EMAIL, chat_id="user@test.com")
    event = MessageEvent(text="hi", source=source)

    with patch("smtplib.SMTP") as mock_smtp:
        if lane == "adapter":
            adapter._message_handler = AsyncMock(return_value="plain reply")
            await adapter._process_message_background(event, "session")
        else:
            await deliver_response(adapter, event, "session", "plain reply")

    mock_smtp.return_value.send_message.assert_called_once()
    assert "response_delivery_dropped" not in caplog.text
