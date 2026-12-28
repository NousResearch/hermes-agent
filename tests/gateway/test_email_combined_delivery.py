"""An email reply's text and its attachments go out in ONE message (#74321).

The gateway sends the final text first and attachments afterwards; for email each
send call is an SMTP message, so a reply with MEDIA files arrived as a text-only
mail plus an attachment-only mail with an empty body. The combined path in
BasePlatformAdapter hands text and local attachments to the adapter in one call,
and EmailAdapter sends them as one multipart MIME message.
"""
import logging
import os
import smtplib
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway import delivery_ledger as dl
from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import _ExtractedResponse, _media_failure_text
from gateway.platforms.base_final_delivery import deliver_final_response
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from persistence_assembly import profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.gateway.fixtures.storage_handles import storage_handle


def _email_adapter(*, ledger=False):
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
    if not ledger:
        adapter._record_delivery_obligation = AsyncMock(return_value=None)
    return adapter


def _bodies(msg):
    return [part.get_payload(decode=True).decode("utf-8")
            for part in _parts(msg, "text/plain", "")]


@pytest.fixture
def ledger_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(dl, "_scope", lambda: profile_scope(home=home))
    return home


def _ledger_rows(home):
    holder = raw_holder(storage_handle(profile_scope(home=home).profile_dir))
    with holder._read_ctx() as conn:
        return conn.execute(
            "SELECT obligation_id, state, content, last_error FROM delivery_obligations"
        ).fetchall()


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


@pytest.mark.asyncio
async def test_partially_staged_reply_still_announces_the_dropped_file(tmp_path):
    """A staging drop is announced even when the surviving file goes out combined."""
    first = tmp_path / "eins.txt"
    first.write_text("eins", encoding="utf-8")
    adapter = _email_adapter()
    source = SessionSource(platform=Platform.EMAIL, chat_id="user@test.com")
    event = MessageEvent(text="Schick beide", source=source)
    extracted = _ExtractedResponse(
        text_content="Beide Dateien.", images=[], media_files=[(str(first), False)],
        local_files=[], force_document_attachments=False,
        pre_extract="Beide Dateien.\nMEDIA:eins.txt\nMEDIA:zwei.txt")
    extracted.staging_failed = True  # extracted.staging_failed from _extract_response_content
    results = []

    with patch("smtplib.SMTP") as mock_smtp:
        mock_server = mock_smtp.return_value
        await deliver_final_response(
            adapter, event, "session", extracted, "Beide Dateien.", {}, None,
            is_ephemeral_response=False, ephemeral_ttl=0, tts_caption_delivered=False,
            voice_only=False, delivery_attempted=False, record_delivery=results.append)

        # The combined message carries the body and the surviving file; the drop gets its own notice.
        assert mock_server.send_message.call_count == 2
        combined, notice = [call.args[0] for call in mock_server.send_message.call_args_list]
        assert "Beide Dateien." in _bodies(combined)[0]
        assert [p.get_filename() for p in _parts(combined, "application/octet-stream", "attachment")] == ["eins.txt"]
        assert _media_failure_text("file") in _bodies(notice)[0]
        assert not _parts(notice, "application/octet-stream", "attachment")


@pytest.mark.asyncio
async def test_timeout_does_not_resend_reply_and_warns_about_attachments(tmp_path, ledger_home):
    """A timed-out combined mail is not resent; the ledger keeps the text and the user is warned."""
    doc = tmp_path / "bericht.txt"
    doc.write_text("Inhalt", encoding="utf-8")
    adapter = _email_adapter(ledger=True)
    adapter._message_handler = AsyncMock(return_value=f"Anbei der Bericht.\nMEDIA:{doc}")
    attempts = []

    def send_message(msg):
        attempts.append(msg)
        if len(attempts) == 1:
            raise TimeoutError("timed out")
        return {}

    with patch("smtplib.SMTP") as mock_smtp:
        mock_smtp.return_value.send_message.side_effect = send_message
        source = SessionSource(platform=Platform.EMAIL, chat_id="user@test.com")
        await adapter._process_message_background(
            MessageEvent(text="Bericht bitte", source=source), "session")

    assert len(attempts) == 2  # the failed combined send plus the warning, no resent reply
    assert sum("Anbei der Bericht." in body for msg in attempts for body in _bodies(msg)) == 1
    warning = attempts[1]
    assert _media_failure_text("file") in _bodies(warning)[0]
    assert not _parts(warning, "application/octet-stream", "attachment")

    rows = _ledger_rows(ledger_home)
    assert len(rows) == 1
    _oid, state, content, last_error = rows[0]
    assert state == "failed"
    assert content == "Anbei der Bericht."
    assert "timed out" in (last_error or "").lower()


@pytest.mark.asyncio
async def test_combined_delivery_log_hashes_recipient(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    doc = tmp_path / "notiz.txt"
    doc.write_text("Inhalt", encoding="utf-8")
    adapter = _email_adapter()
    adapter._message_handler = AsyncMock(return_value=f"Notiz anbei.\nMEDIA:{doc}")

    with patch("smtplib.SMTP") as mock_smtp:
        source = SessionSource(platform=Platform.EMAIL, chat_id="user@test.com")
        await adapter._process_message_background(
            MessageEvent(text="Notiz bitte", source=source), "session")

    mock_smtp.return_value.send_message.assert_called_once()
    assert "user@test.com" not in caplog.text
