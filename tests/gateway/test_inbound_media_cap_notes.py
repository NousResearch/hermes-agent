"""A file over ``gateway.max_inbound_media_bytes`` is dropped, and the dispatched message says so.

Each test drives an adapter's real inbound handler with the real cache helpers; only the platform's
own transport is stubbed. Without the note the agent answers as if nothing had been attached.
"""
import asyncio
import base64
import json
import sys
import time
from email.message import EmailMessage
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig

BIG = b"%PDF-1.4 " + b"x" * 64
NOTE = "was not downloaded: it is over the 16 B attachment limit."


@pytest.fixture(autouse=True)
def cap(monkeypatch, tmp_path):
    from gateway.platforms import base
    monkeypatch.setattr(base, "get_inbound_media_max_bytes", lambda: 16)
    monkeypatch.setattr(base, "get_document_cache_dir", lambda: tmp_path)
    return tmp_path


def _dispatched(adapter):
    adapter.handle_message.assert_awaited_once()
    return adapter.handle_message.await_args.args[0]


@pytest.mark.parametrize("text", ["see attached", ""])
def test_email(monkeypatch, text):
    monkeypatch.setenv("EMAIL_ALLOWED_USERS", "alice@example.com")
    from plugins.platforms.email.adapter import EmailAdapter
    adapter = EmailAdapter(PlatformConfig(enabled=True, extra={
        "address": "bot@example.com", "imap_host": "imap.example.com", "smtp_host": "smtp.example.com"}))
    adapter._require_authenticated_sender = False
    adapter.handle_message = AsyncMock()
    mail = EmailMessage()
    mail["From"], mail["Subject"], mail["Message-ID"] = "alice@example.com", "Q4", "<1@example.com>"
    mail.set_content(text)
    mail.add_attachment(BIG, maintype="application", subtype="pdf", filename="big.pdf")
    mail.add_attachment(b"\x89PNG\r\n\x1a\n" + BIG, maintype="image", subtype="png", filename="big.png")
    mail.add_attachment(b"ok", maintype="application", subtype="pdf", filename="small.pdf")

    asyncio.run(adapter._dispatch_message(adapter._parse_fetched_message(b"1", mail.as_bytes())))

    event = _dispatched(adapter)
    assert text in event.text
    assert f"[Email attachment big.pdf {NOTE}]" in event.text
    assert f"[Email attachment big.png {NOTE}]" in event.text
    assert len(event.media_urls) == 1 and event.media_urls[0].endswith("small.pdf")


@pytest.mark.parametrize("text", ["see attached", "", "/mute 30m"])
def test_signal(text):
    from plugins.platforms.signal.adapter import SignalAdapter
    adapter = SignalAdapter(PlatformConfig(enabled=True, extra={
        "http_url": "http://127.0.0.1:1", "account": "+15550009999"}))
    adapter.set_authorization_check(lambda *args, **kwargs: True)
    adapter._rpc = AsyncMock(return_value={"data": base64.b64encode(BIG).decode()})
    adapter.handle_message = AsyncMock()

    asyncio.run(adapter._handle_envelope({"envelope": {
        "sourceNumber": "+15550000001", "timestamp": 1700000000000,
        "dataMessage": {"timestamp": 1700000000000, "message": text, "attachments": [
            {"id": "a1", "filename": "big.pdf", "contentType": "application/pdf", "size": 1}]}}}))

    event = _dispatched(adapter)  # an attachment-only message is not dropped as contentless
    note = "" if text.startswith("/") else f"[Signal attachment big.pdf {NOTE}]"
    assert event.text == "\n\n".join(filter(None, [text, note]))
    assert event.media_urls == []


@pytest.mark.parametrize("text", ["/mute 30m", "  /mute 30m"])
def test_a_command_keeps_its_arguments(text):
    """The note would become part of them: ``/mute 30m`` would answer with its usage line."""
    from gateway.platforms.helpers import with_skipped_files
    assert with_skipped_files(text, ["[note]"]) == text


def test_the_note_is_one_line_whatever_the_file_is_called():
    from gateway.platforms.helpers import InboundMediaTooLarge
    note = InboundMediaTooLarge("document", 73, 16).skip("Matrix", "Trip\nDay 2 @file:x")
    assert note == f"[Matrix attachment Trip Day 2 _file:x {NOTE}]"


def test_bluebubbles(monkeypatch):
    from plugins.platforms.bluebubbles.adapter import BlueBubblesAdapter
    adapter = BlueBubblesAdapter(PlatformConfig(enabled=True, extra={
        "server_url": "http://127.0.0.1:1", "password": "tok-TEST", "send_read_receipts": False}))
    adapter.set_authorization_check(lambda *args, **kwargs: True)
    adapter.client = SimpleNamespace(get=AsyncMock(
        return_value=SimpleNamespace(content=BIG, raise_for_status=lambda: None)))
    adapter.handle_message = AsyncMock()
    monkeypatch.setattr(adapter, "_webhook_token", lambda request: adapter._webhook_secret)
    body = json.dumps({"type": "new-message", "data": {
        "guid": "m1", "text": "", "handle": {"address": "+15550000001"}, "chatGuid": "iMessage;-;+15550000001",
        "attachments": [{"guid": "a1", "mimeType": "application/pdf", "transferName": "big.pdf"}]}}).encode()

    async def deliver():
        response = await adapter._handle_webhook(SimpleNamespace(read=AsyncMock(return_value=body)))
        await asyncio.gather(*adapter._background_tasks)
        return response

    assert asyncio.run(deliver()).status == 200
    event = _dispatched(adapter)
    assert event.text == f"(attachment)\n\n[BlueBubbles attachment big.pdf {NOTE}]"
    assert event.media_urls == []


def test_google_chat(monkeypatch):
    requests = pytest.importorskip("google.auth.transport.requests")  # optional dependency
    from plugins.platforms.google_chat import adapter as google_chat
    adapter = google_chat.GoogleChatAdapter(PlatformConfig(enabled=True, extra={}))
    adapter.set_authorization_check(lambda *args, **kwargs: True)
    adapter._credentials = object()
    session = MagicMock()
    session.get.return_value = SimpleNamespace(content=BIG, raise_for_status=lambda: None)
    monkeypatch.setattr(requests, "AuthorizedSession", lambda credentials: session)
    message = {"name": "spaces/S/messages/M", "text": "see attached", "sender": {"name": "users/1", "type": "HUMAN"},
               "space": {"name": "spaces/S", "spaceType": "DIRECT_MESSAGE"}, "attachment": [{
                   "name": "spaces/S/messages/M/attachments/A", "contentName": "big.pdf",
                   "contentType": "application/pdf", "downloadUri": "https://chat.google.com/x"}]}

    event = asyncio.run(adapter._build_message_event(
        message, {"chat": {"messagePayload": {"message": message, "space": message["space"]}}}))

    assert event.text == f"see attached\n\n[Google Chat attachment big.pdf {NOTE}]"
    assert event.media_urls == []


def test_line():
    from plugins.platforms.line.adapter import LineAdapter
    adapter = LineAdapter(PlatformConfig(enabled=True, extra={
        "channel_access_token": "tok-TEST", "channel_secret": "sec-TEST"}))
    adapter._client = MagicMock(fetch_content=AsyncMock(return_value=BIG))
    adapter.handle_message = AsyncMock()

    asyncio.run(adapter._handle_message_event({
        "type": "message", "source": {"type": "group", "groupId": "C1", "userId": "U1"},
        "message": {"type": "file", "id": "1", "fileName": "big.pdf"}}))

    event = _dispatched(adapter)
    assert event.text == f"[file]\n\n[LINE attachment big.pdf {NOTE}]"
    assert event.media_urls == []


@pytest.mark.parametrize("encrypted", [True, False])
def test_matrix(monkeypatch, encrypted):
    """The unencrypted file has no URL fallback either: admission refuses the whole message for one."""
    monkeypatch.setenv("MATRIX_REQUIRE_MENTION", "false")
    monkeypatch.setenv("MATRIX_AUTO_THREAD", "false")
    from plugins.platforms.matrix import adapter as matrix
    adapter = matrix.MatrixAdapter(PlatformConfig(enabled=True, token="tok-TEST", extra={
        "homeserver": "https://matrix.example.org", "user_id": "@hermes:example.org"}))
    adapter._startup_ts = time.time() - 10
    adapter.handle_message = AsyncMock()
    adapter._client = None
    adapter._resolve_room_identity = AsyncMock(return_value=SimpleNamespace(
        display_name="Room", room_topic=None, server_name="example.org", chat_type="group"))
    adapter._is_dm_room = AsyncMock(return_value=False)
    monkeypatch.setattr(matrix, "download_mxc_capped", AsyncMock(return_value=BIG))
    content = {"body": "big.pdf", "msgtype": "m.file", "info": {"mimetype": "application/pdf"}}
    if encrypted:
        monkeypatch.setitem(sys.modules, "mautrix.crypto.attachments",
                            SimpleNamespace(decrypt_attachment=lambda data, *args: data))
        content["file"] = {"url": "mxc://example.org/abc", "hashes": {"sha256": "h"}, "key": {"k": "k"}, "iv": "i"}
    else:
        content["url"] = "mxc://example.org/abc"

    asyncio.run(adapter._on_room_message(SimpleNamespace(
        sender="@alice:example.org", event_id="$1", room_id="!r:example.org",
        timestamp=int(time.time() * 1000), content=content)))

    event = _dispatched(adapter)
    assert event.text == f"big.pdf\n\n[Matrix attachment big.pdf {NOTE}]"
    assert not event.media_urls
