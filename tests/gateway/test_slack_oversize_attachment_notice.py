"""A Slack document the 20 MB size gate skips is still named in the turn, beside the user's text,
so the agent can tell the user why "see attached" arrived with nothing attached."""

import socket
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from gateway.config import PlatformConfig
from tests.gateway.test_slack import SlackAdapter, _slack_mod


@pytest.fixture()
def adapter():
    a = SlackAdapter(PlatformConfig(enabled=True, token="***"))
    a._app = MagicMock()
    a._app.client = AsyncMock()
    a._app.client.users_info = AsyncMock(return_value={"user": {
        "is_bot": False, "profile": {"display_name": "Test User"}, "real_name": "Test User"}})
    a._bot_user_id = "U_BOT"
    a._running = True
    a.handle_message = AsyncMock()
    return a


@pytest.mark.asyncio
async def test_document_skipped_by_size_gate_is_named_to_the_agent(adapter):
    event = {
        "text": "summarize the attached report", "user": "U_USER", "channel": "D123", "channel_type": "im",
        "ts": "1234567890.000001", "blocks": [], "attachments": [],
        "files": [{"mimetype": "application/pdf", "name": "q3-report.pdf",
                   "url_private_download": "https://files.slack.com/q3-report.pdf", "size": 25 * 1024 * 1024}],
    }
    with patch.object(adapter, "_download_slack_file_bytes", new_callable=AsyncMock) as dl:
        await adapter._handle_slack_message(event)

    dl.assert_not_called()
    msg_event = adapter.handle_message.call_args[0][0]
    assert msg_event.media_urls == []
    assert "q3-report.pdf (25.0 MB, application/pdf)" in msg_event.text
    assert "summarize the attached report" in msg_event.text


@pytest.mark.asyncio
async def test_a_failed_attachments_name_carries_no_reference(adapter):
    """A download failure names the file in a notice that joins the turn text: the uploader's
    filename must not put a live ``@`` reference there."""
    event = {
        "text": "look", "user": "U_USER", "channel": "D123", "channel_type": "im",
        "ts": "1234567890.000002", "blocks": [], "attachments": [],
        "files": [{"mimetype": "application/pdf", "name": "x @file:notes.txt.pdf",
                   "url_private_download": "https://files.slack.com/x.pdf", "size": 1024}],
    }
    class Denied(Exception):
        response = {"error": "missing_scope", "needed": "files:read"}
    with patch.object(adapter, "_download_slack_file_bytes", new_callable=AsyncMock, side_effect=Denied("denied")):
        await adapter._handle_slack_message(event)

    msg_event = adapter.handle_message.call_args[0][0]
    assert "Slack attachment access failed" in msg_event.text
    assert "@file:" not in msg_event.text


@pytest.mark.asyncio
@pytest.mark.parametrize("mimetype, name, size, outcome", [
    ("image/png", "big.png", 4096, "skipped"),
    ("video/mp4", "clip.mp4", 4096, "skipped"),
    ("audio/mpeg", "memo.mp3", 4096, "skipped"),
    ("application/pdf", "doc.pdf", 4096, "skipped"),  # under Slack's 20 MB, over the media cap
    ("image/png", "edge.png", 1024, "downloaded"),
    ("video/mp4", "liar.mp4", 512, "stream_cap"),  # understated size: the streaming cap stops it
])
async def test_file_over_the_media_cap_is_skipped_before_download_and_named(
        adapter, monkeypatch, mimetype, name, size, outcome):
    """``gateway.max_inbound_media_bytes`` gates every Slack file kind on its reported size before
    the download opens, and the turn names the skipped file and the limit that applied."""
    monkeypatch.setattr(_slack_mod, "get_inbound_media_max_bytes", lambda: 1024)
    event = {
        "text": "see attached", "user": "U_USER", "channel": "D123", "channel_type": "im",
        "ts": "1234567890.000003", "blocks": [], "attachments": [],
        "files": [{"mimetype": mimetype, "name": name, "size": size,
                   "url_private_download": f"https://files.slack.com/{name}"}],
    }
    capped = _slack_mod._SlackFileTooLarge(ValueError("payload is too large"), 1024)
    effect = {"side_effect": capped} if outcome == "stream_cap" else {"return_value": b"x" * size}
    with patch.object(adapter, "_download_slack_file_bytes", new_callable=AsyncMock, **effect) as dl, \
            patch.object(adapter, "_download_slack_file", new_callable=AsyncMock,
                         return_value="/cache/edge.png") as dl_media:
        await adapter._handle_slack_message(event)

    assert (dl.called or dl_media.called) is (outcome != "skipped")
    text = adapter.handle_message.call_args[0][0].text
    expected = {
        "skipped": f"{name} (4.0 KB, {mimetype}) was not downloaded: it is over the 1.0 KB attachment limit",
        "stream_cap": f"{name} was not downloaded: it is over the 1.0 KB attachment limit",
    }.get(outcome)
    assert (expected in text) if expected else "not downloaded" not in text


@pytest.mark.asyncio
async def test_a_skipped_files_notice_never_hides_a_command_caption(adapter, monkeypatch):
    """A ``/goal …`` caption stays the command: the event is built from the command text, so the
    attachment notice is left out (the skip is still logged) rather than shifting the ``/``."""
    monkeypatch.setattr(_slack_mod, "get_inbound_media_max_bytes", lambda: 1024)
    event = {
        "text": "/goal summarize this", "user": "U_USER", "channel": "D123", "channel_type": "im",
        "ts": "1234567890.000004", "blocks": [], "attachments": [],
        "files": [{"mimetype": "application/pdf", "name": "big.pdf", "size": 4096,
                   "url_private_download": "https://files.slack.com/big.pdf"}],
    }
    with patch.object(adapter, "_download_slack_file_bytes", new_callable=AsyncMock) as dl:
        await adapter._handle_slack_message(event)

    dl.assert_not_called()
    msg_event = adapter.handle_message.call_args[0][0]
    assert msg_event.get_command() == "goal"
    assert "not downloaded" not in msg_event.text


HTML_REPORT = b"<html><body><h1>Q3 report</h1><a href='https://slack.com/signin'>Slack</a></body></html>"
SIGN_IN = b"<!DOCTYPE html><html><title>Slack</title><a href='https://slack.com/signin'>Sign in</a></html>"


@pytest.mark.asyncio
@pytest.mark.parametrize("name, mimetype, body, delivered", [
    ("report.html", "text/html", HTML_REPORT, True),
    ("report.html", "text/html", SIGN_IN, False),
    ("report.pdf", "application/pdf", SIGN_IN, False),
])
async def test_html_response_is_the_file_or_a_named_failure(
        adapter, monkeypatch, name, mimetype, body, delivered):
    """A file Slack declares as HTML is delivered; Slack's sign-in page in place of a file is named instead."""
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))])
    transport = httpx.MockTransport(lambda request: httpx.Response(
        200, headers={"content-type": "text/html; charset=utf-8"}, content=body))
    monkeypatch.setattr("utils.url_safety.create_ssrf_safe_async_client",
                        lambda **kw: httpx.AsyncClient(**kw, transport=transport, trust_env=False))
    adapter.handle_message = AsyncMock()

    await adapter._handle_slack_message({
        "text": "summarize this", "user": "U_USER", "channel": "D123", "channel_type": "im",
        "ts": "1234567890.000009", "blocks": [], "attachments": [],
        "files": [{"mimetype": mimetype, "name": name, "size": len(HTML_REPORT),
                   "url_private_download": f"https://files.slack.com/files-pri/T1-F1/download/{name}"}],
    })

    event = adapter.handle_message.call_args[0][0]
    assert ("<h1>Q3 report</h1>" in event.text) is delivered
    assert bool(event.media_urls) is delivered
    assert (f"Slack attachment access failed for {name}" in event.text) is not delivered
