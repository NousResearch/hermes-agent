"""Outbound Photon 2.0 sends: text, files, voice notes, quotes, typing, reactions and the standalone (cron) sender.

Requests go through the real ``AsyncPhoton`` client into the in-process fake API, so each body is
validated by the SDK against the contract before it is asserted on here.
"""
from __future__ import annotations

import json
from email.parser import BytesParser
from email.policy import HTTP
from pathlib import Path

import httpx
import pytest

from gateway.config import PlatformConfig
from gateway.platforms.event import MessageEvent, ProcessingOutcome
from plugins.platforms.photon.v2 import adapter as photon_adapter
from plugins.platforms.photon.v2.adapter import PhotonV2Adapter
from tests.plugins.platforms.photon.v2.conftest import FakePhotonApi

P = f"/v1/projects/{FakePhotonApi.PROJECT_ID}"
MESSAGES = f"{P}/messages"
SPACES = f"{P}/spaces"
UPLOADS = f"{P}/attachments"
SENT_ID = "pho_msg_00000000000000000000000009"
ATTACHMENT_ID = "pho_att_00000000000000000000000001"
GROUP_ID = "pho_spc_00000000000000000000000002"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
DIRECT = photon_adapter._Route(FakePhotonApi.SPACE_ID, FakePhotonApi.AGENT_ID)
GROUP = photon_adapter._Route(GROUP_ID, FakePhotonApi.AGENT_ID, direct=False)


def _sent(content: dict | None = None) -> tuple:
    return 202, FakePhotonApi.message(content or {"type": "text", "format": "plain", "text": "ok"},
                                      message_id=SENT_ID, status="dispatched")


def _adapter(*, known_routes: bool = True, **config) -> PhotonV2Adapter:
    adapter = PhotonV2Adapter(PlatformConfig(enabled=True, extra={}, **config))
    adapter._api = photon_adapter._PhotonApi(FakePhotonApi.PROJECT_ID, FakePhotonApi.API_KEY)
    if known_routes:
        adapter._api.remember(DIRECT, FakePhotonApi.PHONE)
        adapter._api.remember(GROUP)
    return adapter


def _bodies(api: FakePhotonApi) -> list[dict]:
    return [FakePhotonApi.body(r) for r in api.calls("POST", MESSAGES)]


def _contents(api: FakePhotonApi) -> list[dict]:
    return [body["content"] for body in _bodies(api)]


def _uploads(api: FakePhotonApi) -> list[tuple[dict, bytes]]:
    """Each upload's ``(declared metadata, bytes)``."""
    uploads = []
    for request in api.calls("POST", UPLOADS):
        parsed = BytesParser(policy=HTTP).parsebytes(
            b"content-type: " + request.headers["content-type"].encode() + b"\r\n\r\n" + request.content)
        description, data = parsed.get_payload()
        uploads.append((json.loads(description.get_payload()), data.get_payload(decode=True)))
    return uploads


def _accept_files(api: FakePhotonApi) -> None:
    api.on("POST", UPLOADS, (201, api.attachment(ATTACHMENT_ID)))
    api.on("POST", MESSAGES, _sent())


def _retry_now(status: int, code: str):
    """A transient problem the SDK retries at once (Retry-After: 0) instead of backing off."""
    _, body = FakePhotonApi.problem(status, code)
    return lambda request: httpx.Response(status, json=body, headers={"retry-after": "0"})


@pytest.mark.asyncio
async def test_a_reply_goes_out_as_markdown_from_the_line(photon_async_api):
    photon_async_api.on("POST", MESSAGES, _sent())

    result = await _adapter().send(FakePhotonApi.SPACE_ID, "**done**: see https://example.com")

    assert (result.success, result.message_id) == (True, SENT_ID)
    [request] = photon_async_api.calls("POST", MESSAGES)
    assert FakePhotonApi.body(request) == {
        "spaceId": FakePhotonApi.SPACE_ID, "senderId": FakePhotonApi.AGENT_ID,
        "content": {"type": "text", "format": "markdown", "text": "**done**: see https://example.com"}}
    assert request.headers["authorization"] == f"Bearer {FakePhotonApi.API_KEY}"
    assert request.headers["idempotency-key"]


@pytest.mark.asyncio
async def test_a_retried_send_keeps_its_idempotency_key(photon_async_api):
    """A send whose reply was lost is repeated by the SDK; the key is what stops a second bubble."""
    photon_async_api.on("POST", MESSAGES, _retry_now(503, "SERVICE_UNAVAILABLE"), _sent())

    assert (await _adapter().send(FakePhotonApi.SPACE_ID, "hello")).success

    first, second = photon_async_api.calls("POST", MESSAGES)
    assert first.headers["idempotency-key"] == second.headers["idempotency-key"]


@pytest.mark.asyncio
async def test_markdown_photon_refuses_is_resent_as_plain_text(photon_async_api):
    photon_async_api.on("POST", MESSAGES, FakePhotonApi.problem(422, "INVALID_CONTENT"), _sent())

    result = await _adapter().send(FakePhotonApi.SPACE_ID, "**done**")

    assert result.success
    assert _contents(photon_async_api) == [
        {"type": "text", "format": "markdown", "text": "**done**"},
        {"type": "text", "format": "plain", "text": "done"}]


@pytest.mark.asyncio
async def test_a_lone_url_goes_out_plain_for_its_preview(photon_async_api):
    photon_async_api.on("POST", MESSAGES, _sent())

    assert (await _adapter().send(FakePhotonApi.SPACE_ID, "https://example.com/a_b_c")).success

    assert _contents(photon_async_api) == [{"type": "text", "format": "plain", "text": "https://example.com/a_b_c"}]


@pytest.mark.asyncio
async def test_markdown_can_be_turned_off(photon_async_api, monkeypatch):
    monkeypatch.setenv("PHOTON_MARKDOWN", "false")
    photon_async_api.on("POST", MESSAGES, _sent())

    assert (await _adapter().send(FakePhotonApi.SPACE_ID, "**done**")).success

    assert _contents(photon_async_api) == [{"type": "text", "format": "plain", "text": "done"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("standalone", [False, True], ids=["gateway", "standalone"])
async def test_plain_mode_strips_once_so_code_keeps_its_markers(photon_async_api, monkeypatch, standalone):
    monkeypatch.setenv("PHOTON_MARKDOWN", "false")
    photon_async_api.on("GET", SPACES, {"items": [photon_async_api.space()]})
    photon_async_api.serve_participants()
    photon_async_api.on("POST", MESSAGES, _sent())
    text = "**Type** `**bold**`"

    if standalone:
        await photon_adapter.standalone_send(PlatformConfig(enabled=True, extra={}), FakePhotonApi.PHONE, text)
    else:
        await _adapter().send(FakePhotonApi.SPACE_ID, text)

    assert _contents(photon_async_api) == [{"type": "text", "format": "plain", "text": "Type **bold**"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("reply, retryable", [
    (FakePhotonApi.problem(409, "SPACE_NOT_SENDABLE"), False),
    (FakePhotonApi.problem(422, "VALIDATION_FAILED"), False),
    (_retry_now(429, "RATE_LIMITED"), True),
    (_retry_now(503, "SERVICE_UNAVAILABLE"), True),
], ids=["not-sendable", "invalid", "rate-limited", "unavailable"])
async def test_a_refused_send_is_final_unless_it_is_transient(photon_async_api, reply, retryable):
    photon_async_api.on("POST", MESSAGES, reply)
    adapter = _adapter()

    result = await adapter.send(FakePhotonApi.SPACE_ID, "hello")

    assert result.success is False
    assert result.retryable is retryable
    assert adapter._send_retry_is_final(result) is not retryable


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["+1 (555) 123-4567", "any;-;+15551234567"], ids=["number", "spectrum-dm-id"])
async def test_a_number_resolves_to_its_direct_chat_and_never_a_group(photon_async_api, target):
    """Also in the form Spectrum saved a DM's id in, so a home channel kept from Spectrum still works."""
    photon_async_api.on("GET", SPACES, {"items": [photon_async_api.space(GROUP_ID, "group")], "nextPageToken": "page.two"},
                        {"items": [photon_async_api.space()]})
    photon_async_api.serve_participants()
    photon_async_api.on("POST", MESSAGES, _sent())
    adapter = _adapter(known_routes=False)

    assert (await adapter.send(target, "hello")).success
    assert (await adapter.send(target, "again")).success

    first, second = photon_async_api.calls("GET", SPACES)  # the second send reuses the route
    assert first.url.params["participantHandle"] == FakePhotonApi.PHONE
    assert second.url.params["pageToken"] == "page.two"
    assert {(b["spaceId"], b["senderId"]) for b in _bodies(photon_async_api)} == {
        (FakePhotonApi.SPACE_ID, FakePhotonApi.AGENT_ID)}


@pytest.mark.asyncio
async def test_a_space_id_resolves_to_the_line_in_it(photon_async_api):
    photon_async_api.on("GET", f"{SPACES}/{FakePhotonApi.SPACE_ID}", photon_async_api.space())
    photon_async_api.serve_participants()
    photon_async_api.on("POST", MESSAGES, _sent())

    assert (await _adapter(known_routes=False).send(FakePhotonApi.SPACE_ID, "hello")).success

    assert _bodies(photon_async_api)[0]["senderId"] == FakePhotonApi.AGENT_ID


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["+15559999999", "not-a-target"])
async def test_a_target_the_line_cannot_reach_is_a_final_failure(photon_async_api, target):
    photon_async_api.on("GET", SPACES, {"items": []})
    adapter = _adapter(known_routes=False)

    result = await adapter.send(target, "hello")

    assert result.success is False
    assert adapter._send_retry_is_final(result)
    assert not photon_async_api.calls("POST", MESSAGES)


@pytest.mark.asyncio
@pytest.mark.parametrize("chat, mode, quoted", [
    (GROUP_ID, "first", True), (GROUP_ID, "off", False), (FakePhotonApi.SPACE_ID, "first", False),
], ids=["group", "group-with-replies-off", "dm"])
async def test_only_a_group_reply_quotes_the_message_it_answers(photon_async_api, chat, mode, quoted):
    photon_async_api.on("POST", MESSAGES, _sent())
    adapter = _adapter(reply_to_mode=mode)

    long_answer = "word " * (adapter.MAX_MESSAGE_LENGTH // 5 + 10)
    assert (await adapter.send(chat, long_answer, reply_to=FakePhotonApi.MESSAGE_ID)).success

    parents = [body.get("parentMessageId") for body in _bodies(photon_async_api)]
    assert parents == [FakePhotonApi.MESSAGE_ID if quoted else None, None]


@pytest.mark.asyncio
async def test_a_file_is_uploaded_then_sent_with_its_caption_as_text(photon_async_api, tmp_path):
    image = tmp_path / "chart.png"
    image.write_bytes(PNG)
    _accept_files(photon_async_api)

    result = await _adapter().send_image_file(FakePhotonApi.SPACE_ID, str(image), caption="Q3 revenue")

    assert (result.success, result.message_id) == (True, SENT_ID)
    assert _uploads(photon_async_api) == [
        ({"contentType": "image/png", "sizeBytes": len(PNG), "filename": "chart.png"}, PNG)]
    assert _contents(photon_async_api) == [
        {"type": "attachment", "attachmentId": ATTACHMENT_ID},
        {"type": "text", "format": "markdown", "text": "Q3 revenue"}]


@pytest.mark.asyncio
async def test_a_document_keeps_the_name_the_agent_gave_it(photon_async_api, tmp_path):
    report = tmp_path / "tmp1234.pdf"
    report.write_bytes(b"%PDF-1.4")
    _accept_files(photon_async_api)

    assert (await _adapter().send_document(FakePhotonApi.SPACE_ID, str(report), file_name="Q3 report.pdf")).success

    [(declared, _data)] = _uploads(photon_async_api)
    assert (declared["filename"], declared["contentType"]) == ("Q3 report.pdf", "application/pdf")


@pytest.mark.asyncio
async def test_a_missing_file_is_refused_before_any_request(photon_async_api, tmp_path):
    result = await _adapter().send_image_file(FakePhotonApi.SPACE_ID, str(tmp_path / "gone.png"))

    assert result.success is False
    assert photon_async_api.requests == []


@pytest.mark.asyncio
async def test_a_file_over_the_limit_is_a_final_failure(photon_async_api, tmp_path, monkeypatch):
    monkeypatch.setattr(photon_adapter, "_MAX_OUTBOUND_ATTACHMENT_BYTES", 3)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"1234")
    adapter = _adapter()

    result = await adapter.send_video(FakePhotonApi.SPACE_ID, str(video))

    assert result.success is False and "clip.mp4 is larger than" in result.error
    assert adapter._send_retry_is_final(result)
    assert photon_async_api.requests == []


@pytest.fixture
def ffmpeg(monkeypatch: pytest.MonkeyPatch):
    """An ffmpeg that writes ``encoded``; ``install(False)`` takes it off the machine."""
    from speech.transcription import audio

    def install(present: bool = True) -> None:
        monkeypatch.setattr(audio, "_find_ffmpeg_binary", lambda: "/usr/bin/ffmpeg" if present else None)
        monkeypatch.setattr(audio, "_run_quiet", lambda cmd, **_kw: Path(cmd[-1]).write_bytes(b"encoded"))
    return install


@pytest.mark.asyncio
async def test_speech_goes_out_as_a_voice_note(photon_async_api, tmp_path, ffmpeg):
    ffmpeg()
    clip = tmp_path / "reply.ogg"
    clip.write_bytes(b"OggS")
    _accept_files(photon_async_api)

    assert (await _adapter().send_voice(FakePhotonApi.SPACE_ID, str(clip))).success

    assert _uploads(photon_async_api) == [
        ({"contentType": "audio/mp4", "sizeBytes": len(b"encoded"), "filename": "reply.m4a"}, b"encoded")]
    assert _contents(photon_async_api) == [{"type": "voice", "attachmentId": ATTACHMENT_ID}]


@pytest.mark.asyncio
async def test_speech_goes_out_as_a_file_without_ffmpeg(photon_async_api, tmp_path, ffmpeg):
    ffmpeg(False)
    clip = tmp_path / "reply.ogg"
    clip.write_bytes(b"OggS")
    _accept_files(photon_async_api)

    assert (await _adapter().send_voice(FakePhotonApi.SPACE_ID, str(clip))).success

    [(declared, data)] = _uploads(photon_async_api)
    assert (declared["filename"], data) == ("reply.ogg", b"OggS")
    assert _contents(photon_async_api) == [{"type": "attachment", "attachmentId": ATTACHMENT_ID}]


@pytest.mark.asyncio
async def test_typing_is_rate_limited_per_chat_and_cleared_on_stop(photon_async_api):
    photon_async_api.on("POST", MESSAGES, (202, FakePhotonApi.message({"type": "typing", "active": True}, status="dispatched")))
    adapter = _adapter()

    await adapter.send_typing(FakePhotonApi.SPACE_ID)
    await adapter.send_typing(FakePhotonApi.SPACE_ID)
    await adapter.stop_typing(FakePhotonApi.SPACE_ID)

    assert _contents(photon_async_api) == [{"type": "typing", "active": True}, {"type": "typing", "active": False}]


def _incoming(adapter: PhotonV2Adapter) -> MessageEvent:
    source = adapter.build_source(chat_id=FakePhotonApi.SPACE_ID, chat_type="dm", user_id=FakePhotonApi.PHONE)
    return MessageEvent(text="hi", source=source, message_id=FakePhotonApi.MESSAGE_ID)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome, last", [(ProcessingOutcome.SUCCESS, "like"), (ProcessingOutcome.FAILURE, "dislike"),
                                           (ProcessingOutcome.CANCELLED, None)])
async def test_status_reactions_go_from_eyes_to_the_outcome(photon_async_api, monkeypatch, outcome, last):
    monkeypatch.setenv("PHOTON_REACTIONS", "true")
    eyes = {"type": "reaction", "kind": "emoji", "reaction": "👀"}
    photon_async_api.on("POST", MESSAGES, _sent(eyes))
    photon_async_api.on("DELETE", f"{MESSAGES}/{SENT_ID}", _sent(eyes))
    adapter = _adapter()

    await adapter.on_processing_start(_incoming(adapter))
    await adapter.on_processing_complete(_incoming(adapter), outcome)

    assert _contents(photon_async_api) == [eyes, *([{"type": "reaction", "kind": "native", "reaction": last}] if last else [])]
    assert {body["parentMessageId"] for body in _bodies(photon_async_api)} == {FakePhotonApi.MESSAGE_ID}
    assert len(photon_async_api.calls("DELETE", f"{MESSAGES}/{SENT_ID}")) == 1


@pytest.mark.asyncio
async def test_status_reactions_are_off_by_default(photon_async_api):
    adapter = _adapter()

    await adapter.on_processing_start(_incoming(adapter))
    await adapter.on_processing_complete(_incoming(adapter), ProcessingOutcome.SUCCESS)

    assert photon_async_api.requests == []


@pytest.mark.asyncio
async def test_a_refused_reaction_is_not_an_error(photon_async_api, monkeypatch):
    monkeypatch.setenv("PHOTON_REACTIONS", "true")
    photon_async_api.on("POST", MESSAGES, FakePhotonApi.problem(422, "INVALID_CONTENT"))
    adapter = _adapter()

    await adapter.on_processing_start(_incoming(adapter))
    await adapter.on_processing_complete(_incoming(adapter), ProcessingOutcome.SUCCESS)

    assert len(_bodies(photon_async_api)) == 2


@pytest.mark.asyncio
async def test_the_standalone_sender_texts_then_sends_every_file(photon_async_api, tmp_path):
    image, document = tmp_path / "chart.png", tmp_path / "report.pdf"
    image.write_bytes(PNG)
    document.write_bytes(b"%PDF-1.4")
    photon_async_api.on("GET", SPACES, {"items": [photon_async_api.space()]})
    photon_async_api.serve_participants()
    _accept_files(photon_async_api)

    result = await photon_adapter.standalone_send(
        PlatformConfig(enabled=True, extra={}), FakePhotonApi.PHONE, "daily report",
        media_files=[(str(image), False), (str(document), False)])

    assert result == {"success": True, "message_id": SENT_ID}
    assert [c["type"] for c in _contents(photon_async_api)] == ["text", "attachment", "attachment"]
    assert [declared["filename"] for declared, _ in _uploads(photon_async_api)] == ["chart.png", "report.pdf"]


@pytest.mark.asyncio
async def test_the_standalone_sender_needs_credentials(photon_home):
    result = await photon_adapter.standalone_send(PlatformConfig(enabled=True, extra={}), FakePhotonApi.PHONE, "hi")

    assert "PHOTON_PROJECT_ID and PHOTON_API_KEY are required" in result["error"]
