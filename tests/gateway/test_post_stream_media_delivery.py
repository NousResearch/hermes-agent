"""Post-stream media delivery is explicit-only (#20834).

``GatewayRunner._deliver_media_from_response`` runs AFTER streaming has sent
the visible reply. At that point a bare local filesystem path in the response
text is either text the user already saw, or stale inspected/tool content —
it is NOT an attachment request. Only explicit ``MEDIA:`` directives may
trigger post-stream uploads.

The non-streaming path (``gateway/platforms/base.py``) keeps its bare-path
auto-detect (``extract_local_files``) — that path controls what text is sent
and can strip the path from the visible reply, so auto-attach is intentional
there. This file pins the asymmetry.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import unquote

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource


def _event():
    source = SessionSource(
        platform=Platform.SLACK,
        chat_id="C123CHAN",
        chat_type="group",
        thread_id=None,
    )
    return MessageEvent(
        text="hi",
        message_type=MessageType.TEXT,
        source=source,
        message_id="171.000001",
    )


def _fake_runner(thread_meta):
    return SimpleNamespace(
        _thread_metadata_for_source=lambda source, anchor=None: thread_meta,
        _reply_anchor_for_event=lambda event: None,
    )


def _adapter():
    return SimpleNamespace(
        name="test",
        extract_media=BasePlatformAdapter.extract_media,
        extract_images=BasePlatformAdapter.extract_images,
        extract_local_files=BasePlatformAdapter.extract_local_files,
        send_voice=AsyncMock(return_value=SendResult(success=True, message_id="voice")),
        send_document=AsyncMock(return_value=SendResult(success=True, message_id="doc")),
        send_image_file=AsyncMock(return_value=SendResult(success=True, message_id="image")),
        send_video=AsyncMock(return_value=SendResult(success=True, message_id="video")),
        send_multiple_images=AsyncMock(return_value=SendResult(success=True, message_id="imgs")),
    )


def _allowed_media_path(tmp_path, monkeypatch, name):
    root = tmp_path / "media-cache"
    media_file = root / name
    media_file.parent.mkdir(parents=True, exist_ok=True)
    media_file.write_bytes(b"media")
    monkeypatch.setattr(
        "gateway.platforms.base.MEDIA_DELIVERY_SAFE_ROOTS",
        (root,),
    )
    return media_file.resolve()


class _FailingUploadAdapter(BasePlatformAdapter):
    def __init__(self, runner, *, already_warned):
        super().__init__(PlatformConfig(enabled=True), Platform.SLACK)
        self.gateway_runner = runner
        self.already_warned = already_warned
        self.warnings = []

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        pass

    async def get_chat_info(self, chat_id):
        return {"id": chat_id}

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.warnings.append((chat_id, content, metadata))
        return SendResult(success=True)

    async def send_document(self, chat_id, file_path, **kwargs):
        return self._upload_result()

    async def send_voice(self, chat_id, audio_path, **kwargs):
        return self._upload_result()

    async def send_video(self, chat_id, video_path, **kwargs):
        return self._upload_result()

    def _upload_result(self):
        return SendResult(
            success=False, error="Upload rejected", raw_response={"failure_notice_sent": self.already_warned},
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["non-streaming", "post-stream"])
@pytest.mark.parametrize("already_warned", [False, True], ids=["warn-user", "adapter-already-warned"])
async def test_attachment_upload_failures_reach_the_user_and_the_next_turn(tmp_path, monkeypatch, streamed, already_warned):
    runner = GatewayRunner.__new__(GatewayRunner)
    adapter = _FailingUploadAdapter(runner, already_warned=already_warned)
    event = _event()
    paths = [
        _allowed_media_path(tmp_path, monkeypatch, name)
        for name in ("report.pdf", "voice.mp3", "clip.mp4")
    ]
    metadata = {"thread_id": "171.000000"}
    if streamed:
        response = "\n".join(f"MEDIA:{path}" for path in paths)
        await runner._deliver_media_from_response(response, event, adapter, thread_metadata=metadata)
    else:
        await adapter._deliver_media_attachments(
            event, [(str(path), False) for path in paths], [], force_document_attachments=False,
            human_delay=0, metadata=metadata, record_delivery=lambda result: None,
        )

    assert len(adapter.warnings) == (0 if already_warned else 3)
    assert all(chat_id == event.source.chat_id and meta == metadata for chat_id, _, meta in adapter.warnings)
    session_key = adapter._event_session_key(event)
    runner._append_pending_turn_sidecar_notes(session_key, ["[Voice channel now: test]"])
    notes = runner._consume_pending_turn_sidecar_notes(session_key)
    assert "[Voice channel now: test]" in notes
    assert len(notes) == 4
    assert all(any(path.name in note for note in notes) for path in paths)
    assert runner._consume_pending_turn_sidecar_notes(session_key) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["non-streaming", "post-stream"])
@pytest.mark.parametrize(("name", "why"), [("gone.pdf", "not found on this host"), ("chart.png", "Upload rejected")],
                         ids=["rejected-before-upload", "image-batch"])
async def test_a_missing_file_or_refused_picture_reaches_the_user_and_the_next_turn(tmp_path, monkeypatch, streamed, name, why):
    runner = GatewayRunner.__new__(GatewayRunner)
    adapter = _FailingUploadAdapter(runner, already_warned=False)
    adapter.send_multiple_images = AsyncMock(return_value=SendResult(success=False, error="Upload rejected"))
    event, metadata = _event(), {"thread_id": "171.000000"}
    path = _allowed_media_path(tmp_path, monkeypatch, name)
    if name == "gone.pdf":
        path.unlink()
    reply = f"Here it is.\nMEDIA:{path}"
    if streamed:
        await runner._deliver_media_from_response(reply, event, adapter, thread_metadata=metadata)
    else:
        extracted = await adapter._extract_response_content(reply, event, "k", is_ephemeral_response=False)
        await adapter._deliver_attachments(event, extracted, metadata, anything_sent=True, record_delivery=lambda _: None)

    [(_, notice, sent_to)] = adapter.warnings
    assert name not in notice and sent_to == metadata
    [note] = runner._consume_pending_turn_sidecar_notes(adapter._event_session_key(event))
    assert name in note and why in note and str(tmp_path) not in note


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["deferred_upload", "delivery_uncertain"])
async def test_unconfirmed_upload_does_not_ask_the_model_to_retry(tmp_path, monkeypatch, status):
    runner = GatewayRunner.__new__(GatewayRunner)
    adapter = _FailingUploadAdapter(runner, already_warned=True)
    adapter.send_document = AsyncMock(return_value=SendResult(success=False, raw_response={status: True}))
    event = _event()
    path = _allowed_media_path(tmp_path, monkeypatch, "report.pdf")
    await runner._deliver_media_from_response(f"MEDIA:{path}", event, adapter, thread_metadata={})
    adapter.send_document.assert_awaited_once()
    assert adapter.warnings == []
    assert runner._consume_pending_turn_sidecar_notes(adapter._event_session_key(event)) == []


@pytest.mark.asyncio
async def test_bare_local_path_in_streamed_reply_is_not_uploaded(tmp_path, monkeypatch):
    """The #20834 shape: visible reply contains a bare path (from inspected
    content), no MEDIA: directive — nothing may be uploaded post-stream."""
    media_file = _allowed_media_path(tmp_path, monkeypatch, "mockup.png")
    adapter = _adapter()

    await GatewayRunner._deliver_media_from_response(
        _fake_runner({}),
        f"The design lives at {media_file} if you want to look later.",
        _event(),
        adapter,
    )

    adapter.send_multiple_images.assert_not_awaited()
    adapter.send_image_file.assert_not_awaited()
    adapter.send_document.assert_not_awaited()
    adapter.send_video.assert_not_awaited()
    adapter.send_voice.assert_not_awaited()


@pytest.mark.asyncio
async def test_explicit_media_tag_still_delivers_post_stream(tmp_path, monkeypatch):
    """Explicit MEDIA: directives keep working after the #20834 fix."""
    media_file = _allowed_media_path(tmp_path, monkeypatch, "chart.png")
    adapter = _adapter()

    await GatewayRunner._deliver_media_from_response(
        _fake_runner({}),
        f"Here is the chart.\nMEDIA:{media_file}",
        _event(),
        adapter,
    )

    adapter.send_multiple_images.assert_awaited_once()
    images_kwargs = adapter.send_multiple_images.await_args.kwargs
    assert images_kwargs["chat_id"] == "C123CHAN"
    assert str(media_file) in unquote(images_kwargs["images"][0][0])


