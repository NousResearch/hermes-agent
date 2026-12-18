"""Tests for video attachment context notes in gateway turns."""

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource


def _make_runner() -> GatewayRunner:
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig()
    runner.adapters = {}
    runner._has_setup_skill = lambda: False
    return runner


@pytest.mark.asyncio
async def test_video_attachment_adds_path_note_not_document_note(monkeypatch):
    from gateway.run import _build_media_placeholder

    monkeypatch.setenv('TERMINAL_ENV', 'local')
    runner = _make_runner()
    source = SessionSource(platform=Platform.SLACK, chat_id="D123", chat_type="dm")
    event = MessageEvent(
        text="what happens here?",
        message_type=MessageType.VIDEO,
        source=source,
        media_urls=["/tmp/video_clip.mp4"],
        media_types=["video/mp4"],
    )

    result = await runner._prepare_inbound_message_text(event=event, source=source, history=[])

    assert result and "/tmp/video_clip.mp4" in result
    assert "The user sent a document" not in result
    assert "/tmp/video_clip.mp4" in _build_media_placeholder(event)
