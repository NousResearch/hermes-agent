"""``[[as_document]]`` keeps a video a file on every gateway delivery path.

Each path used to send every video extension with ``send_video`` whatever the directive said (it only
forced images), so a requested original arrived as a recompressed video message.
"""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent
from gateway.run_notifications import GatewayNotificationsMixin
from gateway.session import SessionSource
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.standalone import _telegram_send_one_media


@pytest.fixture()
def clip(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.platforms.base.MEDIA_DELIVERY_SAFE_ROOTS", (tmp_path,))
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"\x00\x00\x00\x1cftyp" + b"\x00" * 32)
    return str(path)


@pytest.fixture()
def adapter():
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    adapter.send = AsyncMock(return_value=SendResult(success=True))
    adapter.send_video = AsyncMock(return_value=SendResult(success=True))
    adapter.send_document = AsyncMock(return_value=SendResult(success=True))
    return adapter


def _event():
    return MessageEvent(text="", source=SessionSource(platform=Platform.TELEGRAM, chat_id="12345"))


async def _final_reply(adapter, clip, directive):
    await adapter._deliver_media_attachments(
        _event(), [(clip, False)], [], force_document_attachments=bool(directive), human_delay=0,
        metadata={}, record_delivery=lambda _result: None)


async def _streamed_reply(adapter, clip, directive):
    await GatewayNotificationsMixin()._deliver_media_from_response(
        f"Here it is.\nMEDIA:{clip}\n{directive}", _event(), adapter, thread_metadata={})


async def _background_task(adapter, clip, directive):
    from tests.gateway.test_background_command import _make_runner

    runner = _make_runner()
    runner.adapters[Platform.TELEGRAM] = adapter
    agent = MagicMock()
    agent.run_conversation.return_value = {"final_response": f"Done.\nMEDIA:{clip}\n{directive}", "messages": []}
    with patch("gateway.run._resolve_runtime_agent_kwargs", return_value={"api_key": "test-key"}), \
         patch("gateway.run._load_gateway_config", return_value={}), \
         patch("run_agent.AIAgent", return_value=agent):
        await runner._run_background_task("render", _event().source, "bg_test")


@pytest.mark.asyncio
@pytest.mark.parametrize("deliver", [_final_reply, _streamed_reply, _background_task])
async def test_video_is_a_document_only_when_asked_for(adapter, clip, deliver):
    await deliver(adapter, clip, "[[as_document]]")
    adapter.send_video.assert_not_awaited()
    assert adapter.send_document.await_args.kwargs["file_path"] == clip

    adapter.send_document.reset_mock()
    await deliver(adapter, clip, "")
    adapter.send_document.assert_not_awaited()
    adapter.send_video.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("deliver", [_streamed_reply, _background_task])
async def test_platform_without_file_messages_still_sends_the_video(adapter, clip, deliver):
    """LINE has none: the inherited send_document would post a failure notice instead of the video."""
    adapter.send_document = BasePlatformAdapter.send_document.__get__(adapter)
    await deliver(adapter, clip, "[[as_document]]")
    adapter.send_video.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("name, stays_a_file", [("clip.mp4", True), ("notes.pdf", None)])
async def test_telegram_is_told_not_to_turn_the_file_back_into_a_video(tmp_path, name, stays_a_file):
    """sendDocument inspects the upload by default; an ordinary document keeps that (and its preview)."""
    path = tmp_path / name
    path.write_bytes(b"\x00" * 32)
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    adapter._bot = SimpleNamespace(send_document=AsyncMock(return_value=SimpleNamespace(message_id=1)))
    assert (await adapter.send_document("12345", str(path))).success
    assert adapter._bot.send_document.await_args.kwargs.get("disable_content_type_detection") is stays_a_file

    bot = SimpleNamespace(send_document=AsyncMock(return_value=SimpleNamespace(message_id=1)))
    await _telegram_send_one_media(
        bot, "1", str(path), False, caption=None, parse_mode=None, has_html=False, thread_kwargs={},
        force_document=True)
    assert bot.send_document.await_args.kwargs.get("disable_content_type_detection") is stays_a_file
