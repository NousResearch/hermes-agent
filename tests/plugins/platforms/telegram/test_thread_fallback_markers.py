"""Senders report when a dead topic route fell back to the chat root.

Cron clears the dead origin thread from these markers. The standalone Telegram sender, the live
adapter's media senders and the gateway outbound result dicts must all carry
``thread_fallback`` + ``requested_thread_id`` so every delivery lane can forget it.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base import SendResult


class _BadRequest(Exception):
    """PTB's permanent BadRequest shape (class name read by the adapter's classifiers)."""


def test_standalone_text_thread_fallback_reports_marker(monkeypatch):
    from plugins.platforms.telegram.standalone import _send_telegram
    from tests.tools.test_telegram_send_message_chunk_mdv2 import _install_telegram_mock, _no_proxy

    _no_proxy(monkeypatch)
    delivered = []

    async def send_message(**kwargs):
        if kwargs.get("message_thread_id") is not None:
            raise _BadRequest("Bad Request: message thread not found")
        delivered.append(kwargs)
        return SimpleNamespace(message_id=42)

    bot = MagicMock()
    bot.send_message = AsyncMock(side_effect=send_message)
    _install_telegram_mock(monkeypatch, MagicMock(return_value=bot))

    result = asyncio.run(_send_telegram("tok", "167384518", "Nightly report.", thread_id="631677"))

    assert result["success"] is True, result
    assert result["thread_fallback"] is True
    assert result["requested_thread_id"] == 631677
    assert len(delivered) == 1 and "message_thread_id" not in delivered[0]


def test_standalone_media_thread_fallback_reports_marker(monkeypatch, tmp_path):
    from plugins.platforms.telegram.standalone import _send_telegram
    from tests.tools.test_telegram_send_message_chunk_mdv2 import _install_telegram_mock, _no_proxy

    _no_proxy(monkeypatch)
    media = tmp_path / "report.pdf"
    media.write_bytes(b"%PDF-1.4")
    delivered = []

    async def send_document(**kwargs):
        if kwargs.get("message_thread_id") is not None:
            raise _BadRequest("Bad Request: message thread not found")
        delivered.append(kwargs)
        return SimpleNamespace(message_id=43)

    bot = MagicMock()
    bot.send_document = AsyncMock(side_effect=send_document)
    _install_telegram_mock(monkeypatch, MagicMock(return_value=bot))

    result = asyncio.run(_send_telegram(
        "tok", "167384518", "", media_files=[(str(media), False)], thread_id="631677"))

    assert result["success"] is True, result
    assert result["thread_fallback"] is True
    assert result["requested_thread_id"] == 631677
    assert len(delivered) == 1 and "message_thread_id" not in delivered[0]


@pytest.mark.asyncio
async def test_live_adapter_media_thread_fallback_reports_marker(tmp_path):
    from plugins.platforms.telegram.adapter import TelegramAdapter

    class _Bot:
        def __init__(self):
            self.calls = []

        async def send_document(self, **kwargs):
            self.calls.append(kwargs)
            if kwargs.get("message_thread_id") is not None:
                raise _BadRequest("Bad Request: message thread not found")
            return SimpleNamespace(message_id=77)

    media = tmp_path / "report.pdf"
    media.write_bytes(b"%PDF-1.4")
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    bot = adapter._bot = _Bot()

    result = await adapter.send_document("167384518", str(media), metadata={"thread_id": "631677"})

    assert result.success is True, result.error
    assert result.raw_response == {"thread_fallback": True, "requested_thread_id": 631677}
    # one same-thread flake retry, then the chat-root fallback
    assert [call.get("message_thread_id") for call in bot.calls] == [631677, 631677, None]


def test_send_media_via_adapter_surfaces_thread_fallback(tmp_path, monkeypatch):
    from concurrent.futures import Future

    from cron.scheduler_delivery_media import _send_media_via_adapter
    from gateway.platforms.base import BasePlatformAdapter

    media = tmp_path / "report.pdf"
    media.write_bytes(b"%PDF-1.4")
    adapter = MagicMock()
    adapter.platform = None
    adapter.send_document = AsyncMock()

    def fake_run_coro(coro, _loop):
        coro.close()
        completed = Future()
        completed.set_result(SendResult(
            success=True, message_id="1",
            raw_response={"thread_fallback": True, "requested_thread_id": 631677}))
        return completed

    monkeypatch.setattr("asyncio.run_coroutine_threadsafe", fake_run_coro)
    monkeypatch.setattr(BasePlatformAdapter, "filter_media_delivery_paths",
                        staticmethod(lambda files, **_kw: files))
    monkeypatch.setattr("gateway.platforms.base.validate_media_delivery_path", lambda path: path)
    job = {"id": "j1"}

    errors = _send_media_via_adapter(
        adapter, "167384518", [(str(media), False)], {"thread_id": "631677"}, MagicMock(), job)

    assert errors == []
    assert job["_media_thread_fallback"] == 631677


@pytest.mark.asyncio
async def test_outbound_send_preserves_thread_fallback_marker():
    from gateway.outbound import send as outbound_send

    adapter = MagicMock()

    async def fake_send(chat_id, content, metadata=None):
        return SendResult(success=True, message_id="9", raw_response={
            "thread_fallback": True, "requested_thread_id": 631677})

    adapter.send = AsyncMock(side_effect=fake_send)
    runner = MagicMock()
    runner._gateway_loop = None
    with patch.object(outbound_send, "_live_adapter", return_value=(runner, adapter)):
        result = await outbound_send._send_via_adapter(
            "telegram", SimpleNamespace(), "167384518", "hi", thread_id="631677")

    assert result == {
        "success": True, "message_id": "9",
        "thread_fallback": True, "requested_thread_id": 631677,
    }


@pytest.mark.asyncio
async def test_album_chunk_thread_fallback_reports_marker():
    """A stale forum topic retried without message_thread_id marks the chunk metadata so
    ``send_photo_album`` exposes it to cron."""
    from plugins.platforms.telegram.telegram_album import _send_chunk

    class _AlbumAdapter:
        name = "telegram-test"

        def __init__(self):
            self.pruned = []
            self.bot_calls = []
            bot_calls = self.bot_calls

            class _Bot:
                async def send_media_group(inner_self, **kwargs):
                    bot_calls.append(kwargs)
                    if kwargs.get("message_thread_id") is not None:
                        raise _BadRequest("Bad Request: message thread not found")
                    return SimpleNamespace(message_id=1)

            self._bot = _Bot()

        @staticmethod
        def _media_send_kwargs(chat_id, reply_to, metadata):
            thread_id = (metadata or {}).get("thread_id")
            return None, {"chat_id": chat_id, "read_timeout": 60,
                          **({"message_thread_id": int(thread_id)} if thread_id else {})}

        async def _send_with_dm_topic_reply_anchor_retry(self, send_fn, kwargs, metadata, label, **extra):
            return await send_fn(**kwargs)

        @staticmethod
        def _is_bad_request_error(error):
            return isinstance(error, _BadRequest)

        @staticmethod
        def _is_thread_not_found_error(error):
            return "thread not found" in str(error).lower()

        @staticmethod
        def _metadata_thread_id(metadata):
            return (metadata or {}).get("thread_id")

        @staticmethod
        def _dm_topic_fallback(metadata):
            return False

        def _prune_stale_dm_topic_binding(self, chat_id, stale, metadata=None):
            self.pruned.append((chat_id, stale))

    adapter = _AlbumAdapter()
    metadata = await _send_chunk(adapter, "167384518", [], [], {"thread_id": "631677"})

    assert isinstance(metadata, dict)
    assert metadata["thread_fallback"] is True
    assert metadata["requested_thread_id"] == "631677"
    assert "thread_id" not in metadata
    assert [call.get("message_thread_id") for call in adapter.bot_calls] == [631677, None]
    assert adapter.pruned == [("167384518", "631677")]


@pytest.mark.asyncio
async def test_album_chunk_dm_topic_inner_ladder_clears_dead_thread_for_next_chunk():
    """The live adapter's own DM-topic ladder reports thread_fallback and retries at the chat root.
    ``_send_chunk`` must return metadata without the dead route so later chunks and per-photo sends
    go straight to the root instead of replaying the same retries."""
    from plugins.platforms.telegram.adapter import TelegramAdapter
    from plugins.platforms.telegram.telegram_album import _send_chunk

    class _Bot:
        def __init__(self):
            self.calls = []

        async def send_media_group(self, **kwargs):
            self.calls.append(kwargs)
            if kwargs.get("reply_to_message_id"):
                raise _BadRequest("Bad Request: message to be replied not found")
            if kwargs.get("message_thread_id") or kwargs.get("direct_messages_topic_id"):
                raise _BadRequest("Bad Request: message thread not found")
            return [SimpleNamespace(message_id=1)]

    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    bot = adapter._bot = _Bot()
    metadata = {
        "thread_id": "20197",
        "direct_messages_topic_id": "20197",
        "telegram_dm_topic_reply_fallback": True,
        "telegram_reply_to_message_id": "462",
    }

    returned = await _send_chunk(adapter, "167384518", [], [], dict(metadata))

    assert isinstance(returned, dict)
    assert returned["thread_fallback"] is True
    assert returned["requested_thread_id"] == 20197
    assert "thread_id" not in returned and "message_thread_id" not in returned
    assert "direct_messages_topic_id" not in returned
    assert "telegram_reply_to_message_id" not in returned
    # anchor dropped, same-thread flake retried once, then the chat root
    assert [(call.get("message_thread_id"), call.get("reply_to_message_id")) for call in bot.calls] == [
        (20197, 462), (20197, None), (20197, None), (None, None)]

    bot.calls.clear()
    returned_again = await _send_chunk(adapter, "167384518", [], [], returned)

    assert isinstance(returned_again, dict)
    # The next chunk lands at the chat root on its first call: no dead thread, native topic or anchor.
    assert len(bot.calls) == 1
    assert bot.calls[0].get("message_thread_id") is None
    assert bot.calls[0].get("direct_messages_topic_id") is None
    assert bot.calls[0].get("reply_to_message_id") is None
    assert returned_again["thread_fallback"] is True
    assert returned_again["requested_thread_id"] == 20197
