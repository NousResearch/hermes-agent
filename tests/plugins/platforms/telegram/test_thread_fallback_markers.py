"""Senders report when a dead topic route fell back to the chat root.

Cron clears the dead origin thread from these markers. The standalone Telegram sender, the live
adapter's media senders and the gateway outbound result dicts must all carry
``thread_fallback`` + ``requested_thread_id`` so every delivery lane can forget it.
"""

from __future__ import annotations

import asyncio
import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base import SendResult


class _FakeInputMediaPhoto:
    def __init__(self, media, caption=None, **kwargs):
        self.media = media
        self.caption = caption
        self.kwargs = kwargs


@pytest.fixture
def fake_telegram_input_media(monkeypatch):
    """Inject the SDK's InputMediaPhoto so albums run the media-group path (the test env has no PTB)."""
    fake = types.ModuleType("telegram")
    fake.InputMediaPhoto = _FakeInputMediaPhoto
    monkeypatch.setitem(sys.modules, "telegram", fake)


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


def test_send_media_via_adapter_surfaces_thread_fallback_on_failed_result(tmp_path, monkeypatch):
    """F1: a failure result that still proves the topic gone keeps the dead-topic marker."""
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
            success=False, error="flood control", retryable=True,
            raw_response={"thread_fallback": True, "requested_thread_id": 631677}))
        return completed

    monkeypatch.setattr("asyncio.run_coroutine_threadsafe", fake_run_coro)
    monkeypatch.setattr(BasePlatformAdapter, "filter_media_delivery_paths",
                        staticmethod(lambda files, **_kw: files))
    monkeypatch.setattr("gateway.platforms.base.validate_media_delivery_path", lambda path: path)
    job = {"id": "j1"}

    errors = _send_media_via_adapter(
        adapter, "167384518", [(str(media), False)], {"thread_id": "631677"}, MagicMock(), job)

    assert job["_media_thread_fallback"] == 631677
    assert any("media send failed" in error and "flood control" in error for error in errors)


@pytest.mark.asyncio
async def test_outbound_media_send_keeps_thread_fallback_marker_on_later_failure(tmp_path):
    """F1: a later media upload failing after a dead-topic fallback keeps the marker on the error."""
    from gateway.outbound import send as outbound_send

    first, second = tmp_path / "a.pdf", tmp_path / "b.pdf"
    for path in (first, second):
        path.write_bytes(b"%PDF-1.4")

    class _Adapter:
        def __init__(self):
            self.calls = 0

        async def send_document(self, chat_id, path, caption=None, reply_to=None, metadata=None):
            self.calls += 1
            if self.calls == 1:
                return SendResult(success=True, message_id="7", raw_response={
                    "thread_fallback": True, "requested_thread_id": 631677})
            return SendResult(success=False, error="flood control")

    result = await outbound_send._send_live_adapter_media(
        _Adapter(), "167384518", "", [(str(first), False), (str(second), False)], thread_id="631677")

    assert "error" in result and "flood control" in result["error"]
    assert result["thread_fallback"] is True
    assert result["requested_thread_id"] == 631677


@pytest.mark.asyncio
async def test_outbound_media_send_surfaces_marker_from_failed_upload(tmp_path):
    """F1: the failing upload itself can prove the dead topic (e.g. flood after root fallback)."""
    from gateway.outbound import send as outbound_send

    media = tmp_path / "report.pdf"
    media.write_bytes(b"%PDF-1.4")

    class _Adapter:
        async def send_document(self, chat_id, path, caption=None, reply_to=None, metadata=None):
            return SendResult(success=False, error="flood control", raw_response={
                "thread_fallback": True, "requested_thread_id": 631677})

    result = await outbound_send._send_live_adapter_media(
        _Adapter(), "167384518", "", [(str(media), False)], thread_id="631677")

    assert "error" in result and "flood control" in result["error"]
    assert result["thread_fallback"] is True
    assert result["requested_thread_id"] == 631677


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["empty-descriptor", "missing-file", "unsupported-method"])
async def test_outbound_media_send_keeps_marker_on_descriptor_error(tmp_path, case):
    """F1: every error return after a text fallback keeps the already-collected marker."""
    from gateway.outbound import send as outbound_send

    class _Adapter:
        async def send(self, chat_id, content, metadata=None):
            return SendResult(success=True, message_id="9", raw_response={
                "thread_fallback": True, "requested_thread_id": 631677})

    if case == "empty-descriptor":
        descriptor, expected = ("", False), "invalid media descriptor"
    elif case == "missing-file":
        descriptor, expected = (str(tmp_path / "missing.pdf"), False), "was not found"
    else:
        media = tmp_path / "report.pdf"
        media.write_bytes(b"%PDF-1.4")
        descriptor, expected = (str(media), False), "does not implement native"

    result = await outbound_send._send_live_adapter_media(
        _Adapter(), "167384518", "caption " * 600, [descriptor], thread_id="631677")

    assert expected in result["error"]
    assert result["thread_fallback"] is True
    assert result["requested_thread_id"] == 631677


def test_standalone_long_reply_thread_fallback_reports_marker(monkeypatch):
    """F2: a long reply delivered as a file keeps the upload's dead-topic marker."""
    from plugins.platforms.telegram.standalone import _send_telegram
    from tests.tools.test_telegram_send_message_chunk_mdv2 import _install_telegram_mock, _no_proxy

    _no_proxy(monkeypatch)
    delivered = []

    async def send_document(**kwargs):
        if kwargs.get("message_thread_id") is not None:
            raise _BadRequest("Bad Request: message thread not found")
        delivered.append(kwargs)
        return SimpleNamespace(message_id=44)

    bot = MagicMock()
    bot.send_document = AsyncMock(side_effect=send_document)
    _install_telegram_mock(monkeypatch, MagicMock(return_value=bot))

    result = asyncio.run(_send_telegram("tok", "167384518", "word " * 8000, thread_id="631677"))

    assert result["success"] is True, result
    assert result["thread_fallback"] is True
    assert result["requested_thread_id"] == 631677
    assert len(delivered) == 1 and "message_thread_id" not in delivered[0]


def test_standalone_long_reply_anchor_dropped_reports_marker(monkeypatch):
    """F2: a long reply file that only dropped a deleted reply anchor keeps anchor_dropped."""
    from plugins.platforms.telegram.adapter import TelegramAdapter
    from plugins.platforms.telegram.standalone import _send_telegram
    from tests.tools.test_telegram_send_message_chunk_mdv2 import _install_telegram_mock, _no_proxy

    _no_proxy(monkeypatch)

    async def send_reply_document(self, chat_id, file_path, caption=None, file_name=None,
                                  reply_to=None, metadata=None):
        return SendResult(success=True, message_id="44", raw_response={"anchor_dropped": True})

    monkeypatch.setattr(TelegramAdapter, "send_reply_document", send_reply_document)
    bot = MagicMock()
    _install_telegram_mock(monkeypatch, MagicMock(return_value=bot))

    result = asyncio.run(_send_telegram("tok", "167384518", "word " * 8000, thread_id="631677"))

    assert result["success"] is True, result
    assert result.get("anchor_dropped") is True
    assert not result.get("thread_fallback")


@pytest.mark.asyncio
async def test_document_base_fallback_failure_keeps_thread_fallback_marker(tmp_path, monkeypatch):
    """Finding 1: a base-fallback failure exit keeps the dead-topic marker."""
    from gateway.platforms.base import BasePlatformAdapter
    from plugins.platforms.telegram.adapter import TelegramAdapter

    class _Bot:
        async def send_document(self, **kwargs):
            if kwargs.get("message_thread_id") is not None:
                raise _BadRequest("Bad Request: message thread not found")
            raise _BadRequest("Bad Request: chat not found")

    async def base_send_document(self, *args, **kwargs):
        return SendResult(success=False, error="base notice failed")

    monkeypatch.setattr(BasePlatformAdapter, "send_document", base_send_document)
    media = tmp_path / "report.pdf"
    media.write_bytes(b"%PDF-1.4")
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    adapter._bot = _Bot()

    result = await adapter.send_document("167384518", str(media), metadata={"thread_id": "631677"})

    assert result.success is False
    assert result.raw_response == {"thread_fallback": True, "requested_thread_id": 631677}


@pytest.mark.asyncio
async def test_voice_base_fallback_failure_keeps_thread_fallback_marker(tmp_path, monkeypatch):
    """Finding 1: send_voice's base-fallback failure keeps the dead-topic marker."""
    from gateway.platforms.base import BasePlatformAdapter
    from plugins.platforms.telegram.adapter import TelegramAdapter

    class _Bot:
        async def send_voice(self, **kwargs):
            if kwargs.get("message_thread_id") is not None:
                raise _BadRequest("Bad Request: message thread not found")
            raise _BadRequest("Bad Request: chat not found")

    async def base_send_voice(self, *args, **kwargs):
        return SendResult(success=False, error="base voice failed")

    monkeypatch.setattr(BasePlatformAdapter, "send_voice", base_send_voice)
    audio = tmp_path / "note.ogg"
    audio.write_bytes(b"OggS")
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    adapter._bot = _Bot()

    result = await adapter.send_voice("167384518", str(audio), metadata={"thread_id": "631677"})

    assert result.success is False
    assert result.raw_response == {"thread_fallback": True, "requested_thread_id": 631677}


@pytest.mark.asyncio
async def test_animation_photo_fallback_failure_keeps_thread_fallback_marker(monkeypatch):
    """Finding 1: send_animation falling back to send_image keeps the dead-topic marker."""
    from plugins.platforms.telegram.adapter import TelegramAdapter

    class _Bot:
        async def send_animation(self, **kwargs):
            if kwargs.get("message_thread_id") is not None:
                raise _BadRequest("Bad Request: message thread not found")
            raise _BadRequest("Bad Request: chat not found")

    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    adapter._bot = _Bot()

    async def failed_image(*args, **kwargs):
        return SendResult(success=False, error="photo fallback failed")

    monkeypatch.setattr(adapter, "send_image", failed_image)

    result = await adapter.send_animation(
        "167384518", "https://example.com/a.gif", metadata={"thread_id": "631677"})

    assert result.success is False
    assert result.raw_response == {"thread_fallback": True, "requested_thread_id": 631677}


@pytest.mark.asyncio
async def test_image_base_fallback_failure_keeps_thread_fallback_marker(monkeypatch):
    """Finding 1: send_image's base-fallback failure keeps the dead-topic marker."""
    from gateway.platforms.base import BasePlatformAdapter
    from plugins.platforms.telegram.adapter import TelegramAdapter
    from utils import url_safety

    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    adapter._bot = MagicMock()

    async def failed_media(*args, thread_fallback=None, **kwargs):
        if thread_fallback is not None:
            thread_fallback["thread_fallback"] = True
            thread_fallback.setdefault("requested_thread_id", 631677)
        raise RuntimeError("upload failed")

    async def base_send_image(self, *args, **kwargs):
        return SendResult(success=False, error="base image failed")

    def unavailable_client(*args, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(url_safety, "is_safe_url", lambda _url: True)
    monkeypatch.setattr(url_safety, "create_ssrf_safe_async_client", unavailable_client)
    monkeypatch.setattr(BasePlatformAdapter, "send_image", base_send_image)
    monkeypatch.setattr(adapter, "_send_media", failed_media)

    result = await adapter.send_image(
        "167384518", "https://example.com/a.png", metadata={"thread_id": "631677"})

    assert result.success is False
    assert result.raw_response == {"thread_fallback": True, "requested_thread_id": 631677}


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", [
    {"thread_fallback": True, "requested_thread_id": 631677},
    {"anchor_dropped": True},
], ids=["thread-fallback", "anchor-dropped"])
async def test_long_reply_file_preserves_route_markers(raw):
    """F2: the reply-file upload's route markers survive into the file SendResult."""
    from gateway.platforms.helpers import _file_result

    class _Adapter:
        REPLY_FILE_MAX_BYTES = 8 * 1024 * 1024

        async def send_reply_document(self, chat_id, path, caption=None, file_name=None,
                                      reply_to=None, metadata=None):
            return SendResult(success=True, message_id="42", raw_response=dict(raw))

    result = await _file_result(_Adapter(), "167384518", "hello", None, {"thread_id": "631677"})

    assert result is not None and result.success is True
    assert result.raw_response["sent_as_file"] is True
    for key, value in raw.items():
        assert result.raw_response.get(key) == value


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


@pytest.mark.asyncio
async def test_album_chunk_failure_after_topic_fallback_cleans_per_photo_route(tmp_path, fake_telegram_input_media):
    """A chunk that raises after the DM-topic ladder dropped the dead route still hands the cleaned
    metadata and marker to the caller's per-photo fallback: no dead-route replay and cron still
    clears the dead origin."""
    from plugins.platforms.telegram.adapter import TelegramAdapter
    from plugins.platforms.telegram.telegram_album import send_photo_album

    paths = [tmp_path / f"p{i}.png" for i in range(2)]
    for path in paths:
        path.write_bytes(b"png-data")

    class _Bot:
        def __init__(self):
            self.group_calls = []
            self.photo_calls = []

        async def send_media_group(self, **kwargs):
            self.group_calls.append(kwargs)
            if kwargs.get("reply_to_message_id"):
                raise _BadRequest("Bad Request: message to be replied not found")
            if kwargs.get("message_thread_id") or kwargs.get("direct_messages_topic_id"):
                raise _BadRequest("Bad Request: message thread not found")
            raise _BadRequest("Bad Request: CHAT_WRITE_FORBIDDEN")  # the root retry fails differently

        async def send_photo(self, **kwargs):
            self.photo_calls.append(kwargs)
            if kwargs.get("reply_to_message_id"):
                raise _BadRequest("Bad Request: message to be replied not found")
            if kwargs.get("message_thread_id") or kwargs.get("direct_messages_topic_id"):
                raise _BadRequest("Bad Request: message thread not found")
            return SimpleNamespace(message_id=1)

    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    bot = adapter._bot = _Bot()
    metadata = {
        "thread_id": "20197",
        "direct_messages_topic_id": "20197",
        "telegram_dm_topic_reply_fallback": True,
        "telegram_reply_to_message_id": "462",
    }

    result = await send_photo_album(
        adapter, "167384518", [(f"file://{path}", None) for path in paths], metadata=dict(metadata))

    assert result.success is True, result.error
    assert result.raw_response["thread_fallback"] is True
    assert result.raw_response["requested_thread_id"] == 20197
    # The chunk itself walked anchor -> same thread -> root once (and the root retry failed).
    assert [(call.get("message_thread_id"), call.get("reply_to_message_id")) for call in bot.group_calls] == [
        (20197, 462), (20197, None), (20197, None), (None, None)]
    # The per-photo fallback went straight to the chat root: no dead-route replay, no retries.
    assert len(bot.photo_calls) == 2
    assert all(call.get("message_thread_id") is None and call.get("direct_messages_topic_id") is None
               and call.get("reply_to_message_id") is None for call in bot.photo_calls)


@pytest.mark.asyncio
async def test_album_per_photo_fallback_discovers_dead_topic_reports_marker_and_cleans_route(
        tmp_path, fake_telegram_input_media):
    """A media-group refusal (PHOTO_INVALID_DIMENSIONS) falls back per-photo; the dead-topic ladder
    the first photo walks must clean the route for the next photo and surface the marker to cron."""
    from plugins.platforms.telegram.adapter import TelegramAdapter
    from plugins.platforms.telegram.telegram_album import send_photo_album

    paths = [tmp_path / f"p{i}.png" for i in range(2)]
    for path in paths:
        path.write_bytes(b"png-data")

    class _Bot:
        def __init__(self):
            self.group_calls = []
            self.photo_calls = []

        async def send_media_group(self, **kwargs):
            self.group_calls.append(kwargs)
            raise _BadRequest("Bad Request: PHOTO_INVALID_DIMENSIONS")

        async def send_photo(self, **kwargs):
            self.photo_calls.append(kwargs)
            if kwargs.get("reply_to_message_id"):
                raise _BadRequest("Bad Request: message to be replied not found")
            if kwargs.get("message_thread_id") or kwargs.get("direct_messages_topic_id"):
                raise _BadRequest("Bad Request: message thread not found")
            return SimpleNamespace(message_id=1)

    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    bot = adapter._bot = _Bot()
    metadata = {
        "thread_id": "20197",
        "direct_messages_topic_id": "20197",
        "telegram_dm_topic_reply_fallback": True,
        "telegram_reply_to_message_id": "462",
    }

    result = await send_photo_album(
        adapter, "167384518", [(f"file://{path}", None) for path in paths], metadata=dict(metadata))

    assert result.success is True, result.error
    assert result.raw_response is not None
    assert result.raw_response["thread_fallback"] is True
    assert result.raw_response["requested_thread_id"] == 20197
    # The refused media group hit the dead route once; photo 1 walked anchor -> same thread -> root,
    # and photo 2 went straight to the chat root instead of replaying the dead route first.
    assert [(call.get("message_thread_id"), call.get("reply_to_message_id")) for call in bot.group_calls] == [
        (20197, 462)]
    assert [(call.get("message_thread_id"), call.get("reply_to_message_id")) for call in bot.photo_calls] == [
        (20197, 462), (20197, None), (20197, None), (None, None), (None, None)]
    assert all(call.get("direct_messages_topic_id") is None for call in bot.photo_calls)


@pytest.mark.asyncio
async def test_album_per_photo_anchor_only_fallback_cleans_route_without_thread_fallback(
        tmp_path, fake_telegram_input_media):
    """A media-group refusal falls back per-photo on a live topic whose reply anchor was deleted:
    the first photo's anchor drop must strip the anchor for later photos without a dead-topic marker."""
    from plugins.platforms.telegram.adapter import TelegramAdapter
    from plugins.platforms.telegram.telegram_album import send_photo_album

    paths = [tmp_path / f"p{i}.png" for i in range(2)]
    for path in paths:
        path.write_bytes(b"png-data")

    class _Bot:
        def __init__(self):
            self.group_calls = []
            self.photo_calls = []

        async def send_media_group(self, **kwargs):
            self.group_calls.append(kwargs)
            raise _BadRequest("Bad Request: PHOTO_INVALID_DIMENSIONS")

        async def send_photo(self, **kwargs):
            self.photo_calls.append(kwargs)
            if kwargs.get("reply_to_message_id"):
                raise _BadRequest("Bad Request: message to be replied not found")
            return SimpleNamespace(message_id=1)

    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    bot = adapter._bot = _Bot()
    metadata = {
        "thread_id": "20197",
        "telegram_dm_topic_reply_fallback": True,
        "telegram_reply_to_message_id": "462",
    }

    result = await send_photo_album(
        adapter, "167384518", [(f"file://{path}", None) for path in paths], metadata=dict(metadata))

    assert result.success is True, result.error
    raw = result.raw_response or {}
    assert not raw.get("thread_fallback")
    assert "requested_thread_id" not in raw
    assert [(call.get("message_thread_id"), call.get("reply_to_message_id")) for call in bot.group_calls] == [
        (20197, 462)]
    # Photo 1 dropped the deleted anchor once; photo 2 goes straight to the live topic without it.
    assert [(call.get("message_thread_id"), call.get("reply_to_message_id")) for call in bot.photo_calls] == [
        (20197, 462), (20197, None), (20197, None)]


@pytest.mark.asyncio
async def test_album_per_photo_ambiguous_after_topic_fallback_reports_marker_and_cleans_route(
        tmp_path, fake_telegram_input_media):
    """A per-photo send that proves the topic gone, then loses the chat-root upload reply, is
    ambiguous: it must still report the dead-topic marker and clean the route for later photos."""
    from plugins.platforms.telegram.adapter import TelegramAdapter
    from plugins.platforms.telegram.telegram_album import send_photo_album

    class _TimedOut(Exception):
        pass

    paths = [tmp_path / f"p{i}.png" for i in range(2)]
    for path in paths:
        path.write_bytes(b"png-data")

    class _Bot:
        def __init__(self):
            self.group_calls = []
            self.photo_calls = []

        async def send_media_group(self, **kwargs):
            self.group_calls.append(kwargs)
            raise _BadRequest("Bad Request: PHOTO_INVALID_DIMENSIONS")

        async def send_photo(self, **kwargs):
            self.photo_calls.append(kwargs)
            if kwargs.get("reply_to_message_id"):
                raise _BadRequest("Bad Request: message to be replied not found")
            if kwargs.get("message_thread_id") or kwargs.get("direct_messages_topic_id"):
                raise _BadRequest("Bad Request: message thread not found")
            raise _TimedOut("Timed out")  # the chat-root upload may have landed: ambiguous

    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    bot = adapter._bot = _Bot()
    metadata = {
        "thread_id": "20197",
        "direct_messages_topic_id": "20197",
        "telegram_dm_topic_reply_fallback": True,
        "telegram_reply_to_message_id": "462",
    }

    result = await send_photo_album(
        adapter, "167384518", [(f"file://{path}", None) for path in paths], metadata=dict(metadata))

    assert result.success is True, result.error
    assert result.raw_response["ambiguous"] is True
    assert result.raw_response["thread_fallback"] is True
    assert result.raw_response["requested_thread_id"] == 20197
    # Photo 1 walked the dead-topic ladder and lost the root upload reply; photo 2 went straight
    # to the chat root with no dead route replay.
    assert [(call.get("message_thread_id"), call.get("reply_to_message_id")) for call in bot.photo_calls] == [
        (20197, 462), (20197, None), (20197, None), (None, None), (None, None)]
    assert all(call.get("direct_messages_topic_id") is None for call in bot.photo_calls)


@pytest.mark.asyncio
async def test_animation_batch_thread_fallback_reports_marker(fake_telegram_input_media):
    """A GIF-only batch surfaces the dead-topic fallback marker from ``send_animation`` and the next
    GIF goes straight to the chat root."""
    from plugins.platforms.telegram.adapter import TelegramAdapter

    class _Bot:
        def __init__(self):
            self.calls = []

        async def send_animation(self, **kwargs):
            self.calls.append(kwargs)
            if kwargs.get("message_thread_id") or kwargs.get("direct_messages_topic_id"):
                raise _BadRequest("Bad Request: message thread not found")
            return SimpleNamespace(message_id=5)

    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    bot = adapter._bot = _Bot()

    result = await adapter.send_multiple_images(
        "167384518",
        [("https://example.com/a.gif", None), ("https://example.com/b.gif", None)],
        metadata={"thread_id": "631677"})

    assert result.success is True, result.error
    assert result.raw_response == {"thread_fallback": True, "requested_thread_id": 631677}
    assert [call.get("message_thread_id") for call in bot.calls] == [631677, 631677, None, None]


@pytest.mark.asyncio
async def test_album_chunk_anchor_only_fallback_drops_dead_anchor_without_thread_fallback():
    """A deleted reply anchor is dropped for the next chunk while its live topic stays: no false
    dead-topic marker and no anchor retry per chunk."""
    from plugins.platforms.telegram.adapter import TelegramAdapter
    from plugins.platforms.telegram.telegram_album import _send_chunk

    class _Bot:
        def __init__(self):
            self.calls = []

        async def send_media_group(self, **kwargs):
            self.calls.append(kwargs)
            if kwargs.get("reply_to_message_id"):
                raise _BadRequest("Bad Request: message to be replied not found")
            return [SimpleNamespace(message_id=1)]

        async def send_animation(self, **kwargs):
            self.calls.append(kwargs)
            if kwargs.get("reply_to_message_id"):
                raise _BadRequest("Bad Request: message to be replied not found")
            return SimpleNamespace(message_id=2)

    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    bot = adapter._bot = _Bot()
    metadata = {
        "thread_id": "20197",
        "telegram_dm_topic_reply_fallback": True,
        "telegram_reply_to_message_id": "462",
    }

    returned = await _send_chunk(adapter, "167384518", [], [], dict(metadata))

    assert returned["thread_id"] == "20197"
    assert "telegram_reply_to_message_id" not in returned
    assert not returned.get("thread_fallback")
    assert [(call.get("message_thread_id"), call.get("reply_to_message_id")) for call in bot.calls] == [
        (20197, 462), (20197, None)]

    bot.calls.clear()
    returned_again = await _send_chunk(adapter, "167384518", [], [], returned)

    assert len(bot.calls) == 1
    assert bot.calls[0].get("message_thread_id") == 20197
    assert bot.calls[0].get("reply_to_message_id") is None
    assert not returned_again.get("thread_fallback")

    # The single-media ladder records the anchor drop too, without a false dead-topic marker.
    bot.calls.clear()
    result = await adapter.send_animation(
        "167384518", "https://example.com/a.gif", metadata=dict(metadata))
    assert result.success is True, result.error
    assert result.raw_response == {"anchor_dropped": True}
    assert not result.raw_response.get("thread_fallback")
    assert [(call.get("message_thread_id"), call.get("reply_to_message_id")) for call in bot.calls] == [
        (20197, 462), (20197, None)]


@pytest.mark.asyncio
async def test_album_url_photos_ambiguous_after_topic_fallback_reports_marker_and_cleans_route(
        monkeypatch, fake_telegram_input_media):
    """URL photos: a per-photo send that walks the dead-topic ladder then loses the root upload
    reply is ambiguous; the marker must survive so photo 2 does not replay the dead route."""
    from plugins.platforms.telegram.adapter import TelegramAdapter
    from plugins.platforms.telegram.telegram_album import send_photo_album

    monkeypatch.setattr("utils.url_safety.is_safe_url", lambda _url: True)

    class _TimedOut(Exception):
        pass

    class _Bot:
        def __init__(self):
            self.group_calls = []
            self.photo_calls = []

        async def send_media_group(self, **kwargs):
            self.group_calls.append(kwargs)
            raise _BadRequest("Bad Request: PHOTO_INVALID_DIMENSIONS")

        async def send_photo(self, **kwargs):
            self.photo_calls.append(kwargs)
            if kwargs.get("reply_to_message_id"):
                raise _BadRequest("Bad Request: message to be replied not found")
            if kwargs.get("message_thread_id") or kwargs.get("direct_messages_topic_id"):
                raise _BadRequest("Bad Request: message thread not found")
            raise _TimedOut("Timed out")

    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    bot = adapter._bot = _Bot()
    metadata = {
        "thread_id": "20197",
        "direct_messages_topic_id": "20197",
        "telegram_dm_topic_reply_fallback": True,
        "telegram_reply_to_message_id": "462",
    }
    photos = [("https://example.com/a.png", None), ("https://example.com/b.png", None)]
    result = await send_photo_album(adapter, "167384518", photos, metadata=dict(metadata))

    assert result.success is True, result.error
    assert result.raw_response["ambiguous"] is True
    assert result.raw_response["thread_fallback"] is True
    assert result.raw_response["requested_thread_id"] == 20197
    # Photo 1 walked the dead-topic ladder and lost the root upload reply; photo 2 went straight
    # to the chat root with no dead-route replay.
    assert [(call.get("message_thread_id"), call.get("reply_to_message_id")) for call in bot.photo_calls] == [
        (20197, 462), (20197, None), (20197, None), (None, None), (None, None)]
    assert all(call.get("direct_messages_topic_id") is None for call in bot.photo_calls)


@pytest.mark.asyncio
async def test_animation_batch_ambiguous_after_topic_fallback_retains_markers(fake_telegram_input_media):
    """GIF batch: a per-GIF send that walks the dead-topic ladder then loses the root upload reply
    stays ambiguous, keeps the marker, and the next GIF does not replay the dead route."""
    from plugins.platforms.telegram.adapter import TelegramAdapter

    class _TimedOut(Exception):
        pass

    class _Bot:
        def __init__(self):
            self.calls = []

        async def send_animation(self, **kwargs):
            self.calls.append(kwargs)
            if kwargs.get("reply_to_message_id"):
                raise _BadRequest("Bad Request: message to be replied not found")
            if kwargs.get("message_thread_id") or kwargs.get("direct_messages_topic_id"):
                raise _BadRequest("Bad Request: message thread not found")
            raise _TimedOut("Timed out")

    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    bot = adapter._bot = _Bot()
    metadata = {
        "thread_id": "20197",
        "direct_messages_topic_id": "20197",
        "telegram_dm_topic_reply_fallback": True,
        "telegram_reply_to_message_id": "462",
    }

    result = await adapter.send_multiple_images(
        "167384518",
        [("https://example.com/a.gif", None), ("https://example.com/b.gif", None)],
        metadata=dict(metadata))

    assert result.success is True, result.error
    assert result.raw_response == {
        "thread_fallback": True, "requested_thread_id": 20197, "ambiguous": True}
    assert [(call.get("message_thread_id"), call.get("reply_to_message_id")) for call in bot.calls] == [
        (20197, 462), (20197, None), (20197, None), (None, None), (None, None)]


@pytest.mark.asyncio
async def test_voice_ambiguous_after_topic_fallback_retains_marker(tmp_path, monkeypatch):
    """Voice: a dead-topic ladder then a lost root upload reply stays ambiguous and keeps the
    dead-topic marker for cron."""
    from plugins.platforms.telegram import adapter as adapter_mod
    from plugins.platforms.telegram.adapter import TelegramAdapter

    class _TimedOut(Exception):
        pass

    class _Bot:
        def __init__(self):
            self.calls = []

        async def send_voice(self, **kwargs):
            self.calls.append(kwargs)
            if kwargs.get("reply_to_message_id"):
                raise _BadRequest("Bad Request: message to be replied not found")
            if kwargs.get("message_thread_id") or kwargs.get("direct_messages_topic_id"):
                raise _BadRequest("Bad Request: message thread not found")
            raise _TimedOut("Timed out")

    monkeypatch.setattr(adapter_mod, "_probe_voice_duration_seconds", lambda _path: 1)
    audio = tmp_path / "note.ogg"
    audio.write_bytes(b"OggS")
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    bot = adapter._bot = _Bot()
    metadata = {
        "thread_id": "20197",
        "direct_messages_topic_id": "20197",
        "telegram_dm_topic_reply_fallback": True,
        "telegram_reply_to_message_id": "462",
    }

    result = await adapter.send_voice("167384518", str(audio), metadata=dict(metadata))

    assert result.success is True, result.error
    assert result.raw_response["ambiguous"] is True
    assert result.raw_response["thread_fallback"] is True
    assert result.raw_response["requested_thread_id"] == 20197
    assert [(call.get("message_thread_id"), call.get("reply_to_message_id")) for call in bot.calls] == [
        (20197, 462), (20197, None), (20197, None), (None, None)]


@pytest.mark.asyncio
async def test_mixed_animation_anchor_drop_strips_anchor_for_following_photo(
        tmp_path, fake_telegram_input_media):
    """A GIF that reports a dropped reply anchor must also clean the anchor for the photo album
    in the same batch, without claiming the topic itself died."""
    from plugins.platforms.telegram.adapter import TelegramAdapter
    from plugins.platforms.telegram.telegram_album import send_animations

    class _Bot:
        def __init__(self):
            self.anim_calls = []
            self.group_calls = []
            self.photo_calls = []

        async def send_animation(self, **kwargs):
            self.anim_calls.append(kwargs)
            if kwargs.get("reply_to_message_id"):
                raise _BadRequest("Bad Request: message to be replied not found")
            return SimpleNamespace(message_id=1)

        async def send_media_group(self, **kwargs):
            self.group_calls.append(kwargs)
            raise _BadRequest("Bad Request: PHOTO_INVALID_DIMENSIONS")

        async def send_photo(self, **kwargs):
            self.photo_calls.append(kwargs)
            if kwargs.get("reply_to_message_id"):
                raise _BadRequest("Bad Request: message to be replied not found")
            return SimpleNamespace(message_id=2)

    photo = tmp_path / "p.png"
    photo.write_bytes(b"png-data")
    metadata = {
        "thread_id": "20197",
        "telegram_dm_topic_reply_fallback": True,
        "telegram_reply_to_message_id": "462",
    }
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    bot = adapter._bot = _Bot()

    result = await adapter.send_multiple_images(
        "167384518",
        [("https://example.com/a.gif", None), (f"file://{photo}", None)],
        metadata=dict(metadata))

    assert result.success is True, result.error
    assert not (result.raw_response or {}).get("thread_fallback")
    # GIF 1 drops the deleted anchor; GIF 2 and the following photo stay on the live topic
    # without replaying the dead anchor.
    assert [(call.get("message_thread_id"), call.get("reply_to_message_id")) for call in bot.anim_calls] == [
        (20197, 462), (20197, None)]
    assert [(call.get("message_thread_id"), call.get("reply_to_message_id")) for call in bot.photo_calls] == [
        (20197, None)]

    # The animation tracker records the anchor drop without a false dead-topic marker.
    tracker = {}
    bot2 = _Bot()
    adapter2 = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    adapter2._bot = bot2
    await send_animations(
        adapter2, "167384518", [("https://example.com/a.gif", None)], dict(metadata), 0.0,
        thread_fallback=tracker)
    assert tracker == {"anchor_dropped": True}
    assert "thread_fallback" not in tracker


@pytest.mark.asyncio
@pytest.mark.parametrize("success,raw", [
    (False, {"thread_fallback": True, "requested_thread_id": 631677}),
    (True, {"ambiguous": True, "thread_fallback": True, "requested_thread_id": 631677}),
    (False, {"anchor_dropped": True}),
], ids=["failed-thread-fallback", "ambiguous-thread-fallback", "failed-anchor-dropped"])
async def test_failed_reply_file_reports_route_markers(success, raw):
    """Finding 3: a failed/ambiguous reply-file upload still reports the route it fell back from."""
    from gateway.platforms.helpers import send_reply_as_file

    class _Adapter:
        REPLY_FILE_MAX_BYTES = 8 * 1024 * 1024

        async def send_reply_document(self, chat_id, path, caption=None, file_name=None,
                                      reply_to=None, metadata=None):
            return SendResult(success=success, error=None if success else "flood control",
                              raw_response=dict(raw))

    markers = {}
    ids = await send_reply_as_file(_Adapter(), "167384518", "hello", route_markers=markers)

    assert ids is None
    assert markers == {key: raw[key] for key in ("thread_fallback", "requested_thread_id", "anchor_dropped")
                       if key in raw}


@pytest.mark.asyncio
async def test_failed_long_reply_file_logs_route_markers(caplog):
    """Finding 3: _file_result logs the route changes of an upload that failed instead of dropping them."""
    import logging

    from gateway.platforms.helpers import _file_result

    class _Adapter:
        REPLY_FILE_MAX_BYTES = 8 * 1024 * 1024

        async def send_reply_document(self, chat_id, path, caption=None, file_name=None,
                                      reply_to=None, metadata=None):
            return SendResult(success=False, error="flood control", raw_response={
                "thread_fallback": True, "requested_thread_id": 631677})

    with caplog.at_level(logging.WARNING, logger="gateway.platforms.helpers"):
        result = await _file_result(_Adapter(), "167384518", "hello", None, {"thread_id": "631677"})

    assert result is None
    assert "thread_fallback" in caplog.text
    assert "631677" in caplog.text


@pytest.mark.asyncio
async def test_multipart_reply_file_keeps_early_marker_when_a_later_part_fails(caplog):
    """Finding 3: a marker from a successful earlier part survives a later part's failure."""
    import logging

    from gateway.platforms.helpers import _file_result

    class _Adapter:
        REPLY_FILE_MAX_BYTES = 10

        def __init__(self):
            self.calls = 0

        async def send_reply_document(self, chat_id, path, caption=None, file_name=None,
                                      reply_to=None, metadata=None):
            self.calls += 1
            if self.calls == 1:
                return SendResult(success=True, message_id="1", raw_response={
                    "thread_fallback": True, "requested_thread_id": 631677})
            return SendResult(success=False, error="flood control")

    with caplog.at_level(logging.WARNING, logger="gateway.platforms.helpers"):
        result = await _file_result(_Adapter(), "167384518", "line\n" * 10, None, {"thread_id": "631677"})

    assert result is None
    assert "thread_fallback" in caplog.text
    assert "631677" in caplog.text


def test_send_media_via_adapter_ambiguous_fallback_is_not_delivered(tmp_path, monkeypatch):
    """Finding 4: an ambiguous chat-root upload after a dead-topic fallback is not a delivery."""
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
            success=True,
            raw_response={"ambiguous": True, "thread_fallback": True, "requested_thread_id": 631677}))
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
    assert job["_media_ack_lost"] is True
    assert job["_media_thread_fallback_delivered"] is False


def test_send_media_via_adapter_partial_batch_keeps_confirmed_fallback(tmp_path, monkeypatch):
    """Finding 4: a confirmed root fallback on one file survives a later file's failure."""
    from concurrent.futures import Future

    from cron.scheduler_delivery_media import _send_media_via_adapter
    from gateway.platforms.base import BasePlatformAdapter

    first, second = tmp_path / "a.pdf", tmp_path / "b.pdf"
    for path in (first, second):
        path.write_bytes(b"%PDF-1.4")
    adapter = MagicMock()
    adapter.platform = None
    adapter.send_document = AsyncMock()
    results = iter([
        SendResult(success=True, message_id="1", raw_response={
            "thread_fallback": True, "requested_thread_id": 631677}),
        SendResult(success=False, error="flood control"),
    ])

    def fake_run_coro(coro, _loop):
        coro.close()
        completed = Future()
        completed.set_result(next(results))
        return completed

    monkeypatch.setattr("asyncio.run_coroutine_threadsafe", fake_run_coro)
    monkeypatch.setattr(BasePlatformAdapter, "filter_media_delivery_paths",
                        staticmethod(lambda files, **_kw: files))
    monkeypatch.setattr("gateway.platforms.base.validate_media_delivery_path", lambda path: path)
    job = {"id": "j1"}

    errors = _send_media_via_adapter(
        adapter, "167384518", [(str(first), False), (str(second), False)],
        {"thread_id": "631677"}, MagicMock(), job)

    assert any("media send failed" in error and "flood control" in error for error in errors)
    assert job["_media_thread_fallback"] == 631677
    assert job["_media_thread_fallback_delivered"] is True


def test_consume_dead_thread_only_after_a_thread_fallback():
    """F2: an anchor drop or an absent marker never clears the topic route; only thread_fallback does."""
    from plugins.platforms.telegram.standalone import _consume_dead_thread

    for tracker in (None, {"anchor_dropped": True}, {}):
        kwargs = {"message_thread_id": 631677}
        assert _consume_dead_thread(tracker, kwargs) is False
        assert kwargs == {"message_thread_id": 631677}
    kwargs = {"message_thread_id": 631677}
    assert _consume_dead_thread({"thread_fallback": True, "requested_thread_id": 631677}, kwargs) is True
    assert kwargs == {}


def _install_standalone_album_telegram(monkeypatch, bot):
    """Patch the telegram SDK for a standalone send that needs InputMediaPhoto (album path)."""
    from tests.tools.test_telegram_send_message_chunk_mdv2 import _install_telegram_mock

    _install_telegram_mock(monkeypatch, MagicMock(return_value=bot))
    monkeypatch.setattr(sys.modules["telegram"], "InputMediaPhoto", _FakeInputMediaPhoto, raising=False)


def test_standalone_text_fallback_skips_dead_topic_for_album(monkeypatch, tmp_path):
    """F2: a text fallback retires the dead topic, so the album goes to the root without a retry."""
    from plugins.platforms.telegram.standalone import _send_telegram
    from tests.tools.test_telegram_send_message_chunk_mdv2 import _no_proxy

    _no_proxy(monkeypatch)
    photos = [tmp_path / f"p{i}.png" for i in range(2)]
    for path in photos:
        path.write_bytes(b"png-data")
    text_calls, group_calls, photo_calls = [], [], []

    async def send_message(**kwargs):
        text_calls.append(kwargs)
        if kwargs.get("message_thread_id") is not None:
            raise _BadRequest("Bad Request: message thread not found")
        return SimpleNamespace(message_id=21)

    async def send_media_group(**kwargs):
        group_calls.append(kwargs)
        assert kwargs.get("message_thread_id") is None, "album replayed the dead topic"
        return SimpleNamespace(message_id=22)

    async def send_photo(**kwargs):
        photo_calls.append(kwargs)
        return SimpleNamespace(message_id=23)

    bot = MagicMock()
    bot.send_message = AsyncMock(side_effect=send_message)
    bot.send_media_group = AsyncMock(side_effect=send_media_group)
    bot.send_photo = AsyncMock(side_effect=send_photo)
    _install_standalone_album_telegram(monkeypatch, bot)

    result = asyncio.run(_send_telegram(
        "tok", "167384518", "Nightly report.", media_files=[(str(p), False) for p in photos],
        thread_id="631677"))

    assert result["success"] is True, result
    assert result["thread_fallback"] is True
    assert result["requested_thread_id"] == 631677
    assert [call.get("message_thread_id") for call in text_calls] == [631677, None]
    assert len(group_calls) == 1 and group_calls[0].get("message_thread_id") is None
    assert photo_calls == []


def test_standalone_album_fallback_sends_refused_tail_to_root(monkeypatch, tmp_path):
    """F2: an album that proves the topic dead hands the refused photos to the root, not the topic."""
    from plugins.platforms.telegram.standalone import _send_telegram
    from tests.tools.test_telegram_send_message_chunk_mdv2 import _no_proxy

    _no_proxy(monkeypatch)
    photos = [tmp_path / f"p{i}.png" for i in range(2)]
    for path in photos:
        path.write_bytes(b"png-data")
    group_calls, photo_calls = [], []

    async def send_media_group(**kwargs):
        group_calls.append(kwargs)
        if kwargs.get("message_thread_id") is not None:
            raise _BadRequest("Bad Request: message thread not found")
        raise _BadRequest("Bad Request: CHAT_WRITE_FORBIDDEN")  # the root retry is refused

    async def send_photo(**kwargs):
        photo_calls.append(kwargs)
        if kwargs.get("message_thread_id") is not None:
            raise _BadRequest("Bad Request: message thread not found")
        return SimpleNamespace(message_id=24)

    bot = MagicMock()
    bot.send_media_group = AsyncMock(side_effect=send_media_group)
    bot.send_photo = AsyncMock(side_effect=send_photo)
    _install_standalone_album_telegram(monkeypatch, bot)

    result = asyncio.run(_send_telegram(
        "tok", "167384518", "", media_files=[(str(p), False) for p in photos], thread_id="631677"))

    assert result["success"] is True, result
    assert result["thread_fallback"] is True
    assert result["requested_thread_id"] == 631677
    assert [call.get("message_thread_id") for call in group_calls] == [631677, 631677, None]
    assert len(photo_calls) == 2
    assert all(call.get("message_thread_id") is None for call in photo_calls)
