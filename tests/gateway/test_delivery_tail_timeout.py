"""Regression tests for #173195: delivery-tail timeout guard in BasePlatformAdapter.

When a post-agent delivery step (auto-TTS synthesis/playback, final send, or
attachments) stalls indefinitely, the turn task must time out and reach its
``finally`` block so the session guard and durable active-turn marker are
released instead of wedging the session until a gateway restart.

Contracts pinned here:
- Stalled auto-TTS times out under its own shorter sub-budget and falls through
  to delivering and ledgering the text reply it accompanies (base_auto_tts.py:60).
- Stalled ledgered final send settles the ledger row from ``attempting`` to
  ``failed`` (so timed redelivery owns it with the duplicate marker), skips the
  generic ``/retry`` error notice, and releases the session guard and marker.
- Stalled unledgered send still bounds the error-notification send and releases
  the session guard and marker.
"""

import asyncio
import logging
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import gateway.platforms.base as base_platform
from gateway import delivery_ledger as dl
from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource
from persistence_assembly import profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.gateway.fixtures.storage_handles import storage_handle


@pytest.fixture(autouse=True)
def _fresh_ledger_db(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(dl, "_scope", lambda: profile_scope(home=home))
    # Warm the SQLite store + schema migration outside the tight timeout budgets below.
    dl.pending_retries()
    yield


def _ledger_rows() -> list[tuple[str, str, str]]:
    with raw_holder(storage_handle(dl._scope().profile_dir))._read_ctx() as conn:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'delivery_obligations'").fetchone() is None:
            return []
        return conn.execute(
            "SELECT obligation_id, state, content FROM delivery_obligations"
        ).fetchall()


class _StubAdapter(BasePlatformAdapter):
    def __init__(self):
        super().__init__(PlatformConfig(enabled=True, token="test"), Platform.TELEGRAM)
        self.sent_messages: list[tuple[str, str]] = []

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        self._mark_disconnected()

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent_messages.append((chat_id, content))
        return SendResult(success=True, message_id="m1")

    async def get_chat_info(self, chat_id):
        return {"id": chat_id, "type": "dm"}


def _make_event(chat_id: str = "77", message_type: MessageType = MessageType.TEXT) -> MessageEvent:
    event = MessageEvent(
        text="hello",
        message_id="msg-1",
        message_type=message_type,
        source=SessionSource(platform=Platform.TELEGRAM, chat_id=chat_id, user_id="u-1"),
    )
    event._gateway_active_turn_token = "turn-tok-1"
    event._gateway_marker_released = asyncio.Event()
    return event


def _attach_runner(adapter: _StubAdapter) -> tuple[list[str], list[Platform]]:
    cleared_tokens: list[str] = []
    redelivery_armed: list[Platform] = []

    async def _clear_durable_active_turn(event: MessageEvent) -> None:
        tok = getattr(event, "_gateway_active_turn_token", None)
        if tok:
            cleared_tokens.append(tok)
            event._gateway_active_turn_token = None

    def _schedule_flood_redelivery(platform, *, profile=None) -> None:
        redelivery_armed.append(platform)

    adapter.gateway_runner = SimpleNamespace(
        _clear_durable_active_turn=_clear_durable_active_turn,
        _schedule_flood_redelivery=_schedule_flood_redelivery,
    )
    return cleared_tokens, redelivery_armed


async def _run_turn(adapter: _StubAdapter, event: MessageEvent, session_key: str) -> None:
    adapter._active_sessions[session_key] = asyncio.Event()
    turn = asyncio.create_task(adapter._process_message_background(event, session_key))
    adapter._track_session_task(session_key, turn)
    try:
        await asyncio.wait_for(turn, timeout=4.0)
    finally:
        if not turn.done():
            turn.cancel()
            with pytest.raises(asyncio.CancelledError):
                await turn


@pytest.mark.asyncio
async def test_stalled_final_send_marks_ledger_failed_skips_retry_notice_and_releases_guard(monkeypatch, caplog):
    """A stalled ledgered final send must time out, settle the ledger row from
    ``attempting`` to ``failed`` for timed redelivery, skip the generic ``/retry``
    error notice, and release the session guard and active-turn marker."""
    monkeypatch.setattr(base_platform, "_DELIVERY_TAIL_TIMEOUT_SECONDS", 1.0)

    adapter = _StubAdapter()
    cleared_tokens, redelivery_armed = _attach_runner(adapter)
    never = asyncio.Event()
    send_calls: list[str] = []

    async def _stalled_first_send(chat_id, content, reply_to=None, metadata=None):
        send_calls.append(content)
        if len(send_calls) == 1:
            await never.wait()
        return SendResult(success=True, message_id="m-notice")

    async def _handler(_evt):
        return "final answer whose HTTP ack never arrives"

    adapter.send = _stalled_first_send
    adapter.set_message_handler(_handler)
    adapter._start_typing_refresh = MagicMock(return_value=None)

    session_key = "agent:main:telegram:private:77"
    event = _make_event(chat_id="77")

    with caplog.at_level(logging.ERROR, logger="gateway.platforms.base"):
        await _run_turn(adapter, event, session_key)

    assert session_key not in adapter._active_sessions
    assert session_key not in adapter._session_tasks
    assert cleared_tokens == ["turn-tok-1"]
    assert event._gateway_marker_released.is_set()
    assert any("delivery_tail_timeout" in rec.message for rec in caplog.records)
    # Ledger owns redelivery: row is failed (claimable for timed retry), and no /retry notice was sent.
    assert send_calls == ["final answer whose HTTP ack never arrives"]
    rows = _ledger_rows()
    assert len(rows) == 1
    assert rows[0][1] == "failed"
    assert rows[0][2] == "final answer whose HTTP ack never arrives"
    assert redelivery_armed == [Platform.TELEGRAM]
    claimed = dl.sweep_failed_for_runtime("telegram", now=time.time() + 3600)
    assert len(claimed) == 1
    assert claimed[0]["needs_marker"] is True


@pytest.mark.asyncio
async def test_stalled_auto_tts_falls_back_to_text_reply_and_delivers_ledger_row(monkeypatch, caplog):
    """A stalled auto-TTS synthesis must time out under its own shorter budget
    and fall through to delivering and ledgering the text reply."""
    monkeypatch.setattr(base_platform, "_DELIVERY_TAIL_TIMEOUT_SECONDS", 1.0)
    monkeypatch.setattr(base_platform, "_AUTO_TTS_TIMEOUT_SECONDS", 0.05)

    adapter = _StubAdapter()
    cleared_tokens, _ = _attach_runner(adapter)
    never = asyncio.Event()

    async def _stalled_tts(_text, _source=None):
        await never.wait()
        return [], None

    async def _handler(_evt):
        return "voice reply whose TTS call hangs"

    adapter._wants_auto_tts = MagicMock(return_value=True)
    adapter._synthesize_auto_tts = _stalled_tts
    adapter.set_message_handler(_handler)
    adapter._start_typing_refresh = MagicMock(return_value=None)

    session_key = "agent:main:telegram:private:88"
    event = _make_event(chat_id="88", message_type=MessageType.VOICE)

    with caplog.at_level(logging.WARNING, logger="gateway.platforms.base"):
        await _run_turn(adapter, event, session_key)

    assert session_key not in adapter._active_sessions
    assert session_key not in adapter._session_tasks
    assert cleared_tokens == ["turn-tok-1"]
    assert event._gateway_marker_released.is_set()
    assert adapter.sent_messages == [("88", "voice reply whose TTS call hangs")]
    rows = _ledger_rows()
    assert len(rows) == 1
    assert rows[0][1] == "delivered"
    assert rows[0][2] == "voice reply whose TTS call hangs"
    assert any("auto_tts_timeout" in rec.message for rec in caplog.records)
    assert not any("delivery_tail_timeout" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_stalled_unledgered_send_bounds_error_notify_and_releases_guard(monkeypatch, caplog):
    """When the delivery ledger is disabled, a stalled send times out on both
    the final send and the error notification and releases guard and marker."""
    monkeypatch.setattr(base_platform, "_DELIVERY_TAIL_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(dl, "ledger_enabled", lambda: False)

    adapter = _StubAdapter()
    cleared_tokens, _ = _attach_runner(adapter)
    never = asyncio.Event()
    send_calls: list[str] = []

    async def _stalled_send(chat_id, content, reply_to=None, metadata=None):
        send_calls.append(content)
        await never.wait()
        return SendResult(success=True, message_id="m1")

    async def _handler(_evt):
        return "unledgered reply whose HTTP ack never arrives"

    adapter.send = _stalled_send
    adapter.set_message_handler(_handler)
    adapter._start_typing_refresh = MagicMock(return_value=None)

    session_key = "agent:main:telegram:private:99"
    event = _make_event(chat_id="99")

    with caplog.at_level(logging.ERROR, logger="gateway.platforms.base"):
        await _run_turn(adapter, event, session_key)

    assert session_key not in adapter._active_sessions
    assert session_key not in adapter._session_tasks
    assert cleared_tokens == ["turn-tok-1"]
    assert event._gateway_marker_released.is_set()
    assert len(send_calls) == 2
    assert _ledger_rows() == []
    assert any("delivery_tail_timeout" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize("stalled_step", ["record_obligation", "mark_attempting"])
async def test_cancellation_during_record_final_obligation_settles_ledger_row(
    stalled_step, monkeypatch, caplog,
):
    """A tail timeout while ``record_obligation`` or ``mark_attempting`` is
    stalled in its worker thread must release the turn promptly and settle the
    row to ``failed`` (never stranded in ``pending`` or ``attempting``) once
    the in-flight write finishes."""
    monkeypatch.setattr(base_platform, "_DELIVERY_TAIL_TIMEOUT_SECONDS", 0.25)

    adapter = _StubAdapter()
    cleared_tokens, redelivery_armed = _attach_runner(adapter)
    release_write = threading.Event()
    settled = threading.Event()
    real_step = getattr(dl, stalled_step)
    real_mark_failed = dl.mark_failed

    def _stalled_step(*args, **kwargs):
        release_write.wait(timeout=4.0)
        return real_step(*args, **kwargs)

    def _tracking_mark_failed(*args, **kwargs):
        try:
            return real_mark_failed(*args, **kwargs)
        finally:
            settled.set()

    monkeypatch.setattr(dl, stalled_step, _stalled_step)
    monkeypatch.setattr(dl, "mark_failed", _tracking_mark_failed)

    async def _handler(_evt):
        return f"answer recorded while {stalled_step} stalled"

    adapter.set_message_handler(_handler)
    adapter._start_typing_refresh = MagicMock(return_value=None)

    session_key = f"agent:main:telegram:private:{stalled_step}"
    event = _make_event(chat_id=f"chat-{stalled_step}")

    with caplog.at_level(logging.ERROR, logger="gateway.platforms.base"):
        try:
            await _run_turn(adapter, event, session_key)
        finally:
            release_write.set()

    # Wait for the worker thread to finish the stalled write and settle the row.
    assert await asyncio.to_thread(settled.wait, 4.0)
    await asyncio.sleep(0)  # let loop.call_soon_threadsafe run _schedule_flood_redelivery

    assert session_key not in adapter._active_sessions
    assert session_key not in adapter._session_tasks
    assert cleared_tokens == ["turn-tok-1"]
    assert event._gateway_marker_released.is_set()
    assert any("delivery_tail_timeout" in rec.message for rec in caplog.records)
    rows = _ledger_rows()
    assert len(rows) == 1
    assert rows[0][1] == "failed"
    assert rows[0][2] == f"answer recorded while {stalled_step} stalled"
    assert redelivery_armed == [Platform.TELEGRAM]
    claimed = dl.sweep_failed_for_runtime("telegram", now=time.time() + 3600)
    assert len(claimed) == 1
