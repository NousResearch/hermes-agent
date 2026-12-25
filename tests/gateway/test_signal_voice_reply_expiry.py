"""Expiry applies only to acknowledged, automatically spoken Signal replies."""

import sqlite3
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from plugins.platforms.signal import voice_reply_expiry
from tests.gateway.test_signal import _make_signal_adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_id,target", [
    ("group:group-id", {"groupId": "group-id"}),
    ("+15550100000", {"recipient": ["aaaaaaaa-0000-0000-0000-000000000001"]}),
])
async def test_only_generated_voice_expires_after_restart(monkeypatch, tmp_path, chat_id, target):
    adapter = _make_signal_adapter(monkeypatch, voice_reply_expiry_minutes=1)
    adapter._remember_recipient_identifiers("+15550100000", "aaaaaaaa-0000-0000-0000-000000000001")
    adapter._stop_typing_indicator = AsyncMock()
    sent = int(time.time() * 1000) - 120_000
    adapter._rpc = AsyncMock(side_effect=[{"timestamp": sent + offset} for offset in range(4)])
    recording = tmp_path / "recording.ogg"
    recording.write_bytes(b"synthetic")
    assert (await adapter.play_tts(chat_id, str(recording))).success
    assert (await adapter.send(chat_id, "The written reply")).success
    assert (await adapter.send_voice(chat_id, str(recording))).success
    assert (await adapter.play_tts(chat_id, str(recording), caption="Keep this text")).success

    other = _make_signal_adapter(monkeypatch, account="+15559876543")
    other._rpc = AsyncMock()
    await other._voice_expiry.process_due(other._remove_voice_reply)
    other._rpc.assert_not_awaited()

    # Receipts survive disabling. Use the actual send target even after losing the address cache.
    restarted = _make_signal_adapter(monkeypatch)
    restarted._rpc = AsyncMock(return_value={"results": [{"type": "SUCCESS"}]})
    await restarted._voice_expiry.process_due(restarted._remove_voice_reply)
    await restarted._voice_expiry.process_due(restarted._remove_voice_reply)
    restarted._rpc.assert_awaited_once_with(
        "remoteDelete", {"account": adapter.account, "targetTimestamp": sent, **target})


@pytest.mark.asyncio
async def test_expiry_requires_opt_in_and_identifiable_send(monkeypatch, tmp_path):
    recording = tmp_path / "recording.ogg"
    recording.write_bytes(b"synthetic")
    disabled = _make_signal_adapter(monkeypatch)
    disabled._stop_typing_indicator = AsyncMock()
    disabled._rpc = AsyncMock(return_value={"timestamp": int(time.time() * 1000)})
    assert (await disabled.play_tts("recipient-aci", str(recording))).success
    enabled = _make_signal_adapter(monkeypatch, voice_reply_expiry_minutes=60)
    enabled._stop_typing_indicator = AsyncMock()
    enabled._rpc = AsyncMock(side_effect=[{}, {"timestamp": 1}, {"results": [{"type": "UNREGISTERED_FAILURE"}]}])
    assert (await enabled.play_tts("recipient-aci", str(recording))).success
    assert (await enabled.play_tts("recipient-aci", str(recording))).success
    assert not (await enabled.play_tts("recipient-aci", str(recording))).success
    assert not enabled._voice_expiry.path.exists()


@pytest.mark.asyncio
async def test_expiry_retries_only_inside_sender_window(monkeypatch):
    now = 1_800_000_000
    monkeypatch.setattr(voice_reply_expiry, "time", SimpleNamespace(time=lambda: now))
    adapter = _make_signal_adapter(monkeypatch, voice_reply_expiry_minutes=1)
    queue = adapter._voice_expiry
    sent = now * 1000
    await queue.remember("one", sent, 1)
    await queue.remember("older", sent - voice_reply_expiry.DAY_MS, 1)
    adapter._rpc = AsyncMock(side_effect=[
        {"results": [{"type": "NETWORK_FAILURE"}]}, {"results": [{"type": "SUCCESS"}]},
    ])
    await queue.process_due(adapter._remove_voice_reply)
    adapter._rpc.assert_not_awaited()
    now += 60
    await queue.process_due(adapter._remove_voice_reply)
    await queue.process_due(adapter._remove_voice_reply)
    assert adapter._rpc.await_count == 1
    now += 60
    await queue.process_due(adapter._remove_voice_reply)
    await queue.process_due(adapter._remove_voice_reply)
    assert adapter._rpc.await_count == 2
    for call in adapter._rpc.await_args_list:
        assert call.args == ("remoteDelete", {"account": adapter.account, "recipient": ["one"], "targetTimestamp": sent})


@pytest.mark.asyncio
async def test_receipt_io_off_event_loop(monkeypatch, tmp_path):
    adapter = _make_signal_adapter(monkeypatch, voice_reply_expiry_minutes=1)
    adapter._stop_typing_indicator = AsyncMock()
    adapter._rpc = AsyncMock(return_value={"timestamp": int(time.time() * 1000) - 120_000})
    audio = tmp_path / "synthetic.ogg"
    audio.write_bytes(b"synthetic")
    on_loop = []
    original = sqlite3.connect
    loop_thread = threading.get_ident()

    def connect(path, *args, **kwargs):
        if path == adapter._voice_expiry.path:
            on_loop.append(threading.get_ident() == loop_thread)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect)
    assert (await adapter.play_tts("group:test", str(audio))).success
    remove = AsyncMock(return_value=True)
    await adapter._voice_expiry.process_due(remove)
    remove.assert_awaited_once()
    assert on_loop and not any(on_loop)
