"""Telegram typing indicator transient backoff tests."""

import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

_repo = str(Path(__file__).resolve().parents[2])
if _repo not in sys.path:
    sys.path.insert(0, _repo)
from gateway.config import PlatformConfig
from plugins.platforms.telegram.adapter import TelegramAdapter


def _make_adapter():
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="test-token"))
    adapter._bot = AsyncMock()
    return adapter


@pytest.mark.asyncio
async def test_typing_transient_failure_enters_cooldown(monkeypatch):
    adapter = _make_adapter()
    now = {"value": 1000.0}
    monkeypatch.setattr("plugins.platforms.telegram.adapter.asyncio.get_running_loop", lambda: type("Loop", (), {"time": lambda self: now["value"]})())
    monkeypatch.setattr(adapter, "_telegram_typing_cooldown_seconds", 30.0, raising=False)

    async def fail_once(**kwargs):
        raise OSError("temporary telegram network failure")

    adapter._bot.send_chat_action = AsyncMock(side_effect=fail_once)

    await adapter.send_typing("123")
    await adapter.send_typing("123")

    assert adapter._bot.send_chat_action.await_count == 1
    assert adapter._telegram_typing_cooldown_until["123"] == pytest.approx(1030.0)

    now["value"] = 1031.0
    adapter._bot.send_chat_action = AsyncMock(return_value=None)
    await adapter.send_typing("123")

    assert adapter._bot.send_chat_action.await_count == 1
    assert "123" not in adapter._telegram_typing_cooldown_until


@pytest.mark.asyncio
async def test_typing_dm_topic_fallback_success_does_not_cool_down(monkeypatch):
    adapter = _make_adapter()
    monkeypatch.setattr("plugins.platforms.telegram.adapter.asyncio.get_running_loop", lambda: type("Loop", (), {"time": lambda self: 10.0})())

    calls = []

    async def send_chat_action(**kwargs):
        calls.append(kwargs)
        if "message_thread_id" in kwargs:
            raise RuntimeError("message thread not found")

    adapter._bot.send_chat_action = AsyncMock(side_effect=send_chat_action)

    await adapter.send_typing(
        "123",
        metadata={"thread_id": "99", "telegram_dm_topic_reply_fallback": True},
    )

    assert len(calls) == 2
    assert "123" not in adapter._telegram_typing_cooldown_until


@pytest.mark.asyncio
async def test_typing_bad_thread_failure_does_not_cool_down(monkeypatch):
    adapter = _make_adapter()
    now = {"value": 10.0}
    monkeypatch.setattr("plugins.platforms.telegram.adapter.asyncio.get_running_loop", lambda: type("Loop", (), {"time": lambda self: now["value"]})())

    async def bad_request(**kwargs):
        raise ValueError("message thread not found")

    adapter._bot.send_chat_action = AsyncMock(side_effect=bad_request)

    await adapter.send_typing("123", metadata={"thread_id": "99"})
    now["value"] += 3.0  # next keep-alive tick (one typing call per chat per tick)
    await adapter.send_typing("123", metadata={"thread_id": "99"})

    assert adapter._bot.send_chat_action.await_count == 2
    assert "123" not in adapter._telegram_typing_cooldown_until


@pytest.mark.asyncio
async def test_typing_debounces_per_thread_without_starving_sibling_topics(monkeypatch):
    """Concurrent forum/DM topics in one chat each get their own typing indicator without
    phase-lock starvation, while rapid calls for the same thread collapse and never claim
    the chat's send+edit outbound slot."""
    adapter = _make_adapter()
    now = {"value": 100.0}
    monkeypatch.setattr(
        "plugins.platforms.telegram.telegram_typing_gate.asyncio.get_running_loop",
        lambda: type("Loop", (), {"time": lambda self: now["value"]})(),
    )
    monkeypatch.setattr(
        "plugins.platforms.telegram.telegram_draft_budget.asyncio.get_running_loop",
        lambda: type("Loop", (), {"time": lambda self: now["value"]})(),
    )
    adapter._bot.send_chat_action = AsyncMock(return_value=None)

    # Active topic 1 fires; sibling topic 3865 arrives 0.8s later and must NOT be starved.
    await adapter.send_typing("-1003713100227", metadata={"thread_id": "1"})
    now["value"] += 0.8
    await adapter.send_typing("-1003713100227", metadata={"thread_id": "3865"})
    # Repeated tick for the same topic inside 2.0s still collapses.
    await adapter.send_typing("-1003713100227", metadata={"thread_id": "3865"})

    assert adapter._bot.send_chat_action.await_count == 2
    sent_threads = [c.kwargs["message_thread_id"] for c in adapter._bot.send_chat_action.await_args_list]
    assert sent_threads == [1, 3865]
    assert adapter._chat_outbound_slot_remaining("-1003713100227") == 0


@pytest.mark.asyncio
async def test_typing_across_many_topics_still_respects_shared_per_chat_ai_budget(monkeypatch):
    """Per-thread debounce must still obey Telegram's shared per-chat draft+typing cap (20/5s)."""
    adapter = _make_adapter()
    now = {"value": 500.0}
    monkeypatch.setattr(
        "plugins.platforms.telegram.telegram_typing_gate.asyncio.get_running_loop",
        lambda: type("Loop", (), {"time": lambda self: now["value"]})(),
    )
    monkeypatch.setattr(
        "plugins.platforms.telegram.telegram_draft_budget.asyncio.get_running_loop",
        lambda: type("Loop", (), {"time": lambda self: now["value"]})(),
    )
    adapter._bot.send_chat_action = AsyncMock(return_value=None)

    for topic in range(1, 26):
        await adapter.send_typing("-1003713100227", metadata={"thread_id": str(topic)})

    # Capped by claim_ai_action's 5s window (20 calls/peer), while another chat stays unaffected.
    assert adapter._bot.send_chat_action.await_count == 20
    await adapter.send_typing("777")
    assert adapter._bot.send_chat_action.await_count == 21


@pytest.mark.asyncio
async def test_typing_stays_quiet_inside_the_chat_send_flood_window():
    adapter = _make_adapter()
    adapter._bot.send_chat_action = AsyncMock(return_value=None)
    adapter._record_send_flood_cooldown("4242", 120.0)

    await adapter.send_typing("4242")

    adapter._bot.send_chat_action.assert_not_awaited()
