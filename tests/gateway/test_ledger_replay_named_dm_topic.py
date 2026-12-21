"""A ledgered delivery to a named Telegram DM topic resolves the name on replay.

A ledger row stores the target's thread id as it was when the live send failed. For
``telegram:<positive chat id>:<topic name>`` that is the NAME, and the Telegram adapter casts the
routing id with ``int()`` — so every replay attempt used to die on ``int('Tg-Cron')``, burn the
row's attempts and drop the owed alert without a trace. Drives the real
``GatewayStartupMixin._redeliver_claimed_obligations`` over a recording adapter.
"""

from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from gateway import run_startup
from gateway.config import Platform
from gateway.delivery import resolve_named_dm_topic_for_replay
from gateway.platforms.base import SendResult


class _RecordingTelegram:
    platform = Platform.TELEGRAM

    def __init__(self, thread_id="38049", fail_ensure=False):
        self.calls = []
        self.thread_id = thread_id
        self.fail_ensure = fail_ensure

    async def ensure_dm_topic(self, chat_id, name, force_create=False):
        self.calls.append(("ensure_dm_topic", chat_id, name))
        if self.fail_ensure:
            raise RuntimeError("topic lookup exploded")
        return self.thread_id

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.calls.append(("send", chat_id, (metadata or {}).get("thread_id")))
        return SendResult(success=True, message_id="1")


class _RecordingRelay:
    """The relay adapter forwards the payload to another machine; it has no topic lookup here."""

    platform = Platform.RELAY

    def __init__(self):
        self.calls = []
        self._transport = Mock(write_attempts=0)

    async def send_for_platform(self, platform, chat_id, content, metadata=None, replay=False):
        self.calls.append(("relay_send", platform.value, chat_id, (metadata or {}).get("thread_id")))
        return SendResult(success=True, message_id="1")


def _runner(adapter):
    runner: Any = object.__new__(run_startup.GatewayStartupMixin)
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._arm_flood_timers_for_waiting_rows = AsyncMock()
    return runner


def _row(**overrides):
    row = {
        "obligation_id": "ob-1",
        "platform": "telegram",
        "chat_id": "133438956",
        "thread_id": "Tg-Cron",
        "content": "Payment — due today",
        "attempts": 1,
    }
    row.update(overrides)
    return row


@pytest.fixture
def ledger(monkeypatch):
    delivered, failed = Mock(), Mock()
    monkeypatch.setattr("gateway.delivery_ledger.mark_delivered", delivered)
    monkeypatch.setattr("gateway.delivery_ledger.mark_failed", failed)
    return delivered, failed


@pytest.mark.asyncio
async def test_named_dm_topic_name_is_resolved_before_the_replay_send(ledger):
    delivered, _failed = ledger
    adapter = _RecordingTelegram(thread_id="38049")
    runner = _runner(adapter)

    assert await runner._redeliver_claimed_obligations([_row()]) == 1

    assert adapter.calls == [
        ("ensure_dm_topic", "133438956", "Tg-Cron"),
        ("send", "133438956", "38049"),
    ]
    delivered.assert_called_once_with("ob-1")


@pytest.mark.asyncio
async def test_numeric_thread_id_replays_without_a_topic_lookup(ledger):
    adapter = _RecordingTelegram()
    runner = _runner(adapter)

    assert await runner._redeliver_claimed_obligations([_row(thread_id="38049")]) == 1

    assert adapter.calls == [("send", "133438956", "38049")]


@pytest.mark.asyncio
async def test_unresolvable_name_fails_with_its_cause_and_never_sends(ledger):
    _delivered, failed = ledger
    adapter = _RecordingTelegram(fail_ensure=True)
    runner = _runner(adapter)

    assert await runner._redeliver_claimed_obligations([_row()]) == 0

    assert adapter.calls == [("ensure_dm_topic", "133438956", "Tg-Cron")]
    failed.assert_called_once()
    assert "topic lookup exploded" in failed.call_args[0][1]


@pytest.mark.asyncio
async def test_group_chat_thread_ids_are_never_treated_as_topic_names(ledger):
    adapter = _RecordingTelegram()
    runner = _runner(adapter)

    assert await runner._redeliver_claimed_obligations(
        [_row(chat_id="-1001234567890")]
    ) == 1

    assert adapter.calls == [("send", "-1001234567890", "Tg-Cron")]


@pytest.mark.asyncio
async def test_relay_fronted_rows_keep_the_name_for_the_machine_that_owns_the_bot():
    adapter = _RecordingRelay()

    resolved = await resolve_named_dm_topic_for_replay(
        adapter, Platform.TELEGRAM, "133438956", "Tg-Cron"
    )

    assert resolved == "Tg-Cron"
    assert adapter.calls == []
