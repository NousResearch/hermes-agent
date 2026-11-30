"""Real command + session store + Telegram adapter against a fake Bot API transport."""
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import GatewayConfig, PlatformConfig
from gateway.session import SessionStore
from gateway.messaging_cache_indicator import metadata_key, restore, stop
from plugins.platforms.telegram.adapter import TelegramAdapter
from tests.gateway.test_messaging_cache_indicator import Runner, event


class NativeRunner(Runner):
    def __init__(self, directory):
        super().__init__()
        self.config = GatewayConfig()
        self.session_store = SessionStore(directory, self.config)
        self.scopes = []

    def _session_key_for_source(self, source):
        return self.session_store._generate_session_key(source)

    @asynccontextmanager
    async def _async_profile_scope_for_source(self, source):
        self.scopes.append(source.profile)
        yield

    def _restored_source(self, entry):
        from gateway.authz_mixin import GatewayAuthorizationMixin
        return GatewayAuthorizationMixin._restored_source(self, entry)


def adapter():
    result = TelegramAdapter(PlatformConfig(enabled=True, token="test-token"))
    result._rich_messages_enabled = False
    result._bot = AsyncMock()
    result._bot.send_message.return_value = SimpleNamespace(message_id=42)
    result._telegram_chat_outbound_slot_secs = 0
    return result


async def drain(result):
    import asyncio
    pending = [task for task in result._background_tasks if not task.done()]
    if pending:
        await asyncio.wait(pending, timeout=2)


@pytest.mark.asyncio
async def test_real_command_telegram_pin_persists_and_restores_without_duplicate(tmp_path):
    runner = NativeRunner(tmp_path / "sessions")
    ev = event("pinned")
    entry = runner.session_store.get_or_create_session(ev.source)
    runner.adapter = adapter()
    reply = await runner._handle_usage_command(ev)
    assert "pinned" in reply
    runner.adapter._bot.send_message.assert_awaited_once()
    call = runner.adapter._bot.pin_chat_message.call_args.kwargs
    assert call["message_id"] == 42
    assert call["disable_notification"] is True
    await stop(runner)
    await drain(runner.adapter)
    saved = runner.session_store.get_session_metadata(entry.session_key, metadata_key(ev.source))
    assert saved["message_id"] == "42"
    # A new store reads the actual persisted metadata, not the previous object's memory.
    resumed = NativeRunner(tmp_path / "sessions")
    resumed.adapter = adapter()
    await restore(resumed)
    assert len(resumed._messaging_cache_indicators) == 1
    watcher = next(iter(resumed._messaging_cache_indicators.values()))
    assert watcher.state["message_id"] == "42"
    await watcher.tick()
    resumed.adapter._bot.send_message.assert_not_awaited()
    resumed.adapter._bot.pin_chat_message.assert_not_awaited()
    resumed.session_store.reset_session(entry.session_key)
    assert not watcher.current()
    assert resumed.session_store.get_session_metadata(entry.session_key, metadata_key(ev.source)) is None
    await stop(resumed)
    assert runner.scopes and resumed.scopes
    # A queued old-session metadata write must not arm the replacement session.
    assert not resumed.session_store.set_session_metadata(
        entry.session_key, metadata_key(ev.source), saved, expected_session_id=entry.session_id)
    assert resumed.session_store.get_session_metadata(entry.session_key, metadata_key(ev.source)) is None


@pytest.mark.asyncio
async def test_telegram_pin_failure_returns_failure_without_replacement():
    instance = adapter()
    instance._bot.pin_chat_message.side_effect = PermissionError()
    result = await instance.pin_message("123", "42")
    assert not result.success
    instance._bot.send_message.assert_not_awaited()


def test_receiving_bot_and_topics_have_different_slots(tmp_path):
    from gateway.session_identity import RoutingIdentity
    # The canonical identity resolver owns receiving-bot identity; the indicator never derives it.
    a, b = event().source, event().source
    a.thread_id, b.thread_id = "1", "2"
    assert metadata_key(a) != metadata_key(b)
    b.thread_id = "1"
    a._identity = RoutingIdentity("alpha", "alpha", tmp_path / "alpha", tmp_path / "alpha")
    b._identity = RoutingIdentity("beta", "alpha", tmp_path / "beta", tmp_path / "alpha")
    assert metadata_key(a) != metadata_key(b)
