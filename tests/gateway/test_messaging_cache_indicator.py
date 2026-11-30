"""Messaging indicator contracts: no provider calls, fake transport only."""
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform
from gateway.platforms.base import MessageEvent, SendResult
from gateway.session import SessionSource
from gateway.slash_commands_status import GatewayStatusCommandsMixin


class Store:
    def __init__(self):
        self.entry = SimpleNamespace(session_id="s1", metadata={})

    def peek_session_id(self, key):
        return self.entry.session_id

    def get_session_metadata(self, key, name, default=None):
        return self.entry.metadata.get(name, default)

    def set_session_metadata(self, key, name, value, *, expected_session_id=None):
        if expected_session_id is not None and self.entry.session_id != expected_session_id:
            return False
        self.entry.metadata[name] = value
        return True


class Runner(GatewayStatusCommandsMixin):
    def __init__(self):
        self.session_store = Store()
        self.adapter = SimpleNamespace(send=AsyncMock(return_value=SendResult(True, "42")))
        self.agent = SimpleNamespace()
        self.admin = False

    def _session_key_for_source(self, source):
        return "agent:main:telegram:dm:123"

    def _resident_agent_for(self, key):
        return self.agent

    def _delivery_adapter_for(self, source):
        return self.adapter

    def _thread_metadata_for_source(self, source):
        return {"thread_id": source.thread_id} if source.thread_id else None

    def _resume_caller_is_admin(self, source):
        return self.admin

    @asynccontextmanager
    async def _async_profile_scope_for_source(self, source):
        yield


def event(mode="notify", chat_type="dm"):
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="123", user_id="123", chat_type=chat_type)
    return MessageEvent(text=f"/usage cache {mode}", source=source)


@pytest.mark.asyncio
async def test_usage_cache_command_delivers_without_provider_io(monkeypatch):
    runner = Runner()
    monkeypatch.setattr("gateway.slash_commands_status.fetch_account_usage", lambda *a, **kw: pytest.fail("provider IO"))
    reply = await runner._handle_usage_command(event())
    assert "notify" in reply
    runner.adapter.send.assert_awaited_once()
    assert "unknown" in runner.adapter.send.call_args.args[1].lower()
    from gateway.messaging_cache_indicator import stop
    await stop(runner)


@pytest.fixture
def cache(monkeypatch):
    from gateway import messaging_cache_indicator as module
    value = {"now": 1_800_000_000.0, "deadline": None}
    monkeypatch.setattr(module.time, "time", lambda: value["now"])
    monkeypatch.setattr(module, "safe_warm_until", lambda agent: value["deadline"] if agent else None)
    return value


def item(runner):
    return next(iter(runner._messaging_cache_indicators.values()))


def pin_adapter(runner):
    runner.adapter.supports_message_pinning = True
    runner.adapter.pin_message = AsyncMock(return_value=SendResult(True, "42"))
    runner.adapter.edit_message = AsyncMock(return_value=SendResult(True, "42"))


@pytest.mark.asyncio
async def test_notify_only_transitions_not_renewals(cache):
    from gateway.messaging_cache_indicator import stop
    runner = Runner()
    await runner._handle_usage_command(event())
    watcher = item(runner)
    await watcher.tick()
    assert runner.adapter.send.await_count == 1
    cache.update(now=cache["now"] + 31, deadline=cache["now"] + 300)
    await watcher.tick()
    assert runner.adapter.send.await_count == 2
    cache["deadline"] += 300
    cache["now"] += 31
    await watcher.tick()
    assert runner.adapter.send.await_count == 2
    cache["now"] = cache["deadline"] + 1
    await watcher.tick()
    assert runner.adapter.send.await_count == 3
    assert "cold" in runner.adapter.send.call_args.args[1]
    await stop(runner)


@pytest.mark.asyncio
async def test_pinned_coalesces_renewals_and_never_repins(cache):
    from gateway.messaging_cache_indicator import stop
    runner = Runner()
    pin_adapter(runner)
    cache["deadline"] = cache["now"] + 300
    await runner._handle_usage_command(event("pinned"))
    watcher = item(runner)
    cache["deadline"] += 300
    await watcher.tick()
    runner.adapter.edit_message.assert_not_awaited()
    cache["now"] += 31
    await watcher.tick()
    runner.adapter.edit_message.assert_awaited_once()
    assert runner.adapter.edit_message.call_args.kwargs["finalize"] is True
    assert "UTC" in runner.adapter.edit_message.call_args.args[2]
    assert "guarantee" in runner.adapter.edit_message.call_args.args[2]
    runner.adapter.pin_message.assert_awaited_once()
    runner.adapter.send.assert_awaited_once()
    await stop(runner)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["forbidden", "not_found", "unknown", None])
async def test_edit_failure_falls_back_without_duplicate(cache, kind):
    from gateway.messaging_cache_indicator import stop
    runner = Runner()
    pin_adapter(runner)
    await runner._handle_usage_command(event("pinned"))
    watcher = item(runner)
    cache.update(now=cache["now"] + 31, deadline=cache["now"] + 300)
    runner.adapter.edit_message.return_value = SendResult(False, error_kind=kind)
    await watcher.tick()
    assert watcher.state["mode"] == "notify"
    await watcher.tick()
    expected = 2 if kind in {"forbidden", "not_found"} else 1
    assert runner.adapter.send.await_count == expected
    cache["now"] = cache["deadline"] + 1
    await watcher.tick()
    assert runner.adapter.send.await_count == expected + 1
    runner.adapter.pin_message.assert_awaited_once()
    await stop(runner)


@pytest.mark.asyncio
async def test_pinning_unavailable_falls_back_to_notify(cache):
    from gateway.messaging_cache_indicator import stop
    runner = Runner()
    assert "notify" in await runner._handle_usage_command(event("pinned"))
    assert item(runner).state["mode"] == "notify"
    await stop(runner)


@pytest.mark.asyncio
async def test_pin_permission_denied_does_not_duplicate(cache):
    from gateway.messaging_cache_indicator import stop
    runner = Runner()
    pin_adapter(runner)
    runner.adapter.pin_message.return_value = SendResult(False, error_kind="forbidden")
    assert "notify" in await runner._handle_usage_command(event("pinned"))
    await item(runner).tick()
    runner.adapter.send.assert_awaited_once()
    await stop(runner)


@pytest.mark.asyncio
async def test_ambiguous_send_claim_survives_restart(cache):
    from gateway.messaging_cache_indicator import stop
    runner = Runner()
    pin_adapter(runner)
    runner.adapter.send.side_effect = TimeoutError()
    await runner._handle_usage_command(event("pinned"))
    await stop(runner)
    previous = runner
    runner = Runner()
    runner.session_store, runner.adapter = previous.session_store, previous.adapter
    runner.adapter.send.side_effect = None
    await runner._handle_usage_command(event("pinned"))
    await item(runner).tick()
    runner.adapter.send.assert_awaited_once()
    runner.adapter.pin_message.assert_not_awaited()
    await stop(runner)


@pytest.mark.asyncio
async def test_edit_timeout_uses_bounded_backoff_then_notify(cache):
    from gateway.messaging_cache_indicator import stop
    runner = Runner()
    pin_adapter(runner)
    await runner._handle_usage_command(event("pinned"))
    watcher = item(runner)
    cache.update(now=cache["now"] + 31, deadline=cache["now"] + 1000)
    runner.adapter.edit_message.side_effect = TimeoutError()
    for attempt in range(3):
        await watcher.tick()
        assert runner.adapter.edit_message.await_count == attempt + 1
        assert watcher.next_edit > cache["now"]
        await watcher.tick()
        assert runner.adapter.edit_message.await_count == attempt + 1
        cache["now"] = watcher.next_edit + 1
    assert watcher.state["mode"] == "notify"
    runner.adapter.send.assert_awaited_once()
    await stop(runner)


@pytest.mark.asyncio
async def test_group_requires_explicit_admin(cache):
    from gateway.messaging_cache_indicator import stop
    runner = Runner()
    reply = await runner._handle_usage_command(event(chat_type="group"))
    assert "admin" in reply
    runner.adapter.send.assert_not_awaited()
    runner.admin = True
    await runner._handle_usage_command(event(chat_type="group"))
    runner.adapter.send.assert_awaited_once()
    await stop(runner)


@pytest.mark.asyncio
async def test_concurrent_commands_only_create_one_pin(cache):
    import asyncio
    from gateway.messaging_cache_indicator import stop
    runner = Runner()
    pin_adapter(runner)
    await asyncio.gather(*(runner._handle_usage_command(event("pinned")) for _ in range(3)))
    runner.adapter.send.assert_awaited_once()
    runner.adapter.pin_message.assert_awaited_once()
    assert len(runner._messaging_cache_indicators) == 1
    await stop(runner)


@pytest.mark.asyncio
async def test_off_and_new_session_stop_updates(cache):
    from gateway.messaging_cache_indicator import stop
    runner = Runner()
    await runner._handle_usage_command(event())
    task = item(runner).task
    await runner._handle_usage_command(event("off"))
    assert task.done()
    assert not runner._messaging_cache_indicators
    await runner._handle_usage_command(event())
    watcher = item(runner)
    runner.session_store.entry.session_id = "s2"
    cache["deadline"] = cache["now"] + 300
    cache["now"] += 31
    await watcher.tick()
    runner.adapter.send.assert_awaited_once()
    await stop(runner)


@pytest.mark.asyncio
async def test_renewal_before_old_expiry_never_sends_stale_cold(cache):
    from gateway.messaging_cache_indicator import stop
    runner = Runner()
    cache["deadline"] = cache["now"] + 100
    await runner._handle_usage_command(event())
    old_deadline = cache["deadline"]
    cache["deadline"] += 300
    cache["now"] = old_deadline + 1
    await item(runner).tick()
    runner.adapter.send.assert_awaited_once()
    cache["deadline"] = 0  # shared clock's rewrite signal (model switch / compression)
    cache["now"] += 31
    await item(runner).tick()
    assert "cold" in runner.adapter.send.call_args.args[1]
    cache["deadline"] = None
    cache["now"] += 31
    await item(runner).tick()
    assert "unknown" in runner.adapter.send.call_args.args[1]
    assert runner.adapter.send.await_count == 3
    await stop(runner)


@pytest.mark.asyncio
async def test_notify_can_be_upgraded_to_one_pin(cache):
    from gateway.messaging_cache_indicator import stop
    runner = Runner()
    pin_adapter(runner)
    await runner._handle_usage_command(event())
    cache["now"] += 31
    await runner._handle_usage_command(event("pinned"))
    assert runner.adapter.send.await_count == 2
    runner.adapter.pin_message.assert_awaited_once()
    await stop(runner)


@pytest.mark.asyncio
async def test_shutdown_refuses_new_watchers(cache):
    from gateway.messaging_cache_indicator import stop
    runner = Runner()
    await stop(runner)
    assert "unavailable" in await runner._handle_usage_command(event())
    runner.adapter.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_cancellation_drains_pending_metadata_write():
    import asyncio
    import threading
    from gateway.messaging_cache_indicator import Indicator
    runner = Runner()
    entered, release = threading.Event(), threading.Event()
    original = runner.session_store.set_session_metadata

    def delayed(*args, **kwargs):
        entered.set()
        assert release.wait(3)
        return original(*args, **kwargs)

    runner.session_store.set_session_metadata = delayed
    watcher = Indicator(runner, event().source, "key", {"mode": "notify"})
    task = asyncio.create_task(watcher.save())
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert runner.session_store.get_session_metadata("key", watcher.slot)["mode"] == "notify"
    runner.adapter.send.assert_not_awaited()


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), float("-inf"), True, -1, "0"])
def test_invalid_clock_is_unknown(cache, value):
    from gateway.messaging_cache_indicator import snapshot
    cache["deadline"] = value
    assert snapshot(object(), cache["now"]) == ("unknown", None)