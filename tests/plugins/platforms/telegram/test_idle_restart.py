"""Ordinary service restart settles Telegram's acknowledged input (#163098)."""

import asyncio
import contextlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("telegram", reason="python-telegram-bot not installed")
from telegram import Update
from telegram.ext import Application, TypeHandler, Updater
from telegram.request import BaseRequest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway import restart_when_idle
from gateway.restart_when_idle import force_restart, request_service_restart
from plugins.platforms.telegram.adapter import TelegramAdapter, _PollingLifecycleAbort
from plugins.platforms.telegram.update_admission import TelegramApplication, build_update_processor
from tests.gateway.restart_test_helpers import make_restart_runner


class BotAPI(BaseRequest):
    def __init__(self):
        self.batches = asyncio.Queue()
        self.confirmed = asyncio.Event()
        self.polls = asyncio.Queue()

    @property
    def read_timeout(self):
        return 10

    async def initialize(self):
        pass

    async def shutdown(self):
        pass

    async def do_request(self, url, method, request_data=None, *args, **kwargs):
        if url.endswith("/getMe"):
            return 200, b'{"ok":true,"result":{"id":1,"is_bot":true,"first_name":"Test"}}'
        if url.endswith("/getUpdates"):
            assert request_data is not None
            params = request_data.parameters
            if params["timeout"] == 0:
                return 200, b'{"ok":true,"result":[]}'
            offset = params.get("offset", 0)
            self.polls.put_nowait(offset)
            if offset > 2:
                self.confirmed.set()
            batch = await self.batches.get()
            return 200, json.dumps({"ok": True, "result": batch}).encode()
        return 200, b'{"ok":true,"result":true}'


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["settles", "stop-fails", "busy-again"])
async def test_service_restart_settles_fetched_input(monkeypatch, outcome):
    synthetic_token = "123456:synthetic"
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token=synthetic_token))
    bot_api = adapter._instrument_polling_request(BotAPI())
    app = (Application.builder().token(synthetic_token)
           .request(BotAPI()).get_updates_request(bot_api)
           .concurrent_updates(build_update_processor(adapter))
           .application_class(TelegramApplication, {"adapter": adapter}).build())
    updater = app.updater
    assert updater is not None
    adapter._app = app
    adapter._bot = app.bot
    adapter._text_batch_delay_seconds = 0.01
    adapter.config.extra["media_group_wait_seconds"] = 0.01
    monkeypatch.setattr("gateway.restart_when_idle.background_units", lambda runner: [])
    reply_done = asyncio.Event()
    admitted = []
    runner = SimpleNamespace(adapters={Platform.TELEGRAM: adapter}, _restart_task_started=False,
                             _draining=False,
                             _awaitable_work_count=lambda: bool(admitted) and outcome == "busy-again" and not reply_done.is_set(),
                             _restart_after_turn_timeout=30, _describe_active_work=list,
                             _serving_state=lambda: "running", _scale_to_zero_status=lambda *args: None)
    handler_entered = asyncio.Event()
    allow_handler = asyncio.Event()
    stop_entered = asyncio.Event()
    release_stop = asyncio.Event()
    finished = asyncio.Event()
    real_stop = Updater.stop

    async def stop_updater(updater):
        stop_entered.set()
        await release_stop.wait()
        if outcome == "stop-fails":
            raise RuntimeError("synthetic stop failure before stopping polling")
        await real_stop(updater)

    async def consume(update, _context):
        handler_entered.set()
        await allow_handler.wait()
        marker = "text" if update.update_id == 1 else "album"
        event = MessageEvent(text=marker, message_type=MessageType.TEXT,
                             source=adapter.build_source(chat_id="1", chat_type="dm"))
        if marker == "text":
            adapter._enqueue_text_event(event)
        else:
            await adapter._queue_media_group_event("album-id", event)

    async def admit(event):
        if not runner._draining:
            admitted.append(event.text)
            if len(admitted) == 2:
                finished.set()

    async def stop_gateway(**_kwargs):
        # Same ordering as drain_gateway_runtime; there must be nothing left to dispatch here.
        await adapter.stop_inbound()
        await app.stop()

    runner.stop = AsyncMock(side_effect=stop_gateway)
    monkeypatch.setattr(adapter, "handle_message", admit)
    barrier_failed = asyncio.Event()
    real_cutover = restart_when_idle._try_idle_cutover

    async def cutover(runner_):
        try:
            return await real_cutover(runner_)
        except Exception:
            barrier_failed.set()
            raise

    monkeypatch.setattr(restart_when_idle, "_try_idle_cutover", cutover)
    monkeypatch.setattr(restart_when_idle, "_BARRIER_RETRY_S", 3600.0, raising=False)
    # Nonblocking handler models PTB dispatch whose queue slot can already be marked done.
    app.add_handler(TypeHandler(Update, consume, block=False))
    async with app:
        await app.start()
        await adapter._start_polling_once(app, drop_pending_updates=False, error_callback=None,
                                          schedule_verifier=False)
        assert await asyncio.wait_for(bot_api.polls.get(), 3) == 0
        monkeypatch.setattr(Updater, "stop", stop_updater)
        try:
            assert request_service_restart(runner)
            await asyncio.wait_for(stop_entered.wait(), 3)
            # Complete the long poll while stop() is awaiting. PTB fetches and then confirms
            # both updates, even though a non-blocking callback hasn't handed either off.
            bot_api.batches.put_nowait([{"update_id": 1}, {"update_id": 2}])
            await asyncio.wait_for(handler_entered.wait(), 3)
            await asyncio.wait_for(bot_api.confirmed.wait(), 3)
            assert bot_api.polls.get_nowait() == 3
            adapter._schedule_polling_recovery(OSError("synthetic network error"), reason="test overlap")
            assert not adapter._recovery_in_flight()
            with pytest.raises(_PollingLifecycleAbort):
                await adapter._start_polling_once(app, drop_pending_updates=False, error_callback=None)
            release_stop.set()
            allow_handler.set()
            if outcome == "busy-again":
                assert await asyncio.wait_for(bot_api.polls.get(), 3) == 3
                runner.stop.assert_not_awaited()
                assert not runner._draining and updater.running
                reply_done.set()
            if outcome == "stop-fails":
                await asyncio.wait_for(barrier_failed.wait(), 3)
                await asyncio.wait_for(finished.wait(), 3)
                runner.stop.assert_not_awaited()
                assert updater.running and not adapter._teardown_started
                # The failed barrier neither exits nor drops the request: it stays pending to retry.
                assert runner._restart_task_started and not runner._restart_task.done()
            else:
                await asyncio.wait_for(runner._restart_task, 5)
                runner.stop.assert_awaited_once_with(restart=True, detached_restart=False, service_restart=True)
                assert not updater.running
            assert sorted(admitted) == ["album", "text"]
        finally:
            restart_task = getattr(runner, "_restart_task", None)
            if restart_task is not None:
                restart_task.cancel()
                await asyncio.gather(restart_task, return_exceptions=True)
            release_stop.set()
            allow_handler.set()
            reply_done.set()
            if updater.running:
                await real_stop(updater)
            if app.running:
                await app.stop()
            for task in (adapter._polling_heartbeat_task, adapter._polling_progress_verifier_task):
                if task is not None:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_restart_waits_only_for_a_telegram_connect_in_flight(monkeypatch):
    """A Telegram platform queued for reconnect during an outage does not hold a requested restart
    forever; only a connect that is running (and may already be polling) does."""
    monkeypatch.setattr("gateway.restart_when_idle.background_units", lambda runner: [])
    connecting = TelegramAdapter(PlatformConfig(enabled=True, token="123456:synthetic"))
    runner = SimpleNamespace(adapters={}, _restart_task_started=False, _draining=False,
                             _awaitable_work_count=lambda: 0, _restart_after_turn_timeout=30,
                             _describe_active_work=list, _serving_state=lambda: "running",
                             _scale_to_zero_status=lambda *args: None,
                             _failed_platforms={Platform.TELEGRAM: {"attempts": 3, "next_retry": float("inf")}},
                             _profile_failed_platforms={"work": {Platform.TELEGRAM: object()}},
                             _adapters_connecting={connecting})
    runner.stop = AsyncMock()
    held = asyncio.Event()
    real_recovering = restart_when_idle._ingress_recovering

    def recovering(runner_):
        busy = real_recovering(runner_)
        if busy:
            held.set()
        return busy

    monkeypatch.setattr(restart_when_idle, "_ingress_recovering", recovering)
    assert request_service_restart(runner)
    try:
        await asyncio.wait_for(held.wait(), 3)
        runner.stop.assert_not_awaited()
        runner._adapters_connecting.discard(connecting)
        await asyncio.wait_for(runner._restart_task, 5)
        runner.stop.assert_awaited_once_with(restart=True, detached_restart=False, service_restart=True)
    finally:
        runner._restart_task.cancel()
        await asyncio.gather(runner._restart_task, return_exceptions=True)


@contextlib.asynccontextmanager
async def _polling_telegram():
    """A real adapter long-polling a loopback Bot API, with a non-blocking handler held until released."""
    synthetic_token = "123456:synthetic"
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token=synthetic_token))
    bot_api = adapter._instrument_polling_request(BotAPI())
    app = (Application.builder().token(synthetic_token)
           .request(BotAPI()).get_updates_request(bot_api)
           .concurrent_updates(build_update_processor(adapter))
           .application_class(TelegramApplication, {"adapter": adapter}).build())
    adapter._app, adapter._bot = app, app.bot
    handler = SimpleNamespace(entered=asyncio.Event(), release=asyncio.Event())

    async def consume(_update, _context):
        handler.entered.set()
        await handler.release.wait()

    app.add_handler(TypeHandler(Update, consume, block=False))
    async with app:
        await app.start()
        await adapter._start_polling_once(app, drop_pending_updates=False, error_callback=None,
                                          schedule_verifier=False)
        assert await asyncio.wait_for(bot_api.polls.get(), 3) == 0
        try:
            yield adapter, app, bot_api, handler
        finally:
            handler.release.set()
            if app.updater.running:
                await app.updater.stop()
            if app.running:
                await app.stop()
            for task in (adapter._polling_heartbeat_task, adapter._polling_progress_verifier_task):
                if task is not None:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_wedged_admitted_turn_does_not_hold_the_restart(monkeypatch):
    """The adapter session of a turn the runner already admitted is the runner's to judge: a turn
    wedged past agent.gateway_timeout must not hold an ordinary restart through the barrier."""
    monkeypatch.delenv("HERMES_AGENT_TIMEOUT", raising=False)
    async with _polling_telegram() as (adapter, app, _bot_api, _handler):
        runner, _ = make_restart_runner(adapter)
        runner.stop = AsyncMock()
        key = "agent:main:telegram:dm:1"
        wedged = MagicMock()
        wedged.get_activity_summary = MagicMock(return_value={"seconds_since_activity": 4000.0})
        runner._running_agents[key] = wedged
        adapter._active_sessions[key] = asyncio.Event()  # the base task that handed that turn off
        assert runner.request_restart(detached=False, via_service=True)
        await asyncio.wait_for(runner._restart_task, 5)
        runner.stop.assert_awaited_once_with(restart=True, detached_restart=False, service_restart=True)
        assert not app.updater.running


@pytest.mark.asyncio
async def test_a_force_interrupts_a_restart_settle_already_waiting(monkeypatch):
    """A force arriving while the barrier waits for fetched input to settle stops now, not after
    the settle's own 30 s bound."""
    async with _polling_telegram() as (_adapter, _app, bot_api, handler):
        runner, _ = make_restart_runner(_adapter)
        runner.stop = AsyncMock()
        settling = asyncio.Event()
        real_settle = TelegramApplication.settle_fetched_updates

        async def settle(app_):
            settling.set()
            await real_settle(app_)

        monkeypatch.setattr(TelegramApplication, "settle_fetched_updates", settle)
        bot_api.batches.put_nowait([{"update_id": 1}])
        await asyncio.wait_for(handler.entered.wait(), 3)
        assert request_service_restart(runner)
        await asyncio.wait_for(settling.wait(), 3)
        assert force_restart(runner)
        await asyncio.wait_for(runner._restart_task, 3)
        runner.stop.assert_awaited_once_with(restart=True, detached_restart=False, service_restart=True)
        assert not handler.release.is_set()
