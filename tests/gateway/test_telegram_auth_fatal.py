"""Regression tests: Telegram credential rejections must stop polling.

A rejected bot token (InvalidToken / Forbidden on getUpdates, get_me or the
polling error callback) cannot be repaired by reconnecting. The adapter must
go fatal with ``telegram_auth_error`` (retryable=False) on the first such error
instead of retrying with network backoff or leaving the gateway state at
"connected". Per-chat ``sendMessage`` Forbidden errors must not go fatal.

All Telegram calls are mocked; no network traffic is made.
"""

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram.error import Forbidden, InvalidToken, NetworkError

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.run import GatewayRunner
from plugins.platforms.telegram import adapter as tg_adapter
from plugins.platforms.telegram.adapter import TelegramAdapter

REAL_SLEEP = asyncio.sleep
AUTH_EXC = [InvalidToken, Forbidden]


@pytest.fixture(autouse=True)
def _no_auto_discovery(monkeypatch):
    async def _noop():
        return []

    monkeypatch.setattr("plugins.platforms.telegram.adapter.discover_fallback_ips", _noop)


@pytest.fixture
def statuses(monkeypatch):
    """Recorder replacing gateway.status.publish_runtime_status (no file I/O)."""
    seen: list[dict] = []

    def _record(*args, **kwargs):
        seen.append(dict(kwargs))

    monkeypatch.setattr("gateway.status.publish_runtime_status", _record)
    return seen


@pytest.fixture
def adapter(statuses):
    ad = TelegramAdapter(PlatformConfig(enabled=True, token="test-token"))
    ad.fatal_handler = AsyncMock()
    ad.set_fatal_error_handler(ad.fatal_handler)
    ad._mark_connected()  # publish the "connected" state that must NOT survive an auth rejection
    assert statuses and statuses[-1].get("platform_state") in ("connected", "retrying")
    statuses.append({"_marker": "after-connect"})
    return ad


@pytest.fixture
def runner(tmp_path):
    cfg = GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="test-token")},
        sessions_dir=tmp_path / "sessions",
    )
    return GatewayRunner(cfg)


def _mock_app(*, start_polling=None):
    updater = MagicMock()
    updater.running = True
    updater.stop = AsyncMock()
    updater.start_polling = start_polling or AsyncMock()
    req = AsyncMock()
    req.shutdown = AsyncMock()
    req.initialize = AsyncMock()
    bot = MagicMock()
    bot._request = (req, MagicMock())
    app = MagicMock()
    app.updater = updater
    app.bot = bot
    return app


def assert_fatal_auth_no_stale_connected(adapter, statuses, runner):
    """Shared oracle: fatal telegram_auth_error, retryable=False, handed off once, no stale 'connected'."""
    assert adapter.has_fatal_error is True
    assert adapter.fatal_error_code == "telegram_auth_error"
    assert adapter.fatal_error_retryable is False
    assert "token rejected" in adapter.fatal_error_message
    assert adapter._running is False
    adapter.fatal_handler.assert_awaited_once()
    assert adapter.fatal_handler.await_args.args[0] is adapter
    # Published runtime status after the connected baseline: ends in fatal, never connected/retrying again.
    published = [s for s in statuses[statuses.index({"_marker": "after-connect"}) + 1:] if "platform_state" in s]
    assert published, "no runtime status was published after the auth rejection (stale connected state)"
    assert published[-1]["platform_state"] == "fatal"
    assert published[-1]["error_code"] == "telegram_auth_error"
    assert all(s["platform_state"] == "fatal" for s in published), published
    # Supervisor: a non-retryable fatal must never be queued for background reconnect.
    assert runner._queue_retryable_fatal_platform(adapter) is False
    assert Platform.TELEGRAM not in runner._failed_platforms


# --------------------------------------------------------------------------------------
# A1 - reconnect 401 (entry check + retry_err check in _handle_polling_network_error)
# --------------------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize("exc_cls", AUTH_EXC)
@pytest.mark.parametrize("site", ["entry", "reconnect_retry_err"])
async def test_reconnect_401_goes_fatal_without_retry(adapter, statuses, runner, site, exc_cls):
    sleep_mock = AsyncMock()
    spy = AsyncMock(wraps=adapter._handle_polling_network_error)
    adapter._handle_polling_network_error = spy  # chained retries resolve through the instance attribute
    if site == "entry":
        app = _mock_app()
        adapter._app = app
        with patch("asyncio.sleep", sleep_mock):
            await spy(exc_cls("Unauthorized"))
        assert adapter._polling_network_error_count == 0  # never counted as a network retry
        sleep_mock.assert_not_awaited()  # no backoff
        app.updater.stop.assert_not_awaited()
        app.updater.start_polling.assert_not_awaited()
    else:
        app = _mock_app(start_polling=AsyncMock(side_effect=exc_cls("Unauthorized")))
        adapter._app = app
        with patch("asyncio.sleep", sleep_mock):
            await spy(NetworkError("Bad Gateway"))
        assert adapter._polling_network_error_count == 1  # only the original network error was counted
        assert sleep_mock.await_count == 1  # exactly the first backoff, none after the 401
        app.updater.start_polling.assert_awaited_once()
    await REAL_SLEEP(0.05)  # let any wrongly chained retry task run
    assert spy.await_count == 1, "a further _handle_polling_network_error retry was scheduled after auth rejection"
    assert [t for t in adapter._background_tasks if not t.done()] == []
    assert adapter._polling_error_task is None or adapter._polling_error_task.done()
    assert_fatal_auth_no_stale_connected(adapter, statuses, runner)


# --------------------------------------------------------------------------------------
# A2 - heartbeat 401 (get_me failure in _polling_heartbeat_loop)
# --------------------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize("exc_cls", AUTH_EXC)
async def test_heartbeat_401_goes_fatal_on_first_probe(adapter, statuses, runner, exc_cls):
    app = _mock_app()
    app.bot.get_me = AsyncMock(side_effect=exc_cls("Unauthorized"))
    adapter._app = app
    adapter._schedule_polling_recovery = MagicMock()
    adapter._handoff_polling_fatal_error = AsyncMock(wraps=adapter._handoff_polling_fatal_error)
    calls = {"n": 0}

    async def fake_sleep(delay, *a, **k):
        calls["n"] += 1
        if calls["n"] >= 4:  # safety stop so an unpatched loop cannot spin forever
            raise asyncio.CancelledError

    with patch("asyncio.sleep", fake_sleep):
        await asyncio.wait_for(adapter._polling_heartbeat_loop(), 10)

    assert app.bot.get_me.await_count == 1, "heartbeat kept probing after an auth rejection"
    assert calls["n"] == 1
    adapter._schedule_polling_recovery.assert_not_called()  # not treated as a CLOSE-WAIT/network symptom
    adapter._handoff_polling_fatal_error.assert_awaited_once()
    assert_fatal_auth_no_stale_connected(adapter, statuses, runner)


# --------------------------------------------------------------------------------------
# A3 - polling error callback 401 (getUpdates failure surfaced via PTB error_callback)
# --------------------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize("exc_cls", AUTH_EXC)
async def test_polling_callback_401_goes_fatal(adapter, statuses, runner, exc_cls):
    stop_event = asyncio.Event()
    app = _mock_app()
    app.updater._Updater__polling_task_stop_event = stop_event
    adapter._app = app
    adapter._delete_webhook_best_effort = AsyncMock()
    adapter._start_polling_resilient = AsyncMock(return_value=True)
    await adapter._start_polling_mode(is_reconnect=True)
    callback = adapter._start_polling_resilient.await_args.kwargs["error_callback"]

    adapter._handle_polling_network_error = AsyncMock()
    adapter._handle_polling_conflict = AsyncMock()
    disarm = MagicMock(wraps=adapter._disarm_ptb_retry_loop)
    adapter._disarm_ptb_retry_loop = disarm
    assert adapter._recovery_in_flight() is False

    callback(exc_cls("Unauthorized"))

    task = adapter._polling_error_task
    assert task is not None, "auth rejection in getUpdates callback spawned no fatal handler (only logged)"
    await task
    disarm.assert_called_once()  # PTB retry loop disarmed exactly once
    assert stop_event.is_set()
    adapter._handle_polling_network_error.assert_not_awaited()  # no retry ladder
    adapter._handle_polling_conflict.assert_not_awaited()
    assert_fatal_auth_no_stale_connected(adapter, statuses, runner)


# --------------------------------------------------------------------------------------
# A4 - ordinary NetworkError regression (reconnect, heartbeat, callback, exhaustion)
# --------------------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["reconnect_chains_retry", "heartbeat_schedules_recovery", "callback_runs_network_ladder", "exhaustion_is_retryable_fatal"])
async def test_ordinary_network_error_stays_retryable(adapter, statuses, runner, path):
    err = NetworkError("Bad Gateway")
    if path == "reconnect_chains_retry":
        app = _mock_app(start_polling=AsyncMock(side_effect=NetworkError("still down")))
        adapter._app = app
        with patch("asyncio.sleep", AsyncMock()) as sleep_mock:
            await adapter._handle_polling_network_error(err)
        assert adapter._polling_network_error_count == 1
        assert sleep_mock.await_count == 1 and sleep_mock.await_args.args[0] == 5  # unchanged first backoff
        pending = [t for t in adapter._background_tasks if not t.done()]
        assert len(pending) >= 1, "NetworkError during reconnect must still chain the next retry"
        assert adapter._polling_error_task in pending
        for t in pending:
            t.cancel()
            await asyncio.gather(t, return_exceptions=True)
        assert adapter.has_fatal_error is False
        adapter.fatal_handler.assert_not_awaited()
    elif path == "heartbeat_schedules_recovery":
        app = _mock_app()
        app.bot.get_me = AsyncMock(side_effect=NetworkError("Bad Gateway"))
        adapter._app = app
        adapter._schedule_polling_recovery = MagicMock()
        calls = {"n": 0}

        async def fake_sleep(delay, *a, **k):
            calls["n"] += 1
            if calls["n"] >= 3:
                raise asyncio.CancelledError

        with patch("asyncio.sleep", fake_sleep):
            await asyncio.wait_for(adapter._polling_heartbeat_loop(), 10)
        assert app.bot.get_me.await_count == 2  # loop keeps probing after a network error
        assert adapter._schedule_polling_recovery.call_count == 2
        assert all(c.kwargs.get("reason") == "heartbeat probe" for c in adapter._schedule_polling_recovery.call_args_list)
        assert adapter.has_fatal_error is False
        adapter.fatal_handler.assert_not_awaited()
    elif path == "callback_runs_network_ladder":
        app = _mock_app()
        app.updater._Updater__polling_task_stop_event = asyncio.Event()
        adapter._app = app
        adapter._delete_webhook_best_effort = AsyncMock()
        adapter._start_polling_resilient = AsyncMock(return_value=True)
        await adapter._start_polling_mode(is_reconnect=True)
        callback = adapter._start_polling_resilient.await_args.kwargs["error_callback"]
        adapter._handle_polling_network_error = AsyncMock()
        disarm = MagicMock(wraps=adapter._disarm_ptb_retry_loop)
        adapter._disarm_ptb_retry_loop = disarm
        callback(err)
        await adapter._polling_error_task
        adapter._handle_polling_network_error.assert_awaited_once_with(err)
        disarm.assert_not_called()  # PTB's own retry loop keeps running for plain network errors
        assert adapter.has_fatal_error is False
        adapter.fatal_handler.assert_not_awaited()
    else:  # exhaustion_is_retryable_fatal: the supervisor-requeue oracle must discriminate
        adapter._polling_network_error_count = 10
        adapter._app = _mock_app()
        await adapter._handle_polling_network_error(err)
        assert adapter.fatal_error_code == "telegram_network_error"
        assert adapter.fatal_error_retryable is True
        adapter.fatal_handler.assert_awaited_once()
        assert runner._queue_retryable_fatal_platform(adapter) is True
        assert Platform.TELEGRAM in runner._failed_platforms
    assert adapter.fatal_error_code != "telegram_auth_error"


# --------------------------------------------------------------------------------------
# R1 - per-chat sendMessage Forbidden must stay OUT of the fatal path
# --------------------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize("exc_cls", [Forbidden, InvalidToken])
async def test_send_forbidden_never_goes_fatal(adapter, statuses, runner, monkeypatch, exc_cls):
    """Forbidden('bot was blocked by the user') on one chat is a per-chat delivery failure.
    (InvalidToken on send is included only to show send-path handling is unchanged by the patch.)"""
    go_fatal_auth = AsyncMock()
    monkeypatch.setattr(adapter, "_go_fatal_auth", go_fatal_auth, raising=False)
    bot = MagicMock()
    bot.send_message = AsyncMock(side_effect=exc_cls("Forbidden: bot was blocked by the user"))
    bot.send_chat_action = AsyncMock(side_effect=exc_cls("Forbidden: bot was blocked by the user"))
    adapter._bot = bot
    adapter._app = _mock_app()
    result = await adapter.send("12345", "hello")
    assert result.success is False
    go_fatal_auth.assert_not_awaited()
    assert adapter.has_fatal_error is False
    assert adapter.fatal_error_code is None
    adapter.fatal_handler.assert_not_awaited()
    assert adapter._running is True
    assert not [s for s in statuses if s.get("platform_state") == "fatal"]
    assert Platform.TELEGRAM not in runner._failed_platforms  # nothing queued for reconnect either


# --------------------------------------------------------------------------------------
# R3 - the fatal message must not echo a bot token
# --------------------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_fatal_auth_message_is_redacted(adapter, caplog):
    secret = "123456789:AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw"
    adapter._app = _mock_app()
    with caplog.at_level(logging.DEBUG):
        await adapter._handle_polling_network_error(InvalidToken(f"Invalid token: bot{secret} rejected"))
    assert adapter.fatal_error_code == "telegram_auth_error"
    assert secret not in adapter.fatal_error_message
    assert secret not in caplog.text
