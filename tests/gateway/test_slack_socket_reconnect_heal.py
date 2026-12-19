"""
Tests for Slack Socket Mode teardown (issue #46990).

slack_sdk's SocketModeClient.connect() is an unconditional retry loop that
swallows connection errors and never checks the client's ``closed`` flag. If a
task is still inside that loop when the client's shared aiohttp session is
closed, it keeps retrying forever and logs
``Failed to connect (error: Session is closed); Retrying...`` against a session
that can never work again.

These tests pin the ordering and cleanup that keep old-client background work
from outliving a teardown.
"""

import asyncio
import importlib
import inspect
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Mock the slack-bolt package if it's not installed
# ---------------------------------------------------------------------------


def _ensure_slack_mock():
    """Install mock slack modules so SlackAdapter can be imported."""
    try:
        importlib.import_module("slack_bolt")
        importlib.import_module("slack_sdk")
        return  # Real library installed
    except ImportError:
        pass

    slack_bolt = MagicMock()
    slack_bolt.async_app.AsyncApp = MagicMock
    slack_bolt.adapter.socket_mode.async_handler.AsyncSocketModeHandler = MagicMock

    slack_sdk = MagicMock()
    slack_sdk.web.async_client.AsyncWebClient = MagicMock

    for name, mod in [
        ("slack_bolt", slack_bolt),
        ("slack_bolt.async_app", slack_bolt.async_app),
        ("slack_bolt.adapter", slack_bolt.adapter),
        ("slack_bolt.adapter.socket_mode", slack_bolt.adapter.socket_mode),
        (
            "slack_bolt.adapter.socket_mode.async_handler",
            slack_bolt.adapter.socket_mode.async_handler,
        ),
        ("slack_sdk", slack_sdk),
        ("slack_sdk.web", slack_sdk.web),
        ("slack_sdk.web.async_client", slack_sdk.web.async_client),
    ]:
        sys.modules.setdefault(name, mod)



_ensure_slack_mock()

import plugins.platforms.slack.adapter as _slack_mod

_slack_mod.SLACK_AVAILABLE = True

from plugins.platforms.slack.adapter import SlackAdapter
from gateway.config import PlatformConfig


# ---------------------------------------------------------------------------
# Minimal stand-ins for the slack_sdk objects involved in teardown
# ---------------------------------------------------------------------------


class _FakeSession:
    """Stands in for the ``aiohttp.ClientSession`` SocketModeClient holds."""

    def __init__(self, client=None) -> None:
        self.closed = False
        self.reachable = False
        self.ws_connect_after_close = 0
        self._client = client
        self.live_tasks_at_close: list = []

    async def ws_connect(self):
        if self.closed:
            # This is the exact failure recorded in #46990.
            self.ws_connect_after_close += 1
            raise RuntimeError("Session is closed")
        if not self.reachable:
            raise ConnectionError("connection refused")
        return object()

    async def close(self) -> None:
        # Record which client tasks were still alive at the instant the shared
        # session went away. Anything listed here could be inside connect().
        if self._client is not None:
            self.live_tasks_at_close = self._client.live_task_names()
        self.closed = True
        # Closing a real session performs I/O and yields control back to the
        # loop, which is what gives a surviving retry task a chance to run.
        await asyncio.sleep(0.01)


class _FakeSocketModeClient:
    """Mirrors the parts of SocketModeClient that matter during teardown."""

    _TASK_ATTRS = ("message_processor", "current_session_monitor", "message_receiver")

    def __init__(self) -> None:
        self.aiohttp_client_session = _FakeSession(self)
        self.closed = False
        self.close_should_raise = False
        self.message_processor = None
        self.current_session_monitor = None
        self.message_receiver = None

    def live_task_names(self) -> list:
        return [
            attr
            for attr in self._TASK_ATTRS
            if getattr(self, attr) is not None and not getattr(self, attr).done()
        ]

    async def connect_to_new_endpoint(self) -> None:
        # monitor_current_session() (on staleness) and receive_messages() (on a
        # CLOSE frame) both reach connect() through here, independently.
        await self.connect()

    async def monitor_current_session(self) -> None:
        while not self.closed:
            await asyncio.sleep(0.001)
            await self.connect_to_new_endpoint()

    async def connect(self) -> None:
        # Mirrors SocketModeClient.connect(): ``while True`` with a broad
        # ``except Exception``, so neither the closed flag nor a closed session
        # ends the loop.
        while True:
            try:
                await self.aiohttp_client_session.ws_connect()
                return
            except Exception:
                await asyncio.sleep(0.001)

    async def close(self) -> None:
        self.closed = True
        if self.close_should_raise:
            # SocketModeClient.close() calls disconnect() before it cancels its
            # background tasks. A broken session makes disconnect() raise, so
            # the SDK never reaches those cancel() calls at all.
            raise RuntimeError("Session is closed")
        for task in (
            self.message_processor,
            self.current_session_monitor,
            self.message_receiver,
        ):
            if task is not None:
                # The SDK requests cancellation but never awaits it.
                task.cancel()
        await self.aiohttp_client_session.close()


class _FakeHandler:
    """Stands in for AsyncSocketModeHandler."""

    def __init__(self) -> None:
        self.client = _FakeSocketModeClient()

    async def start_async(self) -> None:
        await self.client.connect()
        await asyncio.sleep(float("inf"))

    async def close_async(self) -> None:
        await self.client.close()


async def _spin() -> None:
    while True:
        await asyncio.sleep(0.001)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def adapter():
    config = PlatformConfig(enabled=True, token="xoxb-fake-token")
    a = SlackAdapter(config)
    a._app = MagicMock()
    a._app_token = "xapp-fake"
    a._proxy_url = None
    a._running = True
    a.handle_message = AsyncMock()
    return a


def _attach(adapter, handler):
    """Wire a handler into the adapter the way _start_socket_mode_handler does."""
    adapter._handler = handler
    task = asyncio.create_task(handler.start_async())
    adapter._socket_mode_task = task
    return task


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSocketModeTeardown:
    @pytest.mark.asyncio
    async def test_socket_task_stops_before_session_is_closed(self, adapter):
        """The socket task must be stopped before close_async() kills the session.

        The task is parked in the SDK's connect() retry loop, which is the state
        #46990 describes. If teardown closes the shared session first, that loop
        wakes up and retries against a session that is already gone.
        """
        handler = _FakeHandler()
        task = _attach(adapter, handler)
        # Let the task settle into the retry loop.
        await asyncio.sleep(0.01)

        await adapter._stop_socket_mode_handler()
        # Give anything that survived a chance to make itself known.
        await asyncio.sleep(0.03)

        session = handler.client.aiohttp_client_session
        assert session.ws_connect_after_close == 0, (
            "the old socket task retried against a closed session "
            f"{session.ws_connect_after_close} time(s) after close_async()"
        )
        assert task.done(), "the old socket task outlived teardown"


    @pytest.mark.asyncio
    async def test_client_tasks_are_dead_before_the_session_closes(self, adapter):
        """Nothing may still be inside connect() when the shared session closes.

        monitor_current_session() and receive_messages() each reach
        connect_to_new_endpoint() on their own, and connect() rebinds
        current_session_monitor and message_receiver to fresh tasks on success.
        The live task set therefore changes across the awaits inside
        SocketModeClient.close(), so cancelling from a snapshot taken partway
        through races a moving target. Everything has to be stopped before the
        session is closed. See slackapi/python-slack-sdk#1913.
        """
        handler = _FakeHandler()
        client = handler.client
        client.message_processor = asyncio.create_task(_spin())
        client.current_session_monitor = asyncio.create_task(
            client.monitor_current_session()
        )
        client.message_receiver = asyncio.create_task(client.monitor_current_session())

        _attach(adapter, handler)
        # Let both reconnect loops settle inside connect().
        await asyncio.sleep(0.01)

        await adapter._stop_socket_mode_handler()
        await asyncio.sleep(0.03)

        session = client.aiohttp_client_session
        assert session.live_tasks_at_close == [], (
            "client tasks were still running when the shared session was closed: "
            f"{session.live_tasks_at_close}"
        )
        assert session.ws_connect_after_close == 0, (
            "a client task retried against a closed session "
            f"{session.ws_connect_after_close} time(s)"
        )


    @pytest.mark.asyncio
    async def test_drain_stop_inbound_closes_socket_and_cannot_be_reconnected(self, adapter):
        """The gateway drain's stop_inbound closes Socket Mode (Bolt acks before the listener runs,
        so a post-withdrawal envelope would be lost) and nothing may reconnect it afterwards."""
        handler = _FakeHandler()
        task = _attach(adapter, handler)
        adapter._socket_watchdog_interval_s = 0.01
        adapter._ensure_socket_watchdog()
        await asyncio.sleep(0)

        await adapter.stop_inbound()
        await adapter._restart_socket_mode("socket task stopped")

        assert task.done() and handler.client.closed
        assert adapter._handler is None and adapter._socket_mode_task is None
        assert adapter._socket_watchdog_task is None

    @pytest.mark.asyncio
    async def test_drain_stop_inbound_waits_out_an_in_flight_reconnect(self, adapter):
        """A reconnect already past its ``_running`` check (mid-close of the old socket) must not
        leave its replacement socket live after the drain's stop_inbound returns."""
        replacements = []
        closing, release = asyncio.Event(), asyncio.Event()

        class _SlowCloseHandler(_FakeHandler):
            async def close_async(self):
                closing.set()
                await release.wait()
                await super().close_async()

        def _start():
            handler = _FakeHandler()
            replacements.append((handler, _attach(adapter, handler)))

        adapter._start_socket_mode_handler = _start
        _attach(adapter, _SlowCloseHandler())
        restart = asyncio.create_task(adapter._restart_socket_mode("socket task exited"))
        await asyncio.wait_for(closing.wait(), timeout=5)  # inside the old socket's close, lock held
        stop = asyncio.create_task(adapter.stop_inbound())
        await asyncio.sleep(0)
        release.set()
        await asyncio.wait_for(asyncio.gather(restart, stop), timeout=5)

        assert adapter._handler is None and adapter._socket_mode_task is None
        assert all(task.done() and handler.client.closed for handler, task in replacements)


class TestSocketModeRestart:
    @pytest.mark.asyncio
    async def test_parent_cancellation_cancels_inflight_sdk_close(self, adapter):
        """Gateway shutdown must not orphan a close task spawned by teardown."""
        old = _FakeHandler()
        _attach(adapter, old)
        await asyncio.sleep(0.01)

        close_started = asyncio.Event()
        close_cancelled = asyncio.Event()
        release_close = asyncio.Event()

        async def _wait_for_release() -> None:
            close_started.set()
            try:
                await release_close.wait()
            except asyncio.CancelledError:
                close_cancelled.set()
                raise

        old.close_async = _wait_for_release
        stop_task = asyncio.create_task(adapter._stop_socket_mode_handler())
        await close_started.wait()
        stop_task.cancel()
        try:
            with pytest.raises(asyncio.CancelledError):
                await stop_task
            await asyncio.sleep(0)
            assert close_cancelled.is_set(), "SDK close task was orphaned"
        finally:
            release_close.set()

    @pytest.mark.asyncio
    async def test_restart_does_not_stall_when_sdk_close_hangs(self, adapter):
        """A wedged SDK close must not prevent the replacement handler starting."""
        old = _FakeHandler()
        old_task = _attach(adapter, old)
        await asyncio.sleep(0.01)

        close_started = asyncio.Event()
        release_close = asyncio.Event()
        release_session_close = asyncio.Event()

        async def _suppress_cancellation_until_released() -> None:
            close_started.set()
            while not release_close.is_set():
                try:
                    await release_close.wait()
                except asyncio.CancelledError:
                    continue

        old.close_async = _suppress_cancellation_until_released

        async def _session_close_suppresses_cancellation() -> None:
            old.client.aiohttp_client_session.closed = True
            while not release_session_close.is_set():
                try:
                    await release_session_close.wait()
                except asyncio.CancelledError:
                    continue

        old.client.aiohttp_client_session.close = _session_close_suppresses_cancellation
        started: list[str] = []

        def _fake_start() -> None:
            started.append("started")

        with (
            patch.object(_slack_mod, "_SOCKET_HANDLER_CLOSE_TIMEOUT_S", 0.01),
            patch.object(adapter, "_start_socket_mode_handler", _fake_start),
        ):
            restart_task = asyncio.create_task(
                adapter._restart_socket_mode("transport disconnected")
            )
            await asyncio.sleep(0.05)
            try:
                assert restart_task.done(), "reconnect remained stuck in SDK close"
            finally:
                release_close.set()
                release_session_close.set()
                await asyncio.wait_for(restart_task, timeout=0.1)

        assert close_started.is_set()
        assert old_task.done()
        assert old.client.aiohttp_client_session.closed
        assert started == ["started"]

    @pytest.mark.asyncio
    async def test_watchdog_restarts_when_transport_disconnected(self, adapter):
        """A transport that reports itself down still triggers a reconnect."""
        live_task = MagicMock()
        live_task.done.return_value = False
        adapter._socket_mode_task = live_task
        adapter._handler = MagicMock()

        reasons: list[str] = []

        async def _fake_restart(reason: str) -> None:
            reasons.append(reason)
            adapter._running = False

        adapter._restart_socket_mode = _fake_restart
        adapter._socket_transport_connected = AsyncMock(return_value=False)
        adapter._socket_watchdog_interval_s = 0.01

        await adapter._socket_watchdog_loop()

        assert reasons == ["transport disconnected"]

    @pytest.mark.asyncio
    async def test_connect_passes_explicit_app_name_and_skips_inspect_stack(self, monkeypatch):
        """Regression for #166388: connect() passes an explicit ``name`` to ``AsyncApp`` so
        slack-bolt never calls ``inspect.stack()`` (walking ``sys.modules`` via ``realpath()``)
        on the gateway event loop."""
        from slack_bolt.async_app import AsyncApp as BoltAsyncApp
        from slack_sdk.web.async_client import AsyncWebClient as BoltAsyncWebClient

        adapter = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-fake"))
        real_sdk = isinstance(BoltAsyncApp, type) and not issubclass(BoltAsyncApp, MagicMock)
        seen_kwargs: dict = {}

        def _make_app(*args, **kwargs):
            seen_kwargs.update(kwargs)
            if real_sdk:
                return BoltAsyncApp(*args, **kwargs)
            app = MagicMock(client=kwargs.get("client") or AsyncMock())
            app.event = app.command = app.action = app.view = lambda _arg: (lambda fn: fn)
            return app

        def _make_client(token, **_kwargs):
            client = BoltAsyncWebClient(token=token) if real_sdk else AsyncMock()
            auth = {"team_id": "T1", "user_id": "U1", "bot_id": "B1", "user": "bot", "team": "T"}
            client.auth_test = AsyncMock(return_value=auth)  # type: ignore[method-assign]
            return client

        fake_handler = MagicMock(
            start_async=AsyncMock(return_value=None), close_async=AsyncMock(return_value=None),
            client=MagicMock(proxy=None),
        )

        def _drop_task(coro, **_kwargs):
            coro.close()
            return MagicMock(done=MagicMock(return_value=True))

        monkeypatch.setenv("SLACK_APP_TOKEN", "xapp-fake")
        with (
            patch.object(_slack_mod, "AsyncApp", side_effect=_make_app),
            patch.object(_slack_mod, "AsyncWebClient", side_effect=_make_client),
            patch.object(_slack_mod, "AsyncSocketModeHandler", return_value=fake_handler),
            patch("gateway.status.acquire_scoped_lock", return_value=(True, None)),
            patch("gateway.status_scoped_locks.release_scoped_lock"),
            patch("asyncio.create_task", side_effect=_drop_task),
            patch.object(inspect, "stack", side_effect=AssertionError("inspect.stack() called")) as mock_stack,
        ):
            ok = await adapter.connect()

        assert ok is True
        assert seen_kwargs.get("name") == "hermes-slack"
        mock_stack.assert_not_called()
        if real_sdk:
            assert adapter._app.name == "hermes-slack"
            assert adapter._app.logger.name == "slack_bolt.AsyncApp"
