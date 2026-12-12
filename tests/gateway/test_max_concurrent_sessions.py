"""Tests for the gateway max_concurrent_sessions active-session cap."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource, build_session_key
from gateway.turn_lease import SessionTurnLeaseRegistry
from hermes_cli.active_sessions import active_session_registry_snapshot
from tests.waiting import wait_until


@pytest.fixture(autouse=True)
def _isolated_active_session_registry(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))


class _FakeAdapter:
    def __init__(self):
        self._pending_messages = {}
        self._active_sessions = {}

    async def send(self, chat_id, text, **kwargs):
        return None

    async def interrupt_session_activity(self, session_key, chat_id):
        event = self._active_sessions.get(session_key)
        if event is not None:
            event.set()


def _make_source(chat_id: str = "chat-1") -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        chat_id=chat_id,
        chat_type="dm",
        user_id=f"user-{chat_id}",
    )


def _make_event(text: str = "hello", chat_id: str = "chat-1") -> MessageEvent:
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=_make_source(chat_id),
    )


def _make_runner(max_concurrent_sessions: int | None = None) -> GatewayRunner:
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***")},
        max_concurrent_sessions=max_concurrent_sessions,
    )
    runner.adapters = {Platform.TELEGRAM: _FakeAdapter()}
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._voice_mode = {}
    runner._background_tasks = set()
    runner._draining = False
    runner._restart_requested = False
    runner._restart_task_started = False
    runner._restart_detached = False
    runner._restart_via_service = False
    runner._restart_drain_timeout = 0.0
    runner._stop_task = None
    runner._exit_code = None
    runner._busy_input_mode = "interrupt"
    runner._busy_text_mode = "interrupt"
    runner._update_runtime_status = MagicMock()
    runner._is_user_authorized = lambda _source: True
    runner.hooks = MagicMock()
    runner.hooks.emit = AsyncMock()
    runner.session_store = MagicMock()
    runner.delivery_router = MagicMock()
    return runner


def _occupy_session(runner: GatewayRunner, chat_id: str = "busy"):
    source = _make_source(chat_id)
    session_key = build_session_key(source)
    runner._running_agents[session_key] = MagicMock()
    runner._session_state(session_key).turn.started_ts = time.time()
    return session_key


def _silence_global_gateway_hooks(monkeypatch):
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *args, **kwargs: [])
    monkeypatch.setattr("approval.slash_confirm.get_pending", lambda *args, **kwargs: None)
    monkeypatch.setattr("approval.slash_confirm.clear_if_stale", lambda *args, **kwargs: None)
    monkeypatch.setattr("approval.gate.has_blocking_approval", lambda *args, **kwargs: False)


def test_new_session_gets_clean_error_at_active_session_limit(monkeypatch):
    _silence_global_gateway_hooks(monkeypatch)
    runner = _make_runner(max_concurrent_sessions=1)
    _occupy_session(runner, "busy")
    event = _make_event(chat_id="new")
    new_key = build_session_key(event.source)

    async def fail_if_agent_runs(self_inner, ev, src, qk, generation):
        raise AssertionError("_handle_message_with_agent should not run at capacity")

    with patch.object(GatewayRunner, "_handle_message_with_agent", fail_if_agent_runs):
        result = asyncio.run(runner._handle_message(event))

    assert "(1/1)" in result
    assert new_key not in runner._running_agents
    runner.session_store.get_or_create_session.assert_not_called()


def test_status_command_bypasses_active_session_limit(monkeypatch):
    _silence_global_gateway_hooks(monkeypatch)
    runner = _make_runner(max_concurrent_sessions=1)
    _occupy_session(runner, "busy")
    runner._handle_status_command = AsyncMock(return_value="status ok")

    result = asyncio.run(runner._handle_message(_make_event("/status", chat_id="new")))

    assert result == "status ok"
    runner._handle_status_command.assert_awaited_once()


@pytest.mark.parametrize("failure_point", ["generation", "status"])
def test_inbound_setup_failure_releases_active_slot(monkeypatch, failure_point):
    _silence_global_gateway_hooks(monkeypatch)
    runner = _make_runner(max_concurrent_sessions=1)
    event = _make_event()
    key = build_session_key(event.source)
    setup_error = RuntimeError("inbound setup failed")

    def fail_setup(*args):
        raise setup_error

    with monkeypatch.context() as m:
        m.setattr(runner, "_external_drain_active", False, raising=False)
        m.setattr(runner, {
            "generation": "_begin_session_run_generation",
            "status": "_persist_active_agents",
        }[failure_point], fail_setup)
        with pytest.raises(RuntimeError) as caught:
            asyncio.run(runner._handle_message(event))
        assert caught.value is setup_error

    assert not runner._is_session_running(key)
    assert wait_until(lambda: not active_session_registry_snapshot(), timeout=2)


def test_cancellation_during_marker_clear_releases_inbound_leases(monkeypatch):
    _silence_global_gateway_hooks(monkeypatch)
    runner = _make_runner(max_concurrent_sessions=1)
    runner._external_drain_active = False
    runner._turn_leases = SessionTurnLeaseRegistry()
    event = _make_event()
    key = build_session_key(event.source)

    async def scenario():
        clearing = asyncio.Event()

        async def clear_marker(session_key, token):
            clearing.set()
            await asyncio.Future()

        async def run_turn(event, source, key, generation):
            token = await runner._turn_leases.acquire("transcript", owner_key=key, generation=generation)
            runner._session_state(key).turn.lease_tokens[generation] = token
            event._gateway_active_turn_session_key = key
            event._gateway_active_turn_token = "marker"
            return "reply"

        store = SimpleNamespace(_store=runner.session_store, clear_turn_active=clear_marker)
        monkeypatch.setattr(runner, "_async_session_store", store, raising=False)
        monkeypatch.setattr(runner, "_handle_message_with_agent", run_turn)
        task = asyncio.create_task(runner._handle_message(event))
        try:
            await asyncio.wait_for(clearing.wait(), timeout=2)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert not runner._is_session_running(key)
        successor = await runner._turn_leases.acquire(
            "transcript", owner_key="successor", generation=1, timeout=2,
        )
        assert runner._turn_leases.release(successor)

    asyncio.run(scenario())
    assert wait_until(lambda: not active_session_registry_snapshot(), timeout=2)


