import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

from tools import approval
from tools import approval_context
from gateway.platforms.base import SendResult
from gateway.run import GatewayRunner
from gateway.run_turn_runner import TurnRunner


class _Adapter:
    """Delivers the approval card and records the typing pause."""

    typed_command_prefix = "/"

    def __init__(self):
        self.pause_typing_for_chat = MagicMock()

    async def send_exec_approval(self, *args, **kwargs):
        return SendResult(success=True, message_id="m1")


def _make_turn_runner(controller):
    """A real TurnRunner bound to a real GatewayRunner carrying the mixin."""
    runner = object.__new__(GatewayRunner)
    runner._voice_realtime_controllers = {(None, 5): controller}
    ctx = SimpleNamespace(
        _voice_ack_guild=(5, 77),
        _status_adapter=_Adapter(),
        _status_chat_id="chat-1",
        _status_thread_metadata=None,
        _loop_for_step=None,
        session_key="sess-voice",
        stream_consumer_holder=[None],
    )
    turn_runner = TurnRunner(runner, ctx)

    class _Fut:
        def __init__(self, result):
            self._result = result

        def result(self, timeout=None):
            return self._result

    turn_runner._schedule = lambda coro, _label: _Fut(asyncio.run(coro))
    turn_runner._close_native_stream_boundary = lambda _why: None
    return turn_runner


def test_active_consult_speaks_blocking_notice():
    runner = object.__new__(GatewayRunner)
    controller = MagicMock(consult_active=True)
    runner._voice_realtime_controllers = {(None, 5): controller}

    runner._notify_voice_realtime_blocked(
        SimpleNamespace(_voice_ack_guild=(5, 77)),
        "Hermes needs your approval in Discord.",
    )

    controller.notify.assert_called_once_with(
        "Hermes needs your approval in Discord."
    )


def test_notice_is_silent_without_active_consult():
    runner = object.__new__(GatewayRunner)
    controller = MagicMock(consult_active=False)
    runner._voice_realtime_controllers = {(None, 5): controller}

    runner._notify_voice_realtime_blocked(
        SimpleNamespace(_voice_ack_guild=(5, 77)),
        "Hermes needs your approval in Discord.",
    )

    controller.notify.assert_not_called()


def test_approval_notify_sync_reaches_voice_controller():
    """The production notify callback (TurnRunner._approval_notify_sync)
    resolves the mixin method through the owning GatewayRunner — a plain
    ``self._notify_voice_realtime_blocked`` would raise AttributeError and
    auto-deny every gateway dangerous-command approval."""
    controller = MagicMock(consult_active=True)
    turn_runner = _make_turn_runner(controller)

    turn_runner._approval_notify_sync(
        {"command": "rm -rf /tmp/x", "description": "dangerous command"},
    )

    controller.notify.assert_called_once_with(
        "Hermes needs your approval in Discord."
    )
    turn_runner._ctx._status_adapter.pause_typing_for_chat.assert_called_once_with(
        "chat-1"
    )


def test_await_gateway_decision_drives_notify_without_notify_failed(monkeypatch):
    """End-to-end over tools.approval: the registered callback must survive
    _await_gateway_decision's notify step (notify_failed would silently
    BLOCK the tool call before the user ever sees a prompt)."""
    controller = MagicMock(consult_active=True)
    turn_runner = _make_turn_runner(controller)
    notify_cb = turn_runner._approval_notify_sync
    # Expire the wait immediately: this test covers the notify leg, not the
    # human-response poll loop.
    monkeypatch.setattr(approval_context, "_get_approval_timeout", lambda: 0)

    decision = approval._await_gateway_decision(
        "sess-voice",
        notify_cb,
        {
            "command": "rm -rf /tmp/x",
            "description": "dangerous command",
            "pattern_key": "rm",
            "pattern_keys": ["rm"],
        },
    )

    assert not decision.get("notify_failed")
    controller.notify.assert_called_once_with(
        "Hermes needs your approval in Discord."
    )
