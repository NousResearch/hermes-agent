"""Regression tests for #170690: explicit /busy interrupt & subagent steer fan-out.

1. When the user explicitly selects ``/busy interrupt`` (or configures
   ``display.busy_input_mode: interrupt``), active subagents must NOT silently
   demote ``interrupt`` to ``queue``, and the busy path must call
   ``running_agent.interrupt()`` rather than ``redirect()`` (which degrades to
   ``steer()`` during ``_executing_tools`` and leaves blocking ``delegate_task``
   running). Default (non-explicit) ``interrupt`` still demotes to ``queue``
   (#30170).
2. When ``AIAgent.redirect()`` degrades to ``steer()`` during tool execution
   with active subagents, it must also fan out the steer to ``_active_children``.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource, build_session_key


def _make_source(chat_id: str = "123") -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        chat_id=chat_id,
        chat_type="dm",
        user_id="user1",
    )


def _make_event(text: str = "stop and answer me", chat_id: str = "123") -> MessageEvent:
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=_make_source(chat_id),
        message_id="msg1",
    )


def _make_runner() -> GatewayRunner:
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***")}
    )
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._draining = False
    runner.adapters = {}
    runner.session_store = None
    runner.hooks = SimpleNamespace(emit=AsyncMock(), loaded_hooks=False)
    runner._is_user_authorized = lambda _source: True
    runner._is_user_authorized_for_source = lambda _source: True
    runner._admit_bot_message_for_source = lambda _source: True
    runner._admit_bot_chain = lambda _event: True
    runner._mute_drops = lambda _event: False
    runner._busy_input_mode = "interrupt"
    runner._busy_text_mode = "interrupt"
    return runner


def _make_adapter() -> MagicMock:
    adapter = MagicMock()
    adapter._pending_messages = {}
    adapter._send_with_retry = AsyncMock()
    adapter.config = MagicMock()
    adapter.config.extra = {}
    adapter.platform = Platform.TELEGRAM
    return adapter


def _make_parent_with_subagents() -> MagicMock:
    parent = MagicMock()
    parent._active_children = [MagicMock()]
    parent._active_children_lock = threading.Lock()
    parent._supports_active_turn_redirect = True
    parent.get_activity_summary.return_value = {
        "api_call_count": 4,
        "max_iterations": 60,
        "current_tool": "delegate_task",
    }
    return parent


@pytest.mark.asyncio
async def test_explicit_busy_interrupt_not_demoted_when_subagents_active(tmp_path, monkeypatch):
    """Explicit /busy interrupt must interrupt the parent (not demote to queue or redirect)."""
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text("", encoding="utf-8")

    runner = _make_runner()
    adapter = _make_adapter()
    runner.adapters[Platform.TELEGRAM] = adapter

    # User explicitly runs /busy interrupt.
    cmd_event = _make_event("/busy interrupt")
    with patch("cli.save_config_value", return_value=True):
        await runner._handle_busy_command(cmd_event)

    sk = build_session_key(cmd_event.source)
    parent = _make_parent_with_subagents()
    runner._session_state(sk).turn.agent = parent

    follow_up = _make_event("hey, stop the subagent and talk to me")
    await runner._handle_active_session_busy_message(follow_up, sk)

    parent.interrupt.assert_called_once_with("hey, stop the subagent and talk to me")
    parent.redirect.assert_not_called()
    ack = adapter._send_with_retry.call_args.kwargs.get("content", "")
    assert "Subagent working" not in ack

    # PRIORITY path must also honor explicit /busy interrupt when subagents are active.
    parent.interrupt.reset_mock()
    priority_event = _make_event("priority interrupt")
    await runner._hm_handle_running_session_message(priority_event, priority_event.source, sk)
    parent.interrupt.assert_called_once_with("priority interrupt")
    parent.redirect.assert_not_called()


def test_redirect_during_tool_execution_fans_out_steer_to_active_children():
    """AIAgent.redirect() during _executing_tools must steer active children, not just parent."""
    from agent.interrupt_control import InterruptControlMixin

    class _StubAgent(InterruptControlMixin):
        def __init__(self):
            self._executing_tools = True
            self._active_children_lock = threading.Lock()
            self._active_children = []
            self._pending_steer = None
            self._pending_steer_lock = threading.Lock()
            self._pending_redirect = None
            self._pending_redirect_lock = threading.Lock()
            self._interrupt_requested = False
            self._turn_user_intervened = False

    parent = _StubAgent()
    child = _StubAgent()
    parent._active_children.append(child)

    assert parent.redirect("focus on the failing test") is True
    assert parent._drain_pending_steer() == "focus on the failing test"
    assert child._drain_pending_steer() == "focus on the failing test"
