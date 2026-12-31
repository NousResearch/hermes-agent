"""Buffered provider diagnostics through the gateway's production status callback."""

from __future__ import annotations

import asyncio

import pytest

from agent.fallback_notice import announce_fallback_switch
from agent.stream_diag import buffer_connect_exhausted_notice, connect_exhausted_notice
from gateway.config import Platform
from gateway.run_turn_runner import TurnRunner
from gateway.session import SessionSource
from gateway.turn_context import TurnContext
from gateway.warning_notifications import TerminalFailureText
from run_agent import AIAgent
from tests.gateway.test_telegram_noise_filter import (
    CHAT_PLATFORMS,
    FALLBACK_NOTICE,
    PROVIDER_WATCHDOG_KILL_NOTICES,
)


def _agent_wired_to_surface(platform: str):
    """Run scheduled sends inline and capture the adapter and stdout separately."""
    agent = object.__new__(AIAgent)
    agent.log_prefix = ""
    agent.suppress_status_output = False
    agent._mute_post_response = False
    agent._executing_tools = False

    bubbles: list[str] = []
    stdout_lines: list[str] = []
    agent._print_fn = lambda *args, **kwargs: stdout_lines.append(
        " ".join(str(a) for a in args)
    )

    class Transport:
        async def send(self, chat_id, text, metadata=None):
            bubbles.append(text)

    ctx = TurnContext(
        source=SessionSource(platform=Platform(platform), chat_id="chat", chat_type="dm"),
        user_config={}, _run_still_current=lambda: True,
        _status_adapter_pinned=Transport(), _status_chat_id="chat",
    )
    turn = TurnRunner(None, ctx)
    turn._schedule = lambda coro, *args: asyncio.run(coro)
    agent.status_callback = turn._status_callback_sync
    return agent, bubbles, stdout_lines


@pytest.mark.parametrize("platform", CHAT_PLATFORMS)
@pytest.mark.parametrize(
    "notice", PROVIDER_WATCHDOG_KILL_NOTICES, ids=lambda m: m.strip()[:48]
)
def test_terminal_failure_keeps_watchdog_notice_out_of_chat(platform, notice):
    """A flushed watchdog kill notice reaches stdout/logs but never a bubble."""
    agent, bubbles, stdout_lines = _agent_wired_to_surface(platform)

    agent._buffer_diagnostic_status(notice)
    # Buffered only — nothing emitted while the retry loop is still trying.
    assert bubbles == []
    assert stdout_lines == []

    # Terminal failure replays the buffer.
    agent._flush_status_buffer()

    assert bubbles == []
    # The operator surface still gets it — this is suppression, not deletion.
    assert stdout_lines == [notice]


@pytest.mark.parametrize("platform", CHAT_PLATFORMS)
def test_terminal_failure_delivers_actionable_notices_only(platform):
    """Switches are immediate, connection errors buffered, and final-reply copies suppressed."""
    agent, bubbles, stdout_lines = _agent_wired_to_surface(platform)

    for message in PROVIDER_WATCHDOG_KILL_NOTICES:
        agent._buffer_diagnostic_status(message)
    announce_fallback_switch(agent, FALLBACK_NOTICE)
    assert bubbles == [FALLBACK_NOTICE]

    error = TimeoutError("connect timeout")
    endpoint = "https://provider.example"
    terminal = connect_exhausted_notice(error, attempts=4, base_url=endpoint)
    buffer_connect_exhausted_notice(agent, error, attempts=4, base_url=endpoint)
    agent._flush_status_buffer()
    agent._emit_diagnostic_status(TerminalFailureText(terminal))

    assert bubbles == [FALLBACK_NOTICE, terminal]
    assert stdout_lines == [FALLBACK_NOTICE, *PROVIDER_WATCHDOG_KILL_NOTICES, terminal, terminal]


@pytest.mark.parametrize(
    "notice", PROVIDER_WATCHDOG_KILL_NOTICES, ids=lambda m: m.strip()[:48]
)
def test_successful_recovery_emits_nothing_anywhere(notice):
    """When the retry loop recovers, the buffer is dropped, not flushed."""
    agent, bubbles, stdout_lines = _agent_wired_to_surface("telegram")

    agent._buffer_diagnostic_status(notice)
    agent._clear_status_buffer()
    agent._flush_status_buffer()

    assert bubbles == []
    assert stdout_lines == []


@pytest.mark.parametrize(
    "notice", PROVIDER_WATCHDOG_KILL_NOTICES, ids=lambda m: m.strip()[:48]
)
@pytest.mark.parametrize("platform", ["api_server", "webhook", "msgraph_webhook"])
def test_programmatic_surface_receives_watchdog_notice_as_bubble(platform, notice):
    """API/webhook consumers keep the raw diagnostic on the delivery path too."""
    agent, bubbles, _ = _agent_wired_to_surface(platform)

    agent._buffer_diagnostic_status(notice)
    agent._flush_status_buffer()

    assert bubbles == [notice]
