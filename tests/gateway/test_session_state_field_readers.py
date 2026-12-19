"""Behaviour of the gateway readers that moved off the legacy dict views
(_running_agents_ts, _busy_ack_ts, _queued_events, _pending_approvals) onto SessionState fields."""

import time
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from agent.i18n import t
from gateway.platforms.event import MessageEvent
from gateway.run import _AGENT_PENDING_SENTINEL
from gateway.session import SessionEntry, build_session_key
from tests.gateway.restart_test_helpers import make_restart_runner, make_restart_source
from tests.gateway.test_status_command import _make_runner


def _event(text: str) -> MessageEvent:
    return MessageEvent(text=text, source=make_restart_source(), message_id="1")


@pytest.mark.asyncio
@pytest.mark.parametrize("approvals", [{"command": "rm -rf /tmp/x"}, {}], ids=["prompt", "empty-prompt"])
@pytest.mark.parametrize(("command", "stale_key"), [
    ("/approve", "gateway.approval_expired"),
    ("/deny", "gateway.deny.stale"),
])
async def test_stale_approval_prompt_is_reported_once_and_dropped(command, stale_key, approvals):
    runner, _adapter = make_restart_runner()
    event = _event(command)
    key = runner._session_key_for_source(event.source)
    runner._session_state(key).persistent.approvals = approvals
    handler = runner._handle_approve_command if command == "/approve" else runner._handle_deny_command

    assert await handler(event) == t(stale_key)
    assert runner._session_state(key).persistent.approvals is None
    assert await handler(event) != t(stale_key)


@pytest.mark.asyncio
async def test_approve_without_session_state_creates_no_row():
    runner, _adapter = make_restart_runner()
    event = _event("/approve")

    assert await runner._handle_approve_command(event) == t("gateway.approve.no_pending")
    assert runner._session_key_for_source(event.source) not in (runner.__dict__.get("_sessions") or {})


@pytest.mark.asyncio
async def test_agents_elapsed_comes_from_turn_started_ts():
    event = _event("/agents")
    key = build_session_key(event.source)
    runner = _make_runner(SessionEntry(key, "sid-1", datetime.now(), datetime.now()))
    running = MagicMock(session_id="sid-1", model="m")
    runner._running_agents = {key: running, "foreign": _AGENT_PENDING_SENTINEL}
    turn = runner._session_state(key).turn
    turn.started_ts = time.time() - 3725
    out = await runner._handle_agents_command(event)
    assert "1h 2m" in out and "foreign" not in out
    assert t("gateway.agents.state_starting") not in out

    turn.agent = _AGENT_PENDING_SENTINEL
    turn.started_ts = 0
    out = await runner._handle_agents_command(event)
    assert t("gateway.agents.state_starting") in out and " 0s" not in out


@pytest.mark.asyncio
async def test_stop_flushes_only_nonempty_overflow_and_resets_turn_timestamps():
    runner, _adapter = make_restart_runner()
    runner._restart_drain_timeout = 0.0
    first, second = _event("first"), _event("second")
    runner._session_state("a").turn.started_ts = 5.0
    runner._session_state("a").turn.busy_ack_ts = 6.0
    runner._session_state("b").conversation.queued_events = [first, second]
    runner._session_state("c")
    flushed = []

    with (
        patch("gateway.status.remove_pid_file"),
        patch("gateway.status.publish_runtime_status"),
        patch("agent.auxiliary_client.shutdown_cached_clients"),
        patch("gateway.shutdown_flush.flush_overflow_to_file",
              side_effect=lambda mapping, **_kw: flushed.append(mapping)),
    ):
        await runner.stop()

    assert flushed == [{"b": [first, second]}]
    state = runner._sessions_map()["a"]
    assert (state.turn.started_ts, state.turn.busy_ack_ts) == (0.0, 0.0)
