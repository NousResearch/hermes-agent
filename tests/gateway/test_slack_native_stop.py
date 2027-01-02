"""Slack's native Stop button (``agent_session_stopped``) acts as ``/stop`` in its thread."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
from hermes_cli.slack_cli import _build_full_manifest
from gateway.stop_processes import runs_a_stop_may_end
from tests.gateway.test_slack import SlackAdapter


class _AgentSessionsClient:
    agents_sessions_setStatus = AsyncMock()
    assistant_threads_setStatus = AsyncMock()


@pytest.mark.asyncio
@pytest.mark.parametrize("authorized, accepted", [(True, True), (True, False), (False, False)])
async def test_native_stop_acts_as_stop_in_its_thread_for_authorized_users_only(authorized, accepted):
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-fake"))
    client = _AgentSessionsClient()
    client.agents_sessions_setStatus.reset_mock()
    adapter._app = object()
    adapter._get_client = lambda *a, **kw: client
    adapter._team_clients = {"T1": client}
    adapter._authorization_check = lambda *a, **kw: authorized
    # The gateway refuses /stop from someone without access to it (admin-only commands).
    adapter.handle_message = AsyncMock(side_effect=lambda event: event.accept_interrupt() if accepted else None)
    event = {"type": "agent_session_stopped", "channel": "C1", "user": "U1",
             "thread_ts": "1700.0001", "streaming_message_ts": [], "event_ts": "1700.0009"}

    # Org-wide install: the envelope names a workspace the app is not installed in, and the turn is
    # keyed to the installed one, so a stop keyed to the envelope would miss it (#143792).
    await adapter._handle_agent_session_stopped(
        event, {"team_id": "T_ORG", "authorizations": [{"team_id": None}], "event": event})

    if not authorized:
        adapter.handle_message.assert_not_awaited()
        client.agents_sessions_setStatus.assert_not_awaited()
        return
    stop = adapter.handle_message.await_args.args[0]
    assert stop.text == "/stop" and stop.get_command() == "stop"
    assert (stop.source.chat_id, stop.source.thread_id, stop.source.user_id, stop.source.scope_id) == (
        "C1", "1700.0001", "U1", "T1")
    assert stop.raw_message["stop_only_thread"] == "1700.0001"
    if accepted:
        client.agents_sessions_setStatus.assert_any_await(channel_id="C1", thread_ts="1700.0001", status="active")
    else:  # the turn is still running, so Slack must not show it as finished
        client.agents_sessions_setStatus.assert_not_awaited()


def test_a_pressed_stop_leaves_the_turn_answering_another_thread():
    """A one-session DM keys without the thread, so the chat-wide reach of a typed /stop would end a later turn."""
    turn = SimpleNamespace(event=SimpleNamespace(
        source=SimpleNamespace(thread_id=None), message_id="1700.0005", raw_message={"ts": "1700.0005"}))
    runner = SimpleNamespace(_peek_session_state=lambda key: SimpleNamespace(turn=turn))
    runs = [("agent:main:slack:dm:D1", "dm", "")]

    def reach(**payload):
        return runs_a_stop_may_end(runner, SimpleNamespace(raw_message={"command": "/stop", **payload}), runs)
    assert reach() == runs
    assert reach(stop_only_thread="1700.0005") == runs
    assert reach(stop_only_thread="1700.0001") == []


def test_agent_manifest_subscribes_to_native_stop():
    manifest = _build_full_manifest("Hermes", "x", messaging_experience="agent")
    assert "agent_session_stopped" in manifest["settings"]["event_subscriptions"]["bot_events"]
