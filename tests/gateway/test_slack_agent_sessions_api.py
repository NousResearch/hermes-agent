"""Slack adapter routing onto the slack-sdk Agent Sessions API (agents.sessions.*)."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from tests.gateway.test_slack import SlackAdapter, _slack_mod


@pytest.fixture(autouse=True)
def _pin_legacy_assistant_threads_api():
    """Pin the SDK capability probe to the legacy assistant.threads API and
    restore it afterwards, so tests that flip the cached flag on don't leak."""
    prev = _slack_mod._AGENT_SESSIONS_SUPPORTED
    _slack_mod._AGENT_SESSIONS_SUPPORTED = False
    yield
    _slack_mod._AGENT_SESSIONS_SUPPORTED = prev


class TestAgentSessionsApiRouting:
    """slack-sdk 3.44.0 Agent Sessions API (assistant_view deprecation Feb 2027).

    When the installed slack-sdk ships agents.sessions.* typed methods, status
    and title calls route through them; older SDKs keep using the legacy
    assistant.threads.* methods (compat bridge on Slack's side).
    """

    def _adapter(self):
        config = PlatformConfig(enabled=True, token="xoxb-fake-token")
        a = SlackAdapter(config)
        a._app = MagicMock()
        a._app.client = AsyncMock()
        return a

    @pytest.mark.asyncio
    async def test_typing_uses_agent_sessions_when_supported(self):
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        a._app.client.agents_sessions_setStatus = AsyncMock()
        a._app.client.assistant_threads_setStatus = AsyncMock()
        await a.send_typing("C123", metadata={"thread_id": "parent_ts"})
        a._app.client.agents_sessions_setStatus.assert_called_once_with(
            channel_id="C123",
            thread_ts="parent_ts",
            status="processing",
        )
        a._app.client.assistant_threads_setStatus.assert_not_called()


    @pytest.mark.asyncio
    async def test_stop_typing_clears_via_agent_sessions(self):
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        a._app.client.agents_sessions_setStatus = AsyncMock()
        a._app.client.assistant_threads_setStatus = AsyncMock()
        await a.send_typing("C123", metadata={"thread_id": "parent_ts"})
        a._app.client.agents_sessions_setStatus.reset_mock()
        await a.stop_typing("C123", metadata={"thread_id": "parent_ts"})
        a._app.client.agents_sessions_setStatus.assert_called_once_with(
            channel_id="C123",
            thread_ts="parent_ts",
            status="active",
        )
        a._app.client.assistant_threads_setStatus.assert_not_called()

    @pytest.mark.asyncio
    async def test_thread_title_uses_agents_sessions_rename(self):
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        a.config.extra["assistant_thread_titles"] = True
        a._app.client.agents_sessions_rename = AsyncMock()
        a._app.client.assistant_threads_setTitle = AsyncMock()
        await a._set_assistant_thread_title("D123", "171234.0001", "Summarize the incident")
        a._app.client.agents_sessions_rename.assert_called_once_with(
            channel_id="D123",
            thread_ts="171234.0001",
            title="Summarize the incident",
        )
        a._app.client.assistant_threads_setTitle.assert_not_called()

    @pytest.mark.asyncio
    async def test_status_failure_logs_warning(self, caplog):
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        a._app.client.agents_sessions_setStatus = AsyncMock(side_effect=RuntimeError("invalid_status"))
        with caplog.at_level("WARNING"):
            await a.send_typing("C123", metadata={"thread_id": "parent_ts"})
        assert any(r.levelname == "WARNING" and "agents.sessions.setStatus" in r.getMessage()
                   for r in caplog.records)

    @pytest.mark.asyncio
    async def test_legacy_sdk_still_sends_text_and_empty_clear(self):
        a = self._adapter()  # fixture pins the legacy API
        a._app.client.assistant_threads_setStatus = AsyncMock()
        await a.send_typing("C123", metadata={"thread_id": "parent_ts"})
        assert a._app.client.assistant_threads_setStatus.call_args.kwargs["status"] == "is thinking..."
        await a.stop_typing("C123", metadata={"thread_id": "parent_ts"})
        assert a._app.client.assistant_threads_setStatus.call_args.kwargs["status"] == ""

    @pytest.mark.asyncio
    async def test_missing_stop_subscription_warning_logged_once(self, caplog):
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        resp = MagicMock()
        resp.data = {"ok": True, "warnings": ["missing_agent_session_stopped_event_subscription"]}
        a._app.client.agents_sessions_setStatus = AsyncMock(return_value=resp)
        with caplog.at_level("WARNING"):
            await a._set_thread_status("C123", "T1", "1.0", "processing", "x")
            await a._set_thread_status("C123", "T1", "1.0", "processing", "x")
        hits = [r for r in caplog.records if "agent_session_stopped" in r.getMessage()]
        assert len(hits) == 1

    @pytest.mark.asyncio
    async def test_approval_card_suspends_and_typing_refresh_does_not_override(self):
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        a._app.client.agents_sessions_setStatus = AsyncMock()
        md = {"thread_id": "parent_ts", "team_id": "T1"}
        await a._mark_suspended("C123", md)
        a._app.client.agents_sessions_setStatus.assert_called_once_with(
            channel_id="C123", thread_ts="parent_ts", status="suspended")
        a._app.client.agents_sessions_setStatus.reset_mock()
        await a.send_typing("C123", metadata=md)  # keep-typing refresh while the card waits
        a._app.client.agents_sessions_setStatus.assert_not_called()
        await a._resume_after_card("C123", "T1", "parent_ts")
        a._app.client.agents_sessions_setStatus.assert_called_once_with(
            channel_id="C123", thread_ts="parent_ts", status="processing")
        a._app.client.agents_sessions_setStatus.reset_mock()
        await a.send_typing("C123", metadata=md)
        assert a._app.client.agents_sessions_setStatus.call_args.kwargs["status"] == "processing"

    @pytest.mark.asyncio
    async def test_suspended_is_noop_on_legacy_sdk(self):
        a = self._adapter()
        a._app.client.assistant_threads_setStatus = AsyncMock()
        await a._mark_suspended("C123", {"thread_id": "parent_ts"})
        a._app.client.assistant_threads_setStatus.assert_not_called()


class TestAgentSessionStopped:
    """Stop button: ``agent_session_stopped`` -> the existing /stop path, same authorization."""

    def _adapter(self):
        config = PlatformConfig(enabled=True, token="***")
        a = SlackAdapter(config)
        a._app = MagicMock()
        a._app.client = AsyncMock()
        a._handle_slack_message = AsyncMock()
        return a

    @pytest.mark.asyncio
    async def test_stop_routes_as_stop_message_from_clicking_user(self):
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        a._app.client.agents_sessions_setStatus = AsyncMock()
        await a._handle_agent_session_stopped(
            {"type": "agent_session_stopped", "channel": "C1", "user": "U9",
             "thread_ts": "1.5", "event_ts": "2.0"}, {"team_id": "T1"})
        msg = a._handle_slack_message.call_args.args[0]
        assert (msg["text"], msg["user"], msg["channel"], msg["thread_ts"]) == ("/stop", "U9", "C1", "1.5")
        assert msg["_hermes_force_process"] is True  # no mention needed; user/channel auth still applies
        a._app.client.agents_sessions_setStatus.assert_called_once_with(
            channel_id="C1", thread_ts="1.5", status="active")

    @pytest.mark.asyncio
    async def test_stop_without_user_is_dropped(self):
        a = self._adapter()
        await a._handle_agent_session_stopped({"type": "agent_session_stopped", "channel": "C1"}, {})
        a._handle_slack_message.assert_not_called()

    @pytest.mark.asyncio
    async def test_listener_registered(self):
        a = self._adapter()
        registered = []
        a._app.event = lambda et: (registered.append(et) or (lambda fn: fn))
        a._app.action = lambda *x, **k: (lambda fn: fn)
        a._app.command = lambda *x, **k: (lambda fn: fn)
        a._app.view = lambda *x, **k: (lambda fn: fn)
        a._register_bolt_handlers()
        assert "agent_session_stopped" in [r for r in registered if isinstance(r, str)]
