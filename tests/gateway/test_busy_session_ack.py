"""Tests for busy-session acknowledgment when user sends messages during active agent runs.

Verifies that users get an immediate status response instead of total silence
when the agent is working on a task. See PR fix for the @Lonely__MH report.
"""
import time
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest

from gateway.platforms.base import (
    Platform,
    SessionSource,
    build_session_key,
)
from gateway.platforms.event import MessageEvent, MessageType


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_event(text="hello", chat_id="123", platform_val="telegram"):
    """Build a minimal MessageEvent."""
    source = SessionSource(
        platform=MagicMock(value=platform_val),
        chat_id=chat_id,
        chat_type="private",
        user_id="user1",
    )
    evt = MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=source,
        message_id="msg1",
    )
    return evt


def _make_runner():
    """Build a minimal GatewayRunner-like object for testing."""
    from gateway.run import GatewayRunner, _AGENT_PENDING_SENTINEL

    runner = object.__new__(GatewayRunner)
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._draining = False
    runner._busy_text_mode = "interrupt"
    runner.adapters = {}
    runner.config = MagicMock()
    runner.config.group_sessions_per_user = True
    runner.config.thread_sessions_per_user = False
    runner.session_store = None
    runner.hooks = MagicMock()
    runner.hooks.emit = AsyncMock()
    runner.pairing_store = MagicMock()
    runner.pairing_store.is_approved.return_value = True
    runner._is_user_authorized = lambda _source: True
    return runner, _AGENT_PENDING_SENTINEL


def _make_adapter(platform_val="telegram"):
    """Build a minimal adapter mock."""
    adapter = MagicMock()
    adapter._pending_messages = {}
    adapter._send_with_retry = AsyncMock()
    adapter.config = MagicMock()
    adapter.config.extra = {}
    adapter.platform = MagicMock(value=platform_val)
    adapter._text_debounce = {}
    adapter._busy_text_debounce_seconds = 0.6
    return adapter


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBusySessionAck:
    """User sends a message while agent is running — should get acknowledgment."""

    @pytest.mark.asyncio
    async def test_busy_ack_is_not_sent_to_a_bot_peer(self):
        """Regression for #137027: runtime acknowledgements must not restart bot loops."""
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        event = _make_event()
        event.source.is_bot = True
        adapter = _make_adapter()

        await GatewayRunner._send_busy_ack_reply(runner, event, adapter, "⚡ Interrupting current task")

        adapter._send_with_retry.assert_not_awaited()


    @pytest.mark.asyncio
    async def test_telegram_grace_followups_respect_queue_fifo(self, monkeypatch):
        """Rapid Telegram text follow-ups in queue mode must not merge."""
        from gateway.run import GatewayRunner

        monkeypatch.setenv("HERMES_TELEGRAM_FOLLOWUP_GRACE_SECONDS", "3.0")

        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "queue"
        adapter = _make_adapter()

        source = SessionSource(
            platform=Platform.TELEGRAM,
            chat_id="123",
            chat_type="dm",
            user_id="user1",
        )
        sk = build_session_key(source)
        runner.adapters[source.platform] = adapter

        agent = MagicMock()
        agent.get_activity_summary.return_value = {
            "seconds_since_activity": 0.0,
        }
        runner._running_agents[sk] = agent
        runner._session_state(sk).turn.started_ts = time.time()

        events = [
            MessageEvent(
                text=text,
                message_type=MessageType.TEXT,
                source=source,
                message_id=f"m-{idx}",
            )
            for idx, text in enumerate(("first", "second", "third"), start=1)
        ]

        for event in events:
            result = await GatewayRunner._handle_message(runner, event)
            assert result is None

        assert adapter._pending_messages[sk].text == "first"
        assert [event.text for event in runner._session_state(sk).conversation.queued_events] == [
            "second",
            "third",
        ]
        agent.interrupt.assert_not_called()

    @pytest.mark.asyncio
    async def test_sends_ack_when_agent_running(self):
        """First message during busy session should get a status ack."""
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "interrupt"
        adapter = _make_adapter()

        event = _make_event(text="Are you working?")
        sk = build_session_key(event.source)

        # Simulate running agent
        agent = MagicMock()
        agent.get_activity_summary.return_value = {
            "api_call_count": 21,
            "max_iterations": 60,
            "current_tool": "terminal",
            "last_activity_ts": time.time(),
            "last_activity_desc": "terminal",
            "seconds_since_activity": 1.0,
        }
        runner._running_agents[sk] = agent
        runner._session_state(sk).turn.started_ts = time.time() - 600  # 10 min ago
        runner.adapters[event.source.platform] = adapter

        result = await runner._handle_active_session_busy_message(event, sk)

        assert result is True  # handled
        # Verify ack was sent
        adapter._send_with_retry.assert_called_once()
        call_kwargs = adapter._send_with_retry.call_args
        content = call_kwargs.kwargs.get("content") or call_kwargs[1].get("content", "")
        if not content and call_kwargs.args:
            # positional args
            content = str(call_kwargs)
        assert "Interrupting" in content or "respond" in content
        assert "/stop" not in content  # no need — we ARE interrupting

        # Verify agent interrupt was called
        agent.interrupt.assert_called_once_with("Are you working?")


    @pytest.mark.asyncio
    async def test_steer_mode_calls_agent_steer_no_interrupt_no_queue(self, monkeypatch):
        """busy_input_mode='steer' injects via agent.steer() and skips queueing."""
        import gateway.run as _gr

        monkeypatch.delenv("HERMES_GATEWAY_BUSY_STEER_ACK_ENABLED", raising=False)
        monkeypatch.setattr(_gr, "_load_gateway_config", dict)
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "steer"
        adapter = _make_adapter()

        event = _make_event(text="also check the tests")
        sk = build_session_key(event.source)
        runner.adapters[event.source.platform] = adapter

        agent = MagicMock()
        agent.steer = MagicMock(return_value=True)
        runner._running_agents[sk] = agent

        with patch("gateway.platforms.base.merge_pending_message_event") as mock_merge:
            await runner._handle_active_session_busy_message(event, sk)

        # VERIFY: Agent was steered, NOT interrupted
        agent.steer.assert_called_once()
        injected = agent.steer.call_args.args[0]
        assert injected.endswith("also check the tests")
        assert '"chat_id": "123"' in injected
        agent.interrupt.assert_not_called()

        # VERIFY: No queueing — successful steer must NOT replay as next turn
        mock_merge.assert_not_called()

        # VERIFY: Ack mentions steer wording
        adapter._send_with_retry.assert_called_once()
        call_kwargs = adapter._send_with_retry.call_args
        content = call_kwargs.kwargs.get("content") or call_kwargs[1].get("content", "")
        assert "Steered" in content or "steer" in content.lower()
        assert "Interrupting" not in content

    @pytest.mark.asyncio
    async def test_steer_mode_transcribes_voice_before_injection(self, monkeypatch):
        """A busy voice follow-up is transcribed and steered, never queued."""
        import gateway.run as _gr

        monkeypatch.delenv("HERMES_GATEWAY_BUSY_STEER_ACK_ENABLED", raising=False)
        monkeypatch.setattr(_gr, "_load_gateway_config", dict)
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "steer"
        runner._should_echo_stt_transcripts = MagicMock(return_value=False)
        runner._enrich_message_with_transcription = AsyncMock(
            return_value=('"yönü teknik mimariye çevir"', ["yönü teknik mimariye çevir"])
        )
        adapter = _make_adapter()

        event = _make_event(text="")
        event.message_type = MessageType.VOICE
        event.media_urls = ["/tmp/follow-up.ogg"]
        event.media_types = ["audio/ogg"]
        sk = build_session_key(event.source)
        runner.adapters[event.source.platform] = adapter

        agent = MagicMock()
        agent.steer = MagicMock(return_value=True)
        runner._running_agents[sk] = agent

        await runner._handle_active_session_busy_message(event, sk)

        runner._enrich_message_with_transcription.assert_awaited_once_with(
            "", ["/tmp/follow-up.ogg"], ANY
        )
        agent.steer.assert_called_once()
        injected = agent.steer.call_args.args[0]
        assert injected.endswith('"yönü teknik mimariye çevir"')
        assert '"chat_id": "123"' in injected
        agent.interrupt.assert_not_called()
        assert sk not in adapter._pending_messages
        content = adapter._send_with_retry.call_args.kwargs["content"]
        assert "Steered" in content
        assert "Queued" not in content


    @pytest.mark.asyncio
    async def test_steer_mode_falls_back_to_queue_when_agent_rejects(self):
        """If agent.steer() returns False, fall back to queue behavior."""
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "steer"
        adapter = _make_adapter()

        event = _make_event(text="empty or rejected")
        sk = build_session_key(event.source)
        runner.adapters[event.source.platform] = adapter

        agent = MagicMock()
        agent.steer = MagicMock(return_value=False)  # rejected
        runner._running_agents[sk] = agent

        await runner._handle_active_session_busy_message(event, sk)

        agent.steer.assert_called_once()
        agent.interrupt.assert_not_called()
        # Fell back to queue semantics: event was stored for the next turn
        # via the FIFO path (each follow-up its own turn — no newline-merge
        # that would mash separate messages together, #43066).
        assert adapter._pending_messages.get(sk) is event

        # Ack uses queue-mode wording (not steer, not interrupt)
        call_kwargs = adapter._send_with_retry.call_args
        content = call_kwargs.kwargs.get("content") or call_kwargs[1].get("content", "")
        assert "Queued for the next turn" in content
        assert "Steered" not in content

    @pytest.mark.asyncio
    async def test_steer_mode_falls_back_to_queue_when_agent_pending(self):
        """If agent is still starting (sentinel), steer mode falls back to queue."""
        runner, sentinel = _make_runner()
        runner._busy_input_mode = "steer"
        adapter = _make_adapter()

        event = _make_event(text="arrived too early")
        sk = build_session_key(event.source)
        runner.adapters[event.source.platform] = adapter

        # Agent is still being set up — sentinel in place
        runner._running_agents[sk] = sentinel

        await runner._handle_active_session_busy_message(event, sk)

        # Event was queued instead of steered (FIFO path, #43066)
        assert adapter._pending_messages.get(sk) is event

        call_kwargs = adapter._send_with_retry.call_args
        content = call_kwargs.kwargs.get("content") or call_kwargs[1].get("content", "")
        assert "Queued for the next turn" in content

    @pytest.mark.asyncio
    async def test_interrupt_mode_text_followups_fifo_not_merged(self):
        """Two TEXT follow-ups during a busy turn (interrupt mode) must each
        get their OWN next-turn slot via FIFO — NOT newline-merged into one
        mashed-together turn (#43066 sub-bug 2). Before the fix the
        interrupt/steer-fallback path called merge_pending_message_event
        with merge_text=True, collapsing 'first' and 'second' into
        'first\\nsecond' and destroying message boundaries."""
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "interrupt"
        adapter = _make_adapter()

        # Both events must share the SAME platform object so they resolve to
        # the same adapter (a fresh MagicMock per event would not).
        shared_platform = Platform.TELEGRAM

        def _evt(text):
            src = SessionSource(
                platform=shared_platform, chat_id="123",
                chat_type="dm", user_id="user1",
            )
            return MessageEvent(text=text, message_type=MessageType.TEXT,
                                source=src, message_id=f"m-{text[:5]}")

        first = _evt("first message")
        second = _evt("second message")
        sk = build_session_key(first.source)
        runner.adapters[shared_platform] = adapter

        agent = MagicMock()
        agent._active_children = []  # real list → not demoted to queue
        runner._running_agents[sk] = agent

        await runner._handle_active_session_busy_message(first, sk)
        runner._session_state(sk).turn.busy_ack_ts = 0.0  # avoid the 30s ack-debounce early return
        await runner._handle_active_session_busy_message(second, sk)

        # First lands in the head slot; second goes to the FIFO overflow —
        # they are NOT merged into a single pending event.
        head = adapter._pending_messages.get(sk)
        assert head is first
        assert head.text == "first message"  # not "first message\nsecond message"
        overflow = runner._session_state(sk).conversation.queued_events
        assert [e.text for e in overflow] == ["second message"]



    @pytest.mark.asyncio
    async def test_status_detail_omits_denominator_for_unbounded_max_iterations(
        self, monkeypatch,
    ):
        """#102806: a top-level session's real max_iterations is sys.maxsize
        (unlimited — see AIAgent's default). The busy-ack must not print that
        literal sentinel as an iteration ceiling."""
        import sys

        import gateway.run as _gr

        monkeypatch.setattr(
            _gr,
            "_load_gateway_config",
            lambda: {"display": {"platforms": {"telegram": {"busy_ack_detail": True}}}},
        )
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "interrupt"
        adapter = _make_adapter()

        event = _make_event(text="yo")
        sk = build_session_key(event.source)

        agent = MagicMock()
        agent.get_activity_summary.return_value = {
            "api_call_count": 3,
            "max_iterations": sys.maxsize,
            "current_tool": "terminal",
            "last_activity_ts": time.time(),
            "last_activity_desc": "terminal",
            "seconds_since_activity": 0.5,
        }
        runner._running_agents[sk] = agent
        runner._session_state(sk).turn.started_ts = time.time() - 600
        runner.adapters[event.source.platform] = adapter

        await runner._handle_active_session_busy_message(event, sk)

        call_kwargs = adapter._send_with_retry.call_args
        content = call_kwargs.kwargs.get("content", "")
        assert content
        assert str(sys.maxsize) not in content


class TestBusySessionOnboardingHint:
    """First-touch hint appended to the busy-ack the first time it fires."""

    @pytest.mark.asyncio
    async def test_first_busy_ack_appends_interrupt_hint(self, tmp_path, monkeypatch):
        """First busy-while-running message gets an extra hint about /busy."""
        import gateway.run as _gr

        monkeypatch.setattr(_gr, "_hermes_home", tmp_path)
        # mark_seen imports utils.atomic_yaml_write; make sure it resolves
        # against a writable dir by pointing _hermes_home at tmp_path.
        monkeypatch.setattr(_gr, "_load_gateway_config", dict)

        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "interrupt"
        adapter = _make_adapter()

        event = _make_event(text="ping")
        sk = build_session_key(event.source)

        agent = MagicMock()
        agent.get_activity_summary.return_value = {
            "api_call_count": 3, "max_iterations": 60,
            "current_tool": None, "last_activity_ts": time.time(),
            "last_activity_desc": "api", "seconds_since_activity": 0.1,
        }
        runner._running_agents[sk] = agent
        runner._session_state(sk).turn.started_ts = time.time() - 5
        runner.adapters[event.source.platform] = adapter

        await runner._handle_active_session_busy_message(event, sk)

        adapter._send_with_retry.assert_called_once()

        # The flag is now persisted to tmp_path/config.yaml
        import hermes_yaml as yaml
        cfg = yaml.safe_load((tmp_path / "config.yaml").read_text())
        assert cfg["onboarding"]["seen"]["busy_input_prompt"] is True


class TestLongRunningNotificationOwnership:
    """The long-running heartbeat must stop once its run no longer owns the
    session slot or the executor finished — otherwise a stale
    'running: delegate_task' bubble outlives the run that spawned it (#12029).
    """

    def test_notification_stops_after_session_ownership_moves(self):
        from gateway.run import GatewayRunner

        runner = object.__new__(GatewayRunner)
        runner._running_agents = {}

        original_agent = MagicMock()
        replacement_agent = MagicMock()
        runner._running_agents["sess"] = replacement_agent

        assert runner._should_emit_long_running_notification(
            "sess", original_agent, executor_task=None
        ) is False

    @pytest.mark.asyncio
    async def test_restart_during_heartbeat_edit_sends_no_fallback_bubble(self, monkeypatch):
        """The guard is rechecked after the awaited edit: a restart that begins while the edit is
        in flight must not be followed by a fresh "Working" send when that edit fails (#10990)."""
        import asyncio
        from types import SimpleNamespace
        from gateway.run import GatewayRunner
        from gateway.turn_context import TurnContext

        monkeypatch.setenv("HERMES_AGENT_NOTIFY_INTERVAL", "0.01")
        runner = object.__new__(GatewayRunner)
        runner._running_agents = {}
        runner._draining = runner._restart_requested = False
        adapter = MagicMock()
        first_send = AsyncMock(return_value=SimpleNamespace(success=True, message_id="hb-1"))
        adapter.send = first_send

        async def _edit_then_restart(*a, **k):
            runner._restart_requested = True  # restart notice goes out while the edit is awaited
            return SimpleNamespace(success=False)

        adapter.edit_message = AsyncMock(side_effect=_edit_then_restart)
        runner._delivery_adapter_for = lambda source: adapter
        runner._agent_activity_summary = staticmethod(lambda agent: None)
        agent = MagicMock()
        runner._running_agents["sess"] = agent
        disp = MagicMock()
        disp._display_surface_mode.return_value = "on"
        disp.resolve_display_setting.return_value = False
        ctx = TurnContext(source=SimpleNamespace(chat_id="c", platform="telegram"), session_key="sess")
        ctx.agent_holder[0] = agent

        await asyncio.wait_for(runner._run_agent_notify_long_running(disp, ctx, [None]), 5)

        assert first_send.await_count == 1  # the original heartbeat only
        adapter.edit_message.assert_awaited_once()

    @pytest.mark.parametrize("flag", ["_draining", "_restart_requested"])
    def test_notification_stops_once_shutdown_or_restart_begins(self, flag):
        """After the restart/shutdown notice a heartbeat would contradict it (#10990)."""
        from gateway.run import GatewayRunner

        runner = object.__new__(GatewayRunner)
        runner._running_agents = {}
        agent = MagicMock()
        runner._running_agents["sess"] = agent
        assert runner._should_emit_long_running_notification("sess", agent, executor_task=None) is True
        setattr(runner, flag, True)
        assert runner._should_emit_long_running_notification("sess", agent, executor_task=None) is False




# ---------------------------------------------------------------------------
# Per-platform busy_input_mode override
# ---------------------------------------------------------------------------

class TestPerPlatformBusyInputMode:
    """busy_input_mode can be overridden per platform via display.platforms.<platform>.

    Overrides are configured at startup into runner._busy_input_modes_by_platform
    (see GatewayRunner._load_busy_input_mode_by_platform), so the handler tests set the
    map directly; the loader itself is covered by TestBusyInputModeByPlatformLoader.
    """

    @pytest.mark.asyncio
    async def test_platform_steer_overrides_global_interrupt(self):
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "interrupt"
        runner._busy_input_modes_by_platform = {"sendblue": "steer"}
        adapter = _make_adapter(platform_val="sendblue")
        event = _make_event(text="steer this", platform_val="sendblue")
        sk = build_session_key(event.source)
        runner.adapters[event.source.platform] = adapter

        agent = MagicMock()
        agent.steer = MagicMock(return_value=True)
        runner._running_agents[sk] = agent

        with patch("gateway.platforms.base.merge_pending_message_event") as mock_merge:
            await runner._handle_active_session_busy_message(event, sk)

        agent.steer.assert_called_once()
        assert agent.steer.call_args.args[0].endswith("steer this")
        agent.interrupt.assert_not_called()
        mock_merge.assert_not_called()

    @pytest.mark.asyncio
    async def test_platform_interrupt_overrides_global_steer(self):
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "steer"
        runner._busy_input_modes_by_platform = {"sendblue": "interrupt"}
        adapter = _make_adapter(platform_val="sendblue")
        event = _make_event(text="interrupt this", platform_val="sendblue")
        sk = build_session_key(event.source)
        runner.adapters[event.source.platform] = adapter

        agent = MagicMock()
        runner._running_agents[sk] = agent
        runner._session_state(sk).turn.started_ts = time.time() - 600

        with patch("gateway.platforms.base.merge_pending_message_event"):
            await runner._handle_active_session_busy_message(event, sk)

        agent.interrupt.assert_called_once_with("interrupt this")
        agent.steer.assert_not_called()

    @pytest.mark.asyncio
    async def test_priority_path_honors_per_platform_queue_override(self):
        """The PRIORITY running-agent path also resolves the per-platform override."""
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "interrupt"
        runner._busy_input_modes_by_platform = {"signal": "queue"}
        adapter = _make_adapter(platform_val="signal")

        source = SessionSource(
            platform=Platform.SIGNAL, chat_id="123", chat_type="dm", user_id="user1",
        )
        event = MessageEvent(
            text="queue me", message_type=MessageType.TEXT, source=source, message_id="m-q",
        )
        sk = build_session_key(source)
        runner.adapters[source.platform] = adapter

        agent = MagicMock()
        agent.get_activity_summary.return_value = {
            "seconds_since_activity": 1.0,
            "last_activity_desc": "api",
            "api_call_count": 1,
            "max_iterations": 10,
        }
        runner._running_agents[sk] = agent
        runner._session_state(sk).turn.started_ts = time.time() - 120
        runner._queue_or_replace_pending_event = MagicMock()

        result = await GatewayRunner._handle_message(runner, event)

        runner._queue_or_replace_pending_event.assert_called_once_with(sk, event)
        agent.interrupt.assert_not_called()
        assert result is None

    @pytest.mark.asyncio
    async def test_unconfigured_platform_uses_global(self):
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "queue"
        runner._busy_input_modes_by_platform = {"sendblue": "steer"}
        event = _make_event(text="hi", platform_val="telegram")
        assert runner._effective_busy_input_mode(event.source) == "queue"

    def test_platform_interrupt_override_carries_text_mode(self):
        """Global queue + platform interrupt: that platform's ordinary text follows the override."""
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "queue"
        runner._busy_text_mode = "queue"
        runner._busy_text_mode_explicit = False
        runner._busy_input_modes_by_platform = {"sendblue": "interrupt"}

        assert runner._effective_busy_text_mode(_make_event(platform_val="sendblue").source) == "interrupt"
        assert runner._effective_busy_text_mode(_make_event(platform_val="telegram").source) == "queue"

    def test_explicit_legacy_text_mode_wins_over_platform_override(self):
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "queue"
        runner._busy_text_mode = "queue"
        runner._busy_text_mode_explicit = True
        runner._busy_input_modes_by_platform = {"sendblue": "interrupt"}

        assert runner._effective_busy_text_mode(_make_event(platform_val="sendblue").source) == "queue"

    @pytest.mark.asyncio
    async def test_platform_interrupt_overrides_global_queue_text_mode(self):
        """Global queue + platform interrupt: ordinary text interrupts instead of being queued."""
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "queue"
        runner._busy_text_mode = "queue"
        runner._busy_text_mode_explicit = False
        runner._busy_input_modes_by_platform = {"sendblue": "interrupt"}
        adapter = _make_adapter(platform_val="sendblue")
        event = _make_event(text="interrupt this", platform_val="sendblue")
        sk = build_session_key(event.source)
        runner.adapters[event.source.platform] = adapter

        agent = MagicMock()
        runner._running_agents[sk] = agent
        runner._session_state(sk).turn.started_ts = time.time() - 600

        with patch("gateway.platforms.base.merge_pending_message_event"):
            await runner._handle_active_session_busy_message(event, sk)

        agent.interrupt.assert_called_once_with("interrupt this")
        agent.steer.assert_not_called()

    @pytest.mark.asyncio
    async def test_platform_interrupt_overrides_global_queue_text_in_preempt(self):
        """The durable-FIFO preemption path also interrupts instead of queueing ordinary text."""
        from gateway.platforms.base import Platform
        from gateway.platforms.event import MessageEvent, MessageType

        runner, _sentinel = _make_runner()
        runner.config.multiplex_profiles = False
        runner._busy_input_mode = "queue"
        runner._busy_text_mode = "queue"
        runner._busy_text_mode_explicit = False
        runner._busy_input_modes_by_platform = {"signal": "interrupt"}
        source = SessionSource(
            platform=Platform.SIGNAL, chat_id="+15550000001", chat_type="dm", user_id="u1",
        )
        event = MessageEvent(
            text="interrupt this", message_type=MessageType.TEXT, source=source, message_id="m-i",
        )
        sk = build_session_key(source)
        adapter = _make_adapter(platform_val="signal")
        runner.adapters[source.platform] = adapter
        runner._delivery_adapter_for = lambda _source: adapter

        agent = MagicMock()
        runner._running_agents[sk] = agent
        runner._session_state(sk).turn.started_ts = time.time() - 600
        runner._resolve_busy_steer_or_redirect = AsyncMock(
            return_value=MagicMock(steered=False, redirected=False))
        runner._busy_interrupt_and_ack = AsyncMock()

        assert await runner._hm_busy_preempt(event, source, sk) is False
        runner._resolve_busy_steer_or_redirect.assert_awaited_once()
        runner._busy_interrupt_and_ack.assert_awaited_once()

    def test_missing_override_map_falls_back_to_global(self):
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "queue"
        if hasattr(runner, "_busy_input_modes_by_platform"):
            del runner._busy_input_modes_by_platform
        event = _make_event(text="hi", platform_val="telegram")
        assert runner._effective_busy_input_mode(event.source) == "queue"

    @pytest.mark.asyncio
    async def test_per_platform_interrupt_demoted_with_subagents(self):
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "queue"
        runner._busy_input_modes_by_platform = {"sendblue": "interrupt"}
        adapter = _make_adapter(platform_val="sendblue")
        event = _make_event(text="don't kill my subagents", platform_val="sendblue")
        sk = build_session_key(event.source)
        runner.adapters[event.source.platform] = adapter

        parent = MagicMock()
        parent._active_children = [MagicMock()]
        runner._running_agents[sk] = parent

        with patch("gateway.platforms.base.merge_pending_message_event"):
            await runner._handle_active_session_busy_message(event, sk)

        parent.interrupt.assert_not_called()

    @pytest.mark.asyncio
    async def test_per_platform_steer_fallback_to_queue_when_agent_pending(self):
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "interrupt"
        runner._busy_input_modes_by_platform = {"sendblue": "steer"}
        adapter = _make_adapter(platform_val="sendblue")
        event = _make_event(text="arrived too early", platform_val="sendblue")
        sk = build_session_key(event.source)
        runner.adapters[event.source.platform] = adapter

        runner._running_agents[sk] = _sentinel

        await runner._handle_active_session_busy_message(event, sk)

        assert adapter._pending_messages.get(sk) is event
        call_kwargs = adapter._send_with_retry.call_args
        content = call_kwargs.kwargs.get("content") or call_kwargs[1].get("content", "")
        assert "Queued for the next turn" in content


class TestBusyInputModeByPlatformLoader:
    """The startup snapshot builds the per-platform override map."""

    def test_valid_overrides_loaded_invalid_dropped(self, monkeypatch):
        from gateway.run import GatewayRunner

        monkeypatch.setattr(
            "gateway.run._load_gateway_config",
            lambda: {
                "display": {
                    "busy_input_mode": "interrupt",
                    "platforms": {
                        "sendblue": {"busy_input_mode": "Steer"},
                        "telegram": {"busy_input_mode": "steerr"},
                        "discord": {"busy_ack_detail": False},
                        "weird": "not-a-dict",
                    },
                }
            },
        )

        assert GatewayRunner._load_busy_input_mode_by_platform() == {"sendblue": "steer"}

    def test_no_platforms_section_yields_empty_map(self, monkeypatch):
        from gateway.run import GatewayRunner

        monkeypatch.setattr("gateway.run._load_gateway_config", dict)
        assert GatewayRunner._load_busy_input_mode_by_platform() == {}

    def test_invalid_platform_value_warns_once_through_loader(self, monkeypatch, caplog):
        import logging
        from gateway import display_config
        from gateway.run import GatewayRunner

        monkeypatch.setattr(display_config, "_UNSUPPORTED_DISPLAY_WARNED", set())
        monkeypatch.setattr(
            "gateway.run._load_gateway_config",
            lambda: {
                "display": {
                    "platforms": {
                        "telegram": {"busy_input_mode": "steerr"},
                        "discord": {"busy_input_mode": "queue"},
                        "slack": {"busy_input_mode": None},
                    },
                }
            },
        )

        with caplog.at_level(logging.WARNING, logger="gateway.display_config"):
            for _ in range(3):
                assert GatewayRunner._load_busy_input_mode_by_platform() == {"discord": "queue"}

        named = [r.getMessage() for r in caplog.records if "busy_input_mode" in r.getMessage()]
        assert len(named) == 1
        assert "telegram" in named[0] and "steerr" in named[0]

    def test_routed_profile_platform_override_carries_text_mode(self):
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "queue"
        runner._busy_text_mode = "queue"
        runner._busy_text_mode_explicit = False
        runner.config.profile_routes = []
        runner.config.multiplex_profiles = True
        source = SessionSource(
            platform=Platform.TELEGRAM, chat_id="1", chat_type="dm", user_id="u",
        )

        with patch.object(runner, "_busy_profile_name_for_source", return_value="research"):
            runner._snapshot_profile_busy_modes(
                "research",
                {"display": {"busy_input_mode": "queue",
                              "platforms": {"telegram": {"busy_input_mode": "interrupt"}}}},
            )
            assert runner._effective_busy_input_mode(source) == "interrupt"
            assert runner._effective_busy_text_mode(source) == "interrupt"

            # An explicit legacy busy_text_mode still wins over the platform override.
            runner._snapshot_profile_busy_modes(
                "research",
                {"display": {"busy_input_mode": "queue", "busy_text_mode": "queue",
                              "platforms": {"telegram": {"busy_input_mode": "interrupt"}}}},
            )
            assert runner._effective_busy_input_mode(source) == "interrupt"
            assert runner._effective_busy_text_mode(source) == "queue"

    def test_routed_profile_uses_its_own_platform_override(self, tmp_path, monkeypatch):
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "interrupt"
        runner._busy_input_modes_by_platform = {"telegram": "queue"}
        runner._snapshot_profile_busy_modes(
            "research",
            {"display": {"busy_input_mode": "interrupt",
                          "platforms": {"telegram": {"busy_input_mode": "steer"}}}},
        )
        runner.config.profile_routes = []
        runner.config.multiplex_profiles = True

        with patch.object(runner, "_busy_profile_name_for_source", return_value="research"):
            source = SessionSource(
                platform=Platform.TELEGRAM, chat_id="1", chat_type="dm", user_id="u",
            )
            assert runner._effective_busy_input_mode(source) == "steer"
