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
    @pytest.mark.parametrize("pending", [False, True])
    async def test_telegram_grace_followups_respect_queue_fifo(self, monkeypatch, pending):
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
        runner._running_agents[sk] = _sentinel if pending else agent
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
        from gateway.session_ingress import QUEUE_FULL_REPLY
        runner._BUSY_QUEUE_MAX_PENDING = len(events)
        extra = MessageEvent(text="fourth", source=source, message_id="m-4")
        assert await GatewayRunner._handle_message(runner, extra) == QUEUE_FULL_REPLY
        assert not extra._gateway_accepted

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
        assert "buffered" in content.lower() and "checkpoint" in content.lower()
        assert "Interrupting" not in content

    @pytest.mark.asyncio
    @pytest.mark.parametrize("priority", [False, True])
    async def test_steer_mode_transcribes_voice_before_injection(self, monkeypatch, priority):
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

        if priority:
            await runner._hm_handle_running_session_message(event, event.source, sk)
        else:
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
        assert "Steer buffered" in content
        assert "Queued" not in content


    @pytest.mark.asyncio
    async def test_incomplete_voice_steer_queues_the_whole_event_not_just_the_caption(self):
        runner, _ = _make_runner()
        runner._busy_input_mode = "steer"
        event = _make_event(text="Use both notes")
        event.message_type = MessageType.VOICE
        event.media_urls, event.media_types = ["first.ogg", "second.ogg"], ["audio/ogg"] * 2
        sk = build_session_key(event.source)
        runner._running_agents[sk] = agent = MagicMock()
        runner.adapters[event.source.platform] = adapter = _make_adapter()
        runner._transcribe_and_echo_pending_voice = AsyncMock(return_value=("First note. Use both notes", ["First note."]))
        await runner._handle_active_session_busy_message(event, sk)
        agent.steer.assert_not_called()
        assert adapter._pending_messages[sk] is event
        assert "queued" in adapter._send_with_retry.call_args.kwargs["content"].lower()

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


class TestBusySessionReceipts:
    """Receipts describe the actual disposition, not just the selected mode."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("command", ["/queue", "/steer"])
    @pytest.mark.parametrize("full", [True, False])
    async def test_explicit_queue_and_refused_steer_report_actual_admission(self, command, full):
        from gateway.session_ingress import QUEUE_FULL_REPLY

        runner, _ = _make_runner()
        event = _make_event(f"{command} look at payroll")
        sk = build_session_key(event.source)
        runner._running_agents[sk] = agent = MagicMock(_active_children=[])
        agent.steer.return_value = False
        runner.adapters[event.source.platform] = adapter = _make_adapter()
        if full:
            runner._BUSY_QUEUE_MAX_PENDING = 1
            adapter._pending_messages[sk] = _make_event("first")
        handle = runner._busy_steer_command if command == "/steer" else runner._busy_queue_command
        receipt = await handle(event, sk, event.source)
        if full:
            assert receipt == QUEUE_FULL_REPLY and runner._queue_depth(sk, adapter=adapter) == 1
            return
        assert "empty" not in receipt.lower() and "queued" in receipt.lower()
        assert adapter._pending_messages[sk].text == "look at payroll"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("priority_voice", [False, True])
    @pytest.mark.parametrize("draining", [False, True])
    async def test_full_queue_does_not_claim_acceptance_or_interrupt(self, priority_voice, draining):
        from gateway.session_ingress import QUEUE_FULL_REPLY

        runner, _ = _make_runner()
        runner._draining = runner._restart_requested = draining
        runner._busy_input_mode = "queue" if draining else "interrupt"
        event = _make_event()
        sk = build_session_key(event.source)
        runner._running_agents[sk] = agent = MagicMock()
        runner.adapters[event.source.platform] = adapter = _make_adapter()
        runner._BUSY_QUEUE_MAX_PENDING = 1
        adapter._pending_messages[sk] = first = _make_event("first")
        if priority_voice:
            event.message_type = MessageType.VOICE
            event.media_urls, event.media_types = ["note.ogg"], ["audio/ogg"]
            reply = await runner._hm_handle_running_session_message(event, event.source, sk)
        else:
            await runner._handle_active_session_busy_message(event, sk)
            reply = adapter._send_with_retry.call_args.kwargs["content"]
        assert adapter._pending_messages[sk] is first
        agent.interrupt.assert_not_called()
        assert reply == QUEUE_FULL_REPLY

    @pytest.mark.asyncio
    @pytest.mark.parametrize("priority", [False, True])
    @pytest.mark.parametrize("stop", [False, True])
    async def test_interrupt_lookup_outlives_turn(self, priority, stop):
        runner, _ = _make_runner()
        runner._busy_input_mode = "interrupt"
        event = _make_event()
        sk = build_session_key(event.source)
        agent = MagicMock(_supports_active_turn_redirect=True)
        runner._running_agents[sk] = agent
        runner.adapters[event.source.platform] = adapter = _make_adapter()

        async def lookup(key):
            if stop:
                await runner._hm_stop_owner_turn(key)
            runner._session_state(key).turn.event = _make_event("replacement on the same agent")
            return False

        runner._session_has_compression_in_flight = lookup
        if priority:
            await runner._hm_handle_running_session_message(event, event.source, sk)
        else:
            await runner._handle_active_session_busy_message(event, sk)
        agent.redirect.assert_not_called()
        agent.interrupt.assert_not_called()
        assert adapter._pending_messages.get(sk) is (None if stop else event)

    @pytest.mark.asyncio
    async def test_child_attaching_during_compression_lookup_prevents_interrupt(self):
        runner, _ = _make_runner()
        runner._busy_input_mode = "interrupt"
        event = _make_event()
        sk = build_session_key(event.source)
        agent = MagicMock(_active_children=[], _active_children_lock=None)
        runner._running_agents[sk] = agent
        runner.adapters[event.source.platform] = adapter = _make_adapter()

        async def lookup(_key):
            agent._active_children.append(MagicMock())
            return False

        runner._session_has_compression_in_flight = lookup
        await runner._handle_active_session_busy_message(event, sk)
        agent.interrupt.assert_not_called()
        assert adapter._pending_messages[sk] is event
        assert "subagent" in adapter._send_with_retry.call_args.kwargs["content"].lower()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["interrupt", "steer"])
    @pytest.mark.parametrize("priority", [False, True])
    async def test_busy_fallback_explains_the_saved_mode_without_suggesting_it(self, tmp_path, monkeypatch, mode, priority):
        monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
        monkeypatch.setattr("gateway.run._load_gateway_config", dict)
        runner, _ = _make_runner()
        runner._busy_input_mode = mode
        event = _make_event(text="another question")
        sk = build_session_key(event.source)
        agent = MagicMock(_active_children=[MagicMock()], _active_children_lock=None)
        agent._active_children[0].steer.return_value = False
        agent.steer.return_value = False
        runner._running_agents[sk] = agent
        runner.adapters[event.source.platform] = adapter = _make_adapter()
        if priority:
            await runner._hm_handle_running_session_message(event, event.source, sk)
        else:
            await runner._handle_active_session_busy_message(event, sk)
        agent.interrupt.assert_not_called()
        assert adapter._pending_messages[sk] is event
        content = adapter._send_with_retry.call_args.kwargs["content"]
        assert mode in content.lower() and "queued" in content.lower()
        assert f"/busy {mode}" not in content
        if mode == "interrupt":
            assert "subagent" in content.lower() and "/stop" in content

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


