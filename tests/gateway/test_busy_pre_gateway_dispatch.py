"""The ``pre_gateway_dispatch`` hook must also run on the busy path (#140442, #77976).

Input the adapter hands to ``_handle_active_session_busy_message`` while a turn runs never passes the
ingress gate (``_hm_admit_event``). That is slash text that is no built-in command, and every follow-up
when no session authority runs. The busy handler acked, steered, interrupted or ran it as a skill or
plugin command before any plugin saw it. The handler now offers the hook on arrival, before auth, and
what it queues is not offered again when its turn is dispatched.
"""
import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.platforms.base import Platform, SessionSource, build_session_key, merge_pending_message_event
from gateway.platforms.event import MessageEvent, MessageType


def _make_event(text="hello", platform=Platform.TELEGRAM):
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=SessionSource(
            platform=platform,
            chat_id="123",
            chat_type="dm",
            user_id="user1",
        ),
        message_id="msg1",
    )


def _make_runner():
    from gateway.run import GatewayRunner, _AGENT_PENDING_SENTINEL

    runner = object.__new__(GatewayRunner)
    runner._running_agents = {}
    runner._running_agents_ts = {}
    runner._pending_messages = {}
    runner._queued_events = {}
    runner._busy_ack_ts = {}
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


def _make_adapter():
    adapter = MagicMock()
    adapter._pending_messages = {}
    adapter._send_with_retry = AsyncMock()
    adapter.config = MagicMock()
    adapter.config.extra = {}
    adapter.platform = Platform.TELEGRAM
    adapter._text_debounce = {}
    adapter._busy_text_debounce_seconds = 0.6
    return adapter


def _busy_runner(monkeypatch, hook, mode="interrupt", text_mode=None):
    """Runner with a live agent for one session and the plugin hook stubbed."""
    calls = {"count": 0}

    async def _fake_hook(name, **kwargs):
        if name == "pre_gateway_dispatch":
            calls["count"] += 1
            return hook(kwargs.get("event"))
        return []

    monkeypatch.setattr("hermes_cli.plugins.ainvoke_hook", _fake_hook)

    runner, _sentinel = _make_runner()
    runner._busy_input_mode = mode
    if text_mode is not None:
        runner._busy_text_mode = text_mode
    adapter = _make_adapter()
    event = _make_event()
    sk = build_session_key(event.source)
    runner.adapters[event.source.platform] = adapter

    agent = MagicMock()
    agent.get_activity_summary.return_value = {
        "api_call_count": 3,
        "max_iterations": 60,
        "current_tool": "terminal",
        "last_activity_ts": time.time(),
        "last_activity_desc": "terminal",
        "seconds_since_activity": 1.0,
    }
    runner._running_agents[sk] = agent
    runner._running_agents_ts[sk] = time.time()
    return runner, adapter, event, sk, agent, calls


@pytest.mark.asyncio
async def test_skip_on_the_busy_path_sends_no_ack(monkeypatch):
    """A chat a plugin silences must not receive the busy ack (nor be interrupted)."""
    runner, adapter, event, sk, agent, calls = _busy_runner(
        monkeypatch, lambda _ev: [{"action": "skip", "reason": "archive-only"}]
    )

    result = await runner._handle_active_session_busy_message(event, sk)

    assert calls["count"] == 1, "the busy path must offer pre_gateway_dispatch"
    assert result is True, "a skipped event is handled (dropped), not dispatched"
    adapter._send_with_retry.assert_not_called()
    agent.interrupt.assert_not_called()
    assert not runner._queued_events.get(sk)


@pytest.mark.asyncio
async def test_skip_on_the_busy_path_prevents_steering(monkeypatch):
    """skip must also stop a steer: the text never enters the running turn."""
    runner, _adapter, event, sk, agent, _calls = _busy_runner(
        monkeypatch, lambda _ev: [{"action": "skip", "reason": "archive-only"}], mode="steer"
    )
    agent.steer = MagicMock(return_value=True)

    result = await runner._handle_active_session_busy_message(event, sk)

    assert result is True
    agent.steer.assert_not_called()


@pytest.mark.asyncio
async def test_hook_runs_once_when_the_busy_path_falls_through_to_queue(monkeypatch):
    """busy_text_mode=queue hands the event back to the adapter, which queues the object it passed in:
    the rewrite must be on that object, and dispatching it later must not rewrite it again."""
    runner, _adapter, event, sk, _agent, calls = _busy_runner(
        monkeypatch, lambda ev: [{"action": "rewrite", "text": ev.text + "!"}], mode="queue", text_mode="queue"
    )

    assert await runner._handle_active_session_busy_message(event, sk) is False
    assert event.text == "hello!"
    assert await runner._hm_pre_gateway_dispatch_hook(event, event.source) is event
    assert event.text == "hello!" and calls["count"] == 1


@pytest.mark.asyncio
async def test_a_steer_the_turn_left_over_is_not_offered_again(monkeypatch):
    """A failed turn's undelivered steer is queued as a new event: its text already passed the hook."""
    runner, adapter, event, sk, agent, calls = _busy_runner(monkeypatch, lambda _ev: [], mode="steer")
    agent.steer = MagicMock(return_value=True)
    await runner._handle_active_session_busy_message(event, sk)

    runner._queue_steer_after_eviction(sk, event.source, "hello")

    queued = adapter._pending_messages[sk]
    assert await runner._hm_pre_gateway_dispatch_hook(queued, queued.source) is queued
    assert calls["count"] == 1


@pytest.mark.asyncio
async def test_input_the_hook_never_saw_keeps_a_merged_turn_subject_to_it(monkeypatch):
    """The busy handler can fail before the hook (a profile scope that does not load) and leave its event
    to the adapter's queue: merged into a follow-up the hook let through, it must still be offered."""
    runner, adapter, event, sk, _agent, calls = _busy_runner(monkeypatch, lambda _ev: [], mode="queue", text_mode="queue")
    await runner._handle_active_session_busy_message(event, sk)
    adapter._pending_messages[sk] = event

    merge_pending_message_event(adapter._pending_messages, sk, _make_event("unseen"), merge_text=True)

    assert await runner._hm_pre_gateway_dispatch_hook(event, event.source) is event
    assert "unseen" in event.text and calls["count"] == 2


@pytest.mark.asyncio
async def test_rewrite_on_the_busy_path_reaches_the_steered_text(monkeypatch):
    """A plugin rewrite applies to what the busy path injects, not just to cold-path turns."""
    runner, _adapter, event, sk, agent, _calls = _busy_runner(
        monkeypatch,
        lambda _ev: [{"action": "rewrite", "text": "rewritten by plugin"}],
        mode="steer",
    )
    agent.steer = MagicMock(return_value=True)

    await runner._handle_active_session_busy_message(event, sk)

    injected = agent.steer.call_args.args[0]
    assert "rewritten by plugin" in injected


@pytest.mark.asyncio
async def test_sender_the_hook_authorizes_is_not_dropped_on_the_busy_path(monkeypatch):
    """#77976 bug 1: a plugin that publishes authorization from ``pre_gateway_dispatch`` must be
    consulted BEFORE the busy path's auth gate, or every follow-up during a turn is silently dropped."""
    state = {"allowed": False}

    def _hook(_ev):
        state["allowed"] = True  # e.g. publishes a dynamic allowlist computed from plugin state
        return []

    runner, _adapter, event, sk, _agent, calls = _busy_runner(monkeypatch, _hook, mode="queue", text_mode="queue")
    runner._is_user_authorized_for_source = lambda _source: state["allowed"]

    handled = await runner._handle_active_session_busy_message(event, sk)

    assert calls["count"] == 1
    assert handled is False, "authorized by the hook: falls through to queueing, not dropped"


@pytest.mark.asyncio
async def test_unauthorized_sender_is_still_dropped_after_the_hook(monkeypatch):
    """The auth gate (#17775) still applies when the hook does not authorize the sender."""
    runner, _adapter, event, sk, _agent, calls = _busy_runner(monkeypatch, lambda _ev: [], mode="queue", text_mode="queue")
    runner._is_user_authorized_for_source = lambda _source: False

    assert await runner._handle_active_session_busy_message(event, sk) is True
    assert calls["count"] == 1


@pytest.mark.asyncio
async def test_internal_events_are_never_offered(monkeypatch):
    """A plugin's wake or a process completion is not a user's message: no plugin may drop it, as at ingress."""
    runner, adapter, event, sk, _agent, calls = _busy_runner(monkeypatch, lambda _ev: [{"action": "skip"}])
    event.internal, event.allow_gateway_control = True, False

    assert await runner._handle_active_session_busy_message(event, sk) is True
    assert adapter._pending_messages[sk] is event and calls["count"] == 0


@pytest.mark.asyncio
async def test_in_place_sanitization_and_marking_survive_into_the_queued_event(monkeypatch):
    """#77976 bug 2 and the silence-marker case: a hook that sanitizes media or marks the message
    (``reply_expected=False`` for group chatter not addressed to the bot) edits the very object the
    adapter queues, so the replayed follow-up carries the edit instead of the raw event."""
    def _hook(ev):
        ev.media_urls.clear()
        ev.media_types.clear()
        ev.reply_expected = False
        return []

    runner, _adapter, event, sk, _agent, _calls = _busy_runner(monkeypatch, _hook, mode="queue", text_mode="queue")
    event.media_urls.append("/tmp/raw-user-photo.jpg")
    event.media_types.append("image/jpeg")

    handled = await runner._handle_active_session_busy_message(event, sk)

    assert handled is False  # the adapter queues THIS object
    assert event.media_urls == [] and event.media_types == []
    assert event.reply_expected is False


@pytest.mark.asyncio
@pytest.mark.parametrize("result,interrupts,ran", [
    ([{"action": "skip"}], [], ["one"]),
    ([{"action": "rewrite", "text": "two"}], ["two"], ["one", "two"]),
], ids=["skip", "rewrite"])
async def test_mid_turn_slash_text_on_the_shared_runtime_meets_the_hook_once_on_arrival(
        monkeypatch, result, interrupts, ran):
    """The lane a running gateway still sends to the busy handler, through the real runner, adapter and
    session authority: the hook decides before the running turn is touched, and only once."""
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_results import execution_result
    from tests.gateway.test_shared_busy_receive_loop import Adapter, _wait_for

    offered, turns, agent, gate = [], [], MagicMock(), asyncio.Event()

    async def hook(name, **kwargs):
        if name != "pre_gateway_dispatch":
            return []
        offered.append(kwargs["event"].text)
        return result if kwargs["event"].text != "one" else []

    monkeypatch.setattr("hermes_cli.lifecycle.ainvoke_hook", hook)
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "fixture-user")
    runner, adapter = GatewayRunner(GatewayConfig()), Adapter()
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    await initialize_session_authority(runner, profile_id="default", instance_id="owner")
    runner._wire_adapter_handlers(adapter)

    async def turn(event, source, quick_key, run_generation):
        turns.append(event.text)
        if event.text == "one":
            runner._session_state(quick_key).turn.agent = agent
            await gate.wait()
        execution_result.get()["result"] = {"final_response": "reply to " + event.text, "messages": []}
        return "reply to " + event.text

    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)
    source = adapter.build_source(chat_id="busy-chat", chat_type="dm", user_id="fixture-user")
    await adapter.handle_message(MessageEvent(text="one", source=source, message_id="m1"))
    await _wait_for(lambda: turns == ["one"])

    await asyncio.wait_for(adapter.handle_message(MessageEvent(text="/nosuch two", source=source, message_id="m2")), 5)

    assert offered == ["one", "/nosuch two"]
    assert [call.args[0] for call in agent.interrupt.call_args_list] == interrupts
    assert bool(adapter.sent) == bool(interrupts), "only a message that acts on the turn is acked"
    gate.set()
    await _wait_for(lambda: turns == ran and f"reply to {ran[-1]}" in adapter.sent and not adapter._background_tasks, 15)
    assert offered == ["one", "/nosuch two"]
