"""Two Telegram messages that pass the idle check together must both be kept.

The idle-command and topic-lobby awaits sit between "is this session running?" and the
sentinel claim. A second message in that window used to start a second turn, invalidate
the first, and come back as FAILED_TURN_NOTICE when the session lease was still held.
"""

import asyncio
from types import SimpleNamespace

import pytest

from agent.turn_failure_copy import FAILED_TURN_NOTICE
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_authority import initialize_session_authority
from plugins.platforms.telegram.adapter import TelegramAdapter
from tests.waiting import async_wait_until


def _event(text: str) -> MessageEvent:
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="burst-chat", chat_type="dm", user_id="u1")
    return MessageEvent(text=text, message_type=MessageType.TEXT, source=source, message_id=text)


def _runner():
    runner = object.__new__(GatewayRunner)
    adapter = SimpleNamespace(_pending_messages={})
    key = "telegram:burst-chat"
    release = asyncio.Event()
    both_idle = asyncio.Event()
    first_holding = asyncio.Event()
    state = {"idle": 0, "claims": []}

    async def _admit(event):
        return event, event.source, False

    async def _no(*_a, **_k):
        return False, None

    async def _idle(*_a, **_k):
        state["idle"] += 1
        if state["idle"] >= 2:
            both_idle.set()
        await release.wait()
        return False, None

    async def _before(event, *_a, **_k):
        state["claims"].append(event.text)
        if len(state["claims"]) == 1:
            first_holding.set()
            await state["other_done"].wait()
        return False, None

    async def _turn(event, _source, _key, _gen):
        return {
            "final_response": f"answered:{event.text}",
            "messages": [],
            "completed": True,
            "failed": False,
        }

    state["other_done"] = asyncio.Event()
    runner._hm_admit_event = _admit
    runner._hm_estop_gate = lambda *_a, **_k: None
    runner._hm_pre_turn_intercepts = _no
    runner._hm_authority_admission = _no
    runner._hm_evict_idle_stale_agent = lambda *_a, **_k: None
    runner._hm_dispatch_idle_commands = _idle
    runner._is_telegram_topic_root_lobby = lambda _source: False
    runner._external_drain_active = False
    runner._claim_active_session_slot = lambda _key, _source: (None, None)
    runner._hm_rescue_orphaned_fifo = lambda event, source, internal, _key: (event, source, internal)
    runner._persist_active_agents = lambda: None
    runner._hm_before_turn = _before
    runner._handle_message_with_agent = _turn
    runner._run_post_turn_hooks = _no
    runner._clear_durable_active_turn = _no
    runner._session_key_for_source = lambda _source: key
    runner._effective_busy_input_mode = lambda _source: "interrupt"
    runner._delivery_adapter_for = lambda _source: adapter
    runner._adapter = adapter
    runner._state = state
    runner._release = release
    runner._both_idle = both_idle
    runner._first_holding = first_holding
    return runner


@pytest.mark.asyncio
async def test_two_near_simultaneous_telegram_messages_are_not_dropped(monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.observability.shared_metrics_gateway.start_reply_clock", lambda *_a, **_k: None,
    )
    runner = _runner()
    first, second = _event("alpha"), _event("beta")
    tasks = [
        asyncio.create_task(runner._handle_message(first)),
        asyncio.create_task(runner._handle_message(second)),
    ]
    await asyncio.wait_for(runner._both_idle.wait(), timeout=2)
    runner._release.set()
    await asyncio.wait_for(runner._first_holding.wait(), timeout=2)
    # The sibling must leave the claim window (queue, or wrongly start a second turn).
    await async_wait_until(
        lambda: runner._adapter._pending_messages or len(runner._state["claims"]) == 2,
        timeout=2, what="the sibling leaving the claim window",
    )
    runner._state["other_done"].set()
    results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=2)

    notices = [r for r in results if isinstance(r, str) and FAILED_TURN_NOTICE in r]
    answers = [r for r in results if isinstance(r, dict)]
    assert notices == []
    assert runner._state["claims"] == [answers[0]["final_response"].removeprefix("answered:")]
    assert len(answers) == 1
    assert answers[0].get("failed") is not True
    queued = runner._adapter._pending_messages["telegram:burst-chat"]
    queued_text = getattr(queued, "text", None) or str(queued)
    assert {answers[0]["final_response"].removeprefix("answered:"), queued_text} == {"alpha", "beta"}
    assert FAILED_TURN_NOTICE not in queued_text


@pytest.mark.asyncio
async def test_queued_turn_that_loses_the_claim_to_a_wake_still_runs(tmp_path, monkeypatch):
    """A FIFO row's turn and an internal wake both pass the idle check; the wake claims first."""
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "111")
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="x"))
    adapter.gateway_runner, runner.adapters = runner, {Platform.TELEGRAM: adapter}
    await initialize_session_authority(runner, profile_id="default", instance_id="race")
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id="111", user_id="111", chat_type="dm")
    gates = {"question": asyncio.Event(), "wake": asyncio.Event()}
    waiting, turns = [], []
    blocked, finish_wake = asyncio.Event(), asyncio.Event()
    dispatch, is_running = runner._hm_dispatch_idle_commands, runner._is_session_running

    async def held_dispatch(event, *args):
        waiting.append(event.text)
        await gates[event.text].wait()
        return await dispatch(event, *args)

    def seen_running(key):
        running = is_running(key)
        if running and gates["question"].is_set():
            blocked.set()
        return running

    async def turn(event, *_args):
        turns.append(event.text)
        if event.text == "wake":
            await finish_wake.wait()
        return f"answered:{event.text}"

    async def send(*_args, **_kwargs):
        return SendResult(success=True, message_id="sent")

    def message(text, **kwargs):
        return MessageEvent(text=text, message_type=MessageType.TEXT, source=source, message_id=text, **kwargs)

    monkeypatch.setattr(runner, "_hm_dispatch_idle_commands", held_dispatch)
    monkeypatch.setattr(runner, "_is_session_running", seen_running)
    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)
    monkeypatch.setattr(adapter, "send", send)
    try:
        user = asyncio.create_task(runner._handle_message(message("question")))
        await async_wait_until(lambda: waiting, timeout=10, what="the queued turn in the idle window")
        await adapter.handle_message(message("wake", internal=True))
        await async_wait_until(lambda: len(waiting) == 2, timeout=10, what="the wake in the idle window")
        gates["wake"].set()
        await async_wait_until(lambda: turns, timeout=10, what="the wake claiming the session")
        gates["question"].set()
        await asyncio.wait_for(blocked.wait(), timeout=10)
        finish_wake.set()
        assert await asyncio.wait_for(user, timeout=10) == "answered:question"
        assert turns == ["wake", "question"]
    finally:
        runner.session_store.close_all_db_handles()
