"""A follow-up queued behind a deferred-snapshot turn re-enters admission instead of recursing.

A turn marked ``deferred_session`` ran on history captured while a background compression held the
session. Its queued follow-up goes back to the adapter FIFO head, in order, for the adapter's
post-handler drain, so normal admission reloads history, rechecks limits and decides the hold for it.
The marker routes the hand-back even after its holder ended (``active()`` false). Unmarked turns keep
the recursive drain on in-memory history.
"""

import asyncio
import contextvars
from unittest.mock import AsyncMock

import pytest

from agent.compaction.persistence.locks import DeferredSession, deferred_session
from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.event import MessageEvent
from gateway.run_goals import goal_round_key
from gateway.session_ingress import executing_admission
from gateway.session_results import execution_result
from gateway.turn_context import TurnContext
from hermes_cli.goals import GoalManager
from tests.gateway.test_internal_event_pin_wiring import KEY, _capture, _human_source, _make_runner


class Adapter(BasePlatformAdapter):
    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        pass

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        pass

    async def get_chat_info(self, chat_id):
        return {}


MARKERS = {
    "unmarked": None,
    "live-holder": DeferredSession("sess-wiring", "holder-1", lambda: True),
    "ended-holder": DeferredSession("sess-wiring", "holder-1", lambda: False),
}


def _setup(monkeypatch):
    runner = _make_runner(monkeypatch)
    calls = []
    _capture(runner, calls)
    runner._run_agent_deliver_first_response = AsyncMock()
    runner._refresh_agent_cache_message_count = AsyncMock()
    runner._prepare_profile_scoped_inbound_message_text = AsyncMock(side_effect=lambda **kw: kw["event"].text)
    runner._persist_prompt_pins = AsyncMock()
    runner._session_key_for_source = lambda source: KEY
    adapter = Adapter(PlatformConfig(enabled=True), Platform.DISCORD)
    runner._delivery_adapter_for = lambda source: adapter
    runner._intake_adapter_for = lambda source: adapter
    ctx = TurnContext(
        source=_human_source(), context_prompt="context", channel_prompt=None, session_key=KEY,
        session_id="sess-wiring", run_generation=1, history=[{"role": "user", "content": "old"}],
    )
    return runner, adapter, ctx, calls


def _event(text, message_id, **kw):
    return MessageEvent(text=text, source=_human_source(), message_id=message_id, **kw)


async def _finish_turn(runner, adapter, ctx, result, marker):
    """Drain and run the follow-up as ``_run_agent`` does, in a context carrying *marker*."""

    async def finish():
        deferred_session.set(marker)
        event, text = await runner._run_agent_drain_pending(result, adapter, ctx.source, KEY, run_generation=1)
        if not (event or text):
            return None
        return await runner._run_agent_queued_followup(ctx, adapter, text, event, result, result, None)

    return await asyncio.create_task(finish(), context=contextvars.copy_context())


def _queued(runner, adapter):
    slot = adapter._pending_messages.get(KEY)
    return ([slot] if slot is not None else []) + list(runner._overflow_queue(KEY) or [])


@pytest.mark.asyncio
@pytest.mark.parametrize("marker", MARKERS, ids=list(MARKERS))
async def test_busy_ingress_followup_reenters_admission_in_order(monkeypatch, marker):
    runner, adapter, ctx, calls = _setup(monkeypatch)
    adapter._active_sessions[KEY] = asyncio.Event()
    first = _event("queued while busy", "m-1")
    await adapter._handle_message_while_active(first, KEY)  # real busy ingress into the slot
    second = _event("queued later", "m-2")
    runner._enqueue_fifo(KEY, second, adapter)
    assert _queued(runner, adapter) == [first, second]
    result = {"final_response": "first reply", "messages": [{"role": "assistant", "content": "snapshot"}]}

    returned = await _finish_turn(runner, adapter, ctx, result, MARKERS[marker])

    runner._run_agent_deliver_first_response.assert_awaited_once()  # first reply still goes out first
    if MARKERS[marker] is None:  # control: unmarked turns keep the recursive in-memory drain
        assert [c["message"] for c in calls] == ["queued while busy"]
        assert calls[0]["history"] == result["messages"]
        assert _queued(runner, adapter) == [second]
        return
    assert calls == [] and returned is result
    assert _queued(runner, adapter) == [first, second]  # same objects, same order
    # The adapter's post-handler drain (base.py) starts the head through normal admission.
    seen = []

    async def admitted(event, session_key):
        seen.append((event, session_key, deferred_session.get()))

    adapter._process_message_background = admitted
    adapter._spawn_drain_task(adapter._pending_messages.pop(KEY), KEY)
    await adapter._session_tasks[KEY]
    assert seen == [(first, KEY, None)]
    assert runner._overflow_queue(KEY) == [second]


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("current_round", [False, True])
async def test_queued_goal_checks_recovered_session_and_round(monkeypatch, current_round, deferred):
    runner, adapter, ctx, calls = _setup(monkeypatch)
    child = "recovered-child"
    goal = GoalManager(session_id=child).set("finish the report")
    event = _event("continue", "goal", internal=True,
                   _goal_round=goal_round_key(goal) if current_round else "old-round")
    runner._enqueue_fifo(KEY, event, adapter)
    result = {"session_id": child, "messages": [], "interrupted": True}

    await _finish_turn(runner, adapter, ctx, result, MARKERS["ended-holder"] if deferred else None)

    if current_round and not deferred:
        assert [call["session_id"] for call in calls] == [child]
        runner._prepare_profile_scoped_inbound_message_text.assert_awaited_once()
    else:
        assert calls == []
        runner._prepare_profile_scoped_inbound_message_text.assert_not_awaited()
    assert _queued(runner, adapter) == ([event] if current_round and deferred else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("marker", MARKERS, ids=list(MARKERS))
async def test_eventless_steer_goes_ahead_of_queue(monkeypatch, marker):
    runner, adapter, ctx, calls = _setup(monkeypatch)
    queued = _event("queued", "m-1")
    runner._enqueue_fifo(KEY, queued, adapter)
    result = {"final_response": "done", "messages": [], "pending_steer": "late correction"}

    await _finish_turn(runner, adapter, ctx, result, MARKERS[marker])

    if MARKERS[marker] is None:
        assert [c["message"] for c in calls] == ["late correction"]
        assert _queued(runner, adapter) == [queued]
        return
    assert calls == []
    head, *rest = _queued(runner, adapter)
    assert (head.text, head.allow_gateway_control) == ("late correction", False)
    assert rest == [queued]


@pytest.mark.asyncio
async def test_steer_without_adapter_drain_returns_on_receipt(monkeypatch):
    runner, adapter, ctx, calls = _setup(monkeypatch)
    receipt = {"result": {"final_response": "done"}}
    executing_admission.set(True)
    execution_result.set(receipt)
    result = {"final_response": "done", "messages": [], "pending_steer": "late correction"}

    await _finish_turn(runner, adapter, ctx, result, MARKERS["ended-holder"])

    assert calls == [] and _queued(runner, adapter) == []
    assert receipt["result"]["pending_steer"] == "late correction"


@pytest.mark.asyncio
async def test_shutdown_discards_human_and_hands_back_admitted_wake(monkeypatch):
    runner, adapter, ctx, calls = _setup(monkeypatch)
    human = _event("human", "m-1")
    wake = _event("[wake]", None, internal=True)
    wake._admitted_before_drain = True
    runner._enqueue_fifo(KEY, human, adapter)
    runner._enqueue_fifo(KEY, wake, adapter)
    runner._draining = True

    await _finish_turn(runner, adapter, ctx, {"final_response": "done", "messages": []}, MARKERS["ended-holder"])

    assert calls == []
    assert _queued(runner, adapter) == [wake]


@pytest.mark.asyncio
async def test_handed_back_voice_is_not_transcribed_twice(monkeypatch):
    runner, adapter, ctx, calls = _setup(monkeypatch)
    voice = _event("", "m-1")
    runner._enqueue_fifo(KEY, voice, adapter)
    runner._pending_event_audio_paths = lambda event: ["/tmp/voice.ogg"]
    runner._transcribe_and_echo_pending_voice = AsyncMock(return_value=("spoken", None))

    await _finish_turn(runner, adapter, ctx, {"final_response": "done", "messages": []}, MARKERS["ended-holder"])

    runner._transcribe_and_echo_pending_voice.assert_not_awaited()
    assert calls == [] and _queued(runner, adapter) == [voice]
