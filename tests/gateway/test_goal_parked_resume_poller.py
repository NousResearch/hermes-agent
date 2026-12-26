"""The gateway's wakeup scan resumes a parked /goal once its wait is over, with no other turn arriving.

Live case: the judge parked a Discord goal for the 600 s the agent announced for a subagent batch. The timer
lapsed and nothing re-judged, so the thread stayed silent until an unrelated result happened to start a turn.
"""

import asyncio
import time
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.run import GatewayRunner
from gateway.session import SessionSource, build_session_key
from hermes_cli.goals import manager as goals
from hermes_cli.goals.parked import list_resumable_goals, store_has_parked_goal
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId

SID = "parked-goal"


class _Adapter(BasePlatformAdapter):
    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        pass

    async def get_chat_info(self, chat_id):
        return {}

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True, message_id="wire-1")


@pytest.fixture
def parked(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    goals._DB_CACHE.clear()
    db = goals._get_session_db()
    db.sessions.create(NewSession(session_id=SID, source="discord"))
    source = SessionSource(platform=Platform.DISCORD, chat_id="7", user_id="7", chat_type="thread", message_id="m1")
    key = build_session_key(source)
    adapter = _Adapter(PlatformConfig(enabled=True, typing_indicator=False), Platform.DISCORD)
    received = []

    async def handler(event):
        received.append(event)

    adapter.set_message_handler(handler)
    runner = object.__new__(GatewayRunner)
    runner._running_agents = {}
    runner._delivery_adapter_for = lambda source: adapter
    runner._run_in_executor_with_context = asyncio.to_thread
    runner._orphaned_loop_source = lambda sid, profile: (source, key)
    runner._admit_goal_wake = AsyncMock(return_value=False)  # no session authority: the adapter path
    runner._authorize_source_prepared = AsyncMock(return_value=True)
    mgr = goals.GoalManager(session_id=SID)
    mgr.set("fix the missing CRM messages")
    mgr.wait_for_seconds(600, reason="subagent batch, ETA 10 min")
    yield runner, adapter, key, received
    goals._DB_CACHE.clear()


async def _scan(runner, adapter):
    for sid, state, prompt in list_resumable_goals():
        await runner._resume_parked_goal(sid, state, prompt, None)
    await asyncio.gather(*adapter._background_tasks)


def _expire():
    mgr = goals.GoalManager(session_id=SID)
    mgr.state.waiting_until = time.time() - 1
    mgr._save()


@pytest.mark.asyncio
async def test_lapsed_wait_wakes_an_idle_chat_and_survives_a_refused_wake(parked):
    runner, adapter, key, received = parked
    await _scan(runner, adapter)
    assert received == []  # timer still running

    _expire()
    adapter._active_sessions[key] = asyncio.Event()
    await _scan(runner, adapter)
    assert received == []  # a live turn re-judges on its own
    adapter._active_sessions.pop(key)
    runner._authorize_source_prepared.return_value = False
    await _scan(runner, adapter)
    assert received == [] and len(list_resumable_goals()) == 1  # refused: still offered to the next scan

    runner._authorize_source_prepared.return_value = True
    await _scan(runner, adapter)
    assert [e.text.startswith("[Continuing toward your standing goal]") for e in received] == [True]
    # The turn's own start check consumes the wait, so the next scan has nothing to resume.
    assert await runner._goal_continuation_is_current(received[0], type("Entry", (), {"session_id": SID, "session_key": key}))
    assert list_resumable_goals() == []


@pytest.mark.parametrize("change", ["pause", "clear", "stop_waiting"])
def test_a_goal_the_user_changed_is_not_resumed(parked, change):
    _expire()
    assert len(list_resumable_goals()) == 1
    getattr(goals.GoalManager(session_id=SID), change)()
    assert list_resumable_goals() == []


@pytest.mark.asyncio
async def test_stop_pauses_a_waiting_goal_so_it_cannot_wake_the_chat_again(parked):
    runner = parked[0]
    source, _ = runner._orphaned_loop_source(SID, None)
    await runner._pause_parked_goal(source, type("Entry", (), {"session_id": SID}))
    _state = goals.GoalManager(session_id=SID).state
    assert (_state.status, _state.waiting_until) == ("paused", 0.0)
    assert list_resumable_goals() == []


@pytest.mark.asyncio
async def test_hermes_pause_drops_a_queued_wake_but_keeps_the_wait(parked):
    from agent import estop

    runner, _adapter, key, _received = parked
    _expire()
    event = runner._synthetic_prompt_event(runner._orphaned_loop_source(SID, None)[0], "go", internal=True)
    event._goal_round = goals.goal_round_key(goals.GoalManager(session_id=SID).state)
    entry = type("Entry", (), {"session_id": SID, "session_key": key})
    estop.engage(reason="test")
    assert await runner._goal_continuation_is_current(event, entry) is False
    estop.disengage()
    assert len(list_resumable_goals()) == 1  # offered again once `hermes resume` ran


def test_a_goal_of_an_ended_session_is_dormant_and_does_not_keep_the_gateway_awake(parked):
    _expire()
    db = goals._get_session_db()
    assert store_has_parked_goal(db)
    db.sessions.end(SessionId(SID), "test")
    assert list_resumable_goals() == [] and not store_has_parked_goal(db)
    assert goals.load_goal(SID).parked()  # still saved for when the session is reopened
