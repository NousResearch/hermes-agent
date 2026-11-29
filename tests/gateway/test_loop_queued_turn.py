"""An interval /loop tick queued behind a running reply is completed by its own turn, not by that reply."""

import asyncio

import pytest

from gateway.run import GatewayRunner
from hermes_cli import goals


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / ".hermes").mkdir()
    goals._DB_CACHE.clear()
    goals._get_session_db()
    yield
    goals._DB_CACHE.clear()


def test_the_reply_a_tick_queued_behind_does_not_complete_it(home):
    from hermes_cli.loops import LoopManager, dispatch_loop_command

    dispatch_loop_command(LoopManager("sid-q"), "1m check CI")
    mgr = LoopManager("sid-q")
    assert mgr.fire_tick()
    mgr.mark_queued('["loop-tick","agent:main:telegram:dm:1","r1"]')
    judged = []
    runner = object.__new__(GatewayRunner)

    async def manager(*_a, **_k):
        return LoopManager("sid-q")

    async def in_executor(fn, *args):
        judged.append(args)
        return fn(*args)

    runner._post_turn_manager = manager
    runner._run_in_executor_with_context = in_executor

    async def finish(turn_id):
        await runner._post_turn_loop_completion(session_entry=None, source=None, final_response="unrelated reply",
                                                turn_id=turn_id)

    asyncio.run(finish("human-message-1"))  # the busy reply the tick queued behind
    assert judged == [] and LoopManager("sid-q").state.awaiting_response
    asyncio.run(finish('["loop-tick","agent:main:telegram:dm:1","r1"]'))  # the tick's own turn
    state = LoopManager("sid-q").state
    assert judged and not state.awaiting_response and state.queued_turn == ""
