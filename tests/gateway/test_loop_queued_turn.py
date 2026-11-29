"""An interval /loop tick queued behind a running reply belongs to its own admitted turn: that reply does not
complete it, and a tick whose admission left the queue without running is released."""

import asyncio
from types import SimpleNamespace

import pytest

from gateway.run import GatewayRunner
from gateway.session_automation import route_wake_identity
from hermes_cli import goals

KEY = "agent:main:telegram:dm:1"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / ".hermes").mkdir()
    goals._DB_CACHE.clear()
    goals._get_session_db()
    yield
    goals._DB_CACHE.clear()


def _runner():
    runner = object.__new__(GatewayRunner)
    runner._session_key_for_source = lambda _source: KEY

    async def in_executor(fn, *args):
        return fn(*args)

    runner._run_in_executor_with_context = in_executor
    return runner


def _queued_tick(runner, sid):
    from hermes_cli.loops import LoopManager, dispatch_loop_command

    dispatch_loop_command(LoopManager(sid), "1m check CI")
    mgr = LoopManager(sid)
    assert mgr.fire_tick()
    turn_id = route_wake_identity(runner, SimpleNamespace(), "loop-tick", "r1")  # what admit_route_wake admits
    mgr.mark_queued(turn_id)
    return turn_id


def test_the_reply_a_tick_queued_behind_does_not_complete_it(home):
    from hermes_cli.loops import LoopManager

    runner = _runner()
    turn_id = _queued_tick(runner, "sid-q")
    completed = []

    async def manager(*_a, **_k):
        mgr = LoopManager("sid-q")
        real = mgr.complete_tick
        mgr.complete_tick = lambda text: (completed.append(text), real(text))[1]
        return mgr

    runner._post_turn_manager = manager

    async def finish(message_id, text):
        await runner._post_turn_loop_completion(session_entry=None, source=None, final_response=text,
                                                turn_id=message_id)

    asyncio.run(finish("human-message-1", "the busy reply"))
    assert completed == [] and LoopManager("sid-q").state.awaiting_response
    asyncio.run(finish(turn_id, "the tick's answer"))
    state = LoopManager("sid-q").state
    assert completed == ["the tick's answer"] and not state.awaiting_response and state.queued_turn == ""


def test_a_queued_tick_dropped_before_it_ran_is_released(home, monkeypatch):
    from gateway import session_authorities, session_persistence
    from hermes_cli.loops import LoopManager

    runner = _runner()
    turn_id = _queued_tick(runner, "sid-c")
    pending = [SimpleNamespace(request_id=turn_id)]
    authority = SimpleNamespace(logical_owner=lambda sid: sid)
    store = SimpleNamespace(admissions=SimpleNamespace(list=lambda session_id: list(pending)),
                            bindings=SimpleNamespace(lineage_owner=lambda sid: sid))
    monkeypatch.setattr(session_authorities, "active_authority", lambda _runner: authority)
    monkeypatch.setattr(session_persistence, "authority_persistence", lambda _authority: store)

    def scan():
        state = LoopManager("sid-c").state
        asyncio.run(runner._loop_wakeup_fire_one("sid-c", state, state.last_fired_at + 60, set()))
        return LoopManager("sid-c").state

    assert scan().awaiting_response  # still queued behind the reply: the claim stays
    pending.clear()  # prompt.cancel made the admission terminal; no post-turn hook will run
    state = scan()
    assert not state.awaiting_response and state.queued_turn == "" and state.status == "active"
