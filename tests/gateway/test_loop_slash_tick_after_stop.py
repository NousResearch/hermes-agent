"""Regression tests for /loop ticks invalidated during authorization (#174339)."""

import asyncio

import pytest

from agent import estop
from gateway.config import Platform
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from hermes_cli.goals import manager as goals_mod
from hermes_cli.loops import LoopManager, dispatch_loop_command


@pytest.fixture
def loop_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / ".hermes").mkdir()
    goals_mod._DB_CACHE.clear()
    goals_mod._get_session_db()
    yield tmp_path / ".hermes"
    estop.disengage()
    goals_mod._DB_CACHE.clear()


def _make_runner(dispatched: list[str], auth_hook):
    runner = object.__new__(GatewayRunner)
    runner._running_agents = {}
    runner._loop_route_source = lambda _route, _profile=None: (
        SessionSource(platform=Platform.DISCORD, chat_id="1"),
        "agent:main:discord:dm:1",
    )

    class _FakeAdapter:
        async def handle_message(self, event):
            dispatched.append(event.text)

    runner._delivery_adapter_for = lambda _source: _FakeAdapter()
    runner._loop_queues_behind_busy = lambda _state: False
    runner._prime_revived_route = lambda _adapter, _source: None

    async def in_executor(fn, *args):
        return fn(*args)

    async def publish(_source):
        return None

    async def authorize(_source, _fn):
        return await auth_hook()

    runner._run_in_executor_with_context = in_executor
    runner._publish_local_control = publish
    runner._authorize_source_prepared = authorize
    return runner


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", ["/repro-skill", "check status"], ids=["slash", "plain"])
@pytest.mark.parametrize("change", ["unchanged", "denied", "stop", "replace", "pause", "pause_queued"])
async def test_loop_tick_rechecks_claim_and_pause_after_auth_wait(loop_home, change, prompt):
    sid = f"sid-{change}"
    mgr = LoopManager(session_id=sid)
    dispatch_loop_command(mgr, f"1m {prompt}")
    mgr.state.route = {"platform": "discord", "chat_id": "1"}
    mgr.state.next_due_at = 0.0
    mgr._save()

    auth_entered = asyncio.Event()
    release_auth = asyncio.Event()
    dispatched: list[str] = []

    async def auth_hook():
        auth_entered.set()
        await release_auth.wait()
        return change != "denied"

    async def pause_before_execution(fn, *args):
        estop.engage("paused while executor was queued")
        return fn(*args)

    runner = _make_runner(dispatched, auth_hook)
    state = LoopManager(session_id=sid).state
    task = asyncio.create_task(runner._loop_wakeup_fire_one(sid, state, 1000.0, set()))
    await asyncio.wait_for(auth_entered.wait(), timeout=5.0)

    def queue_pause():
        runner._run_in_executor_with_context = pause_before_execution

    actions = {
        "unchanged": lambda: None,
        "denied": lambda: None,
        "stop": lambda: dispatch_loop_command(LoopManager(session_id=sid), "stop"),
        "replace": lambda: dispatch_loop_command(LoopManager(session_id=sid), "5m /replacement-skill"),
        "pause": lambda: estop.engage("paused during authorization"),
        "pause_queued": queue_pause,
    }
    actions[change]()
    release_auth.set()
    await asyncio.wait_for(task, timeout=5.0)

    after = LoopManager(session_id=sid).state
    assert after is not None
    if change == "unchanged":
        assert after.ticks_fired == 1
        if prompt.startswith("/"):
            assert dispatched == [prompt]
            assert not after.awaiting_response
        else:
            assert len(dispatched) == 1 and prompt in dispatched[0]
            assert after.awaiting_response and after.queued_turn
        return

    assert dispatched == []
    if change == "stop":
        assert after.status != "active"
    elif change == "replace":
        assert after.prompt == "/replacement-skill"
        assert after.ticks_fired == 0 and not after.awaiting_response
    else:
        assert after.status == "active"
        assert after.ticks_fired == 0 and not after.awaiting_response
        if change == "denied":
            assert after.next_due_at > after.last_fired_at
        else:
            assert after.next_due_at == after.last_fired_at
