"""Regression tests for /loop slash-command ticks invalidated during authorization (#174339)."""

import asyncio
from types import SimpleNamespace

import pytest

from agent import estop
from gateway.run import GatewayRunner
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
        SimpleNamespace(platform="discord", chat_id="1", thread_id=None),
        "agent:main:discord:dm:1",
    )

    class _FakeAdapter:
        async def handle_message(self, event):
            dispatched.append(event.text)

    runner._delivery_adapter_for = lambda _source: _FakeAdapter()
    runner._loop_queues_behind_busy = lambda _state: False
    runner._prime_revived_route = lambda _adapter, _source: None
    runner._loop_tick_event = lambda _src, text, claim, sid, quiet: SimpleNamespace(
        text=text, claim=claim, sid=sid, quiet=quiet
    )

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


def _apply_change(change: str, sid: str) -> None:
    actions = {
        "none": lambda: None,
        "stop": lambda: dispatch_loop_command(LoopManager(session_id=sid), "stop"),
        "replace": lambda: dispatch_loop_command(LoopManager(session_id=sid), "5m /replacement-skill"),
        "pause": lambda: estop.engage("test pause"),
    }
    actions[change]()


def _assert_after_state(change: str, after) -> None:
    assert after is not None
    checks = {
        "none": lambda s: s.ticks_fired == 1 and not s.awaiting_response,
        "stop": lambda s: s.status != "active",
        "replace": lambda s: s.prompt == "/replacement-skill" and s.ticks_fired == 0 and not s.awaiting_response,
        "pause": lambda s: (
            s.status == "active"
            and s.ticks_fired == 0
            and not s.awaiting_response
            and s.next_due_at == s.last_fired_at
        ),
    }
    assert checks[change](after)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change", "expected_dispatched"),
    [
        ("none", ["/repro-skill"]),
        ("stop", []),
        ("replace", []),
        ("pause", []),
    ],
    ids=["unchanged", "stop", "replace", "pause"],
)
async def test_slash_loop_tick_rechecks_claim_and_pause_after_auth_wait(
    loop_home, change, expected_dispatched
):
    sid = f"sid-slash-{change}"
    mgr = LoopManager(session_id=sid)
    dispatch_loop_command(mgr, "1m /repro-skill")
    mgr.state.route = {"platform": "discord", "chat_id": "1"}
    mgr.state.next_due_at = 0.0
    mgr._save()

    auth_entered = asyncio.Event()
    release_auth = asyncio.Event()
    dispatched: list[str] = []

    async def auth_hook():
        auth_entered.set()
        await release_auth.wait()
        return True

    runner = _make_runner(dispatched, auth_hook)
    state = LoopManager(session_id=sid).state
    task = asyncio.create_task(runner._loop_wakeup_fire_one(sid, state, 1000.0, set()))
    await asyncio.wait_for(auth_entered.wait(), timeout=5.0)

    _apply_change(change, sid)
    release_auth.set()
    await asyncio.wait_for(task, timeout=5.0)

    assert dispatched == expected_dispatched
    _assert_after_state(change, LoopManager(session_id=sid).state)
