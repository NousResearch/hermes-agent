"""Regression tests for legacy /goal continuation wake deduplication (#174340)."""

import asyncio
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig
from gateway.run import GatewayRunner
from gateway.session_automation import admit_route_wake, goal_wake_round
from gateway.session_contract import SessionActor
from gateway.session_local import create_local_session
from hermes_cli.goals import GoalManager
from hermes_cli.goals import manager as goals_mod


@pytest.fixture
def goal_owner(owner, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    goals_mod._DB_CACHE.clear()
    runner = GatewayRunner(config=GatewayConfig())
    owner.runner = runner
    runner.session_authority = owner
    real_schedule = owner._schedule
    monkeypatch.setattr(owner, "_schedule", lambda _ref: None)
    actor = SessionActor("fixture-user", owner.profile_id, frozenset({"session:create"}), "test")
    ref = create_local_session(owner, actor, {
        "request_id": "legacy-wakes",
        "source": "gui",
        "cwd": str(tmp_path),
        "model": "fixture",
        "toolsets": [],
    })
    yield owner, ref, real_schedule
    runner.session_store.close_all_db_handles()
    runner.close_all_session_db_handles()
    goals_mod._DB_CACHE.clear()


@pytest.mark.asyncio
async def test_rejected_legacy_wake_does_not_cancel_waiting_siblings(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    goals_mod._DB_CACHE.clear()
    try:
        GoalManager(session_id="sid-goal").set("B")
        runner = object.__new__(GatewayRunner)
        cancelled: list[str] = []

        async def fake_cancel(key: str) -> None:
            cancelled.append(key)

        async def in_executor(fn, *args):
            return fn(*args)

        runner._cancel_waiting_goal_wakes = fake_cancel
        runner._run_in_executor_with_context = in_executor

        stale_a = SimpleNamespace(
            internal=True,
            message_id='["goal-continuation","k1","nonce-a"]',
            text="[Continuing toward your standing goal]\nGoal: A\n\nContinue.",
        )
        current_b = SimpleNamespace(
            internal=True,
            message_id='["goal-continuation","k1","nonce-b"]',
            text="[Continuing toward your standing goal]\nGoal: B\n\nContinue.",
        )
        entry = SimpleNamespace(session_id="sid-goal", session_key="k1")

        assert await runner._goal_continuation_is_current(stale_a, entry) is False
        assert cancelled == []

        assert await runner._goal_continuation_is_current(current_b, entry) is True
        assert cancelled == ["k1"]
    finally:
        goals_mod._DB_CACHE.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "queued_goals",
    [("A", "B"), ("B",), ("B", "B")],
    ids=["replaced-A-before-current-B", "current-B-only", "duplicate-B"],
)
async def test_legacy_wakes_drain_runs_only_current_goal(goal_owner, monkeypatch, queued_goals):
    owner, ref, real_schedule = goal_owner
    runner, live = owner.runner, owner.sessions[ref.session_id]
    store, sid = owner.persistence, ref.session_id
    source = live.source
    adapter = runner._adapter_for_source(source)
    ran: list[str] = []

    async def handle(event):
        entry = SimpleNamespace(session_id=sid, session_key=live.route)
        if not await runner._goal_continuation_is_current(event, entry):
            return
        ran.append(event.text.partition("\n")[2].splitlines()[0])

    monkeypatch.setattr(runner, "_handle_message", handle)

    GoalManager(session_id=sid).set("B")
    for idx, goal_name in enumerate(queued_goals):
        prompt = f"[Continuing toward your standing goal]\nGoal: {goal_name}\n\nContinue."
        admitted = await admit_route_wake(
            runner, adapter, source, prompt, "goal-continuation", request_id=f"legacy-{idx}"
        )
        assert admitted is True

    queued = store.admissions.list(session_id=sid)
    assert all(goal_wake_round(row.request_id) == (True, None) for row in queued)

    monkeypatch.setattr(owner, "_schedule", real_schedule)
    owner._schedule(ref)
    for _ in range(100):
        rows = store.admissions.list(session_id=sid)
        if rows and all(row.status == "terminal" for row in rows):
            break
        await asyncio.sleep(0.05)

    assert ran == ["Goal: B"]
