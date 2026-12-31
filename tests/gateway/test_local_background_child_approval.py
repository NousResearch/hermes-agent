"""A local viewer can answer a background child's prompt after the parent settles (#158782)."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio

from agent.subagents import background
from approval import gate, notify_lease
from approval.gateway_wait import _await_gateway_decision
from gateway.config import GatewayConfig
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.run_turn_runner import TurnRunner
from gateway.session_active_list import active_list
from gateway.session_ancillary import approvals
from gateway.session_authority import initialize_session_authority
from gateway.session_bot_state import bot_chat_state
from gateway.session_context import clear_session_vars, set_session_vars
from gateway.session_contract import SessionActor, Submission
from gateway.session_local import create_local_session
from gateway.session_runtime_workers import mutation_tasks
from gateway.turn_context import TurnContext
from persistence.core.errors import AuthorityRefusal
from tests.gateway.fixtures.orphan_timers import capture_timers
from tests.waiting import async_wait_until


@pytest_asyncio.fixture
async def local_viewer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "approvals:\n  mode: manual\n  unattended_mode: deny\n  timeout: 30\n", encoding="utf-8",
    )
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="owner")
    viewer = SessionActor("operator", "default", frozenset({
        "session:create", "session:submit", "session:read", "session:approve",
    }), "desktop")
    ref = create_local_session(authority, viewer, {"request_id": "gui", "source": "gui", "model": "fixture"})
    snapshot = await authority.attach(viewer, ref, history=False)
    try:
        yield runner, authority, viewer, ref, snapshot.subscription_id
    finally:
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize("timing", ["detached-mid-turn", "detached-late"])
async def test_local_viewer_can_answer_child_after_parent_settles(local_viewer, monkeypatch, timing: str) -> None:
    runner, authority, viewer, ref, subscription = local_viewer
    live = authority.sessions[ref.session_id]
    ask_during_parent = timing.endswith("mid-turn")
    loop = asyncio.get_running_loop()
    ask, finish_parent = threading.Event(), threading.Event()
    decisions: list[dict[str, Any]] = []
    finish_child = threading.Event()

    def child() -> dict[str, str]:
        assert ask.wait(15), "test did not release the child"
        decisions.append(gate.request_tool_approval("probe", "test the child's approval"))
        assert finish_child.wait(15)
        return {"status": "completed"}

    def run_conversation(_message: str, **_kwargs: Any) -> dict[str, str]:
        background.dispatch_async_delegation(
            goal="print a test marker", context=None, toolsets=None, role="leaf", model=None,
            session_key=live.route, runner=child,
        )
        if ask_during_parent:
            assert finish_parent.wait(15), "test did not release the parent"
        return {"final_response": "Dispatched"}

    async def run_turn(event: MessageEvent) -> str:
        ctx = TurnContext(source=live.source, session_id=ref.session_id, session_key=live.route,
                          message=event.text, user_config={}, _run_still_current=lambda: True,
                          _loop_for_step=loop, _status_chat_id=live.source.chat_id)
        ctx.bind_status_adapter(lambda: runner._delivery_adapter_for(live.source))
        tokens = set_session_vars(platform="local", session_key=live.route,
                                  session_id=ref.session_id, turn_event=event)
        try:
            turn = TurnRunner(runner, ctx)
            result = await asyncio.to_thread(turn._run_conversation_with_approval,
                                             SimpleNamespace(run_conversation=run_conversation), [], None, None, None)
            return result["final_response"]
        finally:
            clear_session_vars(tokens)

    def prompt_or_child_result():
        return live.controls.snapshot(ref.session_id, authority.executing.get(ref.session_id)) or decisions

    monkeypatch.setattr(runner, "_handle_message", run_turn)
    background._reset_for_tests()
    try:
        await authority.submit(viewer, Submission("parent", ref, {"text": "Dispatch a helper"}, "queue"))
        parent_task = live.task
        timers = capture_timers(monkeypatch)
        await authority.detach(viewer, subscription, orphaned=True)
        if ask_during_parent:
            ask.set()
            before = await async_wait_until(prompt_or_child_result, what="approval during the parent turn")
            assert "prompt_id" in before[0], before
            assert bot_chat_state(authority, ref.session_id) == "working"
            finish_parent.set()
        await asyncio.wait_for(asyncio.shield(parent_task), 10)
        delay, fire = timers.pop()
        fire()  # The orphan grace expires before the viewer returns.
        await asyncio.gather(*mutation_tasks(authority))
        assert authority.persistence.runtime.viewer_close(ref.session_id) is None
        assert timers[-1][0] == delay
        ask.set()

        (after,) = await async_wait_until(prompt_or_child_result, what="late approval or denial")
        assert "prompt_id" in after and not decisions, after
        with pytest.raises(AuthorityRefusal) as exc:
            await authority.respond(viewer, ref, True, after['prompt_id'], {'choice': 'once'})
        assert exc.value.reason == 'permission_denied'  # Subscription is checked before generation.
        phone = SimpleNamespace(authority=authority, actor=SessionActor(
            viewer.subject, viewer.profile_id, frozenset({'session:read'}), 'phone'))
        (row,) = (await active_list(phone, None, {}))['sessions']
        assert (row['id'], row['status']) == (ref.session_id, 'idle')
        assert row.get('pending_dispatch_approval') is True
        snapshot = await authority.attach(viewer, ref, history=False)
        (prompt,) = snapshot.prompts
        prompt_id, generation = prompt['prompt_id'], prompt['execution_generation']
        assert prompt['deadline_at'] == after['created_at'] + prompt['timeout_s'] == after['deadline_at']
        assert 0 < prompt['remaining_s'] <= after['remaining_s']
        with monkeypatch.context() as expired, pytest.raises(AuthorityRefusal) as late:
            expired.setattr('gateway.session_pending_controls.time', SimpleNamespace(time=lambda: prompt['deadline_at']))
            await authority.respond(viewer, ref, generation, prompt_id, {'choice': 'once'})
        assert (late.value.reason, late.value.field) == ('stale_generation', 'deadline_at')
        if ask_during_parent:
            assert prompt_id == before[0]['prompt_id']
        else:
            connection = SimpleNamespace(authority=authority, actor=viewer)
            (replayed,) = (await approvals(connection, ref, {}))['approvals']
            assert prompt['lifetime'] == replayed['lifetime'] == 'dispatch'
            assert replayed['request_id'] == prompt_id
            for gen, pid, route in [(True, prompt_id, live.route), (generation + 1, prompt_id, live.route),
                                    (generation, 'other', live.route), (generation, prompt_id, 'other-route')]:
                with monkeypatch.context() as scoped, pytest.raises(AuthorityRefusal) as exc:
                    scoped.setattr(live, 'route', route)
                    await authority.respond(viewer, ref, gen, pid, {'choice': 'once'})
                assert exc.value.reason == 'stale_generation'
        response = await authority.respond(viewer, ref, generation, prompt_id, {'choice': 'once'})
        assert response['status'] == 'resolved'
        (row,) = (await active_list(phone, None, {}))['sessions']
        assert row['status'] == 'idle' and not row.get('pending_dispatch_approval')
        await async_wait_until(lambda: decisions, what="the child's approval decision")
        assert decisions[0]['approved']
        if not ask_during_parent:
            await authority.detach(viewer, snapshot.subscription_id, orphaned=True)
            timers.pop()[1]()
            await asyncio.gather(*mutation_tasks(authority))
            finish_child.set()
            await async_wait_until(lambda: not background.active_count())
            timers.pop()[1]()  # No reattach or new turn is needed to retire after release.
            await asyncio.gather(*mutation_tasks(authority))
            assert ref.session_id not in authority.sessions
    finally:
        finish_child.set()
        finish_parent.set()
        ask.set()
        gate.resolve_gateway_approval(live.route, "deny", resolve_all=True)
        background.interrupt_for_session(session_key=live.route)
        await async_wait_until(lambda: not background.has_live_for_session(session_key=live.route))
        background._reset_for_tests()


@pytest.mark.asyncio
async def test_restored_session_with_no_orphan_grace_waits_for_child_transport(local_viewer, tmp_path) -> None:
    from gateway.session_retirement import _retire_restored

    _, authority, viewer, ref, subscription = local_viewer
    sid = ref.session_id
    (tmp_path / 'config.yaml').write_text('sessions:\n  orphan_end_grace_s: 0\n')
    await authority.detach(viewer, subscription, end_reason='tui_shutdown')
    snapshot = await authority.attach(viewer, ref, history=False)
    live = authority.sessions[sid]
    gate.register_gateway_notify(live.route, SimpleNamespace(background_notify=lambda data: None))
    lease = notify_lease.acquire(live.route)
    gate.unregister_gateway_notify(live.route)
    try:
        await authority.detach(viewer, snapshot.subscription_id, orphaned=True)
        assert sid not in authority.orphan_closes and live.retire_timer is not None
        _retire_restored(authority, sid, live)
        assert authority.sessions.get(sid) is live
    finally:
        lease.release()
    _retire_restored(authority, sid, live)
    assert sid not in authority.sessions


@pytest.mark.asyncio
async def test_session_reset_withdraws_the_card_before_the_worker_returns(local_viewer) -> None:
    _, authority, viewer, ref, _ = local_viewer
    sid = ref.session_id
    live = authority.sessions[sid]
    generation = 1  # No turn is running; only this registered dispatch can be answered.
    lease = notify_lease.acquire(live.route)
    published, release = threading.Event(), threading.Event()

    def publish(data: dict) -> None:
        live.controls.register(sid, live.route, generation, data, dispatch=(lease, authority.epoch))
        published.set()
        # Hold the projection open while the late answer races the native waiter's cleanup.
        assert release.wait(10)

    def wait_for_answer() -> dict:
        return _await_gateway_decision(live.route, publish, {"command": "ls", "request_id": "original"})

    waiter = asyncio.create_task(asyncio.to_thread(notify_lease.run, lease, wait_for_answer))
    try:
        assert await asyncio.to_thread(published.wait, 10)
        gate.clear_session(live.route)  # /new
        reply = await authority.respond(viewer, ref, generation, "original", {"choice": "once"})
        assert reply["status"] == "already_resolved"
        assert not (await authority.attach(viewer, ref, history=False)).prompts
        release.set()
        assert (await waiter)["cancelled"]
    finally:
        release.set()
        gate.resolve_gateway_approval(live.route, "deny", resolve_all=True)
        await waiter
