"""#145865: a busy reply observer sends the answer but never reads the adapter queue."""
from __future__ import annotations

import asyncio

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent

MARKER = "[Continuing toward your standing goal]"


async def _telegram_gateway(tmp_path, monkeypatch, instance_id):
    import gateway.run as gr
    from gateway.config import GatewayConfig
    from gateway.platforms.base import SendResult
    from gateway.session_authority import initialize_session_authority
    from gateway.session_ingress_context import register_transport_home
    from hermes_cli.goals import manager as goals
    from persistence_assembly import open_persistence
    from plugins.platforms.telegram.adapter import TelegramAdapter

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "42")
    monkeypatch.setattr(gr, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "fake"})
    runner = gr.GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    authority = await initialize_session_authority(runner, profile_id="default", instance_id=instance_id)
    db = open_persistence(runner.session_store.persistence.scope)
    monkeypatch.setattr(goals, "_get_session_db", lambda: db)
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fixture", typing_indicator=False))
    adapter.gateway_runner, runner.adapters = runner, {Platform.TELEGRAM: adapter}
    runner._wire_adapter_handlers(adapter)
    register_transport_home(runner, None, tmp_path)
    sent = []

    async def send(chat_id, content, reply_to=None, metadata=None):
        sent.append((chat_id, content))
        return SendResult(success=True, message_id=str(len(sent)))

    monkeypatch.setattr(adapter, "send", send)
    return runner, authority, adapter, db, sent


def _reply(text):
    return {"final_response": text, "messages": [], "tools": [], "history_offset": 0, "last_prompt_tokens": 0}

@pytest.mark.asyncio
@pytest.mark.parametrize("first_judged", [False, True])
async def test_busy_follow_up_turn_continues_the_goal_after_the_first_task_ended(tmp_path, monkeypatch, first_judged):
    """#145865's busy path: a second message, sent while the first turn runs, goes through
    ``dispatch_shared_busy``. Its turn ends after the first message's adapter task is gone, the judge
    says continue: a third turn must run without another message."""
    from hermes_cli.goals import manager as goals
    from tests.waiting import async_wait_until

    runner, _authority, adapter, db, sent = await _telegram_gateway(tmp_path, monkeypatch, "goal-busy")
    calls, gates = [], {"first": asyncio.Event(), "second": asyncio.Event()}

    async def respond(**kw):
        message = kw["message"]
        calls.append(message)
        if message in gates:
            await gates[message].wait()
        return _reply("continued" if message.startswith(MARKER) else f"answered {message}")

    monkeypatch.setattr(runner, "_run_agent", respond)
    verdicts = iter([("continue", "one step remains", False, None, False)] * (1 + first_judged)
                    + [("done", "all done", False, None, False)])
    monkeypatch.setattr(goals, "judge_goal", lambda *a, **k: next(verdicts))
    source = adapter.build_source(chat_id="42", chat_type="dm", user_id="42")
    route = runner._session_key_for_source(source)
    try:
        sid = runner.session_store.get_or_create_session(source).session_id
        if first_judged:
            goals.GoalManager(sid).set("finish the report")
        await adapter.handle_message(MessageEvent(text="first", source=source, message_id="1"))
        await async_wait_until(lambda: calls == ["first"], what="the first turn started")
        if not first_judged:  # no continuation from the first turn can mask a stalled second one
            goals.GoalManager(sid).set("finish the report")
        await adapter.handle_message(MessageEvent(text="second", source=source, message_id="2"))
        gates["first"].set()
        await async_wait_until(lambda: calls == ["first", "second"] and route not in adapter._active_sessions,
                               what="the second turn started after the first task ended")
        gates["second"].set()
        await _authority.sessions[_authority.logical_owner(sid)].task
        await async_wait_until(lambda: not adapter._background_tasks, what="busy reply delivered")
        assert calls[:2] == ["first", "second"] and len(calls) == 3, (calls, adapter._pending_messages)
        assert sent.count(("42", "continued")) == 1
        state = goals.GoalManager(sid).state
        assert state is not None and state.status == "done"
        rows = db.admissions.list(session_id=_authority.logical_owner(sid), pending_only=False)
        assert len(rows) == 3 and all(r.status == "terminal" for r in rows)

        assert calls[2].startswith(MARKER) and "finish the report" in calls[2], calls
        assert route not in adapter._pending_messages
    finally:
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["clear_then_set", "replace", "same_text_again", "storage_reset",
                                    "storage_reset_before_admission", "subgoal_added"])
async def test_durable_continuation_never_starts_for_a_goal_that_is_gone(tmp_path, monkeypatch, change):
    """Goal A's continuation is committed to the durable FIFO (a delegation result started the judged
    turn); before it runs, the real /goal handlers change the goal. Only a continuation of the goal
    still standing reaches the agent."""
    from hermes_cli.goals import manager as goals
    from tests.waiting import async_wait_until

    runner, authority, adapter, db, _sent = await _telegram_gateway(tmp_path, monkeypatch, "goal-identity")
    calls = []

    async def respond(**kw):
        calls.append(kw["message"])
        return _reply(f"reply {len(calls)}")

    monkeypatch.setattr(runner, "_run_agent", respond)
    verdicts = iter([("continue", "one read remains", False, None, False)])
    monkeypatch.setattr(goals, "judge_goal", lambda *a, **k: next(verdicts, ("done", "finished", False, None, False)))
    source = adapter.build_source(chat_id="42", chat_type="dm", user_id="42")
    route = runner._session_key_for_source(source)
    real_judge = runner._post_turn_goal_continuation
    armed, judged = [], []

    async def command(text):
        return await runner._handle_goal_command(MessageEvent(text=text, source=source, message_id=f"cmd-{text}"))

    async def judge_then_change(**kw):
        await real_judge(**kw)
        if not armed or judged:
            return
        judged.append(True)
        # The continuation is queued (wherever this build queues it) and has not started.
        if change == "storage_reset_before_admission":
            return
        if change == "storage_reset":  # a policy reset rotates the route without /new
            runner.session_store.reset_session(route)
            return
        for text in {"clear_then_set": ["/goal clear", "/goal ship release B"],
                     "replace": ["/goal ship release B"],
                     "same_text_again": ["/goal clear", "/goal ship release A"],
                     "subgoal_added": ["/goal add also tag the release"]}[change]:
            await command(text)

    monkeypatch.setattr(runner, "_post_turn_goal_continuation", judge_then_change)
    if change == "storage_reset_before_admission":
        from gateway import session_automation
        real_wake = session_automation.admit_route_wake

        async def reset_then_wake(*args, **kwargs):
            runner.session_store.reset_session(route)  # between the judgment and the commit
            return await real_wake(*args, **kwargs)

        monkeypatch.setattr(session_automation, "admit_route_wake", reset_then_wake)
    try:
        await adapter.handle_message(MessageEvent(text="seed the route", source=source, message_id="1"))
        await async_wait_until(lambda: len(calls) == 1 and not adapter._background_tasks, what="human turn delivered")
        sid = runner.session_store.peek_session_id(route)
        goals.GoalManager(sid).set("ship release A")
        live = authority.sessions[sid]
        armed.append(True)  # the next judgment is goal A's
        assert await runner._inject_watch_notification("[IMPORTANT: background result arrived]", {
            "type": "async_delegation", "delegation_id": "deleg_identity", "status": "completed",
            "parent_session_id": sid, "session_key": route, "platform": "telegram",
            "chat_type": "dm", "chat_id": "42", "user_id": "42", "output": "read-only result",
        }) is True
        await live.task
        # A later message drains whatever is still parked for this chat.
        await adapter.handle_message(MessageEvent(text="next question", source=source, message_id="2"))
        await async_wait_until(lambda: "next question" in calls and not adapter._background_tasks
                               and (live.task is None or live.task.done()), what="the later message ran")

        assert judged, "the judged turn never ran"
        rows = authority.persistence.admissions.list(session_id=authority.logical_owner(sid), pending_only=False)
        assert all(row.status == "terminal" for row in rows), [(r.request_id[:40], r.status) for r in rows]
        continued = [c for c in calls if c.startswith(MARKER)]
        if change == "subgoal_added":
            assert len(continued) == 1 and "ship release A" in continued[0], calls
        else:
            assert continued == [], f"a continuation of the goal that is gone reached the agent: {calls}"
    finally:
        db.close()


@pytest.mark.asyncio
async def test_native_waiter_without_connector_provenance_keeps_adapter_drain(tmp_path, monkeypatch):
    """A direct single-profile handler can drain a reply but cannot issue an automation wake."""
    from hermes_cli.goals import manager as goals
    from tests.waiting import async_wait_until

    runner, authority, adapter, db, sent = await _telegram_gateway(tmp_path, monkeypatch, "direct")
    adapter.set_message_handler(runner._handle_message)
    calls = []

    async def respond(**kw):
        calls.append(kw["message"])
        return _reply(f"reply {len(calls)}")

    monkeypatch.setattr(runner, "_run_agent", respond)
    verdicts = iter([("continue", "one step remains", False, None, False), ("done", "done", False, None, False)])
    monkeypatch.setattr(goals, "judge_goal", lambda *a, **k: next(verdicts))
    source = adapter.build_source(chat_id="42", chat_type="dm", user_id="42")
    try:
        sid = runner.session_store.get_or_create_session(source).session_id
        goals.GoalManager(sid).set("finish the report")
        await adapter.handle_message(MessageEvent(text="work", source=source, message_id="1"))
        await async_wait_until(lambda: calls and not adapter._background_tasks, what="adapter drained")
        rows = authority.persistence.admissions.list(session_id=authority.logical_owner(sid), pending_only=False)
        assert "provenance" not in rows[0].payload["native_text_v1"]
        assert len(calls) == 2 and calls[1].startswith(MARKER), calls
        assert sent.count(("42", "reply 2")) == 1
    finally:
        db.close()


async def _pause_then_resume(adapter, source, sent, load_goal):
    from tests.waiting import async_wait_until

    created_at = load_goal().created_at
    for verb, status in (("pause", "paused"), ("resume", "active")):
        await adapter.handle_message(MessageEvent(text=f"/goal {verb}", source=source, message_id=verb))
        await async_wait_until(lambda: any(f"Goal {verb}d:" in text for _, text in sent), what=f"/goal {verb} answered")
        current = load_goal()
        assert (current.created_at, current.status) == (created_at, status)


@pytest.mark.asyncio
@pytest.mark.parametrize("prior_wake", ["judged", "gate_failed", "pause_only", "keep_budget",
                                        "stop", "stop_before", "stop_during", "stop_after_result"])
async def test_queued_continuation_obeys_pause_stop_and_resume(tmp_path, monkeypatch, prior_wake):
    """Only a resume that retains the round can keep the earlier wake."""
    from hermes_cli.goals import manager as goals
    from tests.waiting import async_wait_until

    runner, authority, adapter, db, sent = await _telegram_gateway(tmp_path, monkeypatch, "goal-resumed")
    assert authority is not None
    calls = []
    queued, drain = asyncio.Event(), asyncio.Event()
    real_judge = runner._post_turn_goal_continuation
    if prior_wake == "stop_before":
        from gateway import session_automation
        real_wake = session_automation.admit_route_wake

        async def hold_wake(*args, **kwargs):
            queued.set()
            await drain.wait()
            return await real_wake(*args, **kwargs)

        monkeypatch.setattr(session_automation, "admit_route_wake", hold_wake)
    if prior_wake == "gate_failed":
        monkeypatch.setattr(goals, "_gate_workspace", lambda: (tmp_path, None))
        monkeypatch.setattr(goals, "run_gate", lambda *a, **k: (False, 1, "check failed"))

    async def respond(**kw):
        calls.append(kw["message"])
        if prior_wake == "stop_during" and len(calls) == 2:
            queued.set()
            await drain.wait()
            return {**_reply("Operation interrupted"), "interrupted": True}
        return _reply(f"reply {len(calls)}")

    async def judge_then_hold(**kw):
        # Keep the goal active after the observed starts: a `done` verdict from the first
        # continuation would discard a second one for the wrong reason.
        if len(calls) == 2:
            if prior_wake == "stop_after_result":
                queued.set()
                await drain.wait()
            await real_judge(**kw)
            queued.set()
            await drain.wait()

    monkeypatch.setattr(runner, "_run_agent", respond)
    monkeypatch.setattr(runner, "_post_turn_goal_continuation", judge_then_hold)
    monkeypatch.setattr(goals, "judge_goal", lambda *a, **k: ("continue", "one read remains", False, None, False))
    source = adapter.build_source(chat_id="42", chat_type="dm", user_id="42")
    route = runner._session_key_for_source(source)
    try:
        await adapter.handle_message(MessageEvent(text="seed the route", source=source, message_id="1"))
        await async_wait_until(lambda: len(calls) == 1 and not adapter._background_tasks, what="human turn delivered")
        sid = runner.session_store.peek_session_id(route)
        assert sid is not None
        manager = goals.GoalManager(sid)
        manager.set("ship release A")
        if prior_wake == "gate_failed":
            manager.add_gate("check-release")
        live = authority.sessions[authority.logical_owner(sid)]
        admissions = authority.persistence.admissions

        def wakes():
            return [row for row in admissions.list(
                session_id=authority.logical_owner(sid), pending_only=False,
            ) if row.request_id.startswith('["goal-continuation",')]

        assert await runner._inject_watch_notification("[IMPORTANT: background result arrived]", {
            "type": "async_delegation", "delegation_id": "deleg_pause_resume", "status": "completed",
            "parent_session_id": sid, "session_key": route, "platform": "telegram",
            "chat_type": "dm", "chat_id": "42", "user_id": "42", "output": "read-only result",
        }) is True
        await asyncio.wait_for(queued.wait(), 15)
        if prior_wake.startswith("stop_"):
            assert not wakes()
        else:
            (old,) = wakes()
            assert old.status == "queued"
            assert ("check failed" in old.payload["text"]) == (prior_wake == "gate_failed")
        if prior_wake.startswith("stop"):
            await adapter.handle_message(MessageEvent(text="/stop", source=source, message_id="stop"))
            await async_wait_until(lambda: any("stopp" in text.lower() for _, text in sent),
                                   what="/stop answered")
        elif prior_wake in {"pause_only", "keep_budget"}:
            manager.refresh()
            manager.pause()
            if prior_wake == "keep_budget":
                manager.resume(reset_budget=False)
        else:
            await _pause_then_resume(adapter, source, sent, lambda: goals.load_goal(sid))

        assert len(calls) == 2
        drain.set()
        await async_wait_until(lambda: not adapter._background_tasks and (live.task is None or live.task.done())
                               and all(row.status == "terminal" for row in wakes()), what="the route settled")
        continued = calls[2:]
        rows = [(row.request_id, row.status) for row in wakes()]
        if prior_wake == "pause_only" or prior_wake.startswith("stop"):
            assert not continued, (continued, rows)
            return
        state = goals.load_goal(sid)
        assert state is not None and state.status == "active"
        if prior_wake == "keep_budget":
            assert state.turns_used == 1
        assert len(continued) == 1, (continued, rows)
        assert continued[0].startswith(MARKER)
    finally:
        drain.set()
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["/goal clear", "/goal pause", "/goal add also tag the release", "pause_then_resume"])
@pytest.mark.parametrize("verdict", ["continue", "done"])
async def test_a_goal_changed_while_its_judge_runs_stays_changed(tmp_path, monkeypatch, command, verdict):
    """The judge takes seconds. A /goal clear or pause sent through the adapter meanwhile is persisted
    before the judge returns ``continue``: the judge's result must not write the goal back as active,
    and no continuation may start. A subgoal added meanwhile (``/goal add``, the typed form since the
    old /subgoal name was retired upstream) is kept, and the continuation carries it."""
    import threading

    from hermes_cli.goals import manager as goals
    from tests.waiting import async_wait_until

    runner, authority, adapter, db, sent = await _telegram_gateway(tmp_path, monkeypatch, "goal-judging")
    calls, judging, release = [], threading.Event(), threading.Event()

    async def respond(**kw):
        calls.append(kw["message"])
        return _reply(f"answered {len(calls)}")

    def slow_judge(*a, **k):
        if judging.is_set():
            return ("done", "all done", False, None, False)
        judging.set()
        assert release.wait(30), "the test never released the judge"
        return (verdict, "a now stale verdict", False, None, False)

    monkeypatch.setattr(runner, "_run_agent", respond)
    monkeypatch.setattr(goals, "judge_goal", slow_judge)
    source = adapter.build_source(chat_id="42", chat_type="dm", user_id="42")
    sid = runner.session_store.get_or_create_session(source).session_id
    goals.GoalManager(sid).set("finish the report")
    try:
        await adapter.handle_message(MessageEvent(text="work", source=source, message_id="1"))
        await async_wait_until(judging.is_set, what="the judge is running")
        expected = {"/goal clear": "cleared", "/goal pause": "paused"}.get(command, "active")
        if command == "pause_then_resume":
            await _pause_then_resume(adapter, source, sent, lambda: goals.load_goal(sid))
        else:
            await adapter.handle_message(MessageEvent(text=command, source=source, message_id="2"))
            await async_wait_until(lambda: goals.load_goal(sid).status == expected
                                   and (expected != "active" or goals.load_goal(sid).subgoals),
                                   what="the command was persisted")
        release.set()
        live = authority.sessions[authority.logical_owner(sid)]
        await async_wait_until(lambda: not adapter._background_tasks and (live.task is None or live.task.done())
                               and all(r.status == "terminal" for r in authority.persistence.admissions.list(
                                   session_id=authority.logical_owner(sid), pending_only=False)),
                               what="the route settled")

        continued = [c for c in calls if c.startswith(MARKER)]
        if command == "pause_then_resume":
            assert len(continued) == 1, calls
            assert goals.load_goal(sid).last_reason == "all done"
        elif expected == "active":
            assert goals.load_goal(sid).subgoals == ["also tag the release"]
            assert len(continued) == 1 and "also tag the release" in continued[0], calls
        else:
            assert goals.load_goal(sid).status == expected
            assert continued == [], calls
    finally:
        release.set()
        db.close()
