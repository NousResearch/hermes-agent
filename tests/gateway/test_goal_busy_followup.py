"""A delegation result has no adapter waiter to drain its goal follow-up."""
from __future__ import annotations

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
        if change == "subgoal_added":
            assert any(c.startswith(MARKER) for c in calls), calls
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
