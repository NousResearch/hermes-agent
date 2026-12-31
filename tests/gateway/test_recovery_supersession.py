"""Recovery is an interruption-scoped wake, not a new human instruction."""
import asyncio
from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from gateway.platforms.base import MessageEvent, MessageType
from gateway.session import SessionEntry
from tests.gateway.restart_test_helpers import make_restart_runner, make_restart_source


def setup_pending():
    runner, adapter = make_restart_runner()
    source = make_restart_source()
    key = runner._session_key_for_source(source)
    entry = SessionEntry(session_key=key, session_id="sid", created_at=datetime.now(),
                         updated_at=datetime.now(), origin=source, resume_pending=True,
                         resume_reason="restart_timeout", last_resume_marked_at=datetime.now())
    runner.session_store._entries = {key: entry}
    adapter.handle_message = AsyncMock()
    return runner, adapter, entry


@pytest.mark.asyncio
async def test_reconnect_does_not_repeat_same_interruption_after_failed_turn():
    runner, adapter, entry = setup_pending()
    assert runner._schedule_resume_pending_sessions() == 1
    await asyncio.gather(*list(runner._background_tasks))
    assert entry.resume_pending  # retain real-human recovery safety
    assert runner._schedule_resume_pending_sessions() == 0
    assert adapter.handle_message.await_count == 1
    entry.last_resume_marked_at += timedelta(seconds=1)
    assert runner._schedule_resume_pending_sessions() == 1
    await asyncio.gather(*list(runner._background_tasks))
    assert adapter.handle_message.await_count == 2


@pytest.mark.asyncio
async def test_compression_rotation_during_failed_resume_does_not_replay_on_reconnect():
    """Compression rotates session_id on the same route entry without creating a new interruption;
    a subsequent reconnect must still recognize the interruption as already claimed."""
    runner, adapter, entry = setup_pending()
    assert runner._schedule_resume_pending_sessions() == 1
    await asyncio.gather(*list(runner._background_tasks))
    entry.session_id = "sid-compressed-child"
    assert runner._schedule_resume_pending_sessions() == 0
    assert adapter.handle_message.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["cleared", "suspended", "new_session", "human"])
async def test_scheduled_recovery_revalidates_before_dispatch(change):
    runner, adapter, entry = setup_pending()
    assert runner._schedule_resume_pending_sessions() == 1
    if change == "cleared":
        entry.resume_pending = False
    elif change == "suspended":
        entry.suspended = True
    elif change == "new_session":
        entry.session_id = "replacement"
    else:
        human = MessageEvent(text="/stop", message_type=MessageType.COMMAND, source=entry.origin)
        runner._queue_startup_restore_event(human)
    await asyncio.gather(*list(runner._background_tasks))
    adapter.handle_message.assert_not_awaited()
    assert not runner._is_session_running(entry.session_key)
    if change == "human":
        assert await runner._drain_startup_restore_queue() == 1
        assert adapter.handle_message.await_args.args[0] is human


def test_one_process_records_one_restart_loop_boot():
    """Every enumeration (each adapter reconnect, each platform) recorded another boot, so one
    process tripped the global restart-loop breaker on its own third look."""
    from gateway import restart_loop_guard
    runner, _adapter, entry = setup_pending()
    max_restarts, window, max_gap = runner._restart_loop_guard_config()
    assert max_restarts == 3
    assert [runner._resume_pending_candidates() for _ in range(max_restarts)] == [[entry]] * max_restarts
    assert len(restart_loop_guard.record_restart_interrupted_boot(window, max_gap_seconds=max_gap)) == 2


@pytest.mark.asyncio
async def test_a_tripped_restart_loop_breaker_resumes_nothing_and_keeps_the_session_pending():
    """Auto-resume is not guaranteed: a boot that completes a restart-loop chain schedules no resume
    turn, and the interruption stays ``resume_pending`` for the user's next message."""
    from gateway import restart_loop_guard
    runner, adapter, entry = setup_pending()
    max_restarts, window, max_gap = runner._restart_loop_guard_config()
    for _ in range(max_restarts - 1):
        restart_loop_guard.record_restart_interrupted_boot(window, max_gap_seconds=max_gap)

    assert runner._schedule_resume_pending_sessions() == 0
    await asyncio.gather(*list(runner._background_tasks))
    adapter.handle_message.assert_not_awaited()
    assert entry.resume_pending


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason, command, dispatched, answered, newer_turn, expected_wake",
    [
        ("shutdown_timeout", "hermes gateway stop", True, False, False, False),
        ("shutdown_timeout", "hermes gateway restart", True, False, False, False),
        ("shutdown_timeout", "hermes gateway stop", False, False, False, True),
        ("shutdown_timeout", "hermes gateway stop", True, True, False, True),
        ("shutdown_timeout", "hermes gateway stop", True, False, True, True),
        ("shutdown_timeout", "echo hermes gateway stop", True, False, False, True),
        ("shutdown_timeout", "ls", True, False, False, True),
        ("restart_timeout", "ls", True, False, False, True),
        ("restart_interrupted", "ls", True, False, False, True),
    ],
)
async def test_shutdown_resume_respects_durable_unanswered_lifecycle_dispatch(
    tmp_path, reason, command, dispatched, answered, newer_turn, expected_wake,
):
    """Recovery of a stored dispatch is tested with real SQLite, never a real gateway CLI command."""
    import json
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore

    runner, adapter = make_restart_runner()
    adapter.handle_message = AsyncMock()
    source = make_restart_source()
    store = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
    entry = store.get_or_create_session(source)
    key, sid = entry.session_key, entry.session_id
    assert store.mark_turn_active(key)
    store.append_to_transcript(sid, {"role": "user", "content": "do the task"})
    store.append_to_transcript(sid, {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call", "type": "function", "function": {
            "name": "terminal", "arguments": json.dumps({"command": command}),
        }},
    ]})
    if dispatched:
        owner = store._persistence_for_session_id(sid)
        request = store.load_transcript(sid, repair_alternation=False)[-1]
        assert owner.coordination.try_acquire_turn_lease(session_id=sid, holder="turn", ttl_seconds=300.0)
        assert owner.messages.record_tool_attempt(
            sid, message_uid=request["message_uid"], call_id="call",
            call_uid=request["_tool_call_uids"]["call"], attempt_uid="first", turn_lease_holder="turn",
        )
        owner.coordination.release_turn_lease(session_id=sid, holder="turn")
    if answered:
        store.append_to_transcript(sid, {"role": "tool", "tool_call_id": "call", "content": "finished"})
    if newer_turn:
        store.append_to_transcript(sid, {"role": "user", "content": "now do something else"})
    assert store.mark_resume_pending(key, reason=reason)
    store.close_all_db_handles()
    runner.session_store = reopened = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
    try:
        assert reopened.get_or_create_session(source).session_id == sid
        runner._schedule_resume_pending_sessions()
        await asyncio.gather(*list(runner._background_tasks))
        assert adapter.handle_message.await_count == int(expected_wake)
        assert reopened.lookup_by_session_key(key).resume_pending
        assert not runner._is_session_running(key)
    finally:
        reopened.close_all_db_handles()
