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
