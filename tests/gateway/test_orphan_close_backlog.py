"""A boot's backlog of startup orphan closes and stored closes with nothing queued runs through one
close worker (#160731).

Tens of thousands of startup orphan closes (or closes the previous owner stored) used to start at
once, each with its own task and worker-thread writes: every admission, API request and platform
turn queued behind the whole backlog, and a restart waited on it too.
"""
import asyncio
import threading

import pytest

from tests.gateway.fixtures.orphan_timers import capture_timers as _capture_timers
from tests.gateway.test_local_session_orphan_end import (
    _attach, _create, _owner, _stale_rows, _stored_close,
)
from tests.fixtures.storage_read import session_row
from tests.waiting import async_wait_until


def _count_settles(monkeypatch):
    """How many closes are inside their idle check at once (one worker-thread read per close).
    Each entrant waits briefly for a second one to arrive, so closes started together overlap."""
    import gateway.session_viewer_close as viewer_close
    busy, seen, lock, overlap = viewer_close._busy, {'now': 0, 'max': 0}, threading.Lock(), threading.Event()

    def counted(*args):
        with lock:
            seen['now'] += 1
            seen['max'] = max(seen['max'], seen['now'])
            if seen['now'] > 1:
                overlap.set()
        overlap.wait(timeout=0.2)
        try:
            return busy(*args)
        finally:
            with lock:
                seen['now'] -= 1
    monkeypatch.setattr(viewer_close, '_busy', counted)
    return seen


async def _boot_with_orphans(tmp_path, monkeypatch, count):
    """A restarted owner whose previous one stopped under *count* viewed sessions: one startup
    orphan timer each, captured so the test fires them."""
    from gateway.session_local_recovery import recover_local_sessions
    armed = _capture_timers(monkeypatch)
    _stale_rows(monkeypatch)
    first, _ = await _owner(tmp_path, monkeypatch)
    sids = [_create(first, f'chat {n}').session_id for n in range(count)]
    for sid in sids:
        await _attach(first, sid)
    authority, finalized = await _owner(tmp_path, monkeypatch)
    recover_local_sessions(authority, schedule=True)
    assert len(armed) == count
    return authority, finalized, sids, armed


def _ended_by(authority, sids):
    return {session_row(authority.persistence, sid)['end_reason'] for sid in sids}


@pytest.mark.asyncio
async def test_orphan_closes_firing_together_settle_one_at_a_time(tmp_path, monkeypatch):
    authority, finalized, sids, armed = await _boot_with_orphans(tmp_path, monkeypatch, 4)
    seen = _count_settles(monkeypatch)
    for _, fire in armed:
        fire()
    await async_wait_until(lambda: len(finalized) == 4)
    assert seen['max'] == 1
    assert _ended_by(authority, sids) == {'startup_orphan_reap'}


@pytest.mark.asyncio
@pytest.mark.parametrize('startup', [False, True], ids=['recovery', 'startup'])
async def test_stored_closes_restored_at_boot_settle_one_at_a_time(tmp_path, monkeypatch, startup):
    from gateway.session_local_recovery import recover_local_sessions
    from gateway.session_local_startup import recover_local_sessions_async
    from gateway.session_viewer_close import _PendingClose, _persist_close

    first, _ = await _owner(tmp_path, monkeypatch)
    sids = [_create(first, f'chat {n}').session_id for n in range(4)]
    for sid in sids:
        _persist_close(first, sid, _PendingClose('ws_orphan_reap').record)
    seen = _count_settles(monkeypatch)
    authority, finalized = await _owner(tmp_path, monkeypatch)
    if startup:
        await recover_local_sessions_async(authority, schedule=True)
    else:
        recover_local_sessions(authority, schedule=True)
    await async_wait_until(lambda: len(finalized) == 4)
    assert seen['max'] == 1
    assert _ended_by(authority, sids) == {'ws_orphan_reap'}
    assert all(_stored_close(authority.persistence, sid) is None for sid in sids)


@pytest.mark.asyncio
@pytest.mark.parametrize('stopping', ['_draining', '_restart_requested'])
async def test_queued_closes_wait_uncounted_while_stopping_and_run_when_the_stop_is_called_off(tmp_path, monkeypatch, stopping):
    """While the owner drains, or a restart waits for it to go idle, the queued closes are not
    owner work, so the stop's wait finds none; once the stop is called off they all run, the ones
    whose grace ended meanwhile included."""
    import gateway.session_viewer_close as viewer_close
    from gateway.session_runtime_workers import uncounted_runtime_work

    monkeypatch.setattr(viewer_close, '_DRAIN_POLL_S', 0.01, raising=False)
    authority, finalized, sids, armed = await _boot_with_orphans(tmp_path, monkeypatch, 3)
    setattr(authority.runner, stopping, True)
    for _, fire in armed:
        fire()
    for _ in range(10):
        await asyncio.sleep(0)
    assert uncounted_runtime_work(authority.runner) == 0 and finalized == []
    assert all(session_row(authority.persistence, sid)['ended_at'] is None for sid in sids)

    setattr(authority.runner, stopping, False)
    await async_wait_until(lambda: len(finalized) == 3)
    assert _ended_by(authority, sids) == {'startup_orphan_reap'}


@pytest.mark.asyncio
async def test_a_viewer_dropping_while_the_owner_drains_still_arms_its_orphan_close(tmp_path, monkeypatch):
    """A restart that is called off keeps serving: a session whose viewer dropped during its drain
    must still be closed, not left open until the next boot."""
    armed = _capture_timers(monkeypatch)
    authority, _ = await _owner(tmp_path, monkeypatch)
    sid = _create(authority).session_id
    viewer, _ = await _attach(authority, sid)
    authority.runner._draining = True
    await viewer.close()
    assert [delay for delay, _ in armed] == [300.0] and sid in authority.orphan_closes


@pytest.mark.asyncio
async def test_a_dropped_viewer_close_is_not_held_behind_a_paused_backlog(tmp_path, monkeypatch):
    """Nothing re-arms a dropped socket's close if a retiring owner drops it from the queue, so it
    is stored and settled at once, as before, even while the queued backlog waits for a restart."""
    import gateway.session_viewer_close as viewer_close

    monkeypatch.setattr(viewer_close, '_DRAIN_POLL_S', 0.01, raising=False)
    armed = _capture_timers(monkeypatch)
    authority, finalized = await _owner(tmp_path, monkeypatch)
    sid = _create(authority).session_id
    viewer, _ = await _attach(authority, sid)
    authority.runner._restart_requested = True
    await viewer.close()
    [(_, fire)] = armed
    fire()
    await async_wait_until(lambda: finalized == ['ws_orphan_reap'])
    assert session_row(authority.persistence, sid)['end_reason'] == 'ws_orphan_reap'


@pytest.mark.asyncio
async def test_a_burst_of_finished_work_publishes_the_count_once_and_ends_on_the_last_value():
    """Each publish recounts every mounted session and rewrites gateway_state.json; a backlog of
    closes finished work several times per close and rescanned on every one."""
    from types import SimpleNamespace
    from gateway.session_runtime_workers import mutation_tasks, track_mutation

    persisted = []
    authority = SimpleNamespace(sessions={})
    authority.runner = SimpleNamespace(_persist_active_agents=lambda: persisted.append(len(mutation_tasks(authority))))
    first, rest = asyncio.Event(), asyncio.Event()
    tasks = [track_mutation(authority, first.wait())] + [track_mutation(authority, rest.wait()) for _ in range(19)]
    first.set()
    await tasks[0]
    await async_wait_until(lambda: persisted == [19])
    rest.set()
    await asyncio.gather(*tasks)
    await async_wait_until(lambda: persisted[-1] == 0)
    assert persisted[0] == 19 and len(persisted) <= 3


@pytest.mark.asyncio
async def test_a_viewer_back_while_its_close_is_queued_keeps_the_session_open(tmp_path, monkeypatch):
    import gateway.session_viewer_close as viewer_close

    authority, finalized, sids, armed = await _boot_with_orphans(tmp_path, monkeypatch, 2)
    busy, attached = viewer_close._busy, threading.Event()
    monkeypatch.setattr(viewer_close, '_busy', lambda *args: attached.wait(10) and busy(*args))
    for _, fire in armed:
        fire()
    await _attach(authority, sids[1])
    attached.set()
    await async_wait_until(lambda: finalized == ['startup_orphan_reap'] and not getattr(authority, 'queued_closes', None))
    assert session_row(authority.persistence, sids[0])['end_reason'] == 'startup_orphan_reap'
    assert session_row(authority.persistence, sids[1])['ended_at'] is None
    assert _stored_close(authority.persistence, sids[1]) is None
