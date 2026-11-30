"""API notification observers fence on the in-memory executing stamp under event_stream.lock.

Regression tests for #161693: notification-only observer callbacks in
``gateway.session_api_turn`` (``wire_api_observers``, ``publish_api_tool_progress``,
and ``publish_api_tool_event``) previously called ``check_approval_generation``,
reading SQLite while holding ``event_stream.lock`` and stalling owner-loop lock
acquisitions such as ``_stamp_claim``.
"""
import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from gateway.session_api_turn import (
    publish_api_tool_event,
    publish_api_tool_progress,
    wire_api_observers,
)
from persistence.core.errors import AuthorityRefusal
from tests.gateway.test_session_authority_cancel_settlement import _authority, _submit


@pytest.mark.asyncio
async def test_api_observer_notifications_read_no_storage_and_do_not_stall_stamp_claim(tmp_path, monkeypatch):
    from gateway import session_finite

    db, authority = _authority(tmp_path, monkeypatch)
    seen = []
    storage_reads = []
    results = {}

    async def execute(authority_arg, ref, row):
        generation = row['generation']
        admission_id = row['admission_id']
        live = authority_arg.sessions['s']
        authority_arg.api_observers = {
            admission_id: [{
                'reasoning_callback': lambda text: seen.append(('reasoning', text)),
                'status_callback': lambda kind, message=None: seen.append(('status', kind, message)),
                'interim_assistant_callback': lambda text, **kw: seen.append(('interim', text)),
                'tool_progress_callback': lambda *a, **kw: seen.append(('progress', a)),
                'tool_start_callback': lambda *a: seen.append(('tool.start', a)),
                'tool_complete_callback': lambda *a: seen.append(('tool.complete', a)),
            }]
        }
        agent = SimpleNamespace(
            status_callback=None,
            interim_assistant_callback=None,
            tool_progress_callback=None,
        )
        wire_api_observers(agent, (authority_arg, 's', generation), True)

        sessions_store = authority_arg.persistence.sessions
        admissions_store = authority_arg.persistence.admissions
        real_get = sessions_store.get
        real_pending = authority_arg._pending_rows
        real_list = admissions_store.list

        def slow_get(*a, **k):
            storage_reads.append('sessions.get')
            return real_get(*a, **k)

        def slow_pending(*a, **k):
            storage_reads.append('_pending_rows')
            return real_pending(*a, **k)

        def slow_list(*a, **k):
            first = 'admissions.list' not in storage_reads
            storage_reads.append('admissions.list')
            if first:
                time.sleep(0.35)
            return real_list(*a, **k)

        worker_started = threading.Event()
        worker_errors = []

        def emit_from_worker():
            worker_started.set()
            try:
                publish_api_tool_event(authority_arg, 's', generation, 'tool.start', 'c1', 'terminal', {'cmd': 'ls'})
                publish_api_tool_progress(authority_arg, 's', generation, 'tool.started', 'terminal', 'ls')
                agent.reasoning_callback('thinking')
                agent.status_callback('tool', 'running')
                agent.interim_assistant_callback('working')
                agent.tool_progress_callback('tool.completed', 'terminal', 'ok')
                publish_api_tool_event(
                    authority_arg, 's', generation, 'tool.complete', 'c1', 'terminal', {'cmd': 'ls'}, 'done'
                )
            except Exception as exc:  # pragma: no cover
                worker_errors.append(exc)

        sessions_store.get = slow_get
        authority_arg._pending_rows = slow_pending
        admissions_store.list = slow_list

        try:
            loop = asyncio.get_running_loop()
            fired_at = []
            t0 = time.monotonic()
            loop.call_later(0.05, lambda: fired_at.append(time.monotonic()))

            worker = threading.Thread(target=emit_from_worker, daemon=True)
            worker.start()
            worker_started.wait(timeout=2)
            await asyncio.sleep(0.02)

            # Simulate _stamp_claim acquiring live.event_stream.lock on the owner loop.
            authority_arg._stamp_claim(ref, live, None)
            with live.event_stream.lock:
                pass
            stamp_elapsed = time.monotonic() - t0

            worker.join(timeout=5)
            await asyncio.sleep(0.08)
        finally:
            sessions_store.get = real_get
            authority_arg._pending_rows = real_pending
            admissions_store.list = real_list

        results['worker_errors'] = worker_errors
        results['stamp_elapsed'] = stamp_elapsed
        results['timer_delay'] = (fired_at[0] - t0) if fired_at else None
        return 'done'

    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)
    with db:
        await _submit(authority, 'turn')
        await asyncio.wait_for(authority.sessions['s'].task, 5)

    assert results['worker_errors'] == []
    assert storage_reads == [], f"notification observers read storage under event_stream.lock: {storage_reads}"
    assert results['timer_delay'] is not None and results['timer_delay'] < 0.25
    assert results['stamp_elapsed'] < 0.25
    assert [kind for kind, *_ in seen] == [
        'tool.start',
        'progress',
        'reasoning',
        'status',
        'interim',
        'progress',
        'tool.complete',
    ]


@pytest.mark.asyncio
async def test_api_observer_notifications_fence_stale_post_execution_and_retired_sessions(tmp_path, monkeypatch):
    from gateway import session_finite

    db, authority = _authority(tmp_path, monkeypatch)
    seen = []
    captured = {}

    async def execute(authority_arg, ref, row):
        generation = row['generation']
        admission_id = row['admission_id']
        authority_arg.api_observers = {
            admission_id: [{
                'reasoning_callback': lambda text: seen.append(('reasoning', text)),
                'status_callback': lambda kind, message=None: seen.append(('status', kind, message)),
                'interim_assistant_callback': lambda text, **kw: seen.append(('interim', text)),
                'tool_progress_callback': lambda *a, **kw: seen.append(('progress', a)),
                'tool_start_callback': lambda *a: seen.append(('tool.start', a)),
                'tool_complete_callback': lambda *a: seen.append(('tool.complete', a)),
            }]
        }
        stale_agent = SimpleNamespace(status_callback=None, interim_assistant_callback=None, tool_progress_callback=None)
        wire_api_observers(stale_agent, (authority_arg, 's', generation - 1), True)
        stale_agent.reasoning_callback('stale')
        stale_agent.status_callback('stale', 'ignored')
        stale_agent.interim_assistant_callback('stale')
        stale_agent.tool_progress_callback('tool.started', 'read_file', None)
        publish_api_tool_progress(authority_arg, 's', generation - 1, 'tool.started', 'read_file', None)
        publish_api_tool_event(authority_arg, 's', generation - 1, 'tool.start', 'c-stale', 'read_file', {})

        live_agent = SimpleNamespace(status_callback=None, interim_assistant_callback=None, tool_progress_callback=None)
        wire_api_observers(live_agent, (authority_arg, 's', generation), True)
        # Approval durability check remains intact while running.
        authority_arg.check_approval_generation('s', generation)
        live_agent.reasoning_callback('live')
        publish_api_tool_event(authority_arg, 's', generation, 'tool.start', 'c-live', 'read_file', {'path': 'a'})

        captured['generation'] = generation
        captured['live_agent'] = live_agent
        return 'done'

    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)
    with db:
        await _submit(authority, 'turn')
        await asyncio.wait_for(authority.sessions['s'].task, 5)
        generation = captured['generation']

        # After execution finishes, late callbacks for the retired generation must be discarded.
        captured['live_agent'].reasoning_callback('late')
        publish_api_tool_progress(authority, 's', generation, 'tool.completed', 'read_file', None)
        publish_api_tool_event(authority, 's', generation, 'tool.complete', 'c-live', 'read_file', {'path': 'a'}, 'ok')

        # Approval durability check still rejects stale/settled generations.
        with pytest.raises(AuthorityRefusal):
            authority.check_approval_generation('s', generation)

        # Even if an owner entry is retired/evicted from authority.sessions, late callbacks drop cleanly.
        authority.executing['s'] = generation
        del authority.sessions['s']
        captured['live_agent'].reasoning_callback('after-evict')
        publish_api_tool_progress(authority, 's', generation, 'tool.started', 'read_file', None)
        publish_api_tool_event(authority, 's', generation, 'tool.start', 'c-evict', 'read_file', {})

    assert seen == [
        ('reasoning', 'live'),
        ('tool.start', ('c-live', 'read_file', {'path': 'a'})),
    ]
