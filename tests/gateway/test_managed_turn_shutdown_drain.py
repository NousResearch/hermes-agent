"""R10: managed-worker turns are part of the bounded shutdown drain.

They run in child processes, outside ``_running_agents``: the drain must count them, the timed-out
path must send them the same Stop a user's Stop sends, and the final settlement wait must stay
bounded while keeping the admission's own fenced settlement (real subprocess workers)."""
import asyncio
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from gateway.session_contract import SessionRef
from tests.gateway.restart_test_helpers import make_restart_runner
from tests.waiting import async_wait_until


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_drain_counts_managed_turns_and_the_timeout_path_stops_them(tmp_path):
    from gateway.session_managed_worker import ManagedWorker
    seen = tmp_path / 'controls'
    child = subprocess.Popen([sys.executable, '-c', 'import sys; open(sys.argv[1], "wb").write(sys.stdin.buffer.readline())',  # noqa: ASYNC220 -- Popen returns immediately; the test drives the child through its handle
                              str(seen)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    worker = ManagedWorker(child)
    worker.writer.start()
    runner, _adapter = make_restart_runner()
    runner.session_authority = SimpleNamespace(sessions={}, _managed_workers={'s': worker})
    try:
        assert runner._active_work_count() == 1
        _snapshot, timed_out = await runner._drain_active_agents(0)
        assert timed_out is True
        runner._interrupt_running_agents('Gateway shutting down')
        await asyncio.to_thread(child.wait, 10)
        assert seen.read_bytes() == b'{"type":"stop"}\n'
    finally:
        await asyncio.to_thread(worker.close)
    assert runner._active_work_count() == 0


@pytest.mark.platforms("linux")
def test_settlement_stops_a_silent_managed_worker_instead_of_waiting_unbounded(monkeypatch):
    """The reviewer's probe: a started managed admission whose child never answers. Settlement sends
    Stop, the turn settles interrupted through its own path, and nothing waits on HELLO_SECONDS."""
    from gateway import run_runtime
    from gateway import session_managed_worker as managed
    original = subprocess.Popen

    def silent_child(args, **kwargs):
        return original([sys.executable, '-c', 'import time\nwhile True: time.sleep(1)'], **kwargs)
    monkeypatch.setattr(managed.subprocess, 'Popen', silent_child)
    ref = SessionRef('profile', 's')
    live = SimpleNamespace(task=None, route='r', event_stream=SimpleNamespace(execution={}))
    authority = SimpleNamespace(profile_id='profile', pending_results={}, waiters={}, sessions={'s': live},
                                check_approval_generation=lambda *a: None, pending_stops={}, adopted={},
                                adopt_agent=lambda session_id, generation, worker: None)
    runner = SimpleNamespace(session_authority=authority)
    authority.runner = runner  # settle also hard-stops in-process turns through the runner
    row = {'admission_id': 'adm', 'principal_id': 'owner', 'generation': 3, 'payload': {'text': 'go'}}

    async def scenario():
        live.task = asyncio.create_task(managed.execute_managed(authority, ref, row, policy=None))
        await async_wait_until(lambda: 's' in getattr(authority, '_managed_workers', {}),
                               what='the managed worker to register')
        async with asyncio.timeout(15):
            await run_runtime.settle_gateway_runtime(runner)
        return live.task

    task = asyncio.run(scenario())
    assert task.done() and not task.cancelled() and task.result() == ''
    assert authority.pending_results['adm']['result']['interrupted'] is True
    assert authority._managed_workers == {}


@pytest.mark.asyncio
async def test_the_timeout_path_cancels_a_cron_turn_running_in_the_gateway(tmp_path, monkeypatch):
    """The timed-out drain stops an in-process cron turn and gives it the shutdown reason."""
    from contextlib import nullcontext
    import json
    from cron import scheduler
    from cron.cancellation import cancel_reason
    from gateway import run, session_cron
    from gateway.session_authority import LiveSession, SessionAuthority, admission_row
    from tests.fixtures.storage_seed import seed_session
    from tests.gateway.fixtures.storage_handles import storage_handle

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_profile_runtime_scope', lambda home: nullcontext())
    db = storage_handle(tmp_path)
    seed_session(db, 's', 'cron')
    runner, _adapter = make_restart_runner()
    authority = SessionAuthority(runner, profile_id='p', instance_id='test', persistence=storage_handle(tmp_path),
                                 epoch=db.runtime.begin_epoch(instance_id='test'))
    authority.sessions['s'] = LiveSession(SimpleNamespace(platform=None, user_id='cron-owner'), 'route')
    runner.session_authority = authority
    started, release, seen = threading.Event(), threading.Event(), {}

    def run_job(job, *, extra_prompt, execution_id, cancel_event):
        started.set()
        while not cancel_event.is_set() and not release.wait(.01):
            pass
        seen['cancelled'] = cancel_event.is_set()
        seen['reason'] = cancel_reason(cancel_event)
        return (False, '', '', 'stopped')
    monkeypatch.setattr(scheduler, 'run_job', run_job)
    with db:
        db.admissions.admit(epoch=authority.epoch, principal_id='cron-owner', session_id='s',
                            request_id='cron:job:fire', payload={'text': ''})
        row = admission_row(db.admissions.claim(epoch=authority.epoch, session_id='s'))
        policy = SimpleNamespace(request_json=json.dumps({
            'extra_prompt': None, 'request_id': 'cron:job:fire', 'cron_job': {'id': 'job'}}))
        turn = asyncio.create_task(session_cron.execute(authority, SessionRef('p', 's'), row, policy))
        try:
            assert await asyncio.to_thread(started.wait, 10)
            runner._interrupt_running_agents('Gateway shutting down')
            await asyncio.wait([turn], timeout=5)
            assert turn.done(), 'the cron turn never heard the stop'
        finally:
            release.set()
            await asyncio.wait([turn], timeout=10)
        assert isinstance(turn.exception(), RuntimeError)
    assert seen == {'cancelled': True, 'reason': 'Gateway shutting down'}
