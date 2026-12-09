"""A result read after admission must not start a second turn when the durable FIFO drains."""
import asyncio
from dataclasses import replace

import pytest

from gateway.session_contract import SessionRef
from gateway.session_results import execution_result
from persistence_assembly import close_stores_under
from terminal_backends import process_registry as processes
from tests.gateway.test_completion_fold import _discord_session
from tests.gateway.test_session_end_delegations import _local
from tests.gateway.test_unviewed_completion_notes import _human


async def _busy_session(tmp_path, monkeypatch, surface):
    if surface == 'native':
        authority, human, _complete, _queued = await _discord_session(tmp_path, monkeypatch)
        runner = authority.runner
        ref = SessionRef(authority.profile_id, next(iter(authority.sessions)))
    else:
        runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
        authority.sessions[ref.session_id].subscribers['viewer'] = actor

        async def human(text):
            _human(authority, ref, text, text)
        await human('running turn')
    registry = processes.ProcessRegistry()
    monkeypatch.setattr(processes, 'process_registry', registry)
    runner._completion_notification_batch_window = 0
    started, release = asyncio.Event(), asyncio.Event()
    seen = []

    async def handle(event):
        seen.append(event)
        if event.text == 'running turn':
            started.set()
            await release.wait()
        execution_result.get()['result'] = {'final_response': '', 'messages': []}
    monkeypatch.setattr(runner, '_handle_message', handle)
    drain = asyncio.create_task(authority._drain(ref))
    await asyncio.wait_for(started.wait(), 10)
    live = authority.sessions[ref.session_id]
    target = runner.session_store.lookup_by_session_key(live.route).session_id

    async def complete(name, exit_code=0):
        session = processes.ProcessSession(id=name, command='make test', session_key=live.route,
            parent_session_id=target, started_at=1700000000.0, exited=True, exit_code=exit_code,
            output_buffer='progress\nfinished\n')
        registry._finished[name] = session
        source = live.source
        watcher = {'session_key': live.route, 'parent_session_id': target, 'platform': source.platform.value,
                   'chat_id': source.chat_id, 'chat_type': source.chat_type, 'user_id': source.user_id}
        event = runner._build_process_completion_event(watcher, session, name)
        assert await runner._enqueue_process_completion_notification(f'[finished] {name}', event) is True
        return session
    return runner, authority, ref, registry, human, complete, seen, release, drain


async def _finish(authority, release, drain):
    release.set()
    try:
        await asyncio.wait_for(drain, 15)
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('surface', ['local', 'native'])
@pytest.mark.parametrize('read', ['wait', 'log', 'log_prefix', 'poll', 'unread'])
@pytest.mark.parametrize('exit_code', [0, 1])
async def test_read_after_admission_skips_only_consumed_completions(tmp_path, monkeypatch, surface, read, exit_code):
    _runner, authority, ref, registry, human, complete, seen, release, drain = await _busy_session(
        tmp_path, monkeypatch, surface)
    try:
        session = await complete('proc_result', exit_code)
        rows = authority.persistence.admissions.list(session_id=ref.session_id)
        assert [row.status for row in rows] == ['started', 'queued']
        readers = {
            'wait': lambda: registry.wait(session.id, timeout=1),
            'log': lambda: registry.read_log(session.id),
            'log_prefix': lambda: registry.read_log(session.id, offset=0, limit=1),
            'poll': lambda: registry.poll(session.id),
            'unread': lambda: None,
        }
        readers[read]()
        assert registry.is_completion_consumed(session.id) is (read in ('wait', 'log'))
        await human('next human question')
        release.set()
        await asyncio.wait_for(drain, 15)
        assert [e.text for e in seen if not e.internal] == ['running turn', 'next human question']
        assert len([e for e in seen if e.internal]) == (0 if read in ('wait', 'log') else 1)
        rows = authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
        assert all(row.status == 'terminal' and row.outcome == 'completed' for row in rows)
    finally:
        await _finish(authority, release, drain)


@pytest.mark.asyncio
@pytest.mark.parametrize('surface', ['local', 'native'])
@pytest.mark.parametrize('case', ['full_batch', 'partial_batch', 'new_incarnation', 'foreign_route',
                                   'missing_process', 'running_process', 'registry_error'])
async def test_consumption_requires_every_original_process_and_preserves_next_input(tmp_path, monkeypatch, surface, case):
    _runner, authority, ref, registry, human, complete, seen, release, drain = await _busy_session(
        tmp_path, monkeypatch, surface)
    try:
        first = await complete('proc_a')
        second = await complete('proc_b')
        registry.read_log(first.id)
        if case != 'partial_batch':
            registry.read_log(second.id)
        def unavailable(_process_id):
            raise RuntimeError('registry unavailable')

        mutations = {
            'new_incarnation': lambda: registry._finished.update({first.id: replace(first, started_at=first.started_at + 1)}),
            'foreign_route': lambda: registry._finished.update({first.id: replace(first, session_key='agent:other:local:other')}),
            'running_process': lambda: registry._finished.update({first.id: replace(first, exited=False)}),
            # A restart/eviction leaves no proof for that incarnation.
            'missing_process': lambda: registry._finished.pop(first.id),
            'registry_error': lambda: monkeypatch.setattr(registry, 'get', unavailable),
        }
        if case in mutations:
            mutations[case]()
        await human('human after batch')
        release.set()
        await asyncio.wait_for(drain, 15)
        assert [e.text for e in seen if not e.internal] == ['running turn', 'human after batch']
        completions = [e for e in seen if e.internal]
        assert len(completions) == (0 if case == 'full_batch' else 1)
        if completions:
            assert 'proc_a' in completions[0].text and 'proc_b' in completions[0].text
        rows = authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
        assert all(row.status == 'terminal' for row in rows)
        assert rows[-1].outcome == 'completed'
    finally:
        await _finish(authority, release, drain)
