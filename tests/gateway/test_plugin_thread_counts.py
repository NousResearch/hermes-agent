"""A read on a Discord route counts children, not batches, even after the turn ends."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import threading

import pytest

from tests.gateway.test_authority_lane_moves_on import _app_turn, _gateway
from tests.waiting import async_wait_until


@pytest.mark.asyncio
async def test_authorized_thread_counts_follow_individual_workers_and_lingering_process(monkeypatch, tmp_path):
    from agent.subagents.child_run import _register_child
    from agent.subagents.registry import _unregister_subagent
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
    from terminal_backends.process_registry import process_registry

    _runner, adapter, authority, _, _, ran, gates = await _gateway(monkeypatch)
    source = adapter.build_source(chat_id='42', thread_id='101', chat_type='channel', user_id='42')
    ref = authority.register(source)
    route = authority.sessions[ref.session_id].route
    ctx = PluginContext(PluginManifest('thread-counts'), PluginManager())
    read = ctx.session_activity_counts
    assert read(session_key=route) == {'main': 0, 'workers': 0, 'processes': 0}
    denied = authority.register(adapter.build_source(chat_id='denied', chat_type='dm', user_id='99'))
    assert read(session_key=authority.sessions[denied.session_id].route) is None
    assert read(session_key='unknown') is None
    sibling = authority.register(adapter.build_source(chat_id='42', thread_id='102', chat_type='channel', user_id='42'))
    sibling_key = authority.sessions[sibling.session_id].route
    assert route != sibling_key
    foreign = PluginContext(ctx.manifest, PluginManager(str(tmp_path / 'other-profile')))
    assert foreign.session_activity_counts(session_key=route) is None

    class Agent:
        pass

    parent = Agent()
    parent.session_id = ref.session_id
    parent.persistence = authority.persistence
    ready = [threading.Event(), threading.Event()]
    release = [threading.Event(), threading.Event()]

    def worker(index):
        child = Agent()
        child._session_db = parent.persistence
        child._subagent_id = f'sa-count-{index}'
        child._delegation_id = 'one-batch'
        _register_child(child, parent, 'count', owner_session_id=None, owner_transport=None, owner_session_record=None)
        try:
            ready[index].set()
            assert release[index].wait(30)
        finally:
            _unregister_subagent(child._subagent_id, agent=child)

    gates['main'] = asyncio.Event()
    turn = asyncio.create_task(_app_turn(authority, ref, 'main'))
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(worker, i) for i in range(2)]
        proc = await asyncio.to_thread(subprocess.Popen, [sys.executable, '-c', 'import sys; sys.stdin.buffer.read(1)'],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            job = process_registry.adopt_local(proc, command='count fixture', cwd=str(tmp_path), task_id=ref.session_id,
                                               owner_task_id=ref.session_id, session_key=route)
            await async_wait_until(lambda: ran and all(e.is_set() for e in ready), timeout=10, what='turn and children')
            assert read(session_key=route) == {'main': 1, 'workers': 2, 'processes': 1}
            assert read(session_key=sibling_key) == {'main': 0, 'workers': 0, 'processes': 0}
            release[0].set()
            jobs[0].result(timeout=5)
            gates['main'].set()
            await turn
            assert read(session_key=route) == {'main': 0, 'workers': 1, 'processes': 1}
            release[1].set()
            jobs[1].result(timeout=5)
            assert read(session_key=route) == {'main': 0, 'workers': 0, 'processes': 1}
            proc.stdin.close()
            await async_wait_until(lambda: job.exited, timeout=5, what='process exit')
            assert read(session_key=route) == {'main': 0, 'workers': 0, 'processes': 0}
        finally:
            for gate in release:
                gate.set()
            gates['main'].set()
            if not proc.stdin.closed:
                proc.stdin.close()
            proc.wait(timeout=5)
            await asyncio.wait_for(turn, timeout=10)
