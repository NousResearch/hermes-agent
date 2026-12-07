"""Messaging /stop preserves a stopped process's result without waking its session."""

import asyncio
import json
import shlex
import sys
import threading
import time
from concurrent.futures import Future

import pytest
import pytest_asyncio

from gateway import run as gateway_run
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from gateway.session_results import execution_result

from persistence_assembly import close_stores_under
from plugins.platforms.discord.adapter import DiscordAdapter
from terminal_backends import process_registry as registry_module
from tools import process_manage_tool
from tests.waiting import async_wait_until


@pytest_asyncio.fixture
async def messaging(monkeypatch):
    monkeypatch.setenv('DISCORD_ALLOWED_USERS', '42')
    registry = registry_module.ProcessRegistry()
    monkeypatch.setattr(registry_module, 'process_registry', registry)
    monkeypatch.setattr(process_manage_tool, 'process_registry', registry)
    # The fixture owns the child PID; do not launch a systemd user unit.
    monkeypatch.setattr(registry_module, '_is_supervised_gateway_process', lambda: False)
    runner = GatewayRunner(GatewayConfig())
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token='fixture-token', typing_indicator=False))
    runner.adapters = {Platform.DISCORD: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='process-stop')
    runner._wire_adapter_handlers(adapter)
    replies, turns = [], []

    async def send(chat_id, content, **kwargs):
        replies.append(content)
        return SendResult(success=True, message_id=str(len(replies)))

    async def turn(event, source, quick_key, run_generation):
        turns.append(event.text)
        if (captured := execution_result.get()) is not None:
            captured['result'] = {'final_response': 'fixture reply', 'messages': []}
        return 'fixture reply'

    source = adapter.build_source(chat_id='42', chat_type='dm', user_id='42')
    key = runner._session_key_for_source(source)

    def rows():
        sid = runner.session_store.peek_session_id(key)
        return authority.persistence.admissions.list(session_id=authority.logical_owner(sid), pending_only=False) if sid else []

    async def inbound(text, mid):
        event = MessageEvent(text=text, source=source, message_id=mid)
        await adapter.handle_message(event)
        return event

    monkeypatch.setattr(adapter, 'send', send)
    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
    try:
        await inbound('start the job', 'start')
        await async_wait_until(lambda: any(r.request_id == 'start' and r.status == 'terminal' for r in rows()),
                               timeout=15, what='initial human turn')
        entry = runner.session_store.lookup_by_session_key(key)
        yield runner, registry, entry, inbound, rows, replies, turns
    finally:
        await runner._cancel_process_completion_batch_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


def _spawn(registry, entry, tmp_path, *, block=True, label='fixture output', child=False, on_term=None):
    script = '' if on_term is None else (
        'import signal, sys; '
        f'signal.signal(signal.SIGTERM, lambda *_: sys.exit({on_term})); '
    )
    script += f'print({label!r}, flush=True)'
    if block:
        script += '; import threading; threading.Event().wait(40)'
    command = 'exec ' + shlex.join([sys.executable, '-c', script])
    owner = 'sa-fixture' if child else entry.session_id
    key = 'agent:child:local:dm:child' if child else entry.session_key
    session = registry.spawn_local(command, cwd=str(tmp_path), task_id=owner, session_key=key)
    session.notify_on_complete = True
    if child:
        assert registry.transfer_ownership(session.id, from_owner=owner, to_owner=entry.session_id,
                                           to_task_id=entry.session_id, to_session_key=entry.session_id) is session
    return session


def _watcher(entry, session, *, notify=True):
    return {'session_id': session.id, 'session_key': entry.session_key, 'check_interval': 0,
            'parent_session_id': entry.session_id, 'platform': 'discord', 'chat_type': 'dm',
            'chat_id': '42', 'user_id': '42', 'notify_on_complete': notify}


@pytest.mark.asyncio
@pytest.mark.platforms('posix')
@pytest.mark.parametrize('mode, notify, child', [('concise', True, False), ('off', True, True),
                                                ('concise', False, False), ('error', False, False)])
async def test_stop_silences_completion_even_when_reader_finishes_first(
    messaging, monkeypatch, tmp_path, mode, notify, child,
):
    runner, registry, entry, inbound, rows, replies, turns = messaging
    monkeypatch.setattr(gateway_run, '_hermes_home', tmp_path)
    (tmp_path / 'config.yaml').write_text(
        f'display:\n  background_process_notifications: "{mode}"\n', encoding='utf-8',
    )
    assert runner._load_background_notifications_mode() == mode
    session = _spawn(registry, entry, tmp_path, child=child)
    stopped, release_stop, signal_returned = threading.Event(), threading.Event(), threading.Event()
    terminate = registry._terminate_host_pid

    def hold_after_signal(pid, start):
        terminate(pid, start)
        stopped.set()
        release_stop.wait(20)
        signal_returned.set()

    monkeypatch.setattr(registry, '_terminate_host_pid', hold_after_signal)
    real_get = registry.get
    polled = asyncio.Event()
    loop = asyncio.get_running_loop()

    def observe_poll(session_id):
        result = real_get(session_id)
        if session_id == session.id and result is session and session.exited:
            loop.call_soon_threadsafe(polled.set)
        return result

    command = None
    watcher = None

    try:
        await async_wait_until(lambda: 'fixture output' in session.output_buffer, timeout=10,
                               what='background process output before stop')
        command = asyncio.create_task(inbound('/stop', 'stop'))
        assert await asyncio.to_thread(stopped.wait, 10), 'the native stop did not signal the child'
        assert await asyncio.to_thread(session._completion_event.wait, 10), 'the reader did not settle the exit'
        assert not signal_returned.is_set() and session.exit_code == -15
        monkeypatch.setattr(registry, 'get', observe_poll)
        watcher = asyncio.create_task(runner._run_process_watcher(_watcher(entry, session, notify=notify)))
        await asyncio.wait_for(polled.wait(), 10)
        # A healthy watcher may wait for the stop decision; on unfixed code it offers a batch.
        # Keep the stop in flight through that first poll, not through an arbitrary sleep.
    finally:
        release_stop.set()
        if command is not None:
            await asyncio.wait_for(command, 10)
            await async_wait_until(lambda: session.termination_source == 'gateway.stop', timeout=10,
                                   what='stop sweep committed the result')
        elif not session.exited:
            await asyncio.to_thread(registry.kill_process, session.id)
        if watcher is not None:
            await asyncio.wait_for(watcher, 10)
    await async_wait_until(lambda: any('background process' in text.lower() for text in replies),
                           timeout=10, what='native stop reply')
    assert [row.request_id for row in rows()] == ['start'], 'the stopped process admitted an automatic turn'
    assert turns == ['start the job']
    assert not any('Background task failed' in text or 'Ask me to rerun it' in text for text in replies), replies
    assert session in registry.unread_completions_owned_by(entry.session_id)
    poll = json.loads(process_manage_tool._handle_process({'action': 'poll', 'session_id': session.id},
                                                          task_id=entry.session_id))
    assert poll['exit_code'] == -15
    log = json.loads(process_manage_tool._handle_process({'action': 'log', 'session_id': session.id},
                                                         task_id=entry.session_id))
    assert 'fixture output' in log['output']
    wait = json.loads(process_manage_tool._handle_process({'action': 'wait', 'session_id': session.id},
                                                          task_id=entry.session_id))
    assert wait['exit_code'] == -15
    await inbound('inspect the stopped job', 'next')
    await async_wait_until(lambda: any(r.request_id == 'next' and r.status == 'terminal' for r in rows()),
                           timeout=15, what='new human turn after stop')
    assert turns == ['start the job', 'inspect the stopped job']


@pytest.mark.asyncio
@pytest.mark.platforms('posix')
async def test_stop_drops_only_its_queued_watch_and_heartbeat(messaging, tmp_path):
    runner, registry, entry, inbound, rows, _replies, _turns = messaging
    session = _spawn(registry, entry, tmp_path)
    session.watcher_platform, session.watcher_chat_id, session.watcher_user_id = 'discord', '42', '42'
    session.parent_session_id = entry.session_id
    try:
        await async_wait_until(lambda: 'fixture output' in session.output_buffer, timeout=10,
                               what='background process output')
        session.watch_patterns = ['fixture output']
        registry._check_watch_patterns(session, session.output_buffer)
        session.heartbeat_seconds = 60
        registry._emit_heartbeat(session, time.time())
        assert registry.completion_queue.qsize() == 2
        await inbound('/stop', 'stop')
        await async_wait_until(lambda: session.termination_source == 'gateway.stop', timeout=10,
                               what='stop sweep committed the result')
        await runner._drain_watch_notifications(registry.completion_queue)
        assert registry.completion_queue.empty(), 'stopped process events must not be requeued'
        assert [row.request_id for row in rows()] == ['start'], 'a stopped process watch or heartbeat woke the chat'
    finally:
        if not session.exited:
            await asyncio.to_thread(registry.kill_process, session.id)


@pytest.mark.asyncio
@pytest.mark.platforms('posix')
async def test_stop_does_not_remove_a_normal_completion_from_the_same_batch(messaging, tmp_path):
    runner, registry, entry, inbound, rows, _replies, turns = messaging
    stopped = _spawn(registry, entry, tmp_path, label='stopped job output')
    sibling = _spawn(registry, entry, tmp_path, block=False, label='normal job output')
    try:
        assert await asyncio.to_thread(sibling._completion_event.wait, 10)
        assert sibling.exit_code == 0
        await inbound('/stop', 'stop')
        await async_wait_until(lambda: stopped.termination_source == 'gateway.stop', timeout=10,
                               what='stop sweep committed the result')
        # Feed the flush both notices as if staged just before stop settled. Starting the stopped
        # watcher's poll after /stop would bypass the batch filter and miss a leaking sibling.
        queued = [runner._build_process_completion_event(_watcher(entry, s), s, s.id) for s in (sibling, stopped)]
        futures = [asyncio.get_running_loop().create_future() for _ in queued]
        key = ('fixture-batch',)
        runner._completion_notification_batches[key] = [
            (s.output_buffer, e, f) for s, e, f in zip((sibling, stopped), queued, futures)
        ]
        await runner._flush_process_completion_batch(key)
        assert [f.result() for f in futures] == [True, None]
        await async_wait_until(lambda: len(turns) >= 2, timeout=10, what='normal completion turn')
        assert len(turns) == 2 and 'normal job output' in turns[-1]
        assert 'stopped job output' not in turns[-1]
        automatic = [row for row in rows() if row.principal_id.startswith('automation:')]
        assert len(automatic) == 1 and sibling.id in automatic[0].request_id
        assert stopped.id not in str(automatic[0].payload)
    finally:
        if not stopped.exited:
            await asyncio.to_thread(registry.kill_process, stopped.id)


@pytest.mark.asyncio
@pytest.mark.platforms('posix')
async def test_explicit_kill_does_not_take_over_a_chat_stop_in_flight(messaging, monkeypatch, tmp_path):
    runner, registry, entry, inbound, rows, replies, _turns = messaging
    session = _spawn(registry, entry, tmp_path)
    terminate = registry._terminate_host_pid
    signalled, release = threading.Event(), threading.Event()
    explicit = command = None
    decided = threading.Event()

    def hold_first_signal(pid, start):
        terminate(pid, start)
        signalled.set()
        assert release.wait(20)

    try:
        await async_wait_until(lambda: 'fixture output' in session.output_buffer, timeout=10,
                               what='background process ready')
        monkeypatch.setattr(registry, '_terminate_host_pid', hold_first_signal)
        command = asyncio.create_task(inbound('/stop', 'stop'))
        assert await asyncio.to_thread(signalled.wait, 10)
        assert await asyncio.to_thread(session._completion_event.wait, 10)
        pending = registry.chat_stop_status(session.id, session=session)
        assert isinstance(pending, Future)
        result = pending.result

        def observe_wait(*args, **kwargs):
            decided.set()
            return result(*args, **kwargs)

        monkeypatch.setattr(pending, 'result', observe_wait)

        def kill_explicitly():
            try:
                return registry.kill_process(session.id)
            finally:
                decided.set()

        explicit = asyncio.create_task(asyncio.to_thread(kill_explicitly))
        assert await asyncio.to_thread(decided.wait, 10)
        release.set()
        result = await asyncio.wait_for(explicit, 10)
        assert result['status'] == 'already_exited'
        assert result['termination_source'] == 'gateway.stop'
        await asyncio.wait_for(runner._run_process_watcher(_watcher(entry, session)), 10)
        assert [row.request_id for row in rows()] == ['start']
        await async_wait_until(lambda: any('background process' in text.lower() for text in replies),
                               timeout=10, what='native stop reply')
    finally:
        release.set()
        if explicit is not None:
            await asyncio.wait_for(explicit, 10)
        if command is not None:
            await asyncio.wait_for(command, 10)
        if not session.exited:
            await asyncio.to_thread(registry.kill_process, session.id)


@pytest.mark.asyncio
@pytest.mark.platforms('posix')
async def test_incomplete_stop_leaves_the_later_completion_eligible(messaging, monkeypatch, tmp_path):
    runner, registry, entry, inbound, rows, replies, turns = messaging
    session = _spawn(registry, entry, tmp_path)
    try:
        await async_wait_until(lambda: 'fixture output' in session.output_buffer, timeout=10,
                               what='background process output')
        # A separation at the OS seam: no signal lands and the native verifier reports a survivor.
        with monkeypatch.context() as failed:
            failed.setattr(registry, '_terminate_host_pid', lambda *_: None)
            failed.setattr(registry, '_post_kill_survivors', lambda s: [s.pid])
            before = len(replies)
            await inbound('/stop', 'stop')
            await async_wait_until(lambda: len(replies) > before, timeout=10, what='incomplete stop reply')
        assert not session.exited and not session.termination_source
        # A real, separately observed signal is not a successful messaging /stop.
        session.process.terminate()
        assert await asyncio.to_thread(session._completion_event.wait, 10)
        await runner._run_process_watcher(_watcher(entry, session))
        await async_wait_until(lambda: len(turns) >= 2, timeout=10, what='ordinary later completion turn')
        assert len(turns) == 2 and 'fixture output' in turns[-1]
        assert sum(row.principal_id.startswith('automation:') for row in rows()) == 1
    finally:
        if not session.exited:
            await asyncio.to_thread(registry.kill_process, session.id)


@pytest.mark.asyncio
@pytest.mark.parametrize('returncode', [0, 1])
async def test_remote_stop_racing_backend_loss(messaging, returncode):
    runner, registry, entry, inbound, rows, replies, turns = messaging

    class Backend:
        def execute(self, command, **kwargs):
            # The poller loses contact while the signal request is outstanding.
            registry._finish_exited(session, -1, reason='lost', source='backend_lost')
            return {'output': '', 'returncode': returncode}

    session = registry_module.ProcessSession(
        id='proc_remote', command='job', pid_scope='sandbox', pid=4242, env_ref=Backend(),
        task_id=entry.session_id, parent_session_id=entry.session_id, session_key=entry.session_key,
        started_at=time.time(), notify_on_complete=True,
    )
    session.append_output('remote output')
    registry._running[session.id] = session
    before = len(replies)
    await inbound('/stop', 'stop')
    await async_wait_until(lambda: len(replies) > before, timeout=10, what='stop reply')
    assert session.exited and session.exit_code == -1
    assert any('background process' in text.lower() for text in replies[before:]) == (returncode == 0)
    await runner._run_process_watcher(_watcher(entry, session))
    if returncode == 0:
        assert [row.request_id for row in rows()] == ['start']
        assert session.termination_source == 'gateway.stop'
    else:
        assert session.termination_source == 'backend_lost'
        await async_wait_until(lambda: len(turns) == 2, timeout=10, what='real loss notice')
        assert 'remote output' in turns[-1]


@pytest.mark.asyncio
@pytest.mark.platforms('posix')
@pytest.mark.parametrize('forget_result, compressed', [(False, False), (True, False), (True, True)])
async def test_stop_withdraws_process_ticks_already_queued_for_a_turn(
    messaging, monkeypatch, tmp_path, forget_result, compressed,
):
    runner, registry, entry, inbound, rows, replies, turns = messaging
    if compressed:
        from tests.fixtures.storage_seed import seed_session
        store = runner.session_authority.persistence
        root = entry.session_id
        store.sessions.end(root, 'compression')
        tip = seed_session(store, 'compressed', 'discord', parent_session_id=root)
        assert runner.session_store.adopt_compression_child(entry.session_key, root, tip)
        entry = runner.session_store.lookup_by_session_key(entry.session_key)
        assert entry.session_id == tip and runner.session_authority.logical_owner(tip) == root
    held = True

    async def classic_turn_holds(_route):
        return held

    monkeypatch.setattr(runner.session_authority, '_classic_turn_holds', classic_turn_holds)
    session = _spawn(registry, entry, tmp_path)
    try:
        await async_wait_until(lambda: 'fixture output' in session.output_buffer, timeout=10,
                               what='output available for the heartbeat')
        session.parent_session_id = entry.session_id
        session.watcher_platform, session.watcher_chat_id, session.watcher_user_id = 'discord', '42', '42'
        session.watch_patterns, session.heartbeat_seconds = ['fixture output'], 60
        registry._check_watch_patterns(session, session.output_buffer)
        registry._emit_heartbeat(session, time.time())
        await runner._drain_watch_notifications(registry.completion_queue)
        queued = [r for r in rows() if r.status == 'queued']
        assert {json.loads(r.request_id)[0] for r in queued} == {'watch_match', 'heartbeat'}
        await inbound('/stop', 'stop')
        await async_wait_until(lambda: any('background process' in text.lower() for text in replies),
                               timeout=10, what='native stop reply')
        if forget_result:
            # Durable FIFO and process receipt remain; only the ephemeral registry was lost.
            with registry._lock:
                assert registry._finished.pop(session.id) is session
        await inbound('a new human turn', 'next')
        held = False
        await async_wait_until(lambda: any(r.request_id == 'next' and r.status == 'terminal' for r in rows()),
                               timeout=10, what='human turn after held automation')
        assert turns == ['start the job', 'a new human turn']
        settled = {r.request_id: r for r in rows()}
        assert all(settled[r.request_id].outcome == 'cancelled' for r in queued)
    finally:
        if not session.exited:
            await asyncio.to_thread(registry.kill_process, session.id)


@pytest.mark.asyncio
@pytest.mark.platforms('posix')
async def test_stop_during_queue_claim_does_not_start_the_heartbeat(messaging, monkeypatch, tmp_path):
    runner, registry, entry, inbound, rows, replies, turns = messaging
    session = _spawn(registry, entry, tmp_path)
    store = runner.session_authority.persistence.admissions
    claim = type(store).claim
    holding, release = threading.Event(), threading.Event()

    def hold_first_claim(self, **kwargs):
        if self is store and not holding.is_set():
            holding.set()
            assert release.wait(20)
        return claim(self, **kwargs)

    try:
        await async_wait_until(lambda: 'fixture output' in session.output_buffer, timeout=10,
                               what='output available for the heartbeat')
        session.parent_session_id = entry.session_id
        session.watcher_platform, session.watcher_chat_id, session.watcher_user_id = 'discord', '42', '42'
        session.heartbeat_seconds = 60
        monkeypatch.setattr(type(store), 'claim', hold_first_claim)
        registry._emit_heartbeat(session, time.time())
        await runner._drain_watch_notifications(registry.completion_queue)
        assert await asyncio.to_thread(holding.wait, 10), 'the queued heartbeat did not attempt to claim'
        await inbound('/stop', 'stop')
        await async_wait_until(lambda: any('background process' in text.lower() for text in replies),
                               timeout=15, what='native stop reply during the claim')
        release.set()
        await async_wait_until(lambda: all(r.status == 'terminal' for r in rows()),
                               timeout=10, what='heartbeat settled')
        assert turns == ['start the job']
        assert any(r.outcome == 'cancelled' and 'heartbeat' in r.request_id for r in rows())
    finally:
        release.set()
        if not session.exited:
            await asyncio.to_thread(registry.kill_process, session.id)


@pytest.mark.asyncio
@pytest.mark.platforms('posix')
async def test_stop_after_the_final_queue_check_does_not_stamp_the_heartbeat(messaging, monkeypatch, tmp_path):
    from gateway.stop_processes import _kill

    runner, registry, entry, _inbound, rows, _replies, turns = messaging
    session = _spawn(registry, entry, tmp_path)
    authority = runner.session_authority
    stamp = authority._stamp_claim
    stopped = []

    def stop_before_stamp(ref, live, row):
        if row and 'heartbeat' in row['request_id'] and not stopped:
            # Run the same termination worker here: the drain was descheduled
            # immediately before its native start stamp, after claiming the row.
            stopped.append(_kill(frozenset({session.id})))
        return stamp(ref, live, row)

    try:
        await async_wait_until(lambda: 'fixture output' in session.output_buffer, timeout=10,
                               what='output available for the heartbeat')
        session.parent_session_id = entry.session_id
        session.watcher_platform, session.watcher_chat_id, session.watcher_user_id = 'discord', '42', '42'
        session.heartbeat_seconds = 60
        monkeypatch.setattr(authority, '_stamp_claim', stop_before_stamp)
        registry._emit_heartbeat(session, time.time())
        await runner._drain_watch_notifications(registry.completion_queue)
        await async_wait_until(lambda: stopped and all(r.status == 'terminal' for r in rows()),
                               timeout=15, what='heartbeat settled after the stop before stamp')
        assert stopped == [1]
        assert turns == ['start the job']
        assert any(r.outcome == 'cancelled' and 'heartbeat' in r.request_id for r in rows())
    finally:
        if not session.exited:
            await asyncio.to_thread(registry.kill_process, session.id)


@pytest.mark.asyncio
@pytest.mark.platforms('posix')
async def test_stop_keeps_the_exit_code_collected_during_termination(messaging, monkeypatch, tmp_path):
    _runner, registry, entry, inbound, _rows, replies, _turns = messaging
    session = _spawn(registry, entry, tmp_path, on_term=7)
    terminate = registry._terminate_host_pid

    def collect_before_return(pid, start):
        terminate(pid, start)
        assert session._completion_event.wait(10)
        assert session.exit_code == 7

    try:
        await async_wait_until(lambda: 'fixture output' in session.output_buffer, timeout=10,
                               what='SIGTERM handler ready')
        with monkeypatch.context() as signals:
            signals.setattr(registry, '_terminate_host_pid', collect_before_return)
            await inbound('/stop', 'stop')
            await async_wait_until(lambda: any('background process' in text.lower() for text in replies),
                                   timeout=12, what='native stop reply')
        result = json.loads(process_manage_tool._handle_process(
            {'action': 'poll', 'session_id': session.id}, task_id=entry.session_id))
        assert result['exit_code'] == 7
    finally:
        if not session.exited:
            await asyncio.to_thread(registry.kill_process, session.id)


@pytest.mark.asyncio
@pytest.mark.platforms('posix')
async def test_explicit_process_kill_still_consumes_its_output(messaging, tmp_path):
    runner, registry, entry, _inbound, rows, replies, _turns = messaging
    session = _spawn(registry, entry, tmp_path)
    try:
        await async_wait_until(lambda: 'fixture output' in session.output_buffer, timeout=10,
                               what='output to consume in the explicit kill receipt')
        result = json.loads(await asyncio.to_thread(
            process_manage_tool._handle_process, {'action': 'kill', 'session_id': session.id},
            task_id=entry.session_id))
        assert result['status'] == 'killed' and result['termination_source'] == 'process.kill'
        assert 'fixture output' in result['output']
        assert await asyncio.to_thread(session._completion_event.wait, 10)
        await runner._run_process_watcher(_watcher(entry, session))
        assert session not in registry.unread_completions_owned_by(entry.session_id)
        assert [r.request_id for r in rows()] == ['start'] and replies == ['fixture reply']
    finally:
        if not session.exited:
            await asyncio.to_thread(registry.kill_process, session.id)
