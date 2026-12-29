"""A resume that asks ``omit_messages`` (Desktop, which pages the transcript over REST) gets no transcript rows,
so opening a long compressed chat no longer reads its whole compression lineage; a resume without it still
gets the full display history, and both report the same todo plan.

Real store, authority, local session, compaction verb and ``AuthorityConnection.resume``; the runner is a
stand-in with no cached agent, and the resume ``info`` block is stubbed out.
"""
import json
from types import SimpleNamespace

import pytest

from agent.compaction.context_compressor import SUMMARY_PREFIX
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from tests.fixtures.storage_read import session_row, transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.waiting import async_wait_until

pytestmark = pytest.mark.usefixtures("authority_cwd_in_tmp")  # symbolic profile ids are relative homes

TODOS = {'todos': [{'id': '1', 'content': 'ship it', 'status': 'in_progress'}]}


async def _local_session(tmp_path, monkeypatch):
    from gateway import run, session_local
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    monkeypatch.setattr(run, '_load_gateway_config', lambda *_path: {})
    monkeypatch.setattr(session_local, 'local_session_info', lambda *a: {})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda *a, **k: None, _evict_cached_agent=lambda *a, **k: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id='fixture', instance_id='first')
    actor = SessionActor('owner', 'fixture', frozenset({'session:create', 'session:read', 'session:control'}), 'sock')
    ref = session_local.create_local_session(authority, actor, dict(
        request_id='resume', source='gui', cwd=str(tmp_path), model='frozen', toolsets=[]))
    return authority, actor, ref, authority.persistence.bindings.receipt(ref.session_id).entry['session_id']


async def _resume(authority, actor, ref, **params):
    from gateway.session_controls import AuthorityConnection
    conn = AuthorityConnection(authority, object(), {'user_id': 'owner'})
    conn.actor = actor
    authority.events[actor.transport_id] = object()
    return await conn.resume(ref, {'session_id': ref.session_id, **params})


def _seed_compacted(db, physical):
    for n in range(3):
        seed_messages(db, physical, {'role': 'user', 'content': f'OLD_Q{n}'},
                      {'role': 'assistant', 'content': f'OLD_A{n}'})
    seed_messages(db, physical, {'role': 'assistant', 'content': None, 'tool_calls': [
        {'id': 'todo-1', 'type': 'function', 'function': {'name': 'todo', 'arguments': '{}'}}]})
    seed_messages(db, physical, {'role': 'tool', 'content': json.dumps(TODOS), 'tool_name': 'todo',
                                 'tool_call_id': 'todo-1'})
    seed_messages(db, physical, {'role': 'user', 'content': 'TAIL_Q'}, {'role': 'assistant', 'content': 'TAIL_A'})
    db.messages.compact(physical, [NewMessage.from_live(m) for m in [
        {'role': 'user', 'content': SUMMARY_PREFIX + '\nsummary'}, {'role': 'user', 'content': 'TAIL_Q'},
        {'role': 'assistant', 'content': 'TAIL_A'}]], carried_tail_count=2)


@pytest.mark.asyncio
async def test_omit_messages_resume_reads_no_transcript(tmp_path, monkeypatch):
    authority, actor, ref, physical = await _local_session(tmp_path, monkeypatch)
    _seed_compacted(authority.persistence, physical)
    full = await _resume(authority, actor, ref)
    assert any(row.get('archived') for row in full['messages'])  # the default resume still shows archived turns
    from gateway import session_local_recovery

    def lineage_read(*_args):
        raise AssertionError('an omit_messages resume read the transcript lineage')
    # The reply alone cannot tell a skipped read from one whose rows were discarded afterwards.
    monkeypatch.setattr(session_local_recovery, 'display_rows', lineage_read)
    omitted = await _resume(authority, actor, ref, omit_messages=True)
    assert omitted['messages'] == [] and omitted['messages_omitted'] is True
    assert omitted['message_count'] == session_row(authority.persistence, physical)['message_count']
    # Both paths report the same plan: the omitted one reads it from the store's bounded todo lookup.
    assert omitted['todo_state'] == full['todo_state'] and omitted['todo_state']


@pytest.mark.asyncio
async def test_omitted_resume_keeps_an_undone_plan_gone_after_a_rotated_compression(tmp_path, monkeypatch):
    """The rewind removes the child's copy of the Todo turn; the parent's copy must not restore its plan."""
    from gateway.session_mutations import mutate_session
    authority, actor, ref, physical = await _local_session(tmp_path, monkeypatch)
    db = authority.persistence
    call = {'id': 'todo-1', 'type': 'function', 'function': {'name': 'todo', 'arguments': '{}'}}
    tail = [{'role': 'user', 'content': 'TAIL_Q'}, {'role': 'assistant', 'content': None, 'tool_calls': [call]},
            {'role': 'tool', 'content': json.dumps(TODOS), 'tool_name': 'todo', 'tool_call_id': 'todo-1'},
            {'role': 'assistant', 'content': 'TAIL_A'}]
    seed_messages(db, physical, {'role': 'user', 'content': 'OLD_Q'}, {'role': 'assistant', 'content': 'OLD_A'}, *tail)
    assert db.coordination.try_acquire_compression_lock(session_id=physical, holder='fixture')
    try:
        db.lineage.publish_compression_child(physical, CompressionChild(session_id='child', source='gui'), [
            NewMessage.from_live(m) for m in [{'role': 'user', 'content': SUMMARY_PREFIX + '\nsummary'}, *tail]],
                                             compression_lock_holder='fixture')
    finally:
        db.coordination.release_compression_lock(session_id=physical, holder='fixture')
    handle = authority._handle(ref)
    await mutate_session(authority, actor, ref, {
        'session_id': ref.session_id, 'request_id': 'undo', 'operation': 'rewind',
        'expected_revision': handle.revision, 'expected_generation': handle.execution_generation,
        'payload': {'target_message_id': next(m['id'] for m in transcript_rows(db, 'child') if m['content'] == 'TAIL_Q')}})
    full = await _resume(authority, actor, ref)
    assert full['todo_state'] is None
    omitted = await _resume(authority, actor, ref, omit_messages=True)
    assert omitted['todo_state'] == full['todo_state']


@pytest.mark.asyncio
async def test_omitted_resume_reply_passes_the_wire_contract(tmp_path, monkeypatch):
    """Through ``dispatch``, which checks the reply against ``CanonicalSnapshot`` (strict under tests)."""
    from gateway.session_controls import AuthorityConnection
    from gateway import session_local
    authority, actor, ref, physical = await _local_session(tmp_path, monkeypatch)
    monkeypatch.setattr(session_local, 'local_session_info', lambda *a: {'desktop_protocol': 'hermes-gateway-v1'})
    _seed_compacted(authority.persistence, physical)
    conn = AuthorityConnection(authority, object(), {'user_id': 'owner'})
    conn.actor = actor
    authority.events[actor.transport_id] = object()
    reply = await conn.dispatch({'jsonrpc': '2.0', 'id': 1, 'method': 'session.resume',
                                 'params': {'session_id': ref.session_id, 'omit_messages': True}})
    assert 'error' not in reply, reply
    assert reply['result']['messages'] == [] and reply['result']['messages_omitted'] is True


@pytest.mark.asyncio
async def test_omitted_resume_racing_a_delete_answers_not_found(tmp_path, monkeypatch):
    """A delete committing after the attach, before the omitted reply's count/plan read, is ``not_found``."""
    from gateway.session_controls import AuthorityConnection
    from gateway.session_ingress_media import native_inputs_root
    authority, actor, ref, physical = await _local_session(tmp_path, monkeypatch)
    _seed_compacted(authority.persistence, physical)
    attach = authority.attach

    async def attach_then_delete(*args, **kwargs):
        snapshot = await attach(*args, **kwargs)
        for sid in (physical, ref.session_id):
            authority.persistence.sessions.delete(sid, media_root=str(native_inputs_root()))
        return snapshot
    monkeypatch.setattr(authority, 'attach', attach_then_delete)
    conn = AuthorityConnection(authority, object(), {'user_id': 'owner'})
    conn.actor = actor
    authority.events[actor.transport_id] = object()
    reply = await conn.dispatch({'jsonrpc': '2.0', 'id': 1, 'method': 'session.resume',
                                 'params': {'session_id': ref.session_id, 'omit_messages': True}})
    assert reply['error']['data']['reason'] == 'not_found', reply


def _held_token_writer(authority, physical, monkeypatch):
    """Queue 17 input tokens for *physical* and hold the real token writer mid-batch. ``waits`` names each thread
    that waited for it; ``release()`` lets the real applier commit the tokens."""
    import threading
    from persistence.sqlite import _holder
    from tests.fixtures.storage_holder import raw_holder
    holder, apply = raw_holder(authority.persistence), _holder._token_delta_applier
    entered, gate, waits, waiting = threading.Event(), threading.Event(), [], threading.Event()

    def held(*args):
        entered.set()
        assert gate.wait(60)
        apply(*args)

    wait = holder._token_queue_cond.wait

    def waited(timeout=None):
        waits.append(threading.current_thread().name)
        waiting.set()
        return wait(timeout)

    monkeypatch.setattr(_holder, '_token_delta_applier', held)
    holder.queue_token_counts(physical, input_tokens=17)
    assert entered.wait(10)
    monkeypatch.setattr(holder._token_queue_cond, 'wait', waited)
    return SimpleNamespace(holder=holder, waits=waits, waiting=waiting, release=gate.set)


def _connection(authority, actor):
    from gateway.session_controls import AuthorityConnection
    conn = AuthorityConnection(authority, object(), {'user_id': 'owner'})
    conn.actor = actor
    authority.events[actor.transport_id] = object()
    return conn


async def _stored_list(authority, actor, ref):
    """Desktop's stored picker as the native transport sees it: an old local GUI row is listed (one session read
    per listed row). The reply must still carry it."""
    from gateway.session_local_migration import bind_native_transport
    seed_session(authority.persistence, 'legacy-gui', 'gui', model='m')
    seed_messages(authority.persistence, 'legacy-gui', {'role': 'user', 'content': 'old question'},
                  {'role': 'assistant', 'content': 'old answer'})
    bind_native_transport(authority, actor, {'provider': 'local', 'profile_id': authority.profile_id,
                                             'instance_id': authority.instance_id})
    reply = await _connection(authority, actor).list_sessions(ref, {'scope': 'stored'})
    assert 'legacy-gui' in {row['id'] for row in reply['sessions']}, reply
    return reply


async def _subagent_list(authority, actor, ref):
    from gateway.session_ancillary import read
    return await read(_connection(authority, actor), ref, {'session_id': ref.session_id}, kind='subagents')


async def _reload_mcp(authority, actor, ref):
    from gateway.session_ancillary import _commit_session_mcp
    return await _commit_session_mcp(_connection(authority, actor), ref, {'session_id': ref.session_id})


@pytest.mark.asyncio
@pytest.mark.parametrize('call', [
    pytest.param(lambda authority, actor, ref: _resume(authority, actor, ref, omit_messages=True), id='desktop-resume'),
    pytest.param(_resume, id='full-history-resume'),
    pytest.param(lambda authority, actor, ref: authority.attach(actor, ref, history=False), id='room-or-api-attach'),
    pytest.param(lambda authority, actor, ref: _connection(authority, actor).info(ref, {'session_id': ref.session_id}),
                 id='session-info'),
    pytest.param(_reload_mcp, id='mcp-reload'),
    pytest.param(lambda authority, actor, ref: _stored_list(authority, actor, ref), id='session-list-stored'),
    pytest.param(lambda authority, actor, ref: _subagent_list(authority, actor, ref), id='subagent-list')])
async def test_a_waiting_client_never_waits_for_queued_token_totals(tmp_path, monkeypatch, call):
    """A gateway running many agents keeps the token writer busy. These calls make up to ten store reads; when each
    waited for that writer a resume outlived the client's 30 s timeout, so the chat never reattached."""
    from gateway import session_usage
    authority, actor, ref, physical = await _local_session(tmp_path, monkeypatch)
    _seed_compacted(authority.persistence, physical)
    monkeypatch.setattr(session_usage, 'snapshot_usage',
                        lambda *a: {'input': authority.persistence.sessions.get(physical).input_tokens})
    writer = _held_token_writer(authority, physical, monkeypatch)
    wait = writer.holder._token_queue_cond.wait
    monkeypatch.setattr(writer.holder._token_queue_cond, 'wait',
                        lambda timeout=None: writer.release() or wait(timeout))  # so a red run ends
    try:
        await call(authority, actor, ref)
        assert not writer.waits, 'the call waited for the token writer'
    finally:
        writer.release()


@pytest.mark.asyncio
@pytest.mark.parametrize('work', ['plugin-open-delivery', 'queue-drain', 'stale-inventory-rebuild'])
async def test_work_a_resume_starts_but_does_not_await_reads_exact_totals(tmp_path, monkeypatch, work):
    """The plugin delivery, the queue drain and the inventory rebuild behind a stale answer run on their own: a read
    there, while the resume is still being answered, waits for the queued tokens. The resume's own reads do not."""
    import asyncio
    import threading
    from gateway import session_controls, session_deferred_pick, session_local_inventory, session_open
    authority, actor, ref, physical = await _local_session(tmp_path, monkeypatch)
    if work == 'stale-inventory-rebuild':
        monkeypatch.setattr(session_local_inventory, 'session_inventory', lambda *_: {})
        monkeypatch.setattr(session_local_inventory, '_FRESH_INVENTORY_TTL_S', 0)
        await _resume(authority, actor, ref, omit_messages=True)  # caches the entry the next resume finds expired
    writer, totals, answering = _held_token_writer(authority, physical, monkeypatch), [], []

    def read():
        worker = threading.current_thread()
        name, worker.name = worker.name, 'detached-work'
        try:
            totals.append(authority.persistence.sessions.get(physical).input_tokens)
        finally:
            worker.name = name
        writer.waiting.set()

    if work == 'plugin-open-delivery':
        monkeypatch.setattr(session_open._Open, '_deliver', lambda self, *_: read())
    elif work == 'stale-inventory-rebuild':
        monkeypatch.setattr(session_local_inventory, 'session_inventory', lambda *_: read() or {})
    else:
        async def reask(authority, ref, live):
            authority._schedule(ref)

        async def drain(ref):
            await asyncio.to_thread(read)
        monkeypatch.setattr(session_deferred_pick, 'reask_on_attach', reask)
        monkeypatch.setattr(authority, '_drain', drain)
    transcript = session_controls._resume_transcript

    async def after_the_detached_read_began(*args):
        assert await asyncio.to_thread(writer.waiting.wait, 10)
        answering.append(list(totals))
        return await transcript(*args)

    monkeypatch.setattr(session_controls, '_resume_transcript', after_the_detached_read_began)
    try:
        await _resume(authority, actor, ref, omit_messages=True)
        assert set(writer.waits) <= {'detached-work'}, writer.waits
        writer.release()
        await async_wait_until(lambda: totals, what='detached read finished')
        assert (answering, totals) == ([[]], [17])
    finally:
        writer.release()


def _budgets(holder, monkeypatch):
    """How long each token barrier on *holder* may wait: 0.0 takes the committed totals, 5.0 waits for exact ones."""
    budgets = []
    monkeypatch.setattr(holder, 'flush_token_counts', lambda timeout=5.0: budgets.append(timeout) or True)
    return budgets


@pytest.mark.asyncio
async def test_only_reads_skip_the_token_barrier_and_only_until_the_resume_is_answered(tmp_path, monkeypatch):
    """Inside a resume a read takes the committed totals and an explicit flush (a write barrier) still waits. A step
    the resume awaited, left running because that wait was cancelled, waits again once the resume ended."""
    import asyncio
    import threading
    from gateway import session_controls
    from tests.fixtures.storage_holder import raw_holder
    authority, actor, ref, _ = await _local_session(tmp_path, monkeypatch)
    holder, loop, answered, done = raw_holder(authority.persistence), asyncio.get_running_loop(), threading.Event(), []
    transcript, budgets = session_controls._resume_transcript, []

    async def probed(*args):
        run = authority.persistence.aio.call
        with monkeypatch.context() as patch:
            seen = _budgets(holder, patch)
            await run(holder.flush_for_read)
            await run(lambda: holder.flush_token_counts())
            budgets.extend(seen)
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(None) as wait:
                def left_running():
                    loop.call_soon_threadsafe(wait.reschedule, loop.time())
                    assert answered.wait(10)
                    holder.flush_for_read()
                    done.append(True)
                await run(left_running)
        return await transcript(*args)

    monkeypatch.setattr(session_controls, '_resume_transcript', probed)
    await _resume(authority, actor, ref, omit_messages=True)
    late = _budgets(holder, monkeypatch)
    answered.set()
    await async_wait_until(lambda: done, what='the step the resume left running')
    assert (budgets, late) == ([0.0, 5.0], [5.0])


def _start(how, read, aio):
    """Start worker *read* through one spawn primitive, awaiting nothing."""
    import asyncio
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context
    loop = asyncio.get_running_loop()
    if how == 'create_task':
        return asyncio.create_task(aio.call(read))
    if how == 'ensure_future':
        return asyncio.ensure_future(asyncio.to_thread(read))
    if how == 'call_soon':
        return loop.call_soon(lambda: loop.run_in_executor(None, copy_context().run, read))
    if how == 'thread':
        return threading.Thread(target=copy_context().run, args=(read,)).start()
    pool = ThreadPoolExecutor(1)
    pool.submit(copy_context().run, read)
    return pool.shutdown(wait=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(('how', 'budget'), [
    ('create_task', 5.0), ('ensure_future', 5.0), ('call_soon', 5.0), ('thread', 5.0), ('executor', 5.0),
    ('awaited-store-call', 0.0), ('awaited-to_thread', 0.0), ('awaited-task', 0.0)])
async def test_only_work_the_request_awaits_answers_the_client(tmp_path, monkeypatch, how, budget):
    """Every way to start work copies the request's context. Only a step the request awaits, handed over as such,
    takes the committed totals; the rest waits for exact ones, whoever starts it and without having to say so."""
    import asyncio
    import threading
    from persistence.core import answering
    from tests.fixtures.storage_holder import raw_holder
    authority, *_ = await _local_session(tmp_path, monkeypatch)
    holder, aio = raw_holder(authority.persistence), authority.persistence.aio
    budgets, finished = _budgets(holder, monkeypatch), threading.Event()

    def read():
        holder.flush_for_read()
        finished.set()

    with answering.answering_client():
        if how == 'awaited-store-call':
            await aio.call(read)
        elif how == 'awaited-to_thread':
            await answering.to_thread(read)
        elif how == 'awaited-task':
            await asyncio.shield(asyncio.create_task(answering.awaited_task(aio.call(read))))
        else:
            started = _start(how, read, aio)  # held: the loop keeps only a weak reference to a task
            assert await asyncio.to_thread(finished.wait, 10), started
    assert budgets == [budget]
