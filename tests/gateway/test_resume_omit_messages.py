"""A resume that asks ``omit_messages`` (Desktop, which pages the transcript over REST) gets no transcript rows,
so opening a long compressed chat no longer reads its whole compression lineage; a resume without it still
gets the full display history, and both report the same todo plan.

Real store, authority, local session, compaction verb and ``AuthorityConnection.resume``; the runner is a
stand-in with no cached agent, and the resume ``info`` block is stubbed out.
"""
import json
from types import SimpleNamespace

import pytest

from agent.context_compressor import SUMMARY_PREFIX
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from tests.fixtures.storage_read import session_row, transcript_rows
from tests.fixtures.storage_seed import seed_messages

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
    pytest.param(_reload_mcp, id='mcp-reload')])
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
@pytest.mark.parametrize('work', ['plugin-open-delivery', 'queue-drain'])
async def test_work_a_resume_starts_but_does_not_await_reads_exact_totals(tmp_path, monkeypatch, work):
    """The plugin delivery and the queue drain a resume starts run on their own: a read there, while the resume is
    still being answered, waits for the queued tokens. The resume's own reads still do not."""
    import asyncio
    import threading
    from gateway import session_controls, session_deferred_pick, session_open
    authority, actor, ref, physical = await _local_session(tmp_path, monkeypatch)
    writer, totals, answering = _held_token_writer(authority, physical, monkeypatch), [], []

    def read():
        threading.current_thread().name = 'detached-work'
        totals.append(authority.persistence.sessions.get(physical).input_tokens)
        writer.waiting.set()

    if work == 'plugin-open-delivery':
        monkeypatch.setattr(session_open._Open, '_deliver', lambda self, *_: read())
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
        for _ in range(500):
            if totals:
                break
            await asyncio.sleep(0.01)
        assert (answering, totals) == ([[]], [17])
    finally:
        writer.release()


@pytest.mark.asyncio
async def test_only_reads_skip_the_token_barrier_and_only_until_the_resume_is_answered(tmp_path, monkeypatch):
    """Inside a resume a read takes the committed totals and an explicit flush (a write barrier) still waits. A copy
    of the resume's context, held by a task a cancelled resume left behind, waits again once the resume ended."""
    import asyncio
    import contextvars
    from gateway import session_controls
    from tests.fixtures.storage_holder import raw_holder
    authority, actor, ref, _ = await _local_session(tmp_path, monkeypatch)
    holder, budgets, copies = raw_holder(authority.persistence), [], []
    transcript = session_controls._resume_transcript

    def in_worker(context, read):  # these reads run in workers; one on the loop never waits anyway
        return asyncio.get_running_loop().run_in_executor(None, context.run, read)

    async def probed(*args):
        copies.append(contextvars.copy_context())
        with monkeypatch.context() as patch:
            patch.setattr(holder, 'flush_token_counts', lambda timeout=5.0: budgets.append(timeout) or True)
            await in_worker(copies[0], holder.flush_for_read)
            await in_worker(copies[0], lambda: holder.flush_token_counts())
        return await transcript(*args)

    monkeypatch.setattr(session_controls, '_resume_transcript', probed)
    await _resume(authority, actor, ref, omit_messages=True)
    monkeypatch.setattr(holder, 'flush_token_counts', lambda timeout=5.0: budgets.append(timeout) or True)
    await in_worker(copies[0], holder.flush_for_read)
    assert budgets == [0.0, 5.0, 5.0]
