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
    monkeypatch.setattr(run, '_load_gateway_config', dict)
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


@pytest.mark.asyncio
@pytest.mark.parametrize('omit', [False, True])
async def test_resume_receipt_contention_does_not_block_the_owner_loop(tmp_path, monkeypatch, omit):
    import asyncio
    import threading

    authority, actor, ref, physical = await _local_session(tmp_path, monkeypatch)
    bindings = authority.persistence.bindings
    receipt = bindings.receipt
    loop = asyncio.get_running_loop()
    timed_out = threading.Event()
    sampled = threading.Event()

    def contended_receipt(session_id):
        if session_id == ref.session_id and not sampled.is_set():
            sampled.set()
            resumed = threading.Event()
            loop.call_soon_threadsafe(resumed.set)
            if not resumed.wait(2):
                timed_out.set()
        return receipt(session_id)

    monkeypatch.setattr(bindings, 'receipt', contended_receipt)
    reply = await _resume(authority, actor, ref, omit_messages=omit)
    assert sampled.is_set(), 'resume did not resolve the stored transcript target'
    assert not timed_out.is_set(), 'a blocked SQLite receipt read stopped the owner loop'
    assert reply['messages'] == []
    assert reply['stored_session_id'] == ref.session_id
    assert receipt(ref.session_id).current_target == physical


@pytest.mark.asyncio
async def test_resume_refreshes_sqlite_projection_if_a_completion_arrives(tmp_path, monkeypatch):
    authority, actor, ref, physical = await _local_session(tmp_path, monkeypatch)
    session = authority.sessions[ref.session_id]
    read_attach = authority._read_attach
    completed = False

    def read_then_complete(*args):
        nonlocal completed
        facts = read_attach(*args)
        if not completed:
            completed = True
            seed_messages(authority.persistence, physical, {'role': 'assistant', 'content': 'finished'})
            session.event_stream.publish(ref.session_id, {'text': 'finished'}, event_type='message.complete')
        return facts

    monkeypatch.setattr(authority, '_read_attach', read_then_complete)
    reply = await _resume(authority, actor, ref)
    assert [row['content'] for row in reply['messages']] == ['finished']
    assert reply['last_sequence'] == session.event_stream.sequence


def _counted_reads(monkeypatch, authority, after=None):
    """Count ``_read_attach`` calls; *after(facts)* runs in the worker once each read returns."""
    read_attach, reads = authority._read_attach, []

    def counted(*args):
        facts = read_attach(*args)
        reads.append(facts)
        return facts if after is None else after(facts)
    monkeypatch.setattr(authority, '_read_attach', counted)
    return reads


@pytest.mark.asyncio
@pytest.mark.parametrize('omit', [False, True])
async def test_resume_joins_while_the_reply_streams_tokens(tmp_path, monkeypatch, omit):
    """Token chunks landing during every read change nothing the snapshot shows: the first read joins."""
    authority, actor, ref, physical = await _local_session(tmp_path, monkeypatch)
    seed_messages(authority.persistence, physical, {'role': 'user', 'content': 'Q'})
    stream = authority.sessions[ref.session_id].event_stream

    def stream_tokens(facts):
        for event_type in ('message.delta', 'reasoning.delta', 'thinking.delta'):
            stream.publish(ref.session_id, {'text': 't'}, event_type=event_type)
        return facts
    reads = _counted_reads(monkeypatch, authority, stream_tokens)
    reply = await _resume(authority, actor, ref, omit_messages=omit)
    assert len(reads) == 1
    assert [row['content'] for row in reply['messages']] == ([] if omit else ['Q'])
    assert reply['last_sequence'] == stream.sequence  # the viewer joins after the chunks it read past


def _snapshot_check(monkeypatch, authority, *, pinned):
    """Every read snapshot reports a write landed meanwhile (another session's, under ``pinned=False``)."""
    import contextlib
    from persistence.conversation.messages import ReadCheck

    @contextlib.contextmanager
    def overtaken():
        yield ReadCheck(lambda: False, pinned=pinned)
    monkeypatch.setattr(authority.persistence.messages, 'read_snapshot', overtaken)


@pytest.mark.asyncio
async def test_resume_keeps_the_second_unpinned_read_while_other_sessions_write(tmp_path, monkeypatch):
    authority, actor, ref, physical = await _local_session(tmp_path, monkeypatch)
    seed_messages(authority.persistence, physical, {'role': 'user', 'content': 'Q'})
    reads = _counted_reads(monkeypatch, authority)
    _snapshot_check(monkeypatch, authority, pinned=False)
    reply = await _resume(authority, actor, ref)
    assert [row['content'] for row in reply['messages']] == ['Q']
    assert [facts is None for facts in reads] == [True, False]


@pytest.mark.asyncio
async def test_resume_gives_up_on_a_pinned_read_that_keeps_ending_early(tmp_path, monkeypatch):
    from gateway import session_local_recovery
    from persistence.core.errors import AuthorityRefusal
    authority, actor, ref, _ = await _local_session(tmp_path, monkeypatch)
    monkeypatch.setattr(session_local_recovery, 'RESUME_RETRY_DELAYS', (0,) * 4)
    reads = _counted_reads(monkeypatch, authority)
    _snapshot_check(monkeypatch, authority, pinned=True)
    with pytest.raises(AuthorityRefusal) as refused:
        await _resume(authority, actor, ref)
    assert refused.value.reason == 'storage_unavailable' and len(reads) == 4


@pytest.mark.asyncio
async def test_resume_of_a_restored_route_never_waits_for_the_store_lock(tmp_path, monkeypatch):
    """A worker holding ``SessionStore._lock`` (a write through a busy store) does not delay the resume:
    the live route already names the receipt's target, so publishing it writes nothing."""
    import asyncio
    import threading
    import time
    authority, actor, ref, _ = await _local_session(tmp_path, monkeypatch)
    lock, held, done = authority.runner.session_store._lock, threading.Event(), threading.Event()

    def hold():
        with lock:
            held.set()
            done.wait(10)
    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    held.wait(5)
    started = time.monotonic()
    try:
        reply = await asyncio.wait_for(_resume(authority, actor, ref, omit_messages=True), 5)
    finally:
        done.set()
        holder.join(5)
    assert reply['stored_session_id'] == ref.session_id and time.monotonic() - started < 5


@pytest.mark.asyncio
async def test_resume_of_a_route_moving_after_its_restored_check_never_waits_for_the_store_lock(tmp_path, monkeypatch):
    """A worker moves the route (holding ``SessionStore._lock``) right after the loop found it restored:
    the publish must not fall back to waiting on that lock on the owner loop."""
    import asyncio
    import threading
    import gateway.session_local_recovery as recovery
    authority, actor, ref, _ = await _local_session(tmp_path, monkeypatch)
    store, loop, loop_thread = authority.runner.session_store, asyncio.get_running_loop(), threading.get_ident()
    restored, holders = recovery._route_already_restored, []
    moved, resumed, stalled = threading.Event(), threading.Event(), threading.Event()

    def move_route(route):
        with store._lock:
            current = store._entries[route]
            current.session_id, kept = 'route-moved-concurrently', current.session_id
            moved.set()
            loop.call_soon_threadsafe(resumed.set)
            if not resumed.wait(1):
                stalled.set()
            current.session_id = kept

    def checked_then_moved(store_arg, route, target, lineage):
        found = restored(store_arg, route, target, lineage)
        if found and threading.get_ident() == loop_thread and not moved.is_set():
            holders.append(threading.Thread(target=move_route, args=(route,), daemon=True))
            holders[-1].start()
            assert moved.wait(2)
        return found
    monkeypatch.setattr(recovery, '_route_already_restored', checked_then_moved)
    try:
        reply = await _resume(authority, actor, ref, omit_messages=True)
    finally:
        resumed.set()
        for holder in holders:
            await asyncio.to_thread(holder.join, 2)
    assert moved.is_set() and not stalled.is_set(), 'the publish waited on the store lock on the owner loop'
    assert reply['stored_session_id'] == ref.session_id


@pytest.mark.asyncio
async def test_resume_evicted_while_its_transcript_moved_answers_not_found(tmp_path, monkeypatch):
    from persistence.core.errors import AuthorityRefusal
    authority, actor, ref, _ = await _local_session(tmp_path, monkeypatch)

    def moved_and_evicted(facts):
        authority.sessions.pop(ref.session_id, None)
        return (*facts[:-1], 'moved-by-a-compression')
    _counted_reads(monkeypatch, authority, moved_and_evicted)
    with pytest.raises(AuthorityRefusal) as refused:
        await _resume(authority, actor, ref)
    assert refused.value.reason == 'not_found'


@pytest.mark.asyncio
async def test_resume_gives_up_within_one_budget_while_the_transcript_keeps_moving(tmp_path, monkeypatch):
    """Each move re-prepares the route; the retries of both steps share one budget, not one each."""
    import time
    import gateway.session_local_recovery as recovery
    from persistence.core.errors import AuthorityRefusal
    authority, actor, ref, _ = await _local_session(tmp_path, monkeypatch)
    monkeypatch.setattr(recovery, 'RESUME_BUDGET_S', 0.3)
    restore, deadlines = recovery.restore_local_route, []

    async def recorded(authority, sid, *, deadline=None):
        deadlines.append(deadline)
        return await restore(authority, sid, deadline=deadline)
    monkeypatch.setattr(recovery, 'restore_local_route', recorded)
    _counted_reads(monkeypatch, authority, lambda facts: (*facts[:-1], 'moved-by-a-compression'))
    started = time.monotonic()
    with pytest.raises(AuthorityRefusal) as refused:
        await _resume(authority, actor, ref)
    assert refused.value.reason == 'storage_unavailable' and time.monotonic() - started < 2
    assert len(deadlines) > 1 and None not in deadlines and len(set(deadlines)) == 1


@pytest.mark.asyncio
async def test_resume_retries_stop_when_a_pause_overruns_the_budget(monkeypatch):
    import asyncio
    import gateway.session_local_recovery as recovery
    sleep = asyncio.sleep

    async def overslept(delay):
        await sleep(delay + 0.05)  # a loaded loop wakes the retry late
    monkeypatch.setattr(recovery, 'RESUME_RETRY_DELAYS', (0, 0.001, 0.001))
    monkeypatch.setattr(recovery.asyncio, 'sleep', overslept)
    deadline = asyncio.get_running_loop().time() + 0.02
    assert [attempt async for attempt in recovery.resume_attempts(deadline)] == [0]


@pytest.mark.asyncio
@pytest.mark.parametrize('by_title', [False, True])
async def test_cold_resume_restores_the_route_off_the_owner_loop(tmp_path, monkeypatch, by_title):
    """A session retired from memory is restored by the resume (by id or by title): its receipt read must not
    stop the loop."""
    import asyncio
    import threading
    from gateway.session_retirement import retire_idle
    authority, actor, ref, physical = await _local_session(tmp_path, monkeypatch)
    live = authority.sessions[ref.session_id]
    assert retire_idle(authority, ref.session_id, live, physical)
    bindings, loop = authority.persistence.bindings, asyncio.get_running_loop()
    receipt, stalled, sampled = bindings.receipt, threading.Event(), threading.Event()

    def contended_receipt(session_id):
        if session_id == ref.session_id and not sampled.is_set():
            sampled.set()
            resumed = threading.Event()
            loop.call_soon_threadsafe(resumed.set)
            if not resumed.wait(2):
                stalled.set()
        return receipt(session_id)
    monkeypatch.setattr(bindings, 'receipt', contended_receipt)
    import gateway.session_local_recovery as recovery
    restore, attach, deadlines = recovery.restore_local_route, authority.attach, []

    async def restore_with(authority_arg, sid, *, deadline=None):
        deadlines.append(deadline)
        return await restore(authority_arg, sid, deadline=deadline)

    async def attach_with(*args, deadline=None, **kwargs):
        deadlines.append(deadline)
        return await attach(*args, deadline=deadline, **kwargs)
    monkeypatch.setattr(recovery, 'restore_local_route', restore_with)
    monkeypatch.setattr(authority, 'attach', attach_with)
    by = {'title': ref.session_id} if by_title else {}
    reply = await _resume(authority, actor, ref, omit_messages=True, **by)
    assert len(deadlines) >= 2 and None not in deadlines and len(set(deadlines)) == 1  # one budget for the RPC
    assert sampled.is_set() and not stalled.is_set(), 'the cold restore read the receipt on the owner loop'
    assert reply['stored_session_id'] == ref.session_id and ref.session_id in authority.sessions
