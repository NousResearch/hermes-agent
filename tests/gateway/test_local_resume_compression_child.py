"""``session.resume`` by a compressed local conversation's physical transcript id (LC-12, #139306).

Session lists and the history picker can hand a client the physical id of a compression or reset
segment. The creation receipt lives on the logical owner only, so the resume must map the segment to
that owner (same conversation, same owner checks) instead of restoring the segment as if it were an
owner and answering ``storage_unavailable``. Real authority, real SQLite, real compression publish.
"""
import json
from types import SimpleNamespace

import pytest
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_session

pytestmark = pytest.mark.usefixtures("authority_cwd_in_tmp")  # symbolic profile ids are relative homes


def _runner(tmp_path):
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    return runner


def _compress(db, parent, child, source):
    history = [{'role': 'user', 'content': 'retained'}, {'role': 'assistant', 'content': 'history'}]
    assert db.coordination.try_acquire_compression_lock(session_id=parent, holder='fixture')
    try:
        db.lineage.publish_compression_child(parent, CompressionChild(session_id=child, source=source),
                                             [NewMessage.from_live(m) for m in history],
                                             compression_lock_holder='fixture')
    finally:
        db.coordination.release_compression_lock(session_id=parent, holder='fixture')


async def _resume(authority, user_id, sid):
    from gateway.session_controls import AuthorityConnection
    # The private native bootstrap identity: the subject is the bare principal the session was made by.
    connection = AuthorityConnection(authority, object(), {
        'provider': 'local', 'user_id': user_id, 'profile_id': 'fixture', 'instance_id': authority.instance_id,
        'capabilities': ['session:create', 'session:read', 'session:control']})
    return await connection.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': sid}})


async def _compressed(tmp_path, monkeypatch):
    from gateway import run
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    authority = await initialize_session_authority(_runner(tmp_path), profile_id='fixture', instance_id='first')
    actor = SessionActor('owner', 'fixture', frozenset({'session:create', 'session:read'}), 'socket')
    ref = create_local_session(authority, actor, dict(request_id='lc12', source='gui', cwd=str(tmp_path),
                                                      model='frozen', toolsets=[]))
    live = authority.sessions[ref.session_id]
    store = authority.runner.session_store
    for parent, child in ((ref.session_id, 'child-1'), ('child-1', 'child-2')):
        # The gateway turn path: the turn re-stamps its row's routing peer (run_turn_persistence),
        # the compression split publishes the child, and the split sync re-stamps the child
        # (run_turn_runner), which stores the canonical row as ``source='local'``.
        store._record_gateway_session_peer(parent, live.route, live.source)
        _compress(authority.persistence, parent, child, session_row(authority.persistence, parent)['source'])
        store._record_gateway_session_peer(child, live.route, live.source)
    source = session_row(authority.persistence, 'child-2')['source']
    return SimpleNamespace(tmp_path=tmp_path, owner=ref.session_id, source=source, warm=authority)


async def _cold(compressed):
    from gateway.session_authority import initialize_session_authority
    return await initialize_session_authority(_runner(compressed.tmp_path), profile_id='fixture',
                                              instance_id='second')


@pytest.mark.asyncio
@pytest.mark.parametrize('cold', [False, True])
@pytest.mark.parametrize('segment', ['child-1', 'child-2'])
async def test_resume_by_a_compression_segment_opens_the_logical_owner(tmp_path, monkeypatch, cold, segment):
    compressed = await _compressed(tmp_path, monkeypatch)
    assert compressed.source == 'local'
    authority = await _cold(compressed) if cold else compressed.warm
    reply = await _resume(authority, 'owner', segment)
    assert 'result' in reply, reply
    assert reply['result']['session_id'] == compressed.owner
    assert [m['content'] for m in reply['result']['messages']] == ['retained', 'history']


def _stamp_source(db, sid, label):
    """A hosted-room member (``bot_room``) or a cron job runs on a local session whose row carries that
    label, never ``local`` (gateway/session_hosted_rpc.py stamps the policy's source)."""
    from tests.fixtures.storage_holder import raw_holder
    raw_holder(db)._execute_write(lambda conn: conn.execute("UPDATE sessions SET source=? WHERE id=?", (label, sid)))


async def _reset(tmp_path, monkeypatch, label):
    """A local conversation of a hosted room / cron job, rotated once by a reset: the creation receipt
    stays on the owner, the route and the session list move to the fresh segment (#148581)."""
    from gateway import run
    from gateway.session import SessionEntry
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    authority = await initialize_session_authority(_runner(tmp_path), profile_id='fixture', instance_id='first')
    actor = SessionActor('owner', 'fixture', frozenset({'session:create', 'session:read'}), 'socket')
    ref = create_local_session(authority, actor, dict(request_id='room', source='gui', cwd=str(tmp_path),
                                                      model='frozen', toolsets=[]))
    store = authority.runner.session_store
    db = authority.persistence
    live = authority.sessions[ref.session_id]
    store._record_gateway_session_peer(ref.session_id, live.route, live.source)
    _stamp_source(db, ref.session_id, label)
    old = SessionEntry.from_dict(db.bindings.receipt(ref.session_id).entry)
    segment = '20261217_161843_cebd12f5'
    entry = SessionEntry(old.session_key, segment, old.created_at, old.updated_at, origin=old.origin,
                         platform=old.platform, chat_type=old.chat_type, is_fresh_reset=True)
    db.bindings.reset_target(epoch=authority.epoch, parent_session_id=ref.session_id, entry=entry.to_dict())
    _stamp_source(db, segment, label)
    return SimpleNamespace(tmp_path=tmp_path, owner=ref.session_id, segment=segment, warm=authority)


async def _unadopted_tip(tmp_path, monkeypatch):
    """A local conversation whose compression child exists (parent ended ``compression``) but is not in
    the creation receipt's lineage yet — the pre-adoption state reads resolve on their own."""
    from gateway import run
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    authority = await initialize_session_authority(_runner(tmp_path), profile_id='fixture', instance_id='first')
    actor = SessionActor('owner', 'fixture', frozenset({'session:create', 'session:read'}), 'socket')
    ref = create_local_session(authority, actor, dict(request_id='tip', source='gui', cwd=str(tmp_path),
                                                      model='frozen', toolsets=[]))
    db = authority.persistence
    live = authority.sessions[ref.session_id]
    authority.runner.session_store._record_gateway_session_peer(ref.session_id, live.route, live.source)
    row = session_row(db, ref.session_id)
    db.sessions.end(ref.session_id, 'compression')
    # The child inherits the parent's chat_id/session_key/user_id (a compression fork does), but no
    # receipt lineage has adopted it yet.
    seed_session(db, 'unadopted-tip', row['source'], parent_session_id=ref.session_id)
    return SimpleNamespace(tmp_path=tmp_path, owner=ref.session_id, tip='unadopted-tip', warm=authority)


@pytest.mark.asyncio
@pytest.mark.parametrize('cold', [False, True])
@pytest.mark.parametrize('label', ['bot_room', 'cron'])
async def test_resume_by_the_segment_of_a_room_or_cron_chat_opens_the_logical_owner(tmp_path, monkeypatch, cold, label):
    reset = await _reset(tmp_path, monkeypatch, label)
    authority = await _cold(reset) if cold else reset.warm
    reply = await _resume(authority, 'owner', reset.segment)
    assert 'result' in reply, reply
    assert reply['result']['session_id'] == reset.owner


@pytest.mark.asyncio
@pytest.mark.parametrize('cold', [False, True])
@pytest.mark.parametrize('label', ['local', 'bot_room', 'cron'])
async def test_read_paths_by_the_segment_of_a_room_or_cron_chat_read_the_owner(tmp_path, monkeypatch, cold, label):
    from gateway.session_controls import AuthorityConnection
    reset = await _reset(tmp_path, monkeypatch, label)
    # A turn after the reset, so a read that lands on the pre-reset row (or on nothing) shows.
    reset.warm.persistence.messages.append_batch(reset.segment, [NewMessage.from_live(
        {'role': 'user', 'content': 'after-the-reset'})])
    authority = await _cold(reset) if cold else reset.warm
    connection = AuthorityConnection(authority, object(), {
        'provider': 'local', 'user_id': 'owner', 'profile_id': 'fixture', 'instance_id': authority.instance_id,
        'capabilities': ['session:create', 'session:read', 'session:control']})
    for method in ('session.transcript', 'session.history', 'session.info', 'session.save',
                   'session.export', 'session.context_breakdown', 'session.stats', 'session.account_usage'):
        reply = await connection.dispatch({'id': 1, 'method': method, 'params': {'session_id': reset.segment}})
        assert 'result' in reply, (method, reply)
        if method in ('session.transcript', 'session.history', 'session.export'):
            assert 'after-the-reset' in json.dumps(reply['result']), (method, reply)


@pytest.mark.asyncio
async def test_a_read_by_the_owner_id_keeps_an_unadopted_tip_as_the_reads_own_business(tmp_path, monkeypatch):
    """A compression tip the receipt lineage has not adopted yet (the pre-adoption window, or a tip seeded
    like ``test_tui_context_breakdown_scope.py`` does) is resolved by the read itself. Naming the owner
    must not send it through ``resolve_local_target``, which rightly refuses a segment no lineage owns."""
    from gateway.session_controls import AuthorityConnection
    state = await _unadopted_tip(tmp_path, monkeypatch)
    # The warm authority, as in test_tui_context_breakdown_scope.py: a cold boot adopts an untracked
    # compression child into the receipt lineage (adoptable_compression) before any read lands.
    authority = state.warm
    connection = AuthorityConnection(authority, object(), {
        'provider': 'local', 'user_id': 'owner', 'profile_id': 'fixture', 'instance_id': authority.instance_id,
        'capabilities': ['session:create', 'session:read', 'session:control']})
    for method in ('session.context_breakdown', 'session.info'):
        reply = await connection.dispatch({'id': 1, 'method': method, 'params': {'session_id': state.owner}})
        assert 'result' in reply, (method, reply)


@pytest.mark.asyncio
@pytest.mark.parametrize('label', ['bot_room', 'cron'])
async def test_resume_by_the_owner_id_of_a_room_or_cron_chat_still_catches_up_an_unadopted_tip(
        tmp_path, monkeypatch, label):
    """A compression an older writer published past the receipt (#140060): resuming by the owner id
    refuses once while the catch-up commits off the loop, then opens. The segment mapping must not
    send the owner id through ``resolve_local_target``, which refuses that tip before any catch-up."""
    state = await _unadopted_tip(tmp_path, monkeypatch)
    _stamp_source(state.warm.persistence, state.owner, label)
    _stamp_source(state.warm.persistence, state.tip, label)
    first = await _resume(state.warm, 'owner', state.owner)
    if 'error' in first:
        assert first['error']['message'] == 'storage_unavailable', first
        catch_up = getattr(state.warm, '_local_adoptions', {}).get(state.owner)
        if catch_up is not None:
            await catch_up
    reply = await _resume(state.warm, 'owner', state.owner)
    assert 'result' in reply, reply
    assert reply['result']['session_id'] == state.owner


@pytest.mark.asyncio
@pytest.mark.parametrize('startup', [False, True], ids=['resume', 'startup'])
@pytest.mark.parametrize('cached_target', ['child-1', 'unrelated'])
async def test_cold_restore_only_recovers_a_stale_route_on_its_lineage(tmp_path, monkeypatch, startup, cached_target):
    from gateway.session import SessionEntry
    from gateway.session_local_startup import _prepare, _publish_sessions
    from tests.fixtures.storage_seed import seed_messages

    compressed = await _compressed(tmp_path, monkeypatch)
    authority = await _cold(compressed)
    authority.sessions.pop(compressed.owner, None)
    store = authority.runner.session_store
    binding = authority.persistence.bindings.receipt(compressed.owner)
    assert binding.current_target == 'child-2'
    if cached_target == 'unrelated':
        tip = session_row(authority.persistence, 'child-2')
        assert tip is not None
        seed_session(authority.persistence, cached_target, 'local', chat_id=tip['chat_id'],
                     user_id=tip['user_id'], session_key=tip['session_key'])
        seed_messages(authority.persistence, cached_target, {'role': 'user', 'content': 'unrelated history'})
    store._ensure_loaded()
    stale = SessionEntry.from_dict(binding.entry)
    stale.session_id = cached_target
    stale.yolo = True
    with store._lock:
        store._entries[binding.route] = stale

    if startup:
        prepared, *_ = _prepare(authority, schedule=False)
        with store._lock:
            published = _publish_sessions(authority, prepared, {})
        assert (compressed.owner in published) == (cached_target == 'child-1')

    reply = await _resume(authority, 'owner', compressed.owner)
    if cached_target == 'unrelated':
        assert reply['error']['message'] == 'admission_conflict', reply
        assert store._entries[binding.route].session_id == cached_target
    else:
        assert 'result' in reply, reply
        assert reply['result']['session_id'] == compressed.owner
        assert [row['content'] for row in reply['result']['messages']] == ['retained', 'history']
        assert store._entries[binding.route].session_id == 'child-2'
        assert store._entries[binding.route].yolo is None  # never inherit stale approval bypass


@pytest.mark.asyncio
async def test_a_segment_of_another_owner_stays_refused(tmp_path, monkeypatch):
    compressed = await _compressed(tmp_path, monkeypatch)
    authority = await _cold(compressed)
    reply = await _resume(authority, 'intruder', 'child-2')
    assert reply['error']['message'] == 'permission_denied', reply


@pytest.mark.asyncio
async def test_a_fork_that_copied_the_owner_chat_id_is_no_alias(tmp_path, monkeypatch):
    compressed = await _compressed(tmp_path, monkeypatch)
    """A row outside the owner's receipt lineage that copied its ``chat_id`` is refused by name."""
    authority = await _cold(compressed)
    tip = session_row(authority.persistence, 'child-2')
    seed_session(authority.persistence, 'stray', 'local', parent_session_id='child-2',
                 model_config={'_branched_from': 'child-2'}, chat_id=tip['chat_id'],
                 user_id=tip['user_id'], session_key=tip['session_key'])
    reply = await _resume(authority, 'owner', 'stray')
    assert reply['error']['message'] == 'storage_unavailable', reply
    assert json.dumps(reply)  # a named refusal, never an internal error
