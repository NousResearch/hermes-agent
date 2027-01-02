"""Cold restore of a local conversation whose loaded route still names an older lineage segment.

A local conversation compressed while the loaded SessionStore missed the split (the compression was
published by another process holding the conversation, e.g. a TUI) keeps a route entry naming the
compressed parent, while the creation receipt names the new tip. Every cold restore of it (a resume
after idle retirement, and the read gate a Desktop archive, pin or rename passes first) goes through
the cold branch of ``publish_local_session``: ``_stray_route_target`` excuses only ids *outside* the
lineage, so the older segment of the very same conversation answered ``admission_conflict`` until a
restart. The live branch already accepts a lineage member and rebinds it to the receipt's target;
the cold branch now does the same. Real authority, real SQLite, real compression publish.
"""
from types import SimpleNamespace

import pytest

from gateway.session_controls import AuthorityConnection
from persistence_assembly import close_stores_under


async def _owner(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority

    monkeypatch.setattr(run, '_load_gateway_config', lambda config_path=None: {'platform_toolsets': {'cli': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None, _adapter_for_source=lambda source: None)
    return await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='first')


def _connection(authority, user_id='owner'):
    return AuthorityConnection(authority, object(), {'user_id': user_id})


def _compress(persistence, parent, child):
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    persistence.lineage.publish_compression_child(
        parent, CompressionChild(session_id=child, source=persistence.sessions.get(parent).source),
        [NewMessage.from_live({'role': 'user', 'content': 'retained'}),
         NewMessage.from_live({'role': 'assistant', 'content': 'history'})],
        require_compression_lease=False)


async def _stale_route(tmp_path, monkeypatch, segment, *, yolo=None):
    """owner -> child-1 -> child-2, retired at idle, the loaded route still naming *segment*."""
    from gateway.session_local import create_local_session
    from gateway.session_retirement import retire_idle

    authority = await _owner(tmp_path, monkeypatch)
    connection = _connection(authority)
    ref = create_local_session(authority, connection.actor, {'request_id': 'stale-route', 'source': 'tui',
                                                             'cwd': str(tmp_path), 'model': 'frozen', 'toolsets': []})
    live = authority.sessions[ref.session_id]
    store = authority.runner.session_store
    for parent, child in ((ref.session_id, 'child-1'), ('child-1', 'child-2')):
        _compress(authority.persistence, parent, child)
    assert retire_idle(authority, ref.session_id, live, 'child-2')
    if segment == 'owner':
        segment = ref.session_id
    elif segment == 'foreign':
        from tests.fixtures.storage_seed import seed_messages, seed_session
        seed_session(authority.persistence, 'foreign', 'local')
        seed_messages(authority.persistence, 'foreign', {'role': 'user', 'content': 'not this conversation'})
    with store._lock:
        entry = store._entries[live.route]
        entry.session_id = segment  # the split this loaded store never saw
        if yolo is not None:
            entry.yolo = yolo
    return SimpleNamespace(authority=authority, connection=connection, owner=ref.session_id, route=live.route,
                           store=store)


async def _close(stale):
    await stale.connection.close()
    close_stores_under(stale.authority.persistence.scope.profile_dir)


async def _resume(connection, sid):
    return await connection.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': sid}})


async def _mutate(authority, connection, sid, operation, payload):
    revision = authority.persistence.sessions.get(sid).runtime_revision
    return await connection.dispatch({'id': 1, 'method': 'session.mutate', 'params': {
        'session_id': sid, 'request_id': f'{operation}-{sid}', 'expected_revision': revision,
        'operation': operation, 'payload': payload}})


@pytest.mark.asyncio
@pytest.mark.parametrize('segment', ['owner', 'child-1'])
async def test_cold_restore_rebinds_an_older_lineage_segment_to_the_receipt_tip(tmp_path, monkeypatch, segment):
    stale = await _stale_route(tmp_path, monkeypatch, segment)
    try:
        reply = await _resume(stale.connection, stale.owner)
        assert 'result' in reply, reply
        assert reply['result']['session_id'] == stale.owner
        assert [m['content'] for m in reply['result']['messages']] == ['retained', 'history']
        assert stale.store._entries[stale.route].session_id == 'child-2'
        assert 'result' in await _resume(stale.connection, stale.owner)
    finally:
        await _close(stale)


@pytest.mark.asyncio
@pytest.mark.parametrize('listed', ['tip', 'owner'])
async def test_archive_of_a_cold_conversation_with_a_stale_lineage_route(tmp_path, monkeypatch, listed):
    """The Desktop sidebar archive (and pin/rename) of such a conversation passes the read gate, which
    cold-restores the lineage owner first: it answered admission_conflict and the conversation could
    not be archived, pinned or renamed."""
    stale = await _stale_route(tmp_path, monkeypatch, 'owner')
    try:
        sid = 'child-2' if listed == 'tip' else stale.owner
        archived = await _mutate(stale.authority, stale.connection, sid, 'archive', {'archived': True})
        assert archived.get('result', {}).get('archived') is True, archived
        assert stale.authority.persistence.sessions.get(sid).archived
        renamed = await _mutate(stale.authority, stale.connection, sid, 'rename', {'title': 'Renamed'})
        assert 'result' in renamed, renamed
        assert stale.store._entries[stale.route].session_id == 'child-2'
    finally:
        await _close(stale)


@pytest.mark.asyncio
async def test_cold_restore_keeps_the_route_yolo_toggle_of_the_rebound_entry(tmp_path, monkeypatch):
    from approval.gate import clear_session
    from gateway.session_managed_worker import _session_yolo

    stale = await _stale_route(tmp_path, monkeypatch, 'owner', yolo=False)
    try:
        assert 'result' in await _resume(stale.connection, stale.owner)
        assert stale.store._entries[stale.route].yolo is False
        assert not _session_yolo(stale.authority, stale.route, SimpleNamespace(yolo=True))
    finally:
        clear_session(stale.route)
        await _close(stale)


@pytest.mark.asyncio
@pytest.mark.parametrize('path', ['resume', 'startup', 'live'])
async def test_rebind_does_not_revive_pre_reset_yolo(tmp_path, monkeypatch, path):
    from approval.gate import clear_session
    from gateway.session_local_startup import recover_local_sessions_async
    from gateway.session_managed_worker import _session_yolo

    stale = await _stale_route(tmp_path, monkeypatch, 'child-2')
    try:
        if path == 'live':
            assert 'result' in await _resume(stale.connection, stale.owner)
        assert stale.store.set_session_yolo(stale.route, True)
        before = stale.store.lookup_by_session_key(stale.route)
        launch = SimpleNamespace(yolo=False)
        assert _session_yolo(stale.authority, stale.route, launch)
        fresh = stale.store.reset_session(stale.route)
        assert fresh.yolo is None
        target = fresh.session_id
        if path == 'startup':
            _compress(stale.authority.persistence, target, 'after-reset')
            target = 'after-reset'
        with stale.store._lock:
            stale.store._entries[stale.route] = before  # the loaded route missed the reset

        if path == 'startup':
            await recover_local_sessions_async(stale.authority)
            assert stale.owner in stale.authority.sessions
        else:
            reply = await _resume(stale.connection, stale.owner)
            assert 'result' in reply, reply
        restored = stale.store.lookup_by_session_key(stale.route)
        assert restored.session_id == target
        assert restored.yolo is None
        assert not _session_yolo(stale.authority, stale.route, launch)
    finally:
        clear_session(stale.route)
        await _close(stale)


@pytest.mark.asyncio
async def test_a_foreign_route_target_with_history_still_refuses(tmp_path, monkeypatch):
    stale = await _stale_route(tmp_path, monkeypatch, 'foreign')
    try:
        reply = await _resume(stale.connection, stale.owner)
        assert reply['error']['message'] == 'admission_conflict', reply
        archived = await _mutate(stale.authority, stale.connection, 'child-2', 'archive', {'archived': True})
        assert archived['error']['message'] == 'admission_conflict', archived
    finally:
        await _close(stale)


@pytest.mark.asyncio
async def test_another_principal_still_refused(tmp_path, monkeypatch):
    stale = await _stale_route(tmp_path, monkeypatch, 'owner')
    intruder = _connection(stale.authority, 'intruder')
    try:
        reply = await _resume(intruder, stale.owner)
        assert reply['error']['message'] == 'permission_denied', reply
        archived = await _mutate(stale.authority, intruder, 'child-2', 'archive', {'archived': True})
        assert archived['error']['message'] == 'permission_denied', archived
        assert not stale.authority.persistence.sessions.get('child-2').archived
    finally:
        await intruder.close()
        await _close(stale)
