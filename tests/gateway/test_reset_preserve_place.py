"""Opt-in local reset preserves the visible place, not the previous context."""
import pytest

from gateway.session_contract import SessionRef
from gateway.session_mutations import mutate_session
from persistence.conversation.sessions import SessionQuery, SessionWindow
from tests.fixtures.storage_read import session_row
from tests.gateway.test_local_reset_lineage_one_conversation import reset_lineage  # noqa: F401


@pytest.mark.asyncio
@pytest.mark.parametrize('pinned', [False, True])
@pytest.mark.usefixtures("reset_lineage")
async def test_reset_preserves_place_and_retains_history(request, pinned):
    t = request.getfixturevalue('reset_lineage')
    store = t.authority.persistence
    store.sessions.set_title(t.s1, 'My named place')
    store.sessions.set_pinned(t.s1, pinned)
    before = session_row(store, t.s0)
    params = dict(session_id=t.s0, request_id='fresh-here',
                  expected_revision=before['runtime_revision'],
                  expected_generation=before['runtime_generation'],
                  operation='reset', payload={'preserve_place': True})
    result = await mutate_session(t.authority, t.owner, SessionRef('default', t.s0), params)
    target = result['target_session_id']
    row = session_row(store, target)
    assert (row['title'], bool(row['pinned']), row['model'], row['cwd']) == (
        'My named place', pinned, 'fixture', session_row(store, t.s1)['cwd'])
    assert store.messages.read_transcript(target) == ()
    assert [m.content for m in store.messages.read_transcript(t.s1)] == ['after reset']
    assert session_row(store, t.s1)['title'] is None
    assert not session_row(store, t.s1)['pinned']
    assert await mutate_session(t.authority, t.owner, SessionRef('default', t.s0), params) == result


@pytest.mark.asyncio
@pytest.mark.usefixtures("reset_lineage")
async def test_empty_preserved_reset_is_listed_without_empty_drafts(request):
    from gateway.session_local import create_local_session
    t = request.getfixturevalue('reset_lineage')
    store = t.authority.persistence
    create_local_session(t.authority, t.owner, {'request_id': 'empty-draft', 'source': 'gui',
                                               'model': 'fixture', 'toolsets': []})
    before = session_row(store, t.s0)
    result = await mutate_session(t.authority, t.owner, SessionRef('default', t.s0), dict(
        session_id=t.s0, request_id='fresh-empty', expected_revision=before['runtime_revision'],
        expected_generation=before['runtime_generation'], operation='reset', payload={'preserve_place': True}))
    rows = store.sessions.list_sessions(SessionQuery(min_message_count=1), SessionWindow(limit=50))
    assert [r.as_list_row()['id'] for r in rows] == [result['target_session_id']]


@pytest.mark.asyncio
@pytest.mark.usefixtures("reset_lineage")
async def test_preserve_place_refuses_queued_work_without_rotating(request):
    from persistence.core.errors import AuthorityRefusal
    t = request.getfixturevalue('reset_lineage')
    store = t.authority.persistence
    store.admissions.admit(epoch=t.authority.epoch, principal_id=t.owner.subject,
                           session_id=t.s0, request_id='pending', payload={'text': 'queued'})
    before = session_row(store, t.s0)
    with pytest.raises(AuthorityRefusal, match='session_busy'):
        await mutate_session(t.authority, t.owner, SessionRef('default', t.s0), dict(
            session_id=t.s0, request_id='refused', expected_revision=before['runtime_revision'],
            expected_generation=before['runtime_generation'], operation='reset', payload={'preserve_place': True}))
    assert store.bindings.receipt(t.s0).entry['session_id'] == t.s1
    assert session_row(store, t.s0) == before


@pytest.mark.asyncio
@pytest.mark.parametrize('membership', ['assigned', 'detached', 'auto'])
@pytest.mark.parametrize('compressed', [False, True])
@pytest.mark.usefixtures("reset_lineage")
async def test_project_and_name_survive_repeated_resets(request, membership, compressed):
    from persistence import SessionId
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from tests.gateway.test_session_project_membership import _create_project
    t = request.getfixturevalue('reset_lineage')
    store = t.authority.persistence
    project = _create_project(store.scope.profile_dir, 'Fresh project')
    payload = {'state': membership, **({'project_id': project} if membership == 'assigned' else {})}
    row = session_row(store, t.s1)
    await mutate_session(t.authority, t.owner, SessionRef('default', t.s1), dict(
        session_id=t.s1, request_id='file-project', expected_revision=row['runtime_revision'],
        operation='sidebar', payload={'title': 'Named project chat', 'project_membership': payload}))
    if compressed:
        store.lineage.publish_compression_child(SessionId(t.s1), CompressionChild(session_id=SessionId('compressed'), source='gui'),
                                               (NewMessage(role='assistant', content='COMPRESSED_OLD_MARKER'),), require_compression_lease=False)
    expected_project = project if membership == 'assigned' else '' if membership == 'detached' else None
    for i in range(2):
        row = session_row(store, t.s0)
        result = await mutate_session(t.authority, t.owner, SessionRef('default', t.s0), dict(
            session_id=t.s0, request_id=f'repeat-{i}', expected_revision=row['runtime_revision'],
            expected_generation=row['runtime_generation'], operation='reset', payload={'preserve_place': True}))
        target = session_row(store, result['target_session_id'])
        assert (target['title'], target['project_id']) == ('Named project chat', expected_project)
        assert store.messages.read_transcript(result['target_session_id']) == ()
        assert [r.as_list_row()['id'] for r in store.sessions.list_sessions(SessionQuery(min_message_count=1), SessionWindow(limit=50))] == [target['id']]


@pytest.mark.asyncio
@pytest.mark.usefixtures("reset_lineage")
async def test_unique_title_conflict_rolls_back_entire_reset(request, monkeypatch):
    from persistence.core.errors import PermanentStoreError
    from gateway.session_local import create_local_session
    from persistence.sqlite.gateway import _local_lineage
    t = request.getfixturevalue('reset_lineage')
    store = t.authority.persistence
    sibling = create_local_session(t.authority, t.owner, {'request_id': 'sibling', 'source': 'gui', 'model': 'fixture', 'toolsets': []})
    store.sessions.set_title(sibling.session_id, 'Taken')
    store.sessions.set_title(t.s1, 'Keep this name')
    store.sessions.set_pinned(t.s1, True)
    before = [r.as_list_row() for r in store.sessions.list_sessions(SessionQuery(), SessionWindow(limit=50))]
    receipt_before = store.bindings.receipt(t.s0)
    original = _local_lineage._title_follows_head
    def conflict_after_transfer(conn, owner, head):
        original(conn, owner, head)
        conn.execute('UPDATE sessions SET title=? WHERE id=?', ('Taken', head))
    monkeypatch.setattr(_local_lineage, '_title_follows_head', conflict_after_transfer)
    row = session_row(store, t.s0)
    with pytest.raises(PermanentStoreError, match="UNIQUE constraint"):

        await mutate_session(t.authority, t.owner, SessionRef('default', t.s0), dict(
            session_id=t.s0, request_id='rollback', expected_revision=row['runtime_revision'],
            expected_generation=row['runtime_generation'], operation='reset', payload={'preserve_place': True}))
    assert [r.as_list_row() for r in store.sessions.list_sessions(SessionQuery(), SessionWindow(limit=50))] == before
    assert store.bindings.receipt(t.s0) == receipt_before
    assert not store.runtime.has_mutation_receipt(t.owner.subject, t.s0, 'rollback')


@pytest.mark.parametrize('payload', [{'preserve_place': 1}, {'preserve_place': None}, {'preserve_place': 'true'}, {'other': True}])
def test_reset_option_validation(payload):
    from persistence.authority.runtime import parse_mutation
    from persistence.core.errors import AuthorityRefusal
    with pytest.raises(AuthorityRefusal, match='invalid_params'):
        parse_mutation('reset', payload)



@pytest.mark.asyncio
@pytest.mark.usefixtures("reset_lineage")
async def test_resume_names_active_target_without_changing_historical_reads(request):
    from gateway.session_controls import _resume_transcript
    t = request.getfixturevalue('reset_lineage')
    store = t.authority.persistence
    before = session_row(store, t.s0)
    result = await mutate_session(t.authority, t.owner, SessionRef('default', t.s0), dict(
        session_id=t.s0, request_id='display-target', expected_revision=before['runtime_revision'],
        expected_generation=before['runtime_generation'], operation='reset', payload={'preserve_place': True}))
    ref = SessionRef('default', t.s0)
    snapshot = await t.authority.attach(t.owner, ref, history=True)
    reply = await _resume_transcript(t.authority, ref, snapshot, list(snapshot.history), False)
    assert reply['transcript_target'] == result['target_session_id']
    assert reply['messages'] == []
    assert store.lineage.resolve_resume_target(t.s0) == t.s0
    assert [m.content for m in store.messages.read_transcript(t.s0)] == ['before reset']


@pytest.mark.asyncio
@pytest.mark.usefixtures("reset_lineage")
async def test_active_display_uses_existing_owner_resolver_and_retains_stored_history(request, monkeypatch):
    from hermes_cli.web_routers import sessions
    t = request.getfixturevalue('reset_lineage')
    store = t.authority.persistence
    monkeypatch.setattr(sessions, '_with_db', lambda profile, callback, **kw: callback(store))
    active = await sessions.get_session_messages(t.s0, profile=None, limit=120, offset=0,
        order='latest', include_compacted=True, inline_images=False,
        tool_preview_chars=None, before_cursor=None)
    assert active['session_id'] == t.s0
    assert 'after reset' in str(active['messages'])
    assert 'before reset' not in str(active['messages'])
    assert [m.content for m in store.messages.read_transcript(t.s0)] == ['before reset']


@pytest.mark.asyncio
@pytest.mark.parametrize('pinned', [False, True])
@pytest.mark.parametrize('compressed', [False, True])
@pytest.mark.usefixtures('reset_lineage')
async def test_repeated_fresh_keeps_sidebar_identity(request, pinned, compressed):
    t = request.getfixturevalue('reset_lineage')
    store = t.authority.persistence
    from gateway.session_local import create_local_session
    from persistence import SessionId
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from persistence_assembly import open_persistence
    from tests.fixtures.storage_seed import seed_messages
    store.sessions.set_pinned(t.s1, pinned)
    siblings = [create_local_session(t.authority, t.owner, {
        'request_id': name, 'source': 'gui', 'model': 'fixture', 'toolsets': []
    }).session_id for name in ['Alpha', 'Charlie']]
    for name, sid in zip(['Alpha', 'Charlie'], siblings):
        store.sessions.set_title(sid, name)
        store.sessions.set_pinned(sid, True)
        seed_messages(store, sid, {'role': 'user', 'content': name})
    before_siblings = [session_row(store, sid) for sid in siblings]
    for i in range(3):
        if compressed:
            target = store.bindings.receipt(t.s0).entry['session_id']
            store.lineage.publish_compression_child(SessionId(target), CompressionChild(
                session_id=SessionId(f'compression-{i}'), source='gui'),
                (NewMessage(role='assistant', content='summary'),), require_compression_lease=False)
        before = session_row(store, t.s0)
        result = await mutate_session(t.authority, t.owner, SessionRef('default', t.s0), dict(
            session_id=t.s0, request_id=f'pin-identity-{i}', expected_revision=before['runtime_revision'],
            expected_generation=before['runtime_generation'], operation='reset', payload={'preserve_place': True}))
        rows = [r.as_list_row() for r in store.sessions.list_sessions(SessionQuery(min_message_count=1), SessionWindow(limit=50))]
        current = [row for row in rows if row['id'] not in siblings]
        assert len(current) == 1
        assert current[0]['id'] == result['target_session_id']
        assert current[0].get('_lineage_root_id') == t.s1
        assert bool(current[0]['pinned']) == pinned
        assert [session_row(store, sid) for sid in siblings] == before_siblings
        # A new persistence instance has no warm response/lineage cache.
        cold = open_persistence(store.scope)
        try:
            cold_rows = [r.as_list_row() for r in cold.sessions.list_sessions(
                SessionQuery(min_message_count=1), SessionWindow(limit=50))]
            assert cold_rows == rows
        finally:
            cold.close()
        seed_messages(store, result['target_session_id'], {'role': 'user', 'content': f'new reply {i}'})
        assert store.messages.read_transcript(result['target_session_id'])[-1].content == f'new reply {i}'


@pytest.mark.asyncio
@pytest.mark.usefixtures('reset_lineage')
async def test_regular_reset_after_preserving_place_keeps_original_semantics(request):
    t = request.getfixturevalue('reset_lineage')
    store = t.authority.persistence
    for i, payload in enumerate([{'preserve_place': True}, {}]):
        before = session_row(store, t.s0)
        result = await mutate_session(t.authority, t.owner, SessionRef('default', t.s0), dict(
            session_id=t.s0, request_id=f'regular-{i}', expected_revision=before['runtime_revision'],
            expected_generation=before['runtime_generation'], operation='reset', payload=payload))
    row = session_row(store, result['target_session_id'])
    assert not row['pinned']
    assert row['title'] is None
    assert '_preserve_place_root' not in row['model_config']
    rows = store.sessions.list_sessions(SessionQuery(), SessionWindow(limit=50))
    assert [r.as_list_row()['id'] for r in rows] == [row['id']]
    assert rows[0].as_list_row().get('_lineage_root_id') is None


@pytest.mark.asyncio
@pytest.mark.usefixtures('reset_lineage')
async def test_sidebar_write_targets_fresh_physical_row_atomically(request):
    t = request.getfixturevalue('reset_lineage')
    store = t.authority.persistence
    store.sessions.set_title(t.s1, 'Named place')
    store.sessions.set_pinned(t.s1, True)
    before = session_row(store, t.s0)
    fresh = await mutate_session(t.authority, t.owner, SessionRef('default', t.s0), dict(
        session_id=t.s0, request_id='metadata-fresh', expected_revision=before['runtime_revision'],
        expected_generation=before['runtime_generation'], operation='reset', payload={'preserve_place': True}))
    target = fresh['target_session_id']
    row = session_row(store, target)
    history_before = session_row(store, t.s1)
    params = dict(session_id=target, request_id='metadata-after-fresh', expected_revision=row['runtime_revision'],
                  operation='sidebar', payload={'title': 'Renamed place', 'pinned': False})
    result = await mutate_session(t.authority, t.owner, SessionRef('default', target), params)
    assert session_row(store, target)['title'] == 'Renamed place'
    assert not session_row(store, target)['pinned']
    assert session_row(store, t.s1) == history_before
    assert await mutate_session(t.authority, t.owner, SessionRef('default', target), params) == result
