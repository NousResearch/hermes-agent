"""The TUI's close of a canonical session stamps the row as main's sidecar did (PR #106742 rows 28/35/38).

Main's TUI closed its session on ``/new`` / resume-switch (``tui_close``) and on exit (``tui_shutdown``),
and the picker then listed it as resumable rather than live. On the canonical owner the TUI detaches with
that ``end_reason``; the owner stamps it only when no other viewer remains and the FIFO is idle, and the
picker's live feed drops a closed, idle, unviewed session into the stored (resumable) feed.
"""
from types import SimpleNamespace

import pytest
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session


async def _owner(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_load_gateway_config', lambda config_path=None: {'platform_toolsets': {'cli': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='owner')
    return store.persistence, authority


def _native(authority, tmp_path):
    from gateway.session_controls import AuthorityConnection
    return AuthorityConnection(authority, SimpleNamespace(write=lambda frame: None), {
        'provider': 'local', 'user_id': 'native', 'profile_id': str(tmp_path), 'instance_id': 'owner'})


async def _call(conn, method, **params):
    reply = await conn.dispatch({'id': 1, 'method': method, 'params': params})
    assert 'result' in reply, reply
    return reply['result']


@pytest.mark.asyncio
@pytest.mark.parametrize('reason', ['tui_close', 'tui_shutdown'])
async def test_tui_detach_stamps_end_reason_and_moves_row_to_resumable(tmp_path, monkeypatch, reason):
    db, authority = await _owner(tmp_path, monkeypatch)
    seed_session(db, 'old-tui', 'tui', model='fake-model', cwd=str(tmp_path))
    seed_messages(db, 'old-tui', {'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'})
    viewer = _native(authority, tmp_path)
    resumed = await _call(viewer, 'session.resume', session_id='old-tui')
    # Opening a closed chat reopens it only on the first turn; reopen to model an active session.
    db.sessions.reopen('old-tui')
    live = await _call(viewer, 'session.list')
    assert [(r['id'], r['model']) for r in live['sessions']] == [('old-tui', 'fake-model')]

    # A second viewer holds the session open: no stamp.
    other = _native(authority, tmp_path)
    second = await _call(other, 'session.resume', session_id='old-tui')
    out = await _call(viewer, 'session.detach', session_id='old-tui',
                      subscription_id=resumed['subscription_id'], end_reason=reason)
    assert out['detached'] is True
    assert session_row(db, 'old-tui')['end_reason'] is None

    await _call(other, 'session.detach', session_id='old-tui',
                subscription_id=second['subscription_id'], end_reason=reason)
    row = session_row(db, 'old-tui')
    assert (row['end_reason'], row['ended_at'] is not None, row['source']) == (reason, True, 'tui')

    fresh = _native(authority, tmp_path)
    assert (await _call(fresh, 'session.list'))['sessions'] == []
    stored = await _call(fresh, 'session.list', scope='stored')
    assert [r['id'] for r in stored['sessions']] == ['old-tui']


@pytest.mark.asyncio
async def test_plain_detach_never_stamps(tmp_path, monkeypatch):
    db, authority = await _owner(tmp_path, monkeypatch)
    seed_session(db, 'old-tui', 'tui', model='fake-model', cwd=str(tmp_path))
    seed_messages(db, 'old-tui', {'role': 'user', 'content': 'q'})
    viewer = _native(authority, tmp_path)
    resumed = await _call(viewer, 'session.resume', session_id='old-tui')
    await _call(viewer, 'session.detach', session_id='old-tui', subscription_id=resumed['subscription_id'])
    assert session_row(db, 'old-tui')['end_reason'] is None


@pytest.mark.asyncio
async def test_a_closed_session_stays_in_the_stored_picker_after_a_restart(tmp_path, monkeypatch):
    from gateway.session_local import create_local_session

    db, authority = await _owner(tmp_path, monkeypatch)
    viewer = _native(authority, tmp_path)
    sid = create_local_session(authority, viewer.actor, {
        'request_id': 'r1', 'source': 'tui', 'cwd': str(tmp_path), 'model': 'm', 'toolsets': []}).session_id
    seed_messages(db, sid, {'role': 'user', 'content': 'q'})
    resumed = await _call(viewer, 'session.resume', session_id=sid)
    await _call(viewer, 'session.detach', session_id=sid, subscription_id=resumed['subscription_id'],
                end_reason='tui_close')

    _, restarted = await _owner(tmp_path, monkeypatch)  # the gateway restarts
    stored = await _call(_native(restarted, tmp_path), 'session.list', scope='stored')
    assert [row['id'] for row in stored['sessions']] == [sid]
    assert sid not in restarted.sessions  # the listing restored nothing


async def _open_blank_tui(authority, viewer, tmp_path, key):
    from gateway.session_local import create_local_session

    sid = create_local_session(authority, viewer.actor, {
        'request_id': key, 'source': 'tui', 'cwd': str(tmp_path), 'model': 'm', 'toolsets': []}).session_id
    resumed = await _call(viewer, 'session.resume', session_id=sid)
    return sid, resumed


@pytest.mark.asyncio
@pytest.mark.parametrize('reason', ['tui_close', 'tui_shutdown'])
async def test_abandoned_tui_start_skips_the_picker_but_remains_addressable(tmp_path, monkeypatch, reason):
    _, authority = await _owner(tmp_path, monkeypatch)
    viewer = _native(authority, tmp_path)
    sid, opened = await _open_blank_tui(authority, viewer, tmp_path, 'blank')
    assert [r['id'] for r in (await _call(viewer, 'session.list'))['sessions']] == [sid]
    await _call(viewer, 'session.detach', session_id=sid, subscription_id=opened['subscription_id'], end_reason=reason)

    assert (await _call(viewer, 'session.list', scope='stored'))['sessions'] == []
    _, restarted = await _owner(tmp_path, monkeypatch)
    picker = _native(restarted, tmp_path)
    assert (await _call(picker, 'session.list', scope='stored', picker=True))['sessions'] == []
    assert (await _call(picker, 'session.list', scope='stored', query=sid[:12]))['sessions'] == []
    found = await _call(picker, 'session.list', scope='stored', query=sid)
    assert [r['id'] for r in found['sessions']] == [sid]
    assert sid not in restarted.sessions
    assert (await _call(picker, 'session.resume', session_id=sid))['subscription_id']


@pytest.mark.asyncio
async def test_empty_tui_sessions_with_a_title_or_pin_keep_their_place(tmp_path, monkeypatch):
    _, authority = await _owner(tmp_path, monkeypatch)
    viewer = _native(authority, tmp_path)
    ids = {}
    for key, operation, payload in (
        ('named', 'rename', {'title': 'Save for tomorrow'}),
        ('pinned', 'sidebar', {'pinned': True}),
        ('blank', None, {}),
    ):
        sid, opened = await _open_blank_tui(authority, viewer, tmp_path, key)
        ids[key] = sid
        if operation:
            await _call(viewer, 'session.mutate', session_id=sid, request_id='edit-' + key,
                        operation=operation, payload=payload, expected_revision=opened['revision'])
        await _call(viewer, 'session.detach', session_id=sid, subscription_id=opened['subscription_id'],
                    end_reason='tui_shutdown')

    _, restarted = await _owner(tmp_path, monkeypatch)
    picker = _native(restarted, tmp_path)
    stored = await _call(picker, 'session.list', scope='stored', picker=True)
    assert {r['id'] for r in stored['sessions']} == {ids['named'], ids['pinned']}
    page = await _call(picker, 'session.list', scope='stored', limit=1, picker=True)
    assert len(page['sessions']) == 1 and page['next_cursor']
    more = await _call(picker, 'session.list', scope='stored', limit=1, picker=True, cursor=page['next_cursor'])
    assert [r['id'] for r in page['sessions'] + more['sessions']] == [r['id'] for r in stored['sessions']]
    assert more['next_cursor'] is None
