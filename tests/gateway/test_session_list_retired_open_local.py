"""A local session a background result ran while nobody viewed it stays in ``session.list``.

The last viewer drops (a sleeping laptop, a closed terminal); after the orphan grace the session is
closed (``ws_orphan_reap``) and leaves memory, listed in the stored scope. A finished background
process or async delegation then resumes it as a turn: the turn reopens the row (``ended_at``
cleared) and, ``RESTORED_IDLE_S`` later, the session leaves memory again without a new stamp. It was
then in neither scope: not in ``authority.sessions`` (the live feed) and not ended (the stored feed),
so the TUI switcher and every ``session.list`` client lost it until a restart, while the Desktop
sidebar (``/api/sessions``, straight from storage) still showed it.
"""
import asyncio
import contextlib
from types import SimpleNamespace

import pytest

from persistence_assembly import close_stores_under
from tests.fixtures.storage_read import session_row
from tests.waiting import async_wait_until

pytestmark = pytest.mark.usefixtures('authority_cwd_in_tmp')


async def _owner(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from persistence_assembly import open_persistence, profile_scope

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
    persistence = open_persistence(profile_scope(home=tmp_path))
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='owner',
                                                   persistence=persistence)
    return runner, authority


def _client(authority):
    """A native client (TUI, Desktop): the reader both ``session.list`` scopes serve."""
    from gateway.session_controls import AuthorityConnection
    return AuthorityConnection(authority, SimpleNamespace(write=lambda frame: None), {
        'provider': 'local', 'user_id': 'owner', 'profile_id': authority.profile_id,
        'instance_id': authority.instance_id})


async def _listed(client, sid):
    """The ``session.list`` scopes that offer *sid*, as the TUI switcher asks for both."""
    scopes = []
    for params in ({}, {'scope': 'stored'}):
        reply = await client.dispatch({'id': 1, 'method': 'session.list', 'params': params})
        assert 'result' in reply, reply
        if sid in {row['id'] for row in reply['result']['sessions']}:
            scopes.append(reply['result']['scope'])
    return scopes


def _capture_orphan_timer(monkeypatch):
    """The orphan grace's callback, fired by the test instead of after 300 s."""
    import gateway.session_viewer_close as viewer_close
    armed = []

    def call_later(loop, delay, callback):
        armed.append(callback)
        return loop.call_later(3600, callback)
    monkeypatch.setattr(viewer_close, '_call_later', call_later)
    return armed


def _create(authority, actor, source):
    """A canonical local session, its row relabelled by the routing peer refresh as a turn's write does
    (``session_a2a.storage_source``: interactive surfaces, ACP included, are stored as ``local``)."""
    from gateway.session_local import create_local_session
    ref = create_local_session(authority, actor, {
        'request_id': f'r-{source}', 'source': source, 'cwd': str(authority.persistence.scope.profile_dir),
        'model': 'fixture', 'toolsets': []})
    live = authority.sessions[ref.session_id]
    authority.runner.session_store._record_gateway_session_peer(ref.session_id, live.route, live.source)
    return ref


@pytest.mark.asyncio
async def test_session_a_process_exit_resumed_unviewed_stays_listed(tmp_path, monkeypatch):
    from gateway import session_retirement
    monkeypatch.setattr(session_retirement, 'RESTORED_IDLE_S', 0.05)
    armed = _capture_orphan_timer(monkeypatch)
    runner, authority = await _owner(tmp_path, monkeypatch)
    client = _client(authority)
    db = authority.persistence
    try:
        sid = _create(authority, client.actor, 'tui').session_id
        route = authority.sessions[sid].route
        # The viewer drops without closing; the orphan grace ends the row and the session leaves memory.
        viewer = _client(authority)
        assert 'result' in await viewer.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': sid}})
        await viewer.close()
        armed[-1]()
        await async_wait_until(lambda: sid not in authority.sessions, timeout=10, what='the orphan close to retire it')
        assert session_row(db, sid)['end_reason'] == 'ws_orphan_reap'
        assert await _listed(client, sid) == ['stored']

        # A background process exits: it resumes the unviewed parent as a turn, which reopens the row.
        turns = []

        async def turn(event):
            turns.append(event.text)
            return 'ok'
        monkeypatch.setattr(runner, '_handle_message', turn)
        evt = {'type': 'completion', 'session_id': 'proc_done', 'started_at': 1700000000.0, 'command': 'make',
               'exit_code': 0, 'output': 'RESULT_proc_done', 'session_key': route, 'parent_session_id': sid}
        assert await runner._deliver_completion_notification('[finished] RESULT_proc_done', evt) is True
        await async_wait_until(lambda: len(turns) == 1, timeout=10, what='the resumed turn')
        await async_wait_until(lambda: not db.admissions.list(session_id=sid), timeout=10, what='its settlement')
        assert session_row(db, sid)['ended_at'] is None, 'the turn reopened the row'

        # Idle again with nobody watching: the switcher's next poll (an authorize) arms the re-retire
        # timer, and the session leaves memory, its row still open.
        polls = []

        async def poll_live():
            while True:
                reply = await client.dispatch({'id': 1, 'method': 'session.list', 'params': {}})
                assert 'result' in reply, reply
                polls.append(reply)
                await asyncio.sleep(0)
        poller = asyncio.create_task(poll_live())
        try:
            await async_wait_until(lambda: sid not in authority.sessions or poller.done(), timeout=10,
                                   what='the restored session to retire despite listing polls')
            assert not poller.done(), poller.exception()
            assert polls, 'the switcher polled while the session idled'
        finally:
            poller.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await poller
        assert session_row(db, sid)['ended_at'] is None
        assert await _listed(client, sid) == ['stored'], 'the session vanished from both session.list scopes'

        # Offered means resumable: the switcher's pick brings it back.
        reply = await client.dispatch({'id': 2, 'method': 'session.resume', 'params': {'session_id': sid}})
        assert 'result' in reply, reply
        assert sid in authority.sessions
    finally:
        await client.close()
        close_stores_under(db.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('source, offered', [('tui', True), ('gui', True), ('cli', True),
                                             ('acp', False), ('tool', False), ('oneshot', False)])
async def test_retired_open_session_is_offered_only_for_picker_sources(tmp_path, monkeypatch, source, offered):
    """An ACP session ends on its own when its editor detaches, and ``tool``/``oneshot`` runs are not
    conversations a picker resumes: an open row retirement let go is not listed for them."""
    from gateway.session_retirement import retire_idle
    from gateway.session_viewer_close import _physical_target
    _runner, authority = await _owner(tmp_path, monkeypatch)
    client = _client(authority)
    try:
        sid = _create(authority, client.actor, source).session_id
        assert session_row(authority.persistence, sid)['source'] == ('local' if source in ('tui', 'gui', 'cli', 'acp')
                                                                      else source)
        assert retire_idle(authority, sid, authority.sessions[sid], _physical_target(authority, sid))
        assert sid in authority.retired_local and session_row(authority.persistence, sid)['ended_at'] is None
        assert await _listed(client, sid) == (['stored'] if offered else [])
    finally:
        await client.close()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_retired_open_session_is_not_offered_to_another_principal(tmp_path, monkeypatch):
    from gateway.session_controls import AuthorityConnection
    from gateway.session_retirement import retire_idle
    from gateway.session_viewer_close import _physical_target
    _runner, authority = await _owner(tmp_path, monkeypatch)
    owner = _client(authority)
    other = AuthorityConnection(authority, SimpleNamespace(write=lambda frame: None), {
        'provider': 'local', 'user_id': 'someone-else', 'profile_id': authority.profile_id,
        'instance_id': authority.instance_id})
    try:
        sid = _create(authority, owner.actor, 'tui').session_id
        assert retire_idle(authority, sid, authority.sessions[sid], _physical_target(authority, sid))
        assert await _listed(owner, sid) == ['stored']
        assert await _listed(other, sid) == []
    finally:
        await owner.close()
        await other.close()
        close_stores_under(authority.persistence.scope.profile_dir)
