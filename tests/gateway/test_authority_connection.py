"""Connection membership against the real authority and temporary SQLite."""
import asyncio
import sqlite3
from types import SimpleNamespace

import pytest

from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_contract import CANONICAL_GATEWAY_PROTOCOL
from gateway.session_controls import AuthorityConnection
from persistence.core.errors import DiskFull
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


@pytest.mark.asyncio
async def test_repeated_resume_and_close_preserve_only_live_memberships(tmp_path):
    db = storage_handle(tmp_path)
    try:
        seed_session(db, 's', 'test')
        epoch = db.runtime.begin_epoch(instance_id='test')
        authority = SessionAuthority(SimpleNamespace(), profile_id='test',
                                     instance_id='test', epoch=epoch, persistence=db)
        authority.sessions['s'] = LiveSession(None, 'route')
        first = AuthorityConnection(authority, object(), {'user_id': 'human'})
        peer = AuthorityConnection(authority, object(), {'user_id': 'human'})
        request = {'id': 1, 'method': 'session.resume', 'params': {'session_id': 's'}}
        for connection in (first, peer, first, first):
            result = (await connection.dispatch(request))['result']
            assert result['info'] == {'desktop_protocol': CANONICAL_GATEWAY_PROTOCOL, 'turn_started_at': None}
        members = authority.sessions['s'].subscribers
        assert len(members) == 2
        await first.close()
        assert list(members.values()) == [peer.actor]
        assert first.actor.transport_id not in authority.events
        await first.close()
        assert list(members.values()) == [peer.actor]
        await peer.close()
        assert not members and not authority.events
    finally:
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('deleted_first', [True, False])
async def test_close_after_a_subscribed_session_was_deleted_releases_every_membership(tmp_path, deleted_first):
    """Deletion evicts the live session before the viewer disconnects; teardown must still
    release the other subscription and the transport instead of raising not_found."""
    import tui_gateway.ws
    db = storage_handle(tmp_path)
    try:
        for sid in ('doomed', 'kept'):
            seed_session(db, sid, 'test')
        epoch = db.runtime.begin_epoch(instance_id='test')
        store = SimpleNamespace(_routing_persistence=storage_handle(tmp_path), retire_runtime_sessions=lambda ids: None)
        runner = SimpleNamespace(_draining=False, session_store=store, _evict_cached_agent=lambda route: None)
        authority = SessionAuthority(runner, profile_id='test', instance_id='test', epoch=epoch,
                                     persistence=db)
        runner.session_authority = authority  # the runtime owns this authority, so its delete passes the guard
        for sid in ('doomed', 'kept'):
            authority.sessions[sid] = LiveSession(None, sid + '-route')
        viewer = AuthorityConnection(authority, object(), {'user_id': 'human'})
        order = ['doomed', 'kept'] if deleted_first else ['kept', 'doomed']
        for sid in order:
            reply = await viewer.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': sid}})
            assert 'result' in reply, reply
        kept_members = authority.sessions['kept'].subscribers
        reply = await viewer.dispatch({'id': 2, 'method': 'session.mutate', 'params': {
            'session_id': 'doomed', 'request_id': 'delete', 'expected_revision': 0,
            'expected_generation': 0, 'operation': 'delete', 'payload': {}}})
        assert reply['result']['deleted_ids'] == ['doomed'], reply
        assert 'doomed' not in authority.sessions
        await viewer.close()
        assert not kept_members
        assert not viewer.subscriptions
        assert viewer.actor.transport_id not in authority.events
    finally:
        db.close()


@pytest.mark.asyncio
async def test_detach_releases_only_the_paired_subscription_without_stopping_execution(tmp_path):
    db = storage_handle(tmp_path)
    running = None
    viewer = observer = None
    try:
        for sid in ('a', 'b'):
            seed_session(db, sid, 'test')
        epoch = db.runtime.begin_epoch(instance_id='test')
        authority = SessionAuthority(SimpleNamespace(), profile_id='test',
                                     instance_id='test', epoch=epoch, persistence=db)
        for sid in ('a', 'b'):
            authority.sessions[sid] = LiveSession(None, sid + '-route')
        running = asyncio.create_task(asyncio.Event().wait())
        authority.sessions['a'].task = running
        viewer = AuthorityConnection(authority, object(), {
            'user_id': 'human', 'capabilities': ['session:read']})
        observer = AuthorityConnection(authority, object(), {
            'user_id': 'peer', 'capabilities': ['session:read']})

        a = (await viewer.dispatch({'id': 1, 'method': 'session.resume',
                                    'params': {'session_id': 'a'}}))['result']
        peer_a = (await observer.dispatch({'id': 1, 'method': 'session.resume',
                                           'params': {'session_id': 'a'}}))['result']
        b = (await viewer.dispatch({'id': 2, 'method': 'session.resume',
                                    'params': {'session_id': 'b'}}))['result']

        detached = await viewer.dispatch({'id': 3, 'method': 'session.detach', 'params': {
            'session_id': 'a', 'subscription_id': a['subscription_id']}})

        assert detached['result'] == {
            'session_id': 'a', 'subscription_id': a['subscription_id'], 'detached': True}
        assert authority.sessions['a'].task is running and not running.done()
        assert list(authority.sessions['a'].subscribers) == [peer_a['subscription_id']]
        assert list(authority.sessions['b'].subscribers) == [b['subscription_id']]
        assert viewer.subscriptions == {'b': b['subscription_id']}
    finally:
        if viewer is not None:
            await viewer.close()
        if observer is not None:
            await observer.close()
        if running is not None:
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)
        db.close()


@pytest.mark.asyncio
async def test_stale_or_mismatched_pair_reports_detached_false_and_keeps_the_live_token(tmp_path):
    db = storage_handle(tmp_path)
    viewer = observer = None
    try:
        for sid in ('s', 'other'):
            seed_session(db, sid, 'test')
        epoch = db.runtime.begin_epoch(instance_id='test')
        authority = SessionAuthority(SimpleNamespace(), profile_id='test',
                                     instance_id='test', epoch=epoch, persistence=db)
        for sid in ('s', 'other'):
            authority.sessions[sid] = LiveSession(None, sid + '-route')
        viewer = AuthorityConnection(authority, object(), {'user_id': 'human'})
        observer = AuthorityConnection(authority, object(), {'user_id': 'peer'})

        first = (await viewer.dispatch({'id': 1, 'method': 'session.resume',
                                        'params': {'session_id': 's'}}))['result']
        # Model an already-retired attachment before the same connection resumes S again.
        await authority.detach(viewer.actor, first['subscription_id'])
        second = (await viewer.dispatch({'id': 2, 'method': 'session.resume',
                                         'params': {'session_id': 's'}}))['result']
        peer = (await observer.dispatch({'id': 1, 'method': 'session.resume',
                                         'params': {'session_id': 's'}}))['result']
        other = (await viewer.dispatch({'id': 3, 'method': 'session.resume',
                                        'params': {'session_id': 'other'}}))['result']
        assert second['subscription_id'] != first['subscription_id']

        for session_id, token in (('s', first['subscription_id']),        # stale token
                                  ('other', second['subscription_id']),   # wrong session
                                  ('s', peer['subscription_id'])):        # another actor's token
            reply = await viewer.dispatch({'id': 4, 'method': 'session.detach', 'params': {
                'session_id': session_id, 'subscription_id': token}})
            assert reply['result'] == {'session_id': session_id, 'subscription_id': token,
                                       'detached': False}
        malformed = await viewer.dispatch({'id': 5, 'method': 'session.detach', 'params': ['s']})
        assert malformed['error']['data']['reason'] == 'invalid_params'

        assert viewer.subscriptions == {'s': second['subscription_id'],
                                        'other': other['subscription_id']}
        assert set(authority.sessions['s'].subscribers) == {
            second['subscription_id'], peer['subscription_id']}
        assert list(authority.sessions['other'].subscribers) == [other['subscription_id']]
    finally:
        if viewer is not None:
            await viewer.close()
        if observer is not None:
            await observer.close()
        db.close()


@pytest.mark.asyncio
async def test_a_sqlite_failure_keeps_the_wire_error_and_logs_its_cause(tmp_path, caplog):
    """Storage failures retain their client contract while leaving an operator diagnostic."""
    db = storage_handle(tmp_path)
    try:
        epoch = db.runtime.begin_epoch(instance_id='test')
        authority = SessionAuthority(SimpleNamespace(), profile_id='test', instance_id='test',
                                     persistence=db, epoch=epoch)

        class Connection(AuthorityConnection):
            def handlers(self):
                async def probe(ref, params):
                    raise sqlite3.OperationalError('database is locked')
                async def full(ref, params):
                    raise DiskFull('no space left on device')
                return {'session.storage_probe': probe, 'session.storage_full': full}

        connection = Connection(authority, object(), {'user_id': 'human'})
        with caplog.at_level('WARNING', logger='gateway.session_controls'):
            reply = await connection.dispatch({'id': 9, 'method': 'session.storage_probe', 'params': {
                'session_id': 'session-9'}})
        # A busy writer keeps its scope on the wire (same retryable 5001, distinct data.reason)
        # so a worker store re-probes it instead of latching a dead-store failure (run 1031).
        assert reply['error'] == {
            'code': 5001, 'message': 'storage_unavailable', 'data': {'reason': 'storage_contention'}}
        with caplog.at_level('WARNING', logger='gateway.session_controls'):
            reply = await connection.dispatch({'id': 10, 'method': 'session.storage_full', 'params': {
                'session_id': 'session-10'}})
        # Everything else stays the retryable storage failure (disk-full still names its cause).
        assert reply['error'] == {
            'code': 5001, 'message': 'storage_unavailable',
            'data': {'reason': 'storage_unavailable', 'cause': 'disk_full'}}
        assert any('session.storage_probe storage failure for profile=test session_id=' in record.getMessage()
                   and 'database is locked' in record.getMessage() for record in caplog.records)
        assert 'sqlite3.OperationalError: database is locked' in caplog.text
    finally:
        db.close()


@pytest.mark.asyncio
async def test_a_full_disk_is_named_beside_the_retryable_wire_error(tmp_path):
    """``storage_unavailable`` alone made the CLI blame the model connection. The reason stays (clients
    retry on it); ``cause`` tells them what to say."""
    db = storage_handle(tmp_path)
    try:
        epoch = db.runtime.begin_epoch(instance_id='test')
        authority = SessionAuthority(SimpleNamespace(), profile_id='test', instance_id='test',
                                     persistence=db, epoch=epoch)

        class Connection(AuthorityConnection):
            def handlers(self):
                async def write(ref, params):
                    raise sqlite3.OperationalError('database or disk is full')
                return {'session.full_disk_probe': write}

        connection = Connection(authority, object(), {'user_id': 'human'})
        reply = await connection.dispatch({'id': 9, 'method': 'session.full_disk_probe', 'params': {}})
        assert reply['error'] == {'code': 5001, 'message': 'storage_unavailable',
                                  'data': {'reason': 'storage_unavailable', 'cause': 'disk_full'}}
    finally:
        db.close()


@pytest.mark.asyncio
async def test_a_retrying_client_cannot_flood_the_log_with_storage_failures(tmp_path, caplog):
    """Clients retry on ``storage_unavailable``: each failure keeps one short line, the traceback comes
    once per method and error class, and a client-sized ``session_id`` is never copied whole."""
    db = storage_handle(tmp_path)
    try:
        epoch = db.runtime.begin_epoch(instance_id='test')
        authority = SessionAuthority(SimpleNamespace(), profile_id='test', instance_id='test',
                                     persistence=db, epoch=epoch)

        class Connection(AuthorityConnection):
            def handlers(self):
                async def probe(ref, params):
                    raise sqlite3.OperationalError('database is locked')
                return {'session.retry_probe': probe}

        connection = Connection(authority, object(), {'user_id': 'human'})
        with caplog.at_level('WARNING', logger='gateway.session_controls'):
            for _ in range(3):
                reply = await connection.dispatch({'id': 9, 'method': 'session.retry_probe', 'params': {
                    'session_id': 'x' * 100_000}})
                assert reply['error']['code'] == 5001
        failures = [record for record in caplog.records if 'storage failure' in record.getMessage()]
        assert [bool(record.exc_info) for record in failures] == [True, False, False]
        assert all(len(record.getMessage()) < 300 for record in failures), failures[0].getMessage()[:300]
        assert all('database is locked' in record.getMessage() for record in failures)
    finally:
        db.close()


@pytest.mark.asyncio
async def test_a_retired_authority_refuses_instead_of_reading_its_closed_store(tmp_path):
    """#166557: retirement closes the store reference; a socket still bound to it must get a typed
    refusal, not 'persistence handle used after close' on every session.list poll."""
    db = storage_handle(tmp_path)
    epoch = db.runtime.begin_epoch(instance_id='test')
    authority = SessionAuthority(SimpleNamespace(), profile_id='test', instance_id='test', epoch=epoch, persistence=db)
    viewer = AuthorityConnection(authority, object(), {'user_id': 'human'})
    request = {'id': 1, 'method': 'session.list', 'params': {'title': 'Bot Chat'}}
    assert 'result' in await viewer.dispatch(request)
    authority.retired = True
    db.close()
    reply = await viewer.dispatch(request)
    assert reply['error']['data'] == {'reason': 'runtime_retired'}, reply


@pytest.mark.asyncio
async def test_a_request_waiting_on_owner_scope_refuses_when_retired_mid_wait(tmp_path, monkeypatch):
    """If retirement closes the store while async_owner_scope prepares in a worker, dispatch rechecks."""
    from contextlib import asynccontextmanager
    import gateway.session_authorities as authorities

    db = storage_handle(tmp_path)
    epoch = db.runtime.begin_epoch(instance_id='test')
    authority = SessionAuthority(SimpleNamespace(), profile_id='test', instance_id='test', epoch=epoch, persistence=db)
    viewer = AuthorityConnection(authority, object(), {'user_id': 'human'})

    @asynccontextmanager
    async def retire_during_scope(_auth):
        authority.retired = True
        db.close()
        yield

    monkeypatch.setattr(authorities, 'async_owner_scope', retire_during_scope)
    reply = await viewer.dispatch({'id': 2, 'method': 'session.list', 'params': {'title': 'Bot Chat'}})
    assert reply['error']['data'] == {'reason': 'runtime_retired'}, reply
