"""Real HTTP and WS clients share the owner revision and retry receipt."""
import asyncio
import contextlib
import json
import socket
from types import SimpleNamespace

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, WebSocket
from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_controls import AuthorityConnection
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import session_row, transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tests.waiting import async_wait_until


@pytest.mark.asyncio
async def test_http_and_ws_clients_compete_for_one_revision(tmp_path, monkeypatch):
    from hermes_cli.web_routers.sessions import manage_router
    from hermes_cli import web_server as web
    monkeypatch.setattr(web, '_SESSION_TOKEN', 'fixture-token')
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    app = FastAPI()
    app.state.auth_required = False
    app.include_router(manage_router)
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, 'session-fixture', 'test')
        epoch = store.runtime.begin_epoch(instance_id='owner')
        authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id=str(tmp_path), instance_id='owner', epoch=epoch, persistence=storage_handle(tmp_path))
        authority.sessions['session-fixture'] = LiveSession(None, 'route')
        app.state.session_authority = authority

        @app.websocket('/ws')
        async def ws_route(ws: WebSocket):
            if ws.query_params.get('token') != 'fixture-token':
                await ws.close(code=4401)
                return
            await ws.accept()
            connection = AuthorityConnection(authority, object(), {'user_id': 'dashboard-token'})
            try:
                request = await ws.receive_json()
                await ws.send_json(await connection.dispatch(request))
            finally:
                await connection.close()

        listener = socket.socket()
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, lifespan='off', log_level='error'))
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with httpx.AsyncClient(base_url=f'http://127.0.0.1:{port}') as client:
                for _ in range(200):
                    if server.started:
                        break
                    await asyncio.sleep(.01)
                assert server.started
                body = {'request_id': 'edit', 'expected_revision': 0, 'title': 'Title', 'pinned': True}
                first = await client.patch('/api/sessions/session-fixture?token=fixture-token', json=body, headers={'Authorization': 'Bearer fixture-token'})
                assert first.status_code == 200, first.text
                assert first.json()['revision'] == 1
                assert first.json()['ok'] is True
                import websockets
                async with websockets.connect(f'ws://127.0.0.1:{port}/ws?token=fixture-token') as ws:
                    await ws.send(json.dumps({'id': 1, 'method': 'session.mutate', 'params': {
                        'session_id': 'session-fixture', 'request_id': 'competitor', 'expected_revision': 0,
                        'operation': 'sidebar', 'payload': {'title': 'Stale'}}}))
                    competing = json.loads(await ws.recv())
                    assert competing['error']['message'] == 'revision_conflict'
                retry = await client.patch('/api/sessions/session-fixture?token=fixture-token', json=body, headers={'Authorization': 'Bearer fixture-token'})
                assert retry.json() == first.json()
                denied = await client.patch('/api/sessions/session-fixture', json=body)
                assert denied.status_code == 401
                foreign = await client.patch('/api/sessions/session-fixture?token=fixture-token', json=body | {'profile': 'other'}, headers={'Authorization': 'Bearer fixture-token'})
                assert foreign.status_code in (400, 403, 404)
                assert session_row(store, 'session-fixture')['runtime_revision'] == 1
                assert session_row(store, 'session-fixture')['title'] == 'Title'
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, 10)
            listener.close()


@pytest.mark.asyncio
async def test_http_import_and_delete_keep_atomic_receipts(tmp_path, monkeypatch):
    from hermes_cli.web_routers.sessions import manage_router
    from hermes_cli import web_server as web
    monkeypatch.setattr(web, '_SESSION_TOKEN', 'fixture-token')
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    app = FastAPI()
    app.state.auth_required = False
    app.include_router(manage_router)
    with open_persistence(profile_scope(home=tmp_path)) as store:
        epoch = store.runtime.begin_epoch(instance_id='owner')
        authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id=str(tmp_path), instance_id='owner', epoch=epoch, persistence=storage_handle(tmp_path))
        app.state.session_authority = authority
        headers = {'Authorization': 'Bearer fixture-token'}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost', headers=headers) as client:
            body = {'request_id': 'import', 'expected_revision': 0,
                    'sessions': [{'id': 'imported-session', 'source': 'cli', 'messages': [{'role': 'user', 'content': 'keep'}]}]}
            raw_holder(store)._execute_write(lambda c: c.execute("CREATE TRIGGER fail_receipt BEFORE INSERT ON state_meta WHEN NEW.key LIKE 'gateway.mutation.%' BEGIN SELECT RAISE(ABORT, 'receipt failed'); END"))
            failed = await client.post('/api/sessions/import', json=body)
            assert failed.status_code == 503, failed.text
            assert session_row(store, 'imported-session') is None
            raw_holder(store)._execute_write(lambda c: c.execute('DROP TRIGGER fail_receipt'))
            imported = await client.post('/api/sessions/import', json=body)
            assert imported.status_code == 200, imported.text
            assert (await client.post('/api/sessions/import', json=body)).json() == imported.json()
            authority.sessions['imported-session'] = LiveSession(None, 'route')
            query = {'request_id': 'delete', 'expected_revision': imported.json()['revision'], 'expected_generation': 0}
            deleted = await client.delete('/api/sessions/imported-session', params=query)
            assert deleted.status_code == 200, deleted.text
            assert deleted.json()['deleted_ids'] == ['imported-session']
            assert (await client.delete('/api/sessions/imported-session', params=query)).json() == deleted.json()
            assert session_row(store, 'imported-session') is None


@pytest.mark.asyncio
async def test_delete_reports_already_absent_only_for_rows_that_are_gone(tmp_path, monkeypatch):
    """M3: the authority also answers ``not_found`` for an EXISTING cold row it will not restore
    for this caller (an unbound API-server row is mounted for its owner only). That is not an
    idempotent success — Desktop would drop the row and it reappears on reload. Only a genuinely
    absent id is ``already_absent``."""
    from gateway.session_contract import SessionActor
    from hermes_cli.web_routers.sessions import manage_router
    from hermes_cli import web_server as web
    import hermes_cli.web_server_sessions as web_sessions
    monkeypatch.setattr(web, '_SESSION_TOKEN', 'fixture-token')
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    app = FastAPI()
    app.state.auth_required = False
    app.include_router(manage_router)
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, 'cold-api', 'api_server', chat_id='cold-api', session_key='agent:main:api:cold')
        epoch = store.runtime.begin_epoch(instance_id='owner')
        authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id=str(tmp_path),
                                     instance_id='owner', epoch=epoch, persistence=storage_handle(tmp_path))
        login = SessionActor('basic:alice', str(tmp_path), frozenset({'session:read', 'session:control'}), 'http')
        monkeypatch.setattr(web_sessions, '_session_mutation_context', lambda request, profile: (authority, login))
        query = {'request_id': 'delete', 'expected_revision': 0, 'expected_generation': 0}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost',
                                     headers={'Authorization': 'Bearer fixture-token'}) as client:
            unrestorable = await client.delete('/api/sessions/cold-api', params=query)
            gone = await client.delete('/api/sessions/never-existed', params=query)
        assert unrestorable.status_code == 404 and unrestorable.json()['detail'] == 'not_found', unrestorable.text
        assert session_row(store, 'cold-api') is not None
        assert gone.status_code == 200 and gone.json() == {'ok': True, 'already_absent': True}, gone.text



async def _dashboard(tmp_path, monkeypatch, sid, source='cron', **row):
    """The dashboard router over a composed owner holding one cold routeless row; its actor is the real
    ``_session_mutation_context`` operator, never a native transport."""
    app, store = _dashboard_app(tmp_path, monkeypatch, sid, source, **row)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost',
                               headers={'Authorization': 'Bearer fixture-token'})
    return client, store


def _dashboard_app(tmp_path, monkeypatch, sid, source, **row):
    from hermes_cli.web_routers.sessions import manage_router
    from hermes_cli import web_server as web
    monkeypatch.setattr(web, '_SESSION_TOKEN', 'fixture-token')
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    app = FastAPI()
    app.state.auth_required = False
    app.include_router(manage_router)
    store = storage_handle(tmp_path)
    seed_session(store, sid, source, model='m-old', **row)
    app.state.session_authority = SessionAuthority(
        SimpleNamespace(_draining=False), profile_id=str(tmp_path), instance_id='owner',
        epoch=store.runtime.begin_epoch(instance_id='owner'), persistence=store)
    return app, store


FENCE = {'request_id': 'r1', 'expected_revision': 0, 'expected_generation': 0}


@pytest.mark.asyncio
@pytest.mark.parametrize('row', [{}, {'user_id': 'cron-owner'}], ids=['unowned', 'cron-principal'])
async def test_the_dashboard_deletes_and_archives_a_finished_cron_run(tmp_path, monkeypatch, row):
    """#143845: the history claim check refused an operator's delete/archive of a cron run's row."""
    client, store = await _dashboard(tmp_path, monkeypatch, 'cron_a', **row)
    seed_session(store, 'cron_b', 'cron', **row)
    async with client:
        archived = await client.patch('/api/sessions/cron_b', json={**FENCE, 'archived': True})
        deleted = await client.delete('/api/sessions/cron_a', params=FENCE)
    assert archived.status_code == 200 and session_row(store, 'cron_b')['archived'] == 1, archived.text
    assert deleted.status_code == 200 and session_row(store, 'cron_a') is None, deleted.text


@pytest.mark.asyncio
@pytest.mark.parametrize('source,row', [('cron', {'user_id': 'uid:999999'}), ('webui', {})],
                         ids=['foreign-stamp', 'non-cron'])
async def test_the_dashboard_still_refuses_other_cold_history(tmp_path, monkeypatch, source, row):
    """Knowing an old id is not ownership: a person's stamp or a non-cron row stays refused."""
    client, store = await _dashboard(tmp_path, monkeypatch, 'cron_a', source=source, **row)
    async with client:
        reply = await client.delete('/api/sessions/cron_a', params=FENCE)
    assert reply.status_code == 403 and reply.json()['detail'] == 'permission_denied', reply.text
    assert session_row(store, 'cron_a') is not None


@contextlib.asynccontextmanager
async def _loopback(app):
    """*app* served by uvicorn on a real loopback socket, and an authenticated client for it."""
    listener = socket.socket()
    listener.bind(('127.0.0.1', 0))
    server = uvicorn.Server(uvicorn.Config(app, lifespan='off', log_level='error'))
    task = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        await async_wait_until(lambda: server.started, timeout=10)
        async with httpx.AsyncClient(base_url=f'http://127.0.0.1:{listener.getsockname()[1]}',
                                     headers={'Authorization': 'Bearer fixture-token'}) as client:
            yield client
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, 10)
        listener.close()


# A pre-routing messaging row: its platform user id, and no session_key, chat_id, origin or binding.
TELEGRAM_ROW = {'user_id': '100200300'}
ROUTE_COLUMNS = ('source', 'user_id', 'session_key', 'chat_id', 'origin_json', 'profile_name')


@pytest.mark.asyncio
async def test_the_dashboard_archives_restores_and_pins_an_old_telegram_transcript(tmp_path, monkeypatch):
    """An old Telegram row the read gate mounts for the operator answered ``permission_denied`` to the
    sidebar's archive until the chat was opened: the history claim check wanted native proof for a
    metadata flag that claims nothing. The edits flag the row only; its identity and transcript stay."""
    app, store = _dashboard_app(tmp_path, monkeypatch, 'tg-old', 'telegram', **TELEGRAM_ROW)
    seed_messages(store, 'tg-old', {'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'})
    before = session_row(store, 'tg-old')
    messages = transcript_rows(store, 'tg-old')
    async with _loopback(app) as client:
        replies = []
        for request_id, edit in (('archive', {'archived': True}), ('restore', {'archived': False}),
                                 ('pin', {'pinned': True})):
            reply = await client.patch('/api/sessions/tg-old', json={
                **FENCE, 'request_id': request_id, 'expected_revision': session_row(store, 'tg-old')['runtime_revision'],
                **edit})
            replies.append((request_id, reply.status_code, reply.text))
            assert reply.status_code == 200, replies
            if request_id == 'archive':
                assert session_row(store, 'tg-old')['archived'] == 1
    after = session_row(store, 'tg-old')
    assert (after['archived'], after['pinned']) == (0, 1)
    assert {k: after[k] for k in ROUTE_COLUMNS} == {k: before[k] for k in ROUTE_COLUMNS}
    assert transcript_rows(store, 'tg-old') == messages and len(messages) == 2
    assert store.bindings.history_binding('tg-old') is None  # nothing was claimed


def _login(monkeypatch, tmp_path, capabilities):
    """A signed-in caller without the operator capability."""
    import hermes_cli.web_server_sessions as web_sessions
    from gateway.session_contract import SessionActor
    real = web_sessions._session_mutation_context

    def context(request, profile):
        authority, _ = real(request, profile)
        return authority, SessionActor('basic:alice', str(tmp_path), frozenset(capabilities), 'http')
    monkeypatch.setattr(web_sessions, '_session_mutation_context', context)


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['not-operator', 'foreign-profile-row', 'foreign-import-binding', 'delete'])
async def test_the_dashboard_still_refuses_other_telegram_history_edits(tmp_path, monkeypatch, case):
    """Only the operator's own-profile archive and pin of a messaging row nobody else bound pass: a caller
    without the operator capability, another profile's row, a row another principal's import bound, and a
    delete (which takes the lineage) keep the claim check's refusal, and the row is left as it was."""
    row = {**TELEGRAM_ROW, **({'profile_name': 'other-profile'} if case == 'foreign-profile-row' else {})}
    app, store = _dashboard_app(tmp_path, monkeypatch, 'tg-old', 'telegram', **row)
    if case == 'not-operator':
        _login(monkeypatch, tmp_path, {'session:read', 'session:control', 'session:create'})
    if case == 'foreign-import-binding':
        from persistence.sqlite.authority._binding_history import BINDING_PREFIX
        raw_holder(store)._write_sql('INSERT INTO state_meta(key,value) VALUES(?,?)',
                                     (BINDING_PREFIX + 'tg-old', json.dumps([str(tmp_path), 'uid:999999'])))
    before = session_row(store, 'tg-old')
    async with _loopback(app) as client:
        if case == 'delete':
            reply = await client.delete('/api/sessions/tg-old', params=FENCE)
        else:
            reply = await client.patch('/api/sessions/tg-old', json={**FENCE, 'archived': True})
    assert reply.status_code == 403 and reply.json()['detail'] == 'permission_denied', reply.text
    assert session_row(store, 'tg-old') == before
