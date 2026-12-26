"""A standalone dashboard's store maintenance (bulk delete, delete empty, prune) while a gateway owns the home.

With ``dashboard.sessions`` unset (gateway) a dashboard starts this home's gateway, so the exclusive
maintenance lock those routes take is always refused: the owner runs them (``session.prune``) and the
dashboard never writes beside it. With no gateway the routes keep the lock and run locally, as before.
The owner end is the production ``AuthorityConnection`` dispatch on a real store; the held lock is a real
``ProfileOwnership`` reservation, as a running gateway holds it.
"""
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from gateway.runtime_ownership import ProfileOwnership
from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_controls import AuthorityConnection
from hermes_cli.web_models import BulkDeleteSessions, SessionPrune
from hermes_cli.web_routers import sessions as routes
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session


def _ended(handle, sid, days):
    at = time.time() - days * 86400

    def write(conn):
        conn.execute('UPDATE sessions SET started_at=?, last_activity_at=?, ended_at=? WHERE id=?', (at, at, at, sid))
        conn.execute('UPDATE messages SET timestamp=? WHERE session_id=?', (at, sid))
    raw_holder(handle)._execute_write(write)


@pytest.fixture
def home(monkeypatch, tmp_path):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    handle = open_persistence(profile_scope(home=tmp_path))
    epoch = handle.runtime.begin_epoch(instance_id='owner')
    retired = []
    runner = SimpleNamespace(_draining=False, session_store=SimpleNamespace(retire_runtime_sessions=retired.extend))
    authority = SessionAuthority(runner, profile_id=str(tmp_path), instance_id='owner', epoch=epoch,
                                 persistence=handle)
    for sid, days, text in (('picked', 200, 'a'), ('kept', 1, 'b'), ('old', 200, 'c'), ('empty', 2, None)):
        seed_session(handle, sid, 'cli')
        if text:
            seed_messages(handle, sid, {'role': 'user', 'content': text})
        _ended(handle, sid, days)
    authority.sessions['picked'] = LiveSession(None, 'route-picked')  # resident in the owner's memory
    calls = []

    @asynccontextmanager
    async def owner_socket(endpoint=None, subject=None, **_):
        calls.append((endpoint, subject))
        identity = {'user_id': 'local-operator', 'provider': 'local', 'profile_id': authority.profile_id,
                    'instance_id': authority.instance_id, 'native_bootstrap': True,
                    'capabilities': ['session:create', 'session:read', 'session:submit', 'session:control']}
        connection = AuthorityConnection(authority, object(), identity, operator=True)

        async def rpc(method, _timeout=None, **params):
            from hermes_cli.gateway_client import rpc_error
            frame = await connection.dispatch({'id': 1, 'method': method, 'params': params})
            if 'error' in frame:
                raise rpc_error(frame['error'])
            return frame['result']
        try:
            yield SimpleNamespace(rpc=rpc)
        finally:
            await connection.close()

    from hermes_cli import gateway_client, gateway_runtime
    monkeypatch.setattr(gateway_client, 'connect_gateway', owner_socket)
    state = SimpleNamespace(endpoint=object(), state=None, reason_code=None)  # an endpoint pinned to its own home
    monkeypatch.setattr(gateway_runtime, 'discover_gateway_endpoint',
                        lambda home, **_: SimpleNamespace(state=state.state or ('ready' if state.endpoint else 'absent'),
                                                          endpoint=state.endpoint, reason_code=state.reason_code,
                                                          detail=None))
    with handle:
        yield SimpleNamespace(handle=handle, authority=authority, retired=retired, calls=calls, state=state,
                              path=tmp_path)


@pytest.fixture
def owned(home):
    """The gateway's own reservation on the home, held as a running gateway holds it."""
    owner = ProfileOwnership()
    owner.reserve([home.path])
    try:
        yield home
    finally:
        owner.release(home.path)


@pytest.mark.asyncio
async def test_bulk_delete_under_a_gateway_is_run_by_the_owner(owned):
    result = await routes.bulk_delete_sessions_endpoint(BulkDeleteSessions(ids=['picked'], profile=None))
    assert result == {'ok': True, 'deleted': 1, 'skipped_active': []}
    assert session_row(owned.handle, 'picked') is None and session_row(owned.handle, 'kept') is not None
    assert 'picked' not in owned.authority.sessions and owned.retired == ['picked']
    assert owned.calls and owned.calls[0][1] is None  # the local operator's own ticket


@pytest.mark.asyncio
@pytest.mark.parametrize('gateway', [True, False], ids=['owner', 'offline'])
async def test_a_bulk_delete_skips_a_chat_with_queued_work_and_deletes_the_rest(home, gateway):
    from persistence.sqlite.authority._admission_store import admit_session_input
    admit_session_input(raw_holder(home.handle), epoch=home.authority.epoch, principal_id='human',
                        session_id='old', request_id='queued', payload={'text': 'x'})
    owner = ProfileOwnership()
    if gateway:
        owner.reserve([home.path])
    try:
        result = await routes.bulk_delete_sessions_endpoint(BulkDeleteSessions(ids=['picked', 'old'], profile=None))
    finally:
        if gateway:
            owner.release(home.path)
    assert result == {'ok': True, 'deleted': 1, 'skipped_active': ['old']} and bool(home.calls) is gateway
    assert session_row(home.handle, 'picked') is None and session_row(home.handle, 'old') is not None


@pytest.mark.asyncio
@pytest.mark.parametrize('gateway', [True, False], ids=['owner', 'offline'])
async def test_a_bulk_delete_scrubs_the_deleted_chats_files_only(home, gateway):
    """A row-only bulk delete left ``request_dump_<id>_*.json`` (full request bodies) and the older
    ``session_<id>.json`` snapshot readable after the user removed the chat (#55088, #60207)."""
    sessions_dir = home.path / 'sessions'
    sessions_dir.mkdir(exist_ok=True)
    files = {sid: [sessions_dir / name for name in (f'session_{sid}.json', f'{sid}.jsonl', f'request_dump_{sid}_1.json')]
             for sid in ('picked', 'kept')}
    for path in files['picked'] + files['kept']:
        path.write_text('{}', encoding='utf-8')
    owner = ProfileOwnership()
    if gateway:
        owner.reserve([home.path])
    try:
        result = await routes.bulk_delete_sessions_endpoint(BulkDeleteSessions(ids=['picked'], profile=None))
    finally:
        if gateway:
            owner.release(home.path)
    assert result['deleted'] == 1 and bool(home.calls) is gateway
    assert not any(path.exists() for path in files['picked'])
    assert all(path.exists() for path in files['kept'])


@pytest.mark.asyncio
async def test_delete_empty_under_a_gateway_is_run_by_the_owner(owned):
    assert await routes.delete_empty_sessions_endpoint(profile=None) == {'ok': True, 'deleted': 1}
    assert session_row(owned.handle, 'empty') is None and session_row(owned.handle, 'kept') is not None


@pytest.mark.asyncio
async def test_prune_under_a_gateway_is_run_by_the_owner(owned):
    result = await routes.prune_sessions_endpoint(SessionPrune(older_than_days=90, profile=None))
    assert result == {'ok': True, 'removed': 2, 'skipped_open': 0}
    assert session_row(owned.handle, 'old') is None and session_row(owned.handle, 'picked') is None
    assert session_row(owned.handle, 'kept') is not None


@pytest.mark.asyncio
async def test_an_attribute_only_prune_under_a_gateway_deletes_what_the_preview_listed(owned):
    """An attribute filter alone lifts the age bound (``_prune_plan``); the owner must not put the 90-day default back."""
    seed_session(owned.handle, 'cron-recent', 'cron')
    seed_messages(owned.handle, 'cron-recent', {'role': 'user', 'content': 'x'})
    _ended(owned.handle, 'cron-recent', 3)
    preview = await routes.prune_sessions_endpoint(SessionPrune(source='cron', profile=None, dry_run=True))
    result = await routes.prune_sessions_endpoint(SessionPrune(source='cron', profile=None))
    assert preview['matched'] == result['removed'] == 1 and owned.calls
    assert session_row(owned.handle, 'cron-recent') is None and session_row(owned.handle, 'kept') is not None


@pytest.mark.asyncio
async def test_an_attribute_only_prune_with_no_gateway_deletes_the_same_rows(home):
    seed_session(home.handle, 'cron-recent', 'cron')
    seed_messages(home.handle, 'cron-recent', {'role': 'user', 'content': 'x'})
    _ended(home.handle, 'cron-recent', 3)
    preview = await routes.prune_sessions_endpoint(SessionPrune(source='cron', profile=None, dry_run=True))
    result = await routes.prune_sessions_endpoint(SessionPrune(source='cron', profile=None))
    assert preview['matched'] == result['removed'] == 1 and not home.calls
    assert session_row(home.handle, 'cron-recent') is None and session_row(home.handle, 'kept') is not None


@pytest.mark.asyncio
async def test_a_bad_prune_cutoff_is_refused_before_the_owner_is_asked(owned):
    with pytest.raises(HTTPException) as refused:
        await routes.prune_sessions_endpoint(SessionPrune(older_than_days=0, profile=None))
    assert refused.value.status_code == 400 and not owned.calls


@pytest.mark.asyncio
async def test_a_held_lock_with_no_reachable_owner_keeps_the_refusal(owned):
    owned.state.endpoint = None
    with pytest.raises(HTTPException) as refused:
        await routes.bulk_delete_sessions_endpoint(BulkDeleteSessions(ids=['picked'], profile=None))
    assert refused.value.status_code == 409 and 'maintenance refused' in refused.value.detail
    assert session_row(owned.handle, 'picked') is not None and not owned.calls


@pytest.mark.asyncio
@pytest.mark.parametrize('state, reason, expected', [
    ('starting', None, 'owner_unavailable: starting: '),
    ('draining', 'update_paused', 'owner_unavailable: update_paused: '),
], ids=['starting', 'draining'])
async def test_a_starting_or_draining_owner_answers_retryable_503(owned, caplog, state, reason, expected):
    owned.state.endpoint = None
    owned.state.state = state
    owned.state.reason_code = reason
    with caplog.at_level('WARNING', logger='hermes_cli.web_server'), pytest.raises(HTTPException) as unavailable:
        await routes.delete_empty_sessions_endpoint(profile=None)
    assert unavailable.value.status_code == 503 and unavailable.value.detail.startswith(expected)
    assert session_row(owned.handle, 'empty') is not None and not owned.calls
    assert [r for r in caplog.records if 'gateway owner not reachable' in r.getMessage()]
    assert not [r for r in caplog.records if 'session write refused' in r.getMessage()]


@pytest.mark.asyncio
async def test_a_hand_over_logs_a_refusal_only_when_it_is_the_answer(owned, caplog):
    with caplog.at_level('WARNING', logger='hermes_cli.web_server'):
        assert (await routes.delete_empty_sessions_endpoint(profile=None))['deleted'] == 1
    assert not [r for r in caplog.records if 'refused' in r.getMessage()]
    owned.state.endpoint = None
    with caplog.at_level('WARNING', logger='hermes_cli.web_server'), pytest.raises(HTTPException):
        await routes.delete_empty_sessions_endpoint(profile=None)
    assert [r for r in caplog.records if 'session write refused' in r.getMessage()]


@pytest.mark.asyncio
async def test_a_hermes_cloud_agent_logs_the_refusal_it_answers(owned, monkeypatch, caplog):
    monkeypatch.setenv('HERMES_HOSTING', 'nous_cloud')
    with caplog.at_level('WARNING', logger='hermes_cli.web_server'), pytest.raises(HTTPException) as refused:
        await routes.delete_empty_sessions_endpoint(profile=None)
    assert refused.value.status_code == 409 and not owned.calls
    assert [r for r in caplog.records if 'session write refused' in r.getMessage()]


@pytest.mark.asyncio
async def test_with_no_gateway_the_routes_run_locally_and_never_dial(home):
    assert (await routes.bulk_delete_sessions_endpoint(BulkDeleteSessions(ids=['picked'], profile=None)))['deleted'] == 1
    assert await routes.delete_empty_sessions_endpoint(profile=None) == {'ok': True, 'deleted': 1}
    assert (await routes.prune_sessions_endpoint(SessionPrune(older_than_days=90, profile=None)))['removed'] == 1
    assert not home.calls and session_row(home.handle, 'kept') is not None


@pytest.mark.asyncio
@pytest.mark.parametrize('stamp', ['nous_cloud', ' NOUS_CLOUD '])
async def test_on_a_hermes_cloud_agent_the_routes_keep_the_refusal_they_always_gave(owned, monkeypatch, stamp):
    """The Cloud Portal's dashboard keeps its own sessions, and its maintenance routes answer as before this
    hand-over existed: a gateway that owns the home refuses them (409) and the owner is never asked."""
    monkeypatch.setenv('HERMES_HOSTING', stamp)
    for call in (lambda: routes.bulk_delete_sessions_endpoint(BulkDeleteSessions(ids=['picked'], profile=None)),
                 lambda: routes.delete_empty_sessions_endpoint(profile=None),
                 lambda: routes.prune_sessions_endpoint(SessionPrune(older_than_days=90, profile=None))):
        with pytest.raises(HTTPException) as refused:
            await call()
        assert refused.value.status_code == 409 and 'maintenance refused' in refused.value.detail
    assert not owned.calls
    assert all(session_row(owned.handle, sid) is not None for sid in ('picked', 'old', 'empty', 'kept'))


@pytest.mark.asyncio
async def test_a_hermes_cloud_agent_that_chose_the_gateway_hands_over_like_any_other(owned, monkeypatch):
    from hermes_cli import web_server_session_relay as relay
    monkeypatch.setenv('HERMES_HOSTING', 'nous_cloud')
    monkeypatch.setattr(relay, 'sessions_mode', lambda: relay.GATEWAY)  # dashboard.sessions: gateway in its config
    result = await routes.bulk_delete_sessions_endpoint(BulkDeleteSessions(ids=['picked'], profile=None))
    assert result == {'ok': True, 'deleted': 1, 'skipped_active': []} and owned.calls


@pytest.mark.asyncio
async def test_a_hermes_cloud_agent_with_no_gateway_runs_the_routes_locally(home, monkeypatch):
    monkeypatch.setenv('HERMES_HOSTING', 'nous_cloud')
    assert (await routes.bulk_delete_sessions_endpoint(BulkDeleteSessions(ids=['picked'], profile=None)))['deleted'] == 1
    assert not home.calls
