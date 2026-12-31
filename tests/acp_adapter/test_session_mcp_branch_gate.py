"""A fork's editor MCP discovery runs only after the branch's own fences pass (#134889 ACP-12).

Discovery launches every requested server, so a stale, unknown or compression-locked ``branch``
must be answered by the receipt, revision, generation and object checks before any server starts;
an in-flight (queued or started) turn passes them, because the child copies a prefix that ends
before it (HADESK-1042). Real authority and SQLite, real ``session.mutate`` dispatch; the
discovery entry point is a spy.
"""
import asyncio
from types import SimpleNamespace

import pytest
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import session_row

pytestmark = pytest.mark.usefixtures("authority_cwd_in_tmp")  # symbolic profile ids are relative homes


class _Bridge:
    def __init__(self, connection):
        self.connection = connection

    async def rpc(self, method, **params):
        reply = await self.connection.dispatch({'id': 1, 'method': method, 'params': params})
        if 'error' in reply:
            return reply['error']['message']
        return reply['result']


@pytest.fixture
def owner(tmp_path, monkeypatch, server_spec):
    from gateway import run, session_local_mcp
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'acp': []}})
    discovered = []
    real = session_local_mcp.rebind_editor_mcp

    def spy(authority, sid, policy, servers, **kwargs):
        discovered.append(sid)
        return real(authority, sid, policy, servers, **kwargs)
    monkeypatch.setattr(session_local_mcp, 'rebind_editor_mcp', spy)
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)

    built = []

    async def build():
        authority = await initialize_session_authority(runner, profile_id='fixture', instance_id='owner')
        built.append(authority)
        connection = AuthorityConnection(authority, object(), {'user_id': 'human', 'profile_id': 'fixture'})
        ref = create_local_session(authority, connection.actor, {
            'request_id': 'editor', 'source': 'acp', 'cwd': str(tmp_path), 'model': 'frozen', 'toolsets': []})
        return authority, _Bridge(connection), ref.session_id
    try:
        yield build, discovered, {'mcp_servers': [server_spec]}
    finally:
        from tools.mcp.runtime import shutdown_mcp_servers
        for authority in built:
            for scope in list(getattr(authority, '_editor_mcp_held', {})):
                shutdown_mcp_servers(scope=scope)
        store.close_all_db_handles()


def _branch(sid, payload, **fence):
    return dict(session_id=sid, request_id='fork', operation='branch', payload=payload,
                expected_revision=fence.get('revision', 0), expected_generation=fence.get('generation', 0))


@pytest.mark.asyncio
async def test_stale_branch_starts_no_editor_server(owner):
    build, discovered, payload = owner
    _, client, sid = await build()
    assert await client.rpc('session.mutate', **_branch(sid, payload, revision=7)) == 'revision_conflict'
    assert await client.rpc('session.mutate', **_branch(sid, payload, generation=7)) == 'stale_generation'
    assert discovered == []


@pytest.mark.asyncio
async def test_compression_lock_branch_starts_no_editor_server(owner):
    build, discovered, payload = owner
    authority, client, sid = await build()
    assert authority.persistence.coordination.try_acquire_compression_lock(session_id=sid, holder='compressor')
    row = session_row(authority.persistence, sid)
    fence = dict(revision=row['runtime_revision'], generation=row['runtime_generation'])
    assert await client.rpc('session.mutate', **_branch(sid, payload, **fence)) == 'session_busy'
    assert discovered == []


@pytest.mark.asyncio
async def test_unknown_turn_branch_starts_no_editor_server(owner):
    build, discovered, payload = owner
    authority, client, sid = await build()
    admitted, _created = authority.persistence.admissions.admit(
        epoch=authority.epoch, principal_id='human', session_id=sid, request_id='lost', payload={'text': 'lost'})
    assert authority.persistence.admissions.claim(epoch=authority.epoch, session_id=sid)
    raw_holder(authority.persistence)._execute_write(lambda conn: conn.execute(
        "UPDATE session_admissions SET status='unknown' WHERE admission_id=?", (admitted.admission_id,)))
    row = session_row(authority.persistence, sid)
    fence = dict(revision=row['runtime_revision'], generation=row['runtime_generation'])
    assert await client.rpc('session.mutate', **_branch(sid, payload, **fence)) == 'unknown_execution'
    assert discovered == []


@pytest.mark.asyncio
async def test_queued_turn_branch_passes_the_fence_and_discovers(owner):
    build, discovered, payload = owner
    authority, client, sid = await build()
    authority.persistence.admissions.admit(epoch=authority.epoch, principal_id='human', session_id=sid,
                                           request_id='queued', payload={'text': 'waiting'})
    row = session_row(authority.persistence, sid)
    fence = dict(revision=row['runtime_revision'], generation=row['runtime_generation'])
    result = await client.rpc('session.mutate', **_branch(sid, payload, **fence))
    assert isinstance(result, dict) and result['branched_session_id'], result
    assert discovered == [result['branched_session_id']]


@pytest.mark.asyncio
async def test_running_turn_branch_passes_the_fence_and_discovers(owner):
    build, discovered, payload = owner
    authority, client, sid = await build()
    authority.persistence.admissions.admit(epoch=authority.epoch, principal_id='human', session_id=sid,
                                           request_id='running', payload={'text': 'running'})
    assert authority.persistence.admissions.claim(epoch=authority.epoch, session_id=sid)
    row = session_row(authority.persistence, sid)
    fence = dict(revision=row['runtime_revision'], generation=row['runtime_generation'])
    result = await client.rpc('session.mutate', **_branch(sid, payload, **fence))
    assert isinstance(result, dict) and result['branched_session_id'], result
    assert discovered == [result['branched_session_id']]


@pytest.mark.asyncio
async def test_exact_branch_retry_returns_the_receipt_without_discovery(owner):
    build, discovered, payload = owner
    _, client, sid = await build()
    first = await client.rpc('session.mutate', **_branch(sid, payload))
    assert isinstance(first, dict) and first['branched_session_id'], first
    assert discovered == [first['branched_session_id']]
    assert await client.rpc('session.mutate', **_branch(sid, payload)) == first
    assert discovered == [first['branched_session_id']], 'an exact retry must not rediscover'


@pytest.mark.asyncio
async def test_create_starts_editor_servers_off_the_loop_and_once_per_request(owner, monkeypatch, tmp_path):
    """``session.create`` with slow editor servers: other chats keep running, and an overlapping retry of
    the request waits for its one session (#155773)."""
    import threading
    from gateway import session_local_mcp
    build, discovered, editor = owner
    _authority, client, _sid = await build()
    loop_thread, discover = threading.get_ident(), session_local_mcp.rebind_editor_mcp
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def slow(*args, **kwargs):
        assert threading.get_ident() != loop_thread, 'the editor servers start on the event loop'
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(30)
        return discover(*args, **kwargs)
    monkeypatch.setattr(session_local_mcp, 'rebind_editor_mcp', slow)
    request = dict(request_id='slow', source='acp', cwd=str(tmp_path), model='frozen', toolsets=[], editor=editor)
    creates = [asyncio.create_task(client.rpc('session.create', **request)) for _ in range(2)]
    try:
        await asyncio.wait({asyncio.ensure_future(entered.wait()), *creates}, return_when=asyncio.FIRST_COMPLETED)
        assert entered.is_set(), [task.result() for task in creates if task.done()]
        # Another chat opens while the servers are still starting.
        other = await client.rpc('session.create', request_id='other', source='acp', cwd=str(tmp_path),
                                 model='frozen', toolsets=[])
        assert isinstance(other, dict) and not any(task.done() for task in creates)
    finally:
        release.set()
    first, retry = await asyncio.gather(*creates)
    assert first['session_id'] == retry['session_id'] != other['session_id']
    assert discovered == [first['session_id']], 'the retry must not start the servers again'
