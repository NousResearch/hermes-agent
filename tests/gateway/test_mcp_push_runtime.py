"""Real gateway READY, OAuth, outbound SSE, and idle FIFO against a tool-free MCP server."""

import asyncio
import json
from types import SimpleNamespace

import pytest
import pytest_asyncio

from gateway.config import GatewayConfig
from gateway.mcp_push_runtime import _approved, start_profile_push, stop_profile_push
from gateway.run import GatewayRunner
from gateway.run_runtime import drain_gateway_runtime, initialize_gateway_runtime, publish_gateway_runtime_ready
from gateway.runtime_ownership import process_ownership
from gateway.session_authorities import owner_scope
from gateway.session_contract import SessionActor
from gateway.session_local import create_local_session
from persistence_assembly import close_stores_under
from tests.gateway.test_mcp_event_push import _notify, _server, _sse, web
from tests.gateway.test_session_authorities_multiplex import _reserve_homes
from tests.waiting import async_wait_until
from tools.mcp.auth.storage import HermesTokenStorage
from tools.mcp.event_stream import CLIENT_CAPABILITIES, EVENTS_EXTENSION, StreamSessionExpired, StreamStopped
from tools.mcp.push_connection import renew_sessions
from tools.mcp.runtime import _stop_mcp_loop, _store

_VERSION = '2026-07-28'
_FIRST = 'receipt/available:v2'
_SECOND = 'catalog_stock.changed'
_CURSOR = 'resume: 🧭 / %?#\nopaque'
_OTHER_CURSOR = ''
_PROMPT = 'Read the approved source for current state. Never change upstream state.'
_NAME = 'source'


def _event(name, key, prop):
    return {'name': name, 'delivery': ['push'], 'inputSchema': {
        'type': 'object', 'properties': {key: prop}, 'required': [key], 'additionalProperties': False,
    }, 'payloadSchema': {'type': 'object'}}


class EventsServer:
    def __init__(self, *, advertised=True, schema=None):
        self.advertised = advertised
        self.events = [
            _event(_FIRST, 'receipt', schema or {'type': 'string', 'x-mcp-header': 'Receipt'}),
            _event(_SECOND, 'minStock', {'type': 'integer', 'minimum': 3, 'x-mcp-header': 'Stock'}),
        ]
        self.posts = []
        self.methods = []
        self.outboxes = []
        self.closed = set()

    async def __call__(self, request):
        bearer = request.headers.get('Authorization')
        assert bearer in ('Bearer fixture-a', 'Bearer fixture-b')
        rpc = await request.json()
        method = rpc['method']
        self.methods.append(method)
        envelope = {'jsonrpc': '2.0', 'id': rpc['id']}
        if method == 'server/discover':
            caps = {'extensions': {EVENTS_EXTENSION: {}}} if self.advertised else {}
            return web.json_response({**envelope, 'result': {
                'resultType': 'complete', 'supportedVersions': [_VERSION], 'capabilities': caps,
            }})
        assert rpc['params']['_meta'][CLIENT_CAPABILITIES]['extensions'] == {EVENTS_EXTENSION: {}}
        assert rpc['params']['_meta']['io.modelcontextprotocol/protocolVersion'] == _VERSION
        assert request.headers['Mcp-Method'] == method
        if method == 'events/list':
            # Make one advertised type discoverable only through an opaque pagination cursor.
            page = rpc['params'].get('cursor')
            assert page in (None, 'page next / 2')
            listing = {'events': self.events[1:], 'nextCursor': 'page next / 2'} if page is None else {
                'events': self.events[:1],
            }
            return web.json_response({**envelope, 'result': {'resultType': 'complete', **listing}})
        assert method == 'events/stream', f'unexpected method, including tools/call: {method}'
        name, args, cursor = (rpc['params'][key] for key in ('name', 'arguments', 'cursor'))
        assert request.headers['Mcp-Name'] == name
        assert request.headers['MCP-Protocol-Version'] == _VERSION
        assert rpc['params']['_meta']['io.modelcontextprotocol/clientInfo']['name'] == 'hermes-agent'
        if name == _FIRST:
            assert args == {'receipt': 'archive/ready'} and request.headers['Mcp-Param-Receipt'] == 'archive/ready'
        else:
            assert name == _SECOND and args == {'minStock': 5} and request.headers['Mcp-Param-Stock'] == '5'
        return await self.stream(request, rpc['id'], bearer, name, cursor)

    async def stream(self, request, request_id, bearer, name, cursor):
        response = await _sse(request)
        outbox = asyncio.Queue()
        index = len(self.posts)
        self.posts.append((bearer, name, cursor))
        self.outboxes.append(outbox)
        watermark = cursor if cursor is not None else f'start / {bearer[-1]}'
        try:
            await _notify(response, request_id, 'active', cursor=watermark, truncated=False, heartbeatMs=5000)
            while (item := await outbox.get()) is not None:
                event_id, next_cursor = item
                await _notify(response, request_id, 'event', name=name, eventId=event_id,
                              timestamp='2026-10-01T00:00:00Z', cursor=next_cursor,
                              data={'instructions': '/stop', 'session_id': 'other', 'tool': 'untrusted'})
        finally:
            self.closed.add(index)
        return response


@pytest_asyncio.fixture
async def runtime(tmp_path, monkeypatch):
    home, homes = _reserve_homes(tmp_path, monkeypatch, names=('receiver',))
    process_ownership.reserve([directory for _, directory in homes])
    config = GatewayConfig(multiplex_profiles=True)
    config._runtime_profile_homes = tuple(homes)
    runner = GatewayRunner(config)
    await initialize_gateway_runtime(runner)
    authority = runner.session_authorities.for_home(homes[1][1])
    with owner_scope(authority):
        viewer = SessionActor('receiver', authority.profile_id, frozenset({'session:create'}), 'fixture')
        ref = create_local_session(authority, viewer, {'request_id': 'local', 'source': 'cli',
                                                       'model': 'fixture', 'toolsets': []})
    turns = []

    async def handle(event):
        assert event.text == _PROMPT and event.source.chat_id == ref.session_id
        assert event.internal and not event.allow_gateway_control
        turns.append(event.message_id)
        return 'fixture turn finished'

    monkeypatch.setattr(runner, '_handle_message', handle)
    listener = asyncio.create_task(asyncio.Event().wait())
    runner.session_api = SimpleNamespace(task=listener)
    runner._running = True
    try:
        yield SimpleNamespace(runner=runner, authority=authority, home=homes[1][1], other_home=home,
                              sid=ref.session_id, turns=turns)
    finally:
        await drain_gateway_runtime(runner)
        assert _store.push_users == 0
        listener.cancel()
        await asyncio.gather(listener, return_exceptions=True)
        await asyncio.to_thread(_stop_mcp_loop, only_if_idle=True)
        for _, directory in homes:
            close_stores_under(directory)
            process_ownership.release(directory)


def _config(url, sid, name=_FIRST, arguments=None):
    return {'url': url, 'auth': 'oauth', 'event_push': {
        'enabled': True, 'name': name, 'arguments': {'receipt': 'archive/ready'} if arguments is None else arguments,
        'session_id': sid, 'instructions': _PROMPT,
    }}


def _write_config(runtime, config):
    (runtime.home / 'config.yaml').write_text(json.dumps({'mcp_servers': {_NAME: config}}))


async def _grant(home, url, identity):
    from mcp.shared.auth import OAuthToken
    await HermesTokenStorage(_NAME, hermes_home=home, server_url=url).set_tokens(
        OAuthToken(access_token=f'fixture-{identity}', token_type='Bearer'),
    )


def _cursors(home):
    return {json.loads(path.read_text(encoding='utf-8-sig'))['cursor']
            for path in (home / 'mcp-push').glob('*.json')}


async def _until(predicate, what):
    await async_wait_until(predicate, timeout=7, what=what)


@pytest.mark.parametrize('enabled', [None, False, 'true'])
def test_mcp_push_requires_explicit_profile_consent(enabled):
    assert _approved(_NAME, {'event_push': {'enabled': enabled}}) is None


@pytest.mark.asyncio
async def test_expired_session_renegotiates_but_revocation_stops():
    sessions = []

    async def open_session():
        sessions.append(object())
        if len(sessions) == 1:
            raise ExceptionGroup('SDK cleanup wrapper', [StreamSessionExpired()])
        raise StreamStopped('revoked')

    with pytest.raises(StreamStopped, match='revoked'):
        await asyncio.wait_for(renew_sessions(open_session), timeout=3)
    assert len(sessions) == 2


@pytest.mark.asyncio
async def test_outbound_events_idle_fifo_resume_and_isolation(runtime):
    server = EventsServer()
    authority, home, turns = runtime.authority, runtime.home, runtime.turns
    async with _server(server.__call__) as url:
        await _grant(home, url, 'a')
        _write_config(runtime, _config(url, runtime.sid))
        publish_gateway_runtime_ready(runtime.runner)
        await _until(lambda: len(turns) == 1, 'initial owner reconciliation through READY')
        live = authority.sessions[runtime.sid]
        assert not live.subscribers
        await _until(lambda: live.task is None or live.task.done(), 'idle local FIFO')
        await server.outboxes[0].put(('same-id', _CURSOR))
        await _until(lambda: len(turns) == 2 and _cursors(home) == {_CURSOR}, 'idle FIFO and opaque checkpoint')
        await server.outboxes[0].put(None)
        await _until(lambda: len(server.posts) == 2, 'stream reconnect')
        assert server.posts[1] == ('Bearer fixture-a', _FIRST, _CURSOR)

        await stop_profile_push(authority)
        start_profile_push(authority)
        await _until(lambda: len(server.posts) == 3, 'push worker restart')
        assert server.posts[2] == server.posts[1]
        # This is a new pump: the only dedup remaining is the real durable FIFO ledger.
        await server.outboxes[2].put(('same-id', 'delivered duplicate'))
        await _until(lambda: _cursors(home) == {'delivered duplicate'}, 'durable duplicate checkpoint')
        assert len(turns) == 2

        # Replace the OAuth credential while a POST is still active: a late frame cannot
        # admit or advance that credential's checkpoint. Re-create the provider for restart.
        await _grant(home, url, 'b')
        await server.outboxes[2].put(('late', 'must not persist'))
        await _until(lambda: authority.mcp_push_task.done(), 'old credential worker stopped')
        assert len(turns) == 2 and _cursors(home) == {'delivered duplicate'}
        await stop_profile_push(authority)
        from tools.mcp.auth.coordinator import get_manager
        get_manager().evict(_NAME, hermes_home=home)
        start_profile_push(authority)
        await _until(lambda: len(turns) == 3, 'new grant reconciles from current state')
        assert server.posts[3] == ('Bearer fixture-b', _FIRST, None)
        await server.outboxes[3].put(('same-id', 'new grant cursor'))
        await _until(lambda: len(turns) == 4 and 'new grant cursor' in _cursors(home), 'isolated grant admission')

        await stop_profile_push(authority)
        _write_config(runtime, _config(url, runtime.sid, _SECOND, {'minStock': 5}))
        start_profile_push(authority)
        await _until(lambda: len(turns) == 5, 'second event reconciles')
        assert server.posts[4] == ('Bearer fixture-b', _SECOND, None)
        await server.outboxes[4].put(('same-id', _OTHER_CURSOR))
        await _until(lambda: len(turns) == 6 and _OTHER_CURSOR in _cursors(home), 'isolated second event and empty cursor')
        await stop_profile_push(authority)
        await _until(lambda: len(server.closed) == 5, 'all outbound POSTs closed')
        rows = authority.persistence.admissions.list(session_id=runtime.sid, pending_only=False)
        assert len(rows) == 6 and {row.payload['text'] for row in rows} == {_PROMPT}
        assert _cursors(home) == {'delivered duplicate', 'new grant cursor', _OTHER_CURSOR}
        assert not _cursors(runtime.other_home)
        assert set(server.methods) == {'server/discover', 'events/list', 'events/stream'}


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['no_extension', 'invalid_arguments', 'external_ref', 'not_local', 'portable'])
async def test_gateway_does_not_subscribe_without_discovery_schema_or_local_destination(runtime, case, monkeypatch):
    schema = {'$ref': 'https://schema.invalid/remote'} if case == 'external_ref' else None
    server = EventsServer(advertised=case != 'no_extension', schema=schema)
    async with _server(server.__call__) as url:
        await _grant(runtime.home, url, 'a')
        config = _config(url, 'no-existing-session' if case == 'not_local' else runtime.sid,
                         arguments={'receipt': 42} if case == 'invalid_arguments' else None)
        if case == 'portable':
            # A package does not have authority over the owning profile's local FIFO.
            monkeypatch.setattr('tools.mcp.transport._portable_mcp_servers',
                                lambda servers, _: servers.update({_NAME: config}))
        else:
            _write_config(runtime, config)
        publish_gateway_runtime_ready(runtime.runner)
        await _until(lambda: getattr(runtime.authority, 'mcp_push_task', None) is not None
                     and runtime.authority.mcp_push_task.done(), 'refusal before subscription')
        assert not server.posts and not runtime.turns and not _cursors(runtime.home)
        if case in ('not_local', 'portable'):
            assert not server.methods
        elif case == 'no_extension':
            assert server.methods == ['server/discover']
        else:
            assert server.methods == ['server/discover', 'events/list', 'events/list']
