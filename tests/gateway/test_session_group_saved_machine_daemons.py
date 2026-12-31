"""Two real gateways: a Group Chat whose member is reached over a machine saved on the home, never by address.

The member machine's web server is a stand-in here: it checks that machine's own sign-in, carries its gateway's
socket, and mounts ``/api/room-link/`` in front of the gateway's real RoomLink routes."""
import asyncio
from contextlib import ExitStack, contextmanager
import json
import sqlite3
import threading
import time

from aiohttp import ClientSession, WSMsgType, web
import pytest

from tests.gateway.fixtures.local_recovery_probe import daemon, rpc, websocket
from tests.gateway.test_session_group_peer_daemons import (
    _create, _events, _grant_status, _last_user_text, _send, _wait_rpc, gateways)
from tests.loopback_ports import listen_port
from tests.waiting import async_wait_until, wait_until

pytestmark = pytest.mark.live_system_guard_bypass
TOKEN = 'member-machine-session-token'


class Machine:
    """The member machine's web server on one fixed port: ``up()``/``down()``, and ``hang`` to accept
    a turn and never answer it."""

    def __init__(self, g):
        self.g, self.port, self.desc = g, listen_port(), None
        self.room_calls, self.rpc_calls, self.hang = [], [], False
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self.runner = None

    def _run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(30)

    def up(self):
        async def start():
            app = web.Application()
            app.router.add_get('/api/ws', self._socket)
            app.router.add_route('*', '/api/room-link/{path:.*}', self._room)
            self.runner = web.AppRunner(app, shutdown_timeout=0.1)
            await self.runner.setup()
            await web.TCPSite(self.runner, '127.0.0.1', self.port).start()
        self._run(start())

    def down(self):
        if self.runner is not None:
            self._run(self.runner.cleanup())
            self.runner = None

    def close(self):
        self.down()
        self.loop.call_soon_threadsafe(self.loop.stop)

    async def _room(self, request):
        if request.headers.get('X-Hermes-Session-Token') != TOKEN:
            return web.json_response({'detail': 'Unauthorized'}, status=401)
        self.room_calls.append((request.method, request.match_info['path']))
        if self.hang and request.method == 'POST':  # it answers the check made before a turn is sent
            await async_wait_until(lambda: not self.hang, timeout=300, what='the machine to answer again')
        path = request.match_info['path'].removeprefix('p/default/')
        headers = {'Authorization': 'HermesRoom ' + request.headers['X-Hermes-Room-Grant'],
                   **{k: request.headers[k] for k in ('Content-Type', 'Idempotency-Key') if k in request.headers}}
        async with ClientSession() as session, session.request(
                request.method, f'http://127.0.0.1:{self.g.api_port}/{path}', headers=headers,
                data=await request.read()) as answer:
            return web.Response(body=await answer.read(), status=answer.status,
                                content_type=answer.content_type)

    async def _socket(self, request):
        if request.query.get('token') != TOKEN:
            return web.Response(status=403)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for message in ws:
            if message.type != WSMsgType.TEXT:
                break
            call = json.loads(message.data)
            self.rpc_calls.append(call['method'])
            async with await asyncio.to_thread(websocket, self.g.target, self.desc) as gateway_ws:
                reply = await rpc(gateway_ws, call['method'], **call['params'])
            if call['method'] == 'groups.capabilities':
                reply['result']['features'].append('saved_machine_link')
            await ws.send_json({**reply, 'id': call['id']})
        return ws


@pytest.fixture
def linked(gateways, monkeypatch):  # health: allow F811 -- pytest injects the imported gateways fixture by name
    """``g`` with the member machine saved on the home; ``g.machine`` is its web server, ``g.running`` the daemons."""
    from hermes_cli import gateway_connections as store
    g = gateways('HOLD')
    g.machine = Machine(g)
    monkeypatch.setenv('HERMES_HOME', str(g.home))
    saved, _ = store.save_connection({'kind': 'remote', 'label': 'Member', 'authMode': 'token', 'token': TOKEN,
                                      'url': f'http://127.0.0.1:{g.machine.port}'})
    g.connection_id, g.remove_machine = saved['id'], lambda: store.remove_connection(saved['id'])
    with ExitStack() as running:
        running.callback(g.machine.close)
        _, g.machine.desc = running.enter_context(daemon(g.root, g.target, g.target_env, barrier=False))
        g.machine.up()
        yield g


@contextmanager
def home(g):
    with daemon(g.root, g.home, g.home_env, barrier=False) as (_, desc):
        yield desc


def _query(root, sql):
    with sqlite3.connect(f'file:{root / "state.db"}?mode=ro', uri=True) as db:
        return db.execute(sql).fetchall()


def _link(g):
    (grant, digest, connection_id, status), = _query(
        g.home, "SELECT grant, json_extract(catalog_json, '$.catalog_digest'), connection_id, status FROM hosted_room_links")
    return {'grant': grant, 'digest': digest, 'connection_id': connection_id, 'status': status}


def _pinned(g):
    (members, revision), = _query(g.home, "SELECT members_json, revision FROM hosted_rooms WHERE room_id='linked'")
    return next(m['target']['capability_digest'] for m in json.loads(members) if m['member_id'] == 'reviewer'), revision


async def _reachable(g, ws):
    return (await rpc(ws, 'groups.peer.reachable', connection_ids=[g.connection_id],
                      profiles={g.connection_id: ['default']}))['result'][g.connection_id]


async def _seat(g, ws):
    return await rpc(ws, 'groups.peer.seat', room_id='linked', member_id='reviewer', connection_id=g.connection_id)


async def _join(g, ws):
    deadline = time.monotonic() + 60
    while not (machine := await _reachable(g, ws))['ready']:
        assert time.monotonic() < deadline, machine
        await asyncio.sleep(.5)
    await _create(ws, machine['catalogs']['default'])
    seated = await _seat(g, ws)
    assert seated.get('result', {}).get('registered'), seated


async def _route(ws, status, reason=None, timeout=90):
    def ready(result):
        row = next(iter(result['driver_status']['peer_routes']), {})
        return row if (row.get('status'), row.get('reason')) == (status, reason) else None
    return await _wait_rpc(ws, 'groups.state', ready, timeout=timeout, room_id='linked')


def _asked(g, text):
    return sum(text in _last_user_text(request) for request in g.target_model.requests)


def _admission_keys(g):
    with sqlite3.connect(f'file:{g.target / "runs_idempotency.db"}?mode=ro', uri=True) as db:
        return [key for key, in db.execute('SELECT idempotency_key FROM run_idempotency')]


def _change_member_tools(g, toolsets):
    path = g.target / 'config.yaml'
    config = json.loads(path.read_text())
    config['platform_toolsets'] = {name: toolsets for name in config['platform_toolsets']}
    path.write_text(json.dumps(config))


def test_a_saved_machine_member_comes_back_by_itself(linked):
    g = linked

    async def link_and_tools(desc):
        async with websocket(g.home, desc) as ws:
            await _join(g, ws)
            await _send(ws, 'hello', '@reviewer FIRST')
            assert (await _events(ws, 'message.member'))[0]['payload']['text'] == 'PEER_REPLY'
            first = _link(g)
            assert (first['connection_id'], first['status']) == (g.connection_id, 'ready')

            # The bot's tools change: the refused turn itself is sent again, once, under a new grant.
            _change_member_tools(g, ['web'])
            await _send(ws, 'tools', '@reviewer AFTER_TOOLS')
            await _events(ws, 'message.member', count=2)
            healed = _link(g)
            assert healed['grant'] != first['grant'] and healed['digest'] != first['digest']
            assert _pinned(g) == (healed['digest'], 2)
            assert _asked(g, 'AFTER_TOOLS') == 1

            # The machine goes away: the room says so, keeps the message, and sends it on return.
            await asyncio.to_thread(g.machine.down)
            await _send(ws, 'down', '@reviewer WHILE_DOWN')
            await _route(ws, 'offline', 'unreachable')
            await async_wait_until(lambda: _link(g)['status'] == 'unavailable', timeout=30, what='the stored status')
            assert _asked(g, 'WHILE_DOWN') == 0
            await asyncio.to_thread(g.machine.up)
            await _events(ws, 'message.member', count=3, timeout=120)
            await _route(ws, 'ready')
            assert _asked(g, 'WHILE_DOWN') == 1

    async def after_expiry(desc, expired):
        async with websocket(g.home, desc) as ws:
            await _send(ws, 'late', '@reviewer AFTER_EXPIRY')
            await _events(ws, 'message.member', count=4)
            assert _link(g)['grant'] != expired and _asked(g, 'AFTER_EXPIRY') == 1

    with home(g) as desc:
        asyncio.run(link_and_tools(desc))
    expired = _expire(g)
    assert _grant_status(f'http://127.0.0.1:{g.api_port}', expired)[0] == 200  # expired to dispatch, not revoked
    with home(g) as desc:
        asyncio.run(after_expiry(desc, expired))
    keys = _admission_keys(g)
    # One admission per message, the one that waited for the machine included.
    assert len({key.rpartition(':')[0] for key in keys}) == len(keys) == 4, keys


def _expire(g):
    """Store a grant the member issued two hours ago for one hour of dispatch."""
    from gateway.hosted_room_peer import gateway_room_grant_secret, issue_room_grant
    (catalog, gateway_id), = _query(g.home, 'SELECT catalog_json, authority_gateway_id FROM hosted_room_links '
                                            'JOIN hosted_rooms USING (room_id)')
    catalog = json.loads(catalog)
    grant = issue_room_grant(
        gateway_room_grant_secret(g.target), grant_id='old', room_id='linked', home_install_id=gateway_id,
        authority_gateway_id=gateway_id, authority_epoch=1, member_id='reviewer',
        target_install_id=catalog['installation_id'], target_profile='default',
        execution_policy_digest=catalog['execution_policy']['policy_digest'],
        issued_at=time.time() - 7200, ttl_seconds=3600, status_ttl_seconds=86400)
    with sqlite3.connect(g.home / 'state.db') as db:
        db.execute('UPDATE hosted_room_links SET grant=?', (grant,))
    return grant


def test_a_revoke_on_the_member_is_never_undone_and_a_removed_machine_is_let_go(linked):
    g = linked

    async def scenario(desc):
        async with websocket(g.home, desc) as ws, websocket(g.target, g.machine.desc) as member_ws:
            await _join(g, ws)
            await _send(ws, 'hello', '@reviewer FIRST')
            await _events(ws, 'message.member')
            revoked = _link(g)['grant']
            assert (await rpc(member_ws, 'groups.peer.revoke', grant=revoked))['result'] == {'revoked': True}
            _change_member_tools(g, ['web'])  # a reason to re-seat, had nobody revoked it
            await _send(ws, 'after', '@reviewer AFTER_REVOKE')
            await _route(ws, 'needs_attention', 'access_revoked')
            await asyncio.sleep(5)  # health: allow HX013 -- several queued retries and idle checks must ask for nothing
            assert g.machine.rpc_calls.count('groups.peer.invite') == 1
            assert _link(g)['grant'] == revoked and _asked(g, 'AFTER_REVOKE') == 0

            # A person seats the member again: the waiting message is answered.
            assert (await _seat(g, ws))['result']['registered']
            await _events(ws, 'message.member', count=2, timeout=120)
            assert _asked(g, 'AFTER_REVOKE') == 1

            await asyncio.to_thread(g.remove_machine)
            await _send(ws, 'removed', '@reviewer AFTER_REMOVE')
            await _route(ws, 'needs_attention', 'machine_removed')
            assert _asked(g, 'AFTER_REMOVE') == 0
            assert (await rpc(ws, 'groups.stop', room_id='linked'))['result'] == {'cancelled': 1}
            disbanded = await rpc(ws, 'groups.disband', room_id='linked')
            assert 'tombstone' in disbanded.get('result', {}), disbanded
            # Its grant is still owed a revoke, paid if that machine is ever saved again.
            assert _query(g.home, 'SELECT held FROM hosted_room_owed_revokes')

    with home(g) as desc:
        asyncio.run(scenario(desc))


def test_a_hanging_machine_does_not_hold_another_room(linked):
    g = linked

    async def scenario(desc):
        async with websocket(g.home, desc) as ws:
            await _join(g, ws)
            # The hardest case: the other room's bot has the hanging bot's profile name.
            members = (await rpc(ws, 'groups.state', room_id='linked'))['result']['room']['members']
            assert 'result' in await rpc(ws, 'groups.create', room_id='other', name='Other', members=members)
            g.machine.hang = True
            await _send(ws, 'hang', '@reviewer HANGS')
            await asyncio.to_thread(
                wait_until, lambda: ('POST', 'p/default/v1/runs') in g.machine.room_calls, timeout=60, what='dispatch')
            began = time.monotonic()
            sent = await rpc(ws, 'groups.send', room_id='other', event_id='other', payload={
                'text': '@host hi', 'thread_id': 't'})
            assert sent['result']['accepted'], sent
            await _wait_rpc(ws, 'groups.log', lambda result: any(
                event['kind'] == 'message.member' for event in result['events']), timeout=90, room_id='other')
            print('other room answered after', round(time.monotonic() - began, 1))
            assert g.machine.hang
            g.machine.hang = False

            # The held admission may have run: it is recovered, never sent as a second turn.
            await _events(ws, 'message.member', timeout=180)
            assert _asked(g, 'HANGS') == 1

    with home(g) as desc:
        asyncio.run(scenario(desc))
