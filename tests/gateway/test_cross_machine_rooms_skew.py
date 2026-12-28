"""Cross-machine group chats when one side runs a Hermes that predates saved-machine links.

Updating one machine before the other is ordinary use. The pair must refuse with a reason the UI can turn
into "update that machine", and leave no route, no owed revoke and no turn behind. The older side is a
recording (``tests/fixtures/room_capabilities_1_1_1.json``): CI has no older tree to run.
"""
import asyncio
import json
from pathlib import Path
import threading

from aiohttp import web
import pytest

from tests.gateway.fixtures.room_machines import BY_ADDRESS, Machine, save_machines

pytestmark = [pytest.mark.live_system_guard_bypass, pytest.mark.platforms('posix'),
              pytest.mark.skipif(BY_ADDRESS, reason='the older address path has no saved machine')]

RECORDED = json.loads((Path(__file__).parents[1] / 'fixtures' / 'room_capabilities_1_1_1.json').read_text())


class OldMachine:
    """The web listener of an older install: its recorded ``groups.capabilities``, and nothing newer."""

    def __init__(self, capabilities):
        self.capabilities, self.asked, self.loop, started = capabilities, [], asyncio.new_event_loop(), threading.Event()
        app = web.Application()
        app.router.add_get('/api/ws', self._socket)
        app.router.add_get('/api/health', lambda _: self._json({'ok': True, 'version': '1.1.1'}))
        self.runner = web.AppRunner(app)

        async def boot():
            await self.runner.setup()
            site = web.TCPSite(self.runner, '127.0.0.1', 0)
            await site.start()
            self.url = f'http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}'
            started.set()

        def serve():
            self.loop.run_until_complete(boot())
            self.loop.run_forever()
        self.thread = threading.Thread(target=serve, daemon=True)
        self.thread.start()
        assert started.wait(30)

    async def _json(self, body):
        return web.json_response(body)

    async def _socket(self, request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for message in ws:
            call = json.loads(message.data)
            self.asked.append(call['method'])
            answer = ({'result': self.capabilities} if call['method'] == 'groups.capabilities'
                      else {'error': {'code': -32601, 'message': 'method not found'}})
            await ws.send_json({'jsonrpc': '2.0', 'id': call['id'], **answer})
        return ws

    def close(self):
        asyncio.run_coroutine_threadsafe(self.runner.cleanup(), self.loop).result(30)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(30)
        self.loop.close()


@pytest.fixture(scope='module')
def skewed(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('skew')
    old = {name: OldMachine(RECORDED[name]) for name in ('default_install', 'with_an_address')}
    home, laptop = Machine(tmp, 'home', 'HOME', web=False), Machine(tmp, 'laptop', 'LAPTOP')
    save_machines(home, laptop=laptop.link.url, **{name: machine.url for name, machine in old.items()})
    try:
        home.start()
        laptop.start()
        yield home, laptop, old
    finally:
        for machine in (home, laptop, *old.values()):
            machine.close()


def _create(home, room_id, catalog):
    return home.call('groups.create', room_id=room_id, name=room_id, members=[
        {'member_id': 'host', 'profile': 'default', 'handle': 'host'},
        {'member_id': 'rev', 'profile': 'default', 'handle': 'rev', 'target': {
            'kind': 'peer', 'peer_id': catalog['installation_id'], 'installation_id': catalog['installation_id'],
            'profile': 'default', 'capability_digest': catalog['catalog_digest']}}])['room']


def _holds_nothing_for(home, room_id):
    """No route, no owed revoke, and the room itself ends at once: nothing half-made is left."""
    for table in ('hosted_room_links', 'hosted_room_owed_revokes'):
        assert home.rows(f'SELECT count(*) FROM {table} WHERE room_id=?', room_id) == [(0,)], table
    assert home.call('groups.disband', room_id=room_id)['tombstone']


def test_a_new_home_tells_you_to_update_an_older_member(skewed):
    home, _, old = skewed
    reach = home.call('groups.peer.reachable', connection_ids=list(old), profiles={})
    # Desktop creates no room on this answer, so nothing exists to clean up.
    assert {name: (row['ready'], row['reason']) for name, row in reach.items()} == dict.fromkeys(
        old, (False, 'member_update_required')), reach

    # A room pinned before (or by a client that did not ask) is refused with the same reason.
    room = _create(home, 'old-member', RECORDED['with_an_address']['room_link']['catalog'])
    refused = home.answer_to('groups.peer.seat', room_id=room['room_id'], member_id='rev', connection_id='with_an_address')
    assert refused['error']['message'] == 'member_update_required', refused
    assert set(old['with_an_address'].asked) == {'groups.capabilities'}  # never asked for access it cannot use
    _holds_nothing_for(home, room['room_id'])


def test_an_older_home_reads_a_new_member_as_not_set_up(skewed):
    home, laptop, _ = skewed
    recorded, link = RECORDED['with_an_address']['room_link'], laptop.call('groups.capabilities')['room_link']
    catalog = link['catalog']
    # An older Hermes parses the catalog by exact fields: a new one would break it instead of refusing.
    assert set(catalog) == set(recorded['catalog'])
    assert set(catalog['execution_policy']) == set(recorded['catalog']['execution_policy'])
    # It offers a bot only with an available address, so it says the address is missing, as it did before.
    assert catalog['endpoint'] == {'available': False, 'reason': 'not_configured'}, catalog

    # The older registration call names an address and no saved machine. It gets no route from this answer.
    room = _create(home, 'old-home', catalog)
    refused = home.answer_to('groups.peer.register', room_id=room['room_id'], member_id='rev', catalog=catalog,
                             target_url=laptop.link.url, target_profile='default', grant='not-a-grant')
    assert refused['error']['message'] in ('peer_target_mismatch', 'peer_target_unsupported'), refused
    _holds_nothing_for(home, room['room_id'])
