"""A member's machine dies or sleeps: real gateways, killed and restarted. The room recovers by itself, says who
is offline once, and no turn reaches a model twice (counted at the fake model)."""
import asyncio
from contextlib import ExitStack, contextmanager
import time

import pytest

from tests.gateway import test_session_group_peer_daemons as _base
from tests.gateway.fixtures.local_recovery_probe import daemon, rpc, websocket

pytestmark = pytest.mark.live_system_guard_bypass

gateways = _base.gateways


def _runs(g, marker):
    """How many turns the member's model was asked to run whose newest message carries *marker*."""
    return sum(marker in _base._last_user_text(body) for body in g.target_model.requests)


async def _seat(home_ws, target_ws, *rooms):
    catalog = (await _base._room_link(target_ws))['catalog']
    pinned = {'kind': 'peer', 'peer_id': 'target-gateway', 'installation_id': catalog['installation_id'],
              'profile': 'default', 'capability_digest': catalog['catalog_digest']}
    for room_id in rooms:
        room = (await rpc(home_ws, 'groups.create', room_id=room_id, name=room_id, members=[
            {'member_id': 'host', 'profile': 'default', 'handle': 'host'},
            {'member_id': 'reviewer', 'profile': 'default', 'handle': 'reviewer', 'target': pinned}]))['result']['room']
        invited = await _base._invite(target_ws, room)
        joined = await rpc(home_ws, 'groups.peer.register', room_id=room_id, member_id='reviewer', target_profile='default',
                           target_url=catalog['endpoint']['url'], grant=invited['grant'], catalog=catalog)
        assert joined['result']['registered'], joined
        await _send(home_ws, room_id, f'hello-{room_id}', '@reviewer HELLO')
        await _log(home_ws, room_id, lambda events: _texts(events) == ['PEER_REPLY'])


async def _send(ws, room_id, event_id, text, thread='thread'):
    sent = await rpc(ws, 'groups.send', room_id=room_id, event_id=event_id, payload={'text': text, 'thread_id': thread})
    assert sent['result']['accepted'], sent


async def _log(ws, room_id, ready, timeout=120):
    return await _base._wait_rpc(
        ws, 'groups.log', lambda result: result['events'] if ready(result['events']) else None, timeout=timeout, room_id=room_id)


def _texts(events):
    return [e['payload']['text'] for e in events if e['kind'] == 'message.member']


def _notices(events):
    return [e['payload']['reason_code'] for e in events if e['kind'] == 'member.unavailable']


def _kinds(events, kind):
    return [e for e in events if e['kind'] == kind]


async def _route(ws, room_id='room'):
    state = (await rpc(ws, 'groups.state', room_id=room_id))['result']['driver_status']
    return next(route for route in state['peer_routes'] if route['member_id'] == 'reviewer')


async def _offline(ws, queued, room_id='room'):
    def ready(result):
        route, = [r for r in result['driver_status']['peer_routes'] if r['member_id'] == 'reviewer']
        return route if (route['status'], route.get('queued')) == ('offline', queued) else None
    return await _base._wait_rpc(ws, 'groups.state', ready, timeout=90, room_id=room_id)


@contextmanager
def _machines(g):
    """The home gateway up throughout, and the member's gateway to kill and start again."""
    with ExitStack() as stack:
        member = {'stack': None}

        def start():
            member['stack'] = stack.enter_context(ExitStack())
            proc, desc = member['stack'].enter_context(daemon(g.root, g.target, g.target_env, barrier=False))
            member['proc'] = proc
            return desc

        def kill():
            member['proc'].kill()
            member['proc'].wait(10)
            member['stack'].close()
        target_desc = start()
        _, home_desc = stack.enter_context(daemon(g.root, g.home, g.home_env, barrier=False))
        yield home_desc, target_desc, start, kill


def test_member_killed_mid_turn_ends_that_turn_with_a_reason_and_goes_on(gateways):
    """The lost turn may have acted: it fails with the restart as its reason, is never sent again, and a
    message sent meanwhile is answered, all without Retry or Discard."""
    g = gateways('HOLD_CRASH')

    async def drive(home_desc, target_desc, start, kill):
        async with websocket(g.home, home_desc) as ws:
            async with websocket(g.target, target_desc) as target_ws:
                await _seat(ws, target_ws, 'room')
            await _send(ws, 'room', 'crash', '@reviewer HOLD_CRASH')
            assert await asyncio.to_thread(g.target_model.gates['HOLD_CRASH'][0].wait, 90)
            await asyncio.to_thread(kill)
            await _send(ws, 'room', 'after', '@reviewer AFTER_CRASH', thread='other')
            await _log(ws, 'room', lambda events: _kinds(events, 'turn.deferred'))  # away longer than the room waits
            await asyncio.to_thread(start)
            events = await _log(ws, 'room', lambda events: len(_texts(events)) == 2 and _kinds(events, 'turn.failed'))
            failed, = _kinds(events, 'turn.failed')
            assert failed['payload']['error'] == 'member gateway restarted', failed
            assert (_runs(g, 'HOLD_CRASH'), _runs(g, 'AFTER_CRASH')) == (1, 1)
            state = (await rpc(ws, 'groups.state', room_id='room'))['result']['driver_status']
            assert state['pending_actions'] == [] and not state['blocked'], state
            assert (await _route(ws))['status'] == 'ready'

    with _machines(g) as machines:
        asyncio.run(drive(*machines))


def test_messages_to_an_offline_member_wait_visibly_and_are_answered_once(gateways):
    """Two threads and a newer message in one of them. Nothing is silent, the room goes on without the member,
    one notice says it is offline and one says it is back, and the newer message's turn carries the older one."""
    g = gateways()

    async def drive(home_desc, target_desc, start, kill):
        async with websocket(g.home, home_desc) as ws:
            async with websocket(g.target, target_desc) as target_ws:
                await _seat(ws, target_ws, 'room')
            await asyncio.to_thread(kill)
            before = time.time()
            await _send(ws, 'room', 'one', '@reviewer FIRST_ASK')
            route = await _offline(ws, 1)
            assert before - 5 <= route['since'] <= time.time()
            await _log(ws, 'room', lambda events: _kinds(events, 'turn.deferred'))
            await _send(ws, 'room', 'two', '@reviewer SECOND_ASK')
            await _send(ws, 'room', 'side', '@reviewer SIDE_ASK', thread='other')
            await _offline(ws, 3)
            # The other member still answers while this one is away.
            await _send(ws, 'room', 'host', '@host HOST_ASK', thread='third')
            events = await _log(ws, 'room', lambda events: 'HOME_REPLY' in _texts(events))
            await asyncio.sleep(12)  # health: allow HX013 -- checks that several more tries add nothing to the log
            events = (await rpc(ws, 'groups.log', room_id='room'))['result']['events']
            assert _notices(events) == ['member_offline'], events
            assert len(_kinds(events, 'turn.deferred')) == 3, events
            await asyncio.to_thread(start)
            events = await _log(ws, 'room', lambda events: _texts(events).count('PEER_REPLY') == 3)
            assert _notices(events) == ['member_offline', 'member_back'], events
            assert (_runs(g, 'SECOND_ASK'), _runs(g, 'SIDE_ASK')) == (1, 1)
            both, = [body for body in g.target_model.requests if 'SECOND_ASK' in _base._last_user_text(body)]
            assert 'FIRST_ASK' in _base._last_user_text(both) and _runs(g, 'FIRST_ASK') == 1
            assert not _kinds(events, 'turn.failed'), events

    with _machines(g) as machines:
        asyncio.run(drive(*machines))


def test_a_message_to_someone_else_leaves_an_offline_members_turn_to_be_answered(gateways):
    """In the same thread. One turn was never sent and one was cut off with its reply unknown: the first is
    answered once when the machine is back, the second ends with its reason, and neither is dropped."""
    g = gateways('HOLD_CRASH')

    async def drive(home_desc, target_desc, start, kill):
        async with websocket(g.home, home_desc) as ws:
            async with websocket(g.target, target_desc) as target_ws:
                await _seat(ws, target_ws, 'room')
            await _send(ws, 'room', 'sent', '@reviewer HOLD_CRASH', thread='cut')
            assert await asyncio.to_thread(g.target_model.gates['HOLD_CRASH'][0].wait, 90)
            await asyncio.to_thread(kill)
            await _log(ws, 'room', lambda events: _kinds(events, 'turn.deferred'))
            await _send(ws, 'room', 'one', '@reviewer FIRST_ASK')
            await _log(ws, 'room', lambda events: len(_kinds(events, 'turn.deferred')) == 2)
            for thread in ('thread', 'cut'):
                await _send(ws, 'room', f'host-{thread}', f'@host HOST_ASK {thread}', thread=thread)
            await _log(ws, 'room', lambda events: _texts(events).count('HOME_REPLY') == 2)
            await asyncio.to_thread(start)
            events = await _log(ws, 'room', lambda events: _texts(events).count('PEER_REPLY') == 2 and _kinds(events, 'turn.failed'))
            assert (_runs(g, 'FIRST_ASK'), _runs(g, 'HOLD_CRASH')) == (1, 1)
            assert not _kinds(events, 'turn.cancelled'), events

    with _machines(g) as machines:
        asyncio.run(drive(*machines))
