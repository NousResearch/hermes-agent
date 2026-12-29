"""A member's outage with a Stop, with two rooms and with a home restart (real gateways)."""
import asyncio
from contextlib import ExitStack

import pytest

from tests.gateway import test_session_group_peer_daemons as _base
from tests.gateway.fixtures.local_recovery_probe import daemon, websocket
from tests.gateway.test_session_group_peer_outage_daemons import (
    _kinds, _log, _machines, _notices, _offline, _runs, _seat, _send, _texts)

pytestmark = pytest.mark.live_system_guard_bypass

gateways = _base.gateways


def test_stop_during_an_outage_keeps_the_turn_from_ever_running(gateways):
    g = gateways('HOLD_STOPPED')

    async def drive(home_desc, target_desc, start, kill):
        async with websocket(g.home, home_desc) as ws:
            async with websocket(g.target, target_desc) as target_ws:
                await _seat(ws, target_ws, 'room')
            await _send(ws, 'room', 'running', '@reviewer HOLD_STOPPED', thread='other')
            assert await asyncio.to_thread(g.target_model.gates['HOLD_STOPPED'][0].wait, 90)
            await asyncio.to_thread(kill)
            await _log(ws, 'room', lambda events: _kinds(events, 'turn.deferred'))  # may have acted: kept
            await _send(ws, 'room', 'waiting', '@reviewer NEVER_RUN')
            await _log(ws, 'room', lambda events: len(_kinds(events, 'turn.deferred')) == 2)
            assert 'result' in await _base.rpc(ws, 'groups.stop', room_id='room')
            await asyncio.to_thread(start)
            await _log(ws, 'room', lambda events: len(
                _kinds(events, 'turn.cancelled') + _kinds(events, 'turn.failed')) == 2)
            await _send(ws, 'room', 'next', '@reviewer NEXT_ASK', thread='fresh')
            events = await _log(ws, 'room', lambda events: _texts(events).count('PEER_REPLY') == 2)
            assert (_runs(g, 'HOLD_STOPPED'), _runs(g, 'NEVER_RUN'), _runs(g, 'NEXT_ASK')) == (1, 0, 1), events

    with _machines(g) as machines:
        asyncio.run(drive(*machines))


def test_two_rooms_share_one_dead_member_and_both_recover_across_a_home_restart(gateways):
    """The home restarts during the outage too: each room still gets one notice and one answer."""
    g = gateways()

    async def outage(home_desc, target_desc, kill):
        async with websocket(g.home, home_desc) as ws:
            async with websocket(g.target, target_desc) as target_ws:
                await _seat(ws, target_ws, 'room', 'second')
            await asyncio.to_thread(kill)
            for room_id in ('room', 'second'):
                await _send(ws, room_id, f'ask-{room_id}', f'@reviewer ASK_{room_id}')
            for room_id in ('room', 'second'):
                await _log(ws, room_id, lambda events: _kinds(events, 'turn.deferred'))

    async def recovery(home_desc, start):
        async with websocket(g.home, home_desc) as ws:
            for room_id in ('room', 'second'):
                await _offline(ws, 1, room_id)
            await asyncio.to_thread(start)
            for room_id in ('room', 'second'):
                events = await _log(ws, room_id, lambda events: len(_texts(events)) == 2)
                assert _notices(events) == ['member_offline', 'member_back'], events
                assert _runs(g, f'ASK_{room_id}') == 1

    with ExitStack() as stack:
        member = stack.enter_context(ExitStack())
        proc, target_desc = member.enter_context(daemon(g.root, g.target, g.target_env, barrier=False))
        with daemon(g.root, g.home, g.home_env, barrier=False) as (_, home_desc):
            asyncio.run(outage(home_desc, target_desc, lambda: (proc.kill(), proc.wait(10))))
        _, home_desc = stack.enter_context(daemon(g.root, g.home, g.home_env, barrier=False))
        asyncio.run(recovery(home_desc, lambda: stack.enter_context(
            daemon(g.root, g.target, g.target_env, barrier=False))))
