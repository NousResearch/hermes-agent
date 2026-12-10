"""Lost peer-gateway admission reply recovery without duplicate execution."""
import asyncio
import sqlite3

import pytest

from tests.gateway import test_session_group_peer_daemons as _base
from tests.gateway.fixtures.local_recovery_probe import daemon, websocket

pytestmark = pytest.mark.live_system_guard_bypass

gateways = _base.gateways


def test_a_lost_admission_reply_never_runs_the_peer_turn_twice(gateways):
    """The member's gateway admits the turn, its reply is lost, and the home's identical replay
    is refused before admission. That refusal proves nothing about the first request, so the home recovers the
    same attempt: the member's gateway runs the turn once and the room gets one reply."""
    g = gateways(lossy=True)

    async def drive(home_desc, target_desc):
        async with websocket(g.home, home_desc) as home_ws, websocket(g.target, target_desc) as target_ws:
            catalog = (await _base._room_link(target_ws))['catalog']
            room = await _base._create(home_ws, catalog)
            invited = await _base._invite(target_ws, room)
            registered = await _base._register(home_ws, catalog, invited['grant'])
            assert registered['result']['registered'], registered

            await _base._send(home_ws, 'ask', '@reviewer LOST_REPLY_PROOF')
            reply, = await _base._events(home_ws, 'message.member', timeout=90)
            assert (reply['payload']['member_id'], reply['payload']['text']) == ('reviewer', 'PEER_REPLY'), reply
            assert g.relay.admissions == 1 and g.relay.replay_refused.is_set()
            assert not await _base._events(home_ws, 'turn.failed', count=0)
            assert sum('LOST_REPLY_PROOF' in _base._last_user_text(r) for r in g.target_model.requests) == 1
            with sqlite3.connect(f'file:{g.target / "runs_idempotency.db"}?mode=ro', uri=True) as db:
                (key,), = db.execute('SELECT idempotency_key FROM run_idempotency').fetchall()
            assert key.startswith('room:dtask:') and key.endswith(':1'), key

    with daemon(g.root, g.target, g.target_env, barrier=False) as (_, target_desc):
        with daemon(g.root, g.home, g.home_env, barrier=False) as (_, home_desc):
            asyncio.run(drive(home_desc, target_desc))
