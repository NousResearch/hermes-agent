"""Recurring prompts fire on a Relay-fronted chat: a /loop wakeup is delivered through the Relay
that fronts the route's platform (also after a gateway restart, when nothing warmed the Relay's
per-chat egress routing), and a heartbeat set before the chat's first ordinary message still fires
(the route has no committed input for an automation admission to borrow yet).

Real session authority, real ``RelayAdapter`` over a loopback websocket connector; only the
model turn is stubbed.
"""
import asyncio
import json
import time
from contextlib import asynccontextmanager

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.run import GatewayRunner
from gateway.session_results import execution_result
from tests.waiting import async_wait_until

websockets = pytest.importorskip('websockets')


class _Connector:
    def __init__(self):
        from gateway.relay.descriptor import CapabilityDescriptor
        self.descriptor = CapabilityDescriptor(1, 'telegram', 'Fixture', 4096, False, True, False, 'plain', 'chars')
        self.outgoing, self.ready = [], asyncio.Queue()

    async def __call__(self, ws):
        await ws.recv()  # hello
        await ws.send(json.dumps({'type': 'descriptor', 'descriptor': json.loads(self.descriptor.to_json())}) + '\n')
        await self.ready.put(ws)
        async for line in ws:
            frame = json.loads(line)
            self.outgoing.append(frame)
            if frame['type'] == 'outbound':
                await ws.send(json.dumps({'type': 'outbound_result', 'requestId': frame['requestId'],
                                          'result': {'success': True, 'message_id': 'sent'}}) + '\n')
            elif frame['type'] == 'going_idle':
                await ws.send(json.dumps({'type': 'going_idle_ack'}) + '\n')

    def replies(self, chat_id):
        return [f['action'] for f in self.outgoing if f.get('type') == 'outbound'
                and f['action'].get('op') in ('send', 'edit') and f['action'].get('chat_id') == chat_id]


@asynccontextmanager
async def _connector_server():
    """The Relay connector stand-in; it outlives a gateway restart, as the real connector does."""
    connector = _Connector()
    async with websockets.serve(connector, '127.0.0.1', 0) as server:
        yield connector, f'ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/relay'


@asynccontextmanager
async def _relay_only_gateway(tmp_path, monkeypatch, turns, served, instance_id='recurring'):
    """A gateway whose ONLY adapter is the Relay fronting telegram, with a live session authority."""
    from gateway.relay.adapter import RelayAdapter
    from gateway.relay.ws_transport import WebSocketRelayTransport
    from gateway.session_authority import initialize_session_authority

    connector, url = served
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))

    async def turn(event, *_args, **_kwargs):
        turns.append(event.text)
        if (result := execution_result.get()) is not None:  # unset on an internal turn's direct path
            result['result'] = {'final_response': 'reply', 'messages': []}
        return 'reply'

    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
    authority = await initialize_session_authority(runner, profile_id='default', instance_id=instance_id)
    transport = WebSocketRelayTransport(url, 'telegram', 'fixture-bot', gateway_id='fixture-gateway',
                                        upgrade_secret='fixture-secret', reconnect=False)
    adapter = RelayAdapter(PlatformConfig(enabled=True), connector.descriptor, transport)
    adapter.gateway_runner = runner
    runner.adapters[Platform.RELAY] = adapter
    runner._wire_adapter_handlers(adapter)
    try:
        assert await adapter.connect()
        ws = await asyncio.wait_for(connector.ready.get(), 5)

        async def send(message_id, text):
            await ws.send(json.dumps({'type': 'inbound', 'bufferId': message_id, 'event': {
                'text': text, 'message_id': message_id, 'source': {
                    'platform': 'telegram', 'chat_id': 'relay-chat', 'chat_type': 'dm',
                    'user_id': 'relay-user'}}}) + '\n')

        yield runner, connector, send
    finally:
        await adapter.disconnect()
        authority.persistence.close()


@pytest.mark.asyncio
async def test_loop_wakeup_fires_through_the_relay_fronting_the_routes_platform(tmp_path, monkeypatch):
    from hermes_cli.loops import list_active_loops

    turns = []
    async with _connector_server() as served, \
            _relay_only_gateway(tmp_path, monkeypatch, turns, served) as (runner, connector, send):
        await send('m-1', 'hello over relay')
        await async_wait_until(lambda: any(r.get('content') == 'reply' for r in connector.replies('relay-chat')),
                               timeout=20, what='first turn answered')
        await async_wait_until(lambda: not runner._is_session_running(
            next(iter(runner.session_store._entries))), timeout=20, what='first turn settled')
        await send('m-2', '/loop 30s LOOP_OVER_RELAY')
        await async_wait_until(lambda: any('Loop set' in str(r) for r in connector.replies('relay-chat')),
                               timeout=20, what='/loop answered')
        loops = list_active_loops()
        assert [state.route.get('platform') for _sid, state in loops] == ['telegram']
        for sid, state in loops:
            await runner._loop_wakeup_fire_one(sid, state, time.time(), set())
        await async_wait_until(lambda: any('LOOP_OVER_RELAY' in t for t in turns), timeout=20,
                               what='the loop wakeup ran as a turn')


@pytest.mark.asyncio
async def test_heartbeat_set_before_any_message_fires_once_due(tmp_path, monkeypatch):
    """A /heartbeat (now ``/loop … --later --forever``) set before any ordinary message fires once due."""
    from hermes_cli.loops import LoopManager, list_active_loops, save_loop

    turns = []
    async with _connector_server() as served, \
            _relay_only_gateway(tmp_path, monkeypatch, turns, served) as (runner, connector, send):
        await send('m-1', '/loop 1m HEARTBEAT_FIRST --later --forever')
        await async_wait_until(lambda: any('Loop set' in str(r)
                                           for r in connector.replies('relay-chat')),
                               timeout=20, what='/loop answered')
        assert turns == []  # only a command so far: nothing committed on the route
        [(sid, state)] = list_active_loops()
        state.next_due_at = time.time() - 1  # one interval has elapsed
        save_loop(sid, state)
        await runner._loop_wakeup_fire_one(sid, state, time.time(), set())
        await async_wait_until(lambda: any('HEARTBEAT_FIRST' in t for t in turns), timeout=20,
                               what='the due heartbeat ran as a turn')
        assert LoopManager(sid).state.ticks_fired == 1


@pytest.mark.asyncio
async def test_loop_wakeup_after_a_restart_replies_with_the_chats_relay_routing(tmp_path, monkeypatch):
    """The second gateway receives nothing live for the chat, so its Relay egress caches are cold:
    the wakeup's reply must still carry the chat's ``user_id`` the connector routes a DM by."""
    from hermes_cli.loops import list_active_loops

    turns = []
    async with _connector_server() as served:
        async with _relay_only_gateway(tmp_path, monkeypatch, turns, served, 'boot-1') as (_r, connector, send):
            await send('m-1', 'hello over relay')
            await async_wait_until(lambda: any(r.get('content') == 'reply' for r in connector.replies('relay-chat')),
                                   timeout=20, what='first turn answered')
            await send('m-2', '/loop 30s LOOP_AFTER_RESTART')
            await async_wait_until(lambda: any('Loop set' in str(r) for r in connector.replies('relay-chat')),
                                   timeout=20, what='/loop answered')
        turns.clear()
        connector.outgoing.clear()
        async with _relay_only_gateway(tmp_path, monkeypatch, turns, served, 'boot-2') as (runner, connector, _send):
            for sid, state in list_active_loops():
                await runner._loop_wakeup_fire_one(sid, state, time.time(), set())
            await async_wait_until(lambda: any('LOOP_AFTER_RESTART' in t for t in turns), timeout=20,
                                   what='the loop wakeup ran as a turn')
            await async_wait_until(lambda: connector.replies('relay-chat'), timeout=20, what='the wakeup replied')
            assert [(r.get('metadata') or {}).get('user_id') for r in connector.replies('relay-chat')] == ['relay-user']



@pytest.mark.asyncio
async def test_saved_prompts_stop_firing_once_their_sender_leaves_the_allowlist(tmp_path, monkeypatch):
    """A heartbeat set before any ordinary message, and a /loop tick the authority cannot admit, run
    as internal turns, which skip the inbound allowlist. A sender the operator removed after saving
    them must not keep starting turns; an allowed sender's still fire. The chat is made a native one
    (no Relay delivery marker), whose access the gateway's own allowlist decides."""
    from hermes_cli.heartbeat import HeartbeatManager, HeartbeatState, save_heartbeat
    from hermes_cli.loops import list_active_loops, save_loop

    monkeypatch.setenv('GATEWAY_ALLOWED_USERS', 'relay-user')
    turns = []
    async with _connector_server() as served, \
            _relay_only_gateway(tmp_path, monkeypatch, turns, served) as (runner, connector, send):
        await send('m-2', '/loop 30s LOOP_AFTER_REMOVAL')
        await async_wait_until(lambda: any('Loop set' in str(r) for r in connector.replies('relay-chat')),
                               timeout=20, what='/loop answered')
        entry = next(e for e in runner.session_store.list_sessions() if e.origin and e.origin.chat_id == 'relay-chat')
        # The command holds the chat until its reply is acknowledged; a tick then is skipped, not queued.
        adapter = runner.adapters[Platform.RELAY]
        await async_wait_until(lambda: entry.session_key not in adapter._active_sessions
                               and not runner._is_session_running(entry.session_key),
                               timeout=20, what='/loop settled')
        # A heartbeat saved before /heartbeat retired (its row as that command wrote it) keeps its engine.
        save_heartbeat(entry.session_id, HeartbeatState(prompt='HEARTBEAT_AFTER_REMOVAL', interval_seconds=60))
        entry.origin.delivered_via_upstream_relay = False

        # The reply is sent before the command's own turn lets go of the chat, and a busy chat is skipped.
        adapter = runner._delivery_adapter_for(entry.origin)
        await async_wait_until(lambda: entry.session_key not in adapter._active_sessions, timeout=20,
                               what='the /loop command settled')

        async def poll_heartbeat():
            state = HeartbeatManager(entry.session_id).state
            state.created_at = time.time() - 120 * (state.fire_count + 1)  # an interval has elapsed
            save_heartbeat(entry.session_id, state)
            await runner._heartbeat_poll_once({entry.session_key: (runner._restored_source(entry), entry.session_id)})

        async def fire_loop():
            for sid, loop in list_active_loops():
                loop.next_due_at = time.time() - 1
                save_loop(sid, loop)
                await runner._loop_wakeup_fire_one(sid, loop, time.time(), set())

        monkeypatch.setenv('GATEWAY_ALLOWED_USERS', 'someone-else')  # the operator removes the sender
        await poll_heartbeat()  # a refused tick returns before any turn is spawned
        await fire_loop()
        assert turns == []
        assert HeartbeatManager(entry.session_id).state.fire_count == 0

        monkeypatch.setenv('GATEWAY_ALLOWED_USERS', 'relay-user')
        # One at a time: a loop fired beside a heartbeat still starting can run first and leave it unfired.
        await poll_heartbeat()
        await async_wait_until(lambda: any('HEARTBEAT_AFTER_REMOVAL' in t for t in turns), timeout=20,
                               what="the allowed sender's heartbeat ran")
        await async_wait_until(lambda: not runner._is_session_running(entry.session_key), timeout=20,
                               what='the heartbeat turn settled')
        await fire_loop()
        await async_wait_until(lambda: any('LOOP_AFTER_REMOVAL' in t for t in turns), timeout=20,
                               what="the allowed sender's loop ran")
