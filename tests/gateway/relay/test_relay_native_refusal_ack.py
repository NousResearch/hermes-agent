"""A refused relay native admission is acknowledged on the same socket, never a replay loop."""
import asyncio
import json

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from gateway.session_results import execution_result
from persistence_assembly import close_stores_under
from tests.waiting import async_wait_until


@pytest.mark.asyncio
async def test_refused_relay_frame_is_acked_and_the_reader_keeps_serving(tmp_path, monkeypatch, caplog):
    websockets = pytest.importorskip('websockets')
    from gateway.relay.adapter import RelayAdapter
    from gateway.relay.descriptor import CapabilityDescriptor
    from gateway.relay.ws_transport import WebSocketRelayTransport

    sockets, outgoing, ready = [], [], asyncio.Queue()
    descriptor = CapabilityDescriptor(1, 'telegram', 'Fixture', 4096, False, True, False, 'plain', 'chars')

    async def connector(ws):
        await ws.recv()  # hello
        await ws.send(json.dumps({'type': 'descriptor', 'descriptor': json.loads(descriptor.to_json())}) + '\n')
        sockets.append(ws)
        await ready.put(ws)
        async for line in ws:
            frame = json.loads(line)
            outgoing.append(frame)
            if frame['type'] == 'outbound':
                await ws.send(json.dumps({'type': 'outbound_result', 'requestId': frame['requestId'],
                                          'result': {'success': True, 'message_id': 'sent'}}) + '\n')

    turns = []

    async def turn(event, *_args, **_kwargs):
        turns.append(event.text)
        execution_result.get()['result'] = {'final_response': 'ok', 'messages': []}
        return 'ok'

    async with websockets.serve(connector, '127.0.0.1', 0) as relay:
        transport = WebSocketRelayTransport(
            f'ws://127.0.0.1:{relay.sockets[0].getsockname()[1]}/relay', 'telegram', 'fixture-bot',
            gateway_id='fixture-gateway', upgrade_secret='fixture-secret', reconnect=True, reconnect_backoff_s=.05)
        runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
        monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
        authority = await initialize_session_authority(runner, profile_id='default', instance_id='relay-refusal')
        adapter = RelayAdapter(PlatformConfig(enabled=True), descriptor, transport)
        adapter.gateway_runner = runner
        runner.adapters[Platform.RELAY] = adapter
        runner._wire_adapter_handlers(adapter)
        try:
            assert await adapter.connect()
            ws = await asyncio.wait_for(ready.get(), 5)
            source = {'platform': 'telegram', 'chat_id': 'relay-chat', 'chat_type': 'dm', 'user_id': 'relay-user'}
            # A platform this socket never advertised: refused (permission_denied) on every replay.
            refused = {'text': 'for another platform', 'message_id': 'r1', 'source': {**source, 'platform': 'discord'}}
            ok = {'text': 'hello', 'message_id': 'r2', 'source': source}
            for event, buffer_id in ((refused, 'buf-refused'), (ok, 'buf-ok')):
                await ws.send(json.dumps({'type': 'inbound', 'event': event, 'bufferId': buffer_id}) + '\n')
            acked = lambda: {f.get('bufferId') for f in outgoing if f.get('type') == 'inbound_ack'}
            await async_wait_until(lambda: {'buf-refused', 'buf-ok'} <= acked() and turns,
                                   timeout=20, what='both frames acknowledged and the valid one run')
            await async_wait_until(lambda: 'hello' in turns, timeout=10, what='the valid frame run')
            assert turns == ['hello']
            assert 'relay inbound refused (permission_denied)' in caplog.text
            assert len(sockets) == 1, 'the refusal tore the relay socket down and re-dialed'

            # A command skips native admission: it must not act on the session another adapter keeps.
            commands = []

            async def handler(event):
                commands.append((event.source.platform.value, event.text))

            adapter.set_message_handler(handler)
            for platform, buffer_id in (('discord', 'buf-cmd-refused'), ('telegram', 'buf-cmd')):
                event = {'text': '/new', 'message_type': 'command', 'message_id': buffer_id,
                         'source': {**source, 'platform': platform}}
                await ws.send(json.dumps({'type': 'inbound', 'event': event, 'bufferId': buffer_id}) + '\n')
            await async_wait_until(lambda: {'buf-cmd-refused', 'buf-cmd'} <= acked() and commands,
                                   timeout=20, what='both commands acknowledged and the valid one run')
            assert commands == [('telegram', '/new')]
            # A forwarded interaction names its platform too.
            forwarded = []

            async def passthrough(forward, _buffer_id=None):
                forwarded.append(forward.platform)

            transport.set_passthrough_handler(passthrough)
            for platform in ('discord', 'telegram'):
                await ws.send(json.dumps({'type': 'passthrough_forward', 'forward': {
                    'platform': platform, 'botId': 'fixture-bot', 'method': 'POST', 'path': '/', 'headers': [],
                    'bodyB64': ''}, 'bufferId': f'buf-forward-{platform}'}) + '\n')
            await async_wait_until(lambda: forwarded and 'buf-forward-discord' in acked(), timeout=20,
                                   what='the valid forward handled and the refused one acknowledged')
            assert forwarded == ['telegram']
            assert set(adapter._platform_by_chat.values()) == {'telegram'}, 'a refused frame re-labelled the chat'
        finally:
            await adapter.disconnect()
            close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_a_platform_announced_in_another_letter_case_is_not_refused():
    """``GATEWAY_RELAY_PLATFORMS=Discord`` announces ``Discord``; frames parse to ``discord``."""
    from gateway.relay.ws_transport import WebSocketRelayTransport

    transport = WebSocketRelayTransport('ws://127.0.0.1:1/relay', 'Discord', 'fixture-bot')
    handled = []

    async def inbound(event):
        handled.append((event.source.platform.value, event.text))

    async def passthrough(forward, _buffer_id=None):
        handled.append((forward.platform, forward.path))

    transport.set_inbound_handler(inbound)
    transport.set_passthrough_handler(passthrough)
    for platform in ('discord', 'telegram'):
        await transport._handle_frame(json.dumps({'type': 'inbound', 'event': {
            'text': '/new', 'message_type': 'command', 'source': {'platform': platform, 'chat_id': 'c'}}}))
        await transport._handle_frame(json.dumps({'type': 'passthrough_forward', 'forward': {
            'platform': platform, 'path': '/interactions'}}))
    assert handled == [('discord', '/new'), ('discord', '/interactions')]


# Frames a connector can put on the wire before any descriptor arrives: no
# platform is negotiated, so none of them may set up a handshake.
BAD_FIRST_FRAMES = {
    'unnamed-descriptor': json.dumps({'type': 'descriptor', 'descriptor': None}),
    'empty-descriptor': json.dumps({'type': 'descriptor'}),
    'bad-json': '{"type": "descriptor", "descriptor": {',
    'digit-bomb': '{"type": "descriptor", "descriptor": ' + '9' * 5000 + '}',
}


@pytest.mark.parametrize('retry', [False, True])
@pytest.mark.parametrize('first_frame', list(BAD_FIRST_FRAMES.values()), ids=list(BAD_FIRST_FRAMES))
@pytest.mark.asyncio
async def test_a_pre_handshake_frame_never_acks_a_buffered_inbound(retry, first_frame, tmp_path, monkeypatch):
    """A frame that cannot complete a handshake (no platform, unparseable) registers
    nothing, so the connector's next buffered delivery would be refused
    (permission_denied) and ACKed away — the message lost. The dial must die BEFORE
    that drain instead, leaving the buffer unacked for the reconnect's named
    handshake to replay once.

    ``retry`` toggles whether the connector already pushed that buffered frame on
    the bad dial (a redelivery of an earlier attempt) or only after a named
    handshake: neither may produce a dial-1 ACK or a duplicate turn."""
    websockets = pytest.importorskip('websockets')
    from gateway.relay.adapter import RelayAdapter
    from gateway.relay.descriptor import CapabilityDescriptor
    from gateway.relay.ws_transport import WebSocketRelayTransport

    descriptor = CapabilityDescriptor(1, 'telegram', 'Fixture', 4096, False, True, False, 'plain', 'chars')
    buffered = {'text': 'buffered hello', 'message_id': 'b1',
                'source': {'platform': 'telegram', 'chat_id': 'relay-chat', 'chat_type': 'dm', 'user_id': 'relay-user'}}
    buffered_line = json.dumps({'type': 'inbound', 'event': buffered, 'bufferId': 'buf-1'})
    received: dict[int, list[dict]] = {}
    dials = 0

    async def connector(ws):
        nonlocal dials
        dials += 1
        dial = dials
        received[dial] = []
        await ws.recv()  # hello
        if dial == 1:
            lines = [first_frame]
            if retry:
                # Same chunk: the reader must stop at the bad frame and never
                # reach this buffered one.
                lines.append(buffered_line)
            await ws.send('\n'.join(lines) + '\n')
        else:
            await ws.send(json.dumps({'type': 'descriptor', 'descriptor': json.loads(descriptor.to_json())}) + '\n')
            await ws.send(buffered_line + '\n')
        try:
            async for line in ws:
                frame = json.loads(line)
                received[dial].append(frame)
                if frame['type'] == 'outbound':
                    await ws.send(json.dumps({'type': 'outbound_result', 'requestId': frame['requestId'],
                                              'result': {'success': True, 'message_id': 'sent'}}) + '\n')
        except websockets.exceptions.ConnectionClosed:
            pass

    turns = []

    async def turn(event, *_args, **_kwargs):
        turns.append(event.text)
        execution_result.get()['result'] = {'final_response': 'ok', 'messages': []}
        return 'ok'

    async with websockets.serve(connector, '127.0.0.1', 0) as relay:
        transport = WebSocketRelayTransport(
            f'ws://127.0.0.1:{relay.sockets[0].getsockname()[1]}/relay', 'telegram', 'fixture-bot',
            gateway_id='fixture-gateway', upgrade_secret='fixture-secret', reconnect=True, reconnect_backoff_s=.05)
        runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
        monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
        authority = await initialize_session_authority(runner, profile_id='default', instance_id='relay-unnamed')
        adapter = RelayAdapter(PlatformConfig(enabled=True), descriptor, transport)
        adapter.gateway_runner = runner
        runner.adapters[Platform.RELAY] = adapter
        runner._wire_adapter_handlers(adapter)

        def acks(dial: int) -> list[str]:
            return [frame['bufferId'] for frame in received.get(dial, ()) if frame.get('type') == 'inbound_ack']

        try:
            assert await adapter.connect()
            await async_wait_until(lambda: turns == ['buffered hello'] and acks(2) == ['buf-1'],
                                   timeout=20, what='the buffered frame replayed once on the named dial')
            assert dials == 2, 'the pre-handshake frame did not end the first dial'
            assert acks(1) == [], 'the bad dial ACKed a buffered frame (lost message)'
            assert turns == ['buffered hello'], 'the buffered frame was delivered twice'
        finally:
            await adapter.disconnect()
            close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_a_corrupted_second_descriptor_never_acks_its_platforms_traffic(tmp_path, monkeypatch):
    """Two platforms dial together: Telegram's descriptor lands, Discord's arrives
    nameless. With only Telegram registered, Discord chats are unroutable, so their
    buffered inbound would be refused and ACKed away. The dial must die so the
    reconnect's complete handshake replays that message exactly once."""
    websockets = pytest.importorskip('websockets')
    from gateway.relay.adapter import RelayAdapter
    from gateway.relay.descriptor import CapabilityDescriptor
    from gateway.relay.ws_transport import WebSocketRelayTransport

    telegram = CapabilityDescriptor(1, 'telegram', 'Telegram', 4096, False, True, False, 'plain', 'utf16')
    discord = CapabilityDescriptor(1, 'discord', 'Discord', 2000, False, True, False, 'plain', 'chars')
    buffered = {'text': 'discord hello', 'message_id': 'd1',
                'source': {'platform': 'discord', 'chat_id': 'dc-1', 'chat_type': 'dm', 'user_id': 'dc-user'}}
    buffered_line = json.dumps({'type': 'inbound', 'event': buffered, 'bufferId': 'buf-dc'})
    received: dict[int, list[dict]] = {}
    dials = 0

    async def connector(ws):
        nonlocal dials
        dials += 1
        dial = dials
        received[dial] = []
        await ws.recv()  # telegram hello
        await ws.recv()  # discord hello
        if dial == 1:
            # One chunk: Telegram negotiates, Discord's descriptor is nameless, and
            # Discord's buffered inbound must not be reached (nor acked).
            await ws.send('\n'.join([
                json.dumps({'type': 'descriptor', 'descriptor': json.loads(telegram.to_json())}),
                json.dumps({'type': 'descriptor', 'descriptor': None}),
                buffered_line,
            ]) + '\n')
        else:
            for descriptor in (telegram, discord):
                await ws.send(json.dumps({'type': 'descriptor',
                                          'descriptor': json.loads(descriptor.to_json())}) + '\n')
            await ws.send(buffered_line + '\n')
        try:
            async for line in ws:
                frame = json.loads(line)
                received[dial].append(frame)
                if frame['type'] == 'outbound':
                    await ws.send(json.dumps({'type': 'outbound_result', 'requestId': frame['requestId'],
                                              'result': {'success': True, 'message_id': 'sent'}}) + '\n')
        except websockets.exceptions.ConnectionClosed:
            pass

    turns = []

    async def turn(event, *_args, **_kwargs):
        turns.append((event.source.platform.value, event.text))
        execution_result.get()['result'] = {'final_response': 'ok', 'messages': []}
        return 'ok'

    async with websockets.serve(connector, '127.0.0.1', 0) as relay:
        transport = WebSocketRelayTransport(
            f'ws://127.0.0.1:{relay.sockets[0].getsockname()[1]}/relay', 'telegram', 'fixture-bot',
            identities=[('telegram', 'fixture-bot'), ('discord', 'fixture-app')],
            gateway_id='fixture-gateway', upgrade_secret='fixture-secret', reconnect=True, reconnect_backoff_s=.05)
        runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
        monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
        authority = await initialize_session_authority(runner, profile_id='default', instance_id='relay-2plat')
        adapter = RelayAdapter(PlatformConfig(enabled=True), telegram, transport)
        adapter.gateway_runner = runner
        runner.adapters[Platform.RELAY] = adapter
        runner._wire_adapter_handlers(adapter)

        def acks(dial: int) -> list[str]:
            return [frame['bufferId'] for frame in received.get(dial, ()) if frame.get('type') == 'inbound_ack']

        try:
            assert await adapter.connect()
            await async_wait_until(lambda: turns == [('discord', 'discord hello')] and acks(2) == ['buf-dc'],
                                   timeout=20, what='the discord buffer replayed once on the complete handshake')
            assert dials == 2, 'the corrupted second descriptor did not end the first dial'
            assert acks(1) == [], 'the half-described dial ACKed discord traffic (lost message)'
            assert turns == [('discord', 'discord hello')], 'the discord frame was delivered twice'
        finally:
            await adapter.disconnect()
            close_stores_under(authority.persistence.scope.profile_dir)
