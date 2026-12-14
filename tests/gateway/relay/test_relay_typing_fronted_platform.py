"""A routed stream pauses typing while the handler finishes post-turn work."""
import asyncio
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio
from websockets.protocol import State

from gateway.config import GatewayConfig, Platform, PlatformConfig, StreamingConfig
from gateway.stream_consumer import GatewayStreamConsumer
from gateway.platform_registry import PlatformEntry, platform_registry
from gateway.profile_routing import parse_profile_routes
from gateway.relay.adapter import RelayAdapter
from gateway.relay.descriptor import CapabilityDescriptor
from gateway.relay.ws_transport import WebSocketRelayTransport
from gateway.run import GatewayRunner, _profile_runtime_scope
from gateway.session_authorities import SessionAuthorities
from gateway.session_authority import initialize_session_authority
from gateway.session_results import execution_result
from hermes_constants import get_hermes_home
from tests.gateway.relay.stub_connector import StubConnector
from tests.waiting import async_wait_until

INTERVAL = 0.02


class _ConnectorSocket:
    """Exercise real outbound encoding and ACK handling without opening a socket."""

    def __init__(self, transport, connector):
        self.state = State.OPEN
        self.transport, self.connector = transport, connector
        self.frames = []
        self.typing_times = []

    async def send(self, line):
        frame = json.loads(line)
        self.frames.append(frame)
        if frame['type'] == 'outbound':
            if frame['action']['op'] == 'typing':
                self.typing_times.append(asyncio.get_running_loop().time())
            result = await self.connector.send_outbound(frame['action'], platform=frame.get('platform'))
            await self.transport._on_outbound_result({
                'requestId': frame['requestId'], 'result': result})
        elif frame['type'] == 'going_idle':
            await self.transport._on_going_idle_ack(frame)

    async def close(self):
        pass


@pytest_asyncio.fixture
async def routed_relay(tmp_path, monkeypatch):
    root = tmp_path / '.hermes'
    routed = root / 'profiles' / 'satellite'
    routed.mkdir(parents=True)
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    monkeypatch.setenv('HERMES_HOME', str(root))
    monkeypatch.setenv('GATEWAY_RELAY_PLATFORMS', 'example-app')
    # Like a name-only plugin: neither gate permits a native adapter.
    entry = PlatformEntry(name='example-app', label='App', adapter_factory=lambda cfg: None,
                          check_fn=lambda: False, is_connected=lambda cfg: False)
    platform_registry.register(entry)
    display = {'display': {'streaming': True, 'tool_progress': 'all', 'platforms': {
        'example-app': {'streaming': True, 'tool_progress': 'off'}}},
        'streaming': {'enabled': True, 'transport': 'auto', 'edit_interval': 0.8,
                      'buffer_threshold': 24}}
    for home in (root, routed):
        (home / 'config.yaml').write_text(json.dumps(display))
    # Both profiles are preconfigured. Avoid first-run home initialization.
    monkeypatch.setattr('hermes_cli.config._HERMES_HOME_ENSURED', {str(root), str(routed)})
    config = GatewayConfig(multiplex_profiles=True)
    config._runtime_profile_homes = (('default', root), ('satellite', routed))
    config.profile_routes = parse_profile_routes([
        {'name': 'app-route', 'platform': 'example-app', 'chat_id': 'user', 'profile': 'satellite'}])
    runner = GatewayRunner(config)
    registry = runner.session_authorities = SessionAuthorities(root, multiplexed=True)
    for name, home in config._runtime_profile_homes:
        with _profile_runtime_scope(home, {}):
            authority = await initialize_session_authority(
                runner, profile_id=str(home), instance_id='test-owner', register=name == 'default')
        registry.add(home, authority, name=name)
    desc = CapabilityDescriptor(1, 'example-app', 'App', 32000, False, True, False,
                                'markdown', 'chars', supported_ops=(
                                    'send', 'edit', 'typing', 'prompt', 'react', 'get_chat_info'))
    connector = StubConnector(desc)
    # Exercise transport framing in process.
    transport = WebSocketRelayTransport('ws://127.0.0.1:1/relay', 'example-app', 'bot',
                                        gateway_id='test-gateway', upgrade_secret='test-secret')
    socket = _ConnectorSocket(transport, connector)
    transport._ws = socket
    await transport._on_descriptor({'descriptor': json.loads(desc.to_json())})

    async def connected():
        return True

    monkeypatch.setattr(transport, 'connect', connected)
    adapter = RelayAdapter(PlatformConfig.from_dict({'enabled': True, 'extra': {}}), desc, transport)
    adapter.gateway_runner = runner
    runner.adapters[Platform.RELAY] = adapter
    runner._wire_adapter_handlers(adapter)
    monkeypatch.setattr(adapter, '_keep_typing', partial(adapter._keep_typing, interval=INTERVAL))
    assert await adapter.connect()
    rig = SimpleNamespace(runner=runner, adapter=adapter, connector=connector, transport=transport,
                          socket=socket, root=root, routed=routed, authority=registry.for_home(routed))
    try:
        yield rig
    finally:
        tasks = [live.task for owner in registry for live in owner.sessions.values()
                 if live.task is not None and not live.task.done()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await adapter.disconnect()
        runner.session_store.close_all_db_handles()
        runner.close_all_session_db_handles()
        platform_registry.unregister('example-app')


async def _push(rig, message_id='m1'):
    await rig.transport._on_inbound({'type': 'inbound', 'bufferId': message_id, 'event': {
        'text': 'hello', 'message_id': message_id, 'source': {
            'platform': 'example-app', 'chat_id': 'user', 'user_id': 'user',
            'chat_type': 'dm', 'thread_id': 'thread-1'}}})
    await async_wait_until(
        lambda: any(f['type'] == 'inbound_ack' and f['bufferId'] == message_id for f in rig.socket.frames),
        timeout=15, what='the connector acknowledgement after admission',
    )


@pytest.mark.asyncio
async def test_streamed_final_pauses_typing_before_post_turn_work(routed_relay, monkeypatch):
    rig = routed_relay
    finalized, finish = asyncio.Event(), asyncio.Event()

    follow_up = asyncio.Event()

    async def turn(event, *_args, **_kwargs):
        assert (get_hermes_home(), event.source.profile) == (rig.routed, 'satellite')
        if event.message_id == 'm2':
            count = len(rig.socket.typing_times)
            await async_wait_until(lambda: len(rig.socket.typing_times) > count,
                                   what='typing refresh for the queued turn')
            follow_up.set()
            execution_result.get()['result'] = {'final_response': 'second', 'messages': []}
            return 'second'

        config, before_finalize = rig.runner._build_stream_consumer_config(
            event.source, StreamingConfig(edit_interval=0.01, buffer_threshold=1, cursor=''),
            rig.adapter, on_missing_cursor='raise')
        consumer = GatewayStreamConsumer(
            rig.adapter, event.source.chat_id, config,
            metadata={'thread_id': event.source.thread_id}, on_before_finalize=before_finalize)
        task = asyncio.create_task(consumer.run())
        try:
            consumer.on_delta('partial')
            await async_wait_until(lambda: any(f['op'] == 'send' for f in rig.connector.sent),
                                   what='the streaming preview at the connector')
            await async_wait_until(lambda: len(rig.socket.typing_times) >= 3,
                                   what='typing during the streaming preview')
            consumer.finish('streamed final')
            await task
            assert consumer.final_content_delivered
            finalized.set()
            await finish.wait()  # Persistence and post-turn hooks still own the handler.
            execution_result.get()['result'] = {'final_response': 'streamed final', 'messages': []}
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    monkeypatch.setattr(rig.runner, '_handle_message_with_agent', turn)
    try:
        await _push(rig)
        await asyncio.wait_for(finalized.wait(), 10)
        final_index = next(i for i, frame in enumerate(rig.connector.sent)
                           if frame['op'] == 'edit' and frame['content'] == 'streamed final')
        await _push(rig, 'm2')
        quiet = asyncio.Event()
        asyncio.get_running_loop().call_later(6 * INTERVAL, quiet.set)
        await asyncio.wait_for(quiet.wait(), 5)
        assert not any(frame['op'] == 'typing' for frame in rig.connector.sent[final_index + 1:])
        assert any(not live.task.done() for live in rig.authority.sessions.values())
    finally:
        finish.set()
    await asyncio.wait_for(follow_up.wait(), 10)
    await async_wait_until(lambda: all(live.task.done() for live in rig.authority.sessions.values()),
                           what='the streamed turn to finish its post-turn work')


@pytest.mark.parametrize('platform, via_relay, supported, expected', [
    (Platform.TELEGRAM, False, True, True),
    (Platform.SLACK, False, True, False),
    (Platform.SLACK, True, False, False),
    (Platform.SLACK, True, True, True),
])
def test_stream_pause_requires_an_eligible_transport_and_callable(platform, via_relay, supported, expected):
    chats = []
    adapter = SimpleNamespace(pause_typing_for_chat=chats.append if supported else None)
    source = SimpleNamespace(platform=platform, delivered_via_upstream_relay=via_relay, chat_id='chat')
    _, pause = GatewayRunner._build_stream_consumer_config(
        None, source, StreamingConfig(), adapter, on_missing_cursor='raise')
    assert (pause is not None) is expected
    if expected:
        pause()
        assert chats == ['chat']
