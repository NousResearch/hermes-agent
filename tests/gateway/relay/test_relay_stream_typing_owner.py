"""Final delivery pauses the producer's refresh, including while its ACK is pending."""

import asyncio
from contextlib import asynccontextmanager
from functools import partial
from types import SimpleNamespace

import pytest

from gateway.config import Platform, PlatformConfig, StreamingConfig
from gateway.relay.adapter import RelayAdapter
from gateway.relay.descriptor import CapabilityDescriptor
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_producer_lifecycle import producer_turn
from gateway.stream_consumer import GatewayStreamConsumer
from hermes_constants import get_hermes_home
from tests.gateway.relay.stub_connector import StubConnector
from tests.waiting import async_wait_until


class RefreshProbe(set):
    """Observe a real refresh decision without guessing how long a tick takes."""

    def __init__(self):
        super().__init__()
        self.tick = asyncio.Event()

    def __contains__(self, key):
        if key == 'D1':
            self.tick.set()
        return super().__contains__(key)


@pytest.fixture
def relay(monkeypatch):
    monkeypatch.setattr('hermes_cli.config._HERMES_HOME_ENSURED', {str(get_hermes_home())})
    descriptor = CapabilityDescriptor(1, 'slack', 'Slack', 2000, False, True, True, 'plain', 'chars',
                                      supported_ops=('send', 'edit', 'typing'))
    connector = StubConnector(descriptor)
    adapter = RelayAdapter(PlatformConfig(enabled=True), descriptor, connector)
    adapter._platform_by_chat['D1'] = 'slack'
    adapter._chat_type_by_chat['D1'] = 'dm'
    adapter._typing_paused = RefreshProbe()
    monkeypatch.setattr(adapter, '_keep_typing', partial(adapter._keep_typing, interval=0.02))
    return SimpleNamespace(adapter=adapter, connector=connector)


def _heartbeats(relay, anchor):
    return [f for f in relay.connector.sent if f['op'] == 'typing' and f.get('content') != ''
            and f['metadata'].get('thread_id') == anchor]


def _config(adapter, source):
    return GatewayRunner._build_stream_consumer_config(
        None, source, StreamingConfig(buffer_threshold=1, cursor=''), adapter, on_missing_cursor='raise')


@asynccontextmanager
async def _turn(relay, anchor):
    # A top-level Slack DM has no source thread. Its status belongs to the triggering message.
    source = SessionSource(platform=Platform.SLACK, chat_id='D1', delivered_via_upstream_relay=True)
    event = SimpleNamespace(source=source, message_id=anchor, raw_message=None, internal=False)
    runner = SimpleNamespace(_adapter_for_source=lambda source: relay.adapter)
    authority = SimpleNamespace(runner=runner, producer_turns={anchor: None})
    async with producer_turn(authority, {'admission_id': anchor}, event, {}):
        yield _config(relay.adapter, source)


async def _next_tick(relay):
    tick = relay.adapter._typing_paused.tick
    tick.clear()
    await asyncio.wait_for(tick.wait(), 3)


@pytest.mark.asyncio
@pytest.mark.parametrize('split', [False, True], ids=['edit', 'split-first-send'])
async def test_pause_precedes_terminal_io_and_survives_ack(relay, monkeypatch, split):
    entered, release = asyncio.Event(), asyncio.Event()
    outbound = relay.connector.send_outbound
    calls = []

    async def hold_terminal(action, **kwargs):
        result = await outbound(action, **kwargs)
        if action['op'] == ('send' if split else 'edit'):
            entered.set()
            await release.wait()
        return result

    monkeypatch.setattr(relay.connector, 'send_outbound', hold_terminal)
    async with _turn(relay, 'A') as (config, pause):
        def before_finalize():
            calls.append('pause')
            pause()

        consumer = GatewayStreamConsumer(relay.adapter, 'D1', config, on_before_finalize=before_finalize)
        if split:
            consumer.on_delta('answer ' * 330)
            consumer.finish()
        else:
            consumer.on_delta('preview')
        task = asyncio.create_task(consumer.run())
        try:
            if not split:
                await async_wait_until(lambda: consumer.message_id, what='preview')
                assert not calls
                await _next_tick(relay)
                assert _heartbeats(relay, 'A')
                consumer.finish('final answer')
            await asyncio.wait_for(entered.wait(), 3)
            count = len(_heartbeats(relay, 'A'))
            await _next_tick(relay)
            assert len(_heartbeats(relay, 'A')) == count
            assert calls == ['pause']
        finally:
            release.set()
            await asyncio.wait_for(task, 3)
        assert consumer.final_content_delivered
        assert calls == ['pause']
        if split:
            assert len([f for f in relay.connector.sent if f['op'] == 'send']) >= 2
        await _next_tick(relay)
        assert len(_heartbeats(relay, 'A')) == count
    assert not relay.adapter._typing_paused


@pytest.mark.asyncio
async def test_sibling_refresh_and_cleanup_leave_the_finalizing_dm_paused(relay):
    async with _turn(relay, 'A') as (_, pause):
        await async_wait_until(lambda: _heartbeats(relay, 'A'), what='first DM status')
        async with _turn(relay, 'B'):
            await async_wait_until(lambda: _heartbeats(relay, 'B'), what='second DM status')
            pause()
            count = len(_heartbeats(relay, 'B'))
            assert 'D1' not in relay.adapter._typing_paused
            await async_wait_until(lambda: len(_heartbeats(relay, 'B')) > count, what='sibling refresh')
        count = len(_heartbeats(relay, 'A'))
        await _next_tick(relay)
        assert len(_heartbeats(relay, 'A')) == count
    assert not relay.adapter._typing_paused


@pytest.mark.asyncio
async def test_disabled_refresh_cannot_leave_a_pause(relay):
    relay.adapter.config.typing_indicator = False
    async with _turn(relay, 'A') as (_, pause):
        if pause:
            pause()
        assert not relay.adapter._typing_paused


def test_unowned_refresh_cannot_leave_a_pause(relay):
    source = SessionSource(platform=Platform.SLACK, chat_id='D1', delivered_via_upstream_relay=True)
    _, pause = _config(relay.adapter, source)
    if pause:
        pause()
    assert not relay.adapter._typing_paused


@pytest.mark.asyncio
async def test_cancelled_turn_callback_cannot_pause_reused_anchor(relay):
    ready = asyncio.get_running_loop().create_future()

    async def first():
        async with _turn(relay, 'A') as (_, pause):
            await async_wait_until(lambda: _heartbeats(relay, 'A'), what='original refresh')
            pause()
            ready.set_result(pause)
            await asyncio.Event().wait()

    task = asyncio.create_task(first())
    try:
        stale = await asyncio.wait_for(ready, 3)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert not relay.adapter._typing_paused
    async with _turn(relay, 'A'):
        stale()
        count = len(_heartbeats(relay, 'A'))
        await _next_tick(relay)
        assert len(_heartbeats(relay, 'A')) > count
