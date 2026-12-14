"""Different users can own independent producers in one Slack thread."""

import asyncio
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.platforms.helpers import typing_pause_key
from gateway.session import SessionSource, build_session_key
from gateway.session_producer_lifecycle import advance_relay_stream, producer_turn
from gateway.stream_consumer import GatewayStreamConsumer
from tests.gateway.relay.test_relay_stream_typing_owner import _config, relay as relay


@pytest.mark.asyncio
@pytest.mark.parametrize('continue_b', [False, True], ids=['cleanup', 'continuation'])
async def test_shared_thread_refresh_belongs_to_each_producer(relay, monkeypatch, continue_b):
    adapter = relay.adapter
    adapter._chat_type_by_chat['D1'] = 'group'
    ticks = defaultdict(asyncio.Event)
    sends = Counter()
    outbound = relay.connector.send_outbound

    class RefreshTicks(set):
        def __contains__(self, key):
            if key == 'D1':
                ticks[asyncio.current_task()].set()
            return super().__contains__(key)

    async def record(action, **kwargs):
        if action['op'] == 'typing' and action.get('content') != '':
            sends[asyncio.current_task()] += 1
        return await outbound(action, **kwargs)

    async def refreshed(task):
        before = sends[task]
        ticks[task].clear()
        await asyncio.wait_for(ticks[task].wait(), 3)
        return sends[task] > before

    monkeypatch.setattr(adapter, '_typing_paused', RefreshTicks())
    monkeypatch.setattr(relay.connector, 'send_outbound', record)
    runner = SimpleNamespace(_adapter_for_source=lambda source: adapter)
    authority = SimpleNamespace(runner=runner, producer_turns={})

    @asynccontextmanager
    async def turn(user):
        source = SessionSource(platform=Platform.SLACK, chat_id='D1', chat_type='group', user_id=user,
                               thread_id='topic', delivered_via_upstream_relay=True)
        key = build_session_key(source, thread_sessions_per_user=True)
        assert key not in authority.producer_turns
        authority.producer_turns[key] = None
        event = SimpleNamespace(source=source, message_id=user, raw_message=None, internal=False)
        async with producer_turn(authority, {'admission_id': key}, event, {}):
            owner = authority.producer_turns[key]
            assert typing_pause_key(source.chat_id, owner.metadata) == ('D1', 'topic')
            yield owner.typing, source, _config(adapter, source)

    async def finalize(stream):
        config, pause = stream
        consumer = GatewayStreamConsumer(adapter, 'D1', config, on_before_finalize=pause)
        consumer.on_delta('final answer')
        consumer.finish()
        await asyncio.wait_for(consumer.run(), 3)
        assert consumer.final_content_delivered

    async with turn('A') as (a, _, first):
        async with turn('B') as (b, source, second):
            assert await refreshed(a) and await refreshed(b)
            await finalize(first)
            assert not await refreshed(a)
            sibling_active = await refreshed(b)
            await finalize(second)
            assert not await refreshed(b)
            if continue_b:
                advance_relay_stream(source, adapter)
                second[1]()  # Late callback from B's previous stream.
                resumed = await refreshed(b)
                assert not await refreshed(a)
                await finalize(_config(adapter, source))
                assert not await refreshed(b)
        # A is still persisting its final response after B has torn down its loop.
        woke_after_exit = await refreshed(a)
        assert (sibling_active, woke_after_exit) == (True, False)
        if continue_b:
            assert resumed
