"""A late steer runs recursively inside the original relay admission."""

from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform
from gateway.run import GatewayRunner
from gateway.session import SessionSource, build_session_key
from gateway.session_ingress import executing_admission
from gateway.turn_context import TurnContext
from tests.gateway.relay.test_relay_stream_typing_owner import (
    _config, _heartbeats, _next_tick, _turn, relay as relay,
)


@pytest.mark.asyncio
async def test_leftover_steer_rotates_stream_pause_inside_the_same_producer(relay):
    runner = object.__new__(GatewayRunner)
    runner._draining = False
    runner._delivery_adapter_for = runner._intake_adapter_for = lambda source: relay.adapter
    runner._run_agent_deliver_first_response = AsyncMock()
    runner._refresh_agent_cache_message_count = AsyncMock()
    source = SessionSource(platform=Platform.SLACK, chat_id='D1', delivered_via_upstream_relay=True)
    key = build_session_key(source)
    ctx = TurnContext(source=source, session_key=key, session_id='session', history=[])
    result = {'final_response': 'first', 'messages': [], 'pending_steer': 'late correction'}

    async def continuation(**kwargs):
        assert kwargs['message'] == 'late correction'
        # The handoff sends one immediate frame. Only a later refresh proves the loop resumed.
        count = len(_heartbeats(relay, 'A'))
        await _next_tick(relay)
        assert len(_heartbeats(relay, 'A')) > count
        first_pause()
        count = len(_heartbeats(relay, 'A'))
        await _next_tick(relay)
        assert len(_heartbeats(relay, 'A')) > count
        _, second_pause = _config(relay.adapter, kwargs['source'])
        second_pause()
        count = len(_heartbeats(relay, 'A'))
        await _next_tick(relay)
        assert len(_heartbeats(relay, 'A')) == count
        return {'final_response': 'second', 'messages': []}

    runner._run_agent = continuation
    token = executing_admission.set(True)
    try:
        async with _turn(relay, 'A') as (_, first_pause):
            await _next_tick(relay)
            assert _heartbeats(relay, 'A')
            first_pause()
            count = len(_heartbeats(relay, 'A'))
            await _next_tick(relay)
            assert len(_heartbeats(relay, 'A')) == count
            event, text = await runner._run_agent_drain_pending(result, relay.adapter, source, key)
            assert event is None and text == 'late correction'
            reply = await runner._run_agent_queued_followup(ctx, relay.adapter, text, event, result, result, None)
            assert reply['final_response'] == 'second'
    finally:
        executing_admission.reset(token)
    assert not relay.adapter._typing_paused
