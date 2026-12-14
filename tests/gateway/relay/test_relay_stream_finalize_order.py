"""An explicit closing edit makes only an unsplit first send a preview."""

import asyncio

import pytest

from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
from tests.gateway.relay.test_relay_stream_typing_owner import relay as relay


@pytest.mark.asyncio
@pytest.mark.parametrize('split', [False, True], ids=['preview', 'terminal-split'])
async def test_first_send_pause_order_with_required_closing_edit(relay, monkeypatch, split):
    monkeypatch.setattr(relay.adapter, 'REQUIRES_EDIT_FINALIZE', True)
    events = []
    outbound = relay.connector.send_outbound

    async def record(action, **kwargs):
        events.append(action['op'])
        return await outbound(action, **kwargs)

    monkeypatch.setattr(relay.connector, 'send_outbound', record)
    consumer = GatewayStreamConsumer(
        relay.adapter, 'D1', StreamConsumerConfig(cursor=''), on_before_finalize=lambda: events.append('pause'))
    consumer.on_delta('answer ' * (330 if split else 1))
    consumer.finish()
    await asyncio.wait_for(consumer.run(), 3)

    assert consumer.final_content_delivered
    if split:
        assert events[:2] == ['pause', 'send']
        assert events.count('send') >= 2
        assert events.count('pause') == 1
    else:
        assert events == ['send', 'pause', 'edit']
