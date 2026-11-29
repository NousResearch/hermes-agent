"""A relay chat honours ``/mute`` like a direct adapter's chat.

Relay deliveries skip ``_handle_message`` and commit straight to the durable FIFO, and a turn the
FIFO admitted is never re-judged, so without a check at producer admission ``/mute`` answered
"Muted" while every later relay message still reached the model. Real ``GatewayRunner`` + session
authority + relay transport against a fixture connector; only the model turn is stubbed.
"""
import pytest

from tests.gateway.relay.test_relay_native_turn_lifecycle import _gateway, _stub_model
from tests.waiting import async_wait_until

pytest.importorskip('websockets')

ROOT = 'D7'


@pytest.mark.asyncio
async def test_a_muted_relay_chat_drops_text_until_the_second_mute(tmp_path, monkeypatch):
    async with _gateway(tmp_path, 'relay-mute') as (runner, _authority, send, outgoing, _adapter):
        executed = _stub_model(runner, monkeypatch)
        replies = lambda: ' '.join(str(frame) for frame in outgoing)
        await send('1700000000.000700', ROOT, '/mute')
        await async_wait_until(lambda: 'Muted' in replies(), timeout=20, what='the chat is muted')
        await send('1700000000.000701', ROOT, 'quiet please')
        await send('1700000000.000702', ROOT, '/mute')
        await async_wait_until(lambda: 'listening' in replies(), timeout=20, what='the chat is unmuted')
        await send('1700000000.000703', ROOT, 'after')
        await async_wait_until(lambda: 'after' in executed, timeout=20, what='the unmuted message ran')
        assert executed == ['after']
