"""A slash command inside a text-batch window stays its own event, whatever text surrounds it (#162716).

Joined behind earlier text it loses its leading slash and never runs; joined ahead of later text it
swallows it. An accepted ``/stop`` drops the text its sender sent before it, and only that.
"""

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from plugins.platforms.simplex.adapter import SimplexAdapter
from plugins.platforms.whatsapp.adapter import WhatsAppAdapter
from tests.waiting import async_wait_until


def _event(platform: Platform, text: str, user: str = "ann") -> MessageEvent:
    return MessageEvent(text=text, message_type=MessageType.TEXT, source=SessionSource(
        platform=platform, chat_id="room", chat_type="group", user_id=user))


@pytest.fixture(params=["whatsapp", "simplex"])
def chat(request):
    """``(send, turns, state)``: a real adapter whose dispatch records turns and runs the gateway's own
    accepted-/stop step when ``state["accept"]``."""
    if request.param == "whatsapp":
        adapter = WhatsAppAdapter(PlatformConfig(enabled=True, extra={}))
    else:
        adapter = SimplexAdapter(PlatformConfig(enabled=True, extra={"ws_url": "ws://127.0.0.1:1"}))
    platform, turns, state = Platform(request.param), [], {"accept": True}
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._intake_adapter_for = lambda source: adapter

    async def handle(event):
        if event.get_command() == "stop" and state["accept"]:
            runner._hm_drop_held_input(event)
        turns.append((event.source.user_id, event.text))

    adapter.handle_message = handle
    return lambda text, user="ann": adapter._enqueue_text_event(_event(platform, text, user)), turns, state


@pytest.mark.asyncio
async def test_a_command_between_texts_is_not_merged_with_either(chat):
    send, turns, _state = chat
    send("please summarize the report")
    send("/approve")
    await async_wait_until(lambda: len(turns) == 2, what="the command and the held text")
    assert turns == [("ann", "/approve"), ("ann", "please summarize the report")]


@pytest.mark.asyncio
@pytest.mark.parametrize("accept", [True, False])
async def test_stop_drops_only_its_senders_earlier_text_and_only_once_accepted(chat, accept):
    send, turns, state = chat
    state["accept"] = accept
    send("do X as well")
    send("Bob's own request", "bob")
    send("/stop")
    send("do Z instead")
    expected = {("ann", "/stop"), ("bob", "Bob's own request"), ("ann", "do Z instead")}
    if not accept:
        expected.add(("ann", "do X as well"))
    await async_wait_until(lambda: len(turns) >= len(expected), what="every surviving message ran")
    assert turns[0] == ("ann", "/stop") and set(turns) == expected and len(turns) == len(expected)
