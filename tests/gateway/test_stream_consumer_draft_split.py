"""A reply on native drafts that is cut while it is still being written: no text is lost, no part count is shown."""

import asyncio

import pytest

from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
from tests.gateway.test_stream_consumer_draft import _make_draft_capable_adapter
from tests.waiting import async_wait_until

LINES = "".join(f"Line {i:04d} of the long answer.\n" for i in range(1, 141))


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["Meeting: Tuesday (2/2)", "Meeting: Tuesday"])
async def test_a_cut_reply_keeps_its_own_part_counts_and_gets_none_added(ending):
    adapter = _make_draft_capable_adapter()
    consumer = GatewayStreamConsumer(
        adapter, "123", StreamConsumerConfig(transport="auto", edit_interval=0.01, buffer_threshold=1, cursor="", chat_type="dm"))
    run = asyncio.create_task(consumer.run())
    consumer.on_delta(LINES + ending)
    await async_wait_until(lambda: adapter.send.await_count == 1, timeout=5)
    consumer.on_delta(" at noon.")
    consumer.finish(LINES + ending + " at noon.")
    await run
    sent = "".join(call.kwargs["content"] for call in adapter.send.await_args_list)
    assert "".join(sent.split()) == "".join((LINES + ending + " at noon.").split())
