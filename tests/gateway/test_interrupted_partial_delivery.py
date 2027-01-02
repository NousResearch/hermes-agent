"""A chat reply cut short by the system keeps the model's words and says what stopped it, once.

Through the gateway's own delivery step, for a reply the adapter still has to send and for one it already
streamed. A person's Stop, a known bot and a local viewer (its completion frame carries the line) add nothing."""
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType, SessionSource
from gateway.run_turn_replies import deliver_queued_followup_first_response
from gateway.runtime_footer import FooteredReply
from tests.gateway.test_run_progress_topics import ProgressCaptureAdapter, _make_runner

PARTIAL = "Here is the first half."
LINE = "Operation interrupted: system stop (gateway shutdown)."
SYSTEM = {"interrupted": True, "turn_exit_reason": "interrupted_during_api_call(gateway_shutdown)",
          "tool_interrupt_reason": "gateway shutdown", "final_response": PARTIAL}
PERSON = {"interrupted": True, "turn_exit_reason": "interrupted_during_api_call",
          "tool_interrupt_reason": "explicit stop requested", "final_response": PARTIAL}


def _source(platform=Platform.TELEGRAM, **extra):
    return SessionSource(platform=platform, chat_id="42", chat_type="dm", **extra)


async def _deliver(result, response=PARTIAL, *, source=None, footer=""):
    adapter = ProgressCaptureAdapter()
    source = source or _source()
    event = MessageEvent(text="hi", message_type=MessageType.TEXT, source=source, message_id="1")
    returned = await _make_runner(adapter)._hmwa_deliver_turn_response(
        event, source, SimpleNamespace(session_id="s1"), "k", None, result, [], response, footer, False)
    return returned, [message["content"] for message in adapter.sent]


@pytest.mark.asyncio
async def test_unsent_partial_goes_out_with_the_cause_under_it():
    assert await _deliver(SYSTEM) == (f"{PARTIAL}\n\n{LINE}", [])


@pytest.mark.asyncio
async def test_streamed_partial_gets_the_cause_as_its_own_message():
    assert await _deliver({**SYSTEM, "already_sent": True}) == (None, [LINE])


@pytest.mark.asyncio
async def test_the_runtime_footer_stays_last_and_stays_a_footer():
    returned, _sent = await _deliver(SYSTEM, FooteredReply(PARTIAL, "model-x · 29%"))
    assert returned == f"{PARTIAL}\n\n{LINE}\n\nmodel-x · 29%"
    assert isinstance(returned, FooteredReply) and returned.runtime_footer == "model-x · 29%"


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
async def test_a_persons_stop_adds_nothing(streamed):
    returned, sent = await _deliver({**PERSON, "already_sent": streamed})
    assert (returned, sent) == (None if streamed else PARTIAL, [])


@pytest.mark.asyncio
async def test_a_bot_peer_and_a_local_viewer_get_the_reply_alone():
    for source in (_source(is_bot=True), _source(Platform.LOCAL)):
        assert await _deliver(SYSTEM, source=source) == (PARTIAL, [])


@pytest.mark.asyncio
async def test_a_reply_that_is_the_stop_line_is_not_repeated():
    assert await _deliver({**SYSTEM, "final_response": LINE}, LINE) == (LINE, [])


@pytest.mark.asyncio
@pytest.mark.parametrize(("result", "expected"), [(SYSTEM, [PARTIAL, LINE]), (PERSON, [])],
                         ids=["system_stop", "queued_message"])
async def test_before_a_queued_message_only_a_system_stop_speaks(result, expected):
    """The person's next message answers a turn it stopped; one the system stopped keeps its partial, then why."""
    adapter = ProgressCaptureAdapter()

    async def deliver(ctx, to, response, _result, _stream_task):
        await to.send(ctx.source.chat_id, response["final_response"])

    ctx = SimpleNamespace(source=_source(), mute_notification_reply=False, _status_thread_metadata=None)
    await deliver_queued_followup_first_response(
        SimpleNamespace(_run_agent_deliver_first_response=deliver), ctx, adapter, dict(result), result, None,
        lambda *_a: None)
    assert [message["content"] for message in adapter.sent] == expected
