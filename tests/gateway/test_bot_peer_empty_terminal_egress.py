"""A bot peer never gets the exhausted empty-turn terminal on the streaming or queued routes (#137027).

Final shaping already withholds the ``(empty)`` sentinel and the canonical "No reply" explainer from a
known bot, but two earlier egresses send before shaping runs: the stream consumer adopting the final
text (and the reconcile that marks it delivered), and the first reply of a queued chain. Both must
judge the author of the reply they carry with the same predicate. Humans, real answers and partial
answers are unchanged on every route.
"""

from types import SimpleNamespace

import pytest

from agent.turn_explainers import TurnExplainersMixin
from gateway.config import GatewayConfig, Platform, StreamingConfig
from gateway.run import GatewayRunner
from gateway.run_turn_runner import TurnRunner
from gateway.session import SessionSource

MODEL = "test/model"
EXPLAINER = TurnExplainersMixin._format_turn_completion_explanation("empty_response_exhausted", model=MODEL)
TEXTS = {
    "explainer": EXPLAINER,
    "spaced": f"  {EXPLAINER}\n",
    "sentinel": "(empty)",
    "answer": "Your meeting is at 3pm.",
    "partial": "The appointment starts at\n\n" + EXPLAINER,
}
RUNTIME = {"explainer", "spaced", "sentinel"}


def _source(bot):
    return SessionSource(platform=Platform.DISCORD, chat_id="c1", chat_type="group", user_id="u1", is_bot=bot)


def _result(kind):
    return {"final_response": TEXTS[kind], "model": MODEL, "turn_exit_reason": "empty_response_exhausted",
            "messages": [], "api_calls": 4, "completed": True, "failed": False}


class _Consumer:
    final_response_sent = True
    final_content_delivered = True
    delivered_final_matches = None
    message_id = "m1"
    stream_deltas_enabled = True

    def __init__(self):
        self.finished = []

    def finish(self, final=None):
        self.finished.append(final)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", sorted(TEXTS))
@pytest.mark.parametrize("bot", [True, False])
async def test_stream_adoption_and_reconcile_withhold_the_terminal_from_a_bot(kind, bot):
    """The stream consumer adopts the final text unless it is runtime copy for a bot; the reconcile then
    never marks such a turn delivered (an open preview could otherwise be edited into the notice)."""
    withheld = bot and kind in RUNTIME and kind != "sentinel"
    consumer = _Consumer()
    ctx = SimpleNamespace(source=_source(bot), result_holder=[None], stream_consumer_holder=[consumer],
                          session_key="k")
    result = _result(kind)
    TurnRunner(SimpleNamespace(), ctx)._finish_stream_consumer(result, [], consumer)
    expected = None if withheld or kind == "sentinel" else TEXTS[kind]
    assert consumer.finished == [expected]
    runner = object.__new__(GatewayRunner)
    await runner._run_agent_mark_streamed_delivery(result, ctx)
    assert result.get("already_sent") is (None if withheld or kind == "sentinel" else True)
    assert result["final_response"] == TEXTS[kind]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", sorted(TEXTS))
@pytest.mark.parametrize("bot", [True, False])
async def test_queued_first_reply_withholds_the_terminal_from_a_bot(kind, bot, tmp_path, monkeypatch):
    """The first reply of a queued chain goes to the ORIGINAL author (the context's source), never judged
    by the next sender; a human keeps exactly what it got before."""
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions", streaming=StreamingConfig()))
    sent = []

    async def deliver(text, **kwargs):
        sent.append((text, kwargs["source"].is_bot))
        return True

    monkeypatch.setattr(runner, "_deliver_queued_first_response", deliver)
    ctx = SimpleNamespace(mute_notification_reply=False, session_key=None, stream_consumer_holder=[None],
                          source=_source(bot), persist_user_display_kind=None, reply_expected=True,
                          _status_thread_metadata={}, event_message_id="1", inbound_message_id="1",
                          run_generation=None)
    result = _result(kind)
    # The chain's terminal author (the next sender) is the opposite kind; it must not decide this reply.
    result["queued_terminal_source"] = _source(not bot)
    try:
        await runner._run_agent_deliver_first_response(ctx, object(), result, dict(result), None)
    finally:
        runner.session_store.close_all_db_handles()
    assert sent == ([] if bot and kind in RUNTIME else [(TEXTS[kind], bot)])
    assert result["final_response"] == TEXTS[kind]
