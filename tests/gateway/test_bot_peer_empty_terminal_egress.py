"""A bot peer never gets the exhausted empty-turn terminal on the streaming or queued routes (#137027).

Final shaping already withholds the ``(empty)`` sentinel and the canonical "No reply" explainer from a
known bot, but two earlier egresses send before shaping runs: the stream consumer adopting the final
text (and the reconcile that marks it delivered), and the first reply of a queued chain. Both must
judge the author of the reply they carry with the same predicate. Humans, real answers and partial
answers are unchanged on every route.
"""

import asyncio
from types import SimpleNamespace

import pytest

from agent.i18n import t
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
    "failed": "failure detail",
}
RUNTIME = {"explainer", "spaced", "sentinel", "failed"}
EMPTY = {"explainer", "spaced", "sentinel"}


def _source(bot):
    return SessionSource(platform=Platform.DISCORD, chat_id="c1", chat_type="group", user_id="u1", is_bot=bot)


def _result(kind):
    return {"final_response": TEXTS[kind], "model": MODEL, "turn_exit_reason": "empty_response_exhausted",
            "messages": [], "api_calls": 4, "completed": True, "failed": kind == "failed"}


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
    """The stream consumer adopts the displayed final text unless it is runtime copy for a bot; the
    reconcile then never marks such a turn delivered (an open preview could otherwise be edited into the notice)."""
    withheld = bot and kind in EMPTY and kind != "sentinel"
    consumer = _Consumer()
    ctx = SimpleNamespace(source=_source(bot), result_holder=[None], stream_consumer_holder=[consumer],
                          session_key="k")
    result = _result(kind)
    TurnRunner(SimpleNamespace(), ctx)._finish_stream_consumer(result, [], consumer)
    notice = t("gateway.shared.warn_passthrough", error=t("gateway.errors.empty_response_final", model=MODEL))
    shown = notice if kind in EMPTY else TEXTS[kind]  # a human sees the presented notice, as final shaping
    expected = None if withheld or kind in ("sentinel", "failed") else shown
    assert consumer.finished == [expected]
    runner = object.__new__(GatewayRunner)
    await runner._run_agent_mark_streamed_delivery(result, ctx)
    assert result.get("already_sent") is (None if withheld or kind in ("sentinel", "failed") else True)
    assert result["final_response"] == TEXTS[kind]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", sorted(TEXTS))
@pytest.mark.parametrize("bot", [True, False])
async def test_queued_first_reply_withholds_the_terminal_from_a_bot(kind, bot, tmp_path, monkeypatch):
    """The first reply of a queued chain goes to the ORIGINAL author (the context's source), never judged
    by the next sender: a bot gets no runtime copy (failed text included), a human gets the localized
    "no final reply" notice instead of the raw sentinel or explainer, and answers pass unchanged."""
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions", streaming=StreamingConfig()))
    sent = []

    async def deliver(text, **kwargs):
        sent.append((text, kwargs["source"].is_bot))
        return True

    monkeypatch.setattr(runner, "_deliver_queued_first_response", deliver)
    ctx = SimpleNamespace(mute_notification_reply=False, session_key=None, stream_consumer_holder=[None],
                          source=_source(bot), persist_user_display_kind=None,
                          persist_user_display_metadata=None, reply_expected=True,
                          _status_thread_metadata={}, event_message_id="1", inbound_message_id="1",
                          run_generation=None)
    result = _result(kind)
    # The chain's terminal author (the next sender) is the opposite kind; it must not decide this reply.
    result["queued_terminal_source"] = _source(not bot)
    try:
        await runner._run_agent_deliver_first_response(ctx, object(), result, dict(result), None)
    finally:
        runner.session_store.close_all_db_handles()
    notice = t("gateway.shared.warn_passthrough", error=t("gateway.errors.empty_response_final", model=MODEL))
    human = notice if kind in EMPTY else TEXTS[kind]
    assert sent == ([] if bot and kind in RUNTIME else [(TEXTS[kind] if bot else human, bot)])
    assert result["final_response"] == TEXTS[kind]


def _recording_adapter():
    """A Discord-like edit-transport adapter that records every send and edit the chat receives."""
    from gateway.platforms.base import BasePlatformAdapter, SendResult

    cls = type("RecordingAdapter", (BasePlatformAdapter,), {"MAX_MESSAGE_LENGTH": 2000})
    cls.__abstractmethods__ = frozenset()
    adapter = cls.__new__(cls)
    adapter._typing_paused, adapter._fatal_error_message, adapter.shown = set(), None, []

    async def send(chat_id, content, reply_to=None, metadata=None, **kw):
        adapter.shown.append(content)
        return SendResult(success=True, message_id="m1")

    async def edit(chat_id, message_id, content, **kw):
        adapter.shown.append(content)
        return SendResult(success=True, message_id=message_id)

    adapter.send, adapter.edit_message = send, edit
    return adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["final", "queued"])
async def test_human_stream_finishes_with_the_presented_notice(route, tmp_path, monkeypatch):
    """A real stream consumer holding only whitespace when the turn exhausts empty retries finishes with
    the same localized "no final reply" notice final shaping builds, and the final and queued reconciles
    compare against that displayed text, so the chat never shows the raw explainer and nothing is
    re-sent. The agent result keeps its canonical explainer."""
    from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig

    adapter = _recording_adapter()
    consumer = GatewayStreamConsumer(adapter, "c1", StreamConsumerConfig(edit_interval=0.01, buffer_threshold=1, cursor=""))
    task = asyncio.create_task(consumer.run())
    consumer.on_delta(" ")  # queued ahead of finish(): the consumer holds whitespace when the turn ends
    ctx = SimpleNamespace(source=_source(False), result_holder=[None], stream_consumer_holder=[consumer],
                          session_key="k", mute_notification_reply=False, persist_user_display_kind=None,
                          persist_user_display_metadata=None, reply_expected=True, _status_thread_metadata={},
                          event_message_id="1", inbound_message_id="1", run_generation=None)
    result = _result("explainer")
    TurnRunner(SimpleNamespace(), ctx)._finish_stream_consumer(result, [], consumer)
    await task
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions", streaming=StreamingConfig()))
    queued = []

    async def deliver(text, **kwargs):
        queued.append((text, kwargs["text_already_delivered"]))
        return True

    monkeypatch.setattr(runner, "_deliver_queued_first_response", deliver)
    try:
        if route == "final":
            await runner._run_agent_mark_streamed_delivery(result, ctx)
            assert result.get("already_sent") is True
        else:
            await runner._run_agent_deliver_first_response(ctx, object(), result, dict(result), None)
            assert queued == [(adapter.shown[-1], True)]
    finally:
        runner.session_store.close_all_db_handles()
    notice = t("gateway.shared.warn_passthrough", error=t("gateway.errors.empty_response_final", model=MODEL))
    assert adapter.shown and adapter.shown[-1] == notice and EXPLAINER not in adapter.shown
    assert result["final_response"] == EXPLAINER


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["explainer", "answer", "silence", "tagged_silence"])
@pytest.mark.parametrize("bot", [True, False])
async def test_auto_attached_media_and_peer_silence_on_every_route(kind, bot, tmp_path, monkeypatch):
    """Attachment tags the runner auto-appended (recorded as ``auto_media_suffix``) never hide a runtime
    notice: a bot gets the files without the notice, a human the presented notice plus the files, on
    the queued first reply and final shaping alike, and the stream reconcile never marks a words-less
    reply delivered. A bot peer’s silence marker stays silent on the queued route as in final
    shaping. For either author, runtime-attached files go out without a bare silence marker."""
    from gateway.run_turn import _unexpected_silence_reply

    media = "\nMEDIA:/tmp/img.png"
    text = {"explainer": EXPLAINER, "answer": TEXTS["answer"], "silence": "NO_REPLY", "tagged_silence": "NO_REPLY"}[kind]
    result = {**_result("answer"), "final_response": text + ("" if kind == "silence" else media)}
    if kind != "silence":
        result["auto_media_suffix"] = media
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions", streaming=StreamingConfig()))
    sent = []

    async def deliver(text, **kwargs):
        sent.append((text, kwargs["deliver_media"]))
        return True

    monkeypatch.setattr(runner, "_deliver_queued_first_response", deliver)
    ctx = SimpleNamespace(mute_notification_reply=False, session_key=None, stream_consumer_holder=[_Consumer()],
                          source=_source(bot), persist_user_display_kind=None,
                          persist_user_display_metadata=None, reply_expected=None,
                          _status_thread_metadata={}, event_message_id="1", inbound_message_id="1",
                          run_generation=None)
    try:
        await runner._run_agent_deliver_first_response(ctx, object(), result, dict(result), None)
        marked = dict(result)
        await runner._run_agent_mark_streamed_delivery(marked, ctx)
    finally:
        runner.session_store.close_all_db_handles()
    notice = t("gateway.shared.warn_passthrough", error=t("gateway.errors.empty_response_final", model=MODEL))
    expected = {"explainer": "MEDIA:/tmp/img.png" if bot else notice + media, "answer": TEXTS["answer"] + media,
                "silence": None, "tagged_silence": media.lstrip()}[kind]
    if kind == "silence":
        assert sent == ([] if bot else [(_unexpected_silence_reply(), True)])
    else:
        assert sent == [(expected, True)]
        media_only = kind == "tagged_silence" or (bot and kind == "explainer")
        assert marked.get("already_sent") is (None if media_only else True)
    assert result["final_response"] == text + ("" if kind == "silence" else media)
