"""A messaging chat open in Desktop / Webapp / Mobile shows the draft its clarify card asks about (#176879).

The question reached every viewer, but a draft that arrived as one finished block (Codex commentary, no
text deltas) went to the chat app only. And with interim messages off, a watching viewer that took the
deltas made the chat app itself skip the draft.
"""
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.run_turn_runner_clarify_delivery import clarify_context_sink
from tests.gateway.test_interim_commentary_without_deltas import _FakeConsumer, _turn_runner

DRAFT = "Draft: Could you send a sample?"


def _watched_turn(platform=Platform.TELEGRAM):
    """A turn with a session viewer attached; returns it with what the viewer and the chat app got."""
    turn = _turn_runner(streaming_enabled=False, supports_editing=True, platform=platform)
    viewer, chat = [], []

    async def send(_chat_id, text, **_kwargs):
        chat.append(text)

    def schedule(coro, _message):
        with pytest.raises(StopIteration):
            coro.send(None)
        return SimpleNamespace(result=lambda timeout: None)

    turn._approval_owner = (SimpleNamespace(sessions={}), "s", 1)
    turn._publish_execution = lambda kind, payload: viewer.append((kind, payload)) or True
    turn._schedule = schedule
    turn._ctx._status_adapter, turn._ctx._status_chat_id = SimpleNamespace(send=send), "42"
    return turn, viewer, chat


@pytest.mark.parametrize("already_streamed", [False, True])
def test_a_draft_reaches_the_viewers_and_the_chat_once_each(monkeypatch, already_streamed):
    monkeypatch.setattr("gateway.stream_consumer.GatewayStreamConsumer", _FakeConsumer)
    turn, viewer, _chat = _watched_turn()
    consumer, _delta, interim_cb, _want = turn._setup_stream_consumer("telegram")

    interim_cb(DRAFT, already_streamed=already_streamed)

    assert viewer == [("message.interim", {"text": DRAFT, "already_streamed": already_streamed})]
    assert consumer.commentary == [DRAFT]


@pytest.mark.parametrize("platform, chat_gets", [(Platform.TELEGRAM, [DRAFT]), (Platform.LOCAL, [])])
@pytest.mark.parametrize("already_streamed", [False, True])
def test_with_interim_messages_off_the_clarify_draft_still_reaches_both(platform, chat_gets, already_streamed):
    turn, viewer, chat = _watched_turn(platform)
    sink = clarify_context_sink(turn)
    assert sink is not None

    sink(DRAFT, already_streamed=already_streamed)  # streamed: only the viewer took the deltas

    assert viewer == [("message.interim", {"text": DRAFT, "already_streamed": already_streamed})]
    assert chat == chat_gets
