"""Output transforms must see settled interim delivery without an asynchronous observer."""
import logging

import pytest

from agent.stream_delivery import StreamDeliveryMixin
from agent.turn_finalizer import apply_llm_output_transform


def _probe(monkeypatch, callback, held=False):
    agent = StreamDeliveryMixin()
    agent.session_id, agent.model, agent.platform = "session", "test-model", "gui"
    agent._hold_stream = held
    agent.interim_assistant_callback = callback
    agent._delivered_interim_texts = set()
    observed = []
    monkeypatch.setattr("agent.turn_finalizer._invoke_hook_safely",
                        lambda event, logger, **payload: observed.append(payload) or [])
    return agent, observed


def _final(agent, turn):
    return apply_llm_output_transform(agent, "Final text", turn_id=turn, logger=logging.getLogger(__name__))


def test_output_hook_gets_current_turn_delivery_snapshot(monkeypatch):
    sent = []
    agent, observed = _probe(monkeypatch, lambda text, **kwargs: sent.append(text))
    interim = "MEDIA:/example/voice.ogg\n[[audio_as_voice]]"
    agent._deliver_interim(interim, already_streamed=False, record=[interim])
    _final(agent, "one")
    assert sent == [interim]
    assert observed[0]["delivered_interim_texts"] == ("MEDIA:/example/voice.ogg [[audio_as_voice]]",)
    # Turn initialization clears this ledger; a captured snapshot must not alias it.
    agent._delivered_interim_texts.clear()
    _final(agent, "two")
    assert observed[1]["delivered_interim_texts"] == ()
    assert observed[0]["delivered_interim_texts"] == ("MEDIA:/example/voice.ogg [[audio_as_voice]]",)


@pytest.mark.parametrize("mode", ["disabled", "held", "failed"])
def test_output_hook_does_not_claim_undelivered_interims(monkeypatch, mode):
    def fail(*args, **kwargs):
        raise RuntimeError("delivery rejected")
    callback = None if mode == "disabled" else fail
    agent, observed = _probe(monkeypatch, callback, held=mode == "held")
    agent._deliver_interim("MEDIA:/example/voice.ogg", already_streamed=False,
                           record=["MEDIA:/example/voice.ogg"])
    _final(agent, "one")
    assert observed[0]["delivered_interim_texts"] == ()
