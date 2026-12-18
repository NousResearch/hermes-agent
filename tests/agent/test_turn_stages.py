"""Opt-in turn stage diagnostic (``logging.turn_stages``): which stage owned a slow turn."""

from __future__ import annotations

import asyncio
import logging
import time
from types import SimpleNamespace

from agent import stream_diag
from agent.stream_diag import (
    TURN_TRACE, TurnTrace, api_timing_start, begin_turn_stages, claimed_turn_trace, finish_turn_stages,
    hand_off_turn_stages, note_first_output, note_model_loading, note_turn_delivery, note_turn_stage,
)
from gateway.platforms import base_delivery_ledger
from gateway.platforms.base_delivery_ledger import release_turn_marker, send_ledgered_final


def _stages_line(caplog) -> str:
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Turn stages:")]
    assert len(lines) == 1, lines
    return lines[0]


def test_unmeasured_stages_read_unknown_and_longest_follows_the_slow_stage(monkeypatch, caplog):
    """A plain route (no engine load, no channel) never reports 0 for what it cannot see, and the
    longest stage moves from the model wait to a slow tool, with no message text in the line."""
    monkeypatch.setattr(stream_diag, "turn_stages_enabled", lambda: True)
    caplog.set_level(logging.INFO, logger="agent.stream_diag")
    agent = SimpleNamespace(session_id="s1", _api_turn_trace=None)
    begin_turn_stages(agent)
    timing = api_timing_start(agent)
    timing["send"] -= 0.4
    note_first_output(agent, "text")
    note_turn_stage(agent, "tools", 2.0)
    finish_turn_stages(agent)
    line = _stages_line(caplog)
    assert "model_load=unknown" in line and "delivery=unknown" in line
    assert "tools=2000ms" in line and line.endswith("longest=tools")


def test_cold_load_and_gateway_delivery_land_on_one_line(monkeypatch, caplog):
    """A cold managed engine splits the first-output wait into model_load + first_token; a gateway
    turn defers its line until the final send, which adds delivery; the diagnostic off logs nothing."""
    caplog.set_level(logging.INFO, logger="agent.stream_diag")
    monkeypatch.setattr(stream_diag, "turn_stages_enabled", lambda: False)
    off = SimpleNamespace(session_id="off", _api_turn_trace=None)
    begin_turn_stages(off)
    finish_turn_stages(off)
    assert off._turn_stages is None

    monkeypatch.setattr(stream_diag, "turn_stages_enabled", lambda: True)
    token = TURN_TRACE.set(TurnTrace(session_id="g1"))
    try:
        agent = SimpleNamespace(session_id="g1", _api_turn_trace=None)
        begin_turn_stages(agent)
        timing = api_timing_start(agent)
        timing["send"] -= 5.0
        note_model_loading(agent)
        timing["load_seen"] -= 1.0  # last seen loading 4 s after the send, output 1 s later
        note_first_output(agent, "text")
        finish_turn_stages(agent)
        assert not any(r.getMessage().startswith("Turn stages:") for r in caplog.records)
        started = time.monotonic()
        note_turn_delivery(time.monotonic() - started + 0.25)
    finally:
        TURN_TRACE.reset(token)
    line = _stages_line(caplog)
    assert "model_load=4000ms" in line and "first_token=1000ms" in line
    assert "delivery=250ms" in line and line.endswith("longest=model_load")


class _SlowChannel:
    """A ledgered channel whose send takes 0.3 s on the ledger's clock and releases the turn marker
    mid-send, as the ledger does once the obligation is recorded."""

    name, gateway_runner, clock = "slow", None, [100.0]

    def _final_delivery_adapter(self, _source):
        return self

    def _final_delivery_metadata(self, _source, metadata):
        return metadata

    async def _record_delivery_obligation(self, *_a, **_kw):
        return "obligation-1"

    async def _finalize_delivery_obligation(self, *_a):
        return None

    async def _release_turn_marker(self, event):
        await release_turn_marker(self, event)

    async def _send_with_retry(self, **_kw):
        self.clock[0] += 0.3
        return SimpleNamespace(success=True, message_id="m1", error=None)


def test_claimed_turn_reply_sent_after_its_scope_gets_delivery_on_one_line(monkeypatch, caplog):
    """A claimed turn's reply goes out after the claim scope closed (a native waiter's adapter task,
    or the settled delivery): the line waits for that send and carries its time, logged once; a
    handed-off reply nobody sends still logs once at the marker release, delivery unknown."""
    monkeypatch.setattr(stream_diag, "turn_stages_enabled", lambda: True)
    monkeypatch.setattr(base_delivery_ledger, "time", SimpleNamespace(monotonic=lambda: _SlowChannel.clock[0]))
    caplog.set_level(logging.INFO, logger="agent.stream_diag")
    source = SimpleNamespace(chat_id="c1")
    sent, unsent = SimpleNamespace(source=source), SimpleNamespace(source=source)
    for session, event in (("sent", sent), ("unsent", unsent)):
        with claimed_turn_trace(f"adm-{session}", session):
            begin_turn_stages(SimpleNamespace(session_id=session, _api_turn_trace=None))
            hand_off_turn_stages(event)
    assert not any(r.getMessage().startswith("Turn stages:") for r in caplog.records)

    asyncio.run(send_ledgered_final(_SlowChannel(), sent, "k", "reply text", {}, reply_to=None,
                                    is_ephemeral_response=False))
    asyncio.run(release_turn_marker(_SlowChannel(), sent))  # the adapter's later release: no repeat
    asyncio.run(release_turn_marker(_SlowChannel(), unsent))
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Turn stages:")]
    assert len(lines) == 2, lines
    delivered = next(line for line in lines if "session=sent" in line)
    assert "delivery=300ms" in delivered
    assert delivered.endswith("longest=delivery") and "reply text" not in delivered
    assert "delivery=unknown" in next(line for line in lines if "session=unsent" in line)
