"""Opt-in turn stage diagnostic (``logging.turn_stages``): which stage owned a slow turn."""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace

from agent import stream_diag
from agent.stream_diag import (
    TURN_TRACE, TurnTrace, api_timing_start, begin_turn_stages, finish_turn_stages, note_first_output,
    note_model_loading, note_turn_delivery, note_turn_stage,
)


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
