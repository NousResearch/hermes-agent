"""Regression tests for re-arming the streaming verdict when a new turn starts (#25723).

A "stream not supported" classification used to stick for the whole session: one transient
rejection set ``_disable_streaming`` and every later call on the route stayed non-streaming,
which fails forever behind proxies that cut silent connections. The verdict now re-arms to the
configured ``model.streaming`` seed at the turn seam (``agent.route_verdicts.rearm_streaming_verdict``,
called from ``conversation_loop._run_conversation_turn``), while the within-turn fallback (#24532)
still holds for the rest of the turn that earned it.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

from agent.route_verdicts import rearm_streaming_verdict


def test_rearm_restores_streaming_after_a_fallback():
    agent = SimpleNamespace(_disable_streaming=True, _disable_streaming_seed=False)
    rearm_streaming_verdict(agent)
    assert agent._disable_streaming is False


def test_rearm_keeps_the_configured_opt_out():
    """``model.streaming: false`` seeds flag and seed; the opt-out must survive a re-arm."""
    agent = SimpleNamespace(_disable_streaming=True, _disable_streaming_seed=True)
    rearm_streaming_verdict(agent)
    assert agent._disable_streaming is True


def test_rearm_is_a_noop_without_a_fallback(caplog):
    """A healthy turn creates no attribute and pays no log line."""
    agent = SimpleNamespace()
    with caplog.at_level(logging.INFO, logger="agent.route_verdicts"):
        rearm_streaming_verdict(agent)
    assert not hasattr(agent, "_disable_streaming")
    assert not caplog.records

    agent = SimpleNamespace(_disable_streaming=False, _disable_streaming_seed=False)
    with caplog.at_level(logging.INFO, logger="agent.route_verdicts"):
        rearm_streaming_verdict(agent)
    assert agent._disable_streaming is False
    assert not caplog.records


def test_rearm_leaves_a_hand_set_flag_without_a_seed_alone():
    """Only a seeded agent re-arms: a flag set by hand (no ``_disable_streaming_seed``)
    stays whatever its author made it."""
    agent = SimpleNamespace(_disable_streaming=True)
    rearm_streaming_verdict(agent)
    assert agent._disable_streaming is True


def test_new_turn_re_attempts_streaming_after_a_fallback_turn(tmp_path, monkeypatch):
    """The flag a previous turn's fallback left behind must not bind the next turn's request:
    the turn seam re-arms the verdict before the new turn's first API call."""
    from run_agent import AIAgent
    from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home

    with FakeLLMServer([Text("streamed ok")]) as srv:
        home = write_hermes_home(tmp_path / ".hermes", srv.base_url)
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = AIAgent(
            model="test-model", provider="custom", base_url=srv.base_url, api_key="fake-key",
            quiet_mode=True, skip_context_files=True, skip_memory=True,
            enabled_toolsets=["memory"],
        )
        agent._disable_streaming = True  # left by the previous turn's fallback
        result = agent.run_conversation("hello", conversation_history=[], task_id="t")
    assert result["final_response"] == "streamed ok"
    assert srv.main_requests()[0].get("stream") is True
    assert agent._disable_streaming is False
