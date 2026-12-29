"""A gateway turn logs one ``Turn timing:`` line at its first streamed delta: every hop it reached,
in pipeline order, as milliseconds since the input was received.

Real ``GatewayRunner._run_agent`` (executor worker, agent build, transcript load, prompt build) with
a real ``AIAgent`` streaming from the loopback model; the admission's ``received``/``admitted``/
``claimed`` stamps ride in on the turn's context the way ``execute_admission`` installs them.
"""

import logging
import os
import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from types import SimpleNamespace

from agent.stream_diag import TURN_TRACE, TurnTrace, park_turn_trace
from gateway.config import Platform, StreamingConfig
from gateway.session import SessionSource
from gateway.session_local import LocalSessionAdapter
from gateway.session_results import execution_result
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home
from tests.gateway.test_run_progress_topics import _make_runner

PIPELINE = ("received", "admitted", "claimed", "worker_start", "agent_ready", "prompt_start", "prompt_built",
            "http_send", "headers", "first_chunk", "first_delta")


@pytest.mark.asyncio
async def test_a_streamed_gateway_turn_logs_its_hops_in_order(monkeypatch, caplog):
    import gateway.run as gateway_run

    home = Path(os.environ["HERMES_HOME"])
    authority = MagicMock()
    authority.sessions = {"sid": MagicMock()}
    authority.db.get_session.return_value = {"runtime_generation": 1}
    authority.publish_execution.return_value = True
    source = SessionSource(platform=Platform.LOCAL, chat_id="sid", user_id="u", chat_type="dm")
    with FakeLLMServer([Text(text="hello there", chunk_chars=64, delay_per_chunk=0.2)]) as srv:
        write_hermes_home(home, srv.base_url)
        monkeypatch.setattr(gateway_run, "_hermes_home", home)
        monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {
            "api_key": "sk-fake-e2e", "base_url": srv.base_url, "provider": "custom", "api_mode": "chat_completions"})
        runner = _make_runner(LocalSessionAdapter(authority))
        runner.session_authority = authority
        runner.config.streaming = StreamingConfig(enabled=True, edit_interval=0.01, buffer_threshold=1, cursor="")
        result_token = execution_result.set({})
        trace_token = TURN_TRACE.set(TurnTrace(session_id="sid").mark("admitted").mark("claimed"))
        try:
            with caplog.at_level(logging.INFO, logger="agent.stream_diag"):
                await runner._run_agent(message="hi", context_prompt="", history=[], source=source,
                                        session_id="sid", session_key="agent:main:local:sid")
        finally:
            TURN_TRACE.reset(trace_token)
            execution_result.reset(result_token)

    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Turn timing:")]
    assert len(lines) == 1, lines  # one line per turn
    stamps = {k: int(v) for k, v in re.findall(r" ([a-z_]+)=(-?\d+)(?= |$)", lines[0].split("(ms since received)")[0])}
    assert [hop for hop in PIPELINE if hop in stamps] == list(PIPELINE), lines[0]
    ordered = [stamps[hop] for hop in PIPELINE]
    assert ordered == sorted(ordered) and ordered[0] == 0, lines[0]  # monotonic, non-negative
    assert stamps["first_delta"] - stamps["http_send"] >= 150  # the model held its first token 0.2 s
    assert re.search(r" agent_build_ms=\d+ agent=(cached|built)", lines[0]), lines[0]
    assert re.search(r" prompt_build_ms=\d+", lines[0]), lines[0]


@pytest.mark.asyncio
async def test_an_admission_ending_early_leaves_no_trace_in_the_drain_task(monkeypatch):
    """The no-viewer completion note returns before the turn runs: the admission's trace is still
    unwound, so the drain task's next row never inherits it."""
    from gateway import session_completion_notes, session_ingress

    async def noted(*_args):
        return "noted"

    monkeypatch.setattr(session_completion_notes, "note_if_unviewed", noted)
    parked = TurnTrace(session_id="sid").mark("admitted")
    park_turn_trace("adm-early", parked)
    row = {"admission_id": "adm-early"}
    # The drain task's own trace before the row: an explicit one, so the check is restoration
    # (not "nothing was ever set"), and a trace an earlier test left on this context can't decide it.
    outer = TurnTrace(session_id="drain")
    token = TURN_TRACE.set(outer)
    try:
        assert await session_ingress.execute_admission(MagicMock(), SimpleNamespace(session_id="sid"), row) == "noted"
        assert TURN_TRACE.get() is outer
    finally:
        TURN_TRACE.reset(token)
