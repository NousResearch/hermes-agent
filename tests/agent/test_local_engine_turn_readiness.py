"""Every turn of a chat on a plugin engine's model readies that engine first, on every surface.

TUI and Desktop resolve an agent's runtime once per agent build, so without this an engine whose
model was ejected between turns (another chat's llama.cpp model made room) reloads behind the GPU's
back, and a stopped engine gets a raw connection error instead of its own "Start it" sentence.
Real ``AIAgent`` turns against a recording fake provider.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agent.local_engine import EngineBusy, EngineEndpoint, EngineUnavailable
from tests.e2e.core.history._helpers import NO_BACKGROUND_REVIEW, OFFLINE_CONFIG
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home
from tests._fixtures.local_engine import FakeEngine

_DEAD_URL = "http://127.0.0.1:9/v1"  # nothing listens: a turn that reaches it fails


class _ServingEngine(FakeEngine):
    """``ensure_ready`` hands out ``url`` (settable) and records each call."""

    url = _DEAD_URL

    def ensure_ready(self, model_id, budget_s):
        super().ensure_ready(model_id, budget_s)
        return EngineEndpoint(self.url, "engine-key")


@pytest.fixture
def server():
    with FakeLLMServer() as srv:
        write_hermes_home(Path(os.environ["HERMES_HOME"]), srv.base_url,
                          extra_config=OFFLINE_CONFIG + NO_BACKGROUND_REVIEW)
        yield srv


@pytest.fixture
def engine(register_local_engine, server):
    engine = register_local_engine(_ServingEngine())
    engine.url = server.base_url
    return engine


def _agent(base_url, model="strata:q", *, provider="custom", requested_provider="llamacpp", api_key="engine-key"):
    from run_agent import AIAgent

    return AIAgent(provider=provider, requested_provider=requested_provider, base_url=base_url, api_key=api_key,
                   model=model, session_id="engine-turn", quiet_mode=True, platform="cli", skip_memory=True)


def _run(agent, *messages):
    history, results = [], []
    try:
        for message in messages:
            result = agent.run_conversation(message, conversation_history=history, task_id="t")
            history = result.get("messages") or history
            results.append(result)
    finally:
        agent.close()
    return results


def test_every_turn_readies_the_engine(engine, server):
    server.push(Text("one"), Text("two"))
    first, second = _run(_agent(server.base_url), "hi", "again")
    assert first.get("completed") and second.get("completed"), (first, second)
    assert engine.calls == [("q", 20.0), ("q", 20.0)]


def test_a_moved_endpoint_is_adopted_before_the_request(engine, server):
    """The agent was built against the engine's old port; the engine now serves elsewhere."""
    server.push(Text("answered"))
    (result,) = _run(_agent(_DEAD_URL), "hi")
    assert result.get("completed") and result.get("final_response") == "answered", result
    assert len(server.main_requests()) == 1


def test_stopped_engine_fails_the_turn_with_its_own_sentence(engine, server):
    engine.error = EngineUnavailable("Strata is stopped — Start it in Local Models")
    (result,) = _run(_agent(server.base_url), "hi")
    assert result.get("failed") and not result.get("completed")
    assert "Start it in Local Models" in result["final_response"]
    assert (result["failure_reason"], result["failure_retryable"]) == ("local_runtime_unavailable", False)
    assert server.main_requests() == []


def test_busy_engine_is_retryable(engine, server):
    engine.error = EngineBusy("Strata is loading q")
    (result,) = _run(_agent(server.base_url), "hi")
    assert (result["failure_reason"], result["failure_retryable"]) == ("local_runtime_unavailable", True)
    assert "loading q" in result["final_response"]
    assert server.main_requests() == []


@pytest.mark.parametrize("model, provider, requested", [
    ("Qwen3-8B-Q4_K_M", "custom", "llamacpp"),  # a llama.cpp model
    ("fake-model", "custom", "custom"),          # a plain custom endpoint
    ("strata:q", "custom", "custom"),            # an engine-shaped id on someone else's endpoint
])
def test_other_agents_never_call_the_engine(engine, server, model, provider, requested):
    server.push(Text("ok"))
    (result,) = _run(_agent(server.base_url, model, provider=provider, requested_provider=requested), "hi")
    assert result.get("completed"), result
    assert engine.calls == []
    if not model.startswith("strata:"):  # an engine-shaped id is listed once for its context window at agent build
        assert engine.list_calls == 0
