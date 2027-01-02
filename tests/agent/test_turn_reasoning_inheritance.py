"""#156822: an explicit ``""`` voice effort keeps the session's thinking (the cache-friendly opt-out);
the shipped default turns voice reasoning off for speed and restores the session's afterwards.

Loopback requests prove parameter/prefix continuity, not provider cache hits.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.anthropic_adapter import build_anthropic_kwargs
from agent.voice_turn_route import begin_voice_turn_route, end_voice_turn_route
from hermes_cli.config import load_config_readonly
from run_agent import AIAgent
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home


def _agent(url, reasoning):
    return AIAgent(
        model="fake-model", provider="custom", base_url=url, api_key="test-key",
        reasoning_config=reasoning, max_tokens=4096, quiet_mode=True, skip_context_files=True,
        skip_memory=True, enabled_toolsets=["memory"],
    )


@pytest.mark.parametrize("reasoning", [None, {"enabled": True, "effort": "high"}, {"enabled": False}])
@pytest.mark.parametrize("config,voice_effort", [("", "none"), ('auxiliary:\n  voice_chat:\n    reasoning_effort: ""\n', None)])
def test_alternating_voice_text_keeps_request_settings(tmp_path, monkeypatch, reasoning, config, voice_effort):
    with FakeLLMServer([Text("answer") for _ in range(5)]) as server:
        home = write_hermes_home(tmp_path / ".hermes", server.base_url, extra_config=config)
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = _agent(server.base_url, reasoning)
        history = None
        for voice in (False, True, False, True, False):
            agent._voice_turn_pending = voice
            result = agent.run_conversation("question", conversation_history=history)
            assert result["completed"]
            history = result["messages"]
        requests = server.main_requests()
        assert len(requests) == 5
        for key in ("model", "temperature", "tools"):
            assert all(request.get(key) == requests[0].get(key) for request in requests), key
        typed = requests[0].get("reasoning_effort")
        voice = typed if voice_effort is None else voice_effort
        assert [request.get("reasoning_effort") for request in requests] == [typed, voice, typed, voice, typed]
        systems = [[message for message in request["messages"] if message["role"] == "system"] for request in requests]
        assert all(system == systems[0] for system in systems)
        assert agent.reasoning_config == reasoning


@pytest.mark.parametrize("model,voice_thinking", [
    ("claude-sonnet-4-6", {"type": "disabled"}),  # accepts the disable
    ("claude-opus-5-5", None),                     # mandatory thinking: the lowest level instead
])
def test_default_voice_turns_anthropic_thinking_off_then_restores(tmp_path, monkeypatch, model, voice_thinking):
    home = write_hermes_home(tmp_path / ".hermes", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("HERMES_HOME", str(home))
    # Exercise the real merged defaults and voice route, then the native wire builder.
    assert load_config_readonly()["auxiliary"]["voice_chat"]
    agent = SimpleNamespace(
        provider="anthropic", model=model, base_url="https://api.anthropic.com",
        api_mode="anthropic_messages", reasoning_config={"enabled": True, "effort": "high"},
        _voice_turn_pending=False, _cached_system_prompt="stable system",
    )

    def wire():
        return build_anthropic_kwargs(
            model=model, messages=[{"role": "user", "content": "question"}], tools=None,
            max_tokens=4096, reasoning_config=agent.reasoning_config, is_oauth=False,
        )

    text = wire()
    agent._voice_turn_pending = True
    begin_voice_turn_route(agent, [{"role": "user", "content": "question"}], "stable system")
    voice = wire()
    end_voice_turn_route(agent)
    next_text = wire()
    for key in ("thinking", "output_config", "max_tokens", "temperature"):
        assert text.get(key) == next_text.get(key), key
    assert voice != text
    if voice_thinking is not None:
        assert voice.get("thinking") == voice_thinking
    else:
        assert (voice.get("output_config") or {}).get("effort") == "low"
