"""``auxiliary.voice_chat``: a voice turn runs on the voice model, the next turn on the main one.

Two real loopback providers; the agent talks HTTP to both, so the assertion is on what each
server actually received rather than on agent attributes.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from run_agent import AIAgent
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home


def _agent(home: Path, main_url: str):
    return AIAgent(
        model="fake-model", provider="custom", base_url=main_url, api_key="sk-fake-e2e",
        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"],
    )


@pytest.mark.parametrize("voice_window_ok", [True, False])
def test_voice_turn_routes_then_restores(tmp_path, monkeypatch, voice_window_ok):
    with FakeLLMServer([Text("main one"), Text("main two")]) as main, \
            FakeLLMServer([Text("voice reply")]) as voice:
        context = "128000" if voice_window_ok else "1000"
        home = write_hermes_home(tmp_path / ".hermes", main.base_url, extra_config=(
            "auxiliary:\n  voice_chat:\n    provider: custom\n"
            f"    base_url: {voice.base_url}\n    model: voice-model\n    api_key: sk-fake-voice\n"
            "custom_providers:\n  - name: voice\n"
            f"    base_url: {voice.base_url}\n    models:\n      voice-model:\n        context_length: {context}\n"
        ))
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = _agent(home, main.base_url)

        first = agent.run_conversation("typed question")
        # Verdicts the main route earned: the voice route starts without them, main gets them back.
        agent._stream_options_unsupported = True
        agent._codex_reasoning_replay_enabled, agent._codex_reasoning_replay_rejected = False, True
        agent._voice_turn_pending = True
        spoken = agent.run_conversation("spoken question", conversation_history=first["messages"])
        agent.run_conversation("typed again", conversation_history=spoken["messages"])
        assert agent._stream_options_unsupported is True
        assert (agent._codex_reasoning_replay_enabled, agent._codex_reasoning_replay_rejected) == (False, True)
        assert "stream_options" not in main.main_requests()[-1]

        main_models = [r["model"] for r in main.main_requests()]
        voice_models = [r["model"] for r in voice.main_requests()]
        if voice_window_ok:
            assert voice_models == ["voice-model"]
            assert "stream_options" in voice.main_requests()[0]
            # Unconfigured effort: the voice turn goes out with reasoning off, the main turns untouched.
            assert voice.main_requests()[0]["reasoning_effort"] == "none"
            assert {r["reasoning_effort"] for r in main.main_requests()} == {"medium"}
            assert main_models == ["fake-model", "fake-model"]
            assert spoken["model"] == "voice-model"
        else:  # too large for the voice model's window: the main model answers, nothing compacts
            assert voice_models == []
            assert main_models == ["fake-model"] * 3
        assert agent.model == "fake-model"
        assert agent.base_url.rstrip("/") == main.base_url.rstrip("/")
        assert agent._fallback_activated is False


@pytest.mark.parametrize("model,api_mode,expected", [
    ("gpt-6-astra", "codex_responses", "low"),        # Responses ladder has no "none"
    ("claude-opus-5-5", "anthropic_messages", "low"),  # mandatory thinking
    ("gpt-5.6-sol", "codex_responses", None),          # "none" is on its ladder: stays off
    ("claude-sonnet-4-6", "anthropic_messages", None),  # accepts thinking.type=disabled
])
def test_reasoning_off_falls_to_the_lowest_valid_level(model, api_mode, expected):
    from types import SimpleNamespace

    from agent.voice_turn_route import _voice_reasoning

    agent = SimpleNamespace(model=model, api_mode=api_mode, provider="custom",
                            base_url="https://api.openai.com/v1" if "gpt" in model else "https://api.anthropic.com")
    got = _voice_reasoning(agent, {"enabled": False})
    assert got == ({"enabled": True, "effort": expected} if expected else {"enabled": False})


def test_session_runtime_view_preserves_requested_provider_during_voice_turn():
    from agent.voice_turn_route import session_runtime_view

    main = SimpleNamespace(
        model="voice-model", provider="custom", requested_provider="custom:voice",
        base_url="https://voice.example/v1", api_mode="chat_completions",
        reasoning_config={"enabled": False}, _voice_route_state=None,
    )
    main._voice_route_state = {
        "snapshot": {
            "model": "main-model", "provider": "custom", "requested_provider": "custom:main",
            "base_url": "https://main.example/v1", "api_mode": "chat_completions",
        },
        "reasoning_config": {"enabled": True},
    }
    view = session_runtime_view(main)
    assert (view.provider, view.requested_provider) == ("custom", "custom:main")


def test_voice_usage_never_becomes_the_session_route(tmp_path):
    from persistence.conversation.usage import BillingRoute, TokenCounts, UsageDelta
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_read import session_row
    from tests.fixtures.storage_seed import seed_session

    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, "s1", "cli", model="main-model")
        db.usage.queue_usage("s1", UsageDelta(tokens=TokenCounts(input_tokens=10, output_tokens=5), api_call_count=1,
                                              route=BillingRoute(model="voice-model", billing_provider="voicep"),
                                              task="voice_chat"))
        assert db.usage.flush_usage()
        row = session_row(db, "s1")
        assert row["model"] == "main-model"
        assert row["input_tokens"] == 10
        assert db.usage.auxiliary_usage_by_task("s1")["voice_chat"].tokens.input_tokens == 10
        assert db.usage.recent_route("s1") is None


@pytest.mark.parametrize("separate_voice_model", [False, True])
def test_mid_voice_turn_reports_the_sessions_own_route(tmp_path, monkeypatch, separate_voice_model):
    """Desktop adopts session.info's effort/model into the composer that seeds new chats: a live
    voice turn's reasoning-off (and voice model) must never be reported or persisted as the chat's."""
    from agent.voice_turn_route import begin_voice_turn_route, end_voice_turn_route
    from tui_gateway.server import _runtime_model_config, _session_info

    with FakeLLMServer([]) as main, FakeLLMServer([]) as voice:
        extra = ("auxiliary:\n  voice_chat:\n    provider: custom\n"
                 f"    base_url: {voice.base_url}\n    model: voice-model\n    api_key: sk-fake-voice\n"
                 if separate_voice_model else "")
        home = write_hermes_home(tmp_path / ".hermes", main.base_url, extra_config=extra)
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = _agent(home, main.base_url)
        agent.reasoning_config = {"enabled": True, "effort": "low"}
        agent._active_fallback_service_tier_override = "normal"
        agent._voice_turn_pending = True
        begin_voice_turn_route(agent, [{"role": "user", "content": "hi"}], "system")
        try:
            assert agent.reasoning_config == {"enabled": False}  # the voice turn itself still runs off
            assert agent.model == ("voice-model" if separate_voice_model else "fake-model")
            info = _session_info(agent, {})
            persisted = _runtime_model_config(agent)
            assert (info["reasoning_effort"], info["model"]) == ("low", "fake-model")
            assert persisted["reasoning_config"] == {"enabled": True, "effort": "low"}
            assert persisted["model"] == "fake-model"
        finally:
            end_voice_turn_route(agent)
        assert _session_info(agent, {})["reasoning_effort"] == "low"
        assert agent._active_fallback_service_tier_override == "normal"


@pytest.mark.parametrize("prior_policy,voice_mutation", [("normal", None), (None, "normal")])
def test_separate_voice_route_isolates_and_restores_fallback_policy(
    tmp_path, monkeypatch, prior_policy, voice_mutation,
):
    """The voice route is its own route: it never inherits the session's fallback tier policy, and the
    session's policy (whatever the voice turn did to the live slot) comes back with the main route."""
    from agent.voice_turn_route import begin_voice_turn_route, end_voice_turn_route

    with FakeLLMServer([]) as main, FakeLLMServer([]) as voice:
        home = write_hermes_home(tmp_path / ".hermes", main.base_url, extra_config=(
            "auxiliary:\n  voice_chat:\n    provider: custom\n"
            f"    base_url: {voice.base_url}\n    model: voice-model\n    api_key: voice-fixture-key\n"
        ))
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = _agent(home, main.base_url)
        agent.request_overrides = {
            "service_tier": "priority", "speed": "fast", "extra_body": {"store": False},
        }
        request = [{"role": "user", "content": "spoken question"}]
        agent._active_fallback_service_tier_override = prior_policy
        before = agent._build_api_kwargs(request)
        assert before.get("service_tier") == (None if prior_policy else "priority")
        agent._voice_turn_pending = True
        begin_voice_turn_route(agent, request, "system")
        try:
            assert agent.model == "voice-model"
            assert agent._active_fallback_service_tier_override is None
            voice_wire = agent._build_api_kwargs(request)
            assert voice_wire["service_tier"] == "priority"
            assert voice_wire["speed"] == "fast"
            assert voice_wire["extra_body"]["store"] is False
            agent._active_fallback_service_tier_override = voice_mutation
        finally:
            end_voice_turn_route(agent)
        assert agent.model == "fake-model"
        assert agent._active_fallback_service_tier_override == prior_policy
        restored_wire = agent._build_api_kwargs(request)
        assert restored_wire.get("service_tier") == before.get("service_tier")
        assert restored_wire.get("speed") == before.get("speed")
