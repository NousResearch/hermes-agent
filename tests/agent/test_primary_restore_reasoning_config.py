"""The startup snapshot must carry the primary's reasoning effort so a fallback turn's
re-resolved effort (e.g. a ``none`` override for the fallback model) does not stick after
``restore_primary_runtime`` (#138045)."""

import secrets
from unittest.mock import MagicMock, patch

import pytest

from agent.voice_turn_route import begin_voice_turn_route, end_voice_turn_route
from run_agent import AIAgent

_TEST_KEY = "test-" + secrets.token_hex(16)
_MEDIUM = {"enabled": True, "effort": "medium"}
_HIGH = {"enabled": True, "effort": "high"}


def _make_agent(reasoning_config):
    with (
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("agent.compaction.context_compressor.get_model_context_length", return_value=200_000),
        patch("agent.anthropic_adapter.build_anthropic_client", return_value=MagicMock()),
    ):
        agent = AIAgent(
            api_key=_TEST_KEY,
            base_url="https://my-llm.example.com/v1",
            provider="custom",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            reasoning_config=reasoning_config,
            fallback_model=[{"provider": "zai", "model": "glm-5.2"}, {"provider": "zai", "model": "glm-5.2-air"}],
        )
        agent.client = MagicMock()
        return agent


def _fallback_client():
    fb_client = MagicMock()
    setattr(fb_client, "api" + "_key", "fallback-" + secrets.token_hex(16))
    fb_client.base_url = "https://fallback.example.com/v1"
    return fb_client


def _fail_over(agent):
    with (
        patch("agent.auxiliary_client.resolve_provider_client", return_value=(_fallback_client(), None)),
        patch(
            "hermes_cli.config.load_config",
            return_value={"agent": {"reasoning_overrides": {"glm-5.2": "none", "glm-5.2-air": "none"}}},
        ),
    ):
        assert agent._try_activate_fallback() is True
    assert agent.reasoning_config == {"enabled": False}


def _restore(agent):
    with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
        assert agent._restore_primary_runtime() is True


@pytest.mark.parametrize("started, live", [
    (_MEDIUM, _MEDIUM), (None, None), (_MEDIUM, _HIGH),  # the last: /reasoning high, then the fallback
])
def test_restore_puts_the_primary_effort_back_after_a_fallback_override(started, live):
    agent = _make_agent(started)
    agent.reasoning_config = live
    _fail_over(agent)
    _restore(agent)
    assert agent.reasoning_config == live


@pytest.mark.parametrize("picked", [_HIGH, {"enabled": False}])  # the second equals the backup's own level
def test_an_effort_picked_while_the_fallback_served_is_kept(picked):
    agent = _make_agent(_MEDIUM)
    _fail_over(agent)
    agent.reasoning_config = dict(picked)
    _fail_over(agent)  # the first backup fails too
    _restore(agent)
    assert agent.reasoning_config == picked


@pytest.mark.parametrize("session", [_MEDIUM, {"enabled": False}])
def test_a_fallback_during_a_voice_turn_never_keeps_the_voice_effort(session):
    agent = _make_agent(session)
    agent._voice_reasoning_only_pending = True
    with patch("agent.auxiliary_task_config._get_auxiliary_task_config", return_value={"reasoning_effort": "low"}):
        begin_voice_turn_route(agent, [], None)
    assert agent.reasoning_config["effort"] == "low"
    _fail_over(agent)
    end_voice_turn_route(agent)
    _restore(agent)
    assert agent.reasoning_config == session
