"""A cross-provider ``switch_model`` with no caller-resolved credential never keeps the previous
provider's key: the rebuilt client would send that secret to the new endpoint.
"""

from unittest.mock import MagicMock, patch

import pytest

from run_agent import AIAgent


def _make_agent():
    agent = AIAgent.__new__(AIAgent)
    agent.provider = "openrouter"
    agent.model = "x-ai/grok-4"
    agent.base_url = "https://openrouter.ai/api/v1"
    agent.api_key = "or-key"
    agent.api_mode = "chat_completions"
    agent.client = MagicMock()
    agent._client_kwargs = {"api_key": "or-key", "base_url": "https://openrouter.ai/api/v1"}
    agent.context_compressor = None
    agent._anthropic_api_key = ""
    agent._anthropic_base_url = None
    agent._anthropic_client = None
    agent._is_anthropic_oauth = False
    agent._cached_system_prompt = "cached"
    agent._primary_runtime = {}
    agent._fallback_activated = False
    agent._fallback_index = 0
    agent._fallback_chain = []
    agent._fallback_model = None
    return agent


def _switch(agent, provider, base_url, pool):
    built = []
    with (
        patch("agent.custom_entry_pool.load_route_pool", return_value=pool),
        patch.object(AIAgent, "_create_openai_client", lambda self, kw, **_: built.append(kw["api_key"]) or MagicMock(), create=True),
        patch("hermes_cli.timeouts.get_provider_request_timeout", return_value=None),
    ):
        agent.switch_model(
            new_model="m", new_provider=provider, api_key="", base_url=base_url, api_mode="chat_completions")
    return built


@pytest.mark.parametrize("provider,base_url", [
    ("deepseek", "https://api.deepseek.com/v1"),
    ("custom", "http://127.0.0.1:8080/v1"),
    ("openrouter", "https://other-gateway.example/v1"),  # same provider label, another endpoint
])
def test_a_moved_route_without_a_key_never_sends_the_old_key(provider, base_url):
    agent = _make_agent()
    built = _switch(agent, provider, base_url, None)
    assert agent.api_key == "no-key-required"
    assert built == ["no-key-required"]


@pytest.mark.parametrize("base_url", ["https://openrouter.ai/api/v1", "https://openrouter.ai/api/v1/"])
def test_same_route_reselect_without_a_key_keeps_its_own_key(base_url):
    agent = _make_agent()
    built = _switch(agent, "openrouter", base_url, None)
    assert agent.api_key == "or-key"
    assert built == ["or-key"]
