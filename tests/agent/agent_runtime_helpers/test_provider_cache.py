from types import SimpleNamespace

from agent.agent_runtime_helpers import anthropic_prompt_cache_policy


def test_structured_provider_matches_native_cache_layout(monkeypatch):
    monkeypatch.setattr("hermes_cli.config.get_custom_provider_model_capability", lambda **kw: None)
    agent = SimpleNamespace(provider="anthropic", base_url="", model="claude-sonnet-4",
                            api_mode="anthropic_messages")
    policy = anthropic_prompt_cache_policy(agent)
    assert policy == (True, True)
    agent.provider = {"provider": "anthropic"}
    assert anthropic_prompt_cache_policy(agent) == policy
    assert anthropic_prompt_cache_policy(agent, provider={"provider": "anthropic"}) == policy
