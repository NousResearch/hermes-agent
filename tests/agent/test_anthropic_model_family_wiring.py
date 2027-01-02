"""The route hint reaches the real Messages transport without leaking into the request."""

from types import SimpleNamespace
from unittest.mock import patch

from agent.chat_completion_helpers import anthropic_wire_route, build_api_kwargs
from agent.transports import get_transport


def _agent():
    url = "https://primary.example/anthropic"
    return SimpleNamespace(
        api_mode="anthropic_messages",
        provider="custom",
        tools=[],
        model="ep-12345",
        base_url=url,
        _anthropic_base_url=url,
        _custom_providers=[
            {"base_url": url, "models": {"ep-12345": {"anthropic_model_family": "claude-haiku-4-5"}}},
            {"base_url": "https://fallback.example/anthropic",
             "models": {"ep-12345": {"anthropic_model_family": "claude-haiku-5-5"}}},
        ],
        max_tokens=4096,
        reasoning_config={"enabled": True, "effort": "high"},
        _is_anthropic_oauth=False,
        _oauth_1m_beta_disabled=False,
        request_overrides={},
        context_compressor=None,
        _get_transport=lambda: get_transport("anthropic_messages"),
        _prepare_anthropic_messages_for_api=lambda messages: messages,
        _anthropic_preserve_dots=lambda: False,
    )


def test_primary_and_changed_route_use_current_family_with_same_opaque_id():
    agent = _agent()
    messages = [{"role": "user", "content": "hi"}]
    before = build_api_kwargs(agent, messages)
    assert before["model"] == "ep-12345"
    assert "thinking" not in before

    agent.base_url = agent._anthropic_base_url = "https://fallback.example/anthropic"
    after = build_api_kwargs(agent, messages)
    assert after["model"] == "ep-12345"
    assert after["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert after["output_config"] == {"effort": "high"}

    agent.base_url = agent._anthropic_base_url = "https://unconfigured.example/anthropic"
    unconfigured = build_api_kwargs(agent, messages)
    assert unconfigured["thinking"]["type"] == "enabled"
    assert all("anthropic_model_family" not in request for request in (before, after, unconfigured))


def test_missing_runtime_provider_list_does_not_load_config():
    agent = _agent()
    del agent._custom_providers
    with patch("hermes_cli.config.get_compatible_custom_providers") as loader:
        route = anthropic_wire_route(agent)
    loader.assert_not_called()
    assert "anthropic_model_family" not in route
