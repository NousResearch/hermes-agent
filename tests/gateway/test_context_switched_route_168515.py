"""Local reproduction for gateway /context route association."""
from unittest.mock import patch

import pytest

from tests.gateway.test_status_command import _make_event, _route, _row, _runner_with_session_override


@pytest.mark.asyncio
@pytest.mark.parametrize("default_model", ["default-model", "shared-model"])
async def test_completed_switched_route_lookup_after_eviction(default_model):
    model = "shared-model"
    override = {"model": model, "provider": "kimi-coding", "base_url": "https://switched.example/v1",
                "api_key": "test-key"}
    runner = _runner_with_session_override(override, last_prompt_tokens=360_000)
    runner.persistence.aio.sessions.get.return_value = _row(
        model=model, billing_provider="kimi-coding", billing_base_url=override["base_url"])
    runner.persistence.aio.usage.recent_route.return_value = _route(
        model, "kimi-coding", override["base_url"])
    config = {"model": {"default": default_model, "provider": "openrouter", "context_length": 200_000}}
    default_route = {"provider": "openrouter", "base_url": "https://default.example/v1", "api_key": "fake-default"}

    def window(_model, **kwargs):
        if kwargs.get("config_context_length"):
            return kwargs["config_context_length"]
        return 872_000 if kwargs["base_url"] == override["base_url"] else 200_000

    with patch("gateway.run._load_gateway_config", return_value=config), patch(
        "gateway.run._resolve_runtime_agent_kwargs", return_value=default_route
    ) as default_runtime, patch(
        "agent.model_metadata.get_model_context_length", side_effect=window
    ) as lookup:
        result = await runner._handle_context_command(_make_event("/context"))

    assert "Window: 872,000 tokens" in result
    default_runtime.assert_not_called()
    assert lookup.call_args.kwargs["base_url"] == override["base_url"]
    assert lookup.call_args.kwargs["provider"] == override["provider"]
    assert lookup.call_args.kwargs["config_context_length"] is None


@pytest.mark.asyncio
async def test_context_does_not_apply_next_endpoint_to_completed_usage():
    model, provider = "shared-model", "kimi-coding"
    runner = _runner_with_session_override(
        {"model": model, "provider": provider, "base_url": "https://routes.example/next/v1",
         "api_key": "fake-next"},
        last_prompt_tokens=360_000,
    )
    old_url = "https://routes.example/old/v1"
    runner.persistence.aio.sessions.get.return_value = _row(
        model=model, billing_provider=provider, billing_base_url=old_url)
    runner.persistence.aio.usage.recent_route.return_value = _route(model, provider, old_url)

    with patch("gateway.run._resolve_runtime_agent_kwargs", return_value={
        "provider": provider, "base_url": "https://routes.example/next/v1",
    }), patch("agent.model_metadata.get_model_context_length", return_value=200_000) as lookup:
        result = await runner._handle_context_command(_make_event("/context"))

    assert "360,000" in result
    assert "200,000" not in result
    assert "Headroom to limit:" not in result
    lookup.assert_not_called()
