"""Gateway /model sends the target route's credentials to the cached agent."""
from unittest.mock import Mock

import pytest

from gateway.slash_commands_model import GatewayModelCommandsMixin, _ModelSwitchContext


@pytest.mark.asyncio
async def test_gateway_switch_from_nous_to_custom_provider(monkeypatch):
    entry = {"name": "third-party", "base_url": "https://third-party.example/v1",
             "api_key": "made-up-custom-key"}
    monkeypatch.setattr("hermes_cli.runtime_provider.load_config", lambda: {"custom_providers": [entry]})
    monkeypatch.setattr("hermes_cli.models_validate.validate_requested_model",
                        lambda *args, **kwargs: {"accepted": True})
    monkeypatch.setattr("hermes_cli.context_switch_guard.enrich_model_switch_warnings_for_gateway",
                        lambda *args, **kwargs: None)
    runner = Mock()
    ctx = _ModelSwitchContext(session_key="test", source=None, config_path=None, persist_global=False,
                              current_provider="nous", current_model="old-model", current_base_url="https://nous.example/v1",
                              current_api_key="made-up-nous-token", custom_provs=[entry])
    result, error = await GatewayModelCommandsMixin._perform_model_switch(
        runner, ctx, "new-model", "custom:third-party", None)
    assert error is None
    assert GatewayModelCommandsMixin._switch_cached_agent_model(runner, result, ctx, False) is None
    fields = runner._cached_agent_for.return_value.switch_model.call_args.kwargs
    assert (fields["base_url"], fields["api_key"]) == (entry["base_url"], entry["api_key"])
