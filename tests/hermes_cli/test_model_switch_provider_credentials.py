"""Credential handoff when /model leaves a Nous session."""
from types import SimpleNamespace

import pytest

from hermes_cli.cli_model_switch_mixin import CLIModelSwitchMixin, _switch_model_from


@pytest.mark.parametrize("provider", ["custom:third-party", "custom"])
def test_model_switch_replaces_previous_provider_key(monkeypatch, provider):
    entry = {"name": "third-party", "base_url": "https://third-party.example/v1",
             "api_key": "made-up-custom-key"}
    config = ({"custom_providers": [entry]} if provider.startswith("custom:") else
              {"model": {"provider": "custom", "base_url": entry["base_url"], "api_key": entry["api_key"]}})
    monkeypatch.setattr("hermes_cli.runtime_provider.load_config", lambda: config)
    probes = []

    def validate(model, provider, *, base_url, api_key, **kwargs):
        probes.append((base_url, api_key))
        return {"accepted": True}

    monkeypatch.setattr("hermes_cli.models_validate.validate_requested_model", validate)
    # Synthetic JWT with the Nous inference:invoke scope.
    old_key = "eyJhbGciOiJub25lIn0.eyJzY29wZSI6ImluZmVyZW5jZTppbnZva2UifQ.fake"
    cli = SimpleNamespace(model="old-model", provider="nous", requested_provider="nous",
                          api_key=old_key, base_url="https://nous.example/v1",
                          api_mode="chat_completions", _explicit_api_key=old_key,
                          _explicit_base_url="https://nous.example/v1", agent=None, reasoning_config=None)
    result = _switch_model_from(cli, "new-model", is_global=False, explicit_provider=provider,
                                user_providers={}, custom_providers=config.get("custom_providers", []))
    assert result.success, result.error_message
    assert probes == [(entry["base_url"], entry["api_key"])]
    assert CLIModelSwitchMixin._stage_and_swap_model(cli, result, cli.model)
    assert (cli.base_url, cli.api_key, cli._explicit_api_key) == (
        entry["base_url"], entry["api_key"], entry["api_key"])
