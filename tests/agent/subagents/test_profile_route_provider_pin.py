"""A delegated child that runs as another profile decodes that profile's ``model.default`` with its
``model.provider`` as a pin, like CLI startup does (#125578)."""

from pathlib import Path

import pytest

from agent.subagents import routes
from hermes_constants import get_hermes_home


def _profile(provider: str) -> Path:
    home = Path(get_hermes_home()) / "profiles" / "synth"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text(
        f"model:\n  default: hf:zai-org/GLM-5.3-Flash\n  provider: {provider}\n"
        "providers:\n  synthetic:\n    base_url: http://127.0.0.1:9/v1\n"
        "    api_key: stub-key\n    api_mode: chat_completions\n")
    return home


def test_profile_route_keeps_a_vendor_prefixed_default_on_the_pinned_provider(monkeypatch):
    # Before: the ``hf:`` prefix rerouted the child to huggingface and the delegation failed with
    # "No usable credentials found for provider 'huggingface'" on a profile that never uses it.
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HERMES_INFERENCE_PROVIDER", raising=False)
    creds = routes._profile_route(_profile("custom:synthetic")).creds
    assert (creds["model"], creds["provider"], creds["base_url"]) == (
        "hf:zai-org/GLM-5.3-Flash", "custom:synthetic", "http://127.0.0.1:9/v1")


@pytest.mark.parametrize("provider", ["auto", ""])
def test_unpinned_profile_default_keeps_the_prefix_route(provider):
    # No pin: ``hf:`` stays the documented provider-switch syntax.
    request = routes._profile_model_request({"model": {
        "default": "hf:zai-org/GLM-5.3-Flash", "provider": provider}})
    assert (request["target_model"], request["requested"]) == ("zai-org/GLM-5.3-Flash", "huggingface")


def test_profile_moa_default_keeps_moa_under_a_provider_pin():
    request = routes._profile_model_request({"model": {"default": "moa:default", "provider": "openrouter"}})
    assert (request["target_model"], request["requested"]) == ("default", "moa")
