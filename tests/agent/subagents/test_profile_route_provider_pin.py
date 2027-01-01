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


def test_profile_route_keeps_prefix_for_legacy_custom_providers_custom_entry(monkeypatch):
    """A profile with ``model.provider: custom`` and endpoint in ``custom_providers:`` named
    ``custom`` keeps its vendor-prefixed default on that endpoint (#179812)."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("CUSTOM_BASE_URL", raising=False)
    monkeypatch.delenv("HERMES_INFERENCE_PROVIDER", raising=False)
    home = Path(get_hermes_home()) / "profiles" / "legacy-custom"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text(
        "model:\n  default: hf:zai-org/GLM-5.3-Flash\n  provider: custom\n"
        "custom_providers:\n  - name: custom\n    base_url: http://127.0.0.1:9/v1\n"
        "    api_key: stub-key\n    api_mode: chat_completions\n")
    creds = routes._profile_route(home).creds
    assert (creds["model"], creds["provider"], creds["base_url"]) == (
        "hf:zai-org/GLM-5.3-Flash", "custom:custom", "http://127.0.0.1:9/v1")


def test_profile_route_keeps_prefix_for_builtin_alias_named_user_provider(monkeypatch):
    """A profile pinning ``providers.glm`` keeps a ``zai:`` default on that user entry instead of
    routing to built-in ``zai`` (#179812)."""
    monkeypatch.delenv("GLM_API_KEY", raising=False)
    monkeypatch.delenv("ZAI_API_KEY", raising=False)
    monkeypatch.delenv("HERMES_INFERENCE_PROVIDER", raising=False)
    home = Path(get_hermes_home()) / "profiles" / "alias-glm"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text(
        "model:\n  default: zai:glm-4.5\n  provider: glm\n"
        "providers:\n  glm:\n    base_url: http://127.0.0.1:9/v1\n"
        "    api_key: stub-key\n    api_mode: chat_completions\n")
    creds = routes._profile_route(home).creds
    assert (creds["model"], creds["provider"], creds["base_url"]) == (
        "zai:glm-4.5", "glm", "http://127.0.0.1:9/v1")


def test_profile_model_request_reads_bare_custom_base_url_from_caller_cfg(monkeypatch):
    """``_profile_model_request(cfg)`` uses ``cfg``'s own ``model.base_url`` rather than leaking
    the active profile's disk config."""
    monkeypatch.delenv("CUSTOM_BASE_URL", raising=False)
    with_url = routes._profile_model_request({
        "model": {"default": "hf:zai-org/GLM-5.3-Flash", "provider": "custom",
                  "base_url": "http://127.0.0.1:9/v1"}})
    assert (with_url["target_model"], with_url["requested"]) == ("hf:zai-org/GLM-5.3-Flash", None)


@pytest.mark.parametrize("pin", ["glm", "GLM"])
def test_profile_route_refuses_disabled_alias_named_provider_instead_of_routing_to_builtin(monkeypatch, pin):
    """A disabled ``providers.glm`` block must still fail closed (regardless of pin casing) rather
    than silently routing to built-in ``zai`` even when the profile's own ``.env`` has ``ZAI_API_KEY``."""
    monkeypatch.delenv("HERMES_INFERENCE_PROVIDER", raising=False)
    home = Path(get_hermes_home()) / "profiles" / f"disabled-{pin}"
    home.mkdir(parents=True)
    (home / ".env").write_text("ZAI_API_KEY=sk-zai-test-key-1234567890\n")
    (home / "config.yaml").write_text(
        f"model:\n  default: zai:glm-4.5\n  provider: {pin}\n"
        "providers:\n  glm:\n    base_url: http://127.0.0.1:9/v1\n    enabled: false\n")
    with pytest.raises(routes.DelegationRouteError, match="disabled in config"):
        routes._profile_route(home)
