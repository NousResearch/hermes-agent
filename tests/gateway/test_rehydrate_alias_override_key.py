"""A persisted bare ``custom`` /model override is rehydrated after a gateway restart on its own endpoint's
credential: a model alias's endpoint never gets the profile route's key (#161848), and the profile's own
endpoint keeps the ordinary route's api_mode and key order."""

import json
from types import SimpleNamespace

import pytest

A, B = "https://gateway-a.example/v1", "https://gateway-b.example/v1"
OPENROUTER = "https://openrouter.ai/api/v1"


def _rehydrate(tmp_path, monkeypatch, config, persisted):
    from gateway.run_agent_cache import GatewayAgentCacheMixin
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    conversation = SimpleNamespace(model_override=None)

    class Runner(GatewayAgentCacheMixin):
        session_store = SimpleNamespace(get_model_override=lambda key: persisted)

        def _session_model_override(self, key):
            return None

        def _session_state(self, key):
            return SimpleNamespace(conversation=conversation)

    Runner()._rehydrate_session_model_override("k")
    return conversation.model_override


@pytest.mark.parametrize("persisted_url,alias_key_env", [
    (B, None),              # key-less alias at another host
    (B, "ALIAS_B_SECRET"),  # alias with its own key
    (A, None),              # an override on the profile's own endpoint keeps its key
])
def test_rehydrated_custom_override_never_carries_the_profile_key_to_another_host(tmp_path, monkeypatch,
                                                                                   persisted_url, alias_key_env):
    monkeypatch.setenv("PROFILE_SECRET", "profile-key-a")
    monkeypatch.setenv("ALIAS_B_SECRET", "alias-key-b")
    alias = {"model": "mb", "provider": "custom", "base_url": B}
    if alias_key_env:
        alias["key_env"] = alias_key_env
    config = {"model": {"default": "m", "provider": "custom", "base_url": A, "key_env": "PROFILE_SECRET"},
              "model_aliases": {"al": alias}}
    persisted = {"model": "mb" if persisted_url == B else "m", "provider": "custom", "base_url": persisted_url}
    override = _rehydrate(tmp_path, monkeypatch, config, persisted)
    assert override["base_url"].rstrip("/") == persisted_url
    assert (override["api_key"] == "profile-key-a") == (persisted_url == A)


def test_rehydrated_profile_endpoint_keeps_the_ordinary_routes_api_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("PROFILE_SECRET", "profile-key-a")
    config = {"model": {"default": "m", "provider": "custom", "base_url": A, "key_env": "PROFILE_SECRET",
                        "api_mode": "anthropic_messages"}}
    override = _rehydrate(tmp_path, monkeypatch, config, {"model": "m", "provider": "custom", "base_url": A})
    assert (override["api_mode"], override["api_key"]) == ("anthropic_messages", "profile-key-a")


def test_rehydrated_openrouter_profile_endpoint_keeps_the_env_key_precedence(tmp_path, monkeypatch):
    for var in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "CUSTOM_BASE_URL", "OPENROUTER_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-env-key")
    config = {"model": {"default": "m", "provider": "custom", "base_url": OPENROUTER, "api_key": "own-inline-key"}}
    override = _rehydrate(tmp_path, monkeypatch, config, {"model": "m", "provider": "custom", "base_url": OPENROUTER})
    assert override["api_key"] == "openrouter-env-key"


def test_rehydrated_alias_override_resolves_even_when_the_profile_route_has_no_credential(tmp_path, monkeypatch):
    """The profile runs a built-in with no key: its route refusing must not strand the saved endpoint."""
    for var in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "OPENAI_BASE_URL", "CUSTOM_BASE_URL", "OPENROUTER_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    config = {"model": {"default": "m", "provider": "nous"},
              "model_aliases": {"al": {"model": "mb", "provider": "custom", "base_url": B}},
              "custom_providers": [{"name": "bee", "base_url": B, "api_key": "entry-key-b"}]}
    override = _rehydrate(tmp_path, monkeypatch, config, {"model": "mb", "provider": "custom", "base_url": B})
    assert (override["base_url"].rstrip("/"), override["api_key"]) == (B, "entry-key-b")


@pytest.mark.parametrize("persisted_url,expects_official", [(B, False), (OPENROUTER, True)])
def test_rehydrated_named_provider_alias_on_foreign_host_never_takes_official_key(tmp_path, monkeypatch,
                                                                                    persisted_url, expects_official):
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-official-key")
    config = {"model": {"default": "anthropic/claude-sonnet-4", "provider": "openrouter"},
              "model_aliases": {"myproxy": {"model": "gpt-4o", "provider": "openrouter", "base_url": B}}}
    override = _rehydrate(tmp_path, monkeypatch, config,
                          {"model": "gpt-4o", "provider": "openrouter", "base_url": persisted_url})
    assert override["base_url"].rstrip("/") == persisted_url
    assert (override["api_key"] == "openrouter-official-key") is expects_official
    if not expects_official:
        assert (override["api_key"], override["credential_pool"]) == ("no-key-required", None)


def test_applied_rehydrated_bare_alias_override_never_attaches_the_profile_pool(tmp_path, monkeypatch):
    from gateway.run_agent_cache import GatewayAgentCacheMixin
    config = {"model": {"default": "m", "provider": "custom", "base_url": A, "api_key": "profile-key-a"},
              "providers": {"acct_a": {"name": "Acct A", "base_url": A, "api_key": "profile-key-a"}},
              "model_aliases": {"al": {"model": "mb", "provider": "custom", "base_url": B}}}
    override = _rehydrate(tmp_path, monkeypatch, config, {"model": "mb", "provider": "custom", "base_url": B})

    class Runner(GatewayAgentCacheMixin):
        def _session_model_override(self, key):
            return override

    _, applied = Runner()._apply_session_model_override(
        "k", "m", {"provider": "custom", "base_url": A, "api_key": "profile-key-a", "credential_pool": None})
    assert applied["base_url"].rstrip("/") == B
    assert applied["credential_pool"] is None
