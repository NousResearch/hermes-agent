"""A persisted bare ``custom`` /model override at a model alias's endpoint is rehydrated after a gateway
restart without the profile route's key (#161848): the credential is resolved for its own endpoint."""

import json
from types import SimpleNamespace

import pytest

A, B = "https://gateway-a.example/v1", "https://gateway-b.example/v1"


@pytest.mark.parametrize("persisted_url,alias_key_env", [
    (B, None),              # key-less alias at another host
    (B, "ALIAS_B_SECRET"),  # alias with its own key
    (A, None),              # an override on the profile's own endpoint keeps its key
])
def test_rehydrated_custom_override_never_carries_the_profile_key_to_another_host(tmp_path, monkeypatch,
                                                                                   persisted_url, alias_key_env):
    from gateway.run_agent_cache import GatewayAgentCacheMixin
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("PROFILE_SECRET", "profile-key-a")
    monkeypatch.setenv("ALIAS_B_SECRET", "alias-key-b")
    alias = {"model": "mb", "provider": "custom", "base_url": B}
    if alias_key_env:
        alias["key_env"] = alias_key_env
    cfg = {"model": {"default": "m", "provider": "custom", "base_url": A, "key_env": "PROFILE_SECRET"},
           "model_aliases": {"al": alias}}
    (tmp_path / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    conversation = SimpleNamespace(model_override=None)
    persisted = {"model": "mb" if persisted_url == B else "m", "provider": "custom", "base_url": persisted_url}

    class Runner(GatewayAgentCacheMixin):
        session_store = SimpleNamespace(get_model_override=lambda key: persisted)

        def _session_model_override(self, key):
            return None

        def _session_state(self, key):
            return SimpleNamespace(conversation=conversation)

    Runner()._rehydrate_session_model_override("k")
    override = conversation.model_override
    assert override["base_url"].rstrip("/") == persisted_url
    assert (override["api_key"] == "profile-key-a") == (persisted_url == A)
