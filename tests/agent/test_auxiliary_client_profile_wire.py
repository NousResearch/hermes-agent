"""Auxiliary clients ride the wire a provider profile declares when no api_mode is given."""

import hermes_yaml as yaml
import pytest

import model_tools  # registers the bundled provider profiles

from agent.auxiliary_client import (
    AnthropicAuxiliaryClient,
    CodexAuxiliaryClient,
    _resolve_api_key_provider,
    resolve_provider_client,
)

assert model_tools

_KEY = "sk-test-" + "x" * 20

_RESPONSES_PROFILES = [
    ("meta-ai", "MODEL_API_KEY", "muse-spark-1.3"),
    ("xai", "XAI_API_KEY", "grok-4.5"),
    ("router", "RAMP_ROUTER_API_KEY", "gpt-5.4-mini"),
]


def test_anthropic_messages_profile_resolves_to_messages_adapter(monkeypatch):
    # Bare ``provider: commandcode-anthropic`` (no api_mode) must wrap the client on the profile's
    # declared wire, or the ``_reasoning_config`` kwarg would reach a plain OpenAI client and TypeError.
    monkeypatch.setenv("COMMANDCODE_API_KEY", _KEY)
    client, _ = resolve_provider_client("commandcode-anthropic", model="claude-haiku-4-5-20251001")
    assert isinstance(client, AnthropicAuxiliaryClient)


@pytest.mark.parametrize(("provider", "env_var", "model"), _RESPONSES_PROFILES)
def test_codex_responses_profile_resolves_to_responses_adapter(monkeypatch, provider, env_var, model):
    # A bare Responses-profile provider (and so vision/compression on it as the main provider) must
    # ride the declared wire like the main loop, not fall back to /chat/completions.
    monkeypatch.setenv(env_var, _KEY)
    client, _ = resolve_provider_client(provider, model=model)
    assert isinstance(client, CodexAuxiliaryClient)


@pytest.mark.parametrize(("provider", "env_var", "model"), _RESPONSES_PROFILES)
def test_explicit_chat_api_mode_beats_declared_responses_wire(monkeypatch, provider, env_var, model):
    monkeypatch.setenv(env_var, _KEY)
    client, _ = resolve_provider_client(provider, model=model, api_mode="chat_completions")
    assert client is not None
    assert not isinstance(client, CodexAuxiliaryClient)


@pytest.mark.parametrize(("provider", "env_var"), [("meta-ai", "MODEL_API_KEY"), ("router", "RAMP_ROUTER_API_KEY")])
def test_api_key_discovery_rides_declared_responses_wire(monkeypatch, provider, env_var):
    # Discovery picks the provider itself, so it must apply that provider's declaration too.
    monkeypatch.setenv(env_var, _KEY)
    client, model = _resolve_api_key_provider()
    assert isinstance(client, CodexAuxiliaryClient)
    assert client._hermes_aux_backend_provider == provider
    assert model


@pytest.mark.parametrize("provider", ["auto", "custom"])
def test_discovery_keeps_raw_client_and_headers_for_the_main_agent(monkeypatch, provider):
    # ``raw_codex`` callers stream Responses themselves and copy the client's headers: Router's WAF
    # rejects the SDK's default User-Agent, so an adapter here would cost the main agent its identity.
    monkeypatch.setenv("RAMP_ROUTER_API_KEY", _KEY)
    client, _ = resolve_provider_client(provider, raw_codex=True)
    assert client is not None
    assert not isinstance(client, CodexAuxiliaryClient)
    assert client._custom_headers["User-Agent"].startswith("Hermes-Agent")


@pytest.mark.parametrize("provider", ["auto", "custom"])
def test_explicit_chat_api_mode_beats_the_wire_discovery_picked(monkeypatch, provider):
    monkeypatch.setenv("MODEL_API_KEY", _KEY)
    client, _ = resolve_provider_client(provider, api_mode="chat_completions")
    assert client is not None
    assert not isinstance(client, CodexAuxiliaryClient)


@pytest.mark.parametrize("name", ["grok", "meta", "ramp"])
@pytest.mark.parametrize("entry_mode", [{}, {"api_mode": "chat_completions"}])
def test_custom_entry_named_like_a_profile_alias_keeps_its_own_wire(tmp_path, monkeypatch, name, entry_mode):
    # The entry's endpoint is the user's gateway; only the name coincides with a Responses profile.
    entry = {"name": name, "base_url": "http://gateway.local/v1", "api_key": "k", **entry_mode}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"custom_providers": [entry]}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    client, _ = resolve_provider_client(name, model="some-model")
    assert client is not None
    assert "gateway.local" in str(client.base_url)
    assert not isinstance(client, CodexAuxiliaryClient)
