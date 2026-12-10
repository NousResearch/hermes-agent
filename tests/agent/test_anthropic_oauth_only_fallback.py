"""Native Anthropic fallback accepts only synthetic OAuth-shaped credentials.

These unit tests do not read credential files, contact a provider, or construct a
network client beyond a mocked builder.
"""

from __future__ import annotations

from types import SimpleNamespace

from agent import anthropic_credentials as ac
from agent.agent_init import _init_anthropic_client


VALID_OAUTH = "sk-ant-oat01-synthetic-oauth"
LITERAL_API_KEY = "sk-ant-api03-synthetic-console-key"
INVALID_TOKEN = "not-an-anthropic-oauth-token"
NATIVE_URL = "https://api.anthropic.com"


def _without_discovered_oauth(monkeypatch):
    monkeypatch.setattr(ac, "_resolve_anthropic_pool_token", lambda **_kwargs: None)
    monkeypatch.setattr(ac, "read_claude_code_credentials", lambda: None)


def _fake_env(values):
    return lambda *names: next((values[name] for name in names if values.get(name)), "")


def test_native_fallback_rejects_literal_api_key_from_anthropic_token(monkeypatch):
    _without_discovered_oauth(monkeypatch)
    monkeypatch.setattr(ac, "_first_env", _fake_env({"ANTHROPIC_TOKEN": LITERAL_API_KEY}))

    assert ac.native_anthropic_fallback_token(NATIVE_URL, model="claude-test") == ""


def test_native_fallback_rejects_ambient_anthropic_api_key(monkeypatch):
    _without_discovered_oauth(monkeypatch)
    monkeypatch.setattr(ac, "_first_env", _fake_env({"ANTHROPIC_API_KEY": LITERAL_API_KEY}))

    assert ac.native_anthropic_fallback_token(NATIVE_URL, model="claude-test") == ""


def test_native_fallback_rejects_invalid_claude_code_oauth_token(monkeypatch):
    _without_discovered_oauth(monkeypatch)
    monkeypatch.setattr(ac, "_first_env", _fake_env({"CLAUDE_CODE_OAUTH_TOKEN": INVALID_TOKEN}))

    assert ac.native_anthropic_fallback_token(NATIVE_URL, model="claude-test") == ""


def test_native_fallback_accepts_valid_oauth_from_claude_code_env(monkeypatch):
    _without_discovered_oauth(monkeypatch)
    monkeypatch.setattr(ac, "_first_env", _fake_env({"CLAUDE_CODE_OAUTH_TOKEN": VALID_OAUTH}))

    assert ac.native_anthropic_fallback_token(NATIVE_URL, model="claude-test") == VALID_OAUTH


def test_native_fallback_stays_keyless_when_oauth_is_absent(monkeypatch):
    _without_discovered_oauth(monkeypatch)
    monkeypatch.setattr(ac, "_first_env", lambda *_names: "")

    assert ac.native_anthropic_fallback_token(NATIVE_URL, model="claude-test") == ""


def test_explicit_native_route_api_key_remains_authorized(monkeypatch):
    """A configured route key is distinct from ambient credential discovery."""
    built = []
    monkeypatch.setattr(
        "agent.anthropic_adapter.build_anthropic_client",
        lambda token, base_url, **kwargs: built.append((token, base_url, kwargs)) or object(),
    )
    agent = SimpleNamespace(provider="anthropic", model="claude-test", quiet_mode=True, api_key="")

    _init_anthropic_client(agent, LITERAL_API_KEY, NATIVE_URL, None)

    assert built == [(
        LITERAL_API_KEY,
        NATIVE_URL,
        {"timeout": None, "provider": "anthropic", "requested_provider": None},
    )]
    assert agent.api_key == LITERAL_API_KEY
    assert agent._is_anthropic_oauth is False
