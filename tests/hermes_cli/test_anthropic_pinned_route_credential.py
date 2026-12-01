"""A picker-pinned Anthropic route keeps its OAuth credential when a custom provider shares the host."""

from __future__ import annotations

import json

from hermes_cli.runtime_provider import frozen_runtime_config, resolve_runtime_provider

ANTHROPIC_HOST = "https://api.anthropic.com"
# Concatenated: push protection rejects token-shaped literals (see the Foundry pool tests).
OAUTH = "sk-ant-" + "oat01-" + "o" * 24
CONSOLE = "sk-ant-" + "api03-" + "c" * 24


def _isolate_credentials(tmp_path, monkeypatch):
    """No ambient Anthropic key or Claude Code login may feed the resolver."""
    for name in ("ANTHROPIC_TOKEN", "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    claude_dir = tmp_path / "claude"
    claude_dir.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_dir))


def _console_providers():
    return {"anthropic-console": {
        "base_url": ANTHROPIC_HOST,
        "api_key_env": "HERMES_CUSTOM_ANTHROPIC_CONSOLE_API_KEY",
        "api_mode": "anthropic_messages",
    }}


def _write_profile(tmp_path, monkeypatch):
    _isolate_credentials(tmp_path, monkeypatch)
    home = tmp_path / "profile"
    home.mkdir()
    (home / "config.yaml").write_text(json.dumps({
        "model": {"provider": "anthropic", "default": "claude-opus-5-5"},
        "auth": {"adopt_external_logins": False},
        "providers": _console_providers(),
    }), encoding="utf-8")
    # The single Claude Max OAuth credential in the anthropic pool, as reported.
    (home / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": {},
        "credential_pool": {"anthropic": [{
            "access_token": OAUTH, "auth_type": "oauth", "source": "manual:hermes_pkce",
            "base_url": ANTHROPIC_HOST,
        }]},
    }), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_CUSTOM_ANTHROPIC_CONSOLE_API_KEY", CONSOLE)


def test_pinned_anthropic_route_uses_pool_oauth_not_same_host_custom_key(tmp_path, monkeypatch):
    _write_profile(tmp_path, monkeypatch)
    pinned = {
        "model": {
            "provider": "anthropic",
            "default": "claude-fable-5-2",
            # A Desktop picker-pinned session freezes the canonical URL on its route.
            "base_url": ANTHROPIC_HOST,
        },
        "auth": {"adopt_external_logins": False},
        "providers": _console_providers(),
    }

    with frozen_runtime_config(pinned):
        runtime = resolve_runtime_provider(requested="anthropic", target_model="claude-fable-5-2")

    assert runtime["api_key"] == OAUTH, runtime
    assert runtime["base_url"] == ANTHROPIC_HOST
    assert runtime["source"] != "config:providers"


def test_custom_entry_still_owns_a_noncanonical_anthropic_endpoint(tmp_path, monkeypatch):
    _isolate_credentials(tmp_path, monkeypatch)
    home = tmp_path / "profile"
    home.mkdir()
    proxy = "https://proxy.example.com/anthropic"
    (home / "config.yaml").write_text(json.dumps({
        "model": {"provider": "anthropic", "default": "claude-opus-5-5", "base_url": proxy},
        "auth": {"adopt_external_logins": False},
        "providers": {
            "proxy": {"base_url": proxy, "api_key_env": "HERMES_PROXY_API_KEY",
                      "api_mode": "anthropic_messages"}
        },
    }), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROXY_API_KEY", CONSOLE)

    runtime = resolve_runtime_provider(requested="anthropic", target_model="claude-fable-5-2")

    assert runtime["api_key"] == CONSOLE
    assert runtime["source"] == "config:providers"
