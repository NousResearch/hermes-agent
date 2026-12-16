"""A profile still defaulting to the built-in ``anthropic`` provider is told the plugin remedy.

Field case (hermes-agent#170616): with the Claude Code subscription plugin serving that login
(#169233), one profile's ``model.provider`` was still ``anthropic``; every turn and the Desktop's
inference check refused with "No Anthropic credentials found" and offered only Anthropic's own
logins — the wrong remedy for a subscription user (extra-usage billing instead of the plan). The
refusal now names the serving plugin and the config key that switches the profile to it.
"""
from __future__ import annotations

import json

import pytest


@pytest.fixture
def empty_anthropic_home(tmp_path, monkeypatch):
    """No Anthropic token, key or pooled login: resolution must refuse."""
    root = tmp_path / "hermes-root"
    root.mkdir()
    (tmp_path / "fakehome").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "fakehome"))
    for var in ("ANTHROPIC_TOKEN", "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(root))
    (root / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {}}))
    import hermes_constants

    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None, raising=False)
    return root


def _serving_plugin(monkeypatch):
    """This profile's own plugin, declaring it serves the Claude Code login."""
    import providers
    from providers.base import ProviderProfile

    plugin = ProviderProfile(name="cc-sub", display_name="Claude Code (subscription)",
                             serves_cli_logins=("claude_code",))
    monkeypatch.setattr(providers, "list_providers", lambda: [plugin])
    monkeypatch.setattr(providers, "provider_source", lambda name: "user")


def test_refusal_names_the_serving_plugin_and_the_remedy(empty_anthropic_home, monkeypatch):
    from hermes_cli.auth import AuthError
    from hermes_cli.runtime_provider import resolve_runtime_provider

    _serving_plugin(monkeypatch)
    with pytest.raises(AuthError) as excinfo:
        resolve_runtime_provider(requested="anthropic", target_model="claude-sonnet-4-5")
    message = str(excinfo.value)
    assert "No Anthropic credentials found" in message
    assert "Claude Code (subscription)" in message
    assert "model.provider" in message


def test_refusal_stays_plain_without_a_serving_plugin(empty_anthropic_home, monkeypatch):
    import providers
    from hermes_cli.auth import AuthError
    from hermes_cli.runtime_provider import resolve_runtime_provider

    monkeypatch.setattr(providers, "list_providers", list)
    with pytest.raises(AuthError) as excinfo:
        resolve_runtime_provider(requested="anthropic", target_model="claude-sonnet-4-5")
    message = str(excinfo.value)
    assert "No Anthropic credentials found" in message
    assert "Claude Code (subscription)" not in message
    assert "model.provider" not in message
