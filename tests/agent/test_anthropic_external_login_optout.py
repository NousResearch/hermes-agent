"""``auth.adopt_external_logins: false`` keeps Hermes off the Claude Code login (#113023).

Claude Code's OAuth refresh token is single-use: once Hermes borrows and refreshes it, Hermes and
Claude Code hold one token family and whichever refreshes first logs the other out. With the opt-out
set, Hermes must neither read nor refresh ``~/.claude/.credentials.json``, must drop the pool row an
earlier adopting process persisted, and must say so in ``hermes auth list``.
"""
from __future__ import annotations

import io
import json
import time
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest import mock

import urllib.request

from agent import anthropic_credentials as ac
from agent import credential_sources
from agent.credential_pool import load_pool
from hermes_cli.auth_commands import auth_list_command


def _write_config(hermes_home, adopt):
    body = "model:\n  provider: anthropic\n  model: claude-sonnet-4-5\n"
    if adopt is not None:
        body += f"auth:\n  adopt_external_logins: {'true' if adopt else 'false'}\n# arm {adopt}\n"
    (hermes_home / "config.yaml").write_text(body)


def test_opt_out_never_reads_or_refreshes_claude_code_login(tmp_path, monkeypatch):
    hermes_home, claude_dir = tmp_path / "hermes", tmp_path / "claude"
    hermes_home.mkdir()
    claude_dir.mkdir()
    (hermes_home / ".env").write_text("")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_dir))
    monkeypatch.setattr(credential_sources, "_notice_logged", False, raising=False)
    cred_file = claude_dir / ".credentials.json"
    cred_file.write_text(json.dumps({"claudeAiOauth": {
        "accessToken": "sk-ant-oat01-expired", "refreshToken": "sk-ant-ort01-cc",
        "expiresAt": int(time.time() * 1000) - 3_600_000, "scopes": ["user:inference"]}}))
    original_bytes = cred_file.read_bytes()

    posts: list = []

    def fake_urlopen(req, timeout=None):
        if "oauth/token" in req.full_url:  # the Anthropic token endpoint; other seeders probe other hosts
            posts.append(req.full_url)
        body = json.dumps({"access_token": "sk-ant-oat01-fresh", "refresh_token": "sk-ant-ort01-fresh",
                           "expires_in": 3600}).encode()
        resp = mock.MagicMock()
        resp.read.return_value = body
        resp.__enter__.return_value = resp
        return resp

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    # Arm A (default): today's behaviour — the borrowed login is seeded into the pool.
    _write_config(hermes_home, adopt=None)
    assert [e.source for e in load_pool("anthropic").entries()] == ["claude_code"]

    # Arm B (opt-out): no read, no refresh POST, the persisted row is dropped, the status line explains why.
    _write_config(hermes_home, adopt=False)
    assert ac.resolve_anthropic_token() is None
    assert posts == []
    assert cred_file.read_bytes() == original_bytes
    assert [e.source for e in load_pool("anthropic").entries()] == []
    out = io.StringIO()
    with redirect_stdout(out):
        auth_list_command(SimpleNamespace(provider=None))
    assert credential_sources.EXTERNAL_LOGINS_NOT_ADOPTED_NOTICE in out.getvalue()

    # Arm A again: flipping back adopts (and refreshes) exactly as before.
    _write_config(hermes_home, adopt=True)
    assert ac.resolve_anthropic_token() == "sk-ant-oat01-fresh"
    assert len(posts) == 1
    out = io.StringIO()
    with redirect_stdout(out):
        auth_list_command(SimpleNamespace(provider=None))
    assert credential_sources.EXTERNAL_LOGINS_NOT_ADOPTED_NOTICE not in out.getvalue()


def test_provider_serving_the_claude_code_login_keeps_builtin_anthropic_off_it(tmp_path, monkeypatch):
    """A Claude Code subscription plugin owns that login: the built-in provider must not show it as
    signed in or bill through it, and goes back to borrowing once the plugin is gone."""
    import providers
    from providers.base import ProviderProfile

    hermes_home, claude_dir = tmp_path / "hermes", tmp_path / "claude"
    hermes_home.mkdir()
    claude_dir.mkdir()
    (hermes_home / ".env").write_text("")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_dir))
    (claude_dir / ".credentials.json").write_text(json.dumps({"claudeAiOauth": {
        "accessToken": "sk-ant-oat01-cc", "refreshToken": "sk-ant-ort01-cc",
        "expiresAt": int(time.time() * 1000) + 3_600_000, "scopes": ["user:inference"]}}))
    _write_config(hermes_home, adopt=None)
    retained = load_pool("anthropic")  # a running chat's pool, loaded before the plugin was enabled
    assert [e.source for e in retained.entries()] == ["claude_code"]

    plugin = ProviderProfile(name="cc-sub", display_name="Claude Code (subscription)",
                             serves_cli_logins=("claude_code",))
    monkeypatch.setattr(providers, "list_providers", lambda: [plugin])
    monkeypatch.setattr(providers, "provider_source", lambda name: "global")  # another profile's registration
    assert ac.resolve_anthropic_token() == "sk-ant-oat01-cc"
    monkeypatch.setattr(providers, "provider_source", lambda name: "user")  # this profile's own plugin
    assert retained.select() is None
    assert retained._refresh_entry(retained.entries()[0], force=True) is None
    assert ac.resolve_anthropic_token() is None
    assert [e.source for e in load_pool("anthropic").entries()] == []
    out = io.StringIO()
    with redirect_stdout(out):
        auth_list_command(SimpleNamespace(provider=None))
    assert "used by Claude Code (subscription)" in out.getvalue()

    monkeypatch.setattr(providers, "list_providers", list)
    assert ac.resolve_anthropic_token() == "sk-ant-oat01-cc"


def test_missing_credentials_refusal_names_the_plugin_serving_the_claude_code_login(tmp_path, monkeypatch):
    """A profile left on the built-in ``anthropic`` provider after a plugin took over the Claude Code
    login is told which plugin serves it and the profile-pinned config key that switches to it (#170616)."""
    import pytest
    import providers
    from providers.base import ProviderProfile
    from hermes_cli.auth import AuthError
    from hermes_cli.runtime_provider import _anthropic_token_or_raise

    root = tmp_path / ".hermes"
    hermes_home = root / "profiles" / "engineer"
    hermes_home.mkdir(parents=True)
    claude_dir = tmp_path / "claude"
    claude_dir.mkdir()
    (hermes_home / ".env").write_text("")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_dir))
    for var in ("ANTHROPIC_TOKEN", "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    _write_config(hermes_home, adopt=None)

    # No plugin serves the login: the refusal keeps the API-key remedies only.
    with pytest.raises(AuthError) as excinfo:
        _anthropic_token_or_raise()
    assert str(excinfo.value).startswith("No Anthropic credentials found")
    assert "model.provider" not in str(excinfo.value)

    # A plugin serves the Claude Code login: the built-in provider stops borrowing it, and the
    # refusal names the plugin and the switch instead of only offering API-key remedies.
    plugin = ProviderProfile(name="cc-sub", display_name="Claude Code (subscription)",
                             serves_cli_logins=("claude_code",))
    monkeypatch.setattr(providers, "list_providers", lambda: [plugin])
    monkeypatch.setattr(providers, "provider_source", lambda name: "user")
    with pytest.raises(AuthError) as excinfo:
        _anthropic_token_or_raise()
    message = str(excinfo.value)
    assert "No Anthropic credentials found" in message
    assert "'Claude Code (subscription)' serves it" in message
    assert "hermes -p engineer config set model.provider cc-sub" in message


def test_missing_credentials_refusal_respects_disabled_serving_provider(tmp_path, monkeypatch):
    """A serving plugin whose provider is switched off in config is named as disabled, with the setting
    and the enable step: the bare switch would be refused by the resolver's disabled-provider guard."""
    import pytest
    import providers
    from providers.base import ProviderProfile
    from hermes_cli.auth import AuthError
    from hermes_cli.runtime_provider import _anthropic_token_or_raise, _raise_if_provider_disabled

    root = tmp_path / ".hermes"
    hermes_home = root / "profiles" / "engineer"
    hermes_home.mkdir(parents=True)
    claude_dir = tmp_path / "claude"
    claude_dir.mkdir()
    (hermes_home / ".env").write_text("")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_dir))
    for var in ("ANTHROPIC_TOKEN", "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    plugin = ProviderProfile(name="cc-sub", display_name="Claude Code (subscription)",
                             serves_cli_logins=("claude_code",))
    monkeypatch.setattr(providers, "list_providers", lambda: [plugin])
    monkeypatch.setattr(providers, "provider_source", lambda name: "user")

    def write_profile(providers_yaml: str) -> None:
        (hermes_home / "config.yaml").write_text(
            "model:\n  provider: anthropic\n  model: claude-sonnet-4-5\n" + providers_yaml)

    # Enabled control (with a disabled sibling that must not affect this provider): bare switch,
    # and the resolver guard accepts the named provider.
    write_profile("providers:\n  cc-sub:\n    enabled: true\n  other:\n    enabled: false\n")
    _raise_if_provider_disabled("cc-sub")
    with pytest.raises(AuthError) as excinfo:
        _anthropic_token_or_raise()
    message = str(excinfo.value)
    assert "hermes -p engineer config set model.provider cc-sub" in message
    assert "disabled in config" not in message

    # Serving provider explicitly disabled: the refusal names the setting and the enable step, and
    # the same guard refuses the bare switch under this config.
    write_profile("providers:\n  cc-sub:\n    enabled: false\n")
    with pytest.raises(ValueError, match="providers.cc-sub.enabled: false"):
        _raise_if_provider_disabled("cc-sub")
    with pytest.raises(AuthError) as excinfo:
        _anthropic_token_or_raise()
    message = str(excinfo.value)
    assert "No Anthropic credentials found" in message
    assert "'Claude Code (subscription)' serves it" in message
    assert "disabled in config (providers.cc-sub.enabled: false)" in message
    assert "hermes -p engineer config set providers.cc-sub.enabled true" in message
    assert "hermes -p engineer config set model.provider cc-sub" in message
    assert "choose another provider" in message

    # Quoted YAML false is the same disablement (string form handled by the shared predicate).
    write_profile('providers:\n  cc-sub:\n    enabled: "false"\n')
    with pytest.raises(AuthError) as excinfo:
        _anthropic_token_or_raise()
    assert "disabled in config (providers.cc-sub.enabled: false)" in str(excinfo.value)
