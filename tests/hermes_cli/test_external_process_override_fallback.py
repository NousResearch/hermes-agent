"""A pinned absolute ``process_command_env_vars`` override that stops resolving must fall back.

Field case (hermes-agent#164760): ``CLAUDE_SUBSCRIPTION_DIRECTSDK_COMMAND`` pointed at a
mise-installed Claude Code CLI. A distro migration moved the CLI (mise -> a per-account
dispatcher) and deleted the old path; every turn then failed with
``code="missing_external_process_cli"`` ("Could not find ... CLI command") although a working
``claude`` stayed on PATH. An override is executable authority while it resolves; a stale one
must not take the provider down while the profile's default command still runs.
"""

from __future__ import annotations

import pytest

from providers.base import ProviderProfile

_OVERRIDE_VAR = "HERMES_CLAUDE_OVERRIDE_ACP_COMMAND"
_SLUG = "claude-cli-acp-override-test"


@pytest.fixture(autouse=True)
def _override_provider(request):
    """Registered for each test and removed from every registry mirror afterwards, so no other module's
    tests see a provider they never registered."""
    import hermes_cli.auth
    import providers
    from hermes_cli import auth_plugin_providers

    providers.register_provider(ProviderProfile(
        name=_SLUG, display_name="Claude CLI override (test)", base_url=f"process://{_SLUG}",
        auth_type="external_process", process_command="claude", process_command_env_vars=(_OVERRIDE_VAR,)))

    def _unregister():
        providers._REGISTRY.pop(_SLUG, None)
        providers._SOURCES.pop(_SLUG, None)
        providers._PROVIDER_LIST_CACHE = None
        hermes_cli.auth.PROVIDER_REGISTRY.pop(_SLUG, None)
        auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(_SLUG)

    request.addfinalizer(_unregister)


def _install(directory) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    exe = directory / "claude"
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(0o755)
    return str(exe)


def _hermetic_home(tmp_path, monkeypatch) -> None:
    """A fresh HOME with no install prefixes, and a PATH with no ``claude``."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
    # The Anthropic adapter's system-prefix probe is host state: pin it so only known dirs answer.
    import agent.anthropic_adapter as adapter

    monkeypatch.setattr(adapter, "find_claude_code_cli", lambda command=None: None)


@pytest.fixture
def default_claude(tmp_path, monkeypatch):
    """The profile default resolves in ``~/.local/bin`` while PATH carries no install prefix."""
    _hermetic_home(tmp_path, monkeypatch)
    monkeypatch.delenv(_OVERRIDE_VAR, raising=False)
    return _install(tmp_path / ".local" / "bin")


@pytest.mark.platforms("posix")  # HOME-relative prefixes and the exec bit are the POSIX layout
def test_a_stale_override_falls_back_to_the_profile_command(default_claude, tmp_path, monkeypatch):
    from hermes_cli.auth import get_external_process_provider_status, resolve_external_process_provider_credentials

    monkeypatch.setenv(_OVERRIDE_VAR, str(tmp_path / "moved-away" / "claude"))

    creds = resolve_external_process_provider_credentials(_SLUG)
    assert creds["command"] == default_claude
    status = get_external_process_provider_status(_SLUG)
    assert (status["configured"], status["resolved_command"]) == (True, default_claude)


@pytest.mark.platforms("posix")
def test_a_resolving_override_still_wins(default_claude, tmp_path, monkeypatch):
    from hermes_cli.auth import resolve_external_process_provider_credentials

    override = _install(tmp_path / "custom-bin")
    monkeypatch.setenv(_OVERRIDE_VAR, override)
    assert resolve_external_process_provider_credentials(_SLUG)["command"] == override


@pytest.mark.platforms("posix")
def test_no_resolvable_command_still_raises(tmp_path, monkeypatch):
    from hermes_cli.auth import resolve_external_process_provider_credentials
    from hermes_cli.auth_constants import AuthError

    _hermetic_home(tmp_path, monkeypatch)
    stale = str(tmp_path / "gone" / "claude")
    monkeypatch.setenv(_OVERRIDE_VAR, stale)

    with pytest.raises(AuthError) as excinfo:
        resolve_external_process_provider_credentials(_SLUG)
    assert excinfo.value.code == "missing_external_process_cli"
    assert stale in str(excinfo.value)
