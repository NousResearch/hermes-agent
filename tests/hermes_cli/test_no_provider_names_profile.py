"""A named profile with no provider says which profile and how to fix it (#88609).

Provider selection is per profile by design (#39398 reverted the root ``active_provider``
fallback); logins stay shared. So a bare profile under a working root fails with
``no_provider_configured`` even though ``get_auth_status`` reports the shared login. The error
must name the profile and its fix, on the CLI and in the gateway's chat reply, without the
profile ever adopting the root's selection.
"""

from __future__ import annotations

import json

import pytest

from gateway.config import Platform
from gateway.run_turn_runner import _resolution_failure_reply
from hermes_cli.auth import AuthError, get_active_provider, resolve_provider

FIX = ("Profile 'eve' has no model provider set. Provider selection is per profile: run "
       "`hermes -p eve model` or set model.provider in {home}/config.yaml.")


@pytest.fixture
def bare_profile_under_working_root(tmp_path, monkeypatch):
    """Root: an active provider with a pooled key. Profile 'eve': nothing of its own.

    Returns the expected fix sentence for this host's rendering of the profile home."""
    root = tmp_path / ".hermes"
    profile = root / "profiles" / "eve"
    profile.mkdir(parents=True)
    (root / "config.yaml").write_text("model:\n  provider: deepseek\n  default: m\n")
    (root / "auth.json").write_text(json.dumps({"version": 1, "active_provider": "deepseek", "credential_pool": {
        "deepseek": [{"id": "r1", "label": "root", "auth_type": "api_key", "priority": 0,
                      "source": "manual", "access_token": "sk-root"}]}}))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)  # Windows follows USERPROFILE, not HOME
    monkeypatch.setenv("HERMES_HOME", str(profile))
    monkeypatch.setattr("agent.bedrock_adapter.has_aws_credentials", lambda **_kw: False)
    from hermes_constants import display_hermes_home
    home = display_hermes_home()
    assert "eve" in home and "profiles" in home  # the profile's own home, as the host renders it
    return FIX.format(home=home)


def test_resolver_error_names_the_profile_and_keeps_selection_profile_scoped(bare_profile_under_working_root):
    fix = bare_profile_under_working_root
    assert get_active_provider() is None  # the root's selection is not inherited

    with pytest.raises(AuthError) as raised:
        resolve_provider("auto")

    assert raised.value.code == "no_provider_configured"
    assert str(raised.value) == fix
    # The messaging reply carries the same fix instead of the generic "use /login" line.
    reply, _reason, retryable = _resolution_failure_reply(_wrapped(raised.value), Platform.TELEGRAM)
    assert reply == f"⚠️ {fix}"
    assert retryable is False


def _wrapped(exc: AuthError) -> RuntimeError:
    """The gateway's channel resolver re-raises resolution failures wrapped in a RuntimeError."""
    try:
        raise RuntimeError("model resolution failed") from exc
    except RuntimeError as wrapped:
        return wrapped


def test_cli_first_run_guard_names_the_profile(bare_profile_under_working_root, capsys, monkeypatch):
    from hermes_cli import main as main_mod

    monkeypatch.setattr("hermes_cli.setup.is_interactive_stdin", lambda: False)
    with pytest.raises(SystemExit):
        main_mod._first_run_setup_guard(None)

    out = capsys.readouterr().out
    assert bare_profile_under_working_root in out
    assert "isn't configured yet" not in out  # the root works; only this profile lacks a choice


def test_agent_init_error_for_tui_and_desktop_names_the_profile(bare_profile_under_working_root, monkeypatch):
    """The TUI and Desktop show agent init's ProviderNotConfiguredError text (code provider_not_configured)."""
    from types import SimpleNamespace

    from agent.agent_init import _routed_client_kwargs
    from agent.auxiliary_unavailable import ProviderNotConfiguredError

    monkeypatch.setattr("agent.auxiliary_client.resolve_provider_client", lambda *a, **kw: (None, None))
    agent = SimpleNamespace(provider="auto", model="m", base_url=None, api_key=None,
                            _fallback_activated=False, _explicit_provider="")
    with pytest.raises(ProviderNotConfiguredError) as raised:
        _routed_client_kwargs(agent, None, 60)
    assert str(raised.value) == bare_profile_under_working_root
