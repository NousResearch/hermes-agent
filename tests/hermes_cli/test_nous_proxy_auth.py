"""Nous proxy authentication regressions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli.proxy.adapters.nous_portal import NousPortalAdapter


def test_nous_proxy_uses_global_auth_when_profile_has_no_nous_state(tmp_path, monkeypatch):
    """Regression for #98098: proxy readiness follows profile/global auth fallback."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    global_home = tmp_path / ".hermes"
    profile_home = global_home / "profiles" / "proxy-worker"
    profile_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    (profile_home / "auth.json").write_text(json.dumps({"version": 1, "providers": {}}))
    (global_home / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": {
            "nous": {"access_token": "global-access", "refresh_token": "global-refresh"},
        },
    }))

    assert NousPortalAdapter().is_authenticated()


def test_nous_proxy_prefers_profile_auth_over_global_fallback(tmp_path, monkeypatch):
    """A profile's Nous state continues to shadow the global fallback."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    global_home = tmp_path / ".hermes"
    profile_home = global_home / "profiles" / "proxy-worker"
    profile_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    (profile_home / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": {
            "nous": {"access_token": "profile-access", "refresh_token": "profile-refresh"},
        },
    }))
    (global_home / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": {
            "nous": {"access_token": "global-access", "refresh_token": "global-refresh"},
        },
    }))

    assert NousPortalAdapter()._read_state()[0]["access_token"] == "profile-access"


def test_quarantine_of_a_borrowed_grant_lands_in_the_root_store(tmp_path, monkeypatch):
    """A terminal refresh failure on the borrowed root grant is written back to the root store; a
    copy in the profile store would shadow the root's next login for this profile."""
    from hermes_cli.auth import AuthError
    from hermes_cli.proxy.adapters import nous_portal

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    global_home = tmp_path / ".hermes"
    profile_home = global_home / "profiles" / "proxy-worker"
    profile_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    (profile_home / "auth.json").write_text(json.dumps({"version": 1, "providers": {}}))
    (global_home / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": {"nous": {"access_token": "global-access", "refresh_token": "global-refresh"}},
    }))
    dead = AuthError("refresh token reused", provider="nous", code="refresh_token_reused", relogin_required=True)

    def _refresh(**_kw):
        raise dead

    monkeypatch.setattr(nous_portal, "resolve_nous_runtime_credentials", _refresh)
    monkeypatch.setattr(nous_portal, "_is_terminal_nous_refresh_error", lambda exc: exc is dead)
    monkeypatch.setattr(nous_portal, "_write_shared_nous_state", lambda *a, **k: None)

    with pytest.raises(RuntimeError):
        NousPortalAdapter().get_credential()

    assert "nous" not in json.loads((profile_home / "auth.json").read_text()).get("providers", {})
    assert not json.loads((global_home / "auth.json").read_text())["providers"]["nous"].get("refresh_token")
