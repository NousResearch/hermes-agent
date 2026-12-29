"""``hermes auth remove`` holds across the default profile and named profiles.

A named profile reads the default profile's credentials when it has none of its own. A removal in
the named profile must also cover what it reads that way, and a login another tool keeps for the
whole computer (Claude Code, GitHub CLI, Qwen CLI) that was removed in the default profile stays
removed in named profiles. A profile's own key is never blocked by the default profile's removal.
Related: #90585, #96804.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture()
def homes(tmp_path, monkeypatch):
    """Default profile at ``tmp_path/.hermes`` and the active named profile ``coder`` under it."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    profile = root / "profiles" / "coder"
    profile.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(profile))
    for name in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN",
                 "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    return SimpleNamespace(root=root, profile=profile)


def _store(path: Path, *, pool=None, providers=None, removed=None) -> None:
    payload = {"version": 1, "providers": providers or {}, "credential_pool": pool or {}}
    if removed is not None:
        payload["suppressed_sources"] = removed
    (path / "auth.json").write_text(json.dumps(payload))


def _row(row_id: str, source: str, **extra) -> dict:
    return {"id": row_id, "label": row_id, "auth_type": "api_key", "priority": 0, "source": source,
            "access_token": f"tok-TEST-{row_id}", **extra}


def _pool_ids(provider: str) -> list[str]:
    from agent.credential_pool import load_pool
    return [entry.id for entry in load_pool(provider).entries()]


def test_a_key_removed_in_a_named_profile_is_not_read_from_the_default_profile_again(homes):
    from hermes_cli.auth import read_credential_pool
    from hermes_cli.auth_commands import auth_remove_command

    _store(homes.root, pool={"openrouter": [_row("r1", "env:OPENROUTER_API_KEY")]})
    _store(homes.profile)
    assert _pool_ids("openrouter") == ["r1"]

    auth_remove_command(SimpleNamespace(provider="openrouter", target="1"))

    assert _pool_ids("openrouter") == []
    assert read_credential_pool("openrouter") == []
    assert not read_credential_pool().get("openrouter")


def test_only_the_removed_source_is_dropped_from_what_a_profile_borrows(homes):
    from hermes_cli.auth import read_credential_pool

    _store(homes.root, pool={"openrouter": [_row("r1", "env:OPENROUTER_API_KEY"), _row("m1", "manual")],
                             "deepseek": [_row("d1", "env:DEEPSEEK_API_KEY")]})
    _store(homes.profile, removed={"openrouter": ["env:OPENROUTER_API_KEY"]})

    assert [row["id"] for row in read_credential_pool("openrouter")] == ["m1"]
    merged = read_credential_pool()
    assert [row["id"] for row in merged["openrouter"]] == ["m1"]
    assert [row["id"] for row in merged["deepseek"]] == ["d1"]


@pytest.mark.parametrize("provider, source", [
    ("nous", "device_code"), ("xai-oauth", "device_code"), ("openai-codex", "device_code"),
    ("minimax-oauth", "oauth")])
def test_a_login_removed_in_a_named_profile_is_not_borrowed_from_the_default_profile(homes, provider, source):
    from hermes_cli.auth import get_provider_auth_state

    state = {"access_token": "tok-TEST", "refresh_token": "tok-TEST-r",
             "tokens": {"access_token": "tok-TEST", "refresh_token": "tok-TEST-r"}}
    _store(homes.root, providers={provider: state},
           pool={provider: [_row("d1", source, auth_type="oauth", refresh_token="tok-TEST-r")]})
    _store(homes.profile)
    assert get_provider_auth_state(provider) is not None  # borrowed until it is removed here

    _store(homes.profile, removed={provider: [source]})

    assert get_provider_auth_state(provider) is None
    assert _pool_ids(provider) == []


def test_removing_a_key_leaves_a_borrowed_login_of_the_same_provider_alone(homes):
    from hermes_cli.auth import get_provider_auth_state

    _store(homes.root, providers={"nous": {"access_token": "tok-TEST", "refresh_token": "tok-TEST-r"}})
    _store(homes.profile, removed={"nous": ["env:NOUS_API_KEY"]})

    assert get_provider_auth_state("nous")["access_token"] == "tok-TEST"


@pytest.mark.parametrize("provider, other_login_source", [("nous", "oauth"), ("minimax-oauth", "device_code")])
def test_a_marker_for_another_kind_of_login_does_not_stop_the_borrowed_one(homes, provider, other_login_source):
    from hermes_cli.auth import get_provider_auth_state

    _store(homes.root, providers={provider: {"access_token": "tok-TEST"}})
    _store(homes.profile, removed={provider: [other_login_source]})

    assert get_provider_auth_state(provider)["access_token"] == "tok-TEST"


def test_a_default_profile_row_with_an_unusable_source_does_not_break_a_named_profiles_reads(homes):
    from hermes_cli.auth import read_credential_pool

    odd = _row("odd", "manual")
    odd["source"] = ["manual"]
    _store(homes.root, pool={"openrouter": [odd]})
    _store(homes.profile, removed={"openrouter": ["env:OPENROUTER_API_KEY"]})

    assert [row["id"] for row in read_credential_pool("openrouter")] == ["odd"]
    assert [row["id"] for row in read_credential_pool()["openrouter"]] == ["odd"]


_XAI_PAIR = {"access_token": "tok-TEST-xai", "refresh_token": "tok-TEST-xai-r"}
_XAI_ROOT_LAYOUTS = {
    "state": {"providers": {"xai-oauth": {"tokens": _XAI_PAIR}}},
    "pool": {"pool": {"xai-oauth": [_row("x1", "device_code", auth_type="oauth", **_XAI_PAIR)]}},
}


@pytest.mark.parametrize("layout", sorted(_XAI_ROOT_LAYOUTS))
def test_xai_runtime_does_not_use_a_login_the_named_profile_removed(homes, layout):
    from hermes_cli.auth import AuthError, resolve_xai_oauth_runtime_credentials

    _store(homes.root, **_XAI_ROOT_LAYOUTS[layout])
    _store(homes.profile)
    borrowed = resolve_xai_oauth_runtime_credentials(refresh_if_expiring=False)
    assert borrowed["api_key"] == "tok-TEST-xai"  # read through until it is removed here

    _store(homes.profile, removed={"xai-oauth": ["device_code"]})

    with pytest.raises(AuthError):
        resolve_xai_oauth_runtime_credentials(refresh_if_expiring=False)


def test_xai_runtime_still_borrows_a_default_profile_row_of_a_source_the_profile_kept(homes):
    from hermes_cli.auth import resolve_xai_oauth_runtime_credentials

    _store(homes.root, pool={"xai-oauth": [
        _row("x1", "device_code", auth_type="oauth", access_token="tok-TEST-gone", refresh_token="tok-TEST-r"),
        _row("x2", "manual:device_code", auth_type="oauth", **_XAI_PAIR)]})
    _store(homes.profile, removed={"xai-oauth": ["device_code"]})

    assert resolve_xai_oauth_runtime_credentials(refresh_if_expiring=False)["api_key"] == "tok-TEST-xai"


def test_a_profile_keeps_its_own_login_next_to_an_old_marker(homes):
    from hermes_cli.auth import get_provider_auth_state

    _store(homes.root, providers={"nous": {"access_token": "tok-TEST-root"}})
    _store(homes.profile, providers={"nous": {"access_token": "tok-TEST-own"}},
           removed={"nous": ["device_code"]})

    assert get_provider_auth_state("nous")["access_token"] == "tok-TEST-own"


@pytest.mark.parametrize("provider, source", [
    ("anthropic", "claude_code"), ("qwen-oauth", "qwen-cli"), ("copilot", "gh_cli")])
def test_a_machine_wide_login_removed_in_the_default_profile_stays_removed_in_named_profiles(
        homes, provider, source):
    from hermes_cli.auth import is_source_suppressed, suppressed_credential_sources

    _store(homes.root, removed={provider: [source]})
    _store(homes.profile)

    assert is_source_suppressed(provider, source) is True
    assert suppressed_credential_sources(provider) == frozenset({source})
    assert is_source_suppressed(provider, "manual") is False


def test_claude_code_login_removed_in_the_default_profile_is_not_seeded_in_a_named_profile(homes, monkeypatch):
    import agent.anthropic_credentials as creds_mod

    monkeypatch.setattr(creds_mod, "read_claude_code_credentials", lambda: {
        "accessToken": "tok-TEST-claude", "refreshToken": "tok-TEST-r", "expiresAt": 0})
    monkeypatch.setattr(creds_mod, "read_hermes_oauth_credentials", lambda: None)
    _store(homes.root)
    _store(homes.profile, providers={"anthropic": {}})
    (homes.profile / "config.yaml").write_text("model:\n  provider: anthropic\n")
    from agent.credential_pool import load_pool
    assert [entry.source for entry in load_pool("anthropic").entries()] == ["claude_code"]

    _store(homes.profile, providers={"anthropic": {}})  # drop the seeded row again
    _store(homes.root, removed={"anthropic": ["claude_code"]})

    assert load_pool("anthropic").entries() == []


def test_a_profiles_own_key_keeps_working_after_the_default_profile_removed_that_key(homes):
    from agent.credential_pool import load_pool
    from hermes_cli.auth import is_source_suppressed

    _store(homes.root, removed={"openrouter": ["env:OPENROUTER_API_KEY"]})
    _store(homes.profile)
    (homes.profile / ".env").write_text("OPENROUTER_API_KEY=tok-TEST-own\n")

    assert is_source_suppressed("openrouter", "env:OPENROUTER_API_KEY") is False
    assert [entry.source for entry in load_pool("openrouter").entries()] == ["env:OPENROUTER_API_KEY"]


def test_auth_add_in_a_named_profile_names_the_login_the_default_profile_still_holds_back(homes, capsys):
    from hermes_cli.auth import is_source_suppressed
    from hermes_cli.auth_commands import auth_add_command

    _store(homes.root, removed={"anthropic": ["claude_code"]})
    _store(homes.profile, removed={"anthropic": ["hermes_pkce"]})

    auth_add_command(SimpleNamespace(
        provider="anthropic", auth_type="api-key", api_key="tok-TEST-added", label="work"))

    out = capsys.readouterr().out
    assert "claude_code stays removed for anthropic" in out
    assert "hermes -p default auth add anthropic" in out
    assert "hermes_pkce stays removed" not in out
    assert is_source_suppressed("anthropic", "hermes_pkce") is False
    assert is_source_suppressed("anthropic", "claude_code") is True


def test_auth_add_in_the_default_profile_lifts_its_own_marker_without_a_note(homes, monkeypatch, capsys):
    import hermes_constants
    from hermes_cli.auth import is_source_suppressed
    from hermes_cli.auth_commands import auth_add_command

    # The active home is the default profile: there is no second store to read.
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda: homes.profile)
    _store(homes.profile, removed={"anthropic": ["claude_code"]})

    auth_add_command(SimpleNamespace(
        provider="anthropic", auth_type="api-key", api_key="tok-TEST-added", label="work"))

    assert "stays removed" not in capsys.readouterr().out
    assert is_source_suppressed("anthropic", "claude_code") is False
