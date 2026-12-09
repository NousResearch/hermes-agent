"""A signed-out (DEAD) login of an external-process provider that was signed in again outside Hermes rejoins rotation.

The failure this guards: a daily cron job on a profile whose only Claude Code login had gone signed out kept failing
"Every login in this profile's ... credential pool is signed out" after the login was fixed with ``claude auth login``,
until someone ran ``hermes auth reset`` by hand.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import agent.credential_pool_plugin as pool_plugin
from agent.credential_pool import AUTH_TYPE_OAUTH, STATUS_DEAD, CredentialPool, PooledCredential

PROVIDER = "fake-cli-provider"


def _dead_row(eid: str) -> PooledCredential:
    return PooledCredential(provider=PROVIDER, id=eid, label=eid, auth_type=AUTH_TYPE_OAUTH, priority=0,
                            source="manual:claude_config_dir", access_token=f"claude-config-dir:/logins/{eid}",
                            base_url=f"process://{PROVIDER}", last_status=STATUS_DEAD, last_error_code=401)


@pytest.fixture(autouse=True)
def _fresh_throttle(monkeypatch):
    monkeypatch.setattr(pool_plugin, "_LAST_RECHECK", {})


def _with_profile(monkeypatch, recheck):
    profile = SimpleNamespace(recheck_signed_out=recheck, prepare_pool_entry=lambda entry, api_key: api_key)
    monkeypatch.setattr("providers.get_provider_profile", lambda name: profile if name == PROVIDER else None)
    return profile


def test_a_row_signed_in_again_rejoins_rotation(monkeypatch):
    pool = CredentialPool(PROVIDER, [_dead_row("main")])
    monkeypatch.setattr(pool, "_persist", lambda **kwargs: None)
    asked = []
    _with_profile(monkeypatch, lambda entry: asked.append(entry.id) or True)
    assert pool_plugin.revive_signed_back_in(pool, PROVIDER) is True
    assert asked == ["main"]
    assert pool.entries()[0].last_status != STATUS_DEAD


def test_a_row_still_signed_out_stays_out_and_is_not_rechecked_every_call(monkeypatch):
    pool = CredentialPool(PROVIDER, [_dead_row("main")])
    asked = []
    _with_profile(monkeypatch, lambda entry: asked.append(entry.id) and False)
    assert pool_plugin.revive_signed_back_in(pool, PROVIDER) is False
    assert pool_plugin.revive_signed_back_in(pool, PROVIDER) is False  # throttled: the check spawns the CLI
    assert asked == ["main"]
    assert pool.entries()[0].last_status == STATUS_DEAD


def test_a_failing_check_or_a_provider_without_the_hook_changes_nothing(monkeypatch):
    pool = CredentialPool(PROVIDER, [_dead_row("main")])

    def broken(entry):
        raise RuntimeError("claude not installed")

    _with_profile(monkeypatch, broken)
    assert pool_plugin.revive_signed_back_in(pool, PROVIDER) is False
    monkeypatch.setattr(pool_plugin, "_LAST_RECHECK", {})
    _with_profile(monkeypatch, None)
    assert pool_plugin.revive_signed_back_in(pool, PROVIDER) is False
    assert pool.entries()[0].last_status == STATUS_DEAD


def test_external_process_login_serves_the_revived_row_instead_of_refusing(monkeypatch):
    pool = CredentialPool(PROVIDER, [_dead_row("main")])
    monkeypatch.setattr(pool, "_persist", lambda **kwargs: None)
    monkeypatch.setattr("agent.credential_pool.load_pool", lambda provider: pool)
    monkeypatch.setattr("agent.auxiliary_unavailable.pool_cooldown_message", lambda provider: "")
    _with_profile(monkeypatch, lambda entry: True)
    picked = pool_plugin.external_process_login(PROVIDER, mode="select")
    assert picked is not None and picked.api_key == "claude-config-dir:/logins/main"
