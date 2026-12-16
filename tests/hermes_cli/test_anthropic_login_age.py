"""Anthropic OAuth logins record when they signed in, keep it across refreshes, and report age (#146091).

Anthropic ends a subscription login's refresh grant a few weeks after sign-in without publishing the
lifetime, so the surfaces can only report the age Hermes recorded. These tests drive the real pool
persistence, the real refresh commit into ``.anthropic_oauth.json``, and the real
``hermes auth status anthropic`` rendering.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from agent import anthropic_credentials as ac
from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool
from hermes_cli import anthropic_login_age, auth_commands

STAMP = "2026-11-19T08:00:00+00:00"


def _days_ago(days: float) -> str:
    return (datetime.now(UTC) - timedelta(days=days)).isoformat()


def _home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _write_pool(home, *rows) -> None:
    (home / "auth.json").write_text(
        json.dumps({"version": 1, "credential_pool": {"anthropic": list(rows)}}), encoding="utf-8")


def _row(**overrides) -> dict:
    row = {
        "id": "a1b2c3", "label": "anthropic-oauth-1", "auth_type": "oauth", "source": "manual:hermes_pkce",
        "priority": 0, "access_token": "sk-ant-oat01-test", "refresh_token": "rt-test",
        "base_url": "https://api.anthropic.com",
    }
    row.update(overrides)
    return row


def test_status_reports_the_recorded_age_and_names_the_remedy_past_the_threshold(tmp_path, monkeypatch):
    home = _home(tmp_path, monkeypatch)
    _write_pool(home, _row(login_obtained_at=_days_ago(22)))

    lines = anthropic_login_age.login_age_lines({"auth": {"oauth_warn_after_days": 21}})

    assert lines[0].startswith("22 days old (signed in ")
    assert any("hermes auth add anthropic --type oauth" in line for line in lines[1:])


def test_a_login_without_a_recorded_time_reads_as_unknown_and_never_warms_an_estimate(tmp_path, monkeypatch):
    home = _home(tmp_path, monkeypatch)
    _write_pool(home, _row())  # a row written before the field existed

    lines = anthropic_login_age.login_age_lines()
    assert len(lines) == 1
    assert lines[0].startswith("unknown age")
    assert not any("renew" in line for line in lines)
    # The gateway's due pass keys off ``oldest_login``: with no recorded time there is nothing to age.
    assert anthropic_login_age.oldest_login() is None


def test_a_sign_in_time_survives_a_pool_round_trip(tmp_path, monkeypatch):
    """Persistence is what makes the age readable in a later process; the row keeps its sign-in time."""
    entry = PooledCredential.from_dict("anthropic", _row(login_obtained_at=STAMP))
    assert entry.login_obtained_at == STAMP
    assert PooledCredential.from_dict("anthropic", entry.to_dict()).login_obtained_at == STAMP


def test_a_refresh_rotates_the_tokens_and_keeps_the_sign_in_time(tmp_path, monkeypatch):
    home = _home(tmp_path, monkeypatch)
    (home / "config.yaml").write_text("model:\n  provider: anthropic\n", encoding="utf-8")
    (home / ".anthropic_oauth.json").write_text(json.dumps({
        "accessToken": "sk-ant-oat01-old", "refreshToken": "rt-old",
        "expiresAt": int(time.time() * 1000) + 3_600_000, "loginObtainedAt": STAMP}), encoding="utf-8")
    monkeypatch.setattr(ac, "refresh_anthropic_oauth_pure", lambda refresh_token, use_json=False: {
        "access_token": "sk-ant-oat01-rotated", "refresh_token": "rt-rotated",
        "expires_at_ms": int(time.time() * 1000) + 3_600_000})
    pool = load_pool("anthropic")
    entry = next(e for e in pool.entries() if e.source == "hermes_pkce")
    assert entry.login_obtained_at == STAMP, "the seeded row reads the sign-in time from the singleton"

    updated = pool._refresh_anthropic(entry)

    assert updated.access_token == "sk-ant-oat01-rotated"
    assert updated.login_obtained_at == STAMP, "a refresh rotates the pair, not the login"
    singleton = json.loads((home / ".anthropic_oauth.json").read_text(encoding="utf-8"))
    assert singleton["loginObtainedAt"] == STAMP, "the seeded copy must not lose the sign-in time"
    # And the next load re-seeds the dotted row from that file.
    assert next(e for e in load_pool("anthropic").entries() if e.source == "hermes_pkce").login_obtained_at == STAMP


def test_a_refresh_never_invents_a_sign_in_time_for_a_legacy_row(tmp_path, monkeypatch):
    home = _home(tmp_path, monkeypatch)
    (home / "config.yaml").write_text("model:\n  provider: anthropic\n", encoding="utf-8")
    (home / ".anthropic_oauth.json").write_text(json.dumps({
        "accessToken": "sk-ant-oat01-old", "refreshToken": "rt-old",
        "expiresAt": int(time.time() * 1000) + 3_600_000}), encoding="utf-8")
    monkeypatch.setattr(ac, "refresh_anthropic_oauth_pure", lambda refresh_token, use_json=False: {
        "access_token": "sk-ant-oat01-rotated", "refresh_token": "rt-rotated",
        "expires_at_ms": int(time.time() * 1000) + 3_600_000})
    pool = load_pool("anthropic")
    entry = next(e for e in pool.entries() if e.source == "hermes_pkce")
    assert entry.login_obtained_at is None

    updated = pool._refresh_anthropic(entry)

    assert updated.login_obtained_at is None
    singleton = json.loads((home / ".anthropic_oauth.json").read_text(encoding="utf-8"))
    assert "loginObtainedAt" not in singleton


def test_a_new_oauth_login_stamps_when_it_happened(tmp_path, monkeypatch):
    """``hermes auth add anthropic --type oauth`` dates the new entry; the report reads it back."""

    class _Pool:
        def __init__(self):
            self.rows = []

        def entries(self):
            return list(self.rows)

        def add_entry(self, entry):
            self.rows.append(entry)
            return entry

    spec = auth_commands._OAUTH_ADD_SPECS["anthropic"]
    monkeypatch.setitem(auth_commands._OAUTH_ADD_SPECS, "anthropic", replace(
        spec, login=lambda args: {"access_token": "sk-ant-oat01-new", "refresh_token": "rt-new", "expires_at_ms": 1}))
    pool = _Pool()

    entry = auth_commands._add_credential(SimpleNamespace(label=None), "anthropic", pool, AUTH_TYPE_OAUTH)

    stamp = datetime.fromisoformat(entry.login_obtained_at)
    assert abs((datetime.now(UTC) - stamp).total_seconds()) < 60
    assert pool.rows[0].login_obtained_at == entry.login_obtained_at


def test_auth_status_prints_the_age_and_the_unknown_fallback(tmp_path, monkeypatch, capsys):
    home = _home(tmp_path, monkeypatch)
    _write_pool(home, _row(login_obtained_at=_days_ago(22)))
    monkeypatch.setattr(auth_commands, "dispatch_plugin_auth", lambda *_a, **_k: False)
    monkeypatch.setattr(auth_commands, "_moved_auth_hint", lambda *_a: None)
    monkeypatch.setattr(auth_commands, "_print_oauth_heal_notices", lambda: None)
    monkeypatch.setattr(auth_commands.auth_mod, "get_auth_status",
                        lambda provider: {"logged_in": True, "provider": provider})

    auth_commands.auth_status_command(SimpleNamespace(provider="anthropic"))
    out = capsys.readouterr().out
    assert "oauth login: 22 days old" in out
    assert "hermes auth add anthropic --type oauth" in out

    _write_pool(home, _row())  # legacy row: no recorded sign-in time
    auth_commands.auth_status_command(SimpleNamespace(provider="anthropic"))
    out = capsys.readouterr().out
    assert "oauth login: unknown age" in out


def test_age_observation_only_counts_live_owned_logins_and_leaves_the_store_untouched(tmp_path, monkeypatch):
    home = _home(tmp_path, monkeypatch)
    _write_pool(home,
                _row(id="inactive", last_status="dead", login_obtained_at=_days_ago(31)),
                _row(id="external", source="env:hermes_pkce", login_obtained_at=_days_ago(28)),
                _row(id="current", login_obtained_at=_days_ago(3)))
    original = (home / "auth.json").read_bytes()

    lines = anthropic_login_age.login_age_lines()

    assert len(lines) == 1
    assert lines[0].startswith("3 days old")
    assert (home / "auth.json").read_bytes() == original


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_invalid_numeric_threshold_uses_default(value):
    assert anthropic_login_age.warn_after_days({"auth": {"oauth_warn_after_days": value}}) == 21


def test_login_age_uses_the_current_singleton_without_seeding_the_pool(tmp_path, monkeypatch):
    home = _home(tmp_path, monkeypatch)
    (home / "config.yaml").write_text("model:\n  provider: anthropic\n", encoding="utf-8")
    singleton = home / ".anthropic_oauth.json"
    singleton.write_text(json.dumps({"accessToken": "sample", "loginObtainedAt": _days_ago(22)}), encoding="utf-8")

    assert anthropic_login_age.login_age_lines()[0].startswith("22 days old")
    assert not (home / "auth.json").exists()

    _write_pool(home, _row(source="hermes_pkce", login_obtained_at=_days_ago(30)))
    singleton.write_text("{}", encoding="utf-8")
    assert anthropic_login_age.login_age_lines() == []


def test_replacing_a_seeded_login_with_an_undated_one_clears_the_stale_age(tmp_path, monkeypatch):
    home = _home(tmp_path, monkeypatch)
    (home / "config.yaml").write_text("model:\n  provider: anthropic\n", encoding="utf-8")
    _write_pool(home, _row(source="hermes_pkce", login_obtained_at=STAMP))
    (home / ".anthropic_oauth.json").write_text(json.dumps({"accessToken": "replacement"}), encoding="utf-8")

    entry = next(e for e in load_pool("anthropic").entries() if e.source == "hermes_pkce")
    assert entry.login_obtained_at is None
    assert "login_obtained_at" not in entry.to_dict()


def test_age_hint_names_the_owning_profile(tmp_path, monkeypatch):
    import hermes_constants

    home = tmp_path / "profiles" / "example"
    home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda: tmp_path)
    _write_pool(home, _row(login_obtained_at=_days_ago(22)))
    command = "hermes -p example auth add anthropic --type oauth"
    assert command in anthropic_login_age.login_age_lines()[-1]
    login = anthropic_login_age.oldest_login()
    assert login is not None
    assert command in anthropic_login_age.notice_message(login)


def test_importing_an_existing_qwen_login_does_not_date_it_as_new(monkeypatch):
    spec = auth_commands._OAUTH_ADD_SPECS["qwen-oauth"]
    monkeypatch.setitem(auth_commands._OAUTH_ADD_SPECS, "qwen-oauth", replace(
        spec, login=lambda args: {"api_key": "sample"}))
    pool = SimpleNamespace(entries=list, add_entry=lambda entry: entry)
    entry = auth_commands._add_credential(SimpleNamespace(label=None), "qwen-oauth", pool, AUTH_TYPE_OAUTH)
    assert entry.login_obtained_at is None
