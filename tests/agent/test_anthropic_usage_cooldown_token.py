"""Anthropic account-limits reads during account-level pool cooldowns.

An inference 429 marks the pooled OAuth row exhausted (`eligible_pool_entries` hides it), yet its
bearer still reads /api/oauth/usage. Live `hermes usage` fetches must keep reporting limits during
that cooldown instead of failing with "no credential is configured" for hours. Model-scoped
cooldowns, rotating strategies, custom routes and dead/foreign rows stay refused so cached or
ambient usage is never attributed to the wrong account.
"""

import argparse
import json
import time

from agent import account_usage
from agent.allowance import anthropic as allowance
from agent.credential_pool import PooledCredential
from hermes_cli.subcommands.usage import cmd_usage

TOKEN = "sk-ant-oat01-testtoken123"


def _entry(**overrides) -> PooledCredential:
    now = time.time()
    data = {
        "id": "row-1", "provider": "anthropic", "label": "claude",
        "auth_type": "oauth", "source": "hermes_pkce", "priority": 0,
        "access_token": TOKEN,
        "expires_at_ms": int((now + 3600) * 1000),
        "last_status": "exhausted", "last_error_code": 429,
        "last_status_at": now, "last_error_reset_at": now + 3600,
    }
    data.update(overrides)
    return PooledCredential.from_dict("anthropic", data)


def _patch_rows(monkeypatch, rows, *, strategy="fill_first"):
    monkeypatch.setattr(allowance, "anthropic_usage_rows", lambda: rows)
    monkeypatch.setattr("agent.credential_pool._load_config_safe", lambda: {})
    monkeypatch.setattr("hermes_cli.runtime_provider.anthropic_catalog_route", lambda m: {"base_url": "https://api.anthropic.com", "api_key": None})
    monkeypatch.setattr("hermes_cli.runtime_provider_custom.owned_config_url_credential", lambda *a, **k: (None,))
    monkeypatch.setattr("hermes_cli.auth_oauth_grants.anthropic_heal_pending", lambda: False)
    monkeypatch.setattr("agent.anthropic_credentials.entry_rotation_is_spent", lambda e: False)
    monkeypatch.setattr("agent.credential_pool.get_pool_strategy", lambda p: strategy)


def test_live_fetch_reads_usage_from_exhausted_pool_row(monkeypatch):
    row = _entry()
    _patch_rows(monkeypatch, [row])
    from agent.credential_pool_selection import eligible_pool_entries
    assert eligible_pool_entries([row]) == []  # precondition: inference pool hides this row

    seen = []
    def fake_payload(token):
        seen.append(token)
        return {"five_hour": {"utilization": 100.0, "resets_at": "2026-12-28T21:10:00+00:00"},
                "seven_day": {"utilization": 41.0, "resets_at": "2027-01-03T20:00:00+00:00"}}
    monkeypatch.setattr(account_usage, "_get_anthropic_usage_payload", fake_payload)

    snap = account_usage.fetch_account_usage("anthropic")
    assert snap is not None
    assert {w.label: w.used_percent for w in snap.windows} == {"Current session": 100.0, "Current week": 41.0}
    assert {w.label: w.reset_at.isoformat() for w in snap.windows} == {
        "Current session": "2026-12-28T21:10:00+00:00", "Current week": "2027-01-03T20:00:00+00:00"}
    assert seen == [TOKEN]


def test_hermes_usage_json_succeeds_during_cooldown(monkeypatch, capsys):
    _patch_rows(monkeypatch, [_entry()])
    monkeypatch.setattr(account_usage, "_get_anthropic_usage_payload",
                        lambda token: {"five_hour": {"utilization": 100.0}, "seven_day": {"utilization": 41.0}})
    code = cmd_usage(argparse.Namespace(provider="anthropic", json=True))
    doc = json.loads(capsys.readouterr().out)
    assert code == 0
    assert [(w["label"], w["used_percent"]) for w in doc["windows"]] == [("Current session", 100.0), ("Current week", 41.0)]


def test_refuses_model_cooldown_rotating_dead_or_foreign_rows(monkeypatch):
    _patch_rows(monkeypatch, [_entry(model_cooldowns={"claude-opus-5-6": time.time() + 600})])
    assert allowance.anthropic_usage_token(refresh=True) is None

    _patch_rows(monkeypatch, [_entry()], strategy="round_robin")
    assert allowance.anthropic_usage_token(refresh=True) is None

    _patch_rows(monkeypatch, [_entry(last_status="dead", access_token="sk-ant-oat01-dead")])
    assert allowance.anthropic_usage_token(refresh=True) is None

    row = _entry()
    monkeypatch.setattr(type(row), "runtime_base_url", property(lambda self: "https://custom-proxy.example.com/v1"))
    _patch_rows(monkeypatch, [row])
    assert allowance.anthropic_usage_token(refresh=True) is None
