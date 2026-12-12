"""A provider's cached /model catalog is keyed on its own credentials only.

The catalog fingerprint hashed the whole ``auth.json`` and every vendor CLI credential file, so a
Nous OAuth refresh, a credential-pool status write or a Claude Code token refresh discarded every
API-key provider's catalog and the gateway's non-blocking ``/model`` fell back to the curated list.
"""

from __future__ import annotations

import json

import pytest

from hermes_constants import get_hermes_home

_LIVE = ["cc-model-a", "cc-model-b", "cc-model-c"]


def _auth(*, nous_token="nous-tok-1", updated_at="2026-12-07T10:00:00Z", status=None,
          secret_fp="sha256:aaaa"):
    return {
        "version": 1,
        "updated_at": updated_at,
        "providers": {"nous": {"access_token": nous_token, "refresh_token": f"r-{nous_token}",
                               "obtained_at": updated_at, "expires_at": updated_at,
                               "updated_at": updated_at}},
        "credential_pool": {"commandcode": [{
            "id": "cc1", "label": "COMMANDCODE_API_KEY", "auth_type": "api_key", "priority": 0,
            "source": "env:COMMANDCODE_API_KEY", "secret_fingerprint": secret_fp,
            "base_url": "https://api.commandcode.example/v1", "last_status": status,
            "last_status_at": None if status is None else 1765100000.0, "request_count": 0 if status is None else 7,
        }]},
    }


def _write_auth(payload):
    (get_hermes_home() / "auth.json").write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def commandcode_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("COMMANDCODE_API_KEY", "fake-key-one")
    from hermes_cli import models
    monkeypatch.setattr(models, "_spawn_swr_refresh", lambda *a, **k: None)
    _write_auth(_auth())
    return models


def test_other_providers_auth_writes_keep_the_cached_catalog(commandcode_home):
    models = commandcode_home
    fp = models._credential_fingerprint("commandcode")
    models._store_cache_entry("commandcode", models._cache_entry(fp, _LIVE))

    _write_auth(_auth(nous_token="nous-tok-2", updated_at="2026-12-07T11:00:00Z", status="exhausted"))

    assert models._credential_fingerprint("commandcode") == fp
    assert models.cached_provider_model_ids("commandcode", non_blocking=True) == _LIVE


def test_own_key_change_invalidates(commandcode_home, monkeypatch):
    models = commandcode_home
    fp = models._credential_fingerprint("commandcode")

    monkeypatch.setenv("COMMANDCODE_API_KEY", "fake-key-two")
    assert models._credential_fingerprint("commandcode") != fp

    monkeypatch.setenv("COMMANDCODE_API_KEY", "fake-key-one")
    assert models._credential_fingerprint("commandcode") == fp
    _write_auth(_auth(secret_fp="sha256:bbbb"))
    assert models._credential_fingerprint("commandcode") != fp


def test_vendor_cli_file_keys_only_its_own_provider(commandcode_home, tmp_path):
    models = commandcode_home
    claude_creds = tmp_path / ".claude" / ".credentials.json"
    claude_creds.parent.mkdir()
    claude_creds.write_text(json.dumps({"claudeAiOauth": {"accessToken": "fake-a"}}), encoding="utf-8")
    anthropic_fp = models._credential_fingerprint("anthropic")
    commandcode_fp = models._credential_fingerprint("commandcode")

    claude_creds.write_text(json.dumps({"claudeAiOauth": {"accessToken": "fake-b"}}), encoding="utf-8")

    assert models._credential_fingerprint("anthropic") != anthropic_fp
    assert models._credential_fingerprint("commandcode") == commandcode_fp
