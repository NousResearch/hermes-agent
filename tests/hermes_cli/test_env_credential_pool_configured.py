"""GET /api/env reports credential-pool API keys as configured (#181184).

A provider key added via ``hermes auth add`` lives in auth.json's
``credential_pool``, not in ``.env``. The listing used to compute ``is_set``
from ``.env`` only, so Desktop Settings → Providers showed a working provider
as unconfigured. ``is_set`` keeps meaning ".env presence" (what the Keys page
edits); the additive ``configured``/``source`` fields carry pool presence.
Secret values must never ride in the payload.
"""

from fastapi.testclient import TestClient

import hermes_cli.auth as _auth_mod
import hermes_cli.config as _cfg_mod
import hermes_cli.web_server_messaging as _web_server_messaging
from hermes_cli.web_server import _SESSION_TOKEN, app

client = TestClient(app)
HEADERS = {"X-Hermes-Session-Token": _SESSION_TOKEN}

_POOL_TOKEN = "sk-or-pool-secret-value"


def _pool_entry(**overrides):
    entry = {
        "id": "abc123",
        "label": "manual",
        "auth_type": "api_key",
        "priority": 0,
        "source": "manual",
        "access_token": _POOL_TOKEN,
    }
    entry.update(overrides)
    return entry


def _env_rows(monkeypatch, env_on_disk, pool):
    """Drive GET /api/env with a controlled .env mapping and credential pool."""
    monkeypatch.setattr(_cfg_mod, "load_env", lambda: dict(env_on_disk))
    monkeypatch.setattr(_web_server_messaging, "_channel_managed_env_keys", lambda: set())
    monkeypatch.setattr(_auth_mod, "read_credential_pool", lambda: pool)
    resp = client.get("/api/env", headers=HEADERS)
    assert resp.status_code == 200
    return resp.json()


def test_pool_only_provider_is_configured(monkeypatch):
    rows = _env_rows(monkeypatch, {}, {"openrouter": [_pool_entry()]})
    row = rows["OPENROUTER_API_KEY"]
    assert row["provider"] == "openrouter"
    assert row["is_set"] is False  # nothing in .env
    assert row["configured"] is True
    assert row["source"] == "credential_pool"
    assert row["redacted_value"] is None
    # Presence only: the pool secret must never ride in the listing payload.
    assert _POOL_TOKEN not in str(rows)


def test_no_env_no_pool_is_unconfigured(monkeypatch):
    rows = _env_rows(monkeypatch, {}, {})
    row = rows["OPENROUTER_API_KEY"]
    assert row["is_set"] is False
    assert row["configured"] is False
    assert row["source"] is None


def test_env_key_is_configured_from_env_file(monkeypatch):
    rows = _env_rows(monkeypatch, {"OPENROUTER_API_KEY": "sk-or-env-value"}, {})
    row = rows["OPENROUTER_API_KEY"]
    assert row["is_set"] is True
    assert row["configured"] is True
    assert row["source"] == "env_file"


def test_unusable_pool_entries_do_not_configure(monkeypatch):
    # A stale env-seeded row whose env var is gone must not count (#55790).
    monkeypatch.setattr(_auth_mod, "_env_secret", lambda name: False)
    cases = [
        _pool_entry(last_status="dead"),  # revoked/dead credential
        _pool_entry(auth_type="oauth"),  # OAuth surfaces via its own endpoint
        _pool_entry(source="claude_code"),  # borrowed login, not explicit
        _pool_entry(source="env:OPENROUTER_API_KEY"),  # stale env seed
        _pool_entry(access_token=""),  # no credential material
    ]
    for entry in cases:
        rows = _env_rows(monkeypatch, {}, {"openrouter": [entry]})
        row = rows["OPENROUTER_API_KEY"]
        assert row["configured"] is False, entry
        assert row["source"] is None, entry


def test_pool_presence_stays_on_provider_key_rows(monkeypatch):
    rows = _env_rows(monkeypatch, {}, {"openrouter": [_pool_entry()]})
    for name, row in rows.items():
        if row["provider"] != "openrouter":
            # Other providers and non-provider vars are untouched by the pool.
            assert row["configured"] == row["is_set"], name
    if "OPENROUTER_BASE_URL" in rows:
        # A base-URL override row is not a key row; the pool key must not
        # mark the (unset) override as configured.
        assert rows["OPENROUTER_BASE_URL"]["configured"] is False
