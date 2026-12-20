"""Regression: routine credential-pool writes must not invalidate a provider's cached catalog.

``_credential_fingerprint`` hashed the whole ``auth.json`` file (digest + mtime), and the
credential pool rewrites auth.json on every routine state change (request counts, 402 quota
marks, token renewals). Each write changed the fingerprint, so every provider's cached model
list became invalid and the /model picker fell back to the plugin's short static
``fallback_models`` list until a refresh landed.
"""

from __future__ import annotations

import json

from hermes_cli import models


def _write_auth_json(home, *, label="VENICE_API_KEY", request_count=0, last_status=None):
    store = {
        "version": 1,
        "providers": {},
        "active_provider": None,
        "updated_at": "2026-01-01T00:00:00+00:00",
        "credential_pool": {
            "venice": [
                {
                    "id": "60f719",
                    "label": label,
                    "auth_type": "api_key",
                    "priority": 0,
                    "source": "env:VENICE_API_KEY",
                    "base_url": "https://api.venice.ai/api/v1",
                    "last_status": last_status,
                    "request_count": request_count,
                }
            ]
        },
    }
    path = home / "auth.json"
    path.write_text(json.dumps(store), encoding="utf-8")
    return path


def test_pool_state_writes_do_not_change_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_auth_json(tmp_path)
    first = models._credential_fingerprint("venice")

    _write_auth_json(tmp_path, request_count=42, last_status="exhausted")
    assert models._credential_fingerprint("venice") == first


def test_credential_switch_changes_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_auth_json(tmp_path)
    first = models._credential_fingerprint("venice")

    _write_auth_json(tmp_path, label="VENICE_API_KEY_2")
    assert models._credential_fingerprint("venice") != first
