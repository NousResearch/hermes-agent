"""A provider's cached /model catalog survives the credential pool's per-request writes to ``auth.json``.

Each selection rewrites ``request_count``, the rotation ``priority``, status fields and ``updated_at``.
That file was hashed whole into the catalog fingerprint, so after any request the picker's non-blocking
read missed its row and showed the built-in list until a background refresh. A credential change still
invalidates.
"""

from __future__ import annotations

import json

from hermes_constants import get_hermes_home


def _auth(rows: list[dict], updated_at: str) -> None:
    store = {"version": 1, "providers": {}, "credential_pool": {"openrouter": rows}, "updated_at": updated_at}
    (get_hermes_home() / "auth.json").write_text(json.dumps(store), encoding="utf-8")


def _row(**fields) -> dict:
    return {"id": "a1", "label": "key", "auth_type": "api_key", "source": "manual", "base_url": "https://openrouter.ai/api/v1",
            "access_token": "sk-or-one", "priority": 0, "request_count": 0, "last_status": None, **fields}


def test_a_pool_selection_keeps_the_catalog_fingerprint(monkeypatch):
    from agent.credential_pool import load_pool
    from hermes_cli.models import _credential_fingerprint

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-env")
    pool = load_pool("openrouter")
    pool.select()
    before = _credential_fingerprint("openrouter")
    pool.select()

    assert _credential_fingerprint("openrouter") == before


def test_bookkeeping_writes_keep_and_credential_changes_bust_the_fingerprint():
    from hermes_cli.models import _credential_fingerprint

    _auth([_row()], "2026-01-01T00:00:00Z")
    before = _credential_fingerprint("openrouter")
    _auth([_row(request_count=7, priority=1, last_status="ok")], "2026-01-02T00:00:00Z")
    assert _credential_fingerprint("openrouter") == before

    _auth([_row(access_token="sk-or-two")], "2026-01-02T00:00:00Z")
    assert _credential_fingerprint("openrouter") != before
