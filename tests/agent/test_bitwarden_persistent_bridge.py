"""Security boundaries for the persisted Bitwarden browser-vault bridge."""

from __future__ import annotations

import json

from agent.vault_backends.bitwarden import BitwardenLoginBackend
from agent.vault_store import VaultStore


def test_persisted_bitwarden_session_is_encrypted_expires_and_can_be_revoked(tmp_path):
    store = VaultStore(tmp_path)
    token = "bw-session-token-that-must-not-leak"

    store.store_external_session("bitwarden", token, expires_at=2_000_000_200.0)

    assert store.load_external_session("bitwarden", now=2_000_000_199.0) == token
    assert token not in (tmp_path / "vault.json.enc").read_text(errors="ignore")
    assert store.load_external_session("bitwarden", now=2_000_000_200.0) is None

    store.store_external_session("bitwarden", token, expires_at=2_000_000_300.0)
    store.revoke_external_session("bitwarden")
    assert store.load_external_session("bitwarden", now=2_000_000_201.0) is None


def test_bitwarden_only_exposes_https_origins(monkeypatch):
    backend = BitwardenLoginBackend()
    monkeypatch.setattr(backend, "is_unlocked", lambda: True)
    monkeypatch.setattr(
        backend,
        "_run",
        lambda *_args: json.dumps([
            {"id": "http", "type": 1, "name": "HTTP", "login": {"uris": [{"uri": "http://example.test"}]}},
            {"id": "https", "type": 1, "name": "HTTPS", "login": {"uris": [{"uri": "https://example.test/login"}]}},
        ]),
    )

    items = backend.list_items()

    assert [item.id for item in items] == ["bw:https"]
    assert items[0].allowed_origins == ("https://example.test",)


def test_unlock_error_redacts_master_password(monkeypatch):
    from agent.vault_backends import unlock
    from tools import browser_vault_tool

    secret = "master-password-that-must-not-leak"

    class _Backend:
        name = "bitwarden"
        display_name = "Bitwarden"
        needs_unlock = True

        def is_unlocked(self):
            return False

        def unlock(self, _master):
            raise RuntimeError(f"Bitwarden rejected {secret}")

    from agent import vault_backends

    monkeypatch.setattr(vault_backends, "enabled_backends", lambda: [_Backend()])
    monkeypatch.setattr(unlock, "can_prompt_here", lambda: True)
    monkeypatch.setattr(unlock, "get_unlock_prompt_callback", lambda: lambda *_args: secret)

    result = json.loads(browser_vault_tool.browser_vault_unlock("bitwarden"))

    assert result["error_type"] == "unlock_failed"
    assert secret not in result["error"]
    assert "[REDACTED]" in result["error"]
